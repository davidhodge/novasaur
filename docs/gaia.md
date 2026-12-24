# Working with a local Gaia archive

This page covers ESA's Gaia DR4 `epoch_astrometry` files: what to feed in, which
level to choose, how to pack a directory and how to read single stars back.

## Start with the delivered files

Novasaur expects the original bulk Parquet layout. A selection returned
through TAP or DataLink can have different columns or page encodings. See ESA’s
[epoch astrometry schema](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html)
and [bulk download notes](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_archive/sec_cu9arch_changes_compared_with_previous_version/ssec_cu9arch_bulk_download.html).

Use the path to the downloaded file or its exact bytes. Passing an Arrow table
or DataFrame to `novasaur.pack` creates a fresh Parquet representation. Its
checksum can differ from the original even if all values match. Compare the
input with the distributor’s checksum before packing.

## Choose a level

| Level | Use it for |
| --- | --- |
| `standard` | The default. Working copies and local mirrors |
| `max` | Smallest packets. Long-term storage and slow links |

Select one with `--level` on the command line or `level=` in Python. Gaia DR4
epoch astrometry is recognised automatically. The [benchmarks](benchmarks.md)
give measured sizes and times, and [how it works](how-it-works.md) explains why
`max` is slower to restore as well as to pack.

`max` needs a full-size file to pay off. On ESA's smallest public files, a few
megabytes or less, `standard` is often smaller.

If `max` cannot encode a file, Novasaur warns and writes a `standard` packet
instead. The receipt then says `standard`. The file is still restored exactly.
If neither level can store it, Novasaur warns and packs it with the `generic`
profile, which the receipt names. This is rare: one file in the first 41,093.

### Memory

`max` holds the whole file and its working arrays in memory: plan for
15 GB per file while packing and 8 GB while restoring, the most we saw on
300 MB files. `standard` needs up to 5 GB and 3 GB. This is per process, so
it limits how many files you can pack at once. On a 16 GB machine, pack
one `max` file at a time with `-j 1`, which took 7 GB in our test. The packet is the same.

## Missing readings

Both levels model complete detector lists. Novasaur checks every file for gaps
in `obs_time_tcb` and `gates` and for a missing `nu_eff_used_in_astrometry`. A
file with such a gap goes through a separate encoder that keeps every null,
whichever level you asked for. It is larger: 3.06× smaller than ESA's
file instead of 4.16×. In our sample of the full table, 0.22% of the files
had gaps.

The receipt's `level` field reads `standard` or `max` when that level was used and
`fallback` for a file with gaps. A directory manifest records the same field for
every file.

## Verify a delivery

The [one-file example](../README.md#try-it) writes `epoch.nvs` and prints
a receipt. Save it with `novasaur pack epoch.parquet epoch.nvs > receipt.json`. A recipient can verify the restored file without the original
Parquet download. Keep the expected source digest in a trusted record separate
from the packet. The following example reads it from a trusted copy of the
sender’s receipt in a separate trusted directory and writes a new `received.parquet`.

```python
import json
from pathlib import Path
import novasaur

receipt = json.loads(Path("trusted/receipt.json").read_text())
restored = novasaur.unpack_file(
    "epoch.nvs",
    "received.parquet",
    expected_sha256=receipt["source_sha256"],
)
print(restored["restored_bytes"], restored["restored_sha256"])
```

To check a local packet against the original without writing another copy, run
the following. Verification still decodes the whole file.

```sh
novasaur verify epoch.nvs --original epoch.parquet
```

## Pack a directory

Put the downloaded Parquet files in `parquet/` and choose a fresh destination
outside that tree. This example uses the default level. For the smallest
packets, add `--level max`.

```sh
novasaur pack-dir parquet archive -w 2 -j 1
```

The packer recursively finds `*.parquet`, verifies each result, and writes
`archive/novasaur_manifest.json` with relative paths, sizes and digests.
The manifest accompanies the packets when you move the dataset.

Here `-w 2` starts two worker processes and `-j 1` selects one codec thread
per worker. Each worker can hold a complete file and intermediate arrays in
memory. Leave out both options to let the packer choose from the core count,
the installed memory and the largest input. It prefers one thread per worker and
uses more only if memory runs out before cores. The packets do not depend
on either number. Start with one worker if other programs need the memory. Use separate processes, not threads, for parallel jobs.

These independent commands verify every packet against the manifest or restore
the directory. Choose an empty restore destination because directory operations
can replace existing files.

```sh
novasaur verify-dir archive -w 2 -j 1
novasaur unpack-dir archive restored -w 2 -j 1
```

## Read catalogue columns

For a Gaia packet, request any subset of `source_id`, `ra0`, `dec0`,
`g_mag` and `g_class`. The example selects one real identifier from the first
packet in the manifest. Keep IDs as 64-bit integers or decimal strings. A
floating-point conversion can silently change the selected star.

```python
import json
from pathlib import Path
import novasaur

root = Path("archive")
manifest = json.loads((root / "novasaur_manifest.json").read_text())
packet = root / manifest["files"][0]["packet_relpath"]
stars = novasaur.read_table(packet, columns=["source_id", "ra0", "dec0", "g_mag"])
source_id = stars["source_id"][0].as_py()
print(source_id)
```

The reader loads the entire packet to check its digest, then recovers the
catalogue fields without reconstructing the epoch measurements. This works for
both levels. Checking the original file digest requires a full restore.
Other columns, missing statistics, incompatible layouts and packets with
timestamp or gate gaps use full reconstruction.

## Find one star’s transits

Continue with `source_id` from the previous example or use your own Gaia DR4 ID.
Build the source index once per archive. Passing `parquet_dir` lets the indexer
read the verified originals. Omit it to restore each packet once during indexing.

```python
from novasaur import gaia

gaia.index_epochs("archive", parquet_dir="parquet")
epochs = gaia.EpochDataset("archive")
plan = epochs.plan([source_id])
print(len(plan.packets), "candidate packets out of", plan.total_packets)
print(plan.packet_bytes, "compressed bytes to read")

transits = epochs.read_epochs(
    [source_id],
    columns=["source_id", "transit_id", "obs_time_tcb", "centroid_pos_al"],
)
print(transits.num_rows, "transits")
```

- Planning reads the manifest and index only. It includes every file whose
  minimum and maximum source IDs span a requested ID. Ranges can overlap or
  have gaps. Fetching checks each candidate’s packet digest and filters rows
  by exact ID. Expect a full decode per candidate
  when requesting epoch measurements.
- Results contain one row per matching transit in archive order. Repeated query
  IDs do not duplicate rows. Missing IDs alone return a typed empty table. CCD
  arrays retain their slots and missing values. For many matches, iterate over
  `epochs.iter_epochs([source_id], columns=...)` with your column list.
- The result omits file metadata. Restore the original Parquet to retain it.
  Keep the manifest and `novasaur_epochs.v1.json` together as trusted local files.
  Rebuild the index and reopen the dataset after a manifest change.
