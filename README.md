<p align="center">
  <img src="assets/novasaur-logo.png" width="164" alt="Novasaur dinosaur and stars" />
</p>

# Novasaur

**Gaia DR4 epoch astrometry in under a quarter of the space, with every byte restored.**

Novasaur compresses ESA's Gaia DR4 epoch astrometry Parquet files. It restores
the original file exactly, including headers, dictionaries and metadata, and
checks that before it saves anything.

| Level | Size vs ESA's file | Pack | Restore | Use it for |
| --- | ---: | ---: | ---: | --- |
| `standard` (default) | 4.16× smaller | 2.7 s | 1.8 s | Working copies and local mirrors |
| `max` | 4.81× smaller | 65 s | 48 s | Long-term storage and slow links |

Sizes are totals over 288 files, 24 from each of the twelve HEALPix base
cells. Times are medians over twelve files, 246 MB on average, on an Apple M5 Max
with four threads. The command also restores each packet to check it.
[How we measured](docs/benchmarks.md)

General-purpose compression barely helps here: rewriting the same kind of file
with Zstandard gives about 1.3×. Novasaur does better because most columns
follow from others. A star's crossing time, position, colour terms and errors
all depend on how the spacecraft was moving, so Novasaur models that motion and
stores only what the model misses.

## Try it

You need Python 3.11 or later, a stable Rust toolchain and a C compiler.

```sh
python -m pip install .
novasaur pack epoch.parquet epoch.nvs
novasaur unpack epoch.nvs restored.parquet
cmp epoch.parquet restored.parquet
```

`cmp` prints nothing when the files match. Add `--level max` to `pack` for the
smallest file. Use an original file from the [Gaia archive](docs/gaia.md#start-with-the-delivered-files),
because results from a query can have a different layout.

## What you can do with a packed file

- **Restore it exactly.** `pack` restores a temporary copy in a separate process
  and compares every byte before saving. The receipt it prints holds both
  SHA-256 digests, so the person you send the file to can check it too.
- **Look up a star.** Index a folder of packed files once, then
  [ask for one star's transits](docs/gaia.md#find-one-stars-transits).
- **Read the catalogue columns only.** Source ID, position and magnitude
  [come back without restoring the measurements](docs/gaia.md#read-catalogue-columns).
- **Pack a whole folder.** `novasaur pack-dir parquet packed` runs files in
  parallel and writes a manifest with sizes and digests.
- **Move between machines.** Packets were identical on every system we tested: Apple
  silicon Macs, and Linux on Intel, AMD and AWS Graviton processors.
  [What was tested where](docs/benchmarks.md#where-it-has-been-tested)

## Beyond Gaia: early results

The same idea should help wherever a table stores values that were calculated
from others. We tried it on small samples of three other public space datasets:

| Data | Sample | vs the delivered files | vs the best general method |
| --- | --- | ---: | ---: |
| TESS target pixel files | 4 files, 172 MB | 16.9× smaller | 4.6× smaller |
| LOLA lunar altimetry | 8 files, 401 MB | 11.7× smaller | 1.9× smaller |
| NEOWISE source table | 5 files, 396 MB | 4.2× smaller | 2.5× smaller |

Every file in the table was restored exactly. These are preliminary findings
from research scripts that are not in this package yet, and each dataset needs
its own model. It doesn't always work: TESS light curves gained only 1.1× over
general methods. [Details and caveats](docs/other-files.md#would-the-gaia-approach-work-on-other-data)

## Limits

- Gaia DR4 epoch astrometry is the only data with its own model in this package
  so far. Other Parquet files [also restore exactly](docs/other-files.md), using
  general methods that save less.
- Files with missing detector readings use a simpler method and reach about 3×.
- Restoring takes seconds per file. Keep files you query all day in Parquet.
- `max` is new and slower. On one of the 288 sample files it met a value that
  it could not store, and Novasaur wrote `standard` instead.
- One of the first 41,093 regular files that we packed has detector readings in a
  form that neither level can store. Novasaur warns and packs such a file with its
  general method, at 1.3× ([details](docs/benchmarks.md#the-whole-table)).
- You still have to download the originals once. Transfers only get smaller
  when someone serves the packed files.

[Gaia guide](docs/gaia.md) · [Benchmarks](docs/benchmarks.md) · [How it works](docs/how-it-works.md) · [Packet format](docs/format/README.md) · [Python API](python/novasaur/api.py) · [Apache 2.0](LICENSE)

To cite Novasaur: [doi.org/10.5281/zenodo.25590085](https://doi.org/10.5281/zenodo.25590085). It covers all
versions, and Zenodo lists a DOI for each one.

Data: ESA/Gaia/DPAC.
