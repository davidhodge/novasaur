# Benchmarks

Sizes are exact packet lengths. Every packet was restored in a fresh process
that saw only the packet, and the result matched ESA's file byte for byte. All
files come from ESA's Gaia DR4 epoch astrometry. The repository contains no Gaia
data. Data credit ESA/Gaia/DPAC.

## Size

The sky sample has 288 files, 24 from each of the twelve HEALPix base cells,
drawn at random from 22,075 files. None of them was used to tune Novasaur.

| | Files | ESA's files | Packets | Ratio | Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| `standard` | 288 | 83.89 GB | 20.15 GB | 4.16× | 76.0% |
| `max` | 288 | 83.89 GB | 17.43 GB | 4.81× | 79.2% |
| Files with missing readings | 49 | 14.52 GB | 4.75 GB | 3.06× | 67.3% |

`max` is 13.5% smaller than `standard`. Per sky cell its ratio runs from
4.67× to 4.96×.

On ten development files, a second general-purpose pass does little:

| Method | Ratio | Restores |
| --- | ---: | --- |
| ESA's Parquet file | 1.00× | |
| Zstandard level 19 on the whole file | 1.02× | The file |
| Parquet rewritten with byte-stream split and Zstandard 19 | 1.30× | The values only |
| Novasaur with no model of Gaia | 1.32× | The file |
| `standard` | 4.11× | The file |
| `max` | 4.75× | The file |

Twelve of the sky files, one per cell and 2,949 MB in all, had no part in tuning.
On them the general-purpose side got a stronger entry: the best of eight methods
for each column, picked after trying all of them.

| Method | Size | Ratio | Restores |
| --- | ---: | ---: | --- |
| Zstandard level 19 on the whole file | 2907.1 MB | 1.01× | The file |
| Parquet rewritten with byte-stream split and Zstandard 19 | 2262.7 MB | 1.30× | The values only |
| Best general-purpose method per column | 2105.0 MB | 1.40× | The values only |
| `standard` | 714.1 MB | 4.13× | The file |
| `max` | 618.3 MB | 4.77× | The file |

### What the rotation models add

`max` works out how Gaia was turning from the scan angles in the file: first the
direction of the spin axis, then the spin phase. On the same twelve files:

| Variant of `max` | Size | Ratio |
| --- | ---: | ---: |
| Without the spin axis and phase | 694.5 MB | 4.246× |
| Without the spin phase | 649.5 MB | 4.540× |
| Both, as published | 618.3 MB | 4.770× |

Columns that lost their model were stored in another way, mostly the way
`standard` does it. `standard` also uses the scan, but takes it from neighbouring
observations. It reaches 4.13×, so most of the total saving does not need these models.
The variants are experiments and are not in this repository.

### What the networks add

`max` refines two noisy columns with small neural networks. On the same twelve files:

| Variant of `max` | Size | Ratio |
| --- | ---: | ---: |
| No network | 631.6 MB | 4.669× |
| A linear model with the same inputs | 620.1 MB | 4.755× |
| The networks, as published | 618.3 MB | 4.770× |
| The networks at 0.3 times the learning rate | 615.7 MB | 4.790× |

The learning rate was tuned on bright stars, and a lower one does slightly better
here. Changing it would change the format, which is fixed. Only the published
networks are in this repository.

## The whole table

ESA lists 60.87 TB of epoch astrometry. If the sample represents each sky cell,
that is about 14.6 TB with `standard` and 12.6 TB with `max`. This is an
estimate.

Packing the whole table with `standard` is under way but not finished. By
01:24 UTC on 24 December 2026, 41,092 files (11.84 TB) had been packed, from all
twelve cells. All of them restored exactly. Their ratio is 4.17×, and weighted by
sky cell they point to 14.6 TB, the same as that estimate. The archive holds all
288 sample files, with packets identical to those of the benchmark.

It also holds 97 files with missing readings, stored at 3.06×. All of them restored
exactly. The archive uses packet headers from before the first release, which
`novasaur unpack` reads too. We tried that on 14 of its packets, six of them with
missing readings.

One more file fell back to general-purpose compression, and it also restored
exactly. In 175 of its rows the first detector time is zero instead of missing, and
the pixel position there is NaN. Neither level can store that combination, so
`novasaur pack` warns and uses the `generic` profile, which reaches 1.3× on that
file.

## Time and memory

Medians over twelve files, one per sky cell, 246 MB on average, on an
Apple M5 Max with four threads and no other compression jobs running.

| Level | Pack | Restore | Memory, pack | Memory, restore |
| --- | ---: | ---: | ---: | ---: |
| `standard` | 2.7 s | 1.8 s | 4.5 GB | 2.6 GB |
| `max` | 65 s | 48 s | 12.0 GB | 5.2 GB |

`novasaur pack` also restores every packet to check it, so the command takes about
the pack time plus the restore time. Reading all columns takes 0.43 s from
ESA's Parquet file. Keep files that you query often in Parquet.

## Where it has been tested

| Platform | `standard` | `max` |
| --- | --- | --- |
| macOS, Apple silicon | All files above | All files above |
| macOS, x86-64 under Rosetta 2 | 6 files | 6 files |
| Linux, x86-64, AMD | 288 sky files, 16 public files | 288 sky files, 16 public files |
| Linux, x86-64, Intel | 16 public files | 16 public files |
| Linux, arm64, AWS Graviton4 | 16 public files | 16 public files |

On every file tested on both architectures, the packets were identical and each
restored the other's packet. Twelve small public files were also packed with one
and with four threads, and the packets agreed.

The public files come from ESA's Golden Sample, which ESA limits to magnitude 16 and
brighter, so the tests on Intel and Arm servers cover bright stars only. Most transits
in the sky sample are fainter. Two of the full-size public files were used to tune `max`.

## The records

[`records/`](../benchmarks/records) lists every sample file and holds every run
behind these tables. ESA's public files and their packet hashes are in
[`golden-packets.csv`](../benchmarks/golden-packets.csv), and a test downloads and
checks them.
