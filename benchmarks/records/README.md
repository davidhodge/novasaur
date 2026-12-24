# Records of the benchmark runs, 22 and 23 December 2026

- `sample.csv` lists the 347 input files with ESA paths and SHA-256 digests: 288 `sky`, 49 `sparse` (missing
  detector readings) and 10 `dev` (used to tune `standard`).
- `runs.csv` has one line per file, level and Mac: packet size, packet SHA-256, time in seconds, peak memory in MB and whether the
  restored file matched ESA's byte for byte.
- `timing.jsonl` holds the times and peak memory in the README, twelve files on one Mac.
- `timing-standard.jsonl` holds the times of `standard` and of ESA's Parquet on the same twelve files, measured after its arithmetic
  moved into Rust. These replace the ones in `timing.jsonl`, which still apply to `max`.
- `general-purpose.jsonl` holds the general-purpose methods on those files, with the best method and its size per column.
- `max-variants.jsonl` holds `max` with a linear model instead of its networks (`mode` 1), without either (`mode` 2) and with a
  scaled learning rate (`mode` 0). These came from experimental builds. The times are from busy machines and compare nothing.
- `max-rotation.jsonl` holds `max` without its model of the spin phase, and without that and the spin axis, on the same twelve
  files. `positions` and `colours` name the level whose coder was shorter for those columns, and `streams` gives the bytes of
  each stream of transit data. The packet holds a few other parts too, so they do not add up to its size. These also came from an
  experimental build.
- `linux-*.jsonl` hold the runs on Intel, AMD and Arm Linux machines and the Mac runs they are compared with.
- `linux-sky-amd.jsonl` holds the 288 `sky` files packed and restored at both levels by this repository at commit 816c561, on
  two Linux machines with AMD EPYC 9R45 processors. `packet_sha256` is the digest that this version writes, and
  `tested_version_sha256` the one in `runs.csv`.

All other runs used the last build before this repository. Its packets have the same body but another header, so the digests
here differ from those that this version writes. For this version, use `../golden-packets.csv`.
