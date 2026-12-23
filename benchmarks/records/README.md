# Records of the benchmark runs, 22 and 23 December 2026

- `sample.csv` lists the 347 input files with ESA paths and SHA-256 digests: 288 `sky`, 49 `sparse` (missing
  detector readings) and 10 `dev` (used to tune `standard`).
- `runs.csv` has one line per file, level and Mac: packet size, packet SHA-256, time in seconds, peak memory in MB and whether the
  restored file matched ESA's byte for byte.
- `timing.jsonl` holds the times and peak memory in the README, twelve files on one Mac.
- `linux-*.jsonl` hold the runs on Intel, AMD and Arm Linux machines and the Mac runs they are compared with.

The runs used the last build before this repository. Its packets have the same body but another header, so the digests
here differ from those that this version writes. For this version, use `../golden-packets.csv`.
