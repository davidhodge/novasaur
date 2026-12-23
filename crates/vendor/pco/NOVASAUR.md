Copy of pco 1.1.0 (Apache-2.0, https://github.com/pcodec/pcodec), used through `[patch.crates-io]`.
The compressed bytes are identical to upstream. Changes:

- `src/bin_optimization.rs`: the bin search evaluates start bins in blocks and skips blocks that a
  lower bound rules out. Its tests compare it with the upstream scalar search.
- `Cargo.toml`: benches and the build script that only prints warnings are removed.
