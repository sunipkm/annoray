# Fuzz Targets

This document is intended for contributors who run the `cargo-fuzz` targets of annoray, which exercise the file readers and the unit parser.
Each input must give a result or an error.
A panic, an abort, a stack overflow or an allocation past the read limits is a bug.

| Target       | Input                                                                                                                                                                                                                                     |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `read_bytes` | A netCDF-3, netCDF-4 or HDF5 file in memory, opened under `ReadLimits::untrusted()` with reads limited to 16 MiB each and 64 MiB in total. The file is opened lazily and eagerly, as a dataset and as a tree, and every variable is read. |
| `hdf5`       | The HDF5 reader alone: every dataset of every group is read, under a load limit of 16 MiB.                                                                                                                                                |
| `units`      | A unit string, or two separated by `\|`: the target parses, prints and parses back, and applies arithmetic and conversion.                                                                                                                |

The crate is a workspace of its own, built with nightly Rust and libFuzzer.
It requires `cargo-fuzz` (`cargo install cargo-fuzz`).

```sh
cd fuzz
cargo +nightly fuzz run -O read_bytes corpus/read_bytes ../fixtures/nc -- -rss_limit_mb=2048 -max_len=262144
cargo +nightly fuzz run -O hdf5 corpus/hdf5 ../fixtures/h5 ../fixtures/nc -- -rss_limit_mb=2048
cargo +nightly fuzz run -O units corpus/units
```

The fixtures seed the corpora.
The directories `corpus/` and `artifacts/` stay local.
An input that fails is kept in `fixtures/fuzz/`, with a test that opens it (`annoray/tests/read_limits.rs`).
