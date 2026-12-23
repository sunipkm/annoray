# annoray-zarr

This document describes the `annoray-zarr` crate for Rust users.
The crate is a pure-Rust Zarr v2 and v3 reader and writer for local directory stores.
It is the Zarr layer of [annoray](https://docs.rs/annoray), and it is independent of annoray.
Its codecs come from [annoray-codecs](https://docs.rs/annoray-codecs).

- **Formats:** The crate supports v2 (`.zarray`, `.zgroup` and `.zattrs`, `C` and `F` order, and `.` or `/` separators).
  It also supports v3 (`zarr.json`, regular grids, the `default` and `v2` chunk keys, and `sharding_indexed`).
- **Types:** Booleans, integers, floats, fixed-width bytes, UCS-4 text and variable-length UTF-8 text are supported.
- **Codecs:** The codecs `bytes`, `transpose`, `vlen-utf8`, `sharding_indexed`, `blosc`, `gzip`, `zstd` and `crc32c` are supported, together with the numcodecs codecs `zlib`, `lz4`, `shuffle` and `bz2` (read only).
  Zstandard and LZ4 are provided by the `zstd` and `lz4` features.
- **Input and output:** A region read decodes only the chunks that intersect the region, and a missing chunk reads as the fill value.
  With the `rayon` feature, the chunks are decoded in parallel.
  Writes proceed chunk by chunk and skip chunks that hold only the fill value.
  Consolidated metadata is written for xarray and zarr-python.
- **Hardening:** Keys cannot escape the store, decoded sizes are bounded, and arithmetic is checked.
  A malformed store gives an `Error`, never a panic.
- **Verification:** The crate is checked against zarr-python 3 in both directions (`fixtures/gen_zarr.py`, `fixtures/check_zarr.py`).

```rust,no_run
use annoray_zarr::{Array, ArrayBuilder, DType, Store, ZarrFormat};

let store = Store::new("data.zarr");
let a = Array::open(&store, "temperature")?;
let block = a.read_region(&[0, 0], &[10, 10])?;

let out = ArrayBuilder::new(DType::F64, &[100, 100], &[50, 50])
    .create(&Store::new("out.zarr"), "x", ZarrFormat::V3)?;
# Ok::<(), annoray_zarr::Error>(())
```

The crate has the following Cargo features.

| Feature | Default | Effect                                                                                       |
| ------- | ------- | -------------------------------------------------------------------------------------------- |
| `rayon` | no      | Decoding of the chunks of a region in parallel, with up to four chunks per thread in flight. |
| `zstd`  | no      | Zstandard, as the `zstd` codec and inside Blosc.                                             |
| `lz4`   | no      | LZ4, as the numcodecs `lz4` codec and inside Blosc.                                          |

## License

The crate is dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at the licensee's option.
