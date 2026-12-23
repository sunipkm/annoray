# annoray-codecs

This document describes the `annoray-codecs` crate for Rust users.
The crate provides pure-Rust compression codecs for scientific array formats.
They are shared by [annoray-hdf5](https://docs.rs/annoray-hdf5), as HDF5 filters, and by [annoray-zarr](https://docs.rs/annoray-zarr), as Zarr codecs, and the crate is independent of both.

- **Blosc** (version-1 frames) supports BloscLZ, LZ4, zlib and Zstandard inside the frame, with byte and bit shuffle.
  It decodes and encodes, except BloscLZ, which is decoded only.
- The **bzip2** codec decodes only, and it checks the block CRCs.
- The **zlib** and **gzip** codecs decode with a bound on the output, support concatenated gzip members, and check the CRC and the length.
  They also encode, through `miniz_oxide`.
- **Zstandard** and **LZ4** (raw blocks and the `LZ4` framing of numcodecs) are provided by the `zstd` and `lz4` features, in pure Rust (`ruzstd`, `lz4_flex`).
- **Blosc2** chunks and frames, as the HDF5 Blosc2 filter stores them, are decoded only.
- The lossy floating-point compressors **ZFP**, **SZ 2** and **SZ3** are decoded only.
- **Shuffles and checksums** comprise byte shuffle, the bit transposition of bitshuffle, CRC-32 and CRC-32C.

Every decoder takes a limit on its output and treats its input as untrusted.
It uses bounds-checked reads and checked size arithmetic, and it returns errors instead of panicking.

```rust
use annoray_codecs::zlib::{gzip_compress, gzip_decompress};

let data = b"an example".repeat(100);
let packed = gzip_compress(&data, 6);
assert_eq!(gzip_decompress(&packed, data.len())?, data);
# Ok::<(), annoray_codecs::Error>(())
```

## License

The crate is dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at the licensee's option.
