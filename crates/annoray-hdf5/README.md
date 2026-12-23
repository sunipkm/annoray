# annoray-hdf5

This document describes the `annoray-hdf5` crate for Rust users.
The crate is a pure-Rust HDF5 reader and writer, which does not use libhdf5.
It is the HDF5 layer of the netCDF-4 backend of [annoray](https://docs.rs/annoray), and it is independent of annoray.

- **Format coverage (read):** The reader supports superblocks v0 to v3 and object headers v1 and v2.
  It supports compact, contiguous and chunked layouts with all chunk indexes: v1 and v2 B-trees, single chunk, implicit, fixed array and extensible array.
  It supports symbol-table, compact and dense (fractal heap) groups and attributes.
  It supports fixed-length and variable-length strings, enums, bit-field integers and object references.
- **Filters (decode):** The reader decodes deflate, shuffle, fletcher32, LZF, N-bit, scale-offset, bzip2, Blosc (BloscLZ, LZ4, zlib and Zstandard, with byte and bit shuffle) and Bitshuffle.
  Zstandard and LZ4 are provided by the `zstd` and `lz4` features.
- **Writer:** The writer produces superblock v2 with v2 object headers.
  It writes contiguous or chunked datasets (with a v1 B-tree index), compressed with deflate and shuffle, Zstandard, LZ4 or Blosc, and dimension-scale references.
  Values are streamed from a `Source`, so datasets are not required to reside in memory.
- **Input and output:** Files are memory-mapped.
  A hyperslab read decodes only the chunks that intersect the hyperslab, in parallel under a memory budget (`rayon`).
- **Hardening against untrusted input:** The reader uses bounds-checked reads, checked size arithmetic, depth-limited tree walks and a limit on decoded sizes.
  A malformed file gives an `Error`, never a panic.

```rust,no_run
use annoray_hdf5::{File, Node};

let file = File::open("data.h5")?;
for (name, node) in file.root()?.members()? {
    if let Node::Dataset(ds) = node {
        println!("{name}: {:?} {:?}", ds.shape(), ds.read()?.dtype());
    }
}
# Ok::<(), annoray_hdf5::Error>(())
```

```rust
use annoray_hdf5::{Array, WDataset, WGroup, WNode, write_file};
use ndarray::array;

let mut temp = WDataset::new(Array::F64(array![[1.0, 2.0], [3.0, 4.0]].into_dyn()));
temp.chunks = Some(vec![1, 2]);
temp.deflate = Some(4);
let root = WGroup {
    members: vec![("temp".into(), WNode::Dataset(temp))],
    ..WGroup::default()
};
let bytes = write_file(&root)?;
assert!(annoray_hdf5::is_hdf5(&bytes));
# Ok::<(), annoray_hdf5::Error>(())
```

The crate has the following Cargo features.

| Feature | Default | Effect                                       |
| ------- | ------- | -------------------------------------------- |
| `rayon` | no      | Decoding and encoding of chunks in parallel. |
| `zstd`  | no      | Zstandard (filter 32015).                    |
| `lz4`   | no      | LZ4 (filter 32004).                          |

## License

The crate is dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at the licensee's option.
