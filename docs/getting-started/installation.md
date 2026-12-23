# Installation

This page is intended for users who install annoray as a Python package or as a Rust crate.

## Python

```sh
pip install annoray
```

The wheels use the stable ABI of CPython.
One wheel per platform supports CPython @PYTHON_VERSION@ and later on Linux, macOS and Windows.
The only required dependency is NumPy.
`pip install annoray[plot]` adds matplotlib for plotting.
`import annoray` loads neither xarray nor pandas.

The optional extras add the following features:

| Extra               | Adds                                                                                                                                    |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `annoray[xarray]`   | `to_xarray()` and `from_xarray()`, and an xarray backend (`xr.open_dataset(path, engine="annoray")`).                                   |
| `annoray[astropy]`  | `to_astropy()` and `from_astropy()` on units, quantities and arrays. Astropy units are accepted wherever annoray units are accepted.    |
| `annoray[cftime]`   | Dates in non-standard CF calendars (`noleap`, `360_day`, …) as cftime objects.                                                          |
| `annoray[whenever]` | `.dt.to_whenever()`, which returns date-times as whenever objects. The date-times of whenever are accepted as input without this extra. |

Building from source requires a Rust toolchain (@RUST_VERSION@ or later) and [maturin](https://www.maturin.rs):

```sh
git clone https://github.com/sunipkm/annoray
cd annoray/annoray-python
pip install maturin
maturin develop --release
```

## Rust

```toml
[dependencies]
annoray = "@CRATE_VERSION@"
```

The crate has the following features:

| Feature       | Default | Adds                                                                                                                                                     |
| ------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `netcdf4`     | yes     | Reading, writing and writing in place of netCDF-4 and HDF5 files. Without it, only netCDF-3 files are read and written.                                  |
| `zarr`        | yes     | Zarr v2 and v3 directory stores.                                                                                                                         |
| `rayon`       | yes     | Data-parallel kernels, and parallel compression and decompression of HDF5 and Zarr chunks.                                                               |
| `zstd`, `lz4` | yes     | The Zstandard and LZ4 chunk codecs, implemented in pure Rust.                                                                                            |
| `tzdb-bundle` | no      | The IANA time zone database built into the program, for systems without one. On Windows, the database is built in whether or not the feature is enabled. |
| `uom`         | no      | Arrays and `sel` labels of uom SI quantities.                                                                                                            |
| `whippyunits` | no      | Arrays and `sel` labels of whippyunits quantities, and zero-copy typed views.                                                                            |
| `netcdf-c`    | no      | The netCDF-C and HDF5 C libraries as an alternative backend. They are built from source, which requires cmake.                                           |

The units, HDF5, Zarr and codec layers are also published as standalone crates, which [Rust crates](../rust.md) describes.
