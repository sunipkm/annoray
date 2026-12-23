# annoray

The `annoray` library provides **annotated arrays**: the xarray data model of labelled N-dimensional arrays with named dimensions, coordinates and attributes, implemented in Rust, with first-class physical units and Python bindings.
Input and output use pure-Rust backends for netCDF-3 (CDF-1, CDF-2 and CDF-5), netCDF-4, HDF5 and Zarr (v2 and v3), without C dependencies.

- **Labelled indexing and alignment:** The library supports positional and label-based selection (`isel`/`sel`, inclusive label slices, nearest/pad/backfill), name-based broadcasting with outer, inner and exact joins, and vectorized (pointwise) indexing.
  It also supports `query`, `groupby`, `resample`, `convert_calendar` (all CF calendars), `rolling`, `rolling_exp`, `coarsen`, `weighted`, `interp`/`interpolate_na`, `stack`/`unstack`, `concat`, `merge` and `DataTree`.
- **Computation:** The library supports reductions and quantiles, cumulative and shift/roll operations, `differentiate`/`integrate`/`polyfit`, `corr`/`cov`, NumPy ufuncs, `apply_ufunc` and the `.str` accessor.
  All of them are unit-aware.
- **Values that cannot change underneath a reference:** From Python, data is immutable.
  The methods `put` and `put_sel` return an updated copy, with units and element types checked.
  Containers (`ds["v"] = ...`, coordinates, `attrs`, `encoding`) are assignable, and an assignment is validated before anything changes.
- **Units in the type system of the data:** Binary operations check dimensional consistency and propagate units.
  Conversions use exact prime-factorised scales.
  The units of the SI, of the CGS system and of the US customary and imperial systems are supported, together with affine units (°C) and epoch units.
  CF `units` attributes are decoded into units when a file is opened.
- **Out-of-core evaluation:** Files are opened lazily and memory-mapped.
  Elementwise operations compose into lazy sources, and reductions stream chunk-aligned slabs (with single-pass moments) within a configurable memory budget.
  Disk-to-disk pipelines are included.
- **Performance:** Kernels and chunk decoding run in parallel (rayon).
  Against xarray with bottleneck, flox, numbagg and dask, annoray is faster in most operations on a 2.3 GB field.
  It loads the field with one copy of the data, and it streams reductions from disk in a few hundred MB ([benchmarks](docs/performance.md)).
- **Total error handling:** Malformed input, corrupt files and unit mismatches are returned as `Result` errors.
  Library code does not panic.

The annoray library follows the API of xarray closely.
Where it departs from that API, the departure is deliberate and tested: unit-aware comparisons, the absence of unchecked casts, and immutable values are examples.
The full list is in [differences from xarray](docs/xarray-differences.md).

> [!WARNING]
> The API is unstable before version 1.0.

## Rust

```toml
[dependencies]
annoray = "0.1"
```

```rust,no_run
use annoray::io::open_dataset;
use annoray::sel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ds = open_dataset("air_temperature.nc")?; // lazy, memory-mapped
    let air = ds.get("air")?;
    let point = sel!(air[lat = nearest(40.0), lon = nearest(260.0)])?;
    let warmest = point.max("time")?;
    println!("{}", warmest.to_unit(&"degC".parse()?)?);
    Ok(())
}
```

## Python

```sh
pip install annoray            # "annoray[xarray]" adds xarray interoperability
```

```python
import annoray as ar

ds = ar.open_dataset("air_temperature.nc")
point = ds["air"].sel(lat=40.0, lon=260.0, method="nearest")
print(point.max("time").to("degC"))
```

## Crates

The workspace publishes the following crates.

| Crate                                     | Contents                                                                                                                                                            |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`annoray`](annoray)                      | The data model, operations, CF encoding and decoding, and netCDF, HDF5 and Zarr input and output.                                                                   |
| [`annoray-units`](crates/annoray-units)   | A standalone units library: the UDUNITS-2 and CF grammar, exact conversion, CF calendars, dimension-typed quantities, and optional `uom` and `whippyunits` bridges. |
| [`annoray-hdf5`](crates/annoray-hdf5)     | A standalone pure-Rust HDF5 reader and writer, with every layout and chunk index and the HDF5 filters.                                                              |
| [`annoray-zarr`](crates/annoray-zarr)     | A standalone pure-Rust Zarr v2 and v3 reader and writer for local stores, with sharding and consolidated metadata.                                                  |
| [`annoray-codecs`](crates/annoray-codecs) | The standalone compression codecs shared by the HDF5 and Zarr crates: Blosc, Blosc2, bzip2, zlib/gzip, Zstandard, LZ4, ZFP, SZ 2, SZ3, shuffles and CRCs.           |
| [`annoray-macros`](crates/annoray-macros) | The `isel!` and `sel!` procedural macros, re-exported by `annoray`.                                                                                                 |

The crates depend on each other as follows; the standalone crates do not depend on `annoray`.

```text
annoray ──┬── annoray-units
          ├── annoray-macros
          ├── annoray-hdf5 ──┐
          └── annoray-zarr ──┴── annoray-codecs
```

Support for netCDF-4 and HDF5, and support for Zarr, are provided by the `netcdf4` and `zarr` features of `annoray`, which are enabled by default.
Without them, `annoray` reads and writes netCDF-3 alone, in a smaller program.
Zstandard and LZ4 are provided by the `zstd` and `lz4` features, which are enabled by default in `annoray` and are passed through to the codec crate.
The `rayon` feature, enabled by default, parallelises kernels and chunk decoding in `annoray`, `annoray-hdf5` and `annoray-zarr`.

The Python bindings (PyO3, maturin) are in [`annoray-python`](annoray-python).
The wheels use the stable ABI, with one wheel per platform for CPython 3.11 and later.
The examples are pairs of a Rust and a Python program with identical output: [`annoray/examples`](annoray/examples) and [`annoray-python/examples`](annoray-python/examples).

## Documentation

- The Rust API is documented at [docs.rs/annoray](https://docs.rs/annoray), and the Python API in docstrings and type stubs.
- [Differences from xarray](docs/xarray-differences.md) lists the deliberate departures from xarray.
- [Performance](docs/performance.md) gives benchmarks against xarray on large files, and describes how to reproduce them.

## License

The project is dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at the licensee's option.
