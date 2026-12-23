# annoray

This document introduces the `annoray` crate to Rust users.
The crate provides **annotated arrays**: the [xarray](https://xarray.dev) data model in Rust, with first-class physical units and pure-Rust backends for netCDF-3 (CDF-1, CDF-2 and CDF-5), netCDF-4, HDF5 and Zarr (v2 and v3).

- **Storage-generic containers:** `Variable`, `DataArray` and `Dataset` are generic over a representation based on generic associated types (GATs), which is owned, a view or a mutable view, as in `ndarray`.
  Selections borrow instead of copying.
- **Labelled indexing and alignment:** The crate supports `isel!`/`sel!` with Python slice syntax, name-based broadcasting, `groupby`, `resample`, `rolling`, `rolling_exp`, `interp`, `concat`, `merge` and `DataTree`.
- **Checked updates:** Mutable views (`isel_mut`, `data_mut`) write in place under the borrow checker.
  `DataArray::put` returns a copy with values replaced, converted into the unit and element type of the array.
- **Units:** Binary operations check dimensional consistency and propagate units.
  Conversion is exact.
  CF `units` attributes are decoded into units.
- **Date-times and time zones:** `Instant` and `Duration` are 64-bit nanosecond counts, with the layout of NumPy's `datetime64[ns]` and `timedelta64[ns]`.
  A date-time variable carries a `TimeZone` (UTC, a fixed offset or an IANA zone), which sets its wall-clock components, its resampling bins and its display (`tz_convert`, `tz_localize`, `date_range_tz`).
- **Out-of-core evaluation:** The crate supports lazy memory-mapped sources, lazy elementwise composition, and chunk-aligned streaming reductions within a configurable memory budget.
  Writing borrows the values that encoding leaves unchanged, so a dataset is written without a second copy.
- **Total error handling:** Library code does not panic, because lints deny `unwrap`, indexing and unchecked arithmetic.
  Every failure is returned as a `Result`.

> [!WARNING]
> The API is unstable before version 1.0.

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

Dimension-typed quantities move the dimensional check to compile time:

```rust
use annoray::dims::{Length, Time, Velocity};
use annoray::Quantity;

let d = Quantity::<Length>::new(2.5, "km")?;
let t = Quantity::<Time>::new(30.0, "min")?;
let v: Quantity<Velocity> = (&d / &t)?; // L/T: type-checked as Velocity
assert!((v.to("m/s")?.value() - 1.3889).abs() < 1e-4);
# Ok::<(), annoray::UnitError>(())
```

Further examples are in [`examples/`](https://github.com/sunipkm/annoray/tree/master/annoray/examples), each paired with a Python twin of identical output.
The deliberate departures from the behaviour of xarray are listed in [differences from xarray](https://github.com/sunipkm/annoray/blob/master/docs/xarray-differences.md).
Benchmarks are in [performance](https://github.com/sunipkm/annoray/blob/master/docs/performance.md).

## Features

The crate has the following Cargo features.

| Feature       | Default | Effect                                                                                                                                                                         |
| ------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `netcdf4`     | yes     | Reading, writing and writing in place (`NetcdfWriter`) of netCDF-4 and HDF5 files. Without it, the crate supports netCDF-3 alone.                                              |
| `zarr`        | yes     | Zarr v2 and v3 directory stores.                                                                                                                                               |
| `rayon`       | yes     | Data-parallel reductions, arithmetic, rolling windows, quantiles, CF decoding, and compression and decompression of HDF5 and Zarr chunks.                                      |
| `zstd`, `lz4` | yes     | The Zstandard and LZ4 chunk codecs in pure Rust: HDF5 filters 32015 and 32004, the Zarr codecs `zstd` and `lz4`, and both inside Blosc.                                        |
| `uom`         | no      | Arrays and `sel` labels of uom SI quantities: `to_typed` and `from_typed`, with values rescaled into coherent SI.                                                              |
| `whippyunits` | no      | Arrays and `sel` labels of whippyunits quantities. `view_typed` reinterprets data in exactly the unit of the quantity without copying.                                         |
| `netcdf-c`    | no      | The netCDF-C and HDF5 C libraries as an alternative backend, built statically from source. It requires cmake.                                                                  |
| `tzdb-bundle` | no      | The IANA time zone database built into the program, for systems without one. It is always enabled on Windows. Without it, time zones are read from the database of the system. |

A format that is disabled gives an error that names its feature.
Format support determines the size of a program.
`open_dataset` detects formats at run time, so it links every reader that is built in, and writing selects its writer from a format given at run time.
A program that opens and writes netCDF-3 files is about 0.9 MB with `default-features = false`, and 1.3 MB with `netcdf4` and `zarr` (release profile, LTO, stripped, `opt-level = "z"`, on macOS arm64).
Code that a program never calls, such as a writer or a codec, is removed by the linker in either case.

[`annoray-units`](https://docs.rs/annoray-units) and [`annoray-hdf5`](https://docs.rs/annoray-hdf5) are standalone crates, re-exported as `annoray::units` and `annoray::hdf5`.
[`annoray-zarr`](https://docs.rs/annoray-zarr), which provides the Zarr stores behind `annoray::io::zarr`, and [`annoray-codecs`](https://docs.rs/annoray-codecs), which provides the compression codecs of both file formats, are also standalone.

## License

The crate is dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at the licensee's option.
