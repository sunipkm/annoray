# Rust Crates

This page is intended for Rust developers who use the annoray crates.
The Rust API is documented on docs.rs, in a version for each crates.io release.

| Crate            | API                                                      | Contents                                                                                             |
| ---------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `annoray`        | [docs.rs/annoray](https://docs.rs/annoray)               | The data model, operations, CF encoding and decoding, and netCDF, HDF5 and Zarr I/O.                 |
| `annoray-units`  | [docs.rs/annoray-units](https://docs.rs/annoray-units)   | Units: the UDUNITS-2 and CF grammar, exact conversion, CF calendars and dimension-typed quantities.  |
| `annoray-hdf5`   | [docs.rs/annoray-hdf5](https://docs.rs/annoray-hdf5)     | The pure-Rust HDF5 reader and writer.                                                                |
| `annoray-zarr`   | [docs.rs/annoray-zarr](https://docs.rs/annoray-zarr)     | The pure-Rust Zarr v2 and v3 reader and writer for local directory stores.                           |
| `annoray-codecs` | [docs.rs/annoray-codecs](https://docs.rs/annoray-codecs) | The compression codecs shared by the HDF5 and Zarr crates.                                           |
| `annoray-macros` | [docs.rs/annoray-macros](https://docs.rs/annoray-macros) | The `isel!` and `sel!` macros, which `annoray` re-exports.                                           |
| `annoray-pyo3`   | [docs.rs/annoray-pyo3](https://docs.rs/annoray-pyo3)     | Exchange of annoray values with the `annoray` Python package from other PyO3 extension modules.      |

The standalone crates do not depend on `annoray`.
`annoray-pyo3` builds on `annoray`:

```text
annoray-pyo3 ── annoray ──┬── annoray-units
                          ├── annoray-macros
                          ├── annoray-hdf5 ──┐
                          └── annoray-zarr ──┴── annoray-codecs
```

## Python Extension Modules

An extension module written with PyO3 exchanges annoray values with the `annoray` Python package through `annoray-pyo3`.
The arguments and results of its functions are `ArUnit`, `ArQuantity`, `ArDataArray`, `ArDataset` and `ArDataTree`.
These types convert to and from the `Unit`, `Quantity`, `DataArray`, `Dataset` and `DataTree` objects of the package.
Values cross as NumPy arrays, whose numbers the receiving side reads in place.
`ArDataArrayRef` reads the numbers of an array in place without building a Rust value.
The first conversion checks that the installed `annoray` package is compatible.

```rust
use annoray_pyo3::{ArDataArray, ArUnit, unit_error};
use pyo3::prelude::*;

/// `da` converted to `unit` (an `annoray.Unit` or a unit string) in Rust.
#[pyfunction]
fn convert(py: Python<'_>, da: ArDataArray, unit: ArUnit) -> PyResult<ArDataArray> {
    let out = da.0.to_unit(&unit.0).map_err(|e| unit_error(py, e))?;
    Ok(ArDataArray(out))
}
```

## Storage Representations

`Variable`, `DataArray` and `Dataset` are generic over a representation, as the arrays of ndarray are:

| Owned       | Shared view         | Mutable view           |
| ----------- | ------------------- | ---------------------- |
| `Variable`  | `VariableView<'a>`  | `VariableViewMut<'a>`  |
| `DataArray` | `DataArrayView<'a>` | `DataArrayViewMut<'a>` |
| `Dataset`   | `DatasetView<'a>`   | `DatasetViewMut<'a>`   |

Selections return views, and the `_mut` variants write in place under the borrow checker.
`data::<T>()` returns an ndarray view in any layout.
A `transpose` and strided or reversed selections share memory, so `as_slice()` of ndarray on such a view may return `None`.
`values_slice::<T>()` returns the values as one row-major slice, borrowed when they are stored that way and copied otherwise.
`DataArray::put` returns a copy with values replaced, converted into the unit and element type of the array.

## Complex Numbers

`DType::C64` and `DType::C128` hold `num_complex::Complex<f32>` and `Complex<f64>` (re-exported as `annoray::num_complex`), the `complex64` and `complex128` of NumPy.
They support the following operations:

- `+`, `-`, `*` and `/` with any numeric operand.
- The complex functions of `MathFn`, with `Conj`, `Real`, `Imag` and `Angle`.
- `sum`, `prod` and `mean`, which are complex, and `var` and `std`, which are real.
- Casts, `==` and `!=`.
- Missing values, which are NaN in either part.
- Storage in netCDF-4/HDF5 and Zarr.

Unit conversion (`to_unit`) scales both parts, and `complex64` stays `complex64`.
A unit with an offset (°C) cannot be converted.
Casts to a real type fail for a value with a non-zero imaginary part.
`where` and the filling of missing values work as for floats.
Complex numbers have no order, so `min`, `max`, sorting and `<` are errors.
Interpolation (`interp`, `interpolate_na`), rolling windows and cumulative reductions reject complex values with an error.
Complex variables of netCDF-4/HDF5 are read when the file is opened, not lazily.
Complex arrays of Zarr are read lazily.

A single complex value with a unit is a `Quantity<K, Complex<f64>>`.
The second parameter of `Quantity` is its number type, `f64` by default.
It follows the rules of real quantities, typed dimensions included, with the differences of complex arrays.
Conversion scales both parts, and a unit with an offset gives `UnitError::ComplexOffset`.
There is no order, so `<` does not compile.
`re`, `im` and `norm` are real quantities in the same unit, and `arg` is in radians.
A real quantity becomes a complex one with `into()`.

Quantities are `Copy`.
The unit is a `UnitId`, a handle to a unit kept once per spelling in a process-wide table, so a unit string is parsed once and a handle copies as a pointer.
The table only grows.
`set_intern_cap` bounds it (65,536 units by default).
Interning past the cap gives `UnitError::InternFull`, and plain `Unit` values keep working.

```rust
use annoray::num_complex::Complex;
use annoray::units::Quantity;
use annoray::units::dims::{Current, Voltage};

let v = Quantity::<Voltage, _>::new(Complex::new(3.0, 4.0), "V")?;
let i = Quantity::<Current, _>::new(Complex::new(0.0, 2.0), "A")?;
let z = (&v / &i)?; // an impedance, dimension checked by the compiler
assert_eq!(z.value(), Complex::new(2.0, -1.5));
assert_eq!(v.to("mV")?.value(), Complex::new(3000.0, 4000.0));
assert_eq!(v.norm().to_string(), "5 V");
# Ok::<(), annoray::units::UnitError>(())
```

## Dates, Times and Time Zones

Date-times are `annoray::Instant`, and durations are `annoray::Duration`.
Both are 64-bit counts of nanoseconds, `#[repr(transparent)]` over `i64`, with the layout and range of `datetime64[ns]` and `timedelta64[ns]` in NumPy (1677-09-21 to 2262-04-11).
Instants count from 1970-01-01 UTC.
`i64::MIN` is NaT.
Their arithmetic is checked (`checked_add`, `duration_since` and others).
Instants parse from ISO 8601 (`"2024-07-01T02:00Z"`), with an offset, or without one for UTC.
Dates outside the range, and dates in other CF calendars, are `CfDate`s.

A variable of date-times carries an optional `TimeZone`.
The zone is UTC, a fixed offset (`"+05:30"`) or an IANA zone (`"America/New_York"`).
IANA zones come from the time zone database of the system, or from a copy built in with the `tzdb-bundle` feature.
The zone sets the wall-clock times of the instants (components, resampling bins, date-string selection and display), and it is kept through operations.
The zone does not change the instants themselves.

```rust
use annoray::ndarray::Array1;
use annoray::{
    DataArray, Disambiguation, Duration, Instant, TimeZone, Variable, date_range_tz,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t: Instant = "2024-07-01T02:00Z".parse()?;
    let later = t
        .checked_add(Duration::from_hours(6).ok_or("overflow")?)
        .ok_or("overflow")?;

    // Wall-clock hours in New York: 22 (the evening before) and 4.
    let ny: TimeZone = "America/New_York".parse()?;
    let times = Variable::new(["time"], Array1::from(vec![t, later]).into_dyn())?
        .with_time_zone(ny.clone())?;
    println!("{:?}", times.dt("hour")?.data::<i64>()?);

    // Local midnights across a daylight-saving change (24 h, then 23 h apart).
    let days = date_range_tz("2024-03-09", 3, "D", &ny)?;
    let time = Variable::new(["time"], days.into_dyn())?.with_time_zone(ny)?;
    let da = DataArray::from_array(["time"], Array1::from(vec![1.0, 2.0, 3.0]).into_dyn())?
        .with_coord("time", time)?;
    println!("{da}"); // 2024-03-09 00:00:00-05:00 2024-03-10 00:00:00-05:00 2024-03-11 00:00:00-04:00

    // The same instants shown in UTC, and their UTC wall-clock times read as Paris times.
    let utc = times.tz_convert(None)?;
    let paris = utc.tz_localize(Some("Europe/Paris".parse()?), Disambiguation::Compatible)?;
    println!("{paris}"); // 2024-07-01 02:00:00+02:00, 2024-07-01 08:00:00+02:00
    Ok(())
}
```

Mixing zones in `concat`, `merge` or alignment is an error.
Files hold the zone in a `time_zone` attribute.
The [time chapter](user-guide/time.md) describes the same model from Python.

## Writing Files

The way a variable is stored (chunks, compression, packing and fill values) is its `Encoding`, which is read from files and used when writing.
Two mechanisms set it without copying data:

- `WriteOptions::compress` sets a default for the whole file.
  A `Compress` applies to every variable whose encoding sets no compression and that holds at least 256 values (`min_elements`).
  Strings and variable-length variables are excluded, because netCDF-C cannot filter them.
  Chunk shapes are the defaults of netCDF-C unless an encoding sets them.
  The netCDF-3 writer ignores the option.
- `encoding_of_mut` on a view (`ds.view()`) sets the encoding of one variable for this write.
  The view borrows the values and has its own encodings.

```rust
use annoray::io::{Format, ToNetcdf, WriteOptions};
use annoray::{Compress, Compression};

let opts = WriteOptions::format(Format::Netcdf4).compress(Compress::deflate(4));
ds.to_netcdf_with(&path, &opts)?;

let mut view = ds.view();
let p = view.encoding_of_mut("p")?;
p.compression = Some(Compression::Lz4);
p.chunks = Some(vec![25, 50]);
view.to_netcdf_with(&path, &opts)?;
```

Zarr stores compress every array with `ZarrOptions::compressor`.
The default is Zstandard when it is compiled in, and gzip otherwise.

## Units from Files

A `units` attribute that parses becomes the unit of the variable (`Variable::unit`) and is removed from its attributes.
Writing puts it back.
A `units` attribute that does not parse stays a plain attribute, the variable has no unit, and decoding gives a warning (`Opened::warnings`: `…: units "…" kept as an attribute: …`).
Such an attribute is written back unchanged.
`DecodeOptions::decode_units = false` keeps every `units` attribute as text.

## Schemas

`annoray::schema::Schema` states what a dataset must hold: its variables and coordinates (dimensions, element types, units, sizes and attributes) and its attributes.
`check` returns a `SchemaError` that lists every problem found.
It reads only metadata.
Variables that the schema does not name are permitted unless the schema is `closed()`.

```rust
use annoray::dims::Length;
use annoray::schema::{Schema, Var};

let schema = Schema::new()
    .attr_eq("format", "prism-map")
    .attr_in("version", ["1", "2"])
    .coord("x", Var::of::<f64>(["x"]).dimension::<Length>())
    .var("intensity", Var::of::<f32>(["y", "x"]).unit("1"))
    .optional("mask", Var::of::<bool>(["y", "x"]));
schema.check(&ds)?;
```

`#[derive(Schema)]` states the same requirements for a struct whose fields borrow from the dataset.
The fields are `ArrayView`s of the values, whose element type and dimensionality are checked, `&VariableBase` for the unit with the values, attributes (`&str`, `String`, `f64`, `i64`), and `Option`s of these for what may be absent.
`view` checks the dataset, then borrows from it.
Lazy variables are read at that point, and only those that the struct names.

```rust
use annoray::dims::Length;
use annoray::ndarray::{ArrayView1, ArrayView2};

#[derive(annoray::schema::Schema)]
#[schema(attr_eq("format", "prism-map"), attr_in("version", "1", "2"))]
struct MapData<'a> {
    #[schema(coord, dims = ["x"], dimension = Length)]
    x: ArrayView1<'a, f64>,
    #[schema(dims = ["y", "x"], unit = "1")]
    intensity: ArrayView2<'a, f32>,
    #[schema(dims = ["y", "x"])]
    mask: Option<ArrayView2<'a, bool>>,
    #[schema(attr)]
    version: &'a str,
}

let map = MapData::view(&ds)?; // every problem at once, as `annoray::Error::Schema`
let first: f32 = map.intensity[[0, 0]];
let schema = MapData::schema(); // the same requirements as a `Schema`
```

## Files from Untrusted Sources

`OpenOptions::limits` holds a file to a `ReadLimits`.
The limits are the largest number of bytes of one read (a slice, a whole variable or one stored chunk), the total bytes of values that the file declares, the values and dimensions per variable, the number of variables, and the attributes per variable or group.
The metadata are checked before any values are read, and every later read is checked as well.
A breach gives `CoreError::Limit`, which `Error::core` finds inside the wrapping errors.
String, compound and variable-length variables of netCDF-4 are read while the file is opened, and one larger than `max_read_bytes` is skipped with a warning instead.
`ReadLimits::untrusted()` is intended for files from users or the network.

```rust
use annoray::CoreError;
use annoray::io::{OpenOptions, ReadLimits, open_dataset_with};

let opts = OpenOptions::default().limits(ReadLimits::untrusted().max_total_bytes(64 << 20));
match open_dataset_with(&path, &opts) {
    Ok(opened) => { /* … */ }
    Err(e) if matches!(e.core(), Some(CoreError::Limit { .. })) => { /* refuse the upload */ }
    Err(e) => return Err(e.into()),
}
```

The fuzz targets of the readers are in `fuzz/` (`cargo +nightly fuzz run read_bytes`).

## Errors

No function panics on invalid input, and every failure is returned as a `Result`.
Lints deny `unwrap`, `expect` and panicking indexing across the workspace.
Unchecked arithmetic gives a lint warning (`arithmetic_side_effects`).
