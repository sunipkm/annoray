# annoray-pyo3

This document is intended for authors of PyO3 extension modules that exchange [annoray](https://docs.rs/annoray) values with the `annoray` Python package.

An extension that holds annoray arrays and quantities in Rust takes and returns `annoray.Unit`, `annoray.Quantity`, `annoray.DataArray`, `annoray.Dataset` and `annoray.DataTree`.
It does so through the boundary types `ArUnit`, `ArQuantity`, `ArDataArray`, `ArDataset` and `ArDataTree`, which implement the PyO3 traits `FromPyObject` and `IntoPyObject`.
The objects are those of the imported package: `isinstance(x, annoray.DataArray)` holds, and the operations of annoray accept them.

```rust,ignore
use annoray_pyo3::annoray::units::dims::{Length, Time, Velocity};
use annoray_pyo3::{ArDataArray, ArQuantity, ArUnit, unit_error};
use pyo3::prelude::*;

/// `da` converted to `unit` (an `annoray.Unit` or a unit string) in Rust.
#[pyfunction]
fn convert(py: Python<'_>, da: ArDataArray, unit: ArUnit) -> PyResult<ArDataArray> {
    let out = da.0.to_unit(&unit.0).map_err(|e| unit_error(py, e))?;
    Ok(ArDataArray(out))
}

/// The time to cover `distance` at `speed`, dimensions checked by the compiler.
#[pyfunction]
fn travel_time(
    py: Python<'_>,
    distance: ArQuantity<Length>,
    speed: ArQuantity<Velocity>,
) -> PyResult<ArQuantity<Time>> {
    let time = (&distance.0 / &speed.0).map_err(|e| unit_error(py, e))?;
    Ok(ArQuantity(time))
}
```

- **Completeness:** Every part of a value crosses the boundary: dimensions, coordinates with their units, attributes, names, time zones and every element type.
  The element types comprise floats, complex numbers, integers, booleans, text, date-times, durations, and CF dates in any calendar to the nanosecond.
- **Copies:** Values cross as NumPy arrays.
  The receiving side reads their numbers, date-times and durations in place, and keeps the array alive.
  Memory never changes owner, because each extension has its own allocator.
  Writing to such a value in Rust copies it first.
  The crate documentation lists the copies made in each direction.
- **Compatibility check:** The first conversion checks that the installed `annoray` package is compatible with this crate, in its release and its exchange protocol.
  It raises `ImportError` if the package is not compatible.
- **Linking:** An extension uses the PyO3 and NumPy versions with which the annoray package is built, which are re-exported as `annoray_pyo3::pyo3` and `annoray_pyo3::numpy`.
  The extension sets the PyO3 features (`abi3-*`, `extension-module`).
  The crate defines neither a module nor an allocator.
