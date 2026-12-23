//! This crate exchanges annoray values with the `annoray` Python package from another PyO3
//! extension module.
//!
//! An extension that holds [`annoray`] arrays and [`annoray::units`] quantities in Rust takes
//! and returns `annoray.Unit`, `annoray.Quantity`, `annoray.DataArray`, `annoray.Dataset` and
//! `annoray.DataTree` objects through the boundary types of this crate.
//! These types implement the PyO3 traits `FromPyObject` and `IntoPyObject`:
//!
//! - [`ArUnit`] carries a [`Unit`](annoray::Unit) as an `annoray.Unit`, and from Python also
//!   accepts a unit string.
//! - [`ArQuantity`] carries a [`Quantity<K, T>`](annoray::units::Quantity) as an
//!   `annoray.Quantity`, and from Python also accepts a unit string.
//! - [`ArDataArray`] carries a [`DataArray`](annoray::DataArray) as an `annoray.DataArray`.
//!   [`ArDataArrayRef`] reads the values of an `annoray.DataArray` in place.
//! - [`ArDataset`] carries a [`Dataset`](annoray::Dataset) as an `annoray.Dataset`.
//! - [`ArDataTree`] carries a [`DataTree`](annoray::DataTree) as an `annoray.DataTree`.
//!
//! A downstream `#[pyfunction]` takes and returns them directly.
//! The following example is that of `tests/ext`, which the tests build and run:
//!
//! ```ignore
//! use annoray_pyo3::annoray::units::dims::{Length, Time, Velocity};
//! use annoray_pyo3::{ArDataArray, ArQuantity, ArUnit, unit_error};
//! use pyo3::prelude::*;
//!
//! /// `da` converted to `unit` (an `annoray.Unit` or a unit string) in Rust.
//! #[pyfunction]
//! fn convert(py: Python<'_>, da: ArDataArray, unit: ArUnit) -> PyResult<ArDataArray> {
//!     let out = da.0.to_unit(&unit.0).map_err(|e| unit_error(py, e))?;
//!     Ok(ArDataArray(out))
//! }
//!
//! /// The time to cover `distance` at `speed`: `travel_time(Quantity(10, "km"), "km/h")`.
//! #[pyfunction]
//! fn travel_time(
//!     py: Python<'_>,
//!     distance: ArQuantity<Length>,  // a length, or TypeError / UnitError
//!     speed: ArQuantity<Velocity>,
//! ) -> PyResult<ArQuantity<Time>> {
//!     let time = (&distance.0 / &speed.0).map_err(|e| unit_error(py, e))?;
//!     Ok(ArQuantity(time))  // an annoray.Quantity
//! }
//! ```
//!
//! # The Objects Belong to the `annoray` Package
//!
//! PyO3 creates each `#[pyclass]` separately in every extension module that links it.
//! An extension therefore cannot use the classes of `annoray` as Rust types, because its copies
//! would not be the classes that `import annoray` loads: `isinstance` would fail, and annoray
//! would reject them.
//! This crate therefore builds and reads objects only through the imported `annoray` package.
//! Values cross as NumPy arrays and plain Python data (the [`parts`] format), and
//! `annoray._annoray` builds its own objects from them, with the same code as this crate.
//!
//! The first conversion imports `annoray` and checks that it is compatible with this crate: the
//! same release under the caret rule of Cargo, and the same exchange [`PROTOCOL`].
//! It raises `ImportError` otherwise.
//! The function [`annoray_module`] runs the check explicitly, for example when the extension
//! module is imported.
//!
//! # Copies
//!
//! Each extension module has its own memory allocator, so memory cannot change owner between
//! two extension modules.
//! A change of owner is not required: a value of numbers reads the NumPy array that crossed in
//! place, and keeps it alive, together with the memory that the allocating module frees.
//! Writing to such a value in Rust first copies it.
//!
//! The values are copied as follows:
//!
//! - From Rust to Python by value ([`ArDataArray`], [`ArDataset`], [`ArDataTree`]), numbers move
//!   into NumPy without a copy, and annoray reads them in place.
//!   Values that Rust reads in place from a NumPy array take one copy.
//! - From Rust to Python by reference (`&ArDataArray`, `&ArDataset`), the values take one copy.
//! - From Python to Rust ([`ArDataArray`], [`ArDataset`], [`ArDataArrayRef`]), numbers,
//!   date-times and durations are read in place without a copy, because annoray lends read-only
//!   NumPy views.
//! - From Python to Rust ([`ArDataTree`]), the values take one copy, because trees do not lend
//!   their values.
//!
//! Units defined at run time ([`define_unit`](annoray::units::define_unit)) belong to one
//! extension module.
//! A unit that crosses must be defined on both sides, or the crossing is an error.
//!
//! Date-times and durations take one copy from Rust to Python, from the `Instant` and
//! `Duration` types of annoray to the layout of NumPy.
//! Text and CF dates are converted element by element.
//! Values read lazily from a file are read when converted.
//! Encodings, which describe how values are stored on disk, do not cross.
//!
//! # Linking
//!
//! The extension module chooses the features of PyO3 (`abi3-*`, `extension-module`) and of
//! annoray.
//! This crate enables none of them, and defines no module or allocator.
//! It requires the versions of PyO3 and of the NumPy bindings with which the Python package of
//! annoray is built, which are re-exported here as [`pyo3`] and [`numpy`].
//! The reason is that an extension links only one PyO3.

pub mod compat;
pub mod convert;
mod data;
pub mod parts;
mod units;

pub use compat::{PROTOCOL, VERSION, annoray_module, compatible};
pub use data::{ArDataArray, ArDataArrayRef, ArDataTree, ArDataset, ArVariableRef};
pub use units::{ArQuantity, ArUnit, Magnitude, unit_error, value_error};

/// The annoray crate whose values this crate exchanges.
pub use annoray;
/// The NumPy bindings that this crate uses.
pub use numpy;
/// The PyO3 crate that this crate uses.
pub use pyo3;
