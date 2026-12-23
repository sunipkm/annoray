//! This crate is the extension module `annoray._annoray`, the Rust side of the Python package.
//!
//! Its principal modules are listed below.
//!
//! - [`native`] defines the unit-aware `DataArray` and `Dataset`, backed by the `annoray` crate.
//! - [`tree`] defines `DataTree`, a tree of datasets (netCDF-4 groups).
//! - [`units`] defines `Unit` and `Quantity`, which expose the Rust units library to Python.
//! - [`raw`] provides raw file access and writing for the xarray engine `engine="annoray"`.
//! - [`convert`] converts values, labels, indexers and errors between Python and Rust.
//! - [`interop`] implements the exchange format of the `annoray-pyo3` crate for other extensions.

#![deny(missing_docs)]
// The crate is not published: its documentation describes its private modules.
#![allow(rustdoc::private_intra_doc_links)]

mod alloc;
mod calculus;
mod compare;
mod convert;
mod dataset_ops;
mod elementwise;
mod fill;
mod forward;
mod interop;
mod math;
mod mutate;
mod native;
mod nc_writer;
mod raw;
mod relations;
mod reshape;
mod rolling_exp;
mod schema;
mod stack;
mod stats;
mod tree;
mod units;
mod utility;
mod zarr;

use pyo3::prelude::*;

#[global_allocator]
static ALLOCATOR: alloc::Allocator = alloc::Allocator;

/// Define the extension module `annoray._annoray`.
#[pymodule]
fn _annoray(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<raw::RawGroup>()?;
    m.add_function(wrap_pyfunction!(raw::write, m)?)?;
    m.add_function(wrap_pyfunction!(raw::check_encoding_py, m)?)?;
    m.add_class::<native::LentBuffer>()?;
    m.add_class::<native::PyDataArray>()?;
    m.add_class::<native::PyDataset>()?;
    m.add_class::<nc_writer::PyNetcdfWriter>()?;
    m.add_class::<native::PyGroupBy>()?;
    m.add_class::<native::PyRolling>()?;
    m.add_class::<rolling_exp::PyRollingExp>()?;
    m.add_class::<stats::PyWeighted>()?;
    m.add_class::<stats::PyCoarsen>()?;
    m.add_class::<native::PyDt>()?;
    m.add_class::<tree::PyDataTree>()?;
    m.add_class::<tree::TreeRoot>()?;
    m.add_class::<units::PyDimension>()?;
    m.add_class::<units::PyUnit>()?;
    m.add_class::<units::PyQuantity>()?;
    m.add_function(wrap_pyfunction!(tree::open_datatree, m)?)?;
    m.add_function(wrap_pyfunction!(native::open_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(native::open_mfdataset, m)?)?;
    m.add_function(wrap_pyfunction!(native::decode_cf, m)?)?;
    m.add_function(wrap_pyfunction!(native::concat, m)?)?;
    m.add_function(wrap_pyfunction!(native::date_range, m)?)?;
    m.add_function(wrap_pyfunction!(native::_date_range_in, m)?)?;
    m.add_function(wrap_pyfunction!(native::merge, m)?)?;
    m.add_function(wrap_pyfunction!(native::combine_by_coords, m)?)?;
    m.add_function(wrap_pyfunction!(native::align, m)?)?;
    m.add_function(wrap_pyfunction!(native::from_xarray, m)?)?;
    m.add_function(wrap_pyfunction!(native::set_stream_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(native::stream_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(units::define_unit, m)?)?;
    m.add_function(wrap_pyfunction!(units::set_intern_cap, m)?)?;
    m.add_function(wrap_pyfunction!(units::intern_cap, m)?)?;
    m.add_function(wrap_pyfunction!(units::interned, m)?)?;
    m.add_function(wrap_pyfunction!(calculus::polyval, m)?)?;
    m.add_function(wrap_pyfunction!(elementwise::dot, m)?)?;
    m.add_function(wrap_pyfunction!(utility::where_, m)?)?;
    m.add_function(wrap_pyfunction!(relations::broadcast, m)?)?;
    m.add_function(wrap_pyfunction!(relations::cov, m)?)?;
    m.add_function(wrap_pyfunction!(relations::corr, m)?)?;
    m.add_function(wrap_pyfunction!(utility::full_like, m)?)?;
    // The exchange format of `annoray-pyo3` (other extension modules' annoray values).
    m.add_function(wrap_pyfunction!(interop::_interop_protocol, m)?)?;
    m.add_function(wrap_pyfunction!(interop::_array_from_parts, m)?)?;
    m.add_function(wrap_pyfunction!(interop::_array_to_parts, m)?)?;
    m.add_function(wrap_pyfunction!(interop::_dataset_from_parts, m)?)?;
    m.add_function(wrap_pyfunction!(interop::_dataset_to_parts, m)?)?;
    m.add_function(wrap_pyfunction!(interop::_tree_from_parts, m)?)?;
    m.add_function(wrap_pyfunction!(interop::_tree_to_parts, m)?)?;
    m.add("UnitError", m.py().get_type::<convert::UnitError>())?;
    m.add("SchemaError", m.py().get_type::<schema::SchemaError>())?;
    m.add_class::<schema::PySchema>()?;
    m.add(
        "ReadLimitError",
        m.py().get_type::<convert::ReadLimitError>(),
    )?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
