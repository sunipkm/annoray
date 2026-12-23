//! Implements the exchange format of the `annoray-pyo3` crate on the side of `annoray._annoray`.
//! The code is the same as that of the other extension modules, applied to annoray's own objects.
//!
//! Values cross as NumPy arrays.
//! A data array or dataset lends its values as read-only views without a copy where it can.
//! Values passed into annoray are read in place when they are aligned NumPy arrays of numbers,
//! date-times or durations, and are copied otherwise.

use pyo3::prelude::*;
use pyo3::types::PyDict;

use annoray::Variable;
use annoray_pyo3::parts;

use crate::native::{PyDataArray, PyDataset, new_da, new_ds, values_of};
use crate::tree::{PyDataTree, new_root};

/// Return views of the values of a variable, without a copy.
/// Only values in memory that are numeric, date-times or durations have views.
fn lend<'py>(py: Python<'py>, var: &Variable) -> PyResult<Option<Bound<'py, PyAny>>> {
    if var.is_lazy() || !parts::lends(var.dtype()) {
        return Ok(None);
    }
    values_of(py, var).map(Some)
}

/// Return the version of the exchange format (see `annoray-pyo3`).
#[pyfunction]
pub(crate) fn _interop_protocol() -> u32 {
    annoray_pyo3::PROTOCOL
}

/// Build a `DataArray` from its parts, reading numeric values in place where it can.
#[pyfunction]
pub(crate) fn _array_from_parts(
    py: Python<'_>,
    parts: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDataArray>> {
    new_da(py, parts::dataarray_from_parts(parts)?)
}

/// Return the parts of a `DataArray`, lending the values where it can.
#[pyfunction]
pub(crate) fn _array_to_parts<'py>(da: &Bound<'py, PyDataArray>) -> PyResult<Bound<'py, PyDict>> {
    let py = da.py();
    parts::dataarray_to_parts(py, &da.borrow().inner, &|v| lend(py, v))
}

/// Build a `Dataset` from its parts, reading numeric values in place where it can.
#[pyfunction]
pub(crate) fn _dataset_from_parts(
    py: Python<'_>,
    parts: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDataset>> {
    new_ds(py, parts::dataset_from_parts(parts)?)
}

/// Return the parts of a `Dataset`, lending the values where it can.
#[pyfunction]
pub(crate) fn _dataset_to_parts<'py>(ds: &Bound<'py, PyDataset>) -> PyResult<Bound<'py, PyDict>> {
    let py = ds.py();
    parts::dataset_to_parts(py, &ds.borrow().inner, &|v| lend(py, v))
}

/// Build a `DataTree` from its parts, reading numeric values in place where it can.
#[pyfunction]
pub(crate) fn _tree_from_parts(
    py: Python<'_>,
    parts: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDataTree>> {
    let (tree, name) = parts::tree_from_parts(parts)?;
    new_root(py, tree, name)
}

/// Return the parts of the subtree at a `DataTree` node.
/// The values are copied, because trees do not lend them.
#[pyfunction]
pub(crate) fn _tree_to_parts<'py>(node: &Bound<'py, PyDataTree>) -> PyResult<Bound<'py, PyDict>> {
    let py = node.py();
    let name: Option<String> = node.getattr("name")?.extract()?;
    let tree = node.borrow().subtree_copy(py)?;
    parts::tree_into_parts(py, tree, name.as_deref())
}
