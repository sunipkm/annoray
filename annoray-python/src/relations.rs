//! Implements whole-object comparison (`equals`, `identical`, `broadcast_equals`).
//! It also implements broadcasting (`broadcast`, `broadcast_like`), `cov` and `corr`.

use annoray::{DataArray, Name};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::convert::OrPy;
use crate::native::{PyDataArray, PyDataset, new_da, reduce_dims};

fn names(exclude: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    Ok(reduce_dims(exclude)?
        .unwrap_or_default()
        .iter()
        .map(ToString::to_string)
        .collect())
}

#[pymethods]
impl PyDataArray {
    /// Test whether `other` has the same dimensions, coordinates and values.
    /// Units are converted, so 1 km equals 1000 m, and NaN equals NaN.
    /// Names and attributes are not compared.
    /// The result is `False` if `other` is not a `DataArray`.
    fn equals(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(o) = other.cast::<PyDataArray>() else {
            return Ok(false);
        };
        let o = o.borrow();
        let o = &o.inner;
        py.detach(|| self.inner.equals(o)).py_err()
    }

    /// Test `equals`, and also the units, name and attributes, those of the coordinates included.
    fn identical(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(o) = other.cast::<PyDataArray>() else {
            return Ok(false);
        };
        let o = o.borrow();
        let o = &o.inner;
        py.detach(|| self.inner.identical(o)).py_err()
    }

    /// Test `equals` after the two arrays are broadcast against each other.
    fn broadcast_equals(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(o) = other.cast::<PyDataArray>() else {
            return Ok(false);
        };
        let o = o.borrow();
        let o = &o.inner;
        py.detach(|| self.inner.broadcast_equals(o)).py_err()
    }

    /// Broadcast this array against `other`, aligned with it by an outer join.
    /// The missing dimensions are added first, with the lengths and coordinates of `other`.
    #[pyo3(signature = (other, exclude=None))]
    fn broadcast_like(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyDataArray>,
        exclude: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyDataArray>> {
        let ex = names(exclude)?;
        let refs: Vec<&str> = ex.iter().map(String::as_str).collect();
        let o = other.borrow();
        let o = &o.inner;
        new_da(
            py,
            py.detach(|| self.inner.broadcast_like(o, &refs)).py_err()?,
        )
    }
}

#[pymethods]
impl PyDataset {
    /// Test whether `other` has the same variables in any order.
    /// Each variable must have the same dimensions, coordinates and values.
    /// Units are converted, and NaN equals NaN.
    /// Attributes are not compared.
    fn equals(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(o) = other.cast::<PyDataset>() else {
            return Ok(false);
        };
        let o = o.borrow();
        let o = &o.inner;
        py.detach(|| self.inner.equals(o)).py_err()
    }

    /// Test `equals`, and also the units and the attributes, global and per variable.
    fn identical(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(o) = other.cast::<PyDataset>() else {
            return Ok(false);
        };
        let o = o.borrow();
        let o = &o.inner;
        py.detach(|| self.inner.identical(o)).py_err()
    }
}

/// Align data arrays by an outer join and broadcasts them against one another.
#[pyfunction]
#[pyo3(signature = (*args, exclude=None))]
pub(crate) fn broadcast<'py>(
    py: Python<'py>,
    args: Vec<Bound<'py, PyAny>>,
    exclude: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let held = args
        .iter()
        .map(|a| {
            a.cast::<PyDataArray>()
                .map(Bound::borrow)
                .map_err(|_| PyTypeError::new_err("broadcast takes DataArrays"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&DataArray> = held.iter().map(|a| &a.inner).collect();
    let ex = names(exclude)?;
    let ex: Vec<&str> = ex.iter().map(String::as_str).collect();
    let out = py.detach(|| annoray::broadcast(&refs, &ex)).py_err()?;
    let items = out
        .into_iter()
        .map(|a| new_da(py, a))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, items)
}

/// Compute the covariance of `da_a` and `da_b` over `dim`, which defaults to all dimensions.
/// The covariance is normalized by the number of valid pairs less `ddof`.
/// Units multiply.
#[pyfunction]
#[pyo3(signature = (da_a, da_b, dim=None, ddof=1))]
pub(crate) fn cov(
    py: Python<'_>,
    da_a: &Bound<'_, PyDataArray>,
    da_b: &Bound<'_, PyDataArray>,
    dim: Option<&Bound<'_, PyAny>>,
    ddof: usize,
) -> PyResult<Py<PyDataArray>> {
    let dims: Option<Vec<Name>> = reduce_dims(dim)?;
    let (a, b) = (da_a.borrow(), da_b.borrow());
    let (a, b) = (&a.inner, &b.inner);
    let out = py
        .detach(|| annoray::cov(a, b, dims.as_deref(), ddof))
        .py_err()?;
    new_da(py, out)
}

/// Compute the Pearson correlation of `da_a` and `da_b` over `dim`.
/// `dim` defaults to all dimensions.
#[pyfunction]
#[pyo3(signature = (da_a, da_b, dim=None))]
pub(crate) fn corr(
    py: Python<'_>,
    da_a: &Bound<'_, PyDataArray>,
    da_b: &Bound<'_, PyDataArray>,
    dim: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDataArray>> {
    let dims: Option<Vec<Name>> = reduce_dims(dim)?;
    let (a, b) = (da_a.borrow(), da_b.borrow());
    let (a, b) = (&a.inner, &b.inner);
    let out = py
        .detach(|| annoray::corr(a, b, dims.as_deref()))
        .py_err()?;
    new_da(py, out)
}

fn calendar_options(
    calendar: &str,
    align_on: Option<&str>,
    missing: Option<f64>,
    use_cftime: Option<bool>,
) -> PyResult<annoray::CalendarOptions> {
    let cal = calendar
        .parse::<annoray::units::Calendar>()
        .map_err(|e| crate::convert::unit_error(&e))?;
    let mut o = annoray::CalendarOptions::new(cal);
    match align_on {
        None => {}
        Some("date") => o = o.align_on(annoray::AlignOn::Date),
        Some("year") => o = o.align_on(annoray::AlignOn::Year),
        Some(other) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "align_on must be \"date\" or \"year\", not {other:?} (\"random\" is not supported)"
            )));
        }
    }
    if let Some(m) = missing {
        o = o.missing(m);
    }
    if let Some(u) = use_cftime {
        o = o.use_cftime(u);
    }
    Ok(o)
}

#[pymethods]
impl PyDataArray {
    /// Convert the time coordinate of the data to another CF calendar.
    /// Dates that do not exist in the target calendar are dropped.
    /// A conversion to or from `360_day` requires `align_on="date"` or `align_on="year"`.
    /// `missing` fills the gaps of a regular axis.
    #[pyo3(signature = (calendar, dim="time", align_on=None, missing=None, use_cftime=None))]
    fn convert_calendar(
        &self,
        py: Python<'_>,
        calendar: &str,
        dim: &str,
        align_on: Option<&str>,
        missing: Option<f64>,
        use_cftime: Option<bool>,
    ) -> PyResult<Py<PyDataArray>> {
        let o = calendar_options(calendar, align_on, missing, use_cftime)?;
        new_da(
            py,
            py.detach(|| self.inner.convert_calendar(dim, &o))
                .py_err()?,
        )
    }
}

#[pymethods]
impl PyDataset {
    /// Convert every variable along the time dimension to another CF calendar.
    /// The rules are those of `DataArray.convert_calendar`.
    #[pyo3(signature = (calendar, dim="time", align_on=None, missing=None, use_cftime=None))]
    fn convert_calendar(
        &self,
        py: Python<'_>,
        calendar: &str,
        dim: &str,
        align_on: Option<&str>,
        missing: Option<f64>,
        use_cftime: Option<bool>,
    ) -> PyResult<Py<PyDataset>> {
        let o = calendar_options(calendar, align_on, missing, use_cftime)?;
        crate::native::new_ds(
            py,
            py.detach(|| self.inner.convert_calendar(dim, &o))
                .py_err()?,
        )
    }
}
