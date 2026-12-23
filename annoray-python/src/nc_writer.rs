//! Implements `annoray.NetcdfWriter`, which writes into netCDF-4 files in place.
//! It streams a new file from a template, appends along an unlimited dimension and writes regions.

use std::path::PathBuf;
use std::sync::Mutex;

use annoray::Name;
use annoray::io::{NetcdfWriter, WriteOptions};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice};

use crate::convert::OrPy;
use crate::native::{PyDataset, dict_iter, new_ds, xr_error};

/// Holds a netCDF-4 file open for writing in place.
///
/// `NetcdfWriter.create(path, template)` creates a new file with the structure of the template.
/// The structure comprises its dimensions, variables, attributes and encodings.
/// The method also writes the coordinates of the template.
/// The data variables of the new file read as fill values until they are written.
/// `NetcdfWriter(path)` opens an existing file.
/// `write(ds, region=...)` writes values into a part of the file.
/// `append(ds, dim)` extends the file along an unlimited dimension.
/// `dataset()` returns the file in its present state, opened lazily.
/// Values are encoded with the encoding that the file holds for each variable.
/// Changes are buffered until `flush()`, `dataset()` or `close()`, or until a `with` block exits.
#[pyclass(name = "NetcdfWriter", module = "annoray")]
pub(crate) struct PyNetcdfWriter {
    inner: Mutex<Option<NetcdfWriter>>,
}

impl PyNetcdfWriter {
    fn with<T>(
        &self,
        f: impl FnOnce(&mut NetcdfWriter) -> Result<T, annoray::Error>,
    ) -> PyResult<T> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("the writer failed in another thread"))?;
        let w = guard
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("the writer is closed"))?;
        f(w).map_err(xr_error)
    }
}

/// Read `region`, which maps each dimension to a start.
/// A start is an int, or a slice whose start is used and whose length must match the data.
fn region_of(
    region: Option<&Bound<'_, PyDict>>,
    ds: &annoray::Dataset,
) -> PyResult<Vec<(Name, usize)>> {
    let sizes = ds.sizes();
    let mut out = Vec::new();
    for (dim, v) in dict_iter(region.map(|r| r.as_any()))? {
        let len = sizes.get(dim.as_str()).copied().ok_or_else(|| {
            PyValueError::new_err(format!("region dimension {dim:?} is not in the data"))
        })?;
        let start = if let Ok(s) = v.cast::<PySlice>() {
            let start: Option<usize> = s.getattr("start")?.extract()?;
            let stop: Option<usize> = s.getattr("stop")?.extract()?;
            let start = start.unwrap_or(0);
            if let Some(stop) = stop
                && stop.checked_sub(start) != Some(len)
            {
                return Err(PyValueError::new_err(format!(
                    "region {dim:?}: {start}:{stop} for data of length {len}"
                )));
            }
            start
        } else {
            v.extract()?
        };
        out.push((Name::from(dim.as_str()), start));
    }
    Ok(out)
}

#[pymethods]
impl PyNetcdfWriter {
    /// Open an existing netCDF-4 file for writing in place.
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let w = py.detach(|| NetcdfWriter::open(&path)).map_err(xr_error)?;
        Ok(Self {
            inner: Mutex::new(Some(w)),
        })
    }

    /// Create a new netCDF-4 file from `template`, as the class documentation describes.
    /// `encoding` and `unlimited_dims` have the meanings they have in `to_netcdf`.
    #[staticmethod]
    #[pyo3(signature = (path, template, *, format="NETCDF4", encoding=None, unlimited_dims=None))]
    fn create(
        py: Python<'_>,
        path: PathBuf,
        template: &Bound<'_, PyDataset>,
        format: &str,
        encoding: Option<&Bound<'_, PyDict>>,
        unlimited_dims: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let opts = WriteOptions::format(crate::raw::format_from_name(format)?);
        let this = template.borrow();
        let mut ds = this.inner.view();
        if let Some(u) = unlimited_dims {
            ds.encoding_mut().unlimited_dims = u.into_iter().map(Into::into).collect();
        }
        for (k, v) in dict_iter(encoding.map(|e| e.as_any()))? {
            let given = v.cast::<PyDict>()?;
            crate::raw::check_encoding(
                &k,
                given,
                crate::raw::NETCDF_ENCODING_KEYS,
                Some(opts.format),
            )?;
            let enc = ds.encoding_of_mut(&k).py_err()?;
            crate::raw::update_encoding(enc, given)?;
        }
        let w = py
            .detach(|| NetcdfWriter::create(&path, &ds, &opts))
            .map_err(xr_error)?;
        Ok(Self {
            inner: Mutex::new(Some(w)),
        })
    }

    /// Write `ds` into the file.
    /// Along each dimension of `region`, writing starts at the start that `region` gives.
    /// `region` maps each dimension to a start, an int or a slice.
    /// Along the other dimensions, writing starts at 0.
    /// Coordinates that lie along no dimension of `region` are not written.
    #[pyo3(signature = (ds, region=None))]
    fn write(
        &self,
        py: Python<'_>,
        ds: &Bound<'_, PyDataset>,
        region: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let ds = ds.borrow();
        let region = region_of(region, &ds.inner)?;
        let data = &ds.inner;
        py.detach(|| self.with(|w| w.write(data, &region)))
    }

    /// Append `ds` along the unlimited dimension `dim`.
    /// `ds` must hold every variable of the file that lies along `dim`.
    fn append(&self, py: Python<'_>, ds: &Bound<'_, PyDataset>, dim: &str) -> PyResult<()> {
        let ds = ds.borrow();
        let data = &ds.inner;
        py.detach(|| self.with(|w| w.append(data, dim)))
    }

    /// Return the current length of a dimension.
    fn dim_len(&self, dim: &str) -> PyResult<usize> {
        self.with(|w| w.dim_len(dim))
    }

    /// Return the file in its present state, opened lazily.
    /// The buffered changes are written first.
    fn dataset(&self, py: Python<'_>) -> PyResult<Py<PyDataset>> {
        let ds = py.detach(|| self.with(NetcdfWriter::dataset))?;
        new_ds(py, ds)
    }

    /// Write the buffered changes.
    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.with(NetcdfWriter::flush))
    }

    /// Write the buffered changes and closes the file.
    /// Further calls raise `ValueError`.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let taken = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("the writer failed in another thread"))?
            .take();
        match taken {
            Some(w) => py.detach(|| w.close()).map_err(xr_error),
            None => Ok(()),
        }
    }

    /// Whether `close()` has run.
    #[getter]
    fn closed(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("the writer failed in another thread"))?
            .is_none())
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }
}
