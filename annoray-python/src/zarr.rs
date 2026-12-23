//! Implements `Dataset.to_zarr`, which writes Zarr v2 and v3 directory stores as xarray does.
//! Stores are opened with `open_dataset`, which recognizes them.

use std::path::PathBuf;

use annoray::io::ToZarr;
use annoray::io::zarr::{ZarrFormat, ZarrOptions};
use pyo3::exceptions::{PyFileExistsError, PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::OrPy;
use crate::native::{PyDataset, dict_iter, xr_error};

/// Lists the encoding keys that `to_zarr` accepts.
/// The compressor is chosen for the whole store.
const ZARR_ENCODING_KEYS: &[&str] = &[
    "chunks",
    "dtype",
    "_FillValue",
    "missing_value",
    "scale_factor",
    "add_offset",
    "units",
    "calendar",
    "_Unsigned",
    // CF attributes naming other variables, moved to the encoding by
    // `decode_coords="all"` (written back as attributes).
    "bounds",
    "grid_mapping",
    "climatology",
    "geometry",
    "node_coordinates",
    "node_count",
    "part_node_count",
    "interior_ring",
    "cell_measures",
    "formula_terms",
];

#[pymethods]
impl PyDataset {
    /// Write the dataset as a Zarr store.
    /// `mode` is `"w-"`, the default of xarray, or `"w"`.
    /// Mode `"w-"` raises `FileExistsError` if the store exists, and mode `"w"` replaces the store.
    /// `zarr_format` is 2 or 3, and defaults to 3.
    /// The metadata is consolidated unless `consolidated=False`.
    /// `encoding` may set `chunks` per variable and the CF encoding keys that `to_netcdf` accepts.
    #[pyo3(signature = (store, mode=None, group=None, encoding=None, consolidated=None, zarr_format=None, **kwargs))]
    #[allow(clippy::too_many_arguments)]
    fn to_zarr(
        &self,
        py: Python<'_>,
        store: PathBuf,
        mode: Option<&str>,
        group: Option<&str>,
        encoding: Option<&Bound<'_, PyDict>>,
        consolidated: Option<bool>,
        zarr_format: Option<u8>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        if group.is_some() {
            return Err(PyNotImplementedError::new_err(
                "writing into a group of a store (write a DataTree instead)",
            ));
        }
        if let Some(k) = kwargs.and_then(|k| k.keys().iter().next()) {
            return Err(PyNotImplementedError::new_err(format!(
                "to_zarr option {k}"
            )));
        }
        match mode.unwrap_or("w-") {
            "w-" if store.exists() => {
                return Err(PyFileExistsError::new_err(format!(
                    "{} exists; pass mode=\"w\" to replace it",
                    store.display()
                )));
            }
            "w" | "w-" => {}
            other => {
                return Err(PyNotImplementedError::new_err(format!(
                    "mode={other:?} (appending and region writes are not supported)"
                )));
            }
        }
        let format = match zarr_format.unwrap_or(3) {
            2 => ZarrFormat::V2,
            3 => ZarrFormat::V3,
            other => return Err(PyValueError::new_err(format!("zarr_format={other}"))),
        };
        let opts = ZarrOptions::format(format).consolidated(consolidated.unwrap_or(true));
        // A view: the encoding given is applied without copying any data.
        let mut ds = self.inner.view();
        for (k, v) in dict_iter(encoding.map(|e| e.as_any()))? {
            let given = v.cast::<PyDict>()?;
            crate::raw::check_encoding(&k, given, ZARR_ENCODING_KEYS, None)?;
            // zarr's `chunks` is netCDF's `chunksizes`.
            let e = given.copy()?;
            if let Some(c) = e.get_item("chunks")? {
                e.set_item("chunksizes", c)?;
                e.del_item("chunks")?;
            }
            let enc = ds.encoding_of_mut(&k).py_err()?;
            crate::raw::update_encoding(enc, &e)?;
        }
        py.detach(|| ds.to_zarr_with(&store, &opts))
            .map_err(xr_error)
    }
}

#[pymethods]
impl crate::tree::PyDataTree {
    /// Write the subtree of this node as a Zarr store, with groups as subgroups.
    /// `mode`, `zarr_format` and `consolidated` have the meanings they have in `Dataset.to_zarr`.
    #[pyo3(signature = (store, mode=None, consolidated=None, zarr_format=None))]
    fn to_zarr(
        &self,
        py: Python<'_>,
        store: PathBuf,
        mode: Option<&str>,
        consolidated: Option<bool>,
        zarr_format: Option<u8>,
    ) -> PyResult<()> {
        match mode.unwrap_or("w-") {
            "w-" if store.exists() => {
                return Err(PyFileExistsError::new_err(format!(
                    "{} exists; pass mode=\"w\" to replace it",
                    store.display()
                )));
            }
            "w" | "w-" => {}
            other => {
                return Err(PyNotImplementedError::new_err(format!(
                    "mode={other:?} (appending is not supported)"
                )));
            }
        }
        let format = match zarr_format.unwrap_or(3) {
            2 => ZarrFormat::V2,
            3 => ZarrFormat::V3,
            other => return Err(PyValueError::new_err(format!("zarr_format={other}"))),
        };
        let opts = ZarrOptions::format(format).consolidated(consolidated.unwrap_or(true));
        let sub = self.subtree_copy(py)?;
        py.detach(|| sub.to_zarr_with(&store, &opts))
            .map_err(xr_error)
    }
}
