//! Implements the convenience methods of the `DataArray` and `Dataset` of xarray.
//! They are `copy`, `astype`, `assign_attrs`, `pipe`, `.loc` and the dataset renames.
//! They also include the Python scalars (`float(da)`, `da.item()`) and `expand_dims`.
//! The dataset mapping methods are `items`, `values` and `get`.
//! The module functions are `where` and `full_like`.
//! `zeros_like` and `ones_like` are written in Python on top of `full_like`.

use annoray::units::{Quantity, Unit, UnitKind};
use annoray::{DType, DataArray, Dataset, Name, Variable};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::convert::{OrPy, UnitError, parse_unit, quantity_parts};
use crate::native::{
    PyDataArray, PyDataset, dict_iter, merge_kwargs, new_child_da, new_da, new_ds, operand,
    variable_from_py,
};
use crate::units::PyQuantity;

/// Convert a NumPy dtype (`"float32"`, `np.int16`, `int`, …) into an annoray `DType`.
pub(crate) fn dtype_arg(py: Python<'_>, d: &Bound<'_, PyAny>) -> PyResult<DType> {
    let name: String = py
        .import("numpy")?
        .getattr("dtype")?
        .call1((d,))?
        .getattr("name")?
        .extract()?;
    crate::raw::dtype_from_name(&name)
        .ok_or_else(|| PyTypeError::new_err(format!("dtype {name} is not supported")))
}

/// Read names given as one string or a sequence of strings.
fn names_arg(names: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    match names.extract::<String>() {
        Ok(n) => Ok(vec![n]),
        Err(_) => names.extract(),
    }
}

/// Read `old → new` pairs from a mapping and keyword arguments.
fn pairs_arg(
    mapping: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<(String, String)>> {
    merge_kwargs(mapping, kwargs)?
        .into_iter()
        .map(|(k, v)| Ok((k, v.extract()?)))
        .collect()
}

fn as_refs(pairs: &[(String, String)]) -> Vec<(&str, &str)> {
    pairs
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect()
}

/// Call `func(obj, *args, **kwargs)`, as the `pipe` of xarray does.
/// If `func` is a `(callable, "keyword")` pair, the call passes `obj` as that keyword:
/// `callable(*args, keyword=obj, **kwargs)`.
fn pipe_call<'py>(
    obj: &Bound<'py, PyAny>,
    func: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = obj.py();
    if let Ok(t) = func.cast::<PyTuple>() {
        let (f, target): (Bound<'_, PyAny>, String) = t.extract()?;
        let kw = match kwargs {
            Some(k) => k.copy()?,
            None => PyDict::new(py),
        };
        if kw.contains(&target)? {
            return Err(PyValueError::new_err(format!(
                "{target} is both the pipe target and a keyword argument"
            )));
        }
        kw.set_item(target, obj)?;
        return f.call(args, Some(&kw));
    }
    let mut all = vec![obj.clone()];
    all.extend(args.iter());
    func.call(PyTuple::new(py, all)?, kwargs)
}

/// Describes one new dimension of `expand_dims`: its name, and either a size or labels.
struct NewDim<'py> {
    name: String,
    size: usize,
    labels: Option<Bound<'py, PyAny>>,
}

/// Read the dimensions of `expand_dims(dim, **dim_kwargs)`.
/// They are a name, several names, or a mapping to sizes or labels.
fn new_dims<'py>(
    dim: Option<&Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Vec<NewDim<'py>>> {
    let entry = |name: String, v: Option<Bound<'py, PyAny>>| -> PyResult<NewDim<'py>> {
        match v {
            None => Ok(NewDim {
                name,
                size: 1,
                labels: None,
            }),
            Some(v) => match v.extract::<usize>() {
                Ok(n) => Ok(NewDim {
                    name,
                    size: n,
                    labels: None,
                }),
                Err(_) => Ok(NewDim {
                    name,
                    size: v.len()?,
                    labels: Some(v),
                }),
            },
        }
    };
    let mut out = Vec::new();
    match dim {
        None => {}
        Some(d) if d.is_none() => {}
        Some(d) if d.is_instance_of::<PyDict>() => {
            for (k, v) in dict_iter(Some(d))? {
                out.push(entry(k, Some(v))?);
            }
        }
        Some(d) => {
            for n in names_arg(d)? {
                out.push(entry(n, None)?);
            }
        }
    }
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            out.push(entry(k.extract()?, Some(v))?);
        }
    }
    Ok(out)
}

/// Declares what `expand_dims` requires of a data array or dataset.
pub(crate) trait Expand: Sized {
    fn expand(&self, dim: &str, axis: isize) -> annoray::Result<Self>;
    fn repeat(&self, dim: &str, n: usize) -> annoray::Result<Self>;
    fn labelled(self, dim: &str, coord: Variable) -> annoray::Result<Self>;
}

fn zeros(n: usize) -> Vec<isize> {
    vec![0; n]
}

impl Expand for DataArray {
    fn expand(&self, dim: &str, axis: isize) -> annoray::Result<Self> {
        self.expand_dims(dim, axis)
    }
    fn repeat(&self, dim: &str, n: usize) -> annoray::Result<Self> {
        self.take(dim, &zeros(n))
    }
    fn labelled(self, dim: &str, coord: Variable) -> annoray::Result<Self> {
        self.with_coord(dim, coord)
    }
}

impl Expand for Dataset {
    fn expand(&self, dim: &str, axis: isize) -> annoray::Result<Self> {
        self.expand_dims(dim, axis)
    }
    fn repeat(&self, dim: &str, n: usize) -> annoray::Result<Self> {
        self.take(dim, &zeros(n))
    }
    fn labelled(mut self, dim: &str, coord: Variable) -> annoray::Result<Self> {
        if self.coords().contains_key(dim) {
            self.remove(dim)?;
        }
        self.add_coord(dim, coord)?;
        Ok(self)
    }
}

/// Implement the `expand_dims` of xarray.
/// Each new dimension is inserted at its `axis`, which defaults to 0.
/// The dimensions are inserted in order, so `["a", "b"]` gives `("a", "b", …)`.
/// Each is repeated to its size, and labelled if labels are given.
pub(crate) fn do_expand<T: Expand + Clone>(
    py: Python<'_>,
    obj: &T,
    dim: Option<&Bound<'_, PyAny>>,
    axis: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<T> {
    let dims = new_dims(dim, kwargs)?;
    let axes: Vec<isize> = match axis {
        None => (0..dims.len())
            .map(|i| isize::try_from(i).unwrap_or(isize::MAX))
            .collect(),
        Some(a) if a.is_none() => (0..dims.len())
            .map(|i| isize::try_from(i).unwrap_or(isize::MAX))
            .collect(),
        Some(a) => match a.extract::<isize>() {
            Ok(i) => vec![i],
            Err(_) => a.extract()?,
        },
    };
    if axes.len() != dims.len() {
        return Err(PyValueError::new_err(
            "expand_dims: give one axis per new dimension",
        ));
    }
    let mut out = obj.clone();
    for (d, ax) in dims.iter().zip(axes) {
        out = out.expand(&d.name, ax).py_err()?;
        if d.size != 1 {
            out = out.repeat(&d.name, d.size).py_err()?;
        }
        if let Some(labels) = &d.labels {
            let dims_t = PyTuple::new(py, [d.name.as_str()])?;
            let coord = variable_from_py(py, Some(&dims_t.into_any()), labels, None, None)?;
            out = out.labelled(&d.name, coord).py_err()?;
        }
    }
    Ok(out)
}

/// Holds a scalar `other` of `where`: a number or a quantity.
pub(crate) enum WhereOther {
    Number(f64),
    Quantity(Quantity),
}

impl WhereOther {
    /// Read `o` as a scalar `other`, or returns `None` if it is not a number or quantity.
    fn parse(o: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        if let Ok(q) = o.cast::<PyQuantity>() {
            // A complex quantity takes the general path (an array operand).
            return Ok(match &q.get().inner {
                crate::units::Q::Real(q) => Some(Self::Quantity(*q)),
                crate::units::Q::Complex(_) => None,
            });
        }
        if let Some((m, u)) = quantity_parts(o)? {
            return Ok(match m.extract::<f64>() {
                Ok(v) => Some(Self::Quantity(Quantity::new(v, parse_unit(&u)?).py_err()?)),
                Err(_) => None,
            });
        }
        if o.is_instance_of::<pyo3::types::PyBool>() {
            return Ok(None);
        }
        Ok(o.extract::<f64>().ok().map(Self::Number))
    }

    /// Read `o` as a scalar `other`.
    /// It serves a `Dataset`, for which nothing else is accepted.
    pub(crate) fn from_py(o: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::parse(o)?.ok_or_else(|| PyTypeError::new_err("other must be a number or a quantity"))
    }

    /// Return the value in `unit`.
    /// A quantity is converted.
    /// Beside data with a unit, a bare number is accepted only when it is NaN.
    /// A bare 0 is also accepted in a ratio-scale or logarithmic unit.
    fn value_in(&self, unit: Option<&Unit>) -> annoray::Result<f64> {
        match (self, unit) {
            (Self::Quantity(q), Some(u)) => Ok(q.to(u.clone())?.value()),
            (Self::Quantity(q), None) => Ok(q.as_number()?),
            (Self::Number(v), None) => Ok(*v),
            (Self::Number(v), Some(u)) => {
                let zero_ok = matches!(u.kind(), UnitKind::Linear | UnitKind::Log(_));
                if v.is_nan() || (zero_ok && *v == 0.0) {
                    Ok(*v)
                } else {
                    Err(annoray::CoreError::Unit(
                        annoray::units::UnitError::Incompatible {
                            lhs: u.to_string(),
                            rhs: Unit::one().to_string(),
                        },
                    ))
                }
            }
        }
    }

    /// Compute `v.where(c, self)`.
    pub(crate) fn apply(&self, v: &DataArray, c: &DataArray) -> annoray::Result<DataArray> {
        v.where_or(c, self.value_in(v.unit())?)
    }
}

/// Return `cond`, or `cond(obj)` when `cond` is callable, as xarray accepts both.
fn condition<'py>(
    obj: &Bound<'py, PyAny>,
    cond: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if cond.is_callable() && !cond.is_instance_of::<PyDataArray>() {
        cond.call1((obj,))
    } else {
        Ok(cond.clone())
    }
}

/// Build a variable that replaces the values of `like` with `data`.
/// It keeps the dimensions, attributes and encoding of `like`, and its unit unless `data` has one.
fn replaced_data(py: Python<'_>, like: &Variable, data: &Bound<'_, PyAny>) -> PyResult<Variable> {
    let dims = PyTuple::new(py, like.dims().iter().map(Name::as_str))?;
    let unit = match quantity_parts(data)? {
        Some(_) => None,
        None => like.unit().map(ToString::to_string),
    };
    let mut v = variable_from_py(py, Some(&dims.into_any()), data, None, unit.as_deref())?;
    if v.shape() != like.shape() {
        return Err(PyValueError::new_err(format!(
            "data has shape {:?}; the original has {:?}",
            v.shape(),
            like.shape()
        )));
    }
    v.attrs_mut()
        .extend(like.attrs().iter().map(|(k, a)| (k.clone(), a.clone())));
    Ok(v.with_encoding(like.encoding().clone()))
}

/// Merge the attributes of `assign_attrs(*args, **kwargs)` into one dict, in order of precedence.
fn attrs_update<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let changed = PyDict::new(py);
    for a in args.iter() {
        changed.update(a.cast::<PyDict>()?.as_mapping())?;
    }
    if let Some(kw) = kwargs {
        changed.update(kw.as_mapping())?;
    }
    Ok(changed)
}

fn loc_indexer<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    obj.py()
        .import("annoray._indexing")?
        .getattr("LocIndexer")?
        .call1((obj,))
}

fn size_one(n: usize, what: &str) -> PyResult<()> {
    if n == 1 {
        Ok(())
    } else {
        Err(PyTypeError::new_err(format!(
            "only size-1 arrays can be converted to {what}; this one has {n} elements"
        )))
    }
}

impl PyDataArray {
    /// Return the single value as a Python scalar, without its unit.
    fn plain_item<'py>(slf: &Bound<'py, Self>, what: &str) -> PyResult<Bound<'py, PyAny>> {
        size_one(slf.borrow().inner.len(), what)?;
        slf.getattr("values")?.call_method0("item")
    }

    /// Return the single value as a number.
    /// A dimensionless quantity is converted, so 5 % is 0.05.
    fn number(slf: &Bound<'_, Self>, what: &str) -> PyResult<f64> {
        let v = Self::plain_item(slf, what)?;
        match slf.borrow().inner.unit() {
            Some(u) => Quantity::<annoray::units::Dyn>::new(v.extract::<f64>()?, u.clone())
                .and_then(|q| q.as_number())
                .map_err(|e| {
                    UnitError::new_err(format!(
                        "{e}; only dimensionless data converts to a plain number (use .item() \
                         for a Quantity, or .values)"
                    ))
                }),
            None => v.extract(),
        }
    }
}

#[pymethods]
impl PyDataArray {
    /// Return a copy, with its values replaced by `data` of the same shape if `data` is given.
    /// `deep=False` shares the buffers with this array.
    /// `deep=True` gives the copy its own memory.
    /// Attributes and coordinates are independent either way.
    /// Values are immutable, so the two modes differ only in memory.
    #[pyo3(signature = (deep=true, data=None))]
    fn copy(
        &self,
        py: Python<'_>,
        deep: bool,
        data: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyDataArray>> {
        let Some(data) = data else {
            return new_da(
                py,
                if deep {
                    py.detach(|| self.inner.deep_copy())
                } else {
                    self.inner.clone()
                },
            );
        };
        let v = replaced_data(py, self.inner.variable(), data)?;
        let (name, _, coords) = self.inner.clone().into_parts();
        let mut out = DataArray::new(v);
        for (k, c) in coords {
            out = out.with_coord(k, c).py_err()?;
        }
        if let Some(n) = name {
            out = out.with_name(n);
        }
        new_da(py, out)
    }

    /// Return the values converted to `dtype`.
    /// Unlike in NumPy, a value without a counterpart in `dtype` is an error.
    /// Examples are NaN as an integer and 300 as `uint8`.
    /// Floats truncate toward zero when converted to integers.
    #[pyo3(signature = (dtype, *, keep_attrs=true))]
    fn astype(
        &self,
        py: Python<'_>,
        dtype: &Bound<'_, PyAny>,
        keep_attrs: bool,
    ) -> PyResult<Py<PyDataArray>> {
        let d = dtype_arg(py, dtype)?;
        let mut out = py.detach(|| self.inner.astype(d)).py_err()?;
        if !keep_attrs {
            out.attrs_mut().clear();
        }
        new_da(py, out)
    }

    /// Return a copy with attributes added or replaced: `da.assign_attrs(units_note="…")`.
    #[pyo3(signature = (*args, **kwargs))]
    fn assign_attrs(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyDataArray>> {
        let mut out = self.inner.clone();
        let changed = attrs_update(py, args, kwargs)?;
        let (attrs, unit) =
            crate::mutate::edited_with_unit(out.attrs(), out.unit(), changed.as_any(), Vec::new())?;
        *out.attrs_mut() = attrs;
        out.set_unit(unit);
        new_da(py, out)
    }

    /// Return a copy without the named coordinates.
    /// `errors="ignore"` skips names that are not coordinates.
    #[pyo3(signature = (names, *, errors="raise"))]
    fn drop_vars(
        &self,
        py: Python<'_>,
        names: &Bound<'_, PyAny>,
        errors: &str,
    ) -> PyResult<Py<PyDataArray>> {
        let mut names = names_arg(names)?;
        if errors == "ignore" {
            names.retain(|n| self.inner.coords().contains_key(n.as_str()));
        }
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        new_da(py, self.inner.drop_coords(&refs).py_err()?)
    }

    /// Call `func(self, *args, **kwargs)`.
    /// `func` may be a `(callable, "keyword")` pair, which passes the array as that keyword.
    #[pyo3(signature = (func, *args, **kwargs))]
    fn pipe<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        pipe_call(slf.as_any(), func, args, kwargs)
    }

    /// Return an element as a Python scalar, or as a `Quantity` if the data has a unit.
    /// `da.item()` returns the single value.
    /// `da.item(i)` and `da.item(i, j)` select an element by position.
    #[pyo3(signature = (*args))]
    fn item<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let v = slf.getattr("values")?.call_method1("item", args)?;
        match slf.borrow().inner.unit() {
            // Numbers, real or complex, with the unit; anything else (text, times) as it is.
            Some(u)
                if !v.is_instance_of::<pyo3::types::PyBool>()
                    && (v.extract::<f64>().is_ok()
                        || v.is_instance_of::<pyo3::types::PyComplex>()) =>
            {
                Ok(Bound::new(py, PyQuantity::from_number(&v, u.clone())?)?.into_any())
            }
            _ => Ok(v),
        }
    }

    /// Return the single value as a float.
    /// Only dimensionless data converts, so `float(5 %)` is 0.05.
    fn __float__(slf: &Bound<'_, Self>) -> PyResult<f64> {
        Self::number(slf, "Python scalars")
    }

    /// Return the single value as an int, with floats truncated.
    /// Only dimensionless data converts.
    fn __int__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let builtins = slf.py().import("builtins")?;
        if slf.borrow().inner.unit().is_some() {
            let x = Self::number(slf, "Python scalars")?;
            return builtins.getattr("int")?.call1((x,));
        }
        let v = Self::plain_item(slf, "Python scalars")?;
        builtins.getattr("int")?.call1((v,))
    }

    /// Return the truth of the single value.
    /// The truth is ambiguous, and raises an error, for more than one value.
    /// It is also ambiguous for a unit with an offset or reference, because 0 °C is not "nothing".
    fn __bool__(slf: &Bound<'_, Self>) -> PyResult<bool> {
        let n = slf.borrow().inner.len();
        if n != 1 {
            return Err(PyValueError::new_err(format!(
                "the truth value of an array with {n} elements is ambiguous; use .any() or \
                 .all()"
            )));
        }
        if let Some(u) = slf.borrow().inner.unit()
            && !matches!(u.kind(), UnitKind::Linear | UnitKind::Log(_))
        {
            return Err(PyValueError::new_err(format!(
                "the truth value of data in {u} is ambiguous: its zero is not \"nothing\""
            )));
        }
        Self::plain_item(slf, "bool")?.is_truthy()
    }

    /// The label-based indexer, read only, with labels given in dimension order or as a mapping.
    /// Examples are `da.loc[10.0]`, `da.loc[:, "a":"c"]` and `da.loc[{"x": 10.0}]`.
    #[getter]
    fn loc<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        loc_indexer(slf.as_any())
    }
}

#[pymethods]
impl PyDataset {
    /// Return a copy, with the data of variables replaced from `data` if `data` is given.
    /// `data` maps names to values of the same shape.
    /// `deep=False` shares the buffers with this dataset.
    /// `deep=True` gives the copy its own memory.
    /// Attributes and the mapping of variables are independent either way.
    /// A later `update` or attribute write on this dataset therefore does not reach the copy.
    #[pyo3(signature = (deep=true, data=None))]
    fn copy(
        &self,
        py: Python<'_>,
        deep: bool,
        data: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyDataset>> {
        let mut out = if deep {
            py.detach(|| self.inner.deep_copy())
        } else {
            self.inner.clone()
        };
        for (k, v) in dict_iter(data)? {
            let old =
                self.inner.data_vars().get(k.as_str()).ok_or_else(|| {
                    PyValueError::new_err(format!("{k:?} is not a data variable"))
                })?;
            let new = replaced_data(py, old, &v)?;
            out.remove(&k).py_err()?;
            out.add_var(k.as_str(), new).py_err()?;
        }
        new_ds(py, out)
    }

    /// Convert every data variable to `dtype`, and leaves the coordinates unchanged.
    /// The rules are those of `DataArray.astype`.
    #[pyo3(signature = (dtype, *, keep_attrs=true))]
    fn astype(
        &self,
        py: Python<'_>,
        dtype: &Bound<'_, PyAny>,
        keep_attrs: bool,
    ) -> PyResult<Py<PyDataset>> {
        let d = dtype_arg(py, dtype)?;
        let mut out = py.detach(|| self.inner.astype(d)).py_err()?;
        if !keep_attrs {
            out.attrs_mut().clear();
        }
        new_ds(py, out)
    }

    /// Return a copy with dataset attributes added or replaced.
    #[pyo3(signature = (*args, **kwargs))]
    fn assign_attrs(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyDataset>> {
        let mut out = self.inner.clone();
        let changed = attrs_update(py, args, kwargs)?;
        crate::native::set_attrs(out.attrs_mut(), Some(changed.as_any()))?;
        new_ds(py, out)
    }

    /// Call `func(self, *args, **kwargs)`; see `DataArray.pipe`.
    #[pyo3(signature = (func, *args, **kwargs))]
    fn pipe<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        pipe_call(slf.as_any(), func, args, kwargs)
    }

    /// Rename variables and dimensions: `ds.rename({"t": "temp"})`, `ds.rename(x="lon")`.
    #[pyo3(signature = (name_dict=None, **names))]
    fn rename(
        &self,
        py: Python<'_>,
        name_dict: Option<&Bound<'_, PyAny>>,
        names: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyDataset>> {
        let pairs = pairs_arg(name_dict, names)?;
        new_ds(py, self.inner.rename(&as_refs(&pairs)).py_err()?)
    }

    /// Rename variables, both data variables and coordinates.
    /// Dimensions keep their names.
    #[pyo3(signature = (name_dict=None, **names))]
    fn rename_vars(
        &self,
        py: Python<'_>,
        name_dict: Option<&Bound<'_, PyAny>>,
        names: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyDataset>> {
        let pairs = pairs_arg(name_dict, names)?;
        new_ds(py, self.inner.rename_vars(&as_refs(&pairs)).py_err()?)
    }

    /// Rename dimensions.
    /// Variables keep their names.
    #[pyo3(signature = (dims_dict=None, **dims))]
    fn rename_dims(
        &self,
        py: Python<'_>,
        dims_dict: Option<&Bound<'_, PyAny>>,
        dims: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyDataset>> {
        let pairs = pairs_arg(dims_dict, dims)?;
        new_ds(py, self.inner.rename_dims(&as_refs(&pairs)).py_err()?)
    }

    /// Add new dimensions to every data variable at `axis`, which defaults to 0.
    /// `dim` is a name, several names, or `{name: size or labels}`.
    /// The mapping may also be given as keywords.
    #[pyo3(signature = (dim=None, axis=None, **dim_kwargs))]
    fn expand_dims(
        &self,
        py: Python<'_>,
        dim: Option<&Bound<'_, PyAny>>,
        axis: Option<&Bound<'_, PyAny>>,
        dim_kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyDataset>> {
        new_ds(py, do_expand(py, &self.inner, dim, axis, dim_kwargs)?)
    }

    /// Merge this dataset with `other`, a dataset or a named data array; see `merge`.
    #[pyo3(signature = (other, *, join="exact", compat="override"))]
    fn merge<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        join: &str,
        compat: &str,
    ) -> PyResult<Py<PyDataset>> {
        crate::native::merge(
            slf.py(),
            vec![slf.clone().into_any(), other.clone()],
            join,
            compat,
        )
    }

    /// Return the `(name, DataArray)` pairs of the data variables.
    fn items<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let names = slf.borrow().keys();
        let d = PyDataset::children(slf, names)?;
        PyList::new(slf.py(), d.items())
    }

    /// Return the data variables as data arrays.
    fn values<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let names = slf.borrow().keys();
        let d = PyDataset::children(slf, names)?;
        PyList::new(slf.py(), d.values())
    }

    /// Return the variable or coordinate `key`, or `default` if there is none.
    #[pyo3(signature = (key, default=None))]
    fn get(slf: &Bound<'_, Self>, key: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        let found = {
            let me = slf.borrow();
            if me.inner.contains(key) {
                Some(me.array(key)?)
            } else {
                None
            }
        };
        match found {
            Some(a) => Ok(new_child_da(slf.as_any(), key, a)?.into_any()),
            None => Ok(default.unwrap_or_else(|| slf.py().None())),
        }
    }

    /// The label-based indexer, which takes a mapping and is read only: `ds.loc[{"x": 10.0}]`.
    #[getter]
    fn loc<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        loc_indexer(slf.as_any())
    }
}

/// Select elementwise between `x` where `cond` holds and `y` elsewhere, as `xr.where` does.
/// `x` and `y` are data arrays, quantities or numbers.
/// The operands are aligned exactly and broadcast.
/// `y` is converted into the unit of `x`.
#[pyfunction]
#[pyo3(name = "where", signature = (cond, x, y, keep_attrs=None))]
pub(crate) fn where_(
    py: Python<'_>,
    cond: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    keep_attrs: Option<bool>,
) -> PyResult<Py<PyDataArray>> {
    let c = cond
        .cast::<PyDataArray>()
        .map_err(|_| PyTypeError::new_err("cond must be a DataArray of booleans"))?;
    let missing = || PyTypeError::new_err("x and y must be DataArrays, quantities or scalars");
    // Plain numbers take the arrays' float type (numpy's weak scalars).
    let like = [x, y].iter().find_map(|o| {
        o.cast::<PyDataArray>()
            .ok()
            .map(|d| d.borrow().inner.dtype())
    });
    let xo = crate::native::operand_like(py, x, like)?.ok_or_else(missing)?;
    let yo = crate::native::operand_like(py, y, like)?.ok_or_else(missing)?;
    let cond = &c.borrow().inner;
    let (xa, ya) = (xo.get(), yo.get());
    let mut out = py.detach(|| annoray::where_(cond, xa, ya)).py_err()?;
    if keep_attrs == Some(false) {
        out.attrs_mut().clear();
    }
    new_da(py, out)
}

/// Return a `DataArray` or `Dataset` shaped like `other`, filled with `fill_value`.
/// `fill_value` is in the unit of `other`, or is a quantity converted into it.
/// The result has the type `dtype`, which defaults to that of `other`.
/// An integer or boolean fill must be exact, where NumPy truncates 0.5 to 0.
#[pyfunction]
#[pyo3(signature = (other, fill_value, dtype=None))]
pub(crate) fn full_like(
    py: Python<'_>,
    other: &Bound<'_, PyAny>,
    fill_value: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let dt = match dtype {
        Some(d) if !d.is_none() => Some(dtype_arg(py, d)?),
        _ => None,
    };
    if let Ok(da) = other.cast::<PyDataArray>() {
        let a = &da.borrow().inner;
        let v = match fill_value.cast::<PyQuantity>() {
            Ok(q) => {
                let crate::units::Q::Real(q) = &q.get().inner else {
                    return Err(PyTypeError::new_err("full_like takes a real fill value"));
                };
                match a.unit() {
                    Some(u) => q.to(u.clone()).py_err()?.value(),
                    None => q.as_number().py_err()?,
                }
            }
            Err(_) => fill_value.extract::<f64>()?,
        };
        return Ok(new_da(py, a.full_like(v, dt).py_err()?)?.into_any());
    }
    if let Ok(ds) = other.cast::<PyDataset>() {
        if fill_value.is_instance_of::<PyQuantity>() {
            return Err(PyTypeError::new_err(
                "full_like of a Dataset takes a number (in each variable's unit)",
            ));
        }
        let v: f64 = fill_value.extract()?;
        return Ok(new_ds(py, ds.borrow().inner.full_like(v, dt).py_err()?)?.into_any());
    }
    Err(PyTypeError::new_err(
        "full_like takes a DataArray or Dataset",
    ))
}

/// Implement `DataArray.where`.
/// `other` is a data array, a quantity or a number (see `scalar_in`), and `cond` may be a callable.
pub(crate) fn where_method(
    slf: &Bound<'_, PyDataArray>,
    cond: &Bound<'_, PyAny>,
    other: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDataArray>> {
    let py = slf.py();
    let me = &slf.borrow().inner;
    let cond = condition(slf.as_any(), cond)?;
    let plain_mask = match cond.cast::<PyDataArray>() {
        Ok(_) => None,
        Err(_) => crate::native::positional_operand(py, &cond, me.dims(), me.shape())?,
    };
    let held;
    let c = match &plain_mask {
        Some(mask) => mask,
        None => {
            held = cond
                .cast::<PyDataArray>()
                .map_err(|_| PyTypeError::new_err("cond must be a DataArray of booleans"))?
                .borrow();
            &held.inner
        }
    };
    let out = match other {
        None => py.detach(|| me.where_(c)),
        Some(o) if o.is_none() => py.detach(|| me.where_(c)),
        Some(o) => match WhereOther::parse(o)? {
            Some(w) => py.detach(|| w.apply(me, c)),
            None => {
                let op = operand(py, o)?.ok_or_else(|| {
                    PyTypeError::new_err("other must be a DataArray, quantity or scalar")
                })?;
                let other = op.get();
                py.detach(|| me.where_else(c, other))
            }
        },
    };
    new_da(py, out.py_err()?)
}

/// Implement `where(cond, other, drop=True)` of a `DataArray` or `Dataset`.
pub(crate) fn where_drop(
    obj: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    other: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    Ok(obj
        .py()
        .import("annoray._methods")?
        .getattr("where_drop")?
        .call1((obj, cond, other))?
        .unbind())
}

/// Return the condition of `Dataset.where`: `cond`, or `cond(ds)` when `cond` is callable.
pub(crate) fn dataset_condition<'py>(
    slf: &Bound<'py, PyDataset>,
    cond: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    condition(slf.as_any(), cond)
}
