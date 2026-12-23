//! Missing values: [`isnull`](VariableBase::isnull), [`fillna`](VariableBase::fillna),
//! [`where_`](DataArrayBase::where_), [`dropna`](DataArrayBase::dropna) and
//! [`reindex`](DataArrayBase::reindex).
//!
//! A missing value is NaN for floats and NaT for times.
//! Other types have no missing value.

use ndarray::{ArrayD, ArrayViewD, Axis, IxDyn};

use crate::align::{Join, Obj, apply_array, apply_dataset, plan};
use crate::dataarray::DataArrayBase;
use crate::ops::{broadcast_to_dims, to_f64};
use crate::{
    CoreError, DType, DataArray, Dataset, DatasetBase, NaT, Name, Owned, Repr, Result, TypedArray,
    Variable, VariableBase, View,
};

/// The positions that `dropna` drops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum How {
    /// The positions with any missing value (the default).
    #[default]
    Any,
    /// The positions where every value is missing.
    All,
}

/// Return a mask of the missing values.
fn null_mask(t: &TypedArray<View<'_>>) -> ArrayD<bool> {
    match t {
        TypedArray::F32(a) => a.mapv(f32::is_nan),
        TypedArray::F64(a) => a.mapv(f64::is_nan),
        TypedArray::DateTime(a) => a.map(NaT::is_nat),
        TypedArray::TimeDelta(a) => a.map(NaT::is_nat),
        TypedArray::CfDate(a) => a.map(NaT::is_nat),
        // Missing when either part is NaN.
        TypedArray::C64(a) => a.mapv(|z| z.re.is_nan() || z.im.is_nan()),
        TypedArray::C128(a) => a.mapv(|z| z.re.is_nan() || z.im.is_nan()),
        other => ArrayD::from_elem(IxDyn(other.shape()), false),
    }
}

/// Put the metadata of `v` on new data.
fn like<S: Repr>(v: &VariableBase<S>, data: TypedArray<Owned>) -> Result<Variable> {
    let mut out = Variable::from_typed(v.dims().iter().cloned(), data)?;
    out.set_unit(v.unit().cloned());
    out.take_zone_from(v);
    out.attrs_mut()
        .extend(v.attrs().iter().map(|(k, a)| (k.clone(), a.clone())));
    Ok(out)
}

impl<S: Repr> VariableBase<S> {
    /// Return a boolean mask that is true where values are missing (NaN or NaT).
    ///
    /// # Errors
    /// Read errors for lazy data.
    pub fn isnull(&self) -> Result<Variable> {
        if self.is_lazy() {
            return self
                .lazy_map("isnull", |t| Ok(TypedArray::Bool(null_mask(&t.view()))))
                .map(|mut v| {
                    v.set_unit(None);
                    v
                });
        }
        let mut v = Variable::from_typed(
            self.dims().iter().cloned(),
            TypedArray::Bool(null_mask(&self.typed()?)),
        )?;
        v.attrs_mut()
            .extend(self.attrs().iter().map(|(k, a)| (k.clone(), a.clone())));
        Ok(v)
    }

    /// Return a boolean mask that is true where values are present.
    ///
    /// # Errors
    /// Read errors for lazy data.
    pub fn notnull(&self) -> Result<Variable> {
        if self.is_lazy() {
            return self
                .lazy_map("notnull", |t| {
                    Ok(TypedArray::Bool(null_mask(&t.view()).mapv(|m| !m)))
                })
                .map(|mut v| {
                    v.set_unit(None);
                    v
                });
        }
        let mut v = Variable::from_typed(
            self.dims().iter().cloned(),
            TypedArray::Bool(null_mask(&self.typed()?).mapv(|m| !m)),
        )?;
        v.attrs_mut()
            .extend(self.attrs().iter().map(|(k, a)| (k.clone(), a.clone())));
        Ok(v)
    }

    /// Replace NaN with `value`.
    /// Other types have no NaN and are returned unchanged.
    ///
    /// # Errors
    /// Read errors for lazy data.
    pub fn fillna(&self, value: f64) -> Result<Variable> {
        if self.is_lazy() {
            return self.lazy_map("fillna", move |t| Ok(filled(&t.view(), value)));
        }
        let data = filled(&self.typed()?, value);
        like(self, data)
    }

    /// Return 1.0 where the value is present and 0.0 where it is missing, as dimensionless `f64`.
    /// Lazy data stays lazy.
    pub(crate) fn valid_f64(&self) -> Result<Variable> {
        let mask = |t: &TypedArray<View<'_>>| null_mask(t).mapv(|m| if m { 0.0 } else { 1.0 });
        let mut v = if self.is_lazy() {
            self.lazy_map("valid", move |t| Ok(TypedArray::F64(mask(&t.view()))))?
        } else {
            Variable::from_typed(
                self.dims().iter().cloned(),
                TypedArray::F64(mask(&self.typed()?)),
            )?
        };
        v.set_unit(None);
        v.attrs_mut().clear();
        Ok(v)
    }

    /// Apply `f` lazily, box by box, keeping the unit and the attributes.
    pub(crate) fn lazy_map(
        &self,
        what: &'static str,
        f: impl Fn(TypedArray<Owned>) -> Result<TypedArray<Owned>> + Send + Sync + 'static,
    ) -> Result<Variable> {
        let src = crate::lazy::MapSource::new(self.as_lazy_source()?, what, f)?;
        let mut out = Variable::from_lazy(
            self.dims().iter().cloned(),
            crate::LazyArray::new(std::sync::Arc::new(src)),
        )?;
        out.set_unit(self.unit().cloned());
        out.take_zone_from(self);
        out.attrs_mut()
            .extend(self.attrs().iter().map(|(k, a)| (k.clone(), a.clone())));
        Ok(out)
    }
}

/// Replace NaN with `value`; other types are unchanged.
fn filled(t: &TypedArray<View<'_>>, value: f64) -> TypedArray<Owned> {
    match t {
        #[allow(clippy::cast_possible_truncation)] // the fill value in the data's type
        TypedArray::F32(a) => {
            let v = value as f32;
            TypedArray::F32(a.mapv(|x| if x.is_nan() { v } else { x }))
        }
        TypedArray::F64(a) => TypedArray::F64(a.mapv(|x| if x.is_nan() { value } else { x })),
        // A complex value is missing when either part is NaN; the fill is real.
        #[allow(clippy::cast_possible_truncation)] // the fill value in the data's type
        TypedArray::C64(a) => {
            let v = num_complex::Complex::new(value as f32, 0.0);
            TypedArray::C64(a.mapv(|z| if z.re.is_nan() || z.im.is_nan() { v } else { z }))
        }
        TypedArray::C128(a) => {
            let v = num_complex::Complex::new(value, 0.0);
            TypedArray::C128(a.mapv(|z| if z.re.is_nan() || z.im.is_nan() { v } else { z }))
        }
        other => other.to_owned(),
    }
}

/// Keep `data` where `cond` holds, and elsewhere uses NaN (NaT for times) or `other`.
fn where_data(
    t: TypedArray<View<'_>>,
    cond: &ArrayViewD<'_, bool>,
    other: Option<f64>,
) -> Result<TypedArray<Owned>> {
    let pick = |keep: bool, x: f64| if keep { x } else { other.unwrap_or(f64::NAN) };
    Ok(match t {
        #[allow(clippy::cast_possible_truncation)] // `other` in the data's type
        TypedArray::F32(a) => {
            let o = other.map_or(f32::NAN, |o| o as f32);
            TypedArray::F32(
                ndarray::Zip::from(&a)
                    .and(cond)
                    .map_collect(|x, c| if *c { *x } else { o }),
            )
        }
        // The replacement is real: `other`, or NaN in both parts.
        #[allow(clippy::cast_possible_truncation)] // `other` in the data's type
        TypedArray::C64(a) => {
            let o = other.map_or(num_complex::Complex::new(f32::NAN, f32::NAN), |o| {
                num_complex::Complex::new(o as f32, 0.0)
            });
            TypedArray::C64(
                ndarray::Zip::from(&a)
                    .and(cond)
                    .map_collect(|x, c| if *c { *x } else { o }),
            )
        }
        TypedArray::C128(a) => {
            let o = other.map_or(num_complex::Complex::new(f64::NAN, f64::NAN), |o| {
                num_complex::Complex::new(o, 0.0)
            });
            TypedArray::C128(
                ndarray::Zip::from(&a)
                    .and(cond)
                    .map_collect(|x, c| if *c { *x } else { o }),
            )
        }
        TypedArray::DateTime(a) if other.is_none() => TypedArray::DateTime(
            ndarray::Zip::from(&a)
                .and(cond)
                .map_collect(|x, c| if *c { *x } else { NaT::NAT }),
        ),
        TypedArray::TimeDelta(a) if other.is_none() => TypedArray::TimeDelta(
            ndarray::Zip::from(&a)
                .and(cond)
                .map_collect(|x, c| if *c { *x } else { NaT::NAT }),
        ),
        TypedArray::CfDate(a) if other.is_none() => TypedArray::CfDate(
            ndarray::Zip::from(&a)
                .and(cond)
                .map_collect(|x, c| if *c { *x } else { NaT::NAT }),
        ),
        t if !matches!(
            t.dtype(),
            DType::Str | DType::Bool | DType::DateTime | DType::CfDate | DType::TimeDelta
        ) =>
        {
            let f = to_f64(&t, None)?;
            TypedArray::F64(
                ndarray::Zip::from(&f)
                    .and(cond)
                    .map_collect(|x, c| pick(*c, *x)),
            )
        }
        t => {
            return Err(CoreError::UnsupportedDType {
                op: "where (needs a missing value or `other`)",
                dtype: t.dtype(),
            });
        }
    })
}

/// The result of `where` computed for whichever box is read: the box of the data, and the part of
/// the condition in it, broadcast over the dimensions that the condition lacks.
#[derive(Debug)]
struct WhereSource {
    data: std::sync::Arc<dyn crate::LazySource>,
    dims: Vec<Name>,
    cond: std::sync::Arc<dyn crate::LazySource>,
    cdims: Vec<Name>,
    other: Option<f64>,
}

impl WhereSource {
    fn apply(&self, data: TypedArray<Owned>, cond: &ArrayD<bool>) -> Result<TypedArray<Owned>> {
        let c = broadcast_to_dims(cond.view(), &self.cdims, &self.dims)?;
        let c = c
            .broadcast(IxDyn(data.shape()))
            .ok_or_else(|| CoreError::InvalidReduction("cannot broadcast the condition".into()))?;
        where_data(data.view(), &c, self.other)
    }
}

/// A [`WhereSource`] with its element type.
#[derive(Debug)]
struct TypedWhere(WhereSource, DType);

impl crate::LazySource for TypedWhere {
    fn dtype(&self) -> DType {
        self.1
    }
    fn shape(&self) -> &[usize] {
        self.0.data.shape()
    }
    fn read_slice(&self, start: &[usize], count: &[usize]) -> Result<TypedArray<Owned>> {
        let w = &self.0;
        let data = w.data.read_slice(start, count)?;
        let (mut cs, mut cc) = (Vec::new(), Vec::new());
        for d in &w.cdims {
            let i = w
                .dims
                .iter()
                .position(|x| x == d)
                .ok_or_else(|| CoreError::NoSuchDim(d.clone()))?;
            cs.push(start.get(i).copied().unwrap_or(0));
            cc.push(count.get(i).copied().unwrap_or(0));
        }
        let cond = match w.cond.read_slice(&cs, &cc)? {
            TypedArray::Bool(c) => c,
            other => {
                return Err(CoreError::DTypeMismatch {
                    expected: DType::Bool,
                    found: other.dtype(),
                });
            }
        };
        w.apply(data, &cond)
    }
    fn chunking(&self, axis: usize) -> Option<(usize, usize)> {
        self.0.data.chunking(axis)
    }
}

impl<S: Repr> DataArrayBase<S> {
    /// Return a boolean mask that is true where values are missing, with the coordinates kept.
    ///
    /// # Errors
    /// Read errors for lazy data.
    pub fn isnull(&self) -> Result<DataArray> {
        self.with_data(self.variable().isnull()?)
    }

    /// Return a boolean mask that is true where values are present.
    ///
    /// # Errors
    /// Read errors for lazy data.
    pub fn notnull(&self) -> Result<DataArray> {
        self.with_data(self.variable().notnull()?)
    }

    /// Replace NaN with `value`.
    ///
    /// # Errors
    /// Read errors for lazy data.
    pub fn fillna(&self, value: f64) -> Result<DataArray> {
        self.with_data(self.variable().fillna(value)?)
    }

    fn with_data(&self, v: Variable) -> Result<DataArray> {
        let coords = self
            .coords()
            .iter()
            .map(|(k, c)| (k.clone(), c.to_owned()))
            .collect();
        Ok(DataArrayBase::from_parts(self.name().cloned(), v, coords))
    }

    /// Return the values where `cond` is true, and NaN (NaT for times) elsewhere.
    /// Integers become `f64`.
    /// `cond` is aligned with this array (inner join) and broadcast over the dimensions that it
    /// lacks.
    ///
    /// # Errors
    /// [`CoreError::DTypeMismatch`] if `cond` is not boolean, [`CoreError::InvalidReduction`] if
    /// `cond` has dimensions that this array lacks, [`CoreError::UnsupportedDType`] for strings and
    /// booleans, and alignment errors.
    pub fn where_<R: Repr>(&self, cond: &DataArrayBase<R>) -> Result<DataArray> {
        self.where_impl(cond, None)
    }

    /// Return the values where `cond` is true, and `other` elsewhere, as `f64` (or `f32` for `f32`
    /// data).
    ///
    /// # Errors
    /// As for [`where_`](Self::where_).
    pub fn where_or<R: Repr>(&self, cond: &DataArrayBase<R>, other: f64) -> Result<DataArray> {
        self.where_impl(cond, Some(other))
    }

    fn where_impl<R: Repr>(
        &self,
        cond: &DataArrayBase<R>,
        other: Option<f64>,
    ) -> Result<DataArray> {
        let p = plan(&[Obj::of_array(self), Obj::of_array(cond)], Join::Inner)?;
        let (data, cond) = (apply_array(self, &p, 0)?, apply_array(cond, &p, 1)?);
        if let Some(d) = cond.dims().iter().find(|d| !data.dims().contains(d)) {
            return Err(CoreError::InvalidReduction(format!(
                "the condition has dimension {d:?}, which the data lacks"
            )));
        }
        if cond.dtype() != DType::Bool {
            return Err(CoreError::DTypeMismatch {
                expected: DType::Bool,
                found: cond.dtype(),
            });
        }
        if data.variable().is_lazy() || cond.variable().is_lazy() {
            let src = WhereSource {
                data: data.variable().as_lazy_source()?,
                dims: data.dims().to_vec(),
                cond: cond.variable().as_lazy_source()?,
                cdims: cond.dims().to_vec(),
                other,
            };
            // The element type, from the same selection on empty data.
            let probe = src.apply(
                TypedArray::empty(src.data.dtype(), &vec![0; src.dims.len().max(1)])
                    .ok_or_else(|| CoreError::Read("where: empty probe".into()))?,
                &ArrayD::from_elem(IxDyn(&vec![0; src.cdims.len()]), true),
            )?;
            let dtype = probe.dtype();
            let mut v = Variable::from_lazy(
                data.dims().iter().cloned(),
                crate::LazyArray::new(std::sync::Arc::new(TypedWhere(src, dtype))),
            )?;
            v.set_unit(data.unit().cloned());
            v.take_zone_from(data.variable());
            v.attrs_mut()
                .extend(data.attrs().iter().map(|(k, a)| (k.clone(), a.clone())));
            return data.with_data(v);
        }
        let c = cond.data::<bool>()?;
        let c = broadcast_to_dims(c, cond.dims(), data.dims())?;
        let c = c
            .broadcast(IxDyn(data.shape()))
            .ok_or_else(|| CoreError::InvalidReduction("cannot broadcast the condition".into()))?;
        let out = like(
            data.variable(),
            where_data(data.variable().typed()?, &c, other)?,
        )?;
        data.with_data(out)
    }

    /// Drop the positions along `dim` with missing values.
    /// With `How::Any`, a position is dropped when any value at it is missing; with `How::All`,
    /// when
    /// all of them are.
    ///
    /// # Errors
    /// [`CoreError::NoSuchDim`], and read errors for lazy data.
    pub fn dropna(&self, dim: &str, how: How) -> Result<DataArray> {
        let axis = self.variable().axis(dim)?;
        let keep = keep_positions(&[(null_mask(&self.variable().typed()?), axis)], how);
        self.take(dim, &keep?)
    }

    /// Reindex onto `labels` along `dim`, a 1-D variable of coordinate values.
    /// Positions for labels that the array lacks are NaN (NaT for times), and integers become
    /// `f64`.
    ///
    /// # Errors
    /// Alignment errors: the coordinate types or units differ, or labels are duplicated.
    pub fn reindex<R: Repr>(&self, dim: &str, labels: &VariableBase<R>) -> Result<DataArray> {
        let dummy = target(dim, labels)?;
        let p = plan(&[Obj::of_array(self), Obj::of_array(&dummy)], Join::Right)?;
        apply_array(self, &p, 0)
    }

    /// Reindex onto the dimension coordinates of `other`, for the dimensions that both have.
    ///
    /// # Errors
    /// As for [`reindex`](Self::reindex).
    pub fn reindex_like<R: Repr>(&self, other: &DataArrayBase<R>) -> Result<DataArray> {
        let p = plan(&[Obj::of_array(self), Obj::of_array(other)], Join::Right)?;
        apply_array(self, &p, 0)
    }
}

/// Build a data array that holds only the coordinate `labels` along `dim`.
fn target<R: Repr>(dim: &str, labels: &VariableBase<R>) -> Result<DataArray> {
    let n = labels.len();
    if labels.ndim() != 1 {
        return Err(CoreError::InvalidReduction(
            "reindex labels must be one-dimensional".into(),
        ));
    }
    let dim = Name::from(dim);
    let mut coord = Variable::from_typed([dim.clone()], labels.typed()?.to_owned())?;
    coord.set_unit(labels.unit().cloned());
    coord.take_zone_from(labels);
    let data = Variable::new([dim.clone()], ArrayD::from_elem(IxDyn(&[n]), 0.0))?;
    DataArray::new(data).with_coord(dim, coord)
}

/// Return the positions to keep along the axis of each mask; all masks share the length of that
/// axis.
fn keep_positions(masks: &[(ArrayD<bool>, usize)], how: How) -> Result<Vec<isize>> {
    let n = masks.first().map_or(0, |(m, a)| m.len_of(Axis(*a)));
    let mut keep = Vec::new();
    for i in 0..n {
        let (mut any, mut all) = (false, true);
        for (m, a) in masks {
            let lane = m.index_axis(Axis(*a), i);
            any |= lane.iter().any(|x| *x);
            all &= lane.iter().all(|x| *x);
        }
        let drop = match how {
            How::Any => any,
            How::All => all,
        };
        if !drop {
            keep.push(isize::try_from(i).map_err(|_| CoreError::ArithmeticOverflow("dropna"))?);
        }
    }
    Ok(keep)
}

impl<S: Repr> DatasetBase<S> {
    /// Replace NaN with `value` in every data variable.
    ///
    /// # Errors
    /// Read errors for lazy data.
    pub fn fillna(&self, value: f64) -> Result<Dataset> {
        let mut out = Dataset::new();
        for (k, c) in self.coords() {
            out.add_coord(k.clone(), c.to_owned())?;
        }
        for (k, v) in self.data_vars() {
            out.add_var(k.clone(), v.fillna(value)?)?;
        }
        out.attrs_mut()
            .extend(self.attrs().iter().map(|(k, a)| (k.clone(), a.clone())));
        Ok(out)
    }

    /// Drop the positions along `dim` where the data variables with that dimension have missing
    /// values.
    /// With `How::Any`, a position is dropped when any of them is missing; with `How::All`, when
    /// all
    /// values of all of them are.
    ///
    /// # Errors
    /// [`CoreError::NoSuchDim`], and read errors for lazy data.
    pub fn dropna(&self, dim: &str, how: How) -> Result<Dataset> {
        if !self.sizes().contains_key(dim) {
            return Err(CoreError::NoSuchDim(dim.into()));
        }
        let mut masks = Vec::new();
        for v in self.data_vars().values() {
            if let Ok(axis) = v.axis(dim) {
                masks.push((null_mask(&v.typed()?), axis));
            }
        }
        if masks.is_empty() {
            return Ok(self.to_owned());
        }
        self.take(dim, &keep_positions(&masks, how)?)
    }

    /// Reindex onto `labels` along `dim`.
    ///
    /// # Errors
    /// As for [`DataArrayBase::reindex`].
    pub fn reindex<R: Repr>(&self, dim: &str, labels: &VariableBase<R>) -> Result<Dataset> {
        let dummy = target(dim, labels)?;
        let p = plan(&[Obj::of_dataset(self), Obj::of_array(&dummy)], Join::Right)?;
        apply_dataset(self, &p, 0)
    }
}
