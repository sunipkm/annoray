//! Dataset arithmetic, comparisons and elementwise functions, applied variable by variable, as the
//! dataset operators of xarray.
//!
//! - With a number or a quantity, the operation applies to every data variable.
//! - With a data array, the operands are first aligned by an inner join on labels, and the array is
//!   then broadcast against every data variable.
//! - With another dataset, the operands are first aligned by an inner join, and the operation
//!   applies to the data variables that both have.
//!   This follows xarray's defaults `arithmetic_join` and `dataset_join`, both "inner".
//!   Variables present in only one dataset are dropped.
//! - Units, data types, NaN and laziness are handled as in the data-array operation.
//!   A variable that the operation rejects, such as text in arithmetic or °C in a product, makes
//!   the whole operation fail rather than being dropped silently.
//! - Coordinates are kept and merged.
//! - Attributes are kept, as with xarray's default `keep_attrs`.
//!   Each variable has the attributes its operation leaves, which are the attributes of both
//!   operands without conflicting keys.
//!   The dataset keeps its own attributes, or for two datasets the attributes of both without
//!   conflicting keys.
//!   Unlike in xarray, the attributes of a data-array operand are not merged into those of the
//!   dataset.

use crate::align::{Join, Obj, apply_array, apply_dataset, plan};
use crate::{
    BinOp, CmpOp, DataArray, DataArrayBase, Dataset, DatasetBase, LogicOp, MathFn, Repr, Result,
    View,
};
use annoray_units::UnitPolicy;

/// The choice of the attributes of a per-variable result.
#[derive(Clone, Copy)]
enum Keep {
    /// The attributes as the operation produced them, for operators and functions.
    Result,
    /// The attributes of each variable in the source dataset, for `map` with `keep_attrs`.
    Source,
    /// No attributes, for `map` with `keep_attrs=False`.
    Drop,
}

/// Collect per-variable results into a dataset with the coordinates of `coords_of` and the given
/// dataset attributes.
fn assemble<S: Repr>(
    coords_of: &DatasetBase<S>,
    results: Vec<(crate::Name, DataArray)>,
    keep: Keep,
    attrs: crate::Attrs,
) -> Result<Dataset> {
    let mut out = Dataset::new();
    for (k, c) in coords_of.coords() {
        out.add_coord(k.clone(), c.to_owned())?;
    }
    for (k, mut r) in results {
        match keep {
            Keep::Result => {}
            Keep::Drop => r.attrs_mut().clear(),
            Keep::Source => {
                if let Ok(src) = coords_of.get(&k) {
                    *r.attrs_mut() = src.attrs().clone();
                }
            }
        }
        out.add_array(k, r)?;
    }
    *out.attrs_mut() = attrs;
    Ok(out)
}

impl<S: Repr> DatasetBase<S> {
    /// Apply `f` to every data variable, as xarray's `Dataset.map` does.
    /// With `keep_attrs`, the default of xarray, the dataset and each variable keep their
    /// attributes.
    /// Without it, both are dropped.
    ///
    /// # Errors
    /// The first error that `f` returns.
    /// Coordinate conflicts between the results.
    pub fn map_data_vars(
        &self,
        keep_attrs: bool,
        f: impl Fn(&DataArrayBase<View<'_>>) -> Result<DataArray>,
    ) -> Result<Dataset> {
        let mut results = Vec::with_capacity(self.data_vars().len());
        for k in self.data_vars().keys() {
            results.push((k.clone(), f(&self.get(k)?)?));
        }
        if keep_attrs {
            assemble(self, results, Keep::Source, self.attrs().clone())
        } else {
            assemble(self, results, Keep::Drop, crate::Attrs::new())
        }
    }

    /// Apply `f` to every data variable, for operators and elementwise functions.
    /// The attributes of each variable are those the operation leaves, and those of the dataset are
    /// kept.
    fn apply(&self, f: impl Fn(&DataArrayBase<View<'_>>) -> Result<DataArray>) -> Result<Dataset> {
        let mut results = Vec::with_capacity(self.data_vars().len());
        for k in self.data_vars().keys() {
            results.push((k.clone(), f(&self.get(k)?)?));
        }
        assemble(self, results, Keep::Result, self.attrs().clone())
    }

    /// Compute `f(variable, other)` for every data variable, after aligning the dataset with
    /// `other`.
    ///
    /// # Errors
    /// Alignment errors.
    /// The first error that `f` returns.
    pub fn zip_with_array<R: Repr>(
        &self,
        other: &DataArrayBase<R>,
        f: impl Fn(&DataArrayBase<View<'_>>, &DataArray) -> Result<DataArray>,
    ) -> Result<Dataset> {
        let p = plan(&[Obj::of_dataset(self), Obj::of_array(other)], Join::Inner)?;
        let (ds, da) = if p.is_noop() {
            (self.to_owned(), other.to_owned())
        } else {
            (apply_dataset(self, &p, 0)?, apply_array(other, &p, 1)?)
        };
        let mut results = Vec::with_capacity(ds.data_vars().len());
        for k in ds.data_vars().keys() {
            results.push((k.clone(), f(&ds.get(k)?, &da)?));
        }
        // The dataset's attributes; xarray also merges the data array's variable attributes into
        // them, which mixes levels (not done here).
        let attrs = ds.attrs().clone();
        assemble(&ds, results, Keep::Result, attrs)
    }

    /// Compute `f(variable, namesake)` for the data variables that both datasets have, where
    /// `namesake` is the variable of the same name in `other`, after aligning the datasets.
    ///
    /// # Errors
    /// Alignment errors.
    /// The first error that `f` returns.
    pub fn zip_with_dataset<R: Repr>(
        &self,
        other: &DatasetBase<R>,
        f: impl Fn(&DataArrayBase<View<'_>>, &DataArrayBase<View<'_>>) -> Result<DataArray>,
    ) -> Result<Dataset> {
        let p = plan(
            &[Obj::of_dataset(self), Obj::of_dataset(other)],
            Join::Inner,
        )?;
        let (a, b) = if p.is_noop() {
            (self.to_owned(), other.to_owned())
        } else {
            (apply_dataset(self, &p, 0)?, apply_dataset(other, &p, 1)?)
        };
        let mut results = Vec::new();
        for k in a.data_vars().keys() {
            if b.data_vars().contains_key(k) {
                results.push((k.clone(), f(&a.get(k)?, &b.get(k)?)?));
            }
        }
        // Coordinates of both (the aligned left one first).
        let attrs = crate::attrs::drop_conflicts(a.attrs(), b.attrs());
        let mut out = assemble(&a, results, Keep::Result, attrs)?;
        for (k, c) in b.coords() {
            if !out.coords().contains_key(k) {
                out.add_coord(k.clone(), c.clone())?;
            }
        }
        Ok(out)
    }

    /// Compute `self op rhs` for every data variable, where `rhs` is a data array; see the module
    /// documentation.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::binary`].
    pub fn binary_array<R: Repr>(
        &self,
        op: BinOp,
        rhs: &DataArrayBase<R>,
        policy: UnitPolicy,
    ) -> Result<Dataset> {
        self.zip_with_array(rhs, |v, o| v.binary(op, o, policy))
    }

    /// Compute `self op rhs` for the data variables that both datasets have; see the module
    /// documentation.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::binary`].
    pub fn binary<R: Repr>(
        &self,
        op: BinOp,
        rhs: &DatasetBase<R>,
        policy: UnitPolicy,
    ) -> Result<Dataset> {
        self.zip_with_dataset(rhs, |a, b| a.binary(op, b, policy))
    }

    /// Compute `self op scalar` for every data variable.
    /// The scalar is a bare number, so the unit rules are as for data arrays.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::binary_scalar`].
    pub fn binary_scalar(&self, op: BinOp, scalar: f64) -> Result<Dataset> {
        self.apply(|v| v.binary_scalar(op, scalar))
    }

    /// Compare every data variable elementwise with a data array.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::compare`].
    pub fn compare_array<R: Repr>(&self, op: CmpOp, rhs: &DataArrayBase<R>) -> Result<Dataset> {
        self.zip_with_array(rhs, |v, o| v.compare(op, o))
    }

    /// Compare the data variables that both datasets have, elementwise.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::compare`].
    pub fn compare<R: Repr>(&self, op: CmpOp, rhs: &DatasetBase<R>) -> Result<Dataset> {
        self.zip_with_dataset(rhs, |a, b| a.compare(op, b))
    }

    /// Apply a logical operation to every data variable and a boolean data array.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::logical`].
    pub fn logical_array<R: Repr>(&self, op: LogicOp, rhs: &DataArrayBase<R>) -> Result<Dataset> {
        self.zip_with_array(rhs, |v, o| v.logical(op, o))
    }

    /// Apply a logical operation to the data variables that both datasets have.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::logical`].
    pub fn logical<R: Repr>(&self, op: LogicOp, rhs: &DatasetBase<R>) -> Result<Dataset> {
        self.zip_with_dataset(rhs, |a, b| a.logical(op, b))
    }

    /// Return the logical negation of every data variable, which must be boolean.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::logical_not`].
    pub fn logical_not(&self) -> Result<Dataset> {
        self.apply(|v| v.logical_not())
    }

    /// Apply [`DataArrayBase::math`] to every data variable.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::math`].
    pub fn math(&self, f: MathFn) -> Result<Dataset> {
        self.apply(|v| v.math(f))
    }

    /// Apply [`DataArrayBase::pow`] to every data variable.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::pow`].
    pub fn pow(&self, e: f64) -> Result<Dataset> {
        self.apply(|v| v.pow(e))
    }

    /// Keep the values of every data variable where `cond`, a boolean data array, holds, and NaN
    /// or NaT elsewhere.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::where_`].
    pub fn where_array<R: Repr>(&self, cond: &DataArrayBase<R>) -> Result<Dataset> {
        self.zip_with_array(cond, |v, c| v.where_(c))
    }

    /// Keep the values where the variable of the same name in `cond`, a dataset of booleans,
    /// holds.
    ///
    /// # Errors
    /// The same errors as [`DataArrayBase::where_`].
    pub fn where_dataset<R: Repr>(&self, cond: &DatasetBase<R>) -> Result<Dataset> {
        self.zip_with_dataset(cond, |v, c| v.where_(c))
    }

    /// Return where every data variable is missing, which is NaN or NaT.
    ///
    /// # Errors
    /// [`crate::CoreError::Read`] if lazy data cannot be read.
    pub fn isnull(&self) -> Result<Dataset> {
        self.apply(|v| v.isnull())
    }

    /// Return where every data variable is present.
    ///
    /// # Errors
    /// The same errors as [`isnull`](Self::isnull).
    pub fn notnull(&self) -> Result<Dataset> {
        self.apply(|v| v.notnull())
    }
}

/// Implements `+ - * /` for datasets, as for data arrays.
/// The other operand is a dataset, a data array or a number, and a number may be on either side.
/// Either operand may also be a `Result`.
macro_rules! impl_ds_ops {
    ($($tr:ident $m:ident $op:ident),*) => {$(
        impl<S: Repr, R: Repr> std::ops::$tr<&DatasetBase<R>> for &DatasetBase<S> {
            type Output = Result<Dataset>;
            fn $m(self, rhs: &DatasetBase<R>) -> Result<Dataset> {
                self.binary(BinOp::$op, rhs, UnitPolicy::Strict)
            }
        }
        impl<R: Repr> std::ops::$tr<&DatasetBase<R>> for Result<Dataset> {
            type Output = Result<Dataset>;
            fn $m(self, rhs: &DatasetBase<R>) -> Result<Dataset> {
                self?.binary(BinOp::$op, rhs, UnitPolicy::Strict)
            }
        }
        impl<S: Repr, R: Repr> std::ops::$tr<&DataArrayBase<R>> for &DatasetBase<S> {
            type Output = Result<Dataset>;
            fn $m(self, rhs: &DataArrayBase<R>) -> Result<Dataset> {
                self.binary_array(BinOp::$op, rhs, UnitPolicy::Strict)
            }
        }
        impl<S: Repr> std::ops::$tr<f64> for &DatasetBase<S> {
            type Output = Result<Dataset>;
            fn $m(self, rhs: f64) -> Result<Dataset> {
                self.binary_scalar(BinOp::$op, rhs)
            }
        }
        impl<S: Repr> std::ops::$tr<&DatasetBase<S>> for f64 {
            type Output = Result<Dataset>;
            fn $m(self, rhs: &DatasetBase<S>) -> Result<Dataset> {
                rhs.apply(|v| std::ops::$tr::$m(self, v))
            }
        }
    )*};
}

impl_ds_ops!(Add add Add, Sub sub Sub, Mul mul Mul, Div div Div);

impl<S: Repr> std::ops::Neg for &DatasetBase<S> {
    type Output = Result<Dataset>;
    fn neg(self) -> Result<Dataset> {
        self.math(MathFn::Neg)
    }
}

impl<S: Repr> std::ops::Not for &DatasetBase<S> {
    type Output = Result<Dataset>;
    fn not(self) -> Result<Dataset> {
        self.logical_not()
    }
}
