//! Renaming the variables and dimensions of a dataset (`rename`, `rename_vars` and `rename_dims`
//! of xarray), adding a dimension to every data variable (`expand_dims`), and dropping the
//! coordinates of a data array (`drop_vars`).
//!
//! Renames apply all at once, so two names can be swapped.
//! A coordinate renamed away from the name of its dimension stops being the index of that
//! dimension, whereas xarray keeps the index under the new name.
//! [`DatasetBase::swap_dims`] makes it the index again.

use indexmap::IndexMap;

use crate::{
    CoreError, DataArray, DataArrayBase, Dataset, DatasetBase, Name, Repr, Result, Variable,
};

/// Return the new name of `name` under `pairs`, or `name` itself.
fn renamed(pairs: &[(&str, &str)], name: &Name) -> Name {
    pairs
        .iter()
        .find(|(old, _)| name == *old)
        .map_or_else(|| name.clone(), |(_, new)| Name::from(*new))
}

impl<S: Repr> DatasetBase<S> {
    /// Rename variables (data variables and coordinates) and dimensions, `old → new`.
    /// A name may be both a variable and a dimension, and both are then renamed.
    ///
    /// # Errors
    /// [`CoreError::NoSuchVariable`] for a name that is neither; [`CoreError::NameConflict`] or
    /// [`CoreError::DuplicateDim`] if a new name is taken.
    pub fn rename(&self, pairs: &[(&str, &str)]) -> Result<Dataset> {
        let dims = self.dims();
        for (old, _) in pairs {
            if !self.contains(old) && !dims.iter().any(|d| d == *old) {
                return Err(CoreError::NoSuchVariable(Name::from(*old)));
            }
        }
        let (vars, dim_pairs): (Vec<_>, Vec<_>) = (
            pairs
                .iter()
                .copied()
                .filter(|(o, _)| self.contains(o))
                .collect(),
            pairs
                .iter()
                .copied()
                .filter(|(o, _)| dims.iter().any(|d| d == *o))
                .collect(),
        );
        self.renamed(&vars, &dim_pairs)
    }

    /// Rename variables (data variables and coordinates), `old → new`, keeping the dimensions.
    ///
    /// # Errors
    /// [`CoreError::NoSuchVariable`] for a name that is not a variable, and
    /// [`CoreError::NameConflict`] if a new name is taken.
    pub fn rename_vars(&self, pairs: &[(&str, &str)]) -> Result<Dataset> {
        if let Some((old, _)) = pairs.iter().find(|(o, _)| !self.contains(o)) {
            return Err(CoreError::NoSuchVariable(Name::from(*old)));
        }
        self.renamed(pairs, &[])
    }

    /// Rename dimensions, `old → new`, keeping the variable names.
    /// A dimension coordinate stays, along the renamed dimension.
    ///
    /// # Errors
    /// [`CoreError::NoSuchDim`] for a name that is not a dimension, and [`CoreError::DuplicateDim`]
    /// if
    /// a new name is already a dimension.
    pub fn rename_dims(&self, pairs: &[(&str, &str)]) -> Result<Dataset> {
        let dims = self.dims();
        if let Some((old, _)) = pairs.iter().find(|(o, _)| !dims.iter().any(|d| d == *o)) {
            return Err(CoreError::NoSuchDim(Name::from(*old)));
        }
        self.renamed(&[], pairs)
    }

    fn renamed(&self, vars: &[(&str, &str)], dims: &[(&str, &str)]) -> Result<Dataset> {
        // A new dimension name may only be one that is renamed away.
        for d in self.dims() {
            let after = renamed(dims, &d);
            if after != d {
                continue;
            }
            if let Some((old, _)) = dims.iter().find(|(o, n)| *n == d.as_str() && *o != *n) {
                return Err(CoreError::InvalidReduction(format!(
                    "cannot rename dimension {old:?} to {d:?}: {d:?} is already a dimension"
                )));
            }
        }
        let mut seen: IndexMap<Name, ()> = IndexMap::new();
        for k in self.coords().keys().chain(self.data_vars().keys()) {
            if seen.insert(renamed(vars, k), ()).is_some() {
                return Err(CoreError::NameConflict(renamed(vars, k)));
            }
        }
        let map = |v: Variable| v.map_dims(|d| renamed(dims, d));
        let mut out = Dataset::new();
        for (k, c) in self.coords() {
            out.add_coord(renamed(vars, k), map(c.to_owned())?)?;
        }
        for (k, v) in self.data_vars() {
            out.add_var(renamed(vars, k), map(v.to_owned())?)?;
        }
        *out.attrs_mut() = self.attrs().clone();
        Ok(out)
    }

    /// Add a new dimension `dim` of length 1 to every data variable, at position `axis` (counted
    /// from
    /// the end when negative).
    /// Coordinates are unchanged, except a scalar coordinate named `dim`, which becomes the
    /// coordinate
    /// of the dimension.
    ///
    /// # Errors
    /// [`CoreError::DuplicateDim`] if the dataset has the dimension, and
    /// [`CoreError::InvalidReduction`] for an axis out of range for a variable.
    pub fn expand_dims(&self, dim: &str, axis: isize) -> Result<Dataset> {
        let name = Name::from(dim);
        if self.dims().contains(&name) {
            return Err(CoreError::DuplicateDim(name));
        }
        let mut out = Dataset::new();
        for (k, c) in self.coords() {
            let c = if *k == name && c.ndim() == 0 {
                c.expand_dims(dim, 0)?
            } else {
                c.to_owned()
            };
            out.add_coord(k.clone(), c)?;
        }
        for (k, v) in self.data_vars() {
            out.add_var(k.clone(), v.expand_dims(dim, axis)?)?;
        }
        *out.attrs_mut() = self.attrs().clone();
        Ok(out)
    }
}

impl<S: Repr> DataArrayBase<S> {
    /// Return the data array without the named coordinates (`DataArray.drop_vars` of xarray).
    /// A dimension coordinate may be dropped, which leaves the dimension without labels.
    ///
    /// # Errors
    /// [`CoreError::NoSuchVariable`] for a name that is not a coordinate.
    pub fn drop_coords(&self, names: &[&str]) -> Result<DataArray> {
        if let Some(n) = names.iter().find(|n| !self.coords().contains_key(**n)) {
            return Err(CoreError::NoSuchVariable(Name::from(*n)));
        }
        let coords = self
            .coords()
            .iter()
            .filter(|(k, _)| !names.contains(&k.as_str()))
            .map(|(k, c)| (k.clone(), c.to_owned()))
            .collect();
        Ok(DataArrayBase::from_parts(
            self.name().cloned(),
            self.variable().to_owned(),
            coords,
        ))
    }
}
