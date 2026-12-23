//! The [`DataArrayBase`] type: a variable with a name and coordinates.

use annoray_units::Unit;
use indexmap::IndexMap;
use ndarray::{ArrayD, ArrayViewD, ArrayViewMutD};

use crate::select::{isel_map, label_indexers, merge_sizes, named_indexers};
use crate::variable::positional_to_named;
use crate::{
    AttrValue, Attrs, CoreError, DType, Element, IntoIndexer, IntoLabelIndexer, Name, Owned, Repr,
    ReprMut, Result, Variable, VariableBase, VariableView, VariableViewMut, View, ViewMut,
};

/// Coordinates, held in the coordinate representation of `S`.
pub type Coords<S> = IndexMap<Name, VariableBase<<S as Repr>::Coord>>;

/// A labelled n-dimensional array: a [`VariableBase`] with a name and coordinates.
///
/// The aliases [`DataArray`], [`DataArrayView`] and [`DataArrayViewMut`] name its forms.
/// In a mutable view only the data can be written, and the coordinates are shared views.
pub struct DataArrayBase<S: Repr> {
    pub(crate) name: Option<Name>,
    pub(crate) variable: VariableBase<S>,
    pub(crate) coords: Coords<S>,
}

/// A data array that owns its data and coordinates.
pub type DataArray = DataArrayBase<Owned>;
/// A shared view of a data array.
pub type DataArrayView<'a> = DataArrayBase<View<'a>>;
/// A view whose data can be modified, with read-only coordinates.
pub type DataArrayViewMut<'a> = DataArrayBase<ViewMut<'a>>;

impl DataArray {
    /// Create a data array without a name or coordinates.
    #[must_use]
    pub fn new(variable: Variable) -> Self {
        Self {
            name: None,
            variable,
            coords: IndexMap::new(),
        }
    }

    /// Create a data array from dimension names and an array.
    ///
    /// # Errors
    /// The same errors as [`Variable::new`].
    pub fn from_array<T, D>(dims: D, data: ArrayD<T>) -> Result<Self>
    where
        T: Element,
        D: IntoIterator,
        D::Item: Into<Name>,
    {
        Ok(Self::new(Variable::new(dims, data)?))
    }

    /// Create a 0-dimensional array holding `value`, such as a quantity with
    /// [`with_unit`](Self::with_unit).
    ///
    /// # Errors
    /// The function does not fail in practice; the `Result` matches
    /// [`from_array`](Self::from_array).
    pub fn scalar<T: Element>(value: T) -> Result<Self> {
        Ok(Self::new(Variable::new(
            Vec::<Name>::new(),
            ndarray::ArrayD::from_elem(ndarray::IxDyn(&[]), value),
        )?))
    }

    /// Return an independent copy, in which every loaded value has memory of its own.
    /// A [`clone`](Clone::clone), in contrast, shares the memory until one of the two is written
    /// to.
    #[must_use]
    pub fn deep_copy(&self) -> Self {
        let mut out = self.clone();
        out.variable = out.variable.deep_copy();
        for c in out.coords.values_mut() {
            *c = c.deep_copy();
        }
        out
    }

    /// Set the name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<Name>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set the unit of the data.
    #[must_use]
    pub fn with_unit(mut self, unit: Unit) -> Self {
        self.variable = self.variable.with_unit(unit);
        self
    }

    /// Add attributes to the data.
    #[must_use]
    pub fn with_attrs<K: Into<Name>, V: Into<AttrValue>>(
        mut self,
        attrs: impl IntoIterator<Item = (K, V)>,
    ) -> Self {
        self.variable = self.variable.with_attrs(attrs);
        self
    }

    /// Add or replaces a coordinate.
    /// Its dimensions must be dimensions of the data, with the same lengths.
    ///
    /// # Errors
    /// [`CoreError::CoordDimNotInData`] or [`CoreError::DimLengthMismatch`].
    pub fn with_coord(mut self, name: impl Into<Name>, coord: Variable) -> Result<Self> {
        let name = name.into();
        for d in coord.dims() {
            if !self.variable.dims().contains(d) {
                return Err(CoreError::CoordDimNotInData {
                    coord: name,
                    dim: d.clone(),
                });
            }
        }
        let mut sizes: IndexMap<Name, usize> =
            self.variable.sizes().map(|(d, n)| (d.clone(), n)).collect();
        merge_sizes(&mut sizes, &coord)?;
        self.coords.insert(name, coord);
        Ok(self)
    }

    /// Add a 1-D dimension coordinate named after its dimension, as in
    /// `with_dim_coord("time", array)`.
    ///
    /// # Errors
    /// The same errors as [`with_coord`](Self::with_coord).
    pub fn with_dim_coord<T: Element>(
        self,
        dim: impl Into<Name>,
        values: ndarray::Array1<T>,
    ) -> Result<Self> {
        let dim = dim.into();
        let coord = Variable::new([dim.clone()], values.into_dyn())?;
        self.with_coord(dim, coord)
    }

    /// Return mutable access to the attributes.
    pub fn attrs_mut(&mut self) -> &mut Attrs {
        self.variable.attrs_mut()
    }

    /// Replace the unit and returns the previous unit.
    pub fn set_unit(&mut self, unit: Option<Unit>) -> Option<Unit> {
        self.variable.set_unit(unit)
    }

    /// Split the array into its name, variable and coordinates.
    #[must_use]
    pub fn into_parts(self) -> (Option<Name>, Variable, IndexMap<Name, Variable>) {
        (self.name, self.variable, self.coords)
    }
}

impl<S: Repr> DataArrayBase<S> {
    /// Assemble a data array from parts already known to be consistent.
    pub(crate) fn from_parts(
        name: Option<Name>,
        variable: VariableBase<S>,
        coords: Coords<S>,
    ) -> Self {
        Self {
            name,
            variable,
            coords,
        }
    }

    /// Return the name, if any.
    #[must_use]
    pub fn name(&self) -> Option<&Name> {
        self.name.as_ref()
    }

    /// Return the underlying variable.
    #[must_use]
    pub fn variable(&self) -> &VariableBase<S> {
        &self.variable
    }

    /// Return the dimension names, in axis order.
    #[must_use]
    pub fn dims(&self) -> &[Name] {
        self.variable.dims()
    }

    /// Return the number of dimensions.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.variable.ndim()
    }

    /// Return the length of each axis.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        self.variable.shape()
    }

    /// Return `(name, length)` for each dimension.
    pub fn sizes(&self) -> impl Iterator<Item = (&Name, usize)> {
        self.variable.sizes()
    }

    /// Return the length of dimension `dim`.
    ///
    /// # Errors
    /// [`CoreError::NoSuchDim`] if the array has no dimension `dim`.
    pub fn len_of(&self, dim: &str) -> Result<usize> {
        self.variable.len_of(dim)
    }

    /// Return the total number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.variable.len()
    }

    /// Return whether the array has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.variable.is_empty()
    }

    /// Return the element type.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.variable.dtype()
    }

    /// Return the unit of the data, if known.
    #[must_use]
    pub fn unit(&self) -> Option<&Unit> {
        self.variable.unit()
    }

    /// Return the attributes of the data.
    #[must_use]
    pub fn attrs(&self) -> &Attrs {
        self.variable.attrs()
    }

    /// Return the data as a typed ndarray view.
    ///
    /// # Errors
    /// [`CoreError::DTypeMismatch`] if the data is not of element type `T`.
    pub fn data<T: Element>(&self) -> Result<ArrayViewD<'_, T>> {
        self.variable.data()
    }

    /// Return the values as one slice in row-major order, borrowed when they are stored that way;
    /// see [`VariableBase::values_slice`].
    ///
    /// # Errors
    /// The same errors as [`VariableBase::values_slice`].
    pub fn values_slice<T: Element>(&self) -> Result<std::borrow::Cow<'_, [T]>> {
        self.variable.values_slice()
    }

    /// Return numbers and booleans as `f64`, as xarray's `.astype(float)` does; NaN stays NaN.
    ///
    /// # Errors
    /// The same errors as [`VariableBase::to_f64`].
    pub fn to_f64(&self) -> Result<ndarray::ArrayD<f64>> {
        self.variable.to_f64()
    }

    /// Return the coordinates.
    #[must_use]
    pub fn coords(&self) -> &Coords<S> {
        &self.coords
    }

    /// Return the coordinate `name`.
    ///
    /// # Errors
    /// [`CoreError::NoSuchVariable`] if no coordinate is named `name`.
    pub fn coord(&self, name: &str) -> Result<&VariableBase<S::Coord>> {
        self.coords
            .get(name)
            .ok_or_else(|| CoreError::NoSuchVariable(name.into()))
    }

    /// Return a shared view.
    #[must_use]
    pub fn view(&self) -> DataArrayView<'_> {
        DataArrayBase {
            name: self.name.clone(),
            variable: self.variable.view(),
            coords: self
                .coords
                .iter()
                .map(|(k, v)| (k.clone(), v.view()))
                .collect(),
        }
    }

    /// Copy the array into an owned data array.
    #[must_use]
    pub fn to_owned(&self) -> DataArray {
        DataArrayBase {
            name: self.name.clone(),
            variable: self.variable.to_owned(),
            coords: self
                .coords
                .iter()
                .map(|(k, v)| (k.clone(), v.to_owned()))
                .collect(),
        }
    }

    /// Select by dimension name and position, returning a view.
    /// The coordinates are sliced with the data.
    ///
    /// # Errors
    /// [`CoreError::NoSuchDim`] or an indexing error.
    pub fn isel<I, K, X>(&self, indexers: I) -> Result<DataArrayView<'_>>
    where
        I: IntoIterator<Item = (K, X)>,
        K: AsRef<str>,
        X: IntoIndexer,
    {
        self.view().isel_move(indexers)
    }

    /// Select by position, returning a view.
    ///
    /// # Errors
    /// The same errors as [`VariableBase::isel_pos`].
    pub fn isel_pos<I>(&self, indexers: I) -> Result<DataArrayView<'_>>
    where
        I: IntoIterator,
        I::Item: IntoIndexer,
    {
        self.view().isel_pos_move(indexers)
    }

    /// Select by coordinate label, returning a view.
    /// Slices are inclusive at both ends.
    ///
    /// # Errors
    /// [`CoreError::NoIndex`] if a dimension has no coordinate.
    /// [`CoreError::LabelNotFound`], [`CoreError::NotMonotonic`], [`CoreError::InvalidLabel`], or a
    /// unit error.
    pub fn sel<I, K, X>(&self, indexers: I) -> Result<DataArrayView<'_>>
    where
        I: IntoIterator<Item = (K, X)>,
        K: AsRef<str>,
        X: IntoLabelIndexer,
    {
        self.view().sel_move(indexers)
    }

    /// Perform [`isel`](Self::isel), consuming `self` and keeping its representation.
    ///
    /// # Errors
    /// The same errors as [`isel`](Self::isel).
    pub fn isel_move<I, K, X>(self, indexers: I) -> Result<Self>
    where
        I: IntoIterator<Item = (K, X)>,
        K: AsRef<str>,
        X: IntoIndexer,
    {
        let ix = named_indexers(indexers, &|d| self.variable.dims().iter().any(|x| x == d))?;
        Ok(Self {
            name: self.name,
            variable: self.variable.isel_move(ix.iter().cloned())?,
            coords: isel_map(self.coords, &ix)?,
        })
    }

    /// Perform [`isel_pos`](Self::isel_pos), consuming `self`.
    ///
    /// # Errors
    /// The same errors as [`isel_pos`](Self::isel_pos).
    pub fn isel_pos_move<I>(self, indexers: I) -> Result<Self>
    where
        I: IntoIterator,
        I::Item: IntoIndexer,
    {
        let named = positional_to_named(self.variable.dims(), indexers)?;
        self.isel_move(named)
    }

    /// Perform [`sel`](Self::sel), consuming `self`.
    ///
    /// # Errors
    /// The same errors as [`sel`](Self::sel).
    pub fn sel_move<I, K, X>(self, indexers: I) -> Result<Self>
    where
        I: IntoIterator<Item = (K, X)>,
        K: AsRef<str>,
        X: IntoLabelIndexer,
    {
        let ix = label_indexers(
            indexers,
            &|d| self.variable.dims().iter().any(|x| x == d),
            &self.coords,
        )?;
        self.isel_move(ix)
    }
}

impl<S: Repr> DataArrayBase<S> {
    /// Copy the elements at `indices` along `dim`, as fancy indexing does.
    /// The coordinates along `dim` are taken as well.
    /// Returns owned data.
    ///
    /// # Errors
    /// The same errors as [`VariableBase::take`].
    pub fn take(&self, dim: &str, indices: &[isize]) -> Result<DataArray> {
        let coords = self
            .coords
            .iter()
            .map(|(k, c)| {
                Ok((
                    k.clone(),
                    if c.dims().iter().any(|d| d == dim) {
                        c.take(dim, indices)?
                    } else {
                        c.to_owned()
                    },
                ))
            })
            .collect::<Result<_>>()?;
        Ok(DataArrayBase {
            name: self.name.clone(),
            variable: self.variable.take(dim, indices)?,
            coords,
        })
    }

    /// Select a list of labels along `dim`, as fancy label indexing does.
    /// Each item may be a label, matched exactly, or any [`LabelIndexer`](crate::LabelIndexer),
    /// such as `nearest`.
    ///
    /// # Errors
    /// The same errors as [`sel`](Self::sel).
    pub fn sel_take<L: IntoLabelIndexer>(
        &self,
        dim: &str,
        labels: impl IntoIterator<Item = L>,
    ) -> Result<DataArray> {
        let labels = labels
            .into_iter()
            .map(IntoLabelIndexer::into_label_indexer)
            .collect::<Result<Vec<_>>>()?;
        let pos = crate::select::label_positions(&self.coords, dim, labels)?;
        self.take(dim, &pos)
    }
}

impl DataArray {
    /// Return the array with `attrs` as its attributes, for results that keep the attributes of
    /// their source, as with xarray's default `keep_attrs`.
    pub(crate) fn with_attrs_from(mut self, attrs: &crate::Attrs) -> Self {
        *self.attrs_mut() = attrs.clone();
        self
    }
}

impl<S: ReprMut> DataArrayBase<S> {
    /// Return a mutable view, in which the data is writable and the coordinates are shared.
    #[must_use]
    pub fn view_mut(&mut self) -> DataArrayViewMut<'_> {
        DataArrayBase {
            name: self.name.clone(),
            variable: self.variable.view_mut(),
            coords: self
                .coords
                .iter()
                .map(|(k, v)| (k.clone(), v.view()))
                .collect(),
        }
    }

    /// Return the data as a typed mutable ndarray view.
    ///
    /// # Errors
    /// [`CoreError::DTypeMismatch`] if the data is not of element type `T`.
    pub fn data_mut<T: Element>(&mut self) -> Result<ArrayViewMutD<'_, T>> {
        self.variable.data_mut()
    }

    /// Return a mutable view of the variable.
    #[must_use]
    pub fn variable_mut(&mut self) -> VariableViewMut<'_> {
        self.variable.view_mut()
    }

    /// Perform [`isel`](DataArrayBase::isel), returning a mutable view.
    ///
    /// # Errors
    /// The same errors as [`isel`](DataArrayBase::isel).
    pub fn isel_mut<I, K, X>(&mut self, indexers: I) -> Result<DataArrayViewMut<'_>>
    where
        I: IntoIterator<Item = (K, X)>,
        K: AsRef<str>,
        X: IntoIndexer,
    {
        self.view_mut().isel_move(indexers)
    }

    /// Perform [`isel_pos`](DataArrayBase::isel_pos), returning a mutable view.
    ///
    /// # Errors
    /// The same errors as [`isel_pos`](DataArrayBase::isel_pos).
    pub fn isel_pos_mut<I>(&mut self, indexers: I) -> Result<DataArrayViewMut<'_>>
    where
        I: IntoIterator,
        I::Item: IntoIndexer,
    {
        self.view_mut().isel_pos_move(indexers)
    }

    /// Perform [`sel`](DataArrayBase::sel), returning a mutable view.
    ///
    /// # Errors
    /// The same errors as [`sel`](DataArrayBase::sel).
    pub fn sel_mut<I, K, X>(&mut self, indexers: I) -> Result<DataArrayViewMut<'_>>
    where
        I: IntoIterator<Item = (K, X)>,
        K: AsRef<str>,
        X: IntoLabelIndexer,
    {
        self.view_mut().sel_move(indexers)
    }
}

impl Clone for DataArray {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            variable: self.variable.clone(),
            coords: self.coords.clone(),
        }
    }
}

impl Clone for DataArrayView<'_> {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            variable: self.variable.clone(),
            coords: self.coords.clone(),
        }
    }
}

impl From<Variable> for DataArray {
    fn from(v: Variable) -> Self {
        Self::new(v)
    }
}

impl<'a> From<VariableView<'a>> for DataArrayView<'a> {
    fn from(v: VariableView<'a>) -> Self {
        Self {
            name: None,
            variable: v,
            coords: IndexMap::new(),
        }
    }
}
