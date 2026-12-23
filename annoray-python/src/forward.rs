//! Exposes methods implemented in Python on the native classes.
//! The pandas and dict conversions are in `annoray._pandas`.
//! The compositions of native operations are in `annoray._methods`.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};

use crate::native::{PyDataArray, PyDataset, PyGroupBy};
use crate::tree::PyDataTree;

/// Call `<module>.<func>(*first, *args, **kwargs)`.
fn forward<'py>(
    py: Python<'py>,
    module: &str,
    func: &str,
    first: Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut all = vec![first];
    all.extend(args.iter());
    py.import(module)?
        .getattr(func)?
        .call(PyTuple::new(py, all)?, kwargs)
}

macro_rules! forwarders {
    ($ty:ident, $module:literal: $($(#[$doc:meta])* $method:ident => $func:literal),* $(,)?) => {
        #[pymethods]
        impl $ty {
            $(
                $(#[$doc])*
                #[pyo3(signature = (*args, **kwargs))]
                fn $method<'py>(
                    slf: &Bound<'py, Self>,
                    args: &Bound<'py, PyTuple>,
                    kwargs: Option<&Bound<'py, PyDict>>,
                ) -> PyResult<Bound<'py, PyAny>> {
                    forward(slf.py(), $module, $func, slf.clone().into_any(), args, kwargs)
                }
            )*
        }
    };
}

macro_rules! constructors {
    ($ty:ident: $($(#[$doc:meta])* $method:ident => $func:literal),* $(,)?) => {
        #[pymethods]
        impl $ty {
            $(
                $(#[$doc])*
                #[classmethod]
                #[pyo3(signature = (*args, **kwargs))]
                fn $method<'py>(
                    cls: &Bound<'py, PyType>,
                    args: &Bound<'py, PyTuple>,
                    kwargs: Option<&Bound<'py, PyDict>>,
                ) -> PyResult<Bound<'py, PyAny>> {
                    let py = cls.py();
                    py.import("annoray._pandas")?.getattr($func)?.call(args, kwargs)
                }
            )*
        }
    };
}

forwarders!(PyDataArray, "annoray._pandas":
    /// Converts the array into a pandas object.
    /// A 0-D array becomes a scalar array, a 1-D array a Series, and a 2-D array a DataFrame.
    /// The unit is stored in `.attrs["units"]`.
    to_pandas => "da_to_pandas",
    /// Converts the array into a Series indexed by the dimensions, with a MultiIndex for several.
    to_series => "da_to_series",
    /// Converts the array into a DataFrame indexed by the dimensions.
    /// The data and the non-index coordinates are the columns.
    /// `name=` names an unnamed array, and `dim_order=` orders the dimensions.
    to_dataframe => "da_to_dataframe",
    /// Converts the array into a dict of plain Python data.
    /// `data` is `"list"`, `"array"`, or `False` for the dtype and shape only.
    /// The unit is the `"units"` attribute.
    to_dict => "da_to_dict",
);

forwarders!(PyDataset, "annoray._pandas":
    /// Converts the dataset into a DataFrame indexed by the dimensions.
    /// Every variable, non-index coordinates included, is broadcast to them as a column.
    /// Units are stored in `.attrs["units"]`.
    to_dataframe => "ds_to_dataframe",
    /// Converts a one-dimensional dataset into a DataFrame, or a 0-D dataset into a Series.
    to_pandas => "ds_to_pandas",
    /// Converts the dataset into a dict of plain Python data; see `DataArray.to_dict`.
    to_dict => "ds_to_dict",
);

constructors!(PyDataArray:
    /// Creates a `DataArray` from a pandas Series.
    /// A MultiIndex becomes several dimensions, filled with NaN where combinations are missing.
    /// Units are taken from `.attrs["units"]`.
    from_series => "da_from_series",
    /// Creates a `DataArray` from a dict as `to_dict` or xarray makes it.
    from_dict => "da_from_dict",
);

constructors!(PyDataset:
    /// Creates a `Dataset` from a pandas DataFrame.
    /// The index becomes the dimensions, and the columns become the variables.
    /// Units are taken from `.attrs["units"]`.
    from_dataframe => "ds_from_dataframe",
    /// Creates a `Dataset` from a dict as `to_dict` or xarray makes it.
    from_dict => "ds_from_dict",
);

macro_rules! getters {
    ($ty:ident: $($rest:tt)*) => {
        getters!($ty, "annoray._methods": $($rest)*);
    };
    ($ty:ident, $module:literal: $($(#[$doc:meta])* $method:ident => $func:literal),* $(,)?) => {
        #[pymethods]
        impl $ty {
            $(
                $(#[$doc])*
                #[getter]
                fn $method<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
                    let py = slf.py();
                    forward(py, $module, $func, slf.clone().into_any(), &PyTuple::empty(py), None)
                }
            )*
        }
    };
}

forwarders!(PyDataArray, "annoray._methods":
    /// Returns a copy with the values at positions replaced: `da.put(value, time=3)`.
    /// Another example is `da.put(q, {"x": [0, 2], "y": slice(1, None)})`; keys are as for `isel`.
    /// The original is unchanged, because the values of annoray are immutable.
    /// `value` is a `DataArray`, a number, a quantity, or an array shaped like the selection.
    /// A `DataArray` is broadcast by dimension name.
    /// Its dimension coordinates must match those of the selection.
    /// The value is converted into the unit of the array.
    /// Beside a unit, a bare number is accepted only as NaN.
    /// A bare 0 is also accepted in a ratio-scale or logarithmic unit.
    /// The element type never changes, so an integer array accepts only exact integers that fit.
    /// A position may not repeat.
    put => "da_put",
    /// Applies `put` with labels: `da.put_sel(Quantity(0, "degC"), time="2001-07-01")`.
    /// Keys are as for `sel`, with `method=` and `tolerance=`.
    put_sel => "da_put_sel",
    /// Returns the first `n` positions along each dimension, 5 by default: `da.head(x=2)`.
    head => "head",
    /// Returns the last `n` positions along each dimension, 5 by default.
    tail => "tail",
    /// Returns every `n`-th position along each dimension.
    thin => "thin",
    /// Drops positions: `da.drop_isel(x=[0, 2])`.
    drop_isel => "drop_isel",
    /// Turns non-index coordinates into data variables of a dataset.
    /// With `drop=True`, they are dropped instead.
    reset_coords => "reset_coords",
    /// Converts the array into a dataset of one variable (`name=`), or of one per label of `dim`.
    to_dataset => "da_to_dataset",
    /// Interpolates onto the dimension coordinates of another object.
    interp_like => "interp_like",
    /// Reindexes onto the dimension coordinates of another object.
    reindex_like => "reindex_like",
    /// Fills gaps and missing labels from `other`, with an outer join.
    /// Units are converted.
    combine_first => "combine_first",
    /// Replaces missing values with a number, a quantity or an array.
    /// Beside a unit, only the number 0 is accepted.
    fillna => "fillna",
    /// Pads along dimensions with the modes of NumPy: `da.pad(x=(1, 2), mode="edge")`.
    pad => "pad",
    /// Ranks the values along a dimension, with ties averaged and NaN kept.
    /// The result has no unit.
    rank => "rank",
    /// Creates cumulative reductions: `da.cumulative("t").mean()`.
    cumulative => "cumulative",
    /// Applies `func(values, axis=…)` over dimensions.
    /// The unit is kept unless `output_units=` is given.
    reduce => "reduce",
    /// Returns the pandas index of a dimension.
    get_index => "get_index",
    /// Has no effect without dask, and returns the array.
    /// Files are read lazily regardless.
    chunk => "chunk",
    /// Has no effect without dask, and returns the object.
    persist => "persist",
    /// Writes the array as a one-variable netCDF file.
    to_netcdf => "da_to_netcdf",
    /// Writes the array as a one-variable Zarr store.
    to_zarr => "da_to_zarr",
    /// Calls `func(self, *args, **kwargs)` on one block, as there is no dask.
    map_blocks => "map_blocks",
);

forwarders!(PyDataset, "annoray._methods":
    /// Returns the first `n` positions along each dimension, 5 by default.
    head => "head",
    /// Returns the last `n` positions along each dimension, 5 by default.
    tail => "tail",
    /// Returns every `n`-th position along each dimension.
    thin => "thin",
    /// Drops positions: `ds.drop_isel(x=[0, 2])`.
    drop_isel => "drop_isel",
    /// Drops every variable along the named dimensions.
    drop_dims => "drop_dims",
    /// Turns non-index coordinates into data variables.
    /// With `drop=True`, they are dropped instead.
    reset_coords => "reset_coords",
    /// Selects the data variables whose attributes match: `ds.filter_by_attrs(units="m")`.
    filter_by_attrs => "filter_by_attrs",
    /// Stacks the data variables along a new dimension `"variable"`.
    to_dataarray => "to_dataarray",
    /// Behaves as `to_dataarray`.
    to_array => "to_dataarray",
    /// Interpolates onto the dimension coordinates of another object.
    interp_like => "interp_like",
    /// Reindexes onto the dimension coordinates of another object.
    reindex_like => "reindex_like",
    /// Fills gaps from `other` variable by variable, with an outer join.
    combine_first => "combine_first",
    /// Replaces missing values with a number, a quantity, or values per variable.
    /// Values per variable are given as a `Dataset` or a dict.
    fillna => "fillna",
    /// Pads along dimensions, in every variable and coordinate.
    pad => "pad",
    /// Ranks the values along a dimension, in the variables that have it.
    rank => "rank",
    /// Applies `func(values, axis=…)` over dimensions, variable by variable.
    reduce => "reduce",
    /// Returns the pandas index of a dimension.
    get_index => "get_index",
    /// Has no effect without dask, and returns the object.
    chunk => "chunk",
    /// Has no effect without dask, and returns the object.
    persist => "persist",
    /// Calls `func(self, *args, **kwargs)` on one block, as there is no dask.
    map_blocks => "map_blocks",
);

getters!(PyDataArray:
    /// Returns the size of the data in bytes.
    /// Lazy data is not read.
    nbytes => "nbytes",
    /// Maps each dimension with a coordinate to its pandas index.
    indexes => "indexes",
);

getters!(PyDataset:
    /// Returns the size of all variables in bytes.
    /// Lazy data is not read.
    nbytes => "nbytes",
    /// Maps each dimension with a coordinate to its pandas index.
    indexes => "indexes",
);

#[pymethods]
impl PyDataArray {
    /// `None`, because annoray does not use dask.
    #[getter]
    fn chunks(&self) -> Option<()> {
        None
    }
}

#[pymethods]
impl PyDataset {
    /// `{}`, because annoray does not use dask.
    #[getter]
    fn chunks<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        PyDict::new(py)
    }
}

#[pymethods]
impl PyDataArray {
    /// The vectorized string methods of text data: `da.str.upper()`, `da.str.contains("x")`.
    #[getter]
    fn str<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("annoray._strings")?
            .getattr("StringAccessor")?
            .call1((slf,))
    }
}

forwarders!(PyDataArray, "annoray._query":
    /// Selects the positions along dimensions where boolean expressions hold.
    /// An example is `da.query(x="x > 2")`.
    /// The expressions are unit-aware, and `Q(value, unit)` writes a quantity.
    query => "query",
);

forwarders!(PyDataset, "annoray._query":
    /// Selects the positions along dimensions where boolean expressions over variables hold.
    /// An example is `ds.query(x="a > 2 & lab == 'q'")`.
    /// The expressions are unit-aware, and `Q(value, unit)` writes a quantity.
    query => "query",
);

forwarders!(PyDataArray, "annoray._methods":
    /// Returns the positions that sort the values along a NumPy axis, with NaN last.
    /// The result has no unit.
    argsort => "argsort",
);

macro_rules! common_extras {
    ($ty:ident) => {
        forwarders!($ty, "annoray._methods":
            /// Pickles the object as a plain-data state: values, units, attributes and encoding.
            /// Lazy data is read.
            __reduce__ => "reduce_pickle",
            /// Returns a copy that shares the data, with attributes of its own.
            __copy__ => "shallow_copy",
            /// Returns a copy with data of its own.
            __deepcopy__ => "deepcopy",
            /// Has no effect.
            /// A file is released when the data read from it is dropped.
            close => "close",
            __enter__ => "enter",
            __exit__ => "exit_",
            /// Returns the text representation, for notebooks.
            _repr_html_ => "repr_html",
        );
        getters!($ty:
            /// Returns the real part, which for real data is the data itself.
            real => "real",
            /// Returns the imaginary part, which for real data is zeros.
            imag => "imag",
            /// Maps each dimension to its pandas index, as `indexes` does.
            xindexes => "indexes",
        );
        forwarders!($ty, "annoray._methods":
            /// Returns the complex conjugate, which for real data is the data itself.
            conj => "conj",
            /// Returns the complex conjugate, which for real data is the data itself.
            conjugate => "conj",
        );
    };
}

common_extras!(PyDataArray);
common_extras!(PyDataset);

forwarders!(PyDataset, "annoray._methods":
    /// Writes a summary like netCDF CDL to `buf`, which defaults to standard output.
    info => "info",
);

getters!(PyDataset:
    /// Maps the name of every variable, data variables and coordinates, to the variable.
    variables => "variables",
);

forwarders!(PyGroupBy, "annoray._methods":
    /// Applies `func(values, axis=…)` over each group.
    /// The reduction runs over the grouped dimension by default.
    reduce => "groupby_reduce",
    /// Computes the quantiles of each group.
    /// The quantiles run over the grouped dimension by default.
    quantile => "groupby_quantile",
);

forwarders!(PyDataArray, "annoray._methods":
    /// Drops positions whose label repeats.
    /// `keep` is `"first"`, `"last"` or `False`.
    drop_duplicates => "drop_duplicates",
);

forwarders!(PyDataset, "annoray._methods":
    /// Drops positions whose label repeats.
    /// `keep` is `"first"`, `"last"` or `False`.
    drop_duplicates => "drop_duplicates",
);

macro_rules! index_methods {
    ($ty:ident) => {
        forwarders!($ty, "annoray._methods":
            /// Makes a coordinate the index of a dimension: `ds.set_index(x="lab")`.
            set_index => "set_index",
            /// Removes dimension indexes, or drops them with `drop=True`.
            reset_index => "reset_index",
            /// Is not supported, because selection is by dimension coordinates.
            /// See `set_index`.
            set_xindex => "set_xindex",
        );
    };
}

index_methods!(PyDataArray);
index_methods!(PyDataset);

forwarders!(PyDataset, "annoray._methods":
    /// Is not supported, because the result requires a MultiIndex.
    to_stacked_array => "to_stacked_array",
);

getters!(PyDataTree, "annoray._tree":
    /// Maps each child name to its node.
    children => "children",
    /// Returns a copy of the dataset of this node, with the coordinates it inherits.
    ds => "ds",
    /// Behaves as `ds`.
    dataset => "ds",
    /// Returns the data variables, with inherited coordinates.
    data_vars => "data_vars",
    /// Returns the coordinates, inherited ones included.
    coords => "coords",
    /// Returns the dimensions, inherited ones included.
    dims => "dims",
    /// Maps each dimension to its length.
    sizes => "sizes",
    /// Returns the attributes of this node, as a dict whose changes apply to the node.
    attrs => "attrs",
    /// Returns the dataset encoding of this node (`unlimited_dims`), as a live dict.
    encoding => "encoding",
    /// Returns this node and every node below it, breadth first.
    subtree => "subtree",
    /// Returns every node below this one, breadth first.
    descendants => "descendants",
    /// Returns the nodes without children at or below this one.
    leaves => "leaves",
    /// Returns the ancestors, nearest first.
    parents => "parents",
    /// Returns this node and its ancestors, nearest first.
    lineage => "lineage",
    /// Returns the ancestors and this node, with the root first and this node last.
    ancestors => "ancestors",
    /// Returns the paths of `subtree`.
    groups => "groups",
    /// Returns the deepest level in the whole tree.
    depth => "depth",
    /// Returns the number of ancestors.
    level => "level",
    /// Returns the number of nodes at the level of this node, across the whole tree.
    width => "width",
    /// Tests whether this node has no children.
    is_leaf => "is_leaf",
    /// Tests whether this node has variables of its own.
    has_data => "has_data",
    /// Tests whether this node has attributes.
    has_attrs => "has_attrs",
    /// Tests whether this node has neither variables nor children.
    is_empty => "is_empty",
);

forwarders!(PyDataTree, "annoray._tree":
    /// Returns the path of this node relative to another node of the tree.
    relative_to => "relative_to",
    /// Tests whether another node is in the same tree.
    same_tree => "same_tree",
    /// Returns the deepest node that both nodes lie below.
    find_common_ancestor => "find_common_ancestor",
    /// Tests whether another tree has the same structure, with the same child names at every level.
    isomorphic => "isomorphic",
    /// Tests whether another tree is isomorphic, with equal datasets at every node.
    equals => "equals",
    /// Tests whether another tree is isomorphic, with identical datasets at every node.
    /// The names must also be the same.
    identical => "identical",
    /// Returns the nodes whose relative path matches a glob pattern, as a new tree.
    r#match => "match",
    /// Returns the nodes for which a function holds, as a new tree.
    filter => "filter",
    /// Returns the nodes whose relative paths exist in another tree.
    filter_like => "filter_like",
    /// Returns a copy without the named children.
    drop_nodes => "drop_nodes",
    /// Returns a copy without the nodes whose subtree holds no data.
    prune => "prune",
    /// Calls `func(self, *args, **kwargs)`.
    pipe => "pipe",
    /// Returns a copy with variables or children set on this node.
    assign => "assign",
    /// Reads every lazily loaded value in place, and returns this node.
    load => "load",
    /// Returns a copy with every value read into memory.
    compute => "compute",
    /// Has no effect without dask, and returns the object.
    chunk => "chunk",
    /// Has no effect without dask, and returns the object.
    persist => "chunk",
    /// Returns the subtree of this node as a new tree.
    copy => "copy",
    /// Returns a copy.
    __copy__ => "copy",
    /// Returns a copy.
    __deepcopy__ => "copy",
    /// Maps each path to the own dataset of its node.
    to_dict => "to_dict",
    /// Applies `func(dataset)` to every node, and returns a tree of the results.
    map_over_datasets => "map_over_datasets",
    /// Returns the text representation, for notebooks.
    _repr_html_ => "repr_html",
    /// Pickles the tree as its datasets by path.
    __reduce__ => "reduce_pickle",
    /// Returns the data variable names, then the child names.
    keys => "keys",
    /// Returns the values of `keys()`.
    values => "values",
    /// Returns the `(key, value)` pairs of `keys()`.
    items => "items",
    /// Returns the node or variable at a key, or a default.
    get => "get",
    _plain_attrs => "_plain_attrs",
    _edit_attrs => "_edit_attrs",
    _plain_encoding => "_plain_encoding",
    _edit_encoding => "_edit_encoding",
    /// Applies `Dataset.mean` to the dataset of every node, giving a tree of the same shape.
    mean => "node_mean",
    /// Applies `Dataset.sum` to the dataset of every node, giving a tree of the same shape.
    sum => "node_sum",
    /// Applies `Dataset.prod` to the dataset of every node, giving a tree of the same shape.
    prod => "node_prod",
    /// Applies `Dataset.std` to the dataset of every node, giving a tree of the same shape.
    std => "node_std",
    /// Applies `Dataset.var` to the dataset of every node, giving a tree of the same shape.
    var => "node_var",
    /// Applies `Dataset.min` to the dataset of every node, giving a tree of the same shape.
    min => "node_min",
    /// Applies `Dataset.max` to the dataset of every node, giving a tree of the same shape.
    max => "node_max",
    /// Applies `Dataset.median` to the dataset of every node, giving a tree of the same shape.
    median => "node_median",
    /// Applies `Dataset.count` to the dataset of every node, giving a tree of the same shape.
    count => "node_count",
    /// Applies `Dataset.any` to the dataset of every node, giving a tree of the same shape.
    any => "node_any",
    /// Applies `Dataset.all` to the dataset of every node, giving a tree of the same shape.
    all => "node_all",
    /// Applies `Dataset.isel` to the dataset of every node, giving a tree of the same shape.
    isel => "node_isel",
    /// Applies `Dataset.sel` to the dataset of every node, giving a tree of the same shape.
    sel => "node_sel",
    /// Applies `Dataset.squeeze` to the dataset of every node, giving a tree of the same shape.
    squeeze => "node_squeeze",
    /// Applies `Dataset.astype` to the dataset of every node, giving a tree of the same shape.
    astype => "node_astype",
    /// Applies `Dataset.fillna` to the dataset of every node, giving a tree of the same shape.
    fillna => "node_fillna",
    /// Applies `Dataset.dropna` to the dataset of every node, giving a tree of the same shape.
    dropna => "node_dropna",
    /// Applies `Dataset.interp` to the dataset of every node, giving a tree of the same shape.
    interp => "node_interp",
    /// Applies `Dataset.reindex` to the dataset of every node, giving a tree of the same shape.
    reindex => "node_reindex",
    /// Applies `Dataset.round` to the dataset of every node, giving a tree of the same shape.
    round => "node_round",
    /// Applies `Dataset.clip` to the dataset of every node, giving a tree of the same shape.
    clip => "node_clip",
    /// Applies `Dataset.quantile` to the dataset of every node, giving a tree of the same shape.
    quantile => "node_quantile",
    /// Applies `Dataset.diff` to the dataset of every node, giving a tree of the same shape.
    diff => "node_diff",
    /// Applies `Dataset.shift` to the dataset of every node, giving a tree of the same shape.
    shift => "node_shift",
    /// Applies `Dataset.roll` to the dataset of every node, giving a tree of the same shape.
    roll => "node_roll",
    /// Applies `Dataset.cumsum` to the dataset of every node, giving a tree of the same shape.
    cumsum => "node_cumsum",
    /// Applies `Dataset.cumprod` to the dataset of every node, giving a tree of the same shape.
    cumprod => "node_cumprod",
    /// Applies `Dataset.isnull` to the dataset of every node, giving a tree of the same shape.
    isnull => "node_isnull",
    /// Applies `Dataset.notnull` to the dataset of every node, giving a tree of the same shape.
    notnull => "node_notnull",
    /// Applies `Dataset.where` to the dataset of every node, giving a tree of the same shape.
    r#where => "node_where",
    /// Applies `Dataset.drop_vars` to the dataset of every node, giving a tree of the same shape.
    drop_vars => "node_drop_vars",
    /// Applies `Dataset.rename_vars` to the dataset of every node, giving a tree of the same shape.
    rename_vars => "node_rename_vars",
    /// Applies `Dataset.head` to the dataset of every node, giving a tree of the same shape.
    head => "node_head",
    /// Applies `Dataset.tail` to the dataset of every node, giving a tree of the same shape.
    tail => "node_tail",
    /// Applies `Dataset.thin` to the dataset of every node, giving a tree of the same shape.
    thin => "node_thin",
);

fn tree_call<'py, A>(
    slf: &Bound<'py, PyDataTree>,
    func: &str,
    args: A,
) -> PyResult<Bound<'py, PyAny>>
where
    A: IntoPyObject<'py, Target = PyTuple, Output = Bound<'py, PyTuple>>,
    PyErr: From<A::Error>,
{
    let py = slf.py();
    let rest = args.into_pyobject(py)?;
    forward(
        py,
        "annoray._tree",
        func,
        slf.clone().into_any(),
        &rest,
        None,
    )
}

#[pymethods]
impl PyDataTree {
    fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "getitem", (key,))
    }
    fn __setitem__(
        slf: &Bound<'_, Self>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        tree_call(slf, "setitem", (key, value)).map(|_| ())
    }
    fn __delitem__(slf: &Bound<'_, Self>, key: &Bound<'_, PyAny>) -> PyResult<()> {
        tree_call(slf, "delitem", (key,)).map(|_| ())
    }
    fn __contains__(slf: &Bound<'_, Self>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        tree_call(slf, "contains", (key,))?.extract()
    }
    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "keys", ())?.try_iter().map(Bound::into_any)
    }
    fn __len__(slf: &Bound<'_, Self>) -> PyResult<usize> {
        tree_call(slf, "length", ())?.extract()
    }
    #[setter(attrs)]
    fn set_attrs_py(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        tree_call(slf, "set_attrs", (value,)).map(|_| ())
    }
    fn __add__<'py>(slf: &Bound<'py, Self>, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "add"))
    }
    fn __radd__<'py>(slf: &Bound<'py, Self>, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "add", true))
    }
    fn __sub__<'py>(slf: &Bound<'py, Self>, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "sub"))
    }
    fn __rsub__<'py>(slf: &Bound<'py, Self>, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "sub", true))
    }
    fn __mul__<'py>(slf: &Bound<'py, Self>, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "mul"))
    }
    fn __rmul__<'py>(slf: &Bound<'py, Self>, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "mul", true))
    }
    fn __truediv__<'py>(
        slf: &Bound<'py, Self>,
        o: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "truediv"))
    }
    fn __rtruediv__<'py>(
        slf: &Bound<'py, Self>,
        o: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "truediv", true))
    }
    fn __pow__<'py>(
        slf: &Bound<'py, Self>,
        o: &Bound<'py, PyAny>,
        _m: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "pow"))
    }
    fn __and__<'py>(slf: &Bound<'py, Self>, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "and"))
    }
    fn __or__<'py>(slf: &Bound<'py, Self>, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "or"))
    }
    fn __xor__<'py>(slf: &Bound<'py, Self>, o: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "binary", (o, "xor"))
    }
    fn __neg__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "unary", ("neg",))
    }
    fn __pos__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "unary", ("pos",))
    }
    fn __abs__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "unary", ("abs",))
    }
    fn __invert__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        tree_call(slf, "unary", ("invert",))
    }
    fn __richcmp__<'py>(
        slf: &Bound<'py, Self>,
        o: &Bound<'py, PyAny>,
        op: pyo3::basic::CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        use pyo3::basic::CompareOp as C;
        let name = match op {
            C::Lt => "lt",
            C::Le => "le",
            C::Gt => "gt",
            C::Ge => "ge",
            C::Eq => "eq",
            C::Ne => "ne",
        };
        tree_call(slf, "binary", (o, name))
    }
}
