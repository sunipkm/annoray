"""Annotated arrays: labelled, units-aware N-dimensional arrays, implemented in Rust.

    import annoray as ar

    ds = ar.open_dataset("data.nc")               # lazy: values stay on disk until used
    t = ds["temp"].sel(time="2020-01").mean("time")
    t.to("degF")                                   # units are tracked and checked
    ds.to_netcdf("out.nc")                         # pure-Rust netCDF/HDF5 writers

The annoray package does not require xarray.
With xarray installed (``pip install annoray[xarray]``), the two packages interoperate.
``xr.open_dataset(path, engine="annoray")`` reads with the readers of annoray.
``ds.to_xarray()`` and ``ar.from_xarray(obj)`` convert between the two, and units become
``"units"`` attributes.
``ar.to_netcdf(xr_dataset, path)`` writes an xarray dataset with the writers of annoray.
"""

from __future__ import annotations

from importlib.metadata import version as _version
from typing import Any

from annoray import dims, testing, units
from annoray._accessors import register_dataarray_accessor, register_dataset_accessor
from annoray._annoray import (
    Coarsen,
    DataArray,
    Dataset,
    DataTree,
    Dimension,
    GroupBy,
    NetcdfWriter,
    Quantity,
    ReadLimitError,
    Rolling,
    RollingExp,
    Schema,
    SchemaError,
    Unit,
    UnitError,
    Weighted,
    broadcast,
    combine_by_coords,
    concat,
    corr,
    cov,
    decode_cf,
    define_unit,
    dot,
    from_xarray,
    full_like,
    intern_cap,
    interned,
    merge,
    polyval,
    set_intern_cap,
    set_stream_bytes,
    stream_bytes,
    where,
)
from annoray._astropy import from_astropy, to_astropy
from annoray._functions import (
    align,
    cftime_range,
    combine_nested,
    cross,
    date_range,
    get_options,
    infer_freq,
    map_blocks,
    open_dataarray,
    save_mfdataset,
    set_options,
    show_versions,
    unify_chunks,
)
from annoray._io import load_dataarray, load_dataset, open_dataset, open_mfdataset
from annoray._tree import group_subtrees, open_datatree, open_groups
from annoray._tree import map_over_datasets_fn as map_over_datasets
from annoray._ufunc import apply_ufunc
from annoray.dims import dimension

# As pip reports it (PEP 440: 0.2.1.dev7, not Cargo's 0.2.1-dev.7); see tools/version.py.
__version__ = _version("annoray")

__all__ = [
    "Coarsen",
    "DataArray",
    "DataTree",
    "Dataset",
    "Dimension",
    "GroupBy",
    "NetcdfWriter",
    "Quantity",
    "ReadLimitError",
    "Rolling",
    "RollingExp",
    "Schema",
    "SchemaError",
    "Unit",
    "UnitError",
    "Weighted",
    "__version__",
    "align",
    "apply_ufunc",
    "broadcast",
    "cftime_range",
    "combine_by_coords",
    "combine_nested",
    "concat",
    "corr",
    "cov",
    "cross",
    "date_range",
    "decode_cf",
    "define_unit",
    "dimension",
    "dims",
    "dot",
    "from_astropy",
    "from_xarray",
    "full_like",
    "get_options",
    "group_subtrees",
    "infer_freq",
    "intern_cap",
    "interned",
    "load_dataarray",
    "load_dataset",
    "map_blocks",
    "map_over_datasets",
    "merge",
    "ones_like",
    "open_dataarray",
    "open_dataset",
    "open_datatree",
    "open_groups",
    "open_mfdataset",
    "open_zarr",
    "polyval",
    "register_dataarray_accessor",
    "register_dataset_accessor",
    "save_mfdataset",
    "set_intern_cap",
    "set_options",
    "set_stream_bytes",
    "show_versions",
    "stream_bytes",
    "testing",
    "to_astropy",
    "to_netcdf",
    "to_zarr",
    "unify_chunks",
    "units",
    "where",
    "zeros_like",
]


def zeros_like(other: Any, dtype: Any = None) -> Any:
    """Return a DataArray or Dataset shaped like ``other`` and filled with 0.

    The values are in the unit of ``other``."""
    return full_like(other, 0, dtype=dtype)


def ones_like(other: Any, dtype: Any = None) -> Any:
    """Return a DataArray or Dataset shaped like ``other`` and filled with 1.

    The values are in the unit of ``other``."""
    return full_like(other, 1, dtype=dtype)


def open_zarr(store, group=None, **kwargs):
    """Open a Zarr v2 or v3 directory store lazily and CF-decode it.

    The function `open_dataset` also recognises Zarr stores."""
    return open_dataset(store, group=group, **kwargs)


def to_zarr(obj, store, **kwargs) -> None:
    """Write an annoray ``Dataset`` as a Zarr store, as ``Dataset.to_zarr`` does.

    A ``DataArray`` is written as a dataset of one variable."""
    if isinstance(obj, DataArray):
        obj = obj.to_dataset()
    obj.to_zarr(store, **kwargs)


def to_netcdf(obj, path, **kwargs) -> None:
    """Write an annoray ``Dataset`` or ``DataTree`` with the pure-Rust writers of annoray.

    With xarray installed, the object may also be an ``xarray.Dataset``."""
    if isinstance(obj, (Dataset, DataTree)):
        obj.to_netcdf(path, **kwargs)
        return
    # xarray objects: the interop writer imports xarray only now.
    from annoray.writer import to_netcdf as xr_to_netcdf

    xr_to_netcdf(obj, path, **kwargs)
