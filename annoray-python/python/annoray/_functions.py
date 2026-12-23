"""Module functions of xarray implemented on top of those of annoray.

The functions are ``combine_nested``, ``cross``, ``infer_freq``, ``set_options``,
``open_dataarray``, ``save_mfdataset`` and ``map_blocks``, among others."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any, Literal, Self, cast

import numpy as np

from annoray._annoray import DataArray, Dataset, concat, merge


def combine_nested(
    datasets: Any,
    concat_dim: Any,
    *,
    join: Literal["inner", "outer", "left", "right", "exact"] = "outer",
    **kwargs: Any,
) -> Any:
    """Combine a nested list of datasets or arrays.

    The outer level is combined along the first dimension of ``concat_dim``, the next level
    along the second, and so on.
    A ``None`` entry in ``concat_dim`` merges that level."""
    dims = [concat_dim] if isinstance(concat_dim, (str, type(None))) else list(concat_dim)

    def go(objs: Any, depth: int) -> Any:
        if depth == len(dims):
            return objs
        if not isinstance(objs, (list, tuple)):
            raise TypeError(f"combine_nested: expected {len(dims)} levels of lists")
        parts = [go(o, depth + 1) for o in objs]
        dim = dims[depth]
        if dim is None:
            return merge(parts, join=join)
        return concat(parts, dim)

    return go(datasets, 0)


def cross(a: DataArray, b: DataArray, *, dim: str) -> DataArray:
    """Return the cross product of two 3-vectors along ``dim``; the units multiply."""
    for v in (a, b):
        if v.sizes.get(dim) != 3:
            raise ValueError(f"cross needs {dim!r} of length 3 in both arrays")

    def c(v: DataArray, i: int) -> DataArray:
        return v.isel({dim: i}).drop_vars(dim, errors="ignore")

    parts = [
        c(a, 1) * c(b, 2) - c(a, 2) * c(b, 1),
        c(a, 2) * c(b, 0) - c(a, 0) * c(b, 2),
        c(a, 0) * c(b, 1) - c(a, 1) * c(b, 0),
    ]
    out = concat([p.expand_dims(dim) for p in parts], dim)
    if dim in a.coords:
        out = out.assign_coords({dim: a.coords[dim]})
    return out


def infer_freq(index: Any) -> str | None:
    """Return the frequency string of regularly spaced times, as pandas' ``infer_freq`` does.

    The times are a 1-D DataArray of times or a sequence of them.
    Irregular times give ``None``."""
    import pandas as pd

    values = np.asarray(index.values if isinstance(index, DataArray) else index)
    if values.dtype.kind != "M":
        raise TypeError("infer_freq needs datetime64 values")
    # pandas 3.1 warns that it will return an offset instead of the string (as xarray's does);
    # the string is asked for in either form.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", getattr(pd.errors, "Pandas4Warning", FutureWarning))
        freq: Any = pd.infer_freq(pd.DatetimeIndex(values))
    return freq if freq is None or isinstance(freq, str) else freq.freqstr


# Options that only change speed or display: accepted, with no effect.
_FREE = {
    "display_width",
    "display_max_rows",
    "display_values_threshold",
    "display_style",
    "display_expand_attrs",
    "display_expand_coords",
    "display_expand_data_vars",
    "display_expand_data",
    "display_expand_indexes",
    "display_default_indexes",
    "display_max_children",
    "display_max_html_elements",
    "cmap_divergent",
    "cmap_sequential",
    "file_cache_maxsize",
    "warn_for_unclosed_files",
    "use_bottleneck",
    "use_numbagg",
    "use_flox",
    "use_opt_einsum",
    "chunk_manager",
    "netcdf_engine_order",
    "facetgrid_figsize",
}
# Options whose values annoray always behaves by: these are accepted, others refused.
_FIXED: dict[str, tuple[Any, ...]] = {
    "keep_attrs": (True, "default"),
    "arithmetic_join": ("inner",),
    "arithmetic_broadcast": (True,),
    "enable_cftimeindex": (True,),
}


class set_options:
    """The ``set_options`` of xarray, used as a call or in a ``with`` block.

    The annoray package has no global options.
    Display and performance options are accepted and have no effect.
    Options that change results are accepted only at the value that annoray always uses
    (``keep_attrs=True``, ``arithmetic_join="inner"`` and others).
    Other values of these options are rejected, and so are unknown options."""

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if k in _FREE:
                continue
            if k in _FIXED:
                if v not in _FIXED[k]:
                    raise ValueError(
                        f"annoray always uses {k}={_FIXED[k][0]!r}; {v!r} is not supported"
                    )
                continue
            raise ValueError(f"unknown option {k!r}")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def open_dataarray(filename_or_obj: Any, **kwargs: Any) -> DataArray:
    """Open a file that holds one data variable, as a DataArray."""
    from annoray._io import open_dataset

    ds = open_dataset(filename_or_obj, **kwargs)
    names = list(ds.data_vars)
    if len(names) != 1:
        raise ValueError(
            f"open_dataarray needs a file with exactly one data variable, found {names}; "
            "use open_dataset"
        )
    da = ds[names[0]]
    if da.name == "__xarray_dataarray_variable__":
        da = da.rename(None)
    return da


def save_mfdataset(
    datasets: Sequence[Dataset], paths: Sequence[Any], mode: str = "w", **kwargs: Any
) -> None:
    """Write each dataset to its path."""
    if mode != "w":
        raise ValueError("save_mfdataset writes new files (mode='w')")
    if len(datasets) != len(paths):
        raise ValueError("save_mfdataset needs one path per dataset")
    if kwargs.pop("groups", None) is not None:
        raise NotImplementedError("groups")
    for ds, path in zip(datasets, paths, strict=True):
        ds.to_netcdf(path, **kwargs)


def map_blocks(
    func: Callable[..., Any],
    obj: Any,
    args: Sequence[Any] = (),
    kwargs: dict[str, Any] | None = None,
    template: Any = None,
) -> Any:
    """Return ``func(obj, *args, **kwargs)``.

    Without dask, the object is a single block, as xarray treats data without chunks."""
    return func(obj, *args, **(kwargs or {}))


def date_range(
    start: Any = None,
    end: Any = None,
    periods: Any = None,
    freq: str | None = "D",
    *,
    calendar: str = "standard",
    use_cftime: bool | None = None,
    inclusive: str = "both",
    normalize: bool = False,
    name: str | None = None,
    tz: Any = None,
    unit: str = "ns",
) -> Any:
    """Return regular dates, as the ``date_range`` of xarray does.

    The positional form ``date_range(start, periods, freq)`` of earlier annoray versions is
    also accepted.
    For the standard calendars, the dates are NumPy ``datetime64`` values computed with
    pandas, as in xarray; without pandas, only ``start`` with ``periods`` is supported.
    For other calendars, or with ``use_cftime=True``, the dates are CF dates, with fixed
    steps or the period starts ``MS``, ``QS`` and ``YS``, from ``start`` with ``periods`` or
    up to ``end``."""
    from annoray._annoray import _date_range_in
    from annoray._annoray import date_range as _native

    # annoray's earlier positional form, date_range(start, periods, freq): an integer
    # second argument cannot be an end date.
    if isinstance(end, int) and not isinstance(end, bool):
        if isinstance(periods, str):
            freq = periods
        end, periods = None, end
    freq = "D" if freq is None else freq
    standard = calendar in ("standard", "gregorian", "proleptic_gregorian")
    if standard and not use_cftime:
        try:
            import pandas as pd
        except ImportError:
            if start is None or periods is None or end is not None or tz is not None:
                raise ImportError(
                    "date_range needs pandas for this form; give start and periods (and "
                    "set a zone with .dt.tz_convert)"
                ) from None
            return _native(str(start), periods, freq)
        index = pd.date_range(
            start,
            end,
            periods,
            freq,
            tz=tz,
            normalize=normalize,
            name=name,
            inclusive=cast(Any, inclusive),
            unit=cast(Any, unit),
        )
        # With a zone, pandas' index keeps it (a DataArray made from it takes the zone).
        return index if tz is not None else np.asarray(index.values)
    if use_cftime is False:
        raise ValueError(f"use_cftime=False needs a standard calendar, not {calendar!r}")
    if start is None:
        raise ValueError("date_range in a CF calendar needs start")
    dates = _date_range_in(str(start), None if end is None else str(end), periods, freq, calendar)
    if (
        inclusive in ("left", "neither")
        and end is not None
        and len(dates)
        and str(dates[-1])[:10] == str(end)[:10]
    ):
        dates = dates[:-1]
    if inclusive in ("right", "neither") and len(dates):
        dates = dates[1:]
    return dates


def cftime_range(*args: Any, calendar: str = "standard", **kwargs: Any) -> Any:
    """Return ``date_range`` as CF dates (the deprecated ``cftime_range`` of xarray)."""
    return date_range(*args, calendar=calendar, use_cftime=True, **kwargs)


def align(
    *objects: Any,
    join: Literal["inner", "outer", "left", "right", "exact"] = "inner",
    exclude: Any = (),
    **kwargs: Any,
) -> tuple[Any, ...]:
    """Align objects on their shared dimension coordinates.

    Dimensions in ``exclude`` are left as they are, without alignment."""
    from annoray._annoray import align as _align

    copy = kwargs.pop("copy", True)
    del copy
    if kwargs:
        raise TypeError(f"align() got unexpected keyword arguments {sorted(kwargs)}")
    exclude = [exclude] if isinstance(exclude, str) else list(exclude)
    if not exclude:
        return _align(*objects, join=join)
    # Excluded dimensions get a distinct name per object, so nothing aligns them.
    renamed = []
    for i, o in enumerate(objects):
        names = {d: f"__annoray_excluded_{i}_{d}" for d in exclude if d in o.dims}
        renamed.append((o.rename(names) if names else o, names))
    out = _align(*[o for o, _ in renamed], join=join)
    return tuple(
        o.rename({v: k for k, v in names.items()}) if names else o
        for o, (_, names) in zip(out, renamed, strict=True)
    )


def unify_chunks(*objects: Any) -> tuple[Any, ...]:
    """Return the objects as they are; without dask, this function has no effect."""
    return objects


def get_options() -> dict[str, Any]:
    """Return the options that annoray always uses (see ``set_options``)."""
    return {k: v[0] for k, v in _FIXED.items()}


def show_versions(file: Any = None) -> None:
    """Print the versions of annoray, Python, NumPy and the optional dependencies."""
    import importlib.metadata
    import platform
    import sys

    lines = [f"python: {sys.version.split()[0]} ({platform.platform()})"]
    for pkg in ("annoray", "numpy", "pandas", "xarray", "cftime", "matplotlib", "astropy", "pint"):
        try:
            lines.append(f"{pkg}: {importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"{pkg}: None")
    print("\n".join(lines), file=file or sys.stdout)
