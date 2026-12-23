"""The opening and writing options of xarray, on top of the readers and writers of annoray."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, Literal

from annoray._annoray import DataArray, Dataset
from annoray._annoray import open_dataset as _open_dataset
from annoray._annoray import open_mfdataset as _open_mfdataset

# Formats annoray reads itself: any of these engines (or none) opens the file natively.
_ENGINES = {None, "annoray", "netcdf4", "h5netcdf", "scipy", "h5py", "zarr"}
# Options that only matter to dask or xarray's file cache: accepted with no effect.
_IGNORED = {"chunks", "cache", "lock", "inline_array", "chunked_array_type", "from_array_kwargs"}


def _check(engine: Any, kwargs: dict[str, Any]) -> None:
    if engine not in _ENGINES:
        raise ValueError(
            f"engine {engine!r}: annoray reads netCDF-3/4, HDF5 and Zarr itself; other formats "
            "are not supported"
        )
    unknown = set(kwargs) - _IGNORED - {"backend_kwargs"}
    if unknown:
        raise TypeError(f"open_dataset() got unexpected keyword arguments {sorted(unknown)}")


def _use_cftime(ds: Dataset) -> Dataset:
    """Return standard-calendar time coordinates as CF dates (``use_cftime=True``)."""
    for d in ds.dims:
        c = ds.coords.get(d)
        if c is not None and c.dims == (d,) and c.dtype.kind == "M":
            ds = ds.convert_calendar("standard", dim=d, use_cftime=True)
    return ds


def open_dataset(
    filename_or_obj: str | os.PathLike[str] | bytes | IO[bytes],
    *,
    engine: str | None = None,
    group: str | None = None,
    decode_cf: bool | None = None,
    mask_and_scale: bool | None = None,
    decode_times: bool | None = None,
    decode_timedelta: bool | None = None,
    use_cftime: bool | None = None,
    concat_characters: bool | None = None,
    decode_coords: bool | Literal["coordinates", "all"] | None = None,
    drop_variables: str | Sequence[str] | None = None,
    decode_units: bool = True,
    lazy: bool = True,
    limits: str | Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Dataset:
    """Open a netCDF-3, netCDF-4 or HDF5 file or a Zarr store lazily and CF-decode it.

    The function follows the ``open_dataset`` of xarray.
    ``decode_cf=False`` disables every decoding step.
    ``chunks`` and the other dask options are accepted and have no effect, because data is
    read lazily, chunk by chunk, without dask.
    ``use_cftime=True`` gives CF dates for standard-calendar time coordinates.
    ``decode_units``, an annoray option, parses ``units`` attributes into units.
    ``limits``, an annoray option, holds the file to read limits, for files from untrusted
    sources.
    It is ``"untrusted"``, or a dict of ``max_read_bytes``, ``max_total_bytes``,
    ``max_elements``, ``max_rank``, ``max_variables`` and ``max_attributes``, where ``None``
    means no limit.
    With ``"preset": "untrusted"`` in the dict, the other keys override the limits of that
    preset.
    The metadata of the file is checked before any values are read, and every later read is
    checked too.
    A breach raises ``ReadLimitError``."""
    _check(engine, kwargs)
    if decode_timedelta is False:
        raise NotImplementedError("decode_timedelta=False")
    default = decode_cf is not False

    def flag(v: Any) -> bool:
        return default if v is None else bool(v)

    ds = _open_dataset(
        filename_or_obj,
        group=group,
        mask_and_scale=flag(mask_and_scale),
        decode_times=flag(decode_times),
        decode_units=decode_units and default,
        decode_coords=decode_coords if isinstance(decode_coords, str) else flag(decode_coords),
        concat_characters=flag(concat_characters),
        lazy=lazy,
        limits=limits,
    )
    if drop_variables is not None:
        ds = ds.drop_vars(drop_variables, errors="ignore")
    if use_cftime:
        ds = _use_cftime(ds)
    return ds


def load_dataset(filename_or_obj: Any, **kwargs: Any) -> Dataset:
    """Return ``open_dataset`` with every variable read into memory."""
    return open_dataset(filename_or_obj, **kwargs).load()


def load_dataarray(filename_or_obj: Any, **kwargs: Any) -> DataArray:
    """Return ``open_dataarray`` with the data read into memory."""
    from annoray._functions import open_dataarray

    return open_dataarray(filename_or_obj, **kwargs).load()


def open_mfdataset(
    paths: Any,
    *,
    combine: str = "by_coords",
    concat_dim: str | None = None,
    preprocess: Callable[[Dataset], Dataset] | None = None,
    engine: str | None = None,
    parallel: bool = False,
    join: str = "outer",
    lazy: bool = True,
    limits: str | Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Dataset:
    """Open several files as one dataset, as the ``open_mfdataset`` of xarray does.

    The files are a glob pattern or a list of paths.
    They are combined by their coordinates (``combine="by_coords"``), or concatenated along
    ``concat_dim`` in the order given (``combine="nested"``).
    ``preprocess`` is applied to each dataset first.
    ``parallel`` and the dask options are accepted and have no effect.
    ``limits`` holds each file to read limits, as in ``open_dataset``."""
    _check(engine, {k: v for k, v in kwargs.items() if k not in ("data_vars", "coords", "compat")})
    if combine not in ("by_coords", "nested"):
        raise ValueError(f"combine must be 'by_coords' or 'nested', not {combine!r}")
    if combine == "nested" and concat_dim is None:
        raise ValueError("combine='nested' needs concat_dim")
    if preprocess is None:
        return _open_mfdataset(
            paths, concat_dim=concat_dim if combine == "nested" else None, lazy=lazy, limits=limits
        )
    import glob

    from annoray import combine_by_coords
    from annoray._functions import combine_nested

    files = sorted(glob.glob(str(paths))) if isinstance(paths, (str, os.PathLike)) else list(paths)
    if not files:
        raise OSError(f"no files match {paths!r}")
    parts = [preprocess(open_dataset(f, lazy=lazy, limits=limits)) for f in files]
    if combine == "nested":
        return combine_nested(parts, concat_dim=concat_dim, join=join)  # pyright: ignore[reportArgumentType]
    return combine_by_coords(parts)


def append_netcdf(ds: Dataset, path: Any, **kwargs: Any) -> None:
    """Write ``ds`` into an existing file, as ``to_netcdf(mode="a")``.

    The variables of the file, with those of ``ds`` added or replaced and the attributes
    updated, are written to a temporary file next to it, which is then moved over it.
    A failed write therefore leaves the file as it was."""
    path = Path(path)
    if not path.exists():
        ds.to_netcdf(path, **kwargs)
        return
    merged = open_dataset(path).load()
    for k, c in ds.coords.items():
        merged.coords[k] = c
    for k, v in ds.data_vars.items():
        merged[k] = v
    merged.attrs.update(dict(ds.attrs))
    fd, tmp = tempfile.mkstemp(suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        merged.to_netcdf(tmp, **kwargs)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
