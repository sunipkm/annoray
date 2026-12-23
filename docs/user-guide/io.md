---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Reading and Writing Files

This chapter is intended for users of annoray who read and write netCDF, HDF5 and Zarr files from Python.
The annoray library reads and writes netCDF-3, netCDF-4, HDF5 and Zarr with its own pure-Rust code, without the netCDF-C or HDF5 libraries or filter plugins.
This chapter describes what is read from netCDF-4 and HDF5 files, and how values are encoded when they are written back.
It also describes how a file is written in place: streamed while its values are produced, appended to, or rewritten one region at a time.

```{code-cell} python
import io
import tempfile
from pathlib import Path

import numpy as np
import annoray as ar

tmp = Path(tempfile.mkdtemp())
```

## Opening

`open_dataset` accepts a path, the bytes of a file (`bytes`, `bytearray`, `memoryview`) or a binary file-like object.
A file-like object is read whole from its start, as xarray does.
The format is recognized from the contents.
Values are read lazily: opening a file reads the metadata and the dimension coordinates, and other values are read when they are used.

```{code-cell} python
ds = ar.Dataset(
    {"t": (("time", "x"), np.arange(6.0).reshape(3, 2), {"units": "K"})},
    coords={"x": ("x", [10.0, 20.0])},
)
ds.to_netcdf(tmp / "small.nc")
data = (tmp / "small.nc").read_bytes()
print(ar.open_dataset(data)["t"].values)
print(ar.open_dataset(io.BytesIO(data))["t"].units)
```

### Coordinates Named by CF Attributes

`decode_coords="all"` also makes coordinates of the variables that CF attributes, such as `bounds`, `grid_mapping`, `cell_measures` and `formula_terms`, name.
These attributes move to the `encoding` of the variables and are written back from there.
An attribute that names a variable absent from the file remains an attribute, and a warning is issued.
In the same case, xarray drops the attribute.

```{code-cell} python
cf = ar.Dataset(
    {
        "v": (("x",), np.zeros(3), {"grid_mapping": "crs"}),
        "crs": ((), 0, {"grid_mapping_name": "latitude_longitude"}),
    },
    coords={"x": ("x", [1.0, 2.0, 3.0], {"bounds": "x_bnds"})},
)
cf = cf.assign({"x_bnds": (("x", "nv"), np.zeros((3, 2)))})
cf.to_netcdf(tmp / "cf.nc")
opened = ar.open_dataset(tmp / "cf.nc", decode_coords="all")
print(sorted(opened.coords), opened["v"].encoding["grid_mapping"])
```

### Writing over an Open File

Files are opened by mapping them into memory, so a dataset reads from its file for as long as it is open.
Writing to a path that already holds a file (with `to_netcdf` or `NetcdfWriter.create`) therefore never truncates that file.
The new file is written beside it and renamed over it once it is complete.
Datasets opened from the old file keep reading the old data.
A dataset can be written back to the file it was opened from.
A failed write leaves the old file unchanged.
A file reached through a symbolic link is replaced at the target of the link, and keeps its permissions.

```{code-cell} python
ds = ar.open_dataset(tmp / "small.nc")
ds.assign(t2=ds["t"] * 2.0).to_netcdf(tmp / "small.nc")  # back over its own file
print(list(ds.data_vars), list(ar.open_dataset(tmp / "small.nc").data_vars))
```

### Files from Untrusted Sources

The readers check every offset and length against the file, so a corrupt or hostile file gives an error, not a crash.
A small file can nevertheless declare large arrays, or chunks that a compressor expands many times over.
The `limits=` argument of `open_dataset`, `open_datatree` and `open_mfdataset` sets upper bounds on what a file can make annoray allocate.
The metadata of the file is checked before any values are read, and every later read is checked as well.

| Limit             | What it bounds                                                                                                                |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `max_read_bytes`  | One read: a variable read whole, a slice of a lazy variable, or one stored chunk (decoded whole for any read that touches it) |
| `max_total_bytes` | The values that all variables of the file declare together                                                                    |
| `max_elements`    | The values of one variable                                                                                                    |
| `max_rank`        | The dimensions of one variable                                                                                                |
| `max_variables`   | The variables of the file, in all groups                                                                                      |
| `max_attributes`  | The attributes of one variable or group                                                                                       |

`limits="untrusted"` sets all of them: reads of at most 256 MiB, 1 GiB of values, 2²⁸ values per variable, 32 dimensions, 10,000 variables, and 10,000 attributes per variable or group.
A dict sets some of them (`None` for no limit), and starts from that preset with `"preset": "untrusted"`.
A breach raises `ReadLimitError` (a subclass of `ValueError`).
The exception is a netCDF-4 string, compound or variable-length variable over `max_read_bytes`.
Such variables are read when the file is opened, so the variable is skipped with a warning, as other variables that cannot be read are.
Sizes are those of the values in memory.

```{code-cell} python
grid = ar.Dataset({"t": (("y", "x"), np.zeros((500, 400)))})
grid.to_netcdf(tmp / "grid.nc")
opened = ar.open_dataset(tmp / "grid.nc", limits={"preset": "untrusted", "max_read_bytes": 2**20})
print(float(opened["t"].isel(y=0).sum()))  # a slice of 3.2 kB reads
try:
    opened["t"].load()  # all 1.6 MB does not
except ar.ReadLimitError as e:
    print("ReadLimitError:", e)
```

## What Is Read from netCDF-4 and HDF5

The following table lists the HDF5 structures that annoray maps onto its data model, and how each is written back.

| In the file                        | In annoray                                                                                                                                                                                                                                                                                                                            |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Complex numbers                    | `complex64` or `complex128` values, from a compound of two floats named `r` and `i` (h5py, nc-complex of netCDF4-python) or `real` and `imag`. They are written as the `r`/`i` compound of h5py. They are read when the file is opened, not lazily, whereas the complex arrays of Zarr are read lazily. netCDF-3 has no complex type. |
| Compound (record) variables        | One variable per field, named `var.field`. Nested fields are dotted, and array members have dimensions of their own. They are written back as one compound variable when every field is written.                                                                                                                                      |
| Variable-length (ragged) variables | A CF contiguous ragged array, with the values along `var_obs` and the lengths in `var_count`. They are written back as a variable-length variable.                                                                                                                                                                                    |
| Enumerations                       | The integer values, with the names in `encoding["dtype"].metadata` (`enum`, `enum_name`), as in xarray. They are written back as the same type. The booleans of h5py are read as booleans.                                                                                                                                            |
| Virtual datasets                   | Gathered from their sources, which are found in the same file or in other files relative to it. A missing source file is an error.                                                                                                                                                                                                    |
| Soft and external links            | Followed to datasets. Links to groups, dangling links and cyclic links are skipped with a warning.                                                                                                                                                                                                                                    |
| Half-precision floats              | `float32` values with `encoding["dtype"] = "float16"`.                                                                                                                                                                                                                                                                                |
| Attributes of any size             | Large attributes are kept in dense storage, and written there.                                                                                                                                                                                                                                                                        |

Compressed chunks are decoded for every filter in common use.
Writing supports the filters that have an encoder in the following table.

| Filter                                             | Read | Write |
| -------------------------------------------------- | ---- | ----- |
| deflate (zlib), shuffle, Fletcher-32               | Yes  | Yes   |
| Zstandard, LZ4, Blosc (LZ4, zlib, Zstandard)       | Yes  | Yes   |
| Blosc with BloscLZ, bzip2, LZF, Bitshuffle         | Yes  | No    |
| n-bit, scale-offset, szip                          | Yes  | No    |
| Blosc2 (plain and `b2nd` chunks), ZFP (every mode) | Yes  | No    |
| SZ3, SZ (`float` and `double` data)                | Yes  | No    |

Lossy codecs are decoded bit for bit as their reference libraries decode, when those libraries are built with fused multiply-adds where their compiler fuses them (clang, and GCC on ARM).
Reference builds without fused multiply-adds (x86-64) can differ in the last bit of some `double` values.
The point-wise relative mode of SZ also depends on the `pow` function of the platform in the last bit.

### Compressing a Whole File

The `compress=` argument of `to_netcdf` compresses every variable whose encoding sets no compression of its own, so `encoding` does not have to list them.
It applies to a `Dataset`, a `DataTree` and, through `annoray.to_netcdf`, an xarray dataset.
Its value is `True` (deflate level 4), a deflate level from 1 to 9, or a dict of the compression keys of the encoding (`compression`, `complevel`, `zlib`, `shuffle`, `blosc_shuffle`) and `min_elements`.
Shuffle is enabled unless the dict disables it.
Variables of fewer than `min_elements` values (256 by default), scalars and strings are written uncompressed.
The option is ignored when writing netCDF-3 files.
The xarray library has no equivalent option.

```{code-cell} python
big = ar.Dataset({"v": (("y", "x"), np.random.default_rng(0).normal(size=(200, 100)))})
big.to_netcdf(tmp / "deflate.nc", compress=True)
big.to_netcdf(tmp / "zstd.nc", compress={"compression": "zstd", "complevel": 3})
for name in ["deflate.nc", "zstd.nc"]:
    enc = ar.open_dataset(tmp / name)["v"].encoding
    print(name, enc.get("zlib"), enc.get("compression"), enc["shuffle"])
```

## Writing in Place

`NetcdfWriter` writes into a netCDF-4 file without rewriting it.
`NetcdfWriter.create` makes a new file from a template, which supplies its dimensions, variables, attributes and encodings.
The coordinates are written immediately, and the data variables read as fill values until they are written.
A dimension listed in `unlimited_dims` may start at length 0 and grow.

```{code-cell} python
template = ar.Dataset(
    {"temp": (("time", "x"), np.zeros((0, 4), "f4"), {"units": "K"})},
    coords={
        "time": ("time", np.array([], "datetime64[ns]")),
        "x": ("x", np.arange(4.0)),
    },
)
encoding = {"time": {"units": "hours since 2000-01-01"}, "temp": {"zlib": True}}
```

The values of each step are appended as they are produced, and `append` grows every variable along the dimension.
`dataset()` returns the file in its present state, opened lazily, so the values already written can be read while writing continues.

```{code-cell} python
with ar.NetcdfWriter.create(
    tmp / "run.nc", template, unlimited_dims=["time"], encoding=encoding
) as w:
    for hour in range(3):
        step = ar.Dataset(
            {"temp": (("time", "x"), np.full((1, 4), 280.0 + hour, "f4"), {"units": "K"})},
            coords={"time": ("time", [np.datetime64("2000-01-01T00") + np.timedelta64(hour, "h")])},
        )
        w.append(step, "time")
    print(w.dataset()["temp"].values[:, 0])
```

Values are encoded with the encoding of each variable in the file: its packing, fill value, time units and on-disk type.
They are first converted to the unit of the variable in the file, so values in kelvin are stored in a variable in degrees Celsius as Celsius.
Times that the units of the file cannot represent exactly in an integer type are an error, as in xarray.

`write` puts values into part of the file.
Along each dimension of `region`, the values start at the given start, and along the other dimensions they start at 0.
Coordinates along none of the dimensions of the region, such as fixed latitudes, are left unchanged.

```{code-cell} python
with ar.NetcdfWriter(tmp / "run.nc") as w:
    fix = ar.Dataset({"temp": (("time", "x"), np.zeros((1, 2), "f4"), {"units": "K"})})
    w.write(fix, region={"time": 1, "x": slice(2, 4)})
print(ar.open_dataset(tmp / "run.nc")["temp"].values)
```

`to_netcdf(path, mode="a", append_dim=...)` and `to_netcdf(path, mode="a", region=...)` perform the same operations in one call, as `to_zarr` of xarray does for Zarr stores.

```{code-cell} python
step = ar.Dataset(
    {"temp": (("time", "x"), np.full((1, 4), 300.0, "f4"), {"units": "K"})},
    coords={"time": ("time", [np.datetime64("2000-01-01T03")])},
)
step.to_netcdf(tmp / "run.nc", mode="a", append_dim="time")
print(ar.open_dataset(tmp / "run.nc").sizes["time"])
```

### How the File Changes

Nothing in the file moves.
New and rewritten chunks, and the chunk indexes rebuilt to include them, are written at the end of the file.
The header messages that point to them keep their size and are rewritten in place, with their checksums.
The space that a rewritten chunk used before is not reclaimed; `h5repack` reclaims it.
Every value is encoded and checked before anything is written, so values that cannot be stored leave the file unchanged.
Changes are buffered until `flush()`, `dataset()` or `close()` is called, or until the end of a `with` block.
A writer dropped without closing loses the changes it buffered.

Files written by netCDF-C, by h5py with its default settings and by annoray can be written in place.
Datasets indexed by the structures that HDF5 uses with `libver="latest"` (fixed arrays, extensible arrays and version-2 B-trees) cannot be written in place, and are rejected with an error.
Readers that opened the file before the writer keep seeing the file as it was when they opened it, because chunks are never overwritten.

