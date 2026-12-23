---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Overview

This page is intended for new users of annoray, and introduces its data model and main operations in Python.
The containers of annoray are those of xarray.
A {class}`~annoray.DataArray` is an N-dimensional array with named dimensions, coordinates and attributes.
A {class}`~annoray.Dataset` is a dict-like collection of data arrays that share dimensions.
In addition, the data carry a physical unit, which every operation checks.
The code on this page runs when the documentation is built.

## Arrays with Units

```{code-cell} python
import numpy as np
import annoray as ar

temp = ar.DataArray(
    np.array([[281.2, 283.9, 279.5], [285.0, 287.3, 284.1]]),
    dims=("time", "station"),
    coords={"time": ar.date_range("2026-07-01", 2, "D"), "station": ["a", "b", "c"]},
    name="temperature",
    units="K",
)
temp
```

Units propagate through arithmetic and are converted exactly:

```{code-cell} python
print(temp.to("degC").values)
print((temp.mean("time") - temp.min("time")).units)  # a kelvin-sized step
```

A dimensionally inconsistent operation raises an error instead of producing a number:

```{code-cell} python
try:
    temp + ar.Quantity(3.0, "m")
except ar.UnitError as e:
    print("UnitError:", e)
```

A bare number beside data with a unit is accepted only as 0 or NaN.
Other values are given as quantities, so that a threshold cannot silently be in the wrong unit:

```{code-cell} python
warm = temp.where(temp > ar.Quantity(10.0, "degC"))
print(warm.values)
```

## Selecting

Positional and label-based selection follow xarray.
Label slices include both ends.

```{code-cell} python
print(temp.isel(time=0).values)
print(temp.sel(station=["a", "c"], time="2026-07-02").values)
```

## Updating Values

Values are immutable from Python: the data of an array never change underneath a reference to it.
Containers are mutable.
A {class}`~annoray.Dataset` is a mutable collection of immutable variables.
The coordinates, attributes and name of a {class}`~annoray.DataArray` can be changed, but its data and unit are fixed for its lifetime.

| Container   | Values                                                          | Replaceable in place                                                       |
| ----------- | --------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `DataArray` | Immutable (`da[...] = v` and `.values[...] = v` raise an error) | Coordinates, `attrs`, `name`                                               |
| `Dataset`   | Immutable (the values of each variable)                         | Variables (`ds["v"] = ...`, `del ds["v"]`, `update`), coordinates, `attrs` |

{meth}`~annoray.DataArray.put` (by position) and {meth}`~annoray.DataArray.put_sel` (by label) return an updated copy, and convert the value into the unit of the array:

```{code-cell} python
fixed = temp.put_sel(ar.Quantity(9.0, "degC"), station="b", time="2026-07-01")
print(fixed.values)
print(temp.values[0, 1])  # unchanged
```

A dataset has no `put` method of its own.
A variable is edited with `put` and assigned back, which replaces it in the dataset.
Alternatively, `assign` returns a new dataset and leaves the original unchanged.
Arrays taken from the dataset before the change keep their values:

```{code-cell} python
ds = temp.to_dataset()
before = ds["temperature"]
ds["temperature"] = ds["temperature"].put_sel(ar.Quantity(9.0, "degC"), station="b")
print(ds["temperature"].values[:, 1])
print(before.values[:, 1])  # unchanged
```

## Adding Values

An array grows along a dimension with {func}`~annoray.concat`, because arrays have no `append` method.
A new value is a one-element array with its coordinate, in any compatible unit.
The value is converted into the unit of the first array:

```{code-cell} python
point = ar.DataArray(
    [[9.0, 11.0, 7.5]],
    dims=("time", "station"),
    coords={"time": [np.datetime64("2026-07-03", "ns")], "station": ["a", "b", "c"]},
    units="degC",
)
longer = ar.concat([temp, point], dim="time")
print(longer.sizes, longer.values[-1])
```

Because values are immutable, each `concat` copies everything it joins.
Growing an array one value at a time in a loop therefore takes time quadratic in its length.
Values that arrive one by one are collected first and joined in a single `concat`:

```{code-cell} python
pieces = [temp]
for day in range(3, 6):
    t = np.datetime64("2026-07-01", "ns") + np.timedelta64(day - 1, "D")
    pieces.append(point.assign_coords(time=[t]))
print(ar.concat(pieces, dim="time").sizes)
```

Values streamed to a file are written with {class}`~annoray.NetcdfWriter`, whose `append` method grows the file in place without rewriting what is already written.

## Grouping and Windows

```{code-cell} python
hourly = ar.DataArray(
    288.0 + 0.1 * np.arange(72) + 5.0 * np.sin(np.arange(72) * 2 * np.pi / 24),
    dims="time",
    coords={"time": ar.date_range("2026-07-01", 72, "h")},
    units="K",
)
print(hourly.resample(time="1D").mean().values)
print(hourly.rolling(time=24).mean().dropna("time").values[:3])
```

## Times and Time Zones

Date-times are `datetime64[ns]` instants in UTC.
A variable of date-times can carry a time zone, which sets the wall-clock times that its components, resampling bins and display use.
Times that carry their zone (those of whenever and pandas, and timezone-aware `datetime` objects) keep it when they become an array.
The [time chapter](../user-guide/time.md) describes the details.

```{code-cell} python
local = hourly.assign_coords(time=hourly.time.dt.tz_convert("America/New_York"))
print(local.time.dt.hour.values[:3])  # 20:00, 21:00, 22:00 on the evening before
print(local.resample(time="1D").mean().sizes)  # local days: one more than in UTC
```

## Complex Numbers

`complex64` and `complex128` data behave as in NumPy, with units.
They support arithmetic, the NumPy functions, `sum`, `mean`, `var` (real, in the unit squared), conversion (both parts scale), and storage in netCDF-4, HDF5 and Zarr.
A single complex value with a unit is a complex {class}`~annoray.Quantity`, so `.item()` keeps the unit.
Complex numbers have no order, so `max` and `<` raise errors.
A cast to a real type does not silently drop the imaginary part (see the [differences from xarray](../xarray-differences.md#element-types)).
Interpolation, rolling windows and cumulative reductions do not support complex data.

```{code-cell} python
z = ar.DataArray([3 + 4j, 1 - 1j], dims="x", units="V")
print(abs(z).values, abs(z).units)
print(z.to("mV").values)
print(z.var().values, z.var().units)
print(repr(z.sum().item()))
try:
    z.max()
except TypeError as e:
    print("TypeError:", e)
```

## Files

The backends of annoray read and write netCDF and Zarr.
Files are opened lazily: selections and reductions read only the values they require, in slabs within a memory budget.

```{code-cell} python
import tempfile, os

path = os.path.join(tempfile.mkdtemp(), "temperature.nc")
temp.to_dataset().to_netcdf(path)

ds = ar.open_dataset(path)  # lazy, memory-mapped
print(ds["temperature"].is_lazy, ds["temperature"].units)
print(ds["temperature"].mean("time").to("degC").values)
```

## In Rust

The Rust crate has the same model, and the dimensional check is also available at compile time:

```rust
use annoray::io::open_dataset;
use annoray::sel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ds = open_dataset("temperature.nc")?; // lazy, memory-mapped
    let t = ds.get("temperature")?;
    let a = sel!(t[station = "a"])?;
    println!("{}", a.mean("time")?.to_unit(&"degC".parse()?)?);
    Ok(())
}
```

[Examples](examples.md) lists paired examples with identical output in both languages.

