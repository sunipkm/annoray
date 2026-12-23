# annoray

This document introduces the `annoray` Python package to its users.
The package provides **annotated arrays**: the [xarray](https://xarray.dev) data model with first-class physical units, implemented in Rust (PyO3).
Input and output use pure-Rust backends for netCDF-3, netCDF-4, HDF5 and Zarr (v2 and v3, with `open_zarr` and `to_zarr`).
The only runtime dependency is NumPy, and the extra `annoray[plot]` adds matplotlib.
The wheels use the stable ABI, with one wheel per platform for CPython 3.11 and later.

- **Labelled indexing and alignment:** The package supports `isel`, `sel` (exact, nearest, pad and backfill, and pointwise with `DataArray` indexers), `query` and name-based broadcasting.
  It also supports `groupby`, `resample`, `convert_calendar`, `rolling`, `rolling_exp`, `coarsen`, `weighted`, `interp`, `interpolate_na`, `stack`/`unstack`, `concat`, `merge` and `DataTree`.
- **Computation:** The package supports quantiles, `corr`/`cov`, `differentiate`/`integrate`/`polyfit`, NumPy ufuncs, `apply_ufunc` and the `.str` accessor.
  All of them are unit-aware.
- **Immutable values and checked updates:** The assignment `da[...] = v` is rejected.
  `da.put(v, time=3)` and `da.put_sel(v, time="2001-07-01")` return an updated copy.
  They convert `v` into the unit of the array, and they reject values that do not fit its element type.
  Containers are assignable: `ds["v"] = ...` and `ds.coords[...] = ...` are permitted, and `attrs` and `encoding` are live dictionaries.
- **Units:** Binary operations check dimensional consistency and propagate units.
  `.to(...)` converts exactly.
  CF `units` attributes are decoded into units.
- **Out-of-core evaluation:** Files are opened lazily and memory-mapped.
  Elementwise operations compose lazily, and reductions stream within a configurable memory budget (`set_stream_bytes`).
  Disk-to-disk pipelines are included.
- **Dimension annotations:** The type hints `Quantity[Velocity]` and `DataArray[Velocity]` are enforced at call time by `@checked`.
  Derived dimensions are declared as subclasses of `Dim`.
- **Zero-copy NumPy interoperability:** `.values` exposes the Rust buffer as a read-only array.
  Text is stored as NumPy fixed-width `<U{n}`.
- **Performance:** Kernels and chunk decoding run in parallel.
  The package is faster than xarray (with bottleneck, flox, numbagg and dask) in most operations on large files.
  It loads a file with one copy of the data, and it streams reductions in a few hundred MB ([benchmarks](https://github.com/sunipkm/annoray/blob/master/docs/performance.md)).
- **Interoperability with astropy** (`annoray[astropy]`): `to_astropy()` is defined on units, quantities and arrays, and `from_astropy(...)` converts in the other direction.
  Astropy units are accepted wherever units are accepted.
  Units correspond through their decomposition into SI base units and the radian, because angle is a dimension in both systems.
  Names are kept only where both systems define them identically: the `yr` of UDUNITS is the tropical year, and that of astropy is the Julian year.
  The units °C and °F map to `deg_C` and `deg_F`.
- **Plotting with matplotlib:** `da.plot()` dispatches on the rank of the array.
  The methods `line`, `step`, `hist`, `scatter`, `pcolormesh`, `imshow` (including RGB), `contour`, `contourf` and `surface` are provided, together with `ds.plot.scatter`, `ds.plot.quiver` and `ds.plot.streamplot`.
  Faceting by `row` and `col` uses `FacetGrid`, with a shared colour scale.
  The semantics follow `xarray.plot`: labels derived from CF attributes, the heuristics for robust and divergent colormaps, discrete levels, and interval inference.
  Labels carry the unit of the array.

> [!WARNING]
> The API is unstable before version 1.0.

```sh
pip install annoray            # extras: "annoray[xarray]", "annoray[astropy]"
```

```python
import numpy as np
import annoray as ar

da = ar.DataArray(
    np.arange(6.0).reshape(2, 3),
    dims=("x", "y"),
    coords={"x": [10.0, 20.0], "y": [1.0, 2.0, 3.0]},
    units="m",
)
seconds = ar.DataArray(2.0, units="s")
print((da / seconds).units)  # m s-1
print(da.sel(y=2.4, method="nearest").mean("x").to("cm").values)
try:
    da + seconds
except ar.UnitError as e:  # dimensionally inconsistent
    print(e)

ds = ar.open_dataset("air_temperature.nc")  # lazy, memory-mapped
point = ds["air"].sel(lat=40.0, lon=260.0, method="nearest")
print(point.max("time").to("degC"))
```

The package does not require xarray.
When xarray is installed, annoray registers an xarray backend (`engine="annoray"`) and provides the conversions `to_xarray()` and `from_xarray()`, which map units to the `units` attribute.
It also provides `ar.to_netcdf(obj, path)`, which writes xarray objects with the writers of annoray.

Most xarray code runs unchanged with `import annoray as ar`.
The deliberate differences are listed in [differences from xarray](https://github.com/sunipkm/annoray/blob/master/docs/xarray-differences.md).
They include unit-checked comparisons and fills, the absence of unchecked casts, immutable values, single-coordinate indexes, and eager computation instead of dask.

Further examples are in [`examples/`](https://github.com/sunipkm/annoray/tree/master/annoray-python/examples), each paired with a Rust twin of identical output.

## License

The package is dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at the licensee's option.
