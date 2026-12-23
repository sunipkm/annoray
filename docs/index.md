# annoray

This site documents annoray for users of its Rust crates and of its Python package.
The annoray library implements the xarray data model of annotated arrays (labelled N-dimensional arrays with named dimensions, coordinates and attributes) in Rust, with physical units built in.
Its Python bindings follow the API of xarray.
Pure-Rust backends read and write netCDF-3, netCDF-4/HDF5 and Zarr, without C dependencies.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Getting Started
:link: getting-started/installation
:link-type: doc

This section covers installation, a short overview in Rust and Python, and the changes that code written for xarray requires.
:::

:::{grid-item-card} API Reference
:link: api/index
:link-type: doc

The reference documents every Python class, method and function.
The Rust API is documented on [docs.rs](https://docs.rs/annoray).
:::

:::{grid-item-card} Differences from xarray
:link: xarray-differences
:link-type: doc

This page lists the departures of annoray from xarray and their reasons: unit-checked arithmetic, the absence of unchecked casts, and immutable values.
:::

:::{grid-item-card} Performance
:link: performance
:link-type: doc

This page benchmarks annoray against xarray with bottleneck, flox, numbagg and Dask on a field of 2.3 GB.
:::
::::

```{toctree}
:hidden:
:caption: Getting started

getting-started/installation
getting-started/overview
getting-started/examples
xarray-differences
```

```{toctree}
:hidden:
:caption: User guide

user-guide/index
```

```{toctree}
:hidden:
:caption: Reference

api/index
rust
performance
```
