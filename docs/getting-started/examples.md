# Examples

This page is intended for users who learn annoray from complete programs in Python or in Rust.
Each example exists in Rust and in Python, and both versions print the same lines.
The sources are in [`annoray/examples`](https://github.com/sunipkm/annoray/tree/main/annoray/examples) and [`annoray-python/examples`](https://github.com/sunipkm/annoray/tree/main/annoray-python/examples):

```sh
cargo run --release --example quickstart   # in annoray/
python examples/quickstart.py              # in annoray-python/
```

## Quickstart

This example builds arrays and datasets, selects from them, computes with units and reduces.

::::{tab-set}
:::{tab-item} Python
```{literalinclude} ../../annoray-python/examples/quickstart.py
:language: python
```
:::
:::{tab-item} Rust
```{literalinclude} ../../annoray/examples/quickstart.rs
:language: rust
```
:::
::::

## Quantities

This example computes with scalars that carry units, whose dimensions are checked at run time in Python and at compile time in Rust.

::::{tab-set}
:::{tab-item} Python
```{literalinclude} ../../annoray-python/examples/quantities.py
:language: python
```
:::
:::{tab-item} Rust
```{literalinclude} ../../annoray/examples/quantities.rs
:language: rust
```
:::
::::

## Weather

This example groups, resamples and computes climatologies on a synthetic weather record.

::::{tab-set}
:::{tab-item} Python
```{literalinclude} ../../annoray-python/examples/weather.py
:language: python
```
:::
:::{tab-item} Rust
```{literalinclude} ../../annoray/examples/weather.rs
:language: rust
```
:::
::::

## Disk to Disk

This example writes compressed netCDF, reads it lazily, and streams computations from disk without loading the data.

::::{tab-set}
:::{tab-item} Python
```{literalinclude} ../../annoray-python/examples/disk_to_disk.py
:language: python
```
:::
:::{tab-item} Rust
```{literalinclude} ../../annoray/examples/disk_to_disk.rs
:language: rust
```
:::
::::

## Streaming to a New File

This example creates a file from a template and fills it in hour by hour along an unlimited dimension.
The file is read back while it is written, and then corrected in place.
[Writing in Place](../user-guide/io.md#writing-in-place) describes the writer in detail.

::::{tab-set}
:::{tab-item} Python
```{literalinclude} ../../annoray-python/examples/stream_to_file.py
:language: python
```
:::
:::{tab-item} Rust
```{literalinclude} ../../annoray/examples/stream_to_file.rs
:language: rust
```
:::
::::
