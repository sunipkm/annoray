# Performance

This page is intended for users who compare the speed and memory use of annoray with those of xarray.
The comparison is made against xarray configured for speed, with bottleneck, flox, numbagg and dask installed.
The script is [`annoray-python/bench/bench_large.py`](https://github.com/sunipkm/annoray/blob/main/annoray-python/bench/bench_large.py).
It checks every annoray result against the result of xarray before timing it.

## Setup

| Item     | Description                                                                                                                                         |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Machine  | AMD Ryzen 7 9700X (8 cores, 16 threads), 60 GB of RAM, Linux 7.0                                                                                    |
| Software | Python 3.14.4, NumPy 2.5.4, xarray 2026.9.0, bottleneck 1.6.0, flox 0.11.2, numbagg 0.9.6, dask 2026.8.0, netCDF4 1.7.4, h5netcdf 1.8.1, zarr 3.4.1 |
| Data     | One year of hourly 2 m temperature on a 1° grid: time 8760 × lat 181 × lon 360, `float32`, 2.3 GB of values                                         |
| Files    | netCDF-4 uncompressed (2.28 GB, chunks 24 × 181 × 360), netCDF-4 zlib (1.28 GB), Zarr v3 zstd (1.83 GB, the same chunks)                            |

The numbers were measured as follows:

- **Times** are the medians of 3 runs, after a warm-up run, with the page cache warm.
- **Peak memory** is the peak anonymous memory of the process while the timed runs execute, sampled from `/proc/self/status`, in GB (10⁹ bytes).
  It counts allocations only.
  It excludes the pages of memory-mapped files, which the operating system can reclaim.
- **Isolation.** Each file case runs in a new process, and one result is alive at a time.

```sh
python bench_large.py --generate             # write the files once (~5.4 GB)
python bench_large.py --repeat 3 --json out.json
python bench_large.py --only io              # or: --only compute
```

## Files

| File         | Operation                  | xarray time                | xarray memory | annoray time | annoray memory |
| ------------ | -------------------------- | -------------------------- | ------------- | ------------ | -------------- |
| uncompressed | open and load all          | 0.251 s (h5netcdf 0.191 s) | 4.72 GB       | 0.217 s      | 2.34 GB        |
| zlib         | open and load all          | 2.071 s                    | 4.73 GB       | 0.592 s      | 2.60 GB        |
| Zarr         | open and load all          | 0.499 s                    | 7.19 GB       | 0.988 s      | 3.02 GB        |
| uncompressed | mean over time from disk   | 0.518 s (dask)             | 1.72 GB       | 0.258 s      | 0.16 GB        |
| zlib         | mean over time from disk   | 2.253 s (dask)             | 1.44 GB       | 0.681 s      | 0.41 GB        |
| Zarr         | mean over time from disk   | 0.617 s (dask)             | 0.66 GB       | 1.230 s      | 0.45 GB        |
| uncompressed | one point, all times       | 0.105 s                    | 0.18 GB       | 0.011 s      | 0.06 GB        |
| zlib         | one point, all times       | 1.954 s                    | 0.19 GB       | 0.380 s      | 0.29 GB        |
| uncompressed | one day, whole grid        | 0.003 s                    | 0.09 GB       | 0.001 s      | 0.07 GB        |
| —            | write netCDF-4 from memory | 4.649 s                    | 2.54 GB       | 4.841 s      | 2.37 GB        |
| —            | write Zarr v3 from memory  | 1.190 s                    | 2.54 GB       | 4.513 s      | 2.83 GB        |

- **Reading.**
  - The annoray library loads a file with one copy of the data.
    Chunks are decoded in parallel directly into the result.
  - Streamed reductions keep a few slabs in memory.
- **Writing.**
  - Values that the encoding leaves unchanged are borrowed from the dataset, not copied.
  - The netCDF-4 write is bound by the disk on this machine.
- **Zarr.** The Zstandard codec of annoray is pure Rust (`ruzstd`).
  Its decoder is about 2× slower than that of libzstd, and its encoder about 4× slower, with about 20 % larger output.
  Zarr reads and writes with zstd are bound by this codec.

## In Memory

Each operation runs on the loaded 2.3 GB array.
The speedup is the time of xarray divided by the time of annoray.

| Operation                  | xarray   | annoray | Speedup |
| -------------------------- | -------- | ------- | ------- |
| mean over time             | 0.061 s  | 0.053 s | 1.15×   |
| std over time              | 0.113 s  | 0.088 s | 1.28×   |
| max over lat/lon           | 1.487 s  | 1.255 s | 1.18×   |
| monthly climatology        | 0.105 s  | 0.044 s | 2.37×   |
| anomaly from climatology   | 0.460 s  | 0.218 s | 2.11×   |
| daily means (resample 1D)  | 0.082 s  | 0.078 s | 1.05×   |
| rolling 24-h mean          | 0.175 s  | 0.268 s | 0.65×   |
| rolling_exp mean (span 24) | 0.758 s  | 0.529 s | 1.43×   |
| 90th percentile over time  | 0.819 s  | 0.312 s | 2.63×   |
| K → °C                     | 0.131 s  | 0.148 s | 0.88×   |
| a * 2 + a                  | 0.297 s  | 0.337 s | 0.88×   |
| where(a > 0 °C, a, 0 °C)   | 0.473 s  | 0.401 s | 1.18×   |
| corr over time             | 1.849 s  | 1.017 s | 1.82×   |
| convert_calendar noleap    | 0.287 s  | 0.289 s | 0.99×   |
| sel box + month            | <0.001 s | 0.002 s | —       |
| interp to 0.5° lat         | 0.210 s  | 0.161 s | 1.31×   |
| astype float64             | 0.233 s  | 0.246 s | 0.95×   |
| equals (copy)              | 0.460 s  | 0.227 s | 2.03×   |

- **Rolling means.** The time of xarray comes from the parallel JIT-compiled kernels of numbagg.
  With bottleneck alone, xarray takes 10 s.
- **Elementwise operations** (`K → °C`, `a * 2 + a`, `astype`) are bound by memory bandwidth in both libraries.
- **`sel`.** The selection itself is inexpensive in both libraries.
  The annoray library adds about 2 ms of fixed overhead.

## Notes

- **Threads.** The annoray library parallelizes with rayon, and `RAYON_NUM_THREADS` limits the number of threads.
  For example, the rolling mean takes 1.25 s on one thread and 0.27 s on 16 threads.
- **Streaming budget.** The memory budget for streaming lazy data is set with `ar.set_stream_bytes` (Python) or `annoray::set_stream_bytes` (Rust).
- **OpenBLAS threads.** The benchmark sets `OPENBLAS_NUM_THREADS=1`.
  Otherwise the OpenBLAS threads, which SciPy and NumPy load, spin idle and take cores from both libraries.
