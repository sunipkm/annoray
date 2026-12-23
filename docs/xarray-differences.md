# Differences from xarray

This page is intended for users who know xarray and port code to annoray.
The annoray library follows the data model and API of xarray closely enough that most xarray code runs unchanged against `import annoray as ar`.
Each difference is deliberate.
Behaviours of xarray that silently produce wrong results (unchecked casts, unit-blind arithmetic, and writes that reach some objects and not others) are replaced by checked behaviour.
The checked behaviour raises an error that names the explicit alternative.
Known xarray bugs are not reproduced.

This page lists the differences by topic.
Each entry states the behaviour of annoray first, then that of xarray.

## Data Model and Assignment

Data are immutable from Python, and containers are mutable.
The data of a `DataArray` are fixed for its lifetime.
Its coordinates, its name and its attributes, including the `units` attribute that names its unit, can change.
A `Dataset` is a mutable collection whose variables are replaced, never written into.

- **Values are immutable from Python.**
  `da[...] = v` and `da.loc[...] = v` raise `TypeError`.
  `.values` is a read-only NumPy view of the Rust buffer, so `da.values[...] = v` raises the `ValueError` of NumPy.
  `da.put(value, **positions)` and `da.put_sel(value, method=, tolerance=, **labels)` return an updated copy and leave the original unchanged.
  - *In xarray:* Writes are made in place.
    Whether a write also reaches other objects depends on how they were selected: basic indexing gives views, and fancy indexing gives copies.
    A chained assignment (`ds.sel(...)["v"][0] = 1`) is silently lost.
  - `put` is stricter than assignment in xarray:
    - The positions must be in range and must not repeat.
    - A dimension coordinate of `value` must match the target at the selected positions.
    - `value` is converted into the unit of the target.
    - The element type never changes: `2.5` written into an `int32` array is an error, not `2`.
  - For bulk edits, copy the values with `arr = da.values.copy()`, edit `arr`, then call `da.copy(data=arr)`.
    Datasets have no `put` method.
    `ds["v"] = ds["v"].put(...)` replaces the variable in place, and `ds.assign(v=ds["v"].put(...))` returns a new dataset.
    In both cases, arrays taken from the dataset earlier keep their values.
  - In Rust, data are mutated in place through `data_mut` and `isel_mut`, where the borrow checker rules out aliasing.
- **Containers are assignable.**
  These operations work as in xarray: `ds["v"] = ...`, `del ds["v"]`, `ds.update(...)`, `ds.coords[k] = ...`, `da.coords[k] = ...`, `da.name = ...`, and edits of `attrs` and `encoding`.
  - Every edit is validated before anything changes, so a rejected edit leaves the object as it was.
  - `attrs`, `coords` and `encoding` are live `dict` subclasses.
  - Attributes that are not edited keep their exact netCDF types (`int16`, `float32` and arrays).
- **Arrays taken from a dataset share its buffers, and are otherwise linked copies.**
  `ds["v"]`, `ds.data_vars`, `ds.variables` and `ds.copy(deep=False)` only count a reference to the values, so their cost is independent of the size.
  `ds["v"].attrs[...] = ...` writes through to the dataset, unless the dataset has replaced `v` since.
  A NumPy view (`.values`) holds its own reference, so it keeps its values through any later replacement.
  - *In xarray:* The array shares the whole variable with the dataset.
- **Selections and `transpose` are views.**
  `isel` and `sel` by positions, slices and labels, and `transpose`, share memory with the source, also for arrays constructed with `copy=False`, at a cost independent of the size.
  Lists of positions (fancy indexing) copy.
  As in NumPy, a view keeps its whole source in memory, and `copy(deep=True)` keeps only the selection.
  Work through a view walks the memory of the source, so repeated whole-array work on a transposed view is slower than on contiguous values.
  A selection from values that have not been read from a file stays lazy, and a transpose of such values reads and copies them.
  In Rust, a write through a selection copies the selection first.
  - *In xarray:* Selections are also views, and writes through them reach the source.
- **`copy(deep=)` differs only in memory.**
  `deep=False` shares the buffers, and `deep=True` gives them memory of their own.
  The attributes and the mapping of variables are independent in both cases, so a later `update` or attribute write on the source does not reach a copy.
  - *In xarray:* `deep=False` shares the values of the attributes, and lets writes to the data through.
  - In Rust, `clone` shares the buffers, and a write copies them first (`data_mut`, copy on write).
    `deep_copy` copies at once.
- **Constructing from NumPy copies by default, into C order.**
  `Dataset(..., copy=False)`, `DataArray(..., copy=False)` and `ds.update(..., copy=False)` keep aligned, native NumPy arrays as they are, in their own layout.
  This applies to arrays of numbers, booleans, complex numbers, `datetime64[ns]` and `timedelta64[ns]`.
  The NumPy array stays alive for as long as the values do.
  The caller must not write to such an array afterwards, because the values of annoray would change with it.
  Other inputs (lists, text, other date units, `float16` and other byte orders) are copied.
  - *In xarray:* A NumPy array is never copied, so a later write to it reaches the dataset.
- **A variable named after its only dimension is the coordinate of that dimension**, as in xarray.
  This applies in the constructor, `update`, `ds[...] = ...`, `assign`, `merge` and, in Rust, `add_var`.
- **`assign_coords` replaces a coordinate**, as in xarray.
  A replacement that would change the length of a dimension used by other variables is an error.
- **`None` attributes are rejected** with an error that names the attribute (`attribute "a": None cannot be stored ...`).
  The netCDF format has no such attribute, and a value that could not be written would fail far from its cause.
  - *In xarray:* `None` is kept in memory, and writing fails.
- **Indexes are single coordinates.**
  Label lookups run on the dimension coordinate, and there are no separate index objects.
  - These operations raise an error with a hint:
    - MultiIndexes: `set_index` with several coordinates or with `append=True`.
    - `to_stacked_array`.
    - `set_xindex`.
    - `reset_index` without `drop=True`.
  - `stack` and `unstack` work without a tuple-valued coordinate.
- **`broadcast` and `broadcast_like` return copies.**
  - *In xarray:* They return read-only views.
- **`rename_vars` on a dimension coordinate makes it a plain coordinate.**
  - *In xarray:* The coordinate stays an index under the new name.

## Units

Units belong to the data.
`da.units` is a unit, and a CF `units` attribute is decoded into it when a file is opened.

- **`da.attrs["units"]` is that unit.**
  It reads the unit as written, and it appears in `dict(da.attrs)` and in iteration.
  A `units` attribute given to a constructor becomes the unit, so `(dims, values, dict(da.attrs))` keeps it, and it is written to a file once.
  - Writing the attribute sets the unit and leaves the values as they are.
    `to` converts the values.
    A string that does not parse stays an attribute, with a warning, and the data then have no unit.
    `del`, `pop` and `clear` remove the unit, as `da.attrs = {...}` without `units` does.
  - `keep_attrs=False` keeps the unit, because it belongs to the data, so `attrs` is then `{"units": ...}`.
    *In xarray:* The unit is lost.

- **Values stay in their declared unit.**
  Data in `mm` are never normalised to `m`.
- **`+`, `-` and comparisons check dimensions.**
  - Operands with the same dimension but a different scale (`m` and `km`) are an error by default.
  - `UnitPolicy::AutoRescale` (Rust) converts to the unit of the left operand instead.
- **Bare numbers next to data with a unit.**
  - A bare number is accepted only as `0` (for ratio-scale and logarithmic units) or as NaN.
  - Any other value must be given as a `Quantity`.
    This rule applies to comparisons, `where`, `fillna`, `isin`, `put` and `query`.
    For example, `da > 280` on data in kelvin raises `UnitError`, and `da > ar.Quantity(280, "K")` works.
  - *In xarray:* The stored numbers are compared, whatever the unit.
  - **`clip` is the exception:** a bare bound is in the unit of the data, as it is in `np.clip(da.values, ...)`.
    A bound can only limit the values as they stand, so the bare bound is not ambiguous.
    A `Quantity` bound is converted as usual.
- **Plain arrays next to labelled data.**
  `da * np.ones(3)` treats a NumPy array as positional, dimensionless data broadcast onto the dimensions of `da`, as xarray does.
  A shape that does not fit raises `ValueError`.
  This rule applies to arithmetic, comparisons and logic, and to each variable of a `Dataset`.
  - Unit checks apply: `km_array + ndarray` raises `UnitError`, and `km_array * ndarray` is in `km`.
  - `da ** ndarray` is elementwise for data without a unit.
    For data with a unit, all the exponents must be equal, because different powers have no single unit.
  - *In xarray:* Units are ignored.
- **Affine and logarithmic units.**
  - `degC - degC` is a step of the size of a kelvin.
    `degC + degC`, products of °C and sums of °C are errors.
  - `dB` and the other logarithmic units convert only between units with the same reference.
- **NumPy ufuncs.**
  The unit-aware ufuncs run in Rust.
  The other ufuncs raise `TypeError` on data with a unit, instead of dropping the unit.
- **Math functions.**
  Transcendental functions require dimensionless input.
  `sin`, `cos` and `tan` take angles.
  Inverse trigonometric functions of input with a unit return radians.
- **Unit strings** follow UDUNITS-2 and CF.
  The grammar also accepts the braced exponent of LaTeX (`cm^{-3}`), `TECU` (10¹⁶ m⁻²) and `photon`, a count like `count`.
  `ph` stays the phot of UDUNITS-2 (10⁴ lx), so it is not a photon as in astropy.
  `ar.define_unit("SFU", "1e-22 W m-2 Hz-1")` adds a unit for the process (in Rust, `annoray::units::define_unit`).
  A name that already means another unit is an error.
  Each compiled extension that links annoray has its own registry, so an extension that exchanges such a unit with `annoray` defines it on both sides.
- **Python scalars.**
  `float(da)` and `int(da)` work only on dimensionless data.
  `da.item()` returns a `Quantity` when the data have a unit.
- **Calculus.**
  - Derivatives carry the unit of the data per unit of the coordinate.
  - With a time coordinate, the step is in seconds (or in `time_unit`), and the result carries that unit.
  - *In xarray:* The step is in nanoseconds, without a unit.
- **Comparing and combining.**
  - `equals` converts units, so 1 km equals 1000 m.
    `identical` requires the same unit.
  - `concat`, `merge` and `combine_first` convert compatible units into the unit of the first object.

## Element Types

- **Casts are checked.**
  - `astype` raises `ValueError` ("cannot convert ...") for NaN or ±∞ converted to an integer, for values out of range (300 as `uint8`), and for finite `float64` values beyond the range of `float32`.
  - *NumPy:* The result is `INT_MIN`, a saturated value or a wrapped value (300 as `uint8` is 44).
- **`full_like`** with an integer or boolean template requires an exact fill value.
  - *NumPy:* `0.5` is truncated to `0`.
- **Integer arithmetic is checked for overflow.**
  Integer sums are exact (`int64` or `uint64`).
- **Label types are not mixed.**
  Integer and float coordinates, or coordinates in different units, are not aligned by value, and the error asks for an explicit conversion.
- **Plain Python numbers are weak scalars** ([NEP 50](https://numpy.org/neps/nep-0050-scalar-promotion.html)): `float32` data stay `float32` in `da * 2.0`.
- **NumPy reductions** (`np.sum(da, ...)`) reject the `out=` and `dtype=` arguments.
- **Complex numbers have no order.**
  `min`, `max`, `argmin`, `argmax`, `median`, `quantile`, `rank`, sorting by complex values, `<` and `>` are errors.
  `==` and `!=` are defined.
  - *NumPy:* Complex numbers are ordered by the real part, then by the imaginary part.
- **A conversion from complex to real keeps the imaginary part.**
  `astype` to a real type raises `ValueError` for a value whose imaginary part is not zero.
  `.real`, `.imag` and `abs` take the parts explicitly.
  - *NumPy:* A `ComplexWarning` is emitted, and the imaginary part is discarded.
- **Complex data in a unit with an offset** (°C, °F) cannot be converted with `to`, because the offset has no meaning for a complex number.
  A conversion between units without an offset scales both parts.

## Indexing and Selection

- **`.loc[...]` is read-only.**
  `put_sel` writes by label.
- **Boolean masks.**
  `sel` and `isel` take a boolean array or `DataArray` along the dimension, and `where` takes a boolean NumPy array (broadcast by position), as in xarray.
  A mask whose coordinates differ from those of the object is an error.
  `where(drop=True)` also takes these masks.
- **Rust selection macros.**
  `isel!` and `sel!` take the slice syntax of Python and return a `Result`.
  They never panic.
- **`interp`.**
  - It does not extrapolate by default.
  - A scalar target gives a 0-d result with a scalar coordinate, as in xarray.
  - A NaN target gives NaN.
  - Text coordinates along the interpolated dimension are dropped.
  - The annoray library adds log-scale interpolation (`method="log_coord"`, `"log_value"` and `"loglog"`) and choices of extrapolation (`extrapolate="edge"`, `"extend"`, or a number for a power law).
- **`query`** uses a restricted expression evaluator, without `eval` or pandas.
  Calls are limited to `Q(...)` quantities and `.str` methods.

## Alignment and Combining

- **`concat` and `merge` use the new defaults of xarray:** `join="exact"`, `compat="override"` and `coords="minimal"`.
  `ConcatOptions::legacy()` and `MergeOptions::legacy()` (Rust) restore the earlier outer-join behaviour.
- **Arithmetic between a Dataset and a DataArray** does not merge the attributes of the array into the global attributes of the dataset.
- **`groupby` on a dataset** keeps the variables without the grouped dimension as they are.
  - *In xarray:* Such variables are repeated for every group.

## Computation

- **Attributes are kept by every operation**, which matches the `keep_attrs` default of xarray 2026.
  Binary operations merge the attributes of both operands and drop the keys whose values conflict.
- **NaT is skipped by every reduction**, including `min` and `max` of dates.
- **Empty bins** (`resample`, `groupby_bins`) reduce as empty arrays do: the sum is 0, the count is 0 and the mean is NaN.
- **`resample`** accepts unsorted times and NaT, and NaT belongs to no bin.
  - *In xarray:* A monotonic index is required.
- **`rolling_exp`** is native Rust, without a dependency on numba or numbagg.
  - `var`, `std`, `cov` and `corr` use a numerically robust shifted algorithm.
    The formula `E[x²] − E[x]²` of numbagg loses every digit when the values are large compared with their spread.
  - `min_weight=` is honoured.
  - *In xarray:* `min_weight=` is silently ignored.
- **`polyfit`**
  - The residuals and the covariance are computed per lane from the points actually used.
  - Lanes with too few points, or that are rank-deficient, give NaN instead of raising an error.
  - The solver is an internal singular value decomposition (SVD), without LAPACK.
- **`interpolate_na`**
  - `max_gap` works without a coordinate.
  - The methods that only SciPy provides are not supported: `quadratic`, `polynomial`, `spline`, `barycentric` and `krogh`.
- **`diff(n > 1, label="lower")`** applies the label at every step.
  - *In xarray:* The label is dropped after the first step.
- **`isin(set)`** treats the set as its elements.
- **`weighted`** rejects NaN weights.
- **Every computation is eager, without Dask.**
  Data opened from files stay lazy until they are used.
  Elementwise operations compose, and reductions stream through the data within a memory budget (`ar.set_stream_bytes`).
  - `chunk`, `persist` and `unify_chunks` have no effect, and `chunks=` is accepted and ignored.
  - `set_options` accepts the display and performance options of xarray without effect.
    Options that would change results are accepted only at the fixed values of annoray.

## Time and Calendars

- **Time zones.**
  A date-time variable carries a time zone (`.dt.tz`, `.dt.tz_convert`, `.dt.tz_localize`).
  The zone is kept through operations, written to files as a `time_zone` attribute and read back.
  The components, the resampling bins (local midnight), date-string selection and the display are wall-clock times in the zone.
  The values stay UTC `datetime64[ns]`.
  Date-times in different zones are not concatenated, merged or aligned.
  - *In xarray:* Time zones are not supported, and the timezone-aware data of pandas become object arrays of `Timestamp`s.
- **Times with a zone convert exactly.**
  The `Instant`, `ZonedDateTime` and `OffsetDateTime` types of whenever, timezone-aware `datetime`s and pandas times become UTC instants in whole nanoseconds, and a shared zone is kept.
  `whenever.PlainDateTime` and mixtures of times with and without a zone are rejected.
  `.dt.to_whenever()` returns whenever objects.
  - *NumPy:* Aware `datetime`s give `UserWarning: no explicit representation of timezones available for np.datetime64`.
    A `ZonedDateTime` becomes midnight of its date, and an `Instant` is an error.
- **Dates in the standard calendar** decode to `datetime64[ns]` when they are within its range, 1678–2262, and to CF dates otherwise.
  They are never silently shifted.
  Data read when the file is opened (dimension coordinates, or every variable with `lazy=False`) are checked value by value.
  Lazy data are classified by their first and last values, as in xarray.
  A value between them that lies outside the range is an error when the data are read.
- **`months since` and `years since` units are rejected as time units**, as in cftime.
  Decoding leaves such a variable undecoded, with a warning.
- **Masked integer times in non-standard calendars** decode to NaT.
  - *In xarray:* cftime raises `OverflowError`.
- **Durations.**
  Variables with time units but without `since` stay quantities, and `to_timedelta()` converts them.
- **`date_range`** in non-standard calendars supports only fixed steps and period starts.
- **`convert_calendar`** does not support `align_on="random"`.

## Text

- **Text is NumPy fixed-width `<U{n}`** in `.values`, in coordinates, in `to_xarray`, and in the conversions to pandas and to dictionaries.
  - *In xarray:* Text is held in object arrays, `<U` or `StringDType`, depending on the source.
- **Text has no missing value.**
  `reindex` and `pad` fill text with `""`.
  - *In xarray:* Text is filled with NaN objects.
- **The `.str` accessor** differs in two ways.
  - It rejects `encode`, `decode` and `findall`, because there is no bytes type, and it rejects `split(dim=None)`.
  - It labels the dimensions of `extractall` by what they index, where xarray swaps `group_dim` and `match_dim`.

## I/O and Encoding

- **Writing over an open file replaces it.**
  The new file is written beside the old one and renamed over it.
  Datasets still open on the old file therefore keep reading it, and a dataset can be written back to the file it was opened from.
  - *In xarray:* Writing over a file that a dataset still holds open fails, because HDF5 does not truncate an open file.
    The dataset must be loaded and closed first.
- **Pure-Rust backends** read and write netCDF-3 (CDF-1, CDF-2 and CDF-5), netCDF-4/HDF5 and Zarr v2 and v3 without the C libraries.
  `engine` accepts only these formats, and unknown keywords are errors.
- **Files in netCDF-3 hold types that xarray rejects.**
  Unsigned integers are stored with `_Unsigned="true"`, and `int64` is narrowed to `int32` when the values fit.
- **Stacked dimensions** are written as CF "compression by gathering" (the layout of cf_xarray) and decoded back.
- **Files are flushed to the operating system on close, without `fsync`**, as `nc_close` of netCDF-C does.
- **`to_netcdf(mode="a")`** writes a temporary file and moves it over the original, so a failed append leaves the file as it was.
  With `append_dim` or `region`, which xarray supports for Zarr only, the file is written in place instead.
  [Writing in place](user-guide/io.md#writing-in-place) and `NetcdfWriter` describe this mode.
- **Opening** also accepts the bytes of a file and binary file-like objects, which are read whole.
- **`decode_coords="all"`** keeps a CF attribute that names a variable the file lacks, with a warning.
  *In xarray:* The attribute is dropped.
- **`close()` and `with` blocks have no effect.**
  Files are memory-mapped and released with the object.
- **HDF5.**
  - Compound variables are read as one variable per field (`var.field`), and variable-length variables as CF contiguous ragged arrays.
    Both are written back in their own form.
    Reference, opaque and top-level array types are reported as unsupported, not misread.
  - Enumerations keep their names (in `encoding["dtype"].metadata`, as in xarray), and the booleans of h5py are read as booleans.
  - Virtual datasets are read, and a missing source file is an error.
    *HDF5:* The part of a missing source is filled with the fill value.
  - Chunks compressed with bzip2, BloscLZ, LZF, Bitshuffle, N-Bit, Scale-Offset, SZIP, Blosc2, ZFP, SZ and SZ3 are read but not written.
- **Zarr.**
  - Only local directory stores are supported.
  - Appends and region writes are not supported.
  - Complex numbers are stored as `<c8` and `<c16` (v2) and as `complex64` and `complex128` (v3), with `[re, im]` fill values.
  - Arrays without dimension names are skipped with a warning.

## DataTree

- **Nodes are views of a shared tree.**
  Edits by path are validated before anything changes.
  - A node removed from its tree is no longer reachable through views taken before the removal.
    Call `copy()` first to keep it.
  - *In xarray:* The removed node lives on as its own tree.
- **`tree["a/v"]` returns a copy**, so an edit of its attributes does not change the tree.
- **`where` on DataTree** is an addition of annoray.

## Python API

- `import annoray` loads neither xarray, pandas nor matplotlib.
  NumPy is the only required dependency.
  The optional extras are matplotlib (the `plot` extra), xarray and astropy.
- The `Variable`, `IndexVariable`, `Coordinates` and `CFTimeIndex` classes of xarray are not provided.
- Unknown attributes cannot be set on objects.
  Accessors registered with `register_*_accessor` work.
- `len()` of a 0-d array raises `TypeError`.

## Not Supported

The following features are not supported.

- `curvefit`, because it wraps `curve_fit` of SciPy and annoray does not depend on SciPy.
- MultiIndexes, `to_stacked_array`, `set_xindex` and `unstack(sparse=True)`.
- Remote Zarr stores, Zarr appends and region writes.
- SZ and SZ3 chunks of integer data.
- The non-regression 2-D and 3-D Lorenzo path of SZ, and its point-wise relative mode without acceleration, neither of which is written with the default settings.
- Writing in place to HDF5 datasets indexed by fixed arrays, extensible arrays or version-2 B-trees, which h5py writes with `libver="latest"`.
- Dask arrays.
- Free-threaded CPython builds.
- Plotting with cftime axes, `hue_style` and marker-size legends, `lines()` and faceted `hist`.
