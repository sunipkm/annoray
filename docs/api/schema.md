---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Schemas

This page is intended for Python users who validate the structure of datasets.
A {class}`Schema` states what a dataset must hold: its data variables, its coordinates and its attributes.
For each variable it states the dimensions, element type, unit, sizes and attributes.
{meth}`Schema.check` raises a {class}`SchemaError` that lists every difference between the dataset and the schema, not only the first.
{meth}`Schema.problems` returns the same list.
Only metadata is read, so a file opened lazily is checked without reading its values.
Variables that the schema does not name are permitted, unless the schema is created with `closed=True`.
The xarray library has no counterpart.

Each variable is described by a dict of requirements, and every key is optional:

| Key                  | Meaning                                                                                                              |
| -------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `dims`               | The dimensions of the variable, in order (`ndim` requires only their number)                                         |
| `dtype`              | The element type: a name (`"float32"`) or a NumPy dtype, compared without casts                                      |
| `units`              | The unit, compared as units compare (`"km"` equals `"1000 m"`); `None` requires no unit, which differs from `"1"`    |
| `convertible`        | A unit to which the unit of the variable must convert                                                                |
| `dimension`          | A {class}`Dimension`, or a unit whose dimension the variable must have (`"m"` permits any length)                    |
| `sizes`, `min_sizes` | The lengths of dimensions, exact or minimum                                                                          |
| `attrs`              | The attributes of the variable, in the form used for the attributes of the dataset                                   |
| `optional`           | Whether the variable is permitted to be absent                                                                       |

Each attribute maps to the value it must have, to a `set` of permitted values, or to `...` to permit any value.
Text compares as `.attrs` shows it.
A one-element `NC_STRING` array, which netCDF4-python and xarray write for non-ASCII text, equals its single string.

```{code-cell} python
import numpy as np
import annoray as ar

schema = ar.Schema(
    data_vars={"intensity": {"dims": ["y", "x"], "dtype": "float32", "units": "1"}},
    coords={"x": {"dims": "x", "dimension": "m"}},
    attrs={"format": "prism-map", "version": {"1", "2"}},
)
ds = ar.Dataset(
    {"intensity": (("y", "x"), np.zeros((3, 4)), {"units": "%"})},
    coords={"x": ("x", np.arange(4.0), {"units": "s"})},
    attrs={"format": "prism-map"},
)
try:
    schema.check(ds)
except ar.SchemaError as e:
    print(e)
```

```{eval-rst}
.. currentmodule:: annoray

.. autosummary::
   :toctree: generated/

   Schema
   Schema.check
   Schema.problems
   SchemaError
```
