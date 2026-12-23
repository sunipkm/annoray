---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Units and Quantities

This chapter is intended for users of annoray who compute with physical units in Python.
In annoray a physical unit is part of the data, not an attribute beside it.
Every {class}`~annoray.DataArray` carries a {class}`~annoray.Unit` or no unit.
Single values with a unit are {class}`~annoray.Quantity` objects.
Every operation checks that the units of its operands are compatible.
A CF `units` attribute is decoded into a unit when a file is opened, and written back when the file is saved.

```{code-cell} python
import numpy as np
import annoray as ar
```

## Writing Units

Units are written in the [UDUNITS-2](https://docs.unidata.ucar.edu/udunits/current/) grammar that the [CF conventions](https://cfconventions.org/) use, so every `units` attribute of a CF file parses as it is.
The same unit has several spellings:

```{code-cell} python
same = ["m/s", "m s-1", "m.s-1", "m s^-1", "meters per second", "m.s**-1"]
print({ar.Unit(s) == ar.Unit("m/s") for s in same})
```

The following table lists the forms that the grammar accepts.

| Form                                           | Examples                                            |
| ---------------------------------------------- | --------------------------------------------------- |
| Symbols, with SI prefixes                      | `km`, `hPa`, `µm` or `um`, `GHz`, `mGal`, `kG`      |
| Names, singular or plural, with prefixes       | `meter`, `metres`, `kilogram`, `millibar`           |
| Products: space, `.` or `*`                    | `kg m2 s-2`, `kg.m2.s-2`, `N*m`                     |
| Quotients                                      | `W/m2`, `W m-2`, `mol/(m2 s)`                       |
| Powers: bare digits, `^`, `**` or LaTeX braces | `m2`, `m^2`, `m**2`, `s-1`, `cm^{-3}`               |
| Numeric factors                                | `100 Pa`, `1e-3`, `0.01 m`                          |
| Offsets and epochs                             | `degC`, `°F`, `K @ 273.15`, `days since 2000-01-01` |
| Logarithmic                                    | `dB`, `B`                                           |
| Dimensionless                                  | `1`, `""`, `%`, `ppm`                               |

A string that does not parse is an error when the unit is created, not later:

```{code-cell} python
try:
    ar.Unit("meters per fortnite")
except ar.UnitError as e:
    print("UnitError:", e)
```

## Units on Data

```{code-cell} python
speed = ar.DataArray([4.0, 12.5, 30.0], dims="t", units="km/h")
print(speed.units, "→", speed.to("m/s").values)
```

`to` converts to any unit of the same dimension.
The conversion is exact where the conversion factor is a rational number: inches to centimetres is 127/50, not a rounded float.
Conversions that involve π, such as degrees to radians, are as exact as a double permits.
`float32` data remains `float32`.

The CF `units` attribute of a file becomes the unit of the variable it belongs to, and `to_netcdf` writes the unit back as the attribute.
`da.attrs["units"]` is a view of the same unit, so the two cannot disagree.
Reading it returns the unit as written.
Assigning to it sets the unit without changing the values, and `del` clears the unit; `to` converts the values.

```{code-cell} python
relabelled = ar.DataArray([1.0, 2.0], dims="x", units="km")
print(relabelled.attrs)
relabelled.attrs["units"] = "m"
print(relabelled.units, relabelled.values, relabelled.to("m").values)
```

A `units` attribute that does not parse, in a file or given to a constructor, is kept as a plain attribute, with a warning that names the reason.
Such an attribute is a typo, or a spelling outside UDUNITS-2 and CF, such as `"counts per detector pixel"`.
The variable then has no unit: conversions and unit checks reject it instead of guessing, and the attribute is written back unchanged.
`open_dataset(decode_units=False)` keeps every `units` attribute as text, without warnings, as xarray does.

```{code-cell} python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    odd = ar.DataArray([1.0, 2.0], dims="x", attrs={"units": "counts per detector pixel"})
print(odd.units, odd.attrs["units"])
print(caught[0].message)
```

## Quantities

```{code-cell} python
d = ar.Quantity(2.5, "km")
t = ar.Quantity(30, "min")
v = d / t
print(v, "=", v.to("m/s"))
print(ar.Quantity(1, "km") == ar.Quantity(1000, "m"), ar.Quantity(1, "km") > ar.Quantity(900, "m"))
```

A quantity is also made by multiplying a number by a unit (`2.5 * ar.Unit("km")`).
A quantity is accepted wherever a value with a unit is expected: as an operand of a data array, as a label in `sel`, and as the value of `put`, `where` and `fillna`.

The unit of a quantity is interned: each spelling is parsed once and kept in a process-wide table, so quantities are inexpensive to create and copy.
The table has a maximum size, 65,536 units by default, which {func}`~annoray.set_intern_cap` sets.
Past this size, a quantity in a new unit raises a `UnitError`.

### Complex Quantities

The magnitude of a quantity is a `float` or a `complex`.
A complex quantity follows the rules of complex data.
Conversion scales both parts, and a unit with an offset, such as °C, is not converted.
Real and complex operands give a complex result.
Complex quantities have no order, so only `==` and `!=` are supported.
`.real`, `.imag` and `abs()` are real quantities in the same unit, and `.item()` of complex data with a unit is a complex quantity.

```{code-cell} python
v = ar.Quantity(3 + 4j, "V")
i = ar.Quantity(0.5j, "A")
print(v / i)  # an impedance
print(v.real, v.imag, abs(v), v.to("mV"))
z = ar.DataArray([1 + 2j, 3 - 1j], dims="x", units="V")
print(repr(z.sum().item()))
try:
    v < v.conjugate()
except TypeError as e:
    print("TypeError:", e)
```

## Arithmetic Rules

The annoray library rejects operations whose result would depend on an unstated assumption about units.

**Dimensions must match** for `+`, `-` and comparisons:

```{code-cell} python
try:
    speed + ar.Quantity(1.0, "m")
except ar.UnitError as e:
    print("UnitError:", e)
```

**Scales must match as well.** Adding kilometres to metres is rejected, because the unit of the result would have to be chosen silently.
One operand is converted first:

```{code-cell} python
a = ar.Quantity(1.0, "km")
b = ar.Quantity(250.0, "m")
try:
    a + b
except ar.UnitError as e:
    print("UnitError:", e)
print(a + b.to("km"))
```

Comparisons convert compatible units (`1 km > 900 m` above).
A comparison returns a truth value, which has no unit.

**`*`, `/` and powers combine units**, as in `km / min` above, and `m s-1 * s` is `m`.
Integer powers and exact roots of dimensioned data are supported (`(m2) ** 0.5` is `m`).
Other powers require dimensionless data.

**Temperatures and other offset units.** The difference of two absolute temperatures is a temperature *step*, in kelvin-sized degrees.
Their sum has no meaning:

```{code-cell} python
print(ar.Quantity(20, "degC") - ar.Quantity(15, "degC"))
try:
    ar.Quantity(20, "degC") + ar.Quantity(15, "degC")
except ar.UnitError as e:
    print("UnitError:", e)
```

Products of offset units (`degC * m`) are errors, so the data are converted to an absolute scale (`K`) first.
Sums over a dimension (`sum`) reject °C.
`mean`, `min` and `max` keep °C, and `std` is a step in K.

**Logarithmic units** (`dB`, `B`) convert only between units with the same reference.

**Functions.** Transcendental functions (`np.exp`, `np.log`) require dimensionless input.
`np.sin`, `np.cos` and `np.tan` accept angles, which they convert to radians, or plain numbers.
Inverse trigonometric functions of data with a unit return radians.
NumPy ufuncs without a unit rule reject data with a unit instead of dropping the unit.

## Plain Numbers beside Units

A number without a unit next to data with a unit is accepted only where its meaning does not depend on the unit: `0` (for ratio-scale and logarithmic units) and NaN.
Any other value is given as a quantity, so that a threshold cannot silently be in the wrong unit:

```{code-cell} python
temp = ar.DataArray([281.2, 283.9, 290.5], dims="x", units="K")
print(temp.where(temp > ar.Quantity(10, "degC")).values)
try:
    temp > 10
except ar.UnitError as e:
    print("UnitError:", e)
```

The same rule applies to `where`, `fillna`, `isin`, `put` and `query`.
`clip` is the exception: a bare bound is in the unit of the data, as in `np.clip(da.values, ...)`, because a bound can only limit the values as they stand.

A NumPy array beside labelled data is positional and dimensionless.
`km_array * ndarray` is in `km`, and `km_array + ndarray` raises a `UnitError`.

## Defining Units

`define_unit` adds a unit for the current process.
The unit converts exactly, accepts SI prefix symbols, and is read from and written to files as spelled.
Defining a name that already denotes another unit is an error.
Defining a unit again with its existing definition has no effect.

```{code-cell} python
ar.define_unit("SFU", "1e-22 W m-2 Hz-1")
print(ar.Quantity(2.5, "SFU").to("W m-2 Hz-1"))
print(ar.DataArray([1.0], dims="x", units="kSFU").units)
```

Files that name the unit must be opened after the unit is defined.
An extension module that links `annoray-pyo3` has its own registry.
To exchange such a unit, the extension module defines it in that registry as well, with `annoray::units::define_unit`.
Built-in units, such as `TECU` (10¹⁶ m⁻²), require neither step.

## Unit Systems

All of UDUNITS-2 is available.
The tables below list the units most often required in each system, with their usual symbols.
The test suite checks every entry against the units engine.
Symbols accept SI prefixes (`kG`, `cP`, `mJy`), and so do names (`kilogauss`).

### SI

The table lists the seven SI base units, the radian (a dimension of its own in annoray, as in astropy), the derived units with special names, and the units accepted for use with the SI.

| Unit              | Symbol          | Value                       |
| ----------------- | --------------- | --------------------------- |
| metre             | `m`             | base                        |
| kilogram          | `kg`            | base                        |
| second            | `s`             | base                        |
| ampere            | `A`             | base                        |
| kelvin            | `K`             | base                        |
| mole              | `mol`           | base                        |
| candela           | `cd`            | base                        |
| radian            | `rad`           | base                        |
| newton            | `N`             | `kg m s-2`                  |
| pascal            | `Pa`            | `N m-2`                     |
| joule             | `J`             | `N m`                       |
| watt              | `W`             | `J s-1`                     |
| coulomb           | `C`             | `A s`                       |
| volt              | `V`             | `W A-1`                     |
| ohm               | `ohm`           | `V A-1`                     |
| tesla             | `T`             | `V s m-2`                   |
| hertz             | `Hz`            | `s-1`                       |
| litre             | `L`             | `1e-3 m3`                   |
| tonne             | `t`             | `1000 kg`                   |
| minute, hour, day | `min`, `h`, `d` | `60 s`, `3600 s`, `86400 s` |
| degree (angle)    | `degree`        | `pi/180 rad`                |
| electronvolt      | `eV`            | `1.602176634e-19 J`         |
| bar               | `bar`           | `1e5 Pa`                    |

### CGS

Mechanical CGS units are exact multiples of SI units.
CGS electromagnetic units are mapped onto SI quantities by their standard correspondence (1 G = 10⁻⁴ T, 1 statC = 1/2997924580 C), as UDUNITS and astropy map them.
Values convert, but equations written in Gaussian form keep their factors of 4π and *c* relative to their SI form.

| Unit                   | Symbol               | Value              |
| ---------------------- | -------------------- | ------------------ |
| centimetre             | `cm`                 | `0.01 m`           |
| gram                   | `g`                  | `1e-3 kg`          |
| dyne                   | `dyn`                | `1e-5 N`           |
| erg                    | `erg`                | `1e-7 J`           |
| barye                  | `Ba`                 | `0.1 Pa`           |
| poise                  | `P`                  | `0.1 Pa s`         |
| stokes                 | `St`                 | `1e-4 m2 s-1`      |
| galileo (gal)          | `Gal`                | `0.01 m s-2`       |
| kayser                 | `kayser`             | `100 m-1`          |
| gauss                  | `G`                  | `1e-4 T`           |
| maxwell                | `Mx`                 | `1e-8 Wb`          |
| oersted                | `Oe`                 | `250/pi A m-1`     |
| statcoulomb (franklin) | `statC`, `Fr`, `esu` | `C/2997924580`     |
| statampere             | `statA`              | `statC s-1`        |
| statvolt               | `statV`              | `299.792458 V`     |
| abampere (biot)        | `abA`, `Bi`          | `10 A`             |
| abcoulomb              | `abC`                | `10 C`             |
| abvolt                 | `abV`                | `1e-8 V`           |
| jansky (astronomy)     | `Jy`                 | `1e-26 W m-2 Hz-1` |

### US Customary and Imperial

The values are the legal definitions (NIST SP 811 and Handbook 44), so conversions are exact: a US gallon is 231 in³, and a pound is 0.45359237 kg.
US and imperial (UK) volumes differ and have separate names.
The bare names denote the US volumes.
Since 2023, the fathom, chain, rod and furlong are based on the international foot.
The US survey foot keeps its own name.

| Unit                  | Symbol                         | Value              |
| --------------------- | ------------------------------ | ------------------ |
| inch                  | `in`                           | `0.0254 m`         |
| foot                  | `ft`                           | `0.3048 m`         |
| yard                  | `yd`                           | `0.9144 m`         |
| mile                  | `mi`                           | `1609.344 m`       |
| nautical mile         | `nmi`                          | `1852 m`           |
| fathom                | `fathom`                       | `6 ft`             |
| furlong               | `furlong`                      | `660 ft`           |
| US survey foot        | `US_survey_foot`               | `1200/3937 m`      |
| acre                  | `acre`                         | `43560 ft2`        |
| pound                 | `lb`, `lbm`                    | `0.45359237 kg`    |
| ounce                 | `oz`                           | `lb/16`            |
| troy ounce            | `ozt`                          | `31.1034768 g`     |
| grain                 | `gr`                           | `6.479891e-5 kg`   |
| stone                 | `stone`                        | `14 lb`            |
| short ton             | `short_ton`                    | `2000 lb`          |
| long ton              | `long_ton`                     | `2240 lb`          |
| US gallon             | `gallon`, `US_gallon`          | `231 in3`          |
| US quart              | `qt`                           | `gallon/4`         |
| US pint               | `pt`                           | `gallon/8`         |
| US fluid ounce        | `fl_oz`, `floz`                | `gallon/128`       |
| imperial gallon       | `UK_gallon`, `imperial_gallon` | `4.54609 L`        |
| imperial pint         | `UK_pint`, `imperial_pint`     | `UK_gallon/8`      |
| imperial fluid ounce  | `UK_fluid_ounce`               | `UK_gallon/160`    |
| pound-force           | `lbf`                          | `lb 9.80665 m s-2` |
| pound per square inch | `psi`                          | `lbf in-2`         |
| mile per hour         | `mph`                          | `mi/h`             |
| knot                  | `knot`, `kt`                   | `nmi/h`            |
| degree Fahrenheit     | `degF`, `°F`                   | `degR @ 459.67`    |
| degree Rankine        | `degR`                         | `K/1.8`            |
| British thermal unit  | `BTU`                          | `1055.05585262 J`  |
| horsepower            | `hp`                           | `550 ft lbf/s`     |

### Other Common Units

Physical constants take the exact values of the 2019 SI (the electronvolt, the elementary charge) or the values of CODATA 2022 (the dalton).
The light year and the parsec follow from the exact astronomical unit and the Julian year.

| Unit                          | Symbol                | Value                  |
| ----------------------------- | --------------------- | ---------------------- |
| standard atmosphere           | `atm`                 | `101325 Pa`            |
| torr                          | `Torr`                | `atm/760`              |
| millimetre of mercury         | `mmHg`                | `133.322387415 Pa`     |
| hectare                       | `hectare`             | `1e4 m2`               |
| total electron content unit   | `TECU`                | `1e16 m-2`             |
| ångström                      | `angstrom`, `Å`, `AA` | `1e-10 m`              |
| degree (of arc)               | `deg`, `degree`, `°`  | `pi/180 rad`           |
| arcminute                     | `arcmin`              | `deg/60`               |
| arcsecond                     | `arcsec`              | `arcmin/60`            |
| milliarcsecond                | `mas`                 | `1e-3 arcsec`          |
| microarcsecond                | `uas`, `µas`          | `1e-6 arcsec`          |
| barn                          | `barn`                | `1e-28 m2`             |
| watt-hour                     | `Wh`                  | `3600 J`               |
| calorie (international table) | `cal`                 | `4.1868 J`             |
| elementary charge             | `e`                   | `1.602176634e-19 C`    |
| dalton (atomic mass unit)     | `Da`, `u`             | `1.66053906892e-27 kg` |
| astronomical unit             | `au`                  | `149597870700 m`       |
| light year                    | `ly`                  | `9460730472580800 m`   |
| parsec                        | `pc`                  | `648000/pi au`         |

### Symbols to read carefully

Some short symbols mean something other than a guess might suggest.
The meanings below are those of UDUNITS, and therefore of CF, or the established ones:

| Written              | Means                                                     | Not                                        |
| -------------------- | --------------------------------------------------------- | ------------------------------------------ |
| `gal`, `Gal`, `mGal` | galileo, the CGS unit of acceleration (gravity anomalies) | gallon: `gallon`, `US_gallon`, `UK_gallon` |
| `oz`                 | avoirdupois ounce (mass)                                  | fluid ounce: `fl_oz`                       |
| `pt`                 | US liquid pint                                            | imperial pint: `UK_pint`                   |
| `nmi`                | nautical mile                                             | nano-mile                                  |
| `mph`, `kph`         | miles, kilometres per hour                                | milli-, kilo-phot                          |
| `ph`                 | phot (10⁴ lx)                                             | photon: `photon`, `photons` (a count)      |
| `t`                  | tonne (1000 kg)                                           | short ton: `short_ton`                     |
| `G`                  | gauss                                                     | giga- (a prefix, as in `GHz`)              |
| `P`                  | poise                                                     | peta- (a prefix, as in `PW`)               |
| `Gs`                 | gigasecond                                                | gauss: `G`                                 |
| `yr`, `year`         | tropical year (UDUNITS)                                   | Julian year: `365.25 d`                    |
| `C`                  | coulomb                                                   | degree Celsius: `degC`, `°C`               |

```{code-cell} python
for s in ["gal", "gallon", "oz", "fl_oz", "nmi", "mph", "kG"]:
    u = ar.Unit(s)
    print(f"{s:>7}: dimension {u.dimension}, {u.si_factor:g} in SI units")
```

## Time

Time units with an epoch (`days since 2000-01-01`, `hours since 1970-01-01 00:00`) are decoded into dates in the CF calendar of the variable.
All CF calendars are supported.
A time unit without an epoch (`days`, `hours`) is a duration and remains a quantity, which {meth}`~annoray.DataArray.to` converts like any other unit.
`months` and `years` are rejected as units with an epoch, as cftime rejects them, because their length varies.

## Dimension Annotations

`annoray.dims` names dimensions as classes.
The classes create checked quantities, recognize them, and annotate functions.
{func}`annoray.dims.checked` enforces the annotations at every call:

```{code-cell} python
from annoray.dims import Length, Time, Velocity, Dim, checked
from annoray import Quantity

class Jerk(Dim, dimension=Length / Time**3):
    """Rate of change of acceleration."""

@checked
def mean_speed(d: Quantity[Length], t: Quantity[Time]) -> Quantity[Velocity]:
    return d / t

print(mean_speed(Length(42.195, "km"), Time(2.1, "h")).to("km/h"))
print(isinstance(ar.Quantity(3, "m s-3"), Jerk))
try:
    mean_speed(Time(1, "h"), Time(2.1, "h"))
except ar.UnitError as e:
    print("UnitError:", e)
```

In Rust the same names are types, and the check happens at compile time:

```rust
use annoray::dims::{Length, Time, Velocity};
use annoray::Quantity;

let d = Quantity::<Length>::new(2.5, "km")?;
let t = Quantity::<Time>::new(30.0, "min")?;
let v: Quantity<Velocity> = (&d / &t)?; // any other dimension is a type error
```

## Other Unit Libraries

- **astropy** (`annoray[astropy]`): `to_astropy()` on units, quantities and arrays, and {func}`annoray.from_astropy`.
  Units correspond through their decomposition into SI units and the radian.
  They keep their names where both libraries define a name in the same way.
- **xarray and pint-xarray**: {meth}`~annoray.DataArray.to_xarray` writes the unit as the `units` attribute, as pint-xarray and cf-xarray expect.
- **Rust**: The `uom` and `whippyunits` features convert to and from the compile-time quantities of those crates.

