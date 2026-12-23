# annoray-units

This document describes the `annoray-units` crate for Rust users.
The crate provides physical units with exact scales, checked at run time and at compile time.
It is the units layer of [annoray](https://docs.rs/annoray), and it is independent of annoray.

- **Exact scales:** Scales are prime-factorised (`2^a · 3^b · 5^c · π^d · residual`), so SI prefixes and the factors of the minute, hour, day and degree are exact, and unit equality requires no tolerance.
  A conversion factor is the `f64` nearest the exact value (an inch is exactly `0.0254 m`), except where π enters.
- **Grammar:** The parser accepts the UDUNITS-2 and CF syntax, backed by the complete UDUNITS-2 database, and the UCUM-style form `kg.m2/s2`.
- **Unit systems:** The crate supports SI, CGS (`dyn`, `erg`, `G`, `Mx`, `P`, `St`, `Gal`, `statC` and others, whose symbols take SI prefixes: `kG`, `cP`, `mGal`) and the US customary and imperial systems (`ft`, `lb`, `oz`, `gallon`, `UK_gallon`, `psi`, `mph`, `nmi` and others).
  Customary units and physical constants use their legal or 2019 SI definitions where the UDUNITS database rounds or predates them: a US gallon is 231 in³, and the electronvolt is 1.602176634e-19 J.
  The angle and wavelength symbols of astronomy and optics are also parsed: `deg`, `arcmin`, `arcsec`, `mas`, `uas` and `AA`.
- **Non-multiplicative units:** Affine units (°C), epoch units (`days since 1970-01-01`) and logarithmic units (dB) are supported.
- **Instants and durations:** `Instant` and `Duration` are 64-bit nanosecond counts, with the memory layout of NumPy's `datetime64[ns]` and `timedelta64[ns]`.
- **Calendars:** All CF calendars (`noleap`, `360_day` and others) are supported through `CfDate`, which converts to and from instants.
- **Dimension-typed quantities:** `Quantity<D>` carries `typenum` exponents over the eight base dimensions (the SI base dimensions and angle).
  Derived dimensions are composed with `dimension!`, and dimensional errors are type errors.
- **Complex quantities:** `Quantity<D, Complex<f64>>` holds a complex number under the same rules.
  Conversion scales both parts, and units with an offset are rejected.
  Complex quantities have no order.
- **Interned units:** `UnitId` is a `Copy` handle to a unit, which is kept once per spelling in a process-wide table.
  The table is capped at 65,536 entries by default (`set_intern_cap`).
  Quantities hold a `UnitId`, so they are `Copy`, and a unit string seen before is looked up instead of parsed again.

```rust
use annoray_units::{Unit, UnitPolicy};

let km: Unit = "km".parse()?;
let m: Unit = "m".parse()?;
assert_eq!(km.converter_to(&m)?.factor(), 1000.0);
assert!(km.plan_add(&m, UnitPolicy::Strict).is_err()); // scale mismatch under Strict

let c: Unit = "degC".parse()?;
assert_eq!(c.converter_to(&"K".parse()?)?.apply(20.0), 293.15);
# Ok::<(), annoray_units::UnitError>(())
```

```rust
use annoray_units::dims::{Length, Time};
use annoray_units::{Quantity, dimension};

dimension! {
    /// Rate of change of acceleration.
    pub Jerk = Length / Time^3;
}

let d = Quantity::<Length>::new(1.0, "m")?;
let t = Quantity::<Time>::new(2.0, "s")?;
let j: Quantity<Jerk> = (&(&(&d / &t)? / &t)? / &t)?; // L T^-3; any other exponent is a type error
assert_eq!(j.value(), 0.125);
# Ok::<(), annoray_units::UnitError>(())
```

## Compile-Time Unit Libraries

The `uom` and `whippyunits` features implement `StaticUnit` for the quantity types of those libraries, which provides the conversions `Quantity::to_static::<Q>()` and `Quantity::from_static(q)`:

- The **whippyunits** library shares the model of this crate: eight dimensions, angle included, and `2^a 3^b 5^c π^d` scales.
  Units therefore map one to one, and equal units convert without rescaling.
  Only the default brand is bridged.
- The **uom** library stores coherent SI values and treats angle as dimensionless.
  Conversions erase the angle dimension on both sides, so degrees are scaled to radians.
  Quantities of an angle kind without a mass exponent are returned in radians.
  `ThermodynamicTemperature` is absolute, while `TemperatureInterval` converts affine sources by their step only.
  Information quantities are rejected.

## License

The crate is dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at the licensee's option.
