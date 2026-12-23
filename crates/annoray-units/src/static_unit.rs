//! The bridge to compile-time unit libraries.
//! It holds the trait [`StaticUnit`], implemented behind the `uom` and `whippyunits` features,
//! and the conversions between such quantities and [`Quantity`].

use crate::{Converter, Dyn, Kind, Quantity, Unit, UnitError};

/// A numeric type that a [`StaticUnit`] can store.
/// Values cross the bridge as `f64`.
pub trait StaticValue: Copy + 'static {
    /// Return the value as `f64`.
    fn to_f64(self) -> f64;

    /// Return the nearest value to `x`.
    fn from_f64(x: f64) -> Self;
}

impl StaticValue for f64 {
    fn to_f64(self) -> f64 {
        self
    }

    fn from_f64(x: f64) -> Self {
        x
    }
}

impl StaticValue for f32 {
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn from_f64(x: f64) -> Self {
        x as Self
    }
}

/// A quantity type whose unit is fixed at compile time, such as the `uom` and `whippyunits`
/// quantities behind the features of the same names.
///
/// The trait permits runtime-checked values (a [`Quantity`], an annoray array) to be converted
/// to and from compile-time-checked ones.
/// When the unit and the layout match exactly, the values are viewed in place.
pub trait StaticUnit: Sized {
    /// The underlying numeric type.
    type Value: StaticValue;

    /// Return the unit in which values of this type are expressed, in the runtime unit system.
    ///
    /// # Errors
    /// Returns [`UnitError::Unsupported`] for units that the runtime system cannot represent,
    /// such as the information kind of `uom`.
    /// Returns [`UnitError::Overflow`] for exponents beyond its range.
    fn unit() -> Result<Unit, UnitError>;

    /// Wrap a raw value that is already expressed in [`unit()`](Self::unit).
    fn from_raw(v: Self::Value) -> Self;

    /// Return the raw value, expressed in [`unit()`](Self::unit).
    fn into_raw(self) -> Self::Value;

    /// Whether the library treats angle as dimensionless, as `uom` does.
    /// Conversions then ignore the angle dimension on both sides, after scaling degrees and
    /// similar units to radians.
    const ANGLE_DIMENSIONLESS: bool = false;

    /// Return whether values are differences, as for the `TemperatureInterval` of `uom`.
    /// An absolute source unit, such as °C, then converts by its step size, without its offset.
    fn is_difference() -> bool {
        false
    }

    /// Return the raw values viewed as this type, without copying, when the layouts are
    /// identical, as for the `repr(transparent)` `Quantity` of `whippyunits`.
    /// Returns `None` otherwise.
    fn view_slice(values: &[Self::Value]) -> Option<&[Self]> {
        let _ = values;
        None
    }
}

/// Return the converter that takes values in `from` to values of `Q`.
///
/// # Errors
/// Returns [`UnitError::Incompatible`] if `from` measures another quantity, and the errors of
/// [`StaticUnit::unit`].
pub fn converter_into<Q: StaticUnit>(from: &Unit) -> Result<Converter, UnitError> {
    let target = Q::unit()?;
    let from = if Q::is_difference() {
        from.delta()
    } else {
        from.clone()
    };
    if Q::ANGLE_DIMENSIONLESS {
        from.erase_angle().converter_to(&target.erase_angle())
    } else {
        from.converter_to(&target)
    }
}

/// Return the converter that takes values of `Q` to values in `to`.
///
/// # Errors
/// Returns the errors of [`converter_into`].
pub fn converter_from<Q: StaticUnit>(to: &Unit) -> Result<Converter, UnitError> {
    let source = Q::unit()?;
    let to = if Q::is_difference() {
        to.delta()
    } else {
        to.clone()
    };
    if Q::ANGLE_DIMENSIONLESS {
        source.erase_angle().converter_to(&to.erase_angle())
    } else {
        source.converter_to(&to)
    }
}

impl Quantity<Dyn> {
    /// Convert a compile-time quantity (`uom`, `whippyunits`) to a runtime one, in its unit.
    ///
    /// # Errors
    /// Returns the errors of [`StaticUnit::unit`].
    pub fn from_static<Q: StaticUnit>(q: Q) -> Result<Self, UnitError> {
        Self::new(q.into_raw().to_f64(), Q::unit()?)
    }
}

impl<K: Kind> Quantity<K> {
    /// Convert this quantity to a compile-time one (`uom`, `whippyunits`), in the unit of `Q`.
    ///
    /// # Errors
    /// Returns [`UnitError::Incompatible`] if `Q` measures another quantity, and the errors of
    /// [`StaticUnit::unit`].
    pub fn to_static<Q: StaticUnit>(&self) -> Result<Q, UnitError> {
        let c = converter_into::<Q>(self.unit())?;
        Ok(Q::from_raw(Q::Value::from_f64(c.apply(self.value()))))
    }
}
