//! Conversion of element types, as xarray's `astype`, and constant arrays shaped like others, as
//! `full_like`.
//!
//! Numbers and booleans convert to one another.
//! Unlike the unchecked casts of NumPy, a value without a counterpart in the target type is an
//! error rather than an arbitrary result:
//!
//! - A float converted to an integer is truncated toward zero, as in NumPy.
//!   NaN, ±∞ and values outside the range of the target are errors, where NumPy gives `INT_MIN`,
//!   saturates or wraps.
//! - An integer converted to another integer type must fit, where NumPy wraps: 300 as `uint8` is
//!   44.
//! - `f64` converted to `f32` is rounded.
//!   A finite value beyond the range of `f32` is an error, where NumPy gives ∞.
//! - An integer converted to a float is rounded to the nearest representable value, as in NumPy.
//! - A conversion to `bool` tests for a nonzero value, so NaN is true, as in NumPy.
//!   A `bool` converted to a number is 0 or 1.
//! - A number converted to a complex number has a zero imaginary part.
//!   `complex128` converted to `complex64` rounds each part, as `f64` converted to `f32` does.
//!   A complex number converted to a real or integer type requires a zero imaginary part, where
//!   NumPy drops it with a warning.
//!   A complex number converted to `bool` tests for a nonzero value.
//!
//! The unit is kept, except for a boolean result, which has no unit.
//! Converting to the current type returns a copy.
//! Lazy data stays lazy: it is converted block by block when it is read.
//! Strings, dates and durations are not converted.

use ndarray::ArrayD;
use num_complex::Complex;

use crate::{
    CoreError, DType, DataArray, DataArrayBase, Dataset, DatasetBase, Element, Owned, Repr, Result,
    TypedArray, Variable, VariableBase, View,
};

/// A source value, widened without loss.
#[derive(Clone, Copy)]
enum Wide {
    Int(i128),
    Float(f64),
    /// The real and imaginary parts.
    Complex(f64, f64),
}

impl std::fmt::Display for Wide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::Complex(re, im) => write!(f, "{}", Complex::new(*re, *im)),
        }
    }
}

/// A target element type of [`astype`](VariableBase::astype).
trait CastTo: Element + Copy {
    /// Return the value as `Self`, or the reason why it has no counterpart.
    fn from_wide(v: Wide) -> std::result::Result<Self, &'static str>;
}

/// Return a real value: the real part of a complex value whose imaginary part is zero.
fn real(v: Wide) -> std::result::Result<Wide, &'static str> {
    match v {
        Wide::Complex(re, 0.0) => Ok(Wide::Float(re)),
        Wide::Complex(..) => Err("the imaginary part is not zero"),
        real => Ok(real),
    }
}

/// Return `x` truncated toward zero as an integer, if it is finite and within the range of `i128`.
#[allow(clippy::cast_possible_truncation)] // range checked first
fn trunc_int(x: f64) -> std::result::Result<i128, &'static str> {
    if x.is_nan() {
        return Err("NaN has no integer value");
    }
    if x.is_infinite() {
        return Err("an infinite value has no integer value");
    }
    let t = x.trunc();
    // 2^127, exactly representable.
    let bound = 170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64;
    if t >= bound || t < -bound {
        return Err("out of range");
    }
    Ok(t as i128)
}

macro_rules! cast_int {
    ($($t:ty),*) => {$(
        impl CastTo for $t {
            fn from_wide(v: Wide) -> std::result::Result<Self, &'static str> {
                let i = match real(v)? {
                    Wide::Int(i) => i,
                    Wide::Float(x) | Wide::Complex(x, _) => trunc_int(x)?,
                };
                <$t>::try_from(i).map_err(|_| "out of range")
            }
        }
    )*};
}
cast_int!(i8, i16, i32, i64, u8, u16, u32, u64);

impl CastTo for f64 {
    #[allow(clippy::cast_precision_loss)] // rounds to nearest, as numpy
    fn from_wide(v: Wide) -> std::result::Result<Self, &'static str> {
        Ok(match real(v)? {
            Wide::Int(i) => i as f64,
            Wide::Float(x) | Wide::Complex(x, _) => x,
        })
    }
}

impl CastTo for f32 {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // range checked
    fn from_wide(v: Wide) -> std::result::Result<Self, &'static str> {
        let x = match real(v)? {
            Wide::Int(i) => return Ok(i as f32),
            Wide::Float(x) | Wide::Complex(x, _) => x,
        };
        if x.is_finite() && x.abs() > f64::from(f32::MAX) {
            return Err("out of range");
        }
        Ok(x as f32)
    }
}

impl CastTo for bool {
    fn from_wide(v: Wide) -> std::result::Result<Self, &'static str> {
        Ok(match v {
            Wide::Int(i) => i != 0,
            Wide::Float(x) => x != 0.0,
            Wide::Complex(re, im) => re != 0.0 || im != 0.0,
        })
    }
}

/// Return the real and imaginary parts of a value.
#[allow(clippy::cast_precision_loss)] // rounds to nearest, as numpy
fn parts(v: Wide) -> (f64, f64) {
    match v {
        Wide::Int(i) => (i as f64, 0.0),
        Wide::Float(x) => (x, 0.0),
        Wide::Complex(re, im) => (re, im),
    }
}

impl CastTo for Complex<f64> {
    fn from_wide(v: Wide) -> std::result::Result<Self, &'static str> {
        let (re, im) = parts(v);
        Ok(Complex::new(re, im))
    }
}

impl CastTo for Complex<f32> {
    fn from_wide(v: Wide) -> std::result::Result<Self, &'static str> {
        let (re, im) = parts(v);
        Ok(Complex::new(
            f32::from_wide(Wide::Float(re))?,
            f32::from_wide(Wide::Float(im))?,
        ))
    }
}

/// Return the values of `t`, widened, in logical order, or `None` for strings and times.
fn widened<'a>(t: &'a TypedArray<View<'_>>) -> Option<Box<dyn Iterator<Item = Wide> + 'a>> {
    macro_rules! int {
        ($a:expr) => {
            Some(Box::new($a.iter().map(|x| Wide::Int(i128::from(*x)))))
        };
    }
    match t {
        TypedArray::F32(a) => Some(Box::new(a.iter().map(|x| Wide::Float(f64::from(*x))))),
        TypedArray::F64(a) => Some(Box::new(a.iter().map(|x| Wide::Float(*x)))),
        TypedArray::I8(a) => int!(a),
        TypedArray::I16(a) => int!(a),
        TypedArray::I32(a) => int!(a),
        TypedArray::I64(a) => int!(a),
        TypedArray::U8(a) => int!(a),
        TypedArray::U16(a) => int!(a),
        TypedArray::U32(a) => int!(a),
        TypedArray::U64(a) => int!(a),
        TypedArray::Bool(a) => int!(a),
        TypedArray::C64(a) => Some(Box::new(
            a.iter()
                .map(|z| Wide::Complex(f64::from(z.re), f64::from(z.im))),
        )),
        TypedArray::C128(a) => Some(Box::new(a.iter().map(|z| Wide::Complex(z.re, z.im)))),
        _ => None,
    }
}

fn cast_as<T: CastTo>(t: &TypedArray<View<'_>>) -> Result<TypedArray<Owned>> {
    let unsupported = || CoreError::UnsupportedDType {
        op: "astype",
        dtype: t.dtype(),
    };
    let values = widened(t).ok_or_else(unsupported)?;
    let mut out = Vec::with_capacity(t.len());
    for v in values {
        out.push(T::from_wide(v).map_err(|reason| CoreError::Cast {
            value: v.to_string(),
            dtype: T::DTYPE,
            reason,
        })?);
    }
    let a = ArrayD::from_shape_vec(ndarray::IxDyn(t.shape()), out)
        .map_err(|e| CoreError::InvalidReduction(format!("astype: {e}")))?;
    Ok(T::wrap(a))
}

/// Map `x` by `f` elementwise, in parallel for large arrays.
fn par_map<T: Copy + Send + Sync, U: Send>(
    x: &ndarray::ArrayViewD<'_, T>,
    f: impl Fn(T) -> U + Sync + Send,
) -> ArrayD<U> {
    let zip = ndarray::Zip::from(x);
    let g = |v: &T| f(*v);
    #[cfg(feature = "rayon")]
    if x.len() > 1 << 16 {
        return zip.par_map_collect(g);
    }
    zip.map_collect(g)
}

/// Perform the conversions that cannot fail, and `f64` to `f32` after a range check, in one pass.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // as the module notes
fn cast_fast(t: &TypedArray<View<'_>>, dtype: DType) -> Option<Result<TypedArray<Owned>>> {
    macro_rules! to {
        ($x:expr, $ty:ty, $var:ident) => {
            Some(Ok(TypedArray::$var(par_map($x, |v| v as $ty))))
        };
    }
    match (t, dtype) {
        (TypedArray::F32(x), DType::F64) => Some(Ok(TypedArray::F64(par_map(x, f64::from)))),
        (TypedArray::I8(x), DType::F64) => to!(x, f64, F64),
        (TypedArray::I16(x), DType::F64) => to!(x, f64, F64),
        (TypedArray::I32(x), DType::F64) => to!(x, f64, F64),
        (TypedArray::I64(x), DType::F64) => to!(x, f64, F64),
        (TypedArray::U8(x), DType::F64) => to!(x, f64, F64),
        (TypedArray::U16(x), DType::F64) => to!(x, f64, F64),
        (TypedArray::U32(x), DType::F64) => to!(x, f64, F64),
        (TypedArray::U64(x), DType::F64) => to!(x, f64, F64),
        (TypedArray::I8(x), DType::F32) => to!(x, f32, F32),
        (TypedArray::I16(x), DType::F32) => to!(x, f32, F32),
        (TypedArray::I32(x), DType::F32) => to!(x, f32, F32),
        (TypedArray::I64(x), DType::F32) => to!(x, f32, F32),
        (TypedArray::U8(x), DType::F32) => to!(x, f32, F32),
        (TypedArray::U16(x), DType::F32) => to!(x, f32, F32),
        (TypedArray::U32(x), DType::F32) => to!(x, f32, F32),
        (TypedArray::U64(x), DType::F32) => to!(x, f32, F32),
        (TypedArray::F64(x), DType::F32) => {
            let max = f64::from(f32::MAX);
            if let Some(bad) = x.iter().find(|v| v.is_finite() && v.abs() > max) {
                return Some(Err(CoreError::Cast {
                    value: bad.to_string(),
                    dtype,
                    reason: "out of range",
                }));
            }
            Some(Ok(TypedArray::F32(par_map(x, |v| v as f32))))
        }
        _ => None,
    }
}

/// Convert `t` to `dtype`, as the module documentation describes.
pub(crate) fn cast(t: &TypedArray<View<'_>>, dtype: DType) -> Result<TypedArray<Owned>> {
    if t.dtype() == dtype {
        return Ok(t.to_owned());
    }
    if let Some(r) = cast_fast(t, dtype) {
        return r;
    }
    match dtype {
        DType::F32 => cast_as::<f32>(t),
        DType::F64 => cast_as::<f64>(t),
        DType::I8 => cast_as::<i8>(t),
        DType::I16 => cast_as::<i16>(t),
        DType::I32 => cast_as::<i32>(t),
        DType::I64 => cast_as::<i64>(t),
        DType::U8 => cast_as::<u8>(t),
        DType::U16 => cast_as::<u16>(t),
        DType::U32 => cast_as::<u32>(t),
        DType::U64 => cast_as::<u64>(t),
        DType::Bool => cast_as::<bool>(t),
        DType::C64 => cast_as::<Complex<f32>>(t),
        DType::C128 => cast_as::<Complex<f64>>(t),
        other => Err(CoreError::UnsupportedDType {
            op: "astype (to this type)",
            dtype: other,
        }),
    }
}

/// Return whether `astype` can convert from `from` to `to`.
fn convertible(from: DType, to: DType) -> bool {
    let num = |d: DType| {
        !matches!(
            d,
            DType::Str | DType::DateTime | DType::CfDate | DType::TimeDelta
        )
    };
    from == to || (num(from) && num(to))
}

impl<S: Repr> VariableBase<S> {
    /// Return the values converted to `dtype`.
    /// The unit and the attributes are kept, except that a boolean result has no unit, and the
    /// encoding is dropped.
    /// Lazy data stays lazy, and is converted block by block when it is read.
    ///
    /// Numbers and booleans convert to one another.
    /// A value without a counterpart in `dtype` is an error, where the unchecked cast of NumPy
    /// gives an arbitrary result:
    ///
    /// - A float converted to an integer is truncated toward zero.
    ///   NaN, ±∞ and values outside the range of the target are errors, where NumPy gives
    ///   `INT_MIN`, saturates or wraps.
    /// - An integer converted to another integer type must fit, where NumPy wraps: 300 as `uint8`
    ///   is 44.
    /// - `f64` converted to `f32` is rounded, and a finite value beyond the range of `f32` is an
    ///   error.
    /// - An integer converted to a float is rounded to the nearest representable value.
    /// - A conversion to `bool` tests for a nonzero value, so NaN is true.
    ///   A `bool` converted to a number is 0 or 1.
    ///
    /// # Errors
    /// [`CoreError::UnsupportedDType`] for strings, dates and durations, unless `dtype` is the
    /// current type.
    /// [`CoreError::Cast`] for a value without a counterpart in `dtype`.
    pub fn astype(&self, dtype: DType) -> Result<Variable> {
        if !convertible(self.dtype(), dtype) {
            // Name the side that is not a number.
            let numeric_source = convertible(self.dtype(), DType::F64);
            return Err(CoreError::UnsupportedDType {
                op: "astype",
                dtype: if numeric_source { dtype } else { self.dtype() },
            });
        }
        if dtype == self.dtype() {
            // Nothing to convert: lazy data stays lazy, unread.
            let mut out = self.to_owned().with_encoding(crate::Encoding::default());
            if dtype == DType::Bool {
                out.set_unit(None);
            }
            return Ok(out);
        }
        let mut out = if self.is_lazy() {
            self.lazy_map("astype", move |t: TypedArray<Owned>| cast(&t.view(), dtype))?
        } else {
            let mut v =
                Variable::from_typed(self.dims().iter().cloned(), cast(&self.typed()?, dtype)?)?;
            v.set_unit(self.unit().cloned());
            v.take_zone_from(self);
            v.attrs_mut()
                .extend(self.attrs().iter().map(|(k, a)| (k.clone(), a.clone())));
            v
        };
        if dtype == DType::Bool {
            out.set_unit(None);
        }
        Ok(out)
    }
}

impl<S: Repr> DataArrayBase<S> {
    /// Return the values converted to `dtype`, with the coordinates, the name and the attributes
    /// kept; see [`VariableBase::astype`].
    ///
    /// # Errors
    /// The same errors as [`VariableBase::astype`].
    pub fn astype(&self, dtype: DType) -> Result<DataArray> {
        let coords = self
            .coords()
            .iter()
            .map(|(k, c)| (k.clone(), c.to_owned()))
            .collect();
        Ok(DataArrayBase::from_parts(
            self.name().cloned(),
            self.variable().astype(dtype)?,
            coords,
        ))
    }
}

impl<S: Repr> DatasetBase<S> {
    /// Convert every data variable to `dtype`, with the coordinates unchanged, as in xarray.
    ///
    /// # Errors
    /// The same errors as [`VariableBase::astype`], for any data variable.
    pub fn astype(&self, dtype: DType) -> Result<Dataset> {
        let mut out = Dataset::new();
        for (k, c) in self.coords() {
            out.add_coord(k.clone(), c.to_owned())?;
        }
        for (k, v) in self.data_vars() {
            out.add_var(k.clone(), v.astype(dtype)?)?;
        }
        *out.attrs_mut() = self.attrs().clone();
        Ok(out)
    }
}

/// Return an array of `shape` holding `value` as `dtype`.
/// Integer and boolean targets require the value to be exact: `0.5` is not an integer, and a
/// boolean is 0 or 1.
/// Float targets round the value.
fn filled(dtype: DType, shape: &[usize], value: f64) -> Result<TypedArray<Owned>> {
    let exact = !matches!(dtype, DType::F32 | DType::F64 | DType::C64 | DType::C128);
    let reject = |reason| CoreError::Cast {
        value: value.to_string(),
        dtype,
        reason,
    };
    if exact && value.is_finite() && value.fract() != 0.0 {
        return Err(reject("not a whole number"));
    }
    if dtype == DType::Bool && value != 0.0 && value != 1.0 {
        return Err(reject("a boolean fill is 0 or 1"));
    }
    let one = ndarray::arr0(value).into_dyn();
    let scalar = cast(&TypedArray::<Owned>::F64(one).view(), dtype)?;
    let sh = ndarray::IxDyn(shape);
    macro_rules! fill {
        ($($v:ident),*) => {
            match scalar {
                $(TypedArray::$v(a) => match a.first() {
                    Some(x) => TypedArray::$v(ArrayD::from_elem(sh, *x)),
                    None => return Err(reject("no value")),
                },)*
                other => {
                    return Err(CoreError::UnsupportedDType {
                        op: "full_like",
                        dtype: other.dtype(),
                    });
                }
            }
        };
    }
    Ok(fill!(
        F32, F64, I8, I16, I32, I64, U8, U16, U32, U64, Bool, C64, C128
    ))
}

impl<S: Repr> VariableBase<S> {
    /// Return a variable shaped like this one, with every element equal to `value` in the unit of
    /// this variable.
    /// The element type is `dtype`, or the type of this variable by default.
    /// Attributes are kept, and a boolean result has no unit.
    /// Lazy data is not read.
    ///
    /// # Errors
    /// [`CoreError::Cast`] if `value` has no exact counterpart in an integer or boolean `dtype`,
    /// where NumPy truncates.
    /// [`CoreError::UnsupportedDType`] for strings and times.
    pub fn full_like(&self, value: f64, dtype: Option<DType>) -> Result<Variable> {
        let dtype = dtype.unwrap_or_else(|| self.dtype());
        let mut v = Variable::from_typed(
            self.dims().iter().cloned(),
            filled(dtype, self.shape(), value)?,
        )?;
        if dtype != DType::Bool {
            v.set_unit(self.unit().cloned());
            v.take_zone_from(self);
        }
        v.attrs_mut()
            .extend(self.attrs().iter().map(|(k, a)| (k.clone(), a.clone())));
        Ok(v)
    }
}

impl<S: Repr> DataArrayBase<S> {
    /// Return a data array with the coordinates, the name and the attributes of this one, filled
    /// with `value`; see [`VariableBase::full_like`].
    ///
    /// # Errors
    /// The same errors as [`VariableBase::full_like`].
    pub fn full_like(&self, value: f64, dtype: Option<DType>) -> Result<DataArray> {
        let coords = self
            .coords()
            .iter()
            .map(|(k, c)| (k.clone(), c.to_owned()))
            .collect();
        Ok(DataArrayBase::from_parts(
            self.name().cloned(),
            self.variable().full_like(value, dtype)?,
            coords,
        ))
    }
}

impl<S: Repr> DatasetBase<S> {
    /// Fill every data variable with `value`, with the coordinates unchanged; see
    /// [`VariableBase::full_like`].
    ///
    /// # Errors
    /// The same errors as [`VariableBase::full_like`], for any data variable.
    pub fn full_like(&self, value: f64, dtype: Option<DType>) -> Result<Dataset> {
        let mut out = Dataset::new();
        for (k, c) in self.coords() {
            out.add_coord(k.clone(), c.to_owned())?;
        }
        for (k, v) in self.data_vars() {
            out.add_var(k.clone(), v.full_like(value, dtype)?)?;
        }
        *out.attrs_mut() = self.attrs().clone();
        Ok(out)
    }
}
