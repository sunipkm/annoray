//! Exact scale factors of the form `2^p2 · 3^p3 · 5^p5 · π^pπ · residual`.
//!
//! Following whippyunits, scales are kept prime-factorised, so that SI prefixes, minutes,
//! hours, days and degrees are exact.
//! Equal scales are equal values (`==`, `Hash`), without tolerance.

use std::fmt;

use crate::UnitError;
use crate::ck::Ck;

/// An exact signed rational number in lowest terms with a positive denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rational {
    num: i128,
    den: i128,
}

/// Return `num / den` correctly rounded to `f64` (ties to even), for `den > 0`.
///
/// Dividing the two integers as floats rounds each of them first when it exceeds 2^53, so the
/// quotient can be off by an ulp or more.
/// Instead, long division gives the first 54 significant bits of the quotient exactly (53 for
/// the significand and a rounding bit), and the remainder states whether anything lies beyond
/// them.
fn ratio_to_f64(num: i128, den: i128) -> f64 {
    let (n, d) = (num.unsigned_abs(), den.unsigned_abs());
    if d == 0 {
        return f64::NAN;
    }
    if n == 0 {
        return 0.0;
    }
    // Align the operands so that b <= a < 2b, with n/d = (a/b) · 2^e. Each shift moves the
    // smaller operand up to the other's bit length, so nothing overflows 128 bits.
    let (ln, ld) = (n.ilog2(), d.ilog2());
    let (mut a, b, mut e) = if ln >= ld {
        let shift = ln.wrapping_sub(ld);
        (n, d.wrapping_shl(shift), i64::from(shift))
    } else {
        let shift = ld.wrapping_sub(ln);
        (
            n.wrapping_shl(shift),
            d,
            0i64.wrapping_sub(i64::from(shift)),
        )
    };
    if a < b {
        // a < b <= 2^127, so doubling a cannot overflow.
        a = a.wrapping_shl(1);
        e = e.wrapping_sub(1);
    }
    // 54 quotient bits; a stays below 2b, so a < 2^128 throughout.
    let mut q: u64 = 0;
    for _ in 0..54 {
        q = q.wrapping_shl(1);
        if a >= b {
            a = a.wrapping_sub(b);
            q |= 1;
        }
        a = a.wrapping_shl(1);
    }
    let round = q & 1 == 1;
    let sticky = a != 0;
    let mut significand = q.wrapping_shr(1);
    if round && (sticky || significand & 1 == 1) {
        significand = significand.wrapping_add(1);
        if significand == 1u64.wrapping_shl(53) {
            significand = significand.wrapping_shr(1);
            e = e.wrapping_add(1);
        }
    }
    // The significand has at most 53 bits, so it converts exactly.
    #[allow(clippy::cast_precision_loss)]
    let value = ldexp(significand as f64, e.wrapping_sub(52));
    if num < 0 { -value } else { value }
}

/// Return `x · 2^k`, which is exact while the result is a normal number, because only the
/// exponent changes.
fn ldexp(mut x: f64, k: i64) -> f64 {
    let mut k = k;
    // 2^±1000 are themselves normal, so each step is exact.
    while k != 0 {
        let step = k.clamp(-1000, 1000);
        #[allow(clippy::cast_possible_truncation)] // |step| <= 1000
        let step32 = step as i32;
        x *= 2f64.powi(step32);
        k = k.wrapping_sub(step);
        if x == 0.0 || x.is_infinite() {
            break;
        }
    }
    x
}

fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        let r = a.checked_rem(b).unwrap_or(0);
        a = b;
        b = r;
    }
    i128::try_from(a).unwrap_or(1)
}

impl Rational {
    /// The rational number zero.
    pub const ZERO: Self = Self { num: 0, den: 1 };
    /// The rational number one.
    pub const ONE: Self = Self { num: 1, den: 1 };

    /// Return `num / den`, reduced.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] if `den` is zero or the normalisation overflows.
    pub fn new(num: i128, den: i128) -> Result<Self, UnitError> {
        if den == 0 {
            return Err(UnitError::Overflow);
        }
        let g = gcd(num, den);
        let (mut num, mut den) = ((Ck::new(num) / g).get()?, (Ck::new(den) / g).get()?);
        if den < 0 {
            num = (-Ck::new(num)).get()?;
            den = (-Ck::new(den)).get()?;
        }
        Ok(Self { num, den })
    }

    /// Return an integer as a rational number.
    #[must_use]
    pub const fn from_int(n: i128) -> Self {
        Self { num: n, den: 1 }
    }

    /// Return the numerator.
    #[must_use]
    pub const fn numer(&self) -> i128 {
        self.num
    }

    /// Return the denominator, which is always positive.
    #[must_use]
    pub const fn denom(&self) -> i128 {
        self.den
    }

    /// Return whether this number is zero.
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.num == 0
    }

    /// Return the nearest `f64`, correctly rounded with ties to even, however large the
    /// numerator and the denominator are.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        ratio_to_f64(self.num, self.den)
    }

    /// Return `mantissa · 10^exp10`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] if the result does not fit.
    pub fn from_decimal(mantissa: i128, exp10: i32) -> Result<Self, UnitError> {
        let p = Ck::new(10)
            .0
            .and_then(|t| t.checked_pow(exp10.unsigned_abs()));
        let p = Ck(p).get()?;
        if exp10 >= 0 {
            Self::new((Ck::new(mantissa) * p).get()?, 1)
        } else {
            Self::new(mantissa, p)
        }
    }

    /// Return `self + rhs`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] on overflow.
    pub fn checked_add(self, rhs: Self) -> Result<Self, UnitError> {
        let g = gcd(self.den, rhs.den);
        let l = (Ck::new(self.den) / g).get()?;
        let r = (Ck::new(rhs.den) / g).get()?;
        let num = Ck::new(self.num) * r + Ck::new(rhs.num) * l;
        Self::new(num.get()?, (Ck::new(self.den) * r).get()?)
    }

    /// Return `self - rhs`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] on overflow.
    pub fn checked_sub(self, rhs: Self) -> Result<Self, UnitError> {
        self.checked_add(Self {
            num: (-Ck::new(rhs.num)).get()?,
            den: rhs.den,
        })
    }

    /// Return `self * rhs`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] on overflow.
    pub fn checked_mul(self, rhs: Self) -> Result<Self, UnitError> {
        // Cross-reduce first to keep intermediates small.
        let g1 = gcd(self.num, rhs.den);
        let g2 = gcd(rhs.num, self.den);
        let num = (Ck::new(self.num) / g1) * (Ck::new(rhs.num) / g2);
        let den = (Ck::new(self.den) / g2) * (Ck::new(rhs.den) / g1);
        Self::new(num.get()?, den.get()?)
    }

    /// Return `1 / self`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] if `self` is zero.
    pub fn recip(self) -> Result<Self, UnitError> {
        Self::new(self.den, self.num)
    }

    /// Return `self ^ n` for any integer `n`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] on overflow, and for zero to a negative power.
    pub fn powi(self, n: i32) -> Result<Self, UnitError> {
        let e = n.unsigned_abs();
        let num = Ck(self.num.checked_pow(e)).get()?;
        let den = Ck(self.den.checked_pow(e)).get()?;
        if n >= 0 {
            Self::new(num, den)
        } else {
            Self::new(den, num)
        }
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

/// A non-zero scale factor `2^p2 · 3^p3 · 5^p5 · π^pπ · residual`, with the residual coprime
/// to 30.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Scale {
    p2: i16,
    p3: i16,
    p5: i16,
    ppi: i16,
    residual: Rational,
}

/// Remove all factors of `p` from `n > 0`, and returns the reduced value and the count.
fn strip(mut n: i128, p: i128) -> Result<(i128, i16), UnitError> {
    let mut count: i16 = 0;
    while n != 0 && n.checked_rem(p) == Some(0) {
        n = (Ck::new(n) / p).get()?;
        count = count.checked_add(1).ok_or(UnitError::Overflow)?;
    }
    Ok((n, count))
}

fn add16(a: i16, b: i16) -> Result<i16, UnitError> {
    a.checked_add(b).ok_or(UnitError::Overflow)
}

fn mul16(a: i16, n: i32) -> Result<i16, UnitError> {
    (Ck::new(a) * n).to()
}

fn pow10_f64(k: i32) -> f64 {
    // Parsing gives the correctly rounded value, unlike repeated multiplication.
    format!("1e{k}").parse().unwrap_or(f64::NAN)
}

/// Return the exact integer `n`-th root of `v >= 0`, if there is one.
fn int_root(v: i128, n: u32) -> Option<i128> {
    if v < 2 || n == 1 {
        return Some(v);
    }
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let guess = (v as f64).powf(1.0 / f64::from(n)).round() as i128;
    [guess.checked_sub(1)?, guess, guess.checked_add(1)?]
        .into_iter()
        .find(|c| *c >= 0 && c.checked_pow(n) == Some(v))
}

impl Scale {
    /// The scale `1`.
    pub const ONE: Self = Self {
        p2: 0,
        p3: 0,
        p5: 0,
        ppi: 0,
        residual: Rational::ONE,
    };

    /// Return the scale `2^p2 · 3^p3 · 5^p5 · π^ppi`.
    #[must_use]
    pub const fn from_exponents(p2: i16, p3: i16, p5: i16, ppi: i16) -> Self {
        Self {
            p2,
            p3,
            p5,
            ppi,
            residual: Rational::ONE,
        }
    }

    /// Return the scale `π`.
    #[must_use]
    pub const fn pi() -> Self {
        Self {
            p2: 0,
            p3: 0,
            p5: 0,
            ppi: 1,
            residual: Rational::ONE,
        }
    }

    /// Return a scale from a non-zero rational number.
    /// Negative scales exist in UDUNITS (`degree_west = -1 degree_east`), and the sign is kept
    /// in the residual.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] if `r == 0`.
    pub fn from_rational(r: Rational) -> Result<Self, UnitError> {
        if r.num == 0 {
            return Err(UnitError::Overflow);
        }
        let (n, n2) = strip(r.num, 2)?;
        let (n, n3) = strip(n, 3)?;
        let (n, n5) = strip(n, 5)?;
        let (d, d2) = strip(r.den, 2)?;
        let (d, d3) = strip(d, 3)?;
        let (d, d5) = strip(d, 5)?;
        Ok(Self {
            p2: (Ck::new(n2) - d2).to()?,
            p3: (Ck::new(n3) - d3).to()?,
            p5: (Ck::new(n5) - d5).to()?,
            ppi: 0,
            residual: Rational::new(n, d)?,
        })
    }

    /// Return `mantissa · 10^exp10`, with `mantissa != 0`.
    /// The result is exact for any exponent in the range of `i16`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] if `mantissa == 0` or the exponent is out of range.
    pub fn from_decimal(mantissa: i128, exp10: i32) -> Result<Self, UnitError> {
        let base = Self::from_rational(Rational::from_int(mantissa))?;
        let e = i16::try_from(exp10).map_err(|_| UnitError::Overflow)?;
        Ok(Self {
            p2: add16(base.p2, e)?,
            p5: add16(base.p5, e)?,
            ..base
        })
    }

    /// Return whether this scale is exactly one.
    #[must_use]
    pub fn is_one(&self) -> bool {
        *self == Self::ONE
    }

    /// Return the exponents of 2, 3, 5 and π.
    #[must_use]
    pub const fn exponents(&self) -> (i16, i16, i16, i16) {
        (self.p2, self.p3, self.p5, self.ppi)
    }

    /// Return the part not made of 2, 3, 5 or π, such as 127 for the inch (127/50) after
    /// factoring.
    #[must_use]
    pub const fn residual(&self) -> Rational {
        self.residual
    }

    /// Return `self · rhs`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] on overflow.
    pub fn checked_mul(self, rhs: Self) -> Result<Self, UnitError> {
        Ok(Self {
            p2: add16(self.p2, rhs.p2)?,
            p3: add16(self.p3, rhs.p3)?,
            p5: add16(self.p5, rhs.p5)?,
            ppi: add16(self.ppi, rhs.ppi)?,
            residual: self.residual.checked_mul(rhs.residual)?,
        })
    }

    /// Return `1 / self`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] on overflow.
    pub fn recip(self) -> Result<Self, UnitError> {
        self.powi(-1)
    }

    /// Return `self / rhs`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] on overflow.
    pub fn checked_div(self, rhs: Self) -> Result<Self, UnitError> {
        self.checked_mul(rhs.recip()?)
    }

    /// Return `self ^ n`.
    ///
    /// # Errors
    /// Returns [`UnitError::Overflow`] on overflow.
    pub fn powi(self, n: i32) -> Result<Self, UnitError> {
        Ok(Self {
            p2: mul16(self.p2, n)?,
            p3: mul16(self.p3, n)?,
            p5: mul16(self.p5, n)?,
            ppi: mul16(self.ppi, n)?,
            residual: self.residual.powi(n)?,
        })
    }

    /// Return the exact `n`-th root, if every exponent is divisible by `n` and the residual is
    /// a perfect power.
    /// The degree `n` must be positive.
    #[must_use]
    pub fn root(self, n: i32) -> Option<Self> {
        let div = |p: i16| -> Option<i16> {
            let n16 = i16::try_from(n).ok()?;
            if n16 <= 0 || p.checked_rem(n16)? != 0 {
                None
            } else {
                p.checked_div(n16)
            }
        };
        let un = n.unsigned_abs();
        if self.residual.num < 0 {
            return None;
        }
        Some(Self {
            p2: div(self.p2)?,
            p3: div(self.p3)?,
            p5: div(self.p5)?,
            ppi: div(self.ppi)?,
            residual: Rational::new(
                int_root(self.residual.num, un)?,
                int_root(self.residual.den, un)?,
            )
            .ok()?,
        })
    }

    /// Return the value as an exact rational number, unless it involves π or overflows `i128`.
    #[must_use]
    pub fn to_rational(&self) -> Option<Rational> {
        if self.ppi != 0 {
            return None;
        }
        let pow = |b: i128, e: i16| Rational::from_int(b).powi(i32::from(e)).ok();
        pow(2, self.p2)?
            .checked_mul(pow(3, self.p3)?)
            .ok()?
            .checked_mul(pow(5, self.p5)?)
            .ok()?
            .checked_mul(self.residual)
            .ok()
    }

    /// Return the nearest `f64`, correctly rounded with ties to even, unless the scale involves
    /// π, which adds the rounding of `π^n` and one multiplication.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        // The odd part (3s, 5s and the residual) is an exact rational rounded once; the
        // powers of two then only change the exponent.
        let pow = |b: i128, e: i16| Rational::from_int(b).powi(i32::from(e)).ok();
        let odd = pow(3, self.p3)
            .zip(pow(5, self.p5))
            .and_then(|(t, f)| t.checked_mul(f).ok())
            .and_then(|t| t.checked_mul(self.residual).ok());
        let rational = match odd {
            Some(r) => ldexp(r.to_f64(), i64::from(self.p2)),
            None => self.product_of_rounded_factors(),
        };
        if self.ppi == 0 {
            rational
        } else {
            rational * std::f64::consts::PI.powi(i32::from(self.ppi))
        }
    }

    /// Return the scale without π as a product of separately rounded factors.
    /// This is the fallback for exponents of 3 or 5 too large for an exact `i128` rational.
    fn product_of_rounded_factors(self) -> f64 {
        // Pair 2s with 5s into a power of ten, which parses exactly-rounded.
        let m = i32::from(self.p2.unsigned_abs().min(self.p5.unsigned_abs()));
        let k = match (self.p2.signum(), self.p5.signum()) {
            (1, 1) => m,
            (-1, -1) => 0i32.saturating_sub(m),
            _ => 0,
        };
        let rest2 = i32::from(self.p2).saturating_sub(k);
        let rest5 = i32::from(self.p5).saturating_sub(k);
        pow10_f64(k)
            * 2f64.powi(rest2)
            * 5f64.powi(rest5)
            * 3f64.powi(i32::from(self.p3))
            * self.residual.to_f64()
    }
}

impl fmt::Display for Scale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.to_rational() {
            Some(r) if r.den == 1 => write!(f, "{}", r.num),
            _ => write!(f, "{}", self.to_f64()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_scales_are_exact() {
        let milli = Scale::from_decimal(1, -3).unwrap();
        let kilo = Scale::from_decimal(1, 3).unwrap();
        assert!(milli.checked_mul(kilo).unwrap().is_one());
        // 3600 s = 2^4 3^2 5^2
        let hour = Scale::from_rational(Rational::from_int(3600)).unwrap();
        assert_eq!(hour.exponents(), (4, 2, 2, 0));
        assert_eq!(hour.residual(), Rational::ONE);
        // inch = 0.0254 m = 254e-4 = 127 · 2 · 10^-4
        let inch = Scale::from_decimal(254, -4).unwrap();
        assert_eq!(inch.residual(), Rational::from_int(127));
        assert_eq!(inch.to_rational(), Some(Rational::new(127, 5000).unwrap()));
        assert_eq!(inch.to_f64(), 0.0254);
        assert_eq!(Scale::from_decimal(1, -3).unwrap().to_f64(), 0.001);
        assert_eq!(Scale::from_decimal(1, 24).unwrap().to_f64(), 1e24);
        // mil = 0.001 inch; the yard and the mile also have the inch's residual 127.
        assert_eq!(Scale::from_decimal(254, -7).unwrap().to_f64(), 2.54e-5);
        assert_eq!(Scale::from_decimal(9144, -4).unwrap().to_f64(), 0.9144);
        assert_eq!(
            Scale::from_decimal(1_609_344, -3).unwrap().to_f64(),
            1609.344
        );
    }

    #[test]
    fn rationals_round_correctly() {
        // Both operands below 2^53: IEEE division is itself correctly rounded.
        for (n, d) in [
            (1, 3),
            (2, 3),
            (127, 5000),
            (-7, 10),
            (1, 7),
            (22, 7),
            (5463, 20),
        ] {
            assert_eq!(
                Rational::new(n, d).unwrap().to_f64(),
                n as f64 / d as f64,
                "{n}/{d}"
            );
        }
        // Operands beyond 2^53, against Rust's correctly rounded decimal parser: with a
        // denominator of 5^k the quotient n·2^k / 10^k is a terminating decimal.
        let five20 = 5i128.pow(20);
        for n in [
            (1i128 << 100) + 1,
            (1i128 << 90) - 3,
            123_456_789_012_345_678_901_234_567,
        ] {
            let decimal = format!("{}e-20", n * (1i128 << 20));
            assert_eq!(
                Rational::new(n, five20).unwrap().to_f64(),
                decimal.parse::<f64>().unwrap(),
                "{n}/5^20"
            );
        }
        // A tie at the 54th bit goes to even: (2^53 + 1) / 1 rounds down to 2^53,
        // (2^53 + 3) / 1 up to 2^53 + 4.
        assert_eq!(
            Rational::from_int((1 << 53) + 1).to_f64(),
            9_007_199_254_740_992.0
        );
        assert_eq!(
            Rational::from_int((1 << 53) + 3).to_f64(),
            9_007_199_254_740_996.0
        );
        assert_eq!(Rational::ZERO.to_f64(), 0.0);
    }

    #[test]
    fn roots_and_powers() {
        let km = Scale::from_decimal(1, 3).unwrap();
        let km2 = km.powi(2).unwrap();
        assert_eq!(km2.root(2), Some(km));
        assert_eq!(km.root(2), None);
        let nine = Scale::from_rational(Rational::new(49, 9).unwrap()).unwrap();
        assert_eq!(
            nine.root(2).unwrap().to_rational(),
            Some(Rational::new(7, 3).unwrap())
        );
        assert!(Scale::pi().to_rational().is_none());
        assert!(Scale::from_rational(Rational::ZERO).is_err());
    }

    #[test]
    fn rational_ops() {
        let a = Rational::new(27315, 100).unwrap();
        assert_eq!(a, Rational::new(5463, 20).unwrap());
        assert_eq!(a.checked_sub(a).unwrap(), Rational::ZERO);
        assert_eq!(Rational::new(1, -2).unwrap(), Rational::new(-1, 2).unwrap());
        assert!(Rational::new(1, 0).is_err());
        assert!(
            Rational::from_int(i128::MAX)
                .checked_add(Rational::ONE)
                .is_err()
        );
        assert_eq!(
            Rational::from_decimal(1234, -2).unwrap(),
            Rational::new(617, 50).unwrap()
        );
    }
}
