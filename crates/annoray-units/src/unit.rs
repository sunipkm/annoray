//! The type [`Unit`], a runtime unit with an exact scale, a kind (linear, affine, epoch,
//! logarithmic) and a label.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::time::{Calendar, EpochCodec, RefDate};
use crate::{BaseDim, Dimension, Rational, Scale, UnitError};

/// What kind of quantity a unit measures, beyond its dimension and scale.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnitKind {
    /// An ordinary ratio-scale unit: `value_SI = value · scale`.
    Linear,
    /// An interval scale with a zero offset, such as °C: `value_SI = (value + offset) · scale`.
    Affine {
        /// The offset in the scale of this unit, such as 273.15 for °C.
        offset: Rational,
    },
    /// The time since a reference date: `<scale> since <reference>`.
    /// Values are decoded with [`Unit::epoch_codec`].
    Epoch(RefDate),
    /// A logarithmic ratio to a reference, such as dB.
    /// The scale multiplies the logarithm, such as 0.1 for deci.
    Log(Box<LogRef>),
}

/// The base of a logarithmic unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum LogBase {
    Ten,
    Two,
    E,
}

/// The reference level of a logarithmic unit, such as `lg(re 1 mW)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LogRef {
    /// The base of the logarithm.
    pub base: LogBase,
    /// The dimension of the reference quantity.
    pub reference_dim: Dimension,
    /// The scale of the reference quantity.
    pub reference_scale: Scale,
}

/// The treatment of operands whose units have the same dimension but different scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnitPolicy {
    /// Rejects the operation, so that the caller must rescale explicitly (the whippyunits
    /// rule).
    #[default]
    Strict,
    /// Converts the other operand into the left-hand unit.
    AutoRescale,
}

/// A value conversion `y = x · factor + offset`.
///
/// A factor that is exactly `1/n` for an integer `n` (m → km, min → h) is applied as a
/// division by `n`, which rounds correctly.
/// With it, `700 m` becomes exactly `0.7 km` (the float `0.7`), where multiplying by the
/// inexact `0.001` gives `0.7000000000000001`.
/// Integer factors are already a single, correctly rounded multiplication.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Converter {
    factor: f64,
    offset: f64,
    exact: Option<Rational>,
    /// The integer `n` when the factor is exactly `1/n`, where `f64` holds `n` exactly.
    divisor: Option<f64>,
}

/// The bound up to which integers are exact in `f64`, 2^53.
const EXACT_INT: i128 = 1 << 53;

impl Converter {
    /// The identity conversion.
    pub const IDENTITY: Self = Self {
        factor: 1.0,
        offset: 0.0,
        exact: Some(Rational::ONE),
        divisor: None,
    };

    fn new(factor: f64, offset: f64, exact: Option<Rational>) -> Self {
        #[allow(clippy::cast_precision_loss)] // checked to be exact
        let divisor = exact
            .filter(|r| r.numer() == 1 && r.denom() > 1 && r.denom() <= EXACT_INT)
            .map(|r| r.denom() as f64);
        Self {
            factor,
            offset,
            exact,
            divisor,
        }
    }

    /// Return the multiplicative factor.
    #[must_use]
    pub const fn factor(&self) -> f64 {
        self.factor
    }

    /// Return the additive offset, which is non-zero only for affine conversions.
    #[must_use]
    pub const fn offset(&self) -> f64 {
        self.offset
    }

    /// Return the factor as an exact rational number, when there is no offset and no factor
    /// of π.
    /// Integer data can be rescaled exactly with it.
    #[must_use]
    pub const fn exact_factor(&self) -> Option<Rational> {
        self.exact
    }

    /// Return whether this conversion changes nothing.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.exact == Some(Rational::ONE) && self.offset == 0.0
    }

    /// Convert one value.
    #[must_use]
    pub fn apply(&self, x: f64) -> f64 {
        // Not `mul_add`: without FMA hardware enabled at compile time it is a slow library
        // call, and numpy (hence xarray) rounds after each operation.
        match self.divisor {
            Some(n) => x / n + self.offset,
            None => x * self.factor + self.offset,
        }
    }
}

/// The units of an addition, subtraction or comparison, and the conversion of each operand
/// that precedes it.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryPlan {
    /// The unit of the result.
    pub result: Unit,
    /// The conversion to apply to the left operand, if any.
    pub lhs: Option<Converter>,
    /// The conversion to apply to the right operand, if any.
    pub rhs: Option<Converter>,
}

/// A unit of measurement, checked at run time.
///
/// Equality and hashing ignore the [label](Unit::label), so `m/s` equals `m s-1`.
#[derive(Debug, Clone)]
pub struct Unit {
    dim: Dimension,
    scale: Scale,
    kind: UnitKind,
    label: Option<Arc<str>>,
}

impl PartialEq for Unit {
    fn eq(&self, other: &Self) -> bool {
        self.dim == other.dim && self.scale == other.scale && self.kind == other.kind
    }
}

impl Eq for Unit {}

impl Hash for Unit {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.dim.hash(state);
        self.scale.hash(state);
        self.kind.hash(state);
    }
}

impl Unit {
    /// Return the dimensionless unit `1`.
    #[must_use]
    pub const fn one() -> Self {
        Self {
            dim: Dimension::NONE,
            scale: Scale::ONE,
            kind: UnitKind::Linear,
            label: None,
        }
    }

    /// Return the coherent SI unit of a base quantity (`kg`, `m`, `s`, …, `rad`).
    #[must_use]
    pub fn base(b: BaseDim) -> Self {
        Self::linear(Dimension::of(b), Scale::ONE)
    }

    /// Return a linear unit with the given dimension and scale.
    #[must_use]
    pub const fn linear(dim: Dimension, scale: Scale) -> Self {
        Self {
            dim,
            scale,
            kind: UnitKind::Linear,
            label: None,
        }
    }

    /// Return an affine unit: `value_SI = (value + offset) · scale`.
    #[must_use]
    pub const fn affine(dim: Dimension, scale: Scale, offset: Rational) -> Self {
        Self {
            dim,
            scale,
            kind: UnitKind::Affine { offset },
            label: None,
        }
    }

    /// Return the unit `<step> since <reference>`.
    ///
    /// # Errors
    /// Returns [`UnitError::Incompatible`] if `step` is not a linear unit of time.
    pub fn epoch(step: &Self, reference: RefDate) -> Result<Self, UnitError> {
        if step.kind != UnitKind::Linear || step.dim != Dimension::of(BaseDim::Time) {
            return Err(UnitError::Incompatible {
                lhs: step.to_string(),
                rhs: "s".to_owned(),
            });
        }
        Ok(Self {
            dim: step.dim,
            scale: step.scale,
            kind: UnitKind::Epoch(reference),
            label: None,
        })
    }

    /// Return a logarithmic unit relative to `reference`.
    ///
    /// # Errors
    /// Returns [`UnitError::UnsupportedOp`] if `reference` is not linear.
    pub fn log(base: LogBase, reference: &Self) -> Result<Self, UnitError> {
        if reference.kind != UnitKind::Linear {
            return Err(reference.unsupported("a logarithmic reference"));
        }
        let r = LogRef {
            base,
            reference_dim: reference.dim,
            reference_scale: reference.scale,
        };
        Ok(Self {
            dim: Dimension::NONE,
            scale: Scale::ONE,
            kind: UnitKind::Log(Box::new(r)),
            label: None,
        })
    }

    /// Return the dimension.
    #[must_use]
    pub const fn dim(&self) -> Dimension {
        self.dim
    }

    /// Return the scale relative to the coherent SI unit of the same dimension.
    #[must_use]
    pub const fn scale(&self) -> Scale {
        self.scale
    }

    /// Return the kind.
    #[must_use]
    pub const fn kind(&self) -> &UnitKind {
        &self.kind
    }

    /// Return the original spelling, if this unit was parsed or labelled.
    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Return the same unit with a label, which `Display` uses and files are written with.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<Arc<str>>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Return the same unit without a label.
    #[must_use]
    pub fn without_label(mut self) -> Self {
        self.label = None;
        self
    }

    /// Return whether this is a linear unit without dimension (`1`, `%`, `1e-3`, …).
    #[must_use]
    pub fn is_dimensionless(&self) -> bool {
        self.kind == UnitKind::Linear && self.dim.is_none()
    }

    fn unsupported(&self, op: &'static str) -> UnitError {
        UnitError::UnsupportedOp {
            op,
            unit: self.to_string(),
        }
    }

    fn incompatible(&self, other: &Self) -> UnitError {
        UnitError::Incompatible {
            lhs: self.to_string(),
            rhs: other.to_string(),
        }
    }

    /// Return the corresponding difference unit of an affine or epoch unit.
    /// For example, °C gives a kelvin-sized step, and `days since 2000-01-01` gives `d`.
    /// Other units are returned unchanged.
    #[must_use]
    pub fn delta(&self) -> Self {
        match self.kind {
            UnitKind::Affine { .. } | UnitKind::Epoch(_) => Self::linear(self.dim, self.scale),
            _ => self.clone(),
        }
    }

    /// Multiply by a pure scale factor, such as an SI prefix.
    /// It is defined for linear and logarithmic units.
    pub(crate) fn scaled(&self, s: Scale) -> Result<Self, UnitError> {
        match self.kind {
            UnitKind::Linear | UnitKind::Log(_) => Ok(Self {
                scale: self.scale.checked_mul(s)?,
                label: None,
                ..self.clone()
            }),
            _ => Err(self.unsupported("scaling")),
        }
    }

    /// Return `self · rhs`.
    /// It is defined for linear units, and for a logarithmic unit times a pure number.
    ///
    /// # Errors
    /// Returns [`UnitError::UnsupportedOp`] for affine and epoch units, which require
    /// [`delta`](Self::delta) first.
    /// Returns [`UnitError::Overflow`] on overflow.
    pub fn mul(&self, rhs: &Self) -> Result<Self, UnitError> {
        match (&self.kind, &rhs.kind) {
            (UnitKind::Linear, UnitKind::Linear) => Ok(labelled(
                Self::linear(
                    self.dim.checked_mul(rhs.dim)?,
                    self.scale.checked_mul(rhs.scale)?,
                ),
                combine(self.factors(), rhs.factors(), 1),
            )),
            (UnitKind::Log(_), UnitKind::Linear) if rhs.dim.is_none() => self.scaled(rhs.scale),
            (UnitKind::Linear, UnitKind::Log(_)) if self.dim.is_none() => rhs.scaled(self.scale),
            (UnitKind::Linear, _) => Err(rhs.unsupported("multiplication")),
            _ => Err(self.unsupported("multiplication")),
        }
    }

    /// Return `1 / self`.
    ///
    /// # Errors
    /// Returns the errors of [`mul`](Self::mul).
    pub fn recip(&self) -> Result<Self, UnitError> {
        self.powi(-1)
    }

    /// Return `self / rhs`.
    ///
    /// # Errors
    /// Returns the errors of [`mul`](Self::mul).
    pub fn div(&self, rhs: &Self) -> Result<Self, UnitError> {
        if let (UnitKind::Log(_), UnitKind::Linear) = (&self.kind, &rhs.kind)
            && rhs.dim.is_none()
        {
            return self.scaled(rhs.scale.recip()?);
        }
        self.mul(&rhs.recip()?)
    }

    /// Return `self ^ n`.
    /// It is defined for linear units, and for any unit when `n == 1`.
    ///
    /// # Errors
    /// Returns [`UnitError::UnsupportedOp`] for non-linear units, and [`UnitError::Overflow`]
    /// on overflow.
    pub fn powi(&self, n: i32) -> Result<Self, UnitError> {
        match self.kind {
            _ if n == 1 => Ok(self.clone()),
            UnitKind::Linear => Ok(labelled(
                Self::linear(self.dim.powi(n)?, self.scale.powi(n)?),
                self.factors()
                    .and_then(|f| scaled_exps(f, |e| e.checked_mul(n))),
            )),
            _ => Err(self.unsupported("exponentiation")),
        }
    }

    /// Return the `n`-th root, such as `m s-1` for the square root of `m2 s-2`.
    ///
    /// # Errors
    /// Returns [`UnitError::InexactRoot`] if an exponent is not divisible by `n` or the scale has
    /// no exact root.
    /// Returns [`UnitError::UnsupportedOp`] for non-linear units.
    pub fn root(&self, n: i32) -> Result<Self, UnitError> {
        if self.kind != UnitKind::Linear {
            return Err(self.unsupported("a root"));
        }
        let inexact = || UnitError::InexactRoot {
            n,
            unit: self.to_string(),
        };
        Ok(labelled(
            Self::linear(
                self.dim.root(n).ok_or_else(inexact)?,
                self.scale.root(n).ok_or_else(inexact)?,
            ),
            self.factors().and_then(|f| {
                scaled_exps(f, |e| {
                    (e.checked_rem(n) == Some(0))
                        .then(|| e.checked_div(n))
                        .flatten()
                })
            }),
        ))
    }

    /// Return the label as factors with exponents, when it is a plain product (`km`, `m s-1`,
    /// `km/min`, `kg m2 s-2`).
    fn factors(&self) -> Option<Factors> {
        factors(self.label.as_deref()?)
    }

    /// Fold angle into the dimensionless dimension (the erasure of whippyunits).
    /// The unit `degree` becomes the pure number π/180, so converting to `1` yields radians.
    #[must_use]
    pub fn erase_angle(&self) -> Self {
        Self {
            dim: self.dim.without_angle(),
            label: None,
            ..self.clone()
        }
    }

    /// Multiply leniently, as the parser of unit strings does.
    /// Affine factors lose their offset, as in UDUNITS, so `kg degree_C m-2` measures
    /// temperature differences.
    pub(crate) fn mul_lenient(&self, rhs: &Self) -> Result<Self, UnitError> {
        self.delta().mul(&rhs.delta())
    }

    pub(crate) fn div_lenient(&self, rhs: &Self) -> Result<Self, UnitError> {
        self.delta().div(&rhs.delta())
    }

    pub(crate) fn powi_lenient(&self, n: i32) -> Result<Self, UnitError> {
        if n == 1 {
            Ok(self.clone())
        } else {
            self.delta().powi(n)
        }
    }

    /// Return whether values in `self` can be converted to `other`.
    #[must_use]
    pub fn is_convertible(&self, other: &Self) -> bool {
        self.converter_to(other).is_ok()
    }

    /// Return the conversion of values from `self` into `to`.
    ///
    /// Linear and affine units of the same dimension convert into each other (K ↔ °C ↔ °F).
    /// Logarithmic units convert only between units of the same reference (B ↔ dB).
    /// Epoch units are decoded with [`epoch_codec`](Self::epoch_codec) instead.
    ///
    /// # Errors
    /// Returns [`UnitError::Incompatible`] if the units measure different quantities.
    pub fn converter_to(&self, to: &Self) -> Result<Converter, UnitError> {
        let offset = |k: &UnitKind| match k {
            UnitKind::Linear => Some(Rational::ZERO),
            UnitKind::Affine { offset } => Some(*offset),
            _ => None,
        };
        if self.dim != to.dim {
            return Err(self.incompatible(to));
        }
        let ratio = self.scale.checked_div(to.scale)?;
        match (offset(&self.kind), offset(&to.kind)) {
            (Some(o1), Some(o2)) => {
                // y = (x + o1)·s1/s2 − o2 = x·r + (o1·r − o2)
                let exact_r = ratio.to_rational();
                let off = match exact_r {
                    Some(r) => o1.checked_mul(r)?.checked_sub(o2)?.to_f64(),
                    None => o1.to_f64().mul_add(ratio.to_f64(), -o2.to_f64()),
                };
                let exact = if o1.is_zero() && o2.is_zero() {
                    exact_r
                } else {
                    None
                };
                Ok(Converter::new(ratio.to_f64(), off, exact))
            }
            _ => match (&self.kind, &to.kind) {
                (UnitKind::Log(a), UnitKind::Log(b)) if a == b => {
                    Ok(Converter::new(ratio.to_f64(), 0.0, ratio.to_rational()))
                }
                _ => Err(self.incompatible(to)),
            },
        }
    }

    /// Plan `self + rhs` under `policy`.
    ///
    /// A temperature difference may be added to an absolute temperature (°C).
    /// Two absolute temperatures may not be added.
    ///
    /// # Errors
    /// Returns [`UnitError::Incompatible`], [`UnitError::ScaleMismatch`] (strict policy) or
    /// [`UnitError::UnsupportedOp`].
    pub fn plan_add(&self, rhs: &Self, policy: UnitPolicy) -> Result<BinaryPlan, UnitError> {
        use UnitKind::{Affine, Linear};
        match (&self.kind, &rhs.kind) {
            (Linear, Linear) | (Affine { .. }, Linear) => {
                self.plan_rhs_into(&self.delta(), rhs, self.clone(), policy)
            }
            (Linear, Affine { .. }) => rhs
                .plan_rhs_into(&rhs.delta(), self, rhs.clone(), policy)
                .map(|p| BinaryPlan {
                    result: p.result,
                    lhs: p.rhs,
                    rhs: None,
                }),
            (Affine { .. }, Affine { .. }) => {
                Err(self.unsupported("adding two absolute temperatures"))
            }
            _ => Err(self.unsupported("addition")),
        }
    }

    /// Plan `self - rhs` under `policy`.
    /// The difference of two absolute temperatures is a temperature difference.
    ///
    /// # Errors
    /// Returns the errors of [`plan_add`](Self::plan_add).
    pub fn plan_sub(&self, rhs: &Self, policy: UnitPolicy) -> Result<BinaryPlan, UnitError> {
        use UnitKind::{Affine, Linear};
        match (&self.kind, &rhs.kind) {
            (Linear, Linear) | (Affine { .. }, Linear) => {
                self.plan_rhs_into(&self.delta(), rhs, self.clone(), policy)
            }
            (Affine { .. }, Affine { .. }) => self.plan_rhs_into(self, rhs, self.delta(), policy),
            (Linear, Affine { .. }) => {
                Err(rhs.unsupported("subtracting an absolute temperature from a difference"))
            }
            _ => Err(self.unsupported("subtraction")),
        }
    }

    /// Plan a comparison of `self` with `rhs` under `policy`.
    /// The unit of the result is `self`.
    ///
    /// # Errors
    /// Returns [`UnitError::Incompatible`] or [`UnitError::ScaleMismatch`] (strict policy).
    pub fn plan_cmp(&self, rhs: &Self, policy: UnitPolicy) -> Result<BinaryPlan, UnitError> {
        match (&self.kind, &rhs.kind) {
            (UnitKind::Epoch(_), _) | (_, UnitKind::Epoch(_)) => {
                Err(self.unsupported("comparison of encoded times"))
            }
            _ => self.plan_rhs_into(self, rhs, self.clone(), policy),
        }
    }

    /// Plan the conversion of `rhs` into `target`, which requires `rhs` to be convertible.
    /// Under the strict policy, `rhs` must already equal `target`.
    fn plan_rhs_into(
        &self,
        target: &Self,
        rhs: &Self,
        result: Self,
        policy: UnitPolicy,
    ) -> Result<BinaryPlan, UnitError> {
        if rhs == target {
            return Ok(BinaryPlan {
                result,
                lhs: None,
                rhs: None,
            });
        }
        // Errors name the operands in their order (the conversion goes right to left).
        let conv = rhs.converter_to(target).map_err(|e| match e {
            UnitError::Incompatible { .. } => self.incompatible(rhs),
            other => other,
        })?;
        match policy {
            UnitPolicy::Strict => Err(UnitError::ScaleMismatch {
                lhs: target.to_string(),
                rhs: rhs.to_string(),
            }),
            UnitPolicy::AutoRescale => Ok(BinaryPlan {
                result,
                lhs: None,
                rhs: Some(conv),
            }),
        }
    }

    /// Return a codec between numbers and dates in `calendar` for a `<step> since <date>`
    /// unit.
    ///
    /// # Errors
    /// Returns [`UnitError::NotAnEpoch`] for other units.
    /// Returns [`UnitError::UnsupportedTimeStep`] if the step is not a whole number of
    /// nanoseconds, as for `months since`.
    /// Returns [`UnitError::InvalidDate`] if the reference date does not exist in `calendar`.
    pub fn epoch_codec(&self, calendar: Calendar) -> Result<EpochCodec, UnitError> {
        let UnitKind::Epoch(reference) = &self.kind else {
            return Err(UnitError::NotAnEpoch(self.to_string()));
        };
        // Steps must be whole seconds (s … weeks) or divide a second (ms, µs, ns). UDUNITS'
        // `month` and `year` are fractional-second astronomical lengths; cftime rejects them too.
        const NS_PER_SEC: i128 = 1_000_000_000;
        let ns = self
            .scale
            .checked_mul(Scale::from_decimal(1, 9)?)?
            .to_rational();
        let step_ns = match ns {
            Some(r)
                if r.denom() == 1
                    && r.numer() > 0
                    && (r.numer().checked_rem(NS_PER_SEC) == Some(0)
                        || NS_PER_SEC.checked_rem(r.numer()) == Some(0)) =>
            {
                r.numer()
            }
            _ => return Err(UnitError::UnsupportedTimeStep(self.to_string())),
        };
        EpochCodec::new(step_ns, reference, calendar)
    }

    /// Return a canonical spelling that ignores the label, such as `1e-3 kg m-2`,
    /// `K @ 273.15` or `s since …`.
    #[must_use]
    pub fn canonical(&self) -> String {
        let body = match (self.scale.is_one(), self.dim.is_none()) {
            (true, _) => self.dim.to_string(),
            (false, true) => self.scale.to_string(),
            (false, false) => format!("{} {}", self.scale, self.dim),
        };
        match &self.kind {
            UnitKind::Linear => body,
            UnitKind::Affine { offset } => format!("{body} @ {}", offset.to_f64()),
            UnitKind::Epoch(r) => format!("{body} since {r}"),
            UnitKind::Log(r) => {
                let f = match r.base {
                    LogBase::Ten => "lg",
                    LogBase::Two => "lb",
                    LogBase::E => "ln",
                };
                let reference = Self::linear(r.reference_dim, r.reference_scale).canonical();
                if self.scale.is_one() {
                    format!("{f}(re {reference})")
                } else {
                    format!("{} {f}(re {reference})", self.scale)
                }
            }
        }
    }
}

/// A label as named factors with integer exponents, in order of appearance.
type Factors = Vec<(String, i32)>;

/// Return the factors of `label`, for labels written as a plain product with at most one `/`
/// (`km`, `m s-1`, `km/min`, `kg m2 s-2`).
/// Returns `None` for anything else (numbers, brackets, powers with `^`, offsets), which keeps
/// derived units on their canonical spelling.
fn factors(label: &str) -> Option<Factors> {
    let (num, den) = match label.split_once('/') {
        Some((a, b)) => (a, b),
        None => (label, ""),
    };
    if den.contains('/') {
        return None;
    }
    let mut out: Factors = Vec::new();
    for (part, sign) in [(num, 1), (den, -1)] {
        for tok in part.split_whitespace() {
            let (sym, exp) = split_power(tok)?;
            add_factor(&mut out, sym, exp.checked_mul(sign)?)?;
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Split a token into its name and power: `km` gives (`km`, 1), `s-1` gives (`s`, -1), and
/// `m2` gives (`m`, 2).
fn split_power(tok: &str) -> Option<(&str, i32)> {
    if tok.contains(['(', ')', '*', '^', '.', '·', '@']) {
        return None;
    }
    let split = tok.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    let (mut sym, mut exp) = (tok, 1i32);
    if split < tok.len() {
        let head = tok.get(..split)?;
        let start = if head.ends_with(['-', '+']) {
            split.checked_sub(1)?
        } else {
            split
        };
        exp = tok.get(start..)?.parse().ok()?;
        sym = tok.get(..start)?;
    }
    let first = sym.chars().next()?;
    (!first.is_ascii_digit() && !sym.ends_with(['-', '+'])).then_some((sym, exp))
}

fn add_factor(out: &mut Factors, sym: &str, exp: i32) -> Option<()> {
    match out.iter_mut().find(|(s, _)| s == sym) {
        Some((_, e)) => *e = e.checked_add(exp)?,
        None => out.push((sym.to_owned(), exp)),
    }
    Some(())
}

/// Return the factors of a product (`sign` 1) or a quotient (`sign` -1) of two labels.
fn combine(a: Option<Factors>, b: Option<Factors>, sign: i32) -> Option<Factors> {
    let mut out = a?;
    for (sym, exp) in b? {
        add_factor(&mut out, &sym, exp.checked_mul(sign)?)?;
    }
    Some(out)
}

fn scaled_exps(f: Factors, g: impl Fn(i32) -> Option<i32>) -> Option<Factors> {
    f.into_iter().map(|(s, e)| Some((s, g(e)?))).collect()
}

/// Return `u` labelled with `factors` written in UDUNITS style (`km min-1`, `km2`), if that
/// spelling parses back to exactly `u`.
/// Otherwise, it returns `u` as it is, shown in canonical form.
fn labelled(u: Unit, factors: Option<Factors>) -> Unit {
    let Some(f) = factors else { return u };
    let terms: Vec<String> = f
        .iter()
        .filter(|(_, e)| *e != 0)
        .map(|(s, e)| {
            if *e == 1 {
                s.clone()
            } else {
                format!("{s}{e}")
            }
        })
        .collect();
    if terms.is_empty() {
        return u;
    }
    let label = terms.join(" ");
    match label.parse::<Unit>() {
        Ok(p) if p == u => u.with_label(label),
        _ => u,
    }
}

impl fmt::Display for Unit {
    /// Format the label if there is one, and otherwise the [`canonical`](Unit::canonical)
    /// spelling.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.label {
            Some(l) => f.write_str(l),
            None => f.write_str(&self.canonical()),
        }
    }
}
