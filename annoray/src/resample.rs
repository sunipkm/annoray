//! Resampling a time dimension into regular bins (`resample` of xarray), with the frequency strings
//! of pandas.
//!
//! - **Fixed steps**: `ns`, `us`, `ms`, `s`, `min`, `h` and `D` (with the aliases `N`, `U`, `L`,
//!   `S`, `T` and `H`), with a multiple such as `"6h"`.
//!   Bins are closed on the left and labelled with their start, counted from midnight of the first
//!   day (`origin = "start_day"` of pandas).
//! - **Calendar periods starting** a month, quarter or year: `MS`, `QS[-MON]` and `YS[-MON]`
//!   (alias `AS`).
//!   Bins are closed on the left and labelled with their start.
//!   Quarters start in January, April, July and October unless anchored (`QS-FEB`).
//! - **Calendar periods ending** a week, month, quarter or year: `W[-DAY]` (weeks ending on Sunday
//!   by default), `ME` (alias `M`), `QE[-MON]` (alias `Q`) and `YE[-MON]` (aliases `Y` and `A`).
//!   Bins are labelled with their last day.
//!   Every time on that day belongs to the bin, as pandas does for periods of a day or longer.
//!
//! Multiples of calendar periods count from the first period with data.
//! Bins span from the first to the last time, empty bins included.
//! NaT belongs to no bin.
//! Dates in CF calendars (`CfDate`) are resampled in their own calendar, and weeks require a
//! real-world calendar.
//!
//! The result is a [`DataArrayGroupBy`] (or a [`DatasetGroupBy`]) whose group dimension is the
//! resampled dimension itself, so `da.resample("time", "MS")?.mean()?` has a monthly `time`.

use std::str::FromStr;

use annoray_units::{Calendar, CfDate, Disambiguation, Duration, Instant, RefDate, TimeZone};
use ndarray::{ArrayD, IxDyn};

use crate::dataarray::DataArrayBase;
use crate::groupby::{DataArrayGroupBy, DatasetGroupBy, Grouper};
use crate::{CoreError, DatasetBase, NaT, Name, Repr, Result, TypedArray, Variable, VariableBase};

const NS_PER_DAY: i128 = 86_400_000_000_000;

/// Return `periods` regular dates from `start` (`date_range` of xarray with `periods`), at a
/// pandas frequency.
/// Fixed steps (`"D"`, `"6h"`, `"15min"` and others) count from `start`.
/// Period starts (`"MS"`, `"QS[-MON]"`, `"YS[-MON]"`) begin at the first period start at or after
/// `start`.
/// `start` is an ISO 8601 date, or date and time (`"2000-01-01"`, `"2000-01-01T06:00"`).
///
/// # Errors
/// [`CoreError::InvalidLabel`] for a `start` that does not parse;
/// [`CoreError::InvalidReduction`] for an unknown frequency, or for period ends and weeks, which
/// are not supported; and [`CoreError::ArithmeticOverflow`] past the representable dates.
pub fn date_range(start: &str, periods: usize, freq: &str) -> Result<ndarray::Array1<Instant>> {
    date_range_zoned(start, periods, freq, None)
}

/// Run [`date_range`] on the wall clocks of the time zone `tz` (`date_range` of pandas with `tz`).
/// `start` is a wall-clock time in `tz` unless it carries a UTC offset.
/// Steps of whole days and period starts fall on wall-clock times (local midnight, so a day across
/// a
/// daylight saving change lasts 23 or 25 hours), and shorter steps are exact durations.
/// A wall-clock time that the zone skips or repeats is resolved as
/// [`Disambiguation::Compatible`] resolves it.
///
/// # Errors
/// As for [`date_range`].
pub fn date_range_tz(
    start: &str,
    periods: usize,
    freq: &str,
    tz: &TimeZone,
) -> Result<ndarray::Array1<Instant>> {
    date_range_zoned(start, periods, freq, Some(tz))
}

fn date_range_zoned(
    start: &str,
    periods: usize,
    freq: &str,
    tz: Option<&TimeZone>,
) -> Result<ndarray::Array1<Instant>> {
    let parsed = parse_start(start)?;
    let utc_of = |wall: &CfDate| -> Result<Instant> {
        Ok(match tz {
            Some(z) => z.instant_of(wall, Disambiguation::Compatible)?,
            None => Instant::try_from(*wall)?,
        })
    };
    // The start as a wall-clock time in the zone: an offset makes it an instant (in UTC
    // without a zone), and a start without one is already a wall-clock time.
    let given = parsed.in_calendar(Calendar::ProlepticGregorian)?;
    let first = match tz {
        Some(z) if parsed.utc_offset_minutes != 0 => z.to_local(Instant::try_from(given)?)?,
        _ => given,
    };
    let f: Freq = freq.parse()?;
    let overflow = || CoreError::ArithmeticOverflow("date_range");
    let mut out = Vec::with_capacity(periods);
    match f.unit {
        Unit::Tick(ns) => {
            let step = ns.checked_mul(i128::from(f.n)).ok_or_else(overflow)?;
            if tz.is_some() && step.rem_euclid(NS_PER_DAY) == 0 {
                // Whole days: the same wall-clock time each day.
                let mut wall = first;
                for _ in 0..periods {
                    out.push(utc_of(&wall)?);
                    wall = wall.checked_add_nanos(step)?;
                }
            } else {
                let mut t = utc_of(&first)?;
                let d = Duration::from_nanos(i64::try_from(step).map_err(|_| overflow())?);
                for _ in 0..periods {
                    out.push(t);
                    t = t.checked_add(d).ok_or_else(overflow)?;
                }
            }
        }
        Unit::Start { step, anchor } => {
            let months = step.checked_mul(f.n).ok_or_else(overflow)?;
            let mut m = first
                .year()
                .checked_mul(12)
                .and_then(|y| y.checked_add(i64::from(first.month()).saturating_sub(1)))
                .ok_or_else(overflow)?;
            // The first period start at or after `start`.
            let on_start = first.day() == 1
                && (
                    first.hour(),
                    first.minute(),
                    first.second(),
                    first.nanosecond(),
                ) == (0, 0, 0, 0);
            if !on_start {
                m = m.checked_add(1).ok_or_else(overflow)?;
            }
            let off = m.checked_sub(anchor).ok_or_else(overflow)?.rem_euclid(step);
            if off != 0 {
                m = m
                    .checked_add(step.checked_sub(off).ok_or_else(overflow)?)
                    .ok_or_else(overflow)?;
            }
            for _ in 0..periods {
                let mo =
                    u8::try_from(m.rem_euclid(12).saturating_add(1)).map_err(|_| overflow())?;
                let wall = CfDate::from_ymd(Calendar::ProlepticGregorian, m.div_euclid(12), mo, 1)?;
                out.push(utc_of(&wall)?);
                m = m.checked_add(months).ok_or_else(overflow)?;
            }
        }
        Unit::Week(_) | Unit::End { .. } => {
            return Err(invalid(format!(
                "date_range supports fixed steps and period starts (MS, QS, YS), not {freq:?}"
            )));
        }
    }
    Ok(ndarray::Array1::from(out))
}

/// Return regular dates in a CF `calendar` (`date_range` of xarray with `calendar`).
/// The dates are `periods` in number, or every date up to `end` (inclusive), from `start` at a
/// pandas frequency, as for [`date_range`] (fixed steps, or the period starts `MS`, `QS` and `YS`).
/// Steps count in the days of the calendar itself, so a `360_day` year has 360 daily steps.
///
/// # Errors
/// As for [`date_range`]; [`CoreError::InvalidReduction`] without `periods` or `end`, or for a
/// `start` that does not exist in `calendar`.
pub fn date_range_in(
    start: &str,
    end: Option<&str>,
    periods: Option<usize>,
    freq: &str,
    calendar: annoray_units::Calendar,
) -> Result<ndarray::Array1<annoray_units::CfDate>> {
    let in_cal = |t: RefDate| -> Result<CfDate> { Ok(t.in_calendar(calendar)?) };
    let first = in_cal(parse_start(start)?)?;
    let last = end.map(|e| parse_start(e).and_then(in_cal)).transpose()?;
    if periods.is_none() && last.is_none() {
        return Err(invalid("date_range needs periods or end"));
    }
    let f: Freq = freq.parse()?;
    let overflow = || CoreError::ArithmeticOverflow("date_range");
    let done = |n: usize, t: &CfDate| -> Result<bool> {
        if periods.is_some_and(|p| n >= p) {
            return Ok(true);
        }
        Ok(match &last {
            Some(l) => t.nanos_since(l)? > 0,
            None => false,
        })
    };
    let mut out = Vec::new();
    match f.unit {
        Unit::Tick(ns) => {
            let step = ns.checked_mul(i128::from(f.n)).ok_or_else(overflow)?;
            if step <= 0 {
                return Err(invalid("date_range needs a positive step"));
            }
            let mut t = first;
            while !done(out.len(), &t)? {
                out.push(t);
                t = t.checked_add_nanos(step)?;
            }
        }
        Unit::Start { step, anchor } => {
            let months = step.checked_mul(f.n).ok_or_else(overflow)?;
            let mut m = first
                .year()
                .checked_mul(12)
                .and_then(|y| y.checked_add(i64::from(first.month()).saturating_sub(1)))
                .ok_or_else(overflow)?;
            let on_start = first.day() == 1
                && (
                    first.hour(),
                    first.minute(),
                    first.second(),
                    first.nanosecond(),
                ) == (0, 0, 0, 0);
            if !on_start {
                m = m.checked_add(1).ok_or_else(overflow)?;
            }
            let off = m.checked_sub(anchor).ok_or_else(overflow)?.rem_euclid(step);
            if off != 0 {
                m = m
                    .checked_add(step.checked_sub(off).ok_or_else(overflow)?)
                    .ok_or_else(overflow)?;
            }
            loop {
                let mo =
                    u8::try_from(m.rem_euclid(12).saturating_add(1)).map_err(|_| overflow())?;
                let t = CfDate::from_ymd(calendar, m.div_euclid(12), mo, 1)?;
                if done(out.len(), &t)? {
                    break;
                }
                out.push(t);
                m = m.checked_add(months).ok_or_else(overflow)?;
            }
        }
        Unit::Week(_) | Unit::End { .. } => {
            return Err(invalid(format!(
                "date_range supports fixed steps and period starts (MS, QS, YS), not {freq:?}"
            )));
        }
    }
    Ok(ndarray::Array1::from(out))
}

/// Parse a date, or a date and time of day, with an optional UTC offset.
fn parse_start(s: &str) -> Result<RefDate> {
    // A year ("2000") or a month ("2000-03") means its first day, as in pandas.
    let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
    let full = match s.split('-').collect::<Vec<_>>().as_slice() {
        [y] if y.len() == 4 && digits(y) => format!("{y}-01-01"),
        [y, m] if y.len() == 4 && digits(y) && m.len() == 2 && digits(m) => format!("{y}-{m}-01"),
        _ => s.to_owned(),
    };
    full.parse::<RefDate>()
        .map_err(|_| CoreError::InvalidLabel {
            dim: Name::from("time"),
            reason: format!("start {s:?} is not an ISO 8601 date"),
        })
}

fn invalid(reason: impl Into<String>) -> CoreError {
    CoreError::InvalidReduction(reason.into())
}

/// The quantity that a frequency counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unit {
    /// A fixed number of nanoseconds.
    Tick(i128),
    /// Weeks ending on a weekday (0 = Monday).
    Week(u8),
    /// Periods of `step` months, the first starting in month `anchor` (0 = January).
    Start { step: i64, anchor: i64 },
    /// Periods of `step` months, the first ending in month `anchor` (0 = January).
    End { step: i64, anchor: i64 },
}

/// A resampling frequency: a multiple of a unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Freq {
    n: i64,
    unit: Unit,
}

const MONTHS: [&str; 12] = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
];
const DAYS: [&str; 7] = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"];

impl FromStr for Freq {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        let bad = || invalid(format!("unknown frequency {s:?}"));
        let digits = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
        let (num, rest) = s.split_at(digits);
        let n: i64 = if num.is_empty() {
            1
        } else {
            num.parse().map_err(|_| bad())?
        };
        if n <= 0 {
            return Err(bad());
        }
        let (base, anchor) = match rest.split_once('-') {
            Some((b, a)) => (b, Some(a)),
            None => (rest, None),
        };
        let month = |default: i64| -> Result<i64> {
            match anchor {
                None => Ok(default),
                Some(a) => MONTHS
                    .iter()
                    .position(|m| *m == a)
                    .and_then(|p| i64::try_from(p).ok())
                    .ok_or_else(bad),
            }
        };
        let tick = |ns: i128| -> Result<Unit> {
            if anchor.is_some() {
                return Err(bad());
            }
            Ok(Unit::Tick(ns))
        };
        let unit = match base {
            "ns" | "N" => tick(1)?,
            "us" | "U" => tick(1_000)?,
            "ms" | "L" => tick(1_000_000)?,
            "s" | "S" => tick(1_000_000_000)?,
            "min" | "T" => tick(60_000_000_000)?,
            "h" | "H" => tick(3_600_000_000_000)?,
            "D" => tick(NS_PER_DAY)?,
            "W" => {
                let day = match anchor {
                    None => 6,
                    Some(a) => DAYS.iter().position(|d| *d == a).ok_or_else(bad)?,
                };
                Unit::Week(u8::try_from(day).map_err(|_| bad())?)
            }
            "MS" if anchor.is_none() => Unit::Start { step: 1, anchor: 0 },
            "ME" | "M" if anchor.is_none() => Unit::End { step: 1, anchor: 0 },
            "QS" => Unit::Start {
                step: 3,
                anchor: month(0)?,
            },
            "QE" | "Q" => Unit::End {
                step: 3,
                anchor: month(11)?,
            },
            "YS" | "AS" => Unit::Start {
                step: 12,
                anchor: month(0)?,
            },
            "YE" | "Y" | "A" => Unit::End {
                step: 12,
                anchor: month(11)?,
            },
            _ => return Err(bad()),
        };
        Ok(Self { n, unit })
    }
}

fn overflow() -> CoreError {
    CoreError::ArithmeticOverflow("resample")
}

/// Return the number of months since year 0 (0 is January of year 0).
fn month_index(d: &CfDate) -> Result<i64> {
    d.year()
        .checked_mul(12)
        .and_then(|y| y.checked_add(i64::from(d.month())))
        .and_then(|m| m.checked_sub(1))
        .ok_or_else(overflow)
}

/// Return the month (1 to 12) of a month index.
fn month_of(m: i64) -> Result<u8> {
    u8::try_from(m.rem_euclid(12))
        .ok()
        .and_then(|x| x.checked_add(1))
        .ok_or_else(overflow)
}

fn month_start(cal: Calendar, m: i64) -> Result<CfDate> {
    let month = month_of(m)?;
    Ok(CfDate::from_ymd(cal, m.div_euclid(12), month, 1)?)
}

fn month_end(cal: Calendar, m: i64) -> Result<CfDate> {
    let year = m.div_euclid(12);
    let month = month_of(m)?;
    let last = cal.days_in_month(year, month).ok_or_else(overflow)?;
    Ok(CfDate::from_ymd(cal, year, month, last)?)
}

fn midnight(d: &CfDate) -> Result<CfDate> {
    Ok(CfDate::from_ymd(
        d.calendar(),
        d.year(),
        d.month(),
        d.day(),
    )?)
}

/// Return the period number of `d` for a calendar unit.
fn period(unit: Unit, d: &CfDate, week_ref: Option<&CfDate>) -> Result<i64> {
    match unit {
        Unit::Start { step, anchor } => Ok(month_index(d)?
            .checked_sub(anchor)
            .ok_or_else(overflow)?
            .div_euclid(step)),
        Unit::End { step, anchor } => {
            // The period whose last month is the first such month at or after `d`'s.
            let m = month_index(d)?.checked_sub(anchor).ok_or_else(overflow)?;
            Ok(step
                .checked_sub(1)
                .and_then(|s| m.checked_add(s))
                .ok_or_else(overflow)?
                .div_euclid(step))
        }
        Unit::Week(_) => {
            let r = week_ref.ok_or_else(overflow)?;
            let days = midnight(d)?.nanos_since(r)?.div_euclid(NS_PER_DAY);
            // Weeks end on the reference weekday: day 0 ends week 0, days 1..=7 end week 1.
            i64::try_from(days.checked_add(6).ok_or_else(overflow)?.div_euclid(7))
                .map_err(|_| overflow())
        }
        Unit::Tick(_) => Err(overflow()),
    }
}

fn period_label(unit: Unit, cal: Calendar, p: i64, week_ref: Option<&CfDate>) -> Result<CfDate> {
    match unit {
        Unit::Start { step, anchor } => month_start(cal, affine(p, step, anchor)?),
        Unit::End { step, anchor } => month_end(cal, affine(p, step, anchor)?),
        Unit::Week(_) => {
            let r = week_ref.ok_or_else(overflow)?;
            let ns = i128::from(p)
                .checked_mul(7 * NS_PER_DAY)
                .ok_or_else(overflow)?;
            Ok(r.checked_add_nanos(ns)?)
        }
        Unit::Tick(_) => Err(overflow()),
    }
}

/// Return a day with the given weekday (0 is Monday) in 1970, the reference for weeks.
fn week_reference(cal: Calendar, weekday: u8) -> Result<CfDate> {
    if !cal.is_real_world() {
        return Err(invalid("weekly resampling needs a real-world calendar"));
    }
    // 1970-01-05 was a Monday.
    let day = weekday.checked_add(5).ok_or_else(overflow)?;
    Ok(CfDate::from_ymd(cal, 1970, 1, day)?)
}

/// Return the bin labels, and the bin of each time (`None` for NaT).
fn bins(dates: &[Option<CfDate>], freq: Freq) -> Result<(Vec<CfDate>, Vec<Option<usize>>)> {
    let Some(first) = dates.iter().flatten().next().copied() else {
        return Ok((Vec::new(), vec![None; dates.len()]));
    };
    let cal = first.calendar();
    let n = freq.n;
    let mut ks: Vec<Option<i64>> = Vec::with_capacity(dates.len());
    let label: Box<dyn Fn(i64) -> Result<CfDate>> = match freq.unit {
        Unit::Tick(ns) => {
            let origin = midnight(
                dates
                    .iter()
                    .flatten()
                    .min_by(|a, b| order(a, b))
                    .unwrap_or(&first),
            )?;
            let step = ns.checked_mul(i128::from(n)).ok_or_else(overflow)?;
            for d in dates {
                ks.push(match d {
                    Some(d) => Some(
                        i64::try_from(d.nanos_since(&origin)?.div_euclid(step))
                            .map_err(|_| overflow())?,
                    ),
                    None => None,
                });
            }
            Box::new(move |k| {
                Ok(origin
                    .checked_add_nanos(i128::from(k).checked_mul(step).ok_or_else(overflow)?)?)
            })
        }
        unit => {
            let week_ref = match unit {
                Unit::Week(day) => Some(week_reference(cal, day)?),
                _ => None,
            };
            let periods = dates
                .iter()
                .map(|d| {
                    d.as_ref()
                        .map(|d| period(unit, d, week_ref.as_ref()))
                        .transpose()
                })
                .collect::<Result<Vec<Option<i64>>>>()?;
            let p0 = periods.iter().flatten().min().copied().unwrap_or(0);
            let end = matches!(unit, Unit::End { .. } | Unit::Week(_));
            for p in &periods {
                ks.push(
                    p.map(|p| -> Result<i64> {
                        let off = p.checked_sub(p0).ok_or_else(overflow)?;
                        // Start periods group forward from the first; end periods group
                        // backward from each bin's last period.
                        Ok(if end {
                            n.checked_sub(1)
                                .and_then(|x| off.checked_add(x))
                                .ok_or_else(overflow)?
                                .div_euclid(n)
                        } else {
                            off.div_euclid(n)
                        })
                    })
                    .transpose()?,
                );
            }
            Box::new(move |k| period_label(unit, cal, affine(k, n, p0)?, week_ref.as_ref()))
        }
    };
    let kmax = ks.iter().flatten().max().copied().unwrap_or(0);
    let kmin = ks.iter().flatten().min().copied().unwrap_or(0);
    let labels = (kmin..=kmax).map(&label).collect::<Result<Vec<_>>>()?;
    let bin = ks
        .into_iter()
        .map(|k| k.and_then(|k| usize::try_from(k.checked_sub(kmin)?).ok()))
        .collect();
    Ok((labels, bin))
}

/// Compute `x * a + b` with checks.
fn affine(x: i64, a: i64, b: i64) -> Result<i64> {
    x.checked_mul(a)
        .and_then(|v| v.checked_add(b))
        .ok_or_else(overflow)
}

fn order(a: &CfDate, b: &CfDate) -> std::cmp::Ordering {
    a.nanos_since(b)
        .map_or(std::cmp::Ordering::Equal, |d| d.cmp(&0))
}

/// Build the grouper that resamples `coord` (dimension `dim`) at `freq`.
fn grouper<S: Repr>(coord: &VariableBase<S>, dim: &Name, freq: &str) -> Result<Grouper> {
    if coord.dims() != [dim.clone()] {
        return Err(invalid(format!("{dim:?} has no 1-D time coordinate")));
    }
    let freq: Freq = freq.parse()?;
    let typed = coord.typed()?;
    let zone = coord.time_zone();
    let (dates, instants): (Vec<Option<CfDate>>, bool) = match &typed {
        // Bins fall on wall-clock times in the coordinate's zone (local midnight for days).
        TypedArray::DateTime(a) => (
            a.iter()
                .map(|d| {
                    if d.is_nat() {
                        Ok(None)
                    } else {
                        d.to_local(zone.map_or(0, |z| z.offset_at(*d))).map(Some)
                    }
                })
                .collect::<std::result::Result<_, _>>()?,
            true,
        ),
        TypedArray::CfDate(a) => (
            a.iter().map(|d| (!d.is_nat()).then_some(*d)).collect(),
            false,
        ),
        other => {
            return Err(CoreError::UnsupportedDType {
                op: "resample",
                dtype: other.dtype(),
            });
        }
    };
    let (labels, bin) = bins(&dates, freq)?;
    let mut groups = vec![Vec::new(); labels.len()];
    for (i, b) in bin.iter().enumerate() {
        if let Some(g) = b.and_then(|b| groups.get_mut(b)) {
            g.push(i);
        }
    }
    let shape = IxDyn(&[labels.len()]);
    let data = if instants {
        // Each bin starts at the first instant its wall-clock start occurs.
        let c = labels
            .iter()
            .map(|d| match zone {
                Some(z) => z.instant_of(d, Disambiguation::Compatible),
                None => Instant::try_from(*d),
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        TypedArray::DateTime(ArrayD::from_shape_vec(shape, c).map_err(|_| overflow())?)
    } else {
        TypedArray::CfDate(ArrayD::from_shape_vec(shape, labels).map_err(|_| overflow())?)
    };
    let mut labels = Variable::from_typed([dim.clone()], data)?;
    labels.take_zone_from(coord);
    Ok(Grouper::new(
        dim.clone(),
        dim.clone(),
        labels,
        groups,
        coord.to_owned(),
    ))
}

impl<S: Repr> DataArrayBase<S> {
    /// Resample the time dimension `dim` at `freq` (`"1D"`, `"6h"`, `"MS"`, `"QE-NOV"` and others;
    /// see
    /// the [module documentation](crate::resample)).
    /// Reduce the result (`mean`, `sum` and others) to obtain one value per bin.
    ///
    /// # Errors
    /// [`CoreError::InvalidReduction`] for an unknown frequency or a dimension without a 1-D time
    /// coordinate, and [`CoreError::UnsupportedDType`] for coordinates that are not dates.
    pub fn resample(&self, dim: &str, freq: &str) -> Result<DataArrayGroupBy<'_, S>> {
        let dim = Name::from(dim);
        let g = grouper(self.coord(&dim)?, &dim, freq)?;
        Ok(DataArrayGroupBy::from_grouper(self, g))
    }
}

impl<S: Repr> DatasetBase<S> {
    /// Resample the time dimension `dim` at `freq`.
    ///
    /// # Errors
    /// As for [`DataArrayBase::resample`].
    pub fn resample(&self, dim: &str, freq: &str) -> Result<DatasetGroupBy<'_, S>> {
        let dim = Name::from(dim);
        let coord = self
            .coords()
            .get(&dim)
            .ok_or_else(|| CoreError::NoIndex(dim.clone()))?;
        let g = grouper(coord, &dim, freq)?;
        Ok(DatasetGroupBy::from_grouper(self, g))
    }
}
