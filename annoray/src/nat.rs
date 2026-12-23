//! Missing times ("not a time", NaT), as in NumPy: a reserved value of each time type.
//!
//! [`Instant::NAT`] and [`Duration::NAT`] are `i64::MIN` nanoseconds, as in NumPy.
//! [`CfDate::NAT`] reserves its year, so that no real time is mistaken for a missing one.
//! Reductions skip NaT as they skip NaN, and arithmetic with NaT gives NaT.
//! Alignment fills missing labels with NaT, and the CF layer reads and writes NaT as xarray does.

use annoray_units::{CfDate, Duration, Instant};

/// The time types with a missing value.
pub trait NaT: Sized + Copy {
    /// The missing value.
    const NAT: Self;

    /// Whether this is the missing value.
    fn is_nat(&self) -> bool;
}

impl NaT for Instant {
    const NAT: Self = Self::NAT;

    fn is_nat(&self) -> bool {
        Self::is_nat(*self)
    }
}

impl NaT for Duration {
    const NAT: Self = Self::NAT;

    fn is_nat(&self) -> bool {
        Self::is_nat(*self)
    }
}

impl NaT for CfDate {
    const NAT: Self = Self::NAT;

    fn is_nat(&self) -> bool {
        Self::is_nat(self)
    }
}
