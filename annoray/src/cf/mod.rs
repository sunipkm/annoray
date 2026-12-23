//! The CF conventions for annoray, following the behaviour of xarray's `decode_cf` and `encode_cf`.
//!
//! Decoding converts raw netCDF data into a [`Dataset`](crate::Dataset), and encoding converts it
//! back.
//!
//! | On disk                       | In memory           | Encoding keeps                |
//! | ----------------------------- | ------------------- | ----------------------------- |
//! | `NC_CHAR` arrays              | Strings             | The string-length dimension   |
//! | `_Unsigned = "true"` integers | Unsigned integers   | `unsigned`                    |
//! | `dtype = "bool"` integers     | `bool`              | —                             |
//! | `_FillValue`, `missing_value` | Floats with NaN     | The fill values, on-disk type |
//! | `scale_factor`, `add_offset`  | Unpacked floats     | The factors, packed type      |
//! | `units = "<u> since <date>"`  | Dates in `calendar` | The units and the calendar    |
//! | Other `units`                 | A [`Unit`]          | The original spelling         |
//! | `coordinates` attributes      | Coordinates         | —                             |
//! | Dimension variables           | Coordinates         | —                             |
//!
//! [`Unit`]: annoray_units::Unit
//!
//! Encoding reverses all of these conversions, and adapts the types to the target format.
//! When a variable has no encoding, it chooses the defaults of xarray: dates as integers in the
//! coarsest exact unit, `_FillValue = NaN` for floats, and `string{N}` character dimensions in
//! classic files.

mod decode;
mod encode;
pub(crate) mod num;
pub(crate) mod quantize;

pub use decode::{CF_RELATED, DecodeOptions, Decoded, decode};
#[cfg(feature = "netcdf4")]
pub(crate) use encode::encode_variable;
pub use encode::{EncodeOptions, encode};
pub use quantize::{Quantize, QuantizeMode};

use crate::Name;

/// Errors from CF decoding and encoding.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CfError {
    /// A variable cannot be decoded or encoded.
    #[error("variable {var:?}: {reason}")]
    Invalid {
        /// The name of the variable.
        var: Name,
        /// The reason for the failure.
        reason: String,
    },
    /// A data-model error.
    #[error(transparent)]
    Core(#[from] crate::CoreError),
    /// A unit or calendar error.
    #[error(transparent)]
    Unit(#[from] annoray_units::UnitError),
    /// An I/O or format error.
    #[error(transparent)]
    Io(#[from] crate::io::IoError),
}

/// The result type of CF operations.
pub type Result<T, E = CfError> = core::result::Result<T, E>;
