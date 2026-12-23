//! The HDF5-specific filters: the framing of the Bitshuffle filter, scale-offset, N-bit and SZIP.
//! The general codecs are in `annoray-codecs`.
//! Each filter treats its input as untrusted: reads are bounds-checked, arithmetic is checked, and
//! output is limited to the expected size of the chunk.

pub(crate) mod bitshuffle;
pub(crate) mod nbit;
pub(crate) mod scaleoffset;
pub(crate) mod szip;

use crate::Error;

use crate::bad;

/// An error of a named codec.
pub(crate) fn corrupt(codec: &str) -> Error {
    bad(format!("{codec}: corrupt chunk"))
}

pub(crate) use annoray_codecs::bits::{BitReader, be, le32};
