//! A pure-Rust Zarr v2 and v3 reader and writer for local directory stores.
//! The crate is the Zarr layer of [annoray](https://docs.rs/annoray), and does not depend on it.
//!
//! - **Formats:** Zarr v2 (`.zarray`, `.zgroup` and `.zattrs`, with `C` or `F` order and `.` or `/`
//!   dimension separators) and Zarr v3 (`zarr.json`, with regular chunk grids, the `default` and
//!   `v2` chunk key encodings, and sharding).
//! - **Types:** Booleans, integers, floating-point and complex numbers, fixed-width bytes,
//!   fixed-width UCS-4 text, and variable-length UTF-8 text.
//! - **Codecs:** `bytes` (in either byte order), `transpose`, `vlen-utf8`, `sharding_indexed`,
//!   `blosc`, `gzip`, `zstd` and `crc32c`, and the numcodecs codecs `zlib`, `lz4`, `bz2` (read
//!   only) and `shuffle`, also as v3 `numcodecs.*` codecs.
//!   Zstandard and LZ4 require the `zstd` and `lz4` features.
//! - **Reading** decodes only the chunks that a region touches, and missing chunks hold the fill
//!   value.
//!   **Writing** proceeds chunk by chunk, so the data is not required to be in memory; it skips
//!   chunks that hold only the fill value, and can write consolidated metadata.
//! - Stores and chunks are treated as untrusted: keys cannot leave the store, decoded sizes are
//!   bounded, and malformed data gives an [`Error`] rather than a panic.
//!   Dimension names follow the conventions of xarray (`_ARRAY_DIMENSIONS` in v2 and
//!   `dimension_names` in v3).

#![deny(missing_docs)]

mod array;
mod codec;
mod data;
mod group;
mod json;
mod store;

pub use annoray_codecs::{BloscCodec, BloscShuffle};
pub use array::{Array, ArrayBuilder, Compressor};
pub use codec::{Codec, Sharding};
pub use data::{ArrayData, DType, Endian, Fill};
pub use group::{Group, Node};
pub use json::{float_value, special_float};
/// The JSON values of attributes.
pub use serde_json::{Map, Number, Value};
pub use store::Store;

/// The Zarr format version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZarrFormat {
    /// Zarr version 2.
    V2,
    /// Zarr version 3, the default for new stores.
    #[default]
    V3,
}

/// The errors of reading or writing Zarr.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The file system reported an error.
    #[error("io: {0}")]
    Io(String),
    /// Metadata or a chunk is malformed, or values do not fit the array.
    #[error("zarr: {0}")]
    Invalid(String),
    /// A feature that this crate does not read or write.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// The group or array does not exist.
    #[error("not found: {0}")]
    NotFound(String),
}

impl From<annoray_codecs::Error> for Error {
    fn from(e: annoray_codecs::Error) -> Self {
        match e {
            annoray_codecs::Error::Unsupported(m) => Self::Unsupported(m),
            other => Self::Invalid(other.to_string()),
        }
    }
}

/// The result type of this crate.
pub type Result<T, E = Error> = core::result::Result<T, E>;

pub(crate) fn bad(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}
