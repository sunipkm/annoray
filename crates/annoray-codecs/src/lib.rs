//! Pure-Rust compression codecs for scientific array formats, shared by
//! [annoray-hdf5](https://docs.rs/annoray-hdf5) (HDF5 filters) and
//! [annoray-zarr](https://docs.rs/annoray-zarr) (Zarr codecs).
//!
//! - [`blosc`]: Blosc version 1 frames (BloscLZ, LZ4, zlib and Zstandard, with byte and bit
//!   shuffle), for decoding and encoding.
//! - [`blosc2`]: Blosc2 chunks and frames, as the HDF5 Blosc2 filter stores them, for decoding.
//! - [`bzip2`]: bzip2 streams, for decoding.
//! - [`zlib`]: zlib and gzip streams around raw deflate, for decoding and encoding.
//! - [`zstd`] and [`lz4`]: Zstandard frames and LZ4 blocks, behind the `zstd` and `lz4` features,
//!   in pure Rust (`ruzstd` and `lz4_flex`).
//! - [`zfp`], [`sz2`] and [`sz3`]: the ZFP, SZ 2 and SZ3 lossy floating-point compressors, for
//!   decoding.
//! - [`shuffle`] and [`bitshuffle`]: byte and bit transpositions.
//! - [`crc`]: CRC-32 and CRC-32C.
//! - [`bits`]: bit-level and byte-level readers for decoders.
//!
//! Input is treated as untrusted: reads are bounds-checked, size arithmetic is checked, and every
//! decoder takes a limit on its output, so that a corrupt or hostile stream cannot exhaust memory.
//! Malformed input yields an [`Error`], never a panic.

#![deny(missing_docs)]

pub mod bits;
pub mod bitshuffle;
pub mod blosc;
pub mod blosc2;
pub mod bzip2;
mod ck;
pub mod crc;
pub mod lz4;
pub mod shuffle;
pub mod sz2;
pub mod sz3;
pub mod zfp;
pub mod zlib;
pub mod zstd;

pub use blosc::{BloscCodec, BloscShuffle};

/// The errors of encoding or decoding.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The input is malformed, or a checksum does not match.
    #[error("{0}: corrupt data")]
    Corrupt(String),
    /// The output would exceed the given limit, or a size does not fit the format.
    #[error("{0}: data larger than expected")]
    TooLarge(String),
    /// A codec, variant or feature that this crate does not provide.
    #[error("unsupported: {0}")]
    Unsupported(String),
}

/// The result type of this crate.
pub type Result<T, E = Error> = core::result::Result<T, E>;
