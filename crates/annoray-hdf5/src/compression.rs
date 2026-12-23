//! Compression codecs other than deflate, written as HDF5 filter plugins.

/// A compression codec other than deflate, as an HDF5 filter plugin (netCDF-4 and HDF5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Compression {
    /// Zstandard (HDF5 filter 32015, as netCDF-C writes it).
    /// The level is recorded for readers; annoray itself compresses at the fastest level of
    /// Zstandard.
    Zstd {
        /// The compression level.
        level: i32,
    },
    /// LZ4 (HDF5 filter 32004).
    Lz4,
    /// Blosc (HDF5 filter 32001).
    Blosc {
        /// The codec inside Blosc.
        codec: BloscCodec,
        /// The compression level, from 0 to 9.
        level: u8,
        /// The shuffle that Blosc applies before compression.
        shuffle: BloscShuffle,
    },
}

pub use annoray_codecs::{BloscCodec, BloscShuffle};
