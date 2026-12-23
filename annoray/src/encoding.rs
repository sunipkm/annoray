//! The on-disk storage of variables, kept alongside them so that files round-trip, as xarray's
//! `.encoding`.

use annoray_hdf5::Compression;

use crate::{AttrValue, DType, Name};

/// The storage details of one variable.
/// They are filled in when a file is decoded and consulted when it is written.
/// Every field is optional, and writers choose suitable defaults for the fields that are unset.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Encoding {
    /// The element type on disk, when it differs from the in-memory type, as for packed integers,
    /// encoded times, booleans, and strings stored as character arrays.
    pub dtype: Option<DType>,
    /// `_FillValue`, in the on-disk type.
    pub fill_value: Option<AttrValue>,
    /// `missing_value`, in the on-disk type.
    pub missing_value: Option<AttrValue>,
    /// The `scale_factor` of packed data.
    pub scale_factor: Option<AttrValue>,
    /// The `add_offset` of packed data.
    pub add_offset: Option<AttrValue>,
    /// Whether signed integers on disk hold unsigned values (`_Unsigned = "true"`).
    pub unsigned: bool,
    /// The `units` string of encoded times, such as `days since 2000-01-01`.
    pub time_units: Option<String>,
    /// The `calendar` of encoded times.
    pub calendar: Option<String>,
    /// The name of the string-length dimension, for strings stored as character arrays.
    pub char_dim: Option<Name>,
    /// The chunk shape, for netCDF-4 and HDF5.
    pub chunks: Option<Vec<usize>>,
    /// The deflate (zlib) level, 1–9, for netCDF-4 and HDF5.
    pub deflate: Option<u8>,
    /// Whether the byte-shuffle filter is applied, for netCDF-4 and HDF5.
    pub shuffle: bool,
    /// A compression codec other than deflate, as netCDF-4 and HDF5 filter plugins.
    pub compression: Option<Compression>,
    /// Whether chunks carry Fletcher-32 checksums, for netCDF-4 and HDF5; checksums require
    /// chunking.
    pub fletcher32: bool,
    /// Whether numbers are stored big-endian, for netCDF-4 and HDF5; netCDF-3 is always big-endian.
    pub big_endian: bool,
    /// Whether the variable is stored contiguously, without chunks, for netCDF-4 and HDF5.
    /// A chunk shape, filters or an unlimited dimension take precedence, because this flag often
    /// only records how a file being rewritten was stored.
    pub contiguous: bool,
    /// Whether `_FillValue` is omitted, as xarray's `_FillValue: None`; otherwise floats receive
    /// NaN.
    pub no_fill_value: bool,
    /// The lossy quantization of floats before compression, as netCDF-C performs it
    /// ([`crate::cf::Quantize`]).
    pub quantize: Option<crate::cf::Quantize>,
    /// The rounding of floats by netCDF4-python's `least_significant_digit`.
    pub least_significant_digit: Option<i32>,
    /// Whether floats are stored as IEEE half precision (`float16`).
    /// They are read as `f32`, exactly, and written back rounded to nearest, ties to even.
    /// The flag applies to HDF5 only, because netCDF-C cannot read such variables.
    pub float16: bool,
    /// The count variable, for the values of a CF contiguous ragged array read from a netCDF-4 or
    /// HDF5 variable-length variable.
    /// Writing the dataset to netCDF-4 rebuilds the variable-length variable from the two, which
    /// must both be written.
    pub ragged: Option<Name>,
    /// The variable, member and record type, for a field of a compound (record) variable read from
    /// netCDF-4 or HDF5.
    /// Writing the dataset to netCDF-4 packs the fields back into one compound variable when all of
    /// them are written.
    pub compound: Option<crate::io::CompoundField>,
    /// An enumeration type, for netCDF-4 and HDF5: names for the values of an integer variable.
    /// Writing to netCDF-4 defines the type and stores the variable as that type, with the on-disk
    /// `dtype` as its base type.
    pub enumeration: Option<crate::io::EnumType>,
    /// The CF attributes that name other variables, such as `bounds`, `grid_mapping` and
    /// `cell_measures` ([`CF_RELATED`](crate::cf::CF_RELATED)), as `(attribute, value)` pairs.
    /// `decode_coords_all` removes them from the variable when it makes those variables
    /// coordinates, and writing puts them back.
    pub cf_related: Vec<(String, String)>,
    /// The stacked dimension and the position of the level in it, for a level of a dimension
    /// created by `stack`; `unstack` reads them back.
    pub level_of: Option<(Name, usize)>,
}

/// The compression of every variable of a netCDF-4 or HDF5 file whose own [`Encoding`] sets none,
/// with neither `deflate` nor `compression`.
/// It is given when writing ([`WriteOptions::compress`](crate::io::WriteOptions::compress)) instead
/// of in the encoding of each variable.
/// Neither the dataset nor its values are changed or copied.
///
/// Variables with fewer than [`min_elements`](Self::min_elements) values, such as scalars and small
/// coordinates, where filters cost more than they save, are written as they are.
/// Strings and variable-length variables, which netCDF-C cannot filter, are also written as they
/// are.
/// Chunk shapes come from the encoding of each variable, or from the defaults of netCDF-C.
/// NetCDF-3 files have no compression, so the option is ignored for them.
///
/// ```
/// use annoray::Compress;
/// use annoray::io::{Format, WriteOptions};
///
/// let opts = WriteOptions::format(Format::Netcdf4).compress(Compress::deflate(4));
/// assert_eq!(opts.compress.map(|c| c.min_elements), Some(256));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Compress {
    /// The deflate (zlib) level, 1–9, or `None` when [`codec`](Self::codec) is set.
    pub deflate: Option<u8>,
    /// A codec other than deflate, from the filter plugins: Zstandard, LZ4 or Blosc.
    pub codec: Option<Compression>,
    /// Whether the byte-shuffle filter is applied before compression; enabled by default.
    pub shuffle: bool,
    /// The smallest number of values for which a variable is compressed, by default
    /// [`DEFAULT_MIN_ELEMENTS`](Self::DEFAULT_MIN_ELEMENTS).
    pub min_elements: usize,
}

impl Compress {
    /// The default [`min_elements`](Self::min_elements).
    pub const DEFAULT_MIN_ELEMENTS: usize = 256;

    /// Return deflate compression at `level`, clamped to 1–9, with shuffle.
    #[must_use]
    pub const fn deflate(level: u8) -> Self {
        Self {
            deflate: Some(if level < 1 {
                1
            } else if level > 9 {
                9
            } else {
                level
            }),
            codec: None,
            shuffle: true,
            min_elements: Self::DEFAULT_MIN_ELEMENTS,
        }
    }

    /// Return compression with `codec`, with shuffle.
    #[must_use]
    pub const fn codec(codec: Compression) -> Self {
        Self {
            deflate: None,
            codec: Some(codec),
            shuffle: true,
            min_elements: Self::DEFAULT_MIN_ELEMENTS,
        }
    }

    /// Enable or disables the shuffle filter.
    #[must_use]
    pub const fn shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    /// Compress only variables of at least `n` values.
    #[must_use]
    pub const fn min_elements(mut self, n: usize) -> Self {
        self.min_elements = n;
        self
    }
}

/// The storage details of a whole dataset.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DatasetEncoding {
    /// The dimensions stored as unlimited (record) dimensions.
    pub unlimited_dims: Vec<Name>,
}
