//! The backend-neutral I/O model.
//!
//! Backends read and write the plain **netCDF data model** ([`RawDataset`]): dimensions,
//! variables with their on-disk element types, attributes exactly as stored, and groups.
//! This module performs no CF interpretation.
//! The [`cf`](crate::cf) module converts a `RawDataset` into a `Dataset` and back.

use std::path::Path;

use indexmap::IndexMap;
use std::borrow::Cow;
use std::sync::Arc;

use crate::{Attrs, CoreError, DType, LazySource, Name, Owned, TypedArray, View};

/// The errors of reading or writing files.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum IoError {
    /// The underlying library or file system reported an error.
    #[error("{backend}: {message}")]
    Backend {
        /// The name of the backend.
        backend: &'static str,
        /// The message that the library or file system reported.
        message: String,
    },
    /// The file uses a feature that this backend cannot represent.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// The dataset cannot be written in the requested format.
    #[error("cannot write {what} in format {format:?}: {reason}")]
    Format {
        /// The item at fault.
        what: String,
        /// The target format.
        format: Format,
        /// The reason why the item cannot be written.
        reason: String,
    },
    /// A requested group does not exist.
    #[error("no group {0:?}")]
    NoSuchGroup(String),
    /// An error from the data model.
    #[error(transparent)]
    Core(#[from] CoreError),
}

/// The result type of I/O.
pub type Result<T, E = IoError> = core::result::Result<T, E>;

/// A file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Format {
    /// The netCDF-4 format (HDF5 storage), with the full data model.
    #[default]
    Netcdf4,
    /// The netCDF-4 storage, restricted to the classic data model.
    Netcdf4Classic,
    /// The classic netCDF-3 format (CDF-1).
    Netcdf3Classic,
    /// The netCDF-3 format with 64-bit offsets (CDF-2).
    Netcdf3Offset64,
    /// The netCDF-3 format with 64-bit data (CDF-5).
    Netcdf3Data64,
}

impl Format {
    /// Whether this is one of the netCDF-3 formats.
    /// These formats do not support groups, strings, unsigned or 64-bit integer types,
    /// compression or chunking.
    /// CDF-5 is the exception for integers: it adds the unsigned and 64-bit integer types.
    #[must_use]
    pub const fn is_netcdf3(self) -> bool {
        matches!(
            self,
            Self::Netcdf3Classic | Self::Netcdf3Offset64 | Self::Netcdf3Data64
        )
    }

    /// Whether the data model is classic, without groups or strings.
    #[must_use]
    pub const fn is_classic_model(self) -> bool {
        !matches!(self, Self::Netcdf4)
    }

    /// Whether the format stores element type `d` natively.
    #[must_use]
    pub fn supports(self, d: DType) -> bool {
        match self {
            Self::Netcdf4 => true,
            Self::Netcdf4Classic | Self::Netcdf3Classic | Self::Netcdf3Offset64 => {
                matches!(
                    d,
                    DType::I8 | DType::I16 | DType::I32 | DType::F32 | DType::F64
                )
            }
            Self::Netcdf3Data64 => !matches!(
                d,
                DType::Str | DType::Bool | DType::DateTime | DType::CfDate | DType::TimeDelta
            ),
        }
    }
}

/// A dimension as stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawDim {
    /// The current length.
    pub len: usize,
    /// Whether the dimension is unlimited (a record dimension).
    pub unlimited: bool,
}

/// The storage of the values of a variable, beyond its element type.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Storage {
    /// The chunk shape, if the variable is chunked.
    pub chunks: Option<Vec<usize>>,
    /// The deflate level, if the variable is compressed with deflate.
    pub deflate: Option<u8>,
    /// Whether the shuffle filter is enabled.
    pub shuffle: bool,
    /// A compression codec other than deflate.
    pub compression: Option<crate::Compression>,
    /// Whether chunks carry Fletcher-32 checksums.
    pub fletcher32: bool,
    /// Whether numbers are stored big-endian.
    pub big_endian: bool,
    /// Whether the values are stored contiguously (when read), or contiguous storage is requested
    /// (when
    /// written).
    pub contiguous: bool,
    /// Whether floats are stored as IEEE half precision (`float16`).
    /// This applies to HDF5 only, because netCDF has no such type.
    pub float16: bool,
    /// For the values of a ragged array read from, or to be written as, a variable-length variable:
    /// the CF count variable that holds the length of each element.
    pub ragged: Option<Name>,
    /// For one field of a compound (record) variable read from netCDF-4 or HDF5: the variable and
    /// member that the field was, and the record type, so that the fields can be written back as
    /// one.
    pub compound: Option<CompoundField>,
    /// An enumeration type (netCDF-4 and HDF5): names for the integer values.
    pub enumeration: Option<EnumType>,
}

/// An enumeration type: the values of an integer variable with names (`NC_ENUM` of netCDF-4).
/// Its base type is the on-disk integer type of the variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumType {
    /// The name of the type.
    /// Every user-defined type is named in netCDF-4, and plain HDF5 may leave a type unnamed.
    pub name: Option<String>,
    /// The `(name, value)` pairs, in the order of the type.
    pub members: Vec<(String, i128)>,
}

/// One field of a compound variable (see [`Storage::compound`]).
#[derive(Debug, Clone, PartialEq)]
pub struct CompoundField {
    /// The compound variable.
    pub parent: Name,
    /// The dotted path of the member in the record (`u`, `wind.u`).
    pub path: String,
    /// The record type.
    pub dtype: Arc<annoray_hdf5::Datatype>,
}

/// The values of a variable: in memory (owned, or borrowed from the dataset being written), or a
/// source to read them from on demand.
#[derive(Clone)]
pub enum RawData<'a> {
    /// Values in memory.
    Loaded(TypedArray<Owned>),
    /// Values borrowed from memory.
    /// Encoding for writing passes unchanged values through without copying them.
    Borrowed(TypedArray<View<'a>>),
    /// Values read on demand, only the parts selected.
    Lazy(Arc<dyn LazySource>),
}

impl std::fmt::Debug for RawData<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Loaded(a) => std::fmt::Debug::fmt(a, f),
            Self::Borrowed(a) => write!(f, "Borrowed({a:?})"),
            Self::Lazy(s) => write!(f, "Lazy({s:?})"),
        }
    }
}

impl From<TypedArray<Owned>> for RawData<'_> {
    fn from(a: TypedArray<Owned>) -> Self {
        Self::Loaded(a)
    }
}

impl<'a> From<TypedArray<View<'a>>> for RawData<'a> {
    fn from(a: TypedArray<View<'a>>) -> Self {
        Self::Borrowed(a)
    }
}

impl RawData<'_> {
    /// The element type.
    #[must_use]
    pub fn dtype(&self) -> DType {
        match self {
            Self::Loaded(a) => a.dtype(),
            Self::Borrowed(a) => a.dtype(),
            Self::Lazy(s) => s.dtype(),
        }
    }

    /// The shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Loaded(a) => a.shape(),
            Self::Borrowed(a) => a.shape(),
            Self::Lazy(s) => s.shape(),
        }
    }

    /// The values in memory, as a view, or `None` for a lazy source.
    #[must_use]
    pub fn in_memory(&self) -> Option<TypedArray<View<'_>>> {
        match self {
            Self::Loaded(a) => Some(a.view()),
            Self::Borrowed(a) => Some(a.view()),
            Self::Lazy(_) => None,
        }
    }

    /// Read the values in the box `[start, start + count)`, copying only that part.
    ///
    /// # Errors
    /// [`IoError::Core`] if a lazy source cannot be read.
    pub fn read_slice(&self, start: &[usize], count: &[usize]) -> Result<TypedArray<Owned>> {
        match self {
            Self::Lazy(s) => Ok(s.read_slice(start, count)?),
            Self::Loaded(a) => Ok(slice_of(&a.view(), start, count)),
            Self::Borrowed(a) => Ok(slice_of(a, start, count)),
        }
    }

    /// Return the values, read in full if they are lazy and copied if they are borrowed.
    ///
    /// # Errors
    /// [`IoError::Core`] if a lazy source cannot be read.
    pub fn values(&self) -> Result<Cow<'_, TypedArray<Owned>>> {
        match self {
            Self::Loaded(a) => Ok(Cow::Borrowed(a)),
            Self::Borrowed(a) => Ok(Cow::Owned(a.to_c_order())),
            Self::Lazy(s) => {
                let start = vec![0; s.shape().len()];
                Ok(Cow::Owned(s.read_slice(&start, s.shape())?))
            }
        }
    }

    /// Return the same values as owned values, so that they may live as long as any `'b`.
    /// Borrowed values are copied.
    #[must_use]
    pub fn into_owned<'b>(self) -> RawData<'b> {
        match self {
            Self::Loaded(a) => RawData::Loaded(a),
            Self::Borrowed(a) => RawData::Loaded(a.to_owned()),
            Self::Lazy(s) => RawData::Lazy(s),
        }
    }
}

/// Copy `a[start .. start + count]` out of a view, without copying the whole array.
pub(crate) fn slice_of(
    a: &TypedArray<View<'_>>,
    start: &[usize],
    count: &[usize],
) -> TypedArray<Owned> {
    let range = |i: usize| {
        let s = start.get(i).copied().unwrap_or(0);
        ndarray::Slice::from(s..s.saturating_add(count.get(i).copied().unwrap_or(0)))
    };
    crate::array::typed_map!(
        a,
        x => crate::array::c_order(x.slice_each_axis(|ax| range(ax.axis.index())))
    )
}

#[cfg(feature = "netcdf4")]
/// Values already in memory, served one slice at a time.
/// A writer that streams slices takes them from here without first copying the whole array.
#[derive(Debug)]
pub(crate) struct Held(pub(crate) TypedArray<Owned>);

#[cfg(feature = "netcdf4")]
impl LazySource for Held {
    fn dtype(&self) -> DType {
        self.0.dtype()
    }

    fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    fn read_slice(&self, start: &[usize], count: &[usize]) -> crate::Result<TypedArray<Owned>> {
        Ok(slice_of(&self.0.view(), start, count))
    }
}

/// A variable as stored: raw values in the on-disk type, and attributes verbatim.
#[derive(Debug, Clone)]
pub struct RawVariable<'a> {
    /// The dimension names.
    pub dims: Vec<Name>,
    /// The values.
    /// `NC_CHAR` data is `U8` with [`is_char`](Self::is_char) set.
    pub data: RawData<'a>,
    /// Whether the on-disk type is `NC_CHAR` (text as fixed-width byte arrays).
    pub is_char: bool,
    /// The attributes exactly as stored, including `_FillValue`, `scale_factor`, `units` and
    /// others.
    pub attrs: Attrs,
    /// The chunking and compression.
    pub storage: Storage,
}

/// A group, or the root, as stored.
/// The lifetime `'a` is how long borrowed values ([`RawData::Borrowed`]) live, and `'static` for
/// the values that backends read.
#[derive(Debug, Clone, Default)]
pub struct RawDataset<'a> {
    /// The dimensions defined in this group.
    pub dims: IndexMap<Name, RawDim>,
    /// The variables, in file order.
    pub vars: IndexMap<Name, RawVariable<'a>>,
    /// The group attributes.
    pub attrs: Attrs,
    /// The child groups.
    pub groups: IndexMap<Name, RawDataset<'a>>,
    /// The variables that the backend could not represent, with the reason (such as compound
    /// types).
    pub skipped: Vec<(Name, String)>,
}

impl RawDataset<'_> {
    /// Return the same dataset with all its values owned, so that it may live as long as any `'b`.
    /// Borrowed values are copied.
    #[must_use]
    pub fn into_owned<'b>(self) -> RawDataset<'b> {
        RawDataset {
            dims: self.dims,
            vars: self
                .vars
                .into_iter()
                .map(|(k, v)| {
                    (
                        k,
                        RawVariable {
                            dims: v.dims,
                            data: v.data.into_owned(),
                            is_char: v.is_char,
                            attrs: v.attrs,
                            storage: v.storage,
                        },
                    )
                })
                .collect(),
            attrs: self.attrs,
            groups: self
                .groups
                .into_iter()
                .map(|(k, g)| (k, g.into_owned()))
                .collect(),
            skipped: self.skipped,
        }
    }

    /// Return the group at a `/`-separated path; `""` and `"/"` are the root.
    ///
    /// # Errors
    /// [`IoError::NoSuchGroup`].
    pub fn group(&self, path: &str) -> Result<&Self> {
        let mut g = self;
        for part in path.split('/').filter(|p| !p.is_empty()) {
            g = g
                .groups
                .get(part)
                .ok_or_else(|| IoError::NoSuchGroup(path.to_owned()))?;
        }
        Ok(g)
    }
}

/// Options for writing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WriteOptions {
    /// The file format.
    pub format: Format,
    /// The compression of the variables whose encoding sets none (netCDF-4 and HDF5).
    pub compress: Option<crate::Compress>,
}

impl WriteOptions {
    /// Return the options for a given format.
    #[must_use]
    pub fn format(format: Format) -> Self {
        Self {
            format,
            compress: None,
        }
    }

    /// Compress every variable whose encoding sets no compression (see [`Compress`]).
    ///
    /// The storage of a single variable is set on a view of the dataset instead, which borrows the
    /// values: the encoding of the view is its own.
    /// ```
    /// use annoray::io::{Format, ToNetcdf, WriteOptions};
    /// use annoray::ndarray::{ArrayD, IxDyn};
    /// use annoray::{Compress, Compression, Dataset, Variable};
    ///
    /// let values = ArrayD::from_shape_fn(IxDyn(&[100, 50]), |ix| (ix[0] + ix[1]) as f64);
    /// let ds = Dataset::new()
    ///     .with_var("t", Variable::new(["y", "x"], values.clone())?)?
    ///     .with_var("p", Variable::new(["y", "x"], values)?)?;
    ///
    /// // Every variable of 256 values or more: deflate level 4 with shuffle.
    /// let opts = WriteOptions::format(Format::Netcdf4).compress(Compress::deflate(4));
    /// let path = std::env::temp_dir().join("annoray-doc-compress.nc");
    /// ds.to_netcdf_with(&path, &opts)?;
    ///
    /// // One variable otherwise, without copying the dataset.
    /// let mut view = ds.view();
    /// let p = view.encoding_of_mut("p")?;
    /// p.compression = Some(Compression::Lz4);
    /// p.chunks = Some(vec![25, 50]);
    /// view.to_netcdf_with(&path, &opts)?;
    /// # std::fs::remove_file(&path)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// [`Compress`]: crate::Compress
    #[must_use]
    pub fn compress(mut self, c: crate::Compress) -> Self {
        self.compress = Some(c);
        self
    }

    /// The options for CF-encoding a dataset to be written with these options.
    pub(crate) fn encode_options(&self) -> crate::cf::EncodeOptions {
        let mut e = crate::cf::EncodeOptions::format(self.format);
        e.compress = self.compress;
        e
    }
}

/// A file format implementation.
pub trait Backend {
    /// The short name, for error messages.
    fn name(&self) -> &'static str;

    /// Read a whole file, with all its groups, into memory.
    ///
    /// # Errors
    /// [`IoError::Backend`] for an unreadable file.
    fn read(&self, path: &Path) -> Result<RawDataset<'static>>;

    /// Open a file lazily: the metadata is read at once, and the variable data becomes
    /// [`RawData::Lazy`] sources that read only the slices requested.
    /// Backends without lazy support read everything.
    ///
    /// # Errors
    /// [`IoError::Backend`] for an unreadable file.
    fn read_lazy(&self, path: &Path) -> Result<RawDataset<'static>> {
        self.read(path)
    }

    /// Run [`read_lazy`](Self::read_lazy) under read limits, for backends that read some values
    /// while
    /// opening.
    /// The netCDF-4 reader reads strings, compound and variable-length variables while opening.
    /// Those reads are limited to [`ReadLimits::max_read_bytes`].
    /// Opening checks the other limits afterwards.
    ///
    /// [`ReadLimits::max_read_bytes`]: crate::io::ReadLimits::max_read_bytes
    ///
    /// # Errors
    /// As for [`read_lazy`](Self::read_lazy), and `CoreError::Limit` or a backend error for a read
    /// over the limit.
    fn read_lazy_limited(
        &self,
        path: &Path,
        limits: &crate::io::ReadLimits,
    ) -> Result<RawDataset<'static>> {
        let _ = limits;
        self.read_lazy(path)
    }

    /// Write a dataset and its groups, replacing any existing file.
    ///
    /// # Errors
    /// [`IoError::Format`] if the dataset requires features that the format lacks.
    fn write(&self, ds: &RawDataset<'_>, path: &Path, options: &WriteOptions) -> Result<()>;

    /// Write as [`write`](Self::write) does, taking ownership of the dataset.
    /// Backends that stream values may then write loaded arrays without a second copy in memory.
    ///
    /// # Errors
    /// As for [`write`](Self::write).
    fn write_owned(&self, ds: RawDataset<'_>, path: &Path, options: &WriteOptions) -> Result<()> {
        self.write(&ds, path, options)
    }
}

pub use annoray_hdf5::FileBytes;

impl From<annoray_hdf5::Error> for IoError {
    fn from(e: annoray_hdf5::Error) -> Self {
        match e {
            annoray_hdf5::Error::Unsupported(m) => Self::Unsupported(m),
            annoray_hdf5::Error::NotFound(p) => Self::NoSuchGroup(p),
            annoray_hdf5::Error::Io(m) => Self::Backend {
                backend: "io",
                message: m,
            },
            other => Self::Backend {
                backend: "hdf5",
                message: match other {
                    annoray_hdf5::Error::Invalid(m) => m,
                    other => other.to_string(),
                },
            },
        }
    }
}

/// Memory-map a file for reading.
///
/// The file must not be truncated or modified by another process while it is mapped.
/// The operating system may then deliver `SIGBUS`, or expose the changed bytes.
/// Use [`read_file`] when that cannot be ruled out.
///
/// # Errors
/// [`IoError::Backend`] if the file cannot be opened or mapped.
pub fn map_file(path: &Path) -> Result<FileBytes> {
    Ok(annoray_hdf5::map_file(path)?)
}

/// Read a whole file into memory, without mapping it.
///
/// # Errors
/// [`IoError::Backend`] if the file cannot be read.
pub fn read_file(path: &Path) -> Result<FileBytes> {
    Ok(annoray_hdf5::read_file(path)?)
}
