//! The pure-Rust netCDF-3 backend, which reads and writes the classic (CDF-1), 64-bit offset
//! (CDF-2) and 64-bit data (CDF-5) formats.
//!
//! Files are treated as untrusted input.
//! The parser bounds-checks every read, uses checked arithmetic for every size and offset, and
//! never allocates more than the file could hold.
//! A corrupt file therefore gives an [`IoError`], never a panic.
//!
//! ```no_run
//! use annoray::io::netcdf3::Netcdf3;
//! use annoray::io::{Backend, Format, WriteOptions};
//!
//! # fn main() -> Result<(), annoray::io::IoError> {
//! let raw = Netcdf3.read("in.nc".as_ref())?;
//! Netcdf3.write(&raw, "out.nc".as_ref(), &WriteOptions::format(Format::Netcdf3Offset64))?;
//! # Ok(())
//! # }
//! ```

mod ck;
mod read;
mod types;
mod write;

use std::path::Path;
use std::sync::Arc;

use crate::io::{
    Backend, FileBytes, IoError, RawData, RawDataset, RawDim, RawVariable, Result, Storage,
    WriteOptions,
};
use crate::{Attrs, DType, LazySource, Name, Owned, TypedArray};

/// The pure-Rust netCDF-3 backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct Netcdf3;

const NAME: &str = "netcdf3";

/// The format version, given by the magic number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Version {
    Cdf1,
    Cdf2,
    Cdf5,
}

pub(crate) fn bad(message: impl Into<String>) -> IoError {
    IoError::Backend {
        backend: NAME,
        message: message.into(),
    }
}

/// Return whether `bytes` start as a netCDF-3 file does.
#[must_use]
pub fn is_netcdf3(bytes: &[u8]) -> bool {
    matches!(bytes.get(..4), Some(b"CDF\x01" | b"CDF\x02" | b"CDF\x05"))
}

/// Parse a netCDF-3 file from memory.
///
/// # Errors
/// [`IoError::Backend`] for any malformed content.
pub fn read_bytes(bytes: &[u8]) -> Result<RawDataset<'static>> {
    read::parse(bytes)
}

/// Serialize a dataset as netCDF-3 in memory.
///
/// # Errors
/// [`IoError::Format`] if the dataset requires features that netCDF-3 lacks.
pub fn write_bytes(ds: &RawDataset, opts: &WriteOptions) -> Result<Vec<u8>> {
    write::serialize(ds, opts.format)
}

/// An open netCDF-3 file.
/// The header is parsed, and data is read on demand directly from the memory-mapped file, so
/// opening is cheap and slices touch only the bytes they require.
#[derive(Debug)]
pub struct Netcdf3File {
    bytes: FileBytes,
    header: read::Header,
}

impl Netcdf3File {
    /// Memory-map the file and parses the header; see [`crate::io::map_file`] for the one caveat.
    ///
    /// # Errors
    /// I/O errors, or [`IoError::Backend`] for malformed headers.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_bytes(crate::io::map_file(path.as_ref())?)
    }

    /// Parse the header of mapped or in-memory bytes.
    ///
    /// # Errors
    /// [`IoError::Backend`] for malformed headers.
    pub fn from_file_bytes(bytes: FileBytes) -> Result<Self> {
        let header = read::parse_header(&bytes)?;
        Ok(Self { bytes, header })
    }

    /// Return the dimensions, in file order.
    #[must_use]
    pub fn dims(&self) -> &[(Name, RawDim)] {
        &self.header.dims
    }

    /// Return the global attributes.
    #[must_use]
    pub fn attrs(&self) -> &Attrs {
        &self.header.attrs
    }

    /// Return the variable names, in file order.
    pub fn variables(&self) -> impl Iterator<Item = &Name> {
        self.header.vars.iter().map(|v| &v.name)
    }

    fn var(&self, name: &str) -> Result<&read::VarInfo> {
        self.header
            .vars
            .iter()
            .find(|v| v.name == name)
            .ok_or_else(|| bad(format!("no variable {name:?}")))
    }

    /// Return the dimension names, shape and attributes of a variable.
    ///
    /// # Errors
    /// [`IoError::Backend`] if no variable is named `name`.
    pub fn variable(&self, name: &str) -> Result<(&[Name], &[usize], &Attrs)> {
        let v = self.var(name)?;
        Ok((&v.dims, &v.shape, &v.attrs))
    }

    /// Read a whole variable.
    ///
    /// # Errors
    /// [`IoError::Backend`] if no variable is named `name`, or if its data is corrupt.
    pub fn read(&self, name: &str) -> Result<TypedArray<Owned>> {
        read::read_var(&self.bytes, &self.header, self.var(name)?)
    }

    /// Read the hyperslab `[start, start + count)` of a variable.
    ///
    /// # Errors
    /// [`IoError::Backend`] if no variable is named `name`, if the slice is out of range, or if the
    /// data is corrupt.
    pub fn read_slice(
        &self,
        name: &str,
        start: &[usize],
        count: &[usize],
    ) -> Result<TypedArray<Owned>> {
        read::read_slice(&self.bytes, &self.header, self.var(name)?, start, count)
    }

    /// Return all variables, dimensions and attributes as a raw dataset.
    ///
    /// # Errors
    /// [`IoError::Backend`] if the data of any variable is corrupt.
    pub fn to_raw(&self) -> Result<RawDataset<'static>> {
        read::to_raw(&self.bytes, &self.header)
    }

    /// Return all variables, dimensions and attributes as a raw dataset whose variables read their
    /// data on demand.
    #[must_use]
    pub fn to_raw_lazy(self: &Arc<Self>) -> RawDataset<'static> {
        let h = &self.header;
        let mut ds = RawDataset {
            attrs: h.attrs.clone(),
            ..RawDataset::default()
        };
        ds.dims.extend(h.dims.iter().cloned());
        for v in &h.vars {
            let source = Nc3Source {
                file: Arc::clone(self),
                name: v.name.to_string(),
                dtype: v.ty.dtype(),
                shape: v.shape.clone(),
            };
            ds.vars.insert(
                v.name.clone(),
                RawVariable {
                    dims: v.dims.clone(),
                    data: RawData::Lazy(Arc::new(source)),
                    is_char: v.ty == types::NcType::Char,
                    attrs: v.attrs.clone(),
                    storage: Storage::default(),
                },
            );
        }
        ds
    }
}

/// One variable of an open file, read slice by slice.
#[derive(Debug)]
struct Nc3Source {
    file: Arc<Netcdf3File>,
    name: String,
    dtype: DType,
    shape: Vec<usize>,
}

impl LazySource for Nc3Source {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn read_slice(&self, start: &[usize], count: &[usize]) -> crate::Result<TypedArray<Owned>> {
        self.file
            .read_slice(&self.name, start, count)
            .map_err(|e| crate::CoreError::Read(e.to_string()))
    }
}

impl Backend for Netcdf3 {
    fn name(&self) -> &'static str {
        NAME
    }

    fn read(&self, path: &Path) -> Result<RawDataset<'static>> {
        Netcdf3File::open(path)?.to_raw()
    }

    fn read_lazy(&self, path: &Path) -> Result<RawDataset<'static>> {
        Ok(Arc::new(Netcdf3File::open(path)?).to_raw_lazy())
    }

    /// Write directly to the file, reading lazy variables one slab at a time.
    fn write(&self, ds: &RawDataset, path: &Path, opts: &WriteOptions) -> Result<()> {
        // A new file beside the old one, renamed over it: datasets still reading the old one
        // (this one, written back to its own file, included) keep it.
        crate::io::replace::write_replacing(path, NAME, |out| {
            write::write_to(ds, opts.format, out)?;
            Ok(())
        })
    }
}
