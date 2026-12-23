//! Reading and writing files.
//!
//! The formats netCDF-3, netCDF-4, HDF5 and Zarr (v2 and v3 directory stores) are read and written
//! in pure Rust, and files are memory-mapped.
//! The optional `netcdf-c` feature adds the C libraries as an alternative backend.
//!
//! ```no_run
//! # fn main() -> Result<(), annoray::Error> {
//! use annoray::io::{Format, ToNetcdf, WriteOptions, open_dataset};
//!
//! let ds = open_dataset("air.nc")?;
//! ds.to_netcdf_with("copy.nc", &WriteOptions::format(Format::Netcdf3Offset64))?;
//! # Ok(())
//! # }
//! ```

use std::path::Path;

mod limits;
#[cfg(feature = "netcdf4")]
mod nc_writer;
pub mod netcdf3;
#[cfg(feature = "netcdf4")]
pub mod netcdf4;
#[cfg(feature = "netcdf-c")]
pub mod netcdf_c;
mod raw;
mod replace;
#[cfg(feature = "zarr")]
pub mod zarr;

pub use limits::ReadLimits;
pub use raw::{
    Backend, CompoundField, EnumType, FileBytes, Format, IoError, RawData, RawDataset, RawDim,
    RawVariable, Result, Storage, WriteOptions, map_file, read_file,
};

pub use crate::cf::{DecodeOptions, EncodeOptions};
#[cfg(feature = "netcdf4")]
pub use nc_writer::NetcdfWriter;

use crate::{DataTree, Dataset, DatasetBase, Error, Repr};

/// The options for opening a dataset.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct OpenOptions {
    /// A `/`-separated group path, for netCDF-4; the root group by default.
    pub group: Option<String>,
    /// The CF decoding steps to apply.
    pub decode: DecodeOptions,
    /// Ceilings on the memory that the file may make the reader allocate; none by default.
    pub limits: ReadLimits,
}

impl OpenOptions {
    /// Open a group instead of the root group.
    #[must_use]
    pub fn group(mut self, path: impl Into<String>) -> Self {
        self.group = Some(path.into());
        self
    }

    /// Set whether data is read lazily, the default.
    /// Lazily, opening reads only the metadata and the dimension coordinates, and other variables
    /// are read on first access, only in the part selected.
    /// With `false`, everything is read when the file is opened.
    #[must_use]
    pub fn lazy(mut self, lazy: bool) -> Self {
        self.decode.lazy = lazy;
        self
    }

    /// Set the decoding steps to apply.
    #[must_use]
    pub fn decode(mut self, decode: DecodeOptions) -> Self {
        self.decode = decode;
        self
    }

    /// Hold the file to `limits`: its metadata is checked before any values are read, and so is
    /// every read after that; see [`ReadLimits`].
    #[must_use]
    pub fn limits(mut self, limits: ReadLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Read a file in memory for these options, lazily and under the limits, so that its metadata
    /// is checked before any values are read.
    /// An eager open then reads the values while decoding.
    fn read_bytes(&self, bytes: Vec<u8>) -> Result<RawDataset<'static>> {
        if self.limits.is_unlimited() {
            read_bytes(bytes, self.decode.lazy)
        } else {
            read_bytes_limited(bytes, true, self.limits.max_read_bytes)
        }
    }

    /// Return `raw`, checked against the limits and with its reads held to them.
    fn limited(&self, raw: RawDataset<'static>) -> Result<RawDataset<'static>> {
        if self.limits.is_unlimited() {
            return Ok(raw);
        }
        self.limits.check(&raw)?;
        Ok(self.limits.wrap(raw))
    }
}

/// A dataset opened from a file, with any non-fatal decoding warnings.
#[derive(Debug)]
pub struct Opened {
    /// The decoded dataset.
    pub dataset: Dataset,
    /// The problems that did not stop decoding, such as unknown units, undecodable times and
    /// skipped types.
    pub warnings: Vec<String>,
}

/// Open a file with a specific backend.
///
/// # Errors
/// I/O, format or decoding errors.
pub fn open_dataset_with_backend(
    backend: &dyn Backend,
    path: impl AsRef<Path>,
    opts: &OpenOptions,
) -> Result<Opened, Error> {
    let raw = opts.limited(if !opts.limits.is_unlimited() {
        backend.read_lazy_limited(path.as_ref(), &opts.limits)?
    } else if opts.decode.lazy {
        backend.read_lazy(path.as_ref())?
    } else {
        backend.read(path.as_ref())?
    })?;
    decode_opened(&raw, opts)
}

/// Read a netCDF-3, netCDF-4 or HDF5 file held in memory, detecting its format from the bytes.
/// With `lazy`, values are read from the bytes on demand.
///
/// # Errors
/// [`IoError::Unsupported`] for other formats.
/// The errors of the reader of the format.
pub fn read_bytes(bytes: Vec<u8>, lazy: bool) -> Result<RawDataset<'static>> {
    read_bytes_limited(bytes, lazy, None)
}

/// Perform [`read_bytes`], with HDF5 reads, including those made while opening, held to
/// `load_limit`.
fn read_bytes_limited(
    bytes: Vec<u8>,
    lazy: bool,
    load_limit: Option<u64>,
) -> Result<RawDataset<'static>> {
    let bytes = FileBytes::Owned(bytes);
    if netcdf3::is_netcdf3(&bytes) {
        let file = netcdf3::Netcdf3File::from_file_bytes(bytes)?;
        return if lazy {
            Ok(std::sync::Arc::new(file).to_raw_lazy())
        } else {
            file.to_raw()
        };
    }
    if annoray_hdf5::is_hdf5(&bytes) {
        #[cfg(feature = "netcdf4")]
        return netcdf4::read_file_bytes_limited(bytes, lazy, load_limit);
        #[cfg(not(feature = "netcdf4"))]
        {
            let _ = load_limit;
            return Err(without("netcdf4", "netCDF-4 and HDF5 files"));
        }
    }
    Err(IoError::Unsupported(
        "the bytes are not a netCDF or HDF5 file".into(),
    ))
}

/// Perform [`open_dataset_with`] for a netCDF-3, netCDF-4 or HDF5 file held in memory.
///
/// # Errors
/// The same errors as [`read_bytes`], and decoding errors.
pub fn open_dataset_from_bytes(bytes: Vec<u8>, opts: &OpenOptions) -> Result<Opened, Error> {
    decode_opened(&opts.limited(opts.read_bytes(bytes)?)?, opts)
}

/// Perform [`open_datatree_with`] for a netCDF-3, netCDF-4 or HDF5 file held in memory.
///
/// # Errors
/// The same errors as [`read_bytes`], and decoding errors.
pub fn open_datatree_from_bytes(bytes: Vec<u8>, opts: &OpenOptions) -> Result<OpenedTree, Error> {
    decode_opened_tree(&opts.limited(opts.read_bytes(bytes)?)?, opts)
}

fn decode_opened(raw: &RawDataset<'static>, opts: &OpenOptions) -> Result<Opened, Error> {
    let group = raw.group(opts.group.as_deref().unwrap_or(""))?;
    let decoded = crate::cf::decode(group, &opts.decode)?;
    Ok(Opened {
        dataset: decoded.dataset,
        warnings: decoded.warnings,
    })
}

/// Write a dataset with a specific backend.
///
/// # Errors
/// Encoding, format or I/O errors.
pub fn to_netcdf_with_backend<S: Repr>(
    backend: &dyn Backend,
    ds: &DatasetBase<S>,
    path: impl AsRef<Path>,
    opts: &WriteOptions,
) -> Result<(), Error> {
    let raw = crate::cf::encode(ds, &opts.encode_options())?;
    backend.write_owned(raw, path.as_ref(), opts)?;
    Ok(())
}

fn not_netcdf(path: &Path) -> IoError {
    IoError::Unsupported(format!("{}: not a netCDF or HDF5 file", path.display()))
}

/// Return whether `path` is a Zarr store, which is a directory with Zarr metadata.
fn is_zarr(path: &Path) -> bool {
    path.is_dir()
        && ["zarr.json", ".zgroup", ".zarray"]
            .iter()
            .any(|f| path.join(f).is_file())
}

/// Return the error for a format that this build leaves out, because its Cargo feature is
/// disabled.
#[cfg(not(all(feature = "netcdf4", feature = "zarr")))]
fn without(feature: &str, what: &str) -> IoError {
    IoError::Unsupported(format!(
        "{what} need annoray's `{feature}` feature, which this build leaves out"
    ))
}

/// Selects a backend for each file, all in pure Rust.
/// NetCDF-3 is read by [`netcdf3::Netcdf3`], netCDF-4 and HDF5 by [`netcdf4::Netcdf4`], and Zarr
/// directories by [`zarr`].
/// Files are memory-mapped, so opening is cheap.
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoBackend;

impl Backend for AutoBackend {
    fn name(&self) -> &'static str {
        "auto"
    }

    fn read(&self, path: &Path) -> Result<RawDataset<'static>> {
        if is_zarr(path) {
            #[cfg(feature = "zarr")]
            return zarr::read(path, false);
            #[cfg(not(feature = "zarr"))]
            return Err(without("zarr", "Zarr stores"));
        }
        let bytes = map_file(path)?;
        if netcdf3::is_netcdf3(&bytes) {
            return netcdf3::Netcdf3File::from_file_bytes(bytes)?.to_raw();
        }
        if annoray_hdf5::is_hdf5(&bytes) {
            #[cfg(feature = "netcdf4")]
            return netcdf4::Netcdf4.read(path);
            #[cfg(not(feature = "netcdf4"))]
            return Err(without("netcdf4", "netCDF-4 and HDF5 files"));
        }
        Err(not_netcdf(path))
    }

    fn read_lazy(&self, path: &Path) -> Result<RawDataset<'static>> {
        self.read_lazy_limited(path, &ReadLimits::default())
    }

    fn read_lazy_limited(&self, path: &Path, limits: &ReadLimits) -> Result<RawDataset<'static>> {
        if is_zarr(path) {
            #[cfg(feature = "zarr")]
            return zarr::read(path, true);
            #[cfg(not(feature = "zarr"))]
            return Err(without("zarr", "Zarr stores"));
        }
        let bytes = map_file(path)?;
        if netcdf3::is_netcdf3(&bytes) {
            let file = netcdf3::Netcdf3File::from_file_bytes(bytes)?;
            return Ok(std::sync::Arc::new(file).to_raw_lazy());
        }
        if annoray_hdf5::is_hdf5(&bytes) {
            // By path: external links and virtual datasets name files relative to it.
            #[cfg(feature = "netcdf4")]
            return netcdf4::Netcdf4.read_lazy_limited(path, limits);
            #[cfg(not(feature = "netcdf4"))]
            {
                let _ = limits;
                return Err(without("netcdf4", "netCDF-4 and HDF5 files"));
            }
        }
        Err(not_netcdf(path))
    }

    fn write(&self, ds: &RawDataset, path: &Path, opts: &WriteOptions) -> Result<()> {
        if opts.format.is_netcdf3() {
            netcdf3::Netcdf3.write(ds, path, opts)
        } else {
            #[cfg(feature = "netcdf4")]
            return netcdf4::Netcdf4.write(ds, path, opts);
            #[cfg(not(feature = "netcdf4"))]
            return Err(without("netcdf4", "netCDF-4 files"));
        }
    }

    fn write_owned(&self, ds: RawDataset, path: &Path, opts: &WriteOptions) -> Result<()> {
        if opts.format.is_netcdf3() {
            netcdf3::Netcdf3.write_owned(ds, path, opts)
        } else {
            #[cfg(feature = "netcdf4")]
            return netcdf4::Netcdf4.write_owned(ds, path, opts);
            #[cfg(not(feature = "netcdf4"))]
            return Err(without("netcdf4", "netCDF-4 files"));
        }
    }
}

/// The backend on the netCDF-C and HDF5 C libraries, for comparison with the pure-Rust backend.
#[cfg(feature = "netcdf-c")]
#[must_use]
pub fn c_backend() -> &'static dyn Backend {
    &netcdf_c::NetcdfC
}

/// Return the default backend ([`AutoBackend`]).
#[must_use]
pub fn default_backend() -> &'static dyn Backend {
    &AutoBackend
}

/// Open a netCDF-3, netCDF-4 or HDF5 file and decodes it with the CF conventions.
/// Data is read lazily; see [`OpenOptions::lazy`] and [`Dataset::load`].
///
/// # Errors
/// I/O or decoding errors.
pub fn open_dataset(path: impl AsRef<Path>) -> Result<Dataset, Error> {
    Ok(open_dataset_with(path, &OpenOptions::default())?.dataset)
}

/// Open a netCDF file with options, keeping the decoding warnings.
///
/// # Errors
/// I/O or decoding errors.
pub fn open_dataset_with(path: impl AsRef<Path>, opts: &OpenOptions) -> Result<Opened, Error> {
    open_dataset_with_backend(default_backend(), path, opts)
}

/// The writing of datasets to netCDF.
pub trait ToNetcdf {
    /// Write the dataset as netCDF-4, the default format, as in xarray.
    ///
    /// # Errors
    /// Encoding or I/O errors.
    fn to_netcdf(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        self.to_netcdf_with(path, &WriteOptions::format(Format::Netcdf4))
    }

    /// Write the dataset with options, such as `WriteOptions::format(Format::Netcdf3Offset64)`.
    ///
    /// # Errors
    /// Encoding, format or I/O errors.
    fn to_netcdf_with(&self, path: impl AsRef<Path>, opts: &WriteOptions) -> Result<(), Error>;
}

impl<S: Repr> ToNetcdf for DatasetBase<S> {
    fn to_netcdf_with(&self, path: impl AsRef<Path>, opts: &WriteOptions) -> Result<(), Error> {
        to_netcdf_with_backend(default_backend(), self, path, opts)
    }
}

/// The writing of datasets to Zarr stores.
#[cfg(feature = "zarr")]
pub trait ToZarr {
    /// Write a Zarr v3 store with consolidated metadata, as zarr-python 3 does, replacing `path`.
    ///
    /// # Errors
    /// Encoding or I/O errors.
    fn to_zarr(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        self.to_zarr_with(path, &zarr::ZarrOptions::default())
    }

    /// Write a Zarr store with options: the format, the compressor and consolidated metadata.
    ///
    /// # Errors
    /// Encoding or I/O errors.
    fn to_zarr_with(&self, path: impl AsRef<Path>, opts: &zarr::ZarrOptions) -> Result<(), Error>;
}

#[cfg(feature = "zarr")]
impl<S: Repr> ToZarr for DatasetBase<S> {
    fn to_zarr_with(&self, path: impl AsRef<Path>, opts: &zarr::ZarrOptions) -> Result<(), Error> {
        let raw = crate::cf::encode(self, &EncodeOptions::format(Format::Netcdf4))?;
        zarr::write(&raw, path.as_ref(), opts)?;
        Ok(())
    }
}

/// Open a Zarr store, v2 or v3, and decodes it lazily with the CF conventions.
/// [`open_dataset`] also detects stores, and this function states the intent.
///
/// # Errors
/// I/O or decoding errors.
#[cfg(feature = "zarr")]
pub fn open_zarr(path: impl AsRef<Path>) -> Result<Dataset, Error> {
    open_dataset(path)
}

// ----- data trees -----

/// A data tree opened from a file, with any non-fatal decoding warnings.
#[derive(Debug)]
pub struct OpenedTree {
    /// The decoded tree.
    pub tree: DataTree,
    /// The problems that did not stop decoding, each prefixed with the path of its group.
    pub warnings: Vec<String>,
}

fn decode_tree(
    raw: &RawDataset,
    opts: &DecodeOptions,
    path: &str,
    warnings: &mut Vec<String>,
) -> Result<DataTree, Error> {
    let decoded = crate::cf::decode(raw, opts)?;
    let shown = if path.is_empty() { "/" } else { path };
    warnings.extend(
        decoded
            .warnings
            .into_iter()
            .map(|w| format!("{shown}: {w}")),
    );
    let mut tree = DataTree::new(decoded.dataset);
    for (name, group) in &raw.groups {
        let child = decode_tree(group, opts, &format!("{path}/{name}"), warnings)?;
        tree.add_child(name.clone(), child)?;
    }
    Ok(tree)
}

/// Open every group of a file as a [`DataTree`], with a specific backend.
///
/// # Errors
/// I/O or decoding errors, or a group that disagrees with the coordinates of its parent.
pub fn open_datatree_with_backend(
    backend: &dyn Backend,
    path: impl AsRef<Path>,
    opts: &OpenOptions,
) -> Result<OpenedTree, Error> {
    let raw = opts.limited(if !opts.limits.is_unlimited() {
        backend.read_lazy_limited(path.as_ref(), &opts.limits)?
    } else if opts.decode.lazy {
        backend.read_lazy(path.as_ref())?
    } else {
        backend.read(path.as_ref())?
    })?;
    decode_opened_tree(&raw, opts)
}

fn decode_opened_tree(raw: &RawDataset<'static>, opts: &OpenOptions) -> Result<OpenedTree, Error> {
    let root = opts.group.as_deref().unwrap_or("");
    let mut warnings = Vec::new();
    let tree = decode_tree(raw.group(root)?, &opts.decode, "", &mut warnings)?;
    Ok(OpenedTree { tree, warnings })
}

/// Open every group of a file as a [`DataTree`].
///
/// # Errors
/// The same errors as [`open_datatree_with_backend`].
pub fn open_datatree(path: impl AsRef<Path>) -> Result<DataTree, Error> {
    Ok(open_datatree_with_backend(default_backend(), path, &OpenOptions::default())?.tree)
}

/// Open a data tree with options, keeping the warnings; the `group` option selects the root.
///
/// # Errors
/// The same errors as [`open_datatree_with_backend`].
pub fn open_datatree_with(path: impl AsRef<Path>, opts: &OpenOptions) -> Result<OpenedTree, Error> {
    open_datatree_with_backend(default_backend(), path, opts)
}

fn encode_tree<'a>(tree: &'a DataTree, opts: &EncodeOptions) -> Result<RawDataset<'a>, Error> {
    let format = opts.format;
    let mut raw = crate::cf::encode(tree.dataset(), opts)?;
    if !tree.children().is_empty() && format != Format::Netcdf4 {
        return Err(IoError::Format {
            what: "groups".into(),
            format,
            reason: "only netCDF-4 has groups".into(),
        }
        .into());
    }
    for (name, child) in tree.children() {
        raw.groups.insert(name.clone(), encode_tree(child, opts)?);
    }
    Ok(raw)
}

#[cfg(feature = "zarr")]
impl ToZarr for DataTree {
    fn to_zarr_with(&self, path: impl AsRef<Path>, opts: &zarr::ZarrOptions) -> Result<(), Error> {
        let raw = encode_tree(self, &EncodeOptions::format(Format::Netcdf4))?;
        zarr::write(&raw, path.as_ref(), opts)?;
        Ok(())
    }
}

impl ToNetcdf for DataTree {
    fn to_netcdf_with(&self, path: impl AsRef<Path>, opts: &WriteOptions) -> Result<(), Error> {
        let raw = encode_tree(self, &opts.encode_options())?;
        default_backend().write_owned(raw, path.as_ref(), opts)?;
        Ok(())
    }
}

// ----- many files -----

/// The method by which [`open_mfdataset`] combines files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Combine {
    /// Orders the files by the one dimension whose coordinates differ, and concatenates them along
    /// it, as xarray's `combine="by_coords"`.
    /// If no dimension differs, the files are merged.
    /// This is the default.
    #[default]
    ByCoords,
    /// Concatenates the files in the given order along this dimension, existing or new, as xarray's
    /// `combine="nested"` with one `concat_dim`.
    Nested(String),
}

/// The options of [`open_mfdataset`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct MfOptions {
    /// The options for opening each file; lazily by default.
    pub open: OpenOptions,
    /// The method by which the files are combined.
    pub combine: Combine,
    /// The options of concatenation, by default the new defaults of xarray; see
    /// [`crate::ConcatOptions`].
    pub concat: crate::ConcatOptions,
}

impl MfOptions {
    /// Concatenate the files in the given order along `dim`.
    #[must_use]
    pub fn concat_dim(mut self, dim: impl Into<String>) -> Self {
        self.combine = Combine::Nested(dim.into());
        self
    }

    /// Set the options for opening each file.
    #[must_use]
    pub fn open(mut self, open: OpenOptions) -> Self {
        self.open = open;
        self
    }

    /// Set the options of concatenation.
    #[must_use]
    pub fn concat(mut self, concat: crate::ConcatOptions) -> Self {
        self.concat = concat;
        self
    }
}

/// Open many files as one dataset, as xarray's `open_mfdataset` does.
/// Files are opened lazily, and the result stays lazy: reading a slice reads only the files, and
/// the parts of them, that it covers.
///
/// # Errors
/// [`IoError::Unsupported`] for an empty list.
/// I/O, decoding or combining errors.
pub fn open_mfdataset<P: AsRef<Path>>(
    paths: impl IntoIterator<Item = P>,
    opts: &MfOptions,
) -> Result<Opened, Error> {
    let mut warnings = Vec::new();
    let mut datasets = Vec::new();
    for p in paths {
        let opened = open_dataset_with(p.as_ref(), &opts.open)?;
        let shown = p.as_ref().display().to_string();
        warnings.extend(opened.warnings.into_iter().map(|w| format!("{shown}: {w}")));
        datasets.push(opened.dataset);
    }
    if datasets.is_empty() {
        return Err(IoError::Unsupported("open_mfdataset: no files".into()).into());
    }
    let refs: Vec<&Dataset> = datasets.iter().collect();
    let dataset = match &opts.combine {
        Combine::ByCoords => crate::combine_by_coords(&refs, &opts.concat)?,
        Combine::Nested(dim) => crate::concat_datasets(&refs, dim, &opts.concat)?,
    };
    Ok(Opened { dataset, warnings })
}

/// Return the paths matching a shell pattern, sorted, such as `data/air_*.nc` or
/// `runs/*/out_[0-9].nc`, with `**` for any depth.
///
/// # Errors
/// [`IoError::Backend`] for an invalid pattern or a directory that cannot be read.
pub fn glob(pattern: &str) -> Result<Vec<std::path::PathBuf>, Error> {
    let bad = |message: String| IoError::Backend {
        backend: "glob",
        message,
    };
    let mut out = glob::glob(pattern)
        .map_err(|e| bad(format!("{pattern}: {e}")))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| bad(e.to_string()))?;
    out.sort();
    Ok(out)
}
