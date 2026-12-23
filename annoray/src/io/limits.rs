//! The [`ReadLimits`] type: ceilings on the memory that a file may make a reader allocate, for
//! files from untrusted sources.

use std::sync::Arc;

use crate::io::{RawData, RawDataset};
use crate::lazy::LazySource;
use crate::{CoreError, DType, Owned, Result as CoreResult, TypedArray};

/// Ceilings on the memory that opening and reading a file may allocate.
/// They are checked against the metadata of the file before any values are read, and on every read
/// after that.
/// `None` means no limit.
/// The default sets no limit, and [`untrusted`](Self::untrusted) suits files from users or the
/// network.
///
/// Sizes are those of the values in memory, as declared by the file in its shapes and types.
/// A small file therefore cannot claim large arrays, or large chunks into which a compressed file
/// can expand, and have them allocated.
/// A breach is reported as [`CoreError::Limit`].
///
/// ```
/// use annoray::io::{OpenOptions, ReadLimits};
///
/// let opts = OpenOptions::default().limits(ReadLimits::untrusted().max_total_bytes(64 << 20));
/// assert_eq!(opts.limits.max_rank, Some(32));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ReadLimits {
    /// The largest number of bytes that one read may produce.
    /// A read is a variable read whole, a slice of a lazy variable, or one stored chunk, which is
    /// decoded to serve any read that touches it.
    pub max_read_bytes: Option<u64>,
    /// The largest number of bytes of values that all variables of the file may declare together.
    pub max_total_bytes: Option<u64>,
    /// The largest number of values that one variable may have.
    pub max_elements: Option<u64>,
    /// The largest number of dimensions that one variable may have.
    pub max_rank: Option<usize>,
    /// The largest number of variables in the file, across all groups.
    pub max_variables: Option<usize>,
    /// The largest number of attributes of one variable or group.
    pub max_attributes: Option<usize>,
}

impl ReadLimits {
    /// Return limits for files from untrusted sources.
    /// They permit reads of at most 256 MiB, 1 GiB of values in all, 2²⁸ values per variable, 32
    /// dimensions (the maximum of HDF5), 10,000 variables, and 10,000 attributes per variable or
    /// group.
    #[must_use]
    pub const fn untrusted() -> Self {
        Self {
            max_read_bytes: Some(256 << 20),
            max_total_bytes: Some(1 << 30),
            max_elements: Some(1 << 28),
            max_rank: Some(32),
            max_variables: Some(10_000),
            max_attributes: Some(10_000),
        }
    }

    /// Set [`max_read_bytes`](Self::max_read_bytes).
    #[must_use]
    pub const fn max_read_bytes(mut self, n: u64) -> Self {
        self.max_read_bytes = Some(n);
        self
    }

    /// Set [`max_total_bytes`](Self::max_total_bytes).
    #[must_use]
    pub const fn max_total_bytes(mut self, n: u64) -> Self {
        self.max_total_bytes = Some(n);
        self
    }

    /// Set [`max_elements`](Self::max_elements).
    #[must_use]
    pub const fn max_elements(mut self, n: u64) -> Self {
        self.max_elements = Some(n);
        self
    }

    /// Set [`max_rank`](Self::max_rank).
    #[must_use]
    pub const fn max_rank(mut self, n: usize) -> Self {
        self.max_rank = Some(n);
        self
    }

    /// Set [`max_variables`](Self::max_variables).
    #[must_use]
    pub const fn max_variables(mut self, n: usize) -> Self {
        self.max_variables = Some(n);
        self
    }

    /// Set [`max_attributes`](Self::max_attributes).
    #[must_use]
    pub const fn max_attributes(mut self, n: usize) -> Self {
        self.max_attributes = Some(n);
        self
    }

    /// Return whether no limit is set.
    #[must_use]
    pub fn is_unlimited(&self) -> bool {
        *self == Self::default()
    }

    /// Check the metadata of a file, in every group, against the limits, before any values are
    /// read.
    ///
    /// # Errors
    /// [`CoreError::Limit`] for the first limit breached.
    pub fn check(&self, raw: &RawDataset<'_>) -> CoreResult<()> {
        let mut totals = Totals::default();
        self.check_group(raw, "", &mut totals)
    }

    /// Return `raw` with the reads of every lazy variable held to
    /// [`max_read_bytes`](Self::max_read_bytes).
    #[must_use]
    pub fn wrap(&self, mut raw: RawDataset<'static>) -> RawDataset<'static> {
        if let Some(max) = self.max_read_bytes {
            wrap_group(&mut raw, max);
        }
        raw
    }

    fn check_group(&self, g: &RawDataset<'_>, path: &str, t: &mut Totals) -> CoreResult<()> {
        let at = |name: &str| format!("{path}/{name}");
        exceeds(
            || {
                format!(
                    "attributes of group {:?}",
                    if path.is_empty() { "/" } else { path }
                )
            },
            g.attrs.len() as u64,
            self.max_attributes.map(|n| n as u64),
        )?;
        for (name, v) in &g.vars {
            let shape = v.data.shape();
            exceeds(
                || format!("dimensions of {}", at(name)),
                shape.len() as u64,
                self.max_rank.map(|n| n as u64),
            )?;
            exceeds(
                || format!("attributes of {}", at(name)),
                v.attrs.len() as u64,
                self.max_attributes.map(|n| n as u64),
            )?;
            let size = memory_size(v.data.dtype());
            let elements = product(shape);
            exceeds(
                || format!("values of {}", at(name)),
                elements,
                self.max_elements,
            )?;
            let bytes = elements.saturating_mul(size);
            if let Some(chunks) = &v.storage.chunks {
                exceeds(
                    || format!("bytes of one chunk of {}", at(name)),
                    product(chunks).saturating_mul(size),
                    self.max_read_bytes,
                )?;
            }
            t.variables = t.variables.saturating_add(1);
            t.bytes = t.bytes.saturating_add(bytes);
            exceeds(
                || "variables in the file".to_owned(),
                t.variables as u64,
                self.max_variables.map(|n| n as u64),
            )?;
            exceeds(
                || "bytes of values in the file".to_owned(),
                t.bytes,
                self.max_total_bytes,
            )?;
        }
        for (name, child) in &g.groups {
            self.check_group(child, &at(name), t)?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct Totals {
    variables: usize,
    bytes: u64,
}

fn exceeds(what: impl FnOnce() -> String, found: u64, limit: Option<u64>) -> CoreResult<()> {
    match limit {
        Some(limit) if found > limit => Err(CoreError::Limit {
            what: what(),
            found,
            limit,
        }),
        _ => Ok(()),
    }
}

/// Return the number of values of a shape, saturating, because a shape too large to count is too
/// large.
fn product(shape: &[usize]) -> u64 {
    shape.iter().fold(1u64, |a, &n| a.saturating_mul(n as u64))
}

/// Return the bytes per value in memory; for text, the size of the string itself, not of its
/// characters.
fn memory_size(d: DType) -> u64 {
    use std::mem::size_of;
    let n = match d {
        DType::I8 | DType::U8 | DType::Bool => 1,
        DType::I16 | DType::U16 => 2,
        DType::I32 | DType::U32 | DType::F32 => 4,
        DType::Str => size_of::<String>(),
        DType::CfDate => size_of::<crate::CfDate>(),
        DType::C128 => 16,
        _ => 8,
    };
    n as u64
}

fn wrap_group(g: &mut RawDataset<'static>, max: u64) {
    for v in g.vars.values_mut() {
        if let RawData::Lazy(src) = &v.data {
            v.data = RawData::Lazy(Arc::new(Limited {
                inner: src.clone(),
                max,
            }));
        }
    }
    for child in g.groups.values_mut() {
        wrap_group(child, max);
    }
}

/// A lazy source whose reads are held to `max` bytes.
#[derive(Debug)]
struct Limited {
    inner: Arc<dyn LazySource>,
    max: u64,
}

impl LazySource for Limited {
    fn dtype(&self) -> DType {
        self.inner.dtype()
    }
    fn shape(&self) -> &[usize] {
        self.inner.shape()
    }
    fn read_slice(&self, start: &[usize], count: &[usize]) -> CoreResult<TypedArray<Owned>> {
        exceeds(
            || "bytes of one read".to_owned(),
            product(count).saturating_mul(memory_size(self.dtype())),
            Some(self.max),
        )?;
        self.inner.read_slice(start, count)
    }
    fn chunking(&self, axis: usize) -> Option<(usize, usize)> {
        self.inner.chunking(axis)
    }
}
