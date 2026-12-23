//! The bytes of a file, memory-mapped or held in memory.

use std::ops::Deref;
use std::path::Path;

use crate::{Error, Result};

/// The bytes of a file, memory-mapped (the default for reading) or held in memory.
///
/// Memory mapping makes opening a large file cheap: the operating system pages in only the pages
/// actually touched, which are the headers and the datasets or slices that are read.
#[derive(Debug)]
pub enum FileBytes {
    /// Bytes held in memory.
    Owned(Vec<u8>),
    /// A read-only memory map.
    Mapped(memmap2::Mmap),
}

impl Deref for FileBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            Self::Mapped(m) => m,
        }
    }
}

impl FileBytes {
    /// Ask the operating system to page in `[offset, offset + len)` of a memory-mapped file ahead
    /// of a large read, in one call rather than one fault per page.
    /// On Linux the advice is `MADV_POPULATE_READ`, and on other Unix systems it is
    /// `MADV_WILLNEED`.
    /// The call is best effort, and errors are ignored.
    pub(crate) fn prefetch(&self, offset: usize, len: usize) {
        #[cfg(unix)]
        if let Self::Mapped(m) = self {
            #[cfg(target_os = "linux")]
            let advice = memmap2::Advice::PopulateRead;
            #[cfg(not(target_os = "linux"))]
            let advice = memmap2::Advice::WillNeed;
            let _ = m.advise_range(advice, offset, len);
        }
        #[cfg(not(unix))]
        let _ = (offset, len);
    }
}

impl AsRef<[u8]> for FileBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

fn io_err(path: &Path, e: &std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

/// Memory-map a file for reading.
///
/// The file must not be truncated or modified by another process while it is mapped, because the
/// operating system may then deliver `SIGBUS` or expose the changed bytes.
/// [`read_file`] avoids this requirement.
///
/// # Errors
/// [`Error::Io`] if the file cannot be opened or mapped.
pub fn map_file(path: &Path) -> Result<FileBytes> {
    let file = std::fs::File::open(path).map_err(|e| io_err(path, &e))?;
    let len = file.metadata().map_err(|e| io_err(path, &e))?.len();
    if len == 0 {
        // Some platforms refuse to map empty files.
        return Ok(FileBytes::Owned(Vec::new()));
    }
    // SAFETY: the map is read-only and outlives every slice taken from it (they borrow from
    // `FileBytes`). The remaining hazard — another process truncating or rewriting the file while
    // it is mapped — is outside Rust's control and documented above; `read_file` avoids it.
    #[allow(unsafe_code)]
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| io_err(path, &e))?;
    Ok(FileBytes::Mapped(map))
}

/// Read a whole file into memory, without memory mapping.
///
/// # Errors
/// [`Error::Io`] if the file cannot be read.
pub fn read_file(path: &Path) -> Result<FileBytes> {
    std::fs::read(path)
        .map(FileBytes::Owned)
        .map_err(|e| io_err(path, &e))
}
