//! LZ4 blocks in pure Rust (`lz4_flex`), behind the `lz4` feature, and the `LZ4` framing of
//! numcodecs, which is a little-endian `u32` with the decoded size followed by one block.
//! Without the feature, every function except [`available`] returns [`Error::Unsupported`].

use crate::Error;

#[cfg(not(feature = "lz4"))]
fn unsupported() -> Error {
    Error::Unsupported("LZ4 (enable the `lz4` feature)".into())
}

/// Decode one LZ4 block that decodes to exactly `want` bytes.
///
/// # Errors
/// [`Error::Corrupt`] for malformed input or for another size, and [`Error::Unsupported`] without
/// the `lz4` feature.
pub fn block_decompress(src: &[u8], want: usize) -> Result<Vec<u8>, Error> {
    #[cfg(feature = "lz4")]
    {
        let mut buf = vec![0u8; want];
        let got = lz4_flex::block::decompress_into(src, &mut buf)
            .map_err(|e| Error::Corrupt(format!("lz4: {e}")))?;
        if got != want {
            return Err(Error::Corrupt("lz4: wrong size".into()));
        }
        Ok(buf)
    }
    #[cfg(not(feature = "lz4"))]
    {
        let _ = (src, want);
        Err(unsupported())
    }
}

/// Encode `data` as one LZ4 block.
///
/// # Errors
/// [`Error::Unsupported`] without the `lz4` feature.
pub fn block_compress(data: &[u8]) -> Result<Vec<u8>, Error> {
    #[cfg(feature = "lz4")]
    {
        Ok(lz4_flex::block::compress(data))
    }
    #[cfg(not(feature = "lz4"))]
    {
        let _ = data;
        Err(unsupported())
    }
}

/// Decode the `LZ4` framing of numcodecs, the decoded size followed by one block, into at most
/// `limit` bytes.
///
/// # Errors
/// As for [`block_decompress`], and [`Error::TooLarge`] beyond `limit`.
pub fn numcodecs_decompress(src: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    let n = usize::try_from(crate::bits::le32(src, 0, "lz4")?)
        .map_err(|_| Error::TooLarge("lz4".into()))?;
    if n > limit {
        return Err(Error::TooLarge("lz4".into()));
    }
    block_decompress(src.get(4..).unwrap_or_default(), n)
}

/// Encode `data` in the `LZ4` framing of numcodecs.
///
/// # Errors
/// [`Error::TooLarge`] beyond 4 GiB, and [`Error::Unsupported`] without the `lz4` feature.
pub fn numcodecs_compress(data: &[u8]) -> Result<Vec<u8>, Error> {
    let n = u32::try_from(data.len()).map_err(|_| Error::TooLarge("lz4".into()))?;
    let block = block_compress(data)?;
    let mut out = Vec::with_capacity(block.len().saturating_add(4));
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&block);
    Ok(out)
}

/// Whether the `lz4` feature is enabled.
#[must_use]
pub const fn available() -> bool {
    cfg!(feature = "lz4")
}

#[cfg(all(test, feature = "lz4"))]
mod tests {
    use super::*;

    #[test]
    fn numcodecs_framing_round_trips() {
        let data: Vec<u8> = (0..9000u32).map(|i| (i % 7) as u8).collect();
        let c = numcodecs_compress(&data).unwrap();
        assert_eq!(numcodecs_decompress(&c, data.len()).unwrap(), data);
        assert!(numcodecs_decompress(&c, 10).is_err());
    }
}
