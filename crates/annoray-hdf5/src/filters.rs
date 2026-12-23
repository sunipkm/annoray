//! The chunk filters.
//!
//! The decoder supports deflate, shuffle, Fletcher-32, SZIP, N-bit, scale-offset, LZF, bzip2, Blosc
//! (BloscLZ, LZ4, zlib and Zstandard), Blosc2, ZFP, SZ, SZ3 and Bitshuffle.
//! With the `zstd` and `lz4` features, it also supports Zstandard and LZ4 on their own and inside
//! Blosc and Bitshuffle.
//! The encoder, used by the writer, supports deflate, shuffle, Fletcher-32, Zstandard, LZ4 and
//! Blosc.

use crate::Error;

use crate::bad;
use crate::format::Filter;

pub(crate) const DEFLATE: u16 = 1;
pub(crate) const SHUFFLE: u16 = 2;
pub(crate) const FLETCHER32: u16 = 3;
pub(crate) const SZIP: u16 = 4;
pub(crate) const NBIT: u16 = 5;
pub(crate) const SCALEOFFSET: u16 = 6;
pub(crate) const BZIP2: u16 = 307;
pub(crate) const BLOSC: u16 = 32001;
pub(crate) const BLOSC2: u16 = 32026;
pub(crate) const ZFP: u16 = 32013;
pub(crate) const SZ3: u16 = 32024;
pub(crate) const SZ: u16 = 32017;
pub(crate) const BITSHUFFLE: u16 = 32008;
pub(crate) const LZF: u16 = 32000;
pub(crate) const LZ4: u16 = 32004;
pub(crate) const ZSTD: u16 = 32015;

/// Undo the filter pipeline on one chunk.
/// A set bit `i` of `mask` marks filter `i` as skipped.
/// The size `expected` bounds the decompressed sizes, so that a corrupt chunk cannot exhaust
/// memory.
pub(crate) fn decode(
    pipeline: &[Filter],
    mask: u32,
    mut data: Vec<u8>,
    expected: usize,
) -> Result<Vec<u8>, Error> {
    for (i, f) in pipeline.iter().enumerate().rev() {
        if i < 32 && mask & (1u32 << i) != 0 {
            continue;
        }
        data = match f.id {
            DEFLATE => annoray_codecs::zlib::zlib_decompress(&data, expected)?,
            SHUFFLE => {
                let size = f
                    .client
                    .first()
                    .copied()
                    .map_or(1, |s| usize::try_from(s).unwrap_or(1));
                unshuffle(&data, size)
            }
            FLETCHER32 => {
                let n = data
                    .len()
                    .checked_sub(4)
                    .ok_or_else(|| bad("fletcher32: chunk too short"))?;
                let stored: [u8; 4] = data
                    .get(n..)
                    .and_then(|s| s.try_into().ok())
                    .ok_or_else(|| bad("fletcher32"))?;
                let sum = fletcher32(data.get(..n).unwrap_or_default());
                // Some HDF5 versions wrote the checksum byte-swapped; accept both, as the library does.
                if sum != u32::from_le_bytes(stored) && sum != u32::from_be_bytes(stored) {
                    return Err(bad("fletcher32 checksum mismatch (corrupt chunk)"));
                }
                data.truncate(n);
                data
            }
            LZF => lzf_decompress(&data, expected)?,
            NBIT => crate::codecs::nbit::decompress(&data, &f.client, expected)?,
            SCALEOFFSET => crate::codecs::scaleoffset::decompress(&data, &f.client, expected)?,
            BZIP2 => annoray_codecs::bzip2::decompress(&data, expected)?,
            BLOSC => annoray_codecs::blosc::decompress(&data, expected)?,
            BLOSC2 => annoray_codecs::blosc2::decompress_frame(&data, expected)?.0,
            ZFP => zfp(&data, &f.client, expected)?,
            SZ3 => sz3(data, &f.client, expected)?,
            SZ => sz2(&data, &f.client, expected)?,
            BITSHUFFLE => crate::codecs::bitshuffle::decompress(&data, &f.client, expected)?,
            ZSTD => annoray_codecs::zstd::decompress(&data, expected)?,
            LZ4 => lz4_decompress(&data, expected)?,
            SZIP => crate::codecs::szip::decompress(&data, &f.client, expected)?,
            id => return Err(Error::Unsupported(format!("HDF5 filter {id}"))),
        };
    }
    Ok(data)
}

/// Apply the filter pipeline of a dataset to one chunk, every filter in order, as the inverse of
/// [`decode`].
/// The size `esize` is the number of bytes per element.
///
/// # Errors
/// [`Error::Unsupported`] for filters that this crate cannot encode: Blosc with BloscLZ, bzip2,
/// LZF, N-bit, scale-offset, SZIP, Blosc2, ZFP, SZ, SZ3, Bitshuffle, Zstandard without the `zstd`
/// feature, and unknown plugins.
pub(crate) fn encode(
    pipeline: &[Filter],
    mut data: Vec<u8>,
    esize: usize,
) -> Result<Vec<u8>, Error> {
    for f in pipeline {
        let c = |i: usize| f.client.get(i).copied();
        data = match f.id {
            DEFLATE => {
                let level = c(0).and_then(|v| u8::try_from(v).ok()).unwrap_or(6).min(9);
                annoray_codecs::zlib::zlib_compress(&data, level)
            }
            SHUFFLE => shuffle(
                &data,
                c(0).and_then(|v| usize::try_from(v).ok()).unwrap_or(esize),
            ),
            FLETCHER32 => {
                let sum = fletcher32(&data);
                data.extend_from_slice(&sum.to_le_bytes());
                data
            }
            LZ4 => lz4_compress(&data)?,
            ZSTD if annoray_codecs::zstd::available() => annoray_codecs::zstd::compress(&data),
            BLOSC => {
                use crate::{BloscCodec, BloscShuffle};
                let codec = match c(6) {
                    Some(1) => BloscCodec::Lz4,
                    Some(2) => BloscCodec::Lz4Hc,
                    Some(4) => BloscCodec::Zlib,
                    Some(5) => BloscCodec::Zstd,
                    other => {
                        return Err(Error::Unsupported(format!(
                            "writing Blosc chunks with compressor {other:?}"
                        )));
                    }
                };
                let shuffle = match c(5) {
                    Some(1) => BloscShuffle::Byte,
                    Some(2) => BloscShuffle::Bit,
                    _ => BloscShuffle::None,
                };
                let typesize = c(2).and_then(|v| usize::try_from(v).ok()).unwrap_or(esize);
                let level = c(4).and_then(|v| u8::try_from(v).ok()).unwrap_or(5);
                annoray_codecs::blosc::compress(&data, typesize, codec, level, shuffle)?
            }
            id => {
                return Err(Error::Unsupported(format!(
                    "writing chunks through HDF5 filter {id}"
                )));
            }
        };
    }
    Ok(data)
}

/// Decode a chunk of the H5Z-ZFP filter.
/// The client data are a version word followed by the ZFP header (field and mode) as 32-bit words,
/// and the chunk is the bare ZFP stream.
fn zfp(data: &[u8], client: &[u32], limit: usize) -> Result<Vec<u8>, Error> {
    let header: Vec<u8> = client
        .get(1..)
        .ok_or_else(|| bad("zfp: no header in the filter's parameters"))?
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let h = annoray_codecs::zfp::read_header(&header)?;
    Ok(annoray_codecs::zfp::decompress(data, &h, limit)?)
}

/// Decode a chunk of the HDF5 SZ3 filter.
/// The client data are the rank, the SZ data type and the extents of the chunk.
/// Chunks of fewer than 20 values are stored uncompressed.
fn sz3(data: Vec<u8>, client: &[u32], limit: usize) -> Result<Vec<u8>, Error> {
    let c = |i: usize| -> Result<u64, Error> {
        client
            .get(i)
            .copied()
            .map(u64::from)
            .ok_or_else(|| bad("sz3: missing filter parameters"))
    };
    let rank = c(0)?;
    let dtype = c(1)?;
    let n = if rank == 1 {
        (c(2)? << 32) | c(3)?
    } else {
        (2..2usize.saturating_add(usize::try_from(rank.min(5)).unwrap_or(5)))
            .map(c)
            .try_fold(1u64, |a, d| d.map(|d| a.saturating_mul(d)))?
    };
    if n < 20 {
        return Ok(data);
    }
    Ok(match dtype {
        0 => annoray_codecs::sz3::decompress::<f32>(&data, limit)?,
        1 => annoray_codecs::sz3::decompress::<f64>(&data, limit)?,
        t => {
            return Err(Error::Unsupported(format!(
                "SZ3 chunks of integer data (type {t})"
            )));
        }
    })
}

/// Decode a chunk of the HDF5 SZ (SZ 2) filter.
/// The client data are the rank, the SZ data type and the extents of the chunk, fastest first, with
/// a single dimension written as two words.
fn sz2(data: &[u8], client: &[u32], limit: usize) -> Result<Vec<u8>, Error> {
    let c = |i: usize| -> Result<usize, Error> {
        client
            .get(i)
            .copied()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| bad("sz: missing filter parameters"))
    };
    let rank = c(0)?;
    let dtype = c(1)?;
    let mut dims: Vec<usize> = if rank == 1 {
        let hi = u64::try_from(c(2)?).unwrap_or(0);
        let lo = u64::try_from(c(3)?).unwrap_or(0);
        vec![usize::try_from((hi << 32) | lo).map_err(|_| bad("sz: extent"))?]
    } else {
        (0..rank.min(5))
            .map(|k| c(k.saturating_add(2)))
            .collect::<Result<_, _>>()?
    };
    // Fastest first in the parameters; slowest first for the decoder.
    dims.reverse();
    Ok(match dtype {
        0 => annoray_codecs::sz2::decompress::<f32>(data, &dims, limit)?,
        1 => annoray_codecs::sz2::decompress::<f64>(data, &dims, limit)?,
        t => {
            return Err(Error::Unsupported(format!(
                "SZ chunks of integer data (type {t})"
            )));
        }
    })
}

/// Decode LZF (liblzf, as h5py writes it), producing at most `limit` bytes.
pub(crate) fn lzf_decompress(input: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    let corrupt = || bad("lzf: corrupt chunk");
    let mut out: Vec<u8> = Vec::with_capacity(limit);
    let mut ip = 0usize;
    let next = |ip: &mut usize| -> Result<u8, Error> {
        let b = input.get(*ip).copied().ok_or_else(corrupt)?;
        *ip = ip.checked_add(1).ok_or_else(corrupt)?;
        Ok(b)
    };
    while ip < input.len() {
        let ctrl = usize::from(next(&mut ip)?);
        if ctrl < 32 {
            // A run of ctrl + 1 literal bytes.
            let end = ip.checked_add(ctrl + 1).ok_or_else(corrupt)?;
            let lit = input.get(ip..end).ok_or_else(corrupt)?;
            out.extend_from_slice(lit);
            ip = end;
        } else {
            // A back-reference of len + 2 bytes.
            let mut len = ctrl >> 5;
            if len == 7 {
                len = len
                    .checked_add(usize::from(next(&mut ip)?))
                    .ok_or_else(corrupt)?;
            }
            let back = ((ctrl & 0x1f) << 8)
                .checked_add(usize::from(next(&mut ip)?))
                .and_then(|b| b.checked_add(1))
                .ok_or_else(corrupt)?;
            let mut from = out.len().checked_sub(back).ok_or_else(corrupt)?;
            for _ in 0..len.checked_add(2).ok_or_else(corrupt)? {
                let b = out.get(from).copied().ok_or_else(corrupt)?;
                out.push(b);
                from = from.checked_add(1).ok_or_else(corrupt)?;
            }
        }
        if out.len() > limit {
            return Err(bad("lzf: chunk larger than expected"));
        }
    }
    Ok(out)
}

/// Decode the chunk format of the HDF5 LZ4 filter.
/// The chunk holds the original size (8 bytes) and the block size (4 bytes), big-endian, followed
/// by the blocks.
/// Each block is a 4-byte compressed size and LZ4 block data, stored uncompressed when that size
/// equals the size of the block.
pub(crate) fn lz4_decompress(input: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    let corrupt = || bad("lz4: corrupt chunk");
    let be = |at: usize, n: usize| -> Result<u64, Error> {
        let b = input
            .get(at..at.checked_add(n).ok_or_else(corrupt)?)
            .ok_or_else(corrupt)?;
        Ok(b.iter().fold(0u64, |acc, x| (acc << 8) | u64::from(*x)))
    };
    let total = usize::try_from(be(0, 8)?).map_err(|_| corrupt())?;
    let block = usize::try_from(be(8, 4)?).map_err(|_| corrupt())?;
    if total > limit || (block == 0 && total > 0) {
        return Err(corrupt());
    }
    let mut out = Vec::with_capacity(total);
    let mut ip = 12usize;
    while out.len() < total {
        let want = block.min(total.saturating_sub(out.len()));
        let size = usize::try_from(be(ip, 4)?).map_err(|_| corrupt())?;
        ip = ip.checked_add(4).ok_or_else(corrupt)?;
        let end = ip.checked_add(size).ok_or_else(corrupt)?;
        let data = input.get(ip..end).ok_or_else(corrupt)?;
        if size == want {
            out.extend_from_slice(data);
        } else {
            out.extend(annoray_codecs::lz4::block_decompress(data, want)?);
        }
        ip = end;
    }
    Ok(out)
}

/// Encode the chunk format of the HDF5 LZ4 filter as one block, stored uncompressed if LZ4 does
/// not shrink it.
pub(crate) fn lz4_compress(data: &[u8]) -> Result<Vec<u8>, Error> {
    let n = u32::try_from(data.len()).map_err(|_| bad("lz4: chunk too large"))?;
    let c = annoray_codecs::lz4::block_compress(data)?;
    let body: &[u8] = if c.len() < data.len() { &c } else { data };
    let mut out = Vec::with_capacity(body.len().saturating_add(16));
    out.extend_from_slice(&(data.len() as u64).to_be_bytes());
    out.extend_from_slice(&n.to_be_bytes());
    out.extend_from_slice(
        &u32::try_from(body.len())
            .map_err(|_| bad("lz4: chunk too large"))?
            .to_be_bytes(),
    );
    out.extend_from_slice(body);
    Ok(out)
}

pub(crate) use annoray_codecs::shuffle::{shuffle, unshuffle};

/// The Fletcher-32 checksum of HDF5 (`H5_checksum_fletcher32`), stored after the data.
/// The writer stores it little-endian, and the reader accepts either byte order, as the HDF5
/// library does.
pub(crate) fn fletcher32(data: &[u8]) -> u32 {
    let (mut sum1, mut sum2) = (0u32, 0u32);
    let mut words = data.chunks(2);
    let mut remaining = data.len() / 2;
    while remaining > 0 {
        let tlen = remaining.min(360);
        remaining = remaining.saturating_sub(tlen);
        for _ in 0..tlen {
            let w = words.next().unwrap_or_default();
            let v = (u32::from(w.first().copied().unwrap_or(0)) << 8)
                | u32::from(w.get(1).copied().unwrap_or(0));
            sum1 = sum1.wrapping_add(v);
            sum2 = sum2.wrapping_add(sum1);
        }
        sum1 = (sum1 & 0xffff).wrapping_add(sum1 >> 16);
        sum2 = (sum2 & 0xffff).wrapping_add(sum2 >> 16);
    }
    if data.len() % 2 == 1 {
        let last = data.last().copied().unwrap_or(0);
        sum1 = sum1.wrapping_add(u32::from(last) << 8);
        sum2 = sum2.wrapping_add(sum1);
        sum1 = (sum1 & 0xffff).wrapping_add(sum1 >> 16);
        sum2 = (sum2 & 0xffff).wrapping_add(sum2 >> 16);
    }
    sum1 = (sum1 & 0xffff).wrapping_add(sum1 >> 16);
    sum2 = (sum2 & 0xffff).wrapping_add(sum2 >> 16);
    (sum2 << 16) | sum1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lzf_decodes_literals_and_back_references() {
        // "abcabcabcd": 3 literals, a back-reference of 6 bytes at distance 3, 1 literal.
        let enc = [2, b'a', b'b', b'c', 4 << 5, 2, 0, b'd'];
        assert_eq!(lzf_decompress(&enc, 100).unwrap(), b"abcabcabcd");
        assert!(lzf_decompress(&enc, 5).is_err(), "the size limit holds");
        assert!(
            lzf_decompress(&[1 << 5, 9], 100).is_err(),
            "reference before the start"
        );
        assert!(
            lzf_decompress(&[5, b'a'], 100).is_err(),
            "truncated literal run"
        );
    }

    #[cfg(feature = "lz4")]
    #[test]
    fn lz4_round_trips_through_the_hdf5_framing() {
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 7) as u8).collect();
        let mut framed = Vec::new();
        framed.extend_from_slice(&(data.len() as u64).to_be_bytes());
        framed.extend_from_slice(&4096u32.to_be_bytes());
        for block in data.chunks(4096) {
            let c = annoray_codecs::lz4::block_compress(block).unwrap();
            framed.extend_from_slice(&(c.len() as u32).to_be_bytes());
            framed.extend_from_slice(&c);
        }
        assert_eq!(lz4_decompress(&framed, data.len()).unwrap(), data);
        assert!(lz4_decompress(&framed, 10).is_err());
    }
}
