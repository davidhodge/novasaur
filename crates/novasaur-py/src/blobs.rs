//! Number arrays of a packet, as `streams.pack_array` writes them.
//!
//! An array is a length-prefixed Pcodec chunk, or a zero length if it is empty.
//! Readers check every length, so a damaged packet gives an error and not a crash.

use crate::numbers::{pco_compress_typed, pco_decompress_typed};

/// Compression level of `streams.NUMBERS` and `streams.NUMBERS_TIGHT`.
pub const NUMBERS: usize = 10;
pub const NUMBERS_TIGHT: usize = 12;

/// Append ``pack_array(x, level, page_size)``.
pub fn pack_array<T: pco::data_types::Number>(
    out: &mut Vec<u8>,
    x: &[T],
    level: usize,
    page_size: Option<usize>,
) -> Result<(), String> {
    if x.is_empty() {
        out.extend_from_slice(&0u32.to_le_bytes());
        return Ok(());
    }
    let chunk = pco_compress_typed(x, level, page_size)?;
    let size = u32::try_from(chunk.len()).map_err(|_| "Number array too large for a packet".to_string())?;
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&chunk);
    Ok(())
}

/// Bytes of a packet section, read from the front.
pub struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Reader { data, at: 0 }
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.data.len()).ok_or("Truncated packet section")?;
        let out = &self.data[self.at..end];
        self.at = end;
        Ok(out)
    }

    pub fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn blob(&mut self) -> Result<&'a [u8], String> {
        let n = self.u32()? as usize;
        self.take(n)
    }

    /// ``unpack_array(r, dtype)`` of a given length.
    pub fn array<T: pco::data_types::Number>(&mut self, len: usize) -> Result<Vec<T>, String> {
        let x = decode_array::<T>(self.blob()?)?;
        if x.len() != len {
            return Err(format!("Packet array has {} values instead of {len}", x.len()));
        }
        Ok(x)
    }

    pub fn finished(&self) -> Result<(), String> {
        if self.at != self.data.len() {
            return Err("Unexpected trailing bytes in a packet section".into());
        }
        Ok(())
    }
}

/// The values of one blob without its length prefix.
pub fn decode_array<T: pco::data_types::Number>(blob: &[u8]) -> Result<Vec<T>, String> {
    if blob.is_empty() {
        return Ok(Vec::new());
    }
    pco_decompress_typed::<T>(blob)
}

/// The values of one blob that must hold ``len`` of them.
pub fn decode_exact<T: pco::data_types::Number>(blob: &[u8], len: usize) -> Result<Vec<T>, String> {
    let x = decode_array::<T>(blob)?;
    if x.len() != len {
        return Err(format!("Packet array has {} values instead of {len}", x.len()));
    }
    Ok(x)
}

/// Level of `streams.ZSTD_TIGHT`.
pub const ZSTD_TIGHT: i32 = 19;

/// ``streams.pack_smaller`` of 16-bit words: Pcodec or byte-shuffled Zstandard, whichever is smaller.
pub fn pack_smaller_u16(out: &mut Vec<u8>, x: &[u16]) -> Result<(), String> {
    if x.is_empty() {
        out.push(b'0');
        return Ok(());
    }
    let mut plain = Vec::with_capacity(2 * x.len());
    plain.extend(x.iter().map(|v| *v as u8));
    plain.extend(x.iter().map(|v| (v >> 8) as u8));
    let frame = crate::pages::zstd_compress(&plain, ZSTD_TIGHT)?;
    let mut shuffled = vec![b'z'];
    shuffled.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    shuffled.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    shuffled.extend_from_slice(&frame);
    let mut numbers = vec![b'p'];
    pack_array(&mut numbers, x, NUMBERS, None)?;
    out.extend_from_slice(if numbers.len() < shuffled.len() { &numbers } else { &shuffled });
    Ok(())
}

impl<'a> Reader<'a> {
    /// ``streams.unpack_smaller(r, "u2")`` of a given length.
    pub fn smaller_u16(&mut self, len: usize) -> Result<Vec<u16>, String> {
        let x = match self.take(1)?[0] {
            b'0' => Vec::new(),
            b'p' => decode_array::<u16>(self.blob()?)?,
            b'z' => {
                let size = self.u32()? as usize;
                // The size is known before anything is allocated.
                if size != 2 * len {
                    return Err("Damaged shuffled array".into());
                }
                let data = crate::pages::zstd_decompress_exact(self.blob()?, size)?;
                if data.len() != size {
                    return Err("Damaged shuffled array".into());
                }
                let half = size / 2;
                (0..half).map(|i| data[i] as u16 | (data[half + i] as u16) << 8).collect()
            }
            _ => return Err("Unknown array kind".into()),
        };
        if x.len() != len {
            return Err(format!("Packet array has {} values instead of {len}", x.len()));
        }
        Ok(x)
    }

    /// Bytes read so far.
    pub fn position(&self) -> usize {
        self.at
    }
}

/// The bytes of a Python buffer, such as a view of the packet, without a copy.
pub fn buffer_bytes<'a>(buf: &'a pyo3::buffer::PyBuffer<u8>) -> pyo3::PyResult<&'a [u8]> {
    if !buf.is_c_contiguous() || buf.item_size() != 1 {
        return Err(pyo3::exceptions::PyValueError::new_err("Expected a contiguous byte buffer"));
    }
    // SAFETY: as `with_typed_slice_pco`: a contiguous buffer of `len_bytes` bytes, which
    // Python keeps exported, and a BytesIO keeps unchanged, as long as `buf` lives.
    Ok(unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.len_bytes()) })
}
