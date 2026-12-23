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
