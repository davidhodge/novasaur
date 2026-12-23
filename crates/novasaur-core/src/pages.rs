//! Parquet pages: header parser, dictionary index splitter, and exact replay of page frames.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};

use parquet::basic::Compression;
use rayon::prelude::*;

use crate::error::{NovasaurError, Result};

// ---------------------------------------------------------------------------
// 1. Binary Framing Helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn write_u32(dst: &mut Vec<u8>, v: u32) {
    dst.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn read_u32(src: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > src.len() {
        return Err(NovasaurError::InvalidPacket("unexpected EOF reading u32".into()));
    }
    let v = u32::from_le_bytes(src[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

#[inline]
pub fn write_blob(dst: &mut Vec<u8>, data: &[u8]) {
    write_u32(dst, data.len() as u32);
    dst.extend_from_slice(data);
}

#[inline]
pub fn read_blob<'a>(src: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let len = read_u32(src, pos)? as usize;
    if *pos + len > src.len() {
        return Err(NovasaurError::InvalidPacket("unexpected EOF reading blob".into()));
    }
    let slice = &src[*pos..*pos + len];
    *pos += len;
    Ok(slice)
}

// ---------------------------------------------------------------------------
// 2. Exact Thrift Compact Protocol PageHeader Walker
//    Immune to the `num_values = 1792..1855` `0x1c` LEB128 byte collision!
// ---------------------------------------------------------------------------

pub const PAGE_TYPE_DATA_PAGE: i32 = 0;
pub const PAGE_TYPE_DICTIONARY_PAGE: i32 = 2;
pub const PAGE_TYPE_DATA_PAGE_V2: i32 = 3;

pub const ENCODING_PLAIN: i32 = 0;
pub const ENCODING_PLAIN_DICTIONARY: i32 = 2;
pub const ENCODING_RLE_DICTIONARY: i32 = 8;

#[derive(Debug, Clone, Default)]
pub struct ThriftDataPageHeader {
    pub num_values: i32,
    pub encoding: i32,
    pub definition_level_encoding: i32,
    pub repetition_level_encoding: i32,
}

#[derive(Debug, Clone, Default)]
pub struct ThriftDictionaryPageHeader {
    pub num_values: i32,
    pub encoding: i32,
    pub is_sorted: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct ThriftDataPageHeaderV2 {
    pub num_values: i32,
    pub num_nulls: i32,
    pub num_rows: i32,
    pub encoding: i32,
    pub definition_levels_byte_length: i32,
    pub repetition_levels_byte_length: i32,
    pub is_compressed: bool,
}

impl Default for ThriftDataPageHeaderV2 {
    fn default() -> Self {
        Self {
            num_values: 0,
            num_nulls: 0,
            num_rows: 0,
            encoding: 0,
            definition_levels_byte_length: 0,
            repetition_levels_byte_length: 0,
            is_compressed: true, // Parquet spec default
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ThriftPageHeader {
    pub page_type: i32,
    pub uncompressed_page_size: i32,
    pub compressed_page_size: i32,
    pub crc: Option<i32>,
    pub data_page_header: Option<ThriftDataPageHeader>,
    pub dictionary_page_header: Option<ThriftDictionaryPageHeader>,
    pub data_page_header_v2: Option<ThriftDataPageHeaderV2>,
}

#[inline]
fn read_varint_u64(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err(NovasaurError::Thrift("EOF in varint".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        result |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err(NovasaurError::Thrift("varint overflow".into()));
        }
    }
}

#[inline]
fn read_zigzag_i32(buf: &[u8], pos: &mut usize) -> Result<i32> {
    let u = read_varint_u64(buf, pos)? as u32;
    Ok(((u >> 1) ^ 0u32.wrapping_sub(u & 1)) as i32)
}

#[inline]
fn read_zigzag_i16(buf: &[u8], pos: &mut usize) -> Result<i16> {
    let u = read_varint_u64(buf, pos)? as u16;
    Ok(((u >> 1) ^ 0u16.wrapping_sub(u & 1)) as i16)
}

fn skip_thrift_field(buf: &[u8], pos: &mut usize, type_id: u8) -> Result<()> {
    match type_id {
        1 | 2 => Ok(()), // BOOL_TRUE / BOOL_FALSE (in struct header)
        3 => {
            // BYTE
            if *pos >= buf.len() {
                return Err(NovasaurError::Thrift("EOF skipping byte".into()));
            }
            *pos += 1;
            Ok(())
        }
        4 | 5 | 6 => {
            // I16 / I32 / I64 (varint)
            let _ = read_varint_u64(buf, pos)?;
            Ok(())
        }
        7 => {
            // DOUBLE (8 bytes)
            if *pos + 8 > buf.len() {
                return Err(NovasaurError::Thrift("EOF skipping double".into()));
            }
            *pos += 8;
            Ok(())
        }
        8 => {
            // BINARY
            let len = read_varint_u64(buf, pos)? as usize;
            if *pos + len > buf.len() {
                return Err(NovasaurError::Thrift("EOF skipping binary".into()));
            }
            *pos += len;
            Ok(())
        }
        9 | 10 => {
            // LIST / SET
            if *pos >= buf.len() {
                return Err(NovasaurError::Thrift("EOF skipping list header".into()));
            }
            let h = buf[*pos];
            *pos += 1;
            let elem_type = h & 0x0f;
            let mut size = (h >> 4) as usize;
            if size == 15 {
                size = read_varint_u64(buf, pos)? as usize;
            }
            for _ in 0..size {
                if elem_type == 1 || elem_type == 2 {
                    // Boolean elements inside list/set take 1 byte in TCompactProtocol
                    if *pos >= buf.len() {
                        return Err(NovasaurError::Thrift("EOF skipping bool elem".into()));
                    }
                    *pos += 1;
                } else {
                    skip_thrift_field(buf, pos, elem_type)?;
                }
            }
            Ok(())
        }
        11 => {
            // MAP
            let size = read_varint_u64(buf, pos)? as usize;
            if size > 0 {
                if *pos >= buf.len() {
                    return Err(NovasaurError::Thrift("EOF skipping map types".into()));
                }
                let kv = buf[*pos];
                *pos += 1;
                let kt = (kv >> 4) & 0x0f;
                let vt = kv & 0x0f;
                for _ in 0..size {
                    skip_thrift_field(buf, pos, kt)?;
                    skip_thrift_field(buf, pos, vt)?;
                }
            }
            Ok(())
        }
        12 => {
            // STRUCT
            let mut last_id = 0i16;
            loop {
                if *pos >= buf.len() {
                    return Err(NovasaurError::Thrift("EOF skipping struct".into()));
                }
                let b = buf[*pos];
                *pos += 1;
                if b == 0 {
                    break;
                }
                let delta = (b >> 4) as i16;
                let ft = b & 0x0f;
                let _fid = if delta == 0 { read_zigzag_i16(buf, pos)? } else { last_id + delta };
                last_id = _fid;
                skip_thrift_field(buf, pos, ft)?;
            }
            Ok(())
        }
        other => Err(NovasaurError::Thrift(format!("unknown Thrift compact type id {other}"))),
    }
}

fn parse_data_page_header(buf: &[u8], pos: &mut usize) -> Result<ThriftDataPageHeader> {
    let mut hdr = ThriftDataPageHeader::default();
    let mut last_id = 0i16;
    loop {
        if *pos >= buf.len() {
            return Err(NovasaurError::Thrift("EOF in DataPageHeader".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        if b == 0 {
            break;
        }
        let delta = (b >> 4) as i16;
        let ft = b & 0x0f;
        let fid = if delta == 0 { read_zigzag_i16(buf, pos)? } else { last_id + delta };
        last_id = fid;
        match (fid, ft) {
            (1, 5) => hdr.num_values = read_zigzag_i32(buf, pos)?,
            (2, 5) => hdr.encoding = read_zigzag_i32(buf, pos)?,
            (3, 5) => hdr.definition_level_encoding = read_zigzag_i32(buf, pos)?,
            (4, 5) => hdr.repetition_level_encoding = read_zigzag_i32(buf, pos)?,
            _ => skip_thrift_field(buf, pos, ft)?,
        }
    }
    Ok(hdr)
}

fn parse_dictionary_page_header(buf: &[u8], pos: &mut usize) -> Result<ThriftDictionaryPageHeader> {
    let mut hdr = ThriftDictionaryPageHeader::default();
    let mut last_id = 0i16;
    loop {
        if *pos >= buf.len() {
            return Err(NovasaurError::Thrift("EOF in DictionaryPageHeader".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        if b == 0 {
            break;
        }
        let delta = (b >> 4) as i16;
        let ft = b & 0x0f;
        let fid = if delta == 0 { read_zigzag_i16(buf, pos)? } else { last_id + delta };
        last_id = fid;
        match (fid, ft) {
            (1, 5) => hdr.num_values = read_zigzag_i32(buf, pos)?,
            (2, 5) => hdr.encoding = read_zigzag_i32(buf, pos)?,
            (3, 1) => hdr.is_sorted = Some(true),
            (3, 2) => hdr.is_sorted = Some(false),
            _ => skip_thrift_field(buf, pos, ft)?,
        }
    }
    Ok(hdr)
}

fn parse_data_page_header_v2(buf: &[u8], pos: &mut usize) -> Result<ThriftDataPageHeaderV2> {
    let mut hdr = ThriftDataPageHeaderV2::default();
    let mut last_id = 0i16;
    loop {
        if *pos >= buf.len() {
            return Err(NovasaurError::Thrift("EOF in DataPageHeaderV2".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        if b == 0 {
            break;
        }
        let delta = (b >> 4) as i16;
        let ft = b & 0x0f;
        let fid = if delta == 0 { read_zigzag_i16(buf, pos)? } else { last_id + delta };
        last_id = fid;
        match (fid, ft) {
            (1, 5) => hdr.num_values = read_zigzag_i32(buf, pos)?,
            (2, 5) => hdr.num_nulls = read_zigzag_i32(buf, pos)?,
            (3, 5) => hdr.num_rows = read_zigzag_i32(buf, pos)?,
            (4, 5) => hdr.encoding = read_zigzag_i32(buf, pos)?,
            (5, 5) => hdr.definition_levels_byte_length = read_zigzag_i32(buf, pos)?,
            (6, 5) => hdr.repetition_levels_byte_length = read_zigzag_i32(buf, pos)?,
            (7, 1) => hdr.is_compressed = true,
            (7, 2) => hdr.is_compressed = false,
            _ => skip_thrift_field(buf, pos, ft)?,
        }
    }
    Ok(hdr)
}

/// Parse a Parquet Thrift Compact Protocol `PageHeader` starting at `buf[0]`.
/// Returns `(ThriftPageHeader, header_byte_len)`.
pub fn parse_thrift_page_header(buf: &[u8]) -> Result<(ThriftPageHeader, usize)> {
    let mut pos = 0usize;
    let mut hdr = ThriftPageHeader::default();
    let mut last_id = 0i16;
    loop {
        if pos >= buf.len() {
            return Err(NovasaurError::Thrift("EOF in PageHeader".into()));
        }
        let b = buf[pos];
        pos += 1;
        if b == 0 {
            break;
        }
        let delta = (b >> 4) as i16;
        let ft = b & 0x0f;
        let fid = if delta == 0 { read_zigzag_i16(buf, &mut pos)? } else { last_id + delta };
        last_id = fid;
        match (fid, ft) {
            (1, 5) => hdr.page_type = read_zigzag_i32(buf, &mut pos)?,
            (2, 5) => hdr.uncompressed_page_size = read_zigzag_i32(buf, &mut pos)?,
            (3, 5) => hdr.compressed_page_size = read_zigzag_i32(buf, &mut pos)?,
            (4, 5) => hdr.crc = Some(read_zigzag_i32(buf, &mut pos)?),
            (5, 12) => hdr.data_page_header = Some(parse_data_page_header(buf, &mut pos)?),
            (6, 12) => skip_thrift_field(buf, &mut pos, 12)?,
            (7, 12) => hdr.dictionary_page_header = Some(parse_dictionary_page_header(buf, &mut pos)?),
            (8, 12) => hdr.data_page_header_v2 = Some(parse_data_page_header_v2(buf, &mut pos)?),
            _ => skip_thrift_field(buf, &mut pos, ft)?,
        }
    }
    Ok((hdr, pos))
}

// ---------------------------------------------------------------------------
// 3. RLE / Bit-Packed Hybrid Dictionary Plan, Rebuilder & First-Appearance Dict
// ---------------------------------------------------------------------------

#[inline]
fn write_varint_u64(dst: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        dst.push(b);
        if v == 0 {
            break;
        }
    }
}

/// A single run in a Parquet RLE/bit-packed hybrid index stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RleRun {
    /// `false` = RLE run of `count` repeated values;
    /// `true` = bit-packed run of `count` groups of 8 values.
    pub is_bitpacked: bool,
    pub count: u32,
}

/// Serialized structural plan of a dictionary-encoded page's RLE/bit-packed runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictPlan {
    pub runs: Vec<RleRun>,
}

impl DictPlan {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.runs.len() * 2);
        write_u32(&mut out, self.runs.len() as u32);
        for run in &self.runs {
            let header = ((run.count as u64) << 1) | (run.is_bitpacked as u64);
            write_varint_u64(&mut out, header);
        }
        out
    }

    pub fn from_bytes(src: &[u8]) -> Result<Self> {
        let mut pos = 0usize;
        let n = read_u32(src, &mut pos)? as usize;
        let mut runs = Vec::with_capacity(n);
        for _ in 0..n {
            let h = read_varint_u64(src, &mut pos)?;
            runs.push(RleRun { is_bitpacked: (h & 1) != 0, count: (h >> 1) as u32 });
        }
        Ok(Self { runs })
    }
}

/// Decode `num_values` integers from a Parquet RLE/bit-packed hybrid stream
/// (without the leading `bit_width` byte). Used for counting non-nulls from definition levels.
pub fn decode_rle_hybrid(stream: &[u8], bit_width: usize, num_values: usize) -> Result<Vec<u32>> {
    let mut out = Vec::with_capacity(num_values);
    if num_values == 0 {
        return Ok(out);
    }
    let mut pos = 0usize;
    let byte_width = (bit_width + 7) / 8;
    let mask: u64 = if bit_width == 32 { u32::MAX as u64 } else { (1u64 << bit_width) - 1 };

    while out.len() < num_values {
        let header = read_varint_u64(stream, &mut pos)?;
        if (header & 1) == 0 {
            let count = (header >> 1) as usize;
            if pos + byte_width > stream.len() {
                return Err(NovasaurError::InvalidPacket("EOF in RLE run value".into()));
            }
            let mut val = 0u32;
            for b in 0..byte_width {
                val |= (stream[pos + b] as u32) << (b * 8);
            }
            pos += byte_width;
            let take = count.min(num_values - out.len());
            out.resize(out.len() + take, val);
        } else {
            let groups = (header >> 1) as usize;
            let bytes_needed = groups * bit_width;
            if pos + bytes_needed > stream.len() {
                return Err(NovasaurError::InvalidPacket("EOF in bit-packed run".into()));
            }
            if bit_width == 0 {
                let take = (groups * 8).min(num_values - out.len());
                out.resize(out.len() + take, 0);
            } else {
                for g in 0..groups {
                    let g_slice = &stream[pos + g * bit_width..pos + (g + 1) * bit_width];
                    let mut acc = 0u64;
                    let mut acc_bits = 0usize;
                    let mut bi = 0usize;
                    for _ in 0..8 {
                        while acc_bits < bit_width {
                            acc |= (g_slice[bi] as u64) << acc_bits;
                            bi += 1;
                            acc_bits += 8;
                        }
                        if out.len() < num_values {
                            out.push((acc & mask) as u32);
                        }
                        acc >>= bit_width;
                        acc_bits -= bit_width;
                    }
                }
                pos += bytes_needed;
            }
        }
    }
    Ok(out)
}

/// Extract the exact RLE/bit-packed run structure (`DictPlan`) from a dictionary-encoded
/// page's value section (`[bit_width, rle/bitpacked stream...]`), validating against `expected_indices`.
pub fn dict_plan(raw_values_section: &[u8], expected_indices: &[u32]) -> Result<(u8, DictPlan)> {
    if raw_values_section.is_empty() {
        return Err(NovasaurError::InvalidPacket("empty dict values section".into()));
    }
    let bit_width = raw_values_section[0] as usize;
    if bit_width > 32 {
        return Err(NovasaurError::InvalidPacket(format!("invalid dict bit_width {bit_width}")));
    }
    let stream = &raw_values_section[1..];
    let mut pos = 0usize;
    let mut idx_pos = 0usize;
    let byte_width = (bit_width + 7) / 8;
    let mask: u64 = if bit_width == 32 { u32::MAX as u64 } else { (1u64 << bit_width) - 1 };
    let mut runs = Vec::new();

    while pos < stream.len() {
        let header = read_varint_u64(stream, &mut pos)?;
        if (header & 1) == 0 {
            let count = (header >> 1) as usize;
            if pos + byte_width > stream.len() {
                return Err(NovasaurError::InvalidPacket("EOF in dict RLE run".into()));
            }
            let mut val = 0u32;
            for b in 0..byte_width {
                val |= (stream[pos + b] as u32) << (b * 8);
            }
            pos += byte_width;
            for _ in 0..count {
                if idx_pos < expected_indices.len() {
                    if expected_indices[idx_pos] != val {
                        return Err(NovasaurError::Unsupported(
                            "dict RLE index mismatch against first-appearance dict".into(),
                        ));
                    }
                } else if val != 0 {
                    return Err(NovasaurError::Unsupported("non-zero RLE padding in dict stream".into()));
                }
                idx_pos += 1;
            }
            runs.push(RleRun { is_bitpacked: false, count: count as u32 });
        } else {
            let groups = (header >> 1) as usize;
            let bytes_needed = groups * bit_width;
            if pos + bytes_needed > stream.len() {
                return Err(NovasaurError::InvalidPacket("EOF in dict bit-packed run".into()));
            }
            if bit_width == 0 {
                for _ in 0..(groups * 8) {
                    if idx_pos < expected_indices.len() && expected_indices[idx_pos] != 0 {
                        return Err(NovasaurError::Unsupported("non-zero index with bit_width=0".into()));
                    }
                    idx_pos += 1;
                }
            } else {
                for g in 0..groups {
                    let g_slice = &stream[pos + g * bit_width..pos + (g + 1) * bit_width];
                    let mut acc = 0u64;
                    let mut acc_bits = 0usize;
                    let mut bi = 0usize;
                    for _ in 0..8 {
                        while acc_bits < bit_width {
                            acc |= (g_slice[bi] as u64) << acc_bits;
                            bi += 1;
                            acc_bits += 8;
                        }
                        let v = (acc & mask) as u32;
                        acc >>= bit_width;
                        acc_bits -= bit_width;
                        if idx_pos < expected_indices.len() {
                            if expected_indices[idx_pos] != v {
                                return Err(NovasaurError::Unsupported("dict bit-packed index mismatch".into()));
                            }
                        } else if v != 0 {
                            return Err(NovasaurError::Unsupported("non-zero bit-packed trailing padding".into()));
                        }
                        idx_pos += 1;
                    }
                }
                pos += bytes_needed;
            }
            runs.push(RleRun { is_bitpacked: true, count: groups as u32 });
        }
    }

    if idx_pos < expected_indices.len() {
        return Err(NovasaurError::InvalidPacket("dict stream shorter than expected indices".into()));
    }

    Ok((bit_width as u8, DictPlan { runs }))
}

/// Rebuild the exact Parquet RLE/bit-packed dictionary index stream (`[bit_width, ...]`)
/// from a `DictPlan`, `bit_width`, and reconstructed `indices`.
pub fn rebuild_index(plan: &DictPlan, bit_width: u8, indices: &[u32]) -> Vec<u8> {
    let bw = bit_width as usize;
    let byte_width = (bw + 7) / 8;
    let mask: u64 = if bw == 32 { u32::MAX as u64 } else { (1u64 << bw) - 1 };

    let mut out = Vec::with_capacity(1 + (indices.len() * bw) / 8 + plan.runs.len() * 2 + 16);
    out.push(bit_width);
    let mut idx_pos = 0usize;

    for run in &plan.runs {
        if !run.is_bitpacked {
            let count = run.count as usize;
            let header = (count as u64) << 1;
            write_varint_u64(&mut out, header);
            let val = if idx_pos < indices.len() { indices[idx_pos] } else { 0 };
            for b in 0..byte_width {
                out.push(((val >> (b * 8)) & 0xff) as u8);
            }
            idx_pos += count;
        } else {
            let groups = run.count as usize;
            let header = ((groups as u64) << 1) | 1;
            write_varint_u64(&mut out, header);
            if bw == 0 {
                idx_pos += groups * 8;
            } else {
                for _ in 0..groups {
                    let mut acc = 0u64;
                    let mut acc_bits = 0usize;
                    for _ in 0..8 {
                        let v = if idx_pos < indices.len() { indices[idx_pos] } else { 0 };
                        idx_pos += 1;
                        acc |= ((v as u64) & mask) << acc_bits;
                        acc_bits += bw;
                        while acc_bits >= 8 {
                            out.push(acc as u8);
                            acc >>= 8;
                            acc_bits -= 8;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Deterministic first-appearance dictionary encoder for 32-bit raw words.
/// Preserves raw bit patterns including `-0.0f` vs `+0.0f` and distinct NaN payloads.
pub fn dict_arrays_32(words: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut dict: Vec<u32> = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity(words.len());
    for &w in words {
        let idx = *map.entry(w).or_insert_with(|| {
            let id = dict.len() as u32;
            dict.push(w);
            id
        });
        indices.push(idx);
    }
    (dict, indices)
}

/// Deterministic first-appearance dictionary encoder for 64-bit raw words.
/// Preserves raw bit patterns including `-0.0` vs `+0.0` and distinct NaN payloads.
pub fn dict_arrays_64(words: &[u64]) -> (Vec<u64>, Vec<u32>) {
    let mut map: HashMap<u64, u32> = HashMap::new();
    let mut dict: Vec<u64> = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity(words.len());
    for &w in words {
        let idx = *map.entry(w).or_insert_with(|| {
            let id = dict.len() as u32;
            dict.push(w);
            id
        });
        indices.push(idx);
    }
    (dict, indices)
}

/// Deterministic first-appearance dictionary encoder for 16-bit raw words.
pub fn dict_arrays_16(words: &[u16]) -> (Vec<u16>, Vec<u32>) {
    let mut map: HashMap<u16, u32> = HashMap::new();
    let mut dict: Vec<u16> = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity(words.len());
    for &w in words {
        let idx = *map.entry(w).or_insert_with(|| {
            let id = dict.len() as u32;
            dict.push(w);
            id
        });
        indices.push(idx);
    }
    (dict, indices)
}

fn dict_bytes_from_raw(raw_values: &[u8], elem_size: usize) -> (Vec<u8>, Vec<u32>) {
    match elem_size {
        2 => {
            let words: Vec<u16> =
                raw_values.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect();
            let (d, idx) = dict_arrays_16(&words);
            let mut db = Vec::with_capacity(d.len() * 2);
            for w in d {
                db.extend_from_slice(&w.to_le_bytes());
            }
            (db, idx)
        }
        4 => {
            let words: Vec<u32> =
                raw_values.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let (d, idx) = dict_arrays_32(&words);
            let mut db = Vec::with_capacity(d.len() * 4);
            for w in d {
                db.extend_from_slice(&w.to_le_bytes());
            }
            (db, idx)
        }
        8 => {
            let words: Vec<u64> =
                raw_values.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
            let (d, idx) = dict_arrays_64(&words);
            let mut db = Vec::with_capacity(d.len() * 8);
            for w in d {
                db.extend_from_slice(&w.to_le_bytes());
            }
            (db, idx)
        }
        _ => (Vec::new(), Vec::new()),
    }
}

// ---------------------------------------------------------------------------
// 4. Deterministic Frame Compressor / Probe / Replay (`zstd_sys` 1.5.7 & Snappy)
// ---------------------------------------------------------------------------

pub const CODEC_UNCOMPRESSED: u8 = 0;
pub const CODEC_SNAPPY: u8 = 1;
// 10..=32: ZSTD_compress single-shot (level = tag - 10, 0..=22)
// 40..=62: ZSTD_CCtx single-frame with ZSTD_c_contentSizeFlag = 1
// 70..=92: ZSTD_CCtx single-frame with ZSTD_c_contentSizeFlag = 0
// 100..=122: ZSTD_compressStream2 streaming (continue/flush/end, default block splitter)
// 130..=152: ZSTD_compressStream2 streaming with ZSTD_c_blockSplitterLevel (1017) = 1

fn zstd_cctx_single_frame(src: &[u8], level: i32, content_size_flag: i32) -> Result<Vec<u8>> {
    unsafe {
        let cctx = zstd_sys::ZSTD_createCCtx();
        if cctx.is_null() {
            return Err(NovasaurError::Compression("ZSTD_createCCtx returned null".into()));
        }
        let mut res = zstd_sys::ZSTD_CCtx_setParameter(cctx, zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel, level);
        if zstd_sys::ZSTD_isError(res) != 0 {
            zstd_sys::ZSTD_freeCCtx(cctx);
            return Err(NovasaurError::Compression("ZSTD set compressionLevel failed".into()));
        }
        res = zstd_sys::ZSTD_CCtx_setParameter(
            cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_contentSizeFlag,
            content_size_flag,
        );
        if zstd_sys::ZSTD_isError(res) != 0 {
            zstd_sys::ZSTD_freeCCtx(cctx);
            return Err(NovasaurError::Compression("ZSTD set contentSizeFlag failed".into()));
        }
        let bound = zstd_sys::ZSTD_compressBound(src.len());
        let mut dst = vec![0u8; bound];
        let written = zstd_sys::ZSTD_compress2(
            cctx,
            dst.as_mut_ptr() as *mut std::ffi::c_void,
            dst.len(),
            src.as_ptr() as *const std::ffi::c_void,
            src.len(),
        );
        zstd_sys::ZSTD_freeCCtx(cctx);
        if zstd_sys::ZSTD_isError(written) != 0 {
            return Err(NovasaurError::Compression("ZSTD_compress2 failed".into()));
        }
        dst.truncate(written);
        Ok(dst)
    }
}

fn zstd_stream_compress(src: &[u8], level: i32, block_splitter_1: bool, with_flush: bool) -> Result<Vec<u8>> {
    unsafe {
        let cctx = zstd_sys::ZSTD_createCCtx();
        if cctx.is_null() {
            return Err(NovasaurError::Compression("ZSTD_createCCtx returned null".into()));
        }
        let res = zstd_sys::ZSTD_CCtx_setParameter(cctx, zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel, level);
        if zstd_sys::ZSTD_isError(res) != 0 {
            zstd_sys::ZSTD_freeCCtx(cctx);
            return Err(NovasaurError::Compression("ZSTD stream set level failed".into()));
        }
        if block_splitter_1 {
            // Parameter 1017 = ZSTD_c_experimentalParam19 / ZSTD_c_blockSplitterLevel in zstd 1.5.7
            let param: zstd_sys::ZSTD_cParameter = std::mem::transmute(1017u32);
            let r2 = zstd_sys::ZSTD_CCtx_setParameter(cctx, param, 1);
            if zstd_sys::ZSTD_isError(r2) != 0 {
                zstd_sys::ZSTD_freeCCtx(cctx);
                return Err(NovasaurError::Compression("ZSTD stream set blockSplitterLevel failed".into()));
            }
        }

        let bound = zstd_sys::ZSTD_compressBound(src.len()) + 64;
        let mut dst = vec![0u8; bound];
        let mut in_buf =
            zstd_sys::ZSTD_inBuffer { src: src.as_ptr() as *const std::ffi::c_void, size: src.len(), pos: 0 };
        let mut out_buf =
            zstd_sys::ZSTD_outBuffer { dst: dst.as_mut_ptr() as *mut std::ffi::c_void, size: dst.len(), pos: 0 };

        while in_buf.pos < in_buf.size {
            let r = zstd_sys::ZSTD_compressStream2(
                cctx,
                &mut out_buf,
                &mut in_buf,
                zstd_sys::ZSTD_EndDirective::ZSTD_e_continue,
            );
            if zstd_sys::ZSTD_isError(r) != 0 {
                zstd_sys::ZSTD_freeCCtx(cctx);
                return Err(NovasaurError::Compression("ZSTD_e_continue failed".into()));
            }
        }
        if with_flush {
            loop {
                let r = zstd_sys::ZSTD_compressStream2(
                    cctx,
                    &mut out_buf,
                    &mut in_buf,
                    zstd_sys::ZSTD_EndDirective::ZSTD_e_flush,
                );
                if zstd_sys::ZSTD_isError(r) != 0 {
                    zstd_sys::ZSTD_freeCCtx(cctx);
                    return Err(NovasaurError::Compression("ZSTD_e_flush failed".into()));
                }
                if r == 0 {
                    break;
                }
            }
        }
        loop {
            let r = zstd_sys::ZSTD_compressStream2(
                cctx,
                &mut out_buf,
                &mut in_buf,
                zstd_sys::ZSTD_EndDirective::ZSTD_e_end,
            );
            if zstd_sys::ZSTD_isError(r) != 0 {
                zstd_sys::ZSTD_freeCCtx(cctx);
                return Err(NovasaurError::Compression("ZSTD_e_end failed".into()));
            }
            if r == 0 {
                break;
            }
        }

        zstd_sys::ZSTD_freeCCtx(cctx);
        dst.truncate(out_buf.pos);
        Ok(dst)
    }
}

/// Deterministically replay a compressed Parquet page frame given `uncompressed` bytes and `codec_tag`.
pub fn replay_frame(uncompressed: &[u8], codec_tag: u8) -> Result<Vec<u8>> {
    match codec_tag {
        CODEC_UNCOMPRESSED => Ok(uncompressed.to_vec()),
        CODEC_SNAPPY => snap::raw::Encoder::new()
            .compress_vec(uncompressed)
            .map_err(|e| NovasaurError::Compression(format!("snappy encode failed: {e}"))),
        10..=32 => {
            let level = (codec_tag - 10) as i32;
            unsafe {
                let bound = zstd_sys::ZSTD_compressBound(uncompressed.len());
                let mut dst = vec![0u8; bound];
                let written = zstd_sys::ZSTD_compress(
                    dst.as_mut_ptr() as *mut std::ffi::c_void,
                    dst.len(),
                    uncompressed.as_ptr() as *const std::ffi::c_void,
                    uncompressed.len(),
                    level,
                );
                if zstd_sys::ZSTD_isError(written) != 0 {
                    return Err(NovasaurError::Compression("ZSTD_compress failed".into()));
                }
                dst.truncate(written);
                Ok(dst)
            }
        }
        40..=62 => zstd_cctx_single_frame(uncompressed, (codec_tag - 40) as i32, 1),
        70..=92 => zstd_cctx_single_frame(uncompressed, (codec_tag - 70) as i32, 0),
        100..=122 => zstd_stream_compress(uncompressed, (codec_tag - 100) as i32, false, true),
        130..=152 => zstd_stream_compress(uncompressed, (codec_tag - 130) as i32, true, true),
        160..=182 => zstd_stream_compress(uncompressed, (codec_tag - 160) as i32, false, false),
        other => Err(NovasaurError::Unsupported(format!("unknown codec replay tag {other}"))),
    }
}

/// Decompress a Parquet page body given its column `Compression` codec.
pub fn decompress_page_body(compressed: &[u8], uncompressed_len: usize, compression: Compression) -> Result<Vec<u8>> {
    match compression {
        Compression::UNCOMPRESSED => Ok(compressed.to_vec()),
        Compression::SNAPPY => {
            let out = snap::raw::Decoder::new()
                .decompress_vec(compressed)
                .map_err(|e| NovasaurError::Compression(format!("snappy decode failed: {e}")))?;
            Ok(out)
        }
        Compression::ZSTD(_) => {
            let out = zstd::bulk::decompress(compressed, uncompressed_len)
                .map_err(|e| NovasaurError::Compression(format!("zstd decode failed: {e}")))?;
            Ok(out)
        }
        Compression::GZIP(_) => {
            use std::io::Read;
            let mut dec = flate2::read::GzDecoder::new(compressed);
            let mut out = Vec::with_capacity(uncompressed_len);
            dec.read_to_end(&mut out)?;
            Ok(out)
        }
        other => Err(NovasaurError::Unsupported(format!(
            "page decompression for {other:?} not handled natively (will use verbatim fallback)"
        ))),
    }
}

/// Probe for a deterministic `codec_tag` such that `replay_frame(uncompressed, tag) == compressed`.
/// Uses `hint_tag` first so subsequent pages in a column hit on the first attempt.
pub fn probe_frame_codec(
    uncompressed: &[u8],
    compressed: &[u8],
    compression: Compression,
    hint_tag: &AtomicU8,
) -> Option<u8> {
    let hint = hint_tag.load(Ordering::Relaxed);
    if hint != 255 {
        if let Ok(trial) = replay_frame(uncompressed, hint) {
            if trial == compressed {
                return Some(hint);
            }
        }
    }

    match compression {
        Compression::UNCOMPRESSED => {
            if uncompressed == compressed {
                hint_tag.store(CODEC_UNCOMPRESSED, Ordering::Relaxed);
                return Some(CODEC_UNCOMPRESSED);
            }
            None
        }
        Compression::SNAPPY => {
            if let Ok(trial) = replay_frame(uncompressed, CODEC_SNAPPY) {
                if trial == compressed {
                    hint_tag.store(CODEC_SNAPPY, Ordering::Relaxed);
                    return Some(CODEC_SNAPPY);
                }
            }
            None
        }
        Compression::ZSTD(_) => {
            // Inspect Zstd frame header descriptor (byte 4) to prune search space in half.
            let has_content_size = if compressed.len() >= 5 && compressed[0..4] == [0x28, 0xB5, 0x2F, 0xFD] {
                let fhd = compressed[4];
                let single_segment = (fhd >> 5) & 1;
                let fcs_flag = (fhd >> 6) & 3;
                Some(single_segment != 0 || fcs_flag != 0)
            } else {
                None
            };

            // Try common Zstd levels first (3, 1, 6, 9, 4, 2, 5, 7, 8, ...).
            const LEVELS: [u8; 22] = [3, 1, 6, 9, 4, 2, 5, 7, 8, 10, 12, 15, 19, 11, 13, 14, 16, 17, 18, 20, 21, 22];
            let bases: &[u8] = match has_content_size {
                Some(true) => &[10, 40],
                Some(false) => &[160, 70, 100, 130],
                None => &[10, 40, 160, 70, 100, 130],
            };
            for &lvl in &LEVELS {
                for &base in bases {
                    let tag = base + lvl;
                    if tag == hint {
                        continue;
                    }
                    if let Ok(trial) = replay_frame(uncompressed, tag) {
                        if trial == compressed {
                            hint_tag.store(tag, Ordering::Relaxed);
                            return Some(tag);
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// 5. Column Chunk Dehydrator & `rayon`-Parallel Rehydrator
// ---------------------------------------------------------------------------

const OP_DICT: u8 = b'D';
const OP_PLAIN: u8 = b'P';
const OP_RLE_DICT: u8 = b'R';
const OP_VERBATIM: u8 = b'V';

#[inline]
fn bit_width_for_max(max_val: i16) -> usize {
    if max_val <= 0 {
        0
    } else {
        (16 - (max_val as u16).leading_zeros()) as usize
    }
}

/// Dehydrate a Parquet column chunk's raw bytes into a compact structural recipe.
///
/// Any page whose encoding or compression cannot be deterministically replayed
/// automatically falls back to `OP_VERBATIM` (`'V'`), guaranteeing 100% byte-for-byte
/// fidelity on every valid Parquet file.
pub fn dehydrate_column_chunk(
    chunk_bytes: &[u8],
    raw_values: &[u8],
    elem_size: usize,
    compression: Compression,
    max_rep_level: i16,
    max_def_level: i16,
) -> Result<Vec<u8>> {
    // Pass 1: Walk Thrift PageHeaders sequentially to slice all pages in the chunk.
    struct RawPage<'a> {
        header: ThriftPageHeader,
        header_bytes: &'a [u8],
        body_bytes: &'a [u8],
        full_bytes: &'a [u8],
    }

    let mut raw_pages: Vec<RawPage<'_>> = Vec::new();
    let mut pos = 0usize;
    let mut has_dict_page = false;

    while pos < chunk_bytes.len() {
        let (hdr, hdr_len) = parse_thrift_page_header(&chunk_bytes[pos..])?;
        let comp_size = hdr.compressed_page_size as usize;
        let page_end = pos + hdr_len + comp_size;
        if page_end > chunk_bytes.len() {
            return Err(NovasaurError::InvalidPacket("page extends past column chunk boundary".into()));
        }
        if hdr.page_type == PAGE_TYPE_DICTIONARY_PAGE {
            has_dict_page = true;
        }
        raw_pages.push(RawPage {
            header: hdr,
            header_bytes: &chunk_bytes[pos..pos + hdr_len],
            body_bytes: &chunk_bytes[pos + hdr_len..page_end],
            full_bytes: &chunk_bytes[pos..page_end],
        });
        pos = page_end;
    }

    // If the column chunk uses a dictionary page, compute the deterministic first-appearance
    // dictionary & index array once from `raw_values`.
    let (first_app_dict, first_app_indices) =
        if has_dict_page { dict_bytes_from_raw(raw_values, elem_size) } else { (Vec::new(), Vec::new()) };

    let mut dict_matches_first_app = false;
    let mut val_cursor = 0usize;
    let total_vals = raw_values.len() / elem_size;
    let def_bit_width = bit_width_for_max(max_def_level);
    let hint_tag = AtomicU8::new(255);

    let mut recipe_pages: Vec<Vec<u8>> = Vec::with_capacity(raw_pages.len());

    for rp in &raw_pages {
        let mut entry = Vec::new();
        let mut handled = false;

        match rp.header.page_type {
            PAGE_TYPE_DICTIONARY_PAGE => {
                if let Ok(uncomp) =
                    decompress_page_body(rp.body_bytes, rp.header.uncompressed_page_size as usize, compression)
                {
                    if uncomp == first_app_dict {
                        dict_matches_first_app = true;
                        if let Some(tag) = probe_frame_codec(&uncomp, rp.body_bytes, compression, &hint_tag) {
                            entry.push(OP_DICT);
                            write_blob(&mut entry, rp.header_bytes);
                            entry.push(tag);
                            handled = true;
                        }
                    }
                }
            }
            PAGE_TYPE_DATA_PAGE => {
                if let Some(dph) = &rp.header.data_page_header {
                    if let Ok(uncomp) =
                        decompress_page_body(rp.body_bytes, rp.header.uncompressed_page_size as usize, compression)
                    {
                        // Split prefix (rep levels + def levels) from encoded values.
                        let mut p = 0usize;
                        let mut prefix_ok = true;
                        if max_rep_level > 0 {
                            if p + 4 <= uncomp.len() {
                                let rlen = u32::from_le_bytes(uncomp[p..p + 4].try_into().unwrap()) as usize;
                                p += 4 + rlen;
                                if p > uncomp.len() {
                                    prefix_ok = false;
                                }
                            } else {
                                prefix_ok = false;
                            }
                        }
                        let mut def_stream_slice: Option<&[u8]> = None;
                        if prefix_ok && max_def_level > 0 {
                            if p + 4 <= uncomp.len() {
                                let dlen = u32::from_le_bytes(uncomp[p..p + 4].try_into().unwrap()) as usize;
                                let dstart = p + 4;
                                p = dstart + dlen;
                                if p <= uncomp.len() {
                                    def_stream_slice = Some(&uncomp[dstart..p]);
                                } else {
                                    prefix_ok = false;
                                }
                            } else {
                                prefix_ok = false;
                            }
                        }

                        if prefix_ok {
                            let prefix = &uncomp[..p];
                            let vals_section = &uncomp[p..];

                            // Compute exact number of non-null values in this page.
                            let page_non_null = if max_def_level == 0 {
                                Some(dph.num_values as usize)
                            } else if dph.encoding == ENCODING_PLAIN && vals_section.len() % elem_size == 0 {
                                Some(vals_section.len() / elem_size)
                            } else if let Some(ds) = def_stream_slice {
                                decode_rle_hybrid(ds, def_bit_width, dph.num_values as usize)
                                    .ok()
                                    .map(|defs| defs.iter().filter(|&&d| d == max_def_level as u32).count())
                            } else {
                                None
                            };

                            if let Some(nn) = page_non_null {
                                if val_cursor + nn <= total_vals {
                                    if dph.encoding == ENCODING_PLAIN {
                                        let expected_bytes =
                                            &raw_values[val_cursor * elem_size..(val_cursor + nn) * elem_size];
                                        if vals_section == expected_bytes {
                                            if let Some(tag) =
                                                probe_frame_codec(&uncomp, rp.body_bytes, compression, &hint_tag)
                                            {
                                                entry.push(OP_PLAIN);
                                                write_blob(&mut entry, rp.header_bytes);
                                                entry.push(0); // is_v2 = 0
                                                entry.push(1); // compressed = 1
                                                write_blob(&mut entry, prefix);
                                                entry.push(tag);
                                                write_u32(&mut entry, val_cursor as u32);
                                                write_u32(&mut entry, nn as u32);
                                                handled = true;
                                            }
                                        }
                                    } else if (dph.encoding == ENCODING_RLE_DICTIONARY
                                        || dph.encoding == ENCODING_PLAIN_DICTIONARY)
                                        && dict_matches_first_app
                                    {
                                        let expected_idx = &first_app_indices[val_cursor..val_cursor + nn];
                                        if let Ok((bw, plan)) = dict_plan(vals_section, expected_idx) {
                                            // Verify byte-exact rebuild before accepting!
                                            if rebuild_index(&plan, bw, expected_idx) == vals_section {
                                                if let Some(tag) =
                                                    probe_frame_codec(&uncomp, rp.body_bytes, compression, &hint_tag)
                                                {
                                                    entry.push(OP_RLE_DICT);
                                                    write_blob(&mut entry, rp.header_bytes);
                                                    entry.push(0); // is_v2 = 0
                                                    entry.push(1);
                                                    write_blob(&mut entry, prefix);
                                                    entry.push(tag);
                                                    entry.push(bw);
                                                    write_u32(&mut entry, val_cursor as u32);
                                                    write_u32(&mut entry, nn as u32);
                                                    write_blob(&mut entry, &plan.to_bytes());
                                                    handled = true;
                                                }
                                            }
                                        }
                                    }
                                    val_cursor += nn;
                                }
                            }
                        }
                    }
                }
            }
            PAGE_TYPE_DATA_PAGE_V2 => {
                if let Some(v2) = &rp.header.data_page_header_v2 {
                    let rep_len = v2.repetition_levels_byte_length as usize;
                    let def_len = v2.definition_levels_byte_length as usize;
                    let prefix_len = rep_len + def_len;
                    if prefix_len <= rp.body_bytes.len() {
                        let prefix = &rp.body_bytes[..prefix_len];
                        let comp_vals = &rp.body_bytes[prefix_len..];
                        let uncomp_vals_len = (rp.header.uncompressed_page_size as usize).saturating_sub(prefix_len);
                        let vals_res = if v2.is_compressed {
                            decompress_page_body(comp_vals, uncomp_vals_len, compression)
                        } else {
                            Ok(comp_vals.to_vec())
                        };
                        if let Ok(vals_section) = vals_res {
                            let page_non_null = if max_def_level == 0 {
                                Some(v2.num_values as usize)
                            } else if v2.encoding == ENCODING_PLAIN && vals_section.len() % elem_size == 0 {
                                Some(vals_section.len() / elem_size)
                            } else {
                                let def_slice = &prefix[rep_len..prefix_len];
                                decode_rle_hybrid(def_slice, def_bit_width, v2.num_values as usize)
                                    .ok()
                                    .map(|defs| defs.iter().filter(|&&d| d == max_def_level as u32).count())
                            };

                            if let Some(nn) = page_non_null {
                                if val_cursor + nn <= total_vals {
                                    let effective_comp =
                                        if v2.is_compressed { compression } else { Compression::UNCOMPRESSED };
                                    if v2.encoding == ENCODING_PLAIN {
                                        let expected_bytes =
                                            &raw_values[val_cursor * elem_size..(val_cursor + nn) * elem_size];
                                        if vals_section == expected_bytes {
                                            if let Some(tag) =
                                                probe_frame_codec(&vals_section, comp_vals, effective_comp, &hint_tag)
                                            {
                                                entry.push(OP_PLAIN);
                                                write_blob(&mut entry, rp.header_bytes);
                                                entry.push(1); // is_v2 = 1
                                                entry.push(v2.is_compressed as u8);
                                                write_blob(&mut entry, prefix);
                                                entry.push(tag);
                                                write_u32(&mut entry, val_cursor as u32);
                                                write_u32(&mut entry, nn as u32);
                                                handled = true;
                                            }
                                        }
                                    } else if (v2.encoding == ENCODING_RLE_DICTIONARY
                                        || v2.encoding == ENCODING_PLAIN_DICTIONARY)
                                        && dict_matches_first_app
                                    {
                                        let expected_idx = &first_app_indices[val_cursor..val_cursor + nn];
                                        if let Ok((bw, plan)) = dict_plan(&vals_section, expected_idx) {
                                            if rebuild_index(&plan, bw, expected_idx) == vals_section {
                                                if let Some(tag) = probe_frame_codec(
                                                    &vals_section,
                                                    comp_vals,
                                                    effective_comp,
                                                    &hint_tag,
                                                ) {
                                                    entry.push(OP_RLE_DICT);
                                                    write_blob(&mut entry, rp.header_bytes);
                                                    entry.push(1); // is_v2 = 1
                                                    entry.push(v2.is_compressed as u8);
                                                    write_blob(&mut entry, prefix);
                                                    entry.push(tag);
                                                    entry.push(bw);
                                                    write_u32(&mut entry, val_cursor as u32);
                                                    write_u32(&mut entry, nn as u32);
                                                    write_blob(&mut entry, &plan.to_bytes());
                                                    handled = true;
                                                }
                                            }
                                        }
                                    }
                                    val_cursor += nn;
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        if !handled {
            entry.clear();
            entry.push(OP_VERBATIM);
            write_blob(&mut entry, rp.full_bytes);
        }
        recipe_pages.push(entry);
    }

    let mut out = Vec::new();
    out.push(elem_size as u8);
    out.push(dict_matches_first_app as u8);
    write_u32(&mut out, recipe_pages.len() as u32);
    for p in recipe_pages {
        out.extend_from_slice(&p);
    }
    Ok(out)
}

enum PageDesc<'a> {
    Dict {
        header: &'a [u8],
        codec_tag: u8,
    },
    Plain {
        header: &'a [u8],
        is_v2: bool,
        v2_compressed: bool,
        prefix: &'a [u8],
        codec_tag: u8,
        val_offset: usize,
        val_count: usize,
    },
    RleDict {
        header: &'a [u8],
        is_v2: bool,
        v2_compressed: bool,
        prefix: &'a [u8],
        codec_tag: u8,
        bit_width: u8,
        val_offset: usize,
        val_count: usize,
        plan: DictPlan,
    },
    Verbatim {
        full: &'a [u8],
    },
}

/// Rehydrate a Parquet column chunk from its structural `recipe` and reconstructed `raw_values`.
///
/// Collects all page descriptors sequentially in microseconds, then executes deterministic
/// frame replay across all pages **in parallel via `rayon`**, concatenating in exact order.
pub fn rehydrate_column_chunk(recipe: &[u8], raw_values: &[u8]) -> Result<Vec<u8>> {
    if recipe.len() < 6 {
        return Err(NovasaurError::InvalidPacket("truncated column recipe".into()));
    }
    let elem_size = recipe[0] as usize;
    let has_dict = recipe[1] != 0;
    let mut pos = 2usize;
    let num_pages = read_u32(recipe, &mut pos)? as usize;

    let mut pages = Vec::with_capacity(num_pages);
    for _ in 0..num_pages {
        if pos >= recipe.len() {
            return Err(NovasaurError::InvalidPacket("truncated recipe page".into()));
        }
        let op = recipe[pos];
        pos += 1;
        match op {
            OP_DICT => {
                let header = read_blob(recipe, &mut pos)?;
                if pos >= recipe.len() {
                    return Err(NovasaurError::InvalidPacket("EOF reading dict codec".into()));
                }
                let codec_tag = recipe[pos];
                pos += 1;
                pages.push(PageDesc::Dict { header, codec_tag });
            }
            OP_PLAIN => {
                let header = read_blob(recipe, &mut pos)?;
                if pos + 2 > recipe.len() {
                    return Err(NovasaurError::InvalidPacket("EOF reading plain flags".into()));
                }
                let is_v2 = recipe[pos] != 0;
                let v2_compressed = recipe[pos + 1] != 0;
                pos += 2;
                let prefix = read_blob(recipe, &mut pos)?;
                if pos >= recipe.len() {
                    return Err(NovasaurError::InvalidPacket("EOF reading plain codec".into()));
                }
                let codec_tag = recipe[pos];
                pos += 1;
                let val_offset = read_u32(recipe, &mut pos)? as usize;
                let val_count = read_u32(recipe, &mut pos)? as usize;
                pages.push(PageDesc::Plain { header, is_v2, v2_compressed, prefix, codec_tag, val_offset, val_count });
            }
            OP_RLE_DICT => {
                let header = read_blob(recipe, &mut pos)?;
                if pos + 2 > recipe.len() {
                    return Err(NovasaurError::InvalidPacket("EOF reading rle flags".into()));
                }
                let is_v2 = recipe[pos] != 0;
                let v2_compressed = recipe[pos + 1] != 0;
                pos += 2;
                let prefix = read_blob(recipe, &mut pos)?;
                if pos + 2 > recipe.len() {
                    return Err(NovasaurError::InvalidPacket("EOF reading rle codec".into()));
                }
                let codec_tag = recipe[pos];
                let bit_width = recipe[pos + 1];
                pos += 2;
                let val_offset = read_u32(recipe, &mut pos)? as usize;
                let val_count = read_u32(recipe, &mut pos)? as usize;
                let plan_bytes = read_blob(recipe, &mut pos)?;
                let plan = DictPlan::from_bytes(plan_bytes)?;
                pages.push(PageDesc::RleDict {
                    header,
                    is_v2,
                    v2_compressed,
                    prefix,
                    codec_tag,
                    bit_width,
                    val_offset,
                    val_count,
                    plan,
                });
            }
            OP_VERBATIM => {
                let full = read_blob(recipe, &mut pos)?;
                pages.push(PageDesc::Verbatim { full });
            }
            other => {
                return Err(NovasaurError::InvalidPacket(format!("unknown recipe opcode {other}")));
            }
        }
    }

    let (dict_bytes, dict_indices) =
        if has_dict { dict_bytes_from_raw(raw_values, elem_size) } else { (Vec::new(), Vec::new()) };

    // Parallel page frame replay via `rayon`!
    let rendered: Result<Vec<Vec<u8>>> = pages
        .par_iter()
        .map(|page| match page {
            PageDesc::Dict { header, codec_tag } => {
                let body = replay_frame(&dict_bytes, *codec_tag)?;
                let mut out = Vec::with_capacity(header.len() + body.len());
                out.extend_from_slice(header);
                out.extend_from_slice(&body);
                Ok(out)
            }
            PageDesc::Plain { header, is_v2, v2_compressed, prefix, codec_tag, val_offset, val_count } => {
                let vals = &raw_values[*val_offset * elem_size..(*val_offset + *val_count) * elem_size];
                if *is_v2 {
                    let body = if *v2_compressed { replay_frame(vals, *codec_tag)? } else { vals.to_vec() };
                    let mut out = Vec::with_capacity(header.len() + prefix.len() + body.len());
                    out.extend_from_slice(header);
                    out.extend_from_slice(prefix);
                    out.extend_from_slice(&body);
                    Ok(out)
                } else {
                    let mut uncomp = Vec::with_capacity(prefix.len() + vals.len());
                    uncomp.extend_from_slice(prefix);
                    uncomp.extend_from_slice(vals);
                    let body = replay_frame(&uncomp, *codec_tag)?;
                    let mut out = Vec::with_capacity(header.len() + body.len());
                    out.extend_from_slice(header);
                    out.extend_from_slice(&body);
                    Ok(out)
                }
            }
            PageDesc::RleDict {
                header,
                is_v2,
                v2_compressed,
                prefix,
                codec_tag,
                bit_width,
                val_offset,
                val_count,
                plan,
            } => {
                let idx_slice = &dict_indices[*val_offset..*val_offset + *val_count];
                let idx_bytes = rebuild_index(plan, *bit_width, idx_slice);
                if *is_v2 {
                    let body = if *v2_compressed { replay_frame(&idx_bytes, *codec_tag)? } else { idx_bytes };
                    let mut out = Vec::with_capacity(header.len() + prefix.len() + body.len());
                    out.extend_from_slice(header);
                    out.extend_from_slice(prefix);
                    out.extend_from_slice(&body);
                    Ok(out)
                } else {
                    let mut uncomp = Vec::with_capacity(prefix.len() + idx_bytes.len());
                    uncomp.extend_from_slice(prefix);
                    uncomp.extend_from_slice(&idx_bytes);
                    let body = replay_frame(&uncomp, *codec_tag)?;
                    let mut out = Vec::with_capacity(header.len() + body.len());
                    out.extend_from_slice(header);
                    out.extend_from_slice(&body);
                    Ok(out)
                }
            }
            PageDesc::Verbatim { full } => Ok(full.to_vec()),
        })
        .collect();

    let rendered = rendered?;
    let total_len: usize = rendered.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total_len);
    for page_bytes in rendered {
        out.extend_from_slice(&page_bytes);
    }
    Ok(out)
}
