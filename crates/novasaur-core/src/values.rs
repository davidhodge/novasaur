//! Word transforms, number coders and timeline predictors of the two profiles.
//!
//! Predictions use IEEE-754 `f64` additions, multiplications and divisions only, never a
//! fused multiply-add, so they are the same on aarch64 and x86-64.

use std::collections::HashMap;

use pco::data_types::Number;
use pco::ChunkConfig;
use serde::{Deserialize, Serialize};

use crate::columns::TypedColumn;
use crate::error::{NovasaurError, Result};

/// Trades encoding time for size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompressionLevel {
    /// Fastest encode (`zstd = 1`, `pco = 4`, `ctrl_zstd = 3`).
    Fast,
    /// Default balanced preset (`zstd = 3`, `pco = 8`, `ctrl_zstd = 9`).
    #[default]
    Balanced,
    /// Maximum compression (`zstd = 12`, `pco = 10`, `ctrl_zstd = 15`).
    Max,
}

impl CompressionLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            CompressionLevel::Fast => "fast",
            CompressionLevel::Balanced => "balanced",
            CompressionLevel::Max => "max",
        }
    }

    #[inline]
    pub fn shuffle_zstd_level(&self) -> i32 {
        match self {
            CompressionLevel::Fast => 1,
            CompressionLevel::Balanced => 3,
            CompressionLevel::Max => 12,
        }
    }

    #[inline]
    pub fn pco_level(&self) -> usize {
        match self {
            CompressionLevel::Fast => 4,
            CompressionLevel::Balanced => 8,
            CompressionLevel::Max => 10,
        }
    }

    #[inline]
    pub fn ctrl_zstd_level(&self) -> i32 {
        match self {
            CompressionLevel::Fast => 3,
            CompressionLevel::Balanced => 9,
            CompressionLevel::Max => 15,
        }
    }
}

// ---------------------------------------------------------------------------
// 1. ZigZag and the total order of IEEE-754 words
// ---------------------------------------------------------------------------

/// 64-bit bitwise ZigZag encoder.
#[inline(always)]
pub fn zz64(d: i64) -> u64 {
    ((d as u64) << 1) ^ ((d >> 63) as u64)
}

/// 64-bit bitwise ZigZag decoder.
#[inline(always)]
pub fn uz64(z: u64) -> i64 {
    ((z >> 1) ^ 0u64.wrapping_sub(z & 1)) as i64
}

/// 32-bit bitwise ZigZag encoder.
#[inline(always)]
pub fn zz32(d: i32) -> u32 {
    ((d as u32) << 1) ^ ((d >> 31) as u32)
}

/// 32-bit bitwise ZigZag decoder.
#[inline(always)]
pub fn uz32(z: u32) -> i32 {
    ((z >> 1) ^ 0u32.wrapping_sub(z & 1)) as i32
}

/// Branchless 64-bit IEEE-754 sign-magnitude to total-order unsigned word bijection.
/// Collapses `-0.0` vs `+0.0` to distance 1 while preserving all 2^64 bit patterns.
#[inline(always)]
pub fn ieee_order_map64(bits: u64) -> u64 {
    bits ^ ((((bits as i64) >> 63) as u64) | 0x8000_0000_0000_0000)
}

/// Exact branchless inverse of `ieee_order_map64`.
#[inline(always)]
pub fn ieee_order_unmap64(u: u64) -> u64 {
    u ^ (((u >> 63).wrapping_sub(1)) | 0x8000_0000_0000_0000)
}

/// Branchless 32-bit IEEE-754 sign-magnitude to total-order unsigned word bijection.
#[inline(always)]
pub fn ieee_order_map32(bits: u32) -> u32 {
    bits ^ ((((bits as i32) >> 31) as u32) | 0x8000_0000)
}

/// Exact branchless inverse of `ieee_order_map32`.
#[inline(always)]
pub fn ieee_order_unmap32(u: u32) -> u32 {
    u ^ (((u >> 31).wrapping_sub(1)) | 0x8000_0000)
}

/// 64-bit word-space residual encoder (raw modular diff or IEEE total-order mode).
#[inline(always)]
pub fn word_encode_64(bx: u64, bp: u64, ordered: bool) -> u64 {
    if ordered {
        let diff = ieee_order_map64(bx).wrapping_sub(ieee_order_map64(bp)) as i64;
        zz64(diff)
    } else {
        let diff = bx.wrapping_sub(bp) as i64;
        zz64(diff)
    }
}

/// 64-bit word-space residual decoder (raw modular diff or IEEE total-order mode).
#[inline(always)]
pub fn word_decode_64(z: u64, bp: u64, ordered: bool) -> u64 {
    if ordered {
        let u = ieee_order_map64(bp).wrapping_add(uz64(z) as u64);
        ieee_order_unmap64(u)
    } else {
        bp.wrapping_add(uz64(z) as u64)
    }
}

/// 32-bit word-space residual encoder (raw modular diff or IEEE total-order mode).
#[inline(always)]
pub fn word_encode_32(bx: u32, bp: u32, ordered: bool) -> u32 {
    if ordered {
        let diff = ieee_order_map32(bx).wrapping_sub(ieee_order_map32(bp)) as i32;
        zz32(diff)
    } else {
        let diff = bx.wrapping_sub(bp) as i32;
        zz32(diff)
    }
}

/// 32-bit word-space residual decoder (raw modular diff or IEEE total-order mode).
#[inline(always)]
pub fn word_decode_32(z: u32, bp: u32, ordered: bool) -> u32 {
    if ordered {
        let u = ieee_order_map32(bp).wrapping_add(uz32(z) as u32);
        ieee_order_unmap32(u)
    } else {
        bp.wrapping_add(uz32(z) as u32)
    }
}

// ---------------------------------------------------------------------------
// 2. Byte-Shuffling & Adaptive Compression (Byte-Shuffled Zstd vs Pcodec 1.1)
// ---------------------------------------------------------------------------

const TAG_EMPTY: u8 = 0;
const TAG_SHUFFLE_ZSTD: u8 = 1;
const TAG_PCO: u8 = 2;

/// Transpose `n` elements of `elem_size` bytes into `elem_size` contiguous byte planes.
pub fn byte_shuffle(src: &[u8], elem_size: usize) -> Vec<u8> {
    if elem_size <= 1 || src.is_empty() {
        return src.to_vec();
    }
    let n = src.len() / elem_size;
    let mut dst = vec![0u8; src.len()];
    match elem_size {
        2 => {
            let (p0, p1) = dst.split_at_mut(n);
            for (i, chunk) in src.chunks_exact(2).enumerate() {
                p0[i] = chunk[0];
                p1[i] = chunk[1];
            }
        }
        4 => {
            let (p0, rest) = dst.split_at_mut(n);
            let (p1, rest) = rest.split_at_mut(n);
            let (p2, p3) = rest.split_at_mut(n);
            for (i, chunk) in src.chunks_exact(4).enumerate() {
                p0[i] = chunk[0];
                p1[i] = chunk[1];
                p2[i] = chunk[2];
                p3[i] = chunk[3];
            }
        }
        8 => {
            let (p0, rest) = dst.split_at_mut(n);
            let (p1, rest) = rest.split_at_mut(n);
            let (p2, rest) = rest.split_at_mut(n);
            let (p3, rest) = rest.split_at_mut(n);
            let (p4, rest) = rest.split_at_mut(n);
            let (p5, rest) = rest.split_at_mut(n);
            let (p6, p7) = rest.split_at_mut(n);
            for (i, chunk) in src.chunks_exact(8).enumerate() {
                p0[i] = chunk[0];
                p1[i] = chunk[1];
                p2[i] = chunk[2];
                p3[i] = chunk[3];
                p4[i] = chunk[4];
                p5[i] = chunk[5];
                p6[i] = chunk[6];
                p7[i] = chunk[7];
            }
        }
        w => {
            for (i, chunk) in src.chunks_exact(w).enumerate() {
                for b in 0..w {
                    dst[b * n + i] = chunk[b];
                }
            }
        }
    }
    dst
}

/// Inverse of `byte_shuffle`.
pub fn byte_unshuffle(src: &[u8], elem_size: usize) -> Vec<u8> {
    if elem_size <= 1 || src.is_empty() {
        return src.to_vec();
    }
    let n = src.len() / elem_size;
    let mut dst = vec![0u8; src.len()];
    match elem_size {
        2 => {
            let (p0, p1) = src.split_at(n);
            for (i, chunk) in dst.chunks_exact_mut(2).enumerate() {
                chunk[0] = p0[i];
                chunk[1] = p1[i];
            }
        }
        4 => {
            let (p0, rest) = src.split_at(n);
            let (p1, rest) = rest.split_at(n);
            let (p2, p3) = rest.split_at(n);
            for (i, chunk) in dst.chunks_exact_mut(4).enumerate() {
                chunk[0] = p0[i];
                chunk[1] = p1[i];
                chunk[2] = p2[i];
                chunk[3] = p3[i];
            }
        }
        8 => {
            let (p0, rest) = src.split_at(n);
            let (p1, rest) = rest.split_at(n);
            let (p2, rest) = rest.split_at(n);
            let (p3, rest) = rest.split_at(n);
            let (p4, rest) = rest.split_at(n);
            let (p5, rest) = rest.split_at(n);
            let (p6, p7) = rest.split_at(n);
            for (i, chunk) in dst.chunks_exact_mut(8).enumerate() {
                chunk[0] = p0[i];
                chunk[1] = p1[i];
                chunk[2] = p2[i];
                chunk[3] = p3[i];
                chunk[4] = p4[i];
                chunk[5] = p5[i];
                chunk[6] = p6[i];
                chunk[7] = p7[i];
            }
        }
        w => {
            for (i, chunk) in dst.chunks_exact_mut(w).enumerate() {
                for b in 0..w {
                    chunk[b] = src[b * n + i];
                }
            }
        }
    }
    dst
}

fn adaptive_compress_generic<T: Number + Copy>(
    slice: &[T],
    raw_bytes: &[u8],
    elem_size: usize,
    zstd_level: i32,
    pco_level: usize,
    allow_pco: bool,
) -> Result<Vec<u8>> {
    if slice.is_empty() {
        return Ok(vec![TAG_EMPTY]);
    }

    // Candidate A: byte-shuffled Zstandard
    let shuffled = byte_shuffle(raw_bytes, elem_size);
    let zstd_comp = zstd::bulk::compress(&shuffled, zstd_level)
        .map_err(|e| NovasaurError::Compression(format!("zstd compress failed: {e}")))?;

    let mut best = Vec::with_capacity(1 + 4 + zstd_comp.len());
    best.push(TAG_SHUFFLE_ZSTD);
    best.extend_from_slice(&(slice.len() as u32).to_le_bytes());
    best.extend_from_slice(&zstd_comp);

    // Candidate B: Pcodec 1.1
    if allow_pco {
        let cfg = ChunkConfig::default().with_compression_level(pco_level);
        if let Ok(pco_comp) = pco::standalone::simple_compress(slice, &cfg) {
            if 1 + pco_comp.len() < best.len() {
                let mut out = Vec::with_capacity(1 + pco_comp.len());
                out.push(TAG_PCO);
                out.extend_from_slice(&pco_comp);
                best = out;
            }
        }
    }

    Ok(best)
}

fn adaptive_decompress_generic<T, F>(payload: &[u8], elem_size: usize, from_le_bytes: F) -> Result<Vec<T>>
where
    T: Number + Copy,
    F: Fn(&[u8]) -> T,
{
    if payload.is_empty() {
        return Err(NovasaurError::InvalidPacket("empty adaptive payload".into()));
    }
    match payload[0] {
        TAG_EMPTY => Ok(Vec::new()),
        TAG_SHUFFLE_ZSTD => {
            if payload.len() < 5 {
                return Err(NovasaurError::InvalidPacket("truncated shuffle-zstd payload".into()));
            }
            let count = u32::from_le_bytes(payload[1..5].try_into().unwrap()) as usize;
            let expected_len = count
                .checked_mul(elem_size)
                .ok_or_else(|| NovasaurError::InvalidPacket("element count overflow".into()))?;
            let shuffled = zstd::bulk::decompress(&payload[5..], expected_len)
                .map_err(|e| NovasaurError::Compression(format!("zstd decompress failed: {e}")))?;
            if shuffled.len() != expected_len {
                return Err(NovasaurError::InvalidPacket(format!(
                    "shuffle-zstd length mismatch: got {}, expected {}",
                    shuffled.len(),
                    expected_len
                )));
            }
            let raw = byte_unshuffle(&shuffled, elem_size);
            let mut out = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(elem_size) {
                out.push(from_le_bytes(chunk));
            }
            Ok(out)
        }
        TAG_PCO => {
            let vals = pco::standalone::simple_decompress::<T>(&payload[1..])
                .map_err(|e| NovasaurError::Compression(format!("pco decompress failed: {e}")))?;
            Ok(vals)
        }
        tag => Err(NovasaurError::InvalidPacket(format!("unknown adaptive compression tag {tag}"))),
    }
}

pub fn adaptive_compress_u32(slice: &[u32], level: CompressionLevel) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    adaptive_compress_generic(slice, &raw, 4, level.shuffle_zstd_level(), level.pco_level(), true)
}

pub fn adaptive_decompress_u32(payload: &[u8]) -> Result<Vec<u32>> {
    adaptive_decompress_generic(payload, 4, |c| u32::from_le_bytes(c.try_into().unwrap()))
}

pub fn adaptive_compress_u64(slice: &[u64], level: CompressionLevel) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(slice.len() * 8);
    for &v in slice {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    adaptive_compress_generic(slice, &raw, 8, level.shuffle_zstd_level(), level.pco_level(), true)
}

pub fn adaptive_decompress_u64(payload: &[u8]) -> Result<Vec<u64>> {
    adaptive_decompress_generic(payload, 8, |c| u64::from_le_bytes(c.try_into().unwrap()))
}

pub fn adaptive_compress_i32(slice: &[i32], level: CompressionLevel) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    adaptive_compress_generic(slice, &raw, 4, level.shuffle_zstd_level(), level.pco_level(), true)
}

pub fn adaptive_decompress_i32(payload: &[u8]) -> Result<Vec<i32>> {
    adaptive_decompress_generic(payload, 4, |c| i32::from_le_bytes(c.try_into().unwrap()))
}

pub fn adaptive_compress_i64(slice: &[i64], level: CompressionLevel) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(slice.len() * 8);
    for &v in slice {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    adaptive_compress_generic(slice, &raw, 8, level.shuffle_zstd_level(), level.pco_level(), true)
}

pub fn adaptive_decompress_i64(payload: &[u8]) -> Result<Vec<i64>> {
    adaptive_decompress_generic(payload, 8, |c| i64::from_le_bytes(c.try_into().unwrap()))
}

pub fn adaptive_compress_f32(slice: &[f32], level: CompressionLevel) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(slice.len() * 4);
    let mut has_non_canon_nan = false;
    for &v in slice {
        let bits = v.to_bits();
        if v.is_nan() && bits != f32::NAN.to_bits() {
            has_non_canon_nan = true;
        }
        raw.extend_from_slice(&bits.to_le_bytes());
    }
    // Pcodec preserves -0.0/+0.0 and NaN bits on little-endian IEEE-754,
    // but guard custom NaN payloads via shuffle-zstd if present unless verified.
    adaptive_compress_generic(slice, &raw, 4, level.shuffle_zstd_level(), level.pco_level(), !has_non_canon_nan)
}

pub fn adaptive_decompress_f32(payload: &[u8]) -> Result<Vec<f32>> {
    adaptive_decompress_generic(payload, 4, |c| f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())))
}

pub fn adaptive_compress_f64(slice: &[f64], level: CompressionLevel) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(slice.len() * 8);
    let mut has_non_canon_nan = false;
    for &v in slice {
        let bits = v.to_bits();
        if v.is_nan() && bits != f64::NAN.to_bits() {
            has_non_canon_nan = true;
        }
        raw.extend_from_slice(&bits.to_le_bytes());
    }
    adaptive_compress_generic(slice, &raw, 8, level.shuffle_zstd_level(), level.pco_level(), !has_non_canon_nan)
}

pub fn adaptive_decompress_f64(payload: &[u8]) -> Result<Vec<f64>> {
    adaptive_decompress_generic(payload, 8, |c| f64::from_bits(u64::from_le_bytes(c.try_into().unwrap())))
}

impl TypedColumn {
    /// Returns `true` if any float element has its IEEE-754 MSB sign bit set (`-0.0`, negative
    /// numbers, `-Inf`, or negative-signed NaNs). When `false`, `ieee_order_map` merely flips a
    /// constant MSB on every element and produces identical statistics to `MODE_ADAPTIVE`.
    #[inline]
    pub fn has_negative_sign_bit(&self) -> bool {
        match self {
            TypedColumn::F32(v) => v.iter().any(|&x| (x.to_bits() >> 31) != 0),
            TypedColumn::F64(v) => v.iter().any(|&x| (x.to_bits() >> 63) != 0),
            _ => false,
        }
    }

    /// Compress this column using adaptive (byte-shuffled Zstd vs Pcodec 1.1) at `level`.
    pub fn adaptive_compress(&self, level: CompressionLevel) -> Result<Vec<u8>> {
        match self {
            TypedColumn::I32(v) => adaptive_compress_i32(v, level),
            TypedColumn::U32(v) => adaptive_compress_u32(v, level),
            TypedColumn::I64(v) => adaptive_compress_i64(v, level),
            TypedColumn::U64(v) => adaptive_compress_u64(v, level),
            TypedColumn::F32(v) => adaptive_compress_f32(v, level),
            TypedColumn::F64(v) => adaptive_compress_f64(v, level),
        }
    }

    /// Compress float column in IEEE-754 total-order unsigned word space at `level`.
    pub fn adaptive_compress_ordered(&self, level: CompressionLevel) -> Result<Option<Vec<u8>>> {
        match self {
            TypedColumn::F32(v) => {
                let ord: Vec<u32> = v.iter().map(|&x| ieee_order_map32(x.to_bits())).collect();
                Ok(Some(adaptive_compress_u32(&ord, level)?))
            }
            TypedColumn::F64(v) => {
                let ord: Vec<u64> = v.iter().map(|&x| ieee_order_map64(x.to_bits())).collect();
                Ok(Some(adaptive_compress_u64(&ord, level)?))
            }
            _ => Ok(None),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Cross-ISA Deterministic Parameterized Timeline Predictors
//    Strictly f64 `+`, `-`, `*`, `/` ONLY — never `.mul_add()`.
// ---------------------------------------------------------------------------

#[inline(always)]
fn predict_linear_64(vl_bits: u64, vr_bits: u64, tl: i64, tr: i64, ti: i64, is_float: bool) -> u64 {
    let dt = (tr as f64) - (tl as f64);
    if dt == 0.0 {
        return vl_bits;
    }
    let alpha = ((ti as f64) - (tl as f64)) / dt;
    if is_float {
        let vl = f64::from_bits(vl_bits);
        let vr = f64::from_bits(vr_bits);
        if vl.is_finite() && vr.is_finite() {
            let pred = vl + alpha * (vr - vl);
            if pred.is_finite() {
                pred.to_bits()
            } else {
                vl_bits
            }
        } else {
            vl_bits
        }
    } else {
        let vl = (vl_bits as i64) as f64;
        let vr = (vr_bits as i64) as f64;
        let pred = vl + alpha * (vr - vl);
        if pred.is_finite() && pred >= (i64::MIN as f64) && pred <= (i64::MAX as f64) {
            (libm::round(pred) as i64) as u64
        } else {
            vl_bits
        }
    }
}

#[inline(always)]
fn predict_linear_32(vl_bits: u32, vr_bits: u32, tl: i64, tr: i64, ti: i64, is_float: bool) -> u32 {
    let dt = (tr as f64) - (tl as f64);
    if dt == 0.0 {
        return vl_bits;
    }
    let alpha = ((ti as f64) - (tl as f64)) / dt;
    if is_float {
        let vl = f32::from_bits(vl_bits) as f64;
        let vr = f32::from_bits(vr_bits) as f64;
        if vl.is_finite() && vr.is_finite() {
            let pred = (vl + alpha * (vr - vl)) as f32;
            if pred.is_finite() {
                pred.to_bits()
            } else {
                vl_bits
            }
        } else {
            vl_bits
        }
    } else {
        let vl = (vl_bits as i32) as f64;
        let vr = (vr_bits as i32) as f64;
        let pred = vl + alpha * (vr - vl);
        if pred.is_finite() && pred >= (i32::MIN as f64) && pred <= (i32::MAX as f64) {
            (libm::round(pred) as i32) as u32
        } else {
            vl_bits
        }
    }
}

/// Cross-ISA deterministic dyadic linear interpolation encoder (64-bit words).
/// Emits residuals in coarse-to-fine pass order so tiny refinement residuals cluster together.
pub fn dyadic_linear_encode_64(values: &[u64], times: &[i64], max_stride: usize, is_float: bool) -> Vec<u64> {
    let n = values.len();
    assert_eq!(n, times.len(), "values and times must have equal length");
    if n == 0 {
        return Vec::new();
    }
    let stride = if max_stride == 0 { 64 } else { max_stride.next_power_of_two() };
    let mut out = Vec::with_capacity(n);

    // Pass 0: anchor points at 0, stride, 2*stride, ...
    let mut prev = 0u64;
    let mut i = 0;
    while i < n {
        out.push(word_encode_64(values[i], prev, is_float));
        prev = values[i];
        i += stride;
    }

    // Refinement passes: s = stride/2, stride/4, ..., 1
    let mut s = stride >> 1;
    while s >= 1 {
        let step = s << 1;
        let mut idx = s;
        while idx < n {
            let l = idx - s;
            let r = idx + s;
            let bp = if r < n {
                predict_linear_64(values[l], values[r], times[l], times[r], times[idx], is_float)
            } else {
                values[l]
            };
            out.push(word_encode_64(values[idx], bp, is_float));
            idx += step;
        }
        s >>= 1;
    }

    debug_assert_eq!(out.len(), n);
    out
}

/// Exact inverse of `dyadic_linear_encode_64`.
pub fn dyadic_linear_decode_64(residuals: &[u64], times: &[i64], max_stride: usize, is_float: bool) -> Vec<u64> {
    let n = residuals.len();
    assert_eq!(n, times.len(), "residuals and times must have equal length");
    if n == 0 {
        return Vec::new();
    }
    let stride = if max_stride == 0 { 64 } else { max_stride.next_power_of_two() };
    let mut out = vec![0u64; n];
    let mut pos = 0usize;

    // Pass 0: anchors
    let mut prev = 0u64;
    let mut i = 0;
    while i < n {
        let v = word_decode_64(residuals[pos], prev, is_float);
        pos += 1;
        out[i] = v;
        prev = v;
        i += stride;
    }

    // Refinement passes
    let mut s = stride >> 1;
    while s >= 1 {
        let step = s << 1;
        let mut idx = s;
        while idx < n {
            let l = idx - s;
            let r = idx + s;
            let bp = if r < n {
                predict_linear_64(out[l], out[r], times[l], times[r], times[idx], is_float)
            } else {
                out[l]
            };
            out[idx] = word_decode_64(residuals[pos], bp, is_float);
            pos += 1;
            idx += step;
        }
        s >>= 1;
    }

    debug_assert_eq!(pos, n);
    out
}

/// Cross-ISA deterministic dyadic linear interpolation encoder (32-bit words).
pub fn dyadic_linear_encode_32(values: &[u32], times: &[i64], max_stride: usize, is_float: bool) -> Vec<u32> {
    let n = values.len();
    assert_eq!(n, times.len(), "values and times must have equal length");
    if n == 0 {
        return Vec::new();
    }
    let stride = if max_stride == 0 { 64 } else { max_stride.next_power_of_two() };
    let mut out = Vec::with_capacity(n);

    let mut prev = 0u32;
    let mut i = 0;
    while i < n {
        out.push(word_encode_32(values[i], prev, is_float));
        prev = values[i];
        i += stride;
    }

    let mut s = stride >> 1;
    while s >= 1 {
        let step = s << 1;
        let mut idx = s;
        while idx < n {
            let l = idx - s;
            let r = idx + s;
            let bp = if r < n {
                predict_linear_32(values[l], values[r], times[l], times[r], times[idx], is_float)
            } else {
                values[l]
            };
            out.push(word_encode_32(values[idx], bp, is_float));
            idx += step;
        }
        s >>= 1;
    }

    debug_assert_eq!(out.len(), n);
    out
}

/// Exact inverse of `dyadic_linear_encode_32`.
pub fn dyadic_linear_decode_32(residuals: &[u32], times: &[i64], max_stride: usize, is_float: bool) -> Vec<u32> {
    let n = residuals.len();
    assert_eq!(n, times.len(), "residuals and times must have equal length");
    if n == 0 {
        return Vec::new();
    }
    let stride = if max_stride == 0 { 64 } else { max_stride.next_power_of_two() };
    let mut out = vec![0u32; n];
    let mut pos = 0usize;

    let mut prev = 0u32;
    let mut i = 0;
    while i < n {
        let v = word_decode_32(residuals[pos], prev, is_float);
        pos += 1;
        out[i] = v;
        prev = v;
        i += stride;
    }

    let mut s = stride >> 1;
    while s >= 1 {
        let step = s << 1;
        let mut idx = s;
        while idx < n {
            let l = idx - s;
            let r = idx + s;
            let bp = if r < n {
                predict_linear_32(out[l], out[r], times[l], times[r], times[idx], is_float)
            } else {
                out[l]
            };
            out[idx] = word_decode_32(residuals[pos], bp, is_float);
            pos += 1;
            idx += step;
        }
        s >>= 1;
    }

    debug_assert_eq!(pos, n);
    out
}

/// Entity-grouped causal lag-1 encoder (64-bit words).
pub fn entity_lag_encode_64(values: &[u64], entities: &[i64], is_float: bool) -> Vec<u64> {
    let n = values.len();
    assert_eq!(n, entities.len(), "values and entities must have equal length");
    let mut last: HashMap<i64, u64> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = entities[i];
        let bp = *last.get(&e).unwrap_or(&0);
        out.push(word_encode_64(values[i], bp, is_float));
        last.insert(e, values[i]);
    }
    out
}

/// Exact inverse of `entity_lag_encode_64`.
pub fn entity_lag_decode_64(residuals: &[u64], entities: &[i64], is_float: bool) -> Vec<u64> {
    let n = residuals.len();
    assert_eq!(n, entities.len(), "residuals and entities must have equal length");
    let mut last: HashMap<i64, u64> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = entities[i];
        let bp = *last.get(&e).unwrap_or(&0);
        let v = word_decode_64(residuals[i], bp, is_float);
        out.push(v);
        last.insert(e, v);
    }
    out
}

/// Entity-grouped causal lag-1 encoder (32-bit words).
pub fn entity_lag_encode_32(values: &[u32], entities: &[i64], is_float: bool) -> Vec<u32> {
    let n = values.len();
    assert_eq!(n, entities.len(), "values and entities must have equal length");
    let mut last: HashMap<i64, u32> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = entities[i];
        let bp = *last.get(&e).unwrap_or(&0);
        out.push(word_encode_32(values[i], bp, is_float));
        last.insert(e, values[i]);
    }
    out
}

/// Exact inverse of `entity_lag_encode_32`.
pub fn entity_lag_decode_32(residuals: &[u32], entities: &[i64], is_float: bool) -> Vec<u32> {
    let n = residuals.len();
    assert_eq!(n, entities.len(), "residuals and entities must have equal length");
    let mut last: HashMap<i64, u32> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = entities[i];
        let bp = *last.get(&e).unwrap_or(&0);
        let v = word_decode_32(residuals[i], bp, is_float);
        out.push(v);
        last.insert(e, v);
    }
    out
}

/// Entity-grouped causal linear extrapolation encoder (64-bit words) using both `times` and `entities`.
/// Predicts each entity's next sample linearly from its two most recent `(time, value)` points.
pub fn entity_linear_encode_64(values: &[u64], times: &[i64], entities: &[i64], is_float: bool) -> Vec<u64> {
    let n = values.len();
    assert_eq!(n, times.len());
    assert_eq!(n, entities.len());
    // Map entity -> (count, t_prev2, v_prev2, t_prev1, v_prev1)
    let mut hist: HashMap<i64, (u8, i64, u64, i64, u64)> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = entities[i];
        let t = times[i];
        let v = values[i];
        let bp = match hist.get(&e) {
            None => 0u64,
            Some(&(1, _, _, _, v1)) => v1,
            Some(&(_, t2, v2, t1, v1)) => predict_linear_64(v2, v1, t2, t1, t, is_float),
        };
        out.push(word_encode_64(v, bp, is_float));
        match hist.get_mut(&e) {
            None => {
                hist.insert(e, (1, 0, 0, t, v));
            }
            Some(entry) => {
                entry.0 = 2;
                entry.1 = entry.3;
                entry.2 = entry.4;
                entry.3 = t;
                entry.4 = v;
            }
        }
    }
    out
}

/// Exact inverse of `entity_linear_encode_64`.
pub fn entity_linear_decode_64(residuals: &[u64], times: &[i64], entities: &[i64], is_float: bool) -> Vec<u64> {
    let n = residuals.len();
    assert_eq!(n, times.len());
    assert_eq!(n, entities.len());
    let mut hist: HashMap<i64, (u8, i64, u64, i64, u64)> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = entities[i];
        let t = times[i];
        let bp = match hist.get(&e) {
            None => 0u64,
            Some(&(1, _, _, _, v1)) => v1,
            Some(&(_, t2, v2, t1, v1)) => predict_linear_64(v2, v1, t2, t1, t, is_float),
        };
        let v = word_decode_64(residuals[i], bp, is_float);
        out.push(v);
        match hist.get_mut(&e) {
            None => {
                hist.insert(e, (1, 0, 0, t, v));
            }
            Some(entry) => {
                entry.0 = 2;
                entry.1 = entry.3;
                entry.2 = entry.4;
                entry.3 = t;
                entry.4 = v;
            }
        }
    }
    out
}

/// Entity-grouped causal linear extrapolation encoder (32-bit words).
pub fn entity_linear_encode_32(values: &[u32], times: &[i64], entities: &[i64], is_float: bool) -> Vec<u32> {
    let n = values.len();
    assert_eq!(n, times.len());
    assert_eq!(n, entities.len());
    let mut hist: HashMap<i64, (u8, i64, u32, i64, u32)> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = entities[i];
        let t = times[i];
        let v = values[i];
        let bp = match hist.get(&e) {
            None => 0u32,
            Some(&(1, _, _, _, v1)) => v1,
            Some(&(_, t2, v2, t1, v1)) => predict_linear_32(v2, v1, t2, t1, t, is_float),
        };
        out.push(word_encode_32(v, bp, is_float));
        match hist.get_mut(&e) {
            None => {
                hist.insert(e, (1, 0, 0, t, v));
            }
            Some(entry) => {
                entry.0 = 2;
                entry.1 = entry.3;
                entry.2 = entry.4;
                entry.3 = t;
                entry.4 = v;
            }
        }
    }
    out
}

/// Exact inverse of `entity_linear_encode_32`.
pub fn entity_linear_decode_32(residuals: &[u32], times: &[i64], entities: &[i64], is_float: bool) -> Vec<u32> {
    let n = residuals.len();
    assert_eq!(n, times.len());
    assert_eq!(n, entities.len());
    let mut hist: HashMap<i64, (u8, i64, u32, i64, u32)> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = entities[i];
        let t = times[i];
        let bp = match hist.get(&e) {
            None => 0u32,
            Some(&(1, _, _, _, v1)) => v1,
            Some(&(_, t2, v2, t1, v1)) => predict_linear_32(v2, v1, t2, t1, t, is_float),
        };
        let v = word_decode_32(residuals[i], bp, is_float);
        out.push(v);
        match hist.get_mut(&e) {
            None => {
                hist.insert(e, (1, 0, 0, t, v));
            }
            Some(entry) => {
                entry.0 = 2;
                entry.1 = entry.3;
                entry.2 = entry.4;
                entry.3 = t;
                entry.4 = v;
            }
        }
    }
    out
}
