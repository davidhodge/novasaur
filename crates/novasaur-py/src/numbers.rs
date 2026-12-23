//! Number arrays: pcodec, or Zstandard on shuffled bytes.

use crate::pages::zstd_compress;
use crate::support::run_with_threads;
use pco::standalone::{simple_compress, simple_decompress};
use pco::{ChunkConfig, PagingSpec};
use rayon::prelude::*;

pub fn byte_transpose_encode(raw: &[u8], itemsize: usize) -> Vec<u8> {
    let n_elem = raw.len() / itemsize;
    let mut out = vec![0u8; raw.len()];
    for i in 0..n_elem {
        let base = i * itemsize;
        for b in 0..itemsize {
            out[b * n_elem + i] = raw[base + b];
        }
    }
    out
}

pub fn byte_transpose_decode(trans: &[u8], itemsize: usize) -> Vec<u8> {
    let n_elem = trans.len() / itemsize;
    let mut out = vec![0u8; trans.len()];
    for i in 0..n_elem {
        let base = i * itemsize;
        for b in 0..itemsize {
            out[base + b] = trans[b * n_elem + i];
        }
    }
    out
}

pub fn pco_compress_typed<T: pco::data_types::Number>(
    slice: &[T],
    level: usize,
    page_size: Option<usize>,
) -> Result<Vec<u8>, String> {
    let mut cfg = ChunkConfig::default().with_compression_level(level);
    if let Some(ps) = page_size {
        cfg = cfg.with_paging_spec(PagingSpec::EqualPagesUpTo(ps));
    }
    simple_compress(slice, &cfg).map_err(|e| format!("pco compress error: {e}"))
}

#[allow(dead_code)]
pub fn pco_decompress_typed<T: pco::data_types::Number>(data: &[u8]) -> Result<Vec<T>, String> {
    simple_decompress::<T>(data).map_err(|e| format!("pco decompress error: {e}"))
}

pub fn encode_numbers_typed<T: pco::data_types::Number>(
    slice: &[T],
    raw: &[u8],
    itemsize: usize,
    method: &str,
    threads: usize,
) -> Result<Vec<u8>, String> {
    if slice.is_empty() {
        return Ok(vec![b'0']);
    }
    let build_z = || -> Result<Vec<u8>, String> {
        let shuffled = byte_transpose_encode(raw, itemsize);
        let zc = zstd_compress(&shuffled, 7)?;
        let mut out = Vec::with_capacity(1 + 4 + 4 + zc.len());
        out.push(b'z');
        out.extend_from_slice(&(shuffled.len() as u32).to_le_bytes());
        out.extend_from_slice(&(zc.len() as u32).to_le_bytes());
        out.extend_from_slice(&zc);
        Ok(out)
    };
    let build_p = || -> Result<Vec<u8>, String> {
        let pc = pco_compress_typed(slice, 8, None)?;
        let mut out = Vec::with_capacity(1 + 4 + pc.len());
        out.push(b'p');
        out.extend_from_slice(&(pc.len() as u32).to_le_bytes());
        out.extend_from_slice(&pc);
        Ok(out)
    };

    match method {
        "z" => build_z(),
        "p" => build_p(),
        _ => {
            let (rz, rp) = if threads == 1 || slice.len() < 4096 {
                (build_z(), build_p())
            } else {
                run_with_threads(threads, || rayon::join(build_z, build_p))
            };
            let bz = rz?;
            let bp = rp?;
            if bp.len() < bz.len() {
                Ok(bp)
            } else {
                Ok(bz)
            }
        }
    }
}

#[inline]
fn vec_to_le_bytes_f32(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[inline]
fn vec_to_le_bytes_f64(v: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[inline]
fn vec_to_le_bytes_i16(v: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[inline]
fn vec_to_le_bytes_u16(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[inline]
fn vec_to_le_bytes_i32(v: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[inline]
fn vec_to_le_bytes_u32(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[inline]
fn vec_to_le_bytes_i64(v: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[inline]
fn vec_to_le_bytes_u64(v: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn pco_decompress_any_bytes(buf: &[u8]) -> Result<Vec<u8>, String> {
    if let Ok(v) = pco_decompress_typed::<f32>(buf) {
        return Ok(vec_to_le_bytes_f32(&v));
    }
    if let Ok(v) = pco_decompress_typed::<f64>(buf) {
        return Ok(vec_to_le_bytes_f64(&v));
    }
    if let Ok(v) = pco_decompress_typed::<i64>(buf) {
        return Ok(vec_to_le_bytes_i64(&v));
    }
    if let Ok(v) = pco_decompress_typed::<u64>(buf) {
        return Ok(vec_to_le_bytes_u64(&v));
    }
    if let Ok(v) = pco_decompress_typed::<i32>(buf) {
        return Ok(vec_to_le_bytes_i32(&v));
    }
    if let Ok(v) = pco_decompress_typed::<u32>(buf) {
        return Ok(vec_to_le_bytes_u32(&v));
    }
    if let Ok(v) = pco_decompress_typed::<i16>(buf) {
        return Ok(vec_to_le_bytes_i16(&v));
    }
    if let Ok(v) = pco_decompress_typed::<u16>(buf) {
        return Ok(vec_to_le_bytes_u16(&v));
    }
    Err("pco_decompress_any_bytes: failed to decompress buffer with any pco dtype".to_string())
}

pub fn pco_decompress_batch(blobs: &[&[u8]], threads: usize) -> Result<Vec<Vec<u8>>, String> {
    if threads == 1 || blobs.len() < 2 {
        blobs.iter().map(|b| pco_decompress_any_bytes(b)).collect()
    } else {
        run_with_threads(threads, || blobs.par_iter().map(|b| pco_decompress_any_bytes(b)).collect())
    }
}
