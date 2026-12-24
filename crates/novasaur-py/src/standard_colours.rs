//! The two colour factors of the default level as streams.
//!
//! The predictor lives in `colours.rs`. This module stores its tables and residuals as
//! `standard/colours.py` did: the words of transits without an image fit as exceptions,
//! then per CCD the table, its setup, the residuals and the plain words. The along-scan
//! residuals go in blocks of 40, each plain or as differences, sorted by size.

use crate::blobs::{pack_array, Reader, NUMBERS_TIGHT};
use crate::colours::{colour12, colour13, encode_colour_across, encode_colour_along, Streams};
use crate::image_errors::block_means;
use crate::npy::{minimum, rint, to_i32};
use crate::sorting::{flip, radix_order};

const BLOCK: usize = 40;
const NAN32: u32 = 0x7FC0_0000;
/// Level of `streams.ZSTD_FAST`.
const ZSTD_FAST: i32 = 7;

/// ``streams.pack_bools``.
pub fn pack_bools(out: &mut Vec<u8>, b: &[bool]) -> Result<(), String> {
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    if b.is_empty() {
        return Ok(());
    }
    let bits: Vec<u8> =
        b.chunks(8).map(|c| c.iter().enumerate().fold(0u8, |a, (k, &v)| a | ((v as u8) << (7 - k)))).collect();
    let frame = crate::pages::zstd_compress(&bits, ZSTD_FAST)?;
    out.extend_from_slice(&(bits.len() as u32).to_le_bytes());
    out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    out.extend_from_slice(&frame);
    Ok(())
}

/// ``streams.unpack_bools``, with the number of values that the caller expects.
pub fn unpack_bools(r: &mut Reader, expect: Option<usize>) -> Result<Vec<bool>, String> {
    let count = r.u32()? as usize;
    if expect.is_some_and(|e| e != count) {
        return Err("Unexpected number of flags".into());
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let size = r.u32()? as usize;
    if size != count.div_ceil(8) {
        return Err("Damaged flags".into());
    }
    let bits = crate::pages::zstd_decompress_exact(r.blob()?, size)?;
    if bits.len() != size {
        return Err("Damaged flags".into());
    }
    Ok((0..count).map(|k| bits[k / 8] >> (7 - k % 8) & 1 != 0).collect())
}

/// ``streams.pack_exceptions``: position and value of every word that differs from the expected one.
pub fn pack_exceptions(out: &mut Vec<u8>, actual: &[u32], expected: impl Fn(usize) -> u32) -> Result<(), String> {
    let odd: Vec<u64> = (0..actual.len()).filter(|&k| actual[k] != expected(k)).map(|k| k as u64).collect();
    if odd.is_empty() {
        out.push(0);
        return Ok(());
    }
    out.push(1);
    pack_array(out, &odd, NUMBERS_TIGHT, None)?;
    pack_array(out, &odd.iter().map(|&k| actual[k as usize]).collect::<Vec<u32>>(), NUMBERS_TIGHT, None)
}

/// ``streams.unpack_exceptions`` into ``words``.
pub fn unpack_exceptions(r: &mut Reader, words: &mut [u32]) -> Result<(), String> {
    match r.take(1)?[0] {
        0 => Ok(()),
        1 => {
            let at = crate::blobs::decode_array::<u64>(r.blob()?)?;
            let values = r.array::<u32>(at.len())?;
            for (&k, v) in at.iter().zip(values) {
                *words.get_mut(k as usize).ok_or("Exception outside the column")? = v;
            }
            Ok(())
        }
        _ => Err("Unknown exception flag".into()),
    }
}

/// `standard.colours._pack_blocks`.
pub fn pack_blocks(out: &mut Vec<u8>, x: &[i32]) -> Result<(), String> {
    let n = x.len();
    out.extend_from_slice(&(n as u32).to_le_bytes());
    if n < BLOCK {
        return pack_array(out, x, NUMBERS_TIGHT, None);
    }
    let mut plain = x.to_vec();
    plain.resize(n.div_ceil(BLOCK) * BLOCK, 0);
    let d: Vec<i32> = (0..plain.len()).map(|k| plain[k].wrapping_sub(if k == 0 { 0 } else { plain[k - 1] })).collect();
    let (scale_plain, scale_stepped) = block_means(&plain, &d);
    let blocks = plain.len() / BLOCK;
    let use_: Vec<bool> = (0..blocks).map(|b| scale_stepped[b] + 0.5 / (BLOCK as f64) < scale_plain[b]).collect();
    let size: Vec<i32> = (0..blocks).map(|b| to_i32(rint(1.5 * minimum(scale_plain[b], scale_stepped[b])))).collect();
    for b in (0..blocks).filter(|&b| use_[b]) {
        plain[b * BLOCK..(b + 1) * BLOCK].copy_from_slice(&d[b * BLOCK..(b + 1) * BLOCK]);
    }
    pack_bools(out, &use_)?;
    pack_array(out, &size, NUMBERS_TIGHT, None)?;
    let order = radix_order(&size.iter().map(|&s| flip(s as i64)).collect::<Vec<u64>>());
    let sorted: Vec<i32> =
        order.iter().flat_map(|&b| plain[b as usize * BLOCK..(b as usize + 1) * BLOCK].iter().copied()).collect();
    pack_array(out, &sorted, NUMBERS_TIGHT, Some(32768))
}

/// `standard.colours._unpack_blocks`.
pub fn unpack_blocks(r: &mut Reader) -> Result<Vec<i32>, String> {
    let n = r.u32()? as usize;
    if n < BLOCK {
        return r.array::<i32>(n);
    }
    let blocks = n.div_ceil(BLOCK);
    let use_ = unpack_bools(r, Some(blocks))?;
    let size = r.array::<i32>(blocks)?;
    let d = r.array::<i32>(blocks * BLOCK)?;
    let order = radix_order(&size.iter().map(|&s| flip(s as i64)).collect::<Vec<u64>>());
    let mut x = vec![0i32; blocks * BLOCK];
    for (p, &b) in order.iter().enumerate() {
        x[b as usize * BLOCK..(b as usize + 1) * BLOCK].copy_from_slice(&d[p * BLOCK..(p + 1) * BLOCK]);
    }
    // Cumulative sum that starts again after every plain block.
    let mut total = vec![0i32; x.len()];
    let mut running = 0i32;
    for (t, &v) in total.iter_mut().zip(&x) {
        running = running.wrapping_add(v);
        *t = running;
    }
    let mut offset = 0i32;
    for b in 0..blocks {
        let last = (b + 1) * BLOCK - 1;
        if use_[b] {
            for k in b * BLOCK..=last {
                x[k] = total[k].wrapping_sub(offset);
            }
        } else {
            offset = total[last].wrapping_sub(x[last]);
        }
    }
    x.truncate(n);
    Ok(x)
}

/// The columns that both directions of the predictor share (`standard.colours.native_inputs`).
pub struct Inputs<'a> {
    pub ok: &'a [u8],
    pub m: &'a [u8],
    pub gates: &'a [i32],
    pub transit_id: &'a [i64],
    pub t: &'a [i64],
    pub zeta: &'a [f32],
    pub rate: &'a [f32],
    pub window: &'a [f32],
    pub g_class: &'a [i32],
}

impl Inputs<'_> {
    fn check(&self) -> Result<usize, String> {
        let n = self.transit_id.len();
        let wide = [self.ok.len(), self.m.len(), self.gates.len(), self.t.len(), self.window.len()];
        if wide.iter().any(|&l| l != 10 * n) || [self.zeta.len(), self.rate.len(), self.g_class.len()] != [n; 3] {
            return Err("colours: columns of different lengths".into());
        }
        Ok(n)
    }
}

/// ``standard.colours.pack_colours``: the stream of one factor and, for the along-scan one, its shift.
pub fn encode(
    factor: &[f32],
    x: &Inputs,
    shift: Option<&[f64]>,
    threads: usize,
) -> Result<(Vec<u8>, Option<Vec<f64>>), String> {
    let n = x.check()?;
    if factor.len() != 10 * n || shift.is_some_and(|s| s.len() != 10 * n) {
        return Err("colours: ten factors per transit".into());
    }
    let across = shift.is_some();
    let blank = if across { NAN32 } else { 0 };
    let missing: Vec<u32> = (0..10 * n).filter(|&k| x.ok[k] == 0).map(|k| factor[k].to_bits()).collect();
    let mut out = Vec::new();
    pack_exceptions(&mut out, &missing, |_| blank)?;
    let (tables, setup, residual, plain, along) = match shift {
        Some(s) => {
            let (a, b, c, d) = encode_colour_across(
                factor,
                x.ok,
                x.m,
                x.gates,
                x.transit_id,
                x.t,
                x.zeta,
                x.rate,
                x.window,
                x.g_class,
                s,
                threads,
            );
            (a, b, c, d, None)
        }
        None => {
            let (a, b, c, d, e) = encode_colour_along(
                factor,
                x.ok,
                x.m,
                x.gates,
                x.transit_id,
                x.t,
                x.zeta,
                x.rate,
                x.window,
                x.g_class,
                threads,
            );
            (a, b, c, d, Some(e))
        }
    };
    let transposed = |v: &[f32]| -> Vec<f32> {
        let rows = v.len() / 3;
        (0..3).flat_map(|k| (0..rows).map(move |r| (r, k))).map(|(r, k)| v[r * 3 + k]).collect()
    };
    for c in 0..10 {
        pack_array(&mut out, &transposed(&tables[c]), NUMBERS_TIGHT, None)?;
        pack_array(&mut out, &transposed(&setup[c]), NUMBERS_TIGHT, None)?;
        if across && c > 0 {
            pack_array(&mut out, &residual[c], NUMBERS_TIGHT, None)?;
        } else {
            pack_blocks(&mut out, &residual[c])?;
        }
        pack_array(&mut out, &plain[c], NUMBERS_TIGHT, None)?;
    }
    Ok((out, along))
}

/// ``standard.colours.unpack_colours``: the words of the factor and, for the along-scan one, its shift.
pub fn decode(
    data: &[u8],
    x: &Inputs,
    shift: Option<&[f64]>,
    threads: usize,
) -> Result<(Vec<u32>, Option<Vec<f64>>), String> {
    let n = x.check()?;
    if shift.is_some_and(|s| s.len() != 10 * n) {
        return Err("colours: ten shifts per transit".into());
    }
    let across = shift.is_some();
    let blank = if across { NAN32 } else { 0 };
    let mut r = Reader::new(data);
    let missing: Vec<usize> = (0..10 * n).filter(|&k| x.ok[k] == 0).collect();
    let mut other = vec![blank; missing.len()];
    unpack_exceptions(&mut r, &mut other)?;
    let mut words = vec![blank; 10 * n];
    for (&k, &v) in missing.iter().zip(&other) {
        words[k] = v;
    }
    let untransposed = |v: Vec<f32>| -> Result<Vec<f32>, String> {
        if v.len() % 3 != 0 {
            return Err("colours: damaged table".into());
        }
        let rows = v.len() / 3;
        Ok((0..rows).flat_map(|r| (0..3).map(move |k| (r, k))).map(|(r, k)| v[k * rows + r]).collect())
    };
    let (mut tables, mut setup, mut residual, mut plain) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for c in 0..10 {
        tables.push(untransposed(crate::blobs::decode_array::<f32>(r.blob()?)?)?);
        setup.push(untransposed(crate::blobs::decode_array::<f32>(r.blob()?)?)?);
        residual.push(if across && c > 0 {
            crate::blobs::decode_array::<i32>(r.blob()?)?
        } else {
            unpack_blocks(&mut r)?
        });
        plain.push(crate::blobs::decode_array::<u32>(r.blob()?)?);
    }
    r.finished().map_err(|_| "Unexpected bytes after the colour factors".to_string())?;
    let s = Streams {
        grp: tables.iter().map(|v| v.as_slice()).collect(),
        cfg: setup.iter().map(|v| v.as_slice()).collect(),
        delta: residual.iter().map(|v| v.as_slice()).collect(),
        raw: plain.iter().map(|v| v.as_slice()).collect(),
    };
    let along = match shift {
        Some(d) => {
            colour13(
                &mut words,
                &s,
                x.ok,
                x.m,
                x.gates,
                x.transit_id,
                x.t,
                x.zeta,
                x.rate,
                x.window,
                x.g_class,
                d,
                threads,
            )?;
            None
        }
        None => Some(colour12(
            &mut words,
            &s,
            x.ok,
            x.m,
            x.gates,
            x.transit_id,
            x.t,
            x.zeta,
            x.rate,
            x.window,
            x.g_class,
            threads,
        )?),
    };
    Ok((words, along))
}

// Python ------------------------------------------------------------------------------------

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

type PyInputs<'py> = (
    PyReadonlyArray2<'py, u8>,
    PyReadonlyArray2<'py, u8>,
    PyReadonlyArray2<'py, i32>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray2<'py, i64>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray2<'py, f32>,
    PyReadonlyArray1<'py, i32>,
);

fn view<'a>(p: &'a PyInputs<'_>) -> PyResult<Inputs<'a>> {
    Ok(Inputs {
        ok: p.0.as_slice()?,
        m: p.1.as_slice()?,
        gates: p.2.as_slice()?,
        transit_id: p.3.as_slice()?,
        t: p.4.as_slice()?,
        zeta: p.5.as_slice()?,
        rate: p.6.as_slice()?,
        window: p.7.as_slice()?,
        g_class: p.8.as_slice()?,
    })
}

fn table<'py, T: numpy::Element>(py: Python<'py>, v: Vec<T>) -> PyResult<Bound<'py, PyArray2<T>>> {
    let n = v.len() / 10;
    numpy::ndarray::Array2::from_shape_vec((n, 10), v)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (factor, inputs, shift = None, threads = 0))]
#[allow(clippy::type_complexity)]
fn encode_colour_stream<'py>(
    py: Python<'py>,
    factor: PyReadonlyArray2<'py, f32>,
    inputs: PyInputs<'py>,
    shift: Option<PyReadonlyArray2<'py, f64>>,
    threads: usize,
) -> PyResult<(Bound<'py, PyBytes>, Option<Bound<'py, PyArray2<f64>>>)> {
    let x = view(&inputs)?;
    let factor = factor.as_slice()?;
    let shift = shift.as_ref().map(|s| s.as_slice()).transpose()?;
    let (out, along) = py.allow_threads(|| encode(factor, &x, shift, threads)).map_err(PyValueError::new_err)?;
    Ok((PyBytes::new(py, &out), along.map(|a| table(py, a)).transpose()?))
}

#[pyfunction]
#[pyo3(signature = (data, inputs, shift = None, threads = 0))]
#[allow(clippy::type_complexity)]
fn decode_colour_stream<'py>(
    py: Python<'py>,
    data: &[u8],
    inputs: PyInputs<'py>,
    shift: Option<PyReadonlyArray2<'py, f64>>,
    threads: usize,
) -> PyResult<(Bound<'py, PyArray2<u32>>, Option<Bound<'py, PyArray2<f64>>>)> {
    let x = view(&inputs)?;
    let shift = shift.as_ref().map(|s| s.as_slice()).transpose()?;
    let (words, along) = py.allow_threads(|| decode(data, &x, shift, threads)).map_err(PyValueError::new_err)?;
    Ok((table(py, words)?, along.map(|a| table(py, a)).transpose()?))
}

#[pyfunction]
#[pyo3(name = "pack_blocks")]
fn pack_blocks_py<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, i32>) -> PyResult<Bound<'py, PyBytes>> {
    let mut out = Vec::new();
    pack_blocks(&mut out, x.as_slice()?).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

/// The values from a buffer that starts with their blocks, and the bytes they took.
#[pyfunction]
#[pyo3(name = "unpack_blocks")]
fn unpack_blocks_py<'py>(py: Python<'py>, data: PyBuffer<u8>) -> PyResult<(Bound<'py, PyArray1<i32>>, usize)> {
    let bytes = crate::blobs::buffer_bytes(&data)?;
    let mut r = Reader::new(&bytes);
    let x = unpack_blocks(&mut r).map_err(PyValueError::new_err)?;
    Ok((x.into_pyarray(py), r.position()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_colour_stream, m)?)?;
    m.add_function(wrap_pyfunction!(decode_colour_stream, m)?)?;
    m.add_function(wrap_pyfunction!(pack_blocks_py, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_blocks_py, m)?)?;
    Ok(())
}
