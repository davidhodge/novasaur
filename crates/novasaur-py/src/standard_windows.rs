//! Columns that describe the observation windows: the across-scan rate, the window
//! position and the transit number.
//!
//! Each repeats the NumPy code of `windows.py` (`tests/reference/windows.py`) in its order
//! of operations, so that both write the same streams.

use crate::blobs::{pack_array, Reader, NUMBERS};
use crate::fits::least_squares;
use crate::npy::{halving, rint, sum3, to_i32};
use crate::positions::to_i64;
use crate::sorting::{flip, radix_order, rank_keys};

const GROUPS: usize = 16;
const PIXEL_TIME: f64 = 982800.01378;
const SLOT_BITS: u32 = 39;

/// Stable order of ``keys``, as `np.argsort(kind="stable")` of integers.
fn argsort(keys: impl Iterator<Item = i64>) -> Vec<usize> {
    radix_order(&keys.map(flip).collect::<Vec<u64>>()).into_iter().map(|i| i as usize).collect()
}

/// ``arithmetic.lexsort(minor, major)``.
fn lexsort(minor: &[i64], major: &[i64]) -> Vec<usize> {
    let o = argsort(minor.iter().copied());
    argsort(o.iter().map(|&i| major[i])).into_iter().map(|k| o[k]).collect()
}

// Across-scan rate --------------------------------------------------------------------------

fn rate_order(t: &[i64], row: &[i32], mode: u8) -> Vec<usize> {
    match mode {
        0 => argsort(t.iter().copied()),
        1 | 3 => lexsort(t, &row.iter().map(|&r| (r == 4) as i64).collect::<Vec<_>>()),
        _ => lexsort(t, &row.iter().map(|&r| r as i64).collect::<Vec<_>>()),
    }
}

/// `windows._rate_passes`. ``code(j, words, y)`` stores or restores ``y[j]``.
fn rate_passes(
    t: &[i64],
    y: &mut [f32],
    mode: u8,
    mut code: impl FnMut(&[usize], Option<&[i32]>, &mut [f32]) -> Result<(), String>,
) -> Result<(), String> {
    let n = t.len();
    for pass in halving(n) {
        let j = &pass.j;
        let Some((l, h)) = &pass.near else {
            code(j, None, y)?;
            continue;
        };
        let gap = j.first().copied().unwrap_or(1);
        let top = if n == 0 { 0 } else { (n - 1) / (2 * gap) * (2 * gap) };
        let mut words = Vec::with_capacity(j.len());
        for k in 0..j.len() {
            let (jj, ll, hh) = (j[k], l[k], h[k]);
            let dt = t[hh].wrapping_sub(t[ll]);
            let a = if dt > 0 { t[jj].wrapping_sub(t[ll]) as f64 / dt.max(1) as f64 } else { 0.0 };
            let (yl, yh) = (y[ll] as f64, y[hh] as f64);
            let mut pred = yl + (yh - yl) * a;
            if mode >= 3 {
                let lll = ll.saturating_sub(2 * gap);
                let hhh = (hh + 2 * gap).min(top);
                let (left, right) = (t[ll].wrapping_sub(t[lll]), t[hhh].wrapping_sub(t[hh]));
                let ok = dt > 0
                    && dt < 2_000_000_000
                    && left > 0
                    && right > 0
                    && left < 3_000_000_000
                    && right < 3_000_000_000;
                let slope = (yh - yl) / dt.max(1) as f64;
                let before = (yl - y[lll] as f64) / left.max(1) as f64;
                let after = (y[hhh] as f64 - yh) / right.max(1) as f64;
                let b0 = (slope - before) / dt.wrapping_add(left).max(1) as f64;
                let b1 = (after - slope) / dt.wrapping_add(right).max(1) as f64;
                let b = b0 + (b1 - b0) * t[jj].wrapping_sub(t[lll]) as f64 / t[hhh].wrapping_sub(t[lll]).max(1) as f64;
                let bend = b * t[jj].wrapping_sub(t[ll]) as f64 * t[jj].wrapping_sub(t[hh]) as f64;
                pred += if ok && bend.abs() < 0.25 * (yh - yl).abs() { bend } else { 0.0 };
            }
            words.push((pred as f32).to_bits() as i32);
        }
        code(j, Some(&words), y)?;
    }
    Ok(())
}

fn pack_rate_stream(out: &mut Vec<u8>, t: &[i64], rate: &[f32], mode: u8, order: &[usize]) -> Result<(), String> {
    let ts: Vec<i64> = order.iter().map(|&o| t[o]).collect();
    let mut y: Vec<f32> = order.iter().map(|&o| rate[o]).collect();
    rate_passes(&ts, &mut y, mode, |j, words, y| match words {
        None => pack_array(out, &j.iter().map(|&k| y[k]).collect::<Vec<f32>>(), NUMBERS, None),
        Some(w) => {
            let d: Vec<i32> = j.iter().zip(w).map(|(&k, &w)| (y[k].to_bits() as i32).wrapping_sub(w)).collect();
            pack_array(out, &d, NUMBERS, None)
        }
    })
}

/// ``windows.pack_rate``: the shortest of five streams behind a byte that names it.
pub fn encode_rate(t: &[i64], rate: &[f32], row: &[i32]) -> Result<Vec<u8>, String> {
    if rate.len() != t.len() || row.len() != t.len() {
        return Err("rate: columns of different lengths".into());
    }
    let orders = [rate_order(t, row, 0), rate_order(t, row, 1), rate_order(t, row, 2)];
    let mut best: Option<Vec<u8>> = None;
    for (mode, k) in [(0u8, 0usize), (1, 1), (2, 2), (3, 1), (4, 2)] {
        let mut stream = vec![mode];
        pack_rate_stream(&mut stream, t, rate, mode, &orders[k])?;
        if best.as_ref().is_none_or(|b| stream.len() < b.len()) {
            best = Some(stream);
        }
    }
    Ok(best.unwrap())
}

/// ``windows.unpack_rate``.
pub fn decode_rate(r: &mut Reader, t: &[i64], row: &[i32]) -> Result<Vec<f32>, String> {
    if row.len() != t.len() {
        return Err("rate: columns of different lengths".into());
    }
    let mode = r.take(1)?[0];
    if mode > 4 {
        return Err("rate: unknown stream".into());
    }
    let order = rate_order(t, row, mode);
    let ts: Vec<i64> = order.iter().map(|&o| t[o]).collect();
    let mut y = vec![0.0f32; t.len()];
    rate_passes(&ts, &mut y, mode, |j, words, y| {
        match words {
            None => {
                for (&k, v) in j.iter().zip(r.array::<f32>(j.len())?) {
                    y[k] = v;
                }
            }
            Some(w) => {
                for ((&k, &w), d) in j.iter().zip(w).zip(r.array::<i32>(j.len())?) {
                    y[k] = f32::from_bits(w.wrapping_add(d) as u32);
                }
            }
        }
        Ok(())
    })?;
    let mut out = vec![0.0f32; t.len()];
    for (p, &o) in order.iter().enumerate() {
        out[o] = y[p];
    }
    Ok(out)
}

// Across-scan window position ---------------------------------------------------------------

/// `windows._window_basis`.
struct Basis {
    group: Vec<usize>,
    valid: Vec<bool>,
    x: Vec<[f64; 3]>,
}

fn window_basis(f: &[u8], row: &[i32], zeta: &[f32], rate: &[f32], m: &[u8]) -> Result<Basis, String> {
    let n = f.len();
    if row.len() != n || rate.len() != n || m.len() != 10 * n {
        return Err("windows: columns of different lengths".into());
    }
    let valid: Vec<bool> = (0..n).map(|i| m[i * 10..i * 10 + 10].iter().any(|&b| b != 0)).collect();
    if zeta.len() != valid.iter().filter(|&&v| v).count() {
        return Err("windows: one field angle per transit with a scan angle".into());
    }
    let mut z = vec![0.0f64; n];
    for (i, &zv) in (0..n).filter(|&i| valid[i]).zip(zeta) {
        z[i] = crate::npy::nan_to_num_f32(zv) as f64;
    }
    let x = (0..n).map(|i| [1.0, z[i], crate::npy::nan_to_num_f32(rate[i]) as f64]).collect();
    let group = (0..n).map(|i| (f[i] != 0) as usize * 8 + (row[i] & 7) as usize).collect();
    Ok(Basis { group, valid, x })
}

fn window_centre(b: &Basis, betas: &[[f64; 3]]) -> Vec<i32> {
    (0..b.x.len())
        .map(|i| {
            if !b.valid[i] {
                return 0;
            }
            let (x, beta) = (&b.x[i], &betas[b.group[i]]);
            to_i32(rint(sum3(x[0] * beta[0], x[1] * beta[1], x[2] * beta[2])))
        })
        .collect()
}

fn window_orders(t: &[i64], b: &Basis, low: &[i32]) -> (Vec<usize>, Vec<usize>) {
    let t0: Vec<i64> = (0..b.x.len()).map(|i| t[i * 10]).collect();
    let first: Vec<i64> = (0..b.x.len()).map(|i| (b.group[i] * 2) as i64 + (low[i] & 1) as i64).collect();
    let rest: Vec<i64> = b.group.iter().map(|&g| g as i64).collect();
    (lexsort(&t0, &first), lexsort(&t0, &rest))
}

/// ``windows.pack_windows``: the column ``mu`` and the low twelve bits of the transit number.
pub fn encode_windows(
    mu: &[f32],
    t: &[i64],
    f: &[u8],
    row: &[i32],
    zeta: &[f32],
    rate: &[f32],
    m: &[u8],
    transit_id: &[i64],
) -> Result<Vec<u8>, String> {
    let b = window_basis(f, row, zeta, rate, m)?;
    let n = f.len();
    if mu.len() != 10 * n || t.len() != 10 * n || transit_id.len() != n {
        return Err("windows: columns of different lengths".into());
    }
    let low: Vec<i32> = transit_id.iter().map(|&v| (v & 4095) as i32).collect();
    let w: Vec<i32> = mu.iter().map(|&v| to_i32(v as f64)).collect();
    if w.iter().zip(mu).any(|(&a, &b)| (a as f32).to_bits() != b.to_bits()) {
        return Err("windows: positions that are not whole pixels".into());
    }
    let mut betas = [[0.0f64; 3]; GROUPS];
    for (g, beta) in betas.iter_mut().enumerate() {
        let ok: Vec<usize> = (0..n).filter(|&i| b.group[i] == g && b.valid[i]).collect();
        if ok.len() > 10 {
            let rows: Vec<f64> = ok.iter().flat_map(|&i| b.x[i]).collect();
            let y: Vec<f64> = ok.iter().map(|&i| low[i] as f64).collect();
            beta.copy_from_slice(&least_squares(&rows, 3, &y, 1.0e-12)?);
        }
    }
    let mut out: Vec<u8> = betas.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let centre = window_centre(&b, &betas);
    pack_array(&mut out, &(0..n).map(|i| low[i].wrapping_sub(centre[i])).collect::<Vec<i32>>(), NUMBERS, None)?;
    let even = |l: i32| l.wrapping_add(1) & !1;
    pack_array(
        &mut out,
        &(0..n).map(|i| w[i * 10 + 1].wrapping_sub(even(low[i]))).collect::<Vec<i32>>(),
        NUMBERS,
        None,
    )?;
    let (first, rest) = window_orders(t, &b, &low);
    let mut previous = 0i32;
    let steps: Vec<i32> = first
        .iter()
        .map(|&i| {
            let v = w[i * 10].wrapping_sub(w[i * 10 + 1]);
            let d = v.wrapping_sub(previous);
            previous = v;
            d
        })
        .collect();
    pack_array(&mut out, &steps, NUMBERS, None)?;
    let mut columns = Vec::with_capacity(8 * n);
    for c in 2..10 {
        let mut previous = 0i32;
        for &i in &rest {
            let v = w[i * 10 + c].wrapping_sub(low[i]);
            columns.push(v.wrapping_sub(previous));
            previous = v;
        }
    }
    pack_array(&mut out, &columns, NUMBERS, None)?;
    Ok(out)
}

/// ``windows.unpack_windows``: the column and the low bits of the transit number.
pub fn decode_windows(
    r: &mut Reader,
    t: &[i64],
    f: &[u8],
    row: &[i32],
    zeta: &[f32],
    rate: &[f32],
    m: &[u8],
) -> Result<(Vec<f32>, Vec<i32>), String> {
    let b = window_basis(f, row, zeta, rate, m)?;
    let n = f.len();
    if t.len() != 10 * n {
        return Err("windows: columns of different lengths".into());
    }
    let mut betas = [[0.0f64; 3]; GROUPS];
    for (k, bytes) in r.take(GROUPS * 24)?.chunks_exact(8).enumerate() {
        betas[k / 3][k % 3] = f64::from_le_bytes(bytes.try_into().unwrap());
    }
    let centre = window_centre(&b, &betas);
    let low: Vec<i32> = centre.iter().zip(r.array::<i32>(n)?).map(|(c, d)| c.wrapping_add(d)).collect();
    let mut w = vec![0i32; 10 * n];
    for (i, d) in r.array::<i32>(n)?.into_iter().enumerate() {
        w[i * 10 + 1] = (low[i].wrapping_add(1) & !1).wrapping_add(d);
    }
    let (first, rest) = window_orders(t, &b, &low);
    let mut total = 0i32;
    for (&i, d) in first.iter().zip(r.array::<i32>(n)?) {
        total = total.wrapping_add(d);
        w[i * 10] = w[i * 10 + 1].wrapping_add(total);
    }
    let steps = r.array::<i32>(8 * n)?;
    for c in 2..10 {
        let mut total = 0i32;
        for (p, &i) in rest.iter().enumerate() {
            total = total.wrapping_add(steps[(c - 2) * n + p]);
            w[i * 10 + c] = low[i].wrapping_add(total);
        }
    }
    Ok((w.into_iter().map(|v| v as f32).collect(), low))
}

// Transit number ------------------------------------------------------------------------------

/// `windows._Counter`: the high bits of a transit number count on-board time.
struct Counter {
    phase: Vec<f64>,
    slot: Vec<usize>,
    count: Vec<f64>,
    tail: Vec<i64>,
    base: Vec<i64>,
    side: Vec<i64>,
    band: Vec<i32>,
}

impl Counter {
    fn new(t: &[i64], f: &[u8], row: &[i32], low: &[i32]) -> Self {
        let n = f.len();
        let t0: Vec<i64> = (0..n).map(|i| t[i * 10]).collect();
        let (ranks, slots) = rank_keys(&t0.iter().map(|&v| v >> SLOT_BITS).collect::<Vec<i64>>());
        let slot: Vec<usize> = ranks.into_iter().map(|r| r as usize).collect();
        let mut count = vec![0.0f64; slots];
        for &s in &slot {
            count[s] += 1.0;
        }
        Counter {
            phase: t0.iter().map(|&v| v as f64 / PIXEL_TIME).collect(),
            slot,
            count,
            tail: (0..n)
                .map(|i| ((((f[i] != 0) as i64) * 8 + row[i] as i64) << 12).wrapping_add(low[i] as i64))
                .collect(),
            base: Vec::new(),
            side: Vec::new(),
            band: Vec::new(),
        }
    }

    fn align(&mut self, coarse: &[i64]) {
        let y: Vec<f64> = (0..self.phase.len()).map(|i| self.phase[i] + coarse[self.slot[i]] as f64 / 256.0).collect();
        self.base = y.iter().map(|&v| to_i64(rint(v))).collect();
        self.side = y.iter().zip(&self.base).map(|(&v, &b)| if v >= b as f64 { 1 } else { -1 }).collect();
        self.band = y.iter().zip(&self.base).map(|(&v, &b)| to_i32((v - b as f64).abs() * 8.0).min(3)).collect();
    }

    fn number(&self, i: usize, count: i64) -> i64 {
        (count.wrapping_mul(2457).wrapping_add(890).div_euclid(512) << 17).wrapping_add(self.tail[i])
    }
}

/// ``windows.pack_transit_ids``.
pub fn encode_transit_ids(transit_id: &[i64], t: &[i64], f: &[u8], row: &[i32]) -> Result<Vec<u8>, String> {
    let n = transit_id.len();
    if t.len() != 10 * n || f.len() != n || row.len() != n {
        return Err("transit ids: columns of different lengths".into());
    }
    let low: Vec<i32> = transit_id.iter().map(|&v| (v & 4095) as i32).collect();
    let mut c = Counter::new(t, f, row, &low);
    let count: Vec<i64> = transit_id.iter().map(|&v| (v >> 17).wrapping_mul(512).div_euclid(2457)).collect();
    let total = crate::npy::bincount(&c.slot, |i| count[i] as f64 - c.phase[i], c.count.len());
    let coarse: Vec<i64> = total.iter().zip(&c.count).map(|(s, k)| to_i64(rint(s / k * 256.0))).collect();
    c.align(&coarse);
    let error: Vec<i64> = (0..n).map(|i| count[i].wrapping_sub(c.base[i]).wrapping_mul(c.side[i])).collect();
    let mut out = Vec::new();
    pack_array(&mut out, &coarse, NUMBERS, None)?;
    for b in 0..4 {
        pack_array(
            &mut out,
            &(0..n).filter(|&i| c.band[i] == b).map(|i| error[i]).collect::<Vec<i64>>(),
            NUMBERS,
            None,
        )?;
    }
    pack_array(
        &mut out,
        &(0..n).map(|i| transit_id[i].wrapping_sub(c.number(i, count[i]))).collect::<Vec<i64>>(),
        NUMBERS,
        None,
    )?;
    Ok(out)
}

/// ``windows.unpack_transit_ids``.
pub fn decode_transit_ids(r: &mut Reader, t: &[i64], f: &[u8], row: &[i32], low: &[i32]) -> Result<Vec<i64>, String> {
    let n = f.len();
    if t.len() != 10 * n || row.len() != n || low.len() != n {
        return Err("transit ids: columns of different lengths".into());
    }
    let mut c = Counter::new(t, f, row, low);
    c.align(&r.array::<i64>(c.count.len())?);
    let mut error = vec![0i64; n];
    for b in 0..4 {
        let at: Vec<usize> = (0..n).filter(|&i| c.band[i] == b).collect();
        for (&i, v) in at.iter().zip(r.array::<i64>(at.len())?) {
            error[i] = v;
        }
    }
    if c.band.iter().any(|b| !(0..4).contains(b)) {
        return Err("transit ids: a count outside every band".into());
    }
    let rest = r.array::<i64>(n)?;
    Ok((0..n)
        .map(|i| c.number(i, c.base[i].wrapping_add(error[i].wrapping_mul(c.side[i]))).wrapping_add(rest[i]))
        .collect())
}

// Python ------------------------------------------------------------------------------------

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

#[pyfunction]
fn encode_rate_stream<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, i64>,
    rate: PyReadonlyArray1<'py, f32>,
    row: PyReadonlyArray1<'py, i32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (t, rate, row) = (t.as_slice()?, rate.as_slice()?, row.as_slice()?);
    let out = py.allow_threads(|| encode_rate(t, rate, row)).map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn decode_rate_stream<'py>(
    py: Python<'py>,
    data: PyBuffer<u8>,
    t: PyReadonlyArray1<'py, i64>,
    row: PyReadonlyArray1<'py, i32>,
) -> PyResult<(Bound<'py, PyArray1<f32>>, usize)> {
    let bytes = crate::blobs::buffer_bytes(&data)?;
    let (t, row) = (t.as_slice()?, row.as_slice()?);
    let mut r = Reader::new(&bytes);
    let out = py.allow_threads(|| decode_rate(&mut r, t, row)).map_err(err)?;
    Ok((out.into_pyarray(py), r.position()))
}

type PyBasis<'py> = (
    PyReadonlyArray1<'py, u8>,
    PyReadonlyArray1<'py, i32>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray2<'py, u8>,
);

#[pyfunction]
fn encode_window_stream<'py>(
    py: Python<'py>,
    mu: PyReadonlyArray2<'py, f32>,
    t: PyReadonlyArray2<'py, i64>,
    basis: PyBasis<'py>,
    transit_id: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (mu, t, tid) = (mu.as_slice()?, t.as_slice()?, transit_id.as_slice()?);
    let (f, row, zeta, rate, m) =
        (basis.0.as_slice()?, basis.1.as_slice()?, basis.2.as_slice()?, basis.3.as_slice()?, basis.4.as_slice()?);
    let out = py.allow_threads(|| encode_windows(mu, t, f, row, zeta, rate, m, tid)).map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn decode_window_stream<'py>(
    py: Python<'py>,
    data: PyBuffer<u8>,
    t: PyReadonlyArray2<'py, i64>,
    basis: PyBasis<'py>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<i32>>, usize)> {
    let bytes = crate::blobs::buffer_bytes(&data)?;
    let t = t.as_slice()?;
    let (f, row, zeta, rate, m) =
        (basis.0.as_slice()?, basis.1.as_slice()?, basis.2.as_slice()?, basis.3.as_slice()?, basis.4.as_slice()?);
    let mut r = Reader::new(&bytes);
    let (w, low) = py.allow_threads(|| decode_windows(&mut r, t, f, row, zeta, rate, m)).map_err(err)?;
    let n = low.len();
    let w = numpy::ndarray::Array2::from_shape_vec((n, 10), w).map_err(|e| err(e.to_string()))?;
    Ok((w.into_pyarray(py), low.into_pyarray(py), r.position()))
}

#[pyfunction]
fn encode_transit_id_stream<'py>(
    py: Python<'py>,
    transit_id: PyReadonlyArray1<'py, i64>,
    t: PyReadonlyArray2<'py, i64>,
    f: PyReadonlyArray1<'py, u8>,
    row: PyReadonlyArray1<'py, i32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (tid, t, f, row) = (transit_id.as_slice()?, t.as_slice()?, f.as_slice()?, row.as_slice()?);
    let out = py.allow_threads(|| encode_transit_ids(tid, t, f, row)).map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn decode_transit_id_stream<'py>(
    py: Python<'py>,
    data: PyBuffer<u8>,
    t: PyReadonlyArray2<'py, i64>,
    f: PyReadonlyArray1<'py, u8>,
    row: PyReadonlyArray1<'py, i32>,
    low: PyReadonlyArray1<'py, i32>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, usize)> {
    let bytes = crate::blobs::buffer_bytes(&data)?;
    let (t, f, row, low) = (t.as_slice()?, f.as_slice()?, row.as_slice()?, low.as_slice()?);
    let mut r = Reader::new(&bytes);
    let out = py.allow_threads(|| decode_transit_ids(&mut r, t, f, row, low)).map_err(err)?;
    Ok((out.into_pyarray(py), r.position()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_rate_stream, m)?)?;
    m.add_function(wrap_pyfunction!(decode_rate_stream, m)?)?;
    m.add_function(wrap_pyfunction!(encode_window_stream, m)?)?;
    m.add_function(wrap_pyfunction!(decode_window_stream, m)?)?;
    m.add_function(wrap_pyfunction!(encode_transit_id_stream, m)?)?;
    m.add_function(wrap_pyfunction!(decode_transit_id_stream, m)?)?;
    Ok(())
}
