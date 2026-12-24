//! Expected image errors and the orders in which their residuals are coded.

use crate::fits::{normal_equations_inner, predict_rows_inner};
use crate::lanes::{lanes, pick, Lane, LANES};
use crate::maths::det_solve_small;
use crate::positions::nan_to_num;
use crate::sorting::{median_f64_inplace, radix_argsort};
use crate::support::{bad, run_with_threads};
use numpy::ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;

pub fn error_offset_table(
    l_mat: &[f64],     // (n, 10)
    pos_fin: &[u8],    // (n, 10)
    af_mean: &[f64],   // (n,)
    fov_row: &[i64],   // (n,)
    gate_clip: &[i64], // (n, 10)
    mb_c: &[i64],      // (n,)
    threads: usize,
) -> Vec<f32> {
    let n = af_mean.len();
    let compute_ccd = |c: usize| -> Vec<f32> {
        let mut tbl = vec![0.0f32; 1248];
        let mut mb_vecs: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::new());
        let mut buckets: Vec<Vec<f64>> = (0..1248).map(|_| Vec::new()).collect();
        let mut any_ok = false;

        for i in 0..n {
            let idx = i * 10 + c;
            if pos_fin[idx] != 0 && af_mean[i].is_finite() {
                any_ok = true;
                let diff = l_mat[idx] - af_mean[i];
                let mbi = mb_c[i] as usize;
                mb_vecs[mbi].push(diff);
                let k = ((fov_row[i] * 13 + gate_clip[idx]) * 6 + mb_c[i]) as usize;
                buckets[k].push(diff);
            }
        }
        if !any_ok {
            return tbl;
        }
        for mbi in 0..6 {
            if !mb_vecs[mbi].is_empty() {
                let med = median_f64_inplace(&mut mb_vecs[mbi]) as f32;
                for idx in (mbi..1248).step_by(6) {
                    tbl[idx] = med;
                }
            }
        }
        for (k, bvec) in buckets.iter_mut().enumerate() {
            if !bvec.is_empty() {
                let mid = bvec.len() / 2;
                bvec.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                tbl[k] = bvec[mid] as f32;
            }
        }
        tbl
    };

    let cols: Vec<Vec<f32>> = if threads == 1 {
        (0..10).map(compute_ccd).collect()
    } else {
        run_with_threads(threads, || (0..10).into_par_iter().map(compute_ccd).collect())
    };
    let mut out = Vec::with_capacity(10 * 1248);
    for col in cols {
        out.extend_from_slice(&col);
    }
    out
}

/// `np.spacing` of a float32: the step away from zero, with the sign of `x`.
#[inline(always)]
fn spacing_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() + 1) - x
}

#[inline(always)]
fn rounding_inner(value: &[f64], ip: &[f64], scale: f64, pred: &mut [f32], sign: &mut [i32], key: &mut [u64]) {
    for i in 0..value.len() {
        let v = value[i];
        let p = v as f32;
        let step = spacing_f32(p) as f64;
        pred[i] = p;
        sign[i] = if v >= p as f64 { 1 } else { -1 };
        let frac = ((v - p as f64) / step).abs();
        let floor = if v > 1e-9 || v.is_nan() { v } else { 1e-9 };
        let ratio = (spacing_f32(ip[i] as f32) as f64 * ip[i] / (floor * step)).abs();
        let ratio = if ratio < 0.01 {
            0.01
        } else if ratio > 3.0 {
            3.0
        } else {
            ratio
        };
        let adjusted = (0.5 - frac) / (ratio * ratio + scale).sqrt();
        let k = (nan_to_num(adjusted) * 32.0).round_ties_even();
        // the x86-64 cast to int32: out of range gives the minimum
        let k = if k.abs() < 2147483648.0 { k as i32 } else { i32::MIN };
        key[i] = (k as i64 - i32::MIN as i64) as u64;
    }
}

dispatch!(pub(crate) fn rounding_keys = rounding_inner(
    value: &[f64], ip: &[f64], scale: f64, pred: &mut [f32], sign: &mut [i32], key: &mut [u64]));

/// Nearest float32 of each value, the side it was rounded from, and the order
/// by distance to the rounding boundary.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn rounding_order<'py>(
    py: Python<'py>,
    value: PyReadonlyArray1<'py, f64>,
    ip: PyReadonlyArray1<'py, f64>,
    scale: f64,
) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i64>>)> {
    let (value, ip) = (value.as_slice()?, ip.as_slice()?);
    let n = value.len();
    if ip.len() != n {
        return Err(bad("rounding order: lengths differ"));
    }
    let (pred, sign, order) = py.allow_threads(|| {
        let (mut pred, mut sign, mut key) = (vec![0.0; n], vec![0; n], vec![0; n]);
        rounding_keys(value, ip, scale, &mut pred, &mut sign, &mut key);
        let order: Vec<i64> = radix_argsort(&key).into_iter().map(i64::from).collect();
        (pred, sign, order)
    });
    Ok((
        Array1::from_vec(pred).into_pyarray(py),
        Array1::from_vec(sign).into_pyarray(py),
        Array1::from_vec(order).into_pyarray(py),
    ))
}

/// log2(1 + k) for small k, from the same libm call as `arithmetic.log2`.
fn log2_table() -> &'static [f64] {
    static TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| (0..1_u32 << 16).map(|k| libm::log2(1.0 + k as f64)).collect())
}

/// Mean of log2(1 + |v|) over each block of 40 values, for the values and for their
/// first differences. Sums follow NumPy's eight running lanes.
pub(crate) fn block_means(values: &[i32], diffs: &[i32]) -> (Vec<f64>, Vec<f64>) {
    let table = log2_table();
    let mean = |v: &[i32]| -> Vec<f64> {
        v.chunks_exact(40)
            .map(|block| {
                let mut lanes = [0.0_f64; 8];
                for (r, eight) in block.chunks_exact(8).enumerate() {
                    for (lane, &x) in lanes.iter_mut().zip(eight) {
                        let k = x.unsigned_abs() as usize;
                        let l = if k < table.len() { table[k] } else { libm::log2(1.0 + k as f64) };
                        *lane = if r == 0 { l } else { *lane + l };
                    }
                }
                let [a, b, c, d, e, f, g, h] = lanes;
                (((a + b) + (c + d)) + ((e + f) + (g + h))) / 40.0
            })
            .collect()
    };
    (mean(values), mean(diffs))
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn block_scale<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, i32>,
    diffs: PyReadonlyArray1<'py, i32>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (values, diffs) = (values.as_slice()?, diffs.as_slice()?);
    if values.len() != diffs.len() || values.len() % 40 != 0 {
        return Err(bad("block scale: whole blocks of 40 values expected"));
    }
    let (a, d) = py.allow_threads(|| block_means(values, diffs));
    Ok((Array1::from_vec(a).into_pyarray(py), Array1::from_vec(d).into_pyarray(py)))
}

/// The regressors of a scale model, for four rows at a time.
trait Regressors {
    const WIDTH: usize;
    fn fill(&self, rows: [usize; LANES], out: &mut [Lane]);
}

#[inline(always)]
fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    let x = pick(x < lo, lo, x);
    pick(x > hi, hi, x)
}

#[inline(always)]
pub fn flag(b: bool) -> f64 {
    b as u8 as f64
}

/// Per-transit terms of the response, and the CCDs decoded so far with the
/// nearest first. `lag` holds the deviation of up to two of them from their
/// own prediction and is empty at the standard level.
pub(crate) struct Response<'a> {
    pub(crate) prior: &'a [f64],
    pub(crate) x: &'a [f64],
    pub(crate) sky: &'a [f64],
    pub(crate) width: &'a [f64],
    pub(crate) offset: &'a [f64],
    pub(crate) bright: &'a [bool],
    pub(crate) track: &'a [i32],
    pub(crate) gate: &'a [i32],
    pub(crate) gate_near: &'a [i32],
    pub(crate) known: Vec<&'a [f64]>,
    pub(crate) lag: Vec<&'a [f64]>,
    pub(crate) field: &'a [f64],
}

impl Response<'_> {
    pub(crate) fn active(&self) -> usize {
        let near = self.known.len();
        let known = match near {
            0 => 0,
            1 => 2 + 2 + 1,
            2 => 2 + 1 + 2 + 2 + 1,
            _ => 2 + 2 + 2 + 2 + 2 + 1,
        };
        10 + known + 4 * self.lag.len()
    }
}

impl Regressors for Response<'_> {
    const WIDTH: usize = 29;
    #[inline(always)]
    fn fill(&self, r: [usize; LANES], out: &mut [Lane]) {
        let x = lanes(|l| self.x[r[l]]);
        let sky = lanes(|l| self.sky[r[l]]);
        let width = lanes(|l| self.width[r[l]]);
        out[0] = [1.0; LANES];
        out[1] = x;
        out[2] = sky;
        out[3] = lanes(|l| x[l] * sky[l]);
        out[4] = width;
        out[5] = lanes(|l| width[l] * sky[l]);
        out[6] = lanes(|l| self.offset[r[l]]);
        out[7] = lanes(|l| self.gate[r[l]] as f64 * 0.1);
        out[8] = lanes(|l| sky[l] * sky[l]);
        out[9] = lanes(|l| flag(self.bright[r[l]]));
        let mut at = 10;
        let mut put = |v: Lane| {
            out[at] = v;
            at += 1;
        };
        if let Some(first) = self.known.first() {
            let dv = lanes(|l| first[r[l]]);
            put(dv);
            put(lanes(|l| sky[l] * dv[l]));
            let second = self.known.get(1).map(|k| lanes(|l| k[r[l]]));
            if let Some(b) = second {
                put(b);
                if let Some(k) = self.known.get(2) {
                    put(lanes(|l| k[r[l]]));
                }
                let delta = lanes(|l| dv[l] - b[l]);
                put(lanes(|l| clip(delta[l], -0.12, 0.12)));
                put(lanes(|l| clip(delta[l], -0.5, 0.5) * sky[l]));
            }
            put(lanes(|l| clip(dv[l], -0.4, 0.4)));
            put(lanes(|l| clip(dv[l], -1.0, 1.0) * sky[l]));
            if let (true, Some(b)) = (self.known.len() >= 3, second) {
                let mut sum = [0.0; LANES];
                for k in &self.known {
                    sum = lanes(|l| sum[l] + k[r[l]]);
                }
                put(lanes(|l| sum[l] / self.known.len() as f64));
                put(lanes(|l| clip(dv[l] - b[l], -0.3, 0.3)));
            }
            put(lanes(|l| flag(self.gate[r[l]] != self.gate_near[r[l]]) * dv[l]));
        }
        for lag in &self.lag {
            let d = lanes(|l| lag[r[l]]);
            put(lanes(|l| clip(d[l], -0.18, 0.18)));
            put(lanes(|l| clip(d[l], -0.6, 0.6)));
            put(lanes(|l| clip(d[l], -0.3, 0.3) * sky[l]));
            put(lanes(|l| clip(d[l], -0.2, 0.2) * self.field[r[l]]));
        }
    }
}

#[inline(always)]
fn response_inner(m: &Response, sample: Option<(&[i64], &[f64])>, code: &mut Vec<i16>) -> Option<Vec<f64>> {
    let active = m.active();
    let width = active + 48;
    let mut cols = vec![[0.0; LANES]; Response::WIDTH];
    if let Some((rows, y)) = sample {
        let mut a = vec![0.0; rows.len() * width];
        for (part, at) in rows.chunks(LANES).zip((0..).step_by(LANES)) {
            let idx = [0, 1, 2, 3].map(|l| part[l.min(part.len() - 1)] as usize);
            m.fill(idx, &mut cols);
            for l in 0..part.len() {
                let row = &mut a[(at + l) * width..][..width];
                for (v, c) in row.iter_mut().zip(&cols[..active]) {
                    *v = c[l];
                }
                let track = m.track[idx[l]] as usize;
                row[active + track] = 1.0;
                row[active + 16 + track] = m.sky[idx[l]];
                row[active + 32 + track] = m.width[idx[l]];
            }
        }
        let mut weight = vec![1.0; y.len()];
        let mut fit = vec![0.0; width];
        let mut pred = vec![0.0; y.len()];
        for _ in 0..4 {
            let mut gram = vec![0.0; width * width];
            let mut rhs = vec![0.0; width];
            normal_equations_inner(&a, width, y, Some(&weight), &mut gram, &mut rhs);
            for j in 0..width {
                for k in 0..j {
                    gram[j * width + k] = gram[k * width + j];
                }
                gram[j * width + j] += 0.08;
            }
            det_solve_small(&mut gram, &mut rhs, width, &mut fit);
            if fit.iter().any(|v| !v.is_finite()) {
                return None;
            }
            predict_rows_inner(&a, &fit, &mut pred);
            for ((w, &y), &p) in weight.iter_mut().zip(y).zip(&pred) {
                let r = (y - p) / 0.17;
                *w = 1.0 / (1.0 + r * r);
            }
        }
        *code = fit.iter().map(|&v| (clip(v, -7.999, 7.999) * 4096.0).round_ties_even() as i16).collect();
    }
    let coef: Vec<f64> = code.iter().map(|&c| c as f64 / 4096.0).collect();
    let n = m.prior.len();
    let mut out = vec![0.0; n];
    for at in (0..n).step_by(LANES) {
        let r = [0, 1, 2, 3].map(|l| (at + l).min(n - 1));
        m.fill(r, &mut cols);
        let track = r.map(|r| m.track[r] as usize);
        let mut z = lanes(|l| {
            ((m.prior[r[l]] + coef[active + track[l]]) + coef[active + 16 + track[l]] * m.sky[r[l]])
                + coef[active + 32 + track[l]] * m.width[r[l]]
        });
        for (c, &b) in cols[..active].iter().zip(&coef) {
            z = lanes(|l| z[l] + c[l] * b);
        }
        let k = LANES.min(n - at);
        out[at..at + k].copy_from_slice(&z[..k]);
    }
    Some(out)
}

dispatch!(pub(crate) fn response_run = response_inner(
    m: &Response, sample: Option<(&[i64], &[f64])>, code: &mut Vec<i16>) -> Option<Vec<f64>>);

/// Fits (or applies) the response of one CCD and returns the coefficients in
/// units of 1/4096 with the predicted log2 uncertainty of every transit.
///
/// `terms` is (prior, x, sky, width, offset, field); `gates` the gate of this
/// CCD and of the nearest decoded one.
#[pyfunction]
#[pyo3(signature = (terms, bright, track, gates, known, lag, sample = None, code = None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn error_response<'py>(
    py: Python<'py>,
    terms: [PyReadonlyArray1<'py, f64>; 6],
    bright: PyReadonlyArray1<'py, bool>,
    track: PyReadonlyArray1<'py, i32>,
    gates: [PyReadonlyArray1<'py, i32>; 2],
    known: Vec<PyReadonlyArray1<'py, f64>>,
    lag: Vec<PyReadonlyArray1<'py, f64>>,
    sample: Option<(PyReadonlyArray1<'py, i64>, PyReadonlyArray1<'py, f64>)>,
    code: Option<PyReadonlyArray1<'py, i16>>,
) -> PyResult<(Bound<'py, PyArray1<i16>>, Bound<'py, PyArray1<f64>>)> {
    let slices = |v: &'_ [PyReadonlyArray1<'py, f64>]| -> PyResult<()> {
        v.iter().try_for_each(|a| a.as_slice().map(|_| ()).map_err(PyErr::from))
    };
    slices(&known)?;
    slices(&lag)?;
    let m = Response {
        prior: terms[0].as_slice()?,
        x: terms[1].as_slice()?,
        sky: terms[2].as_slice()?,
        width: terms[3].as_slice()?,
        offset: terms[4].as_slice()?,
        field: terms[5].as_slice()?,
        bright: bright.as_slice()?,
        track: track.as_slice()?,
        gate: gates[0].as_slice()?,
        gate_near: gates[1].as_slice()?,
        known: known.iter().map(|a| a.as_slice().unwrap()).collect(),
        lag: lag.iter().map(|a| a.as_slice().unwrap()).collect(),
    };
    let n = m.prior.len();
    let sample = match &sample {
        Some((rows, y)) => Some((rows.as_slice()?, y.as_slice()?)),
        None => None,
    };
    let mut fit = match &code {
        Some(c) => c.as_slice()?.to_vec(),
        None => vec![],
    };
    if n == 0
        || [m.x, m.sky, m.width, m.offset, m.field].iter().any(|v| v.len() != n)
        || m.known.iter().chain(&m.lag).any(|v| v.len() != n)
        || m.lag.len() > 2
        || m.bright.len() != n
        || [m.track, m.gate, m.gate_near].iter().any(|v| v.len() != n)
        || m.track.iter().any(|&t| !(0..16).contains(&t))
        || sample.map_or(fit.len() != m.active() + 48, |(rows, y)| {
            rows.is_empty() || rows.len() != y.len() || rows.iter().any(|&r| r < 0 || r as usize >= n)
        })
    {
        return Err(bad("response: shapes differ or a row is out of range"));
    }
    let z = py.allow_threads(|| response_run(&m, sample, &mut fit)).ok_or_else(|| bad("response: non-finite fit"))?;
    Ok((Array1::from_vec(fit).into_pyarray(py), Array1::from_vec(z).into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rounding_order, m)?)?;
    m.add_function(wrap_pyfunction!(block_scale, m)?)?;
    m.add_function(wrap_pyfunction!(error_response, m)?)?;
    Ok(())
}
