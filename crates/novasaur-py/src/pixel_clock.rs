//! Fractions of a pixel, predicted from the clock of the detectors.

use crate::maths::{det_atan2_scalar, det_sincos_scalar};
use crate::positions::to_i64;
use crate::sorting::rank_keys;
use crate::support::bad;
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::prelude::*;

/// `a.sum(axis=1)` of a C-ordered row of ten values.
#[inline(always)]
fn sum10(a: &[f64; 10]) -> f64 {
    ((((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))) + a[8]) + a[9]
}

/// `np.spacing` of a positive normal number.
#[inline(always)]
fn spacing(x: f64) -> f64 {
    f64::from_bits(x.to_bits() + 1) - x
}

const TICKS: f64 = 982800.0;

const CLOCK_START: i64 = 120687283125000000;

/// Side information of the subpixel stream, in packet order.
#[derive(Default)]
struct SubpixelFit {
    clock: Vec<f64>,  // (interval, 2)
    phase: Vec<i16>,  // nanosecond rounding phase
    phase2: Vec<i16>, // second rounding phase
    jump: Vec<i16>,   // (2, interval): mean and parity term
    jump2: Vec<i16>,
    jump3: Vec<i16>,
}

struct SubpixelOut {
    fit: SubpixelFit,
    pred: Vec<i32>,
    side: Vec<i8>,
    group: Vec<i8>,
}

/// Predicts the subpixel lattice position of every sample. With `s` the side
/// information is fitted, otherwise it is taken from `fit`.
#[inline(always)]
fn subpixel_inner(
    t: &[i64],
    s: Option<&[f32]>,
    grid: &[i64],
    iv: &[u32],
    m: usize,
    tdi: f64,
    mut fit: SubpixelFit,
) -> SubpixelOut {
    let n = grid.len();
    let mut count = vec![0_i64; m];
    for &g in iv {
        count[g as usize] += 1;
    }
    let samples: Vec<f64> = count.iter().map(|&c| (10 * c) as f64).collect();
    let row = |r: usize| -> &[i64; 10] { t[r * 10..r * 10 + 10].try_into().unwrap() };
    let axes = |r: usize| -> ([f64; 10], [f64; 10]) {
        let t = row(r);
        let start = (t[0] >> 39) << 39;
        let (mut cyc, mut x) = ([0.0; 10], [0.0; 10]);
        for c in 0..10 {
            let dt = (t[c] - start) as f64;
            cyc[c] = dt / tdi;
            x[c] = dt * 1.0e-9;
        }
        (cyc, x)
    };

    if let Some(s) = s {
        // clock(): local affine fit, unwrapped against the first observation
        let mut mode = vec![f64::NAN; m];
        let mut seen = vec![false; m];
        let mut y = vec![0.0; n * 10];
        let (mut xm, mut ym) = (vec![0.0; m], vec![0.0; m]);
        for r in 0..n {
            let g = iv[r] as usize;
            let (cyc, x) = axes(r);
            let s: &[f32; 10] = s[r * 10..r * 10 + 10].try_into().unwrap();
            if !seen[g] {
                seen[g] = true;
                mode[g] = cyc[0] - s[0] as f64;
            }
            let y: &mut [f64; 10] = (&mut y[r * 10..r * 10 + 10]).try_into().unwrap();
            for c in 0..10 {
                let v = (cyc[c] - s[c] as f64) - mode[g];
                y[c] = v - v.round_ties_even();
            }
            xm[g] += sum10(&x);
            ym[g] += sum10(y);
        }
        for g in 0..m {
            xm[g] /= samples[g];
            ym[g] /= samples[g];
        }
        let (mut uy, mut uu) = (vec![0.0; m], vec![0.0; m]);
        for r in 0..n {
            let g = iv[r] as usize;
            let (_, x) = axes(r);
            let y = &y[r * 10..r * 10 + 10];
            let (mut a, mut b) = ([0.0; 10], [0.0; 10]);
            for c in 0..10 {
                let u = x[c] - xm[g];
                a[c] = u * y[c];
                b[c] = u * u;
            }
            uy[g] += sum10(&a);
            uu[g] += sum10(&b);
        }
        fit.clock = vec![0.0; 2 * m];
        for g in 0..m {
            let b = uy[g] / if uu[g] > 1e-12 || uu[g].is_nan() { uu[g] } else { 1e-12 };
            let a = (mode[g] + ym[g]) - b * xm[g];
            let mut f = a % 1.0;
            if f != 0.0 {
                if f < 0.0 {
                    f += 1.0;
                }
            } else {
                f = 0.0;
            }
            fit.clock[g * 2] = f;
            fit.clock[g * 2 + 1] = b;
        }
    }

    let turn = 2.0 * std::f64::consts::PI;
    let elapsed = |r: usize| (t[r * 10] - CLOCK_START).max(1) as f64;
    // state carried between passes
    let mut pred = vec![0.0; n * 10];
    let mut ticks = vec![0.0; n * 10];
    // Offset of `v` from the measured value on the circle of `grid` steps.
    #[inline(always)]
    fn wrap(v: f64, grid: f64) -> f64 {
        v - (v / grid).round_ties_even() * grid
    }
    let phase_code = |ct: &[f64], st: &[f64]| -> Vec<i16> {
        ct.iter()
            .zip(st)
            .map(|(&c, &s)| {
                let p = -det_atan2_scalar(s, c) / turn + 0.25;
                (p * 128.0).round_ties_even() as i16
            })
            .collect()
    };

    let (mut sum_c, mut sum_s) = (vec![0.0; m], vec![0.0; m]);
    for r in 0..n {
        let g = iv[r] as usize;
        let (cyc, x) = axes(r);
        let quantum = spacing(elapsed(r));
        let grid = grid[r] as f64;
        let (c0, c1) = (fit.clock[g * 2], fit.clock[g * 2 + 1]);
        let p: &mut [f64; 10] = (&mut pred[r * 10..r * 10 + 10]).try_into().unwrap();
        let k: &mut [f64; 10] = (&mut ticks[r * 10..r * 10 + 10]).try_into().unwrap();
        for c in 0..10 {
            let v = (cyc[c] - c0) - c1 * x[c];
            k[c] = v * TICKS / quantum;
            p[c] = v * grid;
        }
        if let Some(s) = s {
            let s = &s[r * 10..r * 10 + 10];
            let (mut a, mut b) = ([0.0; 10], [0.0; 10]);
            for c in 0..10 {
                let theta = k[c] - k[c].floor();
                let y = wrap(p[c] - s[c] as f64 * grid, grid);
                let (sn, cs) = det_sincos_scalar(turn * theta);
                a[c] = cs * y;
                b[c] = sn * y;
            }
            sum_c[g] += sum10(&a);
            sum_s[g] += sum10(&b);
        }
    }
    if s.is_some() {
        fit.phase = phase_code(&sum_c, &sum_s);
    }

    // First rounding, then the phase of the second one.
    sum_c.fill(0.0);
    sum_s.fill(0.0);
    let mut theta1 = vec![0.0; n * 10];
    for r in 0..n {
        let g = iv[r] as usize;
        let e = elapsed(r);
        let quantum = spacing(e);
        let quantum2 = 1e9 * spacing(e * 1.0e-9);
        let grid = grid[r] as f64;
        let shift = fit.phase[g] as f64 / 128.0;
        let step = quantum * grid / TICKS;
        let rate = TICKS / (grid * quantum2);
        let p: &mut [f64; 10] = (&mut pred[r * 10..r * 10 + 10]).try_into().unwrap();
        let k: &[f64; 10] = ticks[r * 10..r * 10 + 10].try_into().unwrap();
        let h: &mut [f64; 10] = (&mut theta1[r * 10..r * 10 + 10]).try_into().unwrap();
        for c in 0..10 {
            let theta = (k[c] - k[c].floor()) + shift;
            let theta = theta - theta.round_ties_even();
            h[c] = theta;
            p[c] -= theta * step;
        }
        if let Some(s) = s {
            let s = &s[r * 10..r * 10 + 10];
            let (mut a, mut b) = ([0.0; 10], [0.0; 10]);
            for c in 0..10 {
                let theta2 = p[c] * rate;
                let theta2 = theta2 - theta2.floor();
                let y = wrap(p[c] - s[c] as f64 * grid, grid);
                let (sn, cs) = det_sincos_scalar(turn * theta2);
                a[c] = cs * y;
                b[c] = sn * y;
            }
            sum_c[g] += sum10(&a);
            sum_s[g] += sum10(&b);
        }
    }
    if s.is_some() {
        fit.phase2 = phase_code(&sum_c, &sum_s);
    }

    // Three signed corrections near rounding thresholds.
    let jump_code = |sum: &[f64]| -> Vec<i16> {
        sum.iter().zip(&samples).map(|(&v, &n)| (1024.0 * (v / n)).round_ties_even() as i16).collect()
    };
    #[inline(always)]
    fn hit(s: f32, pred: f64, grid: f64, scale: f64, near: bool) -> f64 {
        let d = (s as f64 * grid).round_ties_even() - pred.round_ties_even();
        let d = wrap(d, grid) / scale;
        let d = if d < -1.0 {
            -1.0
        } else if d > 1.0 {
            1.0
        } else {
            d
        };
        d * near as u8 as f64
    }
    #[inline(always)]
    fn parity(ticks: f64) -> f64 {
        ((ticks.floor() as i64 & 1) * 2 - 1) as f64
    }
    let mut r1 = vec![0.0; n * 10];
    let mut r2 = vec![0.0; n * 10];
    sum_c.fill(0.0);
    sum_s.fill(0.0);
    for r in 0..n {
        let g = iv[r] as usize;
        let e = elapsed(r);
        let quantum = spacing(e);
        let quantum2 = 1e9 * spacing(e * 1.0e-9);
        let grid = grid[r] as f64;
        let (shift, shift2) = (fit.phase[g] as f64 / 128.0, fit.phase2[g] as f64 / 128.0);
        let rate = TICKS / (grid * quantum2);
        let (q1, q2) = (quantum * grid / TICKS, quantum2 * grid / TICKS);
        let p: &mut [f64; 10] = (&mut pred[r * 10..r * 10 + 10]).try_into().unwrap();
        let k: &mut [f64; 10] = (&mut ticks[r * 10..r * 10 + 10]).try_into().unwrap();
        let a1: &mut [f64; 10] = (&mut r1[r * 10..r * 10 + 10]).try_into().unwrap();
        let a2: &mut [f64; 10] = (&mut r2[r * 10..r * 10 + 10]).try_into().unwrap();
        for c in 0..10 {
            let theta2 = p[c] * rate;
            let theta2 = (theta2 - theta2.floor()) + shift2;
            let theta2 = theta2 - theta2.round_ties_even();
            p[c] -= theta2 * grid * quantum2 / TICKS;
            k[c] += shift;
            a1[c] = p[c] + theta2 * q2;
            a2[c] = a1[c] / q2 + shift2;
        }
        if let Some(s) = s {
            let s = &s[r * 10..r * 10 + 10];
            let h = &theta1[r * 10..r * 10 + 10];
            let (mut a, mut b) = ([0.0; 10], [0.0; 10]);
            for c in 0..10 {
                a[c] = hit(s[c], p[c], grid, q1, h[c].abs() > 0.3);
                b[c] = a[c] * parity(k[c]);
            }
            sum_c[g] += sum10(&a);
            sum_s[g] += sum10(&b);
        }
    }
    drop(theta1);
    if s.is_some() {
        fit.jump = jump_code(&sum_c);
        fit.jump.extend(jump_code(&sum_s));
    }

    sum_c.fill(0.0);
    for r in 0..n {
        let g = iv[r] as usize;
        let e = elapsed(r);
        let grid = grid[r] as f64;
        let (q1, q2) = (spacing(e) * grid / TICKS, 1e9 * spacing(e * 1.0e-9) * grid / TICKS);
        let ratio = q1 / q2;
        let (ja, jb) = (fit.jump[g] as f64, fit.jump[m + g] as f64);
        let p: &mut [f64; 10] = (&mut pred[r * 10..r * 10 + 10]).try_into().unwrap();
        let k: &mut [f64; 10] = (&mut ticks[r * 10..r * 10 + 10]).try_into().unwrap();
        let a1: &[f64; 10] = r1[r * 10..r * 10 + 10].try_into().unwrap();
        let a2: &mut [f64; 10] = (&mut r2[r * 10..r * 10 + 10]).try_into().unwrap();
        let mut theta2 = [0.0; 10];
        for c in 0..10 {
            let shift = (ja + jb * parity(k[c])) / 1024.0;
            let moved = k[c] + shift;
            let first = moved.round_ties_even() - k[c].round_ties_even();
            k[c] = moved;
            a2[c] += first * ratio;
            theta2[c] = a2[c] - a2[c].round_ties_even();
            p[c] = (a1[c] + first * q1) - theta2[c] * q2;
        }
        if let Some(s) = s {
            let s = &s[r * 10..r * 10 + 10];
            let mut a = [0.0; 10];
            for c in 0..10 {
                a[c] = hit(s[c], p[c], grid, q2, theta2[c].abs() > 0.45);
            }
            sum_c[g] += sum10(&a);
        }
    }
    drop(r1);
    if s.is_some() {
        fit.jump2 = jump_code(&sum_c);
    }

    sum_c.fill(0.0);
    for r in 0..n {
        let g = iv[r] as usize;
        let e = elapsed(r);
        let grid = grid[r] as f64;
        let q2 = 1e9 * spacing(e * 1.0e-9) * grid / TICKS;
        let fix = fit.jump2[g] as f64 / 1024.0;
        let p: &mut [f64; 10] = (&mut pred[r * 10..r * 10 + 10]).try_into().unwrap();
        let a2: &[f64; 10] = r2[r * 10..r * 10 + 10].try_into().unwrap();
        for c in 0..10 {
            p[c] += ((a2[c] + fix).round_ties_even() - a2[c].round_ties_even()) * q2;
        }
        if let Some(s) = s {
            let s = &s[r * 10..r * 10 + 10];
            let mut a = [0.0; 10];
            for c in 0..10 {
                let near = (p[c] - p[c].round_ties_even()).abs() > 0.45;
                a[c] = hit(s[c], p[c], grid, 1.0, near);
            }
            sum_c[g] += sum10(&a);
        }
    }
    if s.is_some() {
        fit.jump3 = jump_code(&sum_c);
    }

    let mut out = SubpixelOut { pred: vec![0; n * 10], side: vec![0; n * 10], group: vec![0; n * 10], fit };
    for r in 0..n {
        let g = iv[r] as usize;
        let quantum = spacing(elapsed(r));
        let steps = grid[r];
        let fix = out.fit.jump3[g] as f64 / 1024.0;
        for at in r * 10..r * 10 + 10 {
            let p = pred[at] + fix;
            let center = p.round_ties_even();
            let mut group = (((p - center).abs() * 12.0) as i16).min(5) as i8;
            let mut side = if p < center { -1 } else { 1 };
            let theta2 = r2[at] - r2[at].round_ties_even();
            if theta2.abs() > 0.49 {
                group = 6;
                side = if theta2 > 0.0 { 1 } else { -1 };
            }
            let theta = ticks[at] - ticks[at].round_ties_even();
            let distance = (0.5 - theta.abs()) * quantum;
            if distance < 1.0 {
                group = 7 + ((distance * 4.0) as i16).min(3) as i8;
                side = if theta > 0.0 { 1 } else { -1 };
            }
            out.pred[at] = (center as i64).rem_euclid(steps) as i32;
            out.side[at] = side;
            out.group[at] = group;
        }
    }
    out
}

dispatch!(fn subpixel_run = subpixel_inner(
    t: &[i64], s: Option<&[f32]>, grid: &[i64], iv: &[u32], m: usize, tdi: f64, fit: SubpixelFit) -> SubpixelOut);

type PySubpixelFit<'py> = (
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray1<'py, i16>,
    PyReadonlyArray1<'py, i16>,
    PyReadonlyArray1<'py, i16>,
    PyReadonlyArray1<'py, i16>,
    PyReadonlyArray1<'py, i16>,
);

/// Predicted position on the grid of pixel fractions. Pass the measured fractions `s` to
/// fit the side information, or `fit` to use what the packet carries.
///
/// Returns (clock, phase, phase2, jump, jump2, jump3, pred, side, group).
#[pyfunction]
#[pyo3(signature = (t, grid, tdi, s = None, fit = None))]
#[allow(clippy::type_complexity)]
fn pixel_fractions<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    grid: PyReadonlyArray1<'py, i64>,
    tdi: f64,
    s: Option<PyReadonlyArray2<'py, f32>>,
    fit: Option<PySubpixelFit<'py>>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    [Bound<'py, PyArray1<i16>>; 5],
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray2<i8>>,
    Bound<'py, PyArray2<i8>>,
)> {
    let (t, grid) = (t.as_slice()?, grid.as_slice()?);
    let n = grid.len();
    let s = s.as_ref().map(|s| s.as_slice()).transpose()?;
    if t.len() != n * 10 || s.is_some_and(|s| s.len() != n * 10) || grid.iter().any(|&g| g <= 0) {
        return Err(bad("subpixel: shapes differ"));
    }
    let given = match &fit {
        Some(f) => SubpixelFit {
            clock: f.0.as_slice()?.to_vec(),
            phase: f.1.as_slice()?.to_vec(),
            phase2: f.2.as_slice()?.to_vec(),
            jump: f.3.as_slice()?.to_vec(),
            jump2: f.4.as_slice()?.to_vec(),
            jump3: f.5.as_slice()?.to_vec(),
        },
        None => SubpixelFit::default(),
    };
    if s.is_some() == fit.is_some() {
        return Err(bad("subpixel: pass either the measured fractions or a fit"));
    }
    let intervals: Vec<i64> = t.chunks_exact(10).map(|r| r[0] >> 39).collect();
    let (iv, m) = rank_keys(&intervals);
    if fit.is_some()
        && (given.clock.len() != 2 * m
            || given.jump.len() != 2 * m
            || [&given.phase, &given.phase2, &given.jump2, &given.jump3].iter().any(|v| v.len() != m))
    {
        return Err(bad("subpixel: fit does not match the clock intervals"));
    }
    let out = py.allow_threads(|| subpixel_run(t, s, grid, &iv, m, tdi, given));
    let f = out.fit;
    let shaped = |e: numpy::ndarray::ShapeError| bad(&e.to_string());
    Ok((
        Array2::from_shape_vec((m, 2), f.clock).map_err(shaped)?.into_pyarray(py),
        [f.phase, f.phase2, f.jump, f.jump2, f.jump3].map(|v| Array1::from_vec(v).into_pyarray(py)),
        Array2::from_shape_vec((n, 10), out.pred).map_err(shaped)?.into_pyarray(py),
        Array2::from_shape_vec((n, 10), out.side).map_err(shaped)?.into_pyarray(py),
        Array2::from_shape_vec((n, 10), out.group).map_err(shaped)?.into_pyarray(py),
    ))
}

/// Splits `values` into one array per group, keeping the order within each.
#[pyfunction]
fn split_groups<'py>(
    py: Python<'py>,
    values: PyReadonlyArrayDyn<'py, i32>,
    group: PyReadonlyArrayDyn<'py, i8>,
    n_groups: usize,
) -> PyResult<Vec<Bound<'py, PyArray1<i32>>>> {
    let (values, group) = (values.as_slice()?, group.as_slice()?);
    if values.len() != group.len() || group.iter().any(|&g| g < 0 || g as usize >= n_groups) {
        return Err(bad("split: shapes differ or a group is out of range"));
    }
    let parts = py.allow_threads(|| {
        let mut count = vec![0_usize; n_groups];
        for &g in group {
            count[g as usize] += 1;
        }
        let mut parts: Vec<Vec<i32>> = count.iter().map(|&c| Vec::with_capacity(c)).collect();
        for (&v, &g) in values.iter().zip(group) {
            parts[g as usize].push(v);
        }
        parts
    });
    Ok(parts.into_iter().map(|p| Array1::from_vec(p).into_pyarray(py)).collect())
}

/// Puts back together what `split_groups` took apart.
#[pyfunction]
fn join_groups<'py>(
    py: Python<'py>,
    parts: Vec<PyReadonlyArray1<'py, i32>>,
    group: PyReadonlyArrayDyn<'py, i8>,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let group = group.as_slice()?;
    let parts = parts.iter().map(|p| Ok(p.as_slice()?)).collect::<PyResult<Vec<&[i32]>>>()?;
    let out = py.allow_threads(|| {
        let mut at = vec![0_usize; parts.len()];
        let mut out = Vec::with_capacity(group.len());
        for &g in group {
            let g = g as usize;
            let v = *parts.get(g)?.get(at[g])?;
            at[g] += 1;
            out.push(v);
        }
        at.iter().zip(&parts).all(|(&a, p)| a == p.len()).then_some(out)
    });
    out.map(|v| Array1::from_vec(v).into_pyarray(py)).ok_or_else(|| bad("join: group sizes differ"))
}

/// Signed distance of each measured fraction from its prediction, or `None`
/// when a fraction is not a whole number of grid steps.
#[pyfunction]
fn pixel_fraction_residual<'py>(
    py: Python<'py>,
    s: PyReadonlyArray2<'py, f32>,
    grid: PyReadonlyArray1<'py, i64>,
    pred: PyReadonlyArray2<'py, i32>,
    side: PyReadonlyArray2<'py, i8>,
) -> PyResult<Option<Bound<'py, PyArray1<i32>>>> {
    let (s, grid, pred, side) = (s.as_slice()?, grid.as_slice()?, pred.as_slice()?, side.as_slice()?);
    if [s.len(), pred.len(), side.len()].iter().any(|&l| l != grid.len() * 10) || grid.iter().any(|&g| g <= 0) {
        return Err(bad("subpixel: shapes differ"));
    }
    let out = py.allow_threads(|| {
        let mut out = vec![0_i32; s.len()];
        let mut exact = true;
        for (r, &grid) in grid.iter().enumerate() {
            for at in r * 10..r * 10 + 10 {
                let val = to_i64((s[at] as f64 * grid as f64).round_ties_even());
                exact &= ((val as f64 / grid as f64) as f32).to_bits() == s[at].to_bits();
                let d = (val.wrapping_sub(pred[at] as i64).wrapping_add(grid / 2)).rem_euclid(grid) - grid / 2;
                out[at] = (side[at] as i64 * d) as i32;
            }
        }
        exact.then_some(out)
    });
    Ok(out.map(|v| Array1::from_vec(v).into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pixel_fractions, m)?)?;
    m.add_function(wrap_pyfunction!(split_groups, m)?)?;
    m.add_function(wrap_pyfunction!(join_groups, m)?)?;
    m.add_function(wrap_pyfunction!(pixel_fraction_residual, m)?)?;
    Ok(())
}
