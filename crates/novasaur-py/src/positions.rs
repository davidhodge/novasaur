//! Positions: the grid of field angles, the rotation by the scan angle and across-scan centres.

use crate::maths::det_sincos_scalar;
use crate::support::{bad, run_with_threads};
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

pub(crate) const RADAL: f64 = 206264806.2470964;

pub(crate) const DEGR: f64 = 57.29577951308232;

const J_ORDER: [i32; 18] = [0, -1, -2, -3, -4, 1, -5, 2, -6, -7, -8, -9, -10, -11, -12, 3, 4, 5];

const EPS_53: f64 = f64::from_bits(0x3ca0_0000_0000_0000); // 2.0^-53

#[allow(clippy::too_many_arguments)]
pub fn unrotate_search(
    a: &[f64],
    ang_v: &[f64],
    x_arr: &[f64],
    y_arr: &[f64],
    den: &[f64],
    al_v: &[f64],
    ac_v: &[f64],
    threads: usize,
) -> Vec<u8> {
    let n = a.len();
    let mut tags = vec![0u8; n];

    let search_one = |i: usize| -> u8 {
        let ai = a[i];
        let angi = ang_v[i];
        let xi = x_arr[i];
        let yi = y_arr[i];
        let dd = den[i];
        let p_bits = al_v[i].to_bits() as i64;
        let q_bits = ac_v[i].to_bits() as i64;

        let mut best_err = 100000.0f64;
        let mut best_tag = 0u8;

        for &(dir, offset) in &[(0i32, 0u8), (1i32, 32u8), (-1i32, 64u8)] {
            if best_err == 0.0 {
                break;
            }
            let b = match dir {
                0 => ai,
                1 => ai.next_up(),
                _ => ai.next_down(),
            };
            if dir != 0 && (b * DEGR) != angi {
                continue;
            }
            let (ss, cc) = det_sincos_scalar(b);
            for &j in &J_ORDER {
                let d = dd + (j as f64) * EPS_53;
                let xp = xi / d;
                let yp = yi / d;
                let pred0 = (cc * yp - ss * xp) * RADAL;
                let pred1 = (cc * xp + ss * yp) * RADAL;
                let e1 = (p_bits.wrapping_sub(pred0.to_bits() as i64)).unsigned_abs();
                let e2 = (q_bits.wrapping_sub(pred1.to_bits() as i64)).unsigned_abs();
                let e = (e1 as f64) + (e2 as f64);
                if e < best_err {
                    best_err = e;
                    best_tag = offset + ((j + 12) as u8);
                }
            }
        }
        best_tag
    };

    if threads == 1 || n < 2048 {
        for i in 0..n {
            tags[i] = search_one(i);
        }
    } else {
        run_with_threads(threads, || {
            tags.par_iter_mut().enumerate().for_each(|(i, t)| *t = search_one(i));
        });
    }
    tags
}

pub(crate) struct Lattice<'a> {
    pub(crate) pac: &'a [f64],
    pub(crate) c: &'a [f64],
    pub(crate) s: &'a [f64],
    pub(crate) use_y: &'a [bool],
    pub(crate) qx: &'a [f64],
    pub(crate) qy: &'a [f64],
    pub(crate) radal: f64,
}

#[inline(always)]
fn lattice_to_al_inner(g: &Lattice, y: &[i64], rows: &[i64], ccd: usize, out: &mut [f64]) {
    for (o, &r) in out.iter_mut().zip(rows) {
        let r = r as usize;
        let at = r * 10 + ccd;
        let ac = g.pac[at] / g.radal;
        let y = y[at] as f64;
        *o = if g.use_y[at] {
            ((y / g.qy[r]) - g.s[at] * ac) / g.c[at] * g.radal
        } else {
            (g.c[at] * ac - (y / g.qx[r])) / g.s[at] * g.radal
        };
    }
}

dispatch!(pub(crate) fn lattice_to_al = lattice_to_al_inner(g: &Lattice, y: &[i64], rows: &[i64], ccd: usize, out: &mut [f64]));

#[inline(always)]
fn al_to_lattice_inner(g: &Lattice, al: &[f64], rows: &[i64], ccd: usize, out: &mut [i64]) {
    for ((o, &al), &r) in out.iter_mut().zip(al).zip(rows) {
        let r = r as usize;
        let at = r * 10 + ccd;
        let (c, s, ac) = (g.c[at], g.s[at], g.pac[at]);
        let p =
            if g.use_y[at] { (c * al + s * ac) * (g.qy[r] / g.radal) } else { (c * ac - s * al) * (g.qx[r] / g.radal) };
        let p = if p.is_finite() { p } else { 0.0 };
        *o = to_i64(p.round_ties_even());
    }
}

/// The x86-64 conversion that NumPy uses; a value out of range gives i64::MIN.
#[inline(always)]
pub fn to_i64(x: f64) -> i64 {
    if (-9223372036854775808.0..9223372036854775808.0).contains(&x) {
        x as i64
    } else {
        i64::MIN
    }
}

dispatch!(pub(crate) fn al_to_lattice = al_to_lattice_inner(g: &Lattice, al: &[f64], rows: &[i64], ccd: usize, out: &mut [i64]));

type PyLattice<'py> = (
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, bool>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    f64,
);

fn view_lattice<'a>(g: &'a PyLattice, rows: &[i64], ccd: usize) -> PyResult<Lattice<'a>> {
    let n = g.4.as_slice()?.len();
    let view = Lattice {
        pac: g.0.as_slice()?,
        c: g.1.as_slice()?,
        s: g.2.as_slice()?,
        use_y: g.3.as_slice()?,
        qx: g.4.as_slice()?,
        qy: g.5.as_slice()?,
        radal: g.6,
    };
    if ccd >= 10
        || [view.pac.len(), view.c.len(), view.s.len(), view.use_y.len()].iter().any(|&l| l != n * 10)
        || view.qy.len() != n
        || rows.iter().any(|&r| r < 0 || r as usize >= n)
    {
        return Err(bad("lattice: shapes differ or a row is out of range"));
    }
    Ok(view)
}

/// Along-scan angle from the grid position and the across-scan angle, at (rows, ccd).
#[pyfunction]
fn al_from_lattice<'py>(
    py: Python<'py>,
    lattice: PyLattice<'py>,
    y: PyReadonlyArray2<'py, i64>,
    rows: PyReadonlyArray1<'py, i64>,
    ccd: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rows = rows.as_slice()?;
    let y = y.as_slice()?;
    let g = view_lattice(&lattice, rows, ccd)?;
    if y.len() != g.pac.len() {
        return Err(bad("lattice: shapes differ or a row is out of range"));
    }
    let out = py.allow_threads(|| {
        let mut out = vec![0.0; rows.len()];
        lattice_to_al(&g, y, rows, ccd, &mut out);
        out
    });
    Ok(Array1::from_vec(out).into_pyarray(py))
}

/// Grid position from the along-scan angle, at (rows, ccd).
#[pyfunction]
fn lattice_from_al<'py>(
    py: Python<'py>,
    lattice: PyLattice<'py>,
    al: PyReadonlyArray1<'py, f64>,
    rows: PyReadonlyArray1<'py, i64>,
    ccd: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (rows, al) = (rows.as_slice()?, al.as_slice()?);
    let g = view_lattice(&lattice, rows, ccd)?;
    if al.len() != rows.len() {
        return Err(bad("lattice: shapes differ or a row is out of range"));
    }
    let out = py.allow_threads(|| {
        let mut out = vec![0; rows.len()];
        al_to_lattice(&g, al, rows, ccd, &mut out);
        out
    });
    Ok(Array1::from_vec(out).into_pyarray(py))
}

/// Per-row terms of the motion and aberration model, one value per transit.
pub(crate) struct Motion<'a> {
    pub(crate) anchor: &'a [i64],
    pub(crate) star: &'a [f64], // (n, 3): the fitted source coefficients of each row
    pub(crate) growth: &'a [f64],
    pub(crate) v_al: &'a [f64],
    pub(crate) tilt: &'a [f64],
    pub(crate) drift: &'a [f64],
    pub(crate) v_scan: &'a [f64],
    pub(crate) curve: &'a [f64],
}

pub(crate) struct Center<'a> {
    pub(crate) t: &'a [i64],
    pub(crate) valid: &'a [bool],
    pub(crate) lattice: Lattice<'a>,
    pub(crate) pal: &'a [f64],
    pub(crate) y: &'a [i64],
    pub(crate) raw: &'a [i64],
    pub(crate) motion: Motion<'a>,
    pub(crate) year: f64,
}

/// `np.nan_to_num` of one value.
#[inline(always)]
pub fn nan_to_num(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else if x == f64::INFINITY {
        f64::MAX
    } else if x == f64::NEG_INFINITY {
        f64::MIN
    } else {
        x
    }
}

/// For each row, predicts the dependent grid coordinate of detectors
/// 5, 1, 9, 3, 7, 2, 8, 4, 6 from a running ridge line through the residuals
/// of the detectors before it. `raw` holds the coordinates when encoding and
/// the coded differences when decoding.
#[inline(always)]
fn center_inner(p: &Center, adaptive: bool, decode: bool, out: &mut [i64]) {
    let g = &p.lattice;
    let radal = g.radal;
    out.copy_from_slice(p.raw);
    for (r, z) in out.chunks_exact_mut(10).enumerate() {
        let at = r * 10;
        let row = at..at + 10;
        let t: &[i64; 10] = p.t[row.clone()].try_into().unwrap();
        let valid: &[bool; 10] = p.valid[row.clone()].try_into().unwrap();
        let use_y: &[bool; 10] = g.use_y[row.clone()].try_into().unwrap();
        let c: &[f64; 10] = g.c[row.clone()].try_into().unwrap();
        let s: &[f64; 10] = g.s[row.clone()].try_into().unwrap();
        let pac: &[f64; 10] = g.pac[row.clone()].try_into().unwrap();
        let pal: &[f64; 10] = p.pal[row.clone()].try_into().unwrap();
        let y: &[i64; 10] = p.y[row].try_into().unwrap();
        let (qx, qy) = (g.qx[r], g.qy[r]);
        let m = &p.motion;
        let (cs0, cs1, cs2) = (m.star[r * 3], m.star[r * 3 + 1], m.star[r * 3 + 2]);
        let (growth, v_al, tilt) = (m.growth[r], m.v_al[r], m.tilt[r]);
        let (drift_rate, v_scan, curve) = (m.drift[r], m.v_scan[r], m.curve[r]);
        let t_anchor = t[m.anchor[r] as usize];
        z[0] = 0;

        let (mut cnt, mut st, mut stt, mut sr, mut str_) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for h in [5_usize, 1, 9, 3, 7, 2, 8, 4, 6] {
            if !valid[h] {
                continue;
            }
            let flag = use_y[h];
            // (dependent axis cosine, other axis cosine, own scale, dependent scale)
            let (own, dep, q_own, q_dep) = if flag { (s[h], c[h], qy, qx) } else { (c[h], s[h], qx, qy) };
            let py = y[h] as f64 / q_own;
            let al_rad = if flag { (py - s[h] * pac[h] / radal) / c[h] } else { (c[h] * pac[h] / radal - py) / s[h] };
            let al = al_rad * radal;
            let ds = (t[h] - t_anchor) as f64;
            let motion = (cs0 * c[h] + cs1 * s[h]) / p.year;
            let pm = (ds * 1.0e-9) * (growth * motion + cs2 * v_al);
            let ab = tilt - (drift_rate * (t[h] - t[4]) as f64) * 1.0e-9 * v_scan;
            let d = al - pal[h];
            let baseline = nan_to_num((pm + (ab + curve * d) * d) + pac[h]);
            let tau = ds * 5.0e-11;

            let ic = 1.0 / if cnt > 1.0 { cnt } else { 1.0 };
            let mean = sr * ic;
            let denom = stt - st * st * ic;
            let denom = if denom > 0.0 || denom.is_nan() { denom } else { 0.0 };
            let slope = str_ - st * mean;
            let slope = if adaptive {
                slope / (denom + if slope.abs() > 3.0e-7 { 1.0e-7 } else { 4.0 })
            } else {
                slope / (denom + 3.0)
            };
            let pred_ac = (baseline + mean) + (tau - st * ic) * slope;
            let pp = ((pred_ac / radal - own * py) * q_dep / dep).round_ties_even();
            let pp = if pp.is_finite() { to_i64(pp) } else { 0 };
            let x = if decode {
                z[h] = z[h].wrapping_add(pp);
                z[h]
            } else {
                let x = z[h];
                z[h] = x.wrapping_sub(pp);
                x
            };
            let ac = (own * py + dep * (x as f64 / q_dep)) * radal;
            let resid = ac - baseline;
            cnt += 1.0;
            st += tau;
            stt += tau * tau;
            sr += resid;
            str_ += tau * resid;
        }
    }
}

dispatch!(pub(crate) fn center_rows = center_inner(p: &Center, adaptive: bool, decode: bool, out: &mut [i64]));

/// Predicted across-scan grid positions of every detector, or the positions themselves
/// when decoding.
///
/// `motion` holds (anchor, star, growth, v_al, tilt, drift, v_scan, curve).
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn position_centre<'py>(
    py: Python<'py>,
    lattice: PyLattice<'py>,
    pal: PyReadonlyArray2<'py, f64>,
    t: PyReadonlyArray2<'py, i64>,
    valid: PyReadonlyArray2<'py, bool>,
    y: PyReadonlyArray2<'py, i64>,
    raw: PyReadonlyArray2<'py, i64>,
    motion: (
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray2<'py, f64>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
    ),
    year: f64,
    adaptive: bool,
    decode: bool,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let view = Center {
        t: t.as_slice()?,
        valid: valid.as_slice()?,
        lattice: view_lattice(&lattice, &[], 0)?,
        pal: pal.as_slice()?,
        y: y.as_slice()?,
        raw: raw.as_slice()?,
        motion: Motion {
            anchor: motion.0.as_slice()?,
            star: motion.1.as_slice()?,
            growth: motion.2.as_slice()?,
            v_al: motion.3.as_slice()?,
            tilt: motion.4.as_slice()?,
            drift: motion.5.as_slice()?,
            v_scan: motion.6.as_slice()?,
            curve: motion.7.as_slice()?,
        },
        year,
    };
    let n = view.lattice.qx.len();
    let m = &view.motion;
    if [view.t.len(), view.valid.len(), view.pal.len(), view.y.len(), view.raw.len()].iter().any(|&l| l != n * 10)
        || [m.growth, m.v_al, m.tilt, m.drift, m.v_scan, m.curve].iter().any(|v| v.len() != n)
        || m.star.len() != n * 3
        || m.anchor.len() != n
        || m.anchor.iter().any(|&k| !(0..10).contains(&k))
    {
        return Err(bad("center: shapes differ or an anchor is out of range"));
    }
    let out = py.allow_threads(|| {
        let mut out = vec![0; n * 10];
        center_rows(&view, adaptive, decode, &mut out);
        out
    });
    Array2::from_shape_vec((n, 10), out).map(|a| a.into_pyarray(py)).map_err(|e| bad(&e.to_string()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(al_from_lattice, m)?)?;
    m.add_function(wrap_pyfunction!(lattice_from_al, m)?)?;
    m.add_function(wrap_pyfunction!(position_centre, m)?)?;
    Ok(())
}
