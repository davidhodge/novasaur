//! Across-scan field angle and the barycentric quantities of a transit, for the default level.
//!
//! Both are coded in time order from coarse to fine, each value interpolated between
//! rows already known, in a frame fixed to the star. The arithmetic follows the NumPy
//! code that defined the format step by step (see `tests/reference/scan_angles.py`).

use crate::blobs::{decode_exact, pack_array, NUMBERS};
use crate::maths::{det_atan2_scalar, det_sincos_scalar, DEG2RAD, RAD2DEG};
use crate::npy::{argsort_i64, central_ccd, clip, cross, halving, maximum, sum3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Transits with a scan angle, in the time order of their central CCD.
struct Timeline {
    /// Row among the transits with a scan angle, for each position in time order.
    order: Vec<usize>,
    /// File row of each transit with a scan angle.
    rows: Vec<usize>,
    /// Central CCD of each transit with a scan angle.
    ccd: Vec<usize>,
    /// Times in time order.
    t: Vec<i64>,
}

impl Timeline {
    fn new(t: &[i64], m: &[u8]) -> Self {
        let n = m.len() / 10;
        let rows: Vec<usize> = (0..n).filter(|&i| m[i * 10..i * 10 + 10].iter().any(|&b| b != 0)).collect();
        let ccd: Vec<usize> = rows.iter().map(|&i| central_ccd(&m[i * 10..i * 10 + 10])).collect();
        let when: Vec<i64> = rows.iter().zip(&ccd).map(|(&i, &k)| t[i * 10 + k]).collect();
        let order = argsort_i64(&when);
        let t = order.iter().map(|&o| when[o]).collect();
        Timeline { order, rows, ccd, t }
    }

    fn len(&self) -> usize {
        self.order.len()
    }

    /// ``(t[j] - t[l]) / max(t[h] - t[l], 1)`` in NumPy's types.
    fn fraction_int(&self, j: usize, l: usize, h: usize) -> f64 {
        let span = self.t[h].wrapping_sub(self.t[l]).max(1);
        self.t[j].wrapping_sub(self.t[l]) as f64 / span as f64
    }

    /// The same, computed in floats and zero where the neighbours share a time.
    fn fraction_float(&self, j: usize, l: usize, h: usize) -> f64 {
        let dt = self.t[h].wrapping_sub(self.t[l]) as f64;
        let a = self.t[j].wrapping_sub(self.t[l]) as f64 / maximum(dt, 1.0);
        if dt > 0.0 {
            a
        } else {
            0.0
        }
    }
}

// Field angle -------------------------------------------------------------------

struct SpinAxis {
    line: Timeline,
    star: Vec<[f64; 3]>,
    pole: Vec<[f64; 3]>,
}

impl SpinAxis {
    fn new(t: &[i64], angle: &[f64], ra: &[f64], dec: &[f64], m: &[u8]) -> Self {
        let line = Timeline::new(t, m);
        let mut star = Vec::with_capacity(line.len());
        let mut pole = Vec::with_capacity(line.len());
        for &o in &line.order {
            let i = line.rows[o];
            let (s, c) = det_sincos_scalar(ra[i] * DEG2RAD);
            let (sd, cd) = det_sincos_scalar(dec[i] * DEG2RAD);
            let p = [-s, c, 0.0];
            let q = [-c * sd, -s * sd, cd];
            let here = cross(p, q);
            let (sa, ca) = det_sincos_scalar(angle[i * 10 + line.ccd[o]] * DEG2RAD);
            let w = [p[0] * sa + q[0] * ca, p[1] * sa + q[1] * ca, p[2] * sa + q[2] * ca];
            star.push(here);
            pole.push(cross(here, w));
        }
        SpinAxis { line, star, pole }
    }

    /// Run the passes. ``code(j, expected)`` stores or restores ``y[j]``; the first pass has no words.
    fn passes(
        &self,
        y: &mut [f32],
        mut code: impl FnMut(&[usize], Option<&[i32]>, &mut [f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let n = self.line.len();
        let mut axis = vec![[0.0f64; 3]; n];
        for pass in halving(n) {
            let j = &pass.j;
            match &pass.near {
                None => code(j, None, y)?,
                Some((l, h)) => {
                    let mut words = Vec::with_capacity(j.len());
                    for k in 0..j.len() {
                        let (jj, ll, hh) = (j[k], l[k], h[k]);
                        let a = self.line.fraction_float(jj, ll, hh);
                        let mut x = [0.0f64; 3];
                        for c in 0..3 {
                            x[c] = axis[ll][c] + (axis[hh][c] - axis[ll][c]) * a;
                        }
                        let norm = sum3(x[0] * x[0], x[1] * x[1], x[2] * x[2]).sqrt();
                        let scale = maximum(norm, 1e-12);
                        for v in x.iter_mut() {
                            *v /= scale;
                        }
                        let st = self.star[jj];
                        let s = clip(sum3(st[0] * x[0], st[1] * x[1], st[2] * x[2]), -1.0, 1.0);
                        let value = det_atan2_scalar(s, (1.0 - s * s).sqrt()) * RAD2DEG;
                        words.push((value as f32).to_bits() as i32);
                    }
                    code(j, Some(&words), y)?;
                }
            }
            for &jj in j {
                let (s, c) = det_sincos_scalar(y[jj] as f64 * DEG2RAD);
                let (p, st) = (self.pole[jj], self.star[jj]);
                axis[jj] = [p[0] * c + st[0] * s, p[1] * c + st[1] * s, p[2] * c + st[2] * s];
            }
        }
        Ok(())
    }
}

/// ``scan_angles.pack_zeta``.
pub fn encode_zeta(
    t: &[i64],
    angle: &[f64],
    ra: &[f64],
    dec: &[f64],
    m: &[u8],
    zeta: &[f32],
) -> Result<Vec<u8>, String> {
    let axis = SpinAxis::new(t, angle, ra, dec, m);
    if zeta.len() != axis.line.len() {
        return Err("encode_zeta: one field angle per transit with a scan angle".into());
    }
    let mut y: Vec<f32> = axis.line.order.iter().map(|&o| zeta[o]).collect();
    let mut out = Vec::new();
    axis.passes(&mut y, |j, words, y| match words {
        None => pack_array(&mut out, &j.iter().map(|&k| y[k]).collect::<Vec<f32>>(), NUMBERS, None),
        Some(w) => {
            let d: Vec<i32> = j.iter().zip(w).map(|(&k, &w)| (y[k].to_bits() as i32).wrapping_sub(w)).collect();
            pack_array(&mut out, &d, NUMBERS, None)
        }
    })?;
    Ok(out)
}

/// ``scan_angles.unpack_zeta`` from the eight blobs of its passes.
pub fn decode_zeta(
    t: &[i64],
    angle: &[f64],
    ra: &[f64],
    dec: &[f64],
    m: &[u8],
    blobs: &[&[u8]],
) -> Result<Vec<f32>, String> {
    let axis = SpinAxis::new(t, angle, ra, dec, m);
    let n = axis.line.len();
    let mut y = vec![0.0f32; n];
    let mut next = blobs.iter();
    axis.passes(&mut y, |j, words, y| {
        let blob = next.next().ok_or("Missing field angle pass")?;
        match words {
            None => {
                for (&k, v) in j.iter().zip(decode_exact::<f32>(blob, j.len())?) {
                    y[k] = v;
                }
            }
            Some(w) => {
                for ((&k, &w), d) in j.iter().zip(w).zip(decode_exact::<i32>(blob, j.len())?) {
                    y[k] = f32::from_bits(w.wrapping_add(d) as u32);
                }
            }
        }
        Ok(())
    })?;
    if next.next().is_some() {
        return Err("Unexpected field angle pass".into());
    }
    let mut out = vec![0.0f32; n];
    for (pos, &o) in axis.line.order.iter().enumerate() {
        out[o] = y[pos];
    }
    Ok(out)
}

// Barycentric correction and parallax factors -------------------------------------

/// Light travel time per astronomical unit in ns. The factors are in units of one.
const SCALE: [f64; 3] = [499004783836.1564, 1.0, 1.0];

struct Observer {
    line: Timeline,
    /// Line of sight, along- and across-scan axes per transit in time order.
    frame: Vec<[[f64; 3]; 3]>,
}

/// ``scan_frames`` of one transit.
pub(crate) fn scan_frame(angle: f64, ra: f64, dec: f64) -> [[f64; 3]; 3] {
    let (sa, ca) = det_sincos_scalar(ra * DEG2RAD);
    let (sd, cd) = det_sincos_scalar(dec * DEG2RAD);
    let (s, c) = det_sincos_scalar(angle * DEG2RAD);
    let east = [-sa, ca, 0.0];
    let north = [-ca * sd, -sa * sd, cd];
    let sight = [ca * cd, sa * cd, sd];
    let mut along = [0.0; 3];
    let mut across = [0.0; 3];
    for i in 0..3 {
        along[i] = (-s) * east[i] - c * north[i];
        across[i] = c * east[i] - s * north[i];
    }
    [sight, along, across]
}

impl Observer {
    fn new(t: &[i64], angle: &[f64], ra: &[f64], dec: &[f64], m: &[u8]) -> Self {
        let line = Timeline::new(t, m);
        let frame = line
            .order
            .iter()
            .map(|&o| {
                let i = line.rows[o];
                scan_frame(angle[i * 10 + line.ccd[o]], ra[i], dec[i])
            })
            .collect();
        Observer { line, frame }
    }

    /// Run the passes over ``y``, three values per transit in time order.
    fn passes(&self, y: &mut [[f32; 3]], mut code: impl FnMut(&[usize], &[[i32; 3]], &mut [[f32; 3]])) {
        let n = self.line.len();
        let mut place = vec![[0.0f64; 3]; n];
        for pass in halving(n) {
            let j = &pass.j;
            let words: Vec<[i32; 3]> = match &pass.near {
                None => vec![[0; 3]; j.len()],
                Some((l, h)) => (0..j.len())
                    .map(|k| {
                        let (jj, ll, hh) = (j[k], l[k], h[k]);
                        let a = self.line.fraction_int(jj, ll, hh);
                        let mut x = [0.0f64; 3];
                        for c in 0..3 {
                            x[c] = place[ll][c] + (place[hh][c] - place[ll][c]) * a;
                        }
                        let f = &self.frame[jj];
                        let mut w = [0i32; 3];
                        for r in 0..3 {
                            let v = (f[r][0] * x[0] + f[r][1] * x[1]) + f[r][2] * x[2];
                            w[r] = ((v * SCALE[r]) as f32).to_bits() as i32;
                        }
                        w
                    })
                    .collect(),
            };
            code(j, &words, y);
            for &jj in j {
                let f = &self.frame[jj];
                let x = [y[jj][0] as f64 / SCALE[0], y[jj][1] as f64 / SCALE[1], y[jj][2] as f64 / SCALE[2]];
                for c in 0..3 {
                    place[jj][c] = (f[0][c] * x[0] + f[1][c] * x[1]) + f[2][c] * x[2];
                }
            }
        }
    }
}

/// ``scan_angles.observer_residuals``: differences of float words, three per transit.
pub fn observer_residuals(
    t: &[i64],
    angle: &[f64],
    ra: &[f64],
    dec: &[f64],
    m: &[u8],
    values: &[f32],
) -> Result<Vec<i32>, String> {
    let model = Observer::new(t, angle, ra, dec, m);
    let n = model.line.len();
    if values.len() != 3 * n {
        return Err("observer_residuals: three values per transit with a scan angle".into());
    }
    let at = |o: usize| [values[3 * o], values[3 * o + 1], values[3 * o + 2]];
    let mut y: Vec<[f32; 3]> = model.line.order.iter().map(|&o| at(o)).collect();
    let mut out = vec![0i32; 3 * n];
    model.passes(&mut y, |j, words, y| {
        for (&k, w) in j.iter().zip(words) {
            let o = model.line.order[k];
            for c in 0..3 {
                out[3 * o + c] = (y[k][c].to_bits() as i32).wrapping_sub(w[c]);
            }
        }
    });
    Ok(out)
}

/// ``scan_angles.restore_observer``: the values from their residuals.
pub fn restore_observer(
    t: &[i64],
    angle: &[f64],
    ra: &[f64],
    dec: &[f64],
    m: &[u8],
    residuals: &[i32],
) -> Result<Vec<f32>, String> {
    let model = Observer::new(t, angle, ra, dec, m);
    let n = model.line.len();
    if residuals.len() != 3 * n {
        return Err("restore_observer: three residuals per transit with a scan angle".into());
    }
    let mut y = vec![[0.0f32; 3]; n];
    model.passes(&mut y, |j, words, y| {
        for (&k, w) in j.iter().zip(words) {
            let o = model.line.order[k];
            for c in 0..3 {
                y[k][c] = f32::from_bits(w[c].wrapping_add(residuals[3 * o + c]) as u32);
            }
        }
    });
    let mut out = vec![0.0f32; 3 * n];
    for (pos, &o) in model.line.order.iter().enumerate() {
        out[3 * o..3 * o + 3].copy_from_slice(&y[pos]);
    }
    Ok(out)
}

// Python ----------------------------------------------------------------------------

struct Inputs<'a> {
    t: &'a [i64],
    angle: &'a [f64],
    ra: &'a [f64],
    dec: &'a [f64],
    m: &'a [u8],
}

fn inputs<'a>(
    t: &'a PyReadonlyArray2<'_, i64>,
    angle: &'a PyReadonlyArray2<'_, f64>,
    ra: &'a PyReadonlyArray1<'_, f64>,
    dec: &'a PyReadonlyArray1<'_, f64>,
    m: &'a PyReadonlyArray2<'_, u8>,
) -> PyResult<Inputs<'a>> {
    let n = m.as_array().nrows();
    let ok = |shape: &[usize]| shape == [n, 10];
    if !ok(t.shape()) || !ok(angle.shape()) || !ok(m.shape()) || ra.len() != n || dec.len() != n {
        return Err(PyValueError::new_err("scan frames: expected ten CCDs per transit"));
    }
    Ok(Inputs {
        t: t.as_slice()?,
        angle: angle.as_slice()?,
        ra: ra.as_slice()?,
        dec: dec.as_slice()?,
        m: m.as_slice()?,
    })
}

#[pyfunction]
fn encode_zeta_stream<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    angle: PyReadonlyArray2<'py, f64>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    m: PyReadonlyArray2<'py, u8>,
    zeta: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let x = inputs(&t, &angle, &ra, &dec, &m)?;
    let z = zeta.as_slice()?;
    let out = py.allow_threads(|| encode_zeta(x.t, x.angle, x.ra, x.dec, x.m, z)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn decode_zeta_stream<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    angle: PyReadonlyArray2<'py, f64>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    m: PyReadonlyArray2<'py, u8>,
    blobs: Vec<Vec<u8>>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let x = inputs(&t, &angle, &ra, &dec, &m)?;
    let parts: Vec<&[u8]> = blobs.iter().map(|b| b.as_slice()).collect();
    let out =
        py.allow_threads(|| decode_zeta(x.t, x.angle, x.ra, x.dec, x.m, &parts)).map_err(PyValueError::new_err)?;
    Ok(out.into_pyarray(py))
}

fn table<'py, T: numpy::Element>(py: Python<'py>, v: Vec<T>) -> PyResult<Bound<'py, PyArray2<T>>> {
    let rows = v.len() / 3;
    let a = numpy::ndarray::Array2::from_shape_vec((rows, 3), v).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(a.into_pyarray(py))
}

#[pyfunction]
#[pyo3(name = "observer_residuals")]
fn observer_residuals_py<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    angle: PyReadonlyArray2<'py, f64>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    m: PyReadonlyArray2<'py, u8>,
    values: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let x = inputs(&t, &angle, &ra, &dec, &m)?;
    let v = values.as_slice()?;
    let out =
        py.allow_threads(|| observer_residuals(x.t, x.angle, x.ra, x.dec, x.m, v)).map_err(PyValueError::new_err)?;
    table(py, out)
}

#[pyfunction]
#[pyo3(name = "restore_observer")]
fn restore_observer_py<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    angle: PyReadonlyArray2<'py, f64>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    m: PyReadonlyArray2<'py, u8>,
    residuals: PyReadonlyArray2<'py, i32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let x = inputs(&t, &angle, &ra, &dec, &m)?;
    let r = residuals.as_slice()?;
    let out =
        py.allow_threads(|| restore_observer(x.t, x.angle, x.ra, x.dec, x.m, r)).map_err(PyValueError::new_err)?;
    table(py, out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_zeta_stream, m)?)?;
    m.add_function(wrap_pyfunction!(decode_zeta_stream, m)?)?;
    m.add_function(wrap_pyfunction!(observer_residuals_py, m)?)?;
    m.add_function(wrap_pyfunction!(restore_observer_py, m)?)?;
    Ok(())
}
