//! Errors of the along-scan positions for the default level.
//!
//! ``centroid_pos_error_al`` is the error of the image fit times the cosine of the field
//! angle and a calibration of the along-scan scale. In the astrometric field a constant
//! variance per group of magnitude, gate, detector row and time is added. What remains
//! is the rounding of the last digit. Every step repeats `centroid_error.py` without a
//! grid (`tests/reference/centroid_error.py`).

use crate::blobs::{pack_array, Reader, NUMBERS_TIGHT};
use crate::image_errors::rounding_keys;
use crate::maths::det_solve_small;
use crate::npy::{argsort_i64, maximum, minimum, rint, sum3, to_i32};
use crate::positions::{nan_to_num, to_i64};
use crate::sorting::{radix_argsort, rank_keys, segmented_median};
use crate::standard_colours::{pack_bools, pack_exceptions, unpack_bools, unpack_exceptions};

const NAN32: u32 = 0x7FC0_0000;
/// Time cells of the scale calibration, and of the added variance, in ns.
const SCALE_CELL: i64 = 1_000_000_000_000;
const VARIANCE_CELL: i64 = 10_000_000_000_000;
/// Uncertainty of the input in units of its last digit, as a variance.
const INPUT_VARIANCE: f64 = 0.01;

#[inline(always)]
fn deg2rad(x: f64) -> f64 {
    x * (std::f64::consts::PI / 180.0)
}

/// The columns the errors are predicted from.
pub struct Inputs<'a> {
    pub error_al: &'a [f32],
    pub m: &'a [u8],
    pub gates: &'a [i32],
    pub transit_id: &'a [i64],
    pub t: &'a [i64],
    pub zeta: &'a [f32],
    pub g_mag: &'a [f32],
    pub rate: &'a [f32],
}

/// `centroid_error._Model`.
struct Model<'a> {
    x: &'a Inputs<'a>,
    n: usize,
    group: Vec<i64>,
    g_mag: Vec<i64>,
    gates: Vec<i64>,
    scale: Vec<f64>,
}

struct ScaleTerms {
    j: Vec<usize>,
    cosine: Vec<f64>,
    cells: usize,
    ix: Vec<usize>,
    terms: Vec<[f64; 3]>,
}

impl<'a> Model<'a> {
    fn new(x: &'a Inputs<'a>) -> Result<Self, String> {
        let n = x.transit_id.len();
        let wide = [x.error_al.len(), x.m.len(), x.gates.len(), x.t.len()];
        if wide.iter().any(|&l| l != 10 * n) || [x.zeta.len(), x.g_mag.len(), x.rate.len()] != [n; 3] {
            return Err("centroid errors: columns of different lengths".into());
        }
        let g_mag = x
            .g_mag
            .iter()
            .map(|&g| {
                let g = if g.is_nan() {
                    18.0f32
                } else if g == f32::INFINITY {
                    f32::MAX
                } else if g == f32::NEG_INFINITY {
                    f32::MIN
                } else {
                    g
                };
                to_i64(g.floor() as f64).clamp(0, 22).clamp(7, 20)
            })
            .collect();
        Ok(Model {
            x,
            n,
            group: x.transit_id.iter().map(|&t| (t >> 12) & 15).collect(),
            g_mag,
            gates: x.gates.iter().map(|&g| g.clamp(0, 15) as i64).collect(),
            scale: vec![1.0; n],
        })
    }

    fn scale_terms(&self) -> ScaleTerms {
        let x = self.x;
        let j: Vec<usize> = (0..self.n).filter(|&i| x.m[i * 10] != 0).collect();
        let zeta: Vec<f64> = x.zeta.iter().map(|&z| nan_to_num(z as f64)).collect();
        let cosine = zeta.iter().map(|&z| 1.0 - 0.5 * (deg2rad(z) * deg2rad(z))).collect();
        let t: Vec<i64> = j.iter().map(|&i| x.t[i * 10]).collect();
        let (ranks, cells) = rank_keys(&t.iter().map(|&v| v.div_euclid(SCALE_CELL)).collect::<Vec<i64>>());
        let ix: Vec<usize> = ranks.into_iter().map(|r| r as usize).collect();
        let raw: Vec<f64> = t.iter().map(|&v| v.rem_euclid(SCALE_CELL) as f64 / SCALE_CELL as f64 - 0.5).collect();
        let total = crate::npy::bincount(&ix, |k| raw[k], cells);
        let count = crate::npy::bincount(&ix, |_| 1.0, cells);
        let terms = (0..j.len()).map(|k| [1.0, (raw[k] - total[ix[k]] / count[ix[k]]) * 25.0, zeta[j[k]]]).collect();
        ScaleTerms { j, cosine, cells, ix, terms }
    }

    /// Calibrate the scale in the sky mapper, where no variance is added.
    fn fit_scale(&mut self, words: &[u32], out: &mut Vec<u8>) -> Result<(), String> {
        let st = self.scale_terms();
        let x = self.x;
        let y: Vec<f64> =
            st.j.iter()
                .map(|&i| {
                    let v = f32::from_bits(words[i * 10]) as f64;
                    let v = v / maximum(x.error_al[i * 10] as f64, 1e-20) / st.cosine[i];
                    let v = (v - 1.0) * 1e7;
                    crate::npy::clip(if v.is_nan() { 0.0 } else { nan_to_num(v) }, -2000.0, 2000.0)
                })
                .collect();
        let len = st.j.len();
        let mut w = vec![1.0f64; len];
        let ridge = [1e-9, 0.01, 0.01];
        let mut coef = vec![[0.0f64; 3]; st.cells];
        for _ in 0..4 {
            let mut a = vec![[0.0f64; 9]; st.cells];
            let mut b = vec![[0.0f64; 3]; st.cells];
            for k in 0..len {
                let (g, tk) = (st.ix[k], &st.terms[k]);
                for p in 0..3 {
                    b[g][p] += (w[k] * tk[p]) * y[k];
                    for q in 0..=p {
                        a[g][p * 3 + q] += (w[k] * tk[p]) * tk[q];
                    }
                }
            }
            for g in 0..st.cells {
                let mut mat = [0.0f64; 9];
                for p in 0..3 {
                    for q in 0..=p {
                        let extra = if p == q { ridge[p] } else { 0.0 };
                        mat[p * 3 + q] = a[g][p * 3 + q] + extra;
                        mat[q * 3 + p] = a[g][p * 3 + q] + extra;
                    }
                }
                let mut rhs = b[g];
                det_solve_small(&mut mat, &mut rhs, 3, &mut coef[g]);
            }
            for k in 0..len {
                let (c, tk) = (&coef[st.ix[k]], &st.terms[k]);
                let r = (y[k] - sum3(tk[0] * c[0], tk[1] * c[1], tk[2] * c[2])) / 0.8;
                w[k] = 1.0 / (1.0 + r * r);
            }
        }
        let q: Vec<[i32; 3]> = coef.iter().map(|c| c.map(|v| to_i32(rint(v * 128.0)))).collect();
        pack_array(out, &(0..3).flat_map(|p| q.iter().map(move |c| c[p])).collect::<Vec<i32>>(), NUMBERS_TIGHT, None)?;
        self.set_scale(&q, &st);
        Ok(())
    }

    fn set_scale(&mut self, coef: &[[i32; 3]], st: &ScaleTerms) {
        self.scale = vec![1.0; self.n];
        for (k, &i) in st.j.iter().enumerate() {
            let (c, tk) = (&coef[st.ix[k]], &st.terms[k]);
            let total = sum3(tk[0] * c[0] as f64, tk[1] * c[1] as f64, tk[2] * c[2] as f64);
            self.scale[i] = st.cosine[i] * (1.0 + 1e-7 * total / 128.0);
        }
    }

    fn read_scale(&mut self, r: &mut Reader) -> Result<(), String> {
        let st = self.scale_terms();
        let q = r.array::<i32>(3 * st.cells)?;
        let coef: Vec<[i32; 3]> = (0..st.cells).map(|g| [0, 1, 2].map(|p| q[p * st.cells + g])).collect();
        self.set_scale(&coef, &st);
        Ok(())
    }

    /// The input error and the scale of the rows ``j`` of a CCD.
    fn column(&self, c: usize, j: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let x = self.x;
        let error = j.iter().map(|&i| {
            let e = x.error_al[i * 10 + c];
            if e.is_nan() {
                0.0
            } else {
                nan_to_num(e as f64)
            }
        });
        let scale = j.iter().map(|&i| {
            if c == 0 {
                return self.scale[i];
            }
            let dt = x.t[i * 10 + c].wrapping_sub(x.t[i * 10]) as f64 * 1e-9;
            let dz = nan_to_num(x.rate[i] as f64 * dt * 0.1768 / 3600.0);
            self.scale[i] * (1.0 - deg2rad(x.zeta[i] as f64) * deg2rad(dz))
        });
        (error.collect(), scale.collect())
    }

    /// An order of the rows, the cuts between the groups, and the group without its time.
    fn variance_groups(&self, c: usize, j: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<i64>) {
        let cell: Vec<i64> = j.iter().map(|&i| self.x.t[i * 10 + c].div_euclid(VARIANCE_CELL)).collect();
        let kind: Vec<i64> =
            j.iter().map(|&i| (self.group[i] * 16 + self.gates[i * 10 + c]) * 24 + self.g_mag[i]).collect();
        let (lo, hi) = (cell.iter().min().copied().unwrap_or(0), cell.iter().max().copied().unwrap_or(0));
        let key: Vec<i64> =
            (0..j.len()).map(|k| kind[k].wrapping_mul(hi - lo + 1).wrapping_add(cell[k]).wrapping_sub(lo)).collect();
        let order = argsort_i64(&key);
        let mut cuts = vec![0];
        for p in 1..order.len() {
            if key[order[p]] != key[order[p - 1]] {
                cuts.push(p);
            }
        }
        cuts.push(j.len());
        let kinds = cuts[..cuts.len() - 1].iter().map(|&p| kind[order[p]]).collect();
        (order, cuts, kinds)
    }
}

/// `centroid_error._fit_variance`: the added variance per group, shared by neighbours if
/// the rounding allows it. Rows are in group order.
fn fit_variance(excess: &[f64], error: &[f64], cuts: &[usize], kind: &[i64]) -> Result<(Vec<bool>, Vec<f32>), String> {
    let groups = cuts.len() - 1;
    let median: Vec<f32> = segmented_median(excess, &cuts.iter().map(|&c| c as i64).collect::<Vec<i64>>(), 1)
        .into_iter()
        .map(|v| (if v.is_nan() { 0.0 } else { nan_to_num(v) }) as f32)
        .collect();
    let length: Vec<usize> = (0..groups).map(|g| cuts[g + 1] - cuts[g]).collect();
    let tolerance: Vec<f64> = (0..groups)
        .map(|g| {
            let variance = (cuts[g] + 1..cuts[g + 1])
                .fold(error[cuts[g]] * error[cuts[g]], |a, k| minimum(a, error[k] * error[k]));
            64.0 * 1.0e-7 * (variance + (median[g] as f64).abs()) / (length[g] as f64).sqrt()
        })
        .collect();
    let new: Vec<bool> = (0..groups)
        .map(|g| {
            g == 0
                || kind[g] != kind[g - 1]
                || (median[g] as f64 - median[g - 1] as f64).abs() >= maximum(tolerance[g], tolerance[g - 1])
        })
        .collect();
    let starts: Vec<usize> = (0..groups).filter(|&g| new[g]).collect();
    let mut at = Vec::with_capacity(groups);
    let mut run = 0usize;
    for g in 0..groups {
        if g > 0 && new[g] {
            run += 1;
        }
        at.push(run);
    }
    let reduce = |s: usize, f: &dyn Fn(usize) -> f64| {
        let stop = starts.get(s + 1).copied().unwrap_or(groups);
        (starts[s] + 1..stop).fold(f(starts[s]), |a, g| minimum(a, f(g)))
    };
    let best: Vec<f64> = (0..starts.len()).map(|s| reduce(s, &|g| tolerance[g])).collect();
    let pivot: Vec<usize> = (0..starts.len())
        .map(|s| {
            let stop = starts.get(s + 1).copied().unwrap_or(groups);
            (starts[s]..stop).map(|g| if tolerance[g] == best[at[g]] { g } else { groups }).min().unwrap()
        })
        .collect();
    if pivot.iter().any(|&p| p >= groups) {
        return Err("centroid errors: no group sets the added variance".into());
    }
    let mut value: Vec<f64> = pivot.iter().map(|&p| median[p] as f64).collect();
    let row: Vec<usize> = (0..groups).flat_map(|g| std::iter::repeat_n(at[g], length[g])).collect();
    for _ in 0..3 {
        let w: Vec<f64> = (0..excess.len())
            .map(|k| {
                let unit = 1e-7 * maximum(error[k] * error[k] + value[row[k]], 1.0e-8);
                let residual = (excess[k] - value[row[k]]) / unit;
                1.0 / ((unit * unit) * (1.0 + (residual / 2.0) * (residual / 2.0)))
            })
            .collect();
        let top = crate::npy::bincount(&row, |k| excess[k] * w[k], starts.len());
        let bottom = crate::npy::bincount(&row, |k| w[k], starts.len());
        value = (0..starts.len()).map(|s| top[s] / bottom[s]).collect();
    }
    Ok((new, value.iter().map(|&v| (if v.is_nan() { 0.0 } else { nan_to_num(v) }) as f32).collect()))
}

/// `centroid_error._add_variance`.
fn add_variance(
    error: &[f64],
    order: &[usize],
    cuts: &[usize],
    new: &[bool],
    shared: &[f32],
) -> Result<Vec<f64>, String> {
    let mut added = vec![0.0f64; error.len()];
    let mut s: isize = -1;
    for g in 0..cuts.len() - 1 {
        if new[g] {
            s += 1;
        }
        let value = *usize::try_from(s).ok().and_then(|s| shared.get(s)).ok_or("Damaged variance groups")? as f64;
        for &o in &order[cuts[g]..cuts[g + 1]] {
            added[o] = value;
        }
    }
    Ok(error.iter().zip(&added).map(|(e, a)| maximum(0.0, e * e + a).sqrt()).collect())
}

/// ``_rs.rounding_order(value, x, INPUT_VARIANCE)``.
fn rounding_order(value: &[f64], x: &[f64]) -> (Vec<f32>, Vec<i32>, Vec<usize>) {
    let n = value.len();
    let (mut pred, mut sign, mut key) = (vec![0.0; n], vec![0; n], vec![0; n]);
    rounding_keys(value, x, INPUT_VARIANCE, &mut pred, &mut sign, &mut key);
    (pred, sign, radix_argsort(&key).into_iter().map(|o| o as usize).collect())
}

/// ``centroid_error.pack_centroid_error`` without a grid.
pub fn encode(error: &[f32], x: &Inputs) -> Result<Vec<u8>, String> {
    let mut model = Model::new(x)?;
    let n = model.n;
    if error.len() != 10 * n {
        return Err("centroid errors: ten errors per transit".into());
    }
    let words: Vec<u32> = error.iter().map(|e| e.to_bits()).collect();
    let mut out = Vec::new();
    let absent: Vec<u32> = (0..10 * n).filter(|&k| x.m[k] == 0).map(|k| words[k]).collect();
    pack_exceptions(&mut out, &absent, |_| NAN32)?;
    model.fit_scale(&words, &mut out)?;
    for c in 0..10 {
        let j: Vec<usize> = (0..n).filter(|&i| x.m[i * 10 + c] != 0).collect();
        if j.is_empty() {
            continue;
        }
        let (e, scale) = model.column(c, &j);
        let mut value: Vec<f64> = e.iter().zip(&scale).map(|(a, b)| a * b).collect();
        if c > 0 {
            let (order, cuts, kind) = model.variance_groups(c, &j);
            let excess: Vec<f64> = order
                .iter()
                .map(|&o| {
                    let v = f32::from_bits(words[j[o] * 10 + c]) as f64 / scale[o];
                    v * v - e[o] * e[o]
                })
                .collect();
            let sorted: Vec<f64> = order.iter().map(|&o| e[o]).collect();
            let (new, shared) = fit_variance(&excess, &sorted, &cuts, &kind)?;
            pack_bools(&mut out, &new)?;
            pack_array(&mut out, &shared, NUMBERS_TIGHT, None)?;
            value = add_variance(&e, &order, &cuts, &new, &shared)?.iter().zip(&scale).map(|(a, b)| a * b).collect();
        }
        let (expected, side, order) = rounding_order(&value, &e);
        let difference: Vec<i32> = order
            .iter()
            .map(|&o| (words[j[o] * 10 + c].wrapping_sub(expected[o].to_bits()) as i32).wrapping_mul(side[o]))
            .collect();
        pack_array(&mut out, &difference, NUMBERS_TIGHT, None)?;
    }
    Ok(out)
}

/// ``centroid_error.unpack_centroid_error`` without a grid: the words of the column.
pub fn decode(data: &[u8], x: &Inputs) -> Result<Vec<u32>, String> {
    let mut model = Model::new(x)?;
    let n = model.n;
    let mut r = Reader::new(data);
    let cells: Vec<usize> = (0..10 * n).filter(|&k| x.m[k] == 0).collect();
    let mut absent = vec![NAN32; cells.len()];
    unpack_exceptions(&mut r, &mut absent)?;
    let mut words = vec![NAN32; 10 * n];
    for (&k, &v) in cells.iter().zip(&absent) {
        words[k] = v;
    }
    model.read_scale(&mut r)?;
    for c in 0..10 {
        let j: Vec<usize> = (0..n).filter(|&i| x.m[i * 10 + c] != 0).collect();
        if j.is_empty() {
            continue;
        }
        let (e, scale) = model.column(c, &j);
        let mut value: Vec<f64> = e.iter().zip(&scale).map(|(a, b)| a * b).collect();
        if c > 0 {
            let (order, cuts, _) = model.variance_groups(c, &j);
            let new = unpack_bools(&mut r, Some(cuts.len() - 1))?;
            let shared = r.array::<f32>(new.iter().filter(|&&b| b).count())?;
            value = add_variance(&e, &order, &cuts, &new, &shared)?.iter().zip(&scale).map(|(a, b)| a * b).collect();
        }
        let (expected, side, order) = rounding_order(&value, &e);
        let difference = r.array::<i32>(j.len())?;
        for (&o, &d) in order.iter().zip(&difference) {
            words[j[o] * 10 + c] = expected[o].to_bits().wrapping_add(d.wrapping_mul(side[o]) as u32);
        }
    }
    r.finished()?;
    Ok(words)
}

// Python ------------------------------------------------------------------------------------

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

type PyInputs<'py> = (
    PyReadonlyArray2<'py, f32>,
    PyReadonlyArray2<'py, u8>,
    PyReadonlyArray2<'py, i32>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray2<'py, i64>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray1<'py, f32>,
);

fn view<'a>(p: &'a PyInputs<'_>) -> PyResult<Inputs<'a>> {
    Ok(Inputs {
        error_al: p.0.as_slice()?,
        m: p.1.as_slice()?,
        gates: p.2.as_slice()?,
        transit_id: p.3.as_slice()?,
        t: p.4.as_slice()?,
        zeta: p.5.as_slice()?,
        g_mag: p.6.as_slice()?,
        rate: p.7.as_slice()?,
    })
}

#[pyfunction]
fn encode_centroid_error<'py>(
    py: Python<'py>,
    error: PyReadonlyArray2<'py, f32>,
    inputs: PyInputs<'py>,
) -> PyResult<Bound<'py, PyBytes>> {
    let x = view(&inputs)?;
    let e = error.as_slice()?;
    let out = py.allow_threads(|| encode(e, &x)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn decode_centroid_error<'py>(
    py: Python<'py>,
    data: &[u8],
    inputs: PyInputs<'py>,
) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let x = view(&inputs)?;
    let words = py.allow_threads(|| decode(data, &x)).map_err(PyValueError::new_err)?;
    let n = words.len() / 10;
    numpy::ndarray::Array2::from_shape_vec((n, 10), words)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_centroid_error, m)?)?;
    m.add_function(wrap_pyfunction!(decode_centroid_error, m)?)?;
    Ok(())
}
