//! Distances to the last charge injection, read off the detector clock.
//!
//! The charge advances one pixel per ``PIXEL_TIME`` and is injected every 2000 pixels.
//! An affine clock per slot of nine minutes, fitted to the pixel fractions, gives the
//! phase of every time. Every step repeats `pixel_clock.py` (`tests/reference/pixel_clock.py`).

use crate::blobs::{pack_array, Reader, NUMBERS};
use crate::npy::{maximum, pairwise, rint};
use crate::positions::to_i64;
use crate::sorting::rank_keys;

const SLOT_BITS: u32 = 39;
const PIXEL_TIME: f64 = 982800.01378;
const GRID_CHANGES: [i64; 3] = [154456050000000000, 188224800000000000, 255762300000000000];
const FRACTION_OFFSET: [f64; 4] = [-1.0, -0.35, 1.6, 4.3];
const GATE_PIXELS: [i64; 13] = [0, 0, 0, 0, -240, 0, 0, -183, -119, 9, 265, 777, -797];
const GATE_PHASE_STEPS: [f64; 13] =
    [-95736.0, 0.0, 0.0, 0.0, -29500.0, 0.0, 0.0, -119612.0, -107324.0, -101180.0, -98108.0, -96572.0, -96120.75];

/// ``np.searchsorted(GRID_CHANGES, t)``.
fn grid_index(t: i64) -> usize {
    GRID_CHANGES.iter().filter(|&&c| c < t).count()
}

/// Float ``x % b`` as NumPy's remainder.
fn remainder(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m + b
        } else {
            m
        }
    } else {
        0.0f64.copysign(b)
    }
}

/// ``np.spacing`` of a float32: away from zero, and the smallest step for both zeros.
fn spacing(x: f32) -> f32 {
    if x.is_infinite() {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let away = if x < 0.0 { x.next_down() } else { x.next_up() };
    away - x
}

/// The sum of ten values along a row, as ``x.sum(1)``.
fn row_sum(x: &[f64]) -> f64 {
    0.0 + pairwise(x.len(), &|k| x[k], 0)
}

/// Unique keys: first row of each, the rank of every row, and the counts.
fn groups(keys: &[i64]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let (ranks, count) = rank_keys(keys);
    let inv: Vec<usize> = ranks.into_iter().map(|r| r as usize).collect();
    let mut first = vec![usize::MAX; count];
    let mut counts = vec![0usize; count];
    for (i, &g) in inv.iter().enumerate() {
        first[g] = first[g].min(i);
        counts[g] += 1;
    }
    (first, inv, counts)
}

/// `pixel_clock._clock_phase`: pixel phase of every time, from an affine fit per slot.
fn clock_phase(t: &[i64], s: &[f32]) -> Vec<f64> {
    let n = t.len() / 10;
    let slot: Vec<i64> = (0..n).map(|i| t[i * 10] >> SLOT_BITS).collect();
    let (first, inv, count) = groups(&slot);
    let count: Vec<f64> = count.iter().map(|&c| (10 * c) as f64).collect();
    let elapsed = |i: usize, c: usize| {
        let dt = t[i * 10 + c].wrapping_sub(slot[i] << SLOT_BITS);
        (dt as f64 / PIXEL_TIME, dt as f64 * 1.0e-9)
    };
    let start: Vec<f64> = first
        .iter()
        .map(|&i| t[i * 10].wrapping_sub(slot[i] << SLOT_BITS) as f64 / PIXEL_TIME - s[i * 10] as f64)
        .collect();
    let wrapped = |i: usize| {
        let mut xy = ([0.0f64; 10], [0.0f64; 10]);
        for c in 0..10 {
            let (pixels, x) = elapsed(i, c);
            let y = (pixels - s[i * 10 + c] as f64) - start[inv[i]];
            xy.0[c] = x;
            xy.1[c] = y - rint(y);
        }
        xy
    };
    let groups = start.len();
    let (mut a, mut b) = (vec![0.0f64; n], vec![0.0f64; n]);
    for i in 0..n {
        let (x, y) = wrapped(i);
        a[i] = row_sum(&x);
        b[i] = row_sum(&y);
    }
    let x_mean: Vec<f64> =
        crate::npy::bincount(&inv, |i| a[i], groups).iter().zip(&count).map(|(s, c)| s / c).collect();
    let y_mean: Vec<f64> =
        crate::npy::bincount(&inv, |i| b[i], groups).iter().zip(&count).map(|(s, c)| s / c).collect();
    for i in 0..n {
        let (mut x, y) = wrapped(i);
        for v in x.iter_mut() {
            *v -= x_mean[inv[i]];
        }
        a[i] = row_sum(&std::array::from_fn::<f64, 10, _>(|c| x[c] * y[c]));
        b[i] = row_sum(&std::array::from_fn::<f64, 10, _>(|c| x[c] * x[c]));
    }
    let top = crate::npy::bincount(&inv, |i| a[i], groups);
    let bottom = crate::npy::bincount(&inv, |i| b[i], groups);
    let slope: Vec<f64> = (0..groups).map(|g| top[g] / maximum(bottom[g], 1e-12)).collect();
    let origin: Vec<f64> = (0..groups).map(|g| remainder((start[g] + y_mean[g]) - slope[g] * x_mean[g], 1.0)).collect();
    let mut phase = vec![0.0f64; n * 10];
    for i in 0..n {
        for c in 0..10 {
            let (pixels, x) = elapsed(i, c);
            phase[i * 10 + c] = (pixels - origin[inv[i]]) - slope[inv[i]] * x;
        }
    }
    phase
}

/// `pixel_clock._Injection`.
struct Injection {
    pixels: Vec<i64>,
    fraction: Vec<f64>,
    group: Vec<usize>,
    first: Vec<usize>,
}

impl Injection {
    fn new(t: &[i64], s: &[f32], gates: &[usize], transit_id: &[i64]) -> Self {
        let n = transit_id.len();
        let mut phase = clock_phase(t, s);
        let mut pixels = vec![0i64; n * 10];
        let mut fraction = vec![0.0f64; n * 10];
        for i in 0..n {
            let offset = FRACTION_OFFSET[grid_index(t[i * 10])];
            let slot = t[i * 10 + 1] >> SLOT_BITS;
            for c in 0..10 {
                let k = i * 10 + c;
                phase[k] -= rint(phase[k] - s[k] as f64);
                phase[k] += offset / PIXEL_TIME;
                pixels[k] = to_i64(rint(t[k].wrapping_sub(slot << SLOT_BITS) as f64 / PIXEL_TIME - phase[k]))
                    .wrapping_add(GATE_PIXELS[gates[k]]);
                fraction[k] = phase[k] + GATE_PHASE_STEPS[gates[k]] / 262144.0;
            }
        }
        let keys: Vec<i64> = (0..n)
            .map(|i| (t[i * 10 + 1] >> SLOT_BITS).wrapping_mul(8).wrapping_add((transit_id[i] >> 12) & 7))
            .collect();
        let (first, group, _) = groups(&keys);
        Injection { pixels, fraction, group, first }
    }

    /// Expected float32 words of the cells ``ok``, the side of the rounding, and its zone.
    fn expect(&self, ok: &[usize], base: &[i16], correction: &[i16]) -> (Vec<i32>, Vec<i32>, Vec<usize>) {
        let mut out = (Vec::with_capacity(ok.len()), Vec::with_capacity(ok.len()), Vec::with_capacity(ok.len()));
        for (&k, &corr) in ok.iter().zip(correction) {
            let (i, c) = (k / 10, k % 10);
            let whole = self.pixels[k].wrapping_add(base[self.group[i] * 10 + c] as i64).wrapping_add(corr as i64);
            let x = remainder(whole.rem_euclid(2000) as f64 + self.fraction[k], 2000.0);
            let centre = x as f32;
            let delta = (x - centre as f64) * PIXEL_TIME;
            let margin = spacing(centre) as f64 * (PIXEL_TIME * 0.5) - delta.abs();
            out.0.push(centre.to_bits() as i32);
            out.1.push(if delta >= 0.0 { 1 } else { -1 });
            out.2.push(if margin.is_nan() { 4 } else { [0.5, 1.0, 2.0, 4.0].iter().filter(|&&b| b < margin).count() });
        }
        out
    }
}

fn checked_gates(gates: &[i32]) -> Result<Vec<usize>, String> {
    gates
        .iter()
        .map(|&g| usize::try_from(g).ok().filter(|&g| g < 13).ok_or_else(|| "Gate out of range".to_string()))
        .collect()
}

/// ``pixel_clock.pack_injection``: column ``source_dist_to_last_ci``.
pub fn encode(
    t: &[i64],
    s: &[f32],
    gates: &[i32],
    transit_id: &[i64],
    distance: &[f32],
    error_al: &[f32],
) -> Result<Vec<u8>, String> {
    let n = transit_id.len();
    if [t.len(), s.len(), gates.len(), distance.len(), error_al.len()].iter().any(|&l| l != 10 * n) {
        return Err("injection: columns of different lengths".into());
    }
    let gates = checked_gates(gates)?;
    let ok: Vec<bool> = distance.iter().map(|d| d.is_finite()).collect();
    let expected: Vec<bool> = (0..10 * n).map(|k| k % 10 != 0 && error_al[k].is_finite()).collect();
    let mut out = Vec::new();
    pack_array(
        &mut out,
        &(0..10 * n).filter(|&k| ok[k] != expected[k]).map(|k| k as u32).collect::<Vec<u32>>(),
        NUMBERS,
        None,
    )?;
    pack_array(
        &mut out,
        &(0..10 * n).filter(|&k| !ok[k]).map(|k| distance[k].to_bits()).collect::<Vec<u32>>(),
        NUMBERS,
        None,
    )?;
    let model = Injection::new(t, s, &gates, transit_id);
    let cells: Vec<usize> = (0..10 * n).filter(|&k| ok[k]).collect();
    let mut rest = vec![0i64; 10 * n];
    for &k in &cells {
        rest[k] = to_i64(rint(distance[k] as f64 - model.fraction[k])).wrapping_sub(model.pixels[k]).rem_euclid(2000);
    }
    let count = model.first.len();
    let mut base = vec![0i16; count * 10];
    for c in 0..10 {
        let mut first = vec![n; count];
        for i in (0..n).filter(|&i| ok[i * 10 + c]) {
            first[model.group[i]] = first[model.group[i]].min(i);
        }
        for (g, &i) in first.iter().enumerate() {
            if i < n {
                base[g * 10 + c] = rest[i * 10 + c] as i16;
            }
        }
    }
    let correction: Vec<i16> = cells
        .iter()
        .map(|&k| {
            (rest[k].wrapping_sub(base[model.group[k / 10] * 10 + k % 10] as i64) + 1000)
                .rem_euclid(2000)
                .wrapping_sub(1000) as i16
        })
        .collect();
    pack_array(&mut out, &base, NUMBERS, None)?;
    pack_array(&mut out, &correction, NUMBERS, None)?;
    let (centre, side, zone) = model.expect(&cells, &base, &correction);
    let error: Vec<i32> = (0..cells.len())
        .map(|p| (distance[cells[p]].to_bits() as i32).wrapping_sub(centre[p]).wrapping_mul(side[p]))
        .collect();
    for z in 0..5 {
        pack_array(
            &mut out,
            &(0..cells.len()).filter(|&p| zone[p] == z).map(|p| error[p]).collect::<Vec<i32>>(),
            NUMBERS,
            None,
        )?;
    }
    Ok(out)
}

/// ``pixel_clock.unpack_injection``.
pub fn decode(
    r: &mut Reader,
    t: &[i64],
    s: &[f32],
    gates: &[i32],
    transit_id: &[i64],
    error_al: &[f32],
) -> Result<Vec<f32>, String> {
    let n = transit_id.len();
    if [t.len(), s.len(), gates.len(), error_al.len()].iter().any(|&l| l != 10 * n) {
        return Err("injection: columns of different lengths".into());
    }
    let gates = checked_gates(gates)?;
    let mut ok: Vec<bool> = (0..10 * n).map(|k| k % 10 != 0 && error_al[k].is_finite()).collect();
    let flips = crate::blobs::decode_array::<u32>(r.blob()?)?;
    let original = ok.clone();
    for &k in &flips {
        let k = k as usize;
        *ok.get_mut(k).ok_or("Injection flag outside the column")? = !original[k];
    }
    let absent: Vec<usize> = (0..10 * n).filter(|&k| !ok[k]).collect();
    let mut distance = vec![0.0f32; 10 * n];
    for (&k, w) in absent.iter().zip(r.array::<u32>(absent.len())?) {
        distance[k] = f32::from_bits(w);
    }
    let model = Injection::new(t, s, &gates, transit_id);
    let base = r.array::<i16>(model.first.len() * 10)?;
    let cells: Vec<usize> = (0..10 * n).filter(|&k| ok[k]).collect();
    let correction = r.array::<i16>(cells.len())?;
    let (centre, side, zone) = model.expect(&cells, &base, &correction);
    let mut error = vec![0i32; cells.len()];
    for z in 0..5 {
        let at: Vec<usize> = (0..cells.len()).filter(|&p| zone[p] == z).collect();
        for (&p, v) in at.iter().zip(r.array::<i32>(at.len())?) {
            error[p] = v;
        }
    }
    for p in 0..cells.len() {
        distance[cells[p]] = f32::from_bits(centre[p].wrapping_add(error[p].wrapping_mul(side[p])) as u32);
    }
    Ok(distance)
}

// Python ------------------------------------------------------------------------------------

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

type PyClock<'py> =
    (PyReadonlyArray2<'py, i64>, PyReadonlyArray2<'py, f32>, PyReadonlyArray2<'py, i32>, PyReadonlyArray1<'py, i64>);

#[pyfunction]
fn encode_injection_stream<'py>(
    py: Python<'py>,
    clock: PyClock<'py>,
    distance: PyReadonlyArray2<'py, f32>,
    error_al: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (t, s, g, tid) = (clock.0.as_slice()?, clock.1.as_slice()?, clock.2.as_slice()?, clock.3.as_slice()?);
    let (d, e) = (distance.as_slice()?, error_al.as_slice()?);
    let out = py.allow_threads(|| encode(t, s, g, tid, d, e)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn decode_injection_stream<'py>(
    py: Python<'py>,
    data: PyBuffer<u8>,
    clock: PyClock<'py>,
    error_al: PyReadonlyArray2<'py, f32>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, usize)> {
    let bytes = crate::blobs::buffer_bytes(&data)?;
    let (t, s, g, tid) = (clock.0.as_slice()?, clock.1.as_slice()?, clock.2.as_slice()?, clock.3.as_slice()?);
    let e = error_al.as_slice()?;
    let mut r = Reader::new(&bytes);
    let d = py.allow_threads(|| decode(&mut r, t, s, g, tid, e)).map_err(PyValueError::new_err)?;
    let n = tid.len();
    let d = numpy::ndarray::Array2::from_shape_vec((n, 10), d).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((d.into_pyarray(py), r.position()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_injection_stream, m)?)?;
    m.add_function(wrap_pyfunction!(decode_injection_stream, m)?)?;
    Ok(())
}
