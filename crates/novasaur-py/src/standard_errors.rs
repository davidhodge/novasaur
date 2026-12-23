//! Along- and across-scan errors of the image fits for the default level.
//!
//! The along-scan errors follow a photon-noise prior, fitted per CCD with the CCDs
//! already known (`error_response`). The ratio of both errors is a linear model in
//! octaves of magnitude, exposure, blur and the position of the image in its window.
//! Every step repeats the NumPy code that defined the streams
//! (`tests/reference/standard_errors.py`).

use crate::blobs::{pack_array, Reader, NUMBERS_TIGHT};
use crate::fits::least_squares;
use crate::image_errors::{response_run, Response};
use crate::lanes::log2_into;
use crate::maths::det_sincos_scalar;
use crate::npy::{argsort_f64, argsort_i64, clip, maximum, mean, median, minimum, rint, sum, to_i32};
use crate::positions::nan_to_num;
use crate::standard_colours::{pack_bools, unpack_bools};

const NAN32: u32 = 0x7FC0_0000;
/// Error word that the sky mapper holds for an image without a fit: 1000 radians in mas.
const UNFITTED: u32 = 206264800.0f32.to_bits();
const PAGE: usize = 32768;
const CCDS: [usize; 10] = [4, 3, 2, 1, 5, 6, 7, 8, 9, 0];
const FULL_MODEL: u8 = 2;
const GATE_DELAY: [i64; 13] =
    [0, 0, 0, 0, 2201100000, 0, 0, 2145440000, 2082530000, 1956720000, 1705130000, 1201940000, 783290000];

fn log2_all(x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    log2_into(x, &mut out);
    out
}

fn exp2_word(z: f64) -> u32 {
    (libm::exp2(clip(z, -100.0, 100.0)) as f32).to_bits()
}

// Along-scan errors -------------------------------------------------------------------------

/// The prior and the terms of the response (`standard.errors._ErrorModel`).
struct ErrorModel<'a> {
    gates: &'a [i32],
    g_mag: Vec<f64>,
    prior: Vec<f64>,
    x: Vec<f64>,
    sky: Vec<f64>,
    width: Vec<f64>,
    saturation: Vec<f64>,
    zeros: Vec<f64>,
    bright: Vec<bool>,
    group: &'a [i32],
    /// CCDs already known, in the order they were learned.
    known: Vec<(usize, Vec<f64>)>,
}

impl<'a> ErrorModel<'a> {
    fn new(gates: &'a [i32], group: &'a [i32], g_mag: &[f32], colour: &[f32]) -> Self {
        let n = g_mag.len();
        let g_mag: Vec<f64> =
            g_mag.iter().map(|&g| clip(if g.is_nan() { 18.0 } else { nan_to_num(g as f64) }, 8.0, 22.0)).collect();
        let x: Vec<f64> = g_mag.iter().map(|&g| clip(g - 18.0, -5.0, 4.0)).collect();
        let background: Vec<f64> = x.iter().map(|&v| libm::pow(10.0, 0.4 * (v - 0.5))).collect();
        let log = log2_all(&background.iter().map(|b| 1.0 + b).collect::<Vec<f64>>());
        let prior = (0..n).map(|i| (0.6643856 * x[i] + 0.5 * log[i]) - 0.8).collect();
        let width = colour
            .iter()
            .map(|&c| 1.45 / clip(if c.is_nan() { 1.45 } else { nan_to_num(c as f64) }, 0.9, 2.2) - 1.0)
            .collect();
        ErrorModel {
            gates,
            sky: background.iter().map(|b| b / (1.0 + b)).collect(),
            saturation: g_mag.iter().map(|&g| minimum(maximum(0.0, 13.0 - g), 5.0)).collect(),
            bright: g_mag.iter().map(|&g| g < 13.0).collect(),
            zeros: vec![0.0; n],
            prior,
            x,
            width,
            g_mag,
            group,
            known: Vec::new(),
        }
    }

    /// Error against the prior in octaves, for the given rows.
    fn excess(&self, words: impl Iterator<Item = (usize, u32)>) -> Vec<f64> {
        let (rows, x): (Vec<usize>, Vec<f64>) = words
            .map(|(i, w)| {
                let v = f32::from_bits(w);
                (i, clip(if v.is_nan() { 1.0 } else { nan_to_num(v as f64) }, 0.001, 250.0))
            })
            .unzip();
        log2_all(&x).iter().zip(&rows).map(|(l, &i)| l - self.prior[i]).collect()
    }

    /// Expected words for rows ``j`` of CCD ``c``, and the coefficients.
    fn predict(
        &self,
        c: usize,
        j: &[usize],
        sample: Option<(&[i64], &[f64])>,
        code: Vec<i16>,
    ) -> Result<(Vec<u32>, Vec<i16>), String> {
        let mut near: Vec<usize> = (0..self.known.len()).collect();
        near.sort_by_key(|&k| self.known[k].0.abs_diff(c));
        let n = self.prior.len();
        let column = |k: usize| (0..n).map(|i| self.gates[i * 10 + k]).collect::<Vec<i32>>();
        let gate = column(c);
        let gate_near = column(near.first().map_or(c, |&k| self.known[k].0));
        let m = Response {
            prior: &self.prior,
            x: &self.x,
            sky: &self.sky,
            width: &self.width,
            offset: &self.saturation,
            field: &self.zeros,
            bright: &self.bright,
            track: self.group,
            gate: &gate,
            gate_near: &gate_near,
            known: near.iter().map(|&k| self.known[k].1.as_slice()).collect(),
            lag: Vec::new(),
        };
        let mut code = code;
        if sample.is_none() && code.len() != m.active() + 48 {
            return Err("Damaged error coefficients".into());
        }
        let z = response_run(&m, sample, &mut code).ok_or("response: non-finite fit")?;
        Ok((j.iter().map(|&i| exp2_word(z[i])).collect(), code))
    }

    fn sample(&self, words: &[u32], c: usize, j: &[usize]) -> (Vec<i64>, Vec<f64>) {
        let rows: Vec<usize> = j.iter().step_by(1.max(j.len() / 20000)).copied().collect();
        let y =
            self.excess(rows.iter().map(|&i| (i, words[i * 10 + c]))).into_iter().map(|v| clip(v, -3.0, 5.0)).collect();
        (rows.into_iter().map(|i| i as i64).collect(), y)
    }

    fn learn(&mut self, c: usize, words: &[u32], present: &[bool]) {
        let n = present.len();
        let e = self.excess((0..n).map(|i| (i, words[i * 10 + c])));
        self.known.push((c, (0..n).map(|i| if present[i] { clip(e[i], -3.0, 5.0) } else { 0.0 }).collect()));
    }
}

fn error_al_inputs(m: &[u8], gates: &[i32], group: &[i32], g_mag: &[f32], colour: &[f32]) -> Result<usize, String> {
    let n = g_mag.len();
    if m.len() != 10 * n || gates.len() != 10 * n || group.len() != n || colour.len() != n {
        return Err("error_al: columns of different lengths".into());
    }
    if group.iter().any(|&g| !(0..16).contains(&g)) {
        return Err("error_al: group out of range".into());
    }
    Ok(n)
}

/// ``standard.errors.pack_error_al``.
pub fn encode_error_al(
    error: &[f32],
    m: &[u8],
    gates: &[i32],
    group: &[i32],
    g_mag: &[f32],
    colour: &[f32],
) -> Result<Vec<u8>, String> {
    let n = error_al_inputs(m, gates, group, g_mag, colour)?;
    if error.len() != 10 * n {
        return Err("error_al: ten errors per transit".into());
    }
    let words: Vec<u32> = error.iter().map(|e| e.to_bits()).collect();
    let mut missing: Vec<bool> = words.iter().map(|&w| w == NAN32).collect();
    let mut out = Vec::new();
    pack_bools(&mut out, &(0..10 * n).filter(|&k| m[k] == 0).map(|k| missing[k]).collect::<Vec<bool>>())?;
    let odd: Vec<u64> = (0..10 * n).filter(|&k| missing[k] && m[k] != 0).map(|k| k as u64).collect();
    pack_array(&mut out, &odd, NUMBERS_TIGHT, None)?;
    let placeholder: Vec<bool> = (0..n).map(|i| words[i * 10] == UNFITTED).collect();
    pack_bools(&mut out, &placeholder)?;
    for i in 0..n {
        missing[i * 10] |= placeholder[i];
    }
    let mut model = ErrorModel::new(gates, group, g_mag, colour);
    for c in CCDS {
        let present: Vec<bool> = (0..n).map(|i| !missing[i * 10 + c]).collect();
        let j: Vec<usize> = (0..n).filter(|&i| present[i]).collect();
        if j.is_empty() {
            continue;
        }
        let (rows, y) = model.sample(&words, c, &j);
        let (expected, code) = model.predict(c, &j, Some((&rows, &y)), Vec::new())?;
        out.extend(code.iter().flat_map(|v| v.to_le_bytes()));
        let order = argsort_f64(&j.iter().map(|&i| model.g_mag[i]).collect::<Vec<f64>>());
        let difference: Vec<i32> =
            order.iter().map(|&o| words[j[o] * 10 + c].wrapping_sub(expected[o]) as i32).collect();
        pack_array(&mut out, &difference, NUMBERS_TIGHT, Some(PAGE))?;
        model.learn(c, &words, &present);
    }
    Ok(out)
}

/// ``standard.errors.unpack_error_al``: the words of the column.
pub fn decode_error_al(
    data: &[u8],
    m: &[u8],
    gates: &[i32],
    group: &[i32],
    g_mag: &[f32],
    colour: &[f32],
) -> Result<Vec<u32>, String> {
    let n = error_al_inputs(m, gates, group, g_mag, colour)?;
    let mut r = Reader::new(data);
    let mut missing = vec![false; 10 * n];
    let absent: Vec<usize> = (0..10 * n).filter(|&k| m[k] == 0).collect();
    for (&k, b) in absent.iter().zip(unpack_bools(&mut r, Some(absent.len()))?) {
        missing[k] = b;
    }
    let odd = crate::blobs::decode_array::<u64>(r.blob()?)?;
    for k in odd {
        *missing.get_mut(k as usize).ok_or("Missing error outside the column")? = true;
    }
    let mut words = vec![NAN32; 10 * n];
    let placeholder = unpack_bools(&mut r, Some(n))?;
    for i in 0..n {
        if placeholder[i] {
            words[i * 10] = UNFITTED;
            missing[i * 10] = true;
        }
    }
    let mut model = ErrorModel::new(gates, group, g_mag, colour);
    for c in CCDS {
        let present: Vec<bool> = (0..n).map(|i| !missing[i * 10 + c]).collect();
        let j: Vec<usize> = (0..n).filter(|&i| present[i]).collect();
        if j.is_empty() {
            continue;
        }
        let count = 58 + [0, 5, 8].get(model.known.len()).copied().unwrap_or(11);
        let code: Vec<i16> = r.take(2 * count)?.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        let (expected, _) = model.predict(c, &j, None, code)?;
        let order = argsort_f64(&j.iter().map(|&i| model.g_mag[i]).collect::<Vec<f64>>());
        let difference = r.array::<i32>(j.len())?;
        for (&o, &d) in order.iter().zip(&difference) {
            words[j[o] * 10 + c] = expected[o].wrapping_add(d as u32);
        }
        model.learn(c, &words, &present);
    }
    r.finished()?;
    Ok(words)
}

// Across-scan errors ------------------------------------------------------------------------

/// The columns that the across-scan errors are predicted from (`standard.errors.ErrorInputs`).
pub struct ErrorInputs<'a> {
    pub error_al: &'a [f32],
    pub t: &'a [i64],
    pub angle: &'a [f64],
    pub zeta: &'a [f32],
    pub gates: &'a [i32],
    pub window: &'a [f32],
    pub rate: &'a [f32],
    pub fraction: &'a [f32],
    pub transit_id: &'a [i64],
    pub g_mag: &'a [f32],
    pub g_class: &'a [i32],
}

impl ErrorInputs<'_> {
    fn check(&self) -> Result<usize, String> {
        let n = self.zeta.len();
        let wide = [
            self.error_al.len(),
            self.t.len(),
            self.angle.len(),
            self.gates.len(),
            self.window.len(),
            self.fraction.len(),
        ];
        if wide.iter().any(|&l| l != 10 * n)
            || [self.rate.len(), self.transit_id.len(), self.g_mag.len(), self.g_class.len()] != [n; 4]
        {
            return Err("error_ac: columns of different lengths".into());
        }
        Ok(n)
    }
}

/// `standard.errors.expected_kind`: zero where an ordinary value is expected, else the special word.
fn expected_kind(x: &ErrorInputs, n: usize) -> Vec<u32> {
    let mut out = vec![NAN32; 10 * n];
    for i in 0..n {
        out[i * 10] = if x.error_al[i * 10].to_bits() == UNFITTED { UNFITTED } else { 0 };
        for c in 1..10 {
            out[i * 10 + c] = if x.g_class[i] < 2 && x.error_al[i * 10 + c].is_finite() { 0 } else { NAN32 };
        }
    }
    out
}

/// `standard.errors.reference_time`: time at the valid CCD closest to AF5, or at AF5.
fn reference_time(x: &ErrorInputs, i: usize) -> i64 {
    for c in [5, 4, 6, 3, 7, 2, 8, 1, 9, 0] {
        if x.angle[i * 10 + c].is_finite() {
            return x.t[i * 10 + c];
        }
    }
    x.t[i * 10 + 5]
}

fn octaves_input(v: f32) -> f64 {
    (if v.is_finite() && v > 0.0 && v < 1e8 { v } else { 1.0 }) as f64
}

fn clipped(v: f32, lo: f64, hi: f64) -> f64 {
    clip(nan_to_num(v as f64), lo, hi)
}

/// `standard.errors._window_phase`: offset of the image from the centre of its sky
/// mapper window, calibrated per detector row by a line across the window.
fn window_phase(x: &ErrorInputs, i: &[usize]) -> (Vec<f64>, Vec<bool>) {
    let len = i.len();
    let mut offset = Vec::with_capacity(len);
    let mut place = Vec::with_capacity(len);
    let mut group = Vec::with_capacity(len);
    for &r in i {
        let rate = clipped(x.rate[r], -1.2, 1.2);
        place.push(clip((nan_to_num(x.window[r * 10] as f64) - 1000.0) / 1000.0, -1.0, 1.0));
        let dt = x.t[r * 10].wrapping_sub(reference_time(x, r)) as f64 * 1e-9;
        offset.push((x.zeta[r] as f64 * (3600.0 / 0.1768) + rate * dt) - x.window[r * 10] as f64);
        group.push((x.transit_id[r] >> 12) & 15);
    }
    let valid: Vec<bool> = offset.iter().map(|v| v.is_finite()).collect();
    let mut phase = vec![0.0f64; len];
    let ix: Vec<usize> = (0..len).filter(|&p| valid[p]).collect();
    if ix.is_empty() {
        return (phase, valid);
    }
    let keys: Vec<i64> = ix.iter().map(|&p| group[p] * 10).collect();
    let ix: Vec<usize> = argsort_i64(&keys).into_iter().map(|o| ix[o]).collect();
    let mut low = 0;
    while low < ix.len() {
        let mut high = low + 1;
        while high < ix.len() && group[ix[high]] == group[ix[low]] {
            high += 1;
        }
        let rows = &ix[low..high];
        let values: Vec<f64> = rows.iter().map(|&p| offset[p]).collect();
        let centre = median(&values);
        let y: Vec<f64> = values.iter().map(|v| v - centre).collect();
        let ok: Vec<usize> = (0..rows.len()).filter(|&k| y[k].abs() < 3.0).collect();
        if !ok.is_empty() {
            let px: Vec<f64> = rows.iter().map(|&p| place[p]).collect();
            let near: Vec<f64> = ok.iter().map(|&k| px[k]).collect();
            let m = mean(&near);
            let dx: Vec<f64> = near.iter().map(|v| v - m).collect();
            let slope = sum(&dx.iter().zip(&ok).map(|(d, &k)| d * y[k]).collect::<Vec<f64>>())
                / (1.0 + sum(&dx.iter().map(|d| d * d).collect::<Vec<f64>>()));
            let rest: Vec<f64> = (0..rows.len()).map(|k| y[k] - slope * px[k]).collect();
            let level = mean(&ok.iter().map(|&k| rest[k]).collect::<Vec<f64>>());
            for (k, &p) in rows.iter().enumerate() {
                phase[p] = rest[k] - level;
            }
        }
        low = high;
    }
    (phase, valid)
}

/// `standard.errors._terms`: along-scan errors in octaves, and the terms of the linear model.
fn terms(x: &ErrorInputs, i: &[usize], c: &[usize], phase: Option<(&[f64], &[bool])>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let len = i.len();
    let sky_mapper = phase.is_some();
    let al = log2_all(&(0..len).map(|k| octaves_input(x.error_al[i[k] * 10 + c[k]])).collect::<Vec<f64>>());
    let flag = |b: bool| b as u8 as f64;
    let bright: Vec<f64> = i.iter().map(|&r| flag(x.g_class[r] < 2)).collect();
    let not_bright: Vec<f64> = i.iter().map(|&r| flag(x.g_class[r] >= 2)).collect();
    let slope: Vec<f64> = i
        .iter()
        .map(|&r| {
            (clip(if x.g_mag[r].is_nan() { 18.0 } else { nan_to_num(x.g_mag[r] as f64) }, 4.0, 23.0) - 16.0) / 4.0
        })
        .collect();
    let group: Vec<i64> = i.iter().map(|&r| (x.transit_id[r] >> 12) & 15).collect();
    let exposure: Vec<f64> =
        (0..len).map(|k| 4.42 - 2e-9 * GATE_DELAY[x.gates[i[k] * 10 + c[k]].clamp(0, 12) as usize] as f64).collect();
    let g_class: Vec<i32> = i.iter().map(|&r| x.g_class[r].clamp(0, 3)).collect();
    let size: Vec<f64> = al.iter().map(|&a| clip(a, -6.0, 10.0)).collect();
    let is = |k: i32| g_class.iter().map(|&g| flag(g == k)).collect::<Vec<f64>>();
    let times = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).collect::<Vec<f64>>();
    let scale = |a: &[f64], s: f64| a.iter().map(|v| v * s).collect::<Vec<f64>>();
    let square = |a: &[f64]| a.iter().map(|v| v * v).collect::<Vec<f64>>();
    let mut out = vec![vec![1.0; len], slope.clone(), square(&slope), scale(&size, 0.25)];
    if sky_mapper {
        for k in 0..3 {
            out.push(is(k));
        }
        for k in 0..3 {
            out.push(times(&is(k), &slope));
        }
        out.push(scale(&times(&bright, &size), 0.25));
    } else {
        out.push(bright.iter().zip(is(0)).map(|(b, e)| b * 0.0 + e).collect());
        out.push(log2_all(&exposure).iter().map(|v| v / 4.0).collect());
        for k in 1..9 {
            out.push(c.iter().map(|&cc| flag(cc == k)).collect());
        }
    }
    let rate: Vec<f64> = i.iter().map(|&r| clipped(x.rate[r], -1.2, 1.2)).collect();
    let spread: Vec<f64> =
        (0..len).map(|k| 1.0 + (rate[k] * exposure[k]) * (rate[k] * exposure[k]) / (12.0 * (0.6 * 0.6))).collect();
    let blur: Vec<f64> = log2_all(&spread).iter().map(|v| 0.5 * v).collect();
    let fraction: Vec<f64> = (0..len)
        .map(|k| {
            let f = x.fraction[i[k] * 10 + c[k]];
            (if f.is_nan() { 0.5 } else { nan_to_num(f as f64) }) - 0.5
        })
        .collect();
    let place: Vec<f64> =
        (0..len).map(|k| clip((nan_to_num(x.window[i[k] * 10 + c[k]] as f64) - 1000.0) / 1000.0, -1.0, 1.0)).collect();
    let curve: Vec<f64> = square(&fraction).iter().map(|v| 4.0 * v).collect();
    out.extend([blur.clone(), square(&blur), rate.clone(), fraction.clone(), curve.clone(), place.clone()]);
    if let Some((offset, valid)) = phase {
        let valid: Vec<f64> = valid.iter().map(|&v| flag(v)).collect();
        let mut s = vec![0.0; len];
        let mut k = vec![0.0; len];
        let mut k2 = vec![0.0; len];
        for p in 0..len {
            let (sp, cp) = det_sincos_scalar(std::f64::consts::PI * 0.5 * offset[p]);
            s[p] = (sp * valid[p]) * not_bright[p];
            k[p] = (cp * valid[p]) * not_bright[p];
            k2[p] = (det_sincos_scalar(std::f64::consts::PI * offset[p]).1 * valid[p]) * not_bright[p];
        }
        let two = is(2);
        out.extend([
            k.clone(),
            s.clone(),
            k2.clone(),
            scale(&valid, 1.0),
            times(&k, &blur),
            times(&k, &slope),
            times(&s, &two),
            times(&k, &two),
            times(&k2, &blur),
        ]);
        out.extend([
            times(&blur, &bright),
            times(&square(&blur), &bright),
            times(&blur, &slope),
            times(&rate, &bright),
            times(&fraction, &bright),
            times(&curve, &bright),
        ]);
    } else {
        out.push(times(&blur, &is(0)));
        out.push(times(&blur, &place));
    }
    for g in (1..16).filter(|&g| g != 8) {
        out.push(group.iter().map(|&v| flag(v == g)).collect());
    }
    (al, out)
}

/// The linear model for the sky mapper or for the other CCDs (`standard.errors._RatioModel`).
struct RatioModel<'a> {
    x: &'a ErrorInputs<'a>,
    i: Vec<usize>,
    c: Vec<usize>,
    phase: Option<(Vec<f64>, Vec<bool>)>,
}

impl RatioModel<'_> {
    fn terms(&self, k: &[usize]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let i: Vec<usize> = k.iter().map(|&p| self.i[p]).collect();
        let c: Vec<usize> = k.iter().map(|&p| self.c[p]).collect();
        let phase = self.phase.as_ref().map(|(o, v)| {
            (k.iter().map(|&p| o[p]).collect::<Vec<f64>>(), k.iter().map(|&p| v[p]).collect::<Vec<bool>>())
        });
        terms(self.x, &i, &c, phase.as_ref().map(|(o, v)| (o.as_slice(), v.as_slice())))
    }

    fn size(&self) -> usize {
        if self.phase.is_some() {
            46
        } else {
            36
        }
    }

    /// Coefficients in steps of 1/2048 from at most 50000 values.
    fn fit(&self, error: &[f32]) -> Result<Vec<i16>, String> {
        let ok: Vec<usize> =
            (0..error.len()).filter(|&p| error[p].is_finite() && error[p] > 0.0 && error[p] < 1e8).collect();
        let ok: Vec<usize> = ok.iter().step_by(1.max(ok.len().div_ceil(50000))).copied().collect();
        let (al, columns) = self.terms(&ok);
        let m = columns.len();
        let target = log2_all(&ok.iter().map(|&p| octaves_input(error[p])).collect::<Vec<f64>>());
        let y: Vec<f64> = target.iter().zip(&al).map(|(t, a)| clip(t - a, -4.0, 6.0)).collect();
        let rows: Vec<f64> = (0..ok.len()).flat_map(|r| columns.iter().map(move |col| col[r])).collect();
        let fit = least_squares(&rows, m, &y, 2.0)?;
        Ok(fit.iter().map(|&v| to_i32(clip(rint(v * 2048.0), -32768.0, 32767.0)) as i16).collect())
    }

    /// Expected words, evaluated in blocks of 32768 rows.
    fn predict(&self, coefs: &[i16]) -> Vec<u32> {
        let weights: Vec<f64> = coefs.iter().map(|&b| b as f64 / 2048.0).collect();
        let mut out = Vec::with_capacity(self.i.len());
        for start in (0..self.i.len()).step_by(32768) {
            let k: Vec<usize> = (start..(start + 32768).min(self.i.len())).collect();
            let (mut z, columns) = self.terms(&k);
            for (col, &w) in columns.iter().zip(&weights) {
                for (o, v) in z.iter_mut().zip(col) {
                    *o += v * w;
                }
            }
            out.extend(z.iter().map(|&v| exp2_word(v)));
        }
        out
    }
}

/// `standard.errors._selections`: ordinary values of the sky mapper, then of the others.
fn selections(kind: &[u32], n: usize) -> [(Vec<usize>, Vec<usize>, bool); 2] {
    let first: Vec<usize> = (0..n).filter(|&i| kind[i * 10] == 0).collect();
    let cells: Vec<usize> = (0..n).flat_map(|i| (1..10).map(move |c| i * 10 + c)).filter(|&k| kind[k] == 0).collect();
    [
        (first.clone(), vec![0; first.len()], true),
        (cells.iter().map(|k| k / 10).collect(), cells.iter().map(|k| k % 10).collect(), false),
    ]
}

fn model<'a>(x: &'a ErrorInputs<'a>, i: Vec<usize>, c: Vec<usize>, sky_mapper: bool) -> RatioModel<'a> {
    let phase = if sky_mapper { Some(window_phase(x, &i)) } else { None };
    RatioModel { x, i, c, phase }
}

fn magnitude_order(x: &ErrorInputs, i: &[usize]) -> Vec<usize> {
    argsort_f64(&i.iter().map(|&r| x.g_mag[r] as f64).collect::<Vec<f64>>())
}

/// ``standard.errors.pack_error_ac``.
pub fn encode_error_ac(error: &[f32], x: &ErrorInputs) -> Result<Vec<u8>, String> {
    let n = x.check()?;
    if error.len() != 10 * n {
        return Err("error_ac: ten errors per transit".into());
    }
    let words: Vec<u32> = error.iter().map(|e| e.to_bits()).collect();
    let mut kind = expected_kind(x, n);
    let odd: Vec<u64> = (0..10 * n).filter(|&k| kind[k] != 0 && kind[k] != words[k]).map(|k| k as u64).collect();
    for &k in &odd {
        kind[k as usize] = 0;
    }
    let mut out = vec![FULL_MODEL];
    pack_array(&mut out, &odd, NUMBERS_TIGHT, None)?;
    for (i, c, sky_mapper) in selections(&kind, n) {
        let values: Vec<f32> = i.iter().zip(&c).map(|(&r, &cc)| error[r * 10 + cc]).collect();
        let order = magnitude_order(x, &i);
        let ratio = model(x, i, c, sky_mapper);
        let coefs = ratio.fit(&values)?;
        out.extend(coefs.iter().flat_map(|v| v.to_le_bytes()));
        let expected = ratio.predict(&coefs);
        let difference: Vec<i32> =
            order.iter().map(|&o| values[o].to_bits().wrapping_sub(expected[o]) as i32).collect();
        pack_array(&mut out, &difference, NUMBERS_TIGHT, None)?;
    }
    Ok(out)
}

/// ``standard.errors.unpack_error_ac``: the words of the column.
pub fn decode_error_ac(data: &[u8], x: &ErrorInputs) -> Result<Vec<u32>, String> {
    let n = x.check()?;
    let mut r = Reader::new(data);
    if r.take(1)?[0] != FULL_MODEL {
        return Err("Unsupported stream of across-scan errors".into());
    }
    let mut words = expected_kind(x, n);
    for k in crate::blobs::decode_array::<u64>(r.blob()?)? {
        *words.get_mut(k as usize).ok_or("Error outside the column")? = 0;
    }
    for (i, c, sky_mapper) in selections(&words, n) {
        let order = magnitude_order(x, &i);
        let cells: Vec<usize> = i.iter().zip(&c).map(|(&r, &cc)| r * 10 + cc).collect();
        let ratio = model(x, i, c, sky_mapper);
        let coefs: Vec<i16> =
            r.take(2 * ratio.size())?.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        let expected = ratio.predict(&coefs);
        let difference = r.array::<i32>(cells.len())?;
        for (&o, &d) in order.iter().zip(&difference) {
            words[cells[o]] = expected[o].wrapping_add(d as u32);
        }
    }
    r.finished().map_err(|_| "Unexpected bytes after the across-scan errors".to_string())?;
    Ok(words)
}

// Python ------------------------------------------------------------------------------------

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn table<'py>(py: Python<'py>, v: Vec<u32>) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let n = v.len() / 10;
    numpy::ndarray::Array2::from_shape_vec((n, 10), v)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

type PyAlong<'py> = (
    PyReadonlyArray2<'py, u8>,
    PyReadonlyArray2<'py, i32>,
    PyReadonlyArray1<'py, i32>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray1<'py, f32>,
);

#[pyfunction]
fn encode_error_al_stream<'py>(
    py: Python<'py>,
    error: PyReadonlyArray2<'py, f32>,
    inputs: PyAlong<'py>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (e, m, g, gr, mag, col) = (
        error.as_slice()?,
        inputs.0.as_slice()?,
        inputs.1.as_slice()?,
        inputs.2.as_slice()?,
        inputs.3.as_slice()?,
        inputs.4.as_slice()?,
    );
    let out = py.allow_threads(|| encode_error_al(e, m, g, gr, mag, col)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn decode_error_al_stream<'py>(
    py: Python<'py>,
    data: &[u8],
    inputs: PyAlong<'py>,
) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let (m, g, gr, mag, col) =
        (inputs.0.as_slice()?, inputs.1.as_slice()?, inputs.2.as_slice()?, inputs.3.as_slice()?, inputs.4.as_slice()?);
    let words = py.allow_threads(|| decode_error_al(data, m, g, gr, mag, col)).map_err(PyValueError::new_err)?;
    table(py, words)
}

type PyAcross<'py> = (
    (
        PyReadonlyArray2<'py, f32>,
        PyReadonlyArray2<'py, i64>,
        PyReadonlyArray2<'py, f64>,
        PyReadonlyArray1<'py, f32>,
        PyReadonlyArray2<'py, i32>,
        PyReadonlyArray2<'py, f32>,
    ),
    (
        PyReadonlyArray1<'py, f32>,
        PyReadonlyArray2<'py, f32>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, f32>,
        PyReadonlyArray1<'py, i32>,
    ),
);

fn view<'a>(p: &'a PyAcross<'_>) -> PyResult<ErrorInputs<'a>> {
    let (a, b) = p;
    Ok(ErrorInputs {
        error_al: a.0.as_slice()?,
        t: a.1.as_slice()?,
        angle: a.2.as_slice()?,
        zeta: a.3.as_slice()?,
        gates: a.4.as_slice()?,
        window: a.5.as_slice()?,
        rate: b.0.as_slice()?,
        fraction: b.1.as_slice()?,
        transit_id: b.2.as_slice()?,
        g_mag: b.3.as_slice()?,
        g_class: b.4.as_slice()?,
    })
}

#[pyfunction]
fn encode_error_ac_stream<'py>(
    py: Python<'py>,
    error: PyReadonlyArray2<'py, f32>,
    inputs: PyAcross<'py>,
) -> PyResult<Bound<'py, PyBytes>> {
    let x = view(&inputs)?;
    let e = error.as_slice()?;
    let out = py.allow_threads(|| encode_error_ac(e, &x)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn decode_error_ac_stream<'py>(
    py: Python<'py>,
    data: &[u8],
    inputs: PyAcross<'py>,
) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let x = view(&inputs)?;
    let words = py.allow_threads(|| decode_error_ac(data, &x)).map_err(PyValueError::new_err)?;
    table(py, words)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_error_al_stream, m)?)?;
    m.add_function(wrap_pyfunction!(decode_error_al_stream, m)?)?;
    m.add_function(wrap_pyfunction!(encode_error_ac_stream, m)?)?;
    m.add_function(wrap_pyfunction!(decode_error_ac_stream, m)?)?;
    Ok(())
}
