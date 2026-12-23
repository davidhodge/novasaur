//! Observation times of the default level.
//!
//! A polynomial in the position per slot of nine minutes predicts the time at AF5, and
//! a calibration per detector group, CCD and gate the times relative to it. The drift
//! chain then predicts each CCD from those already known, and images without a fit
//! are placed on the detector clock. Every step repeats the NumPy code that defined the
//! stream (`times.pack_times` with the chain in `tests/reference/standard_times.py`).

use crate::blobs::{pack_array, pack_smaller_u16, Reader, NUMBERS};
use crate::fits::{dispatch_plane_fit, dispatch_time_step};
use crate::lanes::log2_into;
use crate::maths::{det_atan2_scalar, det_sincos_scalar, det_solve_small, DEG2RAD};
use crate::npy::{fsum, maximum, median_i64, rint};
use crate::positions::to_i64;
use crate::sorting::{radix_order, rank_keys, row_nanmedian_f32};

const SLOT_BITS: u32 = 39;
const AF5: usize = 5;
const GROUPS: usize = 16;
/// From the centre of the field outwards, so that a neighbour is known for each CCD.
const CCD_ORDER: [usize; 9] = [4, 6, 3, 7, 2, 8, 1, 9, 0];
/// CCD positions along the scan, relative to AF5.
const CCD_POSITION: [f64; 10] = [-5.5, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0];
const PLANE_STEPS: [f64; 3] = [2048.0, 65536.0, 64.0];
const VARIANCE_FLOOR: f64 = 0.08;
const DRIFT_RIDGE: f64 = 40.0;
/// Charge transfer period in ns.
const PIXEL_TIME: f64 = 982800.01378;
const GATE_DELAY: [i64; 13] =
    [0, 0, 0, 0, 2201100000, 0, 0, 2145440000, 2082530000, 1956720000, 1705130000, 1201940000, 783290000];
const GATE_PHASE_STEPS: [f64; 13] =
    [-95736.0, 0.0, 0.0, 0.0, -29500.0, 0.0, 0.0, -119612.0, -107324.0, -101180.0, -98108.0, -96572.0, -96120.75];
/// CCDs with a calibration per gate.
const GATED: [usize; 8] = [1, 2, 3, 4, 6, 7, 8, 9];

fn gate_phase(gate: usize) -> f64 {
    GATE_PHASE_STEPS[gate] / 262144.0
}

/// The columns that the times are predicted from.
pub struct Inputs<'a> {
    pub gates: &'a [i32],
    pub f: &'a [u8],
    pub row: &'a [i32],
    pub ra: &'a [f64],
    pub dec: &'a [f64],
    pub error_al: &'a [f32],
}

impl Inputs<'_> {
    fn len(&self) -> usize {
        self.ra.len()
    }

    /// Gates as table indices. A gate outside the table cannot be predicted.
    fn gates(&self) -> Result<Vec<usize>, String> {
        let n = self.len();
        if [self.f.len(), self.row.len(), self.dec.len()].iter().any(|&l| l != n)
            || self.gates.len() != 10 * n
            || self.error_al.len() != 10 * n
        {
            return Err("standard times: columns of different lengths".into());
        }
        if n == 0 {
            return Err("standard times: a file without rows".into());
        }
        if self.row.iter().any(|&r| !(0..8).contains(&r)) {
            return Err("standard times: detector row out of range".into());
        }
        self.gates
            .iter()
            .map(|&g| usize::try_from(g).ok().filter(|&g| g < 13).ok_or_else(|| "Gate out of range".to_string()))
            .collect()
    }
}

fn gate_delay(gates: &[usize], k: usize) -> i64 {
    if k % 10 == 0 {
        0
    } else {
        GATE_DELAY[gates[k]]
    }
}

// Brightness ------------------------------------------------------------------------------

/// `np.percentile(x, q)` of float32 values with the linear method.
fn percentiles(x: &[f32], q: &[f64]) -> Vec<f64> {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    q.iter()
        .map(|&q| {
            let v = (n - 1) as f64 * (q / 100.0);
            let (prev, next) =
                if v >= (n - 1) as f64 { (n - 1, n - 1) } else { (v.floor() as usize, v.floor() as usize + 1) };
            let g = v - prev as f64;
            let (a, b) = (s[prev], s[next]);
            let d = (b - a) as f64;
            if g >= 0.5 {
                b as f64 - d * (1.0 - g)
            } else {
                a as f64 + d * g
            }
        })
        .collect()
}

/// `decoder.brightness_class`: class 0 to 4 of each row by the median error of its images.
pub fn brightness_class(error_al: &[f32], n: usize) -> Result<Vec<u8>, String> {
    let mat: Vec<f32> = (0..n).flat_map(|i| error_al[i * 10 + 1..i * 10 + 10].iter().copied()).collect();
    let median = row_nanmedian_f32(&mat, 9, 1);
    let ok: Vec<bool> = median.iter().map(|m| m.is_finite() && *m > 0.0).collect();
    let input: Vec<f64> = median.iter().zip(&ok).map(|(&m, &o)| if o { m as f64 } else { 1.0 }).collect();
    let mut log = vec![0.0; n];
    log2_into(&input, &mut log);
    let x: Vec<f32> = log.iter().zip(&ok).map(|(&l, &o)| if o { l as f32 } else { 0.0 }).collect();
    let bins: Vec<f32> = percentiles(&x, &[10.0, 25.0, 45.0, 70.0]).into_iter().map(|v| v as f32).collect();
    if bins.windows(2).all(|w| w[0] <= w[1]) {
        Ok(x.iter().map(|&v| bins.iter().filter(|&&b| b <= v).count() as u8).collect())
    } else {
        Err("brightness classes: bins out of order".into())
    }
}

// Frame -----------------------------------------------------------------------------------

/// The model of the AF5 times and, once these are known, the order of the rows.
struct Frame {
    n: usize,
    group: Vec<usize>,
    x: Vec<f64>,
    y: Vec<f64>,
    basis: Vec<[f64; 6]>,
    slots: Vec<i64>,
    slot: Vec<usize>,
    coef: Vec<[i64; 6]>,
    offset: [i64; GROUPS],
    centre: [[i64; 10]; GROUPS],
    gate_centre: [[i64; 13]; 10],
    t5: Vec<i64>,
    across: Vec<f64>,
    order: Vec<usize>,
    segment: Vec<usize>,
    segments: usize,
}

impl Frame {
    fn new(inp: &Inputs) -> Result<Self, String> {
        let n = inp.len();
        let mean = |v: &[f64]| fsum(v.iter().copied()).map(|s| s / v.len() as f64);
        let (ra_mean, dec_mean) = (mean(inp.ra)?, mean(inp.dec)?);
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut basis = Vec::with_capacity(n);
        for i in 0..n {
            let xi = (inp.ra[i] - ra_mean) * det_sincos_scalar(inp.dec[i] * DEG2RAD).1;
            let yi = inp.dec[i] - dec_mean;
            x.push(xi);
            y.push(yi);
            basis.push([xi, yi, 1.0, xi * xi, xi * yi, yi * yi]);
        }
        let group = (0..n).map(|i| (inp.f[i] != 0) as usize * 8 + inp.row[i] as usize).collect();
        Ok(Frame {
            n,
            group,
            x,
            y,
            basis,
            slots: Vec::new(),
            slot: Vec::new(),
            coef: Vec::new(),
            offset: [0; GROUPS],
            centre: [[0; 10]; GROUPS],
            gate_centre: [[0; 13]; 10],
            t5: Vec::new(),
            across: Vec::new(),
            order: Vec::new(),
            segment: Vec::new(),
            segments: 0,
        })
    }

    fn polynomial(&self, i: usize) -> i64 {
        let (b, c) = (&self.basis[i], &self.coef[self.slot[i]]);
        let mut total = b[0] * c[0] as f64;
        for k in 1..6 {
            total += b[k] * c[k] as f64;
        }
        to_i64(rint(0.0 + total))
    }

    /// Fit the polynomials. Returns the residuals.
    fn fit(&mut self, t5: &[i64]) -> Result<Vec<i64>, String> {
        let keys: Vec<i64> = t5.iter().map(|&t| t >> SLOT_BITS).collect();
        let (ranks, count) = rank_keys(&keys);
        self.slot = ranks.into_iter().map(|r| r as usize).collect();
        self.slots = vec![0; count];
        for (&s, &k) in self.slot.iter().zip(&keys) {
            self.slots[s] = k;
        }
        if count >= 65536 {
            return Err("standard times: too many slots".into());
        }
        let low: Vec<i64> = (0..self.n).map(|i| t5[i].wrapping_sub(self.slots[self.slot[i]] << SLOT_BITS)).collect();
        let mut a = vec![[0.0f64; 36]; count];
        let mut b = vec![[0.0f64; 6]; count];
        for i in 0..self.n {
            let (s, row) = (self.slot[i], &self.basis[i]);
            for p in 0..6 {
                b[s][p] += row[p] * low[i] as f64;
                for q in 0..=p {
                    a[s][p * 6 + q] += row[p] * row[q];
                }
            }
        }
        self.coef = Vec::with_capacity(count);
        for s in 0..count {
            let mut m = [0.0f64; 36];
            for p in 0..6 {
                for q in 0..=p {
                    m[p * 6 + q] = a[s][p * 6 + q] + if p == q { 1e-9 } else { 0.0 };
                    m[q * 6 + p] = a[s][p * 6 + q] + if p == q { 1e-9 } else { 0.0 };
                }
            }
            let mut rhs = b[s];
            let mut sol = [0.0f64; 6];
            det_solve_small(&mut m, &mut rhs, 6, &mut sol);
            self.coef.push(sol.map(|v| to_i64(rint(v))));
        }
        let mut error: Vec<i64> = (0..self.n).map(|i| low[i].wrapping_sub(self.polynomial(i))).collect();
        for g in 0..GROUPS {
            let rows: Vec<usize> = (0..self.n).filter(|&i| self.group[i] == g).collect();
            if !rows.is_empty() {
                let values: Vec<i64> = rows.iter().map(|&i| error[i]).collect();
                self.offset[g] = to_i64(rint(median_i64(&values)));
                for &i in &rows {
                    error[i] = error[i].wrapping_sub(self.offset[g]);
                }
            }
        }
        Ok(error)
    }

    fn pack(&self, out: &mut Vec<u8>) -> Result<(), String> {
        out.extend_from_slice(&(self.slots.len() as u32).to_le_bytes());
        pack_array(out, &self.slots, NUMBERS, None)?;
        pack_array(out, &self.coef.concat(), NUMBERS, None)?;
        out.extend(self.offset.iter().flat_map(|v| v.to_le_bytes()));
        pack_smaller_u16(out, &self.slot.iter().map(|&s| s as u16).collect::<Vec<u16>>())
    }

    fn read(&mut self, r: &mut Reader) -> Result<(), String> {
        let count = r.u32()? as usize;
        self.slots = r.array::<i64>(count)?;
        let coef = r.array::<i64>(count.checked_mul(6).ok_or("Too many slots")?)?;
        self.coef = coef.chunks_exact(6).map(|c| c.try_into().unwrap()).collect();
        for (g, b) in r.take(GROUPS * 8)?.chunks_exact(8).enumerate() {
            self.offset[g] = i64::from_le_bytes(b.try_into().unwrap());
        }
        self.slot = r.smaller_u16(self.n)?.into_iter().map(|s| s as usize).collect();
        if self.slot.iter().any(|&s| s >= count) {
            return Err("standard times: slot out of range".into());
        }
        Ok(())
    }

    /// AF5 times without the residuals.
    fn expected(&self, i: usize) -> i64 {
        (self.slots[self.slot[i]] << SLOT_BITS)
            .wrapping_add(self.polynomial(i))
            .wrapping_add(self.offset[self.group[i]])
    }

    /// Order the rows by group, slot and position across the scan.
    fn arrange(&mut self, t5: Vec<i64>) {
        let n = self.n;
        self.across = (0..n)
            .map(|i| {
                let c = &self.coef[self.slot[i]];
                let (a, b) = (c[0] as f64, c[1] as f64);
                let norm = maximum(libm::hypot(a, b), 1.0);
                (-b * self.x[i] + a * self.y[i]) / norm
            })
            .collect();
        let slot: Vec<i64> = t5.iter().map(|&t| t >> SLOT_BITS).collect();
        // ``lexsort(across, slot)`` and then a stable sort by group.
        let by_across = crate::npy::argsort_f64(&self.across);
        let keys: Vec<u64> = by_across.iter().map(|&i| crate::sorting::flip(slot[i])).collect();
        let by_slot: Vec<usize> = radix_order(&keys).into_iter().map(|k| by_across[k as usize]).collect();
        let keys: Vec<u64> = by_slot.iter().map(|&i| self.group[i] as u64).collect();
        self.order = radix_order(&keys).into_iter().map(|k| by_slot[k as usize]).collect();
        let low = slot.iter().copied().min().unwrap_or(0);
        let key: Vec<i64> = self
            .order
            .iter()
            .map(|&i| ((self.group[i] as i64) << 32).wrapping_add(slot[i].wrapping_sub(low)))
            .collect();
        let mut seg = 0;
        self.segment = Vec::with_capacity(n);
        for p in 0..n {
            if p > 0 && key[p] != key[p - 1] {
                seg += 1;
            }
            self.segment.push(seg);
        }
        self.segments = if n == 0 { 0 } else { seg + 1 };
        self.t5 = t5;
    }
}

// Drift chain -------------------------------------------------------------------------------

/// The inputs of the chain in the order of the frame (`standard.times.Rows`).
struct Rows {
    t5: Vec<i64>,
    gates: Vec<usize>,
    x: Vec<f64>,
    dt: Vec<f64>,
    base: Vec<i64>,
    seen: Vec<bool>,
    variance: Vec<f64>,
}

impl Rows {
    fn new(frame: &Frame, gates: &[usize], error_al: &[f32]) -> Self {
        let n = frame.n;
        let o = &frame.order;
        let t5: Vec<i64> = o.iter().map(|&i| frame.t5[i]).collect();
        let gates_o: Vec<usize> = o.iter().flat_map(|&i| gates[i * 10..i * 10 + 10].iter().copied()).collect();
        let count = crate::npy::bincount(&frame.segment, |_| 1.0, frame.segments);
        let centred = |z: &[f64]| {
            let total = crate::npy::bincount(&frame.segment, |i| z[i], frame.segments);
            (0..n).map(|i| z[i] - total[frame.segment[i]] / count[frame.segment[i]]).collect::<Vec<f64>>()
        };
        let x = centred(&o.iter().map(|&i| frame.across[i]).collect::<Vec<f64>>());
        let dt = centred(
            &t5.iter().map(|&t| t.wrapping_sub(t >> SLOT_BITS << SLOT_BITS) as f64 * 1.0e-9).collect::<Vec<f64>>(),
        );
        let mut base = vec![0i64; n * 10];
        let mut seen = vec![false; n * 10];
        let mut variance = vec![0.0f64; n * 10];
        for (p, &i) in o.iter().enumerate() {
            for c in 0..10 {
                let k = p * 10 + c;
                let g = gates_o[k];
                base[k] = t5[p]
                    .wrapping_add(frame.centre[frame.group[i]][c])
                    .wrapping_add(frame.gate_centre[c][g])
                    .wrapping_add(gate_delay(&gates_o, k));
                let e = error_al[i * 10 + c];
                seen[k] = e.is_finite();
                let wide = if e.is_nan() { 1000.0 } else { crate::positions::nan_to_num(e as f64) };
                variance[k] = wide * wide + VARIANCE_FLOOR;
            }
        }
        Rows { t5, gates: gates_o, x, dt, base, seen, variance }
    }

    fn column<T: Copy>(v: &[T], c: usize) -> Vec<T> {
        v.iter().skip(c).step_by(10).copied().collect()
    }

    /// A robust plane in position and time per segment and CCD, in stored steps.
    fn fit_planes(&self, d: &[i64], segments: usize, segment: &[i64]) -> Vec<i64> {
        let mut out = Vec::with_capacity(9 * 3 * segments);
        let af5 = Self::column(&self.variance, AF5);
        for c in CCD_ORDER {
            let s2: Vec<f64> = Self::column(&self.variance, c).iter().zip(&af5).map(|(a, b)| a + b).collect();
            let plane = dispatch_plane_fit(&Self::column(d, c), &self.x, &self.dt, &s2, segment, segments);
            for (k, p) in plane.iter().enumerate() {
                out.extend(p.iter().map(|&v| to_i64(rint(v / PLANE_STEPS[k]))));
            }
        }
        out
    }

    /// Rows and CCDs without an image fit, the slot number of each, and that of every row.
    fn lost(&self) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let cells: Vec<usize> = (0..self.seen.len()).filter(|&k| !self.seen[k]).collect();
        let keys: Vec<i64> = cells.iter().map(|&k| self.t5[k / 10] >> SLOT_BITS).collect();
        let slot: Vec<usize> = rank_keys(&keys).0.into_iter().map(|r| r as usize).collect();
        let mut of_row = vec![0usize; self.t5.len()];
        for (&k, &s) in cells.iter().zip(&slot) {
            of_row[k / 10] = s;
        }
        (cells, slot, of_row)
    }
}

/// `times.fit_clock`: origin and drift of the detector clock per slot, from lost images.
fn fit_clock(t: &[i64], t5: &[i64], gates: &[usize], slot: &[usize]) -> Vec<[f64; 2]> {
    let m = slot.iter().map(|&s| s + 1).max().unwrap_or(0);
    let n = t.len();
    let dt: Vec<f64> = (0..n).map(|i| t[i].wrapping_sub(t5[i] >> SLOT_BITS << SLOT_BITS) as f64 / PIXEL_TIME).collect();
    let phase: Vec<f64> = (0..n).map(|i| dt[i] + gate_phase(gates[i])).collect();
    let (mut s, mut c) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        (s[i], c[i]) = det_sincos_scalar(2.0 * std::f64::consts::PI * (10.0 * phase[i]));
    }
    let total = |w: &dyn Fn(usize) -> f64| crate::npy::bincount(slot, w, m);
    let (ss, cc) = (total(&|i| s[i]), total(&|i| c[i]));
    let mut origin: Vec<f64> = (0..m).map(|g| det_atan2_scalar(ss[g], cc[g]) / (20.0 * std::f64::consts::PI)).collect();
    let mut u: Vec<f64> = (0..n).map(|i| phase[i] - origin[slot[i]]).collect();
    for v in u.iter_mut() {
        *v -= rint(10.0 * *v) / 10.0;
    }
    let x: Vec<f64> = dt.iter().map(|v| v * 1e-6).collect();
    let mut drift = vec![0.0f64; m];
    for limit in [0.010, 0.001, 0.000020] {
        let w: Vec<f64> = u.iter().map(|v| (v.abs() < limit) as i64 as f64).collect();
        let weighted = |a: &dyn Fn(usize) -> f64| total(&|i| a(i) * w[i]);
        let count: Vec<f64> = total(&|i| w[i]).into_iter().map(|v| v + 1.0e-10).collect();
        let (sx, su) = (weighted(&|i| x[i]), weighted(&|i| u[i]));
        let x_mean: Vec<f64> = (0..m).map(|g| sx[g] / count[g]).collect();
        let u_mean: Vec<f64> = (0..m).map(|g| su[g] / count[g]).collect();
        let v: Vec<f64> = (0..n).map(|i| x[i] - x_mean[slot[i]]).collect();
        let (svu, svv) = (weighted(&|i| v[i] * u[i]), weighted(&|i| v[i] * v[i]));
        let gain: Vec<f64> = (0..m).map(|g| svu[g] / (svv[g] + 1.0e-10)).collect();
        for g in 0..m {
            origin[g] += u_mean[g] - gain[g] * x_mean[g];
            drift[g] += gain[g];
        }
        for i in 0..n {
            u[i] -= u_mean[slot[i]] + gain[slot[i]] * v[i];
            u[i] -= rint(10.0 * u[i]) / 10.0;
        }
    }
    (0..m).map(|g| [origin[g], drift[g]]).collect()
}

/// `times._TenthGrid`: grid point numbers of times and times of grid points.
struct TenthGrid {
    origin: Vec<i64>,
    slope: Vec<f64>,
    offset: Vec<f64>,
    centre: Vec<i64>,
}

impl TenthGrid {
    fn new(base: &[i64], t5: &[i64], gates: &[usize], clock: &[[f64; 2]]) -> Self {
        let mut g = TenthGrid {
            origin: t5.iter().map(|&t| t >> SLOT_BITS << SLOT_BITS).collect(),
            slope: clock.iter().map(|c| 1.0 - c[1] * 1.0e-6).collect(),
            offset: gates.iter().zip(clock).map(|(&gate, c)| gate_phase(gate) - c[0]).collect(),
            centre: Vec::new(),
        };
        g.centre = (0..base.len()).map(|i| g.number(base[i], i)).collect();
        g
    }

    fn number(&self, t: i64, i: usize) -> i64 {
        to_i64(rint(10.0 * ((t.wrapping_sub(self.origin[i]) as f64 / PIXEL_TIME) * self.slope[i] + self.offset[i])))
    }

    fn time(&self, number: i64, i: usize) -> i64 {
        to_i64(rint(((number as f64 * 0.1 - self.offset[i]) * PIXEL_TIME) / self.slope[i]))
    }
}

/// `times.pack_lost`.
fn pack_lost(
    out: &mut Vec<u8>,
    base: &[i64],
    t5: &[i64],
    gates: &[usize],
    clock: &[[f64; 2]],
    t: &[i64],
) -> Result<(), String> {
    let grid = TenthGrid::new(base, t5, gates, clock);
    let n = t.len();
    let number: Vec<i64> = (0..n).map(|i| grid.number(t[i], i)).collect();
    let rest: Vec<i64> =
        (0..n).map(|i| t[i].wrapping_sub(grid.origin[i]).wrapping_sub(grid.time(number[i], i))).collect();
    let hit: Vec<bool> = rest.iter().map(|r| r.wrapping_abs() < 12).collect();
    pack_array(out, &hit.iter().map(|&h| h as i16).collect::<Vec<i16>>(), NUMBERS, None)?;
    let pick = |f: &dyn Fn(usize) -> i64, want: bool| (0..n).filter(|&i| hit[i] == want).map(f).collect::<Vec<i64>>();
    pack_array(out, &pick(&|i| number[i].wrapping_sub(grid.centre[i]), true), NUMBERS, None)?;
    pack_array(out, &pick(&|i| rest[i], true), NUMBERS, None)?;
    pack_array(out, &pick(&|i| t[i].wrapping_sub(base[i]), false), NUMBERS, None)
}

fn unpack_lost(
    r: &mut Reader,
    base: &[i64],
    t5: &[i64],
    gates: &[usize],
    clock: &[[f64; 2]],
) -> Result<Vec<i64>, String> {
    let grid = TenthGrid::new(base, t5, gates, clock);
    let n = base.len();
    let hit: Vec<bool> = r.array::<i16>(n)?.into_iter().map(|h| h != 0).collect();
    let hits = hit.iter().filter(|&&h| h).count();
    let number = r.array::<i64>(hits)?;
    let rest = r.array::<i64>(hits)?;
    let other = r.array::<i64>(n - hits)?;
    let mut t = base.to_vec();
    let (mut a, mut b) = (0, 0);
    for i in 0..n {
        if hit[i] {
            let num = number[a].wrapping_add(grid.centre[i]);
            t[i] = grid.origin[i].wrapping_add(grid.time(num, i)).wrapping_add(rest[a]);
            a += 1;
        } else {
            t[i] = t[i].wrapping_add(other[b]);
            b += 1;
        }
    }
    Ok(t)
}

/// The chain over the CCDs, in either direction. ``code(c, expected, zone, d)`` stores or restores ``d[:, c]``.
fn steps(
    rows: &Rows,
    planes: &[i64],
    segments: usize,
    segment: &[i64],
    d: &mut [i64],
    mut code: impl FnMut(usize, &[i64], &[i8], &mut [i64]) -> Result<(), String>,
) -> Result<(), String> {
    let n = rows.t5.len();
    let mut state = vec![0.0f64; n * 5];
    for i in 0..n {
        state[i * 5] = 1.0 / rows.variance[i * 10 + AF5];
    }
    let mut last: Option<(Vec<f64>, Vec<i64>, Vec<i64>, f64)> = None;
    for (p, &c) in CCD_ORDER.iter().enumerate() {
        let plane: Vec<Vec<f64>> = (0..3)
            .map(|k| {
                planes[(p * 3 + k) * segments..(p * 3 + k + 1) * segments]
                    .iter()
                    .map(|&v| v as f64 * PLANE_STEPS[k])
                    .collect()
            })
            .collect();
        let variance = Rows::column(&rows.variance, c);
        let seen = Rows::column(&rows.seen, c);
        let previous = last.as_ref().map(|(v, d, g, z)| (v.as_slice(), d.as_slice(), g.as_slice(), *z));
        let (geometry, expected, zone) = dispatch_time_step(
            &mut state,
            previous,
            [&plane[0], &plane[1], &plane[2]],
            segment,
            &rows.x,
            &rows.dt,
            &variance,
            &seen,
            CCD_POSITION[c],
            DRIFT_RIDGE,
        );
        code(c, &expected, &zone, d)?;
        last = Some((variance, Rows::column(d, c), geometry, CCD_POSITION[c]));
    }
    Ok(())
}

/// ``times.pack_times(t, gates, f, row, ra, dec, DriftChain(brightness_class(error_al), error_al))``.
pub fn encode(t: &[i64], inp: &Inputs) -> Result<Vec<u8>, String> {
    let gates = inp.gates()?;
    let n = inp.len();
    if t.len() != 10 * n {
        return Err("standard times: ten times per transit".into());
    }
    let brightness = brightness_class(inp.error_al, n)?;
    let tu: Vec<i64> = (0..n * 10).map(|k| t[k].wrapping_sub(gate_delay(&gates, k))).collect();
    let mut frame = Frame::new(inp)?;
    let t5: Vec<i64> = (0..n).map(|i| tu[i * 10 + AF5]).collect();
    let error = frame.fit(&t5)?;
    let mut out = Vec::new();
    frame.pack(&mut out)?;
    for b in 0..5 {
        let part: Vec<i64> = (0..n).filter(|&i| brightness[i] == b).map(|i| error[i]).collect();
        pack_array(&mut out, &part, NUMBERS, None)?;
    }
    let mut d: Vec<i64> = (0..n * 10).map(|k| tu[k].wrapping_sub(t5[k / 10])).collect();
    // Calibrate per group and CCD, then per CCD and gate.
    for g in 0..GROUPS {
        let rows: Vec<usize> = (0..n).filter(|&i| frame.group[i] == g).collect();
        if rows.is_empty() {
            continue;
        }
        for c in 0..10 {
            let values: Vec<i64> = rows.iter().map(|&i| d[i * 10 + c]).collect();
            frame.centre[g][c] = if c == AF5 { 0 } else { to_i64(rint(median_i64(&values))) };
        }
        for &i in &rows {
            for c in 0..10 {
                d[i * 10 + c] = d[i * 10 + c].wrapping_sub(frame.centre[g][c]);
            }
        }
    }
    for c in GATED {
        for gate in 1..13 {
            let rows: Vec<usize> = (0..n).filter(|&i| gates[i * 10 + c] == gate).collect();
            if rows.len() >= 5 {
                let values: Vec<i64> = rows.iter().map(|&i| d[i * 10 + c]).collect();
                let centre = to_i64(rint(median_i64(&values)));
                frame.gate_centre[c][gate] = centre;
                for &i in &rows {
                    d[i * 10 + c] = d[i * 10 + c].wrapping_sub(centre);
                }
            }
        }
    }
    out.extend(frame.centre.iter().flatten().flat_map(|v| v.to_le_bytes()));
    out.extend(frame.gate_centre.iter().flatten().flat_map(|v| v.to_le_bytes()));
    frame.arrange(t5);
    let mut d: Vec<i64> = frame.order.iter().flat_map(|&i| d[i * 10..i * 10 + 10].to_vec()).collect();

    // DriftChain.pack
    let rows = Rows::new(&frame, &gates, inp.error_al);
    let segment: Vec<i64> = frame.segment.iter().map(|&s| s as i64).collect();
    let planes = rows.fit_planes(&d, frame.segments, &segment);
    pack_array(&mut out, &planes, NUMBERS, None)?;
    let (cells, slot, of_row) = rows.lost();
    let at = |k: usize| (d[k].wrapping_add(rows.base[k]), rows.t5[k / 10], rows.gates[k]);
    let lost: Vec<(i64, i64, usize)> = cells.iter().map(|&k| at(k)).collect();
    let clock = fit_clock(
        &lost.iter().map(|v| v.0).collect::<Vec<_>>(),
        &lost.iter().map(|v| v.1).collect::<Vec<_>>(),
        &lost.iter().map(|v| v.2).collect::<Vec<_>>(),
        &slot,
    );
    let bytes: Vec<u8> = clock.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&bytes);
    let spread = |i: usize| if clock.is_empty() { [0.0, 0.0] } else { clock[of_row[i]] };
    steps(&rows, &planes, frame.segments, &segment, &mut d, |c, expected, zone, d| {
        let error: Vec<i64> = (0..n).map(|i| d[i * 10 + c].wrapping_sub(expected[i])).collect();
        for k in -2i8..6 {
            let part: Vec<i64> = (0..n).filter(|&i| zone[i] == k).map(|i| error[i]).collect();
            pack_array(&mut out, &part, NUMBERS, None)?;
        }
        let lost: Vec<usize> = (0..n).filter(|&i| !rows.seen[i * 10 + c]).collect();
        let base: Vec<i64> = lost.iter().map(|&i| rows.base[i * 10 + c].wrapping_add(expected[i])).collect();
        let t5: Vec<i64> = lost.iter().map(|&i| rows.t5[i]).collect();
        let gates: Vec<usize> = lost.iter().map(|&i| rows.gates[i * 10 + c]).collect();
        let clock: Vec<[f64; 2]> = lost.iter().map(|&i| spread(i)).collect();
        let t: Vec<i64> = lost.iter().zip(&base).map(|(&i, &b)| b.wrapping_add(error[i])).collect();
        pack_lost(&mut out, &base, &t5, &gates, &clock, &t)
    })?;
    Ok(out)
}

/// ``times.unpack_times`` with the drift chain: the times and the bytes read.
pub fn decode(data: &[u8], inp: &Inputs) -> Result<(Vec<i64>, usize), String> {
    let gates = inp.gates()?;
    let n = inp.len();
    let brightness = brightness_class(inp.error_al, n)?;
    let mut r = Reader::new(data);
    let mut frame = Frame::new(inp)?;
    frame.read(&mut r)?;
    let mut lead = vec![0i64; n];
    for b in 0..5 {
        let rows: Vec<usize> = (0..n).filter(|&i| brightness[i] == b).collect();
        for (&i, v) in rows.iter().zip(r.array::<i64>(rows.len())?) {
            lead[i] = v;
        }
    }
    let t5: Vec<i64> = (0..n).map(|i| lead[i].wrapping_add(frame.expected(i))).collect();
    let words = |b: &[u8]| b.chunks_exact(8).map(|w| i64::from_le_bytes(w.try_into().unwrap())).collect::<Vec<i64>>();
    let centre = words(r.take(GROUPS * 10 * 8)?);
    let gate_centre = words(r.take(10 * 13 * 8)?);
    for g in 0..GROUPS {
        frame.centre[g].copy_from_slice(&centre[g * 10..g * 10 + 10]);
    }
    for c in 0..10 {
        frame.gate_centre[c].copy_from_slice(&gate_centre[c * 13..c * 13 + 13]);
    }
    frame.arrange(t5);

    // DriftChain.unpack
    let rows = Rows::new(&frame, &gates, inp.error_al);
    let segment: Vec<i64> = frame.segment.iter().map(|&s| s as i64).collect();
    let planes = r.array::<i64>(27 * frame.segments)?;
    let (_, _, of_row) = rows.lost();
    let raw = r.blob()?;
    if raw.len() % 16 != 0 {
        return Err("standard times: damaged clock".into());
    }
    let clock: Vec<[f64; 2]> =
        raw.chunks_exact(16).map(|w| [0, 8].map(|o| f64::from_le_bytes(w[o..o + 8].try_into().unwrap()))).collect();
    if !clock.is_empty() && of_row.iter().any(|&s| s >= clock.len()) {
        return Err("standard times: clock of a slot is missing".into());
    }
    let spread = |i: usize| if clock.is_empty() { [0.0, 0.0] } else { clock[of_row[i]] };
    let mut d = vec![0i64; n * 10];
    steps(&rows, &planes, frame.segments, &segment, &mut d, |c, expected, zone, d| {
        let mut error = vec![0i64; n];
        for k in -2i8..6 {
            let at: Vec<usize> = (0..n).filter(|&i| zone[i] == k).collect();
            for (&i, v) in at.iter().zip(r.array::<i64>(at.len())?) {
                error[i] = v;
            }
        }
        let lost: Vec<usize> = (0..n).filter(|&i| !rows.seen[i * 10 + c]).collect();
        let base: Vec<i64> = lost.iter().map(|&i| rows.base[i * 10 + c].wrapping_add(expected[i])).collect();
        let t5: Vec<i64> = lost.iter().map(|&i| rows.t5[i]).collect();
        let gates: Vec<usize> = lost.iter().map(|&i| rows.gates[i * 10 + c]).collect();
        let clock: Vec<[f64; 2]> = lost.iter().map(|&i| spread(i)).collect();
        let t = unpack_lost(&mut r, &base, &t5, &gates, &clock)?;
        for (p, &i) in lost.iter().enumerate() {
            error[i] = t[p].wrapping_sub(base[p]);
        }
        for i in 0..n {
            d[i * 10 + c] = expected[i].wrapping_add(error[i]);
        }
        Ok(())
    })?;
    let mut t = vec![0i64; n * 10];
    for (p, &i) in frame.order.iter().enumerate() {
        for c in 0..10 {
            let mut v = d[p * 10 + c];
            if GATED.contains(&c) {
                v = v.wrapping_add(frame.gate_centre[c][gates[i * 10 + c]]);
            }
            v = v.wrapping_add(frame.centre[frame.group[i]][c]);
            if c == AF5 {
                v = 0;
            }
            t[i * 10 + c] = frame.t5[i].wrapping_add(v).wrapping_add(gate_delay(&gates, i * 10 + c));
        }
    }
    Ok((t, r.position()))
}

// Python ------------------------------------------------------------------------------------

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

type PyInputs<'py> = (
    PyReadonlyArray2<'py, i32>,
    PyReadonlyArray1<'py, u8>,
    PyReadonlyArray1<'py, i32>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray2<'py, f32>,
);

fn view<'a>(p: &'a PyInputs<'_>) -> PyResult<Inputs<'a>> {
    Ok(Inputs {
        gates: p.0.as_slice()?,
        f: p.1.as_slice()?,
        row: p.2.as_slice()?,
        ra: p.3.as_slice()?,
        dec: p.4.as_slice()?,
        error_al: p.5.as_slice()?,
    })
}

#[pyfunction]
fn encode_standard_times<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    inputs: PyInputs<'py>,
) -> PyResult<Bound<'py, PyBytes>> {
    let inp = view(&inputs)?;
    let t = t.as_slice()?;
    let out = py.allow_threads(|| encode(t, &inp)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

/// The times from a packet buffer that starts with their stream, and the bytes they took.
#[pyfunction]
fn decode_standard_times<'py>(
    py: Python<'py>,
    data: PyBuffer<u8>,
    inputs: PyInputs<'py>,
) -> PyResult<(Bound<'py, PyArray2<i64>>, usize)> {
    let inp = view(&inputs)?;
    let n = inp.len();
    let bytes = crate::blobs::buffer_bytes(&data)?;
    let (t, used) = py.allow_threads(|| decode(&bytes, &inp)).map_err(PyValueError::new_err)?;
    let t = numpy::ndarray::Array2::from_shape_vec((n, 10), t).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((t.into_pyarray(py), used))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_standard_times, m)?)?;
    m.add_function(wrap_pyfunction!(decode_standard_times, m)?)?;
    Ok(())
}
