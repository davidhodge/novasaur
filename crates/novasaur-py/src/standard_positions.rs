//! Along- and across-scan offsets of the default level, one row group at a time.
//!
//! A source model per star, the motion of Gaia during a transit, the rotation of the
//! offsets onto an integer lattice, and the CCDs predicted one by one. Every step
//! repeats the NumPy code that defined the stream (`tests/reference/positions.py`), in
//! its order of operations, so that both write the same packets.

use crate::blobs::{pack_array, Reader, NUMBERS_TIGHT};
use crate::fits::{add_blocks, dispatch_robust_fit, Block, Design};
use crate::lanes::log2_into;
use crate::maths::{det_sincos_scalar, det_solve_small, DEG2RAD, RAD2DEG};
use crate::npy::{
    argsort_f64, argsort_i64, central_ccd, clip, cross, float_key, floor_divide, maximum, median, minimum,
    nan_to_num_f32, reduceat_segment, rint, runs, sum3, to_i16, to_i32, unzigzag16, unzigzag64, zigzag16, zigzag64,
};
use crate::positions::{
    al_to_lattice, center_rows, lattice_to_al, nan_to_num, to_i64, unrotate_search, Center, Lattice, Motion,
};
use crate::row_group::{decode_sky_mapper_positions, encode_sky_mapper_positions};
use crate::scan_frames::scan_frame;
use crate::sorting::{radix_order, rank_keys};

/// Milliarcseconds per radian.
const MAS: f64 = 206264806.2470964;
/// Julian year in s and in ns.
const YEAR_S: f64 = 365.25 * 86400.0;
const YEAR_NS: f64 = 365.25 * 86400e9;
/// Light travel time per astronomical unit in s, and in ns.
const AU_S: f64 = 499.0047838361564;
const AU_NS: f64 = AU_S * 1e9;
/// Nominal scan rate in mas per ns.
const SCAN_RATE: f64 = 59955.65e-9;
/// Order of the primary coordinates: from AF5 to both ends of the field.
const CCDS: [usize; 9] = [5, 4, 3, 2, 1, 6, 7, 8, 9];
/// Flags of a stream: exponents that depend on the star, and two that are always set.
const PER_STAR: u8 = 1;
const ALWAYS: u8 = 6;
/// Change of the observation time per gate, in ns.
const GATE_DELAY: [i64; 13] =
    [0, 0, 0, 0, 2201100000, 0, 0, 2145440000, 2082530000, 1956720000, 1705130000, 1201940000, 783290000];

/// The columns of one row group that positions are predicted from.
pub struct Rows<'a> {
    pub angle: &'a [f64],
    pub t: &'a [i64],
    pub source: &'a [i64],
    pub ra: &'a [f64],
    pub dec: &'a [f64],
    /// Parallax factors and barycentric correction: NaN without a scan angle.
    pub factor_al: &'a [f32],
    pub factor_ac: &'a [f32],
    pub correction: &'a [f32],
    pub zeta: &'a [f32],
    pub rate: &'a [f32],
    pub gates: &'a [i32],
    pub window: &'a [f32],
    pub transit_id: &'a [i64],
    pub g_mag: &'a [f32],
    pub g_class: &'a [i32],
    pub colour: &'a [f32],
}

impl Rows<'_> {
    fn len(&self) -> usize {
        self.source.len()
    }

    fn check(&self) -> Result<(), String> {
        let n = self.len();
        let rows = [self.ra.len(), self.dec.len(), self.factor_al.len(), self.factor_ac.len(), self.correction.len()];
        let more = [self.zeta.len(), self.rate.len(), self.transit_id.len(), self.g_mag.len(), self.g_class.len()];
        let wide = [self.angle.len(), self.t.len(), self.gates.len(), self.window.len()];
        if rows.iter().chain(&more).any(|&l| l != n) || self.colour.len() != n || wide.iter().any(|&l| l != 10 * n) {
            return Err("standard positions: columns of different lengths".into());
        }
        if n == 0 {
            return Err("standard positions: an empty row group".into());
        }
        Ok(())
    }
}

// Source model -----------------------------------------------------------------

/// `sky.source_terms`: along- and across-scan terms of proper motion and parallax.
struct Terms {
    al: Vec<[f64; 3]>,
    ac: Vec<[f64; 3]>,
    ok: Vec<bool>,
}

fn source_terms(r: &Rows) -> Terms {
    let n = r.len();
    let mut out = Terms { al: Vec::with_capacity(n), ac: Vec::with_capacity(n), ok: Vec::with_capacity(n) };
    for i in 0..n {
        let years = ((r.t[i * 10 + 5] as f64 + r.correction[i] as f64) / YEAR_NS) - 7.5;
        let (s, c) = det_sincos_scalar(r.angle[i * 10 + 5] * DEG2RAD);
        let al = [-s * years, c * years, r.factor_al[i] as f64];
        let ac = [c * years, s * years, r.factor_ac[i] as f64];
        let ok = al.iter().chain(&ac).all(|v| v.is_finite());
        out.al.push(if ok { al } else { [0.0; 3] });
        out.ac.push(if ok { ac } else { [0.0; 3] });
        out.ok.push(ok);
    }
    out
}

/// Weighted normal equations per run of a source, summed as `np.add.reduceat`, and solved.
fn solve_runs(terms: &[[f64; 3]], target: &[f64], w: &[f64], starts: &[usize], ridge: f64) -> Vec<[f64; 3]> {
    let n = terms.len();
    let mut out = Vec::with_capacity(starts.len());
    for (k, &start) in starts.iter().enumerate() {
        let stop = starts.get(k + 1).copied().unwrap_or(n);
        let mut gram = [0.0f64; 9];
        let mut rhs = [0.0f64; 3];
        for a in 0..3 {
            for b in 0..3 {
                let total = reduceat_segment(start, stop, &|i| (terms[i][a] * terms[i][b]) * w[i]);
                gram[a * 3 + b] = total + if a == b { ridge } else { 0.0 };
            }
            rhs[a] = reduceat_segment(start, stop, &|i| (terms[i][a] * target[i]) * w[i]);
        }
        let mut sol = [0.0f64; 3];
        det_solve_small(&mut gram, &mut rhs, 3, &mut sol);
        out.push(sol);
    }
    out
}

#[inline(always)]
fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    sum3(a[0] * b[0], a[1] * b[1], a[2] * b[2])
}

/// `sky.fit_sources`: robust fit of the across-scan offsets at AF5 per source.
fn fit_sources(r: &Rows, ac: &[f64], starts: &[usize], star: &[usize]) -> Vec<[f32; 3]> {
    let st = source_terms(r);
    let n = r.len();
    let mut terms = st.ac;
    let mut target = vec![0.0f64; n];
    for i in 0..n {
        let offset = ac[i * 10 + 5];
        if st.ok[i] && offset.is_finite() {
            target[i] = offset;
        } else {
            terms[i] = [0.0; 3];
        }
    }
    let mut w = vec![1.0f64; n];
    let mut fit = Vec::new();
    for _ in 0..4 {
        fit = solve_runs(&terms, &target, &w, starts, 1e-12);
        for i in 0..n {
            let residual = (target[i] - dot(&terms[i], &fit[star[i]])).abs();
            w[i] = 1.0 / maximum(1.0, residual / 3.0e-7);
        }
    }
    fit.iter().map(|f| [f[0] as f32, f[1] as f32, f[2] as f32]).collect()
}

/// Terms per transit that do not depend on the source model: `motion.transit_motion`.
struct TransitMotion {
    growth: Vec<f64>,
    across: Vec<f64>,
    tilt: Vec<f64>,
    drift: Vec<f64>,
    speed: Vec<f64>,
    curve: Vec<f64>,
}

/// `motion._velocity`: Gaia's velocity along the scan, across it and towards the star.
fn velocity(r: &Rows) -> [Vec<f64>; 3] {
    let n = r.len();
    let omega = 2.0 * std::f64::consts::PI / YEAR_S;
    let mut frame = Vec::with_capacity(n);
    let mut t = Vec::with_capacity(n);
    let mut place = Vec::with_capacity(n);
    let mut vel = Vec::with_capacity(n);
    for i in 0..n {
        let finite: Vec<u8> = (0..10).map(|c| r.angle[i * 10 + c].is_finite() as u8).collect();
        let k = central_ccd(&finite);
        t.push(r.t[i * 10 + k] as f64 * 1e-9);
        let f = scan_frame(r.angle[i * 10 + k], r.ra[i], r.dec[i]);
        let corr = r.correction[i] as f64 / AU_NS;
        let (fal, fac) = (r.factor_al[i] as f64, r.factor_ac[i] as f64);
        let p = [0, 1, 2].map(|c| (f[0][c] * corr + f[1][c] * fal) + f[2][c] * fac);
        vel.push(cross([0.0, -0.397778, 0.917482], p).map(|v| omega * v));
        frame.push(f);
        place.push(p);
    }
    let good: Vec<usize> = (0..n).filter(|&i| place[i].iter().all(|v| v.is_finite())).collect();
    if good.len() > 1 {
        let tg: Vec<f64> = good.iter().map(|&i| t[i]).collect();
        let ix: Vec<usize> = argsort_f64(&tg).into_iter().map(|o| good[o]).collect();
        let mut start = vec![0usize];
        for p in 1..ix.len() {
            if t[ix[p]] - t[ix[p - 1]] > 500.0 {
                start.push(p);
            }
        }
        let clusters = start.len();
        let stop = |g: usize| start.get(g + 1).copied().unwrap_or(ix.len());
        let mut centre = Vec::with_capacity(clusters);
        let mut epoch = Vec::with_capacity(clusters);
        for g in 0..clusters {
            let count = (stop(g) - start[g]) as f64;
            centre.push([0, 1, 2].map(|c| reduceat_segment(start[g], stop(g), &|p| place[ix[p]][c]) / count));
            epoch.push(reduceat_segment(start[g], stop(g), &|p| t[ix[p]]) / count);
        }
        if clusters > 1 {
            let omega2 = omega * omega;
            let limit = 0.2 * omega;
            for g in 0..clusters {
                let before = if g == 0 { f64::INFINITY } else { epoch[g] - epoch[g - 1] };
                let after = if g + 1 == clusters { f64::INFINITY } else { epoch[g + 1] - epoch[g] };
                let j = if before < after { g - 1 } else { g + 1 };
                let d = epoch[j] - epoch[g];
                let bend = centre[g].map(|v| -omega2 * v);
                let v = [0, 1, 2].map(|c| (centre[j][c] - centre[g][c]) / d - bend[c] * d * 0.5);
                for &i in &ix[start[g]..stop(g)] {
                    let fine = [0, 1, 2].map(|c| v[c] + bend[c] * (t[i] - epoch[g]));
                    let dv = [0, 1, 2].map(|c| fine[c] - vel[i][c]);
                    let norm = sum3(dv[0] * dv[0], dv[1] * dv[1], dv[2] * dv[2]).sqrt();
                    if d.abs() < 250000.0 && norm < limit {
                        vel[i] = fine;
                    }
                }
            }
        }
    }
    let along = |axis: usize| (0..n).map(|i| nan_to_num(dot(&vel[i], &frame[i][axis]))).collect::<Vec<f64>>();
    [along(1), along(2), along(0)]
}

fn transit_motion(r: &Rows) -> TransitMotion {
    let n = r.len();
    let [along, across, radial] = velocity(r);
    let degree = std::f64::consts::PI / 180.0;
    let mut m = TransitMotion {
        growth: Vec::with_capacity(n),
        across: Vec::with_capacity(n),
        tilt: Vec::with_capacity(n),
        drift: Vec::with_capacity(n),
        speed: Vec::with_capacity(n),
        curve: Vec::with_capacity(n),
    };
    let lens = 1.974e-8f64 as f32;
    for i in 0..n {
        let zeta = nan_to_num_f32(r.zeta[i]) as f64;
        let distance = r.correction[i] as f64 / AU_NS;
        let (fal, fac) = (r.factor_al[i] as f64, r.factor_ac[i] as f64);
        let rr = ((distance * distance + fal * fal) + fac * fac).sqrt();
        let near = (rr + distance) * (rr + distance);
        let deflection = ((lens * r.factor_al[i]) * r.factor_ac[i]) as f64 / maximum(0.02, rr * near);
        m.growth.push(1.0 + radial[i] * AU_S);
        m.across.push(across[i]);
        let turn = -(((zeta * degree) * along[i]) * AU_S);
        m.tilt.push((turn + deflection) - ((0.5 * along[i]) * across[i]) * (AU_S * AU_S));
        m.drift.push((nan_to_num_f32(r.rate[i]) as f64 * (0.1768 / 3600.0)) * degree);
        m.speed.push(along[i] * AU_S);
        m.curve.push(((0.5 * zeta) * degree) / MAS);
    }
    m
}

/// `motion.distance_scale`.
#[inline(always)]
fn distance_scale(r: &Rows, i: usize, parallax: f64) -> f64 {
    parallax * (r.correction[i] as f64 / (AU_NS * MAS))
}

/// `positions._refine`: the across-scan fits corrected for the motion terms.
fn refine(
    r: &Rows,
    ac: &[f64],
    al: &[f64],
    model: &[[f32; 3]],
    motion: &TransitMotion,
    starts: &[usize],
    star: &[usize],
) -> (Vec<[f32; 3]>, Vec<[i16; 3]>) {
    let n = r.len();
    let st = source_terms(r);
    let mut terms = st.ac;
    let mut y = vec![0.0f64; n];
    let wide = |m: &[f32; 3]| [m[0] as f64, m[1] as f64, m[2] as f64];
    for i in 0..n {
        let m = wide(&model[star[i]]);
        let d = al[i * 10 + 5] - dot(&st.al[i], &m);
        let dt = r.t[i * 10 + 5].wrapping_sub(r.t[i * 10 + 4]) as f64;
        let tilt = motion.tilt[i] - ((motion.drift[i] * dt) * 1e-9) * motion.speed[i];
        let bend = (tilt + motion.curve[i] * d) * d;
        let value = (ac[i * 10 + 5] - bend) * (1.0 - distance_scale(r, i, m[2]));
        if st.ok[i] && r.g_class[i] >= 2 && value.is_finite() {
            y[i] = value;
        } else {
            terms[i] = [0.0; 3];
        }
    }
    let rest: Vec<f64> = (0..n).map(|i| y[i] - dot(&terms[i], &wide(&model[star[i]]))).collect();
    let mut w: Vec<f64> = rest.iter().map(|v| 1.0 / maximum(1.0, v.abs() / 2.0e-5)).collect();
    let mut change = Vec::new();
    for _ in 0..3 {
        change = solve_runs(&terms, &rest, &w, starts, 1.0e-9);
        for i in 0..n {
            let left = rest[i] - dot(&terms[i], &change[star[i]]);
            w[i] = 1.0 / maximum(1.0, left.abs() / 1.2e-7);
        }
    }
    let mut coarse = Vec::with_capacity(model.len());
    let mut digits = Vec::with_capacity(model.len());
    for (m, ch) in model.iter().zip(&change) {
        let fine = [0, 1, 2].map(|c| m[c] as f64 + ch[c]);
        let narrow = fine.map(|v| v as f32);
        digits
            .push([0, 1, 2].map(|c| to_i16(clip(rint((fine[c] - narrow[c] as f64) * 67108864.0), -32768.0, 32767.0))));
        coarse.push(narrow);
    }
    (coarse, digits)
}

/// The source model in double precision from its stored parts.
fn full_model(coarse: &[[f32; 3]], digits: &[[i16; 3]]) -> Vec<[f64; 3]> {
    coarse.iter().zip(digits).map(|(c, d)| [0, 1, 2].map(|k| c[k] as f64 + d[k] as f64 * 2.0f64.powi(-26))).collect()
}

/// `motion.scaled_forecast`: across- and along-scan offsets of every CCD from the model.
fn scaled_forecast(r: &Rows, model: &[[f64; 3]], star: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let n = r.len();
    let st = source_terms(r);
    let mut ac = vec![0.0f64; n * 10];
    let mut al = vec![0.0f64; n * 10];
    for i in 0..n {
        let f = &model[star[i]];
        let a = dot_plain(&st.al[i], f);
        let b = dot_plain(&st.ac[i], f);
        let scale = 1.0 + nan_to_num(distance_scale(r, i, f[2]));
        for k in 0..10 {
            let turn = (r.angle[i * 10 + k] - r.angle[i * 10 + 5]) * DEG2RAD;
            let turn = if turn.is_finite() { turn } else { 0.0 };
            ac[i * 10 + k] = (b + turn * a) * scale;
            al[i * 10 + k] = a - turn * b;
        }
    }
    (ac, al)
}

/// ``x[:, 0] * f[:, 0] + x[:, 1] * f[:, 1] + x[:, 2] * f[:, 2]``, without the start at zero.
#[inline(always)]
fn dot_plain(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

// Lattice ------------------------------------------------------------------------

/// Everything the codec derives from the row group alone.
struct Frame<'a> {
    rows: &'a Rows<'a>,
    n: usize,
    v: Vec<bool>,
    c: Vec<f64>,
    s: Vec<f64>,
    use_y: Vec<bool>,
    /// Rows in time order of the sky mapper.
    order: Vec<usize>,
    starts: Vec<usize>,
    star: Vec<usize>,
    row: Vec<i64>,
    period: Vec<i64>,
    ungated: Vec<i64>,
    anchor: Vec<i64>,
}

impl<'a> Frame<'a> {
    fn new(r: &'a Rows<'a>) -> Self {
        let n = r.len();
        let v: Vec<bool> = r.angle.iter().map(|a| a.is_finite()).collect();
        let mut c = vec![0.0; n * 10];
        let mut s = vec![0.0; n * 10];
        for k in 0..n * 10 {
            (s[k], c[k]) = det_sincos_scalar(r.angle[k] / RAD2DEG);
        }
        let use_y = (0..n * 10).map(|k| c[k].abs() >= s[k].abs()).collect();
        let order = argsort_i64(&(0..n).map(|i| r.t[i * 10]).collect::<Vec<_>>());
        let (starts, star) = runs(r.source);
        // Single precision if every row has a field angle. This is part of the format.
        let narrow = (0..n).all(|i| v[i * 10..i * 10 + 10].iter().any(|&b| b));
        let step = 0.099f64 as f32;
        let mut row = Vec::with_capacity(n);
        let mut period = Vec::with_capacity(n);
        let mut ungated = vec![0i64; n * 10];
        for i in 0..n {
            let t = &r.t[i * 10..i * 10 + 10];
            let f = (t[1].wrapping_sub(t[0]) < 8000000000) as i64;
            let zeta =
                if narrow { (nan_to_num_f32(r.zeta[i]) / step) as f64 } else { nan_to_num(r.zeta[i] as f64) / 0.099 };
            row.push(8 * f + to_i64(rint((4.0 + (f as f64 - 0.5) * 1.23) - zeta)));
            period.push(t[0].div_euclid(2048000000000));
            for k in 0..10 {
                let delay = if k == 0 { 0 } else { GATE_DELAY[r.gates[i * 10 + k].clamp(0, 12) as usize] };
                ungated[i * 10 + k] = t[k].wrapping_sub(delay);
            }
        }
        let anchor = (0..n)
            .map(|i| {
                let vi = &v[i * 10..i * 10 + 10];
                // ``anchors(v)[0]``: AF5, else the first valid CCD of the field.
                if vi[5] {
                    5
                } else {
                    (1..10).find(|&k| vi[k]).unwrap_or(1) as i64
                }
            })
            .collect();
        Frame { rows: r, n, v, c, s, use_y, order, starts, star, row, period, ungated, anchor }
    }

    fn lattice<'b>(&'b self, pac: &'b [f64], qx: &'b [f64], qy: &'b [f64]) -> Lattice<'b> {
        Lattice { pac, c: &self.c, s: &self.s, use_y: &self.use_y, qx, qy, radal: MAS }
    }
}

/// `positions.to_plane`: tangent-plane coordinates in radians.
fn to_plane(al: f64, ac: f64, c: f64, s: f64) -> (f64, f64) {
    let (al, ac) = (al / MAS, ac / MAS);
    let h = 1.0 - 0.5 * (ac * ac + al * al);
    ((ac * c - al * s) * h, (al * c + ac * s) * h)
}

/// `positions._spacing_exponent` of many values.
fn spacing_exponent(x: &[f64]) -> Vec<i32> {
    let ulp: Vec<f64> = x.iter().map(|&v| maximum((v.next_up() - v).abs(), 2.0f64.powi(-80))).collect();
    let mut log = vec![0.0; ulp.len()];
    log2_into(&ulp, &mut log);
    log.iter().map(|&l| to_i32(rint(-l))).collect()
}

/// `positions.star_exponents`: lattice exponents of both axes per star.
fn star_exponents(r: &Rows) -> (Vec<i32>, Vec<i32>) {
    let n = r.len();
    let (mut across, mut sd, mut cd) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let (sdi, cdi) = det_sincos_scalar(r.dec[i] * DEG2RAD);
        let (s, c) = det_sincos_scalar(r.ra[i] * DEG2RAD);
        across.push(minimum((cdi * c).abs(), (cdi * s).abs()));
        sd.push(sdi);
        cd.push(cdi);
    }
    let kx = spacing_exponent(&across);
    let (ks, kc) = (spacing_exponent(&sd), spacing_exponent(&cd));
    let bound = |k: i32| k.max(54).clamp(54, 66);
    (kx.into_iter().map(bound).collect(), ks.iter().zip(&kc).map(|(&a, &b)| bound(a.max(b))).collect())
}

/// `positions._on_lattice`: the share of values within 0.02 of an integer.
fn on_lattice(x: impl Iterator<Item = f64>) -> f64 {
    let (mut hit, mut count) = (0usize, 0usize);
    for v in x {
        hit += ((v - rint(v)).abs() < 0.02) as usize;
        count += 1;
    }
    hit as f64 / count as f64
}

fn is_small(z: f64) -> bool {
    z.is_finite() && z.abs() < 5.0e-7
}

/// `positions.common_exponent`.
fn common_exponent(z: &[f64]) -> i32 {
    let small: Vec<f64> = z.iter().copied().filter(|&v| is_small(v)).collect();
    if small.is_empty() {
        return 60;
    }
    for k in 51..64 {
        let scale = 2.0f64.powi(k);
        if on_lattice(small.iter().map(|&v| v * scale)) > 0.993 {
            return k;
        }
    }
    63
}

/// `positions._choose_exponents`: the stored mode and the exponent of every row.
fn choose_exponents(z: &[f64], v: &[bool], per_star: &[i32]) -> (u8, Vec<i32>) {
    let n = per_star.len();
    let common = common_exponent(z);
    let everywhere = (common as u8, vec![common; n]);
    let use_: Vec<bool> = (0..n * 10).map(|k| v[k] && is_small(z[k])).collect();
    let (lo, hi) = (per_star.iter().min(), per_star.iter().max());
    if !use_.iter().any(|&b| b) || lo == hi {
        return everywhere;
    }
    for shift in 0..3 {
        let k: Vec<i32> = per_star.iter().map(|&p| (p + shift).clamp(51, 66)).collect();
        let picked = (0..n * 10).filter(|&j| use_[j]).map(|j| z[j] * 2.0f64.powi(k[j / 10]));
        if on_lattice(picked) > 0.993 {
            let mean = k.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
            let better = mean < common as f64 - 0.05 || *hi.unwrap() > 63;
            return if better { (128 + shift as u8, k) } else { everywhere };
        }
    }
    everywhere
}

/// Exponents of a stored mode.
fn exponents(mode: u8, per_star: &[i32], n: usize) -> Vec<f64> {
    let k: Vec<i32> = if mode >= 128 {
        per_star.iter().map(|&p| (p + (mode as i32 - 128)).clamp(51, 66)).collect()
    } else {
        vec![mode as i32; n]
    };
    k.into_iter().map(|e| 2.0f64.powi(e)).collect()
}

/// `positions.rotate` and `Rotation`: lattice points back to offsets.
fn turned_coordinates(x: i64, y: i64, use_y: bool, qx: f64, qy: f64) -> (f64, f64) {
    let a = (if use_y { x } else { y }) as f64 / qx;
    let b = (if use_y { y } else { x }) as f64 / qy;
    (a, b)
}

fn rotate(f: &Frame, x: &[i64], y: &[i64], qx: &[f64], qy: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut al = vec![0.0; f.n * 10];
    let mut ac = vec![0.0; f.n * 10];
    for k in 0..f.n * 10 {
        let (mut a, mut b) = turned_coordinates(x[k], y[k], f.use_y[k], qx[k / 10], qy[k / 10]);
        let h = 1.0 + 0.5 * (a * a + b * b);
        a *= h;
        b *= h;
        al[k] = (f.c[k] * b - f.s[k] * a) * MAS;
        ac[k] = (f.c[k] * a + f.s[k] * b) * MAS;
    }
    (al, ac)
}

/// The rotation with the rounding of the original program, for the cells with a scan angle.
struct Rotation {
    cells: Vec<usize>,
    radians: Vec<f64>,
    angle: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    divisor: Vec<f64>,
}

impl Rotation {
    fn new(f: &Frame, x: &[i64], y: &[i64], qx: &[f64], qy: &[f64]) -> Self {
        let cells: Vec<usize> = (0..f.n * 10).filter(|&k| f.v[k]).collect();
        let mut rot = Rotation {
            radians: cells.iter().map(|&k| f.rows.angle[k] / RAD2DEG).collect(),
            angle: cells.iter().map(|&k| f.rows.angle[k]).collect(),
            a: Vec::with_capacity(cells.len()),
            b: Vec::with_capacity(cells.len()),
            divisor: Vec::with_capacity(cells.len()),
            cells,
        };
        for &k in &rot.cells {
            let (a, b) = turned_coordinates(x[k], y[k], f.use_y[k], qx[k / 10], qy[k / 10]);
            rot.a.push(a);
            rot.b.push(b);
            rot.divisor.push(1.0 - 0.5 * (a * a + b * b));
        }
        rot
    }

    /// Both offsets, NaN where there is no scan angle.
    fn apply(&self, tag: &[u8], n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut al = vec![f64::NAN; n * 10];
        let mut ac = vec![f64::NAN; n * 10];
        for (p, &k) in self.cells.iter().enumerate() {
            let r = self.radians[p];
            let turned = if tag[p] >= 64 {
                r.next_down()
            } else if tag[p] >= 32 {
                r.next_up()
            } else {
                r
            };
            let (s, c) = det_sincos_scalar(turned);
            let d = self.divisor[p] + ((tag[p] & 31) as i32 - 12) as f64 * 2.0f64.powi(-53);
            let (a, b) = (self.a[p] / d, self.b[p] / d);
            al[k] = (c * b - s * a) * MAS;
            ac[k] = (c * a + s * b) * MAS;
        }
        (al, ac)
    }
}

// Tags of the rotation --------------------------------------------------------------

/// `standard.positions._smooth`: differences to the mean of the previous six values, in blocks of 64.
fn smooth(j: &[i16]) -> Vec<i16> {
    let n = j.len();
    let blocks = n.div_ceil(64);
    let mut x = vec![0i16; blocks * 64];
    x[..n].copy_from_slice(j);
    let mut out = x.clone();
    for b in 0..blocks {
        let row = &x[b * 64..b * 64 + 64];
        let mut p = [0i16; 64];
        let mut total = 0i16;
        for h in 0..64 {
            total = total.wrapping_add(row[h]);
            p[h] = total;
        }
        let cumulative = p;
        for h in 6..64 {
            p[h] = cumulative[h].wrapping_sub(cumulative[h - 6]);
        }
        for h in 1..64 {
            let mean = p[h - 1] as f64 / (h.min(6) as f64);
            out[b * 64 + h] = row[h].wrapping_sub(to_i16(rint(mean)));
        }
    }
    for b in (1..blocks).rev() {
        out[b * 64] = x[b * 64].wrapping_sub(x[(b - 1) * 64]);
    }
    out.truncate(n);
    out
}

fn unsmooth(j: &[i16]) -> Vec<i16> {
    let n = j.len();
    let blocks = n.div_ceil(64);
    let mut x = vec![0i16; blocks * 64];
    x[..n].copy_from_slice(j);
    let mut first = 0i32;
    for b in 0..blocks {
        first = first.wrapping_add(x[b * 64] as i32);
        x[b * 64] = first as i16;
    }
    for h in 1..64.min(n) {
        let lo = h.saturating_sub(6);
        for b in 0..blocks {
            let sum = (lo..h).fold(0.0f64, |a, k| a + x[b * 64 + k] as f64);
            let mean = (0.0 + sum) / (h - lo) as f64;
            x[b * 64 + h] = x[b * 64 + h].wrapping_add(to_i16(rint(mean)));
        }
    }
    x.truncate(n);
    x
}

/// `standard.positions._possible_step`.
fn possible_step(angle: f64) -> u8 {
    let radians = angle / RAD2DEG;
    if radians.next_up() * RAD2DEG == angle {
        1
    } else if radians.next_down() * RAD2DEG == angle {
        2
    } else {
        0
    }
}

// Primary coordinate ------------------------------------------------------------------

/// What displaces the images of one CCD against the CCD before it (`_Distortion`).
struct Distortion {
    n: usize,
    groups: [(Vec<i64>, usize); 3],
    terms: Vec<f64>,
}

const DISTORTION_RIDGE: [&[f64]; 3] = [&[0.0001, 0.005, 0.1, 0.1, 0.1], &[0.1], &[0.1]];

fn dense_rank(key: &[i64]) -> (Vec<i64>, usize) {
    let (ranks, count) = rank_keys(key);
    (ranks.into_iter().map(i64::from).collect(), count)
}

/// `np.unique(key, return_inverse=True)[1]` of floats, NaN in one group at the end.
fn float_rank(key: &[f64]) -> (Vec<i64>, usize) {
    let keys: Vec<u64> = key.iter().map(|&v| float_key(v)).collect();
    let order = radix_order(&keys);
    let mut out = vec![0i64; key.len()];
    let mut rank = -1i64;
    for (w, &i) in order.iter().enumerate() {
        if w == 0 || keys[order[w - 1] as usize] != keys[i as usize] {
            rank += 1;
        }
        out[i as usize] = rank;
    }
    (out, (rank + 1) as usize)
}

impl Distortion {
    fn new(t5: &[i64], window: &[f64], group: &[i64], colour: &[f64], g_mag: &[f64]) -> Self {
        let n = t5.len();
        let mut terms = Vec::with_capacity(n * 5);
        for i in 0..n {
            let x = window[i] * 0.001 - 1.0;
            terms.extend_from_slice(&[1.0, x, x * x, (colour[i] - 1.45) * 4.0, (g_mag[i] - 18.0) * 0.2]);
        }
        let scan: Vec<i64> = (0..n).map(|i| (t5[i] >> 41).wrapping_mul(16).wrapping_add(group[i])).collect();
        let cell: Vec<f64> = (0..n).map(|i| ((group[i] & 7) * 4096) as f64 + floor_divide(window[i], 12.0)).collect();
        let cells = if cell.iter().all(|v| v.is_finite() && v.abs() < 2.0f64.powi(62)) {
            dense_rank(&cell.iter().map(|&v| v as i64).collect::<Vec<_>>())
        } else {
            float_rank(&cell)
        };
        let time: Vec<i64> = t5.iter().map(|&t| t.div_euclid(1800000000)).collect();
        Distortion { n, groups: [dense_rank(&scan), cells, dense_rank(&time)], terms }
    }

    fn blocks(&self) -> Vec<Block<'_>> {
        (0..3)
            .map(|b| Block {
                group: &self.groups[b].0,
                n_groups: self.groups[b].1,
                design: if b == 0 { Design::Rows(5, &self.terms) } else { Design::Constant },
                ridge: DISTORTION_RIDGE[b],
            })
            .collect()
    }

    fn predict(&self, coefs: &[Vec<f64>], centre: i64) -> Vec<f64> {
        let mut pred = vec![centre as f64 / 64.0; self.n];
        let pars: Vec<&[f64]> = coefs.iter().map(|c| c.as_slice()).collect();
        add_blocks(&self.blocks(), &pars, &mut pred);
        pred
    }

    /// The stream of the coefficients and the predicted displacements.
    fn fit(&self, target: &[f64], damping: &[f64], out: &mut Vec<u8>) -> Result<Vec<f64>, String> {
        let centre = if self.n > 0 { to_i64(rint(median(target) * 64.0)) } else { 0 };
        let y: Vec<f64> = target.iter().map(|&v| clip(v - centre as f64 / 64.0, -400.0, 400.0)).collect();
        pack_array(out, &[zigzag64(centre)], NUMBERS_TIGHT, None)?;
        let blocks = self.blocks();
        let mut coefs = Vec::with_capacity(3);
        for (a, block) in dispatch_robust_fit(&blocks, &y, damping, &[50.0, 0.32, 0.13, 0.08]).into_iter().zip(&blocks)
        {
            let width = block.ridge.len();
            let q: Vec<i32> = a.iter().map(|&v| to_i32(clip(rint(v * 64.0), -2147483647.0, 2147483647.0))).collect();
            let transposed: Vec<i32> = (0..width)
                .flat_map(|w| (0..block.n_groups).map(move |g| (g, w)))
                .map(|(g, w)| q[g * width + w])
                .collect();
            pack_array(out, &transposed, NUMBERS_TIGHT, None)?;
            coefs.push(q.iter().map(|&v| v as f64 / 64.0).collect());
        }
        Ok(self.predict(&coefs, centre))
    }

    fn read(&self, r: &mut Reader) -> Result<Vec<f64>, String> {
        let centre = unzigzag64(r.array::<u64>(1)?[0]);
        let mut coefs = Vec::with_capacity(3);
        for b in 0..3 {
            let (width, groups) = (DISTORTION_RIDGE[b].len(), self.groups[b].1);
            let q = r.array::<i32>(width * groups)?;
            coefs.push((0..groups * width).map(|k| q[(k % width) * groups + k / width] as f64 / 64.0).collect());
        }
        Ok(self.predict(&coefs, centre))
    }
}

/// Codes the coefficients and residuals of the primary coordinate in one direction.
trait Part {
    fn displacement(
        &mut self,
        model: &Distortion,
        target: &dyn Fn() -> Vec<f64>,
        damping: &[f64],
    ) -> Result<Vec<f64>, String>;
    fn residuals(
        &mut self,
        y: &mut [i64],
        i: &[usize],
        c: usize,
        expected: &[i64],
        order: &[usize],
    ) -> Result<(), String>;
}

struct Writer {
    out: Vec<u8>,
}

impl Part for Writer {
    fn displacement(
        &mut self,
        model: &Distortion,
        target: &dyn Fn() -> Vec<f64>,
        damping: &[f64],
    ) -> Result<Vec<f64>, String> {
        model.fit(&target(), damping, &mut self.out)
    }

    fn residuals(
        &mut self,
        y: &mut [i64],
        i: &[usize],
        c: usize,
        expected: &[i64],
        order: &[usize],
    ) -> Result<(), String> {
        let d: Vec<u64> = order.iter().map(|&o| zigzag64(y[i[o] * 10 + c].wrapping_sub(expected[o]))).collect();
        pack_array(&mut self.out, &d, NUMBERS_TIGHT, None)
    }
}

struct ReaderPart<'a, 'b> {
    r: &'b mut Reader<'a>,
}

impl Part for ReaderPart<'_, '_> {
    fn displacement(
        &mut self,
        model: &Distortion,
        _target: &dyn Fn() -> Vec<f64>,
        _damping: &[f64],
    ) -> Result<Vec<f64>, String> {
        model.read(self.r)
    }

    fn residuals(
        &mut self,
        y: &mut [i64],
        i: &[usize],
        c: usize,
        expected: &[i64],
        order: &[usize],
    ) -> Result<(), String> {
        let d = self.r.array::<u64>(i.len())?;
        let mut value = expected.to_vec();
        for (&o, &u) in order.iter().zip(&d) {
            value[o] = value[o].wrapping_add(unzigzag64(u));
        }
        for (&row, &v) in i.iter().zip(&value) {
            y[row * 10 + c] = v;
        }
        Ok(())
    }
}

/// `StandardPositions._primary`: predict the CCDs one by one from the offsets of the CCD before.
fn primary(f: &Frame, g: &Lattice, forecast_al: &[f64], y: &mut [i64], part: &mut dyn Part) -> Result<(), String> {
    let (r, n) = (f.rows, f.n);
    let group: Vec<i64> = r.transit_id.iter().map(|&t| (t >> 12) & 15).collect();
    let colour: Vec<f64> = r.colour.iter().map(|&v| if v.is_nan() { 1.45 } else { nan_to_num(v as f64) }).collect();
    let g_mag: Vec<f64> = r.g_mag.iter().map(|&v| if v.is_nan() { 18.0 } else { nan_to_num(v as f64) }).collect();
    let mut previous = vec![-1i32; n];
    let mut known = vec![0.0f64; n];
    let mut at_af5 = known.clone();
    for c in CCDS {
        if c == 6 {
            previous = (0..n).map(|i| if f.v[i * 10 + 5] { 5 } else { -1 }).collect();
            known = at_af5.clone();
        }
        let i: Vec<usize> = (0..n).filter(|&k| f.v[k * 10 + c]).collect();
        let reference = if c < 5 { c + 1 } else { c - 1 };
        let chained: Vec<bool> = i.iter().map(|&k| previous[k] == reference as i32 && c != 5).collect();
        let j: Vec<usize> = i.iter().zip(&chained).filter(|(_, &ch)| ch).map(|(&k, _)| k).collect();
        let mut al: Vec<f64> = i.iter().map(|&k| forecast_al[k * 10 + c]).collect();
        if !j.is_empty() {
            let moved: Vec<f64> = j
                .iter()
                .map(|&k| SCAN_RATE * f.ungated[k * 10 + c].wrapping_sub(f.ungated[k * 10 + reference]) as f64)
                .collect();
            let window: Vec<f64> = j.iter().map(|&k| r.window[k * 10 + c] as f64).collect();
            let pick = |x: &[f64]| j.iter().map(|&k| x[k]).collect::<Vec<f64>>();
            let t5: Vec<i64> = j.iter().map(|&k| r.t[k * 10 + 5]).collect();
            let gj: Vec<i64> = j.iter().map(|&k| group[k]).collect();
            let model = Distortion::new(&t5, &window, &gj, &pick(&colour), &pick(&g_mag));
            let rows: Vec<i64> = j.iter().map(|&k| k as i64).collect();
            let now: &[i64] = y;
            let target = || {
                let mut at = vec![0.0; rows.len()];
                lattice_to_al(g, now, &rows, c, &mut at);
                (0..rows.len()).map(|p| (at[p] - known[j[p]]) - moved[p]).collect::<Vec<f64>>()
            };
            let damping: Vec<f64> = j.iter().map(|&k| if r.g_class[k] < 2 { 0.02 } else { 1.0 }).collect();
            let shift = part.displacement(&model, &target, &damping)?;
            let mut p = 0;
            for (slot, &ch) in al.iter_mut().zip(&chained) {
                if ch {
                    *slot = (known[j[p]] + moved[p]) + shift[p];
                    p += 1;
                }
            }
        }
        let rows: Vec<i64> = i.iter().map(|&k| k as i64).collect();
        let mut expected = vec![0i64; i.len()];
        al_to_lattice(g, &al, &rows, c, &mut expected);
        let scale: Vec<f64> = i.iter().map(|&k| if f.use_y[k * 10 + c] { g.qy[k] } else { g.qx[k] }).collect();
        let mut log = vec![0.0; scale.len()];
        log2_into(&scale, &mut log);
        let key: Vec<f64> = (0..i.len())
            .map(|p| {
                let k = i[p];
                ((log[p] * 8.0 + (!chained[p] as i64 * 128) as f64) + ((r.g_class[k] < 2) as i64 * 64) as f64)
                    + minimum(7.0, (g_mag[k] - 16.0).abs())
            })
            .collect();
        let order = argsort_f64(&key);
        part.residuals(y, &i, c, &expected, &order)?;
        let mut now = vec![0.0; i.len()];
        lattice_to_al(g, y, &rows, c, &mut now);
        for (p, &k) in i.iter().enumerate() {
            known[k] = now[p];
            previous[k] = c as i32;
        }
        if c == 5 {
            at_af5 = known.clone();
        }
    }
    Ok(())
}

// Secondary coordinate ------------------------------------------------------------------

/// `StandardPositions.predict_secondary`: a running ridge line over the decoded CCDs.
fn secondary(
    f: &Frame,
    g: &Lattice,
    forecast_al: &[f64],
    model: &[[f64; 3]],
    motion: &TransitMotion,
    y: &[i64],
    raw: &[i64],
    undo: bool,
) -> Vec<i64> {
    let star: Vec<f64> = f.star.iter().flat_map(|&s| model[s]).collect();
    let centre = Center {
        t: f.rows.t,
        valid: &f.v,
        lattice: Lattice { pac: g.pac, c: g.c, s: g.s, use_y: g.use_y, qx: g.qx, qy: g.qy, radal: g.radal },
        pal: forecast_al,
        y,
        raw,
        motion: Motion {
            anchor: &f.anchor,
            star: &star,
            growth: &motion.growth,
            v_al: &motion.across,
            tilt: &motion.tilt,
            drift: &motion.drift,
            v_scan: &motion.speed,
            curve: &motion.curve,
        },
        year: YEAR_S,
    };
    let mut out = vec![0i64; f.n * 10];
    center_rows(&centre, false, undo, &mut out);
    out
}

/// `StandardPositions.secondary_streams`: six masks over the cells.
fn secondary_streams(f: &Frame) -> Vec<Vec<usize>> {
    let mut out = Vec::with_capacity(6);
    for part in 0..3 {
        let cells: Vec<usize> = (0..f.n * 10)
            .filter(|&k| {
                let (i, c) = (k / 10, k % 10);
                let bright = f.rows.g_class[i] < 2;
                let anchor = c as i64 == f.anchor[i];
                c != 0 && f.v[k] && [bright, !bright && anchor, !bright && !anchor][part]
            })
            .collect();
        for use_y in [true, false] {
            out.push(cells.iter().copied().filter(|&k| f.use_y[k] == use_y).collect());
        }
    }
    out
}

fn sky_mapper_streams(f: &Frame) -> [Vec<usize>; 2] {
    [true, false].map(|use_y| (0..f.n).filter(|&i| f.v[i * 10] && f.use_y[i * 10] == use_y).collect())
}

struct SkyMapperInputs {
    v: Vec<u8>,
    use_y: Vec<u8>,
    anchor: Vec<i64>,
    al: Vec<f64>,
    ac: Vec<f64>,
}

fn sky_mapper_inputs(f: &Frame, x: &[i64], y: &[i64], qx: &[f64], qy: &[f64]) -> SkyMapperInputs {
    let (al, ac) = rotate(f, x, y, qx, qy);
    SkyMapperInputs {
        v: f.v.iter().map(|&b| b as u8).collect(),
        use_y: f.use_y.iter().map(|&b| b as u8).collect(),
        anchor: f.anchor.clone(),
        al,
        ac,
    }
}

// Codec --------------------------------------------------------------------------------

/// The NaN words of absent cells that are not the usual one.
fn pack_odd_nans(out: &mut Vec<u8>, a: &[f64], v: &[bool]) -> Result<(), String> {
    let nan = f64::NAN.to_bits();
    let at: Vec<u32> = (0..a.len()).filter(|&k| !v[k] && a[k].to_bits() != nan).map(|k| k as u32).collect();
    if at.is_empty() {
        out.extend_from_slice(&0u32.to_le_bytes());
        return Ok(());
    }
    out.extend_from_slice(&(at.len() as u32).to_le_bytes());
    pack_array(out, &at, NUMBERS_TIGHT, None)?;
    let words: Vec<u64> = at.iter().map(|&k| a[k as usize].to_bits()).collect();
    pack_array(out, &words, NUMBERS_TIGHT, None)
}

fn unpack_odd_nans(r: &mut Reader, a: &mut [f64]) -> Result<(), String> {
    let count = r.u32()? as usize;
    if count == 0 {
        return Ok(());
    }
    let at = r.array::<u32>(count)?;
    let words = r.array::<u64>(count)?;
    for (&k, &w) in at.iter().zip(&words) {
        *a.get_mut(k as usize).ok_or("Odd NaN outside the row group")? = f64::from_bits(w);
    }
    Ok(())
}

/// ``StandardPositions(rows).pack(al, ac)``.
pub fn encode(r: &Rows, al: &[f64], ac: &[f64], threads: usize) -> Result<Vec<u8>, String> {
    r.check()?;
    let n = r.len();
    if al.len() != n * 10 || ac.len() != n * 10 {
        return Err("standard positions: ten offsets per transit".into());
    }
    let f = Frame::new(r);
    // Source model.
    let first = fit_sources(r, ac, &f.starts, &f.star);
    let motion = transit_motion(r);
    let (coarse, digits) = refine(r, ac, al, &first, &motion, &f.starts, &f.star);
    let mut model_stream = Vec::new();
    let columns = |c: usize| coarse.iter().map(move |m| m[c]);
    pack_array(&mut model_stream, &(0..3).flat_map(columns).collect::<Vec<f32>>(), NUMBERS_TIGHT, None)?;
    let zig: Vec<u16> = (0..3).flat_map(|c| digits.iter().map(move |d| zigzag16(d[c]))).collect();
    pack_array(&mut model_stream, &zig, NUMBERS_TIGHT, None)?;
    let model = full_model(&coarse, &digits);
    let (forecast_ac, forecast_al) = scaled_forecast(r, &model, &f.star);

    // Lattice.
    let mut px = vec![0.0; n * 10];
    let mut py = vec![0.0; n * 10];
    for k in 0..n * 10 {
        (px[k], py[k]) = to_plane(al[k], ac[k], f.c[k], f.s[k]);
    }
    let (star_x, star_y) = star_exponents(r);
    let (mode_x, kx) = choose_exponents(&px, &f.v, &star_x);
    let (mode_y, ky) = choose_exponents(&py, &f.v, &star_y);
    let qx: Vec<f64> = kx.iter().map(|&k| 2.0f64.powi(k)).collect();
    let qy: Vec<f64> = ky.iter().map(|&k| 2.0f64.powi(k)).collect();
    let mut x = vec![0i64; n * 10];
    let mut y = vec![0i64; n * 10];
    for k in 0..n * 10 {
        let lattice = |p: f64, q: f64| {
            let v = rint(p * q);
            if v.is_finite() {
                to_i64(v)
            } else {
                0
            }
        };
        let (lx, ly) = (lattice(px[k], qx[k / 10]), lattice(py[k], qy[k / 10]));
        (y[k], x[k]) = if f.use_y[k] { (ly, lx) } else { (lx, ly) };
    }
    drop((px, py));

    // Rotation and its tags.
    let rotation = Rotation::new(&f, &x, &y, &qx, &qy);
    let pick = |a: &[f64]| rotation.cells.iter().map(|&k| a[k]).collect::<Vec<f64>>();
    let tag = unrotate_search(
        &rotation.radians,
        &rotation.angle,
        &rotation.a,
        &rotation.b,
        &rotation.divisor,
        &pick(al),
        &pick(ac),
        threads,
    );
    let (al2, ac2) = rotation.apply(&tag, n);
    let mut rest = Vec::new();
    for (a, b) in [(al, &al2), (ac, &ac2)] {
        let d: Vec<u64> = rotation
            .cells
            .iter()
            .map(|&k| zigzag64((a[k].to_bits() as i64).wrapping_sub(b[k].to_bits() as i64)))
            .collect();
        pack_array(&mut rest, &d, NUMBERS_TIGHT, None)?;
    }
    let mut tag_of = vec![0u8; n * 10];
    for (p, &k) in rotation.cells.iter().enumerate() {
        tag_of[k] = tag[p];
    }
    drop((rotation, al2, ac2));
    let timed: Vec<usize> =
        f.order.iter().flat_map(|&i| (0..10).map(move |c| i * 10 + c)).filter(|&k| f.v[k]).collect();
    let divisor: Vec<i16> = timed.iter().map(|&k| ((tag_of[k] & 31) as i32 - 12) as i8 as i16).collect();
    let step: Vec<u16> = timed.iter().map(|&k| (tag_of[k] >> 5) as u16).collect();
    let possible: Vec<u8> = timed.iter().map(|&k| possible_step(r.angle[k])).collect();
    let mut tags = Vec::new();
    pack_array(&mut tags, &smooth(&divisor).into_iter().map(zigzag16).collect::<Vec<u16>>(), NUMBERS_TIGHT, None)?;
    if step.iter().zip(&possible).all(|(&s, &p)| s == 0 || s == p as u16) {
        tags.push(1);
        let free: Vec<u16> =
            step.iter().zip(&possible).filter(|(_, &p)| p != 0).map(|(&s, _)| (s != 0) as u16).collect();
        pack_array(&mut tags, &free, NUMBERS_TIGHT, None)?;
    } else {
        tags.push(0);
        pack_array(&mut tags, &step, NUMBERS_TIGHT, None)?;
    }

    let per_star = mode_x >= 128 || mode_y >= 128;
    let mut out = vec![ALWAYS | if per_star { PER_STAR } else { 0 }, mode_x, mode_y];
    out.extend_from_slice(&model_stream);
    out.extend_from_slice(&tags);
    let g = f.lattice(&forecast_ac, &qx, &qy);
    let mut writer = Writer { out: Vec::new() };
    primary(&f, &g, &forecast_al, &mut y, &mut writer)?;
    out.extend_from_slice(&writer.out);
    let residual = secondary(&f, &g, &forecast_al, &model, &motion, &y, &x, false);
    for cells in secondary_streams(&f) {
        let d: Vec<u64> = cells.iter().map(|&k| zigzag64(residual[k])).collect();
        pack_array(&mut out, &d, NUMBERS_TIGHT, None)?;
    }
    drop(residual);
    let sm = sky_mapper_inputs(&f, &x, &y, &qx, &qy);
    let (yd0, ct0) = encode_sky_mapper_positions(
        &y,
        &x,
        &sm.v,
        &f.c,
        &f.s,
        &sm.use_y,
        &qx,
        &qy,
        &forecast_ac,
        &forecast_al,
        &sm.anchor,
        &sm.al,
        &sm.ac,
        &f.row,
        &f.period,
        &f.ungated,
        r.window,
        threads,
    );
    for part in [&yd0, &ct0] {
        for rows in sky_mapper_streams(&f) {
            let d: Vec<u64> = rows.iter().map(|&i| zigzag64(part[i])).collect();
            pack_array(&mut out, &d, NUMBERS_TIGHT, None)?;
        }
    }
    out.extend_from_slice(&rest);
    pack_odd_nans(&mut out, al, &f.v)?;
    pack_odd_nans(&mut out, ac, &f.v)?;
    Ok(out)
}

/// ``StandardPositions(rows).unpack(data)``: the along- and across-scan offsets.
pub fn decode(r: &Rows, data: &[u8], threads: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    r.check()?;
    let n = r.len();
    let f = Frame::new(r);
    let mut rd = Reader::new(data);
    let head = rd.take(3)?;
    let (flags, mode_x, mode_y) = (head[0], head[1], head[2]);
    if flags & !PER_STAR != ALWAYS {
        return Err("Unsupported position stream".into());
    }
    let (star_x, star_y) = star_exponents(r);
    let qx = exponents(mode_x, &star_x, n);
    let qy = exponents(mode_y, &star_y, n);

    // Source model.
    let sources = f.starts.len();
    let coarse_flat = rd.array::<f32>(3 * sources)?;
    let digits_flat = rd.array::<u16>(3 * sources)?;
    let coarse: Vec<[f32; 3]> = (0..sources).map(|s| [0, 1, 2].map(|c| coarse_flat[c * sources + s])).collect();
    let digits: Vec<[i16; 3]> =
        (0..sources).map(|s| [0, 1, 2].map(|c| unzigzag16(digits_flat[c * sources + s]))).collect();
    let model = full_model(&coarse, &digits);
    let (forecast_ac, forecast_al) = scaled_forecast(r, &model, &f.star);

    // Tags.
    let timed: Vec<usize> =
        f.order.iter().flat_map(|&i| (0..10).map(move |c| i * 10 + c)).filter(|&k| f.v[k]).collect();
    let smoothed = rd.array::<u16>(timed.len())?;
    let divisor = unsmooth(&smoothed.iter().map(|&u| unzigzag16(u) as i8 as i16).collect::<Vec<i16>>());
    let plain = rd.take(1)?[0] == 0;
    let possible: Vec<u8> = timed.iter().map(|&k| possible_step(r.angle[k])).collect();
    let step: Vec<u8> = if plain {
        rd.array::<u16>(timed.len())?.into_iter().map(|s| s as u8).collect()
    } else {
        let free = rd.array::<u16>(possible.iter().filter(|&&p| p != 0).count())?;
        let mut it = free.into_iter();
        possible.iter().map(|&p| if p != 0 { p.wrapping_mul(it.next().unwrap_or(0) as u8) } else { p }).collect()
    };
    let mut tag_of = vec![0u8; n * 10];
    for (p, &k) in timed.iter().enumerate() {
        tag_of[k] = (step[p] << 5) | ((divisor[p] as i8 as i32 + 12) as u8);
    }

    let motion = transit_motion(r);
    let g = f.lattice(&forecast_ac, &qx, &qy);
    let mut y = vec![0i64; n * 10];
    primary(&f, &g, &forecast_al, &mut y, &mut ReaderPart { r: &mut rd })?;
    let mut residual = vec![0i64; n * 10];
    for cells in secondary_streams(&f) {
        for (&k, u) in cells.iter().zip(rd.array::<u64>(cells.len())?) {
            residual[k] = unzigzag64(u);
        }
    }
    let mut x = secondary(&f, &g, &forecast_al, &model, &motion, &y, &residual, true);
    drop(residual);
    let mut first = [vec![0i64; n], vec![0i64; n]];
    for part in first.iter_mut() {
        for rows in sky_mapper_streams(&f) {
            for (&i, u) in rows.iter().zip(rd.array::<u64>(rows.len())?) {
                part[i] = unzigzag64(u);
            }
        }
    }
    let sm = sky_mapper_inputs(&f, &x, &y, &qx, &qy);
    let (y0, x0) = decode_sky_mapper_positions(
        &first[0],
        &first[1],
        &sm.v,
        &f.c,
        &f.s,
        &sm.use_y,
        &qx,
        &qy,
        &forecast_ac,
        &forecast_al,
        &sm.anchor,
        &sm.al,
        &sm.ac,
        &f.row,
        &f.period,
        &f.ungated,
        r.window,
        threads,
    );
    for i in 0..n {
        y[i * 10] = y0[i];
        x[i * 10] = x0[i];
    }
    let rotation = Rotation::new(&f, &x, &y, &qx, &qy);
    let tags: Vec<u8> = rotation.cells.iter().map(|&k| tag_of[k]).collect();
    let (mut al, mut ac) = rotation.apply(&tags, n);
    for a in [&mut al, &mut ac] {
        for (&k, u) in rotation.cells.iter().zip(rd.array::<u64>(rotation.cells.len())?) {
            a[k] = f64::from_bits((a[k].to_bits() as i64).wrapping_add(unzigzag64(u)) as u64);
        }
    }
    unpack_odd_nans(&mut rd, &mut al)?;
    unpack_odd_nans(&mut rd, &mut ac)?;
    rd.finished()?;
    Ok((al, ac))
}

// Python ----------------------------------------------------------------------------------

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// The columns of `positions.Rows`, in the order of `standard.positions.native_rows`.
type PyRows<'py> = (PySky<'py>, PyDetector<'py>);

type PySky<'py> = (
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray1<'py, f32>,
);

type PyDetector<'py> = (
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray2<'py, i32>,
    PyReadonlyArray2<'py, f32>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray1<'py, i32>,
    PyReadonlyArray1<'py, f32>,
);

fn view<'a>(p: &'a PyRows<'_>) -> PyResult<Rows<'a>> {
    Ok(Rows {
        angle: p.0 .0.as_slice()?,
        t: p.0 .1.as_slice()?,
        source: p.0 .2.as_slice()?,
        ra: p.0 .3.as_slice()?,
        dec: p.0 .4.as_slice()?,
        factor_al: p.0 .5.as_slice()?,
        factor_ac: p.0 .6.as_slice()?,
        correction: p.0 .7.as_slice()?,
        zeta: p.1 .0.as_slice()?,
        rate: p.1 .1.as_slice()?,
        gates: p.1 .2.as_slice()?,
        window: p.1 .3.as_slice()?,
        transit_id: p.1 .4.as_slice()?,
        g_mag: p.1 .5.as_slice()?,
        g_class: p.1 .6.as_slice()?,
        colour: p.1 .7.as_slice()?,
    })
}

#[pyfunction]
#[pyo3(signature = (rows, al, ac, threads = 0))]
fn encode_standard_positions<'py>(
    py: Python<'py>,
    rows: PyRows<'py>,
    al: PyReadonlyArray2<'py, f64>,
    ac: PyReadonlyArray2<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let r = view(&rows)?;
    let (al, ac) = (al.as_slice()?, ac.as_slice()?);
    let out = py.allow_threads(|| encode(&r, al, ac, threads)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (rows, data, threads = 0))]
#[allow(clippy::type_complexity)]
fn decode_standard_positions<'py>(
    py: Python<'py>,
    rows: PyRows<'py>,
    data: &[u8],
    threads: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let r = view(&rows)?;
    let n = r.len();
    let (al, ac) = py.allow_threads(|| decode(&r, data, threads)).map_err(PyValueError::new_err)?;
    let wide = |v: Vec<f64>| {
        numpy::ndarray::Array2::from_shape_vec((n, 10), v).map_err(|e| PyValueError::new_err(e.to_string()))
    };
    Ok((wide(al)?.into_pyarray(py), wide(ac)?.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_standard_positions, m)?)?;
    m.add_function(wrap_pyfunction!(decode_standard_positions, m)?)?;
    Ok(())
}
