//! Coder for the double-precision direction vector behind a pair of positions.
//!
//! `centroid_pos_al` and `calculated_pos_ac` were computed from a direction
//! `u` with three float64 components: gnomonic coordinates about the reference
//! direction, then a rotation by the scan angle. Repeating that calculation
//! gives both columns bit for bit, so only `u` is stored, as integer steps of
//! its components from the reference direction.
//!
//! The first component coded carries the along-scan measurement and is coded
//! by the network. The other two follow from it up to the rounding noise of
//! the original calculation and are coded here with real-valued centres.
//!
//! Only `+ - * /` and `sqrt` in f64, and the `libm` crate for tables, are used.

use crate::adaptive_coder::{Coder, Dec, Enc};
use crate::support::run_with_threads;
use rayon::prelude::*;

const RAD: f64 = 206264806.2470964;
const DEG: f64 = 57.29577951308232;
const U: f64 = 1.1102230246251565e-16;

// --- Sine and cosine of the original software ---------------------------------
// Java 8 on x86-64: x87 `fsin` up to pi/4, which rounds correctly in practice,
// and fdlibm 5.3 above.

#[derive(Clone, Copy)]
struct Dd(f64, f64);

#[inline]
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let t = s - a;
    Dd(s, (a - (s - t)) + (b - t))
}
#[inline]
fn quick(a: f64, b: f64) -> Dd {
    let s = a + b;
    Dd(s, b - (s - a))
}
#[inline]
fn split(a: f64) -> (f64, f64) {
    let t = 134217729.0 * a;
    let h = t - (t - a);
    (h, a - h)
}
#[inline]
fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    let ((x, y), (u, v)) = (split(a), split(b));
    Dd(p, ((x * u - p) + x * v + y * u) + y * v)
}
#[inline]
fn add(a: Dd, b: Dd) -> Dd {
    let (s, t) = (two_sum(a.0, b.0), two_sum(a.1, b.1));
    let r = quick(s.0, s.1 + t.0);
    quick(r.0, r.1 + t.1)
}
#[inline]
fn mul(a: Dd, b: Dd) -> Dd {
    let p = two_prod(a.0, b.0);
    quick(p.0, p.1 + (a.0 * b.1 + a.1 * b.0))
}
#[inline]
fn div(a: Dd, b: f64) -> Dd {
    let q = a.0 / b;
    let p = two_prod(q, b);
    quick(q, ((a.0 - p.0) - p.1 + a.1) / b)
}

/// Correctly rounded for |x| <= pi/4 (Taylor series in double-double).
fn rounded(x: f64) -> (f64, f64) {
    let x2 = two_prod(x, x);
    let (mut s, mut t) = (Dd(x, 0.0), Dd(x, 0.0));
    let (mut c, mut u) = (Dd(1.0, 0.0), Dd(1.0, 0.0));
    for i in 1..14 {
        let n = (2 * i) as f64;
        u = div(mul(u, x2), (n - 1.0) * n);
        u = Dd(-u.0, -u.1);
        c = add(c, u);
        t = div(mul(t, x2), n * (n + 1.0));
        t = Dd(-t.0, -t.1);
        s = add(s, t);
        if u.0.abs() < 1e-36 {
            break;
        }
    }
    (s.0 + s.1, c.0 + c.1)
}

fn k_sin(x: f64, y: f64) -> f64 {
    const S: [f64; 6] = [
        -1.66666666666666324348e-01,
        8.33333333332248946124e-03,
        -1.98412698298579493134e-04,
        2.75573137070700676789e-06,
        -2.50507602534068634195e-08,
        1.58969099521155010221e-10,
    ];
    if x.abs() < 7.450580596923828e-09 {
        return x;
    }
    let z = x * x;
    let v = z * x;
    let r = S[1] + z * (S[2] + z * (S[3] + z * (S[4] + z * S[5])));
    x - ((z * (0.5 * y - v * r) - y) - v * S[0])
}

fn k_cos(x: f64, y: f64) -> f64 {
    const C: [f64; 6] = [
        4.16666666666666019037e-02,
        -1.38888888888741095749e-03,
        2.48015872894767294178e-05,
        -2.75573143513906633035e-07,
        2.08757232129817482790e-09,
        -1.13596475577881948265e-11,
    ];
    let ix = ((x.to_bits() >> 32) as u32) & 0x7fff_ffff;
    if ix < 0x3e40_0000 {
        return 1.0;
    }
    let z = x * x;
    let r = z * (C[0] + z * (C[1] + z * (C[2] + z * (C[3] + z * (C[4] + z * C[5])))));
    if ix < 0x3fd3_3333 {
        return 1.0 - (0.5 * z - (z * r - x * y));
    }
    let q = if ix > 0x3fe9_0000 { 0.28125 } else { f64::from_bits(((ix - 0x0020_0000) as u64) << 32) };
    let h = 0.5 * z - q;
    (1.0 - q) - (h - (z * r - x * y))
}

/// Remainder of x by pi/2 for moderate x, as `__ieee754_rem_pio2`.
fn reduce(x: f64) -> (i64, f64, f64) {
    const P1: f64 = 1.57079632673412561417e+00;
    const P1T: f64 = 6.07710050650619224932e-11;
    const P2: f64 = 6.07710050630396597660e-11;
    const P2T: f64 = 2.02226624879595063154e-21;
    const P3: f64 = 2.02226624871116645580e-21;
    const P3T: f64 = 8.47842766036889956997e-32;
    let ix = ((x.to_bits() >> 32) as u32) & 0x7fff_ffff;
    let sg = if x < 0.0 { -1.0 } else { 1.0 };
    if ix < 0x4002_d97c {
        let (mut z, mut t) = (x - sg * P1, P1T);
        if ix == 0x3ff9_21fb {
            z -= sg * P2;
            t = P2T;
        }
        let y = z - sg * t;
        return (sg as i64, y, (z - y) - sg * t);
    }
    let t = x.abs();
    let n = (t * 6.36619772367581382433e-01 + 0.5) as i64;
    let f = n as f64;
    let (mut r, mut w) = (t - f * P1, f * P1T);
    let mut y = r - w;
    let e = |y: f64| (ix >> 20) as i32 - ((y.to_bits() >> 52) & 0x7ff) as i32;
    if e(y) > 16 {
        let q = r;
        w = f * P2;
        r = q - w;
        w = f * P2T - ((q - r) - w);
        y = r - w;
        if e(y) > 49 {
            let q = r;
            w = f * P3;
            r = q - w;
            w = f * P3T - ((q - r) - w);
            y = r - w;
        }
    }
    let y1 = (r - y) - w;
    if x < 0.0 {
        (-n, -y, -y1)
    } else {
        (n, y, y1)
    }
}

pub fn sincos(x: f64) -> (f64, f64) {
    if !(x.abs() < 1e5) {
        return (f64::NAN, f64::NAN);
    }
    if ((x.to_bits() >> 32) as u32) & 0x7fff_ffff <= 0x3fe9_21fb {
        return rounded(x);
    }
    let (n, a, b) = reduce(x);
    let (s, c) = (k_sin(a, b), k_cos(a, b));
    match n & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Radians that map back to the stored degrees: the quotient and its neighbours.
#[inline]
fn radian(x: f64, k: usize) -> Option<f64> {
    let r = x / DEG;
    let r = match k {
        0 => r,
        1 => f64::from_bits(r.to_bits().wrapping_add(1)),
        _ => f64::from_bits(r.to_bits().wrapping_sub(1)),
    };
    (r * DEG == x).then_some(r)
}

fn turn(th: f64) -> (f64, f64) {
    sincos(radian(th, 0).unwrap_or(th / DEG))
}

// --- Geometry ------------------------------------------------------------------

/// Local triad of a reference direction with the steps of its components.
#[derive(Clone, Copy, Default)]
pub struct Star {
    p: [f64; 3],
    q: [f64; 3],
    r: [f64; 3],
    /// p.r, q.r and r.r - 1 of the rounded vectors.
    dot: [f64; 3],
    ulp: [f64; 3],
}

fn dot(a: &[f64; 3], b: &[f64; 3], base: f64) -> f64 {
    let mut s = Dd(-base, 0.0);
    for k in 0..3 {
        s = add(s, two_prod(a[k], b[k]));
    }
    s.0 + s.1
}

fn nudge(x: f64, k: i8) -> f64 {
    let r = x / DEG;
    f64::from_bits((r.to_bits() as i64).wrapping_add(k as i64) as u64)
}

impl Star {
    pub fn new(ra: f64, dec: f64, step: (i8, i8)) -> Star {
        let ((sa, ca), (sd, cd)) = (sincos(nudge(ra, step.0)), sincos(nudge(dec, step.1)));
        let p = [-sa, ca, 0.0];
        let q = [-sd * ca, -sd * sa, cd];
        let r = [cd * ca, cd * sa, sd];
        let ulp = r.map(|x| {
            let a = x.abs().max(1e-6);
            f64::from_bits(a.to_bits() + 1) - a
        });
        Star { p, q, r, dot: [dot(&p, &r, 0.0), dot(&q, &r, 0.0), dot(&r, &r, 1.0)], ulp }
    }
    /// The original calculation.
    #[inline]
    fn forward(&self, u: &[f64; 3], s: f64, c: f64) -> (f64, f64) {
        let x = self.p[0] * u[0] + self.p[1] * u[1];
        let y = (self.q[0] * u[0] + self.q[1] * u[1]) + self.q[2] * u[2];
        let d = (self.r[0] * u[0] + self.r[1] * u[1]) + self.r[2] * u[2];
        let (a, b) = (x / d, y / d);
        ((a * s + b * c) * RAD, (b * s - a * c) * RAD)
    }
    #[inline]
    fn vector(&self, n: &[i64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|k| self.r[k] + n[k] as f64 * self.ulp[k])
    }
    /// Exact along-scan, across-scan and radial coordinates, in units of 2^-53.
    #[inline]
    fn coords(&self, n: &[i64; 3], s: f64, c: f64) -> [f64; 3] {
        let d = [0, 1, 2].map(|k| n[k] as f64 * self.ulp[k]);
        let f = |v: &[f64; 3], o: f64| (v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) + o;
        let (x, y, z) = (f(&self.p, self.dot[0]), f(&self.q, self.dot[1]), f(&self.r, self.dot[2]));
        let w = 1.0 + z;
        [(x * s + y * c) / w / U, (y * s - x * c) / w / U, (z + (x * x + y * y) * 0.5) / U]
    }
    /// Real-valued steps for coordinates in units of 2^-53.
    #[inline]
    fn steps(&self, al: f64, ac: f64, rho: f64, s: f64, c: f64) -> [f64; 3] {
        let (a, b) = (al * U, ac * U);
        let (x, y) = (a * s - b * c, a * c + b * s);
        let z = rho * U - (x * x + y * y) * 0.5;
        let w = 1.0 + z;
        let (x, y, z) = (x * w - self.dot[0], y * w - self.dot[1], z - self.dot[2]);
        [0, 1, 2].map(|k| ((x * self.p[k] + y * self.q[k]) + z * self.r[k]) / self.ulp[k])
    }
    /// Unit vectors along and across the scan.
    #[inline]
    fn scan(&self, s: f64, c: f64) -> ([f64; 3], [f64; 3]) {
        ([0, 1, 2].map(|k| self.p[k] * s + self.q[k] * c), [0, 1, 2].map(|k| self.q[k] * s - self.p[k] * c))
    }
}

/// Order in which the components are coded: first the one that sees most of the
/// along-scan and least of the across-scan direction.
#[inline]
fn order(ea: &[f64; 3], ec: &[f64; 3]) -> [usize; 3] {
    let f = |k: usize| ea[k].abs() / (ec[k].abs() + 0.2);
    let mut a = 0;
    for k in 1..3 {
        if f(k) > f(a) {
            a = k;
        }
    }
    let (i, j) = ((a + 1) % 3, (a + 2) % 3);
    if ec[i].abs() >= ec[j].abs() {
        [a, i, j]
    } else {
        [a, j, i]
    }
}

/// Predicted coordinates of one sample with their spreads (units of 2^-53).
#[derive(Clone, Copy)]
pub struct Guess {
    pub al: f64,
    pub ac: f64,
    pub rho: f64,
    /// Change of the across-scan position with the along-scan position.
    pub kappa: f64,
    pub sal: f64,
    pub sac: f64,
    pub srho: f64,
}

impl Guess {
    pub fn read(x: &[f64]) -> Guess {
        Guess { al: x[0], ac: x[1], rho: x[2], kappa: x[3], sal: x[4], sac: x[5], srho: x[6] }
    }
}

/// Gaussian prediction of the components, in the coding order.
struct Chain {
    o: [usize; 3],
    m: [f64; 3],
    /// Row per component: sensitivities to the three coordinates times spread.
    g: [[f64; 3]; 3],
    v1: f64,
}

impl Chain {
    fn new(st: &Star, s: f64, c: f64, e: &Guess) -> Chain {
        let (ea, ec) = st.scan(s, c);
        let o = order(&ea, &ec);
        let m = st.steps(e.al, e.ac, e.rho, s, c);
        let g = o.map(|k| {
            let u = U / st.ulp[k];
            [(ea[k] + e.kappa * ec[k]) * u * e.sal, ec[k] * u * e.sac, st.r[k] * u * e.srho]
        });
        let v1 = g[0][0] * g[0][0] + g[0][1] * g[0][1] + g[0][2] * g[0][2];
        Chain { o, m: o.map(|k| m[k]), g, v1 }
    }
    /// Centre and spread of the second component given the first.
    fn second(&self, y1: f64) -> (f64, f64) {
        let (a, b) = (&self.g[0], &self.g[1]);
        let cov = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let f = |i: usize, j: usize| a[i] * b[j] - a[j] * b[i];
        let (p, q, r) = (f(0, 1), f(0, 2), f(1, 2));
        (self.m[1] + cov / self.v1 * y1, ((p * p + q * q + r * r) / self.v1).sqrt())
    }
    /// Centre and spread of the third given the first two, from the adjugate of the rows.
    fn third(&self, y1: f64, y2: f64) -> (f64, f64) {
        let (a, b, d) = (&self.g[0], &self.g[1], &self.g[2]);
        let cross = |x: &[f64; 3], y: &[f64; 3]| {
            [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
        };
        let (c1, c2, c3) = (cross(b, d), cross(d, a), cross(a, b));
        let f = |x: &[f64; 3], y: &[f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        let l33 = f(&c3, &c3);
        (self.m[2] - (f(&c3, &c1) * y1 + f(&c3, &c2) * y2) / l33, f(&c3, d).abs() / l33.sqrt())
    }
}

fn finite(x: f64) -> f64 {
    if x.abs() < 1e17 {
        x
    } else {
        0.0
    }
}

/// Step of the along-scan position, in units of 2^-53, that is coded first where
/// both coordinates were measured.
const BIN: f64 = 16384.0;

/// What the network codes first, with its predicted centre and spread: a step of
/// the along-scan position if the across-scan position was measured too, else the
/// component that sees most of the along-scan direction.
pub fn first(st: &Star, th: f64, e: &Guess, seen: bool) -> [f64; 3] {
    if seen {
        return [finite(e.al / BIN - 0.5), (e.sal / BIN).max(0.01), 0.0];
    }
    let (s, c) = turn(th);
    let ch = Chain::new(st, s, c, e);
    [finite(ch.m[0]), ch.v1.sqrt().max(0.01), 0.0]
}

/// The value that belongs to `first`.
fn lead(st: &Star, th: f64, e: &Guess, seen: bool, n: &[i64; 3]) -> i64 {
    let (s, c) = turn(th);
    if seen {
        (st.coords(n, s, c)[0] / BIN).floor() as i64
    } else {
        n[Chain::new(st, s, c, e).o[0]]
    }
}

fn widest(e: &[f64; 3]) -> usize {
    let k = if e[1].abs() > e[0].abs() { 1 } else { 0 };
    if e[2].abs() > e[k].abs() {
        2
    } else {
        k
    }
}

/// Where the across-scan position was measured: the component that sees most of
/// it, with the predicted centre and spread for an along-scan step.
pub fn second(st: &Star, th: f64, e: &Guess, n1: i64) -> (usize, [f64; 3]) {
    let (s, c) = turn(th);
    let ec = st.scan(s, c).1;
    let b = widest(&ec);
    let al = (n1 as f64 + 0.5) * BIN;
    let m = st.steps(al, e.ac + e.kappa * (al - e.al), e.rho, s, c);
    (b, [finite(m[b]), (ec[b].abs() * U / st.ulp[b] * e.sac).max(0.01), 0.0])
}

// --- Search (encoder) -------------------------------------------------------------

const LOW: f64 = -30.0;
const HIGH: f64 = 16.0;

/// Every vector near the line through the given position that reproduces it.
fn search(st: &Star, al: f64, ac: f64, s: f64, c: f64, mut hit: impl FnMut([i64; 3])) {
    let xi = (s * al - c * ac) / RAD;
    let eta = (c * al + s * ac) / RAD;
    if !(xi.abs() < 1e-3 && eta.abs() < 1e-3) {
        return;
    }
    let base = st.steps(al / RAD / U, ac / RAD / U, 0.0, s, c);
    let w = 1.0 - (xi * xi + eta * eta) * 0.5;
    let tx = (xi.abs() * 1e-15).max(2.2e-19);
    let ty = (eta.abs() * 1e-15).max(1.4e-20);
    let rate = [0, 1, 2].map(|k| st.r[k] * U / st.ulp[k]);
    if base.iter().any(|b| b.abs() > 1e17) {
        return;
    }
    let (f0, f1) = ((LOW * rate[0]).min(HIGH * rate[0]), (LOW * rate[0]).max(HIGH * rate[0]));
    let wide = (1.6 * U / st.ulp[2]).ceil().min(64.0) as i64 + 1;
    for ix in (base[0] + f0).floor() as i64..=(base[0] + f1).ceil() as i64 {
        let along = (ix as f64 - base[0]) / rate[0];
        let x = st.r[0] + ix as f64 * st.ulp[0];
        let iy0 = (base[1] + along * rate[1]).round_ties_even() as i64;
        for iy in iy0 - 2..=iy0 + 2 {
            let y = st.r[1] + iy as f64 * st.ulp[1];
            if (st.p[0] * x + st.p[1] * y - xi * w).abs() > tx {
                continue;
            }
            let iz0 = (base[2] + along * rate[2]).round_ties_even() as i64;
            let part = st.q[0] * x + st.q[1] * y;
            for iz in iz0 - wide..=iz0 + wide {
                let z = st.r[2] + iz as f64 * st.ulp[2];
                if (part + st.q[2] * z - eta * w).abs() > ty {
                    continue;
                }
                let f = st.forward(&[x, y, z], s, c);
                if f.0.to_bits() == al.to_bits() && f.1.to_bits() == ac.to_bits() {
                    hit([ix, iy, iz]);
                }
            }
        }
    }
}

/// Whether some vector reproduces each position.
pub fn exists(st: &[Star], ix: &[u32], al: &[f64], ac: &[f64], th: &[f64], threads: usize) -> Vec<bool> {
    run_with_threads(threads, || {
        (0..al.len())
            .into_par_iter()
            .with_min_len(1024)
            .map(|i| {
                (0..3).any(|k| {
                    radian(th[i], k).is_some_and(|r| {
                        let (s, c) = sincos(r);
                        let mut n = 0;
                        search(&st[ix[i] as usize], al[i], ac[i], s, c, |_| n += 1);
                        n > 0
                    })
                })
            })
            .collect()
    })
}

/// The values that the networks code: `first` and, if measured, `second`.
pub fn leads(st: &Star, th: f64, e: &Guess, seen: bool, c: &Coded) -> (i64, i64) {
    let n1 = lead(st, th, e, seen, &c.n);
    (n1, if seen { c.n[second(st, th, e, n1).0] } else { 0 })
}

/// Coded form of one sample. `kind` is 0 to 2 for the radian used, 3 if no vector fits.
#[derive(Clone, Copy, Default)]
pub struct Coded {
    pub n: [i64; 3],
    pub kind: u8,
}

/// The vector that costs least under the prediction.
pub fn pick(st: &Star, al: f64, ac: f64, th: f64, e: &Guess) -> Coded {
    let mut best = (f64::INFINITY, Coded::default());
    let (s0, c0) = turn(th);
    let (va, vr) = (e.sac * e.sac * 1.4, e.srho * e.srho * 0.8);
    for k in 0..3 {
        let Some(r) = radian(th, k) else { continue };
        let (s, c) = sincos(r);
        search(st, al, ac, s, c, |n| {
            let x = st.coords(&n, s0, c0);
            let (a, b) = (x[1] - (e.ac + e.kappa * (x[0] - e.al)), x[2] - e.rho);
            let mut cost = a * a / va + b * b / vr;
            if k > 0 {
                // Another radian costs a bit, and is never needed where it changes nothing.
                let f = st.forward(&st.vector(&n), s0, c0);
                if f.0 == al && f.1 == ac {
                    return;
                }
                cost += 1.4;
            }
            if cost < best.0 {
                best = (cost, Coded { n, kind: k as u8 });
            }
        });
    }
    if best.0.is_finite() {
        return best.1;
    }
    let ok = al.is_finite() && ac.is_finite();
    let mut m = if ok { st.steps(al / RAD / U, ac / RAD / U, e.rho, s0, c0) } else { [f64::NAN; 3] };
    if !m.iter().all(|x| x.abs() < 1e17) {
        m = st.steps(e.al, e.ac, e.rho, s0, c0);
    }
    Coded { n: m.map(|x| if x.abs() < 1e17 { x.round_ties_even() as i64 } else { 0 }), kind: 3 }
}

// --- Integers with a real-valued centre --------------------------------------------

const BUCKETS: usize = 24;
const STEPS: usize = 48;
const EPS: f64 = 0.01;

/// Half width of the window of lattice points, and bins per unit of 2^-53.
const REACH: [f64; 2] = [7.0, 4.5];
const FINE: f64 = 4.0;
const BINS: usize = 64;
const POINTS: f64 = 3000.0;

fn density(classes: usize, s: f64) -> Vec<f32> {
    let one: Vec<f32> = (0..BINS)
        .map(|k| {
            let z = (k as f64 + 0.5 - BINS as f64 * 0.5) / FINE / s;
            (20.0 * libm::exp(-0.5 * z * z) / s + 0.02) as f32
        })
        .collect();
    one.repeat(classes)
}

#[inline]
fn bin(x: f64) -> usize {
    ((x * FINE + BINS as f64 * 0.5) as usize).min(BINS - 1)
}

struct Cell {
    p: f32,
    n: u16,
}

pub struct Fine {
    cdf: Vec<f64>,
    squash: Vec<f32>,
    stretch: Vec<f32>,
    cells: Vec<Cell>,
    sets: usize,
    weights: Vec<[f32; 3]>,
    /// Learned densities across scan and radially, per class.
    dens: [Vec<f32>; 2],
    /// Mean square of the across-scan outliers and of the other radial deviations.
    var: [Vec<f64>; 2],
    odd: Vec<Cell>,
    grid: Vec<(i32, i32, f64)>,
}

impl Fine {
    /// `sets` coding contexts, and the number of variance classes per coordinate.
    pub fn new(sets: usize, classes: (usize, usize)) -> Self {
        let cdf = (0..=2048)
            .map(|i| {
                let z = (i as f64 - 1024.0) / 128.0;
                let g = 0.5 * libm::erfc(-z * std::f64::consts::FRAC_1_SQRT_2);
                (1.0 - EPS) * g + EPS / (1.0 + libm::exp(-z * 0.5))
            })
            .collect();
        let squash = (0..=4096).map(|i| (1.0 / (1.0 + libm::exp(-(i as f64 - 2048.0) / 170.0))) as f32).collect();
        let stretch = (0..4096)
            .map(|i| {
                let p = (i as f64 + 0.5) / 4096.0;
                libm::log(p / (1.0 - p)) as f32
            })
            .collect();
        // Two coding sets per caller set, one for the last-digit patches, one shared.
        let sets = 2 * sets + 1;
        Fine {
            cdf,
            squash,
            stretch,
            cells: (0..(sets + 1) * STEPS * BUCKETS).map(|_| Cell { p: 0.5, n: 0 }).collect(),
            sets,
            weights: vec![[1.0, 0.0, 0.0]; STEPS],
            dens: [density(classes.0, 1.3), density(classes.1, 0.9)],
            var: [vec![900.0; classes.0], vec![1.0; classes.1]],
            odd: (0..4 + classes.0).map(|_| Cell { p: 0.05, n: 0 }).collect(),
            grid: Vec::new(),
        }
    }

    #[inline]
    fn phi(&self, z: f64) -> f64 {
        if z.abs() < 8.0 {
            let x = (z + 8.0) * 128.0;
            let i = x as usize;
            self.cdf[i] + (self.cdf[i + 1] - self.cdf[i]) * (x - i as f64)
        } else {
            // A power law that meets the table at eight.
            let t = self.cdf[0] * 8.0 / z.abs();
            if z > 0.0 {
                1.0 - t
            } else {
                t
            }
        }
    }

    #[inline]
    fn squash(&self, x: f32) -> f32 {
        let x = x.clamp(-12.0, 12.0) * 170.0 + 2048.0;
        let j = x as usize;
        self.squash[j] + (self.squash[j + 1] - self.squash[j]) * (x - j as f32)
    }

    /// One decision with model probability `p` of the answer yes.
    #[inline]
    fn bit<C: Coder>(&mut self, c: &mut C, set: usize, step: usize, p: f64, b: Option<bool>) -> bool {
        let s0 = self.stretch[(p * 4096.0).clamp(0.0, 4095.0) as usize];
        let k = ((s0 + 6.0) * 2.0).clamp(0.0, BUCKETS as f32 - 1.0) as usize;
        let at = [step * BUCKETS + k, ((set + 1) * STEPS + step) * BUCKETS + k];
        let w = self.weights[step];
        let mut x = [s0, 0.0, 0.0];
        let mut t = s0 * w[0];
        for j in 0..2 {
            let q = &self.cells[at[j]];
            if q.n >= 4 {
                x[j + 1] = self.stretch[(q.p * 4096.0) as usize & 4095] - s0;
            }
            t += x[j + 1] * w[j + 1];
        }
        let pr = self.squash(t);
        let b = c.bit(((pr * 65536.0) as u32).clamp(16, 65536 - 16), b);
        let y = if b { 1.0f32 } else { 0.0 };
        let g = (y - pr) * 0.002;
        for j in 0..3 {
            self.weights[step][j] += g * x[j];
        }
        for i in at {
            learn(&mut self.cells[i], y);
        }
        b
    }

    /// Code an integer with a real-valued centre and spread.
    fn int<C: Coder>(&mut self, c: &mut C, set: usize, m: f64, s: f64, v: Option<i64>) -> i64 {
        let s = s.clamp(0.05, 1e16);
        let origin = m.floor();
        let (m, base) = (m - origin, origin as i64);
        let v = v.map(|x| x - base);
        // First above or below the centre, then outwards in growing strides.
        let half = self.phi((0.5 - m) / s);
        let up = self.bit(c, set, 0, 1.0 - half, v.map(|x| x >= 1));
        // Probability of lying at least k steps out on the chosen side.
        let mass = |me: &Self, k: i64| {
            let z = if up { 0.5 + k as f64 - m } else { m - 0.5 + k as f64 };
            me.phi(-z / s)
        };
        let w = v.map(|x| if up { x - 1 } else { -x });
        let mut stride = ((0.7 * s) as i64).max(1);
        let (mut near, mut pn) = (0i64, if up { 1.0 - half } else { half });
        let (mut far, mut pf);
        let mut step = 1;
        loop {
            far = near + stride;
            pf = mass(self, far);
            if near > 1 << 58 || !self.bit(c, set, step + if up { 12 } else { 0 }, ratio(pf, pn), w.map(|x| x >= far)) {
                break;
            }
            near = far;
            pn = pf;
            if step >= 2 {
                stride *= 2;
            }
            step = (step + 1).min(12);
        }
        let mut depth = 0;
        while far - near > 1 && (far - near) as f64 > 0.1 * s {
            let mid = near + (far - near) / 2;
            let pm = mass(self, mid);
            if self.bit(c, set, 25 + depth, ratio(pm - pf, pn - pf), w.map(|x| x >= mid)) {
                (near, pn) = (mid, pm);
            } else {
                (far, pf) = (mid, pm);
            }
            depth = (depth + 1).min(STEPS - 26);
        }
        if far - near > 1 {
            near += uniform(c, (far - near) as u64, w.map(|x| (x - near) as u64)) as i64;
        }
        base + if up { 1 + near } else { -near }
    }

    fn flag<C: Coder>(&mut self, c: &mut C, k: usize, b: Option<bool>) -> bool {
        let q = &mut self.odd[k];
        let b = c.bit(((q.p * 65536.0) as u32).clamp(16, 65520), b);
        learn(q, if b { 1.0 } else { 0.0 });
        b
    }

    /// The last component from the radial coordinate, computed without linearisation.
    #[allow(clippy::too_many_arguments)]
    fn last<C: Coder>(
        &mut self,
        c: &mut C,
        st: &Star,
        turn: (f64, f64),
        e: &Guess,
        set: usize,
        class: usize,
        n: &mut [i64; 3],
        d: usize,
        v: Option<i64>,
    ) {
        let x = st.coords(n, turn.0, turn.1);
        let slope = st.r[d] * st.ulp[d] / U;
        let slope = if slope.abs() > 1e-9 { slope } else { 1e-9 };
        let m = n[d] as f64 + (e.rho - x[2]) / slope;
        let s = e.srho * self.var[1][class].sqrt() / slope.abs();
        n[d] = self.int(c, set, finite(m), s, v);
    }

    /// Both other components where the across-scan position was calculated: choose
    /// among the lattice points of the plane by their learned densities.
    #[allow(clippy::too_many_arguments)]
    fn plane<C: Coder>(
        &mut self,
        c: &mut C,
        st: &Star,
        (s, k): (f64, f64),
        e: &Guess,
        class: [usize; 2],
        n1: i64,
        truth: Option<&[i64; 3]>,
    ) -> [i64; 3] {
        let ch = Chain::new(st, s, k, e);
        let o = ch.o;
        let mut n = [0i64; 3];
        n[o[0]] = n1;
        let y1 = n1 as f64 - ch.m[0];
        n[o[1]] = finite(ch.second(y1).0).round_ties_even() as i64;
        n[o[2]] = finite(ch.third(y1, n[o[1]] as f64 - ch.m[1]).0).round_ties_even() as i64;
        let x = st.coords(&n, s, k);
        let (a0, r0) = (x[1] - (e.ac + e.kappa * (x[0] - e.al)), x[2] - e.rho);
        let (ea, ec) = st.scan(s, k);
        let g = |i: usize| ((ec[i] - e.kappa * ea[i]) * st.ulp[i] / U, st.r[i] * st.ulp[i] / U);
        let ((a2, r2), (a3, r3)) = (g(o[1]), g(o[2]));
        let det = a2 * r3 - a3 * r2;
        let [ra, rr] = REACH;
        let usual = 4.0 * ra * rr < POINTS * det.abs() && a0.abs() < 50.0 && r0.abs() < 50.0;
        if usual {
            // Row i holds the points with ac = a0 + i a2 + j a3 and rho = r0 + i r2 + j r3.
            let (mi, wi) = ((a3 * r0 - r3 * a0) / det, (r3.abs() * ra + a3.abs() * rr) / det.abs());
            self.grid.clear();
            let (fa, fr) = (&self.dens[0][class[0] * BINS..][..BINS], &self.dens[1][class[1] * BINS..][..BINS]);
            let mut sum = 0.0f64;
            for i in (mi - wi).ceil() as i32..=(mi + wi).floor() as i32 {
                let (a, r) = (a0 + i as f64 * a2, r0 + i as f64 * r2);
                let (mut lo, mut hi) = (-1e6f64, 1e6f64);
                for (x, g, w) in [(a, a3, ra), (r, r3, rr)] {
                    if g.abs() > 1e-6 {
                        let (m, w) = (-x / g, w / g.abs());
                        (lo, hi) = (lo.max(m - w), hi.min(m + w));
                    } else if x.abs() > w {
                        hi = -1e6 - 1.0;
                    }
                }
                for j in lo.ceil() as i32..=hi.floor() as i32 {
                    sum += (fa[bin(a + j as f64 * a3)] * fr[bin(r + j as f64 * r3)]) as f64;
                    self.grid.push((i, j, sum));
                }
            }
            let at = truth.map(|t| ((t[o[1]] - n[o[1]]) as i32, (t[o[2]] - n[o[2]]) as i32));
            let at = at.map(|t| self.grid.iter().position(|g| (g.0, g.1) == t));
            if !self.grid.is_empty() && self.flag(c, 4 + class[0], at.map(|a| a.is_some())) {
                let count = self.grid.len() as u64;
                let unit = (1u64 << 28) as f64 / sum;
                let edge = |i: usize| if i == 0 { 0 } else { (self.grid[i - 1].2 * unit) as u64 + i as u64 };
                let slot = |i: usize| (edge(i), edge(i + 1) - edge(i));
                let total = edge(count as usize);
                let p = c.seek(total, at.map(|a| slot(a.unwrap())));
                let i = at.map_or_else(
                    || (0..count as usize).collect::<Vec<_>>().partition_point(|&i| edge(i + 1) <= p),
                    |a| a.unwrap(),
                );
                let (lo, size) = slot(i);
                c.take(lo, size);
                n[o[1]] += self.grid[i].0 as i64;
                n[o[2]] += self.grid[i].1 as i64;
                return n;
            }
        }
        // Outliers across the scan.
        let mut wide = *e;
        wide.sac = self.var[0][class[0]].sqrt();
        let ch = Chain::new(st, s, k, &wide);
        let (m2, s2) = ch.second(y1);
        n[o[1]] = self.int(c, 0, finite(m2), s2, truth.map(|t| t[o[1]]));
        n[o[2]] = finite(ch.third(y1, n[o[1]] as f64 - ch.m[1]).0).round_ties_even() as i64;
        self.last(c, st, (s, k), e, 1, class[1], &mut n, o[2], truth.map(|t| t[o[2]]));
        n
    }

    /// The other two components where both coordinates were measured.
    #[allow(clippy::too_many_arguments)]
    fn measured<C: Coder>(
        &mut self,
        c: &mut C,
        st: &Star,
        turn: (f64, f64),
        th: f64,
        e: &Guess,
        ctx: &[u16],
        (n1, n2): (i64, i64),
        truth: Option<&[i64; 3]>,
    ) -> [i64; 3] {
        let (s, k) = turn;
        let b = second(st, th, e, n1).0;
        let ec = st.scan(s, k).1;
        // Ends of the line on which component b and the radius are fixed.
        let end = |al: f64| {
            let mut ac = e.ac + e.kappa * (al - e.al);
            for _ in 0..2 {
                ac += (n2 as f64 - st.steps(al, ac, e.rho, s, k)[b]) * st.ulp[b] / (ec[b] * U);
            }
            st.steps(al, ac, e.rho, s, k)
        };
        let (l, h) = (end(n1 as f64 * BIN), end((n1 as f64 + 1.0) * BIN));
        let (i, j) = ((b + 1) % 3, (b + 2) % 3);
        let (i, j) = if (h[i] - l[i]).abs() >= (h[j] - l[j]).abs() { (i, j) } else { (j, i) };
        let mut n = [0i64; 3];
        n[b] = n2;
        // Uniform along the line, with room for the radial noise at both ends.
        let slack = (25.0 * U / st.ulp[i]).min(1e9).ceil() as i64;
        let lo = finite(l[i].min(h[i])).floor() as i64 - slack;
        let width = (finite(l[i].max(h[i])).ceil() as i64 + slack - lo + 1).clamp(1, 1 << 50);
        let v = truth.map(|t| t[i] - lo);
        let set = 2 * ctx[0] as usize;
        let v = uniform(c, width as u64 + 1, v.map(|v| if v < 0 || v >= width { width } else { v } as u64)) as i64;
        n[i] = if v < width {
            lo + v
        } else {
            self.int(c, set, (lo + width / 2) as f64, width as f64, truth.map(|t| t[i]))
        };
        let f = (n[i] as f64 - l[i]) / (h[i] - l[i]);
        n[j] = finite(l[j] + f * (h[j] - l[j])).round_ties_even() as i64;
        self.last(c, st, turn, e, set + 1, ctx[2] as usize, &mut n, j, truth.map(|t| t[j]));
        n
    }

    /// Code what the networks leave open. Returns the two positions and the exact coordinates.
    #[allow(clippy::too_many_arguments)]
    fn sample<C: Coder>(
        &mut self,
        c: &mut C,
        st: &Star,
        th: f64,
        e: &Guess,
        ctx: &[u16],
        lead: (i64, i64),
        truth: Option<(&Coded, f64, f64)>,
    ) -> (f64, f64, [f64; 3]) {
        let class = [ctx[1] as usize, ctx[2] as usize];
        let (s, k) = turn(th);
        let tn = truth.map(|t| &t.0.n);
        let n = if ctx[0] > 0 {
            self.measured(c, st, (s, k), th, e, ctx, lead, tn)
        } else {
            self.plane(c, st, (s, k), e, class, lead.0, tn)
        };
        let u = st.vector(&n);
        let (mut al, mut ac) = st.forward(&u, s, k);
        // Another radian may stand behind the stored angle.
        let mut plain = true;
        for j in 1..3 {
            let Some(r) = radian(th, j) else { continue };
            let (s, k) = sincos(r);
            let f = st.forward(&u, s, k);
            if (f.0 != al || f.1 != ac) && self.flag(c, 1, truth.map(|t| t.0.kind == j as u8)) {
                (al, ac) = f;
                plain = false;
                break;
            }
        }
        if plain && self.flag(c, 0, truth.map(|t| t.0.kind == 3)) {
            al = self.patch(c, al, truth.map(|t| t.1));
            ac = self.patch(c, ac, truth.map(|t| t.2));
        }
        let x = st.coords(&n, s, k);
        let dev = [x[1] - (e.ac + e.kappa * (x[0] - e.al)), x[2] - e.rho];
        for j in 0..2 {
            let far = !(dev[j].abs() < REACH[j]);
            if ctx[0] == 0 && !far {
                let t = &mut self.dens[j][class[j] * BINS..][..BINS];
                let i = bin(dev[j]).clamp(1, BINS - 2);
                t[i] += 0.5;
                t[i - 1] += 0.25;
                t[i + 1] += 0.25;
            }
            if (j == 0) == far {
                let v = &mut self.var[j][class[j]];
                let q = (dev[j] * dev[j]).min(*v * 16.0);
                if q.is_finite() {
                    *v = (*v + (q - *v) * 0.005).max(1e-3);
                }
            }
        }
        (al, ac, x)
    }

    fn patch<C: Coder>(&mut self, c: &mut C, x: f64, truth: Option<f64>) -> f64 {
        let d = truth.map(|t| t.to_bits().wrapping_sub(x.to_bits()) as i64);
        if self.flag(c, 2, d.map(|d| d.unsigned_abs() < 1 << 20)) {
            let set = self.sets - 1;
            return f64::from_bits(x.to_bits().wrapping_add(self.int(c, set, 0.0, 1.0, d) as u64));
        }
        let t = truth.map(|t| t.to_bits());
        let hi = uniform(c, 1 << 32, t.map(|t| t >> 32));
        let lo = uniform(c, 1 << 32, t.map(|t| t & 0xffff_ffff));
        f64::from_bits(hi << 32 | lo)
    }
}

#[inline]
fn ratio(a: f64, b: f64) -> f64 {
    if b > 1e-300 {
        a / b
    } else {
        0.5
    }
}

#[inline]
fn learn(q: &mut Cell, y: f32) {
    q.p += (y - q.p) / (q.n as f32 + 2.0);
    q.p = q.p.clamp(0.0002, 0.9998);
    if q.n < 1000 {
        q.n += 1;
    }
}

fn uniform<C: Coder>(c: &mut C, width: u64, v: Option<u64>) -> u64 {
    if width <= 1 << 24 {
        return c.uniform(width, v);
    }
    let k = 1u64 << 24;
    let top = uniform(c, (width + k - 1) >> 24, v.map(|x| x >> 24));
    top << 24 | c.uniform(k, v.map(|x| x & (k - 1)))
}

/// Side information of a batch of samples: star, stored angle, seven numbers of
/// the prediction and three contexts each.
pub struct Batch<'a> {
    pub stars: &'a [Star],
    pub ix: &'a [u32],
    pub th: &'a [f64],
    pub guess: &'a [f64],
    pub ctx: &'a [u16],
}

impl Batch<'_> {
    fn get(&self, i: usize) -> (&Star, f64, Guess, &[u16]) {
        (
            &self.stars[self.ix[i] as usize],
            self.th[i],
            Guess::read(&self.guess[7 * i..7 * i + 7]),
            &self.ctx[3 * i..3 * i + 3],
        )
    }
}

impl Fine {
    pub fn encode(&mut self, b: &Batch, coded: &[Coded], al: &[f64], ac: &[f64]) -> (Vec<u8>, Vec<[f64; 3]>) {
        let mut c = Enc::new(b.ix.len() * 2 + 16);
        let mut out = Vec::with_capacity(b.ix.len());
        for i in 0..b.ix.len() {
            let (st, th, e, x) = b.get(i);
            let r = self.sample(
                &mut c,
                st,
                th,
                &e,
                x,
                leads(st, th, &e, x[0] > 0, &coded[i]),
                Some((&coded[i], al[i], ac[i])),
            );
            debug_assert!(r.0.to_bits() == al[i].to_bits() && r.1.to_bits() == ac[i].to_bits());
            out.push(r.2);
        }
        (c.finish(), out)
    }

    pub fn decode(&mut self, b: &Batch, src: &[u8], n1: &[i64], n2: &[i64]) -> (Vec<f64>, Vec<f64>, Vec<[f64; 3]>) {
        let mut c = Dec::new(src);
        let n = b.ix.len();
        let (mut al, mut ac, mut out) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let (st, th, e, x) = b.get(i);
            let r = self.sample(&mut c, st, th, &e, x, (n1[i], n2[i]), None);
            al.push(r.0);
            ac.push(r.1);
            out.push(r.2);
        }
        (al, ac, out)
    }
}
