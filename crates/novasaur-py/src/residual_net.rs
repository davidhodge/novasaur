//! Online-trained residual model for positive float32 columns, and for integers around
//! real-valued centres.
//!
//! A small network, or the mean of several, sees side information for every value and
//! predicts the centre and the spread of log2(value) around a given estimate. It learns
//! from each value after coding it, so the packet stores no weights. All arithmetic is
//! scalar IEEE f32 or f64 in a fixed order, written so that the compiler can vectorize
//! it without reordering sums. `libm` supplies the transcendentals.
//!
//! The gradient of a weight is the product of its input and its output error, so
//! its mean square is close to the product of theirs. Steps are scaled by those two
//! running means. That needs no gradient buffer and no root per weight.

use crate::adaptive_coder::{Dec, Enc, Model};

const UNIT: f64 = 0.05;

/// Memory of the running mean squares, and the floor under an input's root mean square.
const TRACK: f32 = 0.0005;
const FLOOR: f32 = 0.01;
/// Degrees of freedom of the Student-t likelihood.
const NU: f32 = 5.0;
/// Values remembered per source: three latest innovations, two means, one mean size.
const PAST: usize = 6;

const H: i64 = 1 << 23;

/// Float32 words that a product of a float32 parent and a fixed scale can take,
/// numbered consecutively. `m` is the scale divided by its power of two.
/// See `max/error_grid.py` for the same map in Python.
pub struct Grid {
    m: f64,
    start: i64,
    dense: i64,
    size: i64,
}

impl Grid {
    pub fn new(mut m: f64) -> Self {
        while m >= 2.0 {
            m *= 0.5;
        }
        let start = (H as f64 * m).round_ties_even() as i64;
        let mut p = (2.0 * H as f64 / m).ceil() as i64 - 2;
        while ((p as f64 * m).round_ties_even() as i64) < 2 * H {
            p += 1;
        }
        let dense = start - H;
        Grid { m, start, dense, size: dense + p - H }
    }
    #[inline]
    fn ord(&self, w: u32) -> i64 {
        let u = w as i64;
        let y = (u & (H - 1)) + H;
        let k = if y >= self.start { self.dense + ((y as f64 / self.m).round_ties_even() as i64).max(H) } else { y };
        (u >> 23) * self.size + k - H
    }
    #[inline]
    fn word(&self, o: i64) -> u32 {
        let (e, k) = (o.div_euclid(self.size), o.rem_euclid(self.size));
        let y = if k >= self.dense { ((k - self.dense + H) as f64 * self.m).round_ties_even() as i64 } else { k + H };
        ((e << 23) + y - H) as u32
    }
}

struct Layer {
    ni: usize,
    no: usize,
    w: Vec<f32>,
    rx: Vec<f32>,
    rd: Vec<f32>,
    q: Vec<f32>,
    v: Vec<f32>,
}

/// Inputs that are not zero, as (row, value).
type Active = Vec<(usize, f32)>;

fn collect(x: &[f32], out: &mut Active) {
    out.clear();
    out.extend(x.iter().enumerate().filter(|p| *p.1 != 0.0).map(|(i, &a)| (i, a)));
}

impl Layer {
    /// Row per input plus a bias row, so that a forward pass is a sum of rows.
    fn new(ni: usize, no: usize, gain: f32, seed: &mut u32) -> Self {
        let w = (0..(ni + 1) * no)
            .map(|k| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = (*seed >> 8) as f32 / 16777216.0 - 0.5;
                if k >= ni * no {
                    0.0
                } else {
                    u * gain
                }
            })
            .collect();
        Layer { ni, no, w, rx: vec![0.0; ni], rd: vec![0.0; no], q: vec![0.0; ni], v: vec![0.0; no] }
    }

    /// y = bias + sum of x[i] * row i, added in the order of `on`. Four rows share one pass over y.
    #[inline]
    fn forward(&self, on: &Active, y: &mut [f32]) {
        let no = self.no;
        let y = &mut y[..no];
        y.copy_from_slice(&self.w[self.ni * no..]);
        let row = |i: usize| &self.w[i * no..(i + 1) * no];
        let mut it = on.chunks_exact(4);
        for c in &mut it {
            let (r0, r1, r2, r3) = (row(c[0].0), row(c[1].0), row(c[2].0), row(c[3].0));
            let (a0, a1, a2, a3) = (c[0].1, c[1].1, c[2].1, c[3].1);
            for j in 0..no {
                y[j] = y[j] + a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
            }
        }
        for &(i, a) in it.remainder() {
            for (o, &w) in y.iter_mut().zip(row(i)) {
                *o += a * w;
            }
        }
    }

    /// Gradient at the input for the gradient `dy` at the output.
    #[inline]
    fn back(&self, dy: &[f32], dx: &mut [f32]) {
        let no = self.no;
        let cut = no / 8 * 8;
        for (i, o) in dx.iter_mut().enumerate() {
            let w = &self.w[i * no..(i + 1) * no];
            let mut s = [0.0f32; 8];
            for (a, b) in w[..cut].chunks_exact(8).zip(dy[..cut].chunks_exact(8)) {
                for l in 0..8 {
                    s[l] += a[l] * b[l];
                }
            }
            let mut t = 0.0f32;
            for v in s {
                t += v;
            }
            for l in cut..no {
                t += w[l] * dy[l];
            }
            *o = t;
        }
    }

    /// One step: row i moves by -lr * x[i] dy / (rms x[i] * rms dy). `k` is the weight of the new squares.
    #[inline]
    fn learn(&mut self, x: &[f32], on: &Active, dy: &[f32], lr: f32, k: f32) {
        let no = self.no;
        for ((q, r), &a) in self.q.iter_mut().zip(self.rx.iter_mut()).zip(x) {
            *r += (a * a - *r) * k;
            *q = a / (r.sqrt() + FLOOR);
        }
        for ((v, r), &d) in self.v.iter_mut().zip(self.rd.iter_mut()).zip(dy) {
            *r += (d * d - *r) * k;
            *v = d * (1.0 / (r.sqrt() + 1e-6)) * lr;
        }
        for &(i, _) in on {
            let q = self.q[i];
            for (w, &v) in self.w[i * no..(i + 1) * no].iter_mut().zip(&self.v) {
                *w -= q * v;
            }
        }
        let q = 1.0 / (1.0 + FLOOR);
        for (w, &v) in self.w[self.ni * no..].iter_mut().zip(&self.v) {
            *w -= q * v;
        }
    }
}

/// Two hidden layers with leaky rectifiers, two outputs: centre and log spread.
struct Mlp {
    l: [Layer; 3],
    h: [Vec<f32>; 2],
    on: [Active; 2],
    d: [Vec<f32>; 2],
}

#[inline]
fn bend(h: &mut [f32]) {
    for q in h {
        *q = if *q > 0.0 { *q } else { 0.1 * *q };
    }
}

#[inline]
fn unbend(d: &mut [f32], h: &[f32]) {
    for (q, &a) in d.iter_mut().zip(h) {
        *q = if a <= 0.0 { 0.1 * *q } else { *q };
    }
}

impl Mlp {
    fn new(n: usize, (h1, h2): (usize, usize), mut seed: u32) -> Self {
        let l =
            [Layer::new(n, h1, 0.35, &mut seed), Layer::new(h1, h2, 0.5, &mut seed), Layer::new(h2, 2, 0.1, &mut seed)];
        let make = || [vec![0.0; h1], vec![0.0; h2]];
        Mlp { l, h: make(), on: [vec![], vec![]], d: make() }
    }
    #[inline]
    fn forward(&mut self, on: &Active) -> [f32; 2] {
        let mut o = [0.0f32; 2];
        self.l[0].forward(on, &mut self.h[0]);
        bend(&mut self.h[0]);
        collect(&self.h[0], &mut self.on[0]);
        self.l[1].forward(&self.on[0], &mut self.h[1]);
        bend(&mut self.h[1]);
        collect(&self.h[1], &mut self.on[1]);
        self.l[2].forward(&self.on[1], &mut o);
        [o[0].clamp(-60.0, 60.0), o[1].clamp(-6.0, 6.0)]
    }
    #[inline]
    fn learn(&mut self, x: &[f32], on: &Active, d0: [f32; 2], lr: f32, k: f32) {
        self.l[2].back(&d0, &mut self.d[1]);
        unbend(&mut self.d[1], &self.h[1]);
        self.l[2].learn(&self.h[1], &self.on[1], &d0, lr, k);
        let [d1, d2] = &mut self.d;
        self.l[1].back(d2, d1);
        unbend(d1, &self.h[0]);
        self.l[1].learn(&self.h[0], &self.on[0], d2, lr, k);
        self.l[0].learn(x, on, d1, lr, k);
    }
}

pub struct Net {
    k: usize,
    nets: Vec<Mlp>,
    out: Vec<[f32; 2]>,
    ema: Vec<Vec<[f32; 2]>>,
    past: Vec<[f32; PAST]>,
    step: u32,
    lr: f32,
    decay: f32,
    md: Model,
    x: Vec<f32>,
    on: Active,
    grid: Option<Grid>,
}

impl Net {
    /// Every one of the `nets` networks starts from its own pseudo-random weights, which are the
    /// same in every process. `k` counts the features per value, `ctx_sizes` holds the sizes of
    /// the context sets, and `groups` those of the groups that each keep two running means of
    /// the residual. The last group also keeps its latest innovations.
    pub fn new(
        nets: usize,
        k: usize,
        ctx_sizes: &[usize],
        groups: &[usize],
        lr: f32,
        decay: f32,
        hidden: (usize, usize),
        scale: f64,
    ) -> Self {
        let n = k + 2 * groups.len() + PAST;
        Net {
            k,
            nets: (0..nets).map(|q| Mlp::new(n, hidden, 12345 + 777 * q as u32)).collect(),
            out: vec![[0.0; 2]; nets],
            ema: groups.iter().map(|&g| vec![[0.0; 2]; g]).collect(),
            past: vec![[0.0; PAST]; groups.last().copied().unwrap_or(0)],
            step: 0,
            lr,
            decay,
            md: Model::new(ctx_sizes, 1000),
            x: vec![0.0; n],
            on: vec![],
            grid: if scale > 0.0 { Some(Grid::new(scale)) } else { None },
        }
    }

    /// Centre and log spread of the residual, the mean over the networks.
    fn predict(&mut self, f: &[f32], grp: &[u32]) -> (f32, f32) {
        self.x[..self.k].copy_from_slice(f);
        let mut at = self.k;
        for (t, &q) in self.ema.iter().zip(grp) {
            let e = t[q as usize];
            self.x[at] = e[0].clamp(-4.0, 4.0);
            self.x[at + 1] = e[1].clamp(-4.0, 4.0);
            at += 2;
        }
        if let Some(&q) = grp.last() {
            self.x[at..].copy_from_slice(&self.past[q as usize]);
        }
        collect(&self.x, &mut self.on);
        let share = 1.0 / self.nets.len() as f32;
        let (mut mu, mut ls) = (0.0f32, 0.0f32);
        for (m, o) in self.nets.iter_mut().zip(self.out.iter_mut()) {
            *o = m.forward(&self.on);
            mu += o[0] * share;
            ls += o[1] * share;
        }
        (mu, ls)
    }

    fn residual(z: f64, w: u32, mu: f32) -> f32 {
        let v = f32::from_bits(w) as f64;
        if v > 1e-30 && v < 1e30 {
            ((libm::log2(v) - z) / UNIT).clamp(-60.0, 60.0) as f32
        } else {
            mu
        }
    }

    /// Code one value. `z` is the estimate of log2(value), `grp` selects the running means.
    /// Returns the word and its innovation, the residual less the prediction.
    fn one<C: crate::adaptive_coder::Coder>(
        &mut self,
        c: &mut C,
        z: f64,
        f: &[f32],
        grp: &[u32],
        ctx: &[u16],
        word: Option<u32>,
    ) -> (u32, f32) {
        let (mu, ls) = self.predict(f, grp);
        let val = libm::exp2((z + mu as f64 * UNIT).clamp(-100.0, 100.0)) as f32;
        let pw = val.to_bits();
        // Spread in float32 steps of the prediction.
        let mant = (pw & 0x7FFFFF) as f64 / 8388608.0 + 1.0;
        let s = ls as f64 * 1.4426950408889634 + libm::log2(mant * UNIT * 0.6931471805599453 * 8388608.0);
        let si = libm::rint(s * 256.0) as i32;
        let w = match &self.grid {
            None => {
                let d = self.md.value(c, si, ctx, word.map(|w| w.wrapping_sub(pw) as i32 as i64));
                pw.wrapping_add(d as i32 as u32)
            }
            Some(g) => {
                let p = g.ord(pw);
                g.word(p + self.md.value(c, si, ctx, word.map(|w| g.ord(w) - p)))
            }
        };
        let r = Self::residual(z, w, mu);
        self.learn(r, r - mu, grp);
        (w, r - mu)
    }

    /// Update the running means and the weights with the residual `r` and the innovation `e`.
    fn learn(&mut self, r: f32, e: f32, grp: &[u32]) {
        let near = r.clamp(-6.0, 6.0);
        for (t, &q) in self.ema.iter_mut().zip(grp) {
            let g = &mut t[q as usize];
            g[0] += (near - g[0]) * 0.125;
            g[1] += (near - g[1]) * 0.015625;
        }
        if let Some(&q) = grp.last() {
            let g = &mut self.past[q as usize];
            let v = e.clamp(-4.0, 4.0);
            g[2] = g[1];
            g[1] = g[0];
            g[0] = v;
            g[3] += (v - g[3]) * 0.125;
            g[4] += (v - g[4]) * 0.03;
            g[5] += (v.abs() - g[5]) * 0.06;
        }
        self.step += 1;
        let lr = self.lr / (1.0 + self.step as f32 * self.decay);
        let k = TRACK.max(1.0 / self.step as f32);
        for (m, o) in self.nets.iter_mut().zip(&self.out) {
            let e = r - o[0];
            let t = (NU + 1.0) / (libm::expf(2.0 * o[1]) * NU + e * e);
            m.learn(&self.x, &self.on, [(-e * t).clamp(-8.0, 8.0), 1.0 - e * e * t], lr, k);
        }
    }

    pub fn encode(&mut self, words: &[u32], z: &[f64], f: &[f32], grp: &[u32], ctx: &[u16]) -> (Vec<u8>, Vec<f32>) {
        let (k, m, q) = (self.k, self.md.sets(), self.ema.len());
        let mut c = Enc::new(words.len() * 3 + 16);
        let e = words
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                self.one(
                    &mut c,
                    z[i],
                    &f[i * k..(i + 1) * k],
                    &grp[i * q..(i + 1) * q],
                    &ctx[i * m..(i + 1) * m],
                    Some(w),
                )
                .1
            })
            .collect();
        (c.finish(), e)
    }

    pub fn decode(&mut self, b: &[u8], z: &[f64], f: &[f32], grp: &[u32], ctx: &[u16]) -> (Vec<u32>, Vec<f32>) {
        let (k, m, q) = (self.k, self.md.sets(), self.ema.len());
        let mut c = Dec::new(b);
        (0..z.len())
            .map(|i| {
                self.one(&mut c, z[i], &f[i * k..(i + 1) * k], &grp[i * q..(i + 1) * q], &ctx[i * m..(i + 1) * m], None)
            })
            .unzip()
    }
}

/// The same network for integers. `at` holds centre and unit of every value.
impl Net {
    fn one_int<C: crate::adaptive_coder::Coder>(
        &mut self,
        c: &mut C,
        at: &[f64; 3],
        f: &[f32],
        grp: &[u32],
        ctx: &[u16],
        v: Option<i64>,
    ) -> i64 {
        let [centre, unit, _] = *at;
        let (mu, ls) = self.predict(f, grp);
        let base = libm::rint(centre + mu as f64 * unit) as i64;
        let s = ls as f64 * 1.4426950408889634 + libm::log2(unit);
        let v = base + self.md.value(c, libm::rint(s * 256.0) as i32, ctx, v.map(|v| v - base));
        let r = ((v as f64 - centre) / unit).clamp(-60.0, 60.0) as f32;
        self.learn(r, r - mu, grp);
        v
    }

    pub fn encode_int(&mut self, v: &[i64], at: &[[f64; 3]], f: &[f32], grp: &[u32], ctx: &[u16]) -> Vec<u8> {
        let (k, m, q) = (self.k, self.md.sets(), self.ema.len());
        let mut c = Enc::new(v.len() * 3 + 16);
        for (i, &v) in v.iter().enumerate() {
            self.one_int(
                &mut c,
                &at[i],
                &f[i * k..(i + 1) * k],
                &grp[i * q..(i + 1) * q],
                &ctx[i * m..(i + 1) * m],
                Some(v),
            );
        }
        c.finish()
    }

    pub fn decode_int(&mut self, b: &[u8], at: &[[f64; 3]], f: &[f32], grp: &[u32], ctx: &[u16]) -> Vec<i64> {
        let (k, m, q) = (self.k, self.md.sets(), self.ema.len());
        let mut c = Dec::new(b);
        (0..at.len())
            .map(|i| {
                self.one_int(
                    &mut c,
                    &at[i],
                    &f[i * k..(i + 1) * k],
                    &grp[i * q..(i + 1) * q],
                    &ctx[i * m..(i + 1) * m],
                    None,
                )
            })
            .collect()
    }
}
