//! Adaptive binary arithmetic coder for integer residuals with side information.
//!
//! The caller supplies a predicted scale for every value (log2, in 1/256 units)
//! and a few small context numbers. The magnitude is located by a binary search
//! over thresholds spaced an eighth of an octave apart, from 1/16 to 4096 times
//! that scale. Every
//! branch is one binary decision. Each context set keeps its own adaptive
//! probability for the branch, and an online logistic mixer combines them. The
//! position inside the final interval is close to uniform and is coded directly.
//!
//! Decoder and encoder run the same scalar f32 operations in the same order.
//! Rust neither fuses nor reorders them, and the tables come from the `libm`
//! crate, so the streams do not depend on the platform.

const LEAVES: usize = 128;
const NODES: usize = LEAVES + 4;
const TOP: u64 = 1 << 56;
const LOW: u64 = 1 << 48;

struct Tables {
    stretch: Vec<f32>,
    squash: Vec<f32>,
    pow2: Vec<u64>,
    rate: Vec<f32>,
}

impl Tables {
    fn new(limit: usize) -> Self {
        let stretch = (0..4096)
            .map(|i| {
                let p = (i as f64 + 0.5) / 4096.0;
                libm::log(p / (1.0 - p)) as f32
            })
            .collect();
        let squash = (0..=4096).map(|i| (1.0 / (1.0 + libm::exp(-(i as f64 - 2048.0) / 170.0))) as f32).collect();
        let pow2 = (0..256).map(|i| (libm::exp2(i as f64 / 256.0) * (1u64 << 52) as f64) as u64).collect();
        let rate = (0..=limit).map(|n| (1.0 / (n as f64 + 1.6)) as f32).collect();
        Tables { stretch, squash, pow2, rate }
    }

    /// floor(2^(x/256)), zero below one and saturated above 2^60.
    #[inline]
    fn threshold(&self, x: i32) -> u64 {
        if x < 0 {
            return 0;
        }
        let e = (x >> 8) as u32;
        if e >= 60 {
            return 1 << 60;
        }
        let m = self.pow2[(x & 255) as usize];
        if e >= 52 {
            m << (e - 52)
        } else {
            m >> (52 - e)
        }
    }
}

pub trait Coder {
    fn bit(&mut self, p1: u32, bit: Option<bool>) -> bool;
    fn uniform(&mut self, width: u64, v: Option<u64>) -> u64;
    /// Code one of the slots [lo, lo + size) that fill [0, total). The decoder
    /// gets a position inside the slot from `seek` and must then call `take`.
    fn seek(&mut self, total: u64, slot: Option<(u64, u64)>) -> u64;
    fn take(&mut self, lo: u64, size: u64);
}

pub struct Enc {
    low: u64,
    range: u64,
    cache: u8,
    pending: u64,
    first: bool,
    out: Vec<u8>,
}

impl Enc {
    pub fn new(cap: usize) -> Self {
        Enc { low: 0, range: TOP, cache: 0, pending: 0, first: true, out: Vec::with_capacity(cap) }
    }
    #[inline]
    fn shift(&mut self) {
        let carry = (self.low >> 56) as u8;
        let byte = ((self.low >> 48) & 255) as u8;
        if byte != 255 || carry != 0 {
            if !self.first {
                self.out.push(self.cache.wrapping_add(carry));
            }
            self.first = false;
            while self.pending > 0 {
                self.out.push(255u8.wrapping_add(carry));
                self.pending -= 1;
            }
            self.cache = byte;
        } else {
            self.pending += 1;
        }
        self.low = (self.low & (LOW - 1)) << 8;
    }
    #[inline]
    fn norm(&mut self) {
        while self.range < LOW {
            self.shift();
            self.range <<= 8;
        }
    }
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..8 {
            self.shift();
        }
        while self.out.last() == Some(&0) {
            self.out.pop();
        }
        self.out
    }
}

impl Coder for Enc {
    #[inline]
    fn bit(&mut self, p1: u32, bit: Option<bool>) -> bool {
        let b = bit.unwrap();
        let bound = (self.range >> 16) * p1 as u64;
        if b {
            self.range = bound;
        } else {
            self.low += bound;
            self.range -= bound;
        }
        self.norm();
        b
    }
    #[inline]
    fn uniform(&mut self, width: u64, v: Option<u64>) -> u64 {
        let v = v.unwrap();
        self.range /= width;
        self.low += self.range * v;
        self.norm();
        v
    }
    #[inline]
    fn seek(&mut self, total: u64, slot: Option<(u64, u64)>) -> u64 {
        let (lo, size) = slot.unwrap();
        self.range /= total;
        self.low += self.range * lo;
        self.range *= size;
        self.norm();
        lo
    }
    #[inline]
    fn take(&mut self, _: u64, _: u64) {}
}

pub struct Dec<'a> {
    code: u64,
    range: u64,
    src: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    pub fn new(src: &'a [u8]) -> Self {
        let mut d = Dec { code: 0, range: TOP, src, pos: 0 };
        for _ in 0..7 {
            d.code = (d.code << 8) | d.next();
        }
        d
    }
    #[inline]
    fn next(&mut self) -> u64 {
        let b = self.src.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b as u64
    }
    #[inline]
    fn norm(&mut self) {
        while self.range < LOW {
            self.code = (self.code << 8) | self.next();
            self.range <<= 8;
        }
    }
}

impl Coder for Dec<'_> {
    #[inline]
    fn bit(&mut self, p1: u32, _: Option<bool>) -> bool {
        let bound = (self.range >> 16) * p1 as u64;
        let b = self.code < bound;
        if b {
            self.range = bound;
        } else {
            self.code -= bound;
            self.range -= bound;
        }
        self.norm();
        b
    }
    #[inline]
    fn uniform(&mut self, width: u64, _: Option<u64>) -> u64 {
        self.range /= width;
        let v = (self.code / self.range).min(width - 1);
        self.code -= self.range * v;
        self.norm();
        v
    }
    #[inline]
    fn seek(&mut self, total: u64, _: Option<(u64, u64)>) -> u64 {
        self.range /= total;
        (self.code / self.range).min(total - 1)
    }
    #[inline]
    fn take(&mut self, lo: u64, size: u64) {
        self.code -= self.range * lo;
        self.range *= size;
        self.norm();
    }
}

#[derive(Clone, Copy)]
struct Cell {
    p: f32,
    n: u16,
}

pub struct Model {
    tab: Tables,
    limit: u16,
    m: usize,
    base: Vec<usize>,
    cells: Vec<Cell>,
    weights: Vec<f32>,
    seen: Vec<u32>,
}

impl Model {
    pub fn new(sizes: &[usize], limit: usize) -> Self {
        let m = sizes.len();
        let mut base = Vec::with_capacity(m);
        let mut tot = 0usize;
        for s in sizes {
            base.push(tot);
            tot += s * NODES;
        }
        Model {
            tab: Tables::new(limit),
            limit: limit as u16,
            m,
            base,
            cells: vec![Cell { p: 0.5, n: 0 }; tot],
            weights: vec![if m == 1 { 1.0 } else { 1.0 / m as f32 + 0.05 }; m * NODES],
            seen: vec![0; NODES],
        }
    }

    pub fn sets(&self) -> usize {
        self.m
    }

    #[inline]
    fn code<C: Coder>(&mut self, c: &mut C, ctx: &[u16], node: usize, bit: Option<bool>) -> bool {
        let m = self.m;
        let mut st = [0.0f32; 16];
        let mut idx = [0usize; 16];
        let mut dot = 0.0f32;
        for i in 0..m {
            let k = self.base[i] + ctx[i] as usize * NODES + node;
            idx[i] = k;
            let q = self.cells[k];
            // A fresh cell carries no evidence.
            st[i] = if q.n == 0 { 0.0 } else { self.tab.stretch[(q.p * 4096.0) as usize & 4095] };
            dot += st[i] * self.weights[node * m + i];
        }
        let x = dot.clamp(-12.0, 12.0) * 170.0 + 2048.0;
        let j = x as usize;
        let f = x - j as f32;
        let p = self.tab.squash[j] + (self.tab.squash[j + 1] - self.tab.squash[j]) * f;
        let p16 = ((p * 65536.0) as u32).clamp(24, 65536 - 24);
        let b = c.bit(p16, bit);
        let y = if b { 1.0f32 } else { 0.0 };
        let s = &mut self.seen[node];
        let lr = 0.002f32 + 0.02 / (1.0 + *s as f32 * 0.01);
        *s = s.saturating_add(1);
        let g = (y - p) * lr;
        for i in 0..m {
            self.weights[node * m + i] += g * st[i];
            let q = &mut self.cells[idx[i]];
            q.p += (y - q.p) * self.tab.rate[q.n as usize];
            q.p = q.p.clamp(0.0002, 0.9998);
            if q.n < self.limit {
                q.n += 1;
            }
        }
        b
    }

    pub fn value<C: Coder>(&mut self, c: &mut C, s: i32, ctx: &[u16], v: Option<i64>) -> i64 {
        let a = v.map(|x| x.unsigned_abs());
        let (mut lo, mut hi) = (0u64, 1u64 << 60);
        let mut node = 1usize;
        // Leaf k holds [T(k), T(k+1)) with T(0) = 0.
        while node < LEAVES {
            let depth = 63 - (node as u64).leading_zeros();
            let span = LEAVES >> depth;
            let first = (node << (7 - depth)) - LEAVES;
            let mid = first + span / 2;
            let t = self.tab.threshold(s + (mid as i32 - 32) * 32);
            let up = if t <= lo {
                true
            } else if t >= hi {
                false
            } else {
                self.code(c, ctx, node, a.map(|x| x >= t))
            };
            if up {
                lo = lo.max(t);
            } else {
                hi = hi.min(t);
            }
            node = node * 2 + up as usize;
        }
        if hi == 1 << 60 && lo > 0 {
            // Far outlier: code its octave above the last threshold first.
            let e = c.uniform(64, a.map(|x| 63 - (x / lo).leading_zeros() as u64));
            lo <<= e.min(60);
            hi = lo << 1;
        }
        let mut w = hi - lo;
        let mut r = 0u64;
        // Keep each division well inside the coder's precision.
        while w > 1 << 32 {
            let k = 1u64 << 24;
            let part = c.uniform(k, a.map(|x| (x - lo) & (k - 1)));
            let up = (w + k - 1) >> 24;
            let top = c.uniform(up, a.map(|x| (x - lo) >> 24));
            r = (top << 24) | part;
            w = 1;
        }
        if w > 1 {
            r = c.uniform(w, a.map(|x| x - lo));
        }
        let mag = lo + r;
        if mag == 0 {
            return 0;
        }
        let k = LEAVES + ((node - LEAVES) >> 5);
        let neg = self.code(c, ctx, k, v.map(|x| x < 0));
        if neg {
            (mag as i64).wrapping_neg()
        } else {
            mag as i64
        }
    }
}

fn sizes(ctx: &[u16], m: usize) -> Vec<usize> {
    let mut s = vec![0usize; m];
    for row in ctx.chunks_exact(m) {
        for (a, &b) in s.iter_mut().zip(row) {
            *a = (*a).max(b as usize + 1);
        }
    }
    s
}

pub fn encode(v: &[i64], s: &[i32], ctx: &[u16], m: usize, limit: usize) -> Result<Vec<u8>, String> {
    if v.iter().any(|x| x.unsigned_abs() >= 1 << 60) {
        return Err("residual too large".into());
    }
    let mut md = Model::new(&sizes(ctx, m), limit);
    let mut e = Enc::new(v.len() * 2 + 16);
    for (i, &x) in v.iter().enumerate() {
        md.value(&mut e, s[i], &ctx[i * m..(i + 1) * m], Some(x));
    }
    Ok(e.finish())
}

pub fn decode(b: &[u8], s: &[i32], ctx: &[u16], m: usize, limit: usize) -> Vec<i64> {
    let mut md = Model::new(&sizes(ctx, m), limit);
    let mut d = Dec::new(b);
    s.iter().enumerate().map(|(i, &s)| md.value(&mut d, s, &ctx[i * m..(i + 1) * m], None)).collect()
}
