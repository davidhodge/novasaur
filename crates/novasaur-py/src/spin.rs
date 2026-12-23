//! Encoder-only robust fit of the along-scan field angle of every passage.
//!
//! One passage has a cubic B-spline in time (the attitude correction), a
//! quadratic across-scan calibration for each detector cell and a few smooth
//! terms shared by all stars. The normal equations are block-arrow shaped: the
//! 3x3 cell blocks are eliminated first and the rest is a small dense system.
//! The packet stores quantized results, so this code may use any arithmetic.

use rayon::prelude::*;

pub struct Data<'a> {
    pub ptr: &'a [i64],
    pub y: &'a [f64],
    /// Prior weight, for example zero for values the model must not follow.
    pub base: &'a [f64],
    pub knot: &'a [i32],
    pub frac: &'a [f64],
    pub cell: &'a [i32],
    pub x: &'a [f64],
    /// Residuals of the previous fit, which set the first weights.
    pub prior: &'a [f64],
    pub row: &'a [i32],
    /// Smooth terms of every row, fitted separately for the two fields of view.
    pub smooth: &'a [f64],
    pub side: &'a [u8],
    pub m: usize,
    pub nknot: &'a [i64],
    pub ncell: &'a [i64],
}

fn spline(u: f64) -> [f64; 4] {
    let v = 1.0 - u;
    [v * v * v / 6.0, ((3.0 * u - 6.0) * u * u + 4.0) / 6.0, ((3.0 * v - 6.0) * v * v + 4.0) / 6.0, u * u * u / 6.0]
}

fn median_abs(e: &[f64], base: &[f64]) -> f64 {
    let mut a: Vec<f64> = e.iter().zip(base).filter(|(_, b)| **b > 0.0).map(|(x, _)| x.abs()).collect();
    if a.is_empty() {
        return 1.0;
    }
    let k = a.len() / 2;
    *a.select_nth_unstable_by(k, f64::total_cmp).1
}

/// In-place Cholesky solve of a symmetric system stored as a full matrix.
fn solve(a: &mut [f64], b: &mut [f64], n: usize) {
    for j in 0..n {
        let (head, tail) = a.split_at_mut(j * n);
        let rj = &mut tail[..n];
        for i in 0..j {
            let ri = &head[i * n..(i + 1) * n];
            let f = ri[j];
            if f != 0.0 {
                for (x, y) in rj[j..].iter_mut().zip(&ri[j..]) {
                    *x -= f * y;
                }
            }
        }
        let d = rj[j].max(1e-12).sqrt();
        for x in &mut rj[j..] {
            *x /= d;
        }
    }
    for i in 0..n {
        b[i] /= a[i * n + i];
        let f = b[i];
        for j in i + 1..n {
            b[j] -= f * a[i * n + j];
        }
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in i + 1..n {
            s -= a[i * n + j] * b[j];
        }
        b[i] = s / a[i * n + i];
    }
}

type Fit = (Vec<f64>, Vec<f64>, Vec<f64>);

fn passage(d: &Data, v: usize, its: usize, bend: f64, start: f64) -> Fit {
    let (lo, hi) = (d.ptr[v] as usize, d.ptr[v + 1] as usize);
    let (nk, nc, m) = (d.nknot[v] as usize, d.ncell[v] as usize, d.m);
    let q = nk + 2 * m;
    let y = &d.y[lo..hi];
    let base = &d.base[lo..hi];
    let mut e = d.prior[lo..hi].to_vec();
    let mut p = vec![0.0; q];
    let mut c = vec![0.0; 3 * nc];
    let mut scale = start;
    for _ in 0..its {
        let mut g = vec![0.0; q * q];
        let mut r = vec![0.0; q];
        let mut cc = vec![[0.0f64; 6]; nc];
        let mut cr = vec![[0.0f64; 3]; nc];
        let mut cb = vec![0.0; nc * 3 * q];
        let mut ix: Vec<(usize, f64)> = Vec::with_capacity(4 + m);
        for (h, i) in (lo..hi).enumerate() {
            if base[h] <= 0.0 {
                continue;
            }
            let z = e[h] / (3.0 * scale);
            let w = base[h] / (1.0 + z * z);
            ix.clear();
            for (k, b) in spline(d.frac[i]).into_iter().enumerate() {
                ix.push((d.knot[i] as usize + k, b));
            }
            let (r0, s0) = (d.row[i] as usize, d.side[d.row[i] as usize] as usize * m);
            for k in 0..m {
                let b = d.smooth[r0 * m + k];
                if b != 0.0 {
                    ix.push((nk + s0 + k, b));
                }
            }
            for (k, &(a, xa)) in ix.iter().enumerate() {
                let f = w * xa;
                r[a] += f * y[h];
                let row = &mut g[a * q..(a + 1) * q];
                for &(b, xb) in &ix[k..] {
                    row[b] += f * xb;
                }
            }
            let (j, x) = (d.cell[i] as usize, d.x[i]);
            let f = [1.0, x, x * x];
            let s = &mut cc[j];
            let mut o = 0;
            for a in 0..3 {
                cr[j][a] += w * f[a] * y[h];
                for b in a..3 {
                    s[o] += w * f[a] * f[b];
                    o += 1;
                }
                let row = &mut cb[(j * 3 + a) * q..(j * 3 + a + 1) * q];
                for &(b, xb) in &ix {
                    row[b] += w * f[a] * xb;
                }
            }
        }
        for k in 0..nk {
            g[k * q + k] += 1e-4;
        }
        for k in nk..q {
            g[k * q + k] += 1e-5;
        }
        for k in 0..nk.saturating_sub(2) {
            let t = [(k, 1.0), (k + 1, -2.0), (k + 2, 1.0)];
            for (a, &(i, u)) in t.iter().enumerate() {
                for &(j, w) in &t[a..] {
                    g[i * q + j] += bend * u * w;
                }
            }
        }
        // Eliminate the calibration cells.
        let mut inv = vec![[0.0f64; 9]; nc];
        let mut tmp = vec![0.0; 3 * q];
        for j in 0..nc {
            let s = &cc[j];
            let (a, b, c0, e0, f, i0) = (s[0] + 1e-2, s[1], s[2], s[3] + 2e-2, s[4], s[5] + 5e-2);
            let det = a * (e0 * i0 - f * f) - b * (b * i0 - f * c0) + c0 * (b * f - e0 * c0);
            let n = [
                (e0 * i0 - f * f) / det,
                (c0 * f - b * i0) / det,
                (b * f - c0 * e0) / det,
                (c0 * f - b * i0) / det,
                (a * i0 - c0 * c0) / det,
                (b * c0 - a * f) / det,
                (b * f - c0 * e0) / det,
                (b * c0 - a * f) / det,
                (a * e0 - b * b) / det,
            ];
            inv[j] = n;
            let block = &cb[j * 3 * q..(j * 3 + 3) * q];
            for u in 0..3 {
                for k in 0..q {
                    tmp[u * q + k] =
                        n[u * 3] * block[k] + n[u * 3 + 1] * block[q + k] + n[u * 3 + 2] * block[2 * q + k];
                }
            }
            for u in 0..3 {
                for k in 0..q {
                    let f = block[u * q + k];
                    if f == 0.0 {
                        continue;
                    }
                    let row = &mut g[k * q..(k + 1) * q];
                    for (t, z) in row[k..].iter_mut().zip(&tmp[u * q + k..(u + 1) * q]) {
                        *t -= f * z;
                    }
                }
                for k in 0..q {
                    r[k] -= tmp[u * q + k] * cr[j][u];
                }
            }
        }
        solve(&mut g, &mut r, q);
        p = r;
        for j in 0..nc {
            let mut t = cr[j];
            for u in 0..3 {
                let row = &cb[(j * 3 + u) * q..(j * 3 + u + 1) * q];
                t[u] -= row.iter().zip(&p).map(|(a, b)| a * b).sum::<f64>();
            }
            for u in 0..3 {
                c[j * 3 + u] = (0..3).map(|k| inv[j][u * 3 + k] * t[k]).sum();
            }
        }
        for (h, i) in (lo..hi).enumerate() {
            let mut s = y[h];
            for (k, b) in spline(d.frac[i]).into_iter().enumerate() {
                s -= b * p[d.knot[i] as usize + k];
            }
            let (r0, s0) = (d.row[i] as usize, d.side[d.row[i] as usize] as usize * m);
            for k in 0..m {
                s -= d.smooth[r0 * m + k] * p[nk + s0 + k];
            }
            let (j, x) = (d.cell[i] as usize * 3, d.x[i]);
            e[h] = s - (c[j] + x * (c[j + 1] + x * c[j + 2]));
        }
        scale = (1.48 * median_abs(&e, base)).max(1e-3);
    }
    let tail = p.split_off(nk);
    (p, c, tail)
}

/// Knots, cell coefficients (three per cell) and smooth coefficients of all passages.
pub fn fit(d: &Data, its: usize, bend: f64, start: f64, threads: usize) -> Fit {
    let n = d.ptr.len() - 1;
    let run = || (0..n).into_par_iter().map(|v| passage(d, v, its, bend, start)).collect::<Vec<_>>();
    let all = match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
        Ok(pool) => pool.install(run),
        Err(_) => run(),
    };
    let mut out: Fit = Default::default();
    for (a, b, c) in all {
        out.0.extend(a);
        out.1.extend(b);
        out.2.extend(c);
    }
    out
}
