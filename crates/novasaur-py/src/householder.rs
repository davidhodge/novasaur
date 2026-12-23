//! Column-scaled Householder least squares with a fixed order of operations.

const LANES: usize = 8;

/// Sum of products over eight interleaved lanes, added in a fixed order.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0f64; LANES];
    let (ca, cb) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..LANES {
            s[i] += x[i] * y[i];
        }
    }
    for (i, (x, y)) in ra.iter().zip(rb).enumerate() {
        s[i] += x * y;
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}

/// `a` holds `n` columns of length `m` one after another. Columns of zeros get a zero solution.
pub fn solve(a: &mut [f64], b: &mut [f64], n: usize, m: usize) -> Vec<f64> {
    let mut scale = vec![0.0; n];
    for k in 0..n {
        let c = &mut a[k * m..(k + 1) * m];
        let s = dot(c, c).sqrt();
        if s > 0.0 {
            scale[k] = 1.0 / s;
            c.iter_mut().for_each(|x| *x /= s);
        }
    }
    let mut diag = vec![0.0; n];
    for k in 0..n {
        let (head, tail) = a.split_at_mut((k + 1) * m);
        let v = &mut head[k * m + k..];
        let norm = dot(v, v).sqrt();
        if norm < 1e-14 {
            // A dependent or empty column takes no part in the solution.
            continue;
        }
        let r = if v[0] > 0.0 { -norm } else { norm };
        v[0] -= r;
        diag[k] = r;
        let h = 1.0 / (r * v[0]);
        for c in tail.chunks_exact_mut(m).map(|c| &mut c[k..]).chain(std::iter::once(&mut b[k..])) {
            let f = dot(v, c) * h;
            for (x, &y) in c.iter_mut().zip(v.iter()) {
                *x += f * y;
            }
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        if diag[k] == 0.0 {
            continue;
        }
        let mut s = b[k];
        for j in k + 1..n {
            s -= a[j * m + k] * x[j];
        }
        x[k] = s / diag[k];
    }
    x.iter().zip(&scale).map(|(x, s)| x * s).collect()
}
