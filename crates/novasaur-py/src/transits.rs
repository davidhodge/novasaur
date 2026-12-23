//! Transit identifiers and charge injection counters.

use crate::sorting::par_argsort_i64;
use crate::support::run_with_threads;
use rayon::prelude::*;

const D4_BASE: [f64; 13] = [
    -0.365203857,
    0.0,
    0.0,
    0.0,
    -0.112533569,
    0.0,
    0.0,
    -0.456283569,
    -0.409408569,
    -0.385971069,
    -0.374252319,
    -0.368392944,
    -0.366668701,
];

const D4_SHIFT: [i32; 13] = [0, 0, 0, 0, -240, 0, 0, -183, -119, 9, 265, 777, -797];

const D4_DELAY: [[i32; 8]; 8] = [
    [318, 628, 938, 1248, 1558, 1868, 2178, 2494],
    [318, 627, 937, 1248, 1557, 1867, 2178, 2493],
    [318, 628, 938, 1248, 1558, 1868, 2178, 2493],
    [318, 628, 938, 1248, 1558, 1868, 2177, 2492],
    [318, 628, 938, 1248, 1558, 1868, 2178, 2494],
    [318, 628, 938, 1248, 1558, 1868, 2178, 2494],
    [318, 628, 938, 1247, 1558, 1868, 2178, 2494],
    [318, 628, 938, 1248, 1558, 1868, 2178, 2494],
];

const TDI_PERIOD_NS: f64 = 982800.01378;

pub fn encode_injection(
    t: &[i64],   // (n, 10)
    s: &[f32],   // (n, 10)
    g: &[i32],   // (n, 10)
    id_: &[i64], // (n,)
    d: &[f32],   // (n, 10)
    threads: usize,
) -> Result<Vec<u32>, String> {
    let n = id_.len();
    for &gv in g {
        if !(0..13).contains(&gv) {
            return Err(format!("encode_injection: gate index {gv} out of range 0..13"));
        }
    }
    for &dv in d {
        if (dv.to_bits() >> 31) != 0 {
            return Err("encode_injection: unexpected sign bit in distance array".to_string());
        }
    }

    let mut q = vec![0i32; n * 10];
    let mut r_arr = vec![0u32; n * 10];
    let mut raw = vec![0u8; n * 10];

    let init_row = |i: usize, q_row: &mut [i32], r_row: &mut [u32], raw_row: &mut [u8]| {
        let base = i * 10;
        let row_idx = ((id_[i] >> 12) & 7) as usize;
        let sh1 = D4_SHIFT[g[base + 1] as usize];
        let t1 = t[base + 1];
        let s1 = s[base + 1] as f64;
        for c in 0..10 {
            let gc = g[base + c] as usize;
            let off = (s[base + c] as f64) + D4_BASE[gc];
            let dv = d[base + c];
            let d_lt = dv < 2000.0f32;
            let d_use = (if d_lt { dv } else { 0.0f32 }) as f64;
            let mut qc = (d_use - off).round_ties_even() as i32;
            let recon_u = ((qc as f64 + off) as f32).to_bits();
            let diff_i = (dv.to_bits().wrapping_sub(recon_u)) as i32;
            let rc = ((diff_i << 1) ^ (diff_i >> 31)) as u32;
            let qm = qc.rem_euclid(2000);
            let q_canon = qm + if qm == 0 && off < 0.0 { 2000 } else { 0 };
            let is_raw = !(d_lt && rc < (1u32 << 20) && qc == q_canon);
            if is_raw {
                qc = 0;
            }
            q_row[c] = qc;
            r_row[c] = rc;
            raw_row[c] = if is_raw { 1 } else { 0 };
        }
        let q1 = q_row[1];
        for c in 2..10 {
            let dt = (t[base + c] - t1) as f64;
            let pred_f = ((dt / TDI_PERIOD_NS) + s1) - (s[base + c] as f64);
            let pred =
                pred_f.round_ties_even() as i32 + D4_DELAY[row_idx][c - 2] + D4_SHIFT[g[base + c] as usize] - sh1;
            q_row[c] -= pred + q1;
        }
    };

    if threads == 1 || n < 4096 {
        for i in 0..n {
            init_row(i, &mut q[i * 10..(i + 1) * 10], &mut r_arr[i * 10..(i + 1) * 10], &mut raw[i * 10..(i + 1) * 10]);
        }
    } else {
        run_with_threads(threads, || {
            q.par_chunks_mut(10).zip(r_arr.par_chunks_mut(10)).zip(raw.par_chunks_mut(10)).enumerate().for_each(
                |(i, ((qr, rr), rawr))| {
                    init_row(i, qr, rr, rawr);
                },
            );
        });
    }

    let mut o_tuples: Vec<(i64, i64, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        if raw[i * 10 + 1] == 0 {
            let row_i = (id_[i] >> 12) & 7;
            o_tuples.push((row_i, t[i * 10 + 1], i));
        }
    }
    if threads == 1 || o_tuples.len() < 8192 {
        o_tuples.sort_unstable();
    } else {
        run_with_threads(threads, || {
            o_tuples.par_sort_unstable();
        });
    }

    let mut prev_qs = 0i64;
    for (k, &(_, _, i_cur)) in o_tuples.iter().enumerate() {
        let first_k = if k == 0 {
            0i64
        } else {
            let i_prev = o_tuples[k - 1].2;
            let dt = (t[i_cur * 10 + 1] - t[i_prev * 10 + 1]) as f64;
            let ds = (s[i_cur * 10 + 1] as f64) - (s[i_prev * 10 + 1] as f64);
            (dt / TDI_PERIOD_NS - ds).round_ties_even() as i64
        };
        let sh1 = D4_SHIFT[g[i_cur * 10 + 1] as usize];
        let cur_qs = (q[i_cur * 10 + 1] - sh1) as i64;
        let diff_qs = cur_qs - prev_qs - first_k;
        prev_qs = cur_qs;
        q[i_cur * 10 + 1] = diff_qs.rem_euclid(2000) as i32;
    }

    let mut out = vec![0u32; n * 10];
    for idx in 0..(n * 10) {
        if raw[idx] != 0 {
            out[idx] = d[idx].to_bits() | 0x8000_0000u32;
        } else {
            let qs = (q[idx] + 1000).rem_euclid(2000) - 1000;
            let zz_q = ((qs << 1) ^ (qs >> 31)) as u32;
            out[idx] = (zz_q << 20) + r_arr[idx];
        }
    }
    Ok(out)
}

pub fn decode_injection(
    t: &[i64],   // (n, 10)
    s: &[f32],   // (n, 10)
    g: &[i32],   // (n, 10)
    id_: &[i64], // (n,)
    d: &[u32],   // (n, 10)
    threads: usize,
) -> Result<Vec<f32>, String> {
    let n = id_.len();
    for &gv in g {
        if !(0..13).contains(&gv) {
            return Err(format!("decode_injection: gate index {gv} out of range 0..13"));
        }
    }

    let mut q = vec![0i32; n * 10];
    let mut r_arr = vec![0u32; n * 10];
    let mut raw = vec![0u8; n * 10];

    let mut o_tuples: Vec<(i64, i64, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let base = i * 10;
        for c in 0..10 {
            let dv = d[base + c];
            let is_raw = dv >= 0x8000_0000u32;
            raw[base + c] = if is_raw { 1 } else { 0 };
            r_arr[base + c] = dv & ((1u32 << 20) - 1);
            if is_raw {
                q[base + c] = 0;
            } else {
                let qu = (dv >> 20) & 2047;
                q[base + c] = ((qu >> 1) as i32) ^ (-((qu & 1) as i32));
            }
        }
        if raw[base + 1] == 0 {
            let row_i = (id_[i] >> 12) & 7;
            o_tuples.push((row_i, t[base + 1], i));
        }
    }

    if threads == 1 || o_tuples.len() < 8192 {
        o_tuples.sort_unstable();
    } else {
        run_with_threads(threads, || {
            o_tuples.par_sort_unstable();
        });
    }

    let mut acc = 0i64;
    for (k, &(_, _, i_cur)) in o_tuples.iter().enumerate() {
        let first_k = if k == 0 {
            0i64
        } else {
            let i_prev = o_tuples[k - 1].2;
            let dt = (t[i_cur * 10 + 1] - t[i_prev * 10 + 1]) as f64;
            let ds = (s[i_cur * 10 + 1] as f64) - (s[i_prev * 10 + 1] as f64);
            (dt / TDI_PERIOD_NS - ds).round_ties_even() as i64
        };
        acc = acc.wrapping_add(q[i_cur * 10 + 1] as i64).wrapping_add(first_k);
        let sh1 = D4_SHIFT[g[i_cur * 10 + 1] as usize] as i64;
        q[i_cur * 10 + 1] = acc.wrapping_add(sh1).rem_euclid(2000) as i32;
    }

    let mut out = vec![0.0f32; n * 10];
    let finish_row = |i: usize, q_row: &mut [i32], out_row: &mut [f32]| {
        let base = i * 10;
        let row_idx = ((id_[i] >> 12) & 7) as usize;
        let sh1 = D4_SHIFT[g[base + 1] as usize];
        let t1 = t[base + 1];
        let s1 = s[base + 1] as f64;
        let q1 = q_row[1];
        for c in 2..10 {
            let dt = (t[base + c] - t1) as f64;
            let pred_f = ((dt / TDI_PERIOD_NS) + s1) - (s[base + c] as f64);
            let pred =
                pred_f.round_ties_even() as i32 + D4_DELAY[row_idx][c - 2] + D4_SHIFT[g[base + c] as usize] - sh1;
            q_row[c] += pred + q1;
        }
        for c in 0..10 {
            if raw[base + c] != 0 {
                out_row[c] = f32::from_bits(d[base + c] & 0x7FFF_FFFFu32);
            } else {
                let off = (s[base + c] as f64) + D4_BASE[g[base + c] as usize];
                let mut qc = q_row[c].rem_euclid(2000);
                if qc == 0 && off < 0.0 {
                    qc += 2000;
                }
                let base_u = ((qc as f64 + off) as f32).to_bits();
                let rc = r_arr[base + c];
                let ur = ((rc >> 1) as i32) ^ (-((rc & 1) as i32));
                out_row[c] = f32::from_bits(base_u.wrapping_add(ur as u32));
            }
        }
    };

    if threads == 1 || n < 4096 {
        for i in 0..n {
            finish_row(i, &mut q[i * 10..(i + 1) * 10], &mut out[i * 10..(i + 1) * 10]);
        }
    } else {
        run_with_threads(threads, || {
            q.par_chunks_mut(10).zip(out.par_chunks_mut(10)).enumerate().for_each(|(i, (qr, or))| {
                finish_row(i, qr, or);
            });
        });
    }
    Ok(out)
}

const TRANSIT4_GATE_HIGH: [i64; 13] = [0, 0, 0, 0, -10748, 0, 0, -10478, -10169, -9555, -8326, -5868, -3823];

#[inline]
fn transit_id_base(
    t: &[i64],      // (n, 10)
    mu: &[f32],     // (n, 10)
    gates: &[i32],  // (n, 10)
    z_full: &[f64], // (n,)
    threads: usize,
) -> Result<(Vec<i64>, Vec<i64>), String> {
    let n = z_full.len();
    let mut base = vec![0i64; n];
    let mut t1_col = vec![0i64; n];
    for i in 0..n {
        let g1 = gates[i * 10 + 1];
        if !(0..13).contains(&g1) {
            return Err(format!("transit4: gate {g1} out of range 0..13"));
        }
        let t0 = t[i * 10];
        let t1 = t[i * 10 + 1];
        t1_col[i] = t1;
        let f = (t1 - t0) < 8_000_000_000;
        let f_num = if f { 1.0 } else { 0.0 };
        let row = (4.0 + (f_num - 0.5) * 1.23 - z_full[i] / 0.099).round_ties_even() as i64 + if f { 8 } else { 0 };
        let high = (((t1 as f64) * 0.639999991 - 77239861200000000.0) as i64 >> 17) + TRANSIT4_GATE_HIGH[g1 as usize];
        base[i] = (high << 17) + (row << 12) + (mu[i * 10 + 1] as i64) - 1;
    }
    let o = par_argsort_i64(&t1_col, threads);
    Ok((base, o))
}

pub fn encode_transit_ids(
    t: &[i64],
    mu: &[f32],
    gates: &[i32],
    z_full: &[f64],
    x: &[i64],
    threads: usize,
) -> Result<Vec<u64>, String> {
    let (base, o) = transit_id_base(t, mu, gates, z_full, threads)?;
    let n = base.len();
    let mut out = Vec::with_capacity(n);
    let mut prev_h = 0i64;
    for &idx_i64 in &o {
        let i = idx_i64 as usize;
        let diff = x[i].wrapping_sub(base[i]);
        if (diff & 4095) > 1 || (diff & 4095) < 0 {
            return Err(format!("encode_transit_ids: low 12 bits out of range: {}", diff & 4095));
        }
        let rowerr = ((diff + 65536) & 131071) - 65536;
        let dr = rowerr >> 12;
        let cur_h = (diff + 65536) >> 17;
        let dh = cur_h - prev_h;
        prev_h = cur_h;
        if dh.abs() >= (1i64 << 54) {
            return Err("encode_transit_ids: |dh| >= 2^54".to_string());
        }
        let zz_dh = ((dh << 1) ^ (dh >> 63)) as u64;
        let zz_dr = ((dr << 1) ^ (dr >> 63)) as u64;
        let w = (zz_dh << 8) | (zz_dr << 1) | ((diff & 1) as u64);
        out.push(w);
    }
    Ok(out)
}

pub fn decode_transit_ids(
    t: &[i64],
    mu: &[f32],
    gates: &[i32],
    z_full: &[f64],
    x: &[u64],
    threads: usize,
) -> Result<Vec<i64>, String> {
    let (mut base, o) = transit_id_base(t, mu, gates, z_full, threads)?;
    if x.len() != base.len() {
        return Err("decode_transit_ids: length mismatch".to_string());
    }
    let mut acc_dh = 0i64;
    for (k, &idx_i64) in o.iter().enumerate() {
        let w = x[k];
        let dh_u = w >> 8;
        let dr_u = (w >> 1) & 127;
        let dh = ((dh_u >> 1) as i64) ^ (-((dh_u & 1) as i64));
        let dr = ((dr_u >> 1) as i64) ^ (-((dr_u & 1) as i64));
        acc_dh = acc_dh.wrapping_add(dh);
        let diff = (acc_dh << 17) + (dr << 12) + ((w & 1) as i64);
        base[idx_i64 as usize] = base[idx_i64 as usize].wrapping_add(diff);
    }
    Ok(base)
}
