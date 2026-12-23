use crate::ans::Symbol;
use crate::bits;
use crate::compression_intermediates::BinCompressionInfo;
use crate::constants::{Bitlen, Weight};
use crate::data_types::Latent;
use crate::histograms::HistogramBin;
use crate::metadata::Bin;

// vec of [start_bin_idx, end_bin_idx], inclusive
type Partitioning = Vec<(usize, usize)>;

const SINGLE_BIN_SPEEDUP_WORTH_IN_BITS_PER_NUM: f32 = 0.1;
const TRIVIAL_OFFSET_SPEEDUP_WORTH_IN_BITS_PER_NUM: f32 = 0.1;

/// Fast approximate base-2 logarithm for **positive, finite, non-denormal** `x`.
/// Inspired by `log2_raw` from the `fast-math` crate by Huon Wilson.
/// Altered for continuity and smaller absolute error. See #287 for details.
#[inline]
fn log2_approx(x: f32) -> f32 {
  const Z: f32 = 0.674; // cutoff for local approximation in [z, 2z]
  const SIGNIF_MASK: u32 = 0x7FFFFF;
  const Z_SIGNIF: u32 = Z.to_bits() & SIGNIF_MASK;
  const B: f32 = 2.0 / Z;
  const C: f32 = -B / (6.0 * Z);
  const A: f32 = -B - C;

  debug_assert!(
    x.is_normal() && x > 0.0,
    "log2_approx called with non-normal or non-positive value: {x}"
  );

  let bits = x.to_bits();
  let exp = bits >> 23;
  let signif = bits & SIGNIF_MASK;

  let high_bit = (signif > Z_SIGNIF) as u32;
  let log_int = exp + high_bit - 127;

  let exp = 0x7F ^ high_bit;
  let bits = (exp << 23) | signif;
  let normalized = f32::from_bits(bits);
  log_int as f32 + A + normalized * (B + C * normalized)
}

// using f32 instead of f64 because the .log2() is faster
fn bin_cost<L: Latent>(
  bin_meta_cost: f32,
  lower: L,
  upper: L,
  count: Weight,
  total_count_log2: f32,
) -> f32 {
  let count = count as f32;
  let ans_cost = total_count_log2 - log2_approx(count);
  let offset_cost = bits::bits_to_encode_offset(upper - lower) as f32;
  bin_meta_cost + (ans_cost + offset_cost) * count
}

fn calc_trivial_offset_partitioning<L: Latent>(
  bin_meta_cost: f32,
  total_count_log2: f32,
  bins: &[HistogramBin<L>],
) -> Option<(Partitioning, f32)> {
  if bins.iter().any(|bin| bin.lower != bin.upper) {
    return None;
  }

  let partitioning: Vec<_> = (0..bins.len()).map(|i| (i, i)).collect();
  let cost = bins
    .iter()
    .map(|bin| {
      bin_cost(
        bin_meta_cost,
        bin.lower,
        bin.upper,
        bin.count as Weight,
        total_count_log2,
      )
    })
    .sum();
  Some((partitioning, cost))
}

fn rewind_best_partitioning(best_js: &[usize], n_bins: usize) -> Partitioning {
  let mut best_partitioning = Vec::new();
  let mut i = n_bins - 1;
  loop {
    let j = best_js[i];
    best_partitioning.push((j, i));
    if j > 0 {
      i = j - 1;
    } else {
      break;
    }
  }
  best_partitioning.reverse();
  best_partitioning
}

// Candidate start bins are examined in blocks of this many. A block fills two
// AVX-512, four AVX2 or eight NEON registers.
const BLOCK: usize = 32;
// Bound on |log2_approx(x) - log2(x)|. The largest error over all mantissas is
// 0.0075972; `test_log2_approx_error` checks every one.
const LOG2_APPROX_ERROR: f32 = 0.0077;
// Bound on the relative rounding error of the few f32 operations in a cost.
const COST_ROUNDING: f32 = 4e-6;
const LOG2_E: f32 = std::f32::consts::LOG2_E;

// `log2_approx` without its debug assertion, in a form that vectorizes.
#[inline(always)]
fn log2_approx_simd(x: f32) -> f32 {
  const Z: f32 = 0.674;
  const SIGNIF_MASK: u32 = 0x7FFFFF;
  const Z_SIGNIF: u32 = Z.to_bits() & SIGNIF_MASK;
  const B: f32 = 2.0 / Z;
  const C: f32 = -B / (6.0 * Z);
  const A: f32 = -B - C;
  let bits = x.to_bits();
  let signif = bits & SIGNIF_MASK;
  let high_bit = (signif as i32 > Z_SIGNIF as i32) as u32;
  let log_int = (bits >> 23).wrapping_add(high_bit).wrapping_sub(127);
  let normalized = f32::from_bits((0x7F ^ high_bit) << 23 | signif);
  log_int as i32 as f32 + A + normalized * (B + C * normalized)
}

// The f32 expression of `best_costs[j] + bin_cost(..)`, operation by operation.
// Counts stay below 2^24, so the conversion through i32 is exact.
#[inline(always)]
fn total_cost(
  best_cost_j: f32,
  count: u32,
  offset_bits: f32,
  bin_meta_cost: f32,
  total_count_log2: f32,
) -> f32 {
  let count = count as i32 as f32;
  let ans_cost = total_count_log2 - log2_approx_simd(count);
  best_cost_j + (bin_meta_cost + (ans_cost + offset_bits) * count)
}

#[inline(always)]
fn min_f32(a: f32, b: f32) -> f32 {
  if a < b {
    a
  } else {
    b
  }
}

// What we know about a full block of start bins j, for skipping it.
//
// With r the last j of the block and x_j = c_count[r] - c_count[j], the cost of
// a bin from j to i is
//   best[j] + meta + g(c_r + x_j),   g(c) = c * (total_log2 - log2(c) + offset)
// where c_r is the count from r to i. g is concave, so it lies above the line
// through g(c_r) with the slope of g at the far end of the block. This gives
//   cost >= best[r] + meta + g(c_r) + min_j(best[j] - best[r] + slope * x_j).
// The minimum never falls as the slope rises, so a value computed for a lower
// slope remains a valid bound and serves many i.
struct Blocks {
  last_best: Vec<f32>,
  last_c_count: Vec<u32>,
  x_max: Vec<f32>,
  offset_bits: Vec<f32>, // of j = r, the least in the block
  slope: Vec<f32>,       // the slope for which `min_shift` was computed
  min_shift: Vec<f32>,
  bound: Vec<f32>,
  wanted_slope: Vec<f32>,
}

// Fills the best cost for every prefix of bins and the start of its last bin.
// The result equals a scan of j = i, i - 1, .., 0 which replaces its best only
// on a strictly smaller cost.
//
// `best_costs` and `c_counts` are padded to a whole number of blocks. Entries
// of `best_costs` that are not known yet are NaN, and a NaN never wins.
#[inline(always)]
fn solve_partitioning<L: Latent>(
  lowers: &[L],
  uppers: &[L],
  c_counts: &[u32],
  best_costs: &mut [f32],
  best_js: &mut Vec<usize>,
  bin_meta_cost: f32,
  total_count_log2: f32,
) {
  let n = lowers.len();
  let n_blocks = n.div_ceil(BLOCK);
  assert!(c_counts.len() >= n_blocks * BLOCK && best_costs.len() >= n_blocks * BLOCK);
  // starts[k] is the smallest j with uppers[i] - lowers[j] < 2^k. Bins are
  // sorted and disjoint, so these only move right as i grows.
  let mut starts = vec![0_usize; L::BITS as usize + 1];
  let mut blocks = Blocks {
    last_best: vec![0.0; n_blocks],
    last_c_count: vec![0; n_blocks],
    x_max: vec![0.0; n_blocks],
    offset_bits: vec![0.0; n_blocks],
    slope: vec![f32::INFINITY; n_blocks],
    min_shift: vec![0.0; n_blocks],
    bound: vec![0.0; n_blocks],
    wanted_slope: vec![0.0; n_blocks],
  };
  let mut prev_best_j = 0;

  for i in 0..n {
    let upper = uppers[i];
    let c_count_i = c_counts[i + 1];

    let mut hi = i + 1;
    let mut max_k = 0;
    for (k, start) in starts.iter_mut().enumerate() {
      let mut lo = *start;
      while lo < hi && bits::bits_to_encode_offset(upper - lowers[lo]) as usize > k {
        lo += 1;
        if lo % BLOCK == 0 {
          let b = lo / BLOCK - 1;
          blocks.offset_bits[b] = blocks.offset_bits[b].max((k + 1) as f32);
        }
      }
      *start = lo;
      hi = hi.min(lo);
      max_k = k;
      if hi == 0 {
        break;
      }
    }

    let n_full = (i + 1) / BLOCK;
    if n_full * BLOCK == i + 1 && n_full > 0 {
      let b = n_full - 1;
      blocks.last_best[b] = best_costs[i];
      blocks.last_c_count[b] = c_counts[i];
      blocks.x_max[b] = (c_counts[i] - c_counts[b * BLOCK]) as i32 as f32;
    }

    // An actual cost, hence an upper limit for the winner.
    let limit = total_cost(
      best_costs[prev_best_j],
      c_count_i - c_counts[prev_best_j],
      bits::bits_to_encode_offset(upper - lowers[prev_best_j]) as f32,
      bin_meta_cost,
      total_count_log2,
    );

    let mut any_stale = false;
    {
      let last_best = &blocks.last_best[..n_full];
      let last_c_count = &blocks.last_c_count[..n_full];
      let x_max = &blocks.x_max[..n_full];
      let offset_bits = &blocks.offset_bits[..n_full];
      let slope = &blocks.slope[..n_full];
      let min_shift = &blocks.min_shift[..n_full];
      let bound = &mut blocks.bound[..n_full];
      let wanted_slope = &mut blocks.wanted_slope[..n_full];
      let mut stale = 0_u32;
      for b in 0..n_full {
        let count = (c_count_i - last_c_count[b]) as i32 as f32;
        let far = count + x_max[b];
        let bits = total_count_log2 + offset_bits[b];
        let near_cost = (bits - log2_approx_simd(count)) * count;
        let wanted = bits - log2_approx_simd(far) - (LOG2_E + 2.0 * LOG2_APPROX_ERROR);
        let base = last_best[b] + bin_meta_cost + near_cost;
        let margin = 2.0 * LOG2_APPROX_ERROR * far
          + COST_ROUNDING * (base + bits.abs() * far + min_shift[b].abs());
        bound[b] = base + min_shift[b] - margin;
        wanted_slope[b] = wanted;
        stale |= ((wanted < slope[b]) as u32) | ((wanted > slope[b] + 0.5) as u32);
      }
      any_stale |= stale != 0;
    }
    if any_stale {
      for b in 0..n_full {
        let wanted = blocks.wanted_slope[b];
        if wanted < blocks.slope[b] || wanted > blocks.slope[b] + 0.5 {
          let slope = wanted - 0.125;
          let r = b * BLOCK + BLOCK - 1;
          let cs: &[u32; BLOCK] = c_counts[b * BLOCK..][..BLOCK].try_into().unwrap();
          let bs: &[f32; BLOCK] = best_costs[b * BLOCK..][..BLOCK].try_into().unwrap();
          let mut lanes = [0.0_f32; 8];
          for q in 0..BLOCK / 8 {
            for k in 0..8 {
              let x = (cs[BLOCK - 1] - cs[q * 8 + k]) as i32 as f32;
              lanes[k] = min_f32((bs[q * 8 + k] - bs[BLOCK - 1]) + slope * x, lanes[k]);
            }
          }
          let shift = lanes.into_iter().fold(0.0, min_f32);
          blocks.slope[b] = slope;
          blocks.min_shift[b] = shift;
          let count = (c_count_i - c_counts[r]) as i32 as f32;
          let far = count + blocks.x_max[b];
          let bits = total_count_log2 + blocks.offset_bits[b];
          let near_cost = (bits - log2_approx_simd(count)) * count;
          let base = blocks.last_best[b] + bin_meta_cost + near_cost;
          let margin = 2.0 * LOG2_APPROX_ERROR * far
            + COST_ROUNDING * (base + bits.abs() * far + shift.abs());
          blocks.bound[b] = base + shift - margin;
        }
      }
    }

    let mut best_cost = f32::MAX;
    let mut best_j = usize::MAX;
    let mut k = 0;
    for b in (0..(i + 1).div_ceil(BLOCK)).rev() {
      if b < n_full && blocks.bound[b] > min_f32(limit, best_cost) {
        continue;
      }
      let block_start = b * BLOCK;
      let mut offset_bits = [0.0_f32; BLOCK];
      let mut end = BLOCK;
      // the first width whose range of j reaches below the end of the block
      while k < max_k && starts[k] >= (block_start + BLOCK).min(i + 1) {
        k += 1;
      }
      loop {
        let lo = starts[k].max(block_start) - block_start;
        offset_bits[lo..end].fill(k as f32);
        end = lo;
        if lo == 0 {
          break;
        }
        k += 1;
      }
      let cs: &[u32; BLOCK] = c_counts[block_start..][..BLOCK].try_into().unwrap();
      let bs: &[f32; BLOCK] = best_costs[block_start..][..BLOCK].try_into().unwrap();
      let mut costs = [0.0_f32; BLOCK];
      for j in 0..BLOCK {
        costs[j] = total_cost(
          bs[j],
          c_count_i.wrapping_sub(cs[j]),
          offset_bits[j],
          bin_meta_cost,
          total_count_log2,
        );
      }
      let mut lanes = [f32::MAX; 8];
      for q in 0..BLOCK / 8 {
        for j in 0..8 {
          lanes[j] = min_f32(costs[q * 8 + j], lanes[j]);
        }
      }
      let block_min = lanes.into_iter().fold(f32::MAX, min_f32);
      if block_min < best_cost {
        best_cost = block_min;
        best_j = block_start + costs.iter().rposition(|&x| x == block_min).unwrap();
      }
    }

    best_costs[i + 1] = best_cost;
    best_js.push(best_j);
    prev_best_j = best_j;
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn solve_partitioning_avx2<L: Latent>(
  lowers: &[L],
  uppers: &[L],
  c_counts: &[u32],
  best_costs: &mut [f32],
  best_js: &mut Vec<usize>,
  bin_meta_cost: f32,
  total_count_log2: f32,
) {
  solve_partitioning(
    lowers,
    uppers,
    c_counts,
    best_costs,
    best_js,
    bin_meta_cost,
    total_count_log2,
  )
}

// Combines consecutive unoptimized bins and returns a vec of (j, i) where
// j and i are the inclusive indices of a group of bins to combine together.
// This algorithm is exactly optimal, assuming our cost estimates (measured in
// total bit size) are correct.
fn choose_optimized_partitioning<L: Latent>(
  bins: &[HistogramBin<L>],
  ans_size_log: Bitlen,
) -> Partitioning {
  let mut c = 0;
  let mut c_counts = Vec::with_capacity(bins.len() + 1);
  c_counts.push(0_u32);
  for bin in bins {
    c += bin.count as u32;
    c_counts.push(c);
  }
  let padded_len = (bins.len() + 1).next_multiple_of(BLOCK);
  c_counts.resize(padded_len, 0);
  let mut best_costs = vec![f32::NAN; padded_len];
  best_costs[0] = 0.0;
  let total_count = c;
  let lowers = bins.iter().map(|bin| bin.lower).collect::<Vec<_>>();
  let uppers = bins.iter().map(|bin| bin.upper).collect::<Vec<_>>();
  let total_count_log2 = log2_approx(c as f32);

  let mut best_js = Vec::with_capacity(bins.len());

  let bin_meta_cost = Bin::<L>::exact_bit_size(ans_size_log) as f32;

  #[cfg(target_arch = "x86_64")]
  let done = if is_x86_feature_detected!("avx2")
    && is_x86_feature_detected!("bmi1")
    && is_x86_feature_detected!("bmi2")
    && is_x86_feature_detected!("lzcnt")
  {
    unsafe {
      solve_partitioning_avx2(
        &lowers,
        &uppers,
        &c_counts,
        &mut best_costs,
        &mut best_js,
        bin_meta_cost,
        total_count_log2,
      )
    };
    true
  } else {
    false
  };
  #[cfg(not(target_arch = "x86_64"))]
  let done = false;
  if !done {
    solve_partitioning(
      &lowers,
      &uppers,
      &c_counts,
      &mut best_costs,
      &mut best_js,
      bin_meta_cost,
      total_count_log2,
    );
  }
  let best_cost = best_costs[bins.len()];

  let single_bin_partitioning = vec![(0_usize, bins.len() - 1)];
  let single_bin_cost = bin_cost(
    bin_meta_cost,
    lowers[0],
    uppers[bins.len() - 1],
    total_count,
    total_count_log2,
  );
  if single_bin_cost < best_cost + SINGLE_BIN_SPEEDUP_WORTH_IN_BITS_PER_NUM * total_count as f32 {
    return single_bin_partitioning;
  }

  if let Some((trivial_offset_partitioning, trivial_offset_cost)) =
    calc_trivial_offset_partitioning(bin_meta_cost, total_count_log2, bins)
  {
    if trivial_offset_cost
      < best_cost + TRIVIAL_OFFSET_SPEEDUP_WORTH_IN_BITS_PER_NUM * total_count as f32
    {
      return trivial_offset_partitioning;
    }
  }

  rewind_best_partitioning(&best_js, bins.len())
}

pub fn optimize_bins<L: Latent>(
  bins: &[HistogramBin<L>],
  ans_size_log: Bitlen,
) -> Vec<BinCompressionInfo<L>> {
  let partitioning = choose_optimized_partitioning(bins, ans_size_log);
  let mut res = Vec::with_capacity(partitioning.len());
  for (symbol, &(j, i)) in partitioning.iter().enumerate() {
    let count: usize = bins.iter().take(i + 1).skip(j).map(|bin| bin.count).sum();
    let optimized_bin = BinCompressionInfo {
      weight: count as Weight,
      lower: bins[j].lower,
      upper: bins[i].upper,
      symbol: symbol as Symbol,
      offset_bits: bits::bits_to_encode_offset(bins[i].upper - bins[j].lower),
    };
    res.push(optimized_bin);
  }
  res
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::compression_intermediates::BinCompressionInfo;
  use crate::histograms::HistogramBin;

  fn make_bin(count: usize, lower: u32, upper: u32) -> HistogramBin<u32> {
    HistogramBin {
      count,
      lower,
      upper,
    }
  }

  // The scalar search of pco 1.1.0, kept as the reference for the faster one.
  fn reference_partitioning<L: Latent>(bins: &[HistogramBin<L>], meta: f32, log2: f32) -> Vec<usize> {
    let mut cum = vec![(0_u32, 0.0_f32)];
    let mut c = 0;
    let mut best_js = vec![];
    for i in 0..bins.len() {
      c += bins[i].count as u32;
      let (mut best_cost, mut best_j) = (f32::MAX, usize::MAX);
      for j in (0..i + 1).rev() {
        let cost = cum[j].1 + bin_cost::<L>(meta, bins[j].lower, bins[i].upper, c - cum[j].0, log2);
        if cost < best_cost {
          best_cost = cost;
          best_j = j;
        }
      }
      cum.push((c, best_cost));
      best_js.push(best_j);
    }
    best_js
  }

  fn check_search<L: Latent>(bins: &[HistogramBin<L>]) {
    let n = bins.len();
    let mut c_counts = vec![0_u32];
    for bin in bins {
      c_counts.push(c_counts.last().unwrap() + bin.count as u32);
    }
    let log2 = log2_approx(c_counts[n] as f32);
    c_counts.resize((n + 1).next_multiple_of(BLOCK), 0);
    let lowers = bins.iter().map(|b| b.lower).collect::<Vec<_>>();
    let uppers = bins.iter().map(|b| b.upper).collect::<Vec<_>>();
    for meta in [1.0, 27.0, 90.0] {
      let mut costs = vec![f32::NAN; c_counts.len()];
      costs[0] = 0.0;
      let mut found = vec![];
      solve_partitioning(&lowers, &uppers, &c_counts, &mut costs, &mut found, meta, log2);
      assert_eq!(found, reference_partitioning(bins, meta, log2));
    }
  }

  #[test]
  fn test_block_search_matches_scalar_search() {
    use rand_xoshiro::rand_core::{RngCore, SeedableRng};
    let mut rng = rand_xoshiro::Xoroshiro128PlusPlus::seed_from_u64(7);
    for case in 0..240_u64 {
      let n = [1, 2, 31, 32, 33, 64, 200, 1000][case as usize % 8];
      let spread = 1 + case / 8;
      let mut x = 0_u64;
      let mut bins = vec![];
      for i in 0..n {
        // flat, peaked, sparse and constant-width shapes, with some single values
        let gap = match case % 5 {
          0 => 1 + rng.next_u64() % spread,
          1 => 1 + ((i as i64 - n as i64 / 2).unsigned_abs() * spread) / 7,
          2 => 1 + (rng.next_u64() >> (rng.next_u64() % 40 + 14)) % (1 << 40),
          3 => 1,
          _ => 1 + rng.next_u64() % 3,
        };
        let lower = x + gap;
        let width = if rng.next_u64() % 3 == 0 { 0 } else { gap / 2 };
        let count = 1 + (rng.next_u64() % (1 + spread * (case % 3))) as usize;
        bins.push(HistogramBin { count, lower, upper: lower + width });
        x = lower + width;
      }
      check_search(&bins);
      if x < u32::MAX as u64 {
        let narrow = bins
          .iter()
          .map(|b| HistogramBin { count: b.count, lower: b.lower as u32, upper: b.upper as u32 })
          .collect::<Vec<_>>();
        check_search(&narrow);
      }
    }
  }

  #[test]
  fn test_log2_approx_error() {
    for mantissa in 0..1_u32 << 23 {
      let x = f32::from_bits(0x3f80_0000 | mantissa);
      assert_eq!(log2_approx(x), log2_approx_simd(x));
      assert!((log2_approx(x) as f64 - (x as f64).log2()).abs() < LOG2_APPROX_ERROR as f64 - 1e-4);
    }
  }

  #[test]
  fn test_bin_optimization() {
    let infos = vec![
      make_bin(100, 1, 16),  // far enough from the others to stay independent
      make_bin(100, 33, 48), // same density as next bin, gets combined
      make_bin(100, 49, 64),
      make_bin(100, 65, 74), // same density as next bin (but different from previous ones)
      make_bin(50, 75, 79),
    ];
    let optimized = optimize_bins(&infos, 10);
    assert_eq!(
      optimized,
      vec![
        BinCompressionInfo {
          weight: 100,
          lower: 1,
          upper: 16,
          offset_bits: 4,
          symbol: 0,
        },
        BinCompressionInfo {
          weight: 200,
          lower: 33,
          upper: 64,
          offset_bits: 5,
          symbol: 1,
        },
        BinCompressionInfo {
          weight: 150,
          lower: 65,
          upper: 79,
          offset_bits: 4,
          symbol: 2,
        },
      ]
    )
  }

  #[test]
  fn test_bin_optimization_enveloped() {
    // here the 2nd bin would be covered by previous bin (which takes 8 offset
    // bits), but it's disadvantageous to combine them because the 2nd bin has
    // so much higher density
    let infos = vec![make_bin(1000, 0, 150), make_bin(1000, 200, 200)];
    let optimized = optimize_bins(&infos, 10);
    assert_eq!(
      optimized,
      vec![
        BinCompressionInfo {
          weight: 1000,
          lower: 0,
          upper: 150,
          offset_bits: 8,
          symbol: 0,
        },
        BinCompressionInfo {
          weight: 1000,
          lower: 200,
          upper: 200,
          offset_bits: 0,
          symbol: 1,
        },
      ]
    )
  }

  #[test]
  fn test_log2_approx() {
    // should be exact at powers of 2
    for exp in 0..32 {
      let approx = log2_approx((1_u32 << exp) as f32);
      assert_eq!(approx, exp as f32, "{} {}", exp, approx);
    }

    const MAX_ERROR: f32 = 0.0076;
    let mut prev_approx_log2 = -f32::INFINITY;
    for i in 1..=100 {
      let x = i as f32;
      let log2_exact = x.log2();
      let log2_approx_value = log2_approx(x);
      let error = (log2_exact - log2_approx_value).abs();

      assert!(
        log2_approx_value >= prev_approx_log2,
        "log2_approx({}) = {}, expected >= {}, error: {}",
        x,
        log2_approx_value,
        prev_approx_log2,
        error
      );

      assert!(
        error < MAX_ERROR,
        "log2_approx({}) = {}, expected {}, error: {}",
        x,
        log2_approx_value,
        log2_exact,
        error
      );

      prev_approx_log2 = log2_approx_value;
    }
  }
}
