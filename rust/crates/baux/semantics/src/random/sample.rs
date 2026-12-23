//! Bounded candidate sampling and coordinate unit-cube transforms over
//! [`Prng`].

use rand::Rng;
use rand::distributions::{Bernoulli, Uniform};

use super::{Prng, u64_f53};

/// Sampling construction used to generate bounded candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CandidateRV {
    Sobol,
    #[default]
    Uniform,
    RAASP,
}

/// Convert flat coordinates from unit hypercube to bounds.
pub fn from_unit(x_unit: &[f64], bounds: &[[f64; 2]], n: usize, d: usize) -> Vec<f64> {
    let mut result = vec![0.0; n * d];
    for i in 0..n {
        for j in 0..d {
            let lower = bounds[j][0];
            let upper = bounds[j][1];
            result[i * d + j] = lower + x_unit[i * d + j] * (upper - lower);
        }
    }
    result
}

/// Convert flat coordinates to unit hypercube from bounds.
pub fn to_unit(x: &[f64], bounds: &[[f64; 2]], n: usize, d: usize) -> Vec<f64> {
    let mut result = vec![0.0; n * d];
    for i in 0..n {
        for j in 0..d {
            let lower = bounds[j][0];
            let upper = bounds[j][1];
            let range = upper - lower;
            if range > 0.0 {
                result[i * d + j] = (x[i * d + j] - lower) / range;
            } else {
                result[i * d + j] = 0.5;
            }
        }
    }
    result
}

/// Scramble shift vector generation for Sobol sequence.
pub fn sobol_shift(dim: usize, mut rng: Prng) -> (Vec<f64>, Prng) {
    let mut out = Vec::with_capacity(dim);
    for _ in 0..dim {
        let (next, bytes) = rng.next_bytes::<8>();
        rng = next;
        out.push(u64_f53(u64::from_le_bytes(bytes)));
    }
    (out, rng)
}

/// Coordinate shift scrambling modulo 1.0.
pub fn apply_shift(sample: &mut [f64], shift: &[f64]) {
    for (s, sh) in sample.iter_mut().zip(shift.iter()) {
        *s = (*s + *sh) % 1.0;
        if *s < 0.0 {
            *s += 1.0;
        }
    }
}

/// Generate uniformly random candidates over flat slice.
pub fn gen_uniform(
    lower: &[f64],
    upper: &[f64],
    num_candidates: usize,
    mut rng: Prng,
) -> (Vec<f64>, Prng) {
    let num_dim = lower.len();
    let mut candidates = vec![0.0; num_candidates * num_dim];
    for i in 0..num_candidates {
        for j in 0..num_dim {
            let dist = Uniform::new(lower[j], upper[j]);
            candidates[i * num_dim + j] = rng.0.sample(dist);
        }
    }
    (candidates, rng)
}

/// Generate masked Sobol candidates reproducing exact upstream logic.
pub fn sobol_masked(
    x_center: &[f64],
    lower: &[f64],
    upper: &[f64],
    num_candidates: usize,
    mut rng: Prng,
    sobol_samples: &[f64],
    num_pert: usize,
) -> Result<(Vec<f64>, Prng), String> {
    let num_dim = x_center.len();
    if num_dim == 0 {
        return Err("num_dim must be > 0".to_string());
    }
    let prob = (num_pert as f64 / num_dim as f64).min(1.0);
    let bern = Bernoulli::new(prob).map_err(|e| format!("binomial mask: {e}"))?;
    let mut candidates = vec![0.0; num_candidates * num_dim];
    for i in 0..num_candidates {
        for j in 0..num_dim {
            candidates[i * num_dim + j] = x_center[j];
        }
        let sample = &sobol_samples[i * num_dim..(i + 1) * num_dim];
        let mut k = (0..num_dim).filter(|_| rng.0.sample(bern)).count();
        if k == 0 {
            k = 1;
        }
        let mut dims: Vec<usize> = (0..num_dim).collect();
        for t in 0..k {
            let j = t + rng.0.gen_range(0..(num_dim - t));
            dims.swap(t, j);
            let d = dims[t];
            candidates[i * num_dim + d] = lower[d] + sample[d] * (upper[d] - lower[d]);
        }
    }
    Ok((candidates, rng))
}

/// Latin Hypercube Design (LHD) stratification with Fisher-Yates permutation.
pub fn gen_lhd(
    num_samples: usize,
    num_dim: usize,
    bounds: &[[f64; 2]],
    mut rng: Prng,
) -> (Vec<f64>, Prng) {
    let mut result = vec![0.0; num_samples * num_dim];
    for j in 0..num_dim {
        let lower = bounds[j][0];
        let upper = bounds[j][1];
        let range = upper - lower;

        let mut perm: Vec<usize> = (0..num_samples).collect();
        for i in (1..num_samples).rev() {
            let j_idx = rng.0.gen_range(0..=i);
            perm.swap(i, j_idx);
        }

        for i in 0..num_samples {
            let bin = perm[i];
            let bin_start = bin as f64 / num_samples as f64;
            let bin_end = (bin + 1) as f64 / num_samples as f64;
            let offset: f64 = rng.0.r#gen();
            let unit = bin_start + offset * (bin_end - bin_start);
            result[i * num_dim + j] = lower + unit * range;
        }
    }
    (result, rng)
}

fn raasp_dim(cdf: &[f64], r: f64, num_dim: usize) -> usize {
    let mut lo = 0usize;
    let mut hi = num_dim.saturating_sub(1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if r <= cdf[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Match ndarray 0.16.1's contiguous sum, including its rounding order.
/// The slice API has no strided or reversed views.
#[allow(clippy::chunks_exact_to_as_chunks)]
pub(super) fn length_sum(values: &[f64]) -> f64 {
    let mut lanes = [0.0; 8];
    let mut blocks = values.chunks_exact(8);
    for block in &mut blocks {
        for lane in 0..8 {
            lanes[lane] += block[lane];
        }
    }
    let mut total = 0.0;
    for lane in 0..4 {
        total += lanes[lane] + lanes[lane + 4];
    }
    for &value in blocks.remainder() {
        total += value;
    }
    total
}

/// RAASP candidate proposal generator over flat slice.
pub fn gen_raasp(
    x_center: &[f64],
    lengthscales: Option<&[f64]>,
    lower: &[f64],
    upper: &[f64],
    num_candidates: usize,
    mut rng: Prng,
    num_pert: usize,
) -> (Vec<f64>, Prng) {
    let num_dim = x_center.len();
    let num_pert = num_pert.max(1);

    let probs: Vec<f64> = match lengthscales {
        Some(ls) => {
            let ls_sum = length_sum(ls);
            if ls_sum > 0.0 {
                ls.iter().map(|&v| v / ls_sum).collect()
            } else {
                vec![1.0 / num_dim as f64; num_dim]
            }
        }
        None => vec![1.0 / num_dim as f64; num_dim],
    };

    let mut cdf = vec![0.0; num_dim];
    let mut c = 0.0;
    for j in 0..num_dim {
        c += probs[j];
        cdf[j] = c;
    }

    let mut candidates = vec![0.0; num_candidates * num_dim];
    for i in 0..num_candidates {
        for j in 0..num_dim {
            candidates[i * num_dim + j] = x_center[j];
        }
        for _ in 0..num_pert {
            let r: f64 = rng.0.r#gen();
            let dim_to_perturb = raasp_dim(&cdf, r, num_dim);
            let dist = Uniform::new(lower[dim_to_perturb], upper[dim_to_perturb]);
            candidates[i * num_dim + dim_to_perturb] = rng.0.sample(dist);
        }
    }
    (candidates, rng)
}
