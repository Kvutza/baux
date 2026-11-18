//! Index-pure `#![no_std]` pull-array (`DelayedPool`) for deterministic
//! stateless candidate evaluation across CPU SIMD, Apple Metal, and
//! `cuda-oxide`, parameterized over generic [`Real`] scalars (`f32` and `f64`).
//!
//! Zero `Vec`, zero `&mut RngCore`, and zero `&mut SobolEngine`: every
//! coordinate `(c, j)` is a pure function of `(Key, RoundPlan, c, j)`.

use super::key::Key;
use super::random::splitmix64;
use super::real::Real;
use super::target::{decode_half, encode_half};

#[path = "pool/sobol.rs"]
mod sobol;
pub use sobol::{
    base_dirs, eval_masked, eval_sobol, gray_code, joe_kuo, owen_scramble, owen_seed, sobol_dirs,
    sobol_raw, sobol_unit, sobol_word,
};

/// Domain-separation tag for per-candidate key derivation.
pub const TAG_CAND: u64 = 0x4341_4e44_5f4b_4559;
/// Domain-separation tag for forced RAASP perturbation coordinate.
pub const TAG_FORCED: u64 = 0x464f_5243_4544_5f44;
/// Domain-separation tag for Bernoulli coordinate perturbation mask.
pub const TAG_MASK: u64 = 0x5241_4153_504d_534b;
/// Domain-separation tag for coordinate value draw.
pub const TAG_VALUE: u64 = 0x5241_4153_5056_414c;
/// Domain-separation tag for Sobol Owen scramble seed.
pub const TAG_SOBOL: u64 = 0x534f_424f_4c4f_574e;
/// Domain-separation tag for Latin Hypercube Feistel permutation and jitter.
pub const TAG_LHD: u64 = 0x4c48_4453_5452_4154;
/// Domain-separation tag for isotropic/scaled noise draws.
pub const TAG_NOISE: u64 = 0x4e4f_4953_4544_5257;

/// Derive a deterministic per-candidate [`Key`] from a round [`Key`].
#[inline(always)]
pub const fn cand_key(key: Key, cand: usize) -> Key {
    key.fold(TAG_CAND).fold(cand as u64)
}

/// Deterministic forced-perturbation dimension in `0..dim` so every RAASP or
/// masked-Sobol candidate perturbs at least one coordinate.
#[inline(always)]
pub const fn forced_dim(key_c: Key, dim: usize) -> usize {
    key_c.fold(TAG_FORCED).bounded_idx(dim)
}

/// Stateless coordinate uniform hash in `[0, 1)` over [`Real`].
#[inline(always)]
pub fn hash_unit<T: Real>(key_c: Key, j: usize, tag: u64) -> T {
    key_c.fold(tag).fold(j as u64).uniform::<T>()
}

#[inline(always)]
pub(super) fn lerp_box<T: Real>(lo: T, hi: T, u: T) -> T {
    if hi > lo {
        (lo + u * (hi - lo)).clamp(lo, hi)
    } else {
        lo
    }
}

/// Return `true` iff coordinate `(c, j)` is perturbed under stateless RAASP.
#[inline(always)]
pub fn raasp_perturbs<T: Real>(key_c: Key, j: usize, dim: usize, prob: T) -> bool {
    dim > 0
        && (prob >= T::ONE
            || j == forced_dim(key_c, dim)
            || hash_unit::<T>(key_c, j, TAG_MASK) < prob)
}

/// Perturbation probability `clamp(num_pert / dim, 0, 1)` over [`Real`].
#[inline(always)]
pub fn raasp_prob<T: Real>(num_pert: usize, dim: usize) -> T {
    if dim == 0 {
        T::ZERO
    } else {
        (T::from_idx(num_pert.max(1)) / T::from_idx(dim)).min(T::ONE)
    }
}

/// Stateless RAASP pull evaluation at `(cand, j)`.
#[inline(always)]
pub fn eval_raasp<T: Real>(
    key: Key,
    center: &[T],
    lower: &[T],
    upper: &[T],
    num_pert: usize,
    cand: usize,
    j: usize,
) -> T {
    let dim = center.len();
    let key_c = cand_key(key, cand);
    let prob = raasp_prob::<T>(num_pert, dim);
    if raasp_perturbs(key_c, j, dim, prob) {
        lerp_box(lower[j], upper[j], hash_unit::<T>(key_c, j, TAG_VALUE))
    } else {
        center[j]
    }
}

/// Zero-allocation iterator yielding `(dim_idx, new_value)` for perturbed
/// coordinates of a single RAASP candidate.
#[derive(Clone, Copy, Debug)]
pub struct RaaspDeltas<'a, T: Real = f64> {
    key_c: Key,
    lower: &'a [T],
    upper: &'a [T],
    dim: usize,
    forced: usize,
    prob: T,
    cursor: usize,
}

impl<'a, T: Real> RaaspDeltas<'a, T> {
    #[inline(always)]
    pub fn new(key: Key, cand: usize, lower: &'a [T], upper: &'a [T], num_pert: usize) -> Self {
        let dim = lower.len().min(upper.len());
        let key_c = cand_key(key, cand);
        Self {
            key_c,
            lower,
            upper,
            dim,
            forced: forced_dim(key_c, dim),
            prob: raasp_prob::<T>(num_pert, dim),
            cursor: 0,
        }
    }
}

impl<T: Real> Iterator for RaaspDeltas<'_, T> {
    type Item = (usize, T);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.cursor < self.dim {
            let j = self.cursor;
            self.cursor += 1;
            if self.prob >= T::ONE
                || j == self.forced
                || hash_unit::<T>(self.key_c, j, TAG_MASK) < self.prob
            {
                let val = lerp_box(
                    self.lower[j],
                    self.upper[j],
                    hash_unit::<T>(self.key_c, j, TAG_VALUE),
                );
                return Some((j, val));
            }
        }
        None
    }
}

/// Pack perturbed `(index, value)` pairs for candidate `cand` into caller
/// slices. Returns `Some(k_pert)` when all perturbations fit in `out_idx`, or
/// `None` if `k_pert > out_idx.len()` (caller falls back to dense evaluation).
#[inline]
pub fn raasp_pack<T: Real>(
    key: Key,
    cand: usize,
    lower: &[T],
    upper: &[T],
    num_pert: usize,
    out_idx: &mut [usize],
    out_val: &mut [T],
) -> Option<usize> {
    let cap = out_idx.len().min(out_val.len());
    let mut k = 0usize;
    for (j, val) in RaaspDeltas::new(key, cand, lower, upper, num_pert) {
        if k >= cap {
            return None;
        }
        out_idx[k] = j;
        out_val[k] = val;
        k += 1;
    }
    Some(k)
}

/// Update squared weighted Euclidean distance from `base_dist = ||center -
/// target||_w^2` in `O(k_pert)` operations using packed sparse deltas.
#[inline]
pub fn sparse_dist<T: Real>(
    base_dist: T,
    center: &[T],
    target: &[T],
    weights: Option<&[T]>,
    pert_idx: &[usize],
    pert_val: &[T],
) -> T {
    let mut acc = base_dist;
    let k = pert_idx.len().min(pert_val.len());
    match weights {
        Some(w) => {
            for t in 0..k {
                let j = pert_idx[t];
                let d_new = pert_val[t] - target[j];
                let d_old = center[j] - target[j];
                acc += w[j] * (d_new * d_new - d_old * d_old);
            }
        }
        None => {
            for t in 0..k {
                let j = pert_idx[t];
                let d_new = pert_val[t] - target[j];
                let d_old = center[j] - target[j];
                acc += d_new * d_new - d_old * d_old;
            }
        }
    }
    acc.max(T::ZERO)
}

/// Stateless uniform pull evaluation in `[lower[j], upper[j]]`.
#[inline(always)]
pub fn eval_uniform<T: Real>(key: Key, lower: &[T], upper: &[T], cand: usize, j: usize) -> T {
    let u = hash_unit::<T>(cand_key(key, cand), j, TAG_VALUE);
    lerp_box(lower[j], upper[j], u)
}

/// Stateless Gaussian pull evaluation `center[j] + radius * scale[j] * z`.
#[inline(always)]
pub fn eval_gaussian<T: Real>(
    key: Key,
    center: &[T],
    scale: &[T],
    bounds: Option<(&[T], &[T])>,
    radius: T,
    cand: usize,
    j: usize,
) -> T {
    let z = cand_key(key, cand)
        .fold(TAG_NOISE)
        .fold(j as u64)
        .normal::<T>();
    let val = center[j] + radius * scale[j] * z;
    match bounds {
        Some((lo, hi)) => {
            if hi[j] > lo[j] {
                val.clamp(lo[j], hi[j])
            } else {
                lo[j]
            }
        }
        None => val,
    }
}

/// Stateless Rademacher pull evaluation `center[j] + radius * scale[j] * (±1)`.
#[inline(always)]
pub fn eval_rademacher<T: Real>(
    key: Key,
    center: &[T],
    scale: &[T],
    bounds: Option<(&[T], &[T])>,
    radius: T,
    cand: usize,
    j: usize,
) -> T {
    let sign = cand_key(key, cand)
        .fold(TAG_NOISE)
        .fold(j as u64)
        .rademacher::<T>();
    let val = center[j] + radius * scale[j] * sign;
    match bounds {
        Some((lo, hi)) => {
            if hi[j] > lo[j] {
                val.clamp(lo[j], hi[j])
            } else {
                lo[j]
            }
        }
        None => val,
    }
}

/// Cycle-walking unbalanced Feistel bijection on `0..num_samples`
/// (`#![no_std]`, zero allocation, `O(1)` expected work per coordinate).
#[inline]
pub const fn lhd_bin(key: Key, sample: usize, num_samples: usize, dim_idx: usize) -> usize {
    if num_samples <= 1 || sample >= num_samples {
        return 0;
    }
    let key_d = key.fold(TAG_LHD).fold(dim_idx as u64);
    let bits = (usize::BITS - (num_samples - 1).leading_zeros()) as usize;
    let a = bits / 2;
    let b = bits - a;
    let mask_a = (1usize << a) - 1;
    let mask_b = (1usize << b) - 1;
    let mut x = sample;
    loop {
        let mut u = x & mask_a;
        let mut v = (x >> a) & mask_b;
        u ^= (splitmix64(key_d.0 ^ (v as u64)) as usize) & mask_a;
        v ^= (splitmix64(key_d.1 ^ (u as u64)) as usize) & mask_b;
        u ^= (splitmix64(key_d.0.rotate_left(17) ^ (v as u64)) as usize) & mask_a;
        v ^= (splitmix64(key_d.1.rotate_left(29) ^ (u as u64)) as usize) & mask_b;
        x = u | (v << a);
        if x < num_samples {
            return x;
        }
    }
}

/// Stateless Latin Hypercube Design (`Lhd`) warmup pull evaluation.
#[inline]
pub fn eval_lhd<T: Real>(
    key: Key,
    lower: &[T],
    upper: &[T],
    num_samples: usize,
    sample: usize,
    j: usize,
) -> T {
    if num_samples == 0 {
        return lower[j];
    }
    let bin = lhd_bin(key, sample, num_samples, j);
    let jitter = hash_unit::<T>(cand_key(key, sample), j, TAG_LHD);
    let unit = (T::from_idx(bin) + jitter) / T::from_idx(num_samples);
    lerp_box(lower[j], upper[j], unit)
}

/// FP16-encoded LHD unit in `[0, 1]` for coordinate `j` of `sample`, nudged
/// by one FP16 ulp back into its bin when round-to-nearest encoding crosses
/// a stratum boundary (jitter within half an ulp below the boundary).
pub fn lhd_half(key: Key, sample: usize, num_samples: usize, j: usize) -> u16 {
    if num_samples == 0 {
        return encode_half(0.0);
    }
    let bin = lhd_bin(key, sample, num_samples, j);
    let jitter = hash_unit::<f32>(cand_key(key, sample), j, TAG_LHD);
    let unit = ((bin as f32 + jitter) / num_samples as f32).clamp(0.0, 1.0);
    let mut bits = encode_half(unit);
    let decoded = decode_half(bits);
    let lo = bin as f32 / num_samples as f32;
    let hi = (bin + 1) as f32 / num_samples as f32;
    if decoded >= hi && bits > 0 {
        bits -= 1;
    } else if decoded < lo {
        bits += 1;
    }
    bits
}

/// Index-pure `#![no_std]` candidate pull-array parameterized over [`Real`].
/// Evaluates any `(c, j)` coordinate on demand without allocating a
/// `(num_candidates, num_dim)` matrix.
#[derive(Clone, Copy, Debug)]
pub enum DelayedPool<'a, T: Real = f64> {
    Raasp {
        key: Key,
        center: &'a [T],
        lower: &'a [T],
        upper: &'a [T],
        num_candidates: usize,
        num_pert: usize,
    },
    Sobol {
        key: Key,
        lower: &'a [T],
        upper: &'a [T],
        dirs: &'a [[u32; 32]],
        base_idx: u32,
        num_candidates: usize,
        scramble: bool,
    },
    SobolMasked {
        key: Key,
        center: &'a [T],
        lower: &'a [T],
        upper: &'a [T],
        dirs: &'a [[u32; 32]],
        base_idx: u32,
        num_candidates: usize,
        num_pert: usize,
        scramble: bool,
    },
    Uniform {
        key: Key,
        lower: &'a [T],
        upper: &'a [T],
        num_candidates: usize,
    },
    Gaussian {
        key: Key,
        center: &'a [T],
        scale: &'a [T],
        bounds: Option<(&'a [T], &'a [T])>,
        radius: T,
        num_candidates: usize,
    },
    Rademacher {
        key: Key,
        center: &'a [T],
        scale: &'a [T],
        bounds: Option<(&'a [T], &'a [T])>,
        radius: T,
        num_candidates: usize,
    },
    Lhd {
        key: Key,
        lower: &'a [T],
        upper: &'a [T],
        num_candidates: usize,
    },
}

impl<'a, T: Real> DelayedPool<'a, T> {
    #[inline(always)]
    pub const fn num_candidates(&self) -> usize {
        match *self {
            Self::Raasp { num_candidates, .. }
            | Self::Sobol { num_candidates, .. }
            | Self::SobolMasked { num_candidates, .. }
            | Self::Uniform { num_candidates, .. }
            | Self::Gaussian { num_candidates, .. }
            | Self::Rademacher { num_candidates, .. }
            | Self::Lhd { num_candidates, .. } => num_candidates,
        }
    }

    #[inline(always)]
    pub const fn num_dim(&self) -> usize {
        match *self {
            Self::Raasp { center, .. }
            | Self::SobolMasked { center, .. }
            | Self::Gaussian { center, .. }
            | Self::Rademacher { center, .. } => center.len(),
            Self::Sobol { lower, .. } | Self::Uniform { lower, .. } | Self::Lhd { lower, .. } => {
                lower.len()
            }
        }
    }

    /// Axis-aligned `(lower, upper)` bounding box enclosing every candidate in
    /// this pool, when bounded.
    #[inline(always)]
    pub const fn box_bounds(&self) -> Option<(&'a [T], &'a [T])> {
        match *self {
            Self::Raasp { lower, upper, .. }
            | Self::Sobol { lower, upper, .. }
            | Self::SobolMasked { lower, upper, .. }
            | Self::Uniform { lower, upper, .. }
            | Self::Lhd { lower, upper, .. } => Some((lower, upper)),
            Self::Gaussian { bounds, .. } | Self::Rademacher { bounds, .. } => bounds,
        }
    }

    /// Evaluate coordinate `(cand, j)` deterministically in `O(1)`.
    #[inline(always)]
    pub fn eval(&self, cand: usize, j: usize) -> T {
        match *self {
            Self::Raasp {
                key,
                center,
                lower,
                upper,
                num_pert,
                ..
            } => eval_raasp(key, center, lower, upper, num_pert, cand, j),
            Self::Sobol {
                key,
                lower,
                upper,
                dirs,
                base_idx,
                scramble,
                ..
            } => eval_sobol(key, lower, upper, dirs, base_idx, scramble, cand, j),
            Self::SobolMasked {
                key,
                center,
                lower,
                upper,
                dirs,
                base_idx,
                num_pert,
                scramble,
                ..
            } => eval_masked(
                key, center, lower, upper, dirs, base_idx, num_pert, scramble, cand, j,
            ),
            Self::Uniform {
                key, lower, upper, ..
            } => eval_uniform(key, lower, upper, cand, j),
            Self::Gaussian {
                key,
                center,
                scale,
                bounds,
                radius,
                ..
            } => eval_gaussian(key, center, scale, bounds, radius, cand, j),
            Self::Rademacher {
                key,
                center,
                scale,
                bounds,
                radius,
                ..
            } => eval_rademacher(key, center, scale, bounds, radius, cand, j),
            Self::Lhd {
                key,
                lower,
                upper,
                num_candidates,
            } => eval_lhd(key, lower, upper, num_candidates, cand, j),
        }
    }

    /// Materialize a single candidate row `cand` into `out[..dim]`.
    #[inline]
    pub fn write_row(&self, cand: usize, out: &mut [T]) {
        let d = self.num_dim().min(out.len());
        for (j, slot) in out.iter_mut().enumerate().take(d) {
            *slot = self.eval(cand, j);
        }
    }

    /// Return sparse `(dim_idx, new_value)` iterator when `self` is
    /// `DelayedPool::Raasp`.
    #[inline]
    pub fn deltas(&self, cand: usize) -> Option<RaaspDeltas<'a, T>> {
        match *self {
            Self::Raasp {
                key,
                lower,
                upper,
                num_pert,
                ..
            } => Some(RaaspDeltas::new(key, cand, lower, upper, num_pert)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_samplers() {
        let key = Key::new(77);
        let center = [0.5_f64; 8];
        let lo = [0.2_f64; 8];
        let hi = [0.8_f64; 8];
        let pool = DelayedPool::Raasp {
            key,
            center: &center,
            lower: &lo,
            upper: &hi,
            num_candidates: 4,
            num_pert: 2,
        };
        let mut row = [0.0; 8];
        pool.write_row(0, &mut row);
        assert!(row.iter().all(|&v| (0.2..=0.8).contains(&v)));
        assert!(pool.deltas(0).unwrap().count() >= 1);

        let center32 = [0.5_f32; 8];
        let lo32 = [0.2_f32; 8];
        let hi32 = [0.8_f32; 8];
        let pool32 = DelayedPool::<f32>::Raasp {
            key,
            center: &center32,
            lower: &lo32,
            upper: &hi32,
            num_candidates: 4,
            num_pert: 2,
        };
        assert!((0.2..=0.8).contains(&pool32.eval(0, 0)));
    }

    #[test]
    fn lhd_strata() {
        for seed in [99_u64, 7, 12345] {
            let key = Key::new(seed);
            for n in [1_usize, 2, 3, 5, 8, 13, 16, 64] {
                for j in 0..4 {
                    let mut seen = [false; 64];
                    for s in 0..n {
                        let bin = lhd_bin(key, s, n, j);
                        let u = decode_half(lhd_half(key, s, n, j));
                        assert!(!seen[bin], "duplicate bin {bin} seed {seed} n {n} dim {j}");
                        seen[bin] = true;
                        let lo = bin as f32 / n as f32;
                        let hi = (bin + 1) as f32 / n as f32;
                        assert!(
                            u >= lo && u < hi,
                            "fp16 {u} outside bin [{lo}, {hi}) seed {seed} n {n} dim {j}"
                        );
                    }
                }
            }
        }
    }
}
