//! Shared streaming prefix selection for precision-weighted neighbours.
//! The distance coefficient is a fitted bias proxy, not a certified Lipschitz
//! constant. No covariance matrix or gradient estimate is constructed.
//!
//! Non-Euclidean local-scale dissimilarities and certified ANN bounds draw on:
//! - Classical Poincare upper half-space isometric invariant (Poincare, *Acta
//!   Math.* 1:1-62, 1882; Beardon, *The Geometry of Discrete Groups*, Springer
//!   GTM 91, 1983, sec. 7.2, Theorem 7.2.1; Cannon, Floyd, Kenyon, and Parry,
//!   *Hyperbolic Geometry*, MSRI Publ. 31, 1997; Nickel and Kiela, *Poincare
//!   Embeddings for Learning Hierarchical Representations*, NeurIPS 2017,
//!   `arXiv:1705.08039`).
//! - Zelnik-Manor and Perona (2004), *Self-Tuning Spectral Clustering*, NeurIPS
//!   17, pp. 1601-1608 (conformal local-scale normalization where `scale_a,
//!   scale_b` are Euclidean `k`-NN radii `sigma_i = sqrt(d_k^2)` so `sq_dist /
//!   (scale_a * scale_b)` is dimensionless).
//! - Local-scale transport dissimilarity combining geometric-mean scale-damped
//!   squared distance `sq_dist / sqrt(scale_a * scale_b)` with 1D radial scale
//!   transport `(scale_a - scale_b)^2`, motivated by isotropic Gaussian `W_2^2`
//!   radial transport in Givens and Shortt (*Michigan Math. J.* 31(2):231-240,
//!   1984) and Gelbrich (*Math. Nachr.* 147:185-203, 1990); dividing `sq_dist`
//!   by `sqrt(scale_a * scale_b)` makes it a non-metric dissimilarity rather
//!   than exact `W_2^2` or entropic optimal transport.

/// Resident observation capacity, shared by host state and device scratch.
pub const MAX_HISTORY: usize = 128;
#[cfg(cabi_parity)]
#[path = "real.rs"]
pub mod real;
#[cfg(not(cabi_parity))]
pub use super::real::Real;
#[cfg(cabi_parity)]
pub use real::Real;

#[path = "neighbor/certify.rs"]
mod certify;
#[path = "neighbor/query.rs"]
pub mod query;
#[path = "neighbor/scale.rs"]
mod scale;
#[path = "neighbor/simd.rs"]
pub mod simd;
pub(super) use certify::rank_pool;
pub use certify::{
    MetricBound, PoolBound, certify_metric, certify_topk, is_certified, refine_bound, refine_metric,
};
pub use query::Posterior;
pub use scale::{RadiiTable, ScaleTable, characteristic_distance, local_scales};
pub use simd::{
    MetricKind, ard_dist, certify_const, eval_metric, refine_const, simd_dot, simd_l2, simd_scaled,
};

/// Posterior variance law for precision-weighted neighbor estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, core::marker::ConstParamTy)]
pub enum UncertaintyLaw {
    /// Inverse total precision `1 / sum(w_i)` plus precision-weighted
    /// observation noise.
    #[default]
    InversePrecision,
    /// Exact linear-estimator noise variance `sum(w_i^2 * sigma_i^2) /
    /// sum(w_i)^2` plus geometric bias.
    BiasVariance,
    /// Pure geometric distance bias `epistemic * sum(w_i * d_i^2) / sum(w_i)`.
    Geometric,
}

impl UncertaintyLaw {
    #[inline(always)]
    pub const fn code(self) -> u32 {
        match self {
            Self::InversePrecision => 0,
            Self::BiasVariance => 1,
            Self::Geometric => 2,
        }
    }

    #[inline(always)]
    pub const fn from_code(code: u32) -> Self {
        match code {
            1 => Self::BiasVariance,
            2 => Self::Geometric,
            _ => Self::InversePrecision,
        }
    }
}

/// Zero-allocation `#![no_std]` streaming top-`k` smallest `(distance, index)`
/// accumulator with deterministic ascending-index tie-breaking over [`Real`].
#[derive(Clone, Copy, Debug)]
pub struct TopK<T: Real = f64, const CAP: usize = MAX_HISTORY> {
    items: [(T, u32); CAP],
    len: usize,
    cap: usize,
}

impl<T: Real, const CAP: usize> Default for TopK<T, CAP> {
    fn default() -> Self {
        Self::new(CAP)
    }
}

impl<T: Real, const CAP: usize> TopK<T, CAP> {
    #[inline(always)]
    pub const fn new(k: usize) -> Self {
        let cap = if k <= CAP { k } else { CAP };
        Self {
            items: [(T::INFINITY, u32::MAX); CAP],
            len: 0,
            cap,
        }
    }

    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[(T, u32)] {
        &self.items[..self.len]
    }

    #[inline(always)]
    pub fn cutoff(&self) -> T {
        if self.len < self.cap || self.cap == 0 {
            T::INFINITY
        } else {
            self.items[self.len - 1].0
        }
    }

    /// Insert `(dist, index)` if finite, non-negative, and strictly better than
    /// the current `k`-th worst entry under `(dist, index)` lexicographic
    /// order.
    #[inline]
    #[must_use]
    pub fn push(mut self, dist: T, index: u32) -> Self {
        if self.cap == 0 || !dist.is_finite() || dist < T::ZERO {
            return self;
        }
        if self.len == self.cap {
            let worst = self.items[self.len - 1];
            if dist > worst.0 || (dist == worst.0 && index >= worst.1) {
                return self;
            }
        }
        let mut pos = if self.len < self.cap {
            let p = self.len;
            self.len += 1;
            p
        } else {
            self.len - 1
        };
        while pos > 0 {
            let prev = self.items[pos - 1];
            if dist < prev.0 || (dist == prev.0 && index < prev.1) {
                self.items[pos] = prev;
                pos -= 1;
            } else {
                break;
            }
        }
        self.items[pos] = (dist, index);
        self
    }

    /// Merge another [`TopK`] tile summary into `self`.
    #[inline]
    pub fn merge(mut self, other: &Self) -> Self {
        for &(dist, idx) in other.as_slice() {
            self = self.push(dist, idx);
        }
        self
    }
}

/// Convert ARD metric weights `w_j` into geometric-mean-normalized trust-region
/// side multipliers in `out_sides` (`#![no_std]`, zero allocation).
pub fn ard_sides<T: Real>(weights: &[T], out_sides: &mut [T]) {
    let n = weights.len().min(out_sides.len());
    if n == 0 {
        return;
    }
    let mut sum_inv = T::ZERO;
    for j in 0..n {
        let w = if weights[j].is_finite() {
            weights[j].max(T::VAR_FLOOR)
        } else {
            T::ONE
        };
        let inv = T::ONE / w;
        out_sides[j] = inv;
        sum_inv += inv;
    }
    let denom = T::from_idx(n);
    let mean = sum_inv / denom;
    if !mean.is_finite() || mean <= T::ZERO {
        out_sides[..n].fill(T::ONE);
        return;
    }
    let mut log_sum = T::ZERO;
    for slot in out_sides.iter_mut().take(n) {
        *slot /= mean;
        log_sum += slot.max(T::VAR_FLOOR).ln();
    }
    let geo = (log_sum / denom).exp();
    if !geo.is_finite() || geo <= T::ZERO {
        out_sides[..n].fill(T::ONE);
        return;
    }
    for slot in out_sides.iter_mut().take(n) {
        *slot /= geo;
    }
}

/// Compute clamped unit-cube TuRBO trust-region bounds `[out_lo, out_hi]`
/// around `center` with scalar `length` and optional anisotropic `sides`
/// (`#![no_std]`).
#[inline]
pub fn region_bounds<T: Real>(
    center: &[T],
    length: T,
    sides: Option<&[T]>,
    out_lo: &mut [T],
    out_hi: &mut [T],
) {
    let dim = center.len().min(out_lo.len()).min(out_hi.len());
    for j in 0..dim {
        let mult = sides.and_then(|s| s.get(j)).copied().unwrap_or(T::ONE);
        let half = T::HALF * length * mult;
        out_lo[j] = (center[j] - half).clamp(T::ZERO, T::ONE);
        out_hi[j] = (center[j] + half).clamp(T::ZERO, T::ONE);
    }
}

/// Pairwise local-scale dissimilarity transformation applied to stored and
/// queried rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(not(cabi_parity), derive(deser::Serialize, deser::Deserialize))]
#[cfg_attr(
    not(cabi_parity),
    deser(
        tag = "kind",
        rename_all = "kebab-case",
        rename_all_fields = "kebab-case"
    )
)]
pub enum Dissimilarity {
    #[default]
    Euclidean,
    Conformal {
        local_k: usize,
    },
    Hyperbolic {
        local_k: usize,
    },
    #[cfg_attr(not(cabi_parity), deser(alias = "scale-transport"))]
    Wasserstein {
        local_k: usize,
    },
}

/// Compatibility alias; non-Euclidean variants are symmetric dissimilarities
/// and do not satisfy the triangle inequality.
pub type DistanceMetric = Dissimilarity;

impl Dissimilarity {
    #[inline(always)]
    pub const fn kind(self) -> MetricKind {
        MetricKind::from_metric(self)
    }

    #[inline(always)]
    pub const fn code(self) -> u32 {
        self.kind().code()
    }

    #[inline(always)]
    pub const fn scale_k(self) -> usize {
        match self {
            Self::Euclidean => 1,
            Self::Conformal { local_k }
            | Self::Hyperbolic { local_k }
            | Self::Wasserstein { local_k } => local_k,
        }
    }
}

/// Append until full, then replace the oldest observation other than the
/// incumbent. Slots retain their order: Thompson draws follow identities,
/// not the current slot number. Parameter storage must use the same slot.
pub fn retention(identities: &[i64], incumbent: i64) -> Result<usize, &'static str> {
    if identities.len() > MAX_HISTORY {
        return Err("observation history exceeds its capacity");
    }
    if identities.len() < MAX_HISTORY {
        return Ok(identities.len());
    }
    identities
        .iter()
        .enumerate()
        .filter(|(_, identity)| **identity != incumbent)
        .min_by_key(|(_, identity)| **identity)
        .map(|(slot, _)| slot)
        .ok_or("observation history has no replaceable slot")
}

/// Conformal local-scale distance normalization (`sq_dist / (scale_a *
/// scale_b)`).
///
/// Follows Zelnik-Manor and Perona (2004), *Self-Tuning Spectral Clustering*,
/// NeurIPS 17, pp. 1601-1608, where `scale_a, scale_b` are Euclidean `k`-NN
/// radii `sigma_i = sqrt(d_k^2)` so `sq_dist / (scale_a * scale_b)` is
/// dimensionless.
#[inline(always)]
pub fn conformal_delta(sq_dist: f64, scale_a: f64, scale_b: f64) -> f64 {
    let a = scale_a.max(1.0e-12);
    let b = scale_b.max(1.0e-12);
    sq_dist.max(0.0) / (a * b)
}

/// Nonnegative hyperbolic vertical scale-mismatch penalty (`(scale_a -
/// scale_b)^2 / (2 * scale_a * scale_b)`).
#[inline(always)]
pub fn scale_penalty(scale_a: f64, scale_b: f64) -> f64 {
    let a = scale_a.max(1.0e-12);
    let b = scale_b.max(1.0e-12);
    let diff = a - b;
    (diff * diff) / (2.0 * a * b)
}

/// Classical Poincare upper half-space isometric invariant:
/// `(sq_dist + (scale_a - scale_b)^2) / (2 * scale_a * scale_b) = cosh(d_H((x,
/// scale_a), (y, scale_b))) - 1` (Poincare, *Acta Math.* 1:1-62, 1882; Beardon,
/// *The Geometry of Discrete Groups*, Springer GTM 91, 1983, sec. 7.2, Theorem
/// 7.2.1; Cannon, Floyd, Kenyon, and Parry, *Hyperbolic Geometry*, MSRI Publ.
/// 31, 1997). Computed as `0.5 * conformal_delta(sq_dist, scale_a, scale_b) +
/// scale_penalty(scale_a, scale_b)`.
#[inline(always)]
pub fn halfspace_delta(sq_dist: f64, scale_a: f64, scale_b: f64) -> f64 {
    0.5 * conformal_delta(sq_dist, scale_a, scale_b) + scale_penalty(scale_a, scale_b)
}

/// Local-scale transport dissimilarity.
///
/// Combines geometric-mean scale-damped squared distance `sq_dist /
/// sqrt(scale_a * scale_b)` with 1D radial scale transport `(scale_a -
/// scale_b)^2`. Motivated by isotropic Gaussian `W_2^2` radial transport in
/// Givens and Shortt (*Michigan Math. J.* 31(2):231-240, 1984) and Gelbrich
/// (*Math. Nachr.* 147:185-203, 1990). Dividing `sq_dist` by `sqrt(scale_a *
/// scale_b)` makes it a non-metric dissimilarity rather than exact `W_2^2` or
/// entropic optimal transport.
#[inline(always)]
pub fn wasserstein_delta(sq_dist: f64, scale_a: f64, scale_b: f64) -> f64 {
    let diff = (scale_a - scale_b).abs();
    let norm = (scale_a * scale_b).max(1.0e-12).sqrt();
    sq_dist.max(0.0) / norm + diff * diff
}

/// Apply the configured pairwise distance metric transformation to a squared
/// Euclidean distance given two local lengthscales.
#[inline(always)]
pub fn metric_delta(metric: DistanceMetric, sq_dist: f64, scale_a: f64, scale_b: f64) -> f64 {
    match metric {
        DistanceMetric::Euclidean => sq_dist,
        DistanceMetric::Conformal { .. } => conformal_delta(sq_dist, scale_a, scale_b),
        DistanceMetric::Hyperbolic { .. } => halfspace_delta(sq_dist, scale_a, scale_b),
        DistanceMetric::Wasserstein { .. } => wasserstein_delta(sq_dist, scale_a, scale_b),
    }
}

/// Draw `(epistemic, aleatoric)` variance scale candidates from the canonical
/// log-uniform hyperparameter prior (`10^[-3, 3] / d_scale` and `10^[-6, 0]`).
#[cfg(not(cabi_parity))]
pub fn draw_scales(
    num_candidates: usize,
    d_scale: f64,
    infer_aleatoric: bool,
    mut rng: super::random::Prng,
) -> (Vec<(f64, f64)>, super::random::Prng) {
    if num_candidates == 0 {
        return (Vec::new(), rng);
    }
    let d_scale = if d_scale.is_finite() && d_scale > 0.0 {
        d_scale.max(1.0e-12)
    } else {
        1.0
    };
    let mut epi = Vec::with_capacity(num_candidates);
    for _ in 0..num_candidates {
        let (next, exp) = rng.closed_f64(-3.0, 3.0);
        rng = next;
        epi.push(10.0_f64.powf(exp) / d_scale);
    }
    let ale: Vec<f64> = if infer_aleatoric {
        let mut out = Vec::with_capacity(num_candidates);
        for _ in 0..num_candidates {
            let (next, exp) = rng.closed_f64(-6.0, 0.0);
            rng = next;
            out.push(10.0_f64.powf(exp));
        }
        out
    } else {
        vec![0.0; num_candidates]
    };
    (epi.into_iter().zip(ale).collect(), rng)
}

/// Sample `count` distinct row indices from `0..n` without replacement (or all
/// `0..n` in order when `count >= n`).
#[cfg(not(cabi_parity))]
pub fn sampled_rows(
    n: usize,
    count: usize,
    rng: super::random::Prng,
) -> (Vec<usize>, super::random::Prng) {
    if count >= n {
        ((0..n).collect(), rng)
    } else {
        let (next, indices) = rng.sample_indices(n, count);
        (indices, next)
    }
}

#[derive(Clone, Copy, Default)]
pub struct Prefix {
    weight: f64,
    noise: f64,
    best: f64,
    pub count: u32,
}

impl Prefix {
    #[inline(always)]
    #[must_use]
    pub fn push(mut self, rank: u32, distance: f64, epistemic: f64, noise: f64) -> Self {
        let precision = 1.0 / (1.0e-9 + epistemic * distance + noise).max(1.0e-12);
        self.weight += precision;
        self.noise += precision * precision * noise;
        let variance_error = self.noise / (self.weight * self.weight).max(1.0e-24);
        let risk = epistemic * distance + variance_error;
        if self.count == 0 || risk < self.best {
            self.best = risk;
            self.count = rank;
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bias_noise() {
        let mut noisy = Prefix::default();
        for rank in 1..=8 {
            noisy = noisy.push(rank, 1.0, 0.0, 1.0);
        }
        assert_eq!(noisy.count, 8);
        let sep = Prefix::default()
            .push(1, 0.0, 1.0, 0.01)
            .push(2, 100.0, 1.0, 0.01);
        assert_eq!(sep.count, 1);
        let horo = halfspace_delta(4.0, 2.0, 2.0);
        assert!((horo - 0.5).abs() < 1.0e-6);
        assert!((horo - halfspace_delta(16.0, 4.0, 4.0)).abs() < 1.0e-6);
        let ot = wasserstein_delta(4.0, 2.0, 2.0);
        assert!((ot - 2.0).abs() < 1.0e-6 && wasserstein_delta(4.0, 3.0, 1.0) > ot);
    }

    #[test]
    fn pool_bound() {
        let bound = PoolBound {
            b32: 5.0,
            eps_scale: 0.5,
        };
        assert!((refine_bound(bound) - 20.25).abs() < 1.0e-12);
        assert!(is_certified(20.25, bound) && !is_certified(20.26, bound));
        let clamped = PoolBound {
            b32: 0.2,
            eps_scale: 1.0,
        };
        assert!(refine_bound(clamped) == 0.0 && is_certified(0.0, clamped));
        let inf = PoolBound {
            b32: f64::INFINITY,
            eps_scale: 0.5,
        };
        assert!(refine_bound(inf).is_infinite() && is_certified(1.0e12, inf));
    }

    #[test]
    fn certify_pass() {
        let pool = [(4.0, 3), (1.0, 1), (1.0, 2), (1.0, 1), (9.0, 4)];
        let pass = PoolBound {
            b32: 4.0,
            eps_scale: 0.5,
        };
        assert_eq!(certify_topk(&pool, 0, pass), Some(Vec::new()));
        assert_eq!(certify_topk(&pool, 2, pass), Some(vec![(1.0, 1), (1.0, 2)]));
        let fail = PoolBound {
            b32: 2.0,
            eps_scale: 0.5,
        };
        assert_eq!(certify_topk(&pool, 3, fail), None);
        assert_eq!(certify_topk(&pool, 10, pass), None);
    }

    #[test]
    fn metric_bounds() {
        let pool = PoolBound {
            b32: 4.0,
            eps_scale: 0.0,
        };
        let mb = MetricBound {
            pool,
            s_query: 3.0,
            s_min: 1.0,
            s_max: 9.0,
        };
        for m in [
            DistanceMetric::Euclidean,
            DistanceMetric::Conformal { local_k: 4 },
            DistanceMetric::Hyperbolic { local_k: 4 },
            DistanceMetric::Wasserstein { local_k: 4 },
        ] {
            let lb = refine_metric(m, mb);
            for s in [1.0, 3.0, 9.0] {
                assert!(lb <= metric_delta(m, 16.0, 3.0, s) + 1.0e-12);
            }
            let cands = [(lb * 0.5, 2), (lb, 1), (lb + 1.0, 3), (-1.0, 0)];
            assert!(certify_metric(m, &cands, 2, mb).is_some());
            assert_eq!(certify_metric(m, &cands, 3, mb), None);
        }
    }
}
