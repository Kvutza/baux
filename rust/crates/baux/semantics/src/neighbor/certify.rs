//! Certified ANN candidate-pool margin bounds and deterministic top-`k`
//! refinement over Euclidean and local-scale non-Euclidean dissimilarities.

use super::{DistanceMetric, conformal_delta, halfspace_delta};

/// Analytical boundary parameters for certifying an `f32` candidate pool in
/// `f64`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoolBound {
    /// Unrefined `f32` boundary distance `b_32` (radius of the `(k + extra)`-th
    /// candidate).
    pub b32: f64,
    /// Worst-case `f32 -> f64` coordinate/scale quantization drift `eps_scale`.
    pub eps_scale: f64,
}

/// Certified squared-distance lower bound `b_64^2 = max(0, b_32 - eps_scale)^2`
/// on any omitted point outside an `f32` candidate pool.
#[inline(always)]
pub fn refine_bound(bound: PoolBound) -> f64 {
    if bound.b32 == f64::INFINITY {
        return f64::INFINITY;
    }
    if !bound.b32.is_finite() || bound.b32 < 0.0 || !bound.eps_scale.is_finite() {
        return 0.0;
    }
    let b64 = (bound.b32 - bound.eps_scale.max(0.0)).max(0.0);
    b64 * b64
}

/// Return true if the `k`-th refined `f64` squared distance `d2_k` is certified
/// not to exceed the analytical lower bound of any unvisited point.
#[inline(always)]
pub fn is_certified(d2_k: f64, bound: PoolBound) -> bool {
    if !d2_k.is_finite() || bound.b32.is_nan() || bound.b32 == f64::NEG_INFINITY {
        return false;
    }
    if bound.b32 != f64::INFINITY && !bound.eps_scale.is_finite() {
        return false;
    }
    d2_k <= refine_bound(bound)
}

/// Analytical boundary parameters for certifying a non-Euclidean
/// `DistanceMetric` candidate pool in `f64`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricBound {
    pub pool: PoolBound,
    pub s_query: f64,
    pub s_min: f64,
    pub s_max: f64,
}

/// Certified lower bound on `metric_delta(metric, d^2, s_query, s)` over all
/// omitted points (`d^2 >= refine_bound(bound.pool)`) and training scales
/// `s in [s_min, s_max]`.
#[inline(always)]
pub fn refine_metric(metric: DistanceMetric, bound: MetricBound) -> f64 {
    if bound.pool.b32 == f64::INFINITY {
        return f64::INFINITY;
    }
    if !bound.pool.b32.is_finite()
        || !bound.pool.eps_scale.is_finite()
        || !bound.s_query.is_finite()
        || !bound.s_min.is_finite()
        || !bound.s_max.is_finite()
    {
        return 0.0;
    }
    let b64_sq = refine_bound(bound.pool);
    let sq = bound.s_query.max(1.0e-12);
    let s_min = bound.s_min.max(1.0e-12);
    let s_max = bound.s_max.max(s_min);
    match metric {
        DistanceMetric::Euclidean => b64_sq,
        DistanceMetric::Conformal { .. } => conformal_delta(b64_sq, sq, s_max),
        DistanceMetric::Hyperbolic { .. } => {
            let s_star = (b64_sq + sq * sq).sqrt().clamp(s_min, s_max);
            halfspace_delta(b64_sq, sq, s_star)
        }
        DistanceMetric::Wasserstein { .. } => {
            let diff = sq - sq.clamp(s_min, s_max);
            b64_sq.max(0.0) / (sq * s_max).max(1.0e-12).sqrt() + diff * diff
        }
    }
}

pub fn rank_pool(candidates: &[(f64, i64)], nonneg: bool) -> Vec<(f64, i64)> {
    let mut valid: Vec<(f64, i64)> = candidates
        .iter()
        .copied()
        .filter(|&(d, idx)| idx >= 0 && d.is_finite() && (!nonneg || d >= 0.0))
        .collect();
    valid.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.total_cmp(&b.0)));
    valid.dedup_by_key(|pair| pair.1);
    valid.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    valid
}

/// Refine a candidate pool `(delta_64, index)` under `metric`, sort finite
/// nonnegative candidates with deterministic index tie-breaking, and return
/// `Some(top_k)` iff `top[k - 1].0 <= refine_metric(metric, bound)`.
pub fn certify_metric(
    metric: DistanceMetric,
    candidates: &[(f64, i64)],
    k: usize,
    bound: MetricBound,
) -> Option<Vec<(f64, i64)>> {
    if k == 0 {
        return Some(Vec::new());
    }
    let mut valid = rank_pool(candidates, true);
    if valid.len() < k {
        return (bound.pool.b32 == f64::INFINITY).then_some(valid);
    }
    if bound.pool.b32 != f64::INFINITY
        && (!bound.pool.b32.is_finite()
            || !bound.pool.eps_scale.is_finite()
            || !bound.s_query.is_finite()
            || !bound.s_min.is_finite()
            || !bound.s_max.is_finite())
    {
        return None;
    }
    if valid[k - 1].0 > refine_metric(metric, bound) {
        return None;
    }
    valid.truncate(k);
    Some(valid)
}

/// Refine a candidate pool `(d2_64, index)` in `f64`, sort with deterministic
/// tie-breaking by index, and return `Some(top_k)` iff the margin bound holds.
pub fn certify_topk(
    candidates: &[(f64, i64)],
    k: usize,
    bound: PoolBound,
) -> Option<Vec<(f64, i64)>> {
    if k == 0 {
        return Some(Vec::new());
    }
    let mut valid = rank_pool(candidates, false);
    if valid.len() < k {
        return (bound.b32 == f64::INFINITY).then_some(valid);
    }
    if !is_certified(valid[k - 1].0, bound) {
        return None;
    }
    valid.truncate(k);
    Some(valid)
}
