//! Portable SIMD (`f64x4`) distance kernels and `ConstParamTy` metric
//! specialization.

use core::marker::ConstParamTy;
use core::simd::f64x4;
use core::simd::num::SimdFloat;

use super::{DistanceMetric, MetricBound, Real, rank_pool, refine_bound};

/// Compile-time metric tag for `adt_const_params` specialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub enum MetricKind {
    Euclidean,
    Conformal,
    Hyperbolic,
    Wasserstein,
}

impl MetricKind {
    /// Convert a runtime [`DistanceMetric`] into its [`MetricKind`] tag.
    #[inline(always)]
    pub const fn from_metric(m: DistanceMetric) -> Self {
        match m {
            DistanceMetric::Euclidean => Self::Euclidean,
            DistanceMetric::Conformal { .. } => Self::Conformal,
            DistanceMetric::Hyperbolic { .. } => Self::Hyperbolic,
            DistanceMetric::Wasserstein { .. } => Self::Wasserstein,
        }
    }

    /// Encode this [`MetricKind`] as its shared GPU ABI discriminant.
    #[inline(always)]
    pub const fn code(self) -> u32 {
        #[cfg(not(cabi_parity))]
        {
            use crate::semantics::abi::{
                METRIC_CONFORMAL, METRIC_EUCLIDEAN, METRIC_HYPERBOLIC, METRIC_WASSERSTEIN,
            };
            match self {
                Self::Euclidean => METRIC_EUCLIDEAN,
                Self::Conformal => METRIC_CONFORMAL,
                Self::Hyperbolic => METRIC_HYPERBOLIC,
                Self::Wasserstein => METRIC_WASSERSTEIN,
            }
        }
        #[cfg(cabi_parity)]
        match self {
            Self::Euclidean => 0,
            Self::Conformal => 1,
            Self::Hyperbolic => 2,
            Self::Wasserstein => 3,
        }
    }

    /// Decode a GPU ABI discriminant into [`MetricKind`].
    #[inline(always)]
    pub const fn from_code(code: u32) -> Self {
        #[cfg(not(cabi_parity))]
        {
            use crate::semantics::abi::{METRIC_CONFORMAL, METRIC_HYPERBOLIC, METRIC_WASSERSTEIN};
            match code {
                METRIC_CONFORMAL => Self::Conformal,
                METRIC_HYPERBOLIC => Self::Hyperbolic,
                METRIC_WASSERSTEIN => Self::Wasserstein,
                _ => Self::Euclidean,
            }
        }
        #[cfg(cabi_parity)]
        match code {
            1 => Self::Conformal,
            2 => Self::Hyperbolic,
            3 => Self::Wasserstein,
            _ => Self::Euclidean,
        }
    }
}

/// Compile-time specialized pairwise dissimilarity delta over [`Real`]
/// (`scale_a` and `scale_b` are linear `k`-NN radii `sigma = sqrt(d_k^2)`).
#[inline(always)]
pub fn eval_metric<const M: MetricKind, T: Real>(sq_dist: T, scale_a: T, scale_b: T) -> T {
    let d = sq_dist.max(T::ZERO);
    match M {
        MetricKind::Euclidean => d,
        MetricKind::Conformal => {
            let a = scale_a.max(T::NOISE_FLOOR);
            let b = scale_b.max(T::NOISE_FLOOR);
            d / (a * b)
        }
        MetricKind::Hyperbolic => {
            let a = scale_a.max(T::NOISE_FLOOR);
            let b = scale_b.max(T::NOISE_FLOOR);
            let diff = a - b;
            (d + diff * diff) / (T::TWO * a * b)
        }
        MetricKind::Wasserstein => {
            let diff = (scale_a - scale_b).abs();
            let norm = (scale_a * scale_b).max(T::NOISE_FLOOR).sqrt();
            d / norm + diff * diff
        }
    }
}

/// Compile-time specialized lower bound on `metric_delta` over omitted points.
#[inline(always)]
#[core::contracts::ensures(|lb: &f64| *lb >= 0.0)]
pub fn refine_const<const M: MetricKind>(bound: MetricBound) -> f64 {
    let b64_sq = refine_bound(bound.pool);
    if !b64_sq.is_finite() {
        return f64::INFINITY;
    }
    let sq = bound.s_query.max(1.0e-12);
    let s_min = bound.s_min.max(1.0e-12);
    let s_max = bound.s_max.max(s_min);
    match M {
        MetricKind::Euclidean => b64_sq,
        MetricKind::Conformal => eval_metric::<{ MetricKind::Conformal }, f64>(b64_sq, sq, s_max),
        MetricKind::Hyperbolic => {
            let s_star = (b64_sq + sq * sq).sqrt().clamp(s_min, s_max);
            eval_metric::<{ MetricKind::Hyperbolic }, f64>(b64_sq, sq, s_star)
        }
        MetricKind::Wasserstein => {
            let diff = sq - sq.clamp(s_min, s_max);
            b64_sq.max(0.0) / (sq * s_max).max(1.0e-12).sqrt() + diff * diff
        }
    }
}

/// Compile-time specialized candidate pool certification under metric `M`.
#[core::contracts::requires(k <= cands.len())]
#[core::contracts::ensures(move |ret: &Option<Vec<(f64, i64)>>| {
    ret.as_ref().is_none_or(|v| v.len() == k)
})]
pub fn certify_const<const M: MetricKind>(
    cands: &[(f64, i64)],
    k: usize,
    bound: MetricBound,
) -> Option<Vec<(f64, i64)>> {
    if k == 0 {
        return Some(Vec::new());
    }
    let mut valid = rank_pool(cands, true);
    if valid.len() < k {
        return None;
    }
    if valid[k - 1].0 > refine_const::<M>(bound) {
        return None;
    }
    valid.truncate(k);
    Some(valid)
}

/// SIMD-accelerated squared Euclidean distance `sum_j (x_j - y_j)^2` using
/// `f64x4`.
#[inline]
#[core::contracts::ensures(|d: &f64| *d >= 0.0)]
pub fn simd_l2(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let (xc, xr) = x[..n].as_chunks::<4>();
    let (yc, yr) = y[..n].as_chunks::<4>();
    let mut acc = f64x4::splat(0.0);
    for (&a, &b) in xc.iter().zip(yc) {
        let d = f64x4::from_array(a) - f64x4::from_array(b);
        acc += d * d;
    }
    let tail: f64 = xr
        .iter()
        .zip(yr.iter())
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .sum();
    (acc.reduce_sum() + tail).max(0.0)
}

/// SIMD-accelerated scaled squared Euclidean distance
/// `sum_j (x_j / scale_j - y_j / scale_j)^2` using `f64x4`.
#[inline]
#[core::contracts::ensures(|d: &f64| *d >= 0.0)]
pub fn simd_scaled(x: &[f64], y: &[f64], scale: &[f64]) -> f64 {
    let n = x.len().min(y.len()).min(scale.len());
    let (xc, xr) = x[..n].as_chunks::<4>();
    let (yc, yr) = y[..n].as_chunks::<4>();
    let (sc, sr) = scale[..n].as_chunks::<4>();
    let mut acc = f64x4::splat(0.0);
    for ((&a, &b), &s) in xc.iter().zip(yc).zip(sc) {
        let vs = f64x4::from_array(s);
        let d = f64x4::from_array(a) / vs - f64x4::from_array(b) / vs;
        acc += d * d;
    }
    let tail: f64 = xr
        .iter()
        .zip(yr.iter())
        .zip(sr.iter())
        .map(|((&a, &b), &s)| {
            let d = a / s - b / s;
            d * d
        })
        .sum();
    (acc.reduce_sum() + tail).max(0.0)
}

/// SIMD-accelerated weighted dot product `sum_j w_j * a_j * b_j` using `f64x4`.
#[inline]
#[core::contracts::requires(a.len() == b.len() && a.len() == w.len())]
pub fn simd_dot(a: &[f64], b: &[f64], w: &[f64]) -> f64 {
    let n = a.len().min(b.len()).min(w.len());
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    let (wc, wr) = w[..n].as_chunks::<4>();
    let mut acc = f64x4::splat(0.0);
    for ((&x, &y), &g) in ac.iter().zip(bc).zip(wc) {
        acc += f64x4::from_array(g) * f64x4::from_array(x) * f64x4::from_array(y);
    }
    let tail: f64 = ar
        .iter()
        .zip(br.iter())
        .zip(wr.iter())
        .map(|((&x, &y), &g)| g * x * y)
        .sum();
    acc.reduce_sum() + tail
}

/// Generic ARD weighted squared Euclidean distance `sum_j w_j * (x_j - y_j)^2`
/// (`#![no_std]`, uses `f64x4` portable SIMD for `f64` and FMA for `f32`).
#[inline]
pub fn ard_dist<T: Real>(x: &[T], y: &[T], weights: &[T]) -> T {
    T::ard_slice(x, y, weights)
}

#[cfg(test)]
mod tests {
    use super::super::{PoolBound, certify_metric, refine_metric};
    use super::*;

    #[test]
    fn simd_parity() {
        for d in [7usize, 13, 19] {
            let x: Vec<f64> = (0..d).map(|i| (i as f64) * 0.37 - 1.2).collect();
            let y: Vec<f64> = (0..d).map(|i| (i as f64) * -0.23 + 0.8).collect();
            let s: Vec<f64> = (0..d).map(|i| 0.5 + (i as f64) * 0.15).collect();
            let ref_l2: f64 = x.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum();
            let ref_sl2: f64 = x
                .iter()
                .zip(&y)
                .zip(&s)
                .map(|((a, b), sc)| (a / sc - b / sc).powi(2))
                .sum();
            let ref_dot: f64 = x.iter().zip(&y).zip(&s).map(|((a, b), w)| w * a * b).sum();
            assert!((simd_l2(&x, &y) - ref_l2).abs() < 1.0e-12);
            assert!((simd_scaled(&x, &y, &s) - ref_sl2).abs() < 1.0e-12);
            assert!((simd_dot(&x, &y, &s) - ref_dot).abs() < 1.0e-12);
        }
    }

    #[test]
    fn const_certify() {
        let mb = MetricBound {
            pool: PoolBound {
                b32: 4.0,
                eps_scale: 0.0,
            },
            s_query: 3.0,
            s_min: 1.0,
            s_max: 9.0,
        };
        let m = DistanceMetric::Hyperbolic { local_k: 4 };
        assert_eq!(MetricKind::from_metric(m), MetricKind::Hyperbolic);
        let lb_const = refine_const::<{ MetricKind::Hyperbolic }>(mb);
        let lb_dyn = refine_metric(m, mb);
        assert!((lb_const - lb_dyn).abs() < 1.0e-12);
        let cands = [(lb_const * 0.5, 2), (lb_const, 1), (lb_const + 1.0, 3)];
        assert_eq!(
            certify_const::<{ MetricKind::Hyperbolic }>(&cands, 2, mb),
            certify_metric(m, &cands, 2, mb)
        );
        assert_eq!(
            certify_const::<{ MetricKind::Hyperbolic }>(&cands, 3, mb),
            None
        );
    }
}
