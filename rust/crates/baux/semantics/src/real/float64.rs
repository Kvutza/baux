use core::cmp::Ordering;
use core::simd::f64x4;
use core::simd::num::SimdFloat;

use super::Real;

impl Real for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const TWO: Self = 2.0;
    const HALF: Self = 0.5;
    const INFINITY: Self = f64::INFINITY;
    const NEG_INFINITY: Self = f64::NEG_INFINITY;
    const NAN: Self = f64::NAN;
    const BOUND_EPS: Self = 1.0e-6;
    const NOISE_FLOOR: Self = 1.0e-12;
    const VAR_FLOOR: Self = 1.0e-24;
    const PREC_EPS: Self = 1.0e-9;

    #[inline(always)]
    fn from_val(v: f64) -> Self {
        v
    }

    #[inline(always)]
    fn to_val(self) -> f64 {
        self
    }

    #[inline(always)]
    fn from_idx(n: usize) -> Self {
        n as f64
    }

    #[inline(always)]
    fn from_word(w: u32) -> Self {
        f64::from(w)
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }

    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        f64::abs(self)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }

    #[inline(always)]
    fn ln(self) -> Self {
        f64::ln(self)
    }

    #[inline(always)]
    fn exp(self) -> Self {
        f64::exp(self)
    }

    #[inline(always)]
    fn sin(self) -> Self {
        f64::sin(self)
    }

    #[inline(always)]
    fn cos(self) -> Self {
        f64::cos(self)
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        f64::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }

    #[inline(always)]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        f64::clamp(self, lo, hi)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        f64::mul_add(self, a, b)
    }

    #[inline(always)]
    fn total_cmp(&self, other: &Self) -> Ordering {
        f64::total_cmp(self, other)
    }

    #[inline(always)]
    fn unit_word(word: u64) -> Self {
        ((word >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    #[inline(always)]
    fn open_word(word: u64) -> Self {
        Self::unit_word(word).clamp(1.0e-12, 1.0 - 1.0e-12)
    }

    #[inline(always)]
    fn sobol_word(word: u32) -> Self {
        f64::from(word) * (1.0 / 4_294_967_296.0)
    }

    #[inline(always)]
    fn normal_words(w0: u64, w1: u64) -> Self {
        let u1 = Self::open_word(w0);
        let u2 = Self::unit_word(w1);
        let r = (-2.0_f64 * u1.ln()).max(0.0).sqrt();
        r * (core::f64::consts::TAU * u2).cos()
    }

    #[inline]
    fn ard_slice(x: &[Self], y: &[Self], weights: &[Self]) -> Self {
        let n = x.len().min(y.len()).min(weights.len());
        let (xc, xr) = x[..n].as_chunks::<4>();
        let (yc, yr) = y[..n].as_chunks::<4>();
        let (wc, wr) = weights[..n].as_chunks::<4>();
        let mut acc = f64x4::splat(0.0);
        for ((&a, &b), &w) in xc.iter().zip(yc).zip(wc) {
            let d = f64x4::from_array(a) - f64x4::from_array(b);
            acc += f64x4::from_array(w) * d * d;
        }
        let tail: f64 = xr
            .iter()
            .zip(yr.iter())
            .zip(wr.iter())
            .map(|((&a, &b), &w)| {
                let d = a - b;
                w * d * d
            })
            .sum();
        (acc.reduce_sum() + tail).max(0.0)
    }
}
