use core::cmp::Ordering;

use super::Real;

impl Real for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const TWO: Self = 2.0;
    const HALF: Self = 0.5;
    const INFINITY: Self = f32::INFINITY;
    const NEG_INFINITY: Self = f32::NEG_INFINITY;
    const NAN: Self = f32::NAN;
    const BOUND_EPS: Self = 1.0e-5;
    const NOISE_FLOOR: Self = 1.0e-12;
    const VAR_FLOOR: Self = 1.0e-24;
    const PREC_EPS: Self = 1.0e-9;

    #[inline(always)]
    fn from_val(v: f64) -> Self {
        v as f32
    }

    #[inline(always)]
    fn to_val(self) -> f64 {
        f64::from(self)
    }

    #[inline(always)]
    fn from_idx(n: usize) -> Self {
        n as f32
    }

    #[inline(always)]
    fn from_word(w: u32) -> Self {
        w as f32
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }

    #[inline(always)]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        f32::abs(self)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }

    #[inline(always)]
    fn ln(self) -> Self {
        f32::ln(self)
    }

    #[inline(always)]
    fn exp(self) -> Self {
        f32::exp(self)
    }

    #[inline(always)]
    fn sin(self) -> Self {
        f32::sin(self)
    }

    #[inline(always)]
    fn cos(self) -> Self {
        f32::cos(self)
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        f32::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        f32::max(self, other)
    }

    #[inline(always)]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        f32::clamp(self, lo, hi)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        f32::mul_add(self, a, b)
    }

    #[inline(always)]
    fn total_cmp(&self, other: &Self) -> Ordering {
        f32::total_cmp(self, other)
    }

    #[inline(always)]
    fn unit_word(word: u64) -> Self {
        ((word >> 40) as u32 as f32) * (1.0 / 16_777_216.0)
    }

    #[inline(always)]
    fn open_word(word: u64) -> Self {
        Self::unit_word(word).clamp(1.0e-7, 1.0 - 1.0e-7)
    }

    #[inline(always)]
    fn sobol_word(word: u32) -> Self {
        ((word >> 8) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline(always)]
    fn normal_words(w0: u64, w1: u64) -> Self {
        let u1 = Self::open_word(w0);
        let u2 = Self::unit_word(w1);
        let r = (-2.0_f32 * u1.ln()).max(0.0).sqrt();
        r * (core::f32::consts::TAU * u2).cos()
    }

    #[inline]
    fn ard_slice(x: &[Self], y: &[Self], weights: &[Self]) -> Self {
        let n = x.len().min(y.len()).min(weights.len());
        let mut sum = 0.0_f32;
        for j in 0..n {
            let d = x[j] - y[j];
            sum = (weights[j] * d).mul_add(d, sum);
        }
        sum.max(0.0)
    }
}
