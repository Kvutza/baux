//! Sealed `#![no_std]` floating-point scalar trait (`f32` and `f64`) unifying
//! host, resident Apple Metal, and `cuda-oxide` device math without duplicate
//! precision-suffixed APIs.

use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[path = "real/float32.rs"]
mod float32;
#[path = "real/float64.rs"]
mod float64;
#[path = "real/sealed.rs"]
mod sealed;
#[path = "real/simd4.rs"]
pub mod simd4;

/// Sealed `#![no_std]` IEEE-754 binary floating-point scalar (`f32` or `f64`).
pub trait Real:
    sealed::Marker
    + Copy
    + Default
    + PartialEq
    + PartialOrd
    + core::fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const TWO: Self;
    const HALF: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    const NAN: Self;
    const BOUND_EPS: Self;
    const NOISE_FLOOR: Self;
    const VAR_FLOOR: Self;
    const PREC_EPS: Self;

    fn from_val(v: f64) -> Self;
    fn to_val(self) -> f64;
    fn from_idx(n: usize) -> Self;
    fn from_word(w: u32) -> Self;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn ln(self) -> Self;
    fn exp(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn clamp(self, lo: Self, hi: Self) -> Self;
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn total_cmp(&self, other: &Self) -> Ordering;

    /// Unit-interval draw in `[0, 1)` from a 64-bit word.
    fn unit_word(word: u64) -> Self;
    /// Open unit-interval draw in `(0, 1)` clamped away from `{0, 1}`.
    fn open_word(word: u64) -> Self;
    /// Unit-interval draw in `[0, 1)` from a 32-bit Sobol word.
    fn sobol_word(word: u32) -> Self;
    /// Standard normal `N(0, 1)` Box-Muller draw from two 64-bit words.
    fn normal_words(w0: u64, w1: u64) -> Self;
    /// ARD weighted squared Euclidean distance `sum_j w_j * (x_j - y_j)^2`.
    fn ard_slice(x: &[Self], y: &[Self], weights: &[Self]) -> Self;
}
