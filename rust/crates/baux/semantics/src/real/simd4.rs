//! Stable `#![no_std]` 4-lane vector wrappers (`F32x4`, `F64x4`) with aligned
//! lane storage for predictable LLVM auto-vectorization without nightly
//! `portable_simd`.

use core::ops::{Add, AddAssign, Div, Mul, Sub};

/// 4-bit lane mask returned by [`F32x4::simd_ge`].
#[derive(Clone, Copy)]
pub struct MaskQuad(u32);

impl MaskQuad {
    #[inline(always)]
    pub const fn to_bitmask(self) -> u64 {
        self.0 as u64
    }
}

/// 16-byte-aligned 4-lane `f32` vector.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloatQuad(pub [f32; 4]);

impl FloatQuad {
    #[inline(always)]
    pub const fn splat(v: f32) -> Self {
        Self([v; 4])
    }

    #[inline(always)]
    pub const fn from_array(a: [f32; 4]) -> Self {
        Self(a)
    }

    #[inline(always)]
    pub const fn to_array(self) -> [f32; 4] {
        self.0
    }

    #[inline(always)]
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        let [a0, a1, a2, a3] = self.0;
        let [b0, b1, b2, b3] = b.0;
        let [c0, c1, c2, c3] = c.0;
        Self([
            a0.mul_add(b0, c0),
            a1.mul_add(b1, c1),
            a2.mul_add(b2, c2),
            a3.mul_add(b3, c3),
        ])
    }

    #[inline(always)]
    pub fn simd_min(self, o: Self) -> Self {
        let [a0, a1, a2, a3] = self.0;
        let [b0, b1, b2, b3] = o.0;
        Self([a0.min(b0), a1.min(b1), a2.min(b2), a3.min(b3)])
    }

    #[inline(always)]
    pub fn simd_max(self, o: Self) -> Self {
        let [a0, a1, a2, a3] = self.0;
        let [b0, b1, b2, b3] = o.0;
        Self([a0.max(b0), a1.max(b1), a2.max(b2), a3.max(b3)])
    }

    #[inline(always)]
    pub fn simd_ge(self, o: Self) -> MaskQuad {
        let mut m = 0u32;
        if self.0[0] >= o.0[0] {
            m |= 1;
        }
        if self.0[1] >= o.0[1] {
            m |= 2;
        }
        if self.0[2] >= o.0[2] {
            m |= 4;
        }
        if self.0[3] >= o.0[3] {
            m |= 8;
        }
        MaskQuad(m)
    }

    #[inline(always)]
    pub fn reduce_sum(self) -> f32 {
        (self.0[0] + self.0[1]) + (self.0[2] + self.0[3])
    }
}

#[inline(always)]
fn map_quad<T: Copy>(a: [T; 4], b: [T; 4], f: impl Fn(T, T) -> T) -> [T; 4] {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

impl Add for FloatQuad {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self(map_quad(self.0, o.0, |a, b| a + b))
    }
}

impl AddAssign for FloatQuad {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}

/// 32-byte-aligned 4-lane `f64` vector.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DoubleQuad(pub [f64; 4]);

impl DoubleQuad {
    #[inline(always)]
    pub const fn splat(v: f64) -> Self {
        Self([v; 4])
    }

    #[inline(always)]
    pub const fn from_array(a: [f64; 4]) -> Self {
        Self(a)
    }

    #[inline(always)]
    pub fn reduce_sum(self) -> f64 {
        (self.0[0] + self.0[1]) + (self.0[2] + self.0[3])
    }
}

impl Add for DoubleQuad {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self(map_quad(self.0, o.0, |a, b| a + b))
    }
}

impl AddAssign for DoubleQuad {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}

impl Sub for DoubleQuad {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self([
            self.0[0] - o.0[0],
            self.0[1] - o.0[1],
            self.0[2] - o.0[2],
            self.0[3] - o.0[3],
        ])
    }
}

impl Mul for DoubleQuad {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self([
            self.0[0] * o.0[0],
            self.0[1] * o.0[1],
            self.0[2] * o.0[2],
            self.0[3] * o.0[3],
        ])
    }
}

impl Div for DoubleQuad {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        Self([
            self.0[0] / o.0[0],
            self.0[1] / o.0[1],
            self.0[2] / o.0[2],
            self.0[3] / o.0[3],
        ])
    }
}
