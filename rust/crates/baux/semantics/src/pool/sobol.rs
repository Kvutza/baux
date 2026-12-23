//! Stateless Joe & Kuo (2010) D6 Sobol direction numbers and Laine-Karras /
//! Burley (2020) Owen scrambling (`#![no_std]`).

use super::{Real, TAG_SOBOL, cand_key, lerp_box, raasp_perturbs, raasp_prob};
use crate::semantics::key::Key;
use crate::semantics::random::splitmix64;

/// Joe & Kuo (2010) D6 primitive polynomials `(s, a, m_init)` for dimensions
/// `2..=64` (0-based coordinate indices `1..=63`).
const JOE_KUO: [(u8, u16, [u16; 9]); 63] = [
    (1, 0, [1, 0, 0, 0, 0, 0, 0, 0, 0]),
    (2, 1, [1, 3, 0, 0, 0, 0, 0, 0, 0]),
    (3, 1, [1, 3, 1, 0, 0, 0, 0, 0, 0]),
    (3, 2, [1, 1, 1, 0, 0, 0, 0, 0, 0]),
    (4, 1, [1, 1, 3, 3, 0, 0, 0, 0, 0]),
    (4, 4, [1, 3, 5, 13, 0, 0, 0, 0, 0]),
    (5, 2, [1, 1, 5, 5, 17, 0, 0, 0, 0]),
    (5, 4, [1, 1, 5, 5, 5, 0, 0, 0, 0]),
    (5, 7, [1, 1, 7, 11, 19, 0, 0, 0, 0]),
    (5, 11, [1, 1, 5, 1, 1, 0, 0, 0, 0]),
    (5, 13, [1, 1, 1, 3, 11, 0, 0, 0, 0]),
    (5, 14, [1, 3, 5, 5, 31, 0, 0, 0, 0]),
    (6, 1, [1, 3, 3, 9, 7, 49, 0, 0, 0]),
    (6, 13, [1, 1, 1, 15, 21, 21, 0, 0, 0]),
    (6, 16, [1, 3, 1, 13, 27, 49, 0, 0, 0]),
    (6, 19, [1, 1, 1, 15, 7, 5, 0, 0, 0]),
    (6, 22, [1, 3, 1, 15, 13, 25, 0, 0, 0]),
    (6, 25, [1, 1, 5, 5, 19, 61, 0, 0, 0]),
    (7, 1, [1, 3, 7, 11, 23, 15, 103, 0, 0]),
    (7, 4, [1, 3, 7, 13, 13, 15, 69, 0, 0]),
    (7, 7, [1, 1, 3, 13, 7, 35, 63, 0, 0]),
    (7, 8, [1, 3, 5, 9, 1, 25, 53, 0, 0]),
    (7, 14, [1, 3, 1, 13, 9, 35, 107, 0, 0]),
    (7, 19, [1, 3, 1, 5, 27, 61, 31, 0, 0]),
    (7, 21, [1, 1, 5, 11, 19, 41, 61, 0, 0]),
    (7, 28, [1, 3, 5, 3, 3, 13, 69, 0, 0]),
    (7, 31, [1, 1, 7, 13, 1, 19, 1, 0, 0]),
    (7, 32, [1, 3, 7, 5, 13, 19, 59, 0, 0]),
    (7, 37, [1, 1, 3, 9, 25, 29, 41, 0, 0]),
    (7, 41, [1, 3, 5, 13, 23, 1, 55, 0, 0]),
    (7, 42, [1, 3, 7, 3, 13, 59, 17, 0, 0]),
    (7, 50, [1, 3, 1, 3, 5, 53, 69, 0, 0]),
    (7, 55, [1, 1, 5, 5, 23, 33, 13, 0, 0]),
    (7, 56, [1, 1, 7, 7, 1, 61, 123, 0, 0]),
    (7, 59, [1, 1, 7, 9, 13, 61, 49, 0, 0]),
    (7, 62, [1, 3, 3, 5, 3, 55, 33, 0, 0]),
    (8, 14, [1, 3, 1, 15, 31, 13, 49, 245, 0]),
    (8, 21, [1, 3, 5, 15, 31, 59, 63, 97, 0]),
    (8, 22, [1, 3, 1, 11, 11, 11, 77, 249, 0]),
    (8, 38, [1, 3, 1, 11, 27, 43, 71, 9, 0]),
    (8, 47, [1, 1, 7, 15, 21, 11, 81, 45, 0]),
    (8, 49, [1, 3, 7, 3, 25, 31, 65, 79, 0]),
    (8, 50, [1, 3, 1, 1, 19, 11, 3, 205, 0]),
    (8, 52, [1, 1, 5, 9, 19, 21, 29, 157, 0]),
    (8, 56, [1, 3, 7, 11, 1, 33, 89, 185, 0]),
    (8, 67, [1, 3, 3, 3, 15, 9, 79, 71, 0]),
    (8, 70, [1, 3, 7, 11, 15, 39, 119, 27, 0]),
    (8, 84, [1, 1, 3, 1, 11, 31, 97, 225, 0]),
    (8, 97, [1, 1, 1, 3, 23, 43, 57, 177, 0]),
    (8, 103, [1, 3, 7, 7, 17, 17, 37, 71, 0]),
    (8, 115, [1, 3, 1, 5, 27, 63, 123, 213, 0]),
    (8, 122, [1, 1, 3, 5, 11, 43, 53, 133, 0]),
    (9, 8, [1, 3, 5, 5, 29, 17, 47, 173, 479]),
    (9, 13, [1, 3, 3, 11, 3, 1, 109, 9, 69]),
    (9, 16, [1, 1, 1, 5, 17, 39, 23, 5, 343]),
    (9, 22, [1, 3, 1, 5, 25, 15, 31, 103, 499]),
    (9, 25, [1, 1, 1, 11, 11, 17, 63, 105, 183]),
    (9, 44, [1, 1, 5, 11, 9, 29, 97, 231, 363]),
    (9, 47, [1, 1, 5, 15, 19, 45, 41, 7, 383]),
    (9, 52, [1, 3, 7, 7, 31, 19, 83, 137, 221]),
    (9, 55, [1, 1, 1, 3, 23, 15, 111, 223, 83]),
    (9, 59, [1, 1, 5, 13, 31, 15, 55, 25, 161]),
    (9, 62, [1, 1, 3, 13, 25, 47, 39, 87, 257]),
];

/// Binary reflected Gray code `n ^ (n >> 1)`.
#[inline(always)]
pub const fn gray_code(index: u32) -> u32 {
    index ^ (index >> 1)
}

/// Dimension-0 Sobol direction vector `v_b = 1 << (31 - b)`.
#[inline(always)]
pub const fn base_dirs() -> [u32; 32] {
    let mut dirs = [0u32; 32];
    let mut b = 0usize;
    while b < 32 {
        dirs[b] = 1u32 << (31 - b);
        b += 1;
    }
    dirs
}

/// Compute 32-bit Sobol direction numbers from primitive polynomial `(s, a,
/// m_init)` matching Joe & Kuo (2010) and `scipy.stats.qmc.Sobol`.
#[inline(always)]
pub const fn sobol_dirs(s: usize, a: u32, m_init: &[u32]) -> [u32; 32] {
    if s == 0 || m_init.is_empty() {
        return base_dirs();
    }
    let degree = if s <= 32 { s } else { 32 };
    let mut dirs = [0u32; 32];
    let mut i = 1usize;
    while i <= degree {
        let m = if i - 1 < m_init.len() {
            m_init[i - 1]
        } else {
            1
        };
        dirs[i - 1] = m << (32 - i);
        i += 1;
    }
    while i <= 32 {
        let mut next = dirs[i - degree - 1] ^ (dirs[i - degree - 1] >> degree);
        let mut k = 1usize;
        while k < degree {
            let coeff = (a >> (degree - k - 1)) & 1;
            if coeff != 0 {
                next ^= dirs[i - k - 1];
            }
            k += 1;
        }
        dirs[i - 1] = next;
        i += 1;
    }
    dirs
}

/// Built-in `#![no_std]` Joe & Kuo D6 direction vector for coordinate
/// `dim_idx`.
#[inline(always)]
pub const fn joe_kuo(dim_idx: usize) -> [u32; 32] {
    if dim_idx == 0 {
        return base_dirs();
    }
    if dim_idx <= JOE_KUO.len() {
        let (s, a, m_arr) = JOE_KUO[dim_idx - 1];
        let m32 = [
            m_arr[0] as u32,
            m_arr[1] as u32,
            m_arr[2] as u32,
            m_arr[3] as u32,
            m_arr[4] as u32,
            m_arr[5] as u32,
            m_arr[6] as u32,
            m_arr[7] as u32,
            m_arr[8] as u32,
        ];
        return sobol_dirs(s as usize, a as u32, &m32);
    }
    let (_, a, base_m) = JOE_KUO[(dim_idx - 1) % JOE_KUO.len()];
    let s = JOE_KUO[(dim_idx - 1) % JOE_KUO.len()].0 as usize;
    let salt = splitmix64(dim_idx as u64 ^ 0x534f_424f_4c44_4952);
    let mut m32 = [1u32; 9];
    let mut k = 0usize;
    while k < s && k < 9 {
        let mask = (1u32 << (k + 1)) - 1;
        let raw = (base_m[k] as u32) ^ (((salt >> (k * 7)) as u32) & mask);
        m32[k] = (raw | 1) & mask;
        k += 1;
    }
    sobol_dirs(s, a as u32, &m32)
}

/// Stateless bitwise XOR product of Gray code `gray` against `[u32; 32]`
/// direction numbers (`O(1)` per `(c, j)`).
#[inline(always)]
pub const fn sobol_raw(gray: u32, dirs: &[u32; 32]) -> u32 {
    let mut g = gray;
    let mut acc = 0u32;
    while g != 0 {
        let b = g.trailing_zeros() as usize;
        acc ^= dirs[b];
        g &= g - 1;
    }
    acc
}

/// Derive a 32-bit per-dimension Owen scramble seed from `(key, dim_idx)`.
#[inline(always)]
pub const fn owen_seed(key: Key, dim_idx: usize) -> u32 {
    let h = key.fold(TAG_SOBOL).fold(dim_idx as u64).seed();
    (h as u32) ^ ((h >> 32) as u32)
}

/// Laine-Karras / Burley (2020) fast stateless hash-based Owen scramble on a
/// 32-bit Sobol integer, preserving all `(0, m, 1)` dyadic stratifications.
#[inline(always)]
pub const fn owen_scramble(val: u32, seed: u32) -> u32 {
    let mut x = val.reverse_bits();
    x = x.wrapping_add(seed);
    x ^= x.wrapping_mul(0x6c50_b47c);
    x ^= x.wrapping_mul(0xb82f_1e52);
    x ^= x.wrapping_mul(0xc7af_e638);
    x ^= x.wrapping_mul(0x8d22_f6e6);
    x.reverse_bits()
}

/// Stateless 32-bit Sobol word at `(base_idx + cand, dim_idx)` using either a
/// flat `dim * 32` direction buffer (`dirs_flat`) or built-in [`joe_kuo`].
#[inline(always)]
pub fn sobol_word(
    base_idx: u32,
    cand: u32,
    dim_idx: usize,
    dirs_flat: &[u32],
    key: Key,
    scramble: bool,
) -> u32 {
    let g = gray_code(base_idx.wrapping_add(cand));
    let raw = if dirs_flat.len() >= (dim_idx + 1) * 32 {
        let offset = dim_idx * 32;
        let mut rem = g;
        let mut acc = 0u32;
        while rem != 0 {
            let b = rem.trailing_zeros() as usize;
            acc ^= dirs_flat[offset + b];
            rem &= rem - 1;
        }
        acc
    } else {
        let d = joe_kuo(dim_idx);
        sobol_raw(g, &d)
    };
    if scramble {
        owen_scramble(raw, owen_seed(key, dim_idx))
    } else {
        raw
    }
}

/// Stateless Sobol coordinate in `[0, 1)` at `(base_idx + cand, dim_idx)`.
#[inline(always)]
pub fn sobol_unit<T: Real>(
    base_idx: u32,
    cand: u32,
    dim_idx: usize,
    dirs: Option<&[u32; 32]>,
    key: Key,
    scramble: bool,
) -> T {
    let g = gray_code(base_idx.wrapping_add(cand));
    let raw = match dirs {
        Some(d) => sobol_raw(g, d),
        None => {
            let d = joe_kuo(dim_idx);
            sobol_raw(g, &d)
        }
    };
    let word = if scramble {
        owen_scramble(raw, owen_seed(key, dim_idx))
    } else {
        raw
    };
    T::sobol_word(word)
}

/// Stateless Sobol pull evaluation scaled to `[lower[j], upper[j]]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn eval_sobol<T: Real>(
    key: Key,
    lower: &[T],
    upper: &[T],
    dirs: &[[u32; 32]],
    base_idx: u32,
    scramble: bool,
    cand: usize,
    j: usize,
) -> T {
    let u = sobol_unit::<T>(base_idx, cand as u32, j, dirs.get(j), key, scramble);
    lerp_box(lower[j], upper[j], u)
}

/// Stateless masked Sobol pull evaluation (perturbing coordinates via the RAASP
/// Bernoulli + forced-dimension mask while drawing perturbed values from
/// Sobol).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn eval_masked<T: Real>(
    key: Key,
    center: &[T],
    lower: &[T],
    upper: &[T],
    dirs: &[[u32; 32]],
    base_idx: u32,
    num_pert: usize,
    scramble: bool,
    cand: usize,
    j: usize,
) -> T {
    let dim = center.len();
    let key_c = cand_key(key, cand);
    if raasp_perturbs(key_c, j, dim, raasp_prob::<T>(num_pert, dim)) {
        eval_sobol(key, lower, upper, dirs, base_idx, scramble, cand, j)
    } else {
        center[j]
    }
}
