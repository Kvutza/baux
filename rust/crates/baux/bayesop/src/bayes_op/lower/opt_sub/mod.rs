//! Pure-functional (`#![no_std]`) architecture-independent optimizer
//! sub-lowerers (`opt_sub`): Frobenius / `AdaNs` normalization, `MetricGS`
//! tangent projection, spectral norm, `[FTU23]` `SpikeWhitener`, `RmtPolar`,
//! `RelFaml`, `StripPolar`, and `TiedAlias` embedding LMO.
//!
//! Depends ONLY on `emit` and `opt_ops` (zero imports from `update`,
//! `lower_ir`, `lower_mhc`, or `lower_stream`), keeping the lowering module
//! graph strictly acyclic.
mod ctx;
mod faml;
mod norm;
mod poly;
mod spike;
mod strip;
mod tall;
use alloc::vec;
use alloc::vec::Vec;
use baux_semantics::real::Real;

pub(crate) use ctx::rel_faml;
pub use faml::RmtSlots;
pub(crate) use faml::{alloc_rmt, emit_afrob, emit_frob, emit_snorm, init_rmt, rmt_polar};
pub use norm::SpikeSlots;
pub(crate) use norm::{KronArgs, apply_half, apply_spike, kron_pre, warm_spike};
pub use poly::PolySlots;
pub(crate) use poly::{alloc_poly, init_poly, poly_polar, poly_raw};
pub(crate) use spike::{alloc_spike, emit_halfcore, emit_mgs, emit_tied, init_spike};
pub use strip::StripSlots;
pub(crate) use strip::{alloc_strip, init_strip, strip_polar};
pub(crate) use tall::{emit_pvec, emit_rowpoly};

#[cfg(test)]
pub(super) use strip::strip_split;

/// Factors `side = p_cnt * block` with contiguous block height `block <= 32`
/// closest to `target.clamp(4, 32)` (returns `(side, 1)` when `side <= 32`,
/// and `(1, side)` for prime `side > 32`).
pub(crate) fn poly_split(side: u32, target: u32) -> (u32, u32) {
    let s = side.max(1);
    if s <= 32 {
        return (s, 1);
    }
    let want = target.clamp(4, 32);
    let mut best = 1u32;
    let mut best_d = u32::MAX;
    for cand in 2..=32u32 {
        if s.is_multiple_of(cand) {
            let dist = cand.abs_diff(want);
            if dist < best_d || (dist == best_d && cand > best) {
                best = cand;
                best_d = dist;
            }
        }
    }
    (best, s / best)
}

/// Auto `O(log D)` rank/block sizing: `ceil(log2(side))` clamped to `4..=32`
/// (`PolyPolar.polylog`).
pub(crate) fn poly_logk(side: u32) -> u32 {
    (32 - side.max(2).saturating_sub(1).leading_zeros()).clamp(4, 32)
}

/// Safe `O(log D)` spike-subspace width: defaults to `2 * ceil(log2(side))`
/// and caps at `side / 2` so small matrices never saturate
/// (`PolyPolar.white_orth`).
pub(crate) fn poly_ksize(side: u32, rank: u32) -> u32 {
    let cap = (side / 2).clamp(1, 32);
    if rank == 0 {
        (2 * poly_logk(side)).clamp(4, 32).min(cap)
    } else {
        rank.clamp(1, cap)
    }
}

/// Tensor-Core-aligned `O(log D)` input-covariance whitener rank for dense
/// forward-whitened `PolyPolar` (`16` when `dim >= 32`, else `dim / 2`).
pub(crate) fn poly_srank(dim: u32, rank: u32) -> u32 {
    let cap = (dim / 2).clamp(1, 32);
    if rank == 0 {
        if dim >= 32 { 16 } else { cap }
    } else {
        rank.clamp(1, cap)
    }
}

/// Builds a delocalized `side x k` orthonormal DCT-II frame (`Q_0^T Q_0 = I_k`)
/// tiled `batch` times along rows, guaranteeing nonzero overlap with every
/// sparse or dense spike on Step 0 (`PolyPolar.refresh_exact`).
pub(super) fn dct_frame(batch: u32, side: u32, k: u32) -> Vec<f32> {
    let (s, kk) = (side.max(1) as usize, k.max(1) as usize);
    let pi = core::f64::consts::PI;
    let inv_s = Real::sqrt(1.0 / (s as f64));
    let inv_2 = Real::sqrt(2.0 / (s as f64));
    let mut one = vec![0.0f32; s * kk];
    for r in 0..s {
        for j in 0..kk {
            let val = if j == 0 {
                inv_s
            } else {
                let ang = pi * ((2 * r + 1) as f64) * (j as f64) / ((2 * s) as f64);
                inv_2 * Real::cos(ang)
            };
            one[r * kk + j] = val as f32;
        }
    }
    let mut out = Vec::with_capacity((batch as usize) * s * kk);
    for _ in 0..batch {
        out.extend_from_slice(&one);
    }
    out
}
