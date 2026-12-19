//! Single-source `#![no_std]` batched Local Ordinary Kriging (`laGP`, Gramacy
//! & Apley 2015) and Stage-1 Lipschitz cone filter expressed directly in
//! `crate::ir` +
//! [`CompiledPlan`](crate::plan::CompiledPlan).
//!
//! Compiles identically to CPU, Apple Metal 4, and NVIDIA CUDA TileIR
//! (`sm_80`/`sm_90`/`sm_100`) using fused exact 24-bit IEEE-754 FP32 pairwise
//! squared-distance + correlation kernels (`krig_dist`, `krig_qdist` — zero
//! origin cancellation, zero 10-bit TF32 truncation, bit-exact `k(x, x) = 1.0`
//! on duplicates), `ops::spd_tiny` (`Pattern::SmallSpd` with 6-term Ozaki
//! exact-FP32 TF32 splitting and unsymmetrized gauge-invariant `Q` on CUDA) for
//! fused SRAM `[Q, k, k]` inversion (`k <= 32`), exact FP32
//! `RowReduce` solves (`krig_rsum`, `krig_mv`, `krig_dot`), and
//! `tr(K_corr (K_corr + eta I)^{-1}) = k - eta * tr(A^{-1})` for exact `1.000x`
//! duplicate-point immunity.

mod kernels;
mod lower;

pub use kernels::{
    canonical_krig, krig_cone, krig_dist, krig_dot, krig_mv, krig_pred, krig_qdist, krig_rsum,
    krig_trace, krig_ycent, krig_ymean,
};
pub use lower::{KrigCfg, KrigPlan, KrigShape, KrigSlots, krig_indices, lower_krig};

#[cfg(test)]
mod tests;
