//! Single-source `#![no_std]` training lowering for arbitrary declarative
//! [`GraphSpec`] dense Pre-LN Transformers (`lower_train`, `lower_eval`) and
//! multi-layer discontinuous non-smooth networks (`lower_prox`).
//!
//! Built strictly on the six numerically verified `ir`
//! patterns (`Map`, `RowReduce`, `Gemm`, `SmallSpd`), so CPU, Apple Metal 4,
//! and NVIDIA CUDA TileIR (`sm_80`/`sm_90`/`sm_100`, with `CudaGraph` capture)
//! execute the exact same pure SSA [`CompiledPlan`]:
//! - Zero `[V, V]` Gram matrices (`O(V * D)` tied expectation or Dual Block
//!   Kaczmarz).
//! - Zero `W^T` hidden reads (Dual Block Kaczmarz with `r <= 32` fused SRAM
//!   `ops::spd_tiny` and optional rank-1 mean-spike deflation).
//! - Exact analytical SwiGLU adjoint (`swiglu_bwd`) under `PullMode::Backprop`;
//!   3-point Gauss--Hermite quadrature (`swiglu_gh3`) under derivative-free
//!   modes; closed-form 1D composite Moreau `belief::prox_step` for
//!   `Sign`/`Relu`/`Clamp` in `lower_prox`, with spherical tangent projection
//!   (`ops::rms_tangent`) on RMSNorm.
//! - Zero host readbacks inside the step (`ctrl` slots + pre-commit
//!   `belief::ctrl_guard` gate every parameter update on-device).
mod block;
mod bwd;
mod eval;
mod layout;
mod ops;
mod prox;
mod slots;
mod step;
#[cfg(test)]
mod tests;
pub use super::opt_ops::OptMode;
pub use super::opt_ops::ada_bscale;
pub use super::opt_ops::ada_scale;
pub use super::opt_ops::anorm_dual;
pub use super::opt_ops::block_anorm;
pub use super::opt_ops::col_sqema;
pub use super::opt_ops::gated_copy;
pub use super::opt_ops::gated_mom;
pub use super::opt_ops::gated_norm;
pub use super::opt_ops::gated_polya;
pub use super::opt_ops::gated_step;
pub use super::opt_ops::gs_bproj;
pub use super::opt_ops::gs_edot;
pub use super::opt_ops::gs_mdot;
pub use super::opt_ops::gs_proj;
pub use super::opt_ops::mat_anorm;
pub use super::opt_ops::mat_rnorm;
pub use super::opt_ops::mat_snorm;
pub use super::opt_ops::mnd_apply;
pub use super::opt_ops::mnd_gcols;
pub use super::opt_ops::mnd_grows;
pub use super::opt_ops::mona_ssa;
pub use super::opt_ops::mv_col;
pub use super::opt_ops::mv_init;
pub use super::opt_ops::mv_row;
pub use super::opt_ops::norm_grad;
pub use super::opt_ops::norm_part;
pub use super::opt_ops::norm_sum;
pub use super::opt_ops::rel_fuse;
pub use super::opt_ops::rel_invb;
pub use super::opt_ops::rel_kdiff;
pub use super::opt_ops::rel_mom;
pub use super::opt_ops::rmt_fuse;
pub use super::opt_ops::rmt_kdiff;
pub use super::opt_ops::rmt_qgate;
pub use super::opt_ops::rmt_shift;
pub use super::opt_ops::row_ssq;
pub use super::opt_ops::tied_clip;
pub use super::opt_ops::tied_free;
pub use super::opt_ops::tied_step;
pub use super::opt_ops::tied_tau;
pub use super::opt_ops::vec_sum;
pub use super::opt_sub::RmtSlots;
pub use super::opt_sub::SpikeSlots;
pub use super::opt_sub::StripSlots;
pub use crate::lower::kacz::PullMode;
pub use block::{AttnTables, NormSlots};
pub use eval::{EvalPlan, lower_eval};
#[cfg(test)]
use ops::ROPE_BASE;
pub use ops::{
    attn_pack, attn_unpack, canonical_train, causal_mask, causal_prob, dqkv_join, em_dot, em_score,
    prox_fwd, qkv_rope, swiglu_bwd, swiglu_fwd, swiglu_pull,
};
pub use prox::{ProxCfg, ProxPlan, ProxShape, ProxSlots, lower_prox};
pub use slots::LinSlots;
#[cfg(test)]
use slots::SplitMix;
pub use step::{TrainCfg, TrainPlan, TrainSlots, TrainSource, lower_train, train_source};
