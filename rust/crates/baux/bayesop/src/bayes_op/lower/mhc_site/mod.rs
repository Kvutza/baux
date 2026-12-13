//! Pure-functional (`#![no_std]`) SSA IR lowering for 4-stream Sinkhorn
//! Manifold-Constrained Hyper-Connections (`mHC-4`, arXiv:2512.24880).
//!
//! All kernels use existing `Pattern::Map` / `Pattern::RowReduce` / `Gemm`
//! primitives so CPU, Apple Metal 4, and NVIDIA CUDA TileIR compile and
//! execute identically with zero backend changes.
mod bwd;
mod fwd;
mod nat;
mod slots;
pub(super) use bwd::{MixBwd, emit_mixbwd, mhc_visits, res_depth};
pub(super) use fwd::{emit_sitefwd, mean_pull, stream_mean};
pub(super) use nat::{emit_natmix, emit_natupd};
pub use slots::{MhcTbl, SiteSlots};
pub(super) use slots::{
    SiteGrads, SiteSaved, SiteStep, accum_opt, accum_site, alloc_mtbl, alloc_site, emit_siteupd,
    emit_updbwd, init_site, step_site, stream_init, stream_sum, write_mtbl,
};
