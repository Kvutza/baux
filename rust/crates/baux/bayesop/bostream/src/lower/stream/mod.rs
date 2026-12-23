//! Single-source SSA IR lowering for `1M`-context (`chunk_rows`, e.g.
//! `256 x 4,096 = 1,048,576` tokens) **1-stream residual sparse-MoE** streaming
//! forward & reverse cross-chunk `dK, dV` pullback (`StreamPlan`,
//! `lower_stream`) with strictly bounded `O(chunk_rows * d_model)` TLSF
//! scratch arena memory.
//!
//! Architecture distinction: `bostream` is a single-stream residual Pre-LN
//! attention + hash-routed sparse-MoE architecture (plain `ops::axpby`
//! residuals, no 4-stream `mHC4` Sinkhorn hyper-connections, no shared expert,
//! and no learned router). For full 4-stream `mHC4` streaming (preserving
//! `attn_site`/`moe_site`, shared SwiGLU expert, learned router,
//! `quest_route`, and `MhcSource`/`Recipe::Fuse`), use `bomhc::lower_mhc` with
//! `context > chunk_rows`.
//!
//! Grounded in `BauxResearch.Optimization.BayesOp.chunk_exact` / `chunk_fact`
//! and uniform without-replacement Horvitz-Thompson shortlist readouts:
//! - Forward sweep (`c in 0..num_chunks`, `run_prefix(fwd_steps)`): writes each
//!   chunk's YaRN-rotated `(K_c, V_c)` into persistent `(k_cache, v_cache)` via
//!   zero-atomic `ops::lbl_accum`, gathers `O(chunk_rows)` PISA past-window
//!   blocks, runs causal `ops::sparse_attn`, hash-routed Top-K SwiGLU MoE
//!   (`ops::ragged_gemm`), optional Moreau `prox_fwd`, and shortlist NLL
//!   accumulation.
//! - Reverse sweep (`c in (0..num_chunks).rev()`, `run()`): rematerializes
//!   chunk `c`'s activations in `O(chunk_rows * d_model)` scratch with frozen
//!   weights, runs `ops::sparse_pull(true, ...)` over the `[chunk_rows, 2 *
//!   chunk_rows]` PISA window, merges cross-chunk `(dK, dV)` credits from
//!   future chunks `> c`, scatters past-window `(dK, dV)` credits to `< c` via
//!   `ops::lbl_accum`, accumulates parameter gradients on-device, and commits
//!   all updates on-device at `c == 0`.
mod bwd;
mod fwd;
mod layout;
mod plan;
#[cfg(test)]
mod tests;
pub use crate::lower::pisa::WinPisa;
pub use crate::lower::pisa::blk_kmean;
pub use crate::lower::pisa::blk_qmean;
pub use crate::lower::pisa::blk_tables;
pub use crate::lower::pisa::col_gather;
pub use crate::lower::pisa::dkv_cur;
pub use crate::lower::pisa::dkv_past;
pub use crate::lower::pisa::grad_accum;
pub use crate::lower::pisa::phase_diff;
pub use crate::lower::pisa::quest_route;
pub use crate::lower::pisa::scale_mat;
pub use crate::lower::pisa::stream_guard;
pub use crate::lower::pisa::stream_pisa;
pub use crate::lower::pisa::win_pack;
pub use layout::{StreamLayer, StreamSlots};
pub use plan::{StreamPlan, lower_stream};
