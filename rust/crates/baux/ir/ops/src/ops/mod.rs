//! Canonical shape-polymorphic kernel library, written once in `baux::ir`.
//!
//! Every kernel is a pure `KernelSpec` over symbolic dimensions (no model size
//! is hardcoded) and covers one of the five patterns. Conventions shared with
//! the evaluator and emitters in `cpu`:
//!
//! - `Expr::BufRowCol` broadcasts by buffer shape: `Scalar` -> `0`, `Vec(d)` ->
//!   column index when `d` is the pattern's column dim, else row index, `Mat(_,
//!   n)` -> `row * n + col`.
//! - `Map`/`RowReduce` stores use the same shape-directed indexing.
//! - `RowReduce::out_buf` receives the raw reduction; `post` stores are run for
//!   every column of the row with `Expr::RedVal` bound.
//! - Scalar `0` of `flash_attn` is the logit scale `1 / sqrt(head_dim)`.

use alloc::vec;
use alloc::vec::Vec;

use super::uop::{KernelSpec, ReduceOp, TileSchedule};

mod attn;
mod build;
mod diff;
mod gemm;
mod loss;
mod math;
mod zaya;

pub use attn::{
    canvas_pull, em_credit, flash_attn, flash_canvas, flash_dot, flash_lse, flash_pull, gqa_sum,
    sparse_attn, sparse_bwd, sparse_hbwd, sparse_lse, sparse_pull, sparse_sbwd,
};
pub use diff::{
    diff_apply, diff_blend, diff_max, diff_pool, diff_prob, diff_proj, diff_scale, diff_scatter,
    diff_score, diff_sum,
};
pub use gemm::{
    Accum, GemmMode, bgemm, bgemm_bf16, bgemm_dtype, bgemm_half, bgemm_splitk, cast_bf16,
    cast_dtype, cast_f16, cast_f32, cast_trans, gemm_epilogue, ragged_gemm, splitk_sum,
};
pub use loss::{
    axis_stats, embed_gather, gaussian_nll, huber_loss, knn_dist, lbl_accum, nll_loss,
    pinball_loss, quantile_pull, quantile_solve, row_accum, scan_lin, segment_reduce,
    softmax_delta,
};
pub use math::{
    axpby, ftu_apply, ftu_core, ftu_half, ftu_tau, lse_max, lse_row, muon_mom, muon_norm,
    polya_gamma, polya_prec, polya_step, rms_norm, rms_tangent, spd_congruence, spd_rownorm,
    spd_tiny,
};
pub use zaya::{
    add_bias, cca_combine, cca_dconv, cca_eda, cca_gconv, cca_gelu, cca_knn, cca_kres, cca_proj,
    cca_qkn, cca_qres, cca_rgate, cca_rope, cca_rscale, cca_silu, cca_smax, cca_soft, cca_vdel,
};

fn core_ops() -> Vec<KernelSpec> {
    vec![
        math::axpby(),
        math::ftu_core(),
        math::ftu_half(),
        math::ftu_apply(),
        math::ftu_tau(),
        gemm::cast_f16(),
        gemm::cast_bf16(),
        math::polya_step(),
        math::polya_gamma(),
        math::polya_prec(),
        math::rms_tangent(),
        math::spd_congruence(),
        math::spd_rownorm(),
        loss::quantile_solve(),
        loss::quantile_pull(),
        loss::nll_loss(),
        loss::softmax_delta(),
        math::muon_mom(),
        math::lse_max(),
        math::lse_row(),
        math::rms_norm(),
        math::muon_norm(),
        loss::gaussian_nll(),
        loss::pinball_loss(),
        loss::huber_loss(),
    ]
}

fn tail_ops(sched: TileSchedule) -> Vec<KernelSpec> {
    vec![
        loss::lbl_accum(),
        loss::row_accum(),
        attn::flash_attn(false, sched),
        attn::flash_attn(true, sched),
        attn::flash_canvas(sched),
        attn::flash_lse(true, sched),
        attn::flash_dot(),
        attn::flash_pull(true, sched),
        attn::canvas_pull(sched),
        gemm::ragged_gemm(false, false, sched),
        gemm::ragged_gemm(true, false, sched),
        attn::sparse_attn(true, sched),
        attn::sparse_lse(true, sched),
        loss::embed_gather(),
        gemm::gemm_epilogue(sched),
        loss::axis_stats(),
        attn::sparse_pull(true, sched),
        attn::sparse_bwd(true, sched),
        attn::sparse_hbwd(true, sched),
        attn::gqa_sum(),
        loss::segment_reduce(ReduceOp::Sum),
        loss::scan_lin(),
        diff::diff_blend(),
        diff::diff_scale(),
        diff::diff_apply(),
        diff::diff_max(),
        diff::diff_score(),
        diff::diff_sum(),
        diff::diff_prob(),
        diff::diff_pool(),
        diff::diff_proj(),
        diff::diff_scatter(),
        loss::knn_dist(),
        attn::em_credit(true, sched),
        math::spd_tiny(sched),
    ]
}

/// All canonical shape-polymorphic kernels in BAUX.
pub fn canonical_ops() -> Vec<KernelSpec> {
    let sched = TileSchedule::default();
    let mut ops = core_ops();
    for accum in [false, true] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            ops.push(gemm::bgemm(ta, tb, accum, sched));
        }
    }
    ops.extend(tail_ops(sched));
    ops.extend(zaya::zaya_ops());
    ops
}
