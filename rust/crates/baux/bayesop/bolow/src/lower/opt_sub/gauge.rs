//! Pure-functional (`#![no_std]`) stateless 1-step damped bilateral diagonal
//! gauge whitening (`GaugePolar.lean`), composable around any Stage-3 spectral
//! family (`Polar`, `Spiked`, `Strip`, `Block`, `SpecNorm`) on both single
//! matrices (`batch = 1`) and batched MoE stacks (`batch = E`).

use super::super::emit::{LowerCtx, make_view};
use super::super::opt_ops;
use super::faml::emit_frob;
use ::executor::target::{State, Target};
use ::plan::plan::{PlanBuilder, Sharding, ValId};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::muon::MEQ_FLOOR;

/// Read-only batch-index tables for bilateral diagonal gauge whitening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaugeSlots {
    pub batch: u32,
    pub rows: u32,
    pub cols: u32,
    pub b_row: ValId,
    pub b_col: ValId,
}

/// Allocates read-only batch-index tables for [`GaugeSlots`].
pub fn alloc_gauge(
    b: PlanBuilder,
    batch: u32,
    rows: u32,
    cols: u32,
) -> Result<(PlanBuilder, GaugeSlots), String> {
    let bm = batch.checked_mul(rows).ok_or("gauge rows overflow")?;
    let bn = batch.checked_mul(cols).ok_or("gauge cols overflow")?;
    let vr = make_view(&[u64::from(bm)], "gg_br")?;
    let vc = make_view(&[u64::from(bn)], "gg_bc")?;
    let (b, b_row) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, b_col) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
    Ok((
        b,
        GaugeSlots {
            batch,
            rows,
            cols,
            b_row,
            b_col,
        },
    ))
}

/// Initializes read-only batch-index tables for [`GaugeSlots`].
pub fn init_gauge<T: Target>(st: &mut State<T>, g: GaugeSlots) -> Result<(), T::Err> {
    let b_row: Vec<u32> = (0..g.batch * g.rows).map(|r| r / g.rows.max(1)).collect();
    let b_col: Vec<u32> = (0..g.batch * g.cols).map(|c| c / g.cols.max(1)).collect();
    st.write_u32(g.b_row, &b_row)?;
    st.write_u32(g.b_col, &b_col)
}

/// Intermediate gauge factors returned by [`gauge_enter`] and consumed by
/// [`gauge_exit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaugeCtx {
    pub dr_inv: ValId,
    pub dc_inv: ValId,
}

fn gauge_rows(
    ctx: LowerCtx,
    g: GaugeSlots,
    n_mat: ValId,
) -> Result<(LowerCtx, ValId, ValId), String> {
    let bm = g.batch * g.rows;
    let inv = 1.0 / (g.rows.max(1) as f32);
    let (ctx, r_sq) = ctx.scratch_vec(bm, "gg_rsq")?;
    let (ctx, r_tot) = ctx.scratch_vec(g.batch, "gg_rtot")?;
    let (ctx, dr_inv) = ctx.scratch_vec(bm, "gg_dri")?;
    let (ctx, n_r) = ctx.scratch_mat(bm, g.cols, "gg_nr")?;
    let ctx = ctx
        .run(
            opt_ops::row_ssq(),
            vec![("m", bm), ("n", g.cols)],
            vec![],
            vec![n_mat],
            vec![r_sq],
        )
        .run(
            opt_ops::block_sum(),
            vec![("m", g.batch), ("n", g.rows)],
            vec![],
            vec![r_sq],
            vec![r_tot],
        )
        .run(
            opt_ops::poly_gvec(),
            vec![("m", bm), ("batch", g.batch)],
            vec![inv],
            vec![r_sq, r_tot, g.b_row],
            vec![dr_inv],
        )
        .run(
            opt_ops::poly_grow(),
            vec![("m", bm), ("n", g.cols)],
            vec![],
            vec![n_mat, dr_inv],
            vec![n_r],
        );
    Ok((ctx, dr_inv, n_r))
}

fn gauge_cols(
    ctx: LowerCtx,
    g: GaugeSlots,
    n_r: ValId,
) -> Result<(LowerCtx, ValId, ValId), String> {
    let (bm, bn) = (g.batch * g.rows, g.batch * g.cols);
    let inv = 1.0 / (g.cols.max(1) as f32);
    let (ctx, c_sq) = ctx.scratch_mat(g.batch, g.cols, "gg_csq")?;
    let (ctx, c_tot) = ctx.scratch_vec(g.batch, "gg_ctot")?;
    let (ctx, dc_inv) = ctx.scratch_vec(bn, "gg_dci")?;
    let (ctx, n_w0) = ctx.scratch_mat(bm, g.cols, "gg_nw0")?;
    let ctx = ctx
        .run(
            opt_ops::poly_cssq(),
            vec![("batch", g.batch), ("side", g.rows), ("big", g.cols)],
            vec![],
            vec![n_r],
            vec![c_sq],
        )
        .run(
            opt_ops::block_sum(),
            vec![("m", g.batch), ("n", g.cols)],
            vec![],
            vec![c_sq],
            vec![c_tot],
        )
        .run(
            opt_ops::poly_gvec(),
            vec![("m", bn), ("batch", g.batch)],
            vec![inv],
            vec![c_sq, c_tot, g.b_col],
            vec![dc_inv],
        )
        .run(
            opt_ops::poly_gcol(),
            vec![("m", bm), ("n", g.cols), ("batch", g.batch)],
            vec![],
            vec![n_r, dc_inv, g.b_row],
            vec![n_w0],
        );
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (b, bag, n_w) = emit_frob(b, bag, g.batch, g.rows, g.cols, MEQ_FLOOR, n_w0)?;
    Ok((LowerCtx::new(b, bag, casts, sched, gemm_dt), dc_inv, n_w))
}

/// Applies damped inverse-RMS bilateral gauge whitening to `pre`, returning
/// `(ctx, gauge_ctx, whitened)`.
pub fn gauge_enter(
    ctx: LowerCtx,
    g: GaugeSlots,
    pre: ValId,
) -> Result<(LowerCtx, GaugeCtx, ValId), String> {
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (b, bag, n_mat) = emit_frob(b, bag, g.batch, g.rows, g.cols, MEQ_FLOOR, pre)?;
    let ctx = LowerCtx::new(b, bag, casts, sched, gemm_dt);
    let (ctx, dr_inv, n_r) = gauge_rows(ctx, g, n_mat)?;
    let (ctx, dc_inv, n_w) = gauge_cols(ctx, g, n_r)?;
    Ok((ctx, GaugeCtx { dr_inv, dc_inv }, n_w))
}

/// Pulls Stage-3 spectral output `u_w` back through the bilateral diagonal
/// gauge and preserves exact Frobenius norm `||u_out||_F == ||u_w||_F`.
pub fn gauge_exit(
    ctx: LowerCtx,
    g: GaugeSlots,
    gc: GaugeCtx,
    u_w: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let bm = g.batch * g.rows;
    let (ctx, u_p) = ctx.scratch_mat(bm, g.cols, "gg_up")?;
    let (ctx, uw_sq) = ctx.scratch_vec(g.batch, "gg_uwsq")?;
    let (ctx, up_sq) = ctx.scratch_vec(g.batch, "gg_upsq")?;
    let (ctx, u_out) = ctx.scratch_mat(bm, g.cols, "gg_uo")?;
    let ctx = ctx.run(
        opt_ops::poly_gpull(),
        vec![("m", bm), ("n", g.cols), ("batch", g.batch)],
        vec![],
        vec![u_w, gc.dr_inv, gc.dc_inv, g.b_row],
        vec![u_p],
    );
    let mn = g.rows.saturating_mul(g.cols);
    let ctx = if g.batch >= 8 || mn <= 16_384 {
        ctx.run(
            opt_ops::row_ssq(),
            vec![("m", g.batch), ("n", mn)],
            vec![],
            vec![u_w],
            vec![uw_sq],
        )
        .run(
            opt_ops::row_ssq(),
            vec![("m", g.batch), ("n", mn)],
            vec![],
            vec![u_p],
            vec![up_sq],
        )
    } else {
        let (ctx, uw_r) = ctx.scratch_vec(bm, "gg_uwr")?;
        let (ctx, up_r) = ctx.scratch_vec(bm, "gg_upr")?;
        ctx.run(
            opt_ops::row_ssq(),
            vec![("m", bm), ("n", g.cols)],
            vec![],
            vec![u_w],
            vec![uw_r],
        )
        .run(
            opt_ops::block_sum(),
            vec![("m", g.batch), ("n", g.rows)],
            vec![],
            vec![uw_r],
            vec![uw_sq],
        )
        .run(
            opt_ops::row_ssq(),
            vec![("m", bm), ("n", g.cols)],
            vec![],
            vec![u_p],
            vec![up_r],
        )
        .run(
            opt_ops::block_sum(),
            vec![("m", g.batch), ("n", g.rows)],
            vec![],
            vec![up_r],
            vec![up_sq],
        )
    }
    .run(
        opt_ops::poly_fmatch(),
        vec![("m", bm), ("n", g.cols), ("batch", g.batch)],
        vec![],
        vec![u_p, uw_sq, up_sq, g.b_row],
        vec![u_out],
    );
    Ok((ctx, u_out))
}
