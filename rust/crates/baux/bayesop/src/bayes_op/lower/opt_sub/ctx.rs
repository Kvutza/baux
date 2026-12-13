use super::super::emit::{CastCache, LowerCtx, SpecBag, make_view};
use super::super::opt_ops;
use super::faml::RmtSlots;
use alloc::string::String;
use alloc::vec;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, ValId};
use baux_ir::uop::{DType, TileSchedule};
use baux_semantics::arena::BlockLayout;
use baux_semantics::muon::MEQ_FLOOR;

#[derive(Clone, Copy)]
pub(super) struct RmtDims {
    pub(super) batch: u32,
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) side: u32,
    pub(super) bm: u32,
    pub(super) bside: u32,
    pub(super) bk: u32,
    pub(super) mn: u32,
    pub(super) sk: u32,
    pub(super) kk: u32,
    pub(super) tall: bool,
}

impl RmtDims {
    pub(super) fn new(m: u32, n: u32, rmt: RmtSlots, tag: &str) -> Result<Self, String> {
        let tall = m > n;
        let side = if tall { n } else { m };
        if rmt.dim != side {
            return Err(format!("{tag} basis dim {} != min({m}, {n})", rmt.dim));
        }
        let (batch, k) = (rmt.batch, rmt.rank);
        Ok(Self {
            batch,
            m,
            n,
            k,
            side,
            bm: batch.checked_mul(m).ok_or("RMT stacked rows overflow")?,
            bside: batch
                .checked_mul(side)
                .ok_or("RMT stacked basis rows overflow")?,
            bk: batch.checked_mul(k).ok_or("RMT stacked rank overflow")?,
            mn: m.checked_mul(n).ok_or("RMT matrix size overflow")?,
            sk: side.checked_mul(k).ok_or("RMT basis size overflow")?,
            kk: k * k,
            tall,
        })
    }
}

pub(super) fn rmt_spd(gsched: TileSchedule, gemm_dt: Option<DType>, k: u32) -> TileSchedule {
    let low_spd = matches!(gemm_dt, Some(DType::F16 | DType::Bf16)) && !gsched.use_tensorops;
    let spd_side = if k <= 16 && !gsched.use_tensorops {
        16
    } else {
        32
    };
    TileSchedule {
        bm: spd_side,
        bn: spd_side,
        relax_fp: low_spd,
        ..TileSchedule::default()
    }
}

pub(super) fn rmt_proj(
    ctx: LowerCtx,
    d: RmtDims,
    q_mat: ValId,
    n_mat: ValId,
) -> Result<(LowerCtx, ValId, ValId, ValId), String> {
    let (c_rows, c_cols) = if d.tall { (d.bm, d.k) } else { (d.bk, d.n) };
    let (ctx, c_raw) = ctx.scratch_mat(c_rows, c_cols, "rmt_c")?;
    let (ctx, csq) = ctx.scratch_vec(d.batch, "rmt_csq")?;
    let (ctx, g_c) = ctx.scratch_mat(d.bk, d.k, "rmt_gc")?;
    if d.tall {
        let ctx = ctx.gemm(
            false, false, 1.0, d.batch, d.m, d.k, d.n, n_mat, q_mat, c_raw,
        )?;
        let (ctx, rsq) = ctx.scratch_vec(d.bm, "rmt_crsq")?;
        let ctx = ctx
            .run(
                opt_ops::row_ssq(),
                vec![("m", d.bm), ("n", d.k)],
                vec![],
                vec![c_raw],
                vec![rsq],
            )
            .run(
                opt_ops::block_sum(),
                vec![("m", d.batch), ("n", d.m)],
                vec![],
                vec![rsq],
                vec![csq],
            )
            .gemm_f32(true, false, 1.0, d.batch, d.k, d.k, d.m, c_raw, c_raw, g_c)?;
        Ok((ctx, c_raw, csq, g_c))
    } else {
        let ctx = ctx.gemm(
            true, false, 1.0, d.batch, d.k, d.n, d.m, q_mat, n_mat, c_raw,
        )?;
        let (ctx, rsq) = ctx.scratch_vec(d.bk, "rmt_crsq")?;
        let ctx = ctx
            .run(
                opt_ops::row_ssq(),
                vec![("m", d.bk), ("n", d.n)],
                vec![],
                vec![c_raw],
                vec![rsq],
            )
            .run(
                opt_ops::block_sum(),
                vec![("m", d.batch), ("n", d.k)],
                vec![],
                vec![rsq],
                vec![csq],
            )
            .gemm_f32(false, true, 1.0, d.batch, d.k, d.k, d.n, c_raw, c_raw, g_c)?;
        Ok((ctx, c_raw, csq, g_c))
    }
}

pub(super) fn rmt_lift(
    ctx: LowerCtx,
    d: RmtDims,
    q_mat: ValId,
    c_raw: ValId,
    k_diff: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (c_rows, c_cols) = if d.tall { (d.bm, d.k) } else { (d.bk, d.n) };
    let (ctx, c_diff) = ctx.scratch_mat(c_rows, c_cols, "rmt_cd")?;
    let (ctx, q_cdiff) = ctx.scratch_mat(d.bm, d.n, "rmt_qcd")?;
    let ctx = if d.tall {
        ctx.gemm_f32(
            false, false, 1.0, d.batch, d.m, d.k, d.k, c_raw, k_diff, c_diff,
        )?
        .gemm(
            false, true, 1.0, d.batch, d.m, d.n, d.k, c_diff, q_mat, q_cdiff,
        )?
    } else {
        ctx.gemm_f32(
            false, false, 1.0, d.batch, d.k, d.n, d.k, k_diff, c_raw, c_diff,
        )?
        .gemm(
            false, false, 1.0, d.batch, d.m, d.n, d.k, q_mat, c_diff, q_cdiff,
        )?
    };
    Ok((ctx, q_cdiff))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rmt_track(
    ctx: LowerCtx,
    d: RmtDims,
    rmt: RmtSlots,
    n_mat: ValId,
    c_raw: ValId,
    gscale: ValId,
    spd_steps: u32,
) -> Result<LowerCtx, String> {
    let spd_sched = rmt_spd(ctx.sched, ctx.gemm_dt, d.k);
    let (ctx, q_raw) = ctx.scratch_mat(d.bside, d.k, "rmt_qr")?;
    let ctx = if d.tall {
        ctx.gemm(
            true, false, 1.0, d.batch, d.n, d.k, d.m, n_mat, c_raw, q_raw,
        )?
    } else {
        ctx.gemm(
            false, true, 1.0, d.batch, d.m, d.k, d.n, n_mat, c_raw, q_raw,
        )?
    };
    let (ctx, q_rsq) = ctx.scratch_vec(d.bside, "rmt_qrsq")?;
    let (ctx, q_ssq) = ctx.scratch_vec(d.batch, "rmt_qssq")?;
    let (ctx, g_q) = ctx.scratch_mat(d.bk, d.k, "rmt_gq")?;
    let (ctx, sq_half) = ctx.scratch_mat(d.bk, d.k, "rmt_sqh")?;
    let (ctx, sq_inv) = ctx.scratch_mat(d.bk, d.k, "rmt_sqi")?;
    let (ctx, q_cur) = ctx.scratch_mat(d.bside, d.k, "rmt_qc")?;
    let ctx = ctx
        .run(
            opt_ops::row_ssq(),
            vec![("m", d.bside), ("n", d.k)],
            vec![],
            vec![q_raw],
            vec![q_rsq],
        )
        .run(
            opt_ops::block_sum(),
            vec![("m", d.batch), ("n", d.side)],
            vec![],
            vec![q_rsq],
            vec![q_ssq],
        )
        .gemm_f32(
            true, false, 1.0, d.batch, d.k, d.k, d.side, q_raw, q_raw, g_q,
        )?
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", d.batch), ("dim", d.k), ("steps", spd_steps)],
            vec![1.0e-5, 1.0e-6],
            vec![g_q],
            vec![sq_half, sq_inv],
        )
        .gemm_f32(
            false, false, 1.0, d.batch, d.side, d.k, d.k, q_raw, sq_half, q_cur,
        )?;
    let (ctx, q_next) = ctx.linear(rmt.q_mat)?;
    Ok(ctx.run(
        opt_ops::rmt_qgate(),
        vec![("m", d.batch), ("k", d.sk)],
        vec![],
        vec![rmt.q_mat, q_cur, q_ssq, gscale],
        vec![q_next],
    ))
}

fn rel_norm(
    ctx: LowerCtx,
    d: RmtDims,
    pre: ValId,
    ada_c: ValId,
) -> Result<(LowerCtx, ValId, ValId), String> {
    let an_dt = ctx.gemm_dt.filter(|dt| {
        matches!(dt, DType::F16 | DType::Bf16) && !ctx.sched.use_tensorops && ctx.sched.bm >= 64
    });
    let (ctx, p_rsq) = ctx.scratch_vec(d.bm, "rf_m")?;
    let (ctx, ssq) = ctx.scratch_vec(d.batch, "rf_1")?;
    let (ctx, n_mat) = ctx.scratch_mat(d.bm, d.n, "rf_mn")?;
    let ctx = ctx
        .run(
            opt_ops::row_ssq(),
            vec![("m", d.bm), ("n", d.n)],
            vec![],
            vec![pre],
            vec![p_rsq],
        )
        .run(
            opt_ops::block_sum(),
            vec![("m", d.batch), ("n", d.m)],
            vec![],
            vec![p_rsq],
            vec![ssq],
        );
    let ctx = if let Some(dt) = an_dt {
        let vmn = make_view(&[u64::from(d.bm), u64::from(d.n)], "rf_lo")?;
        let (mut ctx, n_lo) = ctx.scratch(BlockLayout::f16(), vmn);
        ctx.casts.insert((n_mat, dt, false), n_lo);
        ctx.run(
            opt_ops::anorm_dual(dt),
            vec![("m", d.batch), ("n", d.mn)],
            vec![MEQ_FLOOR],
            vec![pre, ssq, ada_c],
            vec![n_mat, n_lo],
        )
    } else {
        ctx.run(
            opt_ops::block_anorm(),
            vec![("m", d.batch), ("n", d.mn)],
            vec![MEQ_FLOOR],
            vec![pre, ssq, ada_c],
            vec![n_mat],
        )
    };
    Ok((ctx, ssq, n_mat))
}

#[allow(clippy::too_many_arguments)]
fn rel_kdiff(
    ctx: LowerCtx,
    d: RmtDims,
    eye: ValId,
    g_c: ValId,
    ssq: ValId,
    ada_c: ValId,
    csq: ValId,
) -> Result<(LowerCtx, ValId, ValId), String> {
    let side = d.side.max(1);
    let s2 = (opt_ops::REL_ALPHA * opt_ops::REL_ALPHA) / (side as f32);
    let inv_bulk = if side > d.k {
        1.0 / ((side - d.k) as f32)
    } else {
        0.0
    };
    let spd_sched = rmt_spd(ctx.sched, ctx.gemm_dt, d.k);
    let (ctx, g_cs) = ctx.scratch_mat(d.bk, d.k, "rf_gcs")?;
    let (ctx, s_half) = ctx.scratch_mat(d.bk, d.k, "rf_sh")?;
    let (ctx, s_inv) = ctx.scratch_mat(d.bk, d.k, "rf_si")?;
    let (ctx, tr_inv) = ctx.scratch_vec(d.batch, "rf_tr")?;
    let (ctx, sinv_sq) = ctx.scratch_vec(d.batch, "rf_ss")?;
    let (ctx, inv_b) = ctx.scratch_vec(d.batch, "rf_ib")?;
    let (ctx, k_diff) = ctx.scratch_mat(d.bk, d.k, "rf_kd")?;
    let ctx = ctx
        .run(
            opt_ops::rmt_shift(),
            vec![("batch", d.batch), ("kk", d.kk)],
            vec![s2],
            vec![g_c, eye],
            vec![g_cs],
        )
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", d.batch), ("dim", d.k), ("steps", 20)],
            vec![1.0e-6, 1.0e-6],
            vec![g_cs],
            vec![s_half, s_inv],
        )
        .run(
            opt_ops::mv_row(),
            vec![("m", d.batch), ("n", d.kk)],
            vec![],
            vec![s_inv, eye],
            vec![tr_inv],
        )
        .run(
            opt_ops::row_ssq(),
            vec![("m", d.batch), ("n", d.kk)],
            vec![],
            vec![s_inv],
            vec![sinv_sq],
        )
        .run(
            opt_ops::rel_invb(),
            vec![("batch", d.batch)],
            vec![s2, inv_bulk, MEQ_FLOOR],
            vec![ssq, ada_c, csq, tr_inv, sinv_sq],
            vec![inv_b],
        )
        .run(
            opt_ops::rel_kdiff(),
            vec![("batch", d.batch), ("kk", d.kk)],
            vec![],
            vec![s_half, inv_b, eye],
            vec![k_diff],
        );
    Ok((ctx, inv_b, k_diff))
}

/// Unified sub-cubic Relativistic Spiked Secant-OptFAML operator
/// (`RelFaml.lean`): fitting-free per-matrix `AdaNs` scale (`RelFaml.mat_ada`),
/// calibrated `s^2 = REL_ALPHA^2 / d` + exact rotation-invariant
/// Rayleigh--Schatten cutoff `b^2 = max(tr(S_inv) / ||S_inv||_F^2,
/// rem / (d - k) + s^2)` (`RelFaml.schatten_cutoff`, `RelFaml.defect_bound`),
/// exact 7-GEMM `spikedRel` (`RelFaml.fuse_eq`) on the smaller side `min(m,
/// n)`, and 1-step online subspace tracking.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rel_faml(
    b: PlanBuilder,
    bag: SpecBag,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    rmt: RmtSlots,
    ada_c: ValId,
    pre: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let d = RmtDims::new(m, n, rmt, "RelFaml")?;
    let ctx = LowerCtx::new(b, bag, CastCache::new(), gsched, gemm_dt);
    let (ctx, ssq, n_mat) = rel_norm(ctx, d, pre, ada_c)?;
    let (ctx, c_raw, csq, g_c) = rmt_proj(ctx, d, rmt.q_mat, n_mat)?;
    let (ctx, inv_b, k_diff) = rel_kdiff(ctx, d, rmt.eye, g_c, ssq, ada_c, csq)?;
    let (ctx, q_cdiff) = rmt_lift(ctx, d, rmt.q_mat, c_raw, k_diff)?;
    let (ctx, u_out) = ctx.scratch_mat(d.bm, d.n, "rf_out")?;
    let ctx = ctx.run(
        opt_ops::rel_fuse(),
        vec![("m", d.batch), ("n", d.mn)],
        vec![],
        vec![n_mat, q_cdiff, inv_b],
        vec![u_out],
    );
    let ctx = rmt_track(ctx, d, rmt, n_mat, c_raw, gscale, 16)?;
    let (nb, nbag, _) = ctx.into_parts();
    Ok((nb, nbag, u_out))
}
