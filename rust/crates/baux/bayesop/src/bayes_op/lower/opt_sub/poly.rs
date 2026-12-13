use super::super::emit::{self, CastCache, LowerCtx, make_view};
use super::ctx::rmt_spd;
use super::faml::{RmtSlots, alloc_rmt, emit_frob};
use super::strip::{alloc_bflip, strip_flip};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, Sharding, ValId};
use baux_ir::target::{State, Target};
use baux_ir::uop::{DType, TileSchedule};
use baux_semantics::arena::BlockLayout;
use baux_semantics::muon::MEQ_FLOOR;

/// Universal dimensionless relativistic shift squared (`alpha = 1/4`,
/// `alpha^2 = 1/16`, `PolyPolar.relstrip_iso`): isotropic singular values map
/// to `1 / sqrt(1 + alpha^2) = 0.970` (`94.1%` squared Frobenius energy vs
/// exact polar) while late-training tail directions (`0.25 / sqrt(d)`) keep
/// `0.707` spectral gain without losing width-invariance (`s = alpha /
/// sqrt(d)`).
pub(crate) const POLY_ALPHA2: f32 = 1.0 / 16.0;

/// Persistent SSA handles for Zero-Lag Spiked-Block Relativistic Polar
/// (`PolyPolar.lean`): thin online spike basis `rmt` (initialized to a
/// delocalized DCT-II orthonormal frame) plus read-only contiguous block-row
/// shift tables (`eye_b`, `b_mat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolySlots {
    pub rmt: RmtSlots,
    pub block: u32,
    pub p_cnt: u32,
    pub big: u32,
    pub b_row: ValId,
    pub b_col: ValId,
    pub eye_b: ValId,
    pub b_mat: ValId,
    pub b_fwd: Option<ValId>,
    pub b_rev: Option<ValId>,
}

fn alloc_bidx(
    b: PlanBuilder,
    batch: u32,
    side: u32,
    big: u32,
) -> Result<(PlanBuilder, ValId, ValId), String> {
    let bside = batch.checked_mul(side).ok_or("PolyPolar rows overflow")?;
    let bbig = batch.checked_mul(big).ok_or("PolyPolar cols overflow")?;
    let vbr = emit::make_view(&[u64::from(bside)], "pl_br")?;
    let vbc = emit::make_view(&[u64::from(bbig)], "pl_bc")?;
    let (b, b_row) = b.persistent(BlockLayout::f32(), vbr, Sharding::Replicated);
    let (b, b_col) = b.persistent(BlockLayout::f32(), vbc, Sharding::Replicated);
    Ok((b, b_row, b_col))
}

/// Allocates persistent SSA slots for [`OptMode::PolyPolar`].
pub(crate) fn alloc_poly(
    b: PlanBuilder,
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    target_blk: u32,
) -> Result<(PlanBuilder, PolySlots), String> {
    let (tall, side, big) = (in_dim > out_dim, in_dim.min(out_dim), in_dim.max(out_dim));
    let k = super::poly_ksize(side, rank);
    let blk = if target_blk == 0 {
        (2 * super::poly_logk(side)).clamp(4, 32)
    } else {
        target_blk
    };
    let (b, rmt) = alloc_rmt(b, batch, in_dim, out_dim, k)?;
    let (block, p_cnt) = super::poly_split(side, blk);
    let bp = batch
        .checked_mul(p_cnt)
        .ok_or("PolyPolar blocks overflow")?;
    let veb = emit::make_view(&[u64::from(block * block)], "pl_eb")?;
    let vbm = emit::make_view(&[u64::from(bp)], "pl_bm")?;
    let (b, eye_b) = b.persistent(BlockLayout::f32(), veb, Sharding::Replicated);
    let (b, b_mat) = b.persistent(BlockLayout::f32(), vbm, Sharding::Replicated);
    let (b, b_row, b_col) = alloc_bidx(b, batch, side, big)?;
    let (b, b_fwd, b_rev) = alloc_bflip(b, tall, batch, side, big)?;
    Ok((
        b,
        PolySlots {
            rmt,
            block,
            p_cnt,
            big,
            b_row,
            b_col,
            eye_b,
            b_mat,
            b_fwd,
            b_rev,
        },
    ))
}

/// Initializes [`PolySlots`] with delocalized orthonormal DCT-II basis `q_mat`,
/// identity templates `eye` / `eye_b`, and block-to-matrix index table `b_mat`.
pub(crate) fn init_poly<T: Target>(st: &mut State<T>, pl: PolySlots) -> Result<(), T::Err> {
    let k = pl.rmt.rank as usize;
    let mut eye = vec![0.0f32; k * k];
    for j in 0..k {
        eye[j * k + j] = 1.0;
    }
    st.write_f32(pl.rmt.eye, &eye)?;
    let q = super::dct_frame(pl.rmt.batch, pl.rmt.dim, pl.rmt.rank);
    st.write_f32(pl.rmt.q_mat, &q)?;
    let bb = pl.block as usize;
    let mut eye_b = vec![0.0f32; bb * bb];
    for j in 0..bb {
        eye_b[j * bb + j] = 1.0;
    }
    st.write_f32(pl.eye_b, &eye_b)?;
    let bp = (pl.rmt.batch * pl.p_cnt) as usize;
    let b_mat: Vec<u32> = (0..bp).map(|r| (r as u32) / pl.p_cnt.max(1)).collect();
    st.write_u32(pl.b_mat, &b_mat)?;
    let side = pl.rmt.dim;
    let b_row: Vec<u32> = (0..pl.rmt.batch * side).map(|r| r / side).collect();
    st.write_u32(pl.b_row, &b_row)?;
    let b_col: Vec<u32> = (0..pl.rmt.batch * pl.big).map(|c| c / pl.big).collect();
    st.write_u32(pl.b_col, &b_col)?;
    if let Some(bf) = pl.b_fwd {
        let idx: Vec<u32> = (0..pl.rmt.batch * side).map(|i| i / side).collect();
        st.write_u32(bf, &idx)?;
    }
    if let Some(br) = pl.b_rev {
        let idx: Vec<u32> = (0..pl.rmt.batch * pl.big).map(|i| i / pl.big).collect();
        st.write_u32(br, &idx)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct PolyDims {
    batch: u32,
    side: u32,
    big: u32,
    k: u32,
    block: u32,
    b_side: u32,
    b_big: u32,
    b_k: u32,
    b_p: u32,
    sk: u32,
    kk: u32,
    bb: u32,
    bp_b: u32,
    tall: bool,
}

impl PolyDims {
    fn new(m: u32, n: u32, pl: PolySlots) -> Result<Self, String> {
        let (batch, tall, side, big) = (pl.rmt.batch, m > n, m.min(n), m.max(n));
        if pl.rmt.dim != side || pl.block * pl.p_cnt != side {
            return Err(format!(
                "PolyPolar dim mismatch: dim {} vs {side}, {} * {}",
                pl.rmt.dim, pl.p_cnt, pl.block
            ));
        }
        let (k, block, p_cnt) = (pl.rmt.rank, pl.block, pl.p_cnt);
        let b_p = batch
            .checked_mul(p_cnt)
            .ok_or("PolyPolar blocks overflow")?;
        Ok(Self {
            batch,
            side,
            big,
            k,
            block,
            b_side: batch.checked_mul(side).ok_or("PolyPolar rows overflow")?,
            b_big: batch.checked_mul(big).ok_or("PolyPolar cols overflow")?,
            b_k: batch.checked_mul(k).ok_or("PolyPolar rank overflow")?,
            b_p,
            sk: side.checked_mul(k).ok_or("PolyPolar basis overflow")?,
            kk: k * k,
            bb: block * block,
            bp_b: b_p
                .checked_mul(block)
                .ok_or("PolyPolar block rows overflow")?,
            tall,
        })
    }
}

fn poly_refresh(
    ctx: LowerCtx,
    d: PolyDims,
    pl: PolySlots,
    n_mat: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let spd_sched = rmt_spd(ctx.sched, ctx.gemm_dt, d.k);
    let v_kb = make_view(&[u64::from(d.b_k), u64::from(d.big)], "pl_kb")?;
    let v_kk = make_view(&[u64::from(d.b_k), u64::from(d.k)], "pl_kk")?;
    let v_sk = make_view(&[u64::from(d.b_side), u64::from(d.k)], "pl_sk")?;
    let (ctx, [v_mat, v_orth]) = ctx.scratch_n(BlockLayout::f32(), [v_kb; 2]);
    let (ctx, [g_v, vh, vi, g_q, sq_half, sq_inv]) = ctx.scratch_n(BlockLayout::f32(), [v_kk; 6]);
    let (ctx, [q_raw, q_cur, q_use]) = ctx.scratch_n(BlockLayout::f32(), [v_sk; 3]);
    let (ctx, q_ssq) = ctx.scratch_vec(d.batch, "pl_qssq")?;
    let (ctx, q_next) = ctx.linear(pl.rmt.q_mat)?;
    let ctx = ctx
        .gemm(
            true,
            false,
            1.0,
            d.batch,
            d.k,
            d.big,
            d.side,
            pl.rmt.q_mat,
            n_mat,
            v_mat,
        )?
        .gemm_f32(
            false, true, 1.0, d.batch, d.k, d.k, d.big, v_mat, v_mat, g_v,
        )?
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", d.batch), ("dim", d.k), ("steps", 15)],
            vec![1.0e-5, 1.0e-6],
            vec![g_v],
            vec![vh, vi],
        )
        .gemm_f32(
            false, false, 1.0, d.batch, d.k, d.big, d.k, vh, v_mat, v_orth,
        )?
        .gemm(
            false, true, 1.0, d.batch, d.side, d.k, d.big, n_mat, v_orth, q_raw,
        )?
        .run(
            super::super::opt_ops::row_ssq(),
            vec![("m", d.batch), ("n", d.sk)],
            vec![],
            vec![q_raw],
            vec![q_ssq],
        )
        .gemm_f32(
            true, false, 1.0, d.batch, d.k, d.k, d.side, q_raw, q_raw, g_q,
        )?
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", d.batch), ("dim", d.k), ("steps", 15)],
            vec![1.0e-5, 1.0e-6],
            vec![g_q],
            vec![sq_half, sq_inv],
        )
        .gemm_f32(
            false, false, 1.0, d.batch, d.side, d.k, d.k, q_raw, sq_half, q_cur,
        )?
        .run(
            super::super::opt_ops::poly_qpair(),
            vec![("m", d.batch), ("k", d.sk)],
            vec![],
            vec![pl.rmt.q_mat, q_cur, q_ssq, gscale],
            vec![q_next, q_use],
        );
    Ok((ctx, q_use))
}

fn poly_spike(
    ctx: LowerCtx,
    d: PolyDims,
    pl: PolySlots,
    q_use: ValId,
    n_mat: ValId,
    s2: f32,
) -> Result<(LowerCtx, [ValId; 4]), String> {
    let spd_sched = rmt_spd(ctx.sched, ctx.gemm_dt, d.k);
    let v_kb = make_view(&[u64::from(d.b_k), u64::from(d.big)], "pl_ckb")?;
    let v_kk = make_view(&[u64::from(d.b_k), u64::from(d.k)], "pl_ckk")?;
    let v_ba = make_view(&[u64::from(d.batch)], "pl_cba")?;
    let (ctx, [c_raw, c_sp]) = ctx.scratch_n(BlockLayout::f32(), [v_kb; 2]);
    let (ctx, [g_c, g_cs, s_half, s_inv]) = ctx.scratch_n(BlockLayout::f32(), [v_kk; 4]);
    let (ctx, [csq, inv_ssq]) = ctx.scratch_n(BlockLayout::f32(), [v_ba; 2]);
    let kb = d.k.saturating_mul(d.big);
    let ctx = ctx
        .gemm(
            true, false, 1.0, d.batch, d.k, d.big, d.side, q_use, n_mat, c_raw,
        )?
        .run(
            super::super::opt_ops::row_ssq(),
            vec![("m", d.batch), ("n", kb)],
            vec![],
            vec![c_raw],
            vec![csq],
        )
        .gemm_f32(
            false, true, 1.0, d.batch, d.k, d.k, d.big, c_raw, c_raw, g_c,
        )?
        .run(
            super::super::opt_ops::rmt_shift(),
            vec![("batch", d.batch), ("kk", d.kk)],
            vec![s2],
            vec![g_c, pl.rmt.eye],
            vec![g_cs],
        )
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", d.batch), ("dim", d.k), ("steps", 15)],
            vec![1.0e-6, 1.0e-6],
            vec![g_cs],
            vec![s_half, s_inv],
        )
        .run(
            super::super::opt_ops::row_ssq(),
            vec![("m", d.batch), ("n", d.kk)],
            vec![],
            vec![s_inv],
            vec![inv_ssq],
        )
        .gemm_f32(
            false, false, 1.0, d.batch, d.k, d.big, d.k, s_half, c_raw, c_sp,
        )?;
    Ok((ctx, [c_raw, csq, c_sp, inv_ssq]))
}

#[allow(clippy::too_many_arguments)]
fn poly_bulk(
    ctx: LowerCtx,
    d: PolyDims,
    pl: PolySlots,
    q_use: ValId,
    n_mat: ValId,
    sp: [ValId; 4],
    s2: f32,
) -> Result<(LowerCtx, ValId), String> {
    let [c_raw, csq, c_sp, inv_ssq] = sp;
    let inv_rem = if d.side > d.k {
        1.0 / ((d.side - d.k) as f32)
    } else {
        0.0
    };
    let spd_sched = rmt_spd(ctx.sched, ctx.gemm_dt, d.block);
    let v_sb = make_view(&[u64::from(d.b_side), u64::from(d.big)], "pl_sb")?;
    let v_bb = make_view(&[u64::from(d.bp_b), u64::from(d.block)], "pl_bb")?;
    let v_kb = make_view(&[u64::from(d.b_k), u64::from(d.big)], "pl_kb")?;
    let (ctx, [q_c, n_perp, r_blk, q_cdiff, u_wide]) =
        ctx.scratch_n(BlockLayout::f32(), [v_sb, v_sb, v_sb, v_sb, v_sb]);
    let (ctx, [g_b, g_bs, b_half, b_inv]) =
        ctx.scratch_n(BlockLayout::f32(), [v_bb, v_bb, v_bb, v_bb]);
    let (ctx, [c_r, c_diff]) = ctx.scratch_n(BlockLayout::f32(), [v_kb, v_kb]);
    let (ctx, sblk2) = ctx.scratch_vec(d.batch, "pl_sb2")?;
    let ctx = ctx
        .gemm(
            false, false, 1.0, d.batch, d.side, d.big, d.k, q_use, c_raw, q_c,
        )?
        .run(
            ops::axpby(),
            vec![("m", d.b_side), ("n", d.big)],
            vec![1.0, -1.0, 0.0],
            vec![n_mat, q_c],
            vec![n_perp],
        )
        .run(
            super::super::opt_ops::poly_sblk(),
            vec![("batch", d.batch)],
            vec![s2, inv_rem, d.k as f32, POLY_ALPHA2],
            vec![csq, inv_ssq],
            vec![sblk2],
        )
        .gemm_f32(
            false, true, 1.0, d.b_p, d.block, d.block, d.big, n_perp, n_perp, g_b,
        )?
        .run(
            super::super::opt_ops::poly_bshift(),
            vec![("bp", d.b_p), ("bb", d.bb), ("batch", d.batch)],
            vec![],
            vec![g_b, pl.eye_b, sblk2, pl.b_mat],
            vec![g_bs],
        )
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", d.b_p), ("dim", d.block), ("steps", 15)],
            vec![1.0e-6, 1.0e-6],
            vec![g_bs],
            vec![b_half, b_inv],
        )
        .gemm_f32(
            false, false, 1.0, d.b_p, d.block, d.big, d.block, b_half, n_perp, r_blk,
        )?
        .gemm(
            true, false, 1.0, d.batch, d.k, d.big, d.side, q_use, r_blk, c_r,
        )?
        .run(
            ops::axpby(),
            vec![("m", d.b_k), ("n", d.big)],
            vec![1.0, -1.0, 0.0],
            vec![c_sp, c_r],
            vec![c_diff],
        )
        .gemm(
            false, false, 1.0, d.batch, d.side, d.big, d.k, q_use, c_diff, q_cdiff,
        )?
        .run(
            ops::axpby(),
            vec![("m", d.b_side), ("n", d.big)],
            vec![1.0, 1.0, 0.0],
            vec![r_blk, q_cdiff],
            vec![u_wide],
        );
    Ok((ctx, u_wide))
}

fn poly_gin(
    ctx: LowerCtx,
    d: PolyDims,
    pl: PolySlots,
    n_mat: ValId,
) -> Result<(LowerCtx, ValId, ValId), String> {
    let inv = 1.0 / (d.side.max(1) as f32);
    let (ctx, r_sq) = ctx.scratch_vec(d.b_side, "pl_rsq")?;
    let (ctx, r_tot) = ctx.scratch_vec(d.batch, "pl_rtot")?;
    let (ctx, dr_inv) = ctx.scratch_vec(d.b_side, "pl_dri")?;
    let (ctx, n_r) = ctx.scratch_mat(d.b_side, d.big, "pl_nr")?;
    let ctx = ctx
        .run(
            super::super::opt_ops::row_ssq(),
            vec![("m", d.b_side), ("n", d.big)],
            vec![],
            vec![n_mat],
            vec![r_sq],
        )
        .run(
            super::super::opt_ops::block_sum(),
            vec![("m", d.batch), ("n", d.side)],
            vec![],
            vec![r_sq],
            vec![r_tot],
        )
        .run(
            super::super::opt_ops::poly_gvec(),
            vec![("m", d.b_side), ("batch", d.batch)],
            vec![inv],
            vec![r_sq, r_tot, pl.b_row],
            vec![dr_inv],
        )
        .run(
            super::super::opt_ops::poly_grow(),
            vec![("m", d.b_side), ("n", d.big)],
            vec![],
            vec![n_mat, dr_inv],
            vec![n_r],
        );
    Ok((ctx, dr_inv, n_r))
}

fn poly_gout(
    ctx: LowerCtx,
    d: PolyDims,
    pl: PolySlots,
    n_r: ValId,
) -> Result<(LowerCtx, ValId, ValId), String> {
    let inv = 1.0 / (d.big.max(1) as f32);
    let (ctx, c_sq) = ctx.scratch_mat(d.batch, d.big, "pl_csq")?;
    let (ctx, c_tot) = ctx.scratch_vec(d.batch, "pl_ctot")?;
    let (ctx, dc_inv) = ctx.scratch_vec(d.b_big, "pl_dci")?;
    let (ctx, n_w0) = ctx.scratch_mat(d.b_side, d.big, "pl_nw0")?;
    let ctx = ctx
        .run(
            super::super::opt_ops::poly_cssq(),
            vec![("batch", d.batch), ("side", d.side), ("big", d.big)],
            vec![],
            vec![n_r],
            vec![c_sq],
        )
        .run(
            super::super::opt_ops::block_sum(),
            vec![("m", d.batch), ("n", d.big)],
            vec![],
            vec![c_sq],
            vec![c_tot],
        )
        .run(
            super::super::opt_ops::poly_gvec(),
            vec![("m", d.b_big), ("batch", d.batch)],
            vec![inv],
            vec![c_sq, c_tot, pl.b_col],
            vec![dc_inv],
        )
        .run(
            super::super::opt_ops::poly_gcol(),
            vec![("m", d.b_side), ("n", d.big), ("batch", d.batch)],
            vec![],
            vec![n_r, dc_inv, pl.b_row],
            vec![n_w0],
        );
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (b, bag, n_w) = emit_frob(b, bag, d.batch, d.side, d.big, MEQ_FLOOR, n_w0)?;
    Ok((LowerCtx::new(b, bag, casts, sched, gemm_dt), dc_inv, n_w))
}

fn poly_core(
    ctx: LowerCtx,
    d: PolyDims,
    pl: PolySlots,
    n_mat: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let s2 = POLY_ALPHA2 / (d.side.max(1) as f32);
    let (ctx, q_use) = poly_refresh(ctx, d, pl, n_mat, gscale)?;
    let (ctx, sp) = poly_spike(ctx, d, pl, q_use, n_mat, s2)?;
    let (ctx, u_wide) = poly_bulk(ctx, d, pl, q_use, n_mat, sp, s2)?;
    Ok((ctx, u_wide))
}

fn poly_gpull(
    ctx: LowerCtx,
    d: PolyDims,
    pl: PolySlots,
    u_w: ValId,
    dr_inv: ValId,
    dc_inv: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, u_p) = ctx.scratch_mat(d.b_side, d.big, "pl_up")?;
    let ctx = ctx.run(
        super::super::opt_ops::poly_gpull(),
        vec![("m", d.b_side), ("n", d.big), ("batch", d.batch)],
        vec![],
        vec![u_w, dr_inv, dc_inv, pl.b_row],
        vec![u_p],
    );
    Ok((ctx, u_p))
}

fn poly_fmatch(
    ctx: LowerCtx,
    d: PolyDims,
    pl: PolySlots,
    u_w: ValId,
    u_p: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, uw_sq) = ctx.scratch_vec(d.batch, "pl_uwsq")?;
    let (ctx, up_sq) = ctx.scratch_vec(d.batch, "pl_upsq")?;
    let (ctx, u_out) = ctx.scratch_mat(d.b_side, d.big, "pl_uo")?;
    let sb = d.side.saturating_mul(d.big);
    let ctx = if d.batch >= 8 || sb <= 16_384 {
        ctx.run(
            super::super::opt_ops::row_ssq(),
            vec![("m", d.batch), ("n", sb)],
            vec![],
            vec![u_w],
            vec![uw_sq],
        )
        .run(
            super::super::opt_ops::row_ssq(),
            vec![("m", d.batch), ("n", sb)],
            vec![],
            vec![u_p],
            vec![up_sq],
        )
    } else {
        let (ctx, uw_r) = ctx.scratch_vec(d.b_side, "pl_uwr")?;
        let (ctx, up_r) = ctx.scratch_vec(d.b_side, "pl_upr")?;
        ctx.run(
            super::super::opt_ops::row_ssq(),
            vec![("m", d.b_side), ("n", d.big)],
            vec![],
            vec![u_w],
            vec![uw_r],
        )
        .run(
            super::super::opt_ops::block_sum(),
            vec![("m", d.batch), ("n", d.side)],
            vec![],
            vec![uw_r],
            vec![uw_sq],
        )
        .run(
            super::super::opt_ops::row_ssq(),
            vec![("m", d.b_side), ("n", d.big)],
            vec![],
            vec![u_p],
            vec![up_r],
        )
        .run(
            super::super::opt_ops::block_sum(),
            vec![("m", d.batch), ("n", d.side)],
            vec![],
            vec![up_r],
            vec![up_sq],
        )
    }
    .run(
        super::super::opt_ops::poly_fmatch(),
        vec![("m", d.b_side), ("n", d.big), ("batch", d.batch)],
        vec![],
        vec![u_p, uw_sq, up_sq, pl.b_row],
        vec![u_out],
    );
    Ok((ctx, u_out))
}

fn poly_gauged(
    ctx: LowerCtx,
    d: PolyDims,
    pl: PolySlots,
    n_mat: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, ValId, ValId), String> {
    let (ctx, dr_inv, n_r) = poly_gin(ctx, d, pl, n_mat)?;
    let (ctx, dc_inv, n_w) = poly_gout(ctx, d, pl, n_r)?;
    let (ctx, u_w) = poly_core(ctx, d, pl, n_w, gscale)?;
    let (ctx, u_p) = poly_gpull(ctx, d, pl, u_w, dr_inv, dc_inv)?;
    let (ctx, u_wide) = poly_fmatch(ctx, d, pl, u_w, u_p)?;
    Ok((ctx, u_w, u_wide))
}

/// Zero-Lag Spiked-Block Relativistic Polar (`PolyPolar.lean`) with stateless
/// 1-step damped bilateral diagonal gauge whitening (`GaugePolar.lean`).
#[allow(clippy::too_many_arguments)]
fn poly_impl(
    b: PlanBuilder,
    bag: emit::SpecBag,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    pl: PolySlots,
    pre: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, emit::SpecBag, ValId, ValId), String> {
    let d = PolyDims::new(m, n, pl)?;
    let (nb, bag, n_raw) = emit_frob(b, bag, d.batch, m, n, MEQ_FLOOR, pre)?;
    let ctx = LowerCtx::new(nb, bag, CastCache::new(), gsched, gemm_dt);
    let (ctx, n_mat) = if d.tall {
        strip_flip(ctx, d.batch, m, n, d.b_side, d.b_big, pl.b_fwd, n_raw)?
    } else {
        (ctx, n_raw)
    };
    let (ctx, u_w, u_wide) = poly_gauged(ctx, d, pl, n_mat, gscale)?;
    let (ctx, u_out) = if d.tall {
        strip_flip(ctx, d.batch, n, m, d.b_big, d.b_side, pl.b_rev, u_wide)?
    } else {
        (ctx, u_wide)
    };
    let (nb, nbag, _) = ctx.into_parts();
    Ok((nb, nbag, u_w, u_out))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn poly_raw(
    b: PlanBuilder,
    bag: emit::SpecBag,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    pl: PolySlots,
    pre: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, emit::SpecBag, ValId), String> {
    let d = PolyDims::new(m, n, pl)?;
    let (nb, bag, n_raw) = emit_frob(b, bag, d.batch, m, n, MEQ_FLOOR, pre)?;
    let ctx = LowerCtx::new(nb, bag, CastCache::new(), gsched, gemm_dt);
    let (ctx, n_mat) = if d.tall {
        strip_flip(ctx, d.batch, m, n, d.b_side, d.b_big, pl.b_fwd, n_raw)?
    } else {
        (ctx, n_raw)
    };
    let (ctx, u_w) = poly_core(ctx, d, pl, n_mat, gscale)?;
    let (ctx, u_out) = if d.tall {
        strip_flip(ctx, d.batch, n, m, d.b_big, d.b_side, pl.b_rev, u_w)?
    } else {
        (ctx, u_w)
    };
    let (nb, nbag, _) = ctx.into_parts();
    Ok((nb, nbag, u_out))
}

/// Zero-Lag Spiked-Block Relativistic Polar (`PolyPolar.lean`):
/// 1-step zero-lag basis refresh (`refresh_mono`, `refresh_exact`), exact
/// top-`k` relativistic spike polar, and full-rank contiguous
/// block-relativistic bulk (`relstrip_lin`, `relstrip_iso`, `exact_diag`,
/// `sb_orth`, `sb_ball`) in `O(m n (k + b)) = O(m n polylog D)` FLOPs with zero
/// `O(D^3)` NS5, wrapped in stateless 1-step damped bilateral diagonal gauge
/// whitening (`GaugePolar.gauge_descent`, `gauge_equiv`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn poly_polar(
    b: PlanBuilder,
    bag: emit::SpecBag,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    pl: PolySlots,
    pre: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, emit::SpecBag, ValId), String> {
    let (nb, nbag, _uw, u_out) = poly_impl(b, bag, gsched, gemm_dt, m, n, pl, pre, gscale)?;
    Ok((nb, nbag, u_out))
}

#[cfg(test)]
mod tests {
    use super::super::{dct_frame, poly_ksize, poly_logk, poly_split};
    use super::*;
    use baux_ir::target::{Cpu, State};
    use baux_ir::{metal, tileir};
    use baux_semantics::real::Real;

    fn run_pair(
        batch: u32,
        m: u32,
        n: u32,
        rank: u32,
        blk: u32,
        inp: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let rows = batch * m;
        let vm = emit::make_view(&[u64::from(rows), u64::from(n)], "t_m").unwrap();
        let v1 = emit::make_view(&[1], "t_1").unwrap();
        let (b, pre) =
            PlanBuilder::new("pl_t").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, gs) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, pl) = alloc_poly(b, batch, m, n, rank, blk).unwrap();
        let (b, bag, uw, out) = poly_impl(
            b,
            emit::SpecBag::new(),
            TileSchedule::default(),
            None,
            m,
            n,
            pl,
            pre,
            gs,
        )
        .unwrap();
        for (sp, _) in &bag.items {
            assert!(
                !metal::emit_metal(sp)
                    .unwrap_or_else(|e| panic!("Metal emit {}: {e}", sp.name))
                    .is_empty()
            );
            let txt = tileir::emit_tileir(sp, 90, tileir::TileIrVersion::V13_3)
                .unwrap_or_else(|e| panic!("TileIR text {}: {e}", sp.name));
            assert!(!txt.is_empty());
            let bin = tileir::emit_bytecode(sp, 90, tileir::TileIrVersion::V13_3)
                .unwrap_or_else(|e| panic!("TileIR bin {}: {e}", sp.name));
            assert!(!bin.is_empty());
        }
        let (b, dw) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, dst) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(emit::kstep(
                "axpby",
                s_ax,
                vec![("m", rows), ("n", n)],
                vec![1.0, 0.0, 0.0],
                vec![uw, uw],
                vec![dw],
                true,
            ))
            .step(emit::kstep(
                "axpby",
                s_ax,
                vec![("m", rows), ("n", n)],
                vec![1.0, 0.0, 0.0],
                vec![out, out],
                vec![dst],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        init_poly(&mut st, pl).unwrap();
        st.write_f32(pre, inp).unwrap();
        st.write_f32(gs, &[1.0]).unwrap();
        let st = st.run().unwrap();
        let len = (rows * n) as usize;
        (
            st.read_f32(dw, len).unwrap(),
            st.read_f32(dst, len).unwrap(),
        )
    }

    fn run_poly(batch: u32, m: u32, n: u32, rank: u32, blk: u32, inp: &[f32]) -> Vec<f32> {
        run_pair(batch, m, n, rank, blk, inp).1
    }

    #[test]
    fn test_polypolar() {
        // 1. Delocalized DCT-II frame exact orthonormality (Q_0^T Q_0 = I_k).
        let (side, k) = (32usize, 6usize);
        let q = dct_frame(1, side as u32, k as u32);
        for i in 0..k {
            for j in 0..k {
                let dot: f32 = (0..side).map(|r| q[r * k + i] * q[r * k + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1.0e-5, "DCT Q^T Q[{i},{j}] = {dot}");
            }
        }
        // 2. Width-invariant isotropic recovery (`PolyPolar.relstrip_iso`): N = I_16 /
        //    sqrt(16), s^2 = alpha^2 / 16 => ||U||_F^2 = m / (1 + alpha^2).
        let m = 16usize;
        let mut eye = vec![0.0f32; m * m];
        for i in 0..m {
            eye[i * m + i] = 1.0;
        }
        let u_iso = run_poly(1, m as u32, m as u32, 4, 4, &eye);
        let frob_sq: f32 = u_iso.iter().map(|v| v * v).sum();
        let want_frob = (m as f32) / (1.0 + POLY_ALPHA2);
        assert!(
            (frob_sq - want_frob).abs() < 0.08,
            "isotropic ||U||_F^2 = {frob_sq}, want {want_frob}"
        );
        // 3. Step-0 exact rank-1 recovery (`PolyPolar.refresh_exact`): zero 1-step lag
        //    on an arbitrary spike orthogonal to e_0..e_{k-1}.
        let mut r1 = vec![0.0f32; m * m];
        for r in 0..m {
            let ur = if r >= 8 {
                1.0 / Real::sqrt(8.0) as f32
            } else {
                0.0
            };
            for c in 0..m {
                let vc = if c == 3 { 1.0 } else { 0.0 };
                r1[r * m + c] = 5.0 * ur * vc;
            }
        }
        let u_r1 = run_poly(1, m as u32, m as u32, 4, 4, &r1);
        let want_scale = 1.0 / Real::sqrt(1.0 + f64::from(POLY_ALPHA2) / (m as f64)) as f32;
        let dot_r1: f32 = (0..m * m).map(|i| u_r1[i] * (r1[i] / 5.0)).sum();
        assert!(
            (dot_r1 - want_scale).abs() < 1.0e-2,
            "Step-0 rank-1 overlap = {dot_r1}, want {want_scale}"
        );
        // 4. Diagonal power-law spectral compression (`PolyPolar.exact_diag` /
        //    `smear_gap`).
        let mut diag = vec![0.0f32; m * m];
        for i in 0..m {
            diag[i * m + i] = 1.0 / ((i + 1) as f32);
        }
        let u_diag = run_poly(1, m as u32, m as u32, 4, 4, &diag);
        let ratio = u_diag[0].abs() / u_diag[(m - 1) * m + (m - 1)].abs();
        assert!(
            ratio < 6.0,
            "diagonal ratio {ratio} failed to compress raw 16.0 condition number"
        );
    }

    #[test]
    fn test_polygauge() {
        // (a) `batch = 3` matches independent runs for wide and tall matrices.
        let batch = 3u32;
        for (m, n) in [(16u32, 24u32), (24u32, 16u32)] {
            let mn = (m * n) as usize;
            let mut inp = vec![0.0f32; batch as usize * mn];
            for b in 0..batch as usize {
                for r in 0..m as usize {
                    for c in 0..n as usize {
                        let v = ((b * 17 + r * 5 + c * 3) as f32 * 0.37).sin();
                        inp[b * mn + r * n as usize + c] =
                            v + if r % 5 == c % 5 { 0.7 } else { 0.0 };
                    }
                }
            }
            let u_b = run_poly(batch, m, n, 4, 4, &inp);
            let mut max_err = 0.0f32;
            for b in 0..batch as usize {
                let chunk = &inp[b * mn..(b + 1) * mn];
                let u1 = run_poly(1, m, n, 4, 4, chunk);
                for i in 0..mn {
                    max_err = max_err.max((u_b[b * mn + i] - u1[i]).abs());
                }
            }
            assert!(
                max_err < 1.0e-5,
                "batch=3 vs batch=1 for ({m}, {n}) max_err = {max_err}"
            );
        }

        // (b) Strict descent + exact step-norm preservation on severe 100x
        // Zipf anisotropic, non-diagonal matrices in both orientations.
        for (m, n) in [(16u32, 24u32), (24u32, 16u32)] {
            let (mm, nn) = (m as usize, n as usize);
            let mut zip = vec![0.0f32; mm * nn];
            for r in 0..mm {
                let rs = 100.0f32.powf(-(r as f32) / (mm as f32 - 1.0));
                for c in 0..nn {
                    let cs = 100.0f32.powf(-(c as f32) / (nn as f32 - 1.0));
                    let base = 0.25 + (((r * 7 + c * 11) % 13) as f32) * 0.1;
                    let off = if r == c { 0.0 } else { 0.2 };
                    zip[r * nn + c] = (base + off) * rs * cs;
                }
            }
            let zf = zip.iter().map(|v| v * v).sum::<f32>().sqrt();
            for v in &mut zip {
                *v /= zf;
            }
            let (uw, u) = run_pair(1, m, n, 4, 4, &zip);
            let dot: f32 = zip.iter().zip(&u).map(|(a, b)| a * b).sum();
            assert!(
                dot > 0.0,
                "Zipf descent ({m}, {n}) <M, U>_F = {dot} must be > 0"
            );
            let nu = u.iter().map(|v| v * v).sum::<f32>().sqrt();
            let nw = uw.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(
                (nu - nw).abs() < 1.0e-5,
                "Frobenius norm changed for ({m}, {n}): ||U|| = {nu}, ||U_w|| = {nw}"
            );
        }

        // (c) Metal and Hopper TileIR text + bytecode emit for every spec
        // exercised above by `run_pair`.
        // (d) Auto `O(log D)` sizing: `poly_logk`, `poly_ksize`, and zero rank/block
        // selection.
        assert_eq!(poly_logk(512), 9, "poly_logk(512)");
        assert_eq!(poly_logk(1024), 10, "poly_logk(1024)");
        assert_eq!(poly_logk(4096), 12, "poly_logk(4096)");
        assert_eq!(poly_ksize(512, 0), 18, "poly_ksize(512, 0)");
        assert_eq!(poly_ksize(256, 0), 16, "poly_ksize(256, 0)");
        assert_eq!(poly_ksize(16, 16), 8, "poly_ksize small-matrix cap");
        let (_, pl) = alloc_poly(PlanBuilder::new("pl_auto"), 1, 512, 512, 0, 0).unwrap();
        assert_eq!(pl.rmt.rank, poly_ksize(512, 0), "auto rank at D=512");
        let want = poly_split(512, (2 * poly_logk(512)).clamp(4, 32)).0;
        assert_eq!(pl.block, want, "auto block at D=512");
        assert!(
            (4..=32).contains(&pl.block) && pl.block * pl.p_cnt == 512,
            "auto block {} x {} != 512",
            pl.block,
            pl.p_cnt
        );
    }
}
