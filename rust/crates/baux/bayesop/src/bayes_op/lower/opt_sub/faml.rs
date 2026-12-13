use super::super::emit::{CastCache, LowerCtx, SpecBag, kstep, make_view};
use super::super::opt_ops;
use super::ctx::{RmtDims, rmt_lift, rmt_proj, rmt_spd, rmt_track};
use alloc::string::String;
use alloc::vec;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, Sharding, ValId};
use baux_ir::target::{State, Target};
use baux_ir::uop::{DType, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout};
use baux_semantics::muon::MEQ_FLOOR;

/// Frobenius normalization over `batch` independent `[m, n]` matrices. Uses
/// 2D `mat_rnorm` + `vec_sum` when `batch == 1`, and batched `block_sum` +
/// `block_rnorm` when `batch > 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_frob(
    b: PlanBuilder,
    bag: SpecBag,
    batch: u32,
    m: u32,
    n: u32,
    eps: f32,
    src: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (bag, s_rssq) = bag.def(opt_ops::row_ssq());
    let rows = batch.checked_mul(m).ok_or("frob row count overflow")?;
    let vr = make_view(&[u64::from(rows)], "fn_r")?;
    let vb = make_view(&[u64::from(batch)], "fn_b")?;
    let vm = make_view(&[u64::from(rows), u64::from(n)], "fn_m")?;
    let (nb, r_ssq) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
    let (nb, ssq) = nb.scratch(BlockLayout::f32(), vb, ArenaLane::Compute);
    let (nb, dst) = nb.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
    let nb = nb.step(kstep(
        "row_ssq",
        s_rssq,
        vec![("m", rows), ("n", n)],
        vec![],
        vec![src],
        vec![r_ssq],
        true,
    ));
    if batch == 1 {
        let (bag, s_vs) = bag.def(opt_ops::vec_sum());
        let (bag, s_rn) = bag.def(opt_ops::mat_rnorm());
        let nb = nb
            .step(kstep(
                "vec_sum",
                s_vs,
                vec![("n", m)],
                vec![1.0],
                vec![r_ssq],
                vec![ssq],
                true,
            ))
            .step(kstep(
                "mat_rnorm",
                s_rn,
                vec![("m", m), ("n", n)],
                vec![eps],
                vec![src, ssq],
                vec![dst],
                true,
            ));
        return Ok((nb, bag, dst));
    }
    let elems = m.checked_mul(n).ok_or("frob matrix size overflow")?;
    let (bag, s_bs) = bag.def(opt_ops::block_sum());
    let (bag, s_rn) = bag.def(opt_ops::block_rnorm());
    let nb = nb
        .step(kstep(
            "block_sum",
            s_bs,
            vec![("m", batch), ("n", m)],
            vec![],
            vec![r_ssq],
            vec![ssq],
            true,
        ))
        .step(kstep(
            "block_rnorm",
            s_rn,
            vec![("m", batch), ("n", elems)],
            vec![eps],
            vec![src, ssq],
            vec![dst],
            true,
        ));
    Ok((nb, bag, dst))
}

fn afrob_ssq(
    b: PlanBuilder,
    bag: SpecBag,
    batch: u32,
    m: u32,
    n: u32,
    rows: u32,
    src: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (bag, s_rssq) = bag.def(opt_ops::row_ssq());
    let vr = make_view(&[u64::from(rows)], "af_r")?;
    let vb = make_view(&[u64::from(batch)], "af_b")?;
    let (nb, rsq) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
    let (nb, ssq) = nb.scratch(BlockLayout::f32(), vb, ArenaLane::Compute);
    let nb = nb.step(kstep(
        "row_ssq",
        s_rssq,
        vec![("m", rows), ("n", n)],
        vec![],
        vec![src],
        vec![rsq],
        true,
    ));
    if batch == 1 {
        let (bag, s_vs) = bag.def(opt_ops::vec_sum());
        let nb = nb.step(kstep(
            "vec_sum",
            s_vs,
            vec![("n", m)],
            vec![1.0],
            vec![rsq],
            vec![ssq],
            true,
        ));
        Ok((nb, bag, ssq))
    } else {
        let (bag, s_bs) = bag.def(opt_ops::block_sum());
        let nb = nb.step(kstep(
            "block_sum",
            s_bs,
            vec![("m", batch), ("n", m)],
            vec![],
            vec![rsq],
            vec![ssq],
            true,
        ));
        Ok((nb, bag, ssq))
    }
}

/// Adaptive-scale Frobenius normalization over `batch` independent `[m, n]`
/// matrices (`AdaNs`): divides each matrix `b` by `max(ada_c[b],
/// max(||src_b||_F, eps))`, reusing precomputed squared norms `ssq` when
/// supplied.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_afrob(
    b: PlanBuilder,
    bag: SpecBag,
    batch: u32,
    m: u32,
    n: u32,
    eps: f32,
    src: ValId,
    ada_c: ValId,
    ssq: Option<ValId>,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let rows = batch.checked_mul(m).ok_or("ada row count overflow")?;
    let (nb, bag, ssq) = match ssq {
        Some(s) => (b, bag, s),
        None => afrob_ssq(b, bag, batch, m, n, rows, src)?,
    };
    let vm = make_view(&[u64::from(rows), u64::from(n)], "af_m")?;
    let (nb, dst) = nb.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
    if batch == 1 {
        let (bag, s_an) = bag.def(opt_ops::mat_anorm());
        let nb = nb.step(kstep(
            "mat_anorm",
            s_an,
            vec![("m", m), ("n", n)],
            vec![eps],
            vec![src, ssq, ada_c],
            vec![dst],
            true,
        ));
        return Ok((nb, bag, dst));
    }
    let elems = m.checked_mul(n).ok_or("ada matrix size overflow")?;
    let (bag, s_an) = bag.def(opt_ops::block_anorm());
    let nb = nb.step(kstep(
        "block_anorm",
        s_an,
        vec![("m", batch), ("n", elems)],
        vec![eps],
        vec![src, ssq, ada_c],
        vec![dst],
        true,
    ));
    Ok((nb, bag, dst))
}

fn norm_vec(ctx: LowerCtx, len: u32, eps: f32, src: ValId) -> Result<(LowerCtx, ValId), String> {
    let (ctx, ssq) = ctx.scratch_vec(1, "nv_1")?;
    let (ctx, dst) = ctx.scratch_vec(len, "nv_v")?;
    let ctx = ctx
        .run(
            opt_ops::row_ssq(),
            vec![("m", 1), ("n", len)],
            vec![],
            vec![src],
            vec![ssq],
        )
        .run(
            opt_ops::mat_rnorm(),
            vec![("m", 1), ("n", len)],
            vec![eps],
            vec![src, ssq],
            vec![dst],
        );
    Ok((ctx, dst))
}

fn snorm_step(
    ctx: LowerCtx,
    rows: u32,
    cols: u32,
    eps: f32,
    normed: ValId,
    u_in: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, v_raw) = ctx.scratch_vec(cols, "sn_c")?;
    let ctx = ctx.run(
        opt_ops::mv_col(),
        vec![("n", cols), ("m", rows)],
        vec![],
        vec![normed, u_in],
        vec![v_raw],
    );
    let (ctx, v_hat) = norm_vec(ctx, cols, eps, v_raw)?;
    let (ctx, u_raw) = ctx.scratch_vec(rows, "sn_r")?;
    let ctx = ctx.run(
        opt_ops::mv_row(),
        vec![("m", rows), ("n", cols)],
        vec![],
        vec![normed, v_hat],
        vec![u_raw],
    );
    Ok((ctx, u_raw))
}

/// Matrix-free spectral normalization (`||out||_2 <= 1.0`) for `0-NS5` updates
/// via Frobenius pre-scaling + 3-step power iteration (`[KW92]`), preventing
/// low-rank step explosion while preserving `Polar`'s scale on flat spectra.
pub(crate) fn emit_snorm(
    b: PlanBuilder,
    bag: SpecBag,
    rows: u32,
    cols: u32,
    eps: f32,
    src: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (nb, bag, normed) = emit_frob(b, bag, 1, rows, cols, eps, src)?;
    let ctx = LowerCtx::new(nb, bag, CastCache::new(), TileSchedule::default(), None);
    let (ctx, u1) = ctx.scratch_vec(rows, "sn_r")?;
    let ctx = ctx.run(
        opt_ops::mv_init(),
        vec![("m", rows), ("n", cols)],
        vec![],
        vec![normed],
        vec![u1],
    );
    let (ctx, u1n) = norm_vec(ctx, rows, eps, u1)?;
    let (ctx, u2) = snorm_step(ctx, rows, cols, eps, normed, u1n)?;
    let (ctx, u2n) = norm_vec(ctx, rows, eps, u2)?;
    let (ctx, u3) = snorm_step(ctx, rows, cols, eps, normed, u2n)?;
    let (ctx, sig_sq) = ctx.scratch_vec(1, "sn_1")?;
    let (ctx, dst) = ctx.scratch_mat(rows, cols, "sn_w")?;
    let inv_min = (1.0 / (rows.min(cols).max(1) as f32)).max(0.0625);
    let ctx = ctx
        .run(
            opt_ops::row_ssq(),
            vec![("m", 1), ("n", rows)],
            vec![],
            vec![u3],
            vec![sig_sq],
        )
        .run(
            opt_ops::mat_snorm(),
            vec![("m", rows), ("n", cols)],
            vec![inv_min, eps],
            vec![normed, sig_sq],
            vec![dst],
        );
    let (nb, nbag, _) = ctx.into_parts();
    Ok((nb, nbag, dst))
}

/// Persistent SSA handles for `OptMode::RmtPolar` and `OptMode::RelFaml`
/// (`SublinearRmt.lean`, `RelFaml.lean`): thin online spike basis `q_mat
/// [batch * min(m, n), k]` (left basis when `m <= n`, right basis when
/// `m > n`) and static `k x k` identity `eye`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmtSlots {
    pub batch: u32,
    pub eye: ValId,
    pub dim: u32,
    pub rank: u32,
    pub q_mat: ValId,
}

/// Allocates persistent `RmtSlots` buffer (`batch * min(m, n) * k` floats).
pub(crate) fn alloc_rmt(
    b: PlanBuilder,
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    rank: u32,
) -> Result<(PlanBuilder, RmtSlots), String> {
    let side = in_dim.min(out_dim);
    let k = rank.min(side).max(1);
    let rows = batch.checked_mul(side).ok_or("RMT basis size overflow")?;
    let vq = make_view(&[u64::from(rows), u64::from(k)], "rmt_q")?;
    let vi = make_view(&[u64::from(k), u64::from(k)], "rmt_eye")?;
    let (b, eye) = b.persistent(BlockLayout::f32(), vi, Sharding::Replicated);
    let (b, q_mat) = b.persistent(BlockLayout::f32(), vq, Sharding::Replicated);
    Ok((
        b,
        RmtSlots {
            batch,
            eye,
            dim: side,
            rank: k,
            q_mat,
        },
    ))
}

/// Initializes `RmtSlots`: `q_mat` = canonical orthonormal columns.
pub(crate) fn init_rmt<T: Target>(st: &mut State<T>, rmt: RmtSlots) -> Result<(), T::Err> {
    let side = rmt.dim as usize;
    let k = rmt.rank as usize;
    let mut eye = vec![0.; k * k];
    for j in 0..k {
        eye[j * k + j] = 1.;
    }
    st.write_f32(rmt.eye, &eye)?;
    let mut q = vec![0.0f32; rmt.batch as usize * side * k];
    for block in q.chunks_exact_mut(side * k) {
        block[..k * k].copy_from_slice(&eye);
    }
    st.write_f32(rmt.q_mat, &q)
}

fn rmt_norm(ctx: LowerCtx, d: RmtDims, pre: ValId) -> Result<(LowerCtx, ValId), String> {
    let rn_dt = ctx.gemm_dt.filter(|dt| {
        matches!(dt, DType::F16 | DType::Bf16) && !ctx.sched.use_tensorops && ctx.sched.bm >= 64
    });
    if let Some(dt) = rn_dt {
        let (ctx, p_rsq) = ctx.scratch_vec(d.bm, "rp_m")?;
        let (ctx, ssq) = ctx.scratch_vec(d.batch, "rp_1")?;
        let (ctx, n_mat) = ctx.scratch_mat(d.bm, d.n, "rp_mn")?;
        let vmn = make_view(&[u64::from(d.bm), u64::from(d.n)], "rp_lo")?;
        let (mut ctx, n_lo) = ctx.scratch(BlockLayout::f16(), vmn);
        ctx.casts.insert((n_mat, dt, false), n_lo);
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
            )
            .run(
                opt_ops::rnorm_dual(dt),
                vec![("m", d.batch), ("n", d.mn)],
                vec![MEQ_FLOOR],
                vec![pre, ssq],
                vec![n_mat, n_lo],
            );
        Ok((ctx, n_mat))
    } else {
        let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
        let (b, bag, casts) = ctx.into_parts();
        let (nb, nbag, n_mat) = emit_frob(b, bag, d.batch, d.m, d.n, MEQ_FLOOR, pre)?;
        Ok((LowerCtx::new(nb, nbag, casts, sched, gemm_dt), n_mat))
    }
}

fn rmt_kdiff(
    ctx: LowerCtx,
    d: RmtDims,
    eye: ValId,
    g_c: ValId,
    csq: ValId,
    inv_d: f32,
    inv_bulk: f32,
) -> Result<(LowerCtx, ValId), String> {
    let spd_sched = rmt_spd(ctx.sched, ctx.gemm_dt, d.k);
    let (ctx, g_cs) = ctx.scratch_mat(d.bk, d.k, "rp_gcs")?;
    let (ctx, s_half) = ctx.scratch_mat(d.bk, d.k, "rp_sh")?;
    let (ctx, s_inv) = ctx.scratch_mat(d.bk, d.k, "rp_si")?;
    let (ctx, k_diff) = ctx.scratch_mat(d.bk, d.k, "rp_kd")?;
    let ctx = ctx
        .run(
            opt_ops::rmt_shift(),
            vec![("batch", d.batch), ("kk", d.kk)],
            vec![inv_d],
            vec![g_c, eye],
            vec![g_cs],
        )
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", d.batch), ("dim", d.k), ("steps", 12)],
            vec![1.0e-6, 1.0e-6],
            vec![g_cs],
            vec![s_half, s_inv],
        )
        .run(
            opt_ops::rmt_kdiff(),
            vec![("batch", d.batch), ("kk", d.kk)],
            vec![inv_d, inv_bulk],
            vec![s_half, csq, eye],
            vec![k_diff],
        );
    Ok((ctx, k_diff))
}

/// Ultra-fast zero-inversion RMT Relativistic Polar (`SublinearRmt.lean`,
/// `[DLNR25]`, `[LPJ+24]`, `[CEMT25]`):
/// - `0` `O(d^3)` Newton--Schulz GEMMs (`3` thin `k x m x n` GEMMs = `6 k m n`
///   FLOPs)
/// - Exact per-spike relativistic polar `(1 / sqrt(sigma_r^2 + s^2))` + smooth
///   bulk
/// - 1-step `spd_tiny` thin subspace tracking (`SublinearRmt.track_bound`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rmt_polar(
    b: PlanBuilder,
    bag: SpecBag,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    rmt: RmtSlots,
    pre: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let d = RmtDims::new(m, n, rmt, "RMT")?;
    let side = d.side.max(1);
    let inv_d = 1.0 / (side as f32);
    let inv_bulk = if side > d.k {
        1.0 / ((side - d.k) as f32)
    } else {
        0.0
    };
    let ctx = LowerCtx::new(b, bag, CastCache::new(), gsched, gemm_dt);
    let (ctx, n_mat) = rmt_norm(ctx, d, pre)?;
    let (ctx, c_raw, csq, g_c) = rmt_proj(ctx, d, rmt.q_mat, n_mat)?;
    let (ctx, k_diff) = rmt_kdiff(ctx, d, rmt.eye, g_c, csq, inv_d, inv_bulk)?;
    let (ctx, q_cdiff) = rmt_lift(ctx, d, rmt.q_mat, c_raw, k_diff)?;
    let (ctx, u_out) = ctx.scratch_mat(d.bm, d.n, "rp_out")?;
    let ctx = ctx.run(
        opt_ops::rmt_fuse(),
        vec![("m", d.batch), ("n", d.mn)],
        vec![inv_d, inv_bulk],
        vec![n_mat, q_cdiff, csq],
        vec![u_out],
    );
    let ctx = rmt_track(ctx, d, rmt, n_mat, c_raw, gscale, 12)?;
    let (nb, nbag, _) = ctx.into_parts();
    Ok((nb, nbag, u_out))
}
