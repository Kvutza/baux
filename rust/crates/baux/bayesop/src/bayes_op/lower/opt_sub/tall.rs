//! Pure-functional (`#![no_std]`) zero-transpose right-sided tall `PolyPolar`
//! (`PolyPolar.polypolar_tall`) and exact `m = 1` vector `PolyPolar`
//! (`PolyPolar.polypolar_vec`) unifying `100%` of model parameters (1D vectors,
//! 2D/3D matrices, and `V x d` embeddings) under one `O(polylog D)` spectral
//! optimizer with zero AdamW state.

use super::super::{emit, opt_ops};
use super::poly::POLY_ALPHA2;
#[cfg(test)]
use super::{ctx, faml};
#[cfg(test)]
use alloc::vec::Vec;
use alloc::{string::String, vec};
use baux_ir::plan::ValId;
#[cfg(test)]
use baux_ir::plan::{PlanBuilder, Sharding};
#[cfg(test)]
use baux_ir::target::{State, Target};
#[cfg(test)]
use baux_ir::{ops, uop};
#[cfg(test)]
use baux_semantics::arena::BlockLayout;
#[cfg(test)]
use baux_semantics::muon::MEQ_FLOOR;
use baux_semantics::real::Real;

/// Persistent SSA handles for zero-transpose right-sided tall `PolyPolar`
/// (`PolyPolar.polypolar_tall`, `~80 KB` vs `537 MB` `emb_var` on `262K x
/// 512`).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TallSlots {
    pub rmt: faml::RmtSlots,
    pub block: u32,
    pub p_cnt: u32,
    pub eye_b: ValId,
    pub col_a: ValId,
    pub col_b: ValId,
    pub blk_off: ValId,
    pub b_col: ValId,
}

/// Arguments for one zero-transpose tall `PolyPolar` step (`emit_tall`).
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct TallArgs {
    pub m: u32,
    pub n: u32,
    pub w: ValId,
    pub pre: ValId,
    pub decay: f32,
    pub gain: f32,
    pub ctrl: ValId,
    pub gscale: ValId,
}

/// Allocates persistent SSA slots for zero-transpose tall `PolyPolar` on
/// `[m, n]` matrices (factoring column dimension `n = p_cnt * block`).
#[cfg(test)]
pub(crate) fn alloc_tall(
    b: PlanBuilder,
    n: u32,
    rank: u32,
    target_blk: u32,
) -> Result<(PlanBuilder, TallSlots), String> {
    let (b, rmt) = faml::alloc_rmt(b, 1, n, n, rank)?;
    let (block, p_cnt) = super::poly_split(n, target_blk);
    let bb = block * block;
    let pbb = p_cnt.checked_mul(bb).ok_or("TallPoly pbb overflow")?;
    let v_eb = emit::make_view(&[u64::from(bb)], "pt_eb")?;
    let v_pbb = emit::make_view(&[u64::from(pbb)], "pt_pbb")?;
    let v_n = emit::make_view(&[u64::from(n)], "pt_n")?;
    let (b, eye_b) = b.persistent(BlockLayout::f32(), v_eb, Sharding::Replicated);
    let (b, col_a) = b.persistent(BlockLayout::f32(), v_pbb, Sharding::Replicated);
    let (b, col_b) = b.persistent(BlockLayout::f32(), v_pbb, Sharding::Replicated);
    let (b, blk_off) = b.persistent(BlockLayout::f32(), v_n, Sharding::Replicated);
    let (b, b_col) = b.persistent(BlockLayout::f32(), v_n, Sharding::Replicated);
    Ok((
        b,
        TallSlots {
            rmt,
            block,
            p_cnt,
            eye_b,
            col_a,
            col_b,
            blk_off,
            b_col,
        },
    ))
}

/// Initializes [`TallSlots`] with DCT-II orthonormal right basis `q_mat`,
/// identity templates, and static block-column lookup tables.
#[cfg(test)]
pub(crate) fn init_tall<T: Target>(st: &mut State<T>, tl: TallSlots) -> Result<(), T::Err> {
    let k = tl.rmt.rank as usize;
    let mut eye = vec![0.0f32; k * k];
    for j in 0..k {
        eye[j * k + j] = 1.0;
    }
    st.write_f32(tl.rmt.eye, &eye)?;
    let q = super::dct_frame(1, tl.rmt.dim, tl.rmt.rank);
    st.write_f32(tl.rmt.q_mat, &q)?;
    let (b, p) = (tl.block as usize, tl.p_cnt as usize);
    let bb = b * b;
    let mut eye_b = vec![0.0f32; bb];
    for j in 0..b {
        eye_b[j * b + j] = 1.0;
    }
    st.write_f32(tl.eye_b, &eye_b)?;
    let (mut col_a, mut col_b) = (Vec::with_capacity(p * bb), Vec::with_capacity(p * bb));
    for j in 0..p {
        for r in 0..b {
            for c in 0..b {
                col_a.push((j * b + r) as u32);
                col_b.push((j * b + c) as u32);
            }
        }
    }
    st.write_u32(tl.col_a, &col_a)?;
    st.write_u32(tl.col_b, &col_b)?;
    let n = tl.rmt.dim as usize;
    let mut blk_off = Vec::with_capacity(n);
    let mut b_col = Vec::with_capacity(n);
    for col in 0..n {
        let j = col / b;
        let c = col % b;
        blk_off.push((j * b) as u32);
        b_col.push((j * bb + c) as u32);
    }
    st.write_u32(tl.blk_off, &blk_off)?;
    st.write_u32(tl.b_col, &b_col)
}

/// Lowers exact `b = 1` row-wise Relativistic Polar (`PolyPolar.polypolar_row`)
/// for `V x d` embedding/readout tables (`RMS -> Max` / `l1 -> RMS` dual) with
/// unified `CTRL_LR`, `muP` gain `sqrt(n)`, scale-invariant mass `s^2 =
/// ||M||_F^2 / m`, `O(m n)` FLOPs, and `0 B` second-moment state (`-537 MB`
/// `emb_var`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_rowpoly(
    ctx: emit::LowerCtx,
    m: u32,
    n: u32,
    beta: f32,
    decay: f32,
    w: ValId,
    mom: ValId,
    grad: ValId,
    ctrl: ValId,
    gscale: ValId,
) -> Result<emit::LowerCtx, String> {
    let gain = Real::sqrt(f64::from(n.max(1))) as f32;
    let inv_m = POLY_ALPHA2 / (m.max(1) as f32);
    let (ctx, [w1, mom1]) = ctx.linear_n([w, mom])?;
    let (ctx, rsq) = ctx.scratch_vec(m, "pr_rq")?;
    let (ctx, tot) = ctx.scratch_vec(1, "pr_tot")?;
    Ok(ctx
        .run(
            opt_ops::poly_rmsq(),
            vec![("m", m), ("n", n)],
            vec![beta],
            vec![grad, mom, gscale],
            vec![rsq],
        )
        .run(
            opt_ops::vec_sum(),
            vec![("n", m)],
            vec![1.0],
            vec![rsq],
            vec![tot],
        )
        .run(
            opt_ops::poly_rstep(),
            vec![("m", m), ("n", n)],
            vec![decay, gain, inv_m, beta],
            vec![w, mom, grad, rsq, tot, ctrl, gscale],
            vec![w1, mom1],
        ))
}

/// Lowers exact diagonal `PolyPolar` (`PolyPolar.diag_polar`) for 1D gain/bias
/// vectors with gated momentum, scale-invariant relativistic mass `s^2 =
/// alpha^2 * ||u||_2^2 / len`, and strict `< lr` `l_inf` operator-norm bound
/// (zero `var` state).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_pvec(
    ctx: emit::LowerCtx,
    len: u32,
    beta: f32,
    decay: f32,
    w: ValId,
    mom: ValId,
    grad: ValId,
    ctrl: ValId,
    gscale: ValId,
) -> Result<emit::LowerCtx, String> {
    let inv_d = POLY_ALPHA2 / (len.max(1) as f32);
    let (ctx, [w1, mom1]) = ctx.linear_n([w, mom])?;
    let (ctx, u0) = ctx.scratch_vec(len, "pv_u0")?;
    let (ctx, ssq) = ctx.scratch_vec(1, "pv_sq")?;
    Ok(ctx
        .run(
            opt_ops::gated_mom(),
            vec![("m", len), ("n", 1)],
            vec![beta],
            vec![grad, mom, gscale],
            vec![mom1, u0],
        )
        .run(
            opt_ops::row_ssq(),
            vec![("m", 1), ("n", len)],
            vec![],
            vec![u0],
            vec![ssq],
        )
        .run(
            opt_ops::poly_vstep(),
            vec![("d", len)],
            vec![decay, inv_d],
            vec![w, u0, ssq, ctrl, gscale],
            vec![w1],
        ))
}

#[cfg(test)]
fn tall_refresh(
    ctx: emit::LowerCtx,
    m: u32,
    n: u32,
    tl: TallSlots,
    n_mat: ValId,
    gscale: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let k = tl.rmt.rank;
    let spd_sched = ctx::rmt_spd(ctx.sched, ctx.gemm_dt, k);
    let v_mk = emit::make_view(&[u64::from(m), u64::from(k)], "pt_mk")?;
    let v_kk = emit::make_view(&[u64::from(k), u64::from(k)], "pt_rkk")?;
    let v_nk = emit::make_view(&[u64::from(n), u64::from(k)], "pt_rnk")?;
    let (ctx, [c0, c_orth]) = ctx.scratch_n(BlockLayout::f32(), [v_mk; 2]);
    let (ctx, [g_v, vh, vi, g_q, sq_half, sq_inv]) = ctx.scratch_n(BlockLayout::f32(), [v_kk; 6]);
    let (ctx, [z0_t, q_cur, q_use]) = ctx.scratch_n(BlockLayout::f32(), [v_nk; 3]);
    let (ctx, q_ssq) = ctx.scratch_vec(1, "pt_qs")?;
    let (ctx, q_next) = ctx.linear(tl.rmt.q_mat)?;
    let ctx = ctx
        .gemm(false, false, 1.0, 1, m, k, n, n_mat, tl.rmt.q_mat, c0)?
        .gemm_f32(true, false, 1.0, 1, k, k, m, c0, c0, g_v)?
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", 1), ("dim", k), ("steps", 15)],
            vec![1.0e-5, 1.0e-6],
            vec![g_v],
            vec![vh, vi],
        )
        .gemm_f32(false, false, 1.0, 1, m, k, k, c0, vh, c_orth)?
        .gemm(true, false, 1.0, 1, n, k, m, n_mat, c_orth, z0_t)?
        .run(
            opt_ops::row_ssq(),
            vec![("m", 1), ("n", n * k)],
            vec![],
            vec![z0_t],
            vec![q_ssq],
        )
        .gemm_f32(true, false, 1.0, 1, k, k, n, z0_t, z0_t, g_q)?
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", 1), ("dim", k), ("steps", 15)],
            vec![1.0e-5, 1.0e-6],
            vec![g_q],
            vec![sq_half, sq_inv],
        )
        .gemm_f32(false, false, 1.0, 1, n, k, k, z0_t, sq_half, q_cur)?
        .run(
            opt_ops::poly_qpair(),
            vec![("m", 1), ("k", n * k)],
            vec![],
            vec![tl.rmt.q_mat, q_cur, q_ssq, gscale],
            vec![q_next, q_use],
        );
    Ok((ctx, q_use))
}

#[cfg(test)]
fn tall_spike(
    ctx: emit::LowerCtx,
    m: u32,
    n: u32,
    tl: TallSlots,
    q_use: ValId,
    n_mat: ValId,
    s2: f32,
) -> Result<(emit::LowerCtx, [ValId; 6]), String> {
    let k = tl.rmt.rank;
    let spd_sched = ctx::rmt_spd(ctx.sched, ctx.gemm_dt, k);
    let v_kk = emit::make_view(&[u64::from(k), u64::from(k)], "pt_skk")?;
    let (ctx, c_mat) = ctx.scratch_mat(m, k, "pt_c")?;
    let (ctx, z_t) = ctx.scratch_mat(n, k, "pt_zt")?;
    let (ctx, [g_c, g_cs, s_half, s_inv]) = ctx.scratch_n(BlockLayout::f32(), [v_kk; 4]);
    let (ctx, csq) = ctx.scratch_vec(1, "pt_csq")?;
    let (ctx, inv_ssq) = ctx.scratch_vec(1, "pt_isq")?;
    let ctx = ctx
        .gemm(false, false, 1.0, 1, m, k, n, n_mat, q_use, c_mat)?
        .gemm(true, false, 1.0, 1, n, k, m, n_mat, c_mat, z_t)?
        .gemm_f32(true, false, 1.0, 1, k, k, n, q_use, z_t, g_c)?
        .run(
            opt_ops::tall_tr(),
            vec![("k", k)],
            vec![],
            vec![g_c],
            vec![csq],
        )
        .run(
            opt_ops::rmt_shift(),
            vec![("batch", 1), ("kk", k * k)],
            vec![s2],
            vec![g_c, tl.rmt.eye],
            vec![g_cs],
        )
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", 1), ("dim", k), ("steps", 15)],
            vec![1.0e-6, 1.0e-6],
            vec![g_cs],
            vec![s_half, s_inv],
        )
        .run(
            opt_ops::row_ssq(),
            vec![("m", 1), ("n", k * k)],
            vec![],
            vec![s_inv],
            vec![inv_ssq],
        );
    Ok((ctx, [c_mat, z_t, g_c, csq, s_half, inv_ssq]))
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn tall_bulk(
    ctx: emit::LowerCtx,
    m: u32,
    n: u32,
    tl: TallSlots,
    q_use: ValId,
    n_mat: ValId,
    sp: [ValId; 6],
    s2: f32,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let [_, z_t, g_c, csq, s_half, inv_ssq] = sp;
    let (k, b, p) = (tl.rmt.rank, tl.block, tl.p_cnt);
    let (bb, pbb) = (b * b, p * b * b);
    let inv_rem = if n > k { 1.0 / ((n - k) as f32) } else { 0.0 };
    let spd_sched = ctx::rmt_spd(ctx.sched, ctx.gemm_dt, b);
    let v_bb = emit::make_view(&[u64::from(p * b), u64::from(b)], "pt_bb")?;
    let (ctx, [g_raw, qz, zq, qgq, g_bs, b_half, b_inv]) =
        ctx.scratch_n(BlockLayout::f32(), [v_bb; 7]);
    let (ctx, [qg, bq, q_sq, h1_t]) = ctx.scratch_n(
        BlockLayout::f32(),
        [emit::make_view(&[u64::from(n), u64::from(k)], "pt_nk")?; 4],
    );
    let (ctx, [qbq, sqbq]) = ctx.scratch_n(
        BlockLayout::f32(),
        [emit::make_view(&[u64::from(k), u64::from(k)], "pt_kk")?; 2],
    );
    let (ctx, sblk2) = ctx.scratch_vec(1, "pt_sb2")?;
    let (ctx, w_bq) = ctx.scratch_mat(m, k, "pt_wbq")?;
    let ctx = ctx
        .run(
            opt_ops::poly_sblk(),
            vec![("batch", 1)],
            vec![s2, inv_rem, k as f32, POLY_ALPHA2],
            vec![csq, inv_ssq],
            vec![sblk2],
        )
        .run(
            opt_ops::tall_gram(),
            vec![("pbb", pbb), ("m", m), ("n", n)],
            vec![],
            vec![n_mat, tl.col_a, tl.col_b],
            vec![g_raw],
        )
        .gemm_f32(false, true, 1.0, p, b, b, k, q_use, z_t, qz)?
        .gemm_f32(false, true, 1.0, p, b, b, k, z_t, q_use, zq)?
        .gemm_f32(false, false, 1.0, 1, n, k, k, q_use, g_c, qg)?
        .gemm_f32(false, true, 1.0, p, b, b, k, qg, q_use, qgq)?
        .run(
            opt_ops::tall_gfix(),
            vec![("p", p), ("bb", bb)],
            vec![],
            vec![g_raw, qz, zq, qgq, tl.eye_b, sblk2],
            vec![g_bs],
        )
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", p), ("dim", b), ("steps", 15)],
            vec![1.0e-6, 1.0e-6],
            vec![g_bs],
            vec![b_half, b_inv],
        )
        .gemm_f32(false, false, 1.0, p, b, k, b, b_half, q_use, bq)?
        .gemm_f32(true, false, 1.0, 1, k, k, n, q_use, bq, qbq)?
        .run(
            ops::axpby(),
            vec![("m", k), ("n", k)],
            vec![1.0, 1.0, 0.0],
            vec![s_half, qbq],
            vec![sqbq],
        )
        .gemm_f32(false, false, 1.0, 1, n, k, k, q_use, sqbq, q_sq)?
        .run(
            ops::axpby(),
            vec![("m", n), ("n", k)],
            vec![1.0, -1.0, 0.0],
            vec![q_sq, bq],
            vec![h1_t],
        )
        .gemm(false, false, 1.0, 1, m, k, n, n_mat, bq, w_bq)?;
    Ok((ctx, [b_half, h1_t, w_bq]))
}

/// Lowers one zero-transpose right-sided tall `PolyPolar` step
/// (`PolyPolar.polypolar_tall`) directly into persistent `a.w [m, n]` in
/// `O(m n (k + b)) = O(m n polylog D)` FLOPs with zero `[m, n]` transpose.
#[cfg(test)]
pub(crate) fn emit_tall(
    b: PlanBuilder,
    bag: emit::SpecBag,
    gsched: uop::TileSchedule,
    gemm_dt: Option<uop::DType>,
    tl: TallSlots,
    a: TallArgs,
) -> Result<(PlanBuilder, emit::SpecBag), String> {
    if tl.rmt.dim != a.n || tl.block * tl.p_cnt != a.n {
        return Err(format!(
            "TallPoly dim mismatch: dim {} vs {}, {} * {}",
            tl.rmt.dim, a.n, tl.p_cnt, tl.block
        ));
    }
    let (nb, bag, n_mat) = faml::emit_frob(b, bag, 1, a.m, a.n, MEQ_FLOOR, a.pre)?;
    let ctx = emit::LowerCtx::new(nb, bag, emit::CastCache::new(), gsched, gemm_dt);
    let s2 = POLY_ALPHA2 / (a.n.max(1) as f32);
    let (ctx, q_use) = tall_refresh(ctx, a.m, a.n, tl, n_mat, a.gscale)?;
    let (ctx, sp) = tall_spike(ctx, a.m, a.n, tl, q_use, n_mat, s2)?;
    let (ctx, [b_half, h1_t, w_bq]) = tall_bulk(ctx, a.m, a.n, tl, q_use, n_mat, sp, s2)?;
    let (ctx, w1) = ctx.linear(a.w)?;
    let pbb = tl.p_cnt * tl.block * tl.block;
    let ctx = ctx.run(
        opt_ops::tall_step(tl.block, tl.rmt.rank),
        vec![("m", a.m), ("n", a.n), ("pbb", pbb), ("k", tl.rmt.rank)],
        vec![a.decay, a.gain],
        vec![
            a.w, n_mat, b_half, sp[0], h1_t, w_bq, q_use, tl.blk_off, tl.b_col, a.ctrl, a.gscale,
        ],
        vec![w1],
    );
    let (nb, nbag, _) = ctx.into_parts();
    Ok((nb, nbag))
}

#[cfg(test)]
mod tests {
    use super::super::poly::{alloc_poly, init_poly, poly_raw};
    use super::emit::{CastCache, LowerCtx, make_view};
    use super::*;
    use baux_ir::target::{CTRL_LEN, CTRL_LR, Cpu};
    use baux_ir::uop::TileSchedule;
    use baux_ir::{metal, tileir};

    #[test]
    fn test_polytall() {
        let (m, n, rank, blk) = (64u32, 16u32, 4u32, 4u32);
        let vm = make_view(&[u64::from(m), u64::from(n)], "t_m").unwrap();
        let v1 = make_view(&[1], "t_1").unwrap();
        let vc = make_view(&[CTRL_LEN as u64], "t_c").unwrap();
        let mut inp = vec![0.0f32; (m * n) as usize];
        for r in 0..m as usize {
            for c in 0..n as usize {
                let a = ((r * 13 + c * 7) % 29) as f32 - 14.0;
                inp[r * (n as usize) + c] =
                    a * 0.05 + if c == r % (n as usize) { 0.4 } else { 0.0 };
            }
        }
        // Reference: standard transposed `poly_polar`.
        let (b, pre_r) =
            PlanBuilder::new("ref").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, gs_r) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, pl) = alloc_poly(b, 1, m, n, rank, blk).unwrap();
        let (b, bag_r, out_r) = poly_raw(
            b,
            emit::SpecBag::new(),
            TileSchedule::default(),
            None,
            m,
            n,
            pl,
            pre_r,
            gs_r,
        )
        .unwrap();
        let (b, dst_r) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (bag_r, s_ax) = bag_r.def(ops::axpby());
        let plan_r = b
            .step(emit::kstep(
                "axpby",
                s_ax,
                vec![("m", m), ("n", n)],
                vec![1.0, 0.0, 0.0],
                vec![out_r, out_r],
                vec![dst_r],
                true,
            ))
            .compile()
            .unwrap();
        let mut st_r = State::new(Cpu, plan_r, &bag_r.items, Vec::new()).unwrap();
        init_poly(&mut st_r, pl).unwrap();
        st_r.write_f32(pre_r, &inp).unwrap();
        st_r.write_f32(gs_r, &[1.0]).unwrap();
        let st_r = st_r.run().unwrap();
        let u_ref = st_r.read_f32(dst_r, (m * n) as usize).unwrap();

        // Zero-transpose `emit_tall`: start at w = 0, lr = 1, gain = -1 => w' = U.
        let (b, w_t) =
            PlanBuilder::new("tall").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, pre_t) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, ctrl_t) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, gs_t) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, tl) = alloc_tall(b, n, rank, blk).unwrap();
        let (b, bag_t) = emit_tall(
            b,
            emit::SpecBag::new(),
            TileSchedule::default(),
            None,
            tl,
            TallArgs {
                m,
                n,
                w: w_t,
                pre: pre_t,
                decay: 0.0,
                gain: -1.0,
                ctrl: ctrl_t,
                gscale: gs_t,
            },
        )
        .unwrap();
        // Verify Metal 4 MSL and Hopper TileIR V13.3 codegen for every tall spec.
        for (sp, _) in &bag_t.items {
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
        let plan_t = b.compile().unwrap();
        let mut st_t = State::new(Cpu, plan_t, &bag_t.items, Vec::new()).unwrap();
        init_tall(&mut st_t, tl).unwrap();
        st_t.write_f32(pre_t, &inp).unwrap();
        let mut cv = [0.0f32; CTRL_LEN];
        cv[CTRL_LR] = 1.0;
        st_t.write_f32(ctrl_t, &cv).unwrap();
        st_t.write_f32(gs_t, &[1.0]).unwrap();
        let st_t = st_t.run().unwrap();
        let u_tall = st_t.read_f32(w_t, (m * n) as usize).unwrap();

        let max_err = u_ref
            .iter()
            .zip(&u_tall)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1.0e-4, "polytall vs transposed max_err={max_err}");
    }

    #[test]
    fn test_polyvec() {
        let len = 8u32;
        let vd = make_view(&[u64::from(len)], "v_d").unwrap();
        let v1 = make_view(&[1], "v_1").unwrap();
        let vc = make_view(&[CTRL_LEN as u64], "v_c").unwrap();
        let (b, w) =
            PlanBuilder::new("pv").persistent(BlockLayout::f32(), vd, Sharding::Replicated);
        let (b, mom) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
        let (b, grad) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
        let (b, ctrl) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, gs) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let ctx = LowerCtx::new(
            b,
            emit::SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let ctx = emit_pvec(ctx, len, 0.9, 0.0, w, mom, grad, ctrl, gs).unwrap();
        let (b, bag, _) = ctx.into_parts();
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
        let plan = b.compile().unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        let gv = [3.0f32, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        st.write_f32(w, &[1.0; 8]).unwrap();
        st.write_f32(grad, &gv).unwrap();
        let mut cv = [0.0f32; CTRL_LEN];
        cv[CTRL_LR] = 0.1;
        st.write_f32(ctrl, &cv).unwrap();
        st.write_f32(gs, &[1.0]).unwrap();
        let st = st.run().unwrap();
        let w1 = st.read_f32(w, 8).unwrap();
        let u0_0 = 1.9 * 3.0f64;
        let u0_1 = -1.9 * 4.0f64;
        let s2 = (u0_0 * u0_0 + u0_1 * u0_1) * f64::from(POLY_ALPHA2) / 8.0;
        let w0_want = (1.0 - 0.1 * u0_0 / Real::sqrt(u0_0 * u0_0 + s2)) as f32;
        let w1_want = (1.0 - 0.1 * u0_1 / Real::sqrt(u0_1 * u0_1 + s2)) as f32;
        assert!(
            (w1[0] - w0_want).abs() < 1.0e-5,
            "w1[0]={}, want {w0_want}",
            w1[0]
        );
        assert!(
            (w1[1] - w1_want).abs() < 1.0e-5,
            "w1[1]={}, want {w1_want}",
            w1[1]
        );
        assert!((w1[2] - 1.0).abs() < 1.0e-5, "w1[2]={}", w1[2]);
        assert!((w1[0] - 1.0).abs() < 0.1 && (w1[1] - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_polyrow() {
        let (m, n) = (4u32, 4u32);
        let vm = make_view(&[u64::from(m), u64::from(n)], "r_m").unwrap();
        let v1 = make_view(&[1], "r_1").unwrap();
        let vc = make_view(&[CTRL_LEN as u64], "r_c").unwrap();
        let (b, w) =
            PlanBuilder::new("pr").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, mom) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, grad) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, ctrl) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, gs) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let ctx = LowerCtx::new(
            b,
            emit::SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let ctx = emit_rowpoly(ctx, m, n, 0.9, 0.0, w, mom, grad, ctrl, gs).unwrap();
        let (b, bag, _) = ctx.into_parts();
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
        let plan = b.compile().unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        // Row 0: frequent head token (100x), Row 1: tail token (10x), Row 2: tiny drift
        // (0.01x), Row 3: exact zero row.
        let gv = [
            100.0f32, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        st.write_f32(w, &[0.0; 16]).unwrap();
        st.write_f32(grad, &gv).unwrap();
        let mut cv = [0.0f32; CTRL_LEN];
        cv[CTRL_LR] = 0.1;
        st.write_f32(ctrl, &cv).unwrap();
        st.write_f32(gs, &[1.0]).unwrap();
        let st = st.run().unwrap();
        let w1 = st.read_f32(w, 16).unwrap();
        let tot = 100.0f64 * 100.0 + 10.0 * 10.0 + 0.01 * 0.01;
        let s2 = tot * f64::from(POLY_ALPHA2) / 4.0;
        let head_want = (-0.2 * 100.0 / Real::sqrt(100.0 * 100.0 + s2)) as f32;
        assert!((w1[0] - head_want).abs() < 1.0e-3, "head={}", w1[0]);
        assert!(w1[4] < -0.05 && w1[4] > -0.2, "tail={}", w1[4]);
        assert!(w1[8].abs() < 5.0e-4, "drift={}", w1[8]);
        assert_eq!(w1[12], 0.0);
        let mv = st.read_f32(mom, 16).unwrap();
        // mom = mu * 0 + grad for finite gated entries, 0 elsewhere.
        assert!((mv[0] - 100.0).abs() < 1.0e-6, "mom[0]={}", mv[0]);
        assert!((mv[4] - 10.0).abs() < 1.0e-6, "mom[4]={}", mv[4]);
        assert!((mv[8] - 0.01).abs() < 1.0e-6, "mom[8]={}", mv[8]);
        assert_eq!(mv[12], 0.0);
    }
}
