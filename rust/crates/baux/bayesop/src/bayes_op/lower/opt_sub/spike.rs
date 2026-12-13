use super::super::emit::{self, CastCache, LowerCtx};
use super::super::opt_ops;
use super::norm::SpikeSlots;
use alloc::string::String;
use alloc::vec;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, Sharding, ValId};
use baux_ir::target::{CTRL_ELR, State, Target};
use baux_ir::uop::TileSchedule;
use baux_semantics::arena::{ArenaLane, BlockLayout};
use baux_semantics::muon::MEQ_FLOOR;

fn mgs_dots(
    ctx: LowerCtx,
    rows: u32,
    n: u32,
    w: ValId,
    upd: ValId,
    mnd_state: Option<(ValId, ValId, ValId, ValId)>,
) -> Result<(LowerCtx, ValId, ValId), String> {
    let (ctx, rdot) = ctx.scratch_vec(rows, "mgs_rd")?;
    let (ctx, rnrm) = ctx.scratch_vec(rows, "mgs_rn")?;
    let ctx = if let Some((rv, cv, rm, cm)) = mnd_state {
        ctx.run(
            opt_ops::gs_mdot(),
            vec![("m", rows), ("n", n)],
            vec![opt_ops::MND_EPS],
            vec![w, upd, rv, cv, rm, cm],
            vec![rdot],
        )
        .run(
            opt_ops::gs_mdot(),
            vec![("m", rows), ("n", n)],
            vec![opt_ops::MND_EPS],
            vec![w, w, rv, cv, rm, cm],
            vec![rnrm],
        )
    } else {
        ctx.run(
            opt_ops::gs_edot(),
            vec![("m", rows), ("n", n)],
            vec![],
            vec![w, upd],
            vec![rdot],
        )
        .run(
            opt_ops::row_ssq(),
            vec![("m", rows), ("n", n)],
            vec![],
            vec![w],
            vec![rnrm],
        )
    };
    Ok((ctx, rdot, rnrm))
}

/// Unified single-matrix and batched metric-geodesic tangent-space projection
/// (`MetricGS`, `RelFaml.mat_mgs`): removes the exact `M`-radial component
/// `<upd_b, w_b>_M / ||w_b||_M^2 * w_b` for each of `batch` independent
/// `[m, n]` matrices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_mgs(
    b: PlanBuilder,
    bag: emit::SpecBag,
    batch: u32,
    m: u32,
    n: u32,
    w: ValId,
    upd: ValId,
    mnd_state: Option<(ValId, ValId, ValId, ValId)>,
) -> Result<(PlanBuilder, emit::SpecBag, ValId), String> {
    let rows = batch.checked_mul(m).ok_or("MetricGS row overflow")?;
    let ctx = LowerCtx::new(b, bag, CastCache::new(), TileSchedule::default(), None);
    let (ctx, rdot, rnrm) = mgs_dots(ctx, rows, n, w, upd, mnd_state)?;
    let (ctx, num) = ctx.scratch_vec(batch, "mgs_num")?;
    let (ctx, den) = ctx.scratch_vec(batch, "mgs_den")?;
    let (ctx, dst) = ctx.scratch_mat(rows, n, "mgs_w")?;
    let ctx = if batch == 1 {
        ctx.run(
            opt_ops::vec_sum(),
            vec![("n", m)],
            vec![1.0],
            vec![rdot],
            vec![num],
        )
        .run(
            opt_ops::vec_sum(),
            vec![("n", m)],
            vec![1.0],
            vec![rnrm],
            vec![den],
        )
        .run(
            opt_ops::gs_proj(),
            vec![("m", m), ("n", n)],
            vec![MEQ_FLOOR],
            vec![upd, w, num, den],
            vec![dst],
        )
    } else {
        let elems = m.checked_mul(n).ok_or("MetricGS matrix size overflow")?;
        ctx.run(
            opt_ops::block_sum(),
            vec![("m", batch), ("n", m)],
            vec![],
            vec![rdot],
            vec![num],
        )
        .run(
            opt_ops::block_sum(),
            vec![("m", batch), ("n", m)],
            vec![],
            vec![rnrm],
            vec![den],
        )
        .run(
            opt_ops::gs_bproj(),
            vec![("m", batch), ("n", elems)],
            vec![MEQ_FLOOR],
            vec![upd, w, num, den],
            vec![dst],
        )
    };
    let (nb, nbag, _) = ctx.into_parts();
    Ok((nb, nbag, dst))
}

/// Lowers `TiedAlias` clipped-row LMO (`tied_tau` + 3x `(tied_clip, tied_free)`
/// + `tied_step`) on `[v, d]` momentum `b_emb` into persistent `embed0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tied(
    mut b: PlanBuilder,
    bag: emit::SpecBag,
    v: u32,
    d: u32,
    embed0: ValId,
    b_emb: ValId,
    cap: f32,
    ridge: f32,
    decay: f32,
    ctrl: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, emit::SpecBag), String> {
    let (bag, s_tau) = bag.def(opt_ops::tied_tau());
    let (bag, s_clip) = bag.def(opt_ops::tied_clip());
    let (bag, s_free) = bag.def(opt_ops::tied_free());
    let (bag, s_step) = bag.def(opt_ops::tied_step());
    let vv = emit::make_view(&[u64::from(v)], "ta_v")?;
    let (nb, ssq) = b.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
    let (nb, mut tau_cur) = nb.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
    b = nb.step(emit::kstep(
        "tied_tau",
        s_tau,
        vec![("m", v), ("n", d)],
        vec![ridge],
        vec![b_emb],
        vec![ssq, tau_cur],
        true,
    ));
    for _ in 0..3 {
        let (nb, cnt) = b.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
        let (nb, fssq) = nb.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
        let (nb, tau_nxt) = nb.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
        b = nb
            .step(emit::kstep(
                "tied_clip",
                s_clip,
                vec![("m", v), ("n", d)],
                vec![cap],
                vec![b_emb, tau_cur],
                vec![cnt],
                true,
            ))
            .step(emit::kstep(
                "tied_free",
                s_free,
                vec![("m", v), ("n", d)],
                vec![cap],
                vec![b_emb, tau_cur, cnt],
                vec![fssq, tau_nxt],
                true,
            ));
        tau_cur = tau_nxt;
    }
    let (nb, embed1) = b.linear(embed0)?;
    b = nb.step(emit::kstep(
        "tied_step",
        s_step,
        vec![("m", v), ("n", d)],
        vec![cap, CTRL_ELR as f32, decay],
        vec![embed0, b_emb, tau_cur, ctrl, gscale],
        vec![embed1],
        true,
    ));
    Ok((b, bag))
}

pub(crate) fn alloc_spike(
    b: PlanBuilder,
    dim: u32,
    spike_rank: u32,
) -> Result<(PlanBuilder, SpikeSlots), String> {
    let rank = spike_rank.clamp(1, 32).min(dim.max(1));
    let vu = emit::make_view(&[u64::from(dim), u64::from(rank)], "sp_u")?;
    let vr = emit::make_view(&[u64::from(rank), u64::from(rank)], "sp_r")?;
    let v1 = emit::make_view(&[1], "sp_tau")?;
    let (b, u_mat) = b.persistent(BlockLayout::f32(), vu, Sharding::Replicated);
    let (b, c_mat) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, m_mat) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, q_orth) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, q_core) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, p_core_inv) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, tau_stats) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    Ok((
        b,
        SpikeSlots {
            dim,
            rank,
            u_mat,
            c_mat,
            m_mat,
            q_orth,
            q_core,
            p_core_inv,
            tau_stats,
        },
    ))
}

pub(crate) fn init_spike<T: Target>(st: &mut State<T>, sp: SpikeSlots) -> Result<(), T::Err> {
    let r = sp.rank as usize;
    let mut u = vec![0.0f32; (sp.dim as usize) * r];
    let mut eye = vec![0.0f32; r * r];
    for i in 0..r {
        u[i * r + i] = 1.0;
        eye[i * r + i] = 1.0;
    }
    st.write_f32(sp.u_mat, &u)?;
    st.write_f32(sp.q_orth, &eye)?;
    st.write_f32(sp.q_core, &eye)?;
    st.write_f32(sp.p_core_inv, &eye)?;
    st.write_f32(sp.tau_stats, &[1.0])
}

pub(crate) fn emit_halfcore(
    b: PlanBuilder,
    bag: emit::SpecBag,
    rank: u32,
    q_core: ValId,
    tau_stats: ValId,
) -> Result<(PlanBuilder, emit::SpecBag, ValId), String> {
    let (bag, s_fh) = bag.def(ops::ftu_half());
    let vr = emit::make_view(&[u64::from(rank), u64::from(rank)], "fh_m")?;
    let (nb, m_half) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
    let nb = nb.step(emit::kstep(
        "ftu_half",
        s_fh,
        vec![("m", rank), ("n", rank)],
        vec![],
        vec![q_core, tau_stats],
        vec![m_half],
        true,
    ));
    Ok((nb, bag, m_half))
}
