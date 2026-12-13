use super::super::emit::{CastCache, LowerCtx, SpecBag};
use super::super::opt_ops;
use super::super::opt_sub;
use super::polar::{self, CondState, MatSlot, MndSlots, OptSpec};
use super::slots::emit_polar;
use alloc::string::String;
use alloc::vec;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, ValId};
use baux_ir::target::CTRL_LR;
use baux_ir::uop::TileSchedule;
use baux_semantics::muon::MEQ_FLOOR;
use baux_semantics::real::Real;

type MndIds = (ValId, ValId, ValId, ValId);

#[allow(clippy::too_many_arguments)]
fn opt_bada(
    ctx: LowerCtx,
    batch: u32,
    m: u32,
    n: u32,
    beta: f32,
    src: ValId,
    c0: Option<ValId>,
    gscale: ValId,
) -> Result<(LowerCtx, Option<(ValId, ValId)>), String> {
    let Some(c0) = c0 else {
        return Ok((ctx, None));
    };
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, nbag, c1, ssq) = polar::emit_bada(b, bag, batch, m, n, beta, src, c0, gscale)?;
    Ok((
        LowerCtx::new(nb, nbag, casts, sched, gemm_dt),
        Some((c1, ssq)),
    ))
}

fn ctx_frob(
    ctx: LowerCtx,
    batch: u32,
    m: u32,
    n: u32,
    src: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, bag, u) = opt_sub::emit_frob(b, bag, batch, m, n, MEQ_FLOOR, src)?;
    Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), u))
}

#[allow(clippy::too_many_arguments)]
fn ctx_polar(
    ctx: LowerCtx,
    batch: u32,
    m: u32,
    n: u32,
    src: ValId,
    steps: u32,
    ada_c: Option<(ValId, ValId)>,
) -> Result<(LowerCtx, ValId), String> {
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, mut casts) = ctx.into_parts();
    let (nb, bag, pol) = emit_polar(
        b, bag, &mut casts, sched, gemm_dt, batch, m, n, src, steps, ada_c,
    )?;
    Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), pol))
}

#[derive(Clone, Copy)]
struct SpikeStep {
    opt: OptSpec,
    m: u32,
    n: u32,
    sp_l: opt_sub::SpikeSlots,
    sp_r: Option<opt_sub::SpikeSlots>,
    ada_slot: Option<ValId>,
    acts: Option<(ValId, ValId, u32)>,
    upd0: ValId,
    gscale: ValId,
}

fn warm_side(
    ctx: LowerCtx,
    opt: OptSpec,
    sp: opt_sub::SpikeSlots,
    act: ValId,
    seq: u32,
    gscale: ValId,
) -> Result<(LowerCtx, (ValId, ValId, u32)), String> {
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, bag, nc, u, _, qc, t) = opt_sub::warm_spike(
        b,
        bag,
        casts,
        sched,
        gemm_dt,
        sp,
        act,
        seq,
        opt.curv_beta,
        opt.ridge,
        gscale,
    )?;
    let (nb, bag, mh) = opt_sub::emit_halfcore(nb, bag, sp.rank, qc, t)?;
    Ok((LowerCtx::new(nb, bag, nc, sched, gemm_dt), (u, mh, sp.rank)))
}

fn apply_side(
    ctx: LowerCtx,
    m: u32,
    n: u32,
    left: Option<(ValId, ValId, u32)>,
    right: Option<(ValId, ValId, u32)>,
    inp: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, bag, nc, out) =
        opt_sub::apply_half(b, bag, casts, sched, gemm_dt, m, n, left, right, inp)?;
    Ok((LowerCtx::new(nb, bag, nc, sched, gemm_dt), out))
}

#[allow(clippy::too_many_arguments)]
fn whiten_left(
    ctx: LowerCtx,
    opt: OptSpec,
    sp: opt_sub::SpikeSlots,
    x_act: ValId,
    seq: u32,
    m: u32,
    n: u32,
    upd0: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, bag, nc, u, m_mat, _, t) = opt_sub::warm_spike(
        b,
        bag,
        casts,
        sched,
        gemm_dt,
        sp,
        x_act,
        seq,
        opt.curv_beta,
        opt.ridge,
        gscale,
    )?;
    let (nb, bag, nc, pre) = opt_sub::apply_spike(
        nb,
        bag,
        nc,
        sched,
        gemm_dt,
        m,
        n,
        (u, m_mat, t, sp.rank),
        None,
        upd0,
    )?;
    Ok((LowerCtx::new(nb, bag, nc, sched, gemm_dt), pre))
}

fn polar_with(ctx: LowerCtx, st: SpikeStep, pre: ValId) -> Result<(LowerCtx, ValId), String> {
    let (ctx, ada_c) = opt_bada(
        ctx,
        1,
        st.m,
        st.n,
        st.opt.curv_beta,
        pre,
        st.ada_slot,
        st.gscale,
    )?;
    ctx_polar(ctx, 1, st.m, st.n, pre, st.opt.polar_steps, ada_c)
}

fn emit_newton(ctx: LowerCtx, st: SpikeStep) -> Result<(LowerCtx, ValId, f32), String> {
    let (x_act, _, seq) = st.acts.ok_or("missing activations for NewtonPolar")?;
    let (ctx, pre) = whiten_left(
        ctx, st.opt, st.sp_l, x_act, seq, st.m, st.n, st.upd0, st.gscale,
    )?;
    let (ctx, pol) = polar_with(ctx, st, pre)?;
    let aspect = Real::sqrt(f64::from(st.n) / f64::from(st.m.max(1))) as f32;
    Ok((ctx, pol, aspect))
}

fn emit_spike(ctx: LowerCtx, st: SpikeStep) -> Result<(LowerCtx, ValId, f32), String> {
    let (x_act, dy, seq) = st.acts.ok_or("missing activations for spiked pullback")?;
    let (ctx, l_side) = warm_side(ctx, st.opt, st.sp_l, x_act, seq, st.gscale)?;
    let (ctx, right) = if let Some(sr) = st.sp_r {
        let (ctx, r_side) = warm_side(ctx, st.opt, sr, dy, seq, st.gscale)?;
        (ctx, Some(r_side))
    } else {
        (ctx, None)
    };
    let (ctx, pre) = apply_side(ctx, st.m, st.n, Some(l_side), right, st.upd0)?;
    let (ctx, pol) = polar_with(ctx, st, pre)?;
    let (ctx, pulled) = apply_side(ctx, st.m, st.n, Some(l_side), right, pol)?;
    let (ctx, unit) = ctx_frob(ctx, 1, st.m, st.n, pulled)?;
    let aspect = Real::sqrt(f64::from(st.n) / f64::from(st.m.max(1))) as f32;
    Ok((
        ctx,
        unit,
        aspect * (Real::sqrt(f64::from(st.m.min(st.n).max(1))) as f32),
    ))
}

fn step_mona(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    cross_raw: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (Some(em0), Some(mb)) = (slot.mona, opt.mona_beta) else {
        return Ok((ctx, cross_raw));
    };
    let (ctx, em1) = ctx.linear(em0)?;
    let (ctx, c_t) = ctx.scratch_mat(slot.in_dim, slot.out_dim, "up_mn")?;
    let ctx = ctx.run(
        opt_ops::mona_ssa(),
        vec![("m", slot.in_dim), ("n", slot.out_dim)],
        vec![mb],
        vec![cross_raw, em0, gscale],
        vec![em1, c_t],
    );
    Ok((ctx, c_t))
}

fn step_polya(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    p0: ValId,
    cross: ValId,
    ctrl: ValId,
    gscale: ValId,
) -> Result<LowerCtx, String> {
    let (m, n) = (slot.in_dim, slot.out_dim);
    let (ctx, bp) = ctx.scratch_vec(n, "up_bp")?;
    let (ctx, p1) = ctx.linear(p0)?;
    let (ctx, w1) = ctx.linear(slot.w)?;
    let (ctx, m1) = ctx.linear(slot.mom)?;
    Ok(ctx
        .run(
            opt_ops::col_sqema(),
            vec![("n", n), ("m", m)],
            vec![opt.curv_beta],
            vec![cross, p0, gscale],
            vec![bp, p1],
        )
        .run(
            opt_ops::gated_polya(),
            vec![("m", m), ("n", n)],
            vec![
                opt.momentum,
                opt.ridge.max(1.0e-4),
                CTRL_LR as f32,
                opt.decay,
            ],
            vec![slot.w, slot.mom, cross, p1, ctrl, gscale],
            vec![w1, m1],
        ))
}

fn step_mnd(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    mnd: MndSlots,
    cross: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, MndIds), String> {
    let (m, n) = (slot.in_dim, slot.out_dim);
    let mscale = (1.0 - opt.momentum).max(0.0);
    let (ctx, brv) = ctx.scratch_vec(m, "up_r")?;
    let (ctx, bcv) = ctx.scratch_vec(n, "up_c")?;
    let (ctx, rv1) = ctx.linear(mnd.row_v)?;
    let (ctx, cv1) = ctx.linear(mnd.col_v)?;
    let (ctx, rm) = ctx.scratch_vec(1, "up_rm")?;
    let (ctx, cm) = ctx.scratch_vec(1, "up_cm")?;
    let ctx = ctx
        .run(
            opt_ops::mnd_grows(),
            vec![("m", m), ("n", n)],
            vec![opt.curv_beta, mscale],
            vec![cross, slot.mom, mnd.row_v, gscale],
            vec![brv, rv1],
        )
        .run(
            opt_ops::mnd_gcols(),
            vec![("n", n), ("m", m)],
            vec![opt.curv_beta, mscale],
            vec![cross, slot.mom, mnd.col_v, gscale],
            vec![bcv, cv1],
        )
        .run(
            opt_ops::vec_sum(),
            vec![("n", m)],
            vec![1.0 / (m as f32)],
            vec![rv1],
            vec![rm],
        )
        .run(
            opt_ops::vec_sum(),
            vec![("n", n)],
            vec![1.0 / (n as f32)],
            vec![cv1],
            vec![cm],
        );
    Ok((ctx, (rv1, cv1, rm, cm)))
}

fn step_mom(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    cross: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (m, n) = (slot.in_dim, slot.out_dim);
    let (ctx, m1) = ctx.linear(slot.mom)?;
    let (ctx, u0) = ctx.scratch_mat(m, n, "up_u0")?;
    if let Some(pg0) = slot.cond.prev_cross() {
        let (ctx, pg1) = ctx.linear(pg0)?;
        Ok((
            ctx.run(
                opt_ops::rel_mom(),
                vec![("m", m), ("n", n)],
                vec![opt.momentum, opt.secant],
                vec![cross, slot.mom, pg0, gscale],
                vec![m1, pg1, u0],
            ),
            u0,
        ))
    } else {
        Ok((
            ctx.run(
                opt_ops::gated_mom(),
                vec![("m", m), ("n", n)],
                vec![opt.momentum],
                vec![cross, slot.mom, gscale],
                vec![m1, u0],
            ),
            u0,
        ))
    }
}

fn run_mnd(
    ctx: LowerCtx,
    m: u32,
    n: u32,
    src: ValId,
    ms: MndIds,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, dst) = ctx.scratch_mat(m, n, "up_ma")?;
    Ok((
        ctx.run(
            opt_ops::mnd_apply(),
            vec![("m", m), ("n", n)],
            vec![opt_ops::MND_EPS],
            vec![src, ms.0, ms.1, ms.2, ms.3],
            vec![dst],
        ),
        dst,
    ))
}

fn cond_polar(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    src: ValId,
    ac_slot: Option<ValId>,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (batch, mr, n) = (slot.matrices.max(1), slot.mat_rows(), slot.out_dim);
    let (ctx, ada_c) = opt_bada(ctx, batch, mr, n, opt.curv_beta, src, ac_slot, gscale)?;
    ctx_polar(ctx, batch, mr, n, src, opt.polar_steps, ada_c)
}

fn cond_mnddiag(
    ctx: LowerCtx,
    slot: MatSlot,
    upd0: ValId,
    ms: MndIds,
) -> Result<(LowerCtx, ValId), String> {
    let (m, n, batch, mr) = (
        slot.in_dim,
        slot.out_dim,
        slot.matrices.max(1),
        slot.mat_rows(),
    );
    let (ctx, s1) = run_mnd(ctx, m, n, upd0, ms)?;
    let (ctx, s2) = run_mnd(ctx, m, n, s1, ms)?;
    if batch == 1 {
        let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
        let (b, bag, casts) = ctx.into_parts();
        let (nb, bag, normed) = opt_sub::emit_snorm(b, bag, m, n, MEQ_FLOOR, s2)?;
        return Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), normed));
    }
    let rms_gain = Real::sqrt(f64::from(mr.min(n).max(1))) as f32;
    let (ctx, u_unit) = ctx_frob(ctx, batch, mr, n, s2)?;
    let (ctx, scaled) = ctx.scratch_mat(m, n, "up_sc")?;
    let ctx = ctx.run(
        ops::axpby(),
        vec![("m", m), ("n", n)],
        vec![rms_gain, 0.0, 0.0],
        vec![u_unit, u_unit],
        vec![scaled],
    );
    Ok((ctx, scaled))
}

#[allow(clippy::too_many_arguments)]
fn cond_relfaml(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    rmt: opt_sub::RmtSlots,
    c0: ValId,
    upd0: ValId,
    mnd_state: Option<MndIds>,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (m, n, batch, mr) = (
        slot.in_dim,
        slot.out_dim,
        slot.matrices.max(1),
        slot.mat_rows(),
    );
    let (ctx, pre) = if let Some(ms) = mnd_state {
        run_mnd(ctx, m, n, upd0, ms)?
    } else {
        (ctx, upd0)
    };
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, bag, ac1, _) = polar::emit_bada(b, bag, batch, mr, n, opt.curv_beta, pre, c0, gscale)?;
    let (nb, bag, u_out) =
        opt_sub::rel_faml(nb, bag, sched, gemm_dt, mr, n, rmt, ac1, pre, gscale)?;
    let ctx = LowerCtx::new(nb, bag, casts, sched, gemm_dt);
    if let Some(ms) = mnd_state {
        run_mnd(ctx, m, n, u_out, ms)
    } else {
        Ok((ctx, u_out))
    }
}

#[allow(clippy::too_many_arguments)]
fn cond_krondiag(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    left: opt_sub::SpikeSlots,
    right: opt_sub::SpikeSlots,
    upd0: ValId,
    acts: Option<(ValId, ValId, u32)>,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (x_act, dy, seq) = acts.ok_or("missing activations for KronDiag")?;
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, bag, nc, pre) = opt_sub::kron_pre(
        b,
        bag,
        casts,
        sched,
        gemm_dt,
        opt_sub::KronArgs {
            sp_l: left,
            sp_r: right,
            seq,
            x_act,
            dy,
            upd: upd0,
            beta: opt.curv_beta,
            ridge: opt.ridge,
            gscale,
        },
    )?;
    let (nb, bag, normed) =
        opt_sub::emit_snorm(nb, bag, slot.in_dim, slot.out_dim, MEQ_FLOOR, pre)?;
    Ok((LowerCtx::new(nb, bag, nc, sched, gemm_dt), normed))
}

fn cond_rmt(
    ctx: LowerCtx,
    slot: MatSlot,
    rmt: opt_sub::RmtSlots,
    upd0: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, bag, u_out) = opt_sub::rmt_polar(
        b,
        bag,
        sched,
        gemm_dt,
        slot.mat_rows(),
        slot.out_dim,
        rmt,
        upd0,
        gscale,
    )?;
    Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), u_out))
}

#[allow(clippy::too_many_arguments)]
fn cond_poly(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    pl: opt_sub::PolySlots,
    spike: Option<opt_sub::SpikeSlots>,
    acts: Option<(ValId, ValId, u32)>,
    upd0: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    if let (Some(sp), Some((x_act, _, seq))) = (spike, acts) {
        let (ctx, pre) = whiten_left(
            ctx,
            opt,
            sp,
            x_act,
            seq,
            slot.mat_rows(),
            slot.out_dim,
            upd0,
            gscale,
        )?;
        let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
        let (b, bag, casts) = ctx.into_parts();
        let (nb, bag, u_out) = opt_sub::poly_raw(
            b,
            bag,
            sched,
            gemm_dt,
            slot.mat_rows(),
            slot.out_dim,
            pl,
            pre,
            gscale,
        )?;
        return Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), u_out));
    }
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, bag, u_out) = opt_sub::poly_polar(
        b,
        bag,
        sched,
        gemm_dt,
        slot.mat_rows(),
        slot.out_dim,
        pl,
        upd0,
        gscale,
    )?;
    Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), u_out))
}

fn cond_strip(
    ctx: LowerCtx,
    slot: MatSlot,
    sp: opt_sub::StripSlots,
    upd0: ValId,
    aspect: f32,
) -> Result<(LowerCtx, ValId, f32), String> {
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (nb, bag, u_out) = opt_sub::strip_polar(
        b,
        bag,
        sched,
        gemm_dt,
        slot.mat_rows(),
        slot.out_dim,
        sp,
        upd0,
    )?;
    let gain = aspect / (Real::sqrt(f64::from(sp.p_one * sp.p_two)) as f32);
    Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), u_out, gain))
}

fn cond_mndpol(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    upd0: ValId,
    ada_c: Option<ValId>,
    ms: MndIds,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, pre) = run_mnd(ctx, slot.in_dim, slot.out_dim, upd0, ms)?;
    let (ctx, pol) = cond_polar(ctx, slot, opt, pre, ada_c, gscale)?;
    run_mnd(ctx, slot.in_dim, slot.out_dim, pol, ms)
}

#[allow(clippy::too_many_arguments)]
fn step_cond(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    upd0: ValId,
    mnd_state: Option<MndIds>,
    acts: Option<(ValId, ValId, u32)>,
    gscale: ValId,
) -> Result<(LowerCtx, ValId, f32), String> {
    let (m, n, mr) = (slot.in_dim, slot.out_dim, slot.mat_rows());
    let aspect = Real::sqrt(f64::from(n) / f64::from(mr.max(1))) as f32;
    let sp_step = |sp_l, sp_r, ada_slot| SpikeStep {
        opt,
        m,
        n,
        sp_l,
        sp_r,
        ada_slot,
        acts,
        upd0,
        gscale,
    };
    let (ctx, out) = match (slot.cond, mnd_state) {
        (CondState::MndPolar { ada_c, .. }, Some(ms)) => {
            cond_mndpol(ctx, slot, opt, upd0, ada_c, ms, gscale)?
        }
        (CondState::MndDiag { .. }, Some(ms)) => cond_mnddiag(ctx, slot, upd0, ms)?,
        (CondState::KronPolar { left, right, ada_c }, _) => {
            return emit_spike(ctx, sp_step(left, Some(right), ada_c));
        }
        (CondState::NewtonPolar { left, ada_c }, _) => {
            return emit_newton(ctx, sp_step(left, None, ada_c));
        }
        (CondState::KronDiag { left, right }, _) => {
            cond_krondiag(ctx, slot, opt, left, right, upd0, acts, gscale)?
        }
        (CondState::RmtPolar { rmt }, _) => cond_rmt(ctx, slot, rmt, upd0, gscale)?,
        (CondState::PolyPolar { poly, spike }, _) => {
            cond_poly(ctx, slot, opt, poly, spike, acts, upd0, gscale)?
        }
        (CondState::RelFaml { rmt, ada_c, .. }, ms) => {
            cond_relfaml(ctx, slot, opt, rmt, ada_c, upd0, ms, gscale)?
        }
        (
            CondState::StripPolar {
                strip: Some(sp), ..
            },
            _,
        ) => {
            return cond_strip(ctx, slot, sp, upd0, aspect);
        }
        (CondState::Polar { ada_c } | CondState::StripPolar { strip: None, ada_c }, _) => {
            cond_polar(ctx, slot, opt, upd0, ada_c, gscale)?
        }
        _ => unreachable!("Polya returns early and MND variants always populate mnd_state"),
    };
    Ok((ctx, out, aspect))
}

#[allow(clippy::too_many_arguments)]
fn step_finish(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    final_upd: ValId,
    mnd_state: Option<MndIds>,
    gain: f32,
    ctrl: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag, CastCache), String> {
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (b, bag, upd) = if opt.metric_gs {
        opt_sub::emit_mgs(
            b,
            bag,
            slot.matrices.max(1),
            slot.mat_rows(),
            slot.out_dim,
            slot.w,
            final_upd,
            mnd_state,
        )?
    } else {
        (b, bag, final_upd)
    };
    let ctx = LowerCtx::new(b, bag, casts, sched, gemm_dt);
    let (ctx, w1) = ctx.linear(slot.w)?;
    Ok(ctx
        .run(
            opt_ops::gated_step(),
            vec![("m", slot.in_dim), ("n", slot.out_dim)],
            vec![CTRL_LR as f32, opt.decay, gain],
            vec![slot.w, upd, ctrl, gscale],
            vec![w1],
        )
        .into_parts())
}

/// Single unified pure-functional batched matrix optimizer step emitter shared
/// by dense Transformers (`lower_train`), discontinuous Moreau networks
/// (`lower_prox`), `mHC-4` (`lower_mhc`, `mhc_site`), and `1M`-context
/// streaming plans (`lower_stream`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_matstep(
    b: PlanBuilder,
    bag: SpecBag,
    casts: &mut CastCache,
    sched: TileSchedule,
    slot: MatSlot,
    opt: OptSpec,
    cross_raw: ValId,
    acts: Option<(ValId, ValId, u32)>,
    ctrl: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag), String> {
    let ctx = LowerCtx::new(b, bag, core::mem::take(casts), sched, opt.gemm_dtype);
    let (ctx, cross) = step_mona(ctx, slot, opt, cross_raw, gscale)?;
    if let CondState::Polya { prec: p0 } = slot.cond {
        let (nb, nbag, nc) = step_polya(ctx, slot, opt, p0, cross, ctrl, gscale)?.into_parts();
        *casts = nc;
        return Ok((nb, nbag));
    }
    let (ctx, mnd_state) = if let Some(mnd) = slot.cond.mnd() {
        let (ctx, ms) = step_mnd(ctx, slot, opt, mnd, cross, gscale)?;
        (ctx, Some(ms))
    } else {
        (ctx, None)
    };
    let (ctx, upd0) = step_mom(ctx, slot, opt, cross, gscale)?;
    let (ctx, final_upd, gain) = step_cond(ctx, slot, opt, upd0, mnd_state, acts, gscale)?;
    let (nb, nbag, nc) = step_finish(ctx, slot, opt, final_upd, mnd_state, gain, ctrl, gscale)?;
    *casts = nc;
    Ok((nb, nbag))
}
