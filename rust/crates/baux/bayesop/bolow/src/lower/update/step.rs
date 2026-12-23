//! Pure-functional (`#![no_std]`) stage-composed matrix step emitter:
//! `Stage 1 (Mom) -> Stage 2 pre (Metric) -> Stage 3 (Spectral) -> Stage 2 post
//! -> Stage 4 (Post / tangent_proj / gated_step)`.

use super::super::emit::{CastCache, LowerCtx, SpecBag};
use super::super::opt_ops;
use super::super::opt_sub;
use super::super::tx::BulkKind;
use super::polar::{self, MatSlot, MetricState, MndSlots, OptSpec, SpecState};
use super::slots::emit_polar;
use ::ops::ops;
use ::plan::plan::{PlanBuilder, ValId};
use ::uop::uop::TileSchedule;
use alloc::string::String;
use alloc::vec;
use semantics::muon::MEQ_FLOOR;
use semantics::real::Real;

type MndIds = (ValId, ValId, ValId, ValId);
type SpikeSide = (ValId, ValId, u32);

enum MetricCtx {
    None,
    Bidiag(MndIds),
    Kron {
        left: SpikeSide,
        right: SpikeSide,
    },
    Gauge {
        slots: opt_sub::GaugeSlots,
        ctx: opt_sub::GaugeCtx,
    },
}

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

fn warm_side(
    ctx: LowerCtx,
    opt: OptSpec,
    sp: opt_sub::SpikeSlots,
    act: ValId,
    seq: u32,
    gscale: ValId,
) -> Result<(LowerCtx, SpikeSide), String> {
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
    left: Option<SpikeSide>,
    right: Option<SpikeSide>,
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
                opt.lr_slot as f32,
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
    if let Some(pg0) = slot.cond.prev_cross {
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

#[allow(clippy::too_many_arguments)]
fn metric_enter(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    upd0: ValId,
    mnd_state: Option<MndIds>,
    acts: Option<(ValId, ValId, u32)>,
    gscale: ValId,
) -> Result<(LowerCtx, ValId, MetricCtx), String> {
    let (m, n) = (slot.in_dim, slot.out_dim);
    let is_snorm = matches!(slot.cond.spectral, SpecState::SpecNorm);
    match slot.cond.metric {
        MetricState::Identity | MetricState::Gauge(None) => Ok((ctx, upd0, MetricCtx::None)),
        MetricState::Bidiag(_) => {
            let ms = mnd_state.ok_or("missing MND state for Bidiag metric")?;
            let (ctx, s1) = run_mnd(ctx, m, n, upd0, ms)?;
            if is_snorm {
                let (ctx, s2) = run_mnd(ctx, m, n, s1, ms)?;
                Ok((ctx, s2, MetricCtx::None))
            } else {
                Ok((ctx, s1, MetricCtx::Bidiag(ms)))
            }
        }
        MetricState::Left(sp_l) => {
            if let Some((x_act, _, seq)) = acts {
                let (ctx, pre) = whiten_left(ctx, opt, sp_l, x_act, seq, m, n, upd0, gscale)?;
                Ok((ctx, pre, MetricCtx::None))
            } else if opt.stages.is_none() && matches!(slot.cond.spectral, SpecState::Block { .. })
            {
                Ok((ctx, upd0, MetricCtx::None))
            } else {
                Err(String::from("missing activations for left_whiten metric"))
            }
        }
        MetricState::Kron { left, right } => {
            let (x_act, dy, seq) = acts.ok_or("missing activations for kron_whiten metric")?;
            if is_snorm {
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
                return Ok((
                    LowerCtx::new(nb, bag, nc, sched, gemm_dt),
                    pre,
                    MetricCtx::None,
                ));
            }
            let (ctx, l_side) = warm_side(ctx, opt, left, x_act, seq, gscale)?;
            let (ctx, r_side) = warm_side(ctx, opt, right, dy, seq, gscale)?;
            let (ctx, pre) = apply_side(ctx, m, n, Some(l_side), Some(r_side), upd0)?;
            Ok((
                ctx,
                pre,
                MetricCtx::Kron {
                    left: l_side,
                    right: r_side,
                },
            ))
        }
        MetricState::Gauge(Some(gs)) => {
            let (ctx, gctx, pre) = opt_sub::gauge_enter(ctx, gs, upd0)?;
            Ok((
                ctx,
                pre,
                MetricCtx::Gauge {
                    slots: gs,
                    ctx: gctx,
                },
            ))
        }
    }
}

fn spec_snorm(ctx: LowerCtx, slot: MatSlot, pre: ValId) -> Result<(LowerCtx, ValId), String> {
    let (m, n, batch, mr) = (
        slot.in_dim,
        slot.out_dim,
        slot.matrices.max(1),
        slot.mat_rows(),
    );
    if batch == 1 {
        let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
        let (b, bag, casts) = ctx.into_parts();
        let (nb, bag, normed) = opt_sub::emit_snorm(b, bag, m, n, MEQ_FLOOR, pre)?;
        return Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), normed));
    }
    let rms_gain = Real::sqrt(f64::from(mr.min(n).max(1))) as f32;
    let (ctx, u_unit) = ctx_frob(ctx, batch, mr, n, pre)?;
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

fn spec_polar(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    pre: ValId,
    gscale: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (batch, mr, n) = (slot.matrices.max(1), slot.mat_rows(), slot.out_dim);
    let ada_beta = opt
        .stages
        .and_then(|tx| tx.post.ada_beta)
        .unwrap_or(opt.curv_beta);
    let (ctx, ada_c) = opt_bada(ctx, batch, mr, n, ada_beta, pre, slot.cond.ada_c, gscale)?;
    let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, mut casts) = ctx.into_parts();
    let (nb, bag, pol) = emit_polar(
        b,
        bag,
        &mut casts,
        sched,
        gemm_dt,
        batch,
        mr,
        n,
        pre,
        opt.polar_steps,
        ada_c,
    )?;
    Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), pol))
}

fn step_spectral(
    ctx: LowerCtx,
    slot: MatSlot,
    opt: OptSpec,
    pre: ValId,
    gscale: ValId,
    aspect: f32,
    has_acts: bool,
) -> Result<(LowerCtx, ValId, f32), String> {
    let (batch, mr, n) = (slot.matrices.max(1), slot.mat_rows(), slot.out_dim);
    match slot.cond.spectral {
        SpecState::SpecNorm => {
            let (ctx, out) = spec_snorm(ctx, slot, pre)?;
            Ok((ctx, out, aspect))
        }
        SpecState::Polar | SpecState::Strip { strip: None } => {
            let (ctx, out) = spec_polar(ctx, slot, opt, pre, gscale)?;
            Ok((ctx, out, aspect))
        }
        SpecState::Spiked {
            rmt,
            bulk: BulkKind::Floor,
        } => {
            let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
            let (b, bag, casts) = ctx.into_parts();
            let (nb, bag, u_out) =
                opt_sub::rmt_polar(b, bag, sched, gemm_dt, mr, n, rmt, pre, gscale)?;
            Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), u_out, aspect))
        }
        SpecState::Spiked {
            rmt,
            bulk: BulkKind::Cut,
        } => {
            let c0 = slot
                .cond
                .ada_c
                .ok_or("missing ada_c for spiked_polar(cut)")?;
            let ada_beta = opt
                .stages
                .and_then(|tx| tx.post.ada_beta)
                .unwrap_or(opt.curv_beta);
            let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
            let (b, bag, casts) = ctx.into_parts();
            let (nb, bag, ac1, _) =
                polar::emit_bada(b, bag, batch, mr, n, ada_beta, pre, c0, gscale)?;
            let (nb, bag, u_out) =
                opt_sub::rel_faml(nb, bag, sched, gemm_dt, mr, n, rmt, ac1, pre, gscale)?;
            Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), u_out, aspect))
        }
        SpecState::Strip { strip: Some(sp) } => {
            let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
            let (b, bag, casts) = ctx.into_parts();
            let (nb, bag, u_out) = opt_sub::strip_polar(b, bag, sched, gemm_dt, mr, n, sp, pre)?;
            let gain = aspect / (Real::sqrt(f64::from(sp.p_one * sp.p_two)) as f32);
            Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), u_out, gain))
        }
        SpecState::Block { poly } => {
            let (sched, gemm_dt) = (ctx.sched, ctx.gemm_dt);
            let (b, bag, casts) = ctx.into_parts();
            let use_gauge = matches!(slot.cond.metric, MetricState::Gauge(None))
                || (opt.stages.is_none() && !has_acts);
            let (nb, bag, u_out) = if use_gauge {
                opt_sub::poly_polar(b, bag, sched, gemm_dt, mr, n, poly, pre, gscale)?
            } else {
                opt_sub::poly_raw(b, bag, sched, gemm_dt, mr, n, poly, pre, gscale)?
            };
            Ok((LowerCtx::new(nb, bag, casts, sched, gemm_dt), u_out, aspect))
        }
        SpecState::ColGamma { .. } => unreachable!("ColGamma returns early"),
    }
}

fn metric_exit(
    ctx: LowerCtx,
    slot: MatSlot,
    mctx: MetricCtx,
    u_w: ValId,
    gain: f32,
) -> Result<(LowerCtx, ValId, f32), String> {
    let (m, n) = (slot.in_dim, slot.out_dim);
    match mctx {
        MetricCtx::None => Ok((ctx, u_w, gain)),
        MetricCtx::Bidiag(ms) => {
            let (ctx, out) = run_mnd(ctx, m, n, u_w, ms)?;
            Ok((ctx, out, gain))
        }
        MetricCtx::Kron { left, right } => {
            let (ctx, pulled) = apply_side(ctx, m, n, Some(left), Some(right), u_w)?;
            let (ctx, unit) = ctx_frob(ctx, 1, m, n, pulled)?;
            let g = gain * (Real::sqrt(f64::from(m.min(n).max(1))) as f32);
            Ok((ctx, unit, g))
        }
        MetricCtx::Gauge { slots, ctx: gctx } => {
            let (ctx, out) = opt_sub::gauge_exit(ctx, slots, gctx, u_w)?;
            Ok((ctx, out, gain))
        }
    }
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
            vec![opt.lr_slot as f32, opt.decay, gain],
            vec![slot.w, upd, ctrl, gscale],
            vec![w1],
        )
        .into_parts())
}

/// Single unified pure-functional stage-composed batched matrix optimizer step
/// emitter shared by dense Transformers, discontinuous Moreau networks,
/// `mHC-4`, and `1M`-context streaming plans.
#[allow(clippy::too_many_arguments)]
pub fn emit_matstep(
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
    if let SpecState::ColGamma { prec: p0 } = slot.cond.spectral {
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
    let aspect = Real::sqrt(f64::from(slot.out_dim) / f64::from(slot.mat_rows().max(1))) as f32;
    let (ctx, pre, mctx) = metric_enter(ctx, slot, opt, upd0, mnd_state, acts, gscale)?;
    let (ctx, u_w, gain) = step_spectral(ctx, slot, opt, pre, gscale, aspect, acts.is_some())?;
    let (ctx, final_upd, gain) = metric_exit(ctx, slot, mctx, u_w, gain)?;
    let (nb, nbag, nc) = step_finish(ctx, slot, opt, final_upd, mnd_state, gain, ctrl, gscale)?;
    *casts = nc;
    Ok((nb, nbag))
}
