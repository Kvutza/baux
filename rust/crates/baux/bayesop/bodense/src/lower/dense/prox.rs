use super::super::emit;
use super::super::kacz as kacz_m;
use super::super::opt_ops;
use super::super::opt_sub::emit_frob;
use super::super::update;
use super::ops::prox_fwd;
use super::slots::{LinSlots, SplitMix};
use crate::exec::DUAL_RIDGE;
use ::belief::belief;
use ::executor::target;
use ::fuse::fuse::fuse_plan;
use ::ops::ops;
use ::plan::plan as plan_m;
use ::uop::uop;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::muon::MEQ_FLOOR;
use semantics::real::Real;

/// Shape of a multi-layer non-smooth classifier (`Sign` / `Relu` / `Clamp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProxShape {
    pub seq: u32,
    pub dim: u32,
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
}

/// Configuration for [`lower_prox`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProxCfg {
    pub kind: belief::ProxKind,
    pub mode: opt_ops::OptMode,
    pub pull: kacz_m::PullMode,
    pub gamma: f32,
    pub gamma_p: f32,
    pub tgt_step: f32,
    pub kacz_rows: u32,
    pub kacz_iters: u32,
    pub spd_steps: u32,
    pub ridge: f32,
    pub momentum: f32,
    pub curv_beta: f32,
    pub decay: f32,
    pub kron_rank: u32,
    pub strip_width: u32,
    pub polar_steps: u32,
    pub gemm_dtype: Option<uop::DType>,
}

impl Default for ProxCfg {
    fn default() -> Self {
        Self {
            kind: belief::ProxKind::Sign,
            mode: opt_ops::OptMode::EquilPolar,
            pull: kacz_m::PullMode::Kacz,
            gamma: 1.0,
            gamma_p: 4.0,
            tgt_step: 2.5,
            kacz_rows: 32,
            kacz_iters: 2,
            spd_steps: 20,
            ridge: DUAL_RIDGE,
            momentum: 0.8,
            curv_beta: 0.9,
            decay: 0.0,
            kron_rank: 32,
            strip_width: 16,
            polar_steps: 5,
            gemm_dtype: Some(uop::DType::Bf16),
        }
    }
}

impl ProxCfg {
    #[must_use]
    pub const fn opt_spec(&self) -> update::OptSpec {
        update::OptSpec {
            mode: self.mode,
            expert_opt: update::ExpertOpt::Auto,
            polar_steps: self.polar_steps,
            spike_rank: self.kron_rank,
            strip_width: self.strip_width,
            momentum: self.momentum,
            secant: 0.0,
            curv_beta: self.curv_beta,
            mona_beta: None,
            decay: self.decay,
            ridge: self.ridge,
            ada_ns: false,
            metric_gs: false,
            gemm_dtype: self.gemm_dtype,
            lr_slot: target::CTRL_LR as u32,
            stages: None,
        }
    }
}

/// Persistent SSA handles exposed by [`lower_prox`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProxSlots {
    pub x: plan_m::ValId,
    pub labels: plan_m::ValId,
    pub ctrl: plan_m::ValId,
    pub g_ema: plan_m::ValId,
    pub g_bk: plan_m::ValId,
    pub g_scale: plan_m::ValId,
    pub g_acc: plan_m::ValId,
    pub nll: plan_m::ValId,
    pub hidden: Vec<LinSlots>,
    pub head: LinSlots,
    pub ridx: Vec<plan_m::ValId>,
}

/// Compiled non-smooth Moreau proximal network runnable on `Cpu`, `Metal`, and
/// `Cuda`.
#[derive(Clone, Debug)]
pub struct ProxPlan {
    pub plan: plan_m::CompiledPlan,
    pub specs: Vec<(uop::KernelSpec, uop::TileSchedule)>,
    pub slots: ProxSlots,
    pub shape: ProxShape,
    pub kacz_rows: u32,
}

fn prox_names(kind: belief::ProxKind) -> (&'static str, &'static str) {
    match kind {
        belief::ProxKind::Sign => ("prox_fwd_s", "prox_step_s"),
        belief::ProxKind::Relu => ("prox_fwd_r", "prox_step_r"),
        belief::ProxKind::Clamp => ("prox_fwd_c", "prox_step_c"),
    }
}

fn alloc_prox(
    shape: ProxShape,
    opt: update::OptSpec,
    r: u32,
    iters: u32,
    use_kacz: bool,
) -> Result<(plan_m::PlanBuilder, ProxSlots), String> {
    let (t, d, h, v) = (shape.seq, shape.dim, shape.hidden, shape.vocab);
    let vx = emit::make_view(&[u64::from(t), u64::from(d)], "px_x")?;
    let vt = emit::make_view(&[u64::from(t)], "px_t")?;
    let v1 = emit::make_view(&[1], "px_1")?;
    let vc = emit::make_view(&[target::CTRL_LEN as u64], "px_ctrl")?;
    let vr = emit::make_view(&[u64::from(r)], "px_r")?;
    let (mut b, [x, labels, ctrl, g_ema, g_bk, g_scale, g_acc, nll]) = emit::pers_many(
        plan_m::PlanBuilder::new("prox_train"),
        [vx, vt, vc, v1, v1, v1, v1, vt],
    );
    let mut ridx = Vec::with_capacity(iters as usize);
    for _ in 0..iters {
        let (nb, ri) = b.persistent(BlockLayout::f32(), vr, plan_m::Sharding::Replicated);
        b = nb;
        ridx.push(ri);
    }
    let flags = update::MatFlags {
        residual: false,
        mnd: opt.default_mnd(),
        kacz: use_kacz,
        kacz_vel: false,
    };
    let mut hidden = Vec::with_capacity(shape.layers as usize);
    for l in 0..shape.layers {
        let (nb, lin) = update::alloc_mat(b, 1, if l == 0 { d } else { h }, h, opt, flags)?;
        b = nb;
        hidden.push(lin);
    }
    let (b, head) = update::alloc_mat(b, 1, h, v, opt, flags)?;
    Ok((
        b,
        ProxSlots {
            x,
            labels,
            ctrl,
            g_ema,
            g_bk,
            g_scale,
            g_acc,
            nll,
            hidden,
            head,
            ridx,
        },
    ))
}

type ProxAct = (plan_m::ValId, plan_m::ValId, plan_m::ValId);
type ProxHidOut = (emit::LowerCtx, plan_m::ValId, Vec<ProxAct>);

fn prox_hidden(
    mut ctx: emit::LowerCtx,
    shape: ProxShape,
    kind: belief::ProxKind,
    slots: &ProxSlots,
) -> Result<ProxHidOut, String> {
    let (t, h) = (shape.seq, shape.hidden);
    let (fwd_nm, _) = prox_names(kind);
    let mut acts = Vec::with_capacity(shape.layers as usize);
    let mut cur = slots.x;
    for &lin in &slots.hidden {
        let (c, y0) = ctx.scratch_mat(t, h, "px_h")?;
        let (c, z0) = c.scratch_mat(t, h, "px_h")?;
        ctx = c
            .gemm(false, false, 1.0, 1, t, h, lin.in_dim, cur, lin.w, y0)?
            .run(
                prox_fwd(kind, fwd_nm),
                vec![("m", t), ("n", h)],
                vec![],
                vec![y0],
                vec![z0],
            );
        acts.push((cur, y0, z0));
        cur = z0;
    }
    Ok((ctx, cur, acts))
}

fn prox_head(
    ctx: emit::LowerCtx,
    shape: ProxShape,
    slots: &ProxSlots,
    cur: plan_m::ValId,
) -> Result<(emit::LowerCtx, [plan_m::ValId; 4]), String> {
    let (t, h, v) = (shape.seq, shape.hidden, shape.vocab);
    let inv_t = 1.0 / (t as f32);
    let vt = emit::make_view(&[u64::from(t)], "px_t")?;
    let vtv = emit::make_view(&[u64::from(t), u64::from(v)], "px_v")?;
    let (ctx, [logits, delta]) = ctx.scratch_n(BlockLayout::f32(), [vtv, vtv]);
    let (ctx, [lmax, lsum, lse]) = ctx.scratch_n(BlockLayout::f32(), [vt, vt, vt]);
    let (ctx, [nll1, g_ema1, g_bk1, g_scale1, g_acc1]) = ctx.linear_n([
        slots.nll,
        slots.g_ema,
        slots.g_bk,
        slots.g_scale,
        slots.g_acc,
    ])?;
    let (ctx, loss_sum) = ctx.scratch_vec(1, "px_1")?;
    let (ctx, g_head) = ctx.scratch_mat(h, v, "px_gh")?;
    let ctx = ctx
        .gemm(false, false, 1.0, 1, t, v, h, cur, slots.head.w, logits)?
        .run(
            ops::lse_max(),
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits],
            vec![lmax],
        )
        .run(
            ops::lse_row(),
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits, lmax],
            vec![lsum, lse],
        )
        .run(
            ops::nll_loss(),
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits, lse, slots.labels],
            vec![nll1],
        )
        .run(
            opt_ops::vec_sum(),
            vec![("n", t)],
            vec![1.0],
            vec![nll1],
            vec![loss_sum],
        )
        .run(
            belief::ctrl_guard("ctrl_guard"),
            vec![],
            vec![inv_t, 0.9, 2.5, 0.5],
            vec![loss_sum, slots.g_ema, slots.g_bk, slots.g_acc],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
        )
        .run(
            ops::softmax_delta(),
            vec![("m", t), ("n", v)],
            vec![inv_t],
            vec![logits, lse, slots.labels],
            vec![delta],
        )
        .gemm(true, false, 1.0, 1, h, v, t, cur, delta, g_head)?;
    Ok((ctx, [logits, delta, g_head, g_scale1]))
}

fn prox_kacz(
    ctx: emit::LowerCtx,
    args: kacz_m::KaczArgs,
    ridx: &[plan_m::ValId],
) -> Result<(emit::LowerCtx, plan_m::ValId), String> {
    let (sched, dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, mut casts) = ctx.into_parts();
    let (b, bag, dx, _) = kacz_m::emit_kacz(b, bag, &mut casts, sched, dt, args, ridx)?;
    Ok((emit::LowerCtx::new(b, bag, casts, sched, dt), dx))
}

fn prox_step(
    ctx: emit::LowerCtx,
    lin: LinSlots,
    opt: update::OptSpec,
    grad: plan_m::ValId,
    act: (plan_m::ValId, plan_m::ValId, u32),
    ctrl: plan_m::ValId,
    gscale: plan_m::ValId,
) -> Result<emit::LowerCtx, String> {
    let (sched, dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, mut casts) = ctx.into_parts();
    let (b, bag) = update::emit_matstep(
        b,
        bag,
        &mut casts,
        sched,
        lin,
        opt,
        grad,
        Some(act),
        ctrl,
        gscale,
    )?;
    Ok(emit::LowerCtx::new(b, bag, casts, sched, dt))
}

#[allow(clippy::too_many_arguments)]
fn prox_pull(
    ctx: emit::LowerCtx,
    shape: ProxShape,
    cfg: ProxCfg,
    slots: &ProxSlots,
    cur: plan_m::ValId,
    logits: plan_m::ValId,
    delta: plan_m::ValId,
    g_scale1: plan_m::ValId,
    r: u32,
) -> Result<(emit::LowerCtx, plan_m::ValId), String> {
    let (t, h, v) = (shape.seq, shape.hidden, shape.vocab);
    match cfg.pull {
        kacz_m::PullMode::Kacz => {
            let kz_h = slots.head.kacz.ok_or("missing kacz slot for prox head")?;
            prox_kacz(
                ctx,
                kacz_m::KaczArgs {
                    batch: 1,
                    seq: t,
                    in_dim: h,
                    out_dim: v,
                    spec: kacz_m::KaczSpec {
                        rows: r,
                        iters: cfg.kacz_iters.max(1),
                        spd_steps: cfg.spd_steps,
                        ridge: cfg.ridge,
                        deflate: false,
                        vel: 0.0,
                    },
                    x_act: cur,
                    y_act: logits,
                    dy: delta,
                    x_dt: None,
                    y_dt: None,
                    out_dt: None,
                    slot: update::KaczSlot {
                        op: kz_h.op,
                        vel: None,
                    },
                    ctrl: slots.ctrl,
                    gscale: g_scale1,
                },
                &slots.ridx,
            )
        }
        kacz_m::PullMode::Backprop | kacz_m::PullMode::Eki => {
            let (ctx, dh) = ctx.scratch_mat(t, h, "px_h")?;
            let ctx = ctx.gemm(false, true, 1.0, 1, t, h, v, delta, slots.head.w, dh)?;
            Ok((ctx, dh))
        }
    }
}

fn prox_dy(
    ctx: emit::LowerCtx,
    shape: ProxShape,
    cfg: ProxCfg,
    act: (plan_m::ValId, plan_m::ValId, plan_m::ValId),
    dz: plan_m::ValId,
) -> Result<(emit::LowerCtx, plan_m::ValId), String> {
    let (t, h) = (shape.seq, shape.hidden);
    let (_, y0, z0) = act;
    let (_, prx_nm) = prox_names(cfg.kind);
    let (sched, dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (b, bag, dz_hat) = emit_frob(b, bag, 1, t, h, MEQ_FLOOR, dz)?;
    let ctx = emit::LowerCtx::new(b, bag, casts, sched, dt);
    let tgt_gain = -cfg.tgt_step * (Real::sqrt(f64::from(t.saturating_mul(h))) as f32);
    let vth = emit::make_view(&[u64::from(t), u64::from(h)], "px_h")?;
    let (ctx, [z_star, y_star, move_y, dy]) =
        ctx.scratch_n(BlockLayout::f32(), [vth, vth, vth, vth]);
    let ctx = ctx
        .run(
            ops::axpby(),
            vec![("m", t), ("n", h)],
            vec![1.0, tgt_gain, 0.0],
            vec![z0, dz_hat],
            vec![z_star],
        )
        .run(
            belief::prox_step(cfg.kind, prx_nm),
            vec![("m", t), ("n", h)],
            vec![cfg.gamma, cfg.gamma_p],
            vec![y0, z_star],
            vec![y_star, move_y],
        )
        .run(
            ops::axpby(),
            vec![("m", t), ("n", h)],
            vec![-1.0 / cfg.tgt_step, 0.0, 0.0],
            vec![move_y, move_y],
            vec![dy],
        );
    Ok((ctx, dy))
}

#[allow(clippy::too_many_arguments)]
fn prox_layer(
    ctx: emit::LowerCtx,
    shape: ProxShape,
    cfg: ProxCfg,
    slots: &ProxSlots,
    layer: usize,
    act: (plan_m::ValId, plan_m::ValId, plan_m::ValId),
    dz: plan_m::ValId,
    g_scale1: plan_m::ValId,
    r: u32,
) -> Result<(emit::LowerCtx, plan_m::ValId), String> {
    let (t, h) = (shape.seq, shape.hidden);
    let lin = slots.hidden[layer];
    let (x_in, y0, _) = act;
    let (ctx, dy) = prox_dy(ctx, shape, cfg, act, dz)?;
    let (ctx, g_l) = ctx.scratch_mat(lin.in_dim, h, "px_gl")?;
    let ctx = ctx.gemm(true, false, 1.0, 1, lin.in_dim, h, t, x_in, dy, g_l)?;
    let (ctx, nxt_dz) = if layer > 0 {
        match cfg.pull {
            kacz_m::PullMode::Kacz => {
                let kz_l = lin.kacz.ok_or("missing kacz slot for prox layer")?;
                prox_kacz(
                    ctx,
                    kacz_m::KaczArgs {
                        batch: 1,
                        seq: t,
                        in_dim: lin.in_dim,
                        out_dim: h,
                        spec: kacz_m::KaczSpec {
                            rows: r,
                            iters: cfg.kacz_iters.max(1),
                            spd_steps: cfg.spd_steps,
                            ridge: cfg.ridge,
                            deflate: false,
                            vel: 0.0,
                        },
                        x_act: x_in,
                        y_act: y0,
                        dy,
                        x_dt: None,
                        y_dt: None,
                        out_dt: None,
                        slot: update::KaczSlot {
                            op: kz_l.op,
                            vel: None,
                        },
                        ctrl: slots.ctrl,
                        gscale: g_scale1,
                    },
                    &slots.ridx,
                )?
            }
            kacz_m::PullMode::Backprop | kacz_m::PullMode::Eki => {
                let (ctx, prev_dz) = ctx.scratch_mat(t, lin.in_dim, "px_dz")?;
                let ctx = ctx.gemm(false, true, 1.0, 1, t, lin.in_dim, h, dy, lin.w, prev_dz)?;
                (ctx, prev_dz)
            }
        }
    } else {
        (ctx, dz)
    };
    let ctx = prox_step(
        ctx,
        lin,
        cfg.opt_spec(),
        g_l,
        (x_in, dy, t),
        slots.ctrl,
        g_scale1,
    )?;
    Ok((ctx, nxt_dz))
}

/// Lowers a multi-layer discontinuous network (`ProxKind::{Sign, Relu, Clamp}`)
/// trained with exact 1D composite Moreau proximal pullbacks (`prox_step`) and
/// weight-transport-free Dual Block Kaczmarz (`spd_tiny`) — zero derivatives,
/// zero Stein smoothing, zero straight-through estimators.
pub fn lower_prox(
    shape: ProxShape,
    cfg: ProxCfg,
    gemm_sched: uop::TileSchedule,
) -> Result<ProxPlan, String> {
    let bad = shape.seq == 0
        || shape.dim == 0
        || shape.hidden == 0
        || shape.layers == 0
        || shape.vocab == 0
        || !cfg.tgt_step.is_finite()
        || cfg.tgt_step <= 0.0
        || !cfg.gamma.is_finite()
        || cfg.gamma <= 0.0
        || !cfg.gamma_p.is_finite()
        || cfg.gamma_p <= 0.0
        || !cfg.ridge.is_finite()
        || cfg.ridge < 0.0;
    if bad {
        return Err(format!("invalid lower_prox config: {shape:?} {cfg:?}"));
    }
    let r = cfg.kacz_rows.clamp(1, 32).min(shape.seq);
    let opt = cfg.opt_spec();
    let use_kacz = matches!(cfg.pull, kacz_m::PullMode::Kacz);
    let (b, slots) = alloc_prox(shape, opt, r, cfg.kacz_iters.max(1), use_kacz)?;
    let ctx = emit::LowerCtx::new(
        b,
        emit::SpecBag::new(),
        emit::CastCache::new(),
        gemm_sched,
        cfg.gemm_dtype,
    );
    let (ctx, cur, acts) = prox_hidden(ctx, shape, cfg.kind, &slots)?;
    let (ctx, [logits, delta, g_head, g_scale1]) = prox_head(ctx, shape, &slots, cur)?;
    let (ctx, mut dz) = prox_pull(ctx, shape, cfg, &slots, cur, logits, delta, g_scale1, r)?;
    let mut ctx = prox_step(
        ctx,
        slots.head,
        opt,
        g_head,
        (cur, delta, shape.seq),
        slots.ctrl,
        g_scale1,
    )?;
    for layer in (0..shape.layers as usize).rev() {
        let (nc, ndz) = prox_layer(ctx, shape, cfg, &slots, layer, acts[layer], dz, g_scale1, r)?;
        ctx = nc;
        dz = ndz;
    }
    let (b, bag, _) = ctx.into_parts();
    let (fsteps, fspecs, _) = fuse_plan(b.steps().to_vec(), b.values(), bag.items)?;
    let plan = b.with_steps(fsteps).compile()?;
    Ok(ProxPlan {
        plan,
        specs: fspecs,
        slots,
        shape,
        kacz_rows: r,
    })
}

impl ProxPlan {
    /// Seeds weights with `B = 0` (weight-transport-free) and writes initial
    /// Kaczmarz blocks.
    pub fn init_state<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        seed: u64,
        lr: f32,
    ) -> Result<(), T::Err> {
        let mut rng = SplitMix(seed ^ 0xa076_1d64_78bd_642f);
        for lin in self
            .slots
            .hidden
            .iter()
            .chain(core::iter::once(&self.slots.head))
        {
            let std = (0.5 / Real::sqrt(f64::from(lin.in_dim.max(1)))) as f32;
            let (nrng, w) = rng.vec_normal((lin.in_dim as usize) * (lin.out_dim as usize), std);
            rng = nrng;
            st.write_f32(lin.w, &w)?;
            update::init_cond(st, *lin)?;
        }
        let mut cvec = [0.0f32; target::CTRL_LEN];
        target::GroupLrs::from_pair(lr, lr).write_into(&mut cvec);
        cvec[target::CTRL_SCALE] = 1.0;
        st.write_f32(self.slots.ctrl, &cvec)?;
        st.write_f32(self.slots.g_scale, &[1.0])?;
        let r = self.kacz_rows;
        let t = self.shape.seq.max(1);
        for (bi, &slot) in self.slots.ridx.iter().enumerate() {
            let rows: Vec<u32> = (0..r).map(|i| (bi as u32 * r + i) % t).collect();
            st.write_u32(slot, &rows)?;
        }
        Ok(())
    }
}
