use super::ops as ops_m;
use super::sample as smp;
use crate::exec::DUAL_RIDGE;
use crate::lower::emit;
use crate::lower::kacz::PullMode;
use crate::lower::opt_ops;
use crate::lower::tx::{CompileCfg, CreditTx, EmbedTx, OptPlan};
use crate::lower::update::{EmbedOpt, ExpertOpt, GroupSpec, NormOpt, OptSpec};
use ::belief::belief;
use ::executor::target;
use ::ops::ops;
use ::plan::plan as plan_m;
use ::plan::plan::Sharding;
use ::uop::uop;
use ::uop::uop::{Access, DType, Dim, Expr, Shape};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::bayes_op::model::HeadKind;

pub const RMS_EPS: f32 = 1.0e-5;

/// Subtracts uniform without-replacement Horvitz-Thompson log-inclusion offset
/// `log_q[c]` from shortlist logits `raw[r, c]`: `out[r, c] = raw[r, c] -
/// log_q[c]`.
#[must_use]
pub fn logit_offset() -> uop::KernelSpec {
    let (t, s) = (Dim::Sym("t"), Dim::Sym("s"));
    uop::KernelSpec {
        name: "logit_offset",
        dims: vec!["t", "s"],
        bufs: vec![
            uop::buf("raw", DType::F32, Shape::Mat(t, s), Access::Read),
            uop::buf("log_q", DType::F32, Shape::Vec(s), Access::Read),
            uop::buf("out", DType::F32, Shape::Mat(t, s), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: s,
            stores: vec![(2, Expr::sub(Expr::mat(0), Expr::load(1, Expr::Col)))],
        },
    }
}

/// Resolves `(vocab, shortlist_cols)` for discrete softmax terminal heads,
/// guaranteeing `shortlist_cols <= vocab` and zero `[T, V]` allocations when
/// `shortlist_cols < vocab`.
pub fn shortlist_dims(head: HeadKind, rows: u32) -> Result<(u32, u32), String> {
    match head {
        HeadKind::UniformNegs { vocab, negs } => {
            if vocab < 2 || negs == 0 || rows == 0 {
                return Err(format!(
                    "invalid UniformNegs shortlist: vocab={vocab} negs={negs} rows={rows}"
                ));
            }
            Ok((vocab, rows.saturating_add(negs).min(vocab)))
        }
        HeadKind::SampledSoftmax { vocab, shortlist } => {
            if vocab < 2 || shortlist == 0 || rows == 0 {
                return Err(format!(
                    "invalid SampledSoftmax shortlist: vocab={vocab} shortlist={shortlist} rows={rows}"
                ));
            }
            Ok((vocab, shortlist.max(rows).min(vocab)))
        }
        HeadKind::ExactSoftmax { vocab } => {
            if vocab < 2 || rows == 0 {
                return Err(format!(
                    "invalid ExactSoftmax head: vocab={vocab} rows={rows}"
                ));
            }
            Ok((vocab, vocab))
        }
        other => Err(format!(
            "shortlist readout requires discrete softmax HeadKind, got {other:?}"
        )),
    }
}

/// Hyperparameters for [`lower_readout`], [`lower_mhc`], and `lower_stream`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MhcCfg {
    pub mode: opt_ops::OptMode,
    pub pull: PullMode,
    pub prox: Option<belief::ProxKind>,
    pub prox_gamma: f32,
    pub prox_gp: f32,
    pub prox_tau: f32,
    pub kacz_rows: u32,
    pub kacz_iters: u32,
    pub polar_steps: u32,
    /// Low-rank spike subspace dimension for `KronPolar`/`NewtonPolar`
    /// (`SpikeWhitener`) and `RmtPolar`/`RelFaml` (`RmtSlots`).
    pub kron_rank: u32,
    /// Full-rank orthogonal strip height `b` (`4..=32`) for
    /// `OptMode::HadamardPolar`.
    pub strip_width: u32,
    pub spd_steps: u32,
    pub ridge: f32,
    pub momentum: f32,
    /// 1-eval/step secant-optimistic momentum (`HyperFaml.secant_cancel`),
    /// disabled by default (`0.0`).
    pub secant: f32,
    pub curv_beta: f32,
    pub decay: f32,
    pub gh_sigma: f32,
    pub embed_beta: f32,
    pub embed_ridge: f32,
    pub embed_decay: Option<f32>,
    pub embed_mom: Option<f32>,
    pub norm_decay: f32,
    pub norm_mom: Option<f32>,
    pub guard_beta: f32,
    pub guard_spike: f32,
    pub guard_floor: f32,
    pub tied_cap: f32,
    pub ada_ns: bool,
    pub kacz_vel: f32,
    pub metric_gs: bool,
    pub gemm_dtype: Option<DType>,
    pub expert_opt: ExpertOpt,
    pub embed_opt: EmbedOpt,
    pub norm_opt: NormOpt,
    pub trunk_spec: Option<OptSpec>,
    pub expert_spec: Option<OptSpec>,
    pub plan: Option<OptPlan>,
}

impl Default for MhcCfg {
    fn default() -> Self {
        Self {
            mode: opt_ops::OptMode::ColScale,
            pull: PullMode::Backprop,
            prox: Some(belief::ProxKind::Clamp),
            prox_gamma: 1.0,
            prox_gp: 4.0,
            prox_tau: 0.15,
            kacz_rows: 16,
            kacz_iters: 2,
            polar_steps: 5,
            kron_rank: 8,
            strip_width: 16,
            spd_steps: 12,
            ridge: DUAL_RIDGE,
            momentum: 0.9,
            secant: 0.0,
            curv_beta: 0.9,
            decay: 0.0,
            gh_sigma: 0.05,
            embed_beta: 0.9,
            embed_ridge: 1.0e-2,
            embed_decay: None,
            embed_mom: None,
            norm_decay: 0.0,
            norm_mom: None,
            guard_beta: 0.9,
            guard_spike: 2.5,
            guard_floor: 0.5,
            tied_cap: 0.0,
            ada_ns: false,
            kacz_vel: 0.0,
            metric_gs: false,
            gemm_dtype: None,
            expert_opt: ExpertOpt::Auto,
            embed_opt: EmbedOpt::Auto,
            norm_opt: NormOpt::Auto,
            trunk_spec: None,
            expert_spec: None,
            plan: None,
        }
    }
}

impl MhcCfg {
    #[must_use]
    pub const fn with_prox(mut self, kind: belief::ProxKind) -> Self {
        self.prox = Some(kind);
        self
    }

    /// Enables canonical 1-eval/step secant-optimistic momentum (`REL_SEC =
    /// 0.25`).
    #[must_use]
    pub const fn with_secant(mut self) -> Self {
        self.secant = opt_ops::REL_SEC;
        self
    }

    /// Resolves the explicit per-parameter-group optimizer dispatch table for
    /// `mHC4` / `bostream`.
    pub fn group_spec(&self) -> Result<GroupSpec, String> {
        GroupSpec::resolve_mhc(
            self.mode,
            self.expert_opt,
            self.embed_opt,
            self.norm_opt,
            self.tied_cap,
        )
    }

    /// Builds a validated [`MhcCfg`] from an explicit Optax-modeled
    /// [`OptPlan`] and separated [`CompileCfg`] with zero `"auto"` fallbacks.
    pub fn from_plan(plan: OptPlan, compile: CompileCfg) -> Result<Self, String> {
        plan.validate_mhc()?;
        let exp = plan
            .groups
            .experts
            .ok_or_else(|| String::from("mHC4 requires an explicit experts transform"))?;
        let trunk_spec = plan.groups.trunk.to_optspec(
            ExpertOpt::Mode(exp.mode()),
            target::CTRL_LR as u32,
            compile.gemm_dtype,
        );
        let exp_spec = exp.to_optspec(
            ExpertOpt::Mode(exp.mode()),
            target::CTRL_XLR as u32,
            compile.gemm_dtype,
        );
        let (kacz_rows, kacz_iters, kacz_vel, spd_steps, credit_ridge) = match plan.credit {
            CreditTx::Backprop => (16, 2, 0.0, 12, trunk_spec.ridge),
            CreditTx::Kacz {
                rows,
                iters,
                vel,
                spd_steps,
                ridge,
                ..
            } => (rows, iters, vel, spd_steps, ridge),
            CreditTx::Nat { rows, iters, ridge } => (rows, iters, 0.0, 12, ridge),
        };
        let (embed_beta, embed_ridge) = match plan.groups.embed {
            EmbedTx::Polya { beta, ridge } => (beta, ridge),
            _ => (plan.groups.embed_ctrl.beta, 1.0e-2),
        };
        Ok(Self {
            mode: trunk_spec.mode,
            pull: plan.credit.pull_mode(),
            prox: plan.prox.kind,
            prox_gamma: plan.prox.gamma,
            prox_gp: plan.prox.gp,
            prox_tau: plan.prox.tau,
            kacz_rows,
            kacz_iters,
            polar_steps: trunk_spec.polar_steps,
            kron_rank: trunk_spec.spike_rank,
            strip_width: trunk_spec.strip_width,
            spd_steps,
            ridge: if matches!(plan.credit, CreditTx::Backprop) {
                trunk_spec.ridge
            } else {
                credit_ridge
            },
            momentum: trunk_spec.momentum,
            secant: trunk_spec.secant,
            curv_beta: trunk_spec.curv_beta,
            decay: trunk_spec.decay,
            gh_sigma: plan.gh_sigma,
            embed_beta,
            embed_ridge,
            embed_decay: Some(plan.groups.embed_ctrl.decay),
            embed_mom: Some(plan.groups.embed_ctrl.beta),
            norm_decay: plan.groups.norm_ctrl.decay,
            norm_mom: Some(plan.groups.norm_ctrl.beta),
            guard_beta: plan.guard.beta,
            guard_spike: plan.guard.spike,
            guard_floor: plan.guard.floor,
            tied_cap: plan.groups.embed.tied_cap(),
            ada_ns: trunk_spec.ada_ns,
            kacz_vel,
            metric_gs: trunk_spec.metric_gs,
            gemm_dtype: compile.gemm_dtype,
            expert_opt: ExpertOpt::Mode(exp.mode()),
            embed_opt: plan.groups.embed.as_opt(),
            norm_opt: plan.groups.norms.as_opt(),
            trunk_spec: Some(trunk_spec),
            expert_spec: Some(exp_spec),
            plan: Some(plan),
        })
    }

    /// Resolves the batched MoE expert [`OptSpec`], honoring any explicit
    /// independent `expert_spec` from [`MhcCfg::from_plan`].
    pub fn expert_optspec(&self) -> Result<OptSpec, String> {
        let xlr = target::CTRL_XLR as u32;
        if let Some(spec) = self.expert_spec {
            if let Some(tx) = spec.stages {
                tx.validate()?;
                if !tx.supports_batched() {
                    return Err(alloc::format!(
                        "experts metric '{}' requires per-matrix activations and is unsupported for batched MoE experts",
                        tx.metric.tag()
                    ));
                }
                return Ok(spec.with_lrslot(xlr));
            }
            let resolved = GroupSpec::resolve_expert(spec.mode, ExpertOpt::Mode(spec.mode))?;
            return Ok(spec.with_mode(resolved).with_lrslot(xlr));
        }
        let exp = GroupSpec::resolve_expert(self.mode, self.expert_opt)?;
        Ok(self.opt_spec().with_mode(exp).with_lrslot(xlr))
    }

    /// Converts `MhcCfg` into the shared architecture-agnostic [`OptSpec`].
    #[must_use]
    pub const fn opt_spec(&self) -> OptSpec {
        if let Some(spec) = self.trunk_spec {
            return spec;
        }
        OptSpec {
            mode: self.mode,
            expert_opt: self.expert_opt,
            polar_steps: self.polar_steps,
            spike_rank: self.kron_rank,
            strip_width: self.strip_width,
            momentum: self.momentum,
            secant: self.secant,
            curv_beta: self.curv_beta,
            mona_beta: None,
            decay: self.decay,
            ridge: self.ridge,
            ada_ns: self.ada_ns,
            metric_gs: self.metric_gs,
            gemm_dtype: self.gemm_dtype,
            lr_slot: target::CTRL_LR as u32,
            stages: None,
        }
    }

    #[must_use]
    pub const fn emb_decay(&self) -> f32 {
        match self.embed_decay {
            Some(d) => d,
            None => self.decay,
        }
    }

    #[must_use]
    pub const fn emb_beta(&self, fallback: f32) -> f32 {
        match self.embed_mom {
            Some(b) => b,
            None => fallback,
        }
    }

    #[must_use]
    pub const fn nrm_beta(&self, fallback: f32) -> f32 {
        match self.norm_mom {
            Some(b) => b,
            None => fallback,
        }
    }
}

/// Persistent SSA handles for shortlist / Gumbel-Top-K readout tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortSlots {
    pub vocab: u32,
    pub shortlist: u32,
    pub cand_ids: plan_m::ValId,
    pub log_q: plan_m::ValId,
    pub local_labels: plan_m::ValId,
    pub csr_uniq: plan_m::ValId,
    pub csr_off: plan_m::ValId,
    pub csr_cnt: plan_m::ValId,
    pub csr_rows: plan_m::ValId,
}

pub fn alloc_shortlist(
    b: plan_m::PlanBuilder,
    rows: u32,
    vocab: u32,
    shortlist: u32,
) -> Result<(plan_m::PlanBuilder, ShortSlots), String> {
    let vs = emit::make_view(&[u64::from(shortlist)], "sh_s")?;
    let vt = emit::make_view(&[u64::from(rows)], "sh_t")?;
    let (b, cand_ids) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, log_q) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, local_labels) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, csr_uniq) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, csr_off) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, csr_cnt) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, csr_rows) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    Ok((
        b,
        ShortSlots {
            vocab,
            shortlist,
            cand_ids,
            log_q,
            local_labels,
            csr_uniq,
            csr_off,
            csr_cnt,
            csr_rows,
        },
    ))
}

pub fn write_shortlist<T: target::Target>(
    st: &mut target::State<T>,
    slots: ShortSlots,
    batch: &smp::ShortlistBatch,
) -> Result<(), T::Err> {
    st.write_u32(slots.cand_ids, &batch.cand_ids)?;
    st.write_f32(slots.log_q, &batch.log_q)?;
    st.write_u32(slots.local_labels, &batch.local_labels)?;
    st.write_u32(slots.csr_uniq, &batch.csr_uniq)?;
    st.write_u32(slots.csr_off, &batch.csr_off)?;
    st.write_u32(slots.csr_cnt, &batch.csr_cnt)?;
    st.write_u32(slots.csr_rows, &batch.csr_rows)
}

/// Persistent SSA handles exposed by [`lower_readout`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadoutSlots {
    pub x_in: plan_m::ValId,
    pub ctrl: plan_m::ValId,
    pub g_ema: plan_m::ValId,
    pub g_bk: plan_m::ValId,
    pub g_scale: plan_m::ValId,
    pub g_acc: plan_m::ValId,
    pub nll: plan_m::ValId,
    pub dh_out: plan_m::ValId,
    pub norm_w: plan_m::ValId,
    pub embed: plan_m::ValId,
    pub emb_mom: plan_m::ValId,
    pub emb_prec: plan_m::ValId,
    pub short: ShortSlots,
}

/// Compiled shortlist / Gumbel-Top-K (`K = 8`) readout training plan with
/// strictly `0` `[T, V]` allocations.
#[derive(Clone, Debug)]
pub struct ReadoutPlan {
    pub plan: plan_m::CompiledPlan,
    pub specs: Vec<(uop::KernelSpec, uop::TileSchedule)>,
    pub slots: ReadoutSlots,
    pub eval_steps: usize,
    pub rows: u32,
    pub dim: u32,
    pub head: HeadKind,
}

fn alloc_guard(
    b: plan_m::PlanBuilder,
) -> Result<(plan_m::PlanBuilder, [plan_m::ValId; 5]), String> {
    let v_1 = emit::make_view(&[1], "ro_1")?;
    let v_c = emit::make_view(&[target::CTRL_LEN as u64], "ro_ctrl")?;
    let (b, ctrl) = b.persistent(BlockLayout::f32(), v_c, Sharding::Replicated);
    let (b, g_ema) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_bk) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_scale) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_acc) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    Ok((b, [ctrl, g_ema, g_bk, g_scale, g_acc]))
}

fn alloc_readout(
    t: u32,
    d: u32,
    v: u32,
    s: u32,
) -> Result<(plan_m::PlanBuilder, ReadoutSlots), String> {
    let v_td = emit::make_view(&[u64::from(t), u64::from(d)], "ro_td")?;
    let v_vd = emit::make_view(&[u64::from(v), u64::from(d)], "ro_vd")?;
    let v_t = emit::make_view(&[u64::from(t)], "ro_t")?;
    let v_d = emit::make_view(&[u64::from(d)], "ro_d")?;
    let (b, x_in) = plan_m::PlanBuilder::new("gumbel_readout").persistent(
        BlockLayout::f32(),
        v_td,
        Sharding::Replicated,
    );
    let (b, [ctrl, g_ema, g_bk, g_scale, g_acc]) = alloc_guard(b)?;
    let (b, nll) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, dh_out) = b.persistent(BlockLayout::f32(), v_td, Sharding::Replicated);
    let (b, norm_w) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, embed) = b.persistent(BlockLayout::f32(), v_vd, Sharding::Replicated);
    let (b, emb_mom) = b.persistent(BlockLayout::f32(), v_vd, Sharding::Replicated);
    let (b, emb_prec) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, short) = alloc_shortlist(b, t, v, s)?;
    Ok((
        b,
        ReadoutSlots {
            x_in,
            ctrl,
            g_ema,
            g_bk,
            g_scale,
            g_acc,
            nll,
            dh_out,
            norm_w,
            embed,
            emb_mom,
            emb_prec,
            short,
        },
    ))
}

struct ReadoutFwd {
    f_ss: plan_m::ValId,
    h_fin: plan_m::ValId,
    sub_emb: plan_m::ValId,
    logits_s: plan_m::ValId,
    lse: plan_m::ValId,
    nll1: plan_m::ValId,
}

fn readout_fwd(
    ctx: emit::LowerCtx,
    sl: &ReadoutSlots,
    t: u32,
    d: u32,
    v: u32,
    s: u32,
) -> Result<(emit::LowerCtx, ReadoutFwd), String> {
    let inv_d = 1.0 / (d as f32);
    let (ctx, f_ss) = ctx.scratch_vec(t, "ro_fss")?;
    let (ctx, h_fin) = ctx.scratch_mat(t, d, "ro_h")?;
    let (ctx, sub_emb) = ctx.scratch_mat(s, d, "ro_sub")?;
    let (ctx, raw_s) = ctx.scratch_mat(t, s, "ro_raw")?;
    let (ctx, logits_s) = ctx.scratch_mat(t, s, "ro_log")?;
    let (ctx, lmax) = ctx.scratch_vec(t, "ro_lmax")?;
    let (ctx, lsum) = ctx.scratch_vec(t, "ro_lsum")?;
    let (ctx, lse) = ctx.scratch_vec(t, "ro_lse")?;
    let (ctx, nll1) = ctx.linear(sl.nll)?;
    let ctx = ctx
        .run_nb(
            ops::rms_norm(),
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![sl.x_in, sl.norm_w],
            vec![f_ss, h_fin],
        )
        .run(
            ops::embed_gather(),
            vec![("rows", s), ("dim", d), ("vocab", v)],
            vec![],
            vec![sl.embed, sl.short.cand_ids],
            vec![sub_emb],
        )
        .gemm_f32(false, true, 1.0, 1, t, s, d, h_fin, sub_emb, raw_s)?
        .run(
            logit_offset(),
            vec![("t", t), ("s", s)],
            vec![],
            vec![raw_s, sl.short.log_q],
            vec![logits_s],
        )
        .run(
            ops::lse_max(),
            vec![("m", t), ("n", s)],
            vec![],
            vec![logits_s],
            vec![lmax],
        )
        .run(
            ops::lse_row(),
            vec![("m", t), ("n", s)],
            vec![],
            vec![logits_s, lmax],
            vec![lsum, lse],
        )
        .run(
            ops::nll_loss(),
            vec![("m", t), ("n", s)],
            vec![],
            vec![logits_s, lse, sl.short.local_labels],
            vec![nll1],
        );
    Ok((
        ctx,
        ReadoutFwd {
            f_ss,
            h_fin,
            sub_emb,
            logits_s,
            lse,
            nll1,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn readout_guard(
    ctx: emit::LowerCtx,
    sl: &ReadoutSlots,
    fwd: &ReadoutFwd,
    cfg: MhcCfg,
    t: u32,
    d: u32,
    s: u32,
) -> Result<(emit::LowerCtx, plan_m::ValId, plan_m::ValId, plan_m::ValId), String> {
    let inv_t = 1.0 / (t as f32);
    let (ctx, loss_sum) = ctx.scratch_vec(1, "ro_ls")?;
    let (ctx, g_ema1) = ctx.linear(sl.g_ema)?;
    let (ctx, g_bk1) = ctx.linear(sl.g_bk)?;
    let (ctx, g_scale1) = ctx.linear(sl.g_scale)?;
    let (ctx, g_acc1) = ctx.linear(sl.g_acc)?;
    let (ctx, delta_s) = ctx.scratch_mat(t, s, "ro_ds")?;
    let (ctx, dh_fin) = ctx.scratch_mat(t, d, "ro_dhf")?;
    let (ctx, g_sub) = ctx.scratch_mat(s, d, "ro_gs")?;
    let ctx = ctx
        .run(
            opt_ops::vec_sum(),
            vec![("n", t)],
            vec![1.0],
            vec![fwd.nll1],
            vec![loss_sum],
        )
        .run(
            belief::ctrl_guard("ctrl_guard"),
            vec![],
            vec![inv_t, cfg.guard_beta, cfg.guard_spike, cfg.guard_floor],
            vec![loss_sum, sl.g_ema, sl.g_bk, sl.g_acc],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
        )
        .run(
            ops::softmax_delta(),
            vec![("m", t), ("n", s)],
            vec![inv_t],
            vec![fwd.logits_s, fwd.lse, sl.short.local_labels],
            vec![delta_s],
        )
        .gemm_f32(false, false, 1.0, 1, t, d, s, delta_s, fwd.sub_emb, dh_fin)?
        .gemm_f32(true, false, 1.0, 1, s, d, t, delta_s, fwd.h_fin, g_sub)?;
    Ok((ctx, g_scale1, dh_fin, g_sub))
}

fn readout_norm(
    ctx: emit::LowerCtx,
    sl: &ReadoutSlots,
    f_ss: plan_m::ValId,
    dh_fin: plan_m::ValId,
    g_scale1: plan_m::ValId,
    t: u32,
    d: u32,
) -> Result<emit::LowerCtx, String> {
    let inv_d = 1.0 / (d as f32);
    let (ctx, fn_dot) = ctx.scratch_vec(t, "ro_dot")?;
    let (ctx, dh_out1) = ctx.linear(sl.dh_out)?;
    let (ctx, fn_gw) = ctx.scratch_vec(d, "ro_gw")?;
    let (ctx, norm_w1) = ctx.linear(sl.norm_w)?;
    Ok(ctx
        .run(
            ops::rms_tangent(),
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![sl.x_in, sl.norm_w, dh_fin, f_ss],
            vec![fn_dot, dh_out1],
        )
        .run(
            opt_ops::norm_grad(),
            vec![("d", d), ("t", t)],
            vec![inv_d, RMS_EPS],
            vec![sl.x_in, dh_fin, f_ss],
            vec![fn_gw],
        )
        .run(
            opt_ops::gated_norm(),
            vec![("d", d)],
            vec![],
            vec![sl.norm_w, fn_gw, sl.ctrl, g_scale1],
            vec![norm_w1],
        ))
}

#[allow(clippy::too_many_arguments)]
fn readout_bwd(
    ctx: emit::LowerCtx,
    sl: &ReadoutSlots,
    fwd: &ReadoutFwd,
    cfg: MhcCfg,
    t: u32,
    d: u32,
    v: u32,
    s: u32,
) -> Result<emit::LowerCtx, String> {
    let (ctx, g_scale1, dh_fin, g_sub) = readout_guard(ctx, sl, fwd, cfg, t, d, s)?;
    let (ctx, g_emb_t) = ctx.scratch_mat(d, v, "ro_get")?;
    let (ctx, g_emb) = ctx.scratch_mat(v, d, "ro_ge")?;
    let (ctx, emb_bp) = ctx.scratch_vec(d, "ro_bp")?;
    let (ctx, emb_prec1) = ctx.linear(sl.emb_prec)?;
    let (ctx, embed1) = ctx.linear(sl.embed)?;
    let (ctx, emb_mom1) = ctx.linear(sl.emb_mom)?;
    let ctx = ctx
        .run(
            ops_m::zero_mat(),
            vec![("m", d), ("n", v)],
            vec![],
            vec![],
            vec![g_emb_t],
        )
        .run(
            ops::lbl_accum(),
            vec![
                ("width", d),
                ("vocab", v),
                ("slots", s),
                ("tokens", s),
                ("pairs", s),
            ],
            vec![1.0],
            vec![
                g_emb_t,
                sl.short.csr_uniq,
                g_sub,
                sl.short.csr_off,
                sl.short.csr_cnt,
                sl.short.csr_rows,
            ],
            vec![g_emb_t],
        )
        .run(
            emit::mat_flip(),
            vec![("n", v), ("m", d)],
            vec![],
            vec![g_emb_t],
            vec![g_emb],
        )
        .run(
            opt_ops::col_sqema(),
            vec![("n", d), ("m", v)],
            vec![cfg.embed_beta],
            vec![g_emb, sl.emb_prec, g_scale1],
            vec![emb_bp, emb_prec1],
        )
        .run(
            opt_ops::gated_polya(),
            vec![("m", v), ("n", d)],
            vec![
                cfg.embed_beta,
                cfg.embed_ridge,
                target::CTRL_ELR as f32,
                cfg.decay,
            ],
            vec![sl.embed, sl.emb_mom, g_emb, emb_prec1, sl.ctrl, g_scale1],
            vec![embed1, emb_mom1],
        );
    readout_norm(ctx, sl, fwd.f_ss, dh_fin, g_scale1, t, d)
}

/// Lowers a trainable RMSNorm + shortlist / `UniformNegs { vocab, negs }`
/// readout (`embed_gather` -> `h_fin @ sub_emb^T - log_q` -> `lse_max` +
/// `lse_row` + `nll_loss` + `softmax_delta` -> `dh` & `g_sub` -> zero-atomic
/// `ops::lbl_accum` -> `col_sqema` + `gated_polya`) into one pure SSA
/// [`CompiledPlan`].
pub fn lower_readout(
    rows: u32,
    dim: u32,
    head: HeadKind,
    cfg: MhcCfg,
    sched: uop::TileSchedule,
) -> Result<ReadoutPlan, String> {
    if rows == 0 || dim == 0 {
        return Err(format!("lower_readout invalid dims: rows={rows} dim={dim}"));
    }
    let (v, s) = shortlist_dims(head, rows)?;
    let (b, slots) = alloc_readout(rows, dim, v, s)?;
    let ctx = emit::LowerCtx::new(b, emit::SpecBag::new(), emit::CastCache::new(), sched, None);
    let (ctx, fwd) = readout_fwd(ctx, &slots, rows, dim, v, s)?;
    let eval_steps = ctx.b.step_count();
    let ctx = readout_bwd(ctx, &slots, &fwd, cfg, rows, dim, v, s)?;
    let (b, bag, _) = ctx.into_parts();
    Ok(ReadoutPlan {
        plan: b.compile()?,
        specs: bag.items,
        slots,
        eval_steps,
        rows,
        dim,
        head,
    })
}

impl ReadoutPlan {
    /// Seeds embedding weights, RMSNorm gain, and Pólya-Gamma precision state.
    pub fn init_readout<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        seed: u64,
        elr: f32,
    ) -> Result<(), T::Err> {
        let rng = smp::SplitRng(seed ^ 0x517c_c1b7_2722_0a95);
        let (_, emb) = rng.normals(
            (self.slots.short.vocab as usize) * (self.dim as usize),
            0.05,
        );
        st.write_f32(self.slots.embed, &emb)?;
        st.write_f32(self.slots.emb_prec, &vec![1.0f32; self.dim as usize])?;
        st.write_f32(self.slots.norm_w, &vec![1.0f32; self.dim as usize])?;
        st.write_f32(self.slots.g_scale, &[1.0])?;
        let mut cvec = [0.0f32; target::CTRL_LEN];
        target::GroupLrs::from_pair(elr, elr).write_into(&mut cvec);
        cvec[target::CTRL_ACC] = 1.0;
        cvec[target::CTRL_SCALE] = 1.0;
        cvec[target::CTRL_BETA] = 0.9;
        cvec[target::CTRL_RIDGE] = DUAL_RIDGE;
        st.write_f32(self.slots.ctrl, &cvec)
    }

    /// Runs one shortlist / Gumbel-Top-K training step on any [`Target`].
    pub fn step_readout<T: target::Target>(
        &self,
        mut st: target::State<T>,
        x_in: &[f32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(target::State<T>, f64), T::Err> {
        let batch = smp::sample_shortlist(self.head, labels, self.slots.short.shortlist, seed)
            .map_err(T::Err::from)?;
        st.write_f32(self.slots.x_in, x_in)?;
        write_shortlist(&mut st, self.slots.short, &batch)?;
        st = st.run()?;
        let nll = st.read_f32(self.slots.nll, self.rows as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / f64::from(self.rows.max(1));
        Ok((st, mean))
    }
}
