use super::super::ad::{self, AdVar};
use super::super::credit as credit_m;
use super::super::emit;
use super::super::kacz as kacz_m;
use super::super::opt_ops;
use super::super::tx::{CompileCfg, CreditTx, EmbedTx, OptPlan};
use super::super::update as update_m;
use super::block as blk_m;
use super::bwd as bwd_m;
use super::layout;
use super::ops::RMS_EPS;
use super::slots;
use crate::exec::DUAL_RIDGE;
use ::belief::belief;
use ::executor::target;
use ::ops::ops;
use ::plan::plan as plan_m;
use ::synth::synth::{Recipe, Source};
use ::uop::uop;
use ::uop::uop::DType;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::bayes_op::model::{BlockOp, GraphSpec};
use semantics::bayes_op::protocol::token_csr;
use semantics::real::Real;

/// Configuration for [`lower_train`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainCfg {
    pub seq: u32,
    pub mode: opt_ops::OptMode,
    pub pull: kacz_m::PullMode,
    pub kacz_rows: u32,
    pub kacz_iters: u32,
    pub spd_steps: u32,
    pub ridge: f32,
    pub momentum: f32,
    pub curv_beta: f32,
    pub mona_beta: Option<f32>,
    pub deflate: bool,
    pub decay: f32,
    pub gh_sigma: f32,
    pub guard_beta: f32,
    pub guard_spike: f32,
    pub guard_floor: f32,
    pub embed_beta: f32,
    pub embed_ridge: f32,
    pub embed_decay: Option<f32>,
    pub embed_mom: Option<f32>,
    pub norm_decay: f32,
    pub norm_mom: Option<f32>,
    pub kron_rank: u32,
    pub strip_width: u32,
    pub polar_steps: u32,
    pub metric_gs: bool,
    pub kacz_vel: f32,
    pub tied_cap: f32,
    pub ada_ns: bool,
    pub secant: f32,
    pub gemm_dtype: Option<uop::DType>,
    pub embed_opt: update_m::EmbedOpt,
    pub norm_opt: update_m::NormOpt,
    pub trunk_spec: Option<update_m::OptSpec>,
    pub plan: Option<OptPlan>,
}

impl TrainCfg {
    #[must_use]
    pub const fn for_seq(seq: u32, mode: opt_ops::OptMode) -> Self {
        Self {
            seq,
            mode,
            pull: kacz_m::PullMode::Backprop,
            kacz_rows: 32,
            kacz_iters: 0,
            spd_steps: 24,
            ridge: DUAL_RIDGE,
            momentum: 0.75,
            curv_beta: 0.9,
            mona_beta: None,
            deflate: true,
            decay: 0.01,
            gh_sigma: 0.05,
            guard_beta: 0.9,
            guard_spike: 1.5,
            guard_floor: 0.5,
            embed_beta: 0.9,
            embed_ridge: 1.0e-2,
            embed_decay: None,
            embed_mom: None,
            norm_decay: 0.0,
            norm_mom: None,
            kron_rank: 32,
            strip_width: 16,
            polar_steps: 5,
            metric_gs: false,
            kacz_vel: 0.0,
            tied_cap: 0.0,
            ada_ns: false,
            secant: 0.0,
            gemm_dtype: Some(uop::DType::Bf16),
            embed_opt: update_m::EmbedOpt::Auto,
            norm_opt: update_m::NormOpt::Auto,
            trunk_spec: None,
            plan: None,
        }
    }

    /// Builds a validated [`TrainCfg`] from an explicit Optax-modeled
    /// [`OptPlan`] and separated [`CompileCfg`] with zero `"auto"` fallbacks.
    pub fn from_plan(seq: u32, plan: OptPlan, compile: CompileCfg) -> Result<Self, String> {
        plan.validate_dense()?;
        let spec = plan.groups.trunk.to_optspec(
            update_m::ExpertOpt::Auto,
            target::CTRL_LR as u32,
            compile.gemm_dtype,
        );
        let (kacz_rows, kacz_iters, kacz_vel, spd_steps, credit_ridge, deflate) = match plan.credit
        {
            CreditTx::Backprop => (32, 0, 0.0, 24, spec.ridge, true),
            CreditTx::Kacz {
                rows,
                iters,
                vel,
                spd_steps,
                ridge,
                deflate,
            } => (rows, iters, vel, spd_steps, ridge, deflate),
            CreditTx::Nat { .. } => {
                return Err(String::from(
                    "nat credit transform is unsupported on dense arch",
                ));
            }
        };
        let (embed_beta, embed_ridge) = match plan.groups.embed {
            EmbedTx::Polya { beta, ridge } => (beta, ridge),
            _ => (plan.groups.embed_ctrl.beta, 1.0e-2),
        };
        Ok(Self {
            seq: seq.max(1),
            mode: spec.mode,
            pull: plan.credit.pull_mode(),
            kacz_rows,
            kacz_iters,
            spd_steps,
            ridge: if matches!(plan.credit, CreditTx::Backprop) {
                spec.ridge
            } else {
                credit_ridge
            },
            momentum: spec.momentum,
            curv_beta: spec.curv_beta,
            mona_beta: spec.mona_beta,
            deflate,
            decay: spec.decay,
            gh_sigma: plan.gh_sigma,
            guard_beta: plan.guard.beta,
            guard_spike: plan.guard.spike,
            guard_floor: plan.guard.floor,
            embed_beta,
            embed_ridge,
            embed_decay: Some(plan.groups.embed_ctrl.decay),
            embed_mom: Some(plan.groups.embed_ctrl.beta),
            norm_decay: plan.groups.norm_ctrl.decay,
            norm_mom: Some(plan.groups.norm_ctrl.beta),
            kron_rank: spec.spike_rank,
            strip_width: spec.strip_width,
            polar_steps: spec.polar_steps,
            metric_gs: spec.metric_gs,
            kacz_vel,
            tied_cap: plan.groups.embed.tied_cap(),
            ada_ns: spec.ada_ns,
            secant: spec.secant,
            gemm_dtype: compile.gemm_dtype,
            embed_opt: plan.groups.embed.as_opt(),
            norm_opt: plan.groups.norms.as_opt(),
            trunk_spec: Some(spec),
            plan: Some(plan),
        })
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

    /// Resolves the explicit dense parameter-group optimizer dispatch table.
    pub fn group_spec(&self) -> Result<update_m::GroupSpec, String> {
        update_m::GroupSpec::resolve_dense(self.mode, self.embed_opt, self.norm_opt, self.tied_cap)
    }

    /// Projects this training configuration into an architecture-agnostic
    /// [`OptSpec`] value.
    #[must_use]
    pub const fn opt_spec(&self) -> update_m::OptSpec {
        if let Some(spec) = self.trunk_spec {
            return spec;
        }
        update_m::OptSpec {
            mode: self.mode,
            expert_opt: update_m::ExpertOpt::Auto,
            polar_steps: self.polar_steps,
            spike_rank: self.kron_rank,
            strip_width: self.strip_width,
            momentum: self.momentum,
            secant: self.secant,
            curv_beta: self.curv_beta,
            mona_beta: self.mona_beta,
            decay: self.decay,
            ridge: self.ridge,
            ada_ns: self.ada_ns,
            metric_gs: self.metric_gs,
            gemm_dtype: self.gemm_dtype,
            lr_slot: target::CTRL_LR as u32,
            stages: None,
        }
    }
}

/// Persistent SSA handles exposed by [`lower_train`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainSlots {
    pub tokens: plan_m::ValId,
    pub labels: plan_m::ValId,
    pub csr_uniq: plan_m::ValId,
    pub csr_off: plan_m::ValId,
    pub csr_cnt: plan_m::ValId,
    pub csr_rows: plan_m::ValId,
    pub ctrl: plan_m::ValId,
    pub g_ema: plan_m::ValId,
    pub g_bk: plan_m::ValId,
    pub g_scale: plan_m::ValId,
    pub g_acc: plan_m::ValId,
    pub nll: plan_m::ValId,
    pub embed: plan_m::ValId,
    pub emb_mom: plan_m::ValId,
    pub emb_prec: plan_m::ValId,
    pub ro_kacz: Option<plan_m::ValId>,
    pub final_norm: blk_m::NormSlots,
    pub norms: Vec<blk_m::NormSlots>,
    pub linears: Vec<slots::LinSlots>,
    pub ridx: Vec<plan_m::ValId>,
    pub attn: Option<blk_m::AttnTables>,
}

/// Compiled single-source Transformer training plan executable identically on
/// `State<Cpu>`, `State<Metal>`, and `State<Cuda>`.
#[derive(Clone, Debug)]
pub struct TrainPlan {
    pub plan: plan_m::CompiledPlan,
    pub specs: Vec<(uop::KernelSpec, uop::TileSchedule)>,
    pub slots: TrainSlots,
    pub eval_steps: usize,
    pub fused_pairs: usize,
    pub barriers_cut: usize,
    pub seq: u32,
    pub width: u32,
    pub vocab: u32,
    pub layers: u32,
    pub kacz_rows: u32,
    pub cfg: TrainCfg,
    pub groups: update_m::GroupSpec,
    pub credit: credit_m::CreditInfo,
}

struct HeadOut {
    logits: AdVar,
    delta: plan_m::ValId,
    g_emb: plan_m::ValId,
    g_scale1: plan_m::ValId,
    eval_steps: usize,
}

struct TrainVars {
    embed: AdVar,
    final_norm: AdVar,
    norms: Vec<AdVar>,
    linears: Vec<AdVar>,
}

fn train_head(
    ad: &mut bwd_m::DenseAd,
    ctx: emit::LowerCtx,
    slots: &TrainSlots,
    vars: &TrainVars,
    cfg: TrainCfg,
    d: u32,
    v: u32,
    cur_x: AdVar,
) -> Result<(emit::LowerCtx, HeadOut), String> {
    let t = cfg.seq;
    let inv_t = 1.0 / (t as f32);
    let (ctx, _f_ss, h_fin) = ad::ad_rmsnorm(
        ad,
        ctx,
        cur_x,
        vars.final_norm,
        t,
        d,
        RMS_EPS,
        cfg.pull,
        0.0,
    )?;
    let h_fin_v = ad.val(h_fin);
    let embed_v = slots.embed;
    let ro_kacz = slots.ro_kacz;
    let vt = emit::make_view(&[u64::from(t)], "seq")?;
    let (ctx, [lmax, lsum_r, lse]) = ctx.scratch_n(BlockLayout::f32(), [vt, vt, vt]);
    let (ctx, logits_v) = ctx.scratch_mat(t, v, "tv")?;
    let (ctx, nll1) = ctx.linear(slots.nll)?;
    let ctx = ctx
        .gemm(false, true, 1.0, 1, t, v, d, h_fin_v, embed_v, logits_v)?
        .run(
            ops::lse_max(),
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits_v],
            vec![lmax],
        )
        .run(
            ops::lse_row(),
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits_v, lmax],
            vec![lsum_r, lse],
        )
        .run(
            ops::nll_loss(),
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits_v, lse, slots.labels],
            vec![nll1],
        );
    let eval_steps = ctx.b.step_count();
    let (ctx, loss_sum) = ctx.scratch_vec(1, "one")?;
    let (ctx, [g_ema1, g_bk1, g_scale1, g_acc1]) =
        ctx.linear_n([slots.g_ema, slots.g_bk, slots.g_scale, slots.g_acc])?;
    let (ctx, delta) = ctx.scratch_mat(t, v, "tv")?;
    let (ctx, g_emb) = ctx.scratch_mat(v, d, "embed")?;
    let ctx = ctx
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
            vec![inv_t, cfg.guard_beta, cfg.guard_spike, cfg.guard_floor],
            vec![loss_sum, slots.g_ema, slots.g_bk, slots.g_acc],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
        )
        .run(
            ops::softmax_delta(),
            vec![("m", t), ("n", v)],
            vec![inv_t],
            vec![logits_v, lse, slots.labels],
            vec![delta],
        )
        .gemm(true, false, 1.0, 1, v, d, t, delta, h_fin_v, g_emb)?;

    let logits = ad.custom_one(
        "readout",
        vec![h_fin, vars.embed],
        (logits_v, [t, v], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dy) = cts[0] else {
                return Ok((c, vec![None, None]));
            };
            let out_view = emit::make_view(&[u64::from(p.t), u64::from(p.d)], "td")?;
            let mode = p.ro_mode(embed_v, ro_kacz)?;
            let (c, dh, _) = ad::emit_linpull(
                c,
                mode,
                ad::LinArgs {
                    batch: 1,
                    seq: p.t,
                    in_dim: p.d,
                    out_dim: p.v,
                    x_act: h_fin_v,
                    y_act: logits_v,
                    dy,
                    x_dt: None,
                    y_dt: None,
                    out_dt: None,
                    out_view,
                },
            )?;
            // `g_emb` is accumulated in-place via `p.g_emb` to avoid a second `[V, D]`
            // buffer.
            Ok((c, vec![Some(dh), None]))
        }),
    );
    Ok((
        ctx,
        HeadOut {
            logits,
            delta,
            g_emb,
            g_scale1,
            eval_steps,
        },
    ))
}

fn train_fwd(
    ctx: emit::LowerCtx,
    graph: &GraphSpec,
    slots: &TrainSlots,
    cfg: TrainCfg,
    t: u32,
) -> Result<(emit::LowerCtx, bwd_m::DenseAd, TrainVars, AdVar), String> {
    let (d, v) = (graph.width, graph.vocab);
    let mut ad = bwd_m::DenseAd::new();
    let embed = ad.input(slots.embed, [v, d], DType::F32);
    let final_norm = ad.input(slots.final_norm.w, [1, d], DType::F32);
    let norms: Vec<AdVar> = slots
        .norms
        .iter()
        .map(|n| ad.input(n.w, [1, n.dim], DType::F32))
        .collect();
    let linears: Vec<AdVar> = slots
        .linears
        .iter()
        .map(|l| ad.input(l.w, [l.in_dim, l.out_dim], DType::F32))
        .collect();

    let (ctx, x0_v) = ctx.scratch_mat(t, d, "td")?;
    let mut ctx = ctx.run_nb(
        ops::embed_gather(),
        vec![("rows", t), ("dim", d), ("vocab", v)],
        vec![],
        vec![slots.embed, slots.tokens],
        vec![x0_v],
    );
    let mut cur_x = ad.custom_one(
        "embed_gather",
        vec![embed],
        (x0_v, [t, d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dx) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let c = c.run(
                ops::row_accum(),
                vec![
                    ("width", p.d),
                    ("vocab", p.v),
                    ("slots", p.t),
                    ("tokens", p.t),
                    ("pairs", p.t),
                ],
                vec![1.0],
                vec![p.g_emb, p.csr_uniq, dx, p.csr_off, p.csr_cnt, p.csr_rows],
                vec![p.g_emb],
            );
            Ok((c, vec![None]))
        }),
    );

    for (bi, blk) in graph.blocks.iter().enumerate() {
        let (nc, nxt_x) = blk_m::block_ad(
            &mut ad,
            ctx,
            blk_m::AdBlock {
                blk,
                t,
                d,
                cur_x,
                norm_w: norms[bi],
                w1: linears[bi * 2],
                w2: linears[bi * 2 + 1],
                lin1: slots.linears[bi * 2],
                lin2: slots.linears[bi * 2 + 1],
                attn: slots.attn,
                pull: cfg.pull,
                li: bi * 2,
            },
        )?;
        ctx = nc;
        cur_x = nxt_x;
    }
    let vars = TrainVars {
        embed,
        final_norm,
        norms,
        linears,
    };
    Ok((ctx, ad, vars, cur_x))
}

fn train_bwd(
    ad: bwd_m::DenseAd,
    ctx: emit::LowerCtx,
    mut policy: bwd_m::DensePolicy,
    oc: &bwd_m::OptCtx,
    slots: &TrainSlots,
    vars: &TrainVars,
    head: &HeadOut,
) -> Result<(emit::LowerCtx, u32), String> {
    let mut wrt = Vec::with_capacity(1 + vars.norms.len() + vars.linears.len());
    wrt.push(vars.final_norm);
    wrt.extend_from_slice(&vars.norms);
    wrt.extend_from_slice(&vars.linears);
    let (ctx, grads) = ad.vjp(
        ctx,
        &ad::PlanOps,
        &mut policy,
        &[(head.logits, head.delta)],
        &wrt,
    )?;
    let mut queue = bwd_m::OptQueue::default();
    let fn_grad = grads[0].ok_or("missing final_norm gradient from static AD")?;
    queue.norms.push(bwd_m::NormUpd {
        norm: slots.final_norm,
        grad: fn_grad,
    });
    let n_norms = slots.norms.len();
    for (i, &nm) in slots.norms.iter().enumerate().rev() {
        let grad = grads[1 + i].ok_or("missing block norm gradient from static AD")?;
        queue.norms.push(bwd_m::NormUpd { norm: nm, grad });
    }
    for (i, &lin) in slots.linears.iter().enumerate().rev() {
        let grad = grads[1 + n_norms + i].ok_or("missing linear gradient from static AD")?;
        queue.mats.push(bwd_m::MatUpd {
            lin,
            grad,
            acts: policy.acts[i],
        });
    }
    bwd_m::emit_opt(ctx, oc, slots, policy.g_emb, queue)
}

fn max_kacz(d: u32, t: u32, r: u32, cfg: TrainCfg, dims: &[u32]) -> u32 {
    if !matches!(cfg.pull, kacz_m::PullMode::Kacz) {
        return 0;
    }
    let mut best = kacz_m::pick_iters(d, t, r, cfg.kacz_iters).max(1);
    for &d_in in dims {
        best = best.max(kacz_m::pick_iters(d_in, t, r, cfg.kacz_iters));
    }
    best
}

fn dense_cslots(
    graph: &GraphSpec,
    slots: &TrainSlots,
    pull: kacz_m::PullMode,
) -> credit_m::CreditSlots {
    let mut qkv = credit_m::GroupSlots::default();
    let mut out = credit_m::GroupSlots::default();
    let mut shared = credit_m::GroupSlots::default();
    let (mut has_attn, mut has_mlp) = (false, false);
    for (bi, blk) in graph.blocks.iter().enumerate() {
        let l0 = slots.linears[bi * 2];
        let l1 = slots.linears[bi * 2 + 1];
        let p0 = (l0.in_dim as usize) * (l0.out_dim as usize);
        let p1 = (l1.in_dim as usize) * (l1.out_dim as usize);
        match blk {
            BlockOp::Attn { .. } => {
                has_attn = true;
                qkv.weights.push((l0.w, p0));
                if let Some(kz) = l0.kacz {
                    qkv.kacz_ops.push(kz.op);
                }
                out.weights.push((l1.w, p1));
                if let Some(kz) = l1.kacz {
                    out.kacz_ops.push(kz.op);
                }
            }
            BlockOp::SwiGluMlp { .. } => {
                has_mlp = true;
                shared.weights.push((l0.w, p0));
                if let Some(kz) = l0.kacz {
                    shared.kacz_ops.push(kz.op);
                }
                shared.weights.push((l1.w, p1));
                if let Some(kz) = l1.kacz {
                    shared.kacz_ops.push(kz.op);
                }
            }
        }
    }
    let mut readout = credit_m::GroupSlots::default();
    readout
        .weights
        .push((slots.embed, (graph.vocab as usize) * (graph.width as usize)));
    if let Some(bk) = slots.ro_kacz {
        readout.kacz_ops.push(bk);
    }
    credit_m::CreditSlots {
        pull,
        has_mhc: false,
        has_attn,
        has_mlp,
        qkv,
        out,
        shared,
        router: credit_m::GroupSlots::default(),
        routed_moe: credit_m::GroupSlots::default(),
        readout,
        mhc_pred: credit_m::GroupSlots::default(),
        norm_params: (slots.norms.len() + 1) * (graph.width as usize),
        site_params: 0,
    }
}

/// Unscheduled training program. All alternatives share the slot ABI.
#[derive(Clone, Debug)]
pub struct TrainSource {
    pub graph: Source,
    slots: TrainSlots,
    dims: [u32; 5],
    cfg: TrainCfg,
    groups: update_m::GroupSpec,
    cslots: credit_m::CreditSlots,
}

impl TrainSource {
    pub fn compile(self, recipe: Recipe) -> Result<TrainPlan, String> {
        let Self {
            graph,
            slots,
            dims,
            cfg,
            groups,
            cslots,
        } = self;
        let ex = graph.compile(recipe)?;
        let [eval_steps] = ex.cuts[..] else {
            return Err("invalid training prefix".into());
        };
        let credit = credit_m::inspect_credit(&ex.plan, &ex.specs, eval_steps, &cslots);
        Ok(TrainPlan {
            barriers_cut: ex.barriers.saturating_sub(ex.plan.barrier_count()),
            plan: ex.plan,
            specs: ex.specs,
            slots,
            eval_steps,
            fused_pairs: ex.fused,
            seq: dims[0],
            width: dims[1],
            vocab: dims[2],
            layers: dims[3].max(1),
            kacz_rows: dims[4],
            cfg,
            groups,
            credit,
        })
    }
}

/// Lowers any declarative [`GraphSpec`] dense Pre-LN Transformer into ONE pure
/// `#![no_std]` SSA [`TrainPlan`] executable identically across `Cpu`, `Metal`,
/// and `Cuda` (`CudaGraph`-capturable).
///
/// Credit assignment: [`PullMode::Backprop`] lowers exact reverse-mode `W^T`
/// GEMMs across all trunk linears and tied readout; [`PullMode::Kacz`] lowers
/// weight-transport-free Dual Block Kaczmarz pullbacks across all trunk linears
/// and tied readout (`ro_kacz`). [`PullMode::Eki`] is rejected explicitly.
pub fn lower_train(
    graph: &GraphSpec,
    cfg: TrainCfg,
    gemm_sched: uop::TileSchedule,
) -> Result<TrainPlan, String> {
    train_source(graph, cfg, gemm_sched)?.compile(Recipe::Fuse)
}

/// Lower once and reuse the source across whole-program trials.
pub fn train_source(
    graph: &GraphSpec,
    cfg: TrainCfg,
    gemm_sched: uop::TileSchedule,
) -> Result<TrainSource, String> {
    layout::check_cfg(graph, cfg)?;
    let groups = cfg.group_spec()?;
    let (d, v, t) = (graph.width, graph.vocab, cfg.seq);
    let r = cfg.kacz_rows.clamp(1, 32).min(t);
    let (attn_geom, dims_chk) = layout::validate_graph(graph, t)?;
    let max_iters = max_kacz(d, t, r, cfg, &dims_chk);
    let (b, slots, layers) = layout::alloc_train(graph, cfg, groups, r, max_iters, attn_geom)?;
    let ctx = emit::LowerCtx::new(
        b,
        emit::SpecBag::new(),
        emit::CastCache::new(),
        gemm_sched,
        cfg.gemm_dtype,
    );
    let (ctx, mut ad, vars, cur_x) = train_fwd(ctx, graph, &slots, cfg, t)?;
    let (ctx, head) = train_head(&mut ad, ctx, &slots, &vars, cfg, d, v, cur_x)?;
    let policy = bwd_m::DensePolicy {
        t,
        d,
        v,
        r,
        cfg,
        tokens: slots.tokens,
        ctrl: slots.ctrl,
        gscale: head.g_scale1,
        ridx: slots.ridx.clone(),
        attn: slots.attn,
        csr_uniq: slots.csr_uniq,
        csr_off: slots.csr_off,
        csr_cnt: slots.csr_cnt,
        csr_rows: slots.csr_rows,
        g_emb: head.g_emb,
        acts: vec![None; slots.linears.len()],
    };
    let oc = bwd_m::OptCtx {
        d,
        v,
        cfg,
        opt: cfg.opt_spec(),
        groups,
        ctrl: slots.ctrl,
        gscale: head.g_scale1,
    };
    let (ctx, opt_val) = train_bwd(ad, ctx, policy, &oc, &slots, &vars, &head)?;
    let (b, bag, _) = ctx.into_parts();
    let cslots = dense_cslots(graph, &slots, cfg.pull);
    Ok(TrainSource {
        graph: Source::new(b, bag.items, vec![head.eval_steps]).updates(opt_val),
        slots,
        dims: [t, d, v, layers, r],
        cfg,
        groups,
        cslots,
    })
}

impl TrainPlan {
    /// Seeds all Transformer weights, sets Kaczmarz duals strictly to zero
    /// (weight-transport-free), initializes `MND` variance EMAs to `1.0`, and
    /// writes constant RoPE / head-routing tables once.
    pub fn init_state<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        seed: u64,
        lr: f32,
        elr: f32,
    ) -> Result<(), T::Err> {
        let rng = slots::SplitMix(seed ^ 0x517c_c1b7_2722_0a95);
        let (mut rng, emb) = rng.vec_normal((self.vocab as usize) * (self.width as usize), 0.02);
        st.write_f32(self.slots.embed, &emb)?;
        st.write_f32(self.slots.emb_prec, &vec![1.0f32; self.width as usize])?;
        st.write_f32(self.slots.final_norm.w, &vec![1.0f32; self.width as usize])?;
        for nm in &self.slots.norms {
            st.write_f32(nm.w, &vec![1.0f32; nm.dim as usize])?;
        }
        let res_scale = (1.0 / Real::sqrt(2.0 * f64::from(self.layers))) as f32;
        for lin in &self.slots.linears {
            let base = (1.0 / Real::sqrt(f64::from(lin.in_dim.max(1)))) as f32;
            let std = if lin.residual { base * res_scale } else { base };
            let (nrng, w) = rng.vec_normal((lin.in_dim as usize) * (lin.out_dim as usize), std);
            rng = nrng;
            st.write_f32(lin.w, &w)?;
            update_m::init_cond(st, *lin)?;
        }
        if let Some(at) = self.slots.attn {
            blk_m::write_tables(st, at, self.seq, self.width)?;
        }
        st.write_f32(self.slots.g_scale, &[1.0])?;
        let z_csr = vec![0u32; self.seq as usize];
        st.write_u32(self.slots.csr_uniq, &z_csr)?;
        st.write_u32(self.slots.csr_off, &z_csr)?;
        st.write_u32(self.slots.csr_cnt, &z_csr)?;
        st.write_u32(self.slots.csr_rows, &z_csr)?;
        self.set_lr(st, lr, elr, 0.0)?;
        self.rotate_kacz(st, 0)
    }

    /// Writes `(tokens, labels)` and their zero-atomic CSR index arrays
    /// (`csr_uniq`, `csr_off`, `csr_cnt`, `csr_rows`, padded to static length
    /// `seq` with `cnt = 0` so `CudaGraph` never recaptures).
    pub fn write_batch<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        tokens: &[u32],
        labels: &[u32],
    ) -> Result<(), T::Err> {
        st.write_u32(self.slots.tokens, tokens)?;
        st.write_u32(self.slots.labels, labels)?;
        let cap = self.seq as usize;
        let csr = token_csr(tokens, self.vocab as usize);
        let (mut uniq, mut off, mut cnt, mut rows) = (csr.uniq, csr.off, csr.cnt, csr.rows);
        uniq.resize(cap, 0);
        off.resize(cap, 0);
        cnt.resize(cap, 0);
        rows.resize(cap, 0);
        st.write_u32(self.slots.csr_uniq, &uniq)?;
        st.write_u32(self.slots.csr_off, &off)?;
        st.write_u32(self.slots.csr_cnt, &cnt)?;
        st.write_u32(self.slots.csr_rows, &rows)
    }

    /// Updates device-resident `ctrl` per-group learning rates (`40 B` write,
    /// zero `CudaGraph` recapture).
    pub fn set_lrs<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        lrs: target::GroupLrs,
        phase: f32,
    ) -> Result<(), T::Err> {
        let mut v = [0.0f32; target::CTRL_LEN];
        lrs.write_into(&mut v);
        v[target::CTRL_ACC] = 1.0;
        v[target::CTRL_PHASE] = phase;
        v[target::CTRL_SCALE] = 1.0;
        v[target::CTRL_BETA] = 0.9;
        v[target::CTRL_DECAY] = 0.01;
        v[target::CTRL_RIDGE] = DUAL_RIDGE;
        st.write_f32(self.slots.ctrl, &v)
    }

    /// Updates device-resident `ctrl` learning rates (`trunk = experts = lr`,
    /// `embed = norms = elr`).
    pub fn set_lr<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        lr: f32,
        elr: f32,
        phase: f32,
    ) -> Result<(), T::Err> {
        self.set_lrs(st, target::GroupLrs::from_pair(lr, elr), phase)
    }

    /// Rotates the disjoint `r`-row Kaczmarz token blocks across `[0..seq)`.
    pub fn rotate_kacz<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        step: u64,
    ) -> Result<(), T::Err> {
        kacz_m::rotate_rows(st, &self.slots.ridx, self.kacz_rows, self.seq, step)
    }

    /// Evaluates forward-only mean NLL over `(tokens, labels)` without running
    /// backward, `ctrl_guard`, Kaczmarz, or optimizer kernels (strictly zero
    /// mutation of persistent weights, duals, momentum, MND, or guard state).
    pub fn eval_loss<T: target::Target>(
        &self,
        mut st: target::State<T>,
        tokens: &[u32],
        labels: &[u32],
    ) -> Result<(target::State<T>, f64), T::Err> {
        st.write_u32(self.slots.tokens, tokens)?;
        st.write_u32(self.slots.labels, labels)?;
        st = st.run_prefix(self.eval_steps)?;
        let nll = st.read_f32(self.slots.nll, self.seq as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / f64::from(self.seq.max(1));
        Ok((st, mean))
    }
}
