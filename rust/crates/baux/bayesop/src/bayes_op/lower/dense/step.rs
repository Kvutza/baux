use super::super::emit;
use super::super::kacz as kacz_m;
use super::super::opt_ops;
use super::super::update as update_m;
use super::block as blk_m;
use super::bwd as bwd_m;
use super::layout;
use super::ops::RMS_EPS;
use super::slots;
use crate::exec::DUAL_RIDGE;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::plan as plan_m;
use baux_ir::synth::{Recipe, Source};
use baux_ir::target;
use baux_ir::{belief, ops, uop};
use baux_semantics::arena::BlockLayout;
use baux_semantics::bayes_op::model::GraphSpec;
use baux_semantics::bayes_op::protocol::token_csr;
use baux_semantics::real::Real;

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
    /// Low-rank spike subspace dimension for
    /// `KronPolar`/`KronDiag`/`NewtonPolar` (`SpikeWhitener`) and
    /// `RmtPolar`/`RelFaml` (`RmtSlots`).
    pub kron_rank: u32,
    /// Full-rank orthogonal strip height `b` (`4..=32`) for
    /// `OptMode::StripPolar`.
    pub strip_width: u32,
    pub polar_steps: u32,
    pub metric_gs: bool,
    pub kacz_vel: f32,
    pub tied_cap: f32,
    pub ada_ns: bool,
    pub secant: f32,
    pub gemm_dtype: Option<uop::DType>,
}

impl TrainCfg {
    #[must_use]
    pub const fn for_seq(seq: u32, mode: opt_ops::OptMode) -> Self {
        Self {
            seq,
            mode,
            pull: kacz_m::PullMode::Expect,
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
            kron_rank: 32,
            strip_width: 16,
            polar_steps: 5,
            metric_gs: false,
            kacz_vel: 0.0,
            tied_cap: 0.0,
            ada_ns: false,
            secant: 0.0,
            gemm_dtype: Some(uop::DType::Bf16),
        }
    }

    /// Projects this training configuration into an architecture-agnostic
    /// [`OptSpec`] value.
    #[must_use]
    pub const fn opt_spec(&self) -> update_m::OptSpec {
        update_m::OptSpec {
            mode: self.mode,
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
}

struct HeadOut {
    f_ss: plan_m::ValId,
    h_fin: plan_m::ValId,
    logits: plan_m::ValId,
    delta: plan_m::ValId,
    g_emb_t: plan_m::ValId,
    g_scale1: plan_m::ValId,
    eval_steps: usize,
}

fn train_logits(
    ctx: emit::LowerCtx,
    slots: &TrainSlots,
    t: u32,
    d: u32,
    v: u32,
    cur_x: plan_m::ValId,
) -> Result<(emit::LowerCtx, [plan_m::ValId; 5], usize), String> {
    let vt = emit::make_view(&[u64::from(t)], "seq")?;
    let (ctx, [f_ss, lmax, lsum_r, lse]) = ctx.scratch_n(BlockLayout::f32(), [vt, vt, vt, vt]);
    let (ctx, h_fin) = ctx.scratch_mat(t, d, "td")?;
    let (ctx, logits) = ctx.scratch_mat(t, v, "tv")?;
    let (ctx, nll1) = ctx.linear(slots.nll)?;
    let ctx = ctx
        .run(
            ops::rms_norm(),
            vec![("m", t), ("n", d)],
            vec![1.0 / (d as f32), RMS_EPS],
            vec![cur_x, slots.final_norm.w],
            vec![f_ss, h_fin],
        )
        .gemm(false, true, 1.0, 1, t, v, d, h_fin, slots.embed, logits)?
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
            vec![lsum_r, lse],
        )
        .run(
            ops::nll_loss(),
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits, lse, slots.labels],
            vec![nll1],
        );
    let eval_steps = ctx.b.step_count();
    Ok((ctx, [f_ss, h_fin, logits, lse, nll1], eval_steps))
}

fn train_head(
    ctx: emit::LowerCtx,
    slots: &TrainSlots,
    cfg: TrainCfg,
    d: u32,
    v: u32,
    cur_x: plan_m::ValId,
) -> Result<(emit::LowerCtx, HeadOut), String> {
    let t = cfg.seq;
    let inv_t = 1.0 / (t as f32);
    let (ctx, [f_ss, h_fin, logits, lse, nll1], eval_steps) =
        train_logits(ctx, slots, t, d, v, cur_x)?;
    let (ctx, loss_sum) = ctx.scratch_vec(1, "one")?;
    let (ctx, [g_ema1, g_bk1, g_scale1, g_acc1]) =
        ctx.linear_n([slots.g_ema, slots.g_bk, slots.g_scale, slots.g_acc])?;
    let (ctx, delta) = ctx.scratch_mat(t, v, "tv")?;
    let (ctx, g_emb_t) = ctx.scratch_mat(d, v, "embt")?;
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
            vec![logits, lse, slots.labels],
            vec![delta],
        )
        .gemm(true, false, 1.0, 1, d, v, t, h_fin, delta, g_emb_t)?;
    Ok((
        ctx,
        HeadOut {
            f_ss,
            h_fin,
            logits,
            delta,
            g_emb_t,
            g_scale1,
            eval_steps,
        },
    ))
}

fn readout_pull(
    ctx: emit::LowerCtx,
    tc: &bwd_m::TrainCtx<'_>,
    slots: &TrainSlots,
    head: &HeadOut,
) -> Result<(emit::LowerCtx, plan_m::ValId), String> {
    if let Some(bk_ro) = slots.ro_kacz {
        let ks = kacz_m::KaczSpec {
            rows: tc.r,
            iters: kacz_m::pick_iters(tc.d, tc.t, tc.r, tc.cfg.kacz_iters),
            spd_steps: tc.cfg.spd_steps,
            ridge: tc.cfg.ridge,
            deflate: tc.cfg.deflate,
            vel: 0.0,
        };
        let (sched, dt) = (ctx.sched, ctx.gemm_dt);
        let (b, bag, mut casts) = ctx.into_parts();
        let (b, bag, dh, _) = kacz_m::emit_kacz(
            b,
            bag,
            &mut casts,
            sched,
            dt,
            kacz_m::KaczArgs {
                seq: tc.t,
                in_dim: tc.d,
                out_dim: tc.v,
                spec: ks,
                x_act: head.h_fin,
                y_act: head.logits,
                dy: head.delta,
                slot: update_m::KaczSlot {
                    op: bk_ro,
                    vel: None,
                },
                ctrl: tc.ctrl,
                gscale: tc.gscale,
            },
            tc.ridx,
        )?;
        Ok((emit::LowerCtx::new(b, bag, casts, sched, dt), dh))
    } else {
        let (ctx, dh) = ctx.scratch_mat(tc.t, tc.d, "td")?;
        let ctx = ctx.gemm(
            false,
            false,
            1.0,
            1,
            tc.t,
            tc.d,
            tc.v,
            head.delta,
            slots.embed,
            dh,
        )?;
        Ok((ctx, dh))
    }
}

fn train_fwd(
    ctx: emit::LowerCtx,
    graph: &GraphSpec,
    slots: &TrainSlots,
    t: u32,
) -> Result<(emit::LowerCtx, plan_m::ValId, Vec<blk_m::SavedBlock>), String> {
    let (d, v) = (graph.width, graph.vocab);
    let (ctx, mut cur_x) = ctx.scratch_mat(t, d, "td")?;
    let mut ctx = ctx.run_nb(
        ops::embed_gather(),
        vec![("rows", t), ("dim", d), ("vocab", v)],
        vec![],
        vec![slots.embed, slots.tokens],
        vec![cur_x],
    );
    let mut saved = Vec::with_capacity(graph.blocks.len());
    for (bi, blk) in graph.blocks.iter().enumerate() {
        let (nc, nxt_x, sb) = blk_m::block_fwd(
            ctx,
            blk_m::BlockCall {
                blk,
                t,
                d,
                cur_x,
                norm_w: slots.norms[bi].w,
                w1: slots.linears[bi * 2].w,
                w2: slots.linears[bi * 2 + 1].w,
                attn: slots.attn,
                flash: false,
                ni: bi,
                li: bi * 2,
            },
        )?;
        ctx = nc;
        cur_x = nxt_x;
        if let Some(sblk) = sb {
            saved.push(sblk);
        }
    }
    Ok((ctx, cur_x, saved))
}

fn train_bwd(
    ctx: emit::LowerCtx,
    tc: &bwd_m::TrainCtx<'_>,
    slots: &TrainSlots,
    cur_x: plan_m::ValId,
    head: &HeadOut,
    saved: Vec<blk_m::SavedBlock>,
) -> Result<emit::LowerCtx, String> {
    let (ctx, dh_fin) = readout_pull(ctx, tc, slots, head)?;
    let (mut ctx, mut dx_cur) =
        bwd_m::norm_bwd(ctx, tc, cur_x, slots.final_norm, dh_fin, head.f_ss, None)?;
    for blk in saved.into_iter().rev() {
        let (nc, ndx) = match blk {
            blk_m::SavedBlock::Mlp(m) => bwd_m::mlp_bwd(ctx, tc, m, dx_cur)?,
            blk_m::SavedBlock::Attn(a) => bwd_m::attn_bwd(ctx, tc, a, dx_cur)?,
        };
        ctx = nc;
        dx_cur = ndx;
    }
    bwd_m::embed_upd(ctx, tc, slots, head.g_emb_t, dx_cur)
}

fn max_kacz(d: u32, t: u32, r: u32, cfg: TrainCfg, dims: &[u32]) -> u32 {
    let mut best = if matches!(cfg.pull, kacz_m::PullMode::Kacz) {
        kacz_m::pick_iters(d, t, r, cfg.kacz_iters).max(1)
    } else {
        1
    };
    for &d_in in dims {
        best = best.max(kacz_m::pick_iters(d_in, t, r, cfg.kacz_iters));
    }
    best
}

/// Unscheduled training program. All alternatives share the slot ABI.
#[derive(Clone, Debug)]
pub struct TrainSource {
    pub graph: Source,
    slots: TrainSlots,
    dims: [u32; 5],
}

impl TrainSource {
    pub fn compile(self, recipe: Recipe) -> Result<TrainPlan, String> {
        let Self { graph, slots, dims } = self;
        let ex = graph.compile(recipe)?;
        let [eval_steps] = ex.cuts[..] else {
            return Err("invalid training prefix".into());
        };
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
        })
    }
}

/// Lowers any declarative [`GraphSpec`] dense Pre-LN Transformer into ONE pure
/// `#![no_std]` SSA [`TrainPlan`] executable identically across `Cpu`, `Metal`,
/// and `Cuda` (`CudaGraph`-capturable).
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
    let (d, v, t) = (graph.width, graph.vocab, cfg.seq);
    let r = cfg.kacz_rows.clamp(1, 32).min(t);
    let (attn_geom, dims_chk) = layout::validate_graph(graph, t)?;
    let max_iters = max_kacz(d, t, r, cfg, &dims_chk);
    let (b, slots, layers) = layout::alloc_train(graph, cfg, r, max_iters, attn_geom)?;
    let ctx = emit::LowerCtx::new(
        b,
        emit::SpecBag::new(),
        emit::CastCache::new(),
        gemm_sched,
        cfg.gemm_dtype,
    );
    let (ctx, cur_x, saved) = train_fwd(ctx, graph, &slots, t)?;
    let (ctx, head) = train_head(ctx, &slots, cfg, d, v, cur_x)?;
    let tc = bwd_m::TrainCtx {
        t,
        d,
        v,
        r,
        cfg,
        opt: cfg.opt_spec(),
        tokens: slots.tokens,
        ctrl: slots.ctrl,
        gscale: head.g_scale1,
        ridx: &slots.ridx,
        attn: slots.attn,
        norms: &slots.norms,
        linears: &slots.linears,
    };
    let ctx = train_bwd(ctx, &tc, &slots, cur_x, &head, saved)?;
    let (b, bag, _) = ctx.into_parts();
    Ok(TrainSource {
        graph: Source::new(b, bag.items, vec![head.eval_steps]),
        slots,
        dims: [t, d, v, layers, r],
    })
}

impl TrainPlan {
    /// Seeds all Transformer weights, sets Kaczmarz duals strictly to zero
    /// (`0-W^T`), initializes `MND` variance EMAs to `1.0`, and writes constant
    /// RoPE / head-routing tables once.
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

    /// Updates device-resident `ctrl` learning rates (`32 B` write, zero
    /// `CudaGraph` recapture).
    pub fn set_lr<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        lr: f32,
        elr: f32,
        phase: f32,
    ) -> Result<(), T::Err> {
        let mut v = [0.0f32; target::CTRL_LEN];
        v[target::CTRL_LR] = lr;
        v[target::CTRL_ELR] = elr;
        v[target::CTRL_ACC] = 1.0;
        v[target::CTRL_PHASE] = phase;
        v[target::CTRL_SCALE] = 1.0;
        v[target::CTRL_BETA] = 0.9;
        v[target::CTRL_DECAY] = 0.01;
        v[target::CTRL_RIDGE] = DUAL_RIDGE;
        st.write_f32(self.slots.ctrl, &v)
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
