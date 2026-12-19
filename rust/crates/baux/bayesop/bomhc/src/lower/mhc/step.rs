use super::{
    fwd::{MhcCtx, mhc_fwd},
    layout::{MhcSlots, alloc_mhc, check_mhc},
    ops as ops_m,
    specs::MhcDtypes,
};
use crate::lower::{
    ad, credit as credit_m, emit, kacz as kacz_m, mhc_site as site_m, nat as nat_m, pisa as pisa_m,
    readout as readout_m, routed as moe_m, update,
};
use ::executor::target;
use ::plan::plan as plan_m;
use ::synth::synth::{Recipe, Source};
use ::uop::uop;
use alloc::{string::String, vec, vec::Vec};
use semantics::bayes_op::model;

/// Default maximum unchunked exact-readout logit element budget (`64M` elems =
/// `128 MiB` BF16 / `256 MiB` FP32). Automatically activates `ro_chunk` on
/// `>= 32k` `ExactSoftmax` runs instead of materializing full `[T, V]` logits.
pub const DEFAULT_ROLIM: u64 = 64 * 1024 * 1024;

/// Target-polymorphic `mHC4` training plan (`BlockSparseAttn` +
/// `SparseAttnPull` + routed SwiGLU MoE + Moreau `prox_step` + uniform
/// negative-shortlist or exact chunked softmax readout) executable identically
/// on `Cpu`, `Metal`, and `Cuda`.
#[derive(Clone, Debug)]
pub struct MhcPlan {
    pub plan: plan_m::CompiledPlan,
    pub specs: Vec<(uop::KernelSpec, uop::TileSchedule)>,
    pub slots: MhcSlots,
    pub route_steps: usize,
    /// Forward prefix needed to populate cross-chunk state during training.
    pub cache_steps: usize,
    /// Forward prefix ending right after `final_norm` writes `eval_h`
    /// (`0` when `model.head.is_exact()`).
    pub trunk_steps: usize,
    pub eval_steps: usize,
    pub bwd_steps: usize,
    pub model: model::ModelConfig,
    pub cfg: readout_m::MhcCfg,
    pub groups: update::GroupSpec,
    pub credit: credit_m::CreditInfo,
    pub kacz_rows: u32,
    pub kacz_erows: u32,
    pub kacz_rrows: u32,
    pub ro_chunk: Option<u32>,
}

/// Lowers a declarative [`model::ModelConfig`] composite `bomhc` stack
/// (`local_window` in single-chunk mode or Visit-0 Quest routing in streaming
/// mode, Top-K capacity-dropped SwiGLU MoE, optional Moreau
/// `belief::prox_step`, and uniform negative-shortlist or chunked exact
/// softmax readout) into one verified pure-functional SSA [`CompiledPlan`].
///
/// Streaming (`context > chunk_rows`) lowers a pure `0..route_steps` visit-0
/// summary prefix (`blk_qmean` / `blk_kmean`) before KV cache mutation so
/// `step_mhc` and `eval_mhc` drive Visit-0 Quest superblock routing via
/// `quest_route` (reused across all visits; not binary-tree PISA `[TQP+26]`).
///
/// Pullback scope on `bomhc`:
/// - [`kacz_m::PullMode::Backprop`]: exact reverse-mode backpropagation (`W^T`
///   GEMMs and analytical reverse-mode derivatives including `swiglu_bwd`)
///   across every layer and readout.
/// - [`kacz_m::PullMode::Kacz`]: strictly `100% weight-transport-free` Kaczmarz
///   dual pullback across every weight matrix (`qkv`, `out`, `shared`,
///   `router`, batched routed MoE experts, `mHC-4` site predictors, and
///   readout) plus `0-FD` Conditional Stein (`emit_swstein`) on `SwiGLU`, in
///   both single-chunk and streaming `>= 32k` plans.
/// - [`kacz_m::PullMode::Eki`]: zero-state weight-transport-free +
///   derivative-free Woodbury Stein-EKI pullback across EVERY `mHC4` component
///   (`qkv`, `out`, `shared`, batched routed MoE experts, `router`, `mHC-4`
///   site predictors, `final_norm`, and readout) in both single-chunk and
///   streaming plans.
pub fn lower_mhc(
    model: &model::ModelConfig,
    cfg: readout_m::MhcCfg,
    sched: uop::TileSchedule,
) -> Result<MhcPlan, String> {
    lower_mhcl(model, cfg, sched, DEFAULT_ROLIM)
}

/// A training source before route, eval, backward and optimizer placement.
#[derive(Clone, Debug)]
pub struct MhcSource {
    pub graph: Source,
    slots: MhcSlots,
    model: model::ModelConfig,
    cfg: readout_m::MhcCfg,
    groups: update::GroupSpec,
    cslots: credit_m::CreditSlots,
    kacz_rows: u32,
    kacz_erows: u32,
    kacz_rrows: u32,
    ro_chunk: Option<u32>,
}

fn push_mslot(g: &mut credit_m::GroupSlots, s: update::MatSlot) {
    g.weights
        .push((s.w, (s.in_dim as usize) * (s.out_dim as usize)));
    if let Some(kz) = s.kacz {
        g.kacz_ops.push(kz.op);
    }
}

fn mhc_cslots(
    model: &model::ModelConfig,
    slots: &MhcSlots,
    pull: kacz_m::PullMode,
) -> credit_m::CreditSlots {
    let mut qkv = credit_m::GroupSlots::default();
    let mut out = credit_m::GroupSlots::default();
    let mut shared = credit_m::GroupSlots::default();
    let mut router = credit_m::GroupSlots::default();
    let mut routed_moe = credit_m::GroupSlots::default();
    let mut mhc_pred = credit_m::GroupSlots::default();
    for lyr in &slots.layers {
        push_mslot(&mut qkv, lyr.qkv);
        push_mslot(&mut out, lyr.out);
        push_mslot(&mut shared, lyr.shared.w_sgu);
        push_mslot(&mut shared, lyr.shared.w_sdn);
        push_mslot(&mut router, lyr.router);
        push_mslot(&mut routed_moe, lyr.moe.w_gu);
        push_mslot(&mut routed_moe, lyr.moe.w_dn);
        push_mslot(&mut mhc_pred, lyr.attn_site.pred);
        push_mslot(&mut mhc_pred, lyr.moe_site.pred);
    }
    let mut readout = credit_m::GroupSlots::default();
    readout.weights.push((
        slots.embed,
        (slots.short.vocab as usize) * (model.d_model as usize),
    ));
    if let Some(bk) = slots.ro_kacz {
        readout.kacz_ops.push(bk);
    }
    let n_lyr = slots.layers.len();
    credit_m::CreditSlots {
        pull,
        has_mhc: true,
        has_attn: true,
        has_mlp: true,
        qkv,
        out,
        shared,
        router,
        routed_moe,
        readout,
        mhc_pred,
        norm_params: (2 * n_lyr + 1) * (model.d_model as usize),
        site_params: 2 * n_lyr * (24 + 4),
    }
}

/// Reverse execution recomputes NLL and resets the loss sum on its first
/// chunk (CTRL_ACC = 0). Keep every other persistent write, including all
/// visits' KV caches. Inspect the final schedule so fusion cannot move a
/// required write past this boundary.
fn cache_prefix(plan: &plan_m::CompiledPlan, slots: &MhcSlots, eval: usize) -> usize {
    let Some(sm) = &slots.stream else {
        return eval;
    };
    plan.steps[..eval]
        .iter()
        .rposition(|step| {
            !matches!(step.op, plan_m::PlanOp::Kernel { .. })
                || step
                    .writes
                    .iter()
                    .any(|id| match plan.values[id.0 as usize].ownership {
                        plan_m::Ownership::Scratch => false,
                        plan_m::Ownership::Linear(src) => {
                            src != slots.nll && src != sm.loss_acc && slots.eval_h != Some(src)
                        }
                        plan_m::Ownership::Persistent => true,
                    })
        })
        .map_or(eval, |i| i + 1)
}

impl MhcSource {
    pub fn compile(self, recipe: Recipe) -> Result<MhcPlan, String> {
        let Self {
            graph,
            slots,
            model,
            cfg,
            groups,
            cslots,
            kacz_rows,
            kacz_erows,
            kacz_rrows,
            ro_chunk,
        } = self;
        let ex = graph.compile(recipe)?;
        let has_trunk = slots.eval_h.is_some();
        let (route_steps, trunk_steps, eval_steps, bwd_steps) = match (ex.cuts.len(), has_trunk) {
            (2, false) => (ex.cuts[0], 0, ex.cuts[1], ex.plan.steps.len()),
            (3, true) => (ex.cuts[0], ex.cuts[1], ex.cuts[2], ex.plan.steps.len()),
            (3, false) => (ex.cuts[0], 0, ex.cuts[1], ex.cuts[2]),
            (4, true) => (ex.cuts[0], ex.cuts[1], ex.cuts[2], ex.cuts[3]),
            _ => return Err("invalid mHC prefixes".into()),
        };
        let credit = credit_m::inspect_credit(&ex.plan, &ex.specs, eval_steps, &cslots);
        Ok(MhcPlan {
            cache_steps: cache_prefix(&ex.plan, &slots, eval_steps),
            plan: ex.plan,
            specs: ex.specs,
            slots,
            route_steps,
            trunk_steps,
            eval_steps,
            bwd_steps,
            model,
            cfg,
            groups,
            credit,
            kacz_rows,
            kacz_erows,
            kacz_rrows,
            ro_chunk,
        })
    }
}

fn sparse_cfg(model: &model::ModelConfig, ps: pisa_m::PisaSlots) -> pisa_m::PisaCfg {
    pisa_m::PisaCfg {
        block_size: ps.block_size,
        sel_k: ps.sel_k,
        q_heads: model.q_heads,
        kv_heads: model.kv_heads,
        head_dim: model.head_dim,
    }
}

fn shift_rope(
    ctx: emit::LowerCtx,
    dm: super::layout::MhcDims,
    slots: &MhcSlots,
) -> Result<(emit::LowerCtx, plan_m::ValId, plan_m::ValId), String> {
    if let Some(sm) = &slots.stream {
        let (ctx, rc) = ctx.scratch_mat(dm.t, dm.hd, "mc_thd")?;
        let (ctx, rs) = ctx.scratch_mat(dm.t, dm.hd, "mc_thd")?;
        let ctx = ctx.run_nb(
            ops_m::yarn_shift(),
            vec![("t", dm.t), ("hd", dm.hd)],
            vec![],
            vec![slots.pisa.rcos, slots.pisa.rsin, sm.bcos, sm.bsin],
            vec![rc, rs],
        );
        Ok((ctx, rc, rs))
    } else {
        Ok((ctx, slots.pisa.rcos, slots.pisa.rsin))
    }
}

pub(crate) fn lower_mhcl(
    model: &model::ModelConfig,
    cfg: readout_m::MhcCfg,
    sched: uop::TileSchedule,
    ro_lim: u64,
) -> Result<MhcPlan, String> {
    mhc_source(model, cfg, sched, ro_lim)?.compile(Recipe::Fuse)
}

/// Preserve the shared slot layout and gradient policy during plan search.
pub fn mhc_source(
    model: &model::ModelConfig,
    cfg: readout_m::MhcCfg,
    sched: uop::TileSchedule,
    ro_lim: u64,
) -> Result<MhcSource, String> {
    let dm = check_mhc(model, cfg)?;
    let groups = cfg.group_spec()?;
    let visits = site_m::mhc_visits(model);
    let (b, slots, ro_chunk) = alloc_mhc(model, cfg, groups, dm, visits.len(), ro_lim)?;
    let ctx = emit::LowerCtx::new(
        b,
        emit::SpecBag::new(),
        emit::CastCache::new(),
        sched,
        cfg.gemm_dtype,
    );
    let (ctx, rcos, rsin) = shift_rope(ctx, dm, &slots)?;
    let mc = MhcCtx {
        model,
        dm,
        dt: MhcDtypes::build(dm, cfg, sched, slots.rtbl.cap, slots.pisa, slots.nat),
        cfg,
        groups,
        sl: &slots,
        rcos,
        rsin,
        ro_lim,
    };
    let mut ad = super::bwd::MhcAd::new();
    let (ctx, fwd) = mhc_fwd(&mut ad, ctx, &mc, &visits)?;
    let (ctx, hfwd) = super::head::mhc_head(&mut ad, ctx, &mc, fwd.cur_x)?;
    let mut policy = super::bwd::MhcPolicy::new(&mc, hfwd.opt_ctrl, fwd.n_sites);
    let (ctx, ad_grads) = ad.vjp(
        ctx,
        &ad::PlanOps,
        &mut policy,
        &[(hfwd.ro_var, hfwd.nll_seed)],
        &[fwd.cur_st0],
    )?;
    let dst_cur = ad_grads[0].ok_or("missing mHC initial-stream cotangent from static AD")?;
    let g_emb_ro = policy
        .g_emb_ro
        .ok_or("missing readout embedding gradient from static AD")?;
    let head = super::head::HeadOut {
        trunk_steps: hfwd.trunk_steps,
        eval_steps: hfwd.eval_steps,
        loss_acc: hfwd.loss_acc,
        opt_ctrl: hfwd.opt_ctrl,
        g_emb_ro,
        norm_acc: policy.norm_acc,
    };
    let (ctx, opt_val, bwd_raw) =
        super::commit::mhc_commit(ctx, &mc, &head, dst_cur, &policy.grads)?;
    let route_raw = fwd.route_steps;
    let (b, bag, _) = ctx.into_parts();
    let cuts = match (bwd_raw, head.trunk_steps) {
        (Some(bwd), Some(trunk)) => vec![route_raw, trunk, head.eval_steps, bwd],
        (Some(bwd), None) => vec![route_raw, head.eval_steps, bwd],
        (None, Some(trunk)) => vec![route_raw, trunk, head.eval_steps],
        (None, None) => vec![route_raw, head.eval_steps],
    };
    let cslots = mhc_cslots(model, &slots, cfg.pull);
    let kacz_erows = dm.kacz_r.min(slots.rtbl.cap.max(1));
    let kacz_rrows = ro_chunk.map_or(dm.kacz_r, |c| dm.kacz_r.min(c.max(1)));
    Ok(MhcSource {
        graph: Source::new(b, bag.items, cuts).updates(opt_val),
        slots,
        model: model.clone(),
        cfg,
        groups,
        cslots,
        kacz_rows: dm.kacz_r,
        kacz_erows,
        kacz_rrows,
        ro_chunk,
    })
}

fn init_stream<T: target::Target>(
    plan: &MhcPlan,
    st: &mut target::State<T>,
    sm: &ops_m::StreamMhc,
) -> Result<(), T::Err> {
    let t = plan.model.chunk_rows;
    let (qh, kvh, hd) = (plan.model.q_heads, plan.model.kv_heads, plan.model.head_dim);
    let bs = plan.slots.pisa.block_size;
    let (kw, wseq) = (kvh * hd, t * 2);
    let wkvt = kvh * wseq;
    let ids: Vec<u32> = (0..t).collect();
    st.write_u32(sm.id_seq, &ids)?;
    st.write_u32(sm.one_cnt, &vec![1u32; t as usize])?;
    st.write_u32(sm.chunk_ids, &ids)?;
    let kw_h: Vec<u32> = (0..kw).map(|c| c / hd.max(1)).collect();
    let kw_d: Vec<u32> = (0..kw).map(|c| c % hd.max(1)).collect();
    st.write_u32(sm.kw_h, &kw_h)?;
    st.write_u32(sm.kw_d, &kw_d)?;
    let (mut w_kh, mut w_ti, mut w_cur) = (
        Vec::with_capacity(wkvt as usize),
        Vec::with_capacity(wkvt as usize),
        Vec::with_capacity(wkvt as usize),
    );
    for kh in 0..kvh {
        for pos in 0..wseq {
            w_kh.push(kh);
            w_ti.push(pos % t);
            w_cur.push(if pos >= t { 1.0f32 } else { 0.0f32 });
        }
    }
    st.write_u32(sm.w_kh, &w_kh)?;
    st.write_u32(sm.w_ti, &w_ti)?;
    st.write_f32(sm.w_cur, &w_cur)?;
    let (blk_off, k_roff) = pisa_m::blk_tables(kvh, t, bs);
    let (_, q_roff) = pisa_m::blk_tables(qh, t, bs);
    st.write_u32(sm.blk_off, &blk_off)?;
    st.write_u32(sm.k_roff, &k_roff)?;
    st.write_u32(sm.q_roff, &q_roff)?;
    ops_m::write_ybase(st, sm.bcos, sm.bsin, plan.model.yarn, hd, 0)?;
    let wp = if plan.model.arch.attn.is_pisa() {
        let cfg = sparse_cfg(&plan.model, plan.slots.pisa);
        let query = vec![0.0; (qh * t * hd) as usize];
        let keys = vec![0.0; (kvh * t * hd) as usize];
        pisa_m::pisa_window(cfg, &query, &keys, 0).map_err(T::Err::from)?
    } else if plan.model.arch.attn.is_quest() {
        pisa_m::quest_route(&[], &[], 0, t, bs, plan.slots.pisa.sel_k, hd)
    } else {
        pisa_m::stream_pisa(0, t, bs, plan.slots.pisa.sel_k)
    };
    plan.bind_pisa(st, sm, &wp, true)
}

impl MhcPlan {
    /// Seeds all `mHC4` embeddings, RMSNorm gains, dense attention projections,
    /// routed MoE experts, YaRN rotary tables, and PISA causal block tables on
    /// any [`Target`] (`Cpu`, `Metal`, `Cuda`).
    pub fn init_mhc<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        seed: u64,
        lr: f32,
        elr: f32,
    ) -> Result<(), T::Err> {
        let (d, t) = (self.model.d_model, self.model.chunk_rows);
        let vocab = self.slots.short.vocab;
        let rng = readout_m::SplitRng(seed ^ 0x517c_c1b7_2722_0a95);
        let (mut rng, emb_raw) = rng.normals((vocab as usize) * (d as usize), 1.0);
        let emb = readout_m::sphere_rows(emb_raw, vocab as usize, d as usize, 1.0);
        st.write_f32(self.slots.embed, &emb)?;
        st.write_f32(self.slots.bc1, &[1.0])?;
        st.write_f32(self.slots.bc2, &[1.0])?;
        st.write_f32(self.slots.final_norm, &vec![1.0f32; d as usize])?;
        let visits = site_m::mhc_visits(&self.model);
        let eff_layers = ((site_m::res_depth(&self.model) as u32) / 2).max(1);
        for lyr in &self.slots.layers {
            rng = site_m::init_site(st, rng, lyr.attn_site, d, visits.len())?;
            rng = moe_m::init_dense(st, rng, lyr.qkv, eff_layers)?;
            rng = moe_m::init_dense(st, rng, lyr.out, eff_layers)?;
            rng = site_m::init_site(st, rng, lyr.moe_site, d, visits.len())?;
            rng = moe_m::init_router(st, rng, lyr.router)?;
            rng = moe_m::init_shared(st, rng, lyr.shared, eff_layers)?;
            rng = moe_m::init_moe(st, rng, lyr.moe, t, d, eff_layers)?;
        }
        let e = self.model.experts.max(1);
        moe_m::write_rtbl(st, self.slots.rtbl, t, e, self.model.top_k.max(1).min(e))?;
        site_m::write_mtbl(st, self.slots.mtbl, t, d)?;
        pisa_m::write_pisa(st, self.slots.pisa, t, d, self.model.yarn)?;
        if let Some(ref sm) = self.slots.stream {
            init_stream(self, st, sm)?;
        } else if self.model.arch.attn.is_pisa()
            && pisa_m::pisa_ok(sparse_cfg(&self.model, self.slots.pisa), t)
        {
            // IR PISA kernels write sel/cnt/rev_* during the first route
            // prefix, before any attention step reads them.
        } else {
            let tree = self.model.pisa_tree();
            let pb = if self.model.arch.attn.is_pisa() {
                let cfg = pisa_m::PisaCfg {
                    block_size: self.slots.pisa.block_size,
                    sel_k: self.slots.pisa.sel_k,
                    q_heads: self.model.q_heads,
                    kv_heads: self.model.kv_heads,
                    head_dim: self.model.head_dim,
                };
                let query = vec![0.0; (self.model.q_heads * t * self.model.head_dim) as usize];
                let keys = vec![0.0; (self.model.kv_heads * t * self.model.head_dim) as usize];
                pisa_m::pisa_native(cfg, &query, &keys).map_err(T::Err::from)?
            } else {
                pisa_m::local_window(t, tree.block_size, tree.sel_leaf)
            };
            st.write_u32(self.slots.pisa.sel, &pb.sel)?;
            st.write_u32(self.slots.pisa.cnt, &pb.cnt)?;
            st.write_u32(self.slots.pisa.rev_off, &pb.rev_off)?;
            st.write_u32(self.slots.pisa.rev_q, &pb.rev_q)?;
        }
        st.write_f32(self.slots.g_scale, &[1.0])?;
        if let Some(kg) = self.slots.kacz_gate {
            st.write_f32(kg, &[1.0])?;
        }
        self.set_lr(st, lr, elr)?;
        if let Some(ns) = self.slots.nat {
            nat_m::init_nat(st, ns, t, e, self.slots.rtbl.cap)?;
        }
        self.rotate_kacz(st, 0)
    }

    fn rotate_kacz<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        step: u64,
    ) -> Result<(), T::Err> {
        let t = self.model.chunk_rows;
        let e = self.model.experts.max(1);
        kacz_m::rotate_rows(st, &self.slots.ridx, self.kacz_rows, t, step)?;
        kacz_m::rotate_brows(
            st,
            &self.slots.ridx_exp,
            e,
            self.kacz_erows,
            self.slots.rtbl.cap,
            step,
        )?;
        if let Some(c_tok) = self.ro_chunk {
            kacz_m::rotate_rows(st, &self.slots.ridx_ro, self.kacz_rrows, c_tok, step)?;
        }
        Ok(())
    }

    fn write_ctrl<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        lrs: target::GroupLrs,
        acc: f32,
        phase: f32,
    ) -> Result<(), T::Err> {
        let mut cvec = [0.0f32; target::CTRL_LEN];
        lrs.write_into(&mut cvec);
        cvec[target::CTRL_ACC] = acc;
        cvec[target::CTRL_PHASE] = phase;
        cvec[target::CTRL_SCALE] = 1.0;
        cvec[target::CTRL_BETA] = self.cfg.momentum;
        cvec[target::CTRL_DECAY] = self.cfg.decay;
        cvec[target::CTRL_RIDGE] = self.cfg.ridge;
        st.write_f32(self.slots.ctrl, &cvec)
    }

    /// Updates device-resident `ctrl` per-group learning rates (`40 B` write).
    pub fn set_lrs<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        lrs: target::GroupLrs,
    ) -> Result<(), T::Err> {
        self.write_ctrl(st, lrs, 1.0, 1.0)
    }

    /// Updates device-resident `ctrl` learning rates (`trunk = experts = lr`,
    /// `embed = norms = elr`).
    pub fn set_lr<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        lr: f32,
        elr: f32,
    ) -> Result<(), T::Err> {
        self.set_lrs(st, target::GroupLrs::from_pair(lr, elr))
    }

    fn bind_batch<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
        need_bwd: bool,
    ) -> Result<(), T::Err> {
        let t = self.model.chunk_rows as usize;
        if tokens.len() != t || labels.len() != t {
            return Err(T::Err::from(format!(
                "step_mhc expected {t} tokens/labels, got {}/{}",
                tokens.len(),
                labels.len()
            )));
        }
        st.write_u32(self.slots.tokens, tokens)?;
        if need_bwd {
            readout_m::write_tokcsr(st, self.slots.tok_csr, tokens, self.slots.short.vocab)?;
        }
        if matches!(self.model.head, model::HeadKind::ExactSoftmax { .. }) {
            let v = self.slots.short.vocab;
            for &y in labels {
                if y >= v {
                    return Err(T::Err::from(format!("label {y} >= vocab {v}")));
                }
            }
            st.write_u32(self.slots.short.local_labels, labels)?;
        } else {
            let short_b = readout_m::sample_shortlist(
                self.model.head,
                labels,
                self.slots.short.shortlist,
                seed,
            )
            .map_err(T::Err::from)?;
            readout_m::write_shortlist(st, self.slots.short, &short_b)?;
        }
        Ok(())
    }

    fn bind_pisa<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        sm: &ops_m::StreamMhc,
        wp: &pisa_m::WinPisa,
        need_bwd: bool,
    ) -> Result<(), T::Err> {
        st.write_u32(sm.win_ids, &wp.win_ids)?;
        st.write_u32(sm.win_cnt, &wp.win_cnt)?;
        st.write_u32(self.slots.pisa.sel, &wp.sel)?;
        st.write_u32(self.slots.pisa.cnt, &wp.cnt)?;
        if need_bwd {
            let (rev_off, rev_q) = pisa_m::pisa_rev(
                &wp.sel,
                &wp.cnt,
                self.slots.pisa.q_blocks,
                self.slots.pisa.kv_blocks,
                self.slots.pisa.sel_k,
            );
            st.write_u32(self.slots.pisa.rev_off, &rev_off)?;
            st.write_u32(self.slots.pisa.rev_q, &rev_q)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_chunk<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        sm: &ops_m::StreamMhc,
        chunk_idx: u32,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
        need_bwd: bool,
    ) -> Result<(), T::Err> {
        let t = self.model.chunk_rows;
        let start = (chunk_idx * t) as usize;
        let tok_c = &tokens[start..start + (t as usize)];
        let lbl_c = &labels[start..start + (t as usize)];
        let chunk_seed =
            seed.wrapping_add(u64::from(chunk_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        self.bind_batch(st, tok_c, lbl_c, chunk_seed, need_bwd)?;
        let pos_base = chunk_idx * t;
        let c_ids: Vec<u32> = (pos_base..pos_base + t).collect();
        st.write_u32(sm.chunk_ids, &c_ids)?;
        ops_m::write_ybase(
            st,
            sm.bcos,
            sm.bsin,
            self.model.yarn,
            self.model.head_dim,
            pos_base,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fwd_stream<T: target::Target>(
        &self,
        mut st: target::State<T>,
        sm: &ops_m::StreamMhc,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
        lrs: target::GroupLrs,
        save_plans: bool,
    ) -> Result<(target::State<T>, Vec<pisa_m::WinPisa>), T::Err> {
        let t = self.model.chunk_rows;
        let (bs, sel_k, q_blocks) = (
            self.slots.pisa.block_size,
            self.slots.pisa.sel_k,
            self.slots.pisa.q_blocks,
        );
        let hd = self.model.head_dim;
        let blk_elems = (q_blocks * hd) as usize;
        let raw_elems = (self.model.kv_heads * t * hd) as usize;
        let num_chunks = self.model.num_chunks();
        let mut k_hist = if self.model.arch.attn.is_pisa() {
            Vec::with_capacity((num_chunks.saturating_sub(1) as usize) * raw_elems)
        } else {
            Vec::with_capacity((num_chunks.saturating_sub(1) as usize) * blk_elems)
        };
        let mut plans = if save_plans {
            Vec::with_capacity(num_chunks as usize)
        } else {
            Vec::new()
        };
        for c_idx in 0..num_chunks {
            let acc = if c_idx == 0 { 0.0 } else { 1.0 };
            self.write_ctrl(&mut st, lrs, acc, 1.0)?;
            self.bind_chunk(&mut st, sm, c_idx, tokens, labels, seed, false)?;
            let wp = if self.model.arch.attn.is_pisa() {
                st = st.run_prefix(self.route_steps)?;
                let ps = self.slots.pisa;
                let qr = ps
                    .q_route
                    .ok_or_else(|| T::Err::from(String::from("missing PISA query route")))?;
                let kr = ps
                    .k_route
                    .ok_or_else(|| T::Err::from(String::from("missing PISA key route")))?;
                let query = st.read_f32(qr, (self.model.q_heads * t * hd) as usize)?;
                let current = st.read_f32(kr, raw_elems)?;
                let mut keys = k_hist.clone();
                keys.extend_from_slice(&current);
                pisa_m::pisa_window(sparse_cfg(&self.model, ps), &query, &keys, c_idx * q_blocks)
                    .map_err(T::Err::from)?
            } else if self.model.arch.attn.is_quest() {
                if c_idx == 0 {
                    pisa_m::quest_route(&[], &[], 0, t, bs, sel_k, hd)
                } else {
                    st = st.run_prefix(self.route_steps)?;
                    let q_blk = st.read_f32(sm.q_blk, blk_elems)?;
                    pisa_m::quest_route(&q_blk, &k_hist, c_idx, t, bs, sel_k, hd)
                }
            } else {
                pisa_m::stream_pisa(c_idx, t, bs, sel_k)
            };
            self.bind_pisa(&mut st, sm, &wp, false)?;
            st = st.run_prefix(if save_plans {
                self.cache_steps
            } else {
                self.eval_steps
            })?;
            if c_idx + 1 < num_chunks {
                if self.model.arch.attn.is_pisa() {
                    let kr = self
                        .slots
                        .pisa
                        .k_route
                        .ok_or_else(|| T::Err::from(String::from("missing PISA key route")))?;
                    let current = st.read_f32(kr, raw_elems)?;
                    k_hist.extend_from_slice(&current);
                } else if self.model.arch.attn.is_quest() {
                    let k_blk = st.read_f32(sm.k_blk, blk_elems)?;
                    k_hist.extend_from_slice(&k_blk);
                }
            }
            if save_plans {
                plans.push(wp);
            }
        }
        Ok((st, plans))
    }

    fn route_single<T: target::Target>(
        &self,
        mut st: target::State<T>,
    ) -> Result<target::State<T>, T::Err> {
        if !self.model.arch.attn.is_pisa() {
            return Ok(st);
        }
        // IR-lowered PISA selection is part of the route prefix in the plan
        // (see `fwd::route_means`); no Q/K host readback on this path.
        if self.slots.stream.is_none()
            && pisa_m::pisa_ok(
                sparse_cfg(&self.model, self.slots.pisa),
                self.model.chunk_rows,
            )
        {
            return st.run_prefix(self.route_steps);
        }
        st = st.run_prefix(self.route_steps)?;
        let ps = self.slots.pisa;
        let qr = ps
            .q_route
            .ok_or_else(|| T::Err::from(String::from("missing PISA query route")))?;
        let kr = ps
            .k_route
            .ok_or_else(|| T::Err::from(String::from("missing PISA key route")))?;
        let query = st.read_f32(
            qr,
            (self.model.q_heads * self.model.chunk_rows * self.model.head_dim) as usize,
        )?;
        let keys = st.read_f32(
            kr,
            (self.model.kv_heads * self.model.chunk_rows * self.model.head_dim) as usize,
        )?;
        let cfg = sparse_cfg(&self.model, ps);
        let pb = pisa_m::pisa_native(cfg, &query, &keys).map_err(T::Err::from)?;
        st.write_u32(ps.sel, &pb.sel)?;
        st.write_u32(ps.cnt, &pb.cnt)?;
        st.write_u32(ps.rev_off, &pb.rev_off)?;
        st.write_u32(ps.rev_q, &pb.rev_q)?;
        Ok(st)
    }

    /// Executes one full `mHC4` forward + backward + device-gated update step
    /// on any [`Target`] (`Cpu`, `Metal`, `Cuda`) and returns mean shortlist
    /// NLL.
    pub fn step_mhc<T: target::Target>(
        &self,
        st: target::State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(target::State<T>, f64), T::Err> {
        let (st, mean, _) = self.exec_mhc(st, tokens, labels, seed, false)?;
        Ok((st, mean))
    }

    /// Executes one full training step while collecting per-kernel hardware
    /// spans from `Target::profile_plan`.
    pub fn profile_mhc<T: target::Target>(
        &self,
        st: target::State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(target::State<T>, f64, semantics::profile::StepProfile), T::Err> {
        self.exec_mhc(st, tokens, labels, seed, true)
    }

    fn exec_mhc<T: target::Target>(
        &self,
        mut st: target::State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
        profiled: bool,
    ) -> Result<(target::State<T>, f64, semantics::profile::StepProfile), T::Err> {
        if let Some(ref sm) = self.slots.stream {
            let mut prof = semantics::profile::StepProfile::empty("none", 0.0);
            let ctx = self.model.context as usize;
            if tokens.len() != ctx || labels.len() != ctx {
                return Err(T::Err::from(format!(
                    "step_mhc streaming expected {ctx} tokens/labels, got {}/{}",
                    tokens.len(),
                    labels.len()
                )));
            }
            let c_prev = st.read_f32(self.slots.ctrl, target::CTRL_LEN)?;
            let lrs = target::GroupLrs::from_ctrl(&c_prev);
            let num_chunks = self.model.num_chunks();
            let step_no = st.step();
            let (mut st, plans) = self.fwd_stream(st, sm, tokens, labels, seed, lrs, true)?;
            for c_idx in (0..num_chunks).rev() {
                let acc = if c_idx + 1 == num_chunks { 0.0 } else { 1.0 };
                let rot = step_no
                    .wrapping_mul(u64::from(num_chunks))
                    .wrapping_add(u64::from(c_idx));
                self.rotate_kacz(&mut st, rot)?;
                self.write_ctrl(&mut st, lrs, acc, 0.0)?;
                self.bind_chunk(&mut st, sm, c_idx, tokens, labels, seed, true)?;
                self.bind_pisa(&mut st, sm, &plans[c_idx as usize], true)?;
                if c_idx > 0 {
                    st = st.run_prefix(self.bwd_steps)?;
                } else if profiled {
                    (st, prof) = st.profile()?;
                } else {
                    st = st.run()?;
                }
            }
            let tot = st.read_f32(sm.loss_acc, 1)?[0];
            return Ok((
                st,
                f64::from(tot) / f64::from(self.model.context.max(1)),
                prof,
            ));
        }
        let step_no = st.step();
        self.bind_batch(&mut st, tokens, labels, seed, true)?;
        if let Some(ns) = self.slots.nat {
            nat_m::rotate_nat(&mut st, ns, self.model.chunk_rows, step_no)?;
        }
        self.rotate_kacz(&mut st, step_no)?;
        let st = self.route_single(st)?;
        let (st, prof) = if profiled {
            st.profile()?
        } else {
            (
                st.run()?,
                semantics::profile::StepProfile::empty("none", 0.0),
            )
        };
        let nll = st.read_f32(self.slots.nll, self.model.chunk_rows as usize)?;
        Ok((
            st,
            nll.iter().map(|&v| f64::from(v)).sum::<f64>()
                / f64::from(self.model.chunk_rows.max(1)),
            prof,
        ))
    }

    /// Evaluates forward-only **exact full-vocabulary** mean NLL without
    /// mutating weights, momentum, or guard state. When shortlist readout is
    /// active for training, runs the trunk through `final_norm` (`eval_h`) and
    /// evaluates exact full-vocabulary log-softmax against `embed` rather than
    /// the noisy training shortlist.
    pub fn eval_mhc<T: target::Target>(
        &self,
        mut st: target::State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(target::State<T>, f64), T::Err> {
        let Some(eval_h) = self.slots.eval_h else {
            return self.eval_shortlist(st, tokens, labels, seed);
        };
        let d = self.model.d_model as usize;
        let v = self.slots.short.vocab as usize;
        let t = self.model.chunk_rows as usize;
        if let Some(ref sm) = self.slots.stream {
            let ctx = self.model.context as usize;
            if tokens.len() != ctx || labels.len() != ctx {
                return Err(T::Err::from(format!(
                    "eval_mhc streaming expected {ctx} tokens/labels, got {}/{}",
                    tokens.len(),
                    labels.len()
                )));
            }
            let embed = st.read_f32(self.slots.embed, v * d)?;
            let c_prev = st.read_f32(self.slots.ctrl, target::CTRL_LEN)?;
            let lrs = target::GroupLrs::from_ctrl(&c_prev);
            let (bs, sel_k, q_blocks) = (
                self.slots.pisa.block_size,
                self.slots.pisa.sel_k,
                self.slots.pisa.q_blocks,
            );
            let hd = self.model.head_dim;
            let blk_elems = (q_blocks * hd) as usize;
            let raw_elems = (self.model.kv_heads * self.model.chunk_rows * hd) as usize;
            let num_chunks = self.model.num_chunks();
            let mut k_hist = if self.model.arch.attn.is_pisa() {
                Vec::with_capacity((num_chunks.saturating_sub(1) as usize) * raw_elems)
            } else {
                Vec::with_capacity((num_chunks.saturating_sub(1) as usize) * blk_elems)
            };
            let mut total_nll = 0.0f64;
            for c_idx in 0..num_chunks {
                let acc = if c_idx == 0 { 0.0 } else { 1.0 };
                self.write_ctrl(&mut st, lrs, acc, 1.0)?;
                let start = (c_idx as usize) * t;
                let tok_c = &tokens[start..start + t];
                let lbl_c = &labels[start..start + t];
                st.write_u32(self.slots.tokens, tok_c)?;
                let pos_base = c_idx * self.model.chunk_rows;
                let c_ids: Vec<u32> = (pos_base..pos_base + self.model.chunk_rows).collect();
                st.write_u32(sm.chunk_ids, &c_ids)?;
                ops_m::write_ybase(
                    &mut st,
                    sm.bcos,
                    sm.bsin,
                    self.model.yarn,
                    self.model.head_dim,
                    pos_base,
                )?;
                let wp = if self.model.arch.attn.is_pisa() {
                    st = st.run_prefix(self.route_steps)?;
                    let ps = self.slots.pisa;
                    let qr = ps
                        .q_route
                        .ok_or_else(|| T::Err::from(String::from("missing PISA query route")))?;
                    let kr = ps
                        .k_route
                        .ok_or_else(|| T::Err::from(String::from("missing PISA key route")))?;
                    let query = st.read_f32(
                        qr,
                        (self.model.q_heads * self.model.chunk_rows * hd) as usize,
                    )?;
                    let current = st.read_f32(kr, raw_elems)?;
                    let mut keys = k_hist.clone();
                    keys.extend_from_slice(&current);
                    pisa_m::pisa_window(
                        sparse_cfg(&self.model, ps),
                        &query,
                        &keys,
                        c_idx * q_blocks,
                    )
                    .map_err(T::Err::from)?
                } else if self.model.arch.attn.is_quest() {
                    if c_idx == 0 {
                        pisa_m::quest_route(&[], &[], 0, self.model.chunk_rows, bs, sel_k, hd)
                    } else {
                        st = st.run_prefix(self.route_steps)?;
                        let q_blk = st.read_f32(sm.q_blk, blk_elems)?;
                        pisa_m::quest_route(
                            &q_blk,
                            &k_hist,
                            c_idx,
                            self.model.chunk_rows,
                            bs,
                            sel_k,
                            hd,
                        )
                    }
                } else {
                    pisa_m::stream_pisa(c_idx, self.model.chunk_rows, bs, sel_k)
                };
                self.bind_pisa(&mut st, sm, &wp, false)?;
                st = st.run_prefix(self.trunk_steps)?;
                if c_idx + 1 < num_chunks {
                    if self.model.arch.attn.is_pisa() {
                        let kr =
                            self.slots.pisa.k_route.ok_or_else(|| {
                                T::Err::from(String::from("missing PISA key route"))
                            })?;
                        let current = st.read_f32(kr, raw_elems)?;
                        k_hist.extend_from_slice(&current);
                    } else if self.model.arch.attn.is_quest() {
                        let k_blk = st.read_f32(sm.k_blk, blk_elems)?;
                        k_hist.extend_from_slice(&k_blk);
                    }
                }
                let h_fin = st.read_f32(eval_h, t * d)?;
                total_nll += exact_nll(&h_fin, &embed, lbl_c, t, d, v).map_err(T::Err::from)?;
            }
            return Ok((st, total_nll / f64::from(self.model.context.max(1))));
        }
        if tokens.len() != t || labels.len() != t {
            return Err(T::Err::from(format!(
                "eval_mhc expected {t} tokens/labels, got {}/{}",
                tokens.len(),
                labels.len()
            )));
        }
        st.write_u32(self.slots.tokens, tokens)?;
        let mut st = self.route_single(st)?;
        st = st.run_prefix(self.trunk_steps)?;
        let h_fin = st.read_f32(eval_h, t * d)?;
        let embed = st.read_f32(self.slots.embed, v * d)?;
        let total = exact_nll(&h_fin, &embed, labels, t, d, v).map_err(T::Err::from)?;
        Ok((st, total / f64::from(self.model.chunk_rows.max(1))))
    }

    /// Evaluates forward-only mean NLL on the configured training readout head
    /// (exact when `ExactSoftmax`, or shortlist NLL when shortlist sampling is
    /// configured) without mutating weights, momentum, or guard state.
    pub fn eval_shortlist<T: target::Target>(
        &self,
        mut st: target::State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(target::State<T>, f64), T::Err> {
        if let Some(ref sm) = self.slots.stream {
            let ctx = self.model.context as usize;
            if tokens.len() != ctx || labels.len() != ctx {
                return Err(T::Err::from(format!(
                    "eval_mhc streaming expected {ctx} tokens/labels, got {}/{}",
                    tokens.len(),
                    labels.len()
                )));
            }
            let c_prev = st.read_f32(self.slots.ctrl, target::CTRL_LEN)?;
            let lrs = target::GroupLrs::from_ctrl(&c_prev);
            let (st, _) = self.fwd_stream(st, sm, tokens, labels, seed, lrs, false)?;
            let tot = st.read_f32(sm.loss_acc, 1)?[0];
            return Ok((st, f64::from(tot) / f64::from(self.model.context.max(1))));
        }
        self.bind_batch(&mut st, tokens, labels, seed, false)?;
        let mut st = self.route_single(st)?;
        st = st.run_prefix(self.eval_steps)?;
        let nll = st.read_f32(self.slots.nll, self.model.chunk_rows as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>()
            / f64::from(self.model.chunk_rows.max(1));
        Ok((st, mean))
    }
}

fn exact_nll(
    h_fin: &[f32],
    embed: &[f32],
    labels: &[u32],
    t: usize,
    d: usize,
    v: usize,
) -> Result<f64, String> {
    for &y in labels {
        if (y as usize) >= v {
            return Err(format!("label {y} >= vocab {v}"));
        }
    }
    let row_range = |lo: usize, hi: usize| -> f64 {
        let mut acc = 0.0f64;
        for ri in lo..hi {
            let hr = &h_fin[ri * d..(ri + 1) * d];
            let yi = labels[ri] as usize;
            let mut mx = f64::NEG_INFINITY;
            let mut sum_exp = 0.0f64;
            let mut tgt = 0.0f64;
            for vi in 0..v {
                let er = &embed[vi * d..(vi + 1) * d];
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += f64::from(hr[j]) * f64::from(er[j]);
                }
                if vi == yi {
                    tgt = dot;
                }
                if dot > mx {
                    if mx.is_finite() {
                        sum_exp = sum_exp * (mx - dot).exp() + 1.0;
                    } else {
                        sum_exp = 1.0;
                    }
                    mx = dot;
                } else {
                    sum_exp += (dot - mx).exp();
                }
            }
            acc += (mx + sum_exp.ln()) - tgt;
        }
        acc
    };
    #[cfg(not(target_arch = "wasm32"))]
    if t.saturating_mul(v) >= 262_144 && t >= 8 {
        let nt = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8)
            .min(t / 4)
            .max(1);
        if nt > 1 {
            let chunk = t.div_ceil(nt);
            let mut partial = vec![0.0f64; nt];
            std::thread::scope(|sc| {
                for (ti, slot) in partial.iter_mut().enumerate() {
                    let lo = ti * chunk;
                    let hi = (lo + chunk).min(t);
                    if lo < hi {
                        sc.spawn(move || {
                            *slot = row_range(lo, hi);
                        });
                    }
                }
            });
            return Ok(partial.into_iter().sum());
        }
    }
    Ok(row_range(0, t))
}
