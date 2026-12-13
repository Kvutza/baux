use super::{
    fwd::{MhcCtx, mhc_fwd},
    layout::{MhcSlots, alloc_mhc, check_mhc},
    ops as ops_m,
    specs::MhcDtypes,
};
use crate::lower::{
    emit, kacz as kacz_m, mhc_site as site_m, nat as nat_m, pisa as pisa_m, readout as readout_m,
    routed as moe_m,
};
use alloc::{string::String, vec, vec::Vec};
use baux_ir::{
    plan as plan_m,
    synth::{Recipe, Source},
    target, uop,
};
use baux_semantics::bayes_op::model;

/// Target-polymorphic `mHC4` training plan (`BlockSparseAttn` +
/// `SparseAttnPull`
/// + `RaggedGemm` Routed SwiGLU MoE + Moreau `prox_step` + Shortlist /
/// `GumbelSoftmax` readout) executable identically on `Cpu`, `Metal`, and
/// `Cuda`.
#[derive(Clone, Debug)]
pub struct MhcPlan {
    pub plan: plan_m::CompiledPlan,
    pub specs: Vec<(uop::KernelSpec, uop::TileSchedule)>,
    pub slots: MhcSlots,
    pub route_steps: usize,
    /// Forward prefix needed to populate cross-chunk state during training.
    pub cache_steps: usize,
    pub eval_steps: usize,
    pub bwd_steps: usize,
    pub model: model::ModelConfig,
    pub cfg: readout_m::MhcCfg,
    pub kacz_rows: u32,
}

/// Lowers a declarative [`model::ModelConfig`] `mHC4` stack (PISA
/// `BlockSparseAttn` + `SparseAttnPull` + Top-K routed SwiGLU MoE `RaggedGemm`
/// + optional Moreau `belief::prox_step` + Shortlist / `GumbelSoftmax` readout)
/// into one verified pure-functional SSA [`CompiledPlan`].
///
/// Streaming (`context > chunk_rows`) lowers a pure `0..route_steps` visit-0
/// summary prefix (`blk_qmean` / `blk_kmean`) before KV cache mutation so
/// `step_mhc` and `eval_mhc` drive Quest-style content-routed `1M` PISA via
/// `content_pisa`.
///
/// Pullback scope: on `mHC4`, [`kacz_m::PullMode::Nat`] replaces every
/// layer linear pullback (`qkv`, `out`, `shared`, batched routed `moe`,
/// `router`, and `mHC-4` site predictors) with zero-state `0-W^T` calibrated
/// multi-block Natural / Ensemble-Kalman pullback (`PolyPolar.calNat`) across
/// both standard and `1M`-context streaming plans. [`kacz_m::PullMode::Kacz`]
/// applies `0-W^T` Kaczmarz dual pullback to attention `qkv` and `out`
/// projections while `shared`, routed `moe`, `router`, and `mHC-4` site
/// predictors use [`kacz_m::PullMode::Expect`]. Nonlinearity scope: `SwiGLU`
/// uses zero-derivative 3-point Gauss--Hermite Parseval EP (`swiglu_pull`) and
/// optional `prox` uses closed-form Moreau `belief::prox_step`, while `RMSNorm`
/// (`ops::rms_tangent`), `mHC-4` Sinkhorn/sigmoid site gates (`mhc_site`), and
/// MoE router gates use exact analytical reverse-mode pullbacks. Full `0-W^T`
/// Kaczmarz across every linear layer and `embed` is enforced in
/// `dense::lower_train`.
pub fn lower_mhc(
    model: &model::ModelConfig,
    cfg: readout_m::MhcCfg,
    sched: uop::TileSchedule,
) -> Result<MhcPlan, String> {
    lower_mhcl(model, cfg, sched, i32::MAX as u64)
}

/// A training source before route, eval, backward and optimizer placement.
#[derive(Clone, Debug)]
pub struct MhcSource {
    pub graph: Source,
    slots: MhcSlots,
    model: model::ModelConfig,
    cfg: readout_m::MhcCfg,
    kacz_rows: u32,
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
                        plan_m::Ownership::Linear(src) => src != slots.nll && src != sm.loss_acc,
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
            kacz_rows,
        } = self;
        let ex = graph.compile(recipe)?;
        let (route_steps, eval_steps, bwd_steps) = match ex.cuts[..] {
            [eval] => (0, eval, ex.plan.steps.len()),
            [route, eval, bwd] => (route, eval, bwd),
            _ => return Err("invalid mHC prefixes".into()),
        };
        Ok(MhcPlan {
            cache_steps: cache_prefix(&ex.plan, &slots, eval_steps),
            plan: ex.plan,
            specs: ex.specs,
            slots,
            route_steps,
            eval_steps,
            bwd_steps,
            model,
            cfg,
            kacz_rows,
        })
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
    let visits = site_m::mhc_visits(model.layers);
    let (b, slots) = alloc_mhc(model, cfg, dm, visits.len())?;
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
        sl: &slots,
        rcos,
        rsin,
        ro_lim,
    };
    let (ctx, cur_x, saved, route_raw) = mhc_fwd(ctx, &mc, &visits)?;
    let (ctx, head) = super::head::mhc_head(ctx, &mc, cur_x)?;
    let (ctx, dst_cur, grads) = super::bwd::mhc_bwd(ctx, &mc, saved, head.dx_cur, head.opt_ctrl)?;
    let (ctx, opt_val, bwd_raw) = super::commit::mhc_commit(ctx, &mc, &head, dst_cur, &grads)?;
    let (b, bag, _) = ctx.into_parts();
    let cuts = match bwd_raw {
        Some(bwd) => vec![route_raw, head.eval_steps, bwd],
        None => vec![head.eval_steps],
    };
    Ok(MhcSource {
        graph: Source::new(b, bag.items, cuts).updates(opt_val),
        slots,
        model: *model,
        cfg,
        kacz_rows: dm.kacz_r,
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
    let wp = pisa_m::content_pisa(&[], &[], 0, t, bs, plan.slots.pisa.sel_k, hd);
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
        let (d, t, n_layers) = (self.model.d_model, self.model.chunk_rows, self.model.layers);
        let vocab = self.slots.short.vocab;
        let rng = readout_m::SplitRng(seed ^ 0x517c_c1b7_2722_0a95);
        let (mut rng, emb_raw) = rng.normals((vocab as usize) * (d as usize), 1.0);
        let emb = readout_m::sphere_rows(emb_raw, vocab as usize, d as usize, 1.0);
        st.write_f32(self.slots.embed, &emb)?;
        st.write_f32(self.slots.bc1, &[1.0])?;
        st.write_f32(self.slots.bc2, &[1.0])?;
        st.write_f32(self.slots.final_norm, &vec![1.0f32; d as usize])?;
        let visits = site_m::mhc_visits(n_layers);
        let eff_layers = ((site_m::res_depth(n_layers) as u32) / 2).max(1);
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
        } else {
            let tree = self.model.pisa_tree();
            let pb = pisa_m::local_pisa(t, tree.block_size, tree.sel_leaf);
            st.write_u32(self.slots.pisa.sel, &pb.sel)?;
            st.write_u32(self.slots.pisa.cnt, &pb.cnt)?;
            st.write_u32(self.slots.pisa.rev_off, &pb.rev_off)?;
            st.write_u32(self.slots.pisa.rev_q, &pb.rev_q)?;
        }
        st.write_f32(self.slots.g_scale, &[1.0])?;
        self.set_lr(st, lr, elr)?;
        if let Some(ns) = self.slots.nat {
            nat_m::init_nat(st, ns, t, e, self.slots.rtbl.cap)?;
        }
        kacz_m::rotate_rows(st, &self.slots.ridx, self.kacz_rows, t, 0)
    }

    fn write_ctrl<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        lr: f32,
        elr: f32,
        acc: f32,
        phase: f32,
    ) -> Result<(), T::Err> {
        let mut cvec = [0.0f32; target::CTRL_LEN];
        cvec[target::CTRL_LR] = lr;
        cvec[target::CTRL_ELR] = elr;
        cvec[target::CTRL_ACC] = acc;
        cvec[target::CTRL_PHASE] = phase;
        cvec[target::CTRL_SCALE] = 1.0;
        cvec[target::CTRL_BETA] = self.cfg.momentum;
        cvec[target::CTRL_DECAY] = self.cfg.decay;
        cvec[target::CTRL_RIDGE] = self.cfg.ridge;
        st.write_f32(self.slots.ctrl, &cvec)
    }

    /// Updates device-resident `ctrl` learning rates (`32 B` write).
    pub fn set_lr<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        lr: f32,
        elr: f32,
    ) -> Result<(), T::Err> {
        self.write_ctrl(st, lr, elr, 1.0, 1.0)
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
        lr: f32,
        elr: f32,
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
        let num_chunks = self.model.num_chunks();
        let mut k_hist = Vec::with_capacity((num_chunks.saturating_sub(1) as usize) * blk_elems);
        let mut plans = if save_plans {
            Vec::with_capacity(num_chunks as usize)
        } else {
            Vec::new()
        };
        for c_idx in 0..num_chunks {
            let acc = if c_idx == 0 { 0.0 } else { 1.0 };
            self.write_ctrl(&mut st, lr, elr, acc, 1.0)?;
            self.bind_chunk(&mut st, sm, c_idx, tokens, labels, seed, false)?;
            let wp = if c_idx == 0 {
                pisa_m::content_pisa(&[], &[], 0, t, bs, sel_k, hd)
            } else {
                st = st.run_prefix(self.route_steps)?;
                let q_blk = st.read_f32(sm.q_blk, blk_elems)?;
                pisa_m::content_pisa(&q_blk, &k_hist, c_idx, t, bs, sel_k, hd)
            };
            self.bind_pisa(&mut st, sm, &wp, false)?;
            st = st.run_prefix(if save_plans {
                self.cache_steps
            } else {
                self.eval_steps
            })?;
            if c_idx + 1 < num_chunks {
                let k_blk = st.read_f32(sm.k_blk, blk_elems)?;
                k_hist.extend_from_slice(&k_blk);
            }
            if save_plans {
                plans.push(wp);
            }
        }
        Ok((st, plans))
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
    ) -> Result<(target::State<T>, f64, baux_semantics::profile::StepProfile), T::Err> {
        self.exec_mhc(st, tokens, labels, seed, true)
    }

    fn exec_mhc<T: target::Target>(
        &self,
        mut st: target::State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
        profiled: bool,
    ) -> Result<(target::State<T>, f64, baux_semantics::profile::StepProfile), T::Err> {
        if let Some(ref sm) = self.slots.stream {
            let mut prof = baux_semantics::profile::StepProfile::empty("none", 0.0);
            let ctx = self.model.context as usize;
            if tokens.len() != ctx || labels.len() != ctx {
                return Err(T::Err::from(format!(
                    "step_mhc streaming expected {ctx} tokens/labels, got {}/{}",
                    tokens.len(),
                    labels.len()
                )));
            }
            let c_prev = st.read_f32(self.slots.ctrl, target::CTRL_LEN)?;
            let (lr, elr) = (c_prev[target::CTRL_LR], c_prev[target::CTRL_ELR]);
            let num_chunks = self.model.num_chunks();
            let (mut st, plans) = self.fwd_stream(st, sm, tokens, labels, seed, lr, elr, true)?;
            for c_idx in (0..num_chunks).rev() {
                let acc = if c_idx + 1 == num_chunks { 0.0 } else { 1.0 };
                self.write_ctrl(&mut st, lr, elr, acc, 0.0)?;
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
        kacz_m::rotate_rows(
            &mut st,
            &self.slots.ridx,
            self.kacz_rows,
            self.model.chunk_rows,
            step_no,
        )?;
        let (st, prof) = if profiled {
            st.profile()?
        } else {
            (
                st.run()?,
                baux_semantics::profile::StepProfile::empty("none", 0.0),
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

    /// Evaluates forward-only mean shortlist NLL via `run_prefix(eval_steps)`
    /// without mutating weights, momentum, or guard state.
    pub fn eval_mhc<T: target::Target>(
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
            let (lr, elr) = (c_prev[target::CTRL_LR], c_prev[target::CTRL_ELR]);
            let (st, _) = self.fwd_stream(st, sm, tokens, labels, seed, lr, elr, false)?;
            let tot = st.read_f32(sm.loss_acc, 1)?[0];
            return Ok((st, f64::from(tot) / f64::from(self.model.context.max(1))));
        }
        self.bind_batch(&mut st, tokens, labels, seed, false)?;
        st = st.run_prefix(self.eval_steps)?;
        let nll = st.read_f32(self.slots.nll, self.model.chunk_rows as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>()
            / f64::from(self.model.chunk_rows.max(1));
        Ok((st, mean))
    }
}
