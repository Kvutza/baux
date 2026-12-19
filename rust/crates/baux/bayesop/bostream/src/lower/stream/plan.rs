use super::bwd::{StreamAd, StreamPolicy};
use super::fwd::stream_fwd;
use super::layout::{StreamSlots, alloc_stream, check_stream};
use crate::lower::{ad, emit, kacz as kacz_m, pisa as pisa_m, readout, routed as moe_m};
use ::executor::target;
use ::plan::plan as plan_m;
use ::uop::uop::{KernelSpec, TileSchedule};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::bayes_op::model::ModelConfig;

/// Chunk-reusable `1M`-context 1-stream residual sparse-MoE streaming SSA
/// training plan with strictly `O(chunk_rows * d_model)` TLSF scratch arena
/// footprint across `Cpu`, `Metal`, and `Cuda` (distinct from 4-stream `mHC4`
/// streaming in `bomhc::lower_mhc`).
#[derive(Clone, Debug)]
pub struct StreamPlan {
    pub plan: plan_m::CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: StreamSlots,
    pub fwd_steps: usize,
    pub model: ModelConfig,
    pub cfg: readout::MhcCfg,
    pub kacz_rows: u32,
}

/// Lowers a declarative [`ModelConfig`] (`chunk_rows` streaming up to
/// `context = 1_048_576` across `num_chunks = context / chunk_rows`) into a
/// single chunk-reusable SSA [`CompiledPlan`] whose scratch arena depends only
/// on `chunk_rows` (`0` `O(context)` scratch allocations).
pub fn lower_stream(
    model: &ModelConfig,
    cfg: readout::MhcCfg,
    sched: TileSchedule,
) -> Result<StreamPlan, String> {
    let dm = check_stream(model, cfg)?;
    let (b, slots) = alloc_stream(model, cfg, dm)?;
    let ctx = emit::LowerCtx::new(
        b,
        emit::SpecBag::new(),
        emit::CastCache::new(),
        sched,
        cfg.gemm_dtype,
    );
    let mut ad = StreamAd::new();
    let (ctx, head) = stream_fwd(&mut ad, ctx, dm, cfg, &slots)?;
    let mut policy = StreamPolicy {
        dm,
        cfg,
        opt: cfg.opt_spec(),
        sl: slots.clone(),
        gscale: slots.g_scale,
    };
    let (ctx, _) = ad.vjp(
        ctx,
        &ad::PlanOps,
        &mut policy,
        &[(head.ro_var, head.seed)],
        &[],
    )?;
    let (b, bag, _) = ctx.into_parts();
    let plan = b.compile()?;
    Ok(StreamPlan {
        plan,
        specs: bag.items,
        slots,
        fwd_steps: head.fwd_steps,
        model: model.clone(),
        cfg,
        kacz_rows: dm.kacz_r,
    })
}

fn write_win<T: target::Target>(
    st: &mut target::State<T>,
    sl: &StreamSlots,
    t: u32,
    kvh: u32,
    hd: u32,
) -> Result<(), T::Err> {
    let (kw, wseq) = (kvh * hd, t * 2);
    let wkvt = kvh * wseq;
    let ids: Vec<u32> = (0..t).collect();
    st.write_u32(sl.id_seq, &ids)?;
    st.write_u32(sl.one_cnt, &vec![1u32; t as usize])?;
    let kw_h: Vec<u32> = (0..kw).map(|c| c / hd.max(1)).collect();
    let kw_d: Vec<u32> = (0..kw).map(|c| c % hd.max(1)).collect();
    st.write_u32(sl.kw_h, &kw_h)?;
    st.write_u32(sl.kw_d, &kw_d)?;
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
    st.write_u32(sl.w_kh, &w_kh)?;
    st.write_u32(sl.w_ti, &w_ti)?;
    st.write_f32(sl.w_cur, &w_cur)
}

impl StreamPlan {
    /// Seeds all 1-stream residual sparse-MoE parameters, precision beliefs,
    /// and static `O(chunk_rows)` window/CSR index tables on any [`Target`].
    pub fn init_stream<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        seed: u64,
        lr: f32,
        elr: f32,
    ) -> Result<(), T::Err> {
        let (d, t, n_layers) = (self.model.d_model, self.model.chunk_rows, self.model.layers);
        let rng = readout::SplitRng(seed ^ 0x517c_c1b7_2722_0a95);
        let (mut rng, emb) = rng.normals((self.slots.short.vocab as usize) * (d as usize), 0.04);
        st.write_f32(self.slots.embed, &emb)?;
        st.write_f32(self.slots.emb_prec, &vec![1.0f32; d as usize])?;
        st.write_f32(self.slots.final_norm, &vec![1.0f32; d as usize])?;
        for lyr in &self.slots.layers {
            st.write_f32(lyr.attn_norm, &vec![1.0f32; d as usize])?;
            st.write_f32(lyr.moe_norm, &vec![1.0f32; d as usize])?;
            rng = moe_m::init_dense(st, rng, lyr.qkv, n_layers)?;
            rng = moe_m::init_dense(st, rng, lyr.out, n_layers)?;
            rng = moe_m::init_moe(st, rng, lyr.moe, t, d, n_layers)?;
        }
        write_win(st, &self.slots, t, self.model.kv_heads, self.model.head_dim)?;
        pisa_m::write_pisa(st, self.slots.pisa, t, d, self.model.yarn)?;
        st.write_f32(self.slots.g_scale, &[0.0])?;
        self.write_ctrl(st, target::GroupLrs::from_pair(lr, elr), 0.0, 1.0, 0.0)?;
        kacz_m::rotate_rows(st, &self.slots.ridx, self.kacz_rows, t, 0)
    }

    fn write_ctrl<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        lrs: target::GroupLrs,
        acc: f32,
        phase: f32,
        scale: f32,
    ) -> Result<(), T::Err> {
        let mut cvec = [0.0f32; target::CTRL_LEN];
        lrs.write_into(&mut cvec);
        cvec[target::CTRL_ACC] = acc;
        cvec[target::CTRL_PHASE] = phase;
        cvec[target::CTRL_SCALE] = scale;
        cvec[target::CTRL_BETA] = self.cfg.momentum;
        cvec[target::CTRL_DECAY] = self.cfg.decay;
        cvec[target::CTRL_RIDGE] = self.cfg.ridge;
        st.write_f32(self.slots.ctrl, &cvec)
    }

    fn bind_chunk<T: target::Target>(
        &self,
        st: &mut target::State<T>,
        chunk_idx: u32,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(), T::Err> {
        let t = self.model.chunk_rows;
        let start = (chunk_idx * t) as usize;
        let tok_c = &tokens[start..start + (t as usize)];
        let lbl_c = &labels[start..start + (t as usize)];
        let pos_base = chunk_idx * t;
        let c_ids: Vec<u32> = (pos_base..pos_base + t).collect();
        let wp = pisa_m::stream_pisa(
            chunk_idx,
            t,
            self.slots.pisa.block_size,
            self.slots.pisa.sel_k,
        );
        let chunk_seed =
            seed.wrapping_add(u64::from(chunk_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let short_b = readout::sample_shortlist(
            self.model.head,
            lbl_c,
            self.slots.short.shortlist,
            chunk_seed,
        )
        .map_err(T::Err::from)?;
        st.write_u32(self.slots.tokens, tok_c)?;
        st.write_u32(self.slots.chunk_ids, &c_ids)?;
        st.write_u32(self.slots.win_ids, &wp.win_ids)?;
        st.write_u32(self.slots.win_cnt, &wp.win_cnt)?;
        st.write_u32(self.slots.pisa.sel, &wp.sel)?;
        st.write_u32(self.slots.pisa.cnt, &wp.cnt)?;
        pisa_m::write_yarn(
            st,
            self.slots.pisa.rcos,
            self.slots.pisa.rsin,
            self.model.yarn,
            t,
            self.model.head_dim,
            pos_base,
        )?;
        readout::write_shortlist(st, self.slots.short, &short_b)?;
        for (li, lyr) in self.slots.layers.iter().enumerate() {
            let route = moe_m::build_route(
                tok_c,
                lyr.moe.experts,
                lyr.moe.top_k,
                lyr.moe.cap,
                li as u32,
            );
            let mb = lyr
                .moe
                .bufs
                .ok_or_else(|| String::from("missing moe route buffers"))?;
            moe_m::write_route(st, mb, &route)?;
        }
        Ok(())
    }

    /// Executes one full `num_chunks`-chunk forward + reverse `dkv` pullback +
    /// on-device commit step over `tokens` / `labels` (`len == model.context`)
    /// on any [`Target`] (`0` host math inside the chunk loops).
    pub fn step_stream<T: target::Target>(
        &self,
        mut st: target::State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(target::State<T>, f64), T::Err> {
        let ctx = self.model.context as usize;
        if tokens.len() != ctx || labels.len() != ctx {
            return Err(T::Err::from(format!(
                "step_stream expected {ctx} tokens/labels, got {}/{}",
                tokens.len(),
                labels.len()
            )));
        }
        let c_prev = st.read_f32(self.slots.ctrl, target::CTRL_LEN)?;
        let lrs = target::GroupLrs::from_ctrl(&c_prev);
        let num_chunks = self.model.num_chunks();
        let step_no = st.step();
        kacz_m::rotate_rows(
            &mut st,
            &self.slots.ridx,
            self.kacz_rows,
            self.model.chunk_rows,
            step_no,
        )?;
        for c_idx in 0..num_chunks {
            let acc = if c_idx == 0 { 0.0 } else { 1.0 };
            self.write_ctrl(&mut st, lrs, acc, 1.0, 0.0)?;
            self.bind_chunk(&mut st, c_idx, tokens, labels, seed)?;
            st = st.run_prefix(self.fwd_steps)?;
        }
        for c_idx in (0..num_chunks).rev() {
            let acc = if c_idx + 1 == num_chunks { 0.0 } else { 1.0 };
            let commit = if c_idx == 0 { 1.0 } else { 0.0 };
            self.write_ctrl(&mut st, lrs, acc, 0.0, commit)?;
            self.bind_chunk(&mut st, c_idx, tokens, labels, seed)?;
            st = st.run()?;
        }
        let tot = st.read_f32(self.slots.loss_acc, 1)?[0];
        Ok((st, f64::from(tot) / f64::from(self.model.context.max(1))))
    }

    /// Evaluates forward-only streaming mean shortlist NLL across all
    /// `num_chunks` chunks without mutating parameters or optimizer state.
    pub fn eval_stream<T: target::Target>(
        &self,
        mut st: target::State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(target::State<T>, f64), T::Err> {
        let ctx = self.model.context as usize;
        if tokens.len() != ctx || labels.len() != ctx {
            return Err(T::Err::from(format!(
                "eval_stream expected {ctx} tokens/labels, got {}/{}",
                tokens.len(),
                labels.len()
            )));
        }
        let c_prev = st.read_f32(self.slots.ctrl, target::CTRL_LEN)?;
        let lrs = target::GroupLrs::from_ctrl(&c_prev);
        let num_chunks = self.model.num_chunks();
        for c_idx in 0..num_chunks {
            let acc = if c_idx == 0 { 0.0 } else { 1.0 };
            self.write_ctrl(&mut st, lrs, acc, 1.0, 0.0)?;
            self.bind_chunk(&mut st, c_idx, tokens, labels, seed)?;
            st = st.run_prefix(self.fwd_steps)?;
        }
        let tot = st.read_f32(self.slots.loss_acc, 1)?[0];
        Ok((st, f64::from(tot) / f64::from(self.model.context.max(1))))
    }
}
