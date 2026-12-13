use super::super::emit;
use super::block::{AttnTables, BlockCall, NormSlots, alloc_tables, block_fwd, write_tables};
use super::layout::validate_graph;
use super::ops::RMS_EPS;
use super::step::TrainPlan;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::fuse::fuse_plan;
use baux_ir::ops;
use baux_ir::plan as plan_m;
use baux_ir::plan::ValId;
use baux_ir::target::{State, Target};
use baux_ir::uop;
use baux_semantics::bayes_op::model::{BlockOp, GraphSpec};

/// Forward-only `O(T D)` `FlashAttn` evaluation plan runnable identically
/// across `Cpu`, `Metal`, and `Cuda`.
#[derive(Clone, Debug)]
pub struct EvalPlan {
    pub plan: plan_m::CompiledPlan,
    pub specs: Vec<(uop::KernelSpec, uop::TileSchedule)>,
    pub tokens: ValId,
    pub labels: ValId,
    pub nll: ValId,
    pub embed: ValId,
    pub final_norm: NormSlots,
    pub norms: Vec<NormSlots>,
    pub weights: Vec<(ValId, u32, u32)>,
    pub attn: Option<AttnTables>,
    pub seq: u32,
    pub width: u32,
    pub vocab: u32,
}

impl EvalPlan {
    /// Copies trained parameters (`embed`, RMSNorms, linear weights) from a
    /// live [`TrainPlan`] [`State`].
    pub fn sync_train<T: Target>(
        &self,
        dst: &mut State<T>,
        tp: &TrainPlan,
        src: &State<T>,
    ) -> Result<(), T::Err> {
        let emb = src.read_f32(
            tp.slots.embed,
            (self.vocab as usize) * (self.width as usize),
        )?;
        dst.write_f32(self.embed, &emb)?;
        let fn_w = src.read_f32(tp.slots.final_norm.w, self.final_norm.dim as usize)?;
        dst.write_f32(self.final_norm.w, &fn_w)?;
        for (dn, sn) in self.norms.iter().zip(&tp.slots.norms) {
            let nw = src.read_f32(sn.w, sn.dim as usize)?;
            dst.write_f32(dn.w, &nw)?;
        }
        for (&(dw, m, n), sl) in self.weights.iter().zip(&tp.slots.linears) {
            let w = src.read_f32(sl.w, (m as usize) * (n as usize))?;
            dst.write_f32(dw, &w)?;
        }
        if let Some(dat) = self.attn {
            write_tables(dst, dat, self.seq, self.width)?;
        }
        Ok(())
    }

    /// Evaluates mean causal NLL over `(tokens, labels)` using fused
    /// `FlashAttn` (`ops::flash_attn`).
    pub fn eval_loss<T: Target>(
        &self,
        mut st: State<T>,
        tokens: &[u32],
        labels: &[u32],
    ) -> Result<(State<T>, f64), T::Err> {
        st.write_u32(self.tokens, tokens)?;
        st.write_u32(self.labels, labels)?;
        st = st.run()?;
        let nll = st.read_f32(self.nll, self.seq as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / f64::from(self.seq.max(1));
        Ok((st, mean))
    }
}

struct EvalSlots {
    tokens: ValId,
    labels: ValId,
    nll: ValId,
    embed: ValId,
    final_norm: NormSlots,
    norms: Vec<NormSlots>,
    weights: Vec<(ValId, u32, u32)>,
    attn: Option<AttnTables>,
}

fn alloc_eval(
    graph: &GraphSpec,
    t: u32,
    attn_geom: Option<(u32, u32)>,
) -> Result<(plan_m::PlanBuilder, EvalSlots), String> {
    let (d, v) = (graph.width, graph.vocab);
    let vt = emit::make_view(&[u64::from(t)], "ev_t")?;
    let vd = emit::make_view(&[u64::from(d)], "ev_d")?;
    let v_emb = emit::make_view(&[u64::from(v), u64::from(d)], "ev_emb")?;
    let (mut b, [tokens, labels, nll, embed, fn_w]) = emit::pers_many(
        plan_m::PlanBuilder::new("boep_eval"),
        [vt, vt, vt, v_emb, vd],
    );
    let attn = if let Some((qh, kvh)) = attn_geom {
        let (nb, at) = alloc_tables(b, t, d, qh, kvh)?;
        b = nb;
        Some(at)
    } else {
        None
    };
    let (mut norms, mut weights) = (Vec::new(), Vec::new());
    for blk in &graph.blocks {
        let ((m1, n1), (m2, n2)) = match blk {
            BlockOp::Attn { qkv, out, .. } => {
                ((qkv.in_dim, qkv.out_dim), (out.in_dim, out.out_dim))
            }
            BlockOp::SwiGluMlp { gate_up, down, .. } => (
                (gate_up.in_dim, gate_up.out_dim),
                (down.in_dim, down.out_dim),
            ),
        };
        let vw1 = emit::make_view(&[u64::from(m1), u64::from(n1)], "ev_w1")?;
        let vw2 = emit::make_view(&[u64::from(m2), u64::from(n2)], "ev_w2")?;
        let (nb, [nw, pw1, pw2]) = emit::pers_many(b, [vd, vw1, vw2]);
        norms.push(NormSlots {
            dim: d,
            w: nw,
            mom: None,
        });
        weights.push((pw1, m1, n1));
        weights.push((pw2, m2, n2));
        b = nb;
    }
    Ok((
        b,
        EvalSlots {
            tokens,
            labels,
            nll,
            embed,
            final_norm: NormSlots {
                dim: d,
                w: fn_w,
                mom: None,
            },
            norms,
            weights,
            attn,
        },
    ))
}

fn eval_head(
    ctx: emit::LowerCtx,
    t: u32,
    d: u32,
    v: u32,
    cur_x: ValId,
    es: &EvalSlots,
) -> Result<emit::LowerCtx, String> {
    let (ctx, f_ss) = ctx.scratch_vec(t, "ev_t")?;
    let (ctx, h_fin) = ctx.scratch_mat(t, d, "ev_td")?;
    let (ctx, logits) = ctx.scratch_mat(t, v, "ev_tv")?;
    let (ctx, lmax) = ctx.scratch_vec(t, "ev_t")?;
    let (ctx, lsum_r) = ctx.scratch_vec(t, "ev_t")?;
    let (ctx, lse) = ctx.scratch_vec(t, "ev_t")?;
    let (ctx, nll1) = ctx.linear(es.nll)?;
    let ctx = ctx
        .run(
            ops::rms_norm(),
            vec![("m", t), ("n", d)],
            vec![1.0 / (d as f32), RMS_EPS],
            vec![cur_x, es.final_norm.w],
            vec![f_ss, h_fin],
        )
        .gemm(false, true, 1.0, 1, t, v, d, h_fin, es.embed, logits)?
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
            vec![logits, lse, es.labels],
            vec![nll1],
        );
    Ok(ctx)
}

/// Lowers any [`GraphSpec`] Transformer into a memory-optimal `O(T D)` causal
/// `FlashAttn` evaluation plan (`ops::flash_attn`).
pub fn lower_eval(
    graph: &GraphSpec,
    seq: u32,
    gemm_sched: uop::TileSchedule,
    gemm_dt: Option<uop::DType>,
) -> Result<EvalPlan, String> {
    if graph.width == 0 || graph.vocab == 0 || seq == 0 {
        return Err(String::from(
            "lower_eval requires positive width, vocab, and seq",
        ));
    }
    let (attn_geom, _) = validate_graph(graph, seq)?;
    let (d, v, t) = (graph.width, graph.vocab, seq);
    let (b, es) = alloc_eval(graph, t, attn_geom)?;
    let ctx = emit::LowerCtx::new(
        b,
        emit::SpecBag::new(),
        emit::CastCache::new(),
        gemm_sched,
        gemm_dt,
    );
    let (ctx, mut cur_x) = ctx.scratch_mat(t, d, "ev_td")?;
    let mut ctx = ctx.run_nb(
        ops::embed_gather(),
        vec![("rows", t), ("dim", d), ("vocab", v)],
        vec![],
        vec![es.embed, es.tokens],
        vec![cur_x],
    );
    for (bi, blk) in graph.blocks.iter().enumerate() {
        let (nc, nxt_x, _) = block_fwd(
            ctx,
            BlockCall {
                blk,
                t,
                d,
                cur_x,
                norm_w: es.norms[bi].w,
                w1: es.weights[bi * 2].0,
                w2: es.weights[bi * 2 + 1].0,
                attn: es.attn,
                flash: true,
                ni: bi,
                li: bi * 2,
            },
        )?;
        ctx = nc;
        cur_x = nxt_x;
    }
    let ctx = eval_head(ctx, t, d, v, cur_x, &es)?;
    let (b, bag, _) = ctx.into_parts();
    let (fsteps, fspecs, _) = fuse_plan(b.steps().to_vec(), b.values(), bag.items)?;
    let plan = b.with_steps(fsteps).compile()?;
    Ok(EvalPlan {
        plan,
        specs: fspecs,
        tokens: es.tokens,
        labels: es.labels,
        nll: es.nll,
        embed: es.embed,
        final_norm: es.final_norm,
        norms: es.norms,
        weights: es.weights,
        attn: es.attn,
        seq: t,
        width: d,
        vocab: v,
    })
}
