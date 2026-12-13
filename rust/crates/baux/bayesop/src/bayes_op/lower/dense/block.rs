use super::super::emit;
use super::ops as ops_m;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, Sharding, ValId};
use baux_ir::target::{State, Target};
use baux_ir::uop::DType;
use baux_semantics::arena::BlockLayout;
use baux_semantics::bayes_op::model::{BlockOp, LinearSpec};
use baux_semantics::real::Real;

/// Persistent SSA handles for one RMSNorm gain vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormSlots {
    pub dim: u32,
    pub w: ValId,
    pub mom: Option<ValId>,
}

/// Persistent SSA handles for constant attention / RoPE index tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnTables {
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub ht_h: ValId,
    pub ht_t: ValId,
    pub ht_kvh: ValId,
    pub pair_c: ValId,
    pub pair_s: ValId,
    pub rcos: ValId,
    pub rsin: ValId,
    pub d_h: ValId,
    pub d_c: ValId,
    pub ckind: ValId,
    pub chead: ValId,
    pub cdim: ValId,
    pub cpair: ValId,
    pub cisgn: ValId,
    pub fold: Option<ValId>,
}

fn alloc_heads(
    b: PlanBuilder,
    seq: u32,
    hd: u32,
    ht: u32,
) -> Result<(PlanBuilder, [ValId; 7]), String> {
    let v_ht = emit::make_view(&[u64::from(ht)], "at_ht")?;
    let v_hd = emit::make_view(&[u64::from(hd)], "at_hd")?;
    let v_thd = emit::make_view(&[u64::from(seq), u64::from(hd)], "at_thd")?;
    let (b, ht_h) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, ht_t) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, ht_kvh) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, pair_c) = b.persistent(BlockLayout::f32(), v_hd, Sharding::Replicated);
    let (b, pair_s) = b.persistent(BlockLayout::f32(), v_hd, Sharding::Replicated);
    let (b, rcos) = b.persistent(BlockLayout::f32(), v_thd, Sharding::Replicated);
    let (b, rsin) = b.persistent(BlockLayout::f32(), v_thd, Sharding::Replicated);
    Ok((b, [ht_h, ht_t, ht_kvh, pair_c, pair_s, rcos, rsin]))
}

fn alloc_cols(
    b: PlanBuilder,
    width: u32,
    qc: u32,
    qh: u32,
    kvh: u32,
) -> Result<(PlanBuilder, [ValId; 7], Option<ValId>), String> {
    let v_d = emit::make_view(&[u64::from(width)], "at_d")?;
    let v_qc = emit::make_view(&[u64::from(qc)], "at_qc")?;
    let (b, d_h) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, d_c) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, ckind) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, chead) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cdim) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cpair) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cisgn) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, fold) = if kvh < qh {
        let vf = emit::make_view(&[u64::from(kvh), u64::from(qh)], "at_fold")?;
        let (b, f) = b.persistent(BlockLayout::f32(), vf, Sharding::Replicated);
        (b, Some(f))
    } else {
        (b, None)
    };
    Ok((b, [d_h, d_c, ckind, chead, cdim, cpair, cisgn], fold))
}

pub(crate) fn alloc_tables(
    b: PlanBuilder,
    seq: u32,
    width: u32,
    qh: u32,
    kvh: u32,
) -> Result<(PlanBuilder, AttnTables), String> {
    let hd = width / qh.max(1);
    let ht = qh.saturating_mul(seq);
    let qc = (qh + 2 * kvh).saturating_mul(hd);
    let (b, [ht_h, ht_t, ht_kvh, pair_c, pair_s, rcos, rsin]) = alloc_heads(b, seq, hd, ht)?;
    let (b, [d_h, d_c, ckind, chead, cdim, cpair, cisgn], fold) =
        alloc_cols(b, width, qc, qh, kvh)?;
    Ok((
        b,
        AttnTables {
            q_heads: qh,
            kv_heads: kvh,
            head_dim: hd,
            ht_h,
            ht_t,
            ht_kvh,
            pair_c,
            pair_s,
            rcos,
            rsin,
            d_h,
            d_c,
            ckind,
            chead,
            cdim,
            cpair,
            cisgn,
            fold,
        },
    ))
}

fn write_heads<T: Target>(st: &mut State<T>, at: AttnTables, seq: u32) -> Result<(), T::Err> {
    let (qh, kvh) = (at.q_heads, at.kv_heads);
    let ht = (qh * seq) as usize;
    let (mut ht_h, mut ht_t, mut ht_kvh) = (
        Vec::with_capacity(ht),
        Vec::with_capacity(ht),
        Vec::with_capacity(ht),
    );
    for h in 0..qh {
        let kv = (h * kvh) / qh.max(1);
        for t in 0..seq {
            ht_h.push(h);
            ht_t.push(t);
            ht_kvh.push(kv);
        }
    }
    st.write_u32(at.ht_h, &ht_h)?;
    st.write_u32(at.ht_t, &ht_t)?;
    st.write_u32(at.ht_kvh, &ht_kvh)
}

fn write_rope<T: Target>(
    st: &mut State<T>,
    at: AttnTables,
    seq: u32,
) -> Result<(Vec<u32>, Vec<f32>), T::Err> {
    let hd = at.head_dim;
    let (mut pair_c, mut pair_s) = (
        Vec::with_capacity(hd as usize),
        Vec::with_capacity(hd as usize),
    );
    for c_i in 0..hd {
        pair_c.push(if c_i % 2 == 0 {
            (c_i + 1).min(hd - 1)
        } else {
            c_i - 1
        });
        pair_s.push(if c_i % 2 == 0 { -1.0 } else { 1.0 });
    }
    let (mut rcos, mut rsin) = (
        Vec::with_capacity((seq * hd) as usize),
        Vec::with_capacity((seq * hd) as usize),
    );
    let ln_base = Real::ln(ops_m::ROPE_BASE);
    for t in 0..seq {
        for c_i in 0..hd {
            let pair = (c_i / 2) * 2;
            let inv_f = Real::exp(-f64::from(pair) / f64::from(hd.max(2)) * ln_base);
            let ang = f64::from(t) * inv_f;
            rcos.push(Real::cos(ang) as f32);
            rsin.push(Real::sin(ang) as f32);
        }
    }
    st.write_u32(at.pair_c, &pair_c)?;
    st.write_f32(at.pair_s, &pair_s)?;
    st.write_f32(at.rcos, &rcos)?;
    st.write_f32(at.rsin, &rsin)?;
    Ok((pair_c, pair_s))
}

fn write_cols<T: Target>(
    st: &mut State<T>,
    at: AttnTables,
    width: u32,
    pair_c: &[u32],
    pair_s: &[f32],
) -> Result<(), T::Err> {
    let (qh, kvh, hd) = (at.q_heads, at.kv_heads, at.head_dim);
    let d_h: Vec<u32> = (0..width).map(|c| c / hd.max(1)).collect();
    let d_c: Vec<u32> = (0..width).map(|c| c % hd.max(1)).collect();
    let qc = ((qh + 2 * kvh) * hd) as usize;
    let (mut ckind, mut chead, mut cdim) = (
        Vec::with_capacity(qc),
        Vec::with_capacity(qc),
        Vec::with_capacity(qc),
    );
    let (mut cpair, mut cisgn) = (Vec::with_capacity(qc), Vec::with_capacity(qc));
    for (kind, count) in [(0u32, qh), (1u32, kvh), (2u32, kvh)] {
        for h in 0..count {
            for c_i in 0..hd {
                ckind.push(kind);
                chead.push(h);
                cdim.push(c_i);
                cpair.push(pair_c[c_i as usize]);
                cisgn.push(-pair_s[c_i as usize]);
            }
        }
    }
    st.write_u32(at.d_h, &d_h)?;
    st.write_u32(at.d_c, &d_c)?;
    st.write_u32(at.ckind, &ckind)?;
    st.write_u32(at.chead, &chead)?;
    st.write_u32(at.cdim, &cdim)?;
    st.write_u32(at.cpair, &cpair)?;
    st.write_f32(at.cisgn, &cisgn)?;
    if let Some(fold_id) = at.fold {
        let mut fmat = vec![0.0f32; (kvh * qh) as usize];
        for h in 0..qh {
            let kv = (h * kvh) / qh.max(1);
            fmat[(kv * qh + h) as usize] = 1.0;
        }
        st.write_f32(fold_id, &fmat)?;
    }
    Ok(())
}

pub(crate) fn write_tables<T: Target>(
    st: &mut State<T>,
    at: AttnTables,
    seq: u32,
    width: u32,
) -> Result<(), T::Err> {
    write_heads(st, at, seq)?;
    let (pair_c, pair_s) = write_rope(st, at, seq)?;
    write_cols(st, at, width, &pair_c, &pair_s)
}

pub(crate) struct AttnSaved {
    pub norm_idx: usize,
    pub qkv_idx: usize,
    pub out_idx: usize,
    pub x_in: ValId,
    pub ss: ValId,
    pub x_norm: ValId,
    pub y_qkv: ValId,
    pub q: ValId,
    pub k: ValId,
    pub v: ValId,
    pub out_ht: ValId,
    pub lse_ht: ValId,
    pub x_attn: ValId,
    pub y_out: ValId,
}

pub(crate) struct MlpSaved {
    pub norm_idx: usize,
    pub gu_idx: usize,
    pub dn_idx: usize,
    pub ff_dim: u32,
    pub x_in: ValId,
    pub ss: ValId,
    pub x_norm: ValId,
    pub pre_gu: ValId,
    pub x_act: ValId,
    pub y_dn: ValId,
}

pub(crate) enum SavedBlock {
    Attn(AttnSaved),
    Mlp(MlpSaved),
}

pub(crate) struct BlockCall<'a> {
    pub blk: &'a BlockOp,
    pub t: u32,
    pub d: u32,
    pub cur_x: ValId,
    pub norm_w: ValId,
    pub w1: ValId,
    pub w2: ValId,
    pub attn: Option<AttnTables>,
    pub flash: bool,
    pub ni: usize,
    pub li: usize,
}

fn attn_core(
    ctx: emit::LowerCtx,
    at: AttnTables,
    t: u32,
    attn_dt: Option<DType>,
    qkv: [ValId; 3],
    flash: bool,
) -> Result<(emit::LowerCtx, ValId, Option<ValId>), String> {
    let (qh, hd) = (at.q_heads, at.head_dim);
    let ht = qh * t;
    let scale = (1.0 / Real::sqrt(f64::from(hd))) as f32;
    let v_htd = emit::make_view(&[u64::from(ht), u64::from(hd)], "htd")?;
    let lay = if attn_dt.is_some() {
        BlockLayout::f16()
    } else {
        BlockLayout::f32()
    };
    let (ctx, o_ht) = ctx.scratch(lay, v_htd);
    let dims = vec![("heads", qh), ("seq_q", t), ("seq_kv", t), ("head_dim", hd)];
    if flash {
        let spec = ops_m::flash_dt(true, attn_dt, ctx.sched);
        let ctx = ctx.run(spec, dims, vec![scale], qkv.to_vec(), vec![o_ht]);
        Ok((ctx, o_ht, None))
    } else {
        let (ctx, lse_ht) = ctx.scratch_vec(ht, "ht_lse")?;
        let spec = ops_m::flse_dt(true, attn_dt, ctx.sched);
        let ctx = ctx.run(spec, dims, vec![scale], qkv.to_vec(), vec![o_ht, lse_ht]);
        Ok((ctx, o_ht, Some(lse_ht)))
    }
}

fn attn_qkv(
    ctx: emit::LowerCtx,
    c: &BlockCall<'_>,
    at: AttnTables,
    qkv: &LinearSpec,
    attn_dt: Option<DType>,
) -> Result<(emit::LowerCtx, [ValId; 6]), String> {
    let (qh, kvh, hd, qc) = (at.q_heads, at.kv_heads, at.head_dim, qkv.out_dim);
    let ht = qh * c.t;
    let attn_lay = if attn_dt.is_some() {
        BlockLayout::f16()
    } else {
        BlockLayout::f32()
    };
    let v_htd = emit::make_view(&[u64::from(ht), u64::from(hd)], "htd")?;
    let (ctx, ss) = ctx.scratch_vec(c.t, "seq")?;
    let (ctx, x_norm) = ctx.scratch_mat(c.t, c.d, "td")?;
    let (ctx, y_qkv) = ctx.scratch_mat(c.t, qc, "y_qkv")?;
    let (ctx, [q, k, v_act]) = ctx.scratch_n(attn_lay, [v_htd, v_htd, v_htd]);
    let ctx = ctx
        .run(
            ops::rms_norm(),
            vec![("m", c.t), ("n", c.d)],
            vec![1.0 / (c.d as f32), ops_m::RMS_EPS],
            vec![c.cur_x, c.norm_w],
            vec![ss, x_norm],
        )
        .gemm(
            false, false, 1.0, 1, c.t, qc, qkv.in_dim, x_norm, c.w1, y_qkv,
        )?
        .run(
            ops_m::rope_dt(attn_dt),
            vec![
                ("ht", ht),
                ("t", c.t),
                ("qc", qc),
                ("qh", qh),
                ("kvh", kvh),
                ("hd", hd),
            ],
            vec![],
            vec![
                y_qkv, at.ht_h, at.ht_t, at.ht_kvh, at.pair_c, at.pair_s, at.rcos, at.rsin,
            ],
            vec![q, k, v_act],
        );
    Ok((ctx, [ss, x_norm, y_qkv, q, k, v_act]))
}

fn attn_fwd(
    ctx: emit::LowerCtx,
    c: BlockCall<'_>,
    qkv: &LinearSpec,
    out: &LinearSpec,
) -> Result<(emit::LowerCtx, ValId, Option<SavedBlock>), String> {
    let at = c.attn.ok_or("missing AttnTables")?;
    let attn_dt = if at.kv_heads == at.q_heads {
        ops_m::low_attn(ctx.gemm_dt)
    } else {
        None
    };
    let (ctx, [ss, x_norm, y_qkv, q, k, v_act]) = attn_qkv(ctx, &c, at, qkv, attn_dt)?;
    let (ctx, o_ht, saved_lse) = attn_core(ctx, at, c.t, attn_dt, [q, k, v_act], c.flash)?;
    let v_td = emit::make_view(&[u64::from(c.t), u64::from(c.d)], "td")?;
    let (ctx, [x_attn, y_out, nxt_x]) = ctx.scratch_n(BlockLayout::f32(), [v_td, v_td, v_td]);
    let ctx = ctx
        .run(
            ops_m::pack_dt(attn_dt),
            vec![
                ("t", c.t),
                ("d", c.d),
                ("ht", at.q_heads * c.t),
                ("hd", at.head_dim),
            ],
            vec![],
            vec![o_ht, at.d_h, at.d_c],
            vec![x_attn],
        )
        .gemm(
            false,
            false,
            1.0,
            1,
            c.t,
            out.out_dim,
            out.in_dim,
            x_attn,
            c.w2,
            y_out,
        )?
        .run(
            ops::axpby(),
            vec![("m", c.t), ("n", c.d)],
            vec![1.0, 1.0, 0.0],
            vec![c.cur_x, y_out],
            vec![nxt_x],
        );
    let sb = saved_lse.map(|lse_ht| {
        SavedBlock::Attn(AttnSaved {
            norm_idx: c.ni,
            qkv_idx: c.li,
            out_idx: c.li + 1,
            x_in: c.cur_x,
            ss,
            x_norm,
            y_qkv,
            q,
            k,
            v: v_act,
            out_ht: o_ht,
            lse_ht,
            x_attn,
            y_out,
        })
    });
    Ok((ctx, nxt_x, sb))
}

fn mlp_fwd(
    ctx: emit::LowerCtx,
    c: BlockCall<'_>,
    gate_up: &LinearSpec,
    down: &LinearSpec,
    ff: u32,
) -> Result<(emit::LowerCtx, ValId, Option<SavedBlock>), String> {
    let gu = gate_up.out_dim;
    let (ctx, ss) = ctx.scratch_vec(c.t, "seq")?;
    let (ctx, x_norm) = ctx.scratch_mat(c.t, c.d, "td")?;
    let (ctx, pre_gu) = ctx.scratch_mat(c.t, gu, "pre_gu")?;
    let (ctx, x_act) = ctx.scratch_mat(c.t, ff, "x_act")?;
    let (ctx, y_dn) = ctx.scratch_mat(c.t, c.d, "td")?;
    let (ctx, nxt_x) = ctx.scratch_mat(c.t, c.d, "td")?;
    let ctx = ctx
        .run(
            ops::rms_norm(),
            vec![("m", c.t), ("n", c.d)],
            vec![1.0 / (c.d as f32), ops_m::RMS_EPS],
            vec![c.cur_x, c.norm_w],
            vec![ss, x_norm],
        )
        .gemm(
            false,
            false,
            1.0,
            1,
            c.t,
            gu,
            gate_up.in_dim,
            x_norm,
            c.w1,
            pre_gu,
        )?
        .run(
            ops_m::swiglu_fwd(),
            vec![("t", c.t), ("ff", ff), ("gu", gu)],
            vec![],
            vec![pre_gu],
            vec![x_act],
        )
        .gemm(
            false,
            false,
            1.0,
            1,
            c.t,
            down.out_dim,
            down.in_dim,
            x_act,
            c.w2,
            y_dn,
        )?
        .run(
            ops::axpby(),
            vec![("m", c.t), ("n", c.d)],
            vec![1.0, 1.0, 0.0],
            vec![c.cur_x, y_dn],
            vec![nxt_x],
        );
    let sb = if c.flash {
        None
    } else {
        Some(SavedBlock::Mlp(MlpSaved {
            norm_idx: c.ni,
            gu_idx: c.li,
            dn_idx: c.li + 1,
            ff_dim: ff,
            x_in: c.cur_x,
            ss,
            x_norm,
            pre_gu,
            x_act,
            y_dn,
        }))
    };
    Ok((ctx, nxt_x, sb))
}

pub(crate) fn block_fwd(
    ctx: emit::LowerCtx,
    c: BlockCall<'_>,
) -> Result<(emit::LowerCtx, ValId, Option<SavedBlock>), String> {
    match c.blk {
        BlockOp::Attn { qkv, out, .. } => attn_fwd(ctx, c, qkv, out),
        BlockOp::SwiGluMlp {
            gate_up,
            down,
            ff_dim,
            ..
        } => mlp_fwd(ctx, c, gate_up, down, *ff_dim),
    }
}
