use crate::lower::emit;
use crate::lower::kacz::PullMode;
use crate::lower::pisa as pisa_m;
use crate::lower::readout;
use crate::lower::routed as moe_m;
use alloc::string::String;
use alloc::vec::Vec;
use baux_ir::belief::ProxKind;
use baux_ir::plan as plan_m;
use baux_ir::target;
use baux_semantics::arena::BlockLayout;
use baux_semantics::bayes_op::model::ModelConfig;

/// Persistent SSA handles for one streaming `mHC4` layer (parameters, gradient
/// accumulators, full-context KV cache, and reverse cross-chunk `dK, dV`
/// cache).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamLayer {
    pub attn_norm: plan_m::ValId,
    pub an_acc: plan_m::ValId,
    pub qkv: moe_m::DenseSlots,
    pub qkv_acc: plan_m::ValId,
    pub out: moe_m::DenseSlots,
    pub out_acc: plan_m::ValId,
    pub moe_norm: plan_m::ValId,
    pub mn_acc: plan_m::ValId,
    pub moe: moe_m::MoeSlots,
    pub gu_acc: plan_m::ValId,
    pub dn_acc: plan_m::ValId,
    pub k_cache: plan_m::ValId,
    pub v_cache: plan_m::ValId,
    pub dk_cache: plan_m::ValId,
    pub dv_cache: plan_m::ValId,
}

/// Persistent SSA handles exposed by [`lower_stream`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamSlots {
    pub tokens: plan_m::ValId,
    pub chunk_ids: plan_m::ValId,
    pub win_ids: plan_m::ValId,
    pub win_cnt: plan_m::ValId,
    pub id_seq: plan_m::ValId,
    pub one_cnt: plan_m::ValId,
    pub kw_h: plan_m::ValId,
    pub kw_d: plan_m::ValId,
    pub w_kh: plan_m::ValId,
    pub w_ti: plan_m::ValId,
    pub w_cur: plan_m::ValId,
    pub ctrl: plan_m::ValId,
    pub loss_acc: plan_m::ValId,
    pub g_ema: plan_m::ValId,
    pub g_bk: plan_m::ValId,
    pub g_scale: plan_m::ValId,
    pub g_acc: plan_m::ValId,
    pub nll: plan_m::ValId,
    pub embed: plan_m::ValId,
    pub emb_mom: plan_m::ValId,
    pub emb_prec: plan_m::ValId,
    pub emb_acct: plan_m::ValId,
    pub emb_grad: plan_m::ValId,
    pub final_norm: plan_m::ValId,
    pub fn_acc: plan_m::ValId,
    pub short: readout::ShortSlots,
    pub pisa: pisa_m::PisaSlots,
    pub layers: Vec<StreamLayer>,
    pub ridx: Vec<plan_m::ValId>,
}

#[derive(Clone, Copy)]
pub(super) struct StreamDims {
    pub t: u32,
    pub ctx: u32,
    pub wseq: u32,
    pub d: u32,
    pub qh: u32,
    pub kvh: u32,
    pub hd: u32,
    pub kw: u32,
    pub qc: u32,
    pub ht: u32,
    pub kvt: u32,
    pub wkvt: u32,
    pub ffn: u32,
    pub gu: u32,
    pub e: u32,
    pub top_k: u32,
    pub routed: u32,
    pub vocab: u32,
    pub s: u32,
    pub kacz_r: u32,
    pub bs: u32,
    pub sel_k: u32,
    pub attn_scale: f32,
}

pub(super) struct SavedChunk {
    pub x_in0: plan_m::ValId,
    pub ss_a: plan_m::ValId,
    pub xn_a: plan_m::ValId,
    pub y_qkv: plan_m::ValId,
    pub q: plan_m::ValId,
    pub k_win: plan_m::ValId,
    pub v_win: plan_m::ValId,
    pub x_attn: plan_m::ValId,
    pub y_out: plan_m::ValId,
    pub x_mid: plan_m::ValId,
    pub ss_m: plan_m::ValId,
    pub xn_m: plan_m::ValId,
    pub pre_gu: plan_m::ValId,
    pub act_ff: plan_m::ValId,
    pub y_moe: plan_m::ValId,
    pub z_moe: plan_m::ValId,
}

pub(super) fn prox_pair(kind: ProxKind) -> (&'static str, &'static str) {
    match kind {
        ProxKind::Sign => ("prox_fwd_s", "prox_step_s"),
        ProxKind::Relu => ("prox_fwd_r", "prox_step_r"),
        ProxKind::Clamp => ("prox_fwd_c", "prox_step_c"),
    }
}

pub(super) fn check_stream(
    model: &ModelConfig,
    cfg: readout::MhcCfg,
) -> Result<StreamDims, String> {
    let bad = model.d_model == 0
        || model.layers == 0
        || model.q_heads == 0
        || model.kv_heads == 0
        || model.head_dim == 0
        || !model.head_dim.is_multiple_of(2)
        || model.q_heads * model.head_dim != model.d_model
        || model.ffn_width == 0
        || model.chunk_rows == 0
        || model.context < model.chunk_rows
        || !model.context.is_multiple_of(model.chunk_rows);
    if bad {
        return Err(format!("lower_stream invalid ModelConfig: {model:?}"));
    }
    let t = model.chunk_rows;
    let wseq = t
        .checked_mul(2)
        .ok_or_else(|| String::from("stream window 2 * chunk_rows overflow"))?;
    let (qh, kvh, hd) = (model.q_heads, model.kv_heads, model.head_dim);
    let e = model.experts.max(1);
    let top_k = model.top_k.max(1).min(e);
    let (vocab, s) = readout::shortlist_dims(model.head, t)?;
    let tree = model.pisa_tree();
    let bs = pisa_m::chunk_bs(t, tree.block_size);
    let q_blocks = (t / bs).max(1);
    Ok(StreamDims {
        t,
        ctx: model.context,
        wseq,
        d: model.d_model,
        qh,
        kvh,
        hd,
        kw: kvh.saturating_mul(hd),
        qc: (qh + 2 * kvh).saturating_mul(hd),
        ht: qh.saturating_mul(t),
        kvt: kvh.saturating_mul(t),
        wkvt: kvh.saturating_mul(wseq),
        ffn: model.ffn_width,
        gu: model.ffn_width.saturating_mul(2),
        e,
        top_k,
        routed: t.saturating_mul(top_k),
        vocab,
        s,
        kacz_r: cfg.kacz_rows.clamp(1, 32).min(t),
        bs,
        sel_k: tree.sel_leaf.min(q_blocks.saturating_mul(2)).max(1),
        attn_scale: model.yarn.logit_scale(hd) as f32,
    })
}

fn alloc_base(dm: StreamDims) -> Result<(plan_m::PlanBuilder, [plan_m::ValId; 25]), String> {
    let v_t = emit::make_view(&[u64::from(dm.t)], "st_t")?;
    let v_d = emit::make_view(&[u64::from(dm.d)], "st_d")?;
    let v_1 = emit::make_view(&[1], "st_1")?;
    let v_c = emit::make_view(&[target::CTRL_LEN as u64], "st_ctrl")?;
    let v_kw = emit::make_view(&[u64::from(dm.kw)], "st_kw")?;
    let v_wkvt = emit::make_view(&[u64::from(dm.wkvt)], "st_wkvt")?;
    let v_vd = emit::make_view(&[u64::from(dm.vocab), u64::from(dm.d)], "st_vd")?;
    let v_dv = emit::make_view(&[u64::from(dm.d), u64::from(dm.vocab)], "st_dv")?;
    let (b, p1) = emit::pers_many(
        plan_m::PlanBuilder::new("stream_mhc"),
        [
            v_t, v_t, v_t, v_t, v_t, v_t, v_kw, v_kw, v_wkvt, v_wkvt, v_wkvt, v_c, v_1,
        ],
    );
    let (b, p2) = emit::pers_many(
        b,
        [
            v_1, v_1, v_1, v_1, v_t, v_vd, v_vd, v_d, v_dv, v_vd, v_d, v_d,
        ],
    );
    let mut ids = [p1[0]; 25];
    ids[..13].copy_from_slice(&p1);
    ids[13..].copy_from_slice(&p2);
    Ok((b, ids))
}

fn alloc_layer(
    b: plan_m::PlanBuilder,
    dm: StreamDims,
    cfg: readout::MhcCfg,
) -> Result<(plan_m::PlanBuilder, StreamLayer), String> {
    let opt = cfg.opt_spec();
    let use_kacz = matches!(cfg.pull, PullMode::Kacz);
    let kflag = moe_m::KaczFlag::from_flags(use_kacz, use_kacz && cfg.kacz_vel > 0.0);
    let v_d = emit::make_view(&[u64::from(dm.d)], "st_d")?;
    let v_dqc = emit::make_view(&[u64::from(dm.d), u64::from(dm.qc)], "st_dqc")?;
    let v_dd = emit::make_view(&[u64::from(dm.d), u64::from(dm.d)], "st_dd")?;
    let v_cache = emit::make_view(&[u64::from(dm.kw), u64::from(dm.ctx)], "st_kv")?;
    let (b, [attn_norm, an_acc]) = emit::pers_many(b, [v_d, v_d]);
    let (b, qkv) = moe_m::alloc_dense(b, 1, dm.d, dm.qc, false, opt, kflag)?;
    let (b, [qkv_acc]) = emit::pers_many(b, [v_dqc]);
    let (b, out) = moe_m::alloc_dense(b, 1, dm.d, dm.d, true, opt, kflag)?;
    let (b, [out_acc, moe_norm, mn_acc]) = emit::pers_many(b, [v_dd, v_d, v_d]);
    let (b, moe) = moe_m::alloc_moe(b, dm.t, dm.d, dm.ffn, dm.e, dm.top_k, opt)?;
    let v_ggu = emit::make_view(
        &[u64::from(moe.w_gu.in_dim), u64::from(moe.w_gu.out_dim)],
        "st_agu",
    )?;
    let v_gdn = emit::make_view(
        &[u64::from(moe.w_dn.in_dim), u64::from(moe.w_dn.out_dim)],
        "st_adn",
    )?;
    let (b, [gu_acc, dn_acc, k_cache, v_cache, dk_cache, dv_cache]) =
        emit::pers_many(b, [v_ggu, v_gdn, v_cache, v_cache, v_cache, v_cache]);
    Ok((
        b,
        StreamLayer {
            attn_norm,
            an_acc,
            qkv,
            qkv_acc,
            out,
            out_acc,
            moe_norm,
            mn_acc,
            moe,
            gu_acc,
            dn_acc,
            k_cache,
            v_cache,
            dk_cache,
            dv_cache,
        },
    ))
}

pub(super) fn alloc_stream(
    model: &ModelConfig,
    cfg: readout::MhcCfg,
    dm: StreamDims,
) -> Result<(plan_m::PlanBuilder, StreamSlots), String> {
    let (b, ids) = alloc_base(dm)?;
    let (b, short) = readout::alloc_shortlist(b, dm.t, dm.vocab, dm.s)?;
    let (mut b, pisa) =
        pisa_m::alloc_pisa(b, dm.t, dm.d, dm.qh, dm.kvh, dm.hd, dm.bs, dm.sel_k, 2)?;
    let mut ridx = Vec::new();
    if matches!(cfg.pull, PullMode::Kacz) {
        let vr = emit::make_view(&[u64::from(dm.kacz_r)], "st_kr")?;
        for _ in 0..cfg.kacz_iters.max(1) {
            let (nb, ri) = b.persistent(BlockLayout::f32(), vr, plan_m::Sharding::Replicated);
            b = nb;
            ridx.push(ri);
        }
    }
    let mut layers = Vec::with_capacity(model.layers as usize);
    for _ in 0..model.layers {
        let (nb, lyr) = alloc_layer(b, dm, cfg)?;
        b = nb;
        layers.push(lyr);
    }
    Ok((
        b,
        StreamSlots {
            tokens: ids[0],
            chunk_ids: ids[1],
            win_ids: ids[2],
            win_cnt: ids[3],
            id_seq: ids[4],
            one_cnt: ids[5],
            kw_h: ids[6],
            kw_d: ids[7],
            w_kh: ids[8],
            w_ti: ids[9],
            w_cur: ids[10],
            ctrl: ids[11],
            loss_acc: ids[12],
            g_ema: ids[13],
            g_bk: ids[14],
            g_scale: ids[15],
            g_acc: ids[16],
            nll: ids[17],
            embed: ids[18],
            emb_mom: ids[19],
            emb_prec: ids[20],
            emb_acct: ids[21],
            emb_grad: ids[22],
            final_norm: ids[23],
            fn_acc: ids[24],
            short,
            pisa,
            layers,
            ridx,
        },
    ))
}
