use super::ops as ops_m;
use crate::lower::{
    emit, kacz as kacz_m, mhc_site as site_m, nat as nat_m, pisa as pisa_m, readout as readout_m,
    routed as moe_m, update,
};
use ::executor::target;
use ::plan::plan as plan_m;
use alloc::string::String;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::bayes_op::model::{AttnKind, FfnKind, HeadKind, ModelConfig, ResidualKind};

/// Persistent SSA handles exposed by [`lower_mhc`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MhcSlots {
    pub tokens: plan_m::ValId,
    pub ctrl: plan_m::ValId,
    pub g_ema: plan_m::ValId,
    pub g_bk: plan_m::ValId,
    pub g_scale: plan_m::ValId,
    pub g_acc: plan_m::ValId,
    pub bc1: plan_m::ValId,
    pub bc2: plan_m::ValId,
    pub nll: plan_m::ValId,
    pub embed: plan_m::ValId,
    pub emb_mom: plan_m::ValId,
    pub emb_var: Option<plan_m::ValId>,
    pub ro_kacz: Option<plan_m::ValId>,
    pub kacz_gate: Option<plan_m::ValId>,
    pub final_norm: plan_m::ValId,
    pub fn_mom: plan_m::ValId,
    pub fn_var: Option<plan_m::ValId>,
    pub eval_h: Option<plan_m::ValId>,
    pub tok_csr: readout_m::TokCsr,
    pub rtbl: moe_m::RouteTbl,
    pub mtbl: site_m::MhcTbl,
    pub short: readout_m::ShortSlots,
    pub pisa: pisa_m::PisaSlots,
    pub layers: Vec<ops_m::LayerSlots>,
    pub ridx: Vec<plan_m::ValId>,
    pub ridx_exp: Vec<plan_m::ValId>,
    pub ridx_ro: Vec<plan_m::ValId>,
    pub nat: Option<nat_m::NatSlots>,
    pub stream: Option<ops_m::StreamMhc>,
}

#[derive(Clone, Copy)]
pub(super) struct MhcDims {
    pub t: u32,
    pub ctx: u32,
    pub wseq: u32,
    pub d: u32,
    pub d4: u32,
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
    pub pisa_bs: u32,
    pub pisa_selk: u32,
    pub kv_mult: u32,
    pub is_stream: bool,
    pub use_kacz: bool,
    pub attn_scale: f32,
}

pub(super) fn check_mhc(model: &ModelConfig, cfg: readout_m::MhcCfg) -> Result<MhcDims, String> {
    if model.arch.residual
        != (ResidualKind::Mhc {
            streams: 4,
            sinkhorn_iters: 8,
        })
    {
        return Err(format!(
            "bomhc supports only MhcResidual(streams=4, sinkhorn_iters=8), got {:?}",
            model.arch.residual
        ));
    }
    if !matches!(model.arch.ffn, FfnKind::SharedMoe { shared: 1, capacity } if capacity.is_finite() && capacity > 0.0)
    {
        return Err(format!(
            "bomhc supports only SharedMoe(shared=1, capacity_factor>0), got {:?}",
            model.arch.ffn
        ));
    }
    if matches!(model.arch.attn, AttnKind::Causal) {
        return Err("dense CausalAttn requires the bodense lowering, not bomhc".into());
    }
    let visits = model.visits();
    let mut seen = vec![false; model.layers as usize];
    for &visit in &visits {
        let Some(slot) = seen.get_mut(visit) else {
            return Err(format!(
                "layer_order index {visit} exceeds layers {}",
                model.layers
            ));
        };
        *slot = true;
    }
    if let Some(missing) = seen.iter().position(|&present| !present) {
        return Err(format!("layer_order omits layer {missing}"));
    }
    let bad = model.d_model == 0
        || model.layers == 0
        || model.q_heads == 0
        || model.kv_heads == 0
        || model.head_dim == 0
        || !model.head_dim.is_multiple_of(2)
        || model.q_heads * model.head_dim != model.d_model
        || model.ffn_width == 0
        || model.chunk_rows == 0;
    if bad {
        return Err(format!("lower_mhc invalid model::ModelConfig: {model:?}"));
    }
    if !cfg.secant.is_finite() || cfg.secant < 0.0 {
        return Err(format!("lower_mhc invalid secant: {}", cfg.secant));
    }
    let t = model.chunk_rows;
    let is_stream = model.context > t;
    if model.arch.attn.is_quest() && !is_stream {
        return Err("QuestAttn requires chunk_rows < context; select LocalWindowAttn or PisaAttn for single-chunk execution".into());
    }
    let use_kacz = matches!(cfg.pull, kacz_m::PullMode::Kacz);
    if is_stream && !model.context.is_multiple_of(t) {
        return Err(format!(
            "streaming mHC4 context {} not multiple of chunk_rows {t}",
            model.context
        ));
    }
    let ctx = if is_stream { model.context } else { t };
    let wseq = if is_stream {
        t.checked_mul(2)
            .ok_or_else(|| String::from("stream window 2 * chunk_rows overflow"))?
    } else {
        t
    };
    let d = model.d_model;
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let (qh, kvh, hd) = (model.q_heads, model.kv_heads, model.head_dim);
    let e = model.experts.max(1);
    let top_k = model.top_k.max(1).min(e);
    let (vocab, s) = readout_m::shortlist_dims(model.head, t)?;
    let tree = model.pisa_tree();
    let (pisa_bs, pisa_selk, kv_mult) = if is_stream {
        let bs = pisa_m::chunk_bs(t, tree.block_size);
        let q_blocks = (t / bs).max(1);
        (
            bs,
            tree.sel_leaf.min(q_blocks.saturating_mul(2)).max(1),
            2u32,
        )
    } else {
        let pi = pisa_m::local_window(t, tree.block_size, tree.sel_leaf);
        (pi.block_size, pi.sel_k, 1u32)
    };
    Ok(MhcDims {
        t,
        ctx,
        wseq,
        d,
        d4,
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
        pisa_bs,
        pisa_selk,
        kv_mult,
        is_stream,
        use_kacz,
        attn_scale: model.yarn.logit_scale(hd) as f32,
    })
}

fn alloc_layers(
    mut b: plan_m::PlanBuilder,
    model: &ModelConfig,
    cfg: readout_m::MhcCfg,
    groups: update::GroupSpec,
    dm: MhcDims,
) -> Result<(plan_m::PlanBuilder, Vec<ops_m::LayerSlots>), String> {
    let opt = cfg.opt_spec();
    let exp_opt = cfg.expert_optspec()?;
    let kflag = moe_m::KaczFlag::from_flags(dm.use_kacz, dm.use_kacz && cfg.kacz_vel > 0.0);
    let mut layers = Vec::with_capacity(model.layers as usize);
    for _ in 0..model.layers {
        let (nb, attn_site) = site_m::alloc_site(b, dm.d, opt, groups.norm, kflag)?;
        let (nb, qkv) = moe_m::alloc_dense(nb, 1, dm.d, dm.qc, false, opt, kflag)?;
        let (nb, out) = moe_m::alloc_dense(nb, 1, dm.d, dm.d, true, opt, kflag)?;
        let (nb, moe_site) = site_m::alloc_site(nb, dm.d, opt, groups.norm, kflag)?;
        let (nb, router) = moe_m::alloc_dense(nb, 1, dm.d, dm.e, false, opt, kflag)?;
        let (nb, shared) = moe_m::alloc_shared(nb, dm.d, dm.ffn, opt, kflag)?;
        let (nb, moe) = moe_m::alloc_moef(
            nb,
            dm.t,
            dm.d,
            dm.ffn,
            dm.e,
            dm.top_k,
            exp_opt,
            kflag,
            false,
            model.capacity(),
        )?;
        b = nb;
        layers.push(ops_m::LayerSlots {
            attn_site,
            qkv,
            out,
            moe_site,
            router,
            shared,
            moe,
        });
    }
    Ok((b, layers))
}

type KaczAux = (
    plan_m::PlanBuilder,
    Option<plan_m::ValId>,
    Option<plan_m::ValId>,
    Vec<plan_m::ValId>,
    Vec<plan_m::ValId>,
    Vec<plan_m::ValId>,
    Option<u32>,
);

fn alloc_kaux(
    mut b: plan_m::PlanBuilder,
    model: &ModelConfig,
    dm: MhcDims,
    cap: u32,
    cfg: readout_m::MhcCfg,
    ro_lim: u64,
) -> Result<KaczAux, String> {
    let is_exact = matches!(model.head, HeadKind::ExactSoftmax { .. });
    let s_pad = if is_exact && dm.s >= 64 && !dm.s.is_multiple_of(64) {
        dm.s.next_multiple_of(64)
    } else {
        dm.s
    };
    let ro_chunk = if is_exact {
        ops_m::exact_chunk(dm.t, s_pad, ro_lim)
    } else {
        None
    };
    if !dm.use_kacz {
        return Ok((b, None, None, Vec::new(), Vec::new(), Vec::new(), ro_chunk));
    }
    let ro_rows = if is_exact { s_pad } else { dm.vocab };
    let v_ro = emit::make_view(&[u64::from(ro_rows), u64::from(dm.d)], "mc_rkz")?;
    let (nb, ro_kacz) = b.persistent(BlockLayout::f32(), v_ro, plan_m::Sharding::Replicated);
    b = nb;
    let kacz_gate = if dm.is_stream {
        let v1 = emit::make_view(&[1], "mc_kg")?;
        let (nb, kg) = b.persistent(BlockLayout::f32(), v1, plan_m::Sharding::Replicated);
        b = nb;
        Some(kg)
    } else {
        None
    };
    let n_it = cfg.kacz_iters.max(1);
    let vr = emit::make_view(&[u64::from(dm.kacz_r)], "mc_kr")?;
    let mut ridx = Vec::with_capacity(n_it as usize);
    for _ in 0..n_it {
        let (nb, ri) = b.persistent(BlockLayout::f32(), vr, plan_m::Sharding::Replicated);
        b = nb;
        ridx.push(ri);
    }
    let erows = dm.kacz_r.min(cap.max(1));
    let ver = emit::make_view(
        &[u64::from(
            dm.e.checked_mul(erows).ok_or("kacz e*r overflow")?,
        )],
        "mc_ker",
    )?;
    let mut ridx_exp = Vec::with_capacity(n_it as usize);
    for _ in 0..n_it {
        let (nb, ri) = b.persistent(BlockLayout::f32(), ver, plan_m::Sharding::Replicated);
        b = nb;
        ridx_exp.push(ri);
    }
    let mut ridx_ro = Vec::new();
    if let Some(c_tok) = ro_chunk {
        let rrows = dm.kacz_r.min(c_tok.max(1));
        let vrr = emit::make_view(&[u64::from(rrows)], "mc_krr")?;
        for _ in 0..n_it {
            let (nb, ri) = b.persistent(BlockLayout::f32(), vrr, plan_m::Sharding::Replicated);
            b = nb;
            ridx_ro.push(ri);
        }
    }
    Ok((
        b,
        Some(ro_kacz),
        kacz_gate,
        ridx,
        ridx_exp,
        ridx_ro,
        ro_chunk,
    ))
}

fn alloc_smopt(
    b: plan_m::PlanBuilder,
    dm: MhcDims,
    pisa: pisa_m::PisaSlots,
    visits_len: usize,
    layers: &[ops_m::LayerSlots],
) -> Result<(plan_m::PlanBuilder, Option<ops_m::StreamMhc>), String> {
    if !dm.is_stream {
        return Ok((b, None));
    }
    let dims = [
        dm.t,
        dm.ctx,
        dm.d,
        dm.qh,
        dm.kvh,
        dm.hd,
        pisa.q_blocks,
        pisa.block_size,
        dm.vocab,
    ];
    let (b, sm) = ops_m::alloc_stream(b, dims, visits_len, layers)?;
    Ok((b, Some(sm)))
}

fn alloc_natopt(
    b: plan_m::PlanBuilder,
    dm: MhcDims,
    cap: u32,
    cfg: readout_m::MhcCfg,
) -> Result<(plan_m::PlanBuilder, Option<nat_m::NatSlots>), String> {
    if !matches!(cfg.pull, kacz_m::PullMode::Eki) {
        return Ok((b, None));
    }
    let (r_blk, k_tok, k_exp) = nat_m::nat_dims(dm.t, cap, cfg.kacz_rows, cfg.kacz_iters);
    let (b, ns) = nat_m::alloc_nat(b, dm.e, cap, r_blk, k_tok, k_exp)?;
    Ok((b, Some(ns)))
}

fn alloc_core(dm: MhcDims) -> Result<(plan_m::PlanBuilder, [plan_m::ValId; 13]), String> {
    let v_t = emit::make_view(&[u64::from(dm.t)], "mc_t")?;
    let v_d = emit::make_view(&[u64::from(dm.d)], "mc_d")?;
    let v_1 = emit::make_view(&[1], "mc_1")?;
    let v_c = emit::make_view(&[target::CTRL_LEN as u64], "mc_ctrl")?;
    let v_vd = emit::make_view(&[u64::from(dm.vocab), u64::from(dm.d)], "mc_vd")?;
    let b0 = plan_m::PlanBuilder::new("mhc_train").reuse_delay(128, 4 * 1024 * 1024);
    Ok(emit::pers_many(
        b0,
        [
            v_t, v_c, v_1, v_1, v_1, v_1, v_1, v_1, v_t, v_vd, v_vd, v_d, v_d,
        ],
    ))
}

fn alloc_embopt(
    b: plan_m::PlanBuilder,
    dm: MhcDims,
    groups: update::GroupSpec,
    is_exact: bool,
) -> Result<
    (
        plan_m::PlanBuilder,
        Option<plan_m::ValId>,
        Option<plan_m::ValId>,
        Option<plan_m::ValId>,
    ),
    String,
> {
    let (b, emb_var) = if matches!(groups.embed, update::EmbedKind::Adam) {
        let v_vd = emit::make_view(&[u64::from(dm.vocab), u64::from(dm.d)], "mc_vd")?;
        let (nb, ev) = b.persistent(BlockLayout::f32(), v_vd, plan_m::Sharding::Replicated);
        (nb, Some(ev))
    } else {
        (b, None)
    };
    let (b, fn_var) = if matches!(groups.norm, update::NormKind::Adam) {
        let v_d = emit::make_view(&[u64::from(dm.d)], "mc_d")?;
        let (nb, fv) = b.persistent(BlockLayout::f32(), v_d, plan_m::Sharding::Replicated);
        (nb, Some(fv))
    } else {
        (b, None)
    };
    let (b, eval_h) = if is_exact {
        (b, None)
    } else {
        let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_eh")?;
        let (nb, eh) = b.persistent(BlockLayout::f32(), v_td, plan_m::Sharding::Replicated);
        (nb, Some(eh))
    };
    Ok((b, emb_var, fn_var, eval_h))
}

pub(super) fn alloc_mhc(
    model: &ModelConfig,
    cfg: readout_m::MhcCfg,
    groups: update::GroupSpec,
    dm: MhcDims,
    visits_len: usize,
    ro_lim: u64,
) -> Result<(plan_m::PlanBuilder, MhcSlots, Option<u32>), String> {
    let (b, ids) = alloc_core(dm)?;
    let (b, emb_var, fn_var, eval_h) = alloc_embopt(b, dm, groups, model.head.is_exact())?;
    let (b, tok_csr) = readout_m::alloc_tokcsr(b, dm.t)?;
    let (b, rtbl) = moe_m::alloc_rtblf(b, dm.t, dm.e, dm.top_k, model.capacity())?;
    let (b, mtbl) = site_m::alloc_mtbl(b, dm.t, dm.d)?;
    let (b, short) = readout_m::alloc_shortlist(b, dm.t, dm.vocab, dm.s)?;
    let (b, pisa) = pisa_m::alloc_pisa(
        b,
        dm.t,
        dm.d,
        dm.qh,
        dm.kvh,
        dm.hd,
        dm.pisa_bs,
        dm.pisa_selk,
        dm.kv_mult,
        model.arch.attn.is_pisa(),
    )?;
    let (b, ro_kacz, kacz_gate, ridx, ridx_exp, ridx_ro, ro_chunk) =
        alloc_kaux(b, model, dm, rtbl.cap, cfg, ro_lim)?;
    let (b, nat) = alloc_natopt(b, dm, rtbl.cap, cfg)?;
    let (b, layers) = alloc_layers(b, model, cfg, groups, dm)?;
    let (b, stream) = alloc_smopt(b, dm, pisa, visits_len, &layers)?;
    Ok((
        b,
        MhcSlots {
            tokens: ids[0],
            ctrl: ids[1],
            g_ema: ids[2],
            g_bk: ids[3],
            g_scale: ids[4],
            g_acc: ids[5],
            bc1: ids[6],
            bc2: ids[7],
            nll: ids[8],
            embed: ids[9],
            emb_mom: ids[10],
            emb_var,
            ro_kacz,
            kacz_gate,
            final_norm: ids[11],
            fn_mom: ids[12],
            fn_var,
            eval_h,
            tok_csr,
            rtbl,
            mtbl,
            short,
            pisa,
            layers,
            ridx,
            ridx_exp,
            ridx_ro,
            nat,
            stream,
        },
        ro_chunk,
    ))
}
