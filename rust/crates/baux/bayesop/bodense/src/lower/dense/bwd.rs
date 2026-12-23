use super::super::ad::{self, AdGraph, AdVar};
use super::super::emit;
use super::super::kacz as kacz_m;
use super::super::opt_ops;
use super::super::opt_sub;
use super::super::update as update_m;
use super::block::{AttnTables, NormSlots};
use super::ops as ops_m;
use super::slots as slots_m;
use super::step::{TrainCfg, TrainSlots};
use ::executor::target;
use ::plan::plan::ValId;
use ::uop::uop::DType;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::real::Real;

/// Compile-time static AD graph specialization for dense Transformers.
pub(crate) type DenseAd = AdGraph<emit::LowerCtx, ValId, DensePolicy>;

/// Pluggable pullback policy and mutable lowering state threaded through
/// [`AdGraph::vjp`] for `bodense`.
pub(crate) struct DensePolicy {
    pub t: u32,
    pub d: u32,
    pub v: u32,
    pub r: u32,
    pub cfg: TrainCfg,
    pub tokens: ValId,
    pub ctrl: ValId,
    pub gscale: ValId,
    pub ridx: Vec<ValId>,
    pub attn: Option<AttnTables>,
    pub csr_uniq: ValId,
    pub csr_off: ValId,
    pub csr_cnt: ValId,
    pub csr_rows: ValId,
    pub g_emb: ValId,
    pub acts: Vec<Option<(ValId, ValId, u32)>>,
}

impl DensePolicy {
    pub(crate) fn lin_mode(&self, lin: slots_m::LinSlots) -> Result<ad::LinMode<'_>, String> {
        match self.cfg.pull {
            kacz_m::PullMode::Backprop => Ok(ad::LinMode::Backprop {
                w: lin.w,
                trans_w: true,
            }),
            kacz_m::PullMode::Kacz => {
                let slot = lin.kacz.ok_or_else(|| {
                    String::from("kacz pull requires allocated KaczSlot on every dense linear")
                })?;
                let spec = kacz_m::KaczSpec {
                    rows: self.r,
                    iters: kacz_m::pick_iters(lin.in_dim, self.t, self.r, self.cfg.kacz_iters),
                    spd_steps: self.cfg.spd_steps,
                    ridge: self.cfg.ridge,
                    deflate: self.cfg.deflate,
                    vel: self.cfg.kacz_vel,
                };
                Ok(ad::LinMode::Kacz {
                    slot,
                    spec,
                    ctrl: self.ctrl,
                    gscale: self.gscale,
                    ridx: &self.ridx,
                })
            }
            kacz_m::PullMode::Eki => Err(String::from("nat pull is unsupported on dense arch")),
        }
    }

    pub(crate) fn ro_mode(
        &self,
        embed: ValId,
        ro_kacz: Option<ValId>,
    ) -> Result<ad::LinMode<'_>, String> {
        match self.cfg.pull {
            kacz_m::PullMode::Backprop => Ok(ad::LinMode::Backprop {
                w: embed,
                trans_w: false,
            }),
            kacz_m::PullMode::Kacz => {
                let op = ro_kacz.ok_or_else(|| {
                    String::from("kacz pull requires allocated ro_kacz slot for readout")
                })?;
                let spec = kacz_m::KaczSpec {
                    rows: self.r,
                    iters: kacz_m::pick_iters(self.d, self.t, self.r, self.cfg.kacz_iters),
                    spd_steps: self.cfg.spd_steps,
                    ridge: self.cfg.ridge,
                    deflate: self.cfg.deflate,
                    vel: 0.0,
                };
                Ok(ad::LinMode::Kacz {
                    slot: update_m::KaczSlot { op, vel: None },
                    spec,
                    ctrl: self.ctrl,
                    gscale: self.gscale,
                    ridx: &self.ridx,
                })
            }
            kacz_m::PullMode::Eki => Err(String::from("nat pull is unsupported on dense arch")),
        }
    }
}

/// Emits a forward dense linear GEMM `Y = X @ W` and registers its unified
/// pluggable-policy (`Backprop` / `Kacz`) pullback on [`DenseAd`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn ad_linear(
    ad: &mut DenseAd,
    ctx: emit::LowerCtx,
    x: AdVar,
    w: AdVar,
    lin: slots_m::LinSlots,
    lin_idx: usize,
    t: u32,
    y_tag: &str,
    g_tag: &'static str,
) -> Result<(emit::LowerCtx, AdVar), String> {
    let x_v = ad.val(x);
    let w_v = ad.val(w);
    let (ctx, y_v) = ctx.scratch_mat(t, lin.out_dim, y_tag)?;
    let ctx = ctx.gemm(
        false,
        false,
        1.0,
        1,
        t,
        lin.out_dim,
        lin.in_dim,
        x_v,
        w_v,
        y_v,
    )?;
    let out = ad.custom_one(
        "dense_linear",
        vec![x, w],
        (y_v, [t, lin.out_dim], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dy) = cts[0] else {
                return Ok((c, vec![None, None]));
            };
            let (c, g_w) = c.scratch_mat(lin.in_dim, lin.out_dim, g_tag)?;
            let c = c.gemm(
                true,
                false,
                1.0,
                1,
                lin.in_dim,
                lin.out_dim,
                p.t,
                x_v,
                dy,
                g_w,
            )?;
            let out_view = emit::make_view(&[u64::from(p.t), u64::from(lin.in_dim)], "dx")?;
            let mode = p.lin_mode(lin)?;
            let (c, dx, _) = ad::emit_linpull(
                c,
                mode,
                ad::LinArgs {
                    batch: 1,
                    seq: p.t,
                    in_dim: lin.in_dim,
                    out_dim: lin.out_dim,
                    x_act: x_v,
                    y_act: y_v,
                    dy,
                    x_dt: None,
                    y_dt: None,
                    out_dt: None,
                    out_view,
                },
            )?;
            let (sp_l, sp_r) = lin.cond.spikes();
            p.acts[lin_idx] = if sp_r.is_some() {
                Some((x_v, dy, p.t))
            } else if sp_l.is_some() {
                Some((x_v, x_v, p.t))
            } else {
                None
            };
            Ok((c, vec![Some(dx), Some(g_w)]))
        }),
    );
    Ok((ctx, out))
}

fn attn_fold(
    ctx: emit::LowerCtx,
    at: AttnTables,
    t: u32,
    dk_q: ValId,
    dv_q: ValId,
) -> Result<(emit::LowerCtx, ValId, ValId), String> {
    let Some(fold_id) = at.fold else {
        return Ok((ctx, dk_q, dv_q));
    };
    let (qh, kvh, hd) = (at.q_heads, at.kv_heads, at.head_dim);
    let (kvt, thd) = (kvh * t, t * hd);
    let (ctx, dk_f) = ctx.scratch_mat(kvt, hd, "dkvtd")?;
    let (ctx, dv_f) = ctx.scratch_mat(kvt, hd, "dkvtd")?;
    let ctx = ctx
        .gemm_f32(false, false, 1.0, 1, kvh, thd, qh, fold_id, dk_q, dk_f)?
        .gemm_f32(false, false, 1.0, 1, kvh, thd, qh, fold_id, dv_q, dv_f)?;
    Ok((ctx, dk_f, dv_f))
}

/// Custom VJP pullback for fused RoPE + causal FlashAttention + pack.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_pull(
    ctx: emit::LowerCtx,
    p: &DensePolicy,
    at: AttnTables,
    q: ValId,
    k: ValId,
    v: ValId,
    out_ht: ValId,
    lse_ht: ValId,
    d_attn: ValId,
    qc: u32,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (qh, kvh, hd) = (at.q_heads, at.kv_heads, at.head_dim);
    let (ht, kvt) = (qh * p.t, kvh * p.t);
    let attn_dt = if at.fold.is_none() {
        ops_m::low_attn(p.cfg.gemm_dtype)
    } else {
        None
    };
    let attn_lay = if attn_dt.is_some() {
        BlockLayout::f16()
    } else {
        BlockLayout::f32()
    };
    let v_htd = emit::make_view(&[u64::from(ht), u64::from(hd)], "dhtd")?;
    let (ctx, [d_o, dq, dk_q, dv_q]) = ctx.scratch_n(attn_lay, [v_htd, v_htd, v_htd, v_htd]);
    let (ctx, d_dot) = ctx.scratch_vec(ht, "dht")?;
    let fpull_sp = slots_m::fpull_dt(true, attn_dt, ctx.sched);
    let attn_scale = (1.0 / Real::sqrt(f64::from(hd))) as f32;
    let ctx = ctx
        .run(
            ops_m::unpack_dt(attn_dt),
            vec![("ht", ht), ("t", p.t), ("d", p.d), ("hd", hd)],
            vec![],
            vec![d_attn, at.ht_h, at.ht_t],
            vec![d_o],
        )
        .run(
            slots_m::fdot_dt(attn_dt),
            vec![("ht", ht), ("hd", hd)],
            vec![],
            vec![out_ht, d_o],
            vec![d_dot],
        )
        .run(
            fpull_sp,
            vec![
                ("heads", qh),
                ("kv_heads", qh),
                ("seq_q", p.t),
                ("seq_kv", p.t),
                ("head_dim", hd),
                ("block_size", p.t),
                ("sel_k", 1),
            ],
            vec![attn_scale],
            vec![q, k, v, d_o, p.tokens, lse_ht, d_dot],
            vec![dq, dk_q, dv_q],
        );
    let (ctx, dk_kv, dv_kv) = attn_fold(ctx, at, p.t, dk_q, dv_q)?;
    let (ctx, dqkv) = ctx.scratch_mat(p.t, qc, "dqkv")?;
    let ctx = ctx.run(
        ops_m::join_dt(attn_dt),
        vec![("t", p.t), ("qc", qc), ("ht", ht), ("kvt", kvt), ("hd", hd)],
        vec![],
        vec![
            dq, dk_kv, dv_kv, at.ckind, at.chead, at.cdim, at.cpair, at.cisgn, at.rcos, at.rsin,
        ],
        vec![dqkv],
    );
    Ok((ctx, dqkv))
}

pub(super) struct MatUpd {
    pub lin: slots_m::LinSlots,
    pub grad: ValId,
    pub acts: Option<(ValId, ValId, u32)>,
}

pub(super) struct NormUpd {
    pub norm: NormSlots,
    pub grad: ValId,
}

#[derive(Default)]
pub(super) struct OptQueue {
    pub mats: Vec<MatUpd>,
    pub norms: Vec<NormUpd>,
}

pub(super) struct OptCtx {
    pub d: u32,
    pub v: u32,
    pub cfg: TrainCfg,
    pub opt: update_m::OptSpec,
    pub groups: update_m::GroupSpec,
    pub ctrl: ValId,
    pub gscale: ValId,
}

fn embed_polya(
    ctx: emit::LowerCtx,
    oc: &OptCtx,
    slots: &TrainSlots,
    g_emb: ValId,
) -> Result<emit::LowerCtx, String> {
    let (d, v) = (oc.d, oc.v);
    let (ctx, emb_bp) = ctx.scratch_vec(d, "dim")?;
    let (ctx, [emb_prec1, embed1, emb_mom1]) =
        ctx.linear_n([slots.emb_prec, slots.embed, slots.emb_mom])?;
    Ok(ctx
        .run(
            opt_ops::col_sqema(),
            vec![("n", d), ("m", v)],
            vec![oc.cfg.embed_beta],
            vec![g_emb, slots.emb_prec, oc.gscale],
            vec![emb_bp, emb_prec1],
        )
        .run(
            opt_ops::gated_polya(),
            vec![("m", v), ("n", d)],
            vec![
                oc.cfg.embed_beta,
                oc.cfg.embed_ridge,
                target::CTRL_ELR as f32,
                oc.cfg.emb_decay(),
            ],
            vec![
                slots.embed,
                slots.emb_mom,
                g_emb,
                emb_prec1,
                slots.ctrl,
                oc.gscale,
            ],
            vec![embed1, emb_mom1],
        ))
}

fn embed_poly(
    ctx: emit::LowerCtx,
    oc: &OptCtx,
    slots: &TrainSlots,
    g_emb: ValId,
) -> Result<emit::LowerCtx, String> {
    opt_sub::emit_rowpoly(
        ctx,
        oc.v,
        oc.d,
        oc.cfg.emb_beta(oc.cfg.momentum),
        oc.cfg.emb_decay(),
        slots.embed,
        slots.emb_mom,
        g_emb,
        slots.ctrl,
        oc.gscale,
    )
}

fn embed_tied(
    ctx: emit::LowerCtx,
    oc: &OptCtx,
    slots: &TrainSlots,
    g_emb: ValId,
) -> Result<emit::LowerCtx, String> {
    let (v, d) = (oc.v, oc.d);
    let (ctx, emb_mom1) = ctx.linear(slots.emb_mom)?;
    let (ctx, b_emb) = ctx.scratch_mat(v, d, "embed")?;
    let ctx = ctx.run(
        opt_ops::gated_mom(),
        vec![("m", v), ("n", d)],
        vec![oc.cfg.embed_beta],
        vec![g_emb, slots.emb_mom, oc.gscale],
        vec![emb_mom1, b_emb],
    );
    let (sched, dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (b, bag) = opt_sub::emit_tied(
        b,
        bag,
        v,
        d,
        slots.embed,
        b_emb,
        oc.cfg.tied_cap,
        opt_ops::TIED_RIDGE,
        oc.cfg.emb_decay(),
        slots.ctrl,
        oc.gscale,
    )?;
    Ok(emit::LowerCtx::new(b, bag, casts, sched, dt))
}

pub(super) fn emit_opt(
    mut ctx: emit::LowerCtx,
    oc: &OptCtx,
    slots: &TrainSlots,
    g_emb: ValId,
    queue: OptQueue,
) -> Result<(emit::LowerCtx, u32), String> {
    let opt_val = ctx.b.values().len() as u32;
    let d = oc.d;
    for nu in queue.norms {
        ctx = if let Some(nm) = nu.norm.mom {
            opt_sub::emit_pvec(
                ctx,
                d,
                oc.cfg.nrm_beta(oc.cfg.momentum),
                oc.cfg.norm_decay,
                nu.norm.w,
                nm,
                nu.grad,
                oc.ctrl,
                oc.gscale,
            )?
        } else {
            let (ctx, nw1) = ctx.linear(nu.norm.w)?;
            ctx.run(
                opt_ops::gated_norm(),
                vec![("d", d)],
                vec![],
                vec![nu.norm.w, nu.grad, oc.ctrl, oc.gscale],
                vec![nw1],
            )
        };
    }
    for mu in queue.mats {
        let (sched, dt) = (ctx.sched, ctx.gemm_dt);
        let (b, bag, mut casts) = ctx.into_parts();
        let (b, bag) = update_m::emit_matstep(
            b, bag, &mut casts, sched, mu.lin, oc.opt, mu.grad, mu.acts, oc.ctrl, oc.gscale,
        )?;
        ctx = emit::LowerCtx::new(b, bag, casts, sched, dt);
    }
    ctx = match oc.groups.embed {
        update_m::EmbedKind::RowNorm => embed_poly(ctx, oc, slots, g_emb)?,
        update_m::EmbedKind::TiedLmo => embed_tied(ctx, oc, slots, g_emb)?,
        update_m::EmbedKind::ColScale => embed_polya(ctx, oc, slots, g_emb)?,
        update_m::EmbedKind::Adam => {
            return Err(String::from(
                "embed_opt='adam' is unsupported for dense arch",
            ));
        }
    };
    Ok((ctx, opt_val))
}
