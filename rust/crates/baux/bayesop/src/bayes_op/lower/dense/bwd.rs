use super::super::emit;
use super::super::kacz as kacz_m;
use super::super::opt_ops;
use super::super::opt_sub;
use super::super::update as update_m;
use super::block::{AttnSaved, AttnTables, MlpSaved, NormSlots};
use super::ops as ops_m;
use super::slots as slots_m;
use super::step::{TrainCfg, TrainSlots};
use alloc::string::String;
use alloc::vec;
use baux_ir::ops;
use baux_ir::plan::ValId;
use baux_ir::target;
use baux_semantics::arena::BlockLayout;
use baux_semantics::real::Real;

pub(super) struct TrainCtx<'a> {
    pub t: u32,
    pub d: u32,
    pub v: u32,
    pub r: u32,
    pub cfg: TrainCfg,
    pub opt: update_m::OptSpec,
    pub tokens: ValId,
    pub ctrl: ValId,
    pub gscale: ValId,
    pub ridx: &'a [ValId],
    pub attn: Option<AttnTables>,
    pub norms: &'a [NormSlots],
    pub linears: &'a [slots_m::LinSlots],
}

pub(super) fn norm_bwd(
    ctx: emit::LowerCtx,
    tc: &TrainCtx<'_>,
    x_in: ValId,
    norm: NormSlots,
    dx_in: ValId,
    ss: ValId,
    res_dx: Option<ValId>,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (t, d) = (tc.t, tc.d);
    let inv_d = 1.0 / (d as f32);
    let (ctx, ndot) = ctx.scratch_vec(t, "seq")?;
    let (ctx, dm) = ctx.scratch_mat(t, d, "td")?;
    let (ctx, ngw) = ctx.scratch_vec(d, "dim")?;
    let ctx = ctx
        .run(
            ops::rms_tangent(),
            vec![("m", t), ("n", d)],
            vec![inv_d, ops_m::RMS_EPS],
            vec![x_in, norm.w, dx_in, ss],
            vec![ndot, dm],
        )
        .run(
            opt_ops::norm_grad(),
            vec![("d", d), ("t", t)],
            vec![inv_d, ops_m::RMS_EPS],
            vec![x_in, dx_in, ss],
            vec![ngw],
        );
    let ctx = if let Some(nm) = norm.mom {
        opt_sub::emit_pvec(
            ctx,
            d,
            tc.cfg.momentum,
            0.0,
            norm.w,
            nm,
            ngw,
            tc.ctrl,
            tc.gscale,
        )?
    } else {
        let (ctx, nw1) = ctx.linear(norm.w)?;
        ctx.run(
            opt_ops::gated_norm(),
            vec![("d", d)],
            vec![],
            vec![norm.w, ngw, tc.ctrl, tc.gscale],
            vec![nw1],
        )
    };
    if let Some(prev) = res_dx {
        let (ctx, dx_nxt) = ctx.scratch_mat(t, d, "td")?;
        let ctx = ctx.run(
            ops::axpby(),
            vec![("m", t), ("n", d)],
            vec![1.0, 1.0, 0.0],
            vec![prev, dm],
            vec![dx_nxt],
        );
        Ok((ctx, dx_nxt))
    } else {
        Ok((ctx, dm))
    }
}

fn lin_pull(
    ctx: emit::LowerCtx,
    tc: &TrainCtx<'_>,
    lin: slots_m::LinSlots,
    x_act: ValId,
    y_act: ValId,
    dy: ValId,
    tag: &str,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (ctx, g_w) = ctx.scratch_mat(lin.in_dim, lin.out_dim, tag)?;
    let ctx = ctx.gemm(
        true,
        false,
        1.0,
        1,
        lin.in_dim,
        lin.out_dim,
        tc.t,
        x_act,
        dy,
        g_w,
    )?;
    let kz = lin.kacz.ok_or("missing kacz slot for linear")?;
    let ks = kacz_m::KaczSpec {
        rows: tc.r,
        iters: kacz_m::pick_iters(lin.in_dim, tc.t, tc.r, tc.cfg.kacz_iters),
        spd_steps: tc.cfg.spd_steps,
        ridge: tc.cfg.ridge,
        deflate: tc.cfg.deflate,
        vel: tc.cfg.kacz_vel,
    };
    let (sched, dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, mut casts) = ctx.into_parts();
    let (b, bag, dx, _) = kacz_m::emit_kacz(
        b,
        bag,
        &mut casts,
        sched,
        dt,
        kacz_m::KaczArgs {
            seq: tc.t,
            in_dim: lin.in_dim,
            out_dim: lin.out_dim,
            spec: ks,
            x_act,
            y_act,
            dy,
            slot: kz,
            ctrl: tc.ctrl,
            gscale: tc.gscale,
        },
        tc.ridx,
    )?;
    let (b, bag) = update_m::emit_matstep(
        b,
        bag,
        &mut casts,
        sched,
        lin,
        tc.opt,
        g_w,
        Some((x_act, dy, tc.t)),
        tc.ctrl,
        tc.gscale,
    )?;
    Ok((emit::LowerCtx::new(b, bag, casts, sched, dt), dx))
}

pub(super) fn mlp_bwd(
    ctx: emit::LowerCtx,
    tc: &TrainCtx<'_>,
    blk: MlpSaved,
    dx_cur: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let l_dn = tc.linears[blk.dn_idx];
    let l_gu = tc.linears[blk.gu_idx];
    let nm = tc.norms[blk.norm_idx];
    let gu = l_gu.out_dim;
    let (ctx, d_act) = lin_pull(ctx, tc, l_dn, blk.x_act, blk.y_dn, dx_cur, "gdn")?;
    let (ctx, d_gu) = ctx.scratch_mat(tc.t, gu, "d_gu")?;
    let ctx = ctx.run(
        ops_m::swiglu_pull(),
        vec![("t", tc.t), ("ff", blk.ff_dim), ("gu", gu)],
        vec![tc.cfg.gh_sigma],
        vec![blk.pre_gu, d_act],
        vec![d_gu],
    );
    let (ctx, dx_n) = lin_pull(ctx, tc, l_gu, blk.x_norm, blk.pre_gu, d_gu, "ggu")?;
    norm_bwd(ctx, tc, blk.x_in, nm, dx_n, blk.ss, Some(dx_cur))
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

fn attn_pull(
    ctx: emit::LowerCtx,
    tc: &TrainCtx<'_>,
    at: AttnTables,
    blk: &AttnSaved,
    d_attn: ValId,
    qc: u32,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (qh, kvh, hd) = (at.q_heads, at.kv_heads, at.head_dim);
    let (ht, kvt) = (qh * tc.t, kvh * tc.t);
    let attn_dt = if at.fold.is_none() {
        ops_m::low_attn(tc.cfg.gemm_dtype)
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
            vec![("ht", ht), ("t", tc.t), ("d", tc.d), ("hd", hd)],
            vec![],
            vec![d_attn, at.ht_h, at.ht_t],
            vec![d_o],
        )
        .run(
            slots_m::fdot_dt(attn_dt),
            vec![("ht", ht), ("hd", hd)],
            vec![],
            vec![blk.out_ht, d_o],
            vec![d_dot],
        )
        .run(
            fpull_sp,
            vec![
                ("heads", qh),
                ("kv_heads", qh),
                ("seq_q", tc.t),
                ("seq_kv", tc.t),
                ("head_dim", hd),
                ("block_size", tc.t),
                ("sel_k", 1),
            ],
            vec![attn_scale],
            vec![blk.q, blk.k, blk.v, d_o, tc.tokens, blk.lse_ht, d_dot],
            vec![dq, dk_q, dv_q],
        );
    let (ctx, dk_kv, dv_kv) = attn_fold(ctx, at, tc.t, dk_q, dv_q)?;
    let (ctx, dqkv) = ctx.scratch_mat(tc.t, qc, "dqkv")?;
    let ctx = ctx.run(
        ops_m::join_dt(attn_dt),
        vec![
            ("t", tc.t),
            ("qc", qc),
            ("ht", ht),
            ("kvt", kvt),
            ("hd", hd),
        ],
        vec![],
        vec![
            dq, dk_kv, dv_kv, at.ckind, at.chead, at.cdim, at.cpair, at.cisgn, at.rcos, at.rsin,
        ],
        vec![dqkv],
    );
    Ok((ctx, dqkv))
}

pub(super) fn attn_bwd(
    ctx: emit::LowerCtx,
    tc: &TrainCtx<'_>,
    blk: AttnSaved,
    dx_cur: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let at = tc.attn.ok_or("missing AttnTables")?;
    let l_out = tc.linears[blk.out_idx];
    let l_qkv = tc.linears[blk.qkv_idx];
    let nm = tc.norms[blk.norm_idx];
    let (ctx, d_attn) = lin_pull(ctx, tc, l_out, blk.x_attn, blk.y_out, dx_cur, "gout")?;
    let (ctx, dqkv) = attn_pull(ctx, tc, at, &blk, d_attn, l_qkv.out_dim)?;
    let (ctx, dx_n) = lin_pull(ctx, tc, l_qkv, blk.x_norm, blk.y_qkv, dqkv, "gqkv")?;
    norm_bwd(ctx, tc, blk.x_in, nm, dx_n, blk.ss, Some(dx_cur))
}

fn embed_polya(
    ctx: emit::LowerCtx,
    tc: &TrainCtx<'_>,
    slots: &TrainSlots,
    g_emb: ValId,
) -> Result<emit::LowerCtx, String> {
    let (d, v) = (tc.d, tc.v);
    let (ctx, emb_bp) = ctx.scratch_vec(d, "dim")?;
    let (ctx, [emb_prec1, embed1, emb_mom1]) =
        ctx.linear_n([slots.emb_prec, slots.embed, slots.emb_mom])?;
    Ok(ctx
        .run(
            opt_ops::col_sqema(),
            vec![("n", d), ("m", v)],
            vec![tc.cfg.embed_beta],
            vec![g_emb, slots.emb_prec, tc.gscale],
            vec![emb_bp, emb_prec1],
        )
        .run(
            opt_ops::gated_polya(),
            vec![("m", v), ("n", d)],
            vec![
                tc.cfg.embed_beta,
                tc.cfg.embed_ridge,
                target::CTRL_ELR as f32,
                tc.cfg.decay,
            ],
            vec![
                slots.embed,
                slots.emb_mom,
                g_emb,
                emb_prec1,
                slots.ctrl,
                tc.gscale,
            ],
            vec![embed1, emb_mom1],
        ))
}

fn embed_poly(
    ctx: emit::LowerCtx,
    tc: &TrainCtx<'_>,
    slots: &TrainSlots,
    g_emb: ValId,
) -> Result<emit::LowerCtx, String> {
    opt_sub::emit_rowpoly(
        ctx,
        tc.v,
        tc.d,
        tc.cfg.momentum,
        tc.cfg.decay,
        slots.embed,
        slots.emb_mom,
        g_emb,
        slots.ctrl,
        tc.gscale,
    )
}

fn embed_tied(
    ctx: emit::LowerCtx,
    tc: &TrainCtx<'_>,
    slots: &TrainSlots,
    g_emb: ValId,
) -> Result<emit::LowerCtx, String> {
    let (v, d) = (tc.v, tc.d);
    let (ctx, emb_mom1) = ctx.linear(slots.emb_mom)?;
    let (ctx, b_emb) = ctx.scratch_mat(v, d, "embed")?;
    let ctx = ctx.run(
        opt_ops::gated_mom(),
        vec![("m", v), ("n", d)],
        vec![tc.cfg.embed_beta],
        vec![g_emb, slots.emb_mom, tc.gscale],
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
        tc.cfg.tied_cap,
        opt_ops::TIED_RIDGE,
        tc.cfg.decay,
        slots.ctrl,
        tc.gscale,
    )?;
    Ok(emit::LowerCtx::new(b, bag, casts, sched, dt))
}

pub(super) fn embed_upd(
    ctx: emit::LowerCtx,
    tc: &TrainCtx<'_>,
    slots: &TrainSlots,
    g_emb_t: ValId,
    dx_cur: ValId,
) -> Result<emit::LowerCtx, String> {
    let (t, d, v) = (tc.t, tc.d, tc.v);
    let (ctx, g_emb) = ctx.scratch_mat(v, d, "embed")?;
    let ctx = ctx
        .run(
            ops::lbl_accum(),
            vec![
                ("width", d),
                ("vocab", v),
                ("slots", t),
                ("tokens", t),
                ("pairs", t),
            ],
            vec![1.0],
            vec![
                g_emb_t,
                slots.csr_uniq,
                dx_cur,
                slots.csr_off,
                slots.csr_cnt,
                slots.csr_rows,
            ],
            vec![g_emb_t],
        )
        .run(
            emit::mat_flip(),
            vec![("n", v), ("m", d)],
            vec![],
            vec![g_emb_t],
            vec![g_emb],
        );
    if matches!(tc.cfg.mode, opt_ops::OptMode::PolyPolar) && tc.cfg.tied_cap == 0.0 {
        embed_poly(ctx, tc, slots, g_emb)
    } else if tc.cfg.tied_cap > 0.0 {
        embed_tied(ctx, tc, slots, g_emb)
    } else {
        embed_polya(ctx, tc, slots, g_emb)
    }
}
