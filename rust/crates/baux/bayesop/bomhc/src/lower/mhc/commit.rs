use super::fwd::MhcCtx;
use super::head::HeadOut;
use super::ops as ops_m;
use crate::lower::{emit, mhc_site as site_m, opt_ops, opt_sub, readout as readout_m, update};
use ::belief::belief;
use ::ops::ops;
use ::plan::plan::ValId;
use ::uop::uop::DType;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

fn mat_step(
    ctx: emit::LowerCtx,
    slot: update::MatSlot,
    opt: update::OptSpec,
    grad: ValId,
    act: Option<(ValId, ValId, u32)>,
    ctrl: ValId,
    gscale: ValId,
) -> Result<emit::LowerCtx, String> {
    let (sched, dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, mut casts) = ctx.into_parts();
    let (b, bag) = update::emit_matstep(
        b, bag, &mut casts, sched, slot, opt, grad, act, ctrl, gscale,
    )?;
    Ok(emit::LowerCtx::new(b, bag, casts, sched, dt))
}

fn embed_grad(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    dst_cur: ValId,
    g_emb_ro: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let st_dt = mc.dt.st_bf.unwrap_or(DType::F32);
    let (ctx, dx_in0) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
    let ctx = ctx
        .run(
            site_m::stream_sum(st_dt),
            vec![("t", dm.t), ("d", dm.d), ("d4", dm.d4)],
            vec![],
            vec![dst_cur],
            vec![dx_in0],
        )
        .run(
            ops::row_accum(),
            vec![
                ("width", dm.d),
                ("vocab", dm.vocab),
                ("slots", dm.t),
                ("tokens", dm.t),
                ("pairs", dm.t),
            ],
            vec![1.0],
            vec![
                g_emb_ro,
                sl.tok_csr.uniq,
                dx_in0,
                sl.tok_csr.off,
                sl.tok_csr.cnt,
                sl.tok_csr.rows,
            ],
            vec![g_emb_ro],
        );
    Ok((ctx, g_emb_ro))
}

fn embed_rowpoly(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    g_emb: ValId,
    g_scale1: ValId,
) -> Result<emit::LowerCtx, String> {
    let (dm, sl) = (mc.dm, mc.sl);
    opt_sub::emit_rowpoly(
        ctx,
        dm.vocab,
        dm.d,
        mc.cfg.emb_beta(mc.cfg.momentum),
        mc.cfg.emb_decay(),
        sl.embed,
        sl.emb_mom,
        g_emb,
        sl.ctrl,
        g_scale1,
    )
}

fn embed_tied(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    g_emb: ValId,
    g_scale1: ValId,
) -> Result<emit::LowerCtx, String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let (ctx, emb_mom1) = ctx.linear(sl.emb_mom)?;
    let (ctx, b_emb) = ctx.scratch_mat(dm.vocab, dm.d, "mc_vd")?;
    let ctx = ctx.run(
        opt_ops::gated_mom(),
        vec![("m", dm.vocab), ("n", dm.d)],
        vec![mc.cfg.embed_beta],
        vec![g_emb, sl.emb_mom, g_scale1],
        vec![emb_mom1, b_emb],
    );
    let (sched, dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, casts) = ctx.into_parts();
    let (b, bag) = opt_sub::emit_tied(
        b,
        bag,
        dm.vocab,
        dm.d,
        sl.embed,
        b_emb,
        mc.cfg.tied_cap,
        opt_ops::TIED_RIDGE,
        mc.cfg.emb_decay(),
        sl.ctrl,
        g_scale1,
    )?;
    Ok(emit::LowerCtx::new(b, bag, casts, sched, dt))
}

fn embed_step(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    g_emb: ValId,
    opt_ctrl: (ValId, ValId, ValId),
) -> Result<emit::LowerCtx, String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let (g_scale1, bc1_1, bc2_1) = opt_ctrl;
    match mc.groups.embed {
        update::EmbedKind::RowNorm => embed_rowpoly(ctx, mc, g_emb, g_scale1),
        update::EmbedKind::TiedLmo => embed_tied(ctx, mc, g_emb, g_scale1),
        update::EmbedKind::Adam => {
            let ev = sl.emb_var.ok_or("missing embed var")?;
            let (ctx, [embed1, emb_mom1, emb_var1]) = ctx.linear_n([sl.embed, sl.emb_mom, ev])?;
            Ok(ctx.run(
                readout_m::gated_adam(),
                vec![("m", dm.vocab), ("n", dm.d)],
                vec![
                    mc.cfg.emb_beta(readout_m::ADAM_BM),
                    readout_m::ADAM_BV,
                    1.0,
                    mc.cfg.emb_decay(),
                    readout_m::ADAM_EPS,
                    ::executor::target::CTRL_ELR as f32,
                ],
                vec![
                    sl.embed, sl.emb_mom, ev, g_emb, sl.ctrl, g_scale1, bc1_1, bc2_1,
                ],
                vec![embed1, emb_mom1, emb_var1],
            ))
        }
        update::EmbedKind::ColScale => {
            Err(String::from("embed_opt='polya' is unsupported for mHC4"))
        }
    }
}

fn step_layers(
    mut ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    grads: &[ops_m::LayerGrads],
    opt_ctrl: (ValId, ValId, ValId),
) -> Result<emit::LowerCtx, String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let opt = mc.cfg.opt_spec();
    let exp_opt = mc.cfg.expert_optspec()?;
    let (gscale, bc1, bc2) = opt_ctrl;
    let st = site_m::SiteStep {
        opt,
        norm: mc.groups.norm,
        norm_beta: if matches!(mc.groups.norm, update::NormKind::VecNorm) {
            mc.cfg.nrm_beta(mc.cfg.momentum)
        } else {
            mc.cfg.nrm_beta(readout_m::ADAM_BM)
        },
        norm_decay: mc.cfg.norm_decay,
        ctrl: sl.ctrl,
        gscale,
        bc1,
        bc2,
        t: dm.t,
        d: dm.d,
    };
    for (li, lyr) in sl.layers.iter().enumerate() {
        let lg = &grads[li];
        let moe_sg = lg.moe_sg.ok_or("missing moe site grad")?;
        let attn_sg = lg.attn_sg.ok_or("missing attn site grad")?;
        ctx = site_m::step_site(ctx, lyr.moe_site, moe_sg, st)?;
        ctx = mat_step(
            ctx,
            lyr.shared.w_sdn,
            opt,
            lg.g_sdn.ok_or("missing shared down grad")?,
            lg.sdn_act,
            sl.ctrl,
            gscale,
        )?;
        ctx = mat_step(
            ctx,
            lyr.shared.w_sgu,
            opt,
            lg.g_sgu.ok_or("missing shared gu grad")?,
            lg.sgu_act,
            sl.ctrl,
            gscale,
        )?;
        ctx = mat_step(
            ctx,
            lyr.router,
            opt,
            lg.g_rt.ok_or("missing router grad")?,
            lg.rt_act,
            sl.ctrl,
            gscale,
        )?;
        ctx = mat_step(
            ctx,
            lyr.moe.w_dn,
            exp_opt,
            lg.g_dn.ok_or("missing moe down grad")?,
            None,
            sl.ctrl,
            gscale,
        )?;
        ctx = mat_step(
            ctx,
            lyr.moe.w_gu,
            exp_opt,
            lg.g_gu.ok_or("missing moe gu grad")?,
            None,
            sl.ctrl,
            gscale,
        )?;
        ctx = site_m::step_site(ctx, lyr.attn_site, attn_sg, st)?;
        ctx = mat_step(
            ctx,
            lyr.out,
            opt,
            lg.g_out.ok_or("missing attn out grad")?,
            lg.out_act,
            sl.ctrl,
            gscale,
        )?;
        ctx = mat_step(
            ctx,
            lyr.qkv,
            opt,
            lg.g_qkv.ok_or("missing attn qkv grad")?,
            lg.qkv_act,
            sl.ctrl,
            gscale,
        )?;
    }
    Ok(ctx)
}

fn accum_layers(
    mut ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sm: &ops_m::StreamMhc,
    grads: &[ops_m::LayerGrads],
) -> Result<(emit::LowerCtx, Vec<ops_m::LayerGrads>), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let mut out = Vec::with_capacity(sl.layers.len());
    for (li, lyr) in sl.layers.iter().enumerate() {
        let (lg, la) = (&grads[li], sm.layers[li]);
        let (nc, a_moe) = ops_m::accum_sacc(
            ctx,
            la.moe_site,
            lg.moe_sg.ok_or("missing moe site grad")?,
            sl.ctrl,
            dm.d,
        )?;
        let (nc, a_attn) = ops_m::accum_sacc(
            nc,
            la.attn_site,
            lg.attn_sg.ok_or("missing attn site grad")?,
            sl.ctrl,
            dm.d,
        )?;
        let (nc, a_sdn) = ops_m::accum_grad(
            nc,
            la.sdn,
            lg.g_sdn.ok_or("missing shared down grad")?,
            sl.ctrl,
            dm.ffn,
            dm.d,
        )?;
        let (nc, a_sgu) = ops_m::accum_grad(
            nc,
            la.sgu,
            lg.g_sgu.ok_or("missing shared gu grad")?,
            sl.ctrl,
            dm.d,
            dm.gu,
        )?;
        let (nc, a_rt) = ops_m::accum_grad(
            nc,
            la.router,
            lg.g_rt.ok_or("missing router grad")?,
            sl.ctrl,
            dm.d,
            dm.e,
        )?;
        let (nc, a_dn) = ops_m::accum_grad(
            nc,
            la.dn,
            lg.g_dn.ok_or("missing moe down grad")?,
            sl.ctrl,
            lyr.moe.w_dn.in_dim,
            lyr.moe.w_dn.out_dim,
        )?;
        let (nc, a_gu) = ops_m::accum_grad(
            nc,
            la.gu,
            lg.g_gu.ok_or("missing moe gu grad")?,
            sl.ctrl,
            lyr.moe.w_gu.in_dim,
            lyr.moe.w_gu.out_dim,
        )?;
        let (nc, a_out) = ops_m::accum_grad(
            nc,
            la.out,
            lg.g_out.ok_or("missing attn out grad")?,
            sl.ctrl,
            dm.d,
            dm.d,
        )?;
        let (nc, a_qkv) = ops_m::accum_grad(
            nc,
            la.qkv,
            lg.g_qkv.ok_or("missing attn qkv grad")?,
            sl.ctrl,
            dm.d,
            dm.qc,
        )?;
        ctx = nc;
        out.push(ops_m::LayerGrads {
            attn_sg: Some(a_attn),
            g_qkv: Some(a_qkv),
            qkv_act: lg.qkv_act,
            g_out: Some(a_out),
            out_act: lg.out_act,
            moe_sg: Some(a_moe),
            g_rt: Some(a_rt),
            rt_act: lg.rt_act,
            g_sgu: Some(a_sgu),
            sgu_act: lg.sgu_act,
            g_sdn: Some(a_sdn),
            sdn_act: lg.sdn_act,
            g_gu: Some(a_gu),
            g_dn: Some(a_dn),
        });
    }
    Ok((ctx, out))
}

fn stream_norm(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    norm_acc: ValId,
    g_scale1: ValId,
) -> Result<(emit::LowerCtx, (ValId, ValId, ValId)), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let (ctx, bc1_1, bc2_1) = if mc.groups.needs_adam() {
        let (ctx, [b1, b2]) = ctx.linear_n([sl.bc1, sl.bc2])?;
        let ctx = ctx.run(
            readout_m::adam_tick(),
            vec![],
            vec![readout_m::ADAM_BM, readout_m::ADAM_BV],
            vec![sl.bc1, sl.bc2, g_scale1, sl.ctrl],
            vec![b1, b2],
        );
        (ctx, b1, b2)
    } else {
        (ctx, sl.bc1, sl.bc2)
    };
    if matches!(mc.groups.norm, update::NormKind::VecNorm) {
        let ctx = opt_sub::emit_pvec(
            ctx,
            dm.d,
            mc.cfg.nrm_beta(mc.cfg.momentum),
            mc.cfg.norm_decay,
            sl.final_norm,
            sl.fn_mom,
            norm_acc,
            sl.ctrl,
            g_scale1,
        )?;
        return Ok((ctx, (g_scale1, bc1_1, bc2_1)));
    }
    let fn_v = sl.fn_var.ok_or("missing final_norm var")?;
    let (ctx, [fn_w1, fn_mom1, fn_var1]) = ctx.linear_n([sl.final_norm, sl.fn_mom, fn_v])?;
    let ctx = ctx.run(
        readout_m::gated_adam(),
        vec![("m", dm.d), ("n", 1)],
        vec![
            mc.cfg.nrm_beta(readout_m::ADAM_BM),
            readout_m::ADAM_BV,
            0.5,
            mc.cfg.norm_decay,
            readout_m::ADAM_EPS,
            ::executor::target::CTRL_NLR as f32,
        ],
        vec![
            sl.final_norm,
            sl.fn_mom,
            fn_v,
            norm_acc,
            sl.ctrl,
            g_scale1,
            bc1_1,
            bc2_1,
        ],
        vec![fn_w1, fn_mom1, fn_var1],
    );
    Ok((ctx, (g_scale1, bc1_1, bc2_1)))
}

pub(super) fn mhc_commit(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    head: &HeadOut,
    dst_cur: ValId,
    grads: &[ops_m::LayerGrads],
) -> Result<(emit::LowerCtx, u32, Option<usize>), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    if let Some(sm) = &sl.stream {
        let (ctx, g_emb) = embed_grad(ctx, mc, dst_cur, head.g_emb_ro)?;
        let (ctx, emb_acc1) = ops_m::accum_grad(ctx, sm.emb_acc, g_emb, sl.ctrl, dm.vocab, dm.d)?;
        let (ctx, acc_grads) = accum_layers(ctx, mc, sm, grads)?;
        let bwd_raw = ctx.b.step_count();
        let opt_val = ctx.b.values().len() as u32;
        let loss_acc = head.loss_acc.ok_or("missing stream loss_acc")?;
        let norm_acc = head.norm_acc.ok_or("missing stream norm_acc")?;
        let (ctx, [g_ema1, g_bk1, g_scale1, g_acc1]) =
            ctx.linear_n([sl.g_ema, sl.g_bk, sl.g_scale, sl.g_acc])?;
        let ctx = ctx.run(
            belief::ctrl_guard("ctrl_guard"),
            vec![],
            vec![
                1.0 / (dm.ctx as f32),
                mc.cfg.guard_beta,
                mc.cfg.guard_spike,
                mc.cfg.guard_floor,
            ],
            vec![loss_acc, sl.g_ema, sl.g_bk, sl.g_acc],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
        );
        let (ctx, oc) = stream_norm(ctx, mc, norm_acc, g_scale1)?;
        let ctx = step_layers(ctx, mc, &acc_grads, oc)?;
        let ctx = embed_step(ctx, mc, emb_acc1, oc)?;
        Ok((ctx, opt_val, Some(bwd_raw)))
    } else {
        let oc = head.opt_ctrl.unwrap();
        let opt_val = ctx.b.values().len() as u32;
        let ctx = step_layers(ctx, mc, grads, oc)?;
        let (ctx, g_emb) = embed_grad(ctx, mc, dst_cur, head.g_emb_ro)?;
        let ctx = embed_step(ctx, mc, g_emb, oc)?;
        Ok((ctx, opt_val, None))
    }
}
