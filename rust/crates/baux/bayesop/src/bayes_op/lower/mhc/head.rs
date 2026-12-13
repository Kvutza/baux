use super::fwd::MhcCtx;
use super::ops as ops_m;
use super::specs as sp;
use crate::lower::{emit, opt_ops, readout as readout_m};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::plan::ValId;
use baux_ir::{belief, ops, uop::DType};
use baux_semantics::arena::BlockLayout;
use baux_semantics::bayes_op::model::HeadKind;

#[derive(Clone, Copy)]
struct RoCfg {
    is_exact: bool,
    s_pad: u32,
    padded: bool,
    ro_chunk: Option<u32>,
    ro_dt: Option<DType>,
    log_bf: Option<DType>,
}

impl RoCfg {
    fn build(mc: &MhcCtx<'_>) -> Self {
        let is_exact = matches!(mc.model.head, HeadKind::ExactSoftmax { .. });
        let s = mc.dm.s;
        let s_pad = if is_exact && s >= 64 && !s.is_multiple_of(64) {
            s.next_multiple_of(64)
        } else {
            s
        };
        let padded = is_exact && s_pad > s;
        let ro_chunk = if is_exact {
            ops_m::exact_chunk(mc.dm.t, s_pad, mc.ro_lim)
        } else {
            None
        };
        let chunk_t = ro_chunk.unwrap_or(mc.dm.t);
        let ro_dt = emit::low_gemm(mc.cfg.gemm_dtype, chunk_t, s_pad, mc.dm.d, 1.0);
        let log_bf = if is_exact {
            emit::low_gemm(ro_dt, chunk_t, s_pad, mc.dm.d, 1.0)
        } else {
            None
        };
        Self {
            is_exact,
            s_pad,
            padded,
            ro_chunk,
            ro_dt,
            log_bf,
        }
    }
}

pub(super) struct HeadOut {
    pub eval_steps: usize,
    pub loss_acc: Option<ValId>,
    pub opt_ctrl: Option<(ValId, ValId, ValId)>,
    pub g_emb_ro: ValId,
    pub norm_acc: Option<ValId>,
    pub dx_cur: ValId,
}

fn ro_embed(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    rc: RoCfg,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    if rc.padded {
        let v_spd = emit::make_view(&[u64::from(rc.s_pad), u64::from(dm.d)], "mc_spd")?;
        let (ctx, se) = ctx.scratch_bf(rc.ro_dt, v_spd);
        let ctx = ctx.run(
            readout_m::pad_rows(rc.ro_dt.unwrap_or(DType::F32)),
            vec![("sp", rc.s_pad), ("d", dm.d), ("v", dm.vocab)],
            vec![],
            vec![sl.embed],
            vec![se],
        );
        Ok((ctx, se))
    } else if rc.is_exact {
        Ok((ctx, sl.embed))
    } else {
        let (ctx, se) = ctx.scratch_mat(dm.s, dm.d, "mc_sd")?;
        let ctx = ctx.run(
            ops::embed_gather(),
            vec![("rows", dm.s), ("dim", dm.d), ("vocab", dm.vocab)],
            vec![],
            vec![sl.embed, sl.short.cand_ids],
            vec![se],
        );
        Ok((ctx, se))
    }
}

fn ro_guard(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    nll1: ValId,
) -> Result<
    (
        emit::LowerCtx,
        usize,
        Option<ValId>,
        Option<(ValId, ValId, ValId)>,
    ),
    String,
> {
    let (dm, sl) = (mc.dm, mc.sl);
    if let Some(sm) = &sl.stream {
        let (ctx, csum) = ctx.scratch_vec(1, "mc_1")?;
        let ctx = ctx.run(
            opt_ops::vec_sum(),
            vec![("n", dm.t)],
            vec![1.0],
            vec![nll1],
            vec![csum],
        );
        let (ctx, lacc1) = ops_m::accum_grad(ctx, sm.loss_acc, csum, sl.ctrl, 1, 1)?;
        let ev = ctx.b.step_count();
        Ok((ctx, ev, Some(lacc1), None))
    } else {
        let ev = ctx.b.step_count();
        let (ctx, loss_sum) = ctx.scratch_vec(1, "mc_1")?;
        let (ctx, [g_ema1, g_bk1, g_scale1, g_acc1]) =
            ctx.linear_n([sl.g_ema, sl.g_bk, sl.g_scale, sl.g_acc])?;
        let ctx = ctx
            .run(
                opt_ops::vec_sum(),
                vec![("n", dm.t)],
                vec![1.0],
                vec![nll1],
                vec![loss_sum],
            )
            .run(
                belief::ctrl_guard("ctrl_guard"),
                vec![],
                vec![
                    1.0 / (dm.t as f32),
                    mc.cfg.guard_beta,
                    mc.cfg.guard_spike,
                    mc.cfg.guard_floor,
                ],
                vec![loss_sum, sl.g_ema, sl.g_bk, sl.g_acc],
                vec![g_ema1, g_bk1, g_scale1, g_acc1],
            );
        if matches!(mc.cfg.mode, opt_ops::OptMode::PolyPolar) {
            Ok((ctx, ev, None, Some((g_scale1, sl.bc1, sl.bc2))))
        } else {
            let (ctx, [bc1_1, bc2_1]) = ctx.linear_n([sl.bc1, sl.bc2])?;
            let ctx = ctx.run(
                readout_m::adam_tick(),
                vec![],
                vec![readout_m::ADAM_B1, readout_m::ADAM_B2],
                vec![sl.bc1, sl.bc2, g_scale1, sl.ctrl],
                vec![bc1_1, bc2_1],
            );
            Ok((ctx, ev, None, Some((g_scale1, bc1_1, bc2_1))))
        }
    }
}

fn ro_logits(
    ctx: emit::LowerCtx,
    rc: RoCfg,
    rows: u32,
    d: u32,
    h_in: ValId,
    sub_emb: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let v_log = emit::make_view(&[u64::from(rows), u64::from(rc.s_pad)], "mc_tsp")?;
    if rc.log_bf.is_some() {
        ctx.gemm_bfdt(
            rc.log_bf, false, true, 1, rows, rc.s_pad, d, h_in, sub_emb, v_log,
        )
    } else {
        let (ctx, lc) = ctx.scratch(BlockLayout::f32(), v_log);
        let ctx = ctx.gemm(false, true, 1.0, 1, rows, rc.s_pad, d, h_in, sub_emb, lc)?;
        Ok((ctx, lc))
    }
}

fn chunk_fwd(
    mut ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    rc: RoCfg,
    c_tok: u32,
    h_fin: ValId,
    sub_emb: ValId,
    nll1: ValId,
) -> Result<(emit::LowerCtx, Vec<(ValId, ValId, ValId)>, Option<ValId>), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let n_ch = dm.t / c_tok;
    let h_dt = mc.dt.h_bf.unwrap_or(DType::F32);
    let v_cd = emit::make_view(&[u64::from(c_tok), u64::from(dm.d)], "mc_cd")?;
    let v_ct = emit::make_view(&[u64::from(c_tok)], "mc_ct")?;
    let lse_dims = if rc.padded {
        vec![("m", c_tok), ("n", rc.s_pad), ("v", dm.vocab)]
    } else {
        vec![("m", c_tok), ("n", rc.s_pad)]
    };
    let mut ch_sv = Vec::with_capacity(n_ch as usize);
    let mut nll_ch = Vec::with_capacity(n_ch as usize);
    let mut last_log = None;
    for ci in 0..n_ch {
        let off = (ci * c_tok) as f32;
        let (nc, h_c) = ctx.scratch_bf(mc.dt.h_bf, v_cd);
        let (nc, [lbl_c, lmax_c, lsum_c, lse_c, nll_c]) =
            nc.scratch_n(BlockLayout::f32(), [v_ct, v_ct, v_ct, v_ct, v_ct]);
        let nc = nc
            .run(
                ops_m::slice_mat(h_dt, h_dt),
                vec![("c", c_tok), ("d", dm.d), ("t", dm.t)],
                vec![off],
                vec![h_fin],
                vec![h_c],
            )
            .run(
                ops_m::slice_mat(DType::U32, DType::F32),
                vec![("c", c_tok), ("d", 1), ("t", dm.t)],
                vec![off],
                vec![sl.short.local_labels],
                vec![lbl_c],
            );
        let (nc, log_c) = ro_logits(nc, rc, c_tok, dm.d, h_c, sub_emb)?;
        let (lm_sp, lr_sp) = sp::lse_specs(rc.padded, rc.log_bf);
        ctx = nc
            .run(lm_sp, lse_dims.clone(), vec![], vec![log_c], vec![lmax_c])
            .run(
                lr_sp,
                lse_dims.clone(),
                vec![],
                vec![log_c, lmax_c],
                vec![lsum_c, lse_c],
            )
            .run(
                sp::nll_spec(true, rc.log_bf),
                vec![("m", c_tok), ("n", rc.s_pad)],
                vec![],
                vec![log_c, lse_c, lbl_c],
                vec![nll_c],
            );
        ch_sv.push((h_c, lbl_c, lse_c));
        nll_ch.push((nll_c, c_tok));
        if ci + 1 == n_ch {
            last_log = Some(log_c);
        }
    }
    let (ctx, _) = ops_m::merge_rows(ctx, 1, nll_ch, Some(nll1))?;
    Ok((ctx, ch_sv, last_log))
}

fn accum_pad(
    ctx: emit::LowerCtx,
    s_pad: u32,
    d: u32,
    g_acc: Option<ValId>,
    g_c: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    if let Some(prev_g) = g_acc {
        let (ctx, sum_g) = ctx.scratch_mat(s_pad, d, "mc_spd")?;
        let ctx = ctx.run(
            ops::axpby(),
            vec![("m", s_pad), ("n", d)],
            vec![1.0, 1.0, 0.0],
            vec![prev_g, g_c],
            vec![sum_g],
        );
        Ok((ctx, sum_g))
    } else {
        Ok((ctx, g_c))
    }
}

fn cut_grad(
    ctx: emit::LowerCtx,
    rc: RoCfg,
    vocab: u32,
    d: u32,
    g_pad: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    if rc.padded {
        let (ctx, g_ro) = ctx.scratch_mat(vocab, d, "mc_vd")?;
        let ctx = ctx.run(
            readout_m::cut_rows(),
            vec![("v", vocab), ("d", d), ("sp", rc.s_pad)],
            vec![],
            vec![g_pad],
            vec![g_ro],
        );
        Ok((ctx, g_ro))
    } else {
        Ok((ctx, g_pad))
    }
}

fn chunk_pull(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    rc: RoCfg,
    c_tok: u32,
    sub_emb: ValId,
    item: (ValId, ValId, ValId),
    log_c: ValId,
) -> Result<(emit::LowerCtx, ValId, ValId), String> {
    let dm = mc.dm;
    let (h_c, lbl_c, lse_c) = item;
    let v_log = emit::make_view(&[u64::from(c_tok), u64::from(rc.s_pad)], "mc_tsp")?;
    let (sd_sp, sd_pad) = sp::smax_spec(rc.padded, rc.ro_dt, rc.log_bf, true);
    let sd_dims = if sd_pad {
        vec![("m", c_tok), ("n", rc.s_pad), ("v", dm.vocab)]
    } else {
        vec![("m", c_tok), ("n", rc.s_pad)]
    };
    let (ctx, del_c) = ctx.scratch_bf(rc.ro_dt, v_log);
    let (ctx, dh_c) = ctx.scratch_mat(c_tok, dm.d, "mc_cd")?;
    let (ctx, g_c) = ctx.scratch_mat(rc.s_pad, dm.d, "mc_spd")?;
    let ctx = ctx
        .run(
            sd_sp,
            sd_dims,
            vec![1.0 / (dm.ctx as f32)],
            vec![log_c, lse_c, lbl_c],
            vec![del_c],
        )
        .gemm(
            false, false, 1.0, 1, c_tok, dm.d, rc.s_pad, del_c, sub_emb, dh_c,
        )?
        .gemm(true, false, 1.0, 1, rc.s_pad, dm.d, c_tok, del_c, h_c, g_c)?;
    Ok((ctx, dh_c, g_c))
}

fn chunk_bwd(
    mut ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    rc: RoCfg,
    c_tok: u32,
    sub_emb: ValId,
    ch_sv: Vec<(ValId, ValId, ValId)>,
    mut last_log: Option<ValId>,
) -> Result<(emit::LowerCtx, ValId, ValId), String> {
    let dm = mc.dm;
    let n_ch = ch_sv.len();
    let mut dh_ch: Vec<Option<ValId>> = vec![None; n_ch];
    let mut g_acc: Option<ValId> = None;
    for ci in (0..n_ch).rev() {
        let item = ch_sv[ci];
        let (nc, log_c) = if ci + 1 == n_ch {
            (ctx, last_log.take().unwrap())
        } else {
            ro_logits(ctx, rc, c_tok, dm.d, item.0, sub_emb)?
        };
        let (nc, dh_c, g_c) = chunk_pull(nc, mc, rc, c_tok, sub_emb, item, log_c)?;
        let (nc, next_g) = accum_pad(nc, rc.s_pad, dm.d, g_acc, g_c)?;
        g_acc = Some(next_g);
        ctx = nc;
        dh_ch[ci] = Some(dh_c);
    }
    let dh_pairs: Vec<(ValId, u32)> = dh_ch.into_iter().map(|v| (v.unwrap(), c_tok)).collect();
    let (ctx, dh_fin) = ops_m::merge_rows(ctx, dm.d, dh_pairs, None)?;
    let (ctx, g_ro) = cut_grad(ctx, rc, dm.vocab, dm.d, g_acc.unwrap())?;
    Ok((ctx, dh_fin, g_ro))
}

fn ro_gradfull(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    rc: RoCfg,
    delta_s: ValId,
    h_fin: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    if rc.padded {
        let (ctx, g_pad) = ctx.scratch_mat(rc.s_pad, dm.d, "mc_spd")?;
        let (ctx, g_ro) = ctx.scratch_mat(dm.vocab, dm.d, "mc_vd")?;
        let ctx = ctx
            .gemm(
                true, false, 1.0, 1, rc.s_pad, dm.d, dm.t, delta_s, h_fin, g_pad,
            )?
            .run(
                readout_m::cut_rows(),
                vec![("v", dm.vocab), ("d", dm.d), ("sp", rc.s_pad)],
                vec![],
                vec![g_pad],
                vec![g_ro],
            );
        Ok((ctx, g_ro))
    } else if rc.is_exact {
        let (ctx, g_ro) = ctx.scratch_mat(dm.vocab, dm.d, "mc_vd")?;
        let ctx = ctx.gemm(true, false, 1.0, 1, dm.s, dm.d, dm.t, delta_s, h_fin, g_ro)?;
        Ok((ctx, g_ro))
    } else {
        let (ctx, g_sub) = ctx.scratch_mat(dm.s, dm.d, "mc_sd")?;
        let (ctx, g_ro) = ctx.scratch_mat(dm.vocab, dm.d, "mc_vd")?;
        let ctx = ctx
            .gemm(true, false, 1.0, 1, dm.s, dm.d, dm.t, delta_s, h_fin, g_sub)?
            .run(
                readout_m::zero_mat(),
                vec![("m", dm.vocab), ("n", dm.d)],
                vec![],
                vec![],
                vec![g_ro],
            )
            .run(
                ops::row_accum(),
                vec![
                    ("width", dm.d),
                    ("vocab", dm.vocab),
                    ("slots", dm.s),
                    ("tokens", dm.s),
                    ("pairs", dm.s),
                ],
                vec![1.0],
                vec![
                    g_ro,
                    sl.short.csr_uniq,
                    g_sub,
                    sl.short.csr_off,
                    sl.short.csr_cnt,
                    sl.short.csr_rows,
                ],
                vec![g_ro],
            );
        Ok((ctx, g_ro))
    }
}

struct RoOut {
    eval_steps: usize,
    loss_acc: Option<ValId>,
    opt_ctrl: Option<(ValId, ValId, ValId)>,
    dh_fin: ValId,
    g_ro: ValId,
}

fn ro_eval(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    rc: RoCfg,
    h_fin: ValId,
    sub_emb: ValId,
    nll1: ValId,
) -> Result<(emit::LowerCtx, ValId, ValId), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let v_t = emit::make_view(&[u64::from(dm.t)], "mc_t")?;
    let v_log = emit::make_view(&[u64::from(dm.t), u64::from(rc.s_pad)], "mc_tsp")?;
    let (ctx, [lmax, lsum, lse]) = ctx.scratch_n(BlockLayout::f32(), [v_t, v_t, v_t]);
    let (ctx, logits_s) = if rc.is_exact {
        ro_logits(ctx, rc, dm.t, dm.d, h_fin, sub_emb)?
    } else {
        let (ctx, [raw_s, ls]) = ctx.scratch_n(BlockLayout::f32(), [v_log, v_log]);
        let ctx = ctx
            .gemm(false, true, 1.0, 1, dm.t, dm.s, dm.d, h_fin, sub_emb, raw_s)?
            .run(
                readout_m::logit_offset(),
                vec![("t", dm.t), ("s", dm.s)],
                vec![],
                vec![raw_s, sl.short.log_q],
                vec![ls],
            );
        (ctx, ls)
    };
    let lse_dims = if rc.padded {
        vec![("m", dm.t), ("n", rc.s_pad), ("v", dm.vocab)]
    } else {
        vec![("m", dm.t), ("n", rc.s_pad)]
    };
    let (lm_sp, lr_sp) = sp::lse_specs(rc.padded, rc.log_bf);
    let ctx = ctx
        .run(lm_sp, lse_dims.clone(), vec![], vec![logits_s], vec![lmax])
        .run(
            lr_sp,
            lse_dims,
            vec![],
            vec![logits_s, lmax],
            vec![lsum, lse],
        )
        .run(
            sp::nll_spec(false, rc.log_bf),
            vec![("m", dm.t), ("n", rc.s_pad)],
            vec![],
            vec![logits_s, lse, sl.short.local_labels],
            vec![nll1],
        );
    Ok((ctx, logits_s, lse))
}

fn ro_full(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    rc: RoCfg,
    h_fin: ValId,
    sub_emb: ValId,
    nll1: ValId,
) -> Result<(emit::LowerCtx, RoOut), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let (ctx, logits_s, lse) = ro_eval(ctx, mc, rc, h_fin, sub_emb, nll1)?;
    let (ctx, eval_steps, loss_acc, opt_ctrl) = ro_guard(ctx, mc, nll1)?;
    let v_log = emit::make_view(&[u64::from(dm.t), u64::from(rc.s_pad)], "mc_tsp")?;
    let (ctx, delta_s) = ctx.scratch_bf(rc.ro_dt, v_log);
    let (ctx, dh_fin) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
    let (sd_sp, sd_pad) = sp::smax_spec(rc.padded, rc.ro_dt, rc.log_bf, false);
    let sd_dims = if sd_pad {
        vec![("m", dm.t), ("n", rc.s_pad), ("v", dm.vocab)]
    } else {
        vec![("m", dm.t), ("n", rc.s_pad)]
    };
    let ctx = ctx
        .run(
            sd_sp,
            sd_dims,
            vec![1.0 / (dm.ctx as f32)],
            vec![logits_s, lse, sl.short.local_labels],
            vec![delta_s],
        )
        .gemm(
            false, false, 1.0, 1, dm.t, dm.d, rc.s_pad, delta_s, sub_emb, dh_fin,
        )?;
    let (ctx, g_ro) = ro_gradfull(ctx, mc, rc, delta_s, h_fin)?;
    Ok((
        ctx,
        RoOut {
            eval_steps,
            loss_acc,
            opt_ctrl,
            dh_fin,
            g_ro,
        },
    ))
}

fn ro_run(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    rc: RoCfg,
    h_fin: ValId,
    sub_emb: ValId,
    nll1: ValId,
) -> Result<(emit::LowerCtx, RoOut), String> {
    if let Some(c_tok) = rc.ro_chunk {
        let (ctx, ch_sv, last_log) = chunk_fwd(ctx, mc, rc, c_tok, h_fin, sub_emb, nll1)?;
        let (ctx, eval_steps, loss_acc, opt_ctrl) = ro_guard(ctx, mc, nll1)?;
        let (ctx, dh_fin, g_ro) = chunk_bwd(ctx, mc, rc, c_tok, sub_emb, ch_sv, last_log)?;
        Ok((
            ctx,
            RoOut {
                eval_steps,
                loss_acc,
                opt_ctrl,
                dh_fin,
                g_ro,
            },
        ))
    } else {
        ro_full(ctx, mc, rc, h_fin, sub_emb, nll1)
    }
}

fn head_nupd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    fn_gw: ValId,
    opt_ctrl: Option<(ValId, ValId, ValId)>,
) -> Result<(emit::LowerCtx, Option<ValId>), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    if let Some(sm) = &sl.stream {
        let (ctx, fa1) = ops_m::accum_grad(ctx, sm.fn_acc, fn_gw, sl.ctrl, dm.d, 1)?;
        return Ok((ctx, Some(fa1)));
    }
    let (g_scale1, bc1_1, bc2_1) = opt_ctrl.unwrap();
    if matches!(mc.cfg.mode, opt_ops::OptMode::PolyPolar) {
        let ctx = crate::lower::opt_sub::emit_pvec(
            ctx,
            dm.d,
            mc.cfg.momentum,
            0.0,
            sl.final_norm,
            sl.fn_mom,
            fn_gw,
            sl.ctrl,
            g_scale1,
        )?;
        return Ok((ctx, None));
    }
    let fn_v = sl.fn_var.ok_or("missing final_norm var")?;
    let (ctx, [fn_w1, fn_mom1, fn_var1]) = ctx.linear_n([sl.final_norm, sl.fn_mom, fn_v])?;
    let ctx = ctx.run(
        readout_m::gated_adam(),
        vec![("m", dm.d), ("n", 1)],
        vec![
            readout_m::ADAM_B1,
            readout_m::ADAM_B2,
            0.5,
            0.0,
            readout_m::ADAM_EPS,
        ],
        vec![
            sl.final_norm,
            sl.fn_mom,
            fn_v,
            fn_gw,
            sl.ctrl,
            g_scale1,
            bc1_1,
            bc2_1,
        ],
        vec![fn_w1, fn_mom1, fn_var1],
    );
    Ok((ctx, None))
}

fn head_norm(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    cur_x: ValId,
    h_fin: ValId,
    dh_fin: ValId,
    f_ss: ValId,
    opt_ctrl: Option<(ValId, ValId, ValId)>,
) -> Result<(emit::LowerCtx, Option<ValId>, ValId), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let inv_d = 1.0 / (dm.d as f32);
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_td")?;
    let (ctx, fn_gw) = ctx.scratch_vec(dm.d, "mc_d")?;
    let (ctx, dx_cur) = if sl.nat.is_some() {
        let c_lam = crate::lower::nat::nat_clam(mc.cfg.ridge);
        crate::lower::nat_chan::emit_chan(
            ctx,
            crate::lower::nat_chan::ChanArgs {
                batch: 1,
                seq: dm.t,
                width: dm.d,
                c_lam,
                x_act: cur_x,
                y_act: h_fin,
                dy: dh_fin,
                b_idx: None,
                x_dt: None,
                y_dt: mc.dt.h_bf,
                dy_dt: None,
                out_dt: None,
            },
            v_td,
        )?
    } else {
        let (ctx, fn_dot) = ctx.scratch_vec(dm.t, "mc_t")?;
        let (ctx, dx) = ctx.scratch(BlockLayout::f32(), v_td);
        let ctx = ctx.run(
            ops::rms_tangent(),
            vec![("m", dm.t), ("n", dm.d)],
            vec![inv_d, readout_m::RMS_EPS],
            vec![cur_x, sl.final_norm, dh_fin, f_ss],
            vec![fn_dot, dx],
        );
        (ctx, dx)
    };
    let ctx = if let Some(parts) = mc.dt.ng_parts {
        let (ctx, fn_part) = ctx.scratch_mat(parts, dm.d, "mc_pd")?;
        ctx.run(
            opt_ops::norm_part(),
            vec![("parts", parts), ("chunk", dm.t / parts), ("d", dm.d)],
            vec![inv_d, readout_m::RMS_EPS],
            vec![cur_x, dh_fin, f_ss],
            vec![fn_part],
        )
        .run(
            opt_ops::norm_sum(),
            vec![("parts", parts), ("d", dm.d)],
            vec![],
            vec![fn_part],
            vec![fn_gw],
        )
    } else {
        ctx.run(
            opt_ops::norm_grad(),
            vec![("d", dm.d), ("t", dm.t)],
            vec![inv_d, readout_m::RMS_EPS],
            vec![cur_x, dh_fin, f_ss],
            vec![fn_gw],
        )
    };
    let (ctx, norm_acc) = head_nupd(ctx, mc, fn_gw, opt_ctrl)?;
    Ok((ctx, norm_acc, dx_cur))
}

pub(super) fn mhc_head(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    cur_x: ValId,
) -> Result<(emit::LowerCtx, HeadOut), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let rc = RoCfg::build(mc);
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_td")?;
    let (ctx, f_ss) = ctx.scratch_vec(dm.t, "mc_t")?;
    let (ctx, h_fin) = ctx.scratch_bf(mc.dt.h_bf, v_td);
    let (ctx, nll1) = ctx.linear(sl.nll)?;
    let ctx = ctx.run(
        sp::rms_dt(mc.dt.h_bf),
        vec![("m", dm.t), ("n", dm.d)],
        vec![1.0 / (dm.d as f32), readout_m::RMS_EPS],
        vec![cur_x, sl.final_norm],
        vec![f_ss, h_fin],
    );
    let (ctx, sub_emb) = ro_embed(ctx, mc, rc)?;
    let (ctx, ro) = ro_run(ctx, mc, rc, h_fin, sub_emb, nll1)?;
    let (ctx, norm_acc, dx_cur) = head_norm(ctx, mc, cur_x, h_fin, ro.dh_fin, f_ss, ro.opt_ctrl)?;
    Ok((
        ctx,
        HeadOut {
            eval_steps: ro.eval_steps,
            loss_acc: ro.loss_acc,
            opt_ctrl: ro.opt_ctrl,
            g_emb_ro: ro.g_ro,
            norm_acc,
            dx_cur,
        },
    ))
}
