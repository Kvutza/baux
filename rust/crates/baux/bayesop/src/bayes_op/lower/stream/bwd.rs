use super::fwd::{HeadFwd, rg_sched};
use super::layout::{SavedChunk, StreamDims, StreamLayer, StreamSlots, prox_pair};
use crate::lower::{
    dense, emit, kacz as kacz_m, moe_ops, opt_ops, pisa as pisa_m, readout, routed as moe_m, update,
};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::plan::ValId;
use baux_ir::target;
use baux_ir::{belief, ops};
use baux_semantics::arena::BlockLayout;

pub(super) struct BwdCtx<'a> {
    pub dm: StreamDims,
    pub cfg: readout::MhcCfg,
    pub opt: update::OptSpec,
    pub sl: &'a StreamSlots,
    pub gscale: ValId,
}

fn norm_step(
    ctx: emit::LowerCtx,
    bc: &BwdCtx<'_>,
    x_in: ValId,
    norm_w: ValId,
    acc: ValId,
    dx_in: ValId,
    ss: ValId,
    res_dx: Option<ValId>,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (t, d) = (bc.dm.t, bc.dm.d);
    let inv_d = 1.0 / (d as f32);
    let (ctx, dot) = ctx.scratch_vec(t, "st_t")?;
    let (ctx, dm) = ctx.scratch_mat(t, d, "st_td")?;
    let (ctx, gw) = ctx.scratch_vec(d, "st_d")?;
    let (ctx, [acc1, w1]) = ctx.linear_n([acc, norm_w])?;
    let ctx = ctx
        .run(
            ops::rms_tangent(),
            vec![("m", t), ("n", d)],
            vec![inv_d, readout::RMS_EPS],
            vec![x_in, norm_w, dx_in, ss],
            vec![dot, dm],
        )
        .run(
            opt_ops::norm_grad(),
            vec![("d", d), ("t", t)],
            vec![inv_d, readout::RMS_EPS],
            vec![x_in, dx_in, ss],
            vec![gw],
        )
        .run(
            pisa_m::grad_accum(),
            vec![("m", d), ("n", 1)],
            vec![],
            vec![acc, gw, bc.sl.ctrl],
            vec![acc1],
        )
        .run(
            opt_ops::gated_norm(),
            vec![("d", d)],
            vec![],
            vec![norm_w, acc1, bc.sl.ctrl, bc.gscale],
            vec![w1],
        );
    if let Some(prev) = res_dx {
        let (ctx, dx_nxt) = ctx.scratch_mat(t, d, "st_td")?;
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

fn head_emb(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    cfg: readout::MhcCfg,
    sl: &StreamSlots,
    g_sub: ValId,
    g_scale1: ValId,
) -> Result<emit::LowerCtx, String> {
    let (ctx, emb_acct1) = ctx.linear(sl.emb_acct)?;
    let (ctx, [emb_acct2, emb_grad1, emb_prec1, embed1, emb_mom1]) =
        ctx.linear_n([emb_acct1, sl.emb_grad, sl.emb_prec, sl.embed, sl.emb_mom])?;
    let (ctx, emb_bp) = ctx.scratch_vec(dm.d, "st_d")?;
    Ok(ctx
        .run(
            pisa_m::scale_mat(),
            vec![("m", dm.d), ("n", dm.vocab)],
            vec![],
            vec![sl.emb_acct, sl.ctrl],
            vec![emb_acct1],
        )
        .run(
            ops::lbl_accum(),
            vec![
                ("width", dm.d),
                ("vocab", dm.vocab),
                ("slots", dm.s),
                ("tokens", dm.s),
                ("pairs", dm.s),
            ],
            vec![1.0],
            vec![
                emb_acct1,
                sl.short.csr_uniq,
                g_sub,
                sl.short.csr_off,
                sl.short.csr_cnt,
                sl.short.csr_rows,
            ],
            vec![emb_acct2],
        )
        .run(
            emit::mat_flip(),
            vec![("n", dm.vocab), ("m", dm.d)],
            vec![],
            vec![emb_acct2],
            vec![emb_grad1],
        )
        .run(
            opt_ops::col_sqema(),
            vec![("n", dm.d), ("m", dm.vocab)],
            vec![cfg.embed_beta],
            vec![emb_grad1, sl.emb_prec, g_scale1],
            vec![emb_bp, emb_prec1],
        )
        .run(
            opt_ops::gated_polya(),
            vec![("m", dm.vocab), ("n", dm.d)],
            vec![
                cfg.embed_beta,
                cfg.embed_ridge,
                target::CTRL_ELR as f32,
                cfg.decay,
            ],
            vec![
                sl.embed, sl.emb_mom, emb_grad1, emb_prec1, sl.ctrl, g_scale1,
            ],
            vec![embed1, emb_mom1],
        ))
}

fn head_bwd(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    cfg: readout::MhcCfg,
    sl: &StreamSlots,
    head: &HeadFwd,
) -> Result<(emit::LowerCtx, ValId, ValId), String> {
    let inv_ctx = 1.0 / (dm.ctx as f32);
    let (ctx, [g_ema1, g_bk1, g_scale1, g_acc1]) =
        ctx.linear_n([sl.g_ema, sl.g_bk, sl.g_scale, sl.g_acc])?;
    let (ctx, delta_s) = ctx.scratch_mat(dm.t, dm.s, "st_ts")?;
    let (ctx, dh_fin) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let (ctx, g_sub) = ctx.scratch_mat(dm.s, dm.d, "st_sd")?;
    let ctx = ctx
        .run(
            pisa_m::stream_guard(),
            vec![],
            vec![inv_ctx, cfg.guard_beta, cfg.guard_spike, cfg.guard_floor],
            vec![head.loss_acc1, sl.g_ema, sl.g_bk, sl.g_acc, sl.ctrl],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
        )
        .run(
            ops::softmax_delta(),
            vec![("m", dm.t), ("n", dm.s)],
            vec![inv_ctx],
            vec![head.logits_s, head.lse, sl.short.local_labels],
            vec![delta_s],
        )
        .gemm_raw(
            false,
            false,
            1,
            dm.t,
            dm.d,
            dm.s,
            delta_s,
            head.sub_emb,
            dh_fin,
        )
        .gemm_raw(true, false, 1, dm.s, dm.d, dm.t, delta_s, head.h_fin, g_sub);
    let ctx = head_emb(ctx, dm, cfg, sl, g_sub, g_scale1)?;
    Ok((ctx, dh_fin, g_scale1))
}

fn prox_bwd(
    ctx: emit::LowerCtx,
    bc: &BwdCtx<'_>,
    sv: &SavedChunk,
    dx_cur: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let Some(kind) = bc.cfg.prox else {
        return Ok((ctx, dx_cur));
    };
    let (t, d) = (bc.dm.t, bc.dm.d);
    let (_, bnm) = prox_pair(kind);
    let tau = bc.cfg.prox_tau.max(1.0e-3);
    let gp = bc.cfg.prox_gp.max(1.0e-3);
    let gm = bc.cfg.prox_gamma.max(1.0e-4);
    let v_td = emit::make_view(&[u64::from(t), u64::from(d)], "st_td")?;
    let (ctx, [z_star, y_star, move_y, dy_m]) =
        ctx.scratch_n(BlockLayout::f32(), [v_td, v_td, v_td, v_td]);
    let ctx = ctx
        .run(
            ops::axpby(),
            vec![("m", t), ("n", d)],
            vec![1.0, -tau, 0.0],
            vec![sv.z_moe, dx_cur],
            vec![z_star],
        )
        .run(
            belief::prox_step(kind, bnm),
            vec![("m", t), ("n", d)],
            vec![gm, gp],
            vec![sv.y_moe, z_star],
            vec![y_star, move_y],
        )
        .run(
            ops::axpby(),
            vec![("m", t), ("n", d)],
            vec![-((gm + gp) / (gp * tau)), 0.0, 0.0],
            vec![move_y, move_y],
            vec![dy_m],
        );
    Ok((ctx, dy_m))
}

fn moe_grad(
    ctx: emit::LowerCtx,
    bc: &BwdCtx<'_>,
    moe: moe_m::MoeSlots,
    slot: update::MatSlot,
    acc: ValId,
    lhs: (ValId, ValId, u32, u32),
    rhs: (ValId, ValId, u32, u32),
) -> Result<(emit::LowerCtx, ValId), String> {
    let ec = bc.dm.e.saturating_mul(moe.cap);
    let (ctx, a_tile) = ctx.scratch_mat(ec, lhs.3, "st_ec")?;
    let (ctx, b_tile) = ctx.scratch_mat(ec, rhs.3, "st_ec")?;
    let (ctx, grad) = ctx.scratch_mat(slot.in_dim, slot.out_dim, "st_gm")?;
    let (ctx, acc1) = ctx.linear(acc)?;
    let ctx = ctx
        .run(
            moe_ops::exp_tile(),
            vec![("ec", ec), ("rows", lhs.2), ("cols", lhs.3)],
            vec![],
            vec![lhs.0, lhs.1, moe.t_msk],
            vec![a_tile],
        )
        .run(
            moe_ops::exp_tile(),
            vec![("ec", ec), ("rows", rhs.2), ("cols", rhs.3)],
            vec![],
            vec![rhs.0, rhs.1, moe.t_msk],
            vec![b_tile],
        )
        .gemm_raw(
            true, false, bc.dm.e, lhs.3, rhs.3, moe.cap, a_tile, b_tile, grad,
        )
        .run(
            pisa_m::grad_accum(),
            vec![("m", slot.in_dim), ("n", slot.out_dim)],
            vec![],
            vec![acc, grad, bc.sl.ctrl],
            vec![acc1],
        );
    Ok((ctx, acc1))
}

fn ctx_matstep(
    ctx: emit::LowerCtx,
    bc: &BwdCtx<'_>,
    slot: update::MatSlot,
    grad: ValId,
    act: Option<(ValId, ValId, u32)>,
) -> Result<emit::LowerCtx, String> {
    let (sched, dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, mut casts) = ctx.into_parts();
    let (b, bag) = update::emit_matstep(
        b, bag, &mut casts, sched, slot, bc.opt, grad, act, bc.sl.ctrl, bc.gscale,
    )?;
    Ok(emit::LowerCtx::new(b, bag, casts, sched, dt))
}

fn moe_pull(
    ctx: emit::LowerCtx,
    bc: &BwdCtx<'_>,
    moe: moe_m::MoeSlots,
    sv: &SavedChunk,
    dy_moe: ValId,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let dm = bc.dm;
    let rgs = rg_sched(ctx.sched);
    let v_rd = emit::make_view(&[u64::from(dm.routed), u64::from(dm.d)], "st_rd")?;
    let (ctx, [dy_routed, dx_routed, dx_tok]) =
        ctx.scratch_n(BlockLayout::f32(), [v_rd, v_rd, v_rd]);
    let (ctx, d_act) = ctx.scratch_mat(dm.routed, dm.ffn, "st_rff")?;
    let (ctx, d_gu) = ctx.scratch_mat(dm.routed, dm.gu, "st_rgu")?;
    let (ctx, dx_nm) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let ctx = ctx
        .run(
            moe_ops::moe_bcast(),
            vec![("r", dm.routed), ("t", dm.t), ("d", dm.d)],
            vec![],
            vec![dy_moe, moe.weights, moe.tok],
            vec![dy_routed],
        )
        .run_sched(
            ops::ragged_gemm(true, false, rgs),
            rgs,
            vec![
                ("experts", dm.e),
                ("experts_p1", dm.e + 1),
                ("rows", dm.routed),
                ("tokens", dm.routed),
                ("n", dm.ffn),
                ("k", dm.d),
            ],
            vec![1.0],
            vec![dy_routed, moe.w_dn.w, moe.off, moe.id_tok],
            vec![d_act],
        )
        .run(
            dense::swiglu_pull(),
            vec![("t", dm.routed), ("ff", dm.ffn), ("gu", dm.gu)],
            vec![bc.cfg.gh_sigma],
            vec![sv.pre_gu, d_act],
            vec![d_gu],
        )
        .run_sched(
            ops::ragged_gemm(true, false, rgs),
            rgs,
            vec![
                ("experts", dm.e),
                ("experts_p1", dm.e + 1),
                ("rows", dm.routed),
                ("tokens", dm.routed),
                ("n", dm.d),
                ("k", dm.gu),
            ],
            vec![1.0],
            vec![d_gu, moe.w_gu.w, moe.off, moe.id_tok],
            vec![dx_routed],
        )
        .run(
            kacz_m::row_gather(),
            vec![("r", dm.routed), ("t", dm.routed), ("n", dm.d)],
            vec![],
            vec![dx_routed, moe.tok_slots],
            vec![dx_tok],
        )
        .run(
            moe_ops::moe_sum(),
            vec![("outer", dm.t), ("reduce", dm.top_k), ("inner", dm.d)],
            vec![],
            vec![dx_tok],
            vec![dx_nm],
        );
    Ok((ctx, [dy_routed, d_gu, dx_nm]))
}

fn moe_bwd(
    ctx: emit::LowerCtx,
    bc: &BwdCtx<'_>,
    lyr: StreamLayer,
    sv: &SavedChunk,
    dx_cur: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let moe = lyr.moe;
    let dm = bc.dm;
    let (ctx, dy_moe) = prox_bwd(ctx, bc, sv, dx_cur)?;
    let (ctx, [dy_routed, d_gu, dx_nm]) = moe_pull(ctx, bc, moe, sv, dy_moe)?;
    let (ctx, dn_acc1) = moe_grad(
        ctx,
        bc,
        moe,
        moe.w_dn,
        lyr.dn_acc,
        (sv.act_ff, moe.r_tidx, dm.routed, dm.ffn),
        (dy_routed, moe.r_tidx, dm.routed, dm.d),
    )?;
    let (ctx, gu_acc1) = moe_grad(
        ctx,
        bc,
        moe,
        moe.w_gu,
        lyr.gu_acc,
        (sv.xn_m, moe.x_tidx, dm.t, dm.d),
        (d_gu, moe.r_tidx, dm.routed, dm.gu),
    )?;
    let ctx = ctx_matstep(ctx, bc, moe.w_dn, dn_acc1, None)?;
    let ctx = ctx_matstep(ctx, bc, moe.w_gu, gu_acc1, None)?;
    norm_step(
        ctx,
        bc,
        sv.x_mid,
        lyr.moe_norm,
        lyr.mn_acc,
        dx_nm,
        sv.ss_m,
        Some(dx_cur),
    )
}

fn dense_pull(
    ctx: emit::LowerCtx,
    bc: &BwdCtx<'_>,
    lin: moe_m::DenseSlots,
    acc: ValId,
    x_act: ValId,
    y_act: ValId,
    dy: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let dm = bc.dm;
    let (in_d, out_d) = (lin.in_dim, lin.out_dim);
    let (ctx, grad) = ctx.scratch_mat(in_d, out_d, "st_gd")?;
    let (ctx, acc1) = ctx.linear(acc)?;
    let ctx = ctx
        .gemm_raw(true, false, 1, in_d, out_d, dm.t, x_act, dy, grad)
        .run(
            pisa_m::grad_accum(),
            vec![("m", in_d), ("n", out_d)],
            vec![],
            vec![acc, grad, bc.sl.ctrl],
            vec![acc1],
        );
    let (ctx, dx) = if let Some(kz) = lin.kacz {
        let ks = kacz_m::KaczSpec {
            rows: dm.kacz_r,
            iters: bc.cfg.kacz_iters,
            spd_steps: bc.cfg.spd_steps,
            ridge: bc.cfg.ridge,
            deflate: true,
            vel: bc.cfg.kacz_vel,
        };
        let (sched, dt) = (ctx.sched, ctx.gemm_dt);
        let (b, bag, mut casts) = ctx.into_parts();
        let (b, bag, dx, _) = kacz_m::emit_kacz(
            b,
            bag,
            &mut casts,
            sched,
            bc.cfg.gemm_dtype,
            kacz_m::KaczArgs {
                seq: dm.t,
                in_dim: in_d,
                out_dim: out_d,
                spec: ks,
                x_act,
                y_act,
                dy,
                slot: kz,
                ctrl: bc.sl.ctrl,
                gscale: bc.gscale,
            },
            &bc.sl.ridx,
        )?;
        (emit::LowerCtx::new(b, bag, casts, sched, dt), dx)
    } else {
        let (ctx, dx) = ctx.scratch_mat(dm.t, in_d, "st_td")?;
        let ctx = ctx.gemm_raw(false, true, 1, dm.t, in_d, out_d, dy, lin.w, dx);
        (ctx, dx)
    };
    let ctx = ctx_matstep(ctx, bc, lin, acc1, Some((x_act, dy, dm.t)))?;
    Ok((ctx, dx))
}

fn scatter_dkv(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    sl: &StreamSlots,
    d_win: ValId,
    cache: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let v_tkw = emit::make_view(&[u64::from(dm.t), u64::from(dm.kw)], "st_tkw")?;
    let (ctx, [d_cross, d_past]) = ctx.scratch_n(BlockLayout::f32(), [v_tkw, v_tkw]);
    let (ctx, c1) = ctx.linear(cache)?;
    let (ctx, c2) = ctx.linear(c1)?;
    let (ctx, d_cur) = ctx.scratch_mat(dm.kvt, dm.hd, "st_kvtd")?;
    let ctx = ctx
        .run(
            pisa_m::col_gather(),
            vec![("rows", dm.t), ("width", dm.kw), ("vocab", dm.ctx)],
            vec![],
            vec![cache, sl.chunk_ids],
            vec![d_cross],
        )
        .run(
            ops::lbl_accum(),
            vec![
                ("width", dm.kw),
                ("vocab", dm.ctx),
                ("slots", dm.t),
                ("tokens", dm.t),
                ("pairs", dm.t),
            ],
            vec![-1.0],
            vec![
                cache,
                sl.chunk_ids,
                d_cross,
                sl.id_seq,
                sl.one_cnt,
                sl.id_seq,
            ],
            vec![c1],
        )
        .run(
            pisa_m::dkv_past(),
            vec![
                ("t", dm.t),
                ("kw", dm.kw),
                ("wkvt", dm.wkvt),
                ("wseq", dm.wseq),
                ("hd", dm.hd),
            ],
            vec![],
            vec![d_win, sl.kw_h, sl.kw_d],
            vec![d_past],
        )
        .run(
            ops::lbl_accum(),
            vec![
                ("width", dm.kw),
                ("vocab", dm.ctx),
                ("slots", dm.t),
                ("tokens", dm.t),
                ("pairs", dm.t),
            ],
            vec![1.0],
            vec![c1, sl.win_ids, d_past, sl.id_seq, sl.win_cnt, sl.id_seq],
            vec![c2],
        )
        .run(
            pisa_m::dkv_cur(),
            vec![
                ("kvt", dm.kvt),
                ("hd", dm.hd),
                ("wkvt", dm.wkvt),
                ("wseq", dm.wseq),
                ("t", dm.t),
                ("kw", dm.kw),
            ],
            vec![],
            vec![d_win, d_cross, sl.pisa.kv_h, sl.pisa.kv_t, sl.ctrl],
            vec![d_cur],
        );
    Ok((ctx, d_cur))
}

fn attn_bwd(
    ctx: emit::LowerCtx,
    bc: &BwdCtx<'_>,
    lyr: StreamLayer,
    sv: &SavedChunk,
    dx_mid: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (dm, sl) = (bc.dm, bc.sl);
    let (ctx, d_attn) = dense_pull(ctx, bc, lyr.out, lyr.out_acc, sv.x_attn, sv.y_out, dx_mid)?;
    let v_htd = emit::make_view(&[u64::from(dm.ht), u64::from(dm.hd)], "st_htd")?;
    let v_wkv = emit::make_view(&[u64::from(dm.wkvt), u64::from(dm.hd)], "st_wkv")?;
    let (ctx, [d_o, dq]) = ctx.scratch_n(BlockLayout::f32(), [v_htd, v_htd]);
    let (ctx, [dk_win, dv_win]) = ctx.scratch_n(BlockLayout::f32(), [v_wkv, v_wkv]);
    let sc = ctx.sched;
    let ctx = ctx
        .run(
            dense::attn_unpack(),
            vec![("ht", dm.ht), ("t", dm.t), ("d", dm.d), ("hd", dm.hd)],
            vec![],
            vec![d_attn, sl.pisa.ht_h, sl.pisa.ht_t],
            vec![d_o],
        )
        .run_sched(
            ops::sparse_pull(true, sc),
            sc,
            vec![
                ("heads", dm.qh),
                ("kv_heads", dm.kvh),
                ("seq_q", dm.t),
                ("seq_kv", dm.wseq),
                ("head_dim", dm.hd),
                ("block_size", sl.pisa.block_size),
                ("sel_k", sl.pisa.sel_k),
                ("q_blocks", sl.pisa.q_blocks),
            ],
            vec![dm.attn_scale],
            vec![sv.q, sv.k_win, sv.v_win, d_o, sl.pisa.sel, sl.pisa.cnt],
            vec![dq, dk_win, dv_win],
        );
    let (ctx, dk_cur) = scatter_dkv(ctx, dm, sl, dk_win, lyr.dk_cache)?;
    let (ctx, dv_cur) = scatter_dkv(ctx, dm, sl, dv_win, lyr.dv_cache)?;
    let (ctx, dqkv) = ctx.scratch_mat(dm.t, dm.qc, "st_qc")?;
    let ctx = ctx.run(
        dense::dqkv_join(),
        vec![
            ("t", dm.t),
            ("qc", dm.qc),
            ("ht", dm.ht),
            ("kvt", dm.kvt),
            ("hd", dm.hd),
        ],
        vec![],
        vec![
            dq,
            dk_cur,
            dv_cur,
            sl.pisa.ckind,
            sl.pisa.chead,
            sl.pisa.cdim,
            sl.pisa.cpair,
            sl.pisa.cisgn,
            sl.pisa.rcos,
            sl.pisa.rsin,
        ],
        vec![dqkv],
    );
    let (ctx, dx_na) = dense_pull(ctx, bc, lyr.qkv, lyr.qkv_acc, sv.xn_a, sv.y_qkv, dqkv)?;
    norm_step(
        ctx,
        bc,
        sv.x_in0,
        lyr.attn_norm,
        lyr.an_acc,
        dx_na,
        sv.ss_a,
        Some(dx_mid),
    )
}

pub(super) fn stream_bwd(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    cfg: readout::MhcCfg,
    sl: &StreamSlots,
    head: &HeadFwd,
    saved: Vec<SavedChunk>,
) -> Result<emit::LowerCtx, String> {
    let (ctx, dh_fin, gscale) = head_bwd(ctx, dm, cfg, sl, head)?;
    let bc = BwdCtx {
        dm,
        cfg,
        opt: cfg.opt_spec(),
        sl,
        gscale,
    };
    let (mut ctx, mut dx_cur) = norm_step(
        ctx,
        &bc,
        head.cur_x,
        sl.final_norm,
        sl.fn_acc,
        dh_fin,
        head.f_ss,
        None,
    )?;
    for (idx, sv) in saved.into_iter().enumerate().rev() {
        let lyr = sl.layers[idx];
        let (nc, dx_mid) = moe_bwd(ctx, &bc, lyr, &sv, dx_cur)?;
        let (nc, dx_prev) = attn_bwd(nc, &bc, lyr, &sv, dx_mid)?;
        ctx = nc;
        dx_cur = dx_prev;
    }
    Ok(ctx)
}
