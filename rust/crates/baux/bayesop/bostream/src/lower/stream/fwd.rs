//! Single-source `1M`-context streaming forward lowering wired directly onto
//! [`bwd::StreamAd`] (`AdGraph`) with typed `custom_vjp` primitives for
//! streaming PISA attention, `RaggedGemm` MoE, Moreau prox, and shortlist
//! readout.

use super::bwd::{self, StreamAd};
use super::layout::{StreamDims, StreamLayer, StreamSlots, prox_pair};
use crate::lower::{ad, dense, emit, moe_ops, opt_ops, pisa as pisa_m, readout};
use ::ops::ops;
use ::plan::plan::ValId;
use ::uop::uop::{DType, TileSchedule};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use semantics::arena::BlockLayout;

pub(super) struct HeadFwd {
    pub ro_var: ad::AdVar,
    pub seed: ValId,
    pub fwd_steps: usize,
}

fn cache_kv(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    sl: &StreamSlots,
    cur: ValId,
    cache: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let v_tkw = emit::make_view(&[u64::from(dm.t), u64::from(dm.kw)], "st_tkw")?;
    let (ctx, [tok, old, diff, past]) =
        ctx.scratch_n(BlockLayout::f32(), [v_tkw, v_tkw, v_tkw, v_tkw]);
    let (ctx, cache1) = ctx.linear(cache)?;
    let (ctx, win) = ctx.scratch_mat(dm.wkvt, dm.hd, "st_wkv")?;
    let ctx = ctx
        .run(
            dense::attn_pack(),
            vec![("t", dm.t), ("d", dm.kw), ("ht", dm.kvt), ("hd", dm.hd)],
            vec![],
            vec![cur, sl.kw_h, sl.kw_d],
            vec![tok],
        )
        .run(
            pisa_m::col_gather(),
            vec![("rows", dm.t), ("width", dm.kw), ("vocab", dm.ctx)],
            vec![],
            vec![cache, sl.chunk_ids],
            vec![old],
        )
        .run(
            pisa_m::phase_diff(),
            vec![("m", dm.t), ("n", dm.kw)],
            vec![],
            vec![tok, old, sl.ctrl],
            vec![diff],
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
            vec![cache, sl.chunk_ids, diff, sl.id_seq, sl.one_cnt, sl.id_seq],
            vec![cache1],
        )
        .run(
            pisa_m::col_gather(),
            vec![("rows", dm.t), ("width", dm.kw), ("vocab", dm.ctx)],
            vec![],
            vec![cache1, sl.win_ids],
            vec![past],
        )
        .run(
            pisa_m::win_pack(),
            vec![
                ("wkvt", dm.wkvt),
                ("t", dm.t),
                ("kw", dm.kw),
                ("kvt", dm.kvt),
                ("hd", dm.hd),
            ],
            vec![],
            vec![past, cur, sl.w_kh, sl.w_ti, sl.w_cur],
            vec![win],
        );
    Ok((ctx, win))
}

fn stream_norm(
    ad: &mut StreamAd,
    ctx: emit::LowerCtx,
    dm: StreamDims,
    x: ad::AdVar,
    norm_w: ValId,
    acc: ValId,
) -> Result<(emit::LowerCtx, ad::AdVar), String> {
    let x_v = ad.val(x);
    let (ctx, ss) = ctx.scratch_vec(dm.t, "st_t")?;
    let (ctx, xn_v) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let ctx = ctx.run(
        ops::rms_norm(),
        vec![("m", dm.t), ("n", dm.d)],
        vec![1.0 / (dm.d as f32), readout::RMS_EPS],
        vec![x_v, norm_w],
        vec![ss, xn_v],
    );
    let xn = ad.custom_one(
        "stream_norm",
        vec![x],
        (xn_v, [dm.t, dm.d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dx_in) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, dm_v) = bwd::norm_step(c, p, x_v, norm_w, acc, dx_in, ss)?;
            Ok((c, vec![Some(dm_v)]))
        }),
    );
    Ok((ctx, xn))
}

fn attn_fwd(
    ad: &mut StreamAd,
    ctx: emit::LowerCtx,
    dm: StreamDims,
    sl: &StreamSlots,
    lyr: StreamLayer,
    cur_x: ad::AdVar,
) -> Result<(emit::LowerCtx, ad::AdVar), String> {
    let (ctx, xn_a) = stream_norm(ad, ctx, dm, cur_x, lyr.attn_norm, lyr.an_acc)?;
    let xn_a_v = ad.val(xn_a);
    let (ctx, y_qkv_v) = ctx.scratch_mat(dm.t, dm.qc, "st_qc")?;
    let ctx = ctx.gemm_raw(
        false, false, 1, dm.t, dm.qc, dm.d, xn_a_v, lyr.qkv.w, y_qkv_v,
    );
    let y_qkv = ad.custom_one(
        "stream_qkv",
        vec![xn_a],
        (y_qkv_v, [dm.t, dm.qc], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dqkv) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, dx) = bwd::dense_pull(c, p, lyr.qkv, lyr.qkv_acc, xn_a_v, y_qkv_v, dqkv)?;
            Ok((c, vec![Some(dx)]))
        }),
    );

    let v_kvtd = emit::make_view(&[u64::from(dm.kvt), u64::from(dm.hd)], "st_kvtd")?;
    let (ctx, q) = ctx.scratch_mat(dm.ht, dm.hd, "st_htd")?;
    let (ctx, [k_cur, v_cur]) = ctx.scratch_n(BlockLayout::f32(), [v_kvtd, v_kvtd]);
    let ctx = ctx
        .run(
            pisa_m::q_split(),
            vec![("ht", dm.ht), ("t", dm.t), ("qc", dm.qc), ("hd", dm.hd)],
            vec![],
            vec![
                y_qkv_v,
                sl.pisa.ht_h,
                sl.pisa.ht_t,
                sl.pisa.pair_c,
                sl.pisa.pair_s,
                sl.pisa.rcos,
                sl.pisa.rsin,
            ],
            vec![q],
        )
        .run(
            pisa_m::kv_split(),
            vec![
                ("kvt", dm.kvt),
                ("t", dm.t),
                ("qc", dm.qc),
                ("qh", dm.qh),
                ("kvh", dm.kvh),
                ("hd", dm.hd),
            ],
            vec![],
            vec![
                y_qkv_v,
                sl.pisa.kv_h,
                sl.pisa.kv_t,
                sl.pisa.pair_c,
                sl.pisa.pair_s,
                sl.pisa.rcos,
                sl.pisa.rsin,
            ],
            vec![k_cur, v_cur],
        );
    let (ctx, k_win) = cache_kv(ctx, dm, sl, k_cur, lyr.k_cache)?;
    let (ctx, v_win) = cache_kv(ctx, dm, sl, v_cur, lyr.v_cache)?;
    let (ctx, out_ht) = ctx.scratch_mat(dm.ht, dm.hd, "st_htd")?;
    let (ctx, x_attn_v) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let sattn = ops::sparse_attn(true, ctx.sched);
    let sc = ctx.sched;
    let ctx = ctx
        .run_sched(
            sattn,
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
            vec![q, k_win, v_win, sl.pisa.sel, sl.pisa.cnt],
            vec![out_ht],
        )
        .run(
            dense::attn_pack(),
            vec![("t", dm.t), ("d", dm.d), ("ht", dm.ht), ("hd", dm.hd)],
            vec![],
            vec![out_ht, sl.pisa.d_h, sl.pisa.d_c],
            vec![x_attn_v],
        );
    let x_attn = ad.custom_one(
        "stream_pisa",
        vec![y_qkv],
        (x_attn_v, [dm.t, dm.d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(d_attn) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, dqkv) = bwd::pisa_pull(c, p, lyr, q, k_win, v_win, d_attn)?;
            Ok((c, vec![Some(dqkv)]))
        }),
    );

    let (ctx, y_out_v) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let ctx = ctx.gemm_raw(
        false, false, 1, dm.t, dm.d, dm.d, x_attn_v, lyr.out.w, y_out_v,
    );
    let y_out = ad.custom_one(
        "stream_out",
        vec![x_attn],
        (y_out_v, [dm.t, dm.d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dx_mid) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, d_attn) =
                bwd::dense_pull(c, p, lyr.out, lyr.out_acc, x_attn_v, y_out_v, dx_mid)?;
            Ok((c, vec![Some(d_attn)]))
        }),
    );
    ad.add(ctx, &ad::PlanOps, cur_x, y_out)
}

pub(super) fn rg_sched(sched: TileSchedule) -> TileSchedule {
    TileSchedule {
        bk: if sched.bk == 0 { 16 } else { sched.bk },
        ..sched
    }
}

fn moe_fwd(
    ad: &mut StreamAd,
    ctx: emit::LowerCtx,
    dm: StreamDims,
    cfg: readout::MhcCfg,
    lyr: StreamLayer,
    x_mid: ad::AdVar,
) -> Result<(emit::LowerCtx, ad::AdVar), String> {
    let moe = lyr.moe;
    let rgs = rg_sched(ctx.sched);
    let (ctx, xn_m) = stream_norm(ad, ctx, dm, x_mid, lyr.moe_norm, lyr.mn_acc)?;
    let xn_m_v = ad.val(xn_m);
    let v_rd = emit::make_view(&[u64::from(dm.routed), u64::from(dm.d)], "st_rd")?;
    let (ctx, pre_gu) = ctx.scratch_mat(dm.routed, dm.gu, "st_rgu")?;
    let (ctx, act_ff) = ctx.scratch_mat(dm.routed, dm.ffn, "st_rff")?;
    let (ctx, [y_routed, y_packed]) = ctx.scratch_n(BlockLayout::f32(), [v_rd, v_rd]);
    let (ctx, y_moe_v) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let mb = moe.bufs.ok_or("missing moe route buffers")?;
    let ctx = ctx
        .run_sched(
            ops::ragged_gemm(false, false, rgs),
            rgs,
            vec![
                ("experts", dm.e),
                ("experts_p1", dm.e + 1),
                ("rows", dm.t),
                ("tokens", dm.routed),
                ("n", dm.gu),
                ("k", dm.d),
            ],
            vec![1.0],
            vec![xn_m_v, moe.w_gu.w, mb.off, mb.tok],
            vec![pre_gu],
        )
        .run(
            dense::swiglu_fwd(),
            vec![("t", dm.routed), ("ff", dm.ffn), ("gu", dm.gu)],
            vec![],
            vec![pre_gu],
            vec![act_ff],
        )
        .run_sched(
            ops::ragged_gemm(false, false, rgs),
            rgs,
            vec![
                ("experts", dm.e),
                ("experts_p1", dm.e + 1),
                ("rows", dm.routed),
                ("tokens", dm.routed),
                ("n", dm.d),
                ("k", dm.ffn),
            ],
            vec![1.0],
            vec![act_ff, moe.w_dn.w, mb.off, mb.id_tok],
            vec![y_routed],
        )
        .run(
            moe_ops::moe_pack(),
            vec![("r", dm.routed), ("d", dm.d)],
            vec![],
            vec![y_routed, mb.weights, mb.tok_slots],
            vec![y_packed],
        )
        .run(
            moe_ops::moe_sum(),
            vec![("outer", dm.t), ("reduce", dm.top_k), ("inner", dm.d)],
            vec![],
            vec![y_packed],
            vec![y_moe_v],
        );
    let y_moe = ad.custom_one(
        "ragged_moe",
        vec![xn_m],
        (y_moe_v, [dm.t, dm.d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dy_moe) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, dx_nm) = bwd::ragged_pull(c, p, lyr, xn_m_v, pre_gu, act_ff, dy_moe)?;
            Ok((c, vec![Some(dx_nm)]))
        }),
    );
    let (ctx, z_moe) = if let Some(kind) = cfg.prox {
        let (fnm, _) = prox_pair(kind);
        let (ctx, z_v) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
        let ctx = ctx.run(
            dense::prox_fwd(kind, fnm),
            vec![("m", dm.t), ("n", dm.d)],
            vec![],
            vec![y_moe_v],
            vec![z_v],
        );
        let z = ad.custom_one(
            "stream_prox",
            vec![y_moe],
            (z_v, [dm.t, dm.d], DType::F32),
            Box::new(move |c, p, cts| {
                let Some(dx_cur) = cts[0] else {
                    return Ok((c, vec![None]));
                };
                let (c, dy_m) = bwd::prox_pull(c, p, y_moe_v, z_v, dx_cur)?;
                Ok((c, vec![Some(dy_m)]))
            }),
        );
        (ctx, z)
    } else {
        (ctx, y_moe)
    };
    ad.add(ctx, &ad::PlanOps, x_mid, z_moe)
}

fn stream_head(
    ad: &mut StreamAd,
    ctx: emit::LowerCtx,
    dm: StreamDims,
    sl: &StreamSlots,
    cur_x: ad::AdVar,
) -> Result<(emit::LowerCtx, HeadFwd), String> {
    let (ctx, h_fin) = stream_norm(ad, ctx, dm, cur_x, sl.final_norm, sl.fn_acc)?;
    let h_fin_v = ad.val(h_fin);
    let v_t = emit::make_view(&[u64::from(dm.t)], "st_t")?;
    let v_ts = emit::make_view(&[u64::from(dm.t), u64::from(dm.s)], "st_ts")?;
    let (ctx, [lmax, lsum, lse]) = ctx.scratch_n(BlockLayout::f32(), [v_t, v_t, v_t]);
    let (ctx, sub_emb) = ctx.scratch_mat(dm.s, dm.d, "st_sd")?;
    let (ctx, [raw_s, logits_s]) = ctx.scratch_n(BlockLayout::f32(), [v_ts, v_ts]);
    let (ctx, [nll1, loss_acc1]) = ctx.linear_n([sl.nll, sl.loss_acc])?;
    let (ctx, chunk_lsum) = ctx.scratch_vec(1, "st_1")?;
    let ctx = ctx
        .run(
            ops::embed_gather(),
            vec![("rows", dm.s), ("dim", dm.d), ("vocab", dm.vocab)],
            vec![],
            vec![sl.embed, sl.short.cand_ids],
            vec![sub_emb],
        )
        .gemm_raw(false, true, 1, dm.t, dm.s, dm.d, h_fin_v, sub_emb, raw_s)
        .run(
            readout::logit_offset(),
            vec![("t", dm.t), ("s", dm.s)],
            vec![],
            vec![raw_s, sl.short.log_q],
            vec![logits_s],
        )
        .run(
            ops::lse_max(),
            vec![("m", dm.t), ("n", dm.s)],
            vec![],
            vec![logits_s],
            vec![lmax],
        )
        .run(
            ops::lse_row(),
            vec![("m", dm.t), ("n", dm.s)],
            vec![],
            vec![logits_s, lmax],
            vec![lsum, lse],
        )
        .run(
            ops::nll_loss(),
            vec![("m", dm.t), ("n", dm.s)],
            vec![],
            vec![logits_s, lse, sl.short.local_labels],
            vec![nll1],
        )
        .run(
            opt_ops::vec_sum(),
            vec![("n", dm.t)],
            vec![1.0],
            vec![nll1],
            vec![chunk_lsum],
        )
        .run(
            pisa_m::grad_accum(),
            vec![("m", 1), ("n", 1)],
            vec![],
            vec![sl.loss_acc, chunk_lsum, sl.ctrl],
            vec![loss_acc1],
        );
    let fwd_steps = ctx.b.step_count();
    let ro_var = ad.custom_one(
        "stream_readout",
        vec![h_fin],
        (nll1, [dm.t, 1], DType::F32),
        Box::new(move |c, p, cts| {
            if cts[0].is_none() {
                return Ok((c, vec![None]));
            }
            let (c, dh_fin) = bwd::head_pull(c, p, h_fin_v, sub_emb, logits_s, lse, loss_acc1)?;
            Ok((c, vec![Some(dh_fin)]))
        }),
    );
    Ok((
        ctx,
        HeadFwd {
            ro_var,
            seed: nll1,
            fwd_steps,
        },
    ))
}

pub(super) fn stream_fwd(
    ad: &mut StreamAd,
    ctx: emit::LowerCtx,
    dm: StreamDims,
    cfg: readout::MhcCfg,
    sl: &StreamSlots,
) -> Result<(emit::LowerCtx, HeadFwd), String> {
    let (ctx, x0_v) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let mut ctx = ctx.run_nb(
        ops::embed_gather(),
        vec![("rows", dm.t), ("dim", dm.d), ("vocab", dm.vocab)],
        vec![],
        vec![sl.embed, sl.tokens],
        vec![x0_v],
    );
    let mut cur_x = ad.input(x0_v, [dm.t, dm.d], DType::F32);
    for &lyr in &sl.layers {
        let (nc, x_mid) = attn_fwd(ad, ctx, dm, sl, lyr, cur_x)?;
        let (nc, x_next) = moe_fwd(ad, nc, dm, cfg, lyr, x_mid)?;
        ctx = nc;
        cur_x = x_next;
    }
    stream_head(ad, ctx, dm, sl, cur_x)
}
