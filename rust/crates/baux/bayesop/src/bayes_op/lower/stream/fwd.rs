use super::layout::{SavedChunk, StreamDims, StreamLayer, StreamSlots, prox_pair};
use crate::lower::{dense, emit, moe_ops, opt_ops, pisa as pisa_m, readout};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::ops;
use baux_ir::plan::ValId;
use baux_ir::uop::TileSchedule;
use baux_semantics::arena::BlockLayout;

pub(super) struct HeadFwd {
    pub cur_x: ValId,
    pub f_ss: ValId,
    pub h_fin: ValId,
    pub sub_emb: ValId,
    pub logits_s: ValId,
    pub lse: ValId,
    pub loss_acc1: ValId,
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

fn attn_qkv(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    sl: &StreamSlots,
    lyr: StreamLayer,
    cur_x: ValId,
) -> Result<(emit::LowerCtx, [ValId; 6]), String> {
    let v_kvtd = emit::make_view(&[u64::from(dm.kvt), u64::from(dm.hd)], "st_kvtd")?;
    let (ctx, ss_a) = ctx.scratch_vec(dm.t, "st_t")?;
    let (ctx, xn_a) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let (ctx, y_qkv) = ctx.scratch_mat(dm.t, dm.qc, "st_qc")?;
    let (ctx, q) = ctx.scratch_mat(dm.ht, dm.hd, "st_htd")?;
    let (ctx, [k_cur, v_cur]) = ctx.scratch_n(BlockLayout::f32(), [v_kvtd, v_kvtd]);
    let ctx = ctx
        .run(
            ops::rms_norm(),
            vec![("m", dm.t), ("n", dm.d)],
            vec![1.0 / (dm.d as f32), readout::RMS_EPS],
            vec![cur_x, lyr.attn_norm],
            vec![ss_a, xn_a],
        )
        .gemm_raw(false, false, 1, dm.t, dm.qc, dm.d, xn_a, lyr.qkv.w, y_qkv)
        .run(
            pisa_m::q_split(),
            vec![("ht", dm.ht), ("t", dm.t), ("qc", dm.qc), ("hd", dm.hd)],
            vec![],
            vec![
                y_qkv,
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
                y_qkv,
                sl.pisa.kv_h,
                sl.pisa.kv_t,
                sl.pisa.pair_c,
                sl.pisa.pair_s,
                sl.pisa.rcos,
                sl.pisa.rsin,
            ],
            vec![k_cur, v_cur],
        );
    Ok((ctx, [ss_a, xn_a, y_qkv, q, k_cur, v_cur]))
}

fn attn_fwd(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    sl: &StreamSlots,
    lyr: StreamLayer,
    cur_x: ValId,
) -> Result<(emit::LowerCtx, [ValId; 9]), String> {
    let (ctx, [ss_a, xn_a, y_qkv, q, k_cur, v_cur]) = attn_qkv(ctx, dm, sl, lyr, cur_x)?;
    let (ctx, k_win) = cache_kv(ctx, dm, sl, k_cur, lyr.k_cache)?;
    let (ctx, v_win) = cache_kv(ctx, dm, sl, v_cur, lyr.v_cache)?;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "st_td")?;
    let (ctx, out_ht) = ctx.scratch_mat(dm.ht, dm.hd, "st_htd")?;
    let (ctx, [x_attn, y_out, x_mid]) = ctx.scratch_n(BlockLayout::f32(), [v_td, v_td, v_td]);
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
            vec![x_attn],
        )
        .gemm_raw(false, false, 1, dm.t, dm.d, dm.d, x_attn, lyr.out.w, y_out)
        .run(
            ops::axpby(),
            vec![("m", dm.t), ("n", dm.d)],
            vec![1.0, 1.0, 0.0],
            vec![cur_x, y_out],
            vec![x_mid],
        );
    Ok((
        ctx,
        [ss_a, xn_a, y_qkv, q, k_win, v_win, x_attn, y_out, x_mid],
    ))
}

pub(super) fn rg_sched(sched: TileSchedule) -> TileSchedule {
    TileSchedule {
        bk: if sched.bk == 0 { 16 } else { sched.bk },
        ..sched
    }
}

fn moe_fwd(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    cfg: readout::MhcCfg,
    lyr: StreamLayer,
    x_mid: ValId,
) -> Result<(emit::LowerCtx, [ValId; 7]), String> {
    let moe = lyr.moe;
    let rgs = rg_sched(ctx.sched);
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "st_td")?;
    let v_rd = emit::make_view(&[u64::from(dm.routed), u64::from(dm.d)], "st_rd")?;
    let (ctx, ss_m) = ctx.scratch_vec(dm.t, "st_t")?;
    let (ctx, [xn_m, y_moe, x_next]) = ctx.scratch_n(BlockLayout::f32(), [v_td, v_td, v_td]);
    let (ctx, pre_gu) = ctx.scratch_mat(dm.routed, dm.gu, "st_rgu")?;
    let (ctx, act_ff) = ctx.scratch_mat(dm.routed, dm.ffn, "st_rff")?;
    let (ctx, [y_routed, y_packed]) = ctx.scratch_n(BlockLayout::f32(), [v_rd, v_rd]);
    let ctx = ctx
        .run(
            ops::rms_norm(),
            vec![("m", dm.t), ("n", dm.d)],
            vec![1.0 / (dm.d as f32), readout::RMS_EPS],
            vec![x_mid, lyr.moe_norm],
            vec![ss_m, xn_m],
        )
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
            vec![xn_m, moe.w_gu.w, moe.off, moe.tok],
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
            vec![act_ff, moe.w_dn.w, moe.off, moe.id_tok],
            vec![y_routed],
        )
        .run(
            moe_ops::moe_pack(),
            vec![("r", dm.routed), ("d", dm.d)],
            vec![],
            vec![y_routed, moe.weights, moe.tok_slots],
            vec![y_packed],
        )
        .run(
            moe_ops::moe_sum(),
            vec![("outer", dm.t), ("reduce", dm.top_k), ("inner", dm.d)],
            vec![],
            vec![y_packed],
            vec![y_moe],
        );
    let (ctx, z_moe) = if let Some(kind) = cfg.prox {
        let (fnm, _) = prox_pair(kind);
        let (ctx, z) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
        let ctx = ctx.run(
            dense::prox_fwd(kind, fnm),
            vec![("m", dm.t), ("n", dm.d)],
            vec![],
            vec![y_moe],
            vec![z],
        );
        (ctx, z)
    } else {
        (ctx, y_moe)
    };
    let ctx = ctx.run(
        ops::axpby(),
        vec![("m", dm.t), ("n", dm.d)],
        vec![1.0, 1.0, 0.0],
        vec![x_mid, z_moe],
        vec![x_next],
    );
    Ok((ctx, [ss_m, xn_m, pre_gu, act_ff, y_moe, z_moe, x_next]))
}

fn stream_head(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    sl: &StreamSlots,
    cur_x: ValId,
) -> Result<(emit::LowerCtx, HeadFwd), String> {
    let v_t = emit::make_view(&[u64::from(dm.t)], "st_t")?;
    let v_ts = emit::make_view(&[u64::from(dm.t), u64::from(dm.s)], "st_ts")?;
    let (ctx, [f_ss, lmax, lsum, lse]) = ctx.scratch_n(BlockLayout::f32(), [v_t, v_t, v_t, v_t]);
    let (ctx, h_fin) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let (ctx, sub_emb) = ctx.scratch_mat(dm.s, dm.d, "st_sd")?;
    let (ctx, [raw_s, logits_s]) = ctx.scratch_n(BlockLayout::f32(), [v_ts, v_ts]);
    let (ctx, [nll1, loss_acc1]) = ctx.linear_n([sl.nll, sl.loss_acc])?;
    let (ctx, chunk_lsum) = ctx.scratch_vec(1, "st_1")?;
    let ctx = ctx
        .run(
            ops::rms_norm(),
            vec![("m", dm.t), ("n", dm.d)],
            vec![1.0 / (dm.d as f32), readout::RMS_EPS],
            vec![cur_x, sl.final_norm],
            vec![f_ss, h_fin],
        )
        .run(
            ops::embed_gather(),
            vec![("rows", dm.s), ("dim", dm.d), ("vocab", dm.vocab)],
            vec![],
            vec![sl.embed, sl.short.cand_ids],
            vec![sub_emb],
        )
        .gemm_raw(false, true, 1, dm.t, dm.s, dm.d, h_fin, sub_emb, raw_s)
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
    Ok((
        ctx,
        HeadFwd {
            cur_x,
            f_ss,
            h_fin,
            sub_emb,
            logits_s,
            lse,
            loss_acc1,
            fwd_steps,
        },
    ))
}

pub(super) fn stream_fwd(
    ctx: emit::LowerCtx,
    dm: StreamDims,
    cfg: readout::MhcCfg,
    sl: &StreamSlots,
) -> Result<(emit::LowerCtx, Vec<SavedChunk>, HeadFwd), String> {
    let (ctx, mut cur_x) = ctx.scratch_mat(dm.t, dm.d, "st_td")?;
    let mut ctx = ctx.run_nb(
        ops::embed_gather(),
        vec![("rows", dm.t), ("dim", dm.d), ("vocab", dm.vocab)],
        vec![],
        vec![sl.embed, sl.tokens],
        vec![cur_x],
    );
    let mut saved = Vec::with_capacity(sl.layers.len());
    for &lyr in &sl.layers {
        let (nc, [ss_a, xn_a, y_qkv, q, k_win, v_win, x_attn, y_out, x_mid]) =
            attn_fwd(ctx, dm, sl, lyr, cur_x)?;
        let (nc, [ss_m, xn_m, pre_gu, act_ff, y_moe, z_moe, x_next]) =
            moe_fwd(nc, dm, cfg, lyr, x_mid)?;
        saved.push(SavedChunk {
            x_in0: cur_x,
            ss_a,
            xn_a,
            y_qkv,
            q,
            k_win,
            v_win,
            x_attn,
            y_out,
            x_mid,
            ss_m,
            xn_m,
            pre_gu,
            act_ff,
            y_moe,
            z_moe,
        });
        ctx = nc;
        cur_x = x_next;
    }
    let (ctx, head) = stream_head(ctx, dm, sl, cur_x)?;
    Ok((ctx, saved, head))
}
