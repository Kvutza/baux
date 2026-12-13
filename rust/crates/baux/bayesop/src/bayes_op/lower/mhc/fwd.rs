use super::layout::{MhcDims, MhcSlots};
use super::ops as ops_m;
use super::specs::{self as sp, MhcDtypes};
use crate::lower::{emit, mhc_site as site_m, moe_ops, readout as readout_m};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::plan::ValId;
use baux_ir::{bo, ops};
use baux_semantics::arena::BlockLayout;
use baux_semantics::bayes_op::model::ModelConfig;

pub(super) struct MhcCtx<'a> {
    pub model: &'a ModelConfig,
    pub dm: MhcDims,
    pub dt: MhcDtypes,
    pub cfg: readout_m::MhcCfg,
    pub sl: &'a MhcSlots,
    pub rcos: ValId,
    pub rsin: ValId,
    pub ro_lim: u64,
}

fn cache_kv(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sm: &ops_m::StreamMhc,
    cur: ValId,
    cache: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let dm = mc.dm;
    let v_tkw = emit::make_view(&[u64::from(dm.t), u64::from(dm.kw)], "mc_tkw")?;
    let v_wkv = emit::make_view(&[u64::from(dm.wkvt), u64::from(dm.hd)], "mc_wkv")?;
    let (ctx, [tok, old, diff, past]) =
        ctx.scratch_n(BlockLayout::f32(), [v_tkw, v_tkw, v_tkw, v_tkw]);
    let (ctx, c1) = ctx.linear(cache)?;
    let (ctx, win) = ctx.scratch(ops_m::lay_opt(mc.dt.attn_dt), v_wkv);
    let (kp_sp, wp_sp) = sp::cache_specs(mc.dt.attn_dt);
    let ctx = ctx
        .run(
            kp_sp,
            vec![("t", dm.t), ("d", dm.kw), ("ht", dm.kvt), ("hd", dm.hd)],
            vec![],
            vec![cur, sm.kw_h, sm.kw_d],
            vec![tok],
        )
        .run(
            crate::lower::pisa::col_gather(),
            vec![("rows", dm.t), ("width", dm.kw), ("vocab", dm.ctx)],
            vec![],
            vec![cache, sm.chunk_ids],
            vec![old],
        )
        .run(
            crate::lower::pisa::phase_diff(),
            vec![("m", dm.t), ("n", dm.kw)],
            vec![],
            vec![tok, old, mc.sl.ctrl],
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
            vec![cache, sm.chunk_ids, diff, sm.id_seq, sm.one_cnt, sm.id_seq],
            vec![c1],
        )
        .run(
            crate::lower::pisa::col_gather(),
            vec![("rows", dm.t), ("width", dm.kw), ("vocab", dm.ctx)],
            vec![],
            vec![c1, sm.win_ids],
            vec![past],
        )
        .run(
            wp_sp,
            vec![
                ("wkvt", dm.wkvt),
                ("t", dm.t),
                ("kw", dm.kw),
                ("kvt", dm.kvt),
                ("hd", dm.hd),
            ],
            vec![],
            vec![past, cur, sm.w_kh, sm.w_ti, sm.w_cur],
            vec![win],
        );
    Ok((ctx, win))
}

fn route_means(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sm: &ops_m::StreamMhc,
    q: ValId,
    k: ValId,
) -> Result<(emit::LowerCtx, usize), String> {
    let (dm, pisa) = (mc.dm, mc.sl.pisa);
    let q_hbs = dm.qh.saturating_mul(pisa.block_size);
    let k_hbs = dm.kvh.saturating_mul(pisa.block_size);
    let (ctx, [qb1, kb1]) = ctx.linear_n([sm.q_blk, sm.k_blk])?;
    let (bkm_sp, bqm_sp) = sp::bmean_specs(mc.dt.attn_dt);
    let ctx = ctx
        .run(
            bqm_sp,
            vec![
                ("qb", pisa.q_blocks),
                ("hbs", q_hbs),
                ("hd", dm.hd),
                ("ht", dm.ht),
            ],
            vec![1.0 / (q_hbs.max(1) as f32)],
            vec![q, sm.blk_off, sm.q_roff],
            vec![qb1],
        )
        .run(
            bkm_sp,
            vec![
                ("qb", pisa.q_blocks),
                ("hbs", k_hbs),
                ("hd", dm.hd),
                ("ht", dm.kvt),
            ],
            vec![1.0 / (k_hbs.max(1) as f32)],
            vec![k, sm.blk_off, sm.k_roff],
            vec![kb1],
        );
    let steps = ctx.b.step_count();
    Ok((ctx, steps))
}

fn attn_qkv(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    xn_a: ValId,
) -> Result<(emit::LowerCtx, [ValId; 4]), String> {
    let (dm, pisa) = (mc.dm, mc.sl.pisa);
    let alay = ops_m::lay_opt(mc.dt.attn_dt);
    let v_htd = emit::make_view(&[u64::from(dm.ht), u64::from(dm.hd)], "mc_htd")?;
    let v_kvtd = emit::make_view(&[u64::from(dm.kvt), u64::from(dm.hd)], "mc_kvtd")?;
    let (ctx, y_qkv) = ctx.scratch_mat(dm.t, dm.qc, "mc_qc")?;
    let (ctx, q) = ctx.scratch(alay, v_htd);
    let (ctx, [k, v]) = ctx.scratch_n(alay, [v_kvtd, v_kvtd]);
    let (qs_sp, kvs_sp) = sp::qkv_specs(mc.dt.attn_dt);
    let ctx = ctx
        .gemm(
            false, false, 1.0, 1, dm.t, dm.qc, dm.d, xn_a, lyr.qkv.w, y_qkv,
        )?
        .run(
            qs_sp,
            vec![("ht", dm.ht), ("t", dm.t), ("qc", dm.qc), ("hd", dm.hd)],
            vec![],
            vec![
                y_qkv,
                pisa.ht_h,
                pisa.ht_t,
                pisa.pair_c,
                pisa.pair_s,
                mc.rcos,
                mc.rsin,
            ],
            vec![q],
        )
        .run(
            kvs_sp,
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
                pisa.kv_h,
                pisa.kv_t,
                pisa.pair_c,
                pisa.pair_s,
                mc.rcos,
                mc.rsin,
            ],
            vec![k, v],
        );
    Ok((ctx, [y_qkv, q, k, v]))
}

pub(super) struct AttnFwdOut {
    pub attn_sv: site_m::SiteSaved,
    pub xn_a: ValId,
    pub y_qkv: ValId,
    pub q: ValId,
    pub k: ValId,
    pub v: ValId,
    pub out_ht: ValId,
    pub lse: ValId,
    pub x_attn: ValId,
    pub y_out: ValId,
    pub st_mid: ValId,
}

fn sparse_attn(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    q: ValId,
    k_attn: ValId,
    v_attn: ValId,
) -> Result<(emit::LowerCtx, [ValId; 4]), String> {
    let (dm, pisa) = (mc.dm, mc.sl.pisa);
    let v_htd = emit::make_view(&[u64::from(dm.ht), u64::from(dm.hd)], "mc_htd")?;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_td")?;
    let (ctx, out_ht) = ctx.scratch(ops_m::lay_opt(mc.dt.attn_dt), v_htd);
    let (ctx, lse) = ctx.scratch_vec(dm.ht, "mc_ht")?;
    let (ctx, x_attn) = ctx.scratch_bf(mc.dt.a_bf, v_td);
    let (ctx, y_out) = ctx.scratch(BlockLayout::f32(), v_td);
    let mut sc = ctx.sched;
    sc.use_tensorops =
        sc.use_tensorops && pisa.block_size >= 32 && pisa.block_size.is_multiple_of(32);
    // 8 simdgroups measured bit-identical and faster than 4 at production
    // shape (`test_lsesweep`). `run_sched` interns with this schedule, so
    // the override must live here, not inside the spec constructor.
    if sc.use_tensorops {
        sc.threads = 256;
        sc.sg = 8;
    }
    let ctx = ctx
        .run_sched(
            sp::slse_dt(mc.dt.attn_dt, sc),
            sc,
            vec![
                ("heads", dm.qh),
                ("kv_heads", dm.kvh),
                ("seq_q", dm.t),
                ("seq_kv", dm.wseq),
                ("head_dim", dm.hd),
                ("block_size", pisa.block_size),
                ("sel_k", pisa.sel_k),
                ("q_blocks", pisa.q_blocks),
            ],
            vec![dm.attn_scale],
            vec![q, k_attn, v_attn, pisa.sel, pisa.cnt],
            vec![out_ht, lse],
        )
        .run(
            sp::apack_dt(mc.dt.attn_dt, mc.dt.a_bf),
            vec![("t", dm.t), ("d", dm.d), ("ht", dm.ht), ("hd", dm.hd)],
            vec![],
            vec![out_ht, pisa.d_h, pisa.d_c],
            vec![x_attn],
        )
        .gemm(
            false, false, 1.0, 1, dm.t, dm.d, dm.d, x_attn, lyr.out.w, y_out,
        )?;
    Ok((ctx, [out_ht, lse, x_attn, y_out]))
}

fn visit_attn(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    vi: usize,
    lyr: ops_m::LayerSlots,
    cur_st: ValId,
) -> Result<(emit::LowerCtx, AttnFwdOut, Option<usize>), String> {
    let dm = mc.dm;
    let st_dt = mc.dt.st_bf.unwrap_or(baux_ir::uop::DType::F32);
    let (ctx, xn_a, attn_sv) = site_m::emit_sitefwd(
        ctx,
        mc.sl.mtbl,
        lyr.attn_site,
        cur_st,
        dm.t,
        dm.d,
        mc.dt.a_bf,
        st_dt,
    )?;
    let (ctx, [y_qkv, q, k, v]) = attn_qkv(ctx, mc, lyr, xn_a)?;
    let (ctx, route_raw) = if let (0, Some(sm)) = (vi, &mc.sl.stream) {
        let (ctx, r) = route_means(ctx, mc, sm, q, k)?;
        (ctx, Some(r))
    } else {
        (ctx, None)
    };
    let (ctx, k_attn, v_attn) = if let Some(sm) = &mc.sl.stream {
        let vkv = sm.visits[vi];
        let (ctx, kw) = cache_kv(ctx, mc, sm, k, vkv.k_cache)?;
        let (ctx, vw) = cache_kv(ctx, mc, sm, v, vkv.v_cache)?;
        (ctx, kw, vw)
    } else {
        (ctx, k, v)
    };
    let (ctx, [out_ht, lse, x_attn, y_out]) = sparse_attn(ctx, mc, lyr, q, k_attn, v_attn)?;
    let (ctx, st_mid) = site_m::emit_siteupd(ctx, &attn_sv, y_out, dm.t, dm.d, mc.dt.st_bf)?;
    Ok((
        ctx,
        AttnFwdOut {
            attn_sv,
            xn_a,
            y_qkv,
            q,
            k: k_attn,
            v: v_attn,
            out_ht,
            lse,
            x_attn,
            y_out,
            st_mid,
        },
        route_raw,
    ))
}

fn shared_fwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    xn_m: ValId,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let (dm, sh) = (mc.dm, lyr.shared);
    let v_tgu = emit::make_view(&[u64::from(dm.t), u64::from(dm.gu)], "mc_tgu")?;
    let v_tff = emit::make_view(&[u64::from(dm.t), u64::from(dm.ffn)], "mc_tff")?;
    let (ctx, s_act) = ctx.scratch_bf(mc.dt.s_bf, v_tff);
    let (ctx, y_sh) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
    let (ctx, s_gu) = ctx.gemm_bfdt(
        mc.dt.s_gu_bf,
        false,
        false,
        1,
        dm.t,
        dm.gu,
        dm.d,
        xn_m,
        sh.w_sgu.w,
        v_tgu,
    )?;
    let ctx = ctx
        .run(
            sp::swfwd_dt(mc.dt.s_bf, mc.dt.s_gu_bf == mc.dt.s_bf),
            vec![("t", dm.t), ("ff", dm.ffn), ("gu", dm.gu)],
            vec![],
            vec![s_gu],
            vec![s_act],
        )
        .gemm(
            false, false, 1.0, 1, dm.t, dm.d, dm.ffn, s_act, sh.w_sdn.w, y_sh,
        )?;
    Ok((ctx, [s_gu, s_act, y_sh]))
}

fn route_scan(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    xn_m: ValId,
) -> Result<(emit::LowerCtx, [ValId; 8]), String> {
    let (dm, rt) = (mc.dm, mc.sl.rtbl);
    let (cap, ec) = (rt.cap, dm.e.saturating_mul(rt.cap));
    let ecb = dm.e.saturating_mul(rt.blk_c).saturating_mul(rt.blk_b);
    let v_tk = emit::make_view(&[u64::from(dm.t), u64::from(dm.top_k)], "mc_tk")?;
    let v_ecb = emit::make_view(
        &[u64::from(dm.e), u64::from(rt.blk_c), u64::from(rt.blk_b)],
        "mc_ecb",
    )?;
    let v_bbe = emit::make_view(&[u64::from(rt.blk_b), u64::from(dm.e)], "mc_bbe")?;
    let v_ec = emit::make_view(&[u64::from(ec)], "mc_ec")?;
    let (ctx, scores) = ctx.scratch_mat(dm.t, dm.e, "mc_te")?;
    let (ctx, sig_sum) = ctx.scratch_vec(dm.t, "mc_t")?;
    let (ctx, [top_vals, top_idx, rt_sig, rt_wts, slot_pos]) =
        ctx.scratch_n(BlockLayout::f32(), [v_tk, v_tk, v_tk, v_tk, v_tk]);
    let (ctx, [r_mask, r_wmat, lpos]) = ctx.scratch_n(BlockLayout::f32(), [v_ecb, v_ecb, v_ecb]);
    let (ctx, [bcnt, boff]) = ctx.scratch_n(BlockLayout::f32(), [v_bbe, v_bbe]);
    let (ctx, [tok_p1, t_idx, t_msk, t_w]) =
        ctx.scratch_n(BlockLayout::f32(), [v_ec, v_ec, v_ec, v_ec]);
    let ctx = ctx
        .gemm(
            false,
            false,
            1.0,
            1,
            dm.t,
            dm.e,
            dm.d,
            xn_m,
            lyr.router.w,
            scores,
        )?
        .run(
            bo::bo_topk(true),
            vec![("rows", dm.t), ("cols", dm.e), ("k", dm.top_k)],
            vec![],
            vec![scores],
            vec![top_vals, top_idx],
        )
        .run(
            moe_ops::route_sig(),
            vec![("t", dm.t), ("k", dm.top_k)],
            vec![],
            vec![top_vals],
            vec![sig_sum],
        )
        .run(
            moe_ops::route_norm(),
            vec![("t", dm.t), ("k", dm.top_k)],
            vec![],
            vec![top_vals, sig_sum],
            vec![rt_sig, rt_wts],
        )
        .run(
            moe_ops::route_mw(dm.top_k),
            vec![("e", dm.e), ("cb", rt.blk_c * rt.blk_b), ("t", dm.t)],
            vec![],
            vec![top_idx, rt_wts, rt.cb_t, rt.cb_v],
            vec![r_mask, r_wmat],
        )
        .run(
            ops::scan_lin(),
            vec![("rows", dm.e), ("steps", rt.blk_c), ("lane", rt.blk_b)],
            vec![],
            vec![rt.ones_ec, r_mask, rt.zero_eb],
            vec![lpos],
        )
        .run(
            moe_ops::blk_tote(),
            vec![("blk_b", rt.blk_b), ("e", dm.e), ("blk_c", rt.blk_c)],
            vec![],
            vec![lpos],
            vec![bcnt],
        )
        .run(
            ops::scan_lin(),
            vec![("rows", 1), ("steps", rt.blk_b), ("lane", dm.e)],
            vec![],
            vec![rt.ones_be, bcnt, rt.zero_e],
            vec![boff],
        )
        .run(
            moe_ops::slot_inv(),
            vec![
                ("e", dm.e),
                ("cap", cap),
                ("blk_b", rt.blk_b),
                ("blk_c", rt.blk_c),
                ("ecb", ecb),
            ],
            vec![],
            vec![boff, lpos],
            vec![tok_p1],
        )
        .run(
            moe_ops::slot_wt(),
            vec![
                ("e", dm.e),
                ("cap", cap),
                ("blk_b", rt.blk_b),
                ("blk_c", rt.blk_c),
                ("t", dm.t),
                ("ecb", ecb),
            ],
            vec![],
            vec![tok_p1, r_wmat, rt.tok_b, rt.tok_c],
            vec![t_idx, t_msk, t_w],
        )
        .run(
            moe_ops::tok_pos(),
            vec![
                ("t", dm.t),
                ("k", dm.top_k),
                ("blk_b", rt.blk_b),
                ("blk_c", rt.blk_c),
                ("e", dm.e),
                ("ecb", ecb),
            ],
            vec![],
            vec![top_idx, lpos, boff, rt.tok_b, rt.tok_c],
            vec![slot_pos],
        );
    Ok((
        ctx,
        [scores, top_idx, rt_sig, rt_wts, slot_pos, t_idx, t_msk, t_w],
    ))
}

fn routed_fwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    xn_m: ValId,
    rt_out: [ValId; 8],
) -> Result<(emit::LowerCtx, [ValId; 5]), String> {
    let (dm, moe, cap) = (mc.dm, lyr.moe, mc.sl.rtbl.cap);
    let ec = dm.e.saturating_mul(cap);
    let [_, top_idx, _, rt_wts, slot_pos, t_idx, t_msk, _] = rt_out;
    let v_ecd = emit::make_view(&[u64::from(ec), u64::from(dm.d)], "mc_ecd")?;
    let v_ecgu = emit::make_view(&[u64::from(ec), u64::from(dm.gu)], "mc_ecgu")?;
    let v_ecff = emit::make_view(&[u64::from(ec), u64::from(dm.ffn)], "mc_ecff")?;
    let v_rd = emit::make_view(&[u64::from(dm.routed), u64::from(dm.d)], "mc_rd")?;
    let (ctx, x_tile) = ctx.scratch_bf(mc.dt.r_bf, v_ecd);
    let (ctx, act_ff) = ctx.scratch_bf(mc.dt.r_bf, v_ecff);
    let (ctx, y_packed) = ctx.scratch(ops_m::lay_opt(mc.dt.r_bf), v_rd);
    let (ctx, y_rt) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
    let ctx = ctx.run(
        sp::tgath_dt(mc.dt.m_bf, mc.dt.r_bf),
        vec![("ec", ec), ("rows", dm.t), ("cols", dm.d)],
        vec![],
        vec![xn_m, t_idx, t_msk],
        vec![x_tile],
    );
    let (ctx, pre_gu) = ctx.gemm_bfdt(
        mc.dt.r_bf, false, false, dm.e, cap, dm.gu, dm.d, x_tile, moe.w_gu.w, v_ecgu,
    )?;
    let ctx = ctx.run(
        sp::swfwd_dt(mc.dt.r_bf, true),
        vec![("t", ec), ("ff", dm.ffn), ("gu", dm.gu)],
        vec![],
        vec![pre_gu],
        vec![act_ff],
    );
    let (ctx, y_tile) = ctx.gemm_bfdt(
        mc.dt.r_bf, false, false, dm.e, cap, dm.d, dm.ffn, act_ff, moe.w_dn.w, v_ecd,
    )?;
    let ctx = ctx
        .run(
            sp::mgath_dt(mc.dt.r_bf),
            vec![("r", dm.routed), ("d", dm.d), ("cap", cap), ("ec", ec)],
            vec![],
            vec![y_tile, top_idx, slot_pos, rt_wts],
            vec![y_packed],
        )
        .run(
            sp::msum_dt(mc.dt.r_bf),
            vec![("outer", dm.t), ("reduce", dm.top_k), ("inner", dm.d)],
            vec![],
            vec![y_packed],
            vec![y_rt],
        );
    Ok((ctx, [x_tile, pre_gu, act_ff, y_tile, y_rt]))
}

fn visit_moe(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    vi: usize,
    li: usize,
    af: AttnFwdOut,
) -> Result<(emit::LowerCtx, ValId, ops_m::SavedMhc), String> {
    let (dm, lyr) = (mc.dm, mc.sl.layers[li]);
    let st_dt = mc.dt.st_bf.unwrap_or(baux_ir::uop::DType::F32);
    let (ctx, xn_m, moe_sv) = site_m::emit_sitefwd(
        ctx,
        mc.sl.mtbl,
        lyr.moe_site,
        af.st_mid,
        dm.t,
        dm.d,
        mc.dt.m_bf,
        st_dt,
    )?;
    let (ctx, [s_gu, s_act, y_sh]) = shared_fwd(ctx, mc, lyr, xn_m)?;
    let (ctx, rt_out) = route_scan(ctx, mc, lyr, xn_m)?;
    let (ctx, [x_tile, pre_gu, act_ff, y_tile, y_rt]) = routed_fwd(ctx, mc, lyr, xn_m, rt_out)?;
    let (ctx, y_moe) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
    let ctx = ctx.run(
        ops::axpby(),
        vec![("m", dm.t), ("n", dm.d)],
        vec![1.0, 1.0, 0.0],
        vec![y_sh, y_rt],
        vec![y_moe],
    );
    let (ctx, z_moe) = if let Some(kind) = mc.cfg.prox {
        let (fspec, _) = sp::prox_specs(kind);
        let (ctx, z) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
        let ctx = ctx.run(
            fspec,
            vec![("m", dm.t), ("n", dm.d)],
            vec![],
            vec![y_moe],
            vec![z],
        );
        (ctx, z)
    } else {
        (ctx, y_moe)
    };
    let (ctx, st_next) = site_m::emit_siteupd(ctx, &moe_sv, z_moe, dm.t, dm.d, mc.dt.st_bf)?;
    let [scores, top_idx, rt_sig, rt_wts, slot_pos, t_idx, _, t_w] = rt_out;
    Ok((
        ctx,
        st_next,
        ops_m::SavedMhc {
            visit: vi,
            layer: li,
            attn_sv: af.attn_sv,
            xn_a: af.xn_a,
            y_qkv: af.y_qkv,
            q: af.q,
            k: af.k,
            v: af.v,
            out_ht: af.out_ht,
            lse: af.lse,
            x_attn: af.x_attn,
            y_out: af.y_out,
            st_mid: af.st_mid,
            moe_sv,
            xn_m,
            s_gu,
            s_act,
            y_sh,
            scores,
            top_idx,
            rt_sig,
            rt_wts,
            slot_pos,
            t_idx,
            t_w,
            x_tile,
            pre_gu,
            act_ff,
            y_tile,
            y_moe,
            z_moe,
            st_next,
        },
    ))
}

pub(super) fn mhc_fwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    visits: &[usize],
) -> Result<(emit::LowerCtx, ValId, Vec<ops_m::SavedMhc>, usize), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let st_dt = mc.dt.st_bf.unwrap_or(baux_ir::uop::DType::F32);
    let v_td4 = emit::make_view(&[u64::from(dm.t), u64::from(dm.d4)], "mc_td4")?;
    let (ctx, x0) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
    let (ctx, mut cur_st) = ctx.scratch_bf(mc.dt.st_bf, v_td4);
    let eg_dims = vec![("rows", dm.t), ("dim", dm.d), ("vocab", dm.vocab)];
    let ctx = if dm.is_stream {
        ctx.run(
            ops::embed_gather(),
            eg_dims,
            vec![],
            vec![sl.embed, sl.tokens],
            vec![x0],
        )
    } else {
        ctx.run_nb(
            ops::embed_gather(),
            eg_dims,
            vec![],
            vec![sl.embed, sl.tokens],
            vec![x0],
        )
    };
    let mut ctx = ctx.run(
        site_m::stream_init(st_dt),
        vec![("t", dm.t), ("d4", dm.d4), ("d", dm.d)],
        vec![],
        vec![x0, sl.mtbl.d4_d],
        vec![cur_st],
    );
    let mut route_steps = 0usize;
    let mut saved = Vec::with_capacity(visits.len());
    for (vi, &li) in visits.iter().enumerate() {
        let (nc, af, r_opt) = visit_attn(ctx, mc, vi, sl.layers[li], cur_st)?;
        if let Some(r) = r_opt {
            route_steps = r;
        }
        let (nc, st_next, sv) = visit_moe(nc, mc, vi, li, af)?;
        saved.push(sv);
        ctx = nc;
        cur_st = st_next;
    }
    let (ctx, cur_x) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
    let ctx = ctx.run(
        site_m::stream_mean(st_dt),
        vec![("t", dm.t), ("d", dm.d), ("d4", dm.d4)],
        vec![],
        vec![cur_st],
        vec![cur_x],
    );
    Ok((ctx, cur_x, saved, route_steps))
}
