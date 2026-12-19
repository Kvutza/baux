//! Single-source `mHC-4` forward lowering wired directly onto [`bwd::MhcAd`].
//!
//! Each selective-FBT visit registers typed `custom_vjp` primitives (site mix,
//! QKV linear, PISA attention, output projection, shared FFN, routed MoE +
//! router, parallel branch `ad.add`, Moreau `prox`, site update) so `Backprop`,
//! `Kacz`, and `Natural` backward passes all derive from this single forward
//! graph definition.

use super::bwd::{self, AttnCore, MhcAd, RouteSaved};
use super::layout::{MhcDims, MhcSlots};
use super::ops as ops_m;
use super::specs::{self as sp, MhcDtypes};
use crate::lower::{
    ad, emit, mhc_site as site_m, moe_ops, pisa as pisa_m, readout as readout_m, update,
};
use ::bo::bo;
use ::bodense::lower::blocks;
use ::ops::ops;
use ::plan::plan::ValId;
use ::uop::uop::DType;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use semantics::arena::BlockLayout;
use semantics::bayes_op::model::ModelConfig;

pub(super) struct MhcCtx<'a> {
    pub model: &'a ModelConfig,
    pub dm: MhcDims,
    pub dt: MhcDtypes,
    pub cfg: readout_m::MhcCfg,
    pub groups: update::GroupSpec,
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
    sm: Option<&ops_m::StreamMhc>,
    y_qkv: ValId,
    q: ValId,
    k: ValId,
) -> Result<(emit::LowerCtx, usize), String> {
    let (dm, pisa) = (mc.dm, mc.sl.pisa);
    if mc.model.arch.attn.is_pisa() {
        let qr = pisa
            .q_route
            .ok_or("PISA query route buffer was not allocated")?;
        let kr = pisa
            .k_route
            .ok_or("PISA key route buffer was not allocated")?;
        let (ctx, v_scr) = ctx.scratch_mat(dm.kvt, dm.hd, "mc_vraw")?;
        let ctx = ctx
            .run(
                pisa_m::q_split(),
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
                vec![qr],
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
                    pisa.kv_h,
                    pisa.kv_t,
                    pisa.pair_c,
                    pisa.pair_s,
                    mc.rcos,
                    mc.rsin,
                ],
                vec![kr, v_scr],
            );
        // Single-chunk PISA selection runs entirely as IR kernels over the
        // routed Q/K buffers (no host readback); streaming keeps the host
        // `pisa_window` path in `step.rs`.
        let ctx = if mc.sl.stream.is_none() {
            let cfg = pisa_m::PisaCfg {
                block_size: pisa.block_size,
                sel_k: pisa.sel_k,
                q_heads: dm.qh,
                kv_heads: dm.kvh,
                head_dim: dm.hd,
            };
            if pisa_m::pisa_ok(cfg, dm.t) {
                pisa_m::emit_pisa(
                    ctx,
                    cfg,
                    dm.t,
                    qr,
                    kr,
                    pisa.sel,
                    pisa.cnt,
                    pisa.rev_off,
                    pisa.rev_q,
                )?
            } else {
                ctx
            }
        } else {
            ctx
        };
        let steps = ctx.b.step_count();
        return Ok((ctx, steps));
    }
    let sm = sm.ok_or("Quest route prefix requires streaming state")?;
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

#[allow(clippy::too_many_arguments)]
fn visit_attn(
    ad: &mut MhcAd,
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    vi: usize,
    li: usize,
    sid: usize,
    cur_st: ad::AdVar,
) -> Result<(emit::LowerCtx, ad::AdVar, Option<usize>), String> {
    let (dm, lyr) = (mc.dm, mc.sl.layers[li]);
    let st_dt = mc.dt.st_bf.unwrap_or(DType::F32);
    let st_v = ad.val(cur_st);
    let (ctx, xn_a_v, attn_sv) = site_m::emit_sitefwd(
        ctx,
        mc.sl.mtbl,
        lyr.attn_site,
        st_v,
        dm.t,
        dm.d,
        mc.dt.a_bf,
        st_dt,
    )?;
    let site_outs = ad.custom(
        "attn_site_fwd",
        vec![cur_st],
        vec![
            (xn_a_v, [dm.t, dm.d], DType::F32),
            (st_v, [1, 1], DType::F32),
        ],
        Box::new(move |c, p, cts| {
            let Some(d_xn) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, dst_prev) = bwd::site_fwdpull(c, p, sid, li, false, &attn_sv, d_xn)?;
            Ok((c, vec![Some(dst_prev)]))
        }),
    );
    let (xn_a, site_tok) = (site_outs[0], site_outs[1]);

    let (ctx, [y_qkv_v, q, k, v]) = attn_qkv(ctx, mc, lyr, xn_a_v)?;
    let y_qkv = ad.custom_one(
        "qkv_lin",
        vec![xn_a],
        (y_qkv_v, [dm.t, dm.qc], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dqkv) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, dx_na) = bwd::qkv_pull(c, p, li, xn_a_v, y_qkv_v, dqkv)?;
            Ok((c, vec![Some(dx_na)]))
        }),
    );

    let needs_route =
        mc.model.arch.attn.is_pisa() || (mc.model.arch.attn.is_quest() && mc.sl.stream.is_some());
    let (ctx, route_raw) = if vi == 0 && needs_route {
        let (ctx, r) = route_means(ctx, mc, mc.sl.stream.as_ref(), y_qkv_v, q, k)?;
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
    let (ctx, [out_ht, lse, x_attn_v, y_out_v]) = sparse_attn(ctx, mc, lyr, q, k_attn, v_attn)?;
    let ac = AttnCore {
        visit: vi,
        y_qkv: y_qkv_v,
        q,
        k: k_attn,
        v: v_attn,
        out_ht,
        lse,
        x_attn: x_attn_v,
    };
    let x_attn = ad.custom_one(
        "pisa_attn",
        vec![y_qkv],
        (x_attn_v, [dm.t, dm.d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(d_attn) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, dqkv) = bwd::attn_corepull(c, p, ac, d_attn)?;
            Ok((c, vec![Some(dqkv)]))
        }),
    );
    let y_out = ad.custom_one(
        "out_lin",
        vec![x_attn],
        (y_out_v, [dm.t, dm.d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dx_yout) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, d_attn) = bwd::out_pull(c, p, li, x_attn_v, y_out_v, dx_yout)?;
            Ok((c, vec![Some(d_attn)]))
        }),
    );
    let (ctx, st_mid_v) = site_m::emit_siteupd(ctx, &attn_sv, y_out_v, dm.t, dm.d, mc.dt.st_bf)?;
    let dbr_bf = mc.dt.attn_dbr_bf;
    let st_mid = ad.custom_one(
        "attn_site_upd",
        vec![site_tok, y_out],
        (st_mid_v, [dm.t, dm.d4], st_dt),
        Box::new(move |c, p, cts| {
            let Some(dst) = cts[0] else {
                return Ok((c, vec![None, None]));
            };
            let (c, d_br) = bwd::site_updpull(c, p, sid, &attn_sv, y_out_v, st_mid_v, dst, dbr_bf)?;
            Ok((c, vec![Some(st_v), Some(d_br)]))
        }),
    );
    Ok((ctx, st_mid, route_raw))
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
) -> Result<(emit::LowerCtx, [ValId; 9]), String> {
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
    let (ctx, [top_vals, top_idx, rt_wts, slot_pos]) =
        ctx.scratch_n(BlockLayout::f32(), [v_tk, v_tk, v_tk, v_tk]);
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
            blocks::route_fwd(),
            vec![("t", dm.t), ("k", dm.top_k)],
            vec![],
            vec![top_vals],
            vec![sig_sum, rt_wts],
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
        [
            scores, top_vals, top_idx, rt_wts, sig_sum, slot_pos, t_idx, t_msk, t_w,
        ],
    ))
}

fn routed_fwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    xn_m: ValId,
    rt_out: [ValId; 9],
) -> Result<(emit::LowerCtx, [ValId; 5]), String> {
    let (dm, moe, cap) = (mc.dm, lyr.moe, mc.sl.rtbl.cap);
    let ec = dm.e.saturating_mul(cap);
    let [_, _, top_idx, rt_wts, _, slot_pos, t_idx, t_msk, _] = rt_out;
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

#[allow(clippy::too_many_arguments)]
fn visit_moe(
    ad: &mut MhcAd,
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    li: usize,
    sid: usize,
    st_mid: ad::AdVar,
) -> Result<(emit::LowerCtx, ad::AdVar), String> {
    let (dm, lyr) = (mc.dm, mc.sl.layers[li]);
    let st_dt = mc.dt.st_bf.unwrap_or(DType::F32);
    let st_v = ad.val(st_mid);
    let (ctx, xn_m_v, moe_sv) = site_m::emit_sitefwd(
        ctx,
        mc.sl.mtbl,
        lyr.moe_site,
        st_v,
        dm.t,
        dm.d,
        mc.dt.m_bf,
        st_dt,
    )?;
    let site_outs = ad.custom(
        "moe_site_fwd",
        vec![st_mid],
        vec![
            (xn_m_v, [dm.t, dm.d], DType::F32),
            (st_v, [1, 1], DType::F32),
        ],
        Box::new(move |c, p, cts| {
            let Some(d_xn) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, dst_mid) = bwd::site_fwdpull(c, p, sid, li, true, &moe_sv, d_xn)?;
            Ok((c, vec![Some(dst_mid)]))
        }),
    );
    let (xn_m, site_tok) = (site_outs[0], site_outs[1]);

    let (ctx, [s_gu, s_act, y_sh_v]) = shared_fwd(ctx, mc, lyr, xn_m_v)?;
    let (ctx, rt_out) = route_scan(ctx, mc, lyr, xn_m_v)?;
    let (ctx, [x_tile, pre_gu, act_ff, y_tile, y_rt_v]) = routed_fwd(ctx, mc, lyr, xn_m_v, rt_out)?;
    let [
        scores,
        top_vals,
        top_idx,
        rt_wts,
        sig_sum,
        slot_pos,
        t_idx,
        _,
        t_w,
    ] = rt_out;
    let rsv = RouteSaved {
        xn_m: xn_m_v,
        scores,
        top_vals,
        top_idx,
        rt_wts,
        sig_sum,
        slot_pos,
        t_idx,
        t_w,
        x_tile,
        pre_gu,
        act_ff,
        y_tile,
    };
    // Emit `shared_fwd` before `routed_fwd` for minimal forward scratch, while
    // registering `routed_moe` before `shared_ffn` on `MhcAd` so reverse-mode
    // `vjp` pulls `shared_ffn` -> `routed_moe` -> `add_tri(dx_sh, dx_rt, dx_rtr)`
    // in fusion-optimal order.
    let y_rt = ad.custom_one(
        "routed_moe",
        vec![xn_m, xn_m],
        (y_rt_v, [dm.t, dm.d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dy_moe) = cts[0] else {
                return Ok((c, vec![None, None]));
            };
            let (c, dx_rt, dx_rtr) = bwd::routed_pull(c, p, li, rsv, dy_moe)?;
            Ok((c, vec![Some(dx_rt), Some(dx_rtr)]))
        }),
    );

    let y_sh = ad.custom_one(
        "shared_ffn",
        vec![xn_m],
        (y_sh_v, [dm.t, dm.d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dy_moe) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let (c, dx_sh) = bwd::shared_pull(c, p, li, xn_m_v, s_gu, s_act, y_sh_v, dy_moe)?;
            Ok((c, vec![Some(dx_sh)]))
        }),
    );

    let (ctx, y_moe) = ad.add(ctx, &ad::PlanOps, y_sh, y_rt)?;
    let y_moe_v = ad.val(y_moe);
    let (ctx, z_moe) = if let Some(kind) = mc.cfg.prox {
        let (fspec, _) = sp::prox_specs(kind);
        let (ctx, z_v) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
        let ctx = ctx.run(
            fspec,
            vec![("m", dm.t), ("n", dm.d)],
            vec![],
            vec![y_moe_v],
            vec![z_v],
        );
        let z = ad.custom_one(
            "prox_step",
            vec![y_moe],
            (z_v, [dm.t, dm.d], DType::F32),
            Box::new(move |c, p, cts| {
                let Some(dx_z) = cts[0] else {
                    return Ok((c, vec![None]));
                };
                let (c, dy_m) = bwd::prox_pull(c, p, y_moe_v, z_v, dx_z)?;
                Ok((c, vec![Some(dy_m)]))
            }),
        );
        (ctx, z)
    } else {
        (ctx, y_moe)
    };
    let z_moe_v = ad.val(z_moe);
    let (ctx, st_next_v) = site_m::emit_siteupd(ctx, &moe_sv, z_moe_v, dm.t, dm.d, mc.dt.st_bf)?;
    let dbr_bf = mc.dt.moe_dbr_bf;
    let st_next = ad.custom_one(
        "moe_site_upd",
        vec![site_tok, z_moe],
        (st_next_v, [dm.t, dm.d4], st_dt),
        Box::new(move |c, p, cts| {
            let Some(dst) = cts[0] else {
                return Ok((c, vec![None, None]));
            };
            let (c, d_br) = bwd::site_updpull(c, p, sid, &moe_sv, z_moe_v, st_next_v, dst, dbr_bf)?;
            Ok((c, vec![Some(st_v), Some(d_br)]))
        }),
    );
    Ok((ctx, st_next))
}

pub(super) struct FwdOut {
    pub cur_st0: ad::AdVar,
    pub cur_x: ad::AdVar,
    pub route_steps: usize,
    pub n_sites: usize,
}

pub(super) fn mhc_fwd(
    ad: &mut MhcAd,
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    visits: &[usize],
) -> Result<(emit::LowerCtx, FwdOut), String> {
    let (dm, sl) = (mc.dm, mc.sl);
    let st_dt = mc.dt.st_bf.unwrap_or(DType::F32);
    let v_td4 = emit::make_view(&[u64::from(dm.t), u64::from(dm.d4)], "mc_td4")?;
    let (ctx, x0) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
    let (ctx, cur_st0_v) = ctx.scratch_bf(mc.dt.st_bf, v_td4);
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
        vec![cur_st0_v],
    );
    let cur_st0 = ad.input(cur_st0_v, [dm.t, dm.d4], st_dt);
    let mut cur_st = cur_st0;
    let mut route_steps = 0usize;
    let mut next_sid = 0usize;
    for (vi, &li) in visits.iter().enumerate() {
        let a_sid = next_sid;
        next_sid += 1;
        let (nc, st_mid, r_opt) = visit_attn(ad, ctx, mc, vi, li, a_sid, cur_st)?;
        if let Some(r) = r_opt {
            route_steps = r;
        }
        let m_sid = next_sid;
        next_sid += 1;
        let (nc, st_next) = visit_moe(ad, nc, mc, li, m_sid, st_mid)?;
        ctx = nc;
        cur_st = st_next;
    }
    let (ctx, cur_x_v) = ctx.scratch_mat(dm.t, dm.d, "mc_td")?;
    let mean_nm = if st_dt == DType::Bf16 {
        "st_mean_bf"
    } else {
        "stream_mean"
    };
    let pull_nm = if st_dt == DType::Bf16 {
        "mpull_bf"
    } else {
        "mean_pull"
    };
    let ctx = ctx.run(
        blocks::smean_spec(st_dt, mean_nm),
        vec![("t", dm.t), ("d", dm.d), ("d4", dm.d4)],
        vec![],
        vec![ad.val(cur_st)],
        vec![cur_x_v],
    );
    let cur_x = ad.custom_one(
        "stream_mean",
        vec![cur_st],
        (cur_x_v, [dm.t, dm.d], DType::F32),
        Box::new(move |c, p, cts| {
            let Some(dx_cur) = cts[0] else {
                return Ok((c, vec![None]));
            };
            let dm = p.dm;
            let st_dt = p.dt.st_bf.unwrap_or(DType::F32);
            let v_td4 = emit::make_view(&[u64::from(dm.t), u64::from(dm.d4)], "mc_td4")?;
            let (c, dst_cur) = c.scratch(ops_m::lay_opt(p.dt.st_bf), v_td4);
            let c = c.run(
                blocks::mpull_spec(st_dt, pull_nm),
                vec![("t", dm.t), ("d", dm.d), ("d4", dm.d4)],
                vec![],
                vec![dx_cur],
                vec![dst_cur],
            );
            Ok((c, vec![Some(dst_cur)]))
        }),
    );
    Ok((
        ctx,
        FwdOut {
            cur_st0,
            cur_x,
            route_steps,
            n_sites: next_sid,
        },
    ))
}
