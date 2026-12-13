pub(super) use super::commit::{accum_visit, prox_bwd};
use super::fwd::MhcCtx;
use super::ops as ops_m;
use super::specs as sp;
use crate::lower::{
    emit, kacz as kacz_m, mhc_site as site_m, moe_ops, nat as nat_m, nat_chan, pisa as pisa_m,
    update,
};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::plan::ValId;
use baux_ir::{ops, uop::DType};
use baux_semantics::arena::BlockLayout;

fn nat_opt(mc: &MhcCtx<'_>) -> Option<(nat_m::NatSlots, f32, u32)> {
    mc.sl
        .nat
        .map(|ns| (ns, nat_m::nat_clam(mc.cfg.ridge), mc.cfg.spd_steps))
}

#[derive(Clone, Copy)]
struct LayerKacz {
    out: Option<update::KaczSlot>,
    qkv: Option<update::KaczSlot>,
    sdn: Option<update::KaczSlot>,
    sgu: Option<update::KaczSlot>,
    rtr: Option<update::KaczSlot>,
}

fn swiglu_bwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    rows: u32,
    dt: Option<DType>,
    in_same: bool,
    pre_gu: ValId,
    d_act: ValId,
    d_gu: ValId,
) -> Result<emit::LowerCtx, String> {
    let dm = mc.dm;
    if dm.use_kacz {
        return nat_chan::emit_swstein(ctx, rows, dm.ffn, dt, pre_gu, d_act, d_gu);
    }
    Ok(ctx.run(
        sp::swbwd_dt(dt, in_same),
        vec![("t", rows), ("ff", dm.ffn), ("gu", dm.gu)],
        vec![mc.cfg.gh_sigma],
        vec![pre_gu, d_act],
        vec![d_gu],
    ))
}

#[allow(clippy::too_many_arguments)]
fn shared_bwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    sv: &ops_m::SavedMhc,
    dy_moe: ValId,
    kz: &mut LayerKacz,
    opt_ctrl: Option<(ValId, ValId, ValId)>,
) -> Result<(emit::LowerCtx, [ValId; 4]), String> {
    let (dm, sh) = (mc.dm, lyr.shared);
    let v_tgu = emit::make_view(&[u64::from(dm.t), u64::from(dm.gu)], "mc_tgu")?;
    let (ctx, g_sdn) = ctx.scratch_mat(dm.ffn, dm.d, "mc_gsdn")?;
    let (ctx, d_sgu) = ctx.scratch_bf(mc.dt.s_bf, v_tgu);
    let (ctx, g_sgu) = ctx.scratch_mat(dm.d, dm.gu, "mc_gsgu")?;
    let (ctx, d_sact) = linear_pull(
        ctx,
        mc,
        &mut kz.sdn,
        sh.w_sdn.w,
        [dm.ffn, dm.d],
        [sv.s_act, sv.y_sh, dy_moe],
        [mc.dt.s_bf, None, mc.dt.d_sact_bf],
        opt_ctrl,
    )?;
    let in_same = mc.dt.s_gu_bf == mc.dt.s_bf && mc.dt.d_sact_bf == mc.dt.s_bf;
    let ctx = ctx.gemm(
        true, false, 1.0, 1, dm.ffn, dm.d, dm.t, sv.s_act, dy_moe, g_sdn,
    )?;
    let ctx = swiglu_bwd(ctx, mc, dm.t, mc.dt.s_bf, in_same, sv.s_gu, d_sact, d_sgu)?;
    let ctx = ctx.gemm(
        true, false, 1.0, 1, dm.d, dm.gu, dm.t, sv.xn_m, d_sgu, g_sgu,
    )?;
    let (ctx, dx_sh) = linear_pull(
        ctx,
        mc,
        &mut kz.sgu,
        sh.w_sgu.w,
        [dm.d, dm.gu],
        [sv.xn_m, sv.s_gu, d_sgu],
        [mc.dt.m_bf, mc.dt.s_gu_bf, None],
        opt_ctrl,
    )?;
    Ok((ctx, [g_sdn, g_sgu, d_sgu, dx_sh]))
}

fn routed_bwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    sv: &ops_m::SavedMhc,
    dy_moe: ValId,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let (dm, moe, cap, nat) = (mc.dm, lyr.moe, mc.sl.rtbl.cap, nat_opt(mc));
    let ec = dm.e.saturating_mul(cap);
    let v_ecd = emit::make_view(&[u64::from(ec), u64::from(dm.d)], "mc_ecd")?;
    let v_ecff = emit::make_view(&[u64::from(ec), u64::from(dm.ffn)], "mc_ecff")?;
    let v_ecgu = emit::make_view(&[u64::from(ec), u64::from(dm.gu)], "mc_ecgu")?;
    let (ctx, dy_tile) = ctx.scratch_bf(mc.dt.r_bf, v_ecd);
    let (ctx, g_dn) = ctx.scratch_mat(moe.w_dn.in_dim, moe.w_dn.out_dim, "mc_gdn")?;
    let (ctx, d_gu) = ctx.scratch_bf(mc.dt.r_bf, v_ecgu);
    let (ctx, g_gu) = ctx.scratch_mat(moe.w_gu.in_dim, moe.w_gu.out_dim, "mc_ggu")?;
    let ctx = ctx
        .run(
            sp::tgath_dt(mc.dt.moe_dbr_bf, mc.dt.r_bf),
            vec![("ec", ec), ("rows", dm.t), ("cols", dm.d)],
            vec![],
            vec![dy_moe, sv.t_idx, sv.t_w],
            vec![dy_tile],
        )
        .gemm(
            true, false, 1.0, dm.e, dm.ffn, dm.d, cap, sv.act_ff, dy_tile, g_dn,
        )?;
    let (ctx, d_act) = nat_m::emit_pull(
        ctx,
        nat,
        [dm.e, cap, dm.ffn, dm.d],
        [sv.act_ff, sv.y_tile, dy_tile, moe.w_dn.w],
        [mc.dt.r_bf, mc.dt.r_bf, mc.dt.r_bf],
        v_ecff,
    )?;
    let ctx = swiglu_bwd(ctx, mc, ec, mc.dt.r_bf, true, sv.pre_gu, d_act, d_gu)?;
    let ctx = ctx.gemm(
        true, false, 1.0, dm.e, dm.d, dm.gu, cap, sv.x_tile, d_gu, g_gu,
    )?;
    let (ctx, dx_tile) = nat_m::emit_pull(
        ctx,
        nat,
        [dm.e, cap, dm.d, dm.gu],
        [sv.x_tile, sv.pre_gu, d_gu, moe.w_gu.w],
        [mc.dt.r_bf, mc.dt.r_bf, mc.dt.r_bf],
        v_ecd,
    )?;
    Ok((ctx, [g_dn, g_gu, dx_tile]))
}

#[allow(clippy::too_many_arguments)]
fn router_bwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    sv: &ops_m::SavedMhc,
    dy_moe: ValId,
    dx_tile: ValId,
    dx_sh: ValId,
    kz: &mut LayerKacz,
    opt_ctrl: Option<(ValId, ValId, ValId)>,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let (dm, rt) = (mc.dm, mc.sl.rtbl);
    let ec = dm.e.saturating_mul(rt.cap);
    let v_tk = emit::make_view(&[u64::from(dm.t), u64::from(dm.top_k)], "mc_tk")?;
    let v_te = emit::make_view(&[u64::from(dm.t), u64::from(dm.e)], "mc_te")?;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_td")?;
    let v_rd = emit::make_view(&[u64::from(dm.routed), u64::from(dm.d)], "mc_rd")?;
    let (ctx, dx_tok) = ctx.scratch(ops_m::lay_opt(mc.dt.r_bf), v_rd);
    let (ctx, [dx_rt, dx_nm]) = ctx.scratch_n(BlockLayout::f32(), [v_td, v_td]);
    let (ctx, [rt_dw, rt_dtop]) = ctx.scratch_n(BlockLayout::f32(), [v_tk, v_tk]);
    let (ctx, rt_wdot) = ctx.scratch_vec(dm.t, "mc_t")?;
    let (ctx, d_scr) = ctx.scratch_bf(mc.dt.m_bf, v_te);
    let (ctx, g_rt) = ctx.scratch_mat(dm.d, dm.e, "mc_grt")?;
    let ctx = ctx
        .run(
            sp::dxgath_dt(mc.dt.r_bf),
            vec![("r", dm.routed), ("d", dm.d), ("cap", rt.cap), ("ec", ec)],
            vec![],
            vec![dx_tile, sv.top_idx, sv.slot_pos],
            vec![dx_tok],
        )
        .run(
            sp::msum_dt(mc.dt.r_bf),
            vec![("outer", dm.t), ("reduce", dm.top_k), ("inner", dm.d)],
            vec![],
            vec![dx_tok],
            vec![dx_rt],
        )
        .run(
            sp::rdw_dt(mc.dt.r_bf, mc.dt.moe_dbr_bf),
            vec![
                ("r", dm.routed),
                ("d", dm.d),
                ("t", dm.t),
                ("cap", rt.cap),
                ("ec", ec),
            ],
            vec![],
            vec![dy_moe, sv.y_tile, sv.top_idx, sv.slot_pos, rt.rt_t],
            vec![rt_dw],
        )
        .run(
            moe_ops::route_wdot(),
            vec![("t", dm.t), ("k", dm.top_k)],
            vec![],
            vec![sv.rt_wts, rt_dw],
            vec![rt_wdot],
        )
        .run(
            moe_ops::route_dtop(),
            vec![("t", dm.t), ("k", dm.top_k)],
            vec![],
            vec![sv.rt_wts, rt_dw, sv.rt_sig, rt_wdot],
            vec![rt_dtop],
        )
        .run(
            moe_ops::route_dscr(dm.top_k, mc.dt.m_bf.unwrap_or(DType::F32)),
            vec![("t", dm.t), ("e", dm.e)],
            vec![],
            vec![sv.top_idx, rt_dtop],
            vec![d_scr],
        )
        .gemm(true, false, 1.0, 1, dm.d, dm.e, dm.t, sv.xn_m, d_scr, g_rt)?;
    let (ctx, dx_rtr) = linear_pull(
        ctx,
        mc,
        &mut kz.rtr,
        lyr.router.w,
        [dm.d, dm.e],
        [sv.xn_m, sv.scores, d_scr],
        [mc.dt.m_bf, None, None],
        opt_ctrl,
    )?;
    let ctx = ctx.run(
        ops_m::add_tri(),
        vec![("m", dm.t), ("n", dm.d)],
        vec![],
        vec![dx_sh, dx_rt, dx_rtr],
        vec![dx_nm],
    );
    Ok((ctx, [g_rt, d_scr, dx_nm]))
}

fn scatter_dkv(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sm: &ops_m::StreamMhc,
    d_raw: ValId,
    cache: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (dm, pisa) = (mc.dm, mc.sl.pisa);
    let v_tkw = emit::make_view(&[u64::from(dm.t), u64::from(dm.kw)], "mc_tkw")?;
    let v_kvtd = emit::make_view(&[u64::from(dm.kvt), u64::from(dm.hd)], "mc_kvtd")?;
    let (ctx, [d_cross, d_past]) = ctx.scratch_n(BlockLayout::f32(), [v_tkw, v_tkw]);
    let (ctx, c1) = ctx.linear(cache)?;
    let (ctx, c2) = ctx.linear(c1)?;
    let (ctx, d_cur) = ctx.scratch(ops_m::lay_opt(mc.dt.attn_dt), v_kvtd);
    let (dp_sp, dc_sp) = sp::dkv_specs(mc.dt.attn_dt);
    let ctx = ctx
        .run(
            pisa_m::col_gather(),
            vec![("rows", dm.t), ("width", dm.kw), ("vocab", dm.ctx)],
            vec![],
            vec![cache, sm.chunk_ids],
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
                sm.chunk_ids,
                d_cross,
                sm.id_seq,
                sm.one_cnt,
                sm.id_seq,
            ],
            vec![c1],
        )
        .run(
            dp_sp,
            vec![
                ("t", dm.t),
                ("kw", dm.kw),
                ("wkvt", dm.wkvt),
                ("wseq", dm.wseq),
                ("hd", dm.hd),
            ],
            vec![],
            vec![d_raw, sm.kw_h, sm.kw_d],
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
            vec![c1, sm.win_ids, d_past, sm.id_seq, sm.win_cnt, sm.id_seq],
            vec![c2],
        )
        .run(
            dc_sp,
            vec![
                ("kvt", dm.kvt),
                ("hd", dm.hd),
                ("wkvt", dm.wkvt),
                ("wseq", dm.wseq),
                ("t", dm.t),
                ("kw", dm.kw),
            ],
            vec![],
            vec![d_raw, d_cross, pisa.kv_h, pisa.kv_t, mc.sl.ctrl],
            vec![d_cur],
        );
    Ok((ctx, d_cur))
}

#[allow(clippy::too_many_arguments)]
fn linear_pull(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    kz_slot: &mut Option<update::KaczSlot>,
    w_id: ValId,
    dims: [u32; 2],
    vals: [ValId; 3],
    dts: [Option<DType>; 3],
    opt_ctrl: Option<(ValId, ValId, ValId)>,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (dm, [in_dim, out_dim], [x_act, y_act, dy]) = (mc.dm, dims, vals);
    if let Some(kz) = *kz_slot {
        let ks = kacz_m::KaczSpec {
            rows: dm.kacz_r,
            iters: mc.cfg.kacz_iters,
            spd_steps: mc.cfg.spd_steps,
            ridge: mc.cfg.ridge,
            deflate: true,
            vel: mc.cfg.kacz_vel,
        };
        let (sched, dt) = (ctx.sched, ctx.gemm_dt);
        let (b, bag, mut casts) = ctx.into_parts();
        let (b, bag, dx, kz_nxt) = kacz_m::emit_kacz(
            b,
            bag,
            &mut casts,
            sched,
            dt,
            kacz_m::KaczArgs {
                seq: dm.t,
                in_dim,
                out_dim,
                spec: ks,
                x_act,
                y_act,
                dy,
                slot: kz,
                ctrl: mc.sl.ctrl,
                gscale: opt_ctrl.unwrap().0,
            },
            &mc.sl.ridx,
        )?;
        *kz_slot = Some(kz_nxt);
        Ok((emit::LowerCtx::new(b, bag, casts, sched, dt), dx))
    } else {
        let v_in = emit::make_view(&[u64::from(dm.t), u64::from(in_dim)], "mc_in")?;
        nat_m::emit_pull(
            ctx,
            nat_opt(mc),
            [1, dm.t, in_dim, out_dim],
            [x_act, y_act, dy, w_id],
            dts,
            v_in,
        )
    }
}

fn sparse_pull(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sv: &ops_m::SavedMhc,
    d_o: ValId,
    d_dot: ValId,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let (dm, pisa) = (mc.dm, mc.sl.pisa);
    let alay = ops_m::lay_opt(mc.dt.attn_dt);
    let v_htd = emit::make_view(&[u64::from(dm.ht), u64::from(dm.hd)], "mc_htd")?;
    let v_dko = if dm.is_stream {
        emit::make_view(&[u64::from(dm.wkvt), u64::from(dm.hd)], "mc_wkv")?
    } else {
        emit::make_view(&[u64::from(dm.kvt), u64::from(dm.hd)], "mc_kvtd")?
    };
    let (ctx, dq) = ctx.scratch(alay, v_htd);
    let (ctx, [dk_raw, dv_raw]) = ctx.scratch_n(alay, [v_dko, v_dko]);
    let mut sb_dims = vec![
        ("heads", dm.qh),
        ("kv_heads", dm.kvh),
        ("seq_q", dm.t),
        ("seq_kv", dm.wseq),
        ("head_dim", dm.hd),
        ("block_size", pisa.block_size),
        ("sel_k", pisa.sel_k),
        ("q_blocks", pisa.q_blocks),
    ];
    let mut sb_reads = vec![sv.q, sv.k, sv.v, d_o, pisa.sel, pisa.cnt, sv.lse, d_dot];
    let mut sc = ctx.sched;
    sc.use_tensorops =
        sc.use_tensorops && pisa.block_size >= 32 && pisa.block_size.is_multiple_of(32);
    // 8 simdgroups measured bit-identical and faster than 4 at production
    // shape (`test_hbwdsweep`). `run_sched` interns with this schedule, so
    // the override must live here, not inside the spec constructor.
    if sc.use_tensorops {
        sc.threads = 256;
        sc.sg = 8;
    }
    let sb_sp = sp::sbwd_dt(mc.dt.attn_dt, mc.dt.split_gqa, mc.dt.split_q, sc);
    if mc.dt.split_gqa {
        let dkh = mc.dt.split_q * dm.qh;
        let v_dkh = if mc.dt.split_q > 1 {
            sb_dims.push(("dk_heads", dkh));
            sb_dims.push(("q_blkp1", pisa.kv_blocks + 1));
            sb_dims.push(("rev_len", pisa.q_blocks * pisa.sel_k));
            sb_reads.push(pisa.rev_off);
            sb_reads.push(pisa.rev_q);
            emit::make_view(
                &[u64::from(dkh), u64::from(dm.wseq), u64::from(dm.hd)],
                "mc_dkh",
            )?
        } else if dm.is_stream {
            emit::make_view(&[u64::from(dm.qh * dm.wseq), u64::from(dm.hd)], "mc_hqw")?
        } else {
            v_htd
        };
        let (ctx, [dk_h, dv_h]) = ctx.scratch_n(alay, [v_dkh, v_dkh]);
        let ctx = ctx
            .run_sched(
                sb_sp,
                sc,
                sb_dims,
                vec![dm.attn_scale],
                sb_reads,
                vec![dq, dk_h, dv_h],
            )
            .run(
                sp::gsum_dt(mc.dt.attn_dt),
                vec![
                    ("outer", dm.kvh),
                    ("reduce", mc.dt.split_q * (dm.qh / dm.kvh)),
                    ("inner", dm.wseq * dm.hd),
                ],
                vec![],
                vec![dk_h, dv_h],
                vec![dk_raw, dv_raw],
            );
        Ok((ctx, [dq, dk_raw, dv_raw]))
    } else {
        let ctx = ctx.run_sched(
            sb_sp,
            sc,
            sb_dims,
            vec![dm.attn_scale],
            sb_reads,
            vec![dq, dk_raw, dv_raw],
        );
        Ok((ctx, [dq, dk_raw, dv_raw]))
    }
}

fn join_dqkv(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    sv: &ops_m::SavedMhc,
    dqkv_in: [ValId; 3],
    kz_q: &mut Option<update::KaczSlot>,
    opt_ctrl: Option<(ValId, ValId, ValId)>,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let (dm, pisa) = (mc.dm, mc.sl.pisa);
    let [dq, dk_raw, dv_raw] = dqkv_in;
    let (ctx, dk, dv) = if let Some(sm) = &mc.sl.stream {
        let vkv = sm.visits[sv.visit];
        let (ctx, dk_c) = scatter_dkv(ctx, mc, sm, dk_raw, vkv.dk_cache)?;
        let (ctx, dv_c) = scatter_dkv(ctx, mc, sm, dv_raw, vkv.dv_cache)?;
        (ctx, dk_c, dv_c)
    } else {
        (ctx, dk_raw, dv_raw)
    };
    let v_qc = emit::make_view(&[u64::from(dm.t), u64::from(dm.qc)], "mc_qc")?;
    let (ctx, dqkv) = ctx.scratch_bf(mc.dt.a_bf, v_qc);
    let (ctx, g_qkv) = ctx.scratch_mat(dm.d, dm.qc, "mc_gq")?;
    let ctx = ctx
        .run(
            sp::djoin_dt(mc.dt.attn_dt, mc.dt.a_bf),
            vec![
                ("t", dm.t),
                ("qc", dm.qc),
                ("ht", dm.ht),
                ("kvt", dm.kvt),
                ("hd", dm.hd),
            ],
            vec![],
            vec![
                dq, dk, dv, pisa.ckind, pisa.chead, pisa.cdim, pisa.cpair, pisa.cisgn, mc.rcos,
                mc.rsin,
            ],
            vec![dqkv],
        )
        .gemm(true, false, 1.0, 1, dm.d, dm.qc, dm.t, sv.xn_a, dqkv, g_qkv)?;
    let (ctx, dx_na) = linear_pull(
        ctx,
        mc,
        kz_q,
        lyr.qkv.w,
        [dm.d, dm.qc],
        [sv.xn_a, sv.y_qkv, dqkv],
        [mc.dt.a_bf, None, None],
        opt_ctrl,
    )?;
    Ok((ctx, [g_qkv, dqkv, dx_na]))
}

fn attn_bwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    sv: &ops_m::SavedMhc,
    dx_yout: ValId,
    kz: &mut LayerKacz,
    opt_ctrl: Option<(ValId, ValId, ValId)>,
) -> Result<(emit::LowerCtx, [ValId; 4]), String> {
    let (dm, pisa) = (mc.dm, mc.sl.pisa);
    let (ctx, g_out) = ctx.scratch_mat(dm.d, dm.d, "mc_go")?;
    let ctx = ctx.gemm(
        true, false, 1.0, 1, dm.d, dm.d, dm.t, sv.x_attn, dx_yout, g_out,
    )?;
    let (ctx, d_attn) = linear_pull(
        ctx,
        mc,
        &mut kz.out,
        lyr.out.w,
        [dm.d, dm.d],
        [sv.x_attn, sv.y_out, dx_yout],
        [mc.dt.a_bf, None, None],
        opt_ctrl,
    )?;
    let v_htd = emit::make_view(&[u64::from(dm.ht), u64::from(dm.hd)], "mc_htd")?;
    let (ctx, d_o) = ctx.scratch(ops_m::lay_opt(mc.dt.attn_dt), v_htd);
    let (ctx, d_dot) = ctx.scratch_vec(dm.ht, "mc_ht")?;
    let (aunp_sp, fdot_sp) = sp::aunp_specs(mc.dt.attn_dt);
    let ctx = ctx
        .run(
            aunp_sp,
            vec![("ht", dm.ht), ("t", dm.t), ("d", dm.d), ("hd", dm.hd)],
            vec![],
            vec![d_attn, pisa.ht_h, pisa.ht_t],
            vec![d_o],
        )
        .run(
            fdot_sp,
            vec![("ht", dm.ht), ("hd", dm.hd)],
            vec![],
            vec![sv.out_ht, d_o],
            vec![d_dot],
        );
    let (ctx, dqkv_in) = sparse_pull(ctx, mc, sv, d_o, d_dot)?;
    let (ctx, [g_qkv, dqkv, dx_na]) = join_dqkv(ctx, mc, lyr, sv, dqkv_in, &mut kz.qkv, opt_ctrl)?;
    Ok((ctx, [g_out, g_qkv, dqkv, dx_na]))
}

fn visit_bwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sv: &ops_m::SavedMhc,
    dst_cur: ValId,
    lg: &mut ops_m::LayerGrads,
    kz: &mut LayerKacz,
    opt_ctrl: Option<(ValId, ValId, ValId)>,
) -> Result<(emit::LowerCtx, ValId), String> {
    if let Some(nt) = nat_opt(mc) {
        return super::nat::visit_nat(ctx, mc, sv, dst_cur, lg, nt);
    }
    let (dm, lyr) = (mc.dm, mc.sl.layers[sv.layer]);
    let (ctx, [dx_zmoe, dst_mres, d_mhpost, d_mhres]) = site_m::emit_updbwd(
        ctx,
        &sv.moe_sv,
        sv.z_moe,
        dst_cur,
        dm.t,
        dm.d,
        mc.dt.st_bf,
        mc.dt.moe_dbr_bf,
    )?;
    let (ctx, dy_moe) = prox_bwd(ctx, mc, sv, dx_zmoe)?;
    let (ctx, [g_sdn, g_sgu, d_sgu, dx_sh]) = shared_bwd(ctx, mc, lyr, sv, dy_moe, kz, opt_ctrl)?;
    let (ctx, [g_dn, g_gu, dx_tile]) = routed_bwd(ctx, mc, lyr, sv, dy_moe)?;
    let (ctx, [g_rt, d_scr, dx_nm]) =
        router_bwd(ctx, mc, lyr, sv, dy_moe, dx_tile, dx_sh, kz, opt_ctrl)?;
    let nat_arg = nat_opt(mc);
    let (ctx, dst_mid, moe_sg) = site_m::emit_mixbwd(
        ctx,
        mc.sl.mtbl,
        lyr.moe_site,
        &sv.moe_sv,
        site_m::MixBwd {
            d_xn: dx_nm,
            d_st_res: dst_mres,
            d_hpost: d_mhpost,
            d_hres: d_mhres,
            t: dm.t,
            d: dm.d,
            st_bf: mc.dt.st_bf,
            nat: nat_arg,
        },
    )?;
    let (ctx, [dx_yout, dst_ares, d_ahpost, d_ahres]) = site_m::emit_updbwd(
        ctx,
        &sv.attn_sv,
        sv.y_out,
        dst_mid,
        dm.t,
        dm.d,
        mc.dt.st_bf,
        mc.dt.attn_dbr_bf,
    )?;
    let (ctx, [g_out, g_qkv, dqkv, dx_na]) = attn_bwd(ctx, mc, lyr, sv, dx_yout, kz, opt_ctrl)?;
    let (ctx, dst_prev, attn_sg) = site_m::emit_mixbwd(
        ctx,
        mc.sl.mtbl,
        lyr.attn_site,
        &sv.attn_sv,
        site_m::MixBwd {
            d_xn: dx_na,
            d_st_res: dst_ares,
            d_hpost: d_ahpost,
            d_hres: d_ahres,
            t: dm.t,
            d: dm.d,
            st_bf: mc.dt.st_bf,
            nat: nat_arg,
        },
    )?;
    let ctx = accum_visit(
        ctx,
        mc,
        lyr,
        sv,
        lg,
        ops_m::VisitGrads {
            moe_sg,
            attn_sg,
            g_sdn,
            g_sgu,
            g_rt,
            g_dn,
            g_gu,
            g_out,
            g_qkv,
            dy_moe,
            d_sgu,
            d_scr,
            dx_yout,
            dqkv,
        },
    )?;
    Ok((ctx, dst_prev))
}

pub(super) fn mhc_bwd(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    saved: Vec<ops_m::SavedMhc>,
    dx_cur: ValId,
    opt_ctrl: Option<(ValId, ValId, ValId)>,
) -> Result<(emit::LowerCtx, ValId, Vec<ops_m::LayerGrads>), String> {
    let dm = mc.dm;
    let st_dt = mc.dt.st_bf.unwrap_or(DType::F32);
    let v_td4 = emit::make_view(&[u64::from(dm.t), u64::from(dm.d4)], "mc_td4")?;
    let (ctx, mut dst_cur) = ctx.scratch(ops_m::lay_opt(mc.dt.st_bf), v_td4);
    let mut ctx = ctx.run(
        site_m::mean_pull(st_dt),
        vec![("t", dm.t), ("d4", dm.d4), ("d", dm.d)],
        vec![],
        vec![dx_cur, mc.sl.mtbl.d4_d],
        vec![dst_cur],
    );
    let mut grads: Vec<ops_m::LayerGrads> = (0..mc.sl.layers.len())
        .map(|_| ops_m::LayerGrads::default())
        .collect();
    let mut kzs: Vec<LayerKacz> = mc
        .sl
        .layers
        .iter()
        .map(|l| LayerKacz {
            out: l.out.kacz,
            qkv: l.qkv.kacz,
            sdn: l.shared.w_sdn.kacz,
            sgu: l.shared.w_sgu.kacz,
            rtr: l.router.kacz,
        })
        .collect();
    for sv in saved.into_iter().rev() {
        let li = sv.layer;
        let (nc, dst_prev) = visit_bwd(
            ctx,
            mc,
            &sv,
            dst_cur,
            &mut grads[li],
            &mut kzs[li],
            opt_ctrl,
        )?;
        ctx = nc;
        dst_cur = dst_prev;
    }
    Ok((ctx, dst_cur, grads))
}
