//! Pure-functional (`#![no_std]`) strictly derivative-free `mHC-4` layer
//! pullback under [`PullMode::Nat`]: zero `W^T`, zero `sparse_bwd`, zero
//! `rms_tangent`, zero `sink4_bwd`, zero `raw_pull`, zero `route_dtop`, and
//! zero `swiglu_gh3`. Every pullback step is exclusively centered block-row
//! EKI (`nat::emit_op`), full-rank channel-wise EKI (`nat_chan::emit_chan*`),
//! or a bilinear forward cross-moment `<x, dy>`.

use super::bwd::{accum_visit, prox_bwd};
use super::fwd::MhcCtx;
use super::ops as ops_m;
use super::specs as sp;
use crate::lower::{emit, mhc_site as site_m, moe_ops, nat as nat_m, nat_chan};
use alloc::string::String;
use alloc::vec;
use baux_ir::ops;
use baux_ir::plan::ValId;
use baux_ir::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf};
use baux_semantics::arena::BlockLayout;

type NatParam = (nat_m::NatSlots, f32, u32);

fn shared_nat(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sv: &ops_m::SavedMhc,
    dy_moe: ValId,
    nt: NatParam,
) -> Result<(emit::LowerCtx, [ValId; 4]), String> {
    let dm = mc.dm;
    let v_tgu = emit::make_view(&[u64::from(dm.t), u64::from(dm.gu)], "mn_tgu")?;
    let v_tff = emit::make_view(&[u64::from(dm.t), u64::from(dm.ffn)], "mn_tff")?;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mn_td")?;
    let (ctx, g_sdn) = ctx.scratch_mat(dm.ffn, dm.d, "mn_gsdn")?;
    let (ctx, g_sgu) = ctx.scratch_mat(dm.d, dm.gu, "mn_gsgu")?;
    let (ctx, d_sact) = nat_m::emit_op(
        ctx,
        nt,
        [1, dm.t, dm.ffn, dm.d],
        [sv.s_act, sv.y_sh, dy_moe],
        [mc.dt.s_bf, None, mc.dt.d_sact_bf],
        v_tff,
    )?;
    let ctx = ctx.gemm(
        true, false, 1.0, 1, dm.ffn, dm.d, dm.t, sv.s_act, dy_moe, g_sdn,
    )?;
    let (ctx, d_sgu) = nat_chan::emit_chanpair(
        ctx,
        nat_chan::ChanArgs {
            batch: 1,
            seq: dm.t,
            width: dm.ffn,
            c_lam: nt.1,
            x_act: sv.s_gu,
            y_act: sv.s_act,
            dy: d_sact,
            b_idx: None,
            x_dt: mc.dt.s_gu_bf,
            y_dt: mc.dt.s_bf,
            dy_dt: mc.dt.d_sact_bf,
            out_dt: mc.dt.s_bf,
        },
        v_tgu,
    )?;
    let ctx = ctx.gemm(
        true, false, 1.0, 1, dm.d, dm.gu, dm.t, sv.xn_m, d_sgu, g_sgu,
    )?;
    let (ctx, dx_sh) = nat_m::emit_op(
        ctx,
        nt,
        [1, dm.t, dm.d, dm.gu],
        [sv.xn_m, sv.s_gu, d_sgu],
        [mc.dt.m_bf, mc.dt.s_gu_bf, None],
        v_td,
    )?;
    Ok((ctx, [g_sdn, g_sgu, d_sgu, dx_sh]))
}

fn routed_nat(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    lyr: ops_m::LayerSlots,
    sv: &ops_m::SavedMhc,
    dy_moe: ValId,
    nt: NatParam,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let (dm, moe, cap) = (mc.dm, lyr.moe, mc.sl.rtbl.cap);
    let ec = dm.e.saturating_mul(cap);
    let v_ecd = emit::make_view(&[u64::from(ec), u64::from(dm.d)], "mn_ecd")?;
    let v_ecff = emit::make_view(&[u64::from(ec), u64::from(dm.ffn)], "mn_ecff")?;
    let v_ecgu = emit::make_view(&[u64::from(ec), u64::from(dm.gu)], "mn_ecgu")?;
    let (ctx, dy_tile) = ctx.scratch_bf(mc.dt.r_bf, v_ecd);
    let (ctx, g_dn) = ctx.scratch_mat(moe.w_dn.in_dim, moe.w_dn.out_dim, "mn_gdn")?;
    let (ctx, g_gu) = ctx.scratch_mat(moe.w_gu.in_dim, moe.w_gu.out_dim, "mn_ggu")?;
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
    let (ctx, d_act) = nat_m::emit_op(
        ctx,
        nt,
        [dm.e, cap, dm.ffn, dm.d],
        [sv.act_ff, sv.y_tile, dy_tile],
        [mc.dt.r_bf, mc.dt.r_bf, mc.dt.r_bf],
        v_ecff,
    )?;
    let (ctx, d_gu) = nat_chan::emit_chanpair(
        ctx,
        nat_chan::ChanArgs {
            batch: dm.e,
            seq: cap,
            width: dm.ffn,
            c_lam: nt.1,
            x_act: sv.pre_gu,
            y_act: sv.act_ff,
            dy: d_act,
            b_idx: Some(nt.0.exp_b),
            x_dt: mc.dt.r_bf,
            y_dt: mc.dt.r_bf,
            dy_dt: mc.dt.r_bf,
            out_dt: mc.dt.r_bf,
        },
        v_ecgu,
    )?;
    let ctx = ctx.gemm(
        true, false, 1.0, dm.e, dm.d, dm.gu, cap, sv.x_tile, d_gu, g_gu,
    )?;
    let (ctx, dx_tile) = nat_m::emit_op(
        ctx,
        nt,
        [dm.e, cap, dm.d, dm.gu],
        [sv.x_tile, sv.pre_gu, d_gu],
        [mc.dt.r_bf, mc.dt.r_bf, mc.dt.r_bf],
        v_ecd,
    )?;
    Ok((ctx, [g_dn, g_gu, dx_tile]))
}

fn router_nat(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sv: &ops_m::SavedMhc,
    dy_moe: ValId,
    dx_tile: ValId,
    dx_sh: ValId,
    nt: NatParam,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let (dm, rt) = (mc.dm, mc.sl.rtbl);
    let ec = dm.e.saturating_mul(rt.cap);
    let v_tk = emit::make_view(&[u64::from(dm.t), u64::from(dm.top_k)], "mn_tk")?;
    let v_te = emit::make_view(&[u64::from(dm.t), u64::from(dm.e)], "mn_te")?;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mn_td")?;
    let v_rd = emit::make_view(&[u64::from(dm.routed), u64::from(dm.d)], "mn_rd")?;
    let (ctx, dx_tok) = ctx.scratch(ops_m::lay_opt(mc.dt.r_bf), v_rd);
    let (ctx, [dx_rt, dx_nm]) = ctx.scratch_n(BlockLayout::f32(), [v_td, v_td]);
    let (ctx, rt_dw) = ctx.scratch(BlockLayout::f32(), v_tk);
    let (ctx, [w_sp, dw_sp]) = ctx.scratch_n(BlockLayout::f32(), [v_te; 2]);
    let (ctx, g_rt) = ctx.scratch_mat(dm.d, dm.e, "mn_grt")?;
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
            moe_ops::route_dscr(dm.top_k, DType::F32),
            vec![("t", dm.t), ("e", dm.e)],
            vec![],
            vec![sv.top_idx, sv.rt_wts],
            vec![w_sp],
        )
        .run(
            moe_ops::route_dscr(dm.top_k, DType::F32),
            vec![("t", dm.t), ("e", dm.e)],
            vec![],
            vec![sv.top_idx, rt_dw],
            vec![dw_sp],
        );
    let (ctx, d_scr) = nat_m::emit_op(
        ctx,
        nt,
        [1, dm.t, dm.e, dm.e],
        [sv.scores, w_sp, dw_sp],
        [None, None, mc.dt.m_bf],
        v_te,
    )?;
    let ctx = ctx.gemm(true, false, 1.0, 1, dm.d, dm.e, dm.t, sv.xn_m, d_scr, g_rt)?;
    let (ctx, dx_rtr) = nat_m::emit_op(
        ctx,
        nt,
        [1, dm.t, dm.d, dm.e],
        [sv.xn_m, sv.scores, d_scr],
        [mc.dt.m_bf, None, None],
        v_td,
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

fn nat_lag(lag: u32, in_dt: DType) -> KernelSpec {
    let (t, d) = (Dim::Sym("t"), Dim::Sym("d"));
    let max_row = Expr::sub(Expr::dim(t), Expr::ConstU32(1));
    let valid = Expr::sub(
        Expr::sub(Expr::dim(t), Expr::c((lag as f32) + 0.5)),
        Expr::Row,
    );
    let src_row = Expr::sel(
        valid.clone(),
        Expr::add(Expr::Row, Expr::ConstU32(lag)),
        max_row,
    );
    let val = Expr::load(0, Expr::fma(src_row, Expr::dim(d), Expr::Col));
    let name = match (lag, in_dt) {
        (1, DType::Bf16) => "mn_l1bf",
        (1, DType::F16) => "mn_l1h16",
        (1, _) => "mn_l1f32",
        (2, DType::Bf16) => "mn_l2bf",
        (2, DType::F16) => "mn_l2h16",
        (2, _) => "mn_l2f32",
        (_, DType::Bf16) => "mn_l4bf",
        (_, DType::F16) => "mn_l4h16",
        (_, _) => "mn_l4f32",
    };
    KernelSpec {
        name,
        dims: vec!["t", "d"],
        bufs: vec![
            buf("src", in_dt, Shape::Mat(t, d), Access::Read),
            buf("dst", DType::F32, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(1, Expr::sel(valid, val, Expr::c(0.0)))],
        },
    }
}

fn attn_lagpull(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sv: &ops_m::SavedMhc,
    d_attn: ValId,
    nt: NatParam,
) -> Result<(emit::LowerCtx, ValId), String> {
    let dm = mc.dm;
    let v_qc = emit::make_view(&[u64::from(dm.t), u64::from(dm.qc)], "mn_qc")?;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mn_td")?;
    let (mut ctx, mut dqkv) = nat_m::emit_op(
        ctx,
        nt,
        [1, dm.t, dm.qc, dm.d],
        [sv.y_qkv, sv.x_attn, d_attn],
        [None, mc.dt.a_bf, None],
        v_qc,
    )?;
    let x_dt = mc.dt.a_bf.unwrap_or(DType::F32);
    for lag in [1u32, 2, 4] {
        if lag >= dm.t {
            break;
        }
        let (nc, [y_lag, dy_lag]) = ctx.scratch_n(BlockLayout::f32(), [v_td, v_td]);
        let nc = nc
            .run(
                nat_lag(lag, x_dt),
                vec![("t", dm.t), ("d", dm.d)],
                vec![],
                vec![sv.x_attn],
                vec![y_lag],
            )
            .run(
                nat_lag(lag, DType::F32),
                vec![("t", dm.t), ("d", dm.d)],
                vec![],
                vec![d_attn],
                vec![dy_lag],
            );
        let (nc, part) = nat_m::emit_op(
            nc,
            nt,
            [1, dm.t, dm.qc, dm.d],
            [sv.y_qkv, y_lag, dy_lag],
            [None, None, None],
            v_qc,
        )?;
        let (nc, sum) = nc.scratch(BlockLayout::f32(), v_qc);
        ctx = nc.run(
            ops::axpby(),
            vec![("m", dm.t), ("n", dm.qc)],
            vec![1.0, 1.0, 0.0],
            vec![dqkv, part],
            vec![sum],
        );
        dqkv = sum;
    }
    Ok((ctx, dqkv))
}

fn attn_nat(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sv: &ops_m::SavedMhc,
    dx_yout: ValId,
    nt: NatParam,
) -> Result<(emit::LowerCtx, [ValId; 4]), String> {
    let dm = mc.dm;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mn_td")?;
    let (ctx, g_out) = ctx.scratch_mat(dm.d, dm.d, "mn_go")?;
    let (ctx, g_qkv) = ctx.scratch_mat(dm.d, dm.qc, "mn_gq")?;
    let ctx = ctx.gemm(
        true, false, 1.0, 1, dm.d, dm.d, dm.t, sv.x_attn, dx_yout, g_out,
    )?;
    let (ctx, d_attn) = nat_m::emit_op(
        ctx,
        nt,
        [1, dm.t, dm.d, dm.d],
        [sv.x_attn, sv.y_out, dx_yout],
        [mc.dt.a_bf, None, None],
        v_td,
    )?;
    let (ctx, dqkv) = attn_lagpull(ctx, mc, sv, d_attn, nt)?;
    let ctx = ctx.gemm(true, false, 1.0, 1, dm.d, dm.qc, dm.t, sv.xn_a, dqkv, g_qkv)?;
    let (ctx, dx_na) = nat_m::emit_op(
        ctx,
        nt,
        [1, dm.t, dm.d, dm.qc],
        [sv.xn_a, sv.y_qkv, dqkv],
        [mc.dt.a_bf, None, None],
        v_td,
    )?;
    Ok((ctx, [g_out, g_qkv, dqkv, dx_na]))
}

/// Executes one complete `mHC-4` visit backward pass with strictly zero
/// analytical derivatives and zero `W^T`.
pub(super) fn visit_nat(
    ctx: emit::LowerCtx,
    mc: &MhcCtx<'_>,
    sv: &ops_m::SavedMhc,
    dst_cur: ValId,
    lg: &mut ops_m::LayerGrads,
    nt: NatParam,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (dm, lyr) = (mc.dm, mc.sl.layers[sv.layer]);
    let (ctx, moe_upd) = site_m::emit_natupd(
        ctx,
        mc.sl.mtbl,
        &sv.moe_sv,
        sv.z_moe,
        sv.st_next,
        dst_cur,
        dm.t,
        dm.d,
        mc.dt.st_bf,
        mc.dt.moe_dbr_bf,
        nt,
    )?;
    let (ctx, dy_moe) = prox_bwd(ctx, mc, sv, moe_upd.d_branch)?;
    let (ctx, [g_sdn, g_sgu, d_sgu, dx_sh]) = shared_nat(ctx, mc, sv, dy_moe, nt)?;
    let (ctx, [g_dn, g_gu, dx_tile]) = routed_nat(ctx, mc, lyr, sv, dy_moe, nt)?;
    let (ctx, [g_rt, d_scr, dx_nm]) = router_nat(ctx, mc, sv, dy_moe, dx_tile, dx_sh, nt)?;
    let (ctx, dst_mid, moe_sg) = site_m::emit_natmix(
        ctx,
        mc.sl.mtbl,
        &sv.moe_sv,
        moe_upd,
        dx_nm,
        mc.dt.m_bf,
        dm.t,
        dm.d,
        mc.dt.st_bf,
        nt,
    )?;
    let (ctx, attn_upd) = site_m::emit_natupd(
        ctx,
        mc.sl.mtbl,
        &sv.attn_sv,
        sv.y_out,
        sv.st_mid,
        dst_mid,
        dm.t,
        dm.d,
        mc.dt.st_bf,
        mc.dt.attn_dbr_bf,
        nt,
    )?;
    let (ctx, [g_out, g_qkv, dqkv, dx_na]) = attn_nat(ctx, mc, sv, attn_upd.d_branch, nt)?;
    let (ctx, dst_prev, attn_sg) = site_m::emit_natmix(
        ctx,
        mc.sl.mtbl,
        &sv.attn_sv,
        attn_upd,
        dx_na,
        mc.dt.a_bf,
        dm.t,
        dm.d,
        mc.dt.st_bf,
        nt,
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
            dx_yout: attn_upd.d_branch,
            dqkv,
        },
    )?;
    Ok((ctx, dst_prev))
}
