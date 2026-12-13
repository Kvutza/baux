//! Pure-functional (`#![no_std]`) strictly derivative-free `mHC-4` site
//! pullback under [`PullMode::Nat`]: combines exact closed-form `2 x 2` joint
//! channel EKI (`nat_chan::emit_chanjoint`) for `(st_in, br4) -> st_out`,
//! per-token `4 x 4` joint OLS for `st_in -> mixed`, unconfounded `24 -> 24`
//! Stein-EKI for `raw -> [hpre, hres, hpost]` and `dots -> raw`, and forward
//! bilinear cross-moments `<x, dy>` (`0` `sink4_bwd`, `0` `raw_pull`, `0`
//! `rms_tangent`, `0` `MhcOp::Bwd`/`Pull`, `0` `W^T`).

use super::bwd;
use super::fwd::site_gctrl;
use super::slots;
use crate::lower::readout::RMS_EPS;
use crate::lower::{emit, nat as nat_m, nat_chan, opt_ops};
use alloc::string::String;
use alloc::vec;
use baux_ir::ops;
use baux_ir::plan::ValId;
use baux_ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, buf,
};
use baux_semantics::arena::BlockLayout;

/// Saved derivative-free site output pullbacks passed between `emit_natupd`
/// and `emit_natmix`.
#[derive(Clone, Copy)]
pub(crate) struct NatUpd {
    pub d_branch: ValId,
    pub d_st_res: ValId,
    pub d_hpost: ValId,
    pub d_hres: ValId,
}

fn nat_tile() -> KernelSpec {
    let (t, d4, d) = (Dim::Sym("t"), Dim::Sym("d4"), Dim::Sym("d"));
    let col_d = Expr::load(1, Expr::Col);
    let val = Expr::load(0, Expr::fma(Expr::Row, Expr::dim(d), col_d));
    KernelSpec {
        name: "ns_tile",
        dims: vec!["t", "d4", "d"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(t, d), Access::Read),
            buf("d4_d", DType::U32, Shape::Vec(d4), Access::Read),
            buf("dst", DType::F32, Shape::Mat(t, d4), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: d4,
            stores: vec![(2, val)],
        },
    }
}

fn nat_sum(out_dt: DType) -> KernelSpec {
    let (t, d, d4) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("d4"));
    let base = Expr::mul(Expr::Row, Expr::dim(d4));
    let s0 = Expr::load(0, Expr::add(base.clone(), Expr::Col));
    let s1 = Expr::load(
        0,
        Expr::add(base.clone(), Expr::add(Expr::dim(d), Expr::Col)),
    );
    let s2 = Expr::load(
        0,
        Expr::add(
            base.clone(),
            Expr::fma(Expr::ConstU32(2), Expr::dim(d), Expr::Col),
        ),
    );
    let s3 = Expr::load(
        0,
        Expr::add(base, Expr::fma(Expr::ConstU32(3), Expr::dim(d), Expr::Col)),
    );
    let name = if out_dt == DType::Bf16 {
        "ns_sumbf"
    } else {
        "ns_sumf32"
    };
    KernelSpec {
        name,
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(t, d4), Access::Read),
            buf("dst", out_dt, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(1, Expr::add(Expr::add(s0, s1), Expr::add(s2, s3)))],
        },
    }
}

fn nat_tri(out_dt: DType) -> KernelSpec {
    let (t, d4) = (Dim::Sym("t"), Dim::Sym("d4"));
    let name = if out_dt == DType::Bf16 {
        "ns_tribf"
    } else {
        "ns_trif32"
    };
    KernelSpec {
        name,
        dims: vec!["t", "d4"],
        bufs: vec![
            buf("a", DType::F32, Shape::Mat(t, d4), Access::Read),
            buf("b", DType::F32, Shape::Mat(t, d4), Access::Read),
            buf("c", DType::F32, Shape::Mat(t, d4), Access::Read),
            buf("dst", out_dt, Shape::Mat(t, d4), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: t,
            cols: d4,
            stores: vec![(
                3,
                Expr::add(Expr::add(Expr::mat(0), Expr::mat(1)), Expr::mat(2)),
            )],
        },
    }
}

fn nat_lamt() -> KernelSpec {
    let (t, c16) = (Dim::Sym("t"), Dim::Lit(16));
    let term = Expr::mul(
        Expr::mat(0),
        Expr::sub(Expr::mat(1), Expr::load(2, Expr::Col)),
    );
    KernelSpec {
        name: "ns_lamt",
        dims: vec!["t"],
        bufs: vec![
            buf("dhres", DType::F32, Shape::Mat(t, c16), Access::Read),
            buf("hres", DType::F32, Shape::Mat(t, c16), Access::Read),
            buf("s16_eye", DType::F32, Shape::Vec(c16), Access::Read),
            buf("lam_t", DType::F32, Shape::Vec(t), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: t,
            cols: c16,
            op: ReduceOp::Sum,
            map_in: term,
            out_buf: 3,
            post: vec![],
        },
    }
}

fn nat_dhres(dt: DType) -> KernelSpec {
    let (t16, t4, d) = (Dim::Sym("t16"), Dim::Sym("t4"), Dim::Sym("d"));
    let t_i = Expr::load(2, Expr::Row);
    let r_i = Expr::fma(t_i.clone(), Expr::ConstU32(4), Expr::load(3, Expr::Row));
    let r_j = Expr::fma(t_i, Expr::ConstU32(4), Expr::load(4, Expr::Row));
    let a = Expr::load(0, Expr::fma(r_i, Expr::dim(d), Expr::Col));
    let b = Expr::load(1, Expr::fma(r_j, Expr::dim(d), Expr::Col));
    let name = if dt == DType::Bf16 {
        "ns_hrbf"
    } else {
        "ns_hrf32"
    };
    KernelSpec {
        name,
        dims: vec!["t16", "t4", "d"],
        bufs: vec![
            buf("dout", dt, Shape::Mat(t4, d), Access::Read),
            buf("st_in", dt, Shape::Mat(t4, d), Access::Read),
            buf("t16_t", DType::U32, Shape::Vec(t16), Access::Read),
            buf("t16_i", DType::U32, Shape::Vec(t16), Access::Read),
            buf("t16_j", DType::U32, Shape::Vec(t16), Access::Read),
            buf("dhres", DType::F32, Shape::Vec(t16), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule {
            threads: 256,
            ..TileSchedule::default()
        },
        pattern: Pattern::RowReduce {
            rows: t16,
            cols: d,
            op: ReduceOp::Sum,
            map_in: Expr::mul(a, b),
            out_buf: 5,
            post: vec![],
        },
    }
}

fn nat_slice(off: u32, cols: u32) -> KernelSpec {
    let (t, c24, cw) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(cols));
    let idx = Expr::fma(
        Expr::Row,
        Expr::ConstU32(24),
        Expr::add(Expr::Col, Expr::ConstU32(off)),
    );
    let name = match off {
        0 => "ns_slpre",
        4 => "ns_slres",
        _ => "ns_slpos",
    };
    KernelSpec {
        name,
        dims: vec!["t"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(t, c24), Access::Read),
            buf("dst", DType::F32, Shape::Mat(t, cw), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: cw,
            stores: vec![(1, Expr::load(0, idx))],
        },
    }
}

fn nat_pack() -> KernelSpec {
    let (t, c24, c16, c4) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(16), Dim::Lit(4));
    let grp = Expr::load(3, Expr::Col);
    let k4 = Expr::load(4, Expr::Col);
    let k16 = Expr::load(5, Expr::Col);
    let v0 = Expr::load(0, Expr::fma(Expr::Row, Expr::ConstU32(4), k4.clone()));
    let v1 = Expr::load(1, Expr::fma(Expr::Row, Expr::ConstU32(16), k16));
    let v2 = Expr::load(2, Expr::fma(Expr::Row, Expr::ConstU32(4), k4));
    let val = Expr::sel(
        Expr::sub(Expr::c(0.5), grp.clone()),
        v0,
        Expr::sel(Expr::sub(Expr::c(1.5), grp), v1, v2),
    );
    KernelSpec {
        name: "ns_pack",
        dims: vec!["t"],
        bufs: vec![
            buf("p4", DType::F32, Shape::Mat(t, c4), Access::Read),
            buf("m16", DType::F32, Shape::Mat(t, c16), Access::Read),
            buf("q4", DType::F32, Shape::Mat(t, c4), Access::Read),
            buf("grp", DType::U32, Shape::Vec(c24), Access::Read),
            buf("k4", DType::U32, Shape::Vec(c24), Access::Read),
            buf("k16", DType::U32, Shape::Vec(c24), Access::Read),
            buf("dst", DType::F32, Shape::Mat(t, c24), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: c24,
            stores: vec![(6, val)],
        },
    }
}

fn nat_upcast(dt: DType) -> KernelSpec {
    let (t, d4) = (Dim::Sym("t"), Dim::Sym("d4"));
    let name = if dt == DType::Bf16 {
        "ns_upbf"
    } else {
        "ns_uph16"
    };
    KernelSpec {
        name,
        dims: vec!["t", "d4"],
        bufs: vec![
            buf("src", dt, Shape::Mat(t, d4), Access::Read),
            buf("dst", DType::F32, Shape::Mat(t, d4), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: t,
            cols: d4,
            stores: vec![(1, Expr::mat(0))],
        },
    }
}

fn nat_apply() -> KernelSpec {
    let (t, d4, d, c4) = (Dim::Sym("t"), Dim::Sym("d4"), Dim::Sym("d"), Dim::Lit(4));
    let s = Expr::load(2, Expr::Col);
    let col_d = Expr::load(3, Expr::Col);
    let h = Expr::load(0, Expr::fma(Expr::Row, Expr::ConstU32(4), s));
    let dm = Expr::load(1, Expr::fma(Expr::Row, Expr::dim(d), col_d));
    KernelSpec {
        name: "ns_app",
        dims: vec!["t", "d4", "d"],
        bufs: vec![
            buf("h_hat", DType::F32, Shape::Mat(t, c4), Access::Read),
            buf("dmix", DType::F32, Shape::Mat(t, d), Access::Read),
            buf("d4_s", DType::U32, Shape::Vec(d4), Access::Read),
            buf("d4_d", DType::U32, Shape::Vec(d4), Access::Read),
            buf("dst", DType::F32, Shape::Mat(t, d4), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: t,
            cols: d4,
            stores: vec![(4, Expr::mul(h, dm))],
        },
    }
}

/// Strictly derivative-free site output pullback replacing `emit_updbwd`
/// (`MhcOp::Bwd`): closed-form `2 x 2` joint channel EKI (`emit_chanjoint`)
/// separates `(st_in, br4) -> st_out`, while forward bilinear cross-moments
/// `<x, dy>` yield unconfounded `(d_hpost, d_hres)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_natupd(
    ctx: emit::LowerCtx,
    mt: slots::MhcTbl,
    sv: &slots::SiteSaved,
    branch: ValId,
    st_out: ValId,
    d_st_out: ValId,
    t: u32,
    d: u32,
    st_bf: Option<DType>,
    dbr_bf: Option<DType>,
    nt: (nat_m::NatSlots, f32, u32),
) -> Result<(emit::LowerCtx, NatUpd), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let t4 = t.checked_mul(4).ok_or("mhc4 t4 overflow")?;
    let t16 = t.checked_mul(16).ok_or("mhc4 t16 overflow")?;
    let st_dt = st_bf.unwrap_or(DType::F32);
    let dbr_dt = dbr_bf.unwrap_or(DType::F32);
    let v_td = emit::make_view(&[u64::from(t), u64::from(d)], "nu_td")?;
    let v_td4 = emit::make_view(&[u64::from(t), u64::from(d4)], "nu_td4")?;
    let (ctx, br4) = ctx.scratch(BlockLayout::f32(), v_td4);
    let (ctx, d_branch) = ctx.scratch_bf(dbr_bf, v_td);
    let (ctx, d_hpost) = ctx.scratch_mat(t, 4, "nu_t4")?;
    let (ctx, d_hres) = ctx.scratch_mat(t, 16, "nu_t16")?;
    let ctx = ctx.run(
        nat_tile(),
        vec![("t", t), ("d4", d4), ("d", d)],
        vec![],
        vec![branch, mt.d4_d],
        vec![br4],
    );
    let (ctx, [d_st_res, dbr4, _err_st]) = nat_chan::emit_chanjoint(
        ctx,
        nat_chan::JointArgs {
            seq: t,
            width: d4,
            c_lam: nt.1,
            x1: sv.st_in,
            x2: br4,
            y: st_out,
            dy: d_st_out,
            st_dt: st_bf,
        },
        v_td4,
    )?;
    let ctx = ctx
        .run(
            nat_sum(dbr_dt),
            vec![("t", t), ("d", d), ("d4", d4)],
            vec![],
            vec![dbr4],
            vec![d_branch],
        )
        .run(
            bwd::upd_dhpost(st_dt),
            vec![("t4", t4), ("d", d), ("t", t)],
            vec![],
            vec![d_st_out, branch, mt.t4_t],
            vec![d_hpost],
        )
        .run(
            nat_dhres(st_dt),
            vec![("t16", t16), ("t4", t4), ("d", d)],
            vec![],
            vec![d_st_out, sv.st_in, mt.t16_t, mt.t16_i, mt.t16_j],
            vec![d_hres],
        );
    Ok((
        ctx,
        NatUpd {
            d_branch,
            d_st_res,
            d_hpost,
            d_hres,
        },
    ))
}

fn nat_ngrad(
    ctx: emit::LowerCtx,
    sv: &slots::SiteSaved,
    d_xn: ValId,
    t: u32,
    d: u32,
) -> Result<(emit::LowerCtx, ValId), String> {
    let inv_d = 1.0 / (d as f32);
    let (ctx, g_norm) = ctx.scratch_vec(d, "nm_d")?;
    let ng_parts = if !ctx.sched.use_tensorops && ctx.sched.bm >= 64 {
        opt_ops::norm_parts(t)
    } else {
        None
    };
    let ctx = if let Some(parts) = ng_parts {
        let (ctx, g_part) = ctx.scratch_mat(parts, d, "nm_pd")?;
        ctx.run(
            opt_ops::norm_part(),
            vec![("parts", parts), ("chunk", t / parts), ("d", d)],
            vec![inv_d, RMS_EPS],
            vec![sv.mixed, d_xn, sv.ss],
            vec![g_part],
        )
        .run(
            opt_ops::norm_sum(),
            vec![("parts", parts), ("d", d)],
            vec![],
            vec![g_part],
            vec![g_norm],
        )
    } else {
        ctx.run(
            opt_ops::norm_grad(),
            vec![("d", d), ("t", t)],
            vec![inv_d, RMS_EPS],
            vec![sv.mixed, d_xn, sv.ss],
            vec![g_norm],
        )
    };
    Ok((ctx, g_norm))
}

#[allow(clippy::too_many_arguments)]
fn nat_draw(
    ctx: emit::LowerCtx,
    mt: slots::MhcTbl,
    sv: &slots::SiteSaved,
    upd: NatUpd,
    d_mixed: ValId,
    t: u32,
    d: u32,
    st_bf: Option<DType>,
    nt: (nat_m::NatSlots, f32, u32),
) -> Result<(emit::LowerCtx, ValId), String> {
    let t4 = t.checked_mul(4).ok_or("mhc4 t4 overflow")?;
    let st_dt = st_bf.unwrap_or(DType::F32);
    let v_t4 = emit::make_view(&[u64::from(t), 4], "nm_t4")?;
    let v_t16 = emit::make_view(&[u64::from(t), 16], "nm_t16")?;
    let v_t24 = emit::make_view(&[u64::from(t), 24], "nm_t24")?;
    let (ctx, [d_hpre, raw_pre, raw_post]) = ctx.scratch_n(BlockLayout::f32(), [v_t4; 3]);
    let (ctx, raw_res) = ctx.scratch(BlockLayout::f32(), v_t16);
    let (ctx, d_raw) = ctx.scratch(BlockLayout::f32(), v_t24);
    let ctx = ctx
        .run(
            bwd::upd_dhpost(st_dt),
            vec![("t4", t4), ("d", d), ("t", t)],
            vec![],
            vec![sv.st_in, d_mixed, mt.t4_t],
            vec![d_hpre],
        )
        .run(
            nat_slice(0, 4),
            vec![("t", t)],
            vec![],
            vec![sv.raw],
            vec![raw_pre],
        )
        .run(
            nat_slice(4, 16),
            vec![("t", t)],
            vec![],
            vec![sv.raw],
            vec![raw_res],
        )
        .run(
            nat_slice(20, 4),
            vec![("t", t)],
            vec![],
            vec![sv.raw],
            vec![raw_post],
        );
    let (ctx, d_rpre) = nat_m::emit_op(
        ctx,
        nt,
        [1, t, 4, 4],
        [raw_pre, sv.hpre, d_hpre],
        [None, None, None],
        v_t4,
    )?;
    let (ctx, d_rres) = nat_m::emit_op(
        ctx,
        nt,
        [1, t, 16, 16],
        [raw_res, sv.hres, upd.d_hres],
        [None, None, None],
        v_t16,
    )?;
    let (ctx, d_rpost) = nat_chan::emit_chan(
        ctx,
        nat_chan::ChanArgs {
            batch: 1,
            seq: t,
            width: 4,
            c_lam: nt.1,
            x_act: raw_post,
            y_act: sv.hpost,
            dy: upd.d_hpost,
            b_idx: None,
            x_dt: None,
            y_dt: None,
            dy_dt: None,
            out_dt: None,
        },
        v_t4,
    )?;
    let ctx = ctx.run(
        nat_pack(),
        vec![("t", t)],
        vec![],
        vec![d_rpre, d_rres, d_rpost, mt.c24_grp, mt.c24_k4, mt.c24_k16],
        vec![d_raw],
    );
    Ok((ctx, d_raw))
}

#[allow(clippy::too_many_arguments)]
fn nat_gates(
    ctx: emit::LowerCtx,
    mt: slots::MhcTbl,
    sv: &slots::SiteSaved,
    upd: NatUpd,
    d_mixed: ValId,
    t: u32,
    d: u32,
    st_bf: Option<DType>,
    nt: (nat_m::NatSlots, f32, u32),
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let v_t24 = emit::make_view(&[u64::from(t), 24], "nm_t24")?;
    let (ctx, d_raw) = nat_draw(ctx, mt, sv, upd, d_mixed, t, d, st_bf, nt)?;
    let (ctx, [g_bias, g24]) =
        ctx.scratch_n(BlockLayout::f32(), [emit::make_view(&[24], "nm_24")?; 2]);
    let (ctx, lam_t) = ctx.scratch_vec(t, "nm_lt")?;
    let (ctx, g_lam) = ctx.scratch_vec(1, "nm_1")?;
    let (ctx, g_ctrl) = ctx.scratch_vec(4, "nm_4")?;
    let ctx = ctx
        .run(
            bwd::site_gbias(),
            vec![("t", t)],
            vec![],
            vec![d_raw],
            vec![g_bias],
        )
        .run(
            bwd::site_g24(),
            vec![("t", t)],
            vec![],
            vec![d_raw, sv.dots, sv.scale],
            vec![g24],
        )
        .run(
            nat_lamt(),
            vec![("t", t)],
            vec![],
            vec![upd.d_hres, sv.hres, mt.s16_eye],
            vec![lam_t],
        )
        .run(
            opt_ops::vec_sum(),
            vec![("n", t)],
            vec![1.0],
            vec![lam_t],
            vec![g_lam],
        )
        .run(site_gctrl(), vec![], vec![], vec![g24, g_lam], vec![g_ctrl]);
    let (ctx, d_dots) = nat_chan::emit_chan(
        ctx,
        nat_chan::ChanArgs {
            batch: 1,
            seq: t,
            width: 24,
            c_lam: nt.1,
            x_act: sv.dots,
            y_act: sv.raw,
            dy: d_raw,
            b_idx: None,
            x_dt: None,
            y_dt: None,
            dy_dt: None,
            out_dt: None,
        },
        v_t24,
    )?;
    Ok((ctx, [g_bias, g_ctrl, d_dots]))
}

#[allow(clippy::too_many_arguments)]
fn nat_stmix(
    ctx: emit::LowerCtx,
    mt: slots::MhcTbl,
    sv: &slots::SiteSaved,
    d_mixed: ValId,
    t: u32,
    d: u32,
    st_bf: Option<DType>,
    c_lam: f32,
) -> Result<(emit::LowerCtx, ValId), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let v_td4 = emit::make_view(&[u64::from(t), u64::from(d4)], "nm_td4")?;
    let v_g4 = emit::make_view(&[u64::from(t * 4), 4], "nm_g4")?;
    let v_t4 = emit::make_view(&[u64::from(t), 4], "nm_t4")?;
    let (ctx, st_f32) = if let Some(dt) = st_bf {
        let (ctx, up) = ctx.scratch(BlockLayout::f32(), v_td4);
        let ctx = ctx.run(
            nat_upcast(dt),
            vec![("t", t), ("d4", d4)],
            vec![],
            vec![sv.st_in],
            vec![up],
        );
        (ctx, up)
    } else {
        (ctx, sv.st_in)
    };
    let (ctx, [g4, g4_h, g4_inv]) = ctx.scratch_n(BlockLayout::f32(), [v_g4; 3]);
    let (ctx, [rhs4, h_hat]) = ctx.scratch_n(BlockLayout::f32(), [v_t4; 2]);
    let (ctx, d_st_mix) = ctx.scratch(BlockLayout::f32(), v_td4);
    let spd_sc = TileSchedule {
        bm: if ctx.sched.use_tensorops { 32 } else { 16 },
        bn: if ctx.sched.use_tensorops { 32 } else { 16 },
        ..TileSchedule::default()
    };
    let ctx = ctx
        .gemm_f32(false, true, 1.0, t, 4, 4, d, st_f32, st_f32, g4)?
        .gemm_f32(false, true, 1.0, t, 4, 1, d, st_f32, sv.mixed, rhs4)?
        .run(
            ops::spd_tiny(spd_sc),
            vec![("batch", t), ("dim", 4), ("steps", 12)],
            vec![c_lam.max(1.0e-3), 1.0e-5],
            vec![g4],
            vec![g4_h, g4_inv],
        )
        .gemm_f32(false, false, 1.0, t, 4, 1, 4, g4_inv, rhs4, h_hat)?
        .run(
            nat_apply(),
            vec![("t", t), ("d4", d4), ("d", d)],
            vec![],
            vec![h_hat, d_mixed, mt.d4_s, mt.d4_d],
            vec![d_st_mix],
        );
    Ok((ctx, d_st_mix))
}

#[allow(clippy::too_many_arguments)]
fn nat_pred(
    ctx: emit::LowerCtx,
    mt: slots::MhcTbl,
    sv: &slots::SiteSaved,
    d_st_res: ValId,
    d_mixed: ValId,
    d_dots: ValId,
    t: u32,
    d: u32,
    st_bf: Option<DType>,
    nt: (nat_m::NatSlots, f32, u32),
) -> Result<(emit::LowerCtx, ValId, ValId), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let st_dt = st_bf.unwrap_or(DType::F32);
    let v_td4 = emit::make_view(&[u64::from(t), u64::from(d4)], "nm_td4")?;
    let (ctx, g_pred) = ctx.scratch_mat(d4, 24, "nm_gp")?;
    let ctx = ctx.gemm(true, false, 1.0, 1, d4, 24, t, sv.st_in, d_dots, g_pred)?;
    let (ctx, d_st_mix) = nat_stmix(ctx, mt, sv, d_mixed, t, d, st_bf, nt.1)?;
    let (ctx, d_st_dots) = nat_m::emit_op(
        ctx,
        nt,
        [1, t, d4, 24],
        [sv.st_in, sv.dots, d_dots],
        [st_bf, None, None],
        v_td4,
    )?;
    let (ctx, d_st_in) = ctx.scratch_bf(st_bf, v_td4);
    let ctx = ctx.run(
        nat_tri(st_dt),
        vec![("t", t), ("d4", d4)],
        vec![],
        vec![d_st_res, d_st_mix, d_st_dots],
        vec![d_st_in],
    );
    Ok((ctx, d_st_in, g_pred))
}

/// Strictly derivative-free site mix pullback replacing `emit_mixbwd`
/// (`rms_tangent`, `sink4_bwd`, `raw_pull`, `site_ddots`, `site_dscale`,
/// `site_dst`, and `W_pred^T`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_natmix(
    ctx: emit::LowerCtx,
    mt: slots::MhcTbl,
    sv: &slots::SiteSaved,
    upd: NatUpd,
    d_xn: ValId,
    xn_dt: Option<DType>,
    t: u32,
    d: u32,
    st_bf: Option<DType>,
    nt: (nat_m::NatSlots, f32, u32),
) -> Result<(emit::LowerCtx, ValId, slots::SiteGrads), String> {
    let v_td = emit::make_view(&[u64::from(t), u64::from(d)], "nm_td")?;
    let (ctx, d_mixed) = nat_chan::emit_chan(
        ctx,
        nat_chan::ChanArgs {
            batch: 1,
            seq: t,
            width: d,
            c_lam: nt.1,
            x_act: sv.mixed,
            y_act: sv.xn,
            dy: d_xn,
            b_idx: None,
            x_dt: None,
            y_dt: xn_dt,
            dy_dt: None,
            out_dt: None,
        },
        v_td,
    )?;
    let (ctx, g_norm) = nat_ngrad(ctx, sv, d_xn, t, d)?;
    let (ctx, [g_bias, g_ctrl, d_dots]) = nat_gates(ctx, mt, sv, upd, d_mixed, t, d, st_bf, nt)?;
    let (ctx, d_st_in, g_pred) =
        nat_pred(ctx, mt, sv, upd.d_st_res, d_mixed, d_dots, t, d, st_bf, nt)?;
    Ok((
        ctx,
        d_st_in,
        slots::SiteGrads {
            g_pred,
            pred_x: sv.st_in,
            pred_dy: d_dots,
            g_bias,
            g_ctrl,
            g_norm,
        },
    ))
}
