use super::fwd::{SINK_STEPS, raw_pull, site_gctrl};
use super::slots;
use crate::lower::readout::RMS_EPS;
use crate::lower::{emit, kacz as kacz_m, nat as nat_m, opt_ops, pull, update};
use ::ops::ops;
use ::plan::plan::ValId;
use ::uop::uop;
use ::uop::uop::{Access, DType, Dim, Expr, Shape};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::bayes_op::model::ModelConfig;

/// Explicit model layer schedule. Empty `layer_order` means sequential visits;
/// no layer count triggers hidden recurrence.
pub fn mhc_visits(model: &ModelConfig) -> Vec<usize> {
    model.visits()
}

/// Residual depth `2 * sum_l visits[l]^2` (`22.0` for the explicit research
/// recurrence `[0, 1, 2, 1, 2, 3, 4]`).
pub fn res_depth(model: &ModelConfig) -> f64 {
    let visits = mhc_visits(model);
    let mut counts = vec![0u32; model.layers.max(1) as usize];
    for &li in &visits {
        counts[li] += 1;
    }
    let sum_sq: u32 = counts.iter().map(|&n| n * n).sum();
    f64::from(2 * sum_sq.max(1))
}

fn sink4_bwd() -> uop::KernelSpec {
    let (t, c16, c4) = (Dim::Sym("t"), Dim::Lit(16), Dim::Lit(4));
    let cs = Dim::Lit(SINK_STEPS as u32);
    uop::KernelSpec {
        name: "sink4_bwd",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("dhres", DType::F32, Shape::Mat(t, c16), Access::Read),
            uop::buf("m0", DType::F32, Shape::Mat(t, c16), Access::Read),
            uop::buf("ctrl", DType::F32, Shape::Vec(c4), Access::Read),
            uop::buf(
                "hist_r",
                DType::F32,
                Shape::BatchedMat(cs, t, c16),
                Access::Read,
            ),
            uop::buf(
                "hist_c",
                DType::F32,
                Shape::BatchedMat(cs, t, c16),
                Access::Read,
            ),
            uop::buf("draw", DType::F32, Shape::Mat(t, c16), Access::Write),
            uop::buf("dlam", DType::F32, Shape::Vec(t), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Sink4 {
            tokens: t,
            steps: SINK_STEPS as u32,
            backward: true,
        },
    }
}

fn site_dst(st_dt: DType, dd_dt: DType) -> uop::KernelSpec {
    let (t, d, d4, c4) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("d4"), Dim::Lit(4));
    let name = match (st_dt, dd_dt) {
        (DType::Bf16, DType::Bf16) => "sdst_bf",
        (DType::Bf16, _) => "sdst_bm",
        (_, DType::Bf16) => "sdst_dm",
        _ => "site_dst",
    };
    uop::KernelSpec {
        name,
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            uop::buf("dres", st_dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("ddots", dd_dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("st_in", st_dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("dmix", DType::F32, Shape::Mat(t, d), Access::Read),
            uop::buf("hpre", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("scale", DType::F32, Shape::Vec(t), Access::Read),
            uop::buf("dsc", DType::F32, Shape::Vec(t), Access::Read),
            uop::buf("dst_in", st_dt, Shape::Mat(t, d4), Access::Write),
        ],
        scalars: vec![uop::sp("neg_inv_d4")],
        schedule: uop::TileSchedule {
            threads: 256,
            ..uop::TileSchedule::default()
        },
        pattern: uop::Pattern::MhcUpd {
            tokens: t,
            dim: d,
            op: uop::MhcOp::Pull,
        },
    }
}

pub(super) fn upd_dhpost(dt: DType) -> uop::KernelSpec {
    let (t4, d, t) = (Dim::Sym("t4"), Dim::Sym("d"), Dim::Sym("t"));
    let b_idx = Expr::fma(Expr::mat(2), Expr::dim(d), Expr::Col);
    let name = if dt == DType::Bf16 {
        "dhpost_bf"
    } else {
        "upd_dhpost"
    };
    uop::KernelSpec {
        name,
        dims: vec!["t4", "d", "t"],
        bufs: vec![
            uop::buf("dout", dt, Shape::Mat(t4, d), Access::Read),
            uop::buf("branch", DType::F32, Shape::Mat(t, d), Access::Read),
            uop::buf("t4_t", DType::U32, Shape::Vec(t4), Access::Read),
            uop::buf("dhpost", DType::F32, Shape::Vec(t4), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule {
            threads: 512,
            ..uop::TileSchedule::default()
        },
        pattern: uop::Pattern::RowReduce {
            rows: t4,
            cols: d,
            op: uop::ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::load(1, b_idx)),
            out_buf: 3,
            post: vec![],
        },
    }
}

fn pre_dot() -> uop::KernelSpec {
    let (t, c4) = (Dim::Sym("t"), Dim::Lit(4));
    uop::KernelSpec {
        name: "pre_dot",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("hpre", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("dhpre", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("dot", DType::F32, Shape::Vec(t), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::RowReduce {
            rows: t,
            cols: c4,
            op: uop::ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![],
        },
    }
}

pub(super) fn site_gbias() -> uop::KernelSpec {
    let (t, c24) = (Dim::Sym("t"), Dim::Lit(24));
    let idx = Expr::fma(Expr::Col, Expr::ConstU32(24), Expr::Row);
    uop::KernelSpec {
        name: "site_gbias",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("draw", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("gbias", DType::F32, Shape::Vec(c24), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::RowReduce {
            rows: c24,
            cols: t,
            op: uop::ReduceOp::Sum,
            map_in: Expr::load(0, idx),
            out_buf: 1,
            post: vec![],
        },
    }
}

pub(super) fn site_g24() -> uop::KernelSpec {
    let (t, c24) = (Dim::Sym("t"), Dim::Lit(24));
    let idx = Expr::fma(Expr::Col, Expr::ConstU32(24), Expr::Row);
    let term = Expr::mul(
        Expr::load(0, idx.clone()),
        Expr::mul(Expr::load(1, idx), Expr::load(2, Expr::Col)),
    );
    uop::KernelSpec {
        name: "site_g24",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("draw", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("dots", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("scale", DType::F32, Shape::Vec(t), Access::Read),
            uop::buf("g24", DType::F32, Shape::Vec(c24), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::RowReduce {
            rows: c24,
            cols: t,
            op: uop::ReduceOp::Sum,
            map_in: term,
            out_buf: 3,
            post: vec![],
        },
    }
}

fn site_ddots(dt: DType) -> uop::KernelSpec {
    let (t, c24, c4) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(4));
    let sc = Expr::load(1, Expr::Row);
    let ct = Expr::load(2, Expr::load(3, Expr::Col));
    let name = if dt == DType::Bf16 {
        "ddots_bf"
    } else {
        "site_ddots"
    };
    uop::KernelSpec {
        name,
        dims: vec!["t"],
        bufs: vec![
            uop::buf("draw", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("scale", DType::F32, Shape::Vec(t), Access::Read),
            uop::buf("ctrl", DType::F32, Shape::Vec(c4), Access::Read),
            uop::buf("c24_grp", DType::U32, Shape::Vec(c24), Access::Read),
            uop::buf("ddots", dt, Shape::Mat(t, c24), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: c24,
            stores: vec![(4, Expr::mul(Expr::mat(0), Expr::mul(sc, ct)))],
        },
    }
}

fn site_dscale() -> uop::KernelSpec {
    let (t, c24, c4) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(4));
    let ct = Expr::load(2, Expr::load(3, Expr::Col));
    uop::KernelSpec {
        name: "site_dscale",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("draw", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("dots", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("ctrl", DType::F32, Shape::Vec(c4), Access::Read),
            uop::buf("c24_grp", DType::U32, Shape::Vec(c24), Access::Read),
            uop::buf("ds", DType::F32, Shape::Vec(t), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::RowReduce {
            rows: t,
            cols: c24,
            op: uop::ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mul(Expr::mat(1), ct)),
            out_buf: 4,
            post: vec![],
        },
    }
}

/// weight-transport-free Kaczmarz pullback parameters for one `mHC-4` site
/// predictor (`pred`).
#[derive(Clone, Copy)]
pub struct SiteKacz<'a> {
    pub slot: update::KaczSlot,
    pub spec: kacz_m::KaczSpec,
    pub ctrl: ValId,
    pub gscale: ValId,
    pub ridx: &'a [ValId],
}

#[derive(Clone, Copy)]
pub struct MixBwd<'a> {
    pub d_xn: ValId,
    pub d_st_res: ValId,
    pub d_hpost: ValId,
    pub d_hres: ValId,
    pub t: u32,
    pub d: u32,
    pub st_bf: Option<DType>,
    pub nat: Option<(nat_m::NatSlots, f32, u32)>,
    pub kacz: Option<SiteKacz<'a>>,
}

fn mix_norm(
    ctx: emit::LowerCtx,
    site: slots::SiteSlots,
    sv: &slots::SiteSaved,
    mb: MixBwd<'_>,
) -> Result<(emit::LowerCtx, ValId, ValId), String> {
    let (t, d) = (mb.t, mb.d);
    let inv_d = 1.0 / (d as f32);
    let (ctx, r_dot) = ctx.scratch_vec(t, "mb_t")?;
    let (ctx, d_mixed) = ctx.scratch_mat(t, d, "mb_td")?;
    let (ctx, g_norm) = ctx.scratch_vec(d, "mb_d")?;
    let ctx = ctx.run(
        ops::rms_tangent(),
        vec![("m", t), ("n", d)],
        vec![inv_d, RMS_EPS],
        vec![sv.mixed, site.norm, mb.d_xn, sv.ss],
        vec![r_dot, d_mixed],
    );
    let ng_parts = if !ctx.sched.use_tensorops && ctx.sched.bm >= 64 {
        opt_ops::norm_parts(t)
    } else {
        None
    };
    let ctx = if let Some(parts) = ng_parts {
        let (ctx, g_part) = ctx.scratch_mat(parts, d, "mb_pd")?;
        ctx.run(
            opt_ops::norm_part(),
            vec![("parts", parts), ("chunk", t / parts), ("d", d)],
            vec![inv_d, RMS_EPS],
            vec![sv.mixed, mb.d_xn, sv.ss],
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
            vec![sv.mixed, mb.d_xn, sv.ss],
            vec![g_norm],
        )
    };
    Ok((ctx, d_mixed, g_norm))
}

fn mix_gates(
    ctx: emit::LowerCtx,
    mt: slots::MhcTbl,
    site: slots::SiteSlots,
    sv: &slots::SiteSaved,
    mb: MixBwd<'_>,
    d_mixed: ValId,
) -> Result<(emit::LowerCtx, [ValId; 4]), String> {
    let (t, d) = (mb.t, mb.d);
    let t4 = t.checked_mul(4).ok_or("mhc4 t4 overflow")?;
    let st_dt = mb.st_bf.unwrap_or(DType::F32);
    let v_t = emit::make_view(&[u64::from(t)], "mb_t")?;
    let v_24 = emit::make_view(&[24], "mb_24")?;
    let v_t24 = emit::make_view(&[u64::from(t), 24], "mb_t24")?;
    let (ctx, [d_lam_t, pdot, d_sc]) = ctx.scratch_n(BlockLayout::f32(), [v_t, v_t, v_t]);
    let (ctx, [g_bias, g24]) = ctx.scratch_n(BlockLayout::f32(), [v_24, v_24]);
    let (ctx, d_hpre) = ctx.scratch_mat(t, 4, "mb_t4")?;
    let (ctx, g_lam) = ctx.scratch_vec(1, "mb_1")?;
    let (ctx, d_rmat) = ctx.scratch_mat(t, 16, "mb_t16")?;
    let (ctx, d_raw) = ctx.scratch(BlockLayout::f32(), v_t24);
    let (ctx, g_ctrl) = ctx.scratch_vec(4, "mb_4")?;
    let (ctx, d_dots) = ctx.scratch_bf(mb.st_bf, v_t24);
    let ctx = ctx
        .run(
            upd_dhpost(st_dt),
            vec![("t4", t4), ("d", d), ("t", t)],
            vec![],
            vec![sv.st_in, d_mixed, mt.t4_t],
            vec![d_hpre],
        )
        .run(
            sink4_bwd(),
            vec![("t", t)],
            vec![],
            vec![mb.d_hres, sv.m0, site.ctrl, sv.hist_r, sv.hist_c],
            vec![d_rmat, d_lam_t],
        )
        .run(
            opt_ops::vec_sum(),
            vec![("n", t)],
            vec![1.0],
            vec![d_lam_t],
            vec![g_lam],
        )
        .run(
            pre_dot(),
            vec![("t", t)],
            vec![],
            vec![sv.hpre, d_hpre],
            vec![pdot],
        )
        .run(
            raw_pull(),
            vec![("t", t)],
            vec![],
            vec![
                d_hpre,
                sv.hpre,
                sv.pre_sig,
                pdot,
                d_rmat,
                mb.d_hpost,
                mt.c24_grp,
                mt.c24_k4,
                mt.c24_k16,
                sv.post_sig,
            ],
            vec![d_raw],
        )
        .run(
            site_gbias(),
            vec![("t", t)],
            vec![],
            vec![d_raw],
            vec![g_bias],
        )
        .run(
            site_g24(),
            vec![("t", t)],
            vec![],
            vec![d_raw, sv.dots, sv.scale],
            vec![g24],
        )
        .run(site_gctrl(), vec![], vec![], vec![g24, g_lam], vec![g_ctrl])
        .run(
            site_ddots(st_dt),
            vec![("t", t)],
            vec![],
            vec![d_raw, sv.scale, site.ctrl, mt.c24_grp],
            vec![d_dots],
        )
        .run(
            site_dscale(),
            vec![("t", t)],
            vec![],
            vec![d_raw, sv.dots, site.ctrl, mt.c24_grp],
            vec![d_sc],
        );
    Ok((ctx, [g_bias, g_ctrl, d_dots, d_sc]))
}

#[allow(clippy::too_many_arguments)]
fn pred_pull(
    ctx: emit::LowerCtx,
    site: slots::SiteSlots,
    sv: &slots::SiteSaved,
    mb: MixBwd<'_>,
    d_dots: ValId,
    d4: u32,
    dd_dt: DType,
    v_td4: semantics::arena::ViewSpec,
) -> Result<(emit::LowerCtx, ValId, Option<update::KaczSlot>), String> {
    let out_dt = (dd_dt != DType::F32).then_some(dd_dt);
    let mode = if let Some((slots, c_lam, spd_steps)) = mb.nat {
        pull::LinMode::Nat {
            slots,
            c_lam,
            spd_steps,
        }
    } else if let Some(sk) = mb.kacz {
        pull::LinMode::Kacz {
            slot: sk.slot,
            spec: sk.spec,
            ctrl: sk.ctrl,
            gscale: sk.gscale,
            ridx: sk.ridx,
        }
    } else {
        pull::LinMode::Backprop {
            w: site.pred.w,
            trans_w: true,
        }
    };
    pull::emit_linpull(
        ctx,
        mode,
        pull::LinArgs {
            batch: 1,
            seq: mb.t,
            in_dim: d4,
            out_dim: 24,
            x_act: sv.st_in,
            y_act: sv.dots,
            dy: d_dots,
            x_dt: mb.st_bf,
            y_dt: None,
            out_dt: if matches!(mode, pull::LinMode::Backprop { .. }) {
                mb.st_bf
            } else {
                out_dt
            },
            out_view: v_td4,
        },
    )
}

pub fn emit_mixbwd(
    ctx: emit::LowerCtx,
    mt: slots::MhcTbl,
    site: slots::SiteSlots,
    sv: &slots::SiteSaved,
    mb: MixBwd<'_>,
) -> Result<
    (
        emit::LowerCtx,
        ValId,
        slots::SiteGrads,
        Option<update::KaczSlot>,
    ),
    String,
> {
    let d4 = mb.d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let st_dt = mb.st_bf.unwrap_or(DType::F32);
    let st_lay = if mb.st_bf.is_some() {
        BlockLayout::f16()
    } else {
        BlockLayout::f32()
    };
    let dd_dt = if let Some((ns, _, _)) = mb.nat {
        emit::low_gemm(mb.st_bf, mb.t, d4, ns.k_tok * ns.r_blk, 1.0).unwrap_or(DType::F32)
    } else {
        emit::low_gemm(mb.st_bf, mb.t, d4, 24, 1.0).unwrap_or(DType::F32)
    };
    let (ctx, d_mixed, g_norm) = mix_norm(ctx, site, sv, mb)?;
    let (ctx, [g_bias, g_ctrl, d_dots, d_sc]) = mix_gates(ctx, mt, site, sv, mb, d_mixed)?;
    let v_td4 = emit::make_view(&[u64::from(mb.t), u64::from(d4)], "mb_td4")?;
    let (ctx, g_pred) = ctx.scratch_mat(d4, 24, "mb_gp")?;
    let (ctx, d_st_in) = ctx.scratch(st_lay, v_td4);
    let ctx = ctx.gemm(true, false, 1.0, 1, d4, 24, mb.t, sv.st_in, d_dots, g_pred)?;
    let (ctx, d_st_dots, kz_nxt) = pred_pull(ctx, site, sv, mb, d_dots, d4, dd_dt, v_td4)?;
    let ctx = ctx.run(
        site_dst(st_dt, dd_dt),
        vec![("t", mb.t), ("d", mb.d), ("d4", d4)],
        vec![-1.0 / (d4 as f32)],
        vec![
            mb.d_st_res,
            d_st_dots,
            sv.st_in,
            d_mixed,
            sv.hpre,
            sv.scale,
            d_sc,
        ],
        vec![d_st_in],
    );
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
        kz_nxt,
    ))
}
