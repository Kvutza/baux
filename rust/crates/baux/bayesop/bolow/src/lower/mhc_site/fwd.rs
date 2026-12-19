use super::slots::{MhcTbl, SiteSaved, SiteSlots};
use crate::lower::emit;
use crate::lower::readout::{RMS_EPS, sig_expr};
use ::ops::ops;
use ::plan::plan::ValId;
use ::uop::uop;
use ::uop::uop::{Access, DType, Dim, Expr, Shape, UnOp};
use alloc::string::String;
use alloc::vec;
use semantics::arena::BlockLayout;

/// Sinkhorn-Knopp iterations used by unified-IR `bomhc` (vs. `20` in legacy
/// Metal `fbt` and `[XWC+25]`). `mhc_site` also applies two BAUX modifications
/// to `[XWC+25]`: simplex-normalized `H_pre` and a learnable `control[3]`
/// identity blend `(1 - lambda) I_4 + lambda Sinkhorn(M_0)`.
pub const SINK_STEPS: usize = 8;

fn c(v: f32) -> Expr {
    Expr::c(v)
}

pub fn stream_mean(dt: DType) -> uop::KernelSpec {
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
    let avg = Expr::mul(c(0.25), Expr::add(Expr::add(s0, s1), Expr::add(s2, s3)));
    let name = if dt == DType::Bf16 {
        "st_mean_bf"
    } else {
        "stream_mean"
    };
    uop::KernelSpec {
        name,
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            uop::buf("st", dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("mean", DType::F32, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(1, avg)],
        },
    }
}

pub fn mean_pull(dt: DType) -> uop::KernelSpec {
    let (t, d4, d) = (Dim::Sym("t"), Dim::Sym("d4"), Dim::Sym("d"));
    let col_d = Expr::load(1, Expr::Col);
    let val = Expr::mul(
        c(0.25),
        Expr::load(0, Expr::fma(Expr::Row, Expr::dim(d), col_d)),
    );
    let name = if dt == DType::Bf16 {
        "mpull_bf"
    } else {
        "mean_pull"
    };
    uop::KernelSpec {
        name,
        dims: vec!["t", "d4", "d"],
        bufs: vec![
            uop::buf("dmean", DType::F32, Shape::Mat(t, d), Access::Read),
            uop::buf("d4_d", DType::U32, Shape::Vec(d4), Access::Read),
            uop::buf("dst", dt, Shape::Mat(t, d4), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: d4,
            stores: vec![(2, val)],
        },
    }
}

fn site_scale(dt: DType) -> uop::KernelSpec {
    let (t, d4) = (Dim::Sym("t"), Dim::Sym("d4"));
    let x = Expr::mat(0);
    let sc = Expr::un(UnOp::Rsqrt, Expr::add(Expr::RedVal, Expr::Param(1)));
    let name = if dt == DType::Bf16 {
        "scale_bf"
    } else {
        "site_scale"
    };
    uop::KernelSpec {
        name,
        dims: vec!["t", "d4"],
        bufs: vec![
            uop::buf("st", dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("ssq", DType::F32, Shape::Vec(t), Access::Write),
            uop::buf("scale", DType::F32, Shape::Vec(t), Access::Write),
        ],
        scalars: vec![uop::sp("inv_d4"), uop::sp("eps")],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::RowReduce {
            rows: t,
            cols: d4,
            op: uop::ReduceOp::Sum,
            map_in: Expr::mul(Expr::mul(x.clone(), x), Expr::Param(0)),
            out_buf: 1,
            post: vec![(2, sc)],
        },
    }
}

fn site_raw() -> uop::KernelSpec {
    let (t, c24, c4) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(4));
    let b = Expr::load(2, Expr::Col);
    let sc = Expr::load(1, Expr::Row);
    let grp = Expr::load(4, Expr::Col);
    let ct = Expr::load(3, grp);
    let raw = Expr::add(b, Expr::mul(Expr::mat(0), Expr::mul(sc, ct)));
    uop::KernelSpec {
        name: "site_raw",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("dots", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("scale", DType::F32, Shape::Vec(t), Access::Read),
            uop::buf("bias", DType::F32, Shape::Vec(c24), Access::Read),
            uop::buf("ctrl", DType::F32, Shape::Vec(c4), Access::Read),
            uop::buf("c24_grp", DType::U32, Shape::Vec(c24), Access::Read),
            uop::buf("raw", DType::F32, Shape::Mat(t, c24), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: c24,
            stores: vec![(5, raw)],
        },
    }
}

fn pre_sum() -> uop::KernelSpec {
    let (t, c24, c4) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(4));
    let r = Expr::load(0, Expr::fma(Expr::Row, Expr::ConstU32(24), Expr::Col));
    uop::KernelSpec {
        name: "pre_sum",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("raw", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("sum", DType::F32, Shape::Vec(t), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::RowReduce {
            rows: t,
            cols: c4,
            op: uop::ReduceOp::Sum,
            map_in: sig_expr(r),
            out_buf: 1,
            post: vec![],
        },
    }
}

fn site_hpre() -> uop::KernelSpec {
    let (t, c24, c4) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(4));
    let r = Expr::load(0, Expr::fma(Expr::Row, Expr::ConstU32(24), Expr::Col));
    let s = sig_expr(r);
    let h = Expr::div(s.clone(), Expr::max(Expr::load(1, Expr::Row), c(1.0e-20)));
    uop::KernelSpec {
        name: "site_hpre",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("raw", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("sum", DType::F32, Shape::Vec(t), Access::Read),
            uop::buf("sig", DType::F32, Shape::Mat(t, c4), Access::Write),
            uop::buf("hpre", DType::F32, Shape::Mat(t, c4), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: c4,
            stores: vec![(2, s), (3, h)],
        },
    }
}

fn site_hpost() -> uop::KernelSpec {
    let (t, c24, c4) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(4));
    let r = Expr::load(
        0,
        Expr::fma(
            Expr::Row,
            Expr::ConstU32(24),
            Expr::add(Expr::ConstU32(20), Expr::Col),
        ),
    );
    let s = sig_expr(r);
    uop::KernelSpec {
        name: "site_hpost",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("raw", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("sig", DType::F32, Shape::Mat(t, c4), Access::Write),
            uop::buf("hpost", DType::F32, Shape::Mat(t, c4), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: c4,
            stores: vec![(1, s.clone()), (2, Expr::mul(c(2.0), s))],
        },
    }
}

fn sink_max() -> uop::KernelSpec {
    let (t, c24, c16) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(16));
    let r = Expr::load(
        0,
        Expr::fma(
            Expr::Row,
            Expr::ConstU32(24),
            Expr::add(Expr::ConstU32(4), Expr::Col),
        ),
    );
    uop::KernelSpec {
        name: "sink_max",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("raw", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("mx", DType::F32, Shape::Vec(t), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::RowReduce {
            rows: t,
            cols: c16,
            op: uop::ReduceOp::Max,
            map_in: r,
            out_buf: 1,
            post: vec![],
        },
    }
}

fn sink_exp() -> uop::KernelSpec {
    let (t, c24, c16) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(16));
    let r = Expr::load(
        0,
        Expr::fma(
            Expr::Row,
            Expr::ConstU32(24),
            Expr::add(Expr::ConstU32(4), Expr::Col),
        ),
    );
    let shifted = Expr::max(Expr::sub(r, Expr::load(1, Expr::Row)), c(-80.0));
    uop::KernelSpec {
        name: "sink_exp",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("raw", DType::F32, Shape::Mat(t, c24), Access::Read),
            uop::buf("mx", DType::F32, Shape::Vec(t), Access::Read),
            uop::buf("m0", DType::F32, Shape::Mat(t, c16), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: c16,
            stores: vec![(2, Expr::un(UnOp::Exp, shifted))],
        },
    }
}

fn sink4_fwd() -> uop::KernelSpec {
    let (t, c16, c4) = (Dim::Sym("t"), Dim::Lit(16), Dim::Lit(4));
    let cs = Dim::Lit(SINK_STEPS as u32);
    uop::KernelSpec {
        name: "sink4_fwd",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("m0", DType::F32, Shape::Mat(t, c16), Access::Read),
            uop::buf("ctrl", DType::F32, Shape::Vec(c4), Access::Read),
            uop::buf("hres", DType::F32, Shape::Mat(t, c16), Access::Write),
            uop::buf(
                "hist_r",
                DType::F32,
                Shape::BatchedMat(cs, t, c16),
                Access::Write,
            ),
            uop::buf(
                "hist_c",
                DType::F32,
                Shape::BatchedMat(cs, t, c16),
                Access::Write,
            ),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Sink4 {
            tokens: t,
            steps: SINK_STEPS as u32,
            backward: false,
        },
    }
}

fn stream_mix(dt: DType) -> uop::KernelSpec {
    let (t, d, d4, c4) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("d4"), Dim::Lit(4));
    let sb = Expr::mul(Expr::Row, Expr::dim(d4));
    let hb = Expr::mul(Expr::Row, Expr::ConstU32(4));
    let t0 = Expr::mul(
        Expr::load(1, hb.clone()),
        Expr::load(0, Expr::add(sb.clone(), Expr::Col)),
    );
    let t1 = Expr::mul(
        Expr::load(1, Expr::add(hb.clone(), Expr::ConstU32(1))),
        Expr::load(0, Expr::add(sb.clone(), Expr::add(Expr::dim(d), Expr::Col))),
    );
    let t2 = Expr::mul(
        Expr::load(1, Expr::add(hb.clone(), Expr::ConstU32(2))),
        Expr::load(
            0,
            Expr::add(
                sb.clone(),
                Expr::fma(Expr::ConstU32(2), Expr::dim(d), Expr::Col),
            ),
        ),
    );
    let t3 = Expr::mul(
        Expr::load(1, Expr::add(hb, Expr::ConstU32(3))),
        Expr::load(
            0,
            Expr::add(sb, Expr::fma(Expr::ConstU32(3), Expr::dim(d), Expr::Col)),
        ),
    );
    let name = if dt == DType::Bf16 {
        "st_mix_bf"
    } else {
        "stream_mix"
    };
    uop::KernelSpec {
        name,
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            uop::buf("st", dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("hpre", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("mixed", DType::F32, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(2, Expr::add(Expr::add(t0, t1), Expr::add(t2, t3)))],
        },
    }
}

pub fn raw_pull() -> uop::KernelSpec {
    let (t, c24, c16, c4) = (Dim::Sym("t"), Dim::Lit(24), Dim::Lit(16), Dim::Lit(4));
    let (grp, k4, k16) = (
        Expr::load(6, Expr::Col),
        Expr::load(7, Expr::Col),
        Expr::load(8, Expr::Col),
    );
    let i4 = Expr::fma(Expr::Row, Expr::ConstU32(4), k4);
    let i16 = Expr::fma(Expr::Row, Expr::ConstU32(16), k16);
    let (dh, hp, ps, pd) = (
        Expr::load(0, i4.clone()),
        Expr::load(1, i4.clone()),
        Expr::load(2, i4.clone()),
        Expr::load(3, Expr::Row),
    );
    let g0 = Expr::mul(Expr::sub(dh, pd), Expr::mul(hp, Expr::sub(c(1.0), ps)));
    let g1 = Expr::load(4, i16);
    let (dpo, pos) = (Expr::load(5, i4.clone()), Expr::load(9, i4));
    let g2 = Expr::mul(
        c(2.0),
        Expr::mul(dpo, Expr::mul(pos.clone(), Expr::sub(c(1.0), pos))),
    );
    let out = Expr::sel(
        Expr::sub(grp.clone(), c(1.5)),
        g2,
        Expr::sel(Expr::sub(grp, c(0.5)), g1, g0),
    );
    uop::KernelSpec {
        name: "raw_pull",
        dims: vec!["t"],
        bufs: vec![
            uop::buf("dhpre", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("hpre", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("psig", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("pdot", DType::F32, Shape::Vec(t), Access::Read),
            uop::buf("drmat", DType::F32, Shape::Mat(t, c16), Access::Read),
            uop::buf("dhpost", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("c24_grp", DType::U32, Shape::Vec(c24), Access::Read),
            uop::buf("c24_k4", DType::U32, Shape::Vec(c24), Access::Read),
            uop::buf("c24_k16", DType::U32, Shape::Vec(c24), Access::Read),
            uop::buf("postsig", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("draw", DType::F32, Shape::Mat(t, c24), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: c24,
            stores: vec![(10, out)],
        },
    }
}

pub fn site_gctrl() -> uop::KernelSpec {
    let (c24, c4, one) = (Dim::Lit(24), Dim::Lit(4), Dim::Lit(1));
    let sum_range = |lo: u32, hi: u32| -> Expr {
        let mut acc = Expr::load(0, Expr::ConstU32(lo));
        for k in (lo + 1)..hi {
            acc = Expr::add(acc, Expr::load(0, Expr::ConstU32(k)));
        }
        acc
    };
    let (s0, s1, s2, s3) = (
        sum_range(0, 4),
        sum_range(4, 20),
        sum_range(20, 24),
        Expr::load(1, Expr::ConstU32(0)),
    );
    let out = Expr::sel(
        Expr::sub(Expr::Row, c(2.5)),
        s3,
        Expr::sel(
            Expr::sub(Expr::Row, c(1.5)),
            s2,
            Expr::sel(Expr::sub(Expr::Row, c(0.5)), s1, s0),
        ),
    );
    uop::KernelSpec {
        name: "site_gctrl",
        dims: vec![],
        bufs: vec![
            uop::buf("g24", DType::F32, Shape::Vec(c24), Access::Read),
            uop::buf("glam", DType::F32, Shape::Vec(one), Access::Read),
            uop::buf("gctrl", DType::F32, Shape::Vec(c4), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: c4,
            cols: one,
            stores: vec![(2, out)],
        },
    }
}

fn site_gates(
    ctx: emit::LowerCtx,
    mt: MhcTbl,
    site: SiteSlots,
    st_in: ValId,
    t: u32,
    d4: u32,
    st_dt: DType,
) -> Result<(emit::LowerCtx, [ValId; 8]), String> {
    let v_t = emit::make_view(&[u64::from(t)], "sf_t")?;
    let v_t24 = emit::make_view(&[u64::from(t), 24], "sf_t24")?;
    let v_t4 = emit::make_view(&[u64::from(t), 4], "sf_t4")?;
    let (ctx, [ssq, scale, psum, mmax]) = ctx.scratch_n(BlockLayout::f32(), [v_t, v_t, v_t, v_t]);
    let (ctx, [dots, raw]) = ctx.scratch_n(BlockLayout::f32(), [v_t24, v_t24]);
    let (ctx, [pre_sig, hpre, post_sig, hpost]) =
        ctx.scratch_n(BlockLayout::f32(), [v_t4, v_t4, v_t4, v_t4]);
    let (ctx, m0) = ctx.scratch_mat(t, 16, "sf_t16")?;
    let ctx = ctx
        .run(
            site_scale(st_dt),
            vec![("t", t), ("d4", d4)],
            vec![1.0 / (d4 as f32), RMS_EPS],
            vec![st_in],
            vec![ssq, scale],
        )
        .gemm(false, false, 1.0, 1, t, 24, d4, st_in, site.pred.w, dots)?
        .run(
            site_raw(),
            vec![("t", t)],
            vec![],
            vec![dots, scale, site.bias, site.ctrl, mt.c24_grp],
            vec![raw],
        )
        .run(pre_sum(), vec![("t", t)], vec![], vec![raw], vec![psum])
        .run(
            site_hpre(),
            vec![("t", t)],
            vec![],
            vec![raw, psum],
            vec![pre_sig, hpre],
        )
        .run(
            site_hpost(),
            vec![("t", t)],
            vec![],
            vec![raw],
            vec![post_sig, hpost],
        )
        .run(sink_max(), vec![("t", t)], vec![], vec![raw], vec![mmax])
        .run(
            sink_exp(),
            vec![("t", t)],
            vec![],
            vec![raw, mmax],
            vec![m0],
        );
    Ok((ctx, [scale, dots, raw, pre_sig, hpre, post_sig, hpost, m0]))
}

#[allow(clippy::too_many_arguments)]
pub fn emit_sitefwd(
    ctx: emit::LowerCtx,
    mt: MhcTbl,
    site: SiteSlots,
    st_in: ValId,
    t: u32,
    d: u32,
    xn_dt: Option<DType>,
    st_dt: DType,
) -> Result<(emit::LowerCtx, ValId, SiteSaved), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let (ctx, [scale, dots, raw, pre_sig, hpre, post_sig, hpost, m0]) =
        site_gates(ctx, mt, site, st_in, t, d4, st_dt)?;
    let v_st16 = emit::make_view(&[SINK_STEPS as u64, u64::from(t), 16], "sf_st16")?;
    let v_td = emit::make_view(&[u64::from(t), u64::from(d)], "sf_td")?;
    let (ctx, hres) = ctx.scratch_mat(t, 16, "sf_t16")?;
    let (ctx, [hist_r, hist_c]) = ctx.scratch_n(BlockLayout::f32(), [v_st16, v_st16]);
    let (ctx, mixed) = ctx.scratch(BlockLayout::f32(), v_td);
    let (ctx, ss) = ctx.scratch_vec(t, "sf_t")?;
    let (ctx, xn) = ctx.scratch_bf(xn_dt, v_td);
    let mut rms_spec = ops::rms_norm();
    if let Some(dt) = xn_dt {
        rms_spec.name = if dt == DType::Bf16 {
            "rms_norm_bf16"
        } else {
            "rms_norm_h16"
        };
        rms_spec.bufs[3].dtype = dt;
    }
    let ctx = ctx
        .run(
            sink4_fwd(),
            vec![("t", t)],
            vec![],
            vec![m0, site.ctrl],
            vec![hres, hist_r, hist_c],
        )
        .run(
            stream_mix(st_dt),
            vec![("t", t), ("d", d), ("d4", d4)],
            vec![],
            vec![st_in, hpre],
            vec![mixed],
        )
        .run(
            rms_spec,
            vec![("m", t), ("n", d)],
            vec![1.0 / (d as f32), RMS_EPS],
            vec![mixed, site.norm],
            vec![ss, xn],
        );
    Ok((
        ctx,
        xn,
        SiteSaved {
            st_in,
            scale,
            dots,
            raw,
            pre_sig,
            hpre,
            post_sig,
            hpost,
            m0,
            hist_r,
            hist_c,
            hres,
            mixed,
            xn,
            ss,
        },
    ))
}
