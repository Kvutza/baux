use crate::lower::routed::KaczFlag;
use crate::lower::{emit, opt_sub, readout, update};
use ::executor::target::{CTRL_NLR, State, Target};
use ::ops::ops;
use ::plan::plan::{PlanBuilder, ValId};
use ::uop::uop;
use ::uop::uop::{Access, DType, Dim, Expr, Shape};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::real::Real;

/// Persistent SSA handles for one `mHC-4` site (`attn` or `moe`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteSlots {
    pub pred: update::MatSlot,
    pub bias: ValId,
    pub bias_m: ValId,
    pub bias_v: Option<ValId>,
    pub ctrl: ValId,
    pub ctrl_m: ValId,
    pub ctrl_v: Option<ValId>,
    pub norm: ValId,
    pub norm_m: ValId,
    pub norm_v: Option<ValId>,
}

/// Shared static lookup tables for 4-stream Sinkhorn kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MhcTbl {
    pub d4_s: ValId,
    pub d4_d: ValId,
    pub c24_grp: ValId,
    pub c24_k4: ValId,
    pub c24_k16: ValId,
    pub s16_r: ValId,
    pub s16_c: ValId,
    pub s16_eye: ValId,
    pub t4_t: ValId,
    pub t4_s: ValId,
    pub t16_t: ValId,
    pub t16_i: ValId,
    pub t16_j: ValId,
}

#[derive(Clone, Copy)]
pub struct SiteSaved {
    pub st_in: ValId,
    pub scale: ValId,
    pub dots: ValId,
    pub raw: ValId,
    pub pre_sig: ValId,
    pub hpre: ValId,
    pub post_sig: ValId,
    pub hpost: ValId,
    pub m0: ValId,
    pub hist_r: ValId,
    pub hist_c: ValId,
    pub hres: ValId,
    pub mixed: ValId,
    pub xn: ValId,
    pub ss: ValId,
}

#[derive(Clone, Copy)]
pub struct SiteGrads {
    pub g_pred: ValId,
    pub pred_x: ValId,
    pub pred_dy: ValId,
    pub g_bias: ValId,
    pub g_ctrl: ValId,
    pub g_norm: ValId,
}

#[derive(Clone, Copy)]
pub struct SiteStep {
    pub opt: update::OptSpec,
    pub norm: update::NormKind,
    pub norm_beta: f32,
    pub norm_decay: f32,
    pub ctrl: ValId,
    pub gscale: ValId,
    pub bc1: ValId,
    pub bc2: ValId,
    pub t: u32,
    pub d: u32,
}

pub fn alloc_site(
    b: PlanBuilder,
    d: u32,
    opt: update::OptSpec,
    norm_kind: update::NormKind,
    kacz: KaczFlag,
) -> Result<(PlanBuilder, SiteSlots), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let (with_kacz, kacz_vel) = match kacz {
        KaczFlag::Off => (false, false),
        KaczFlag::Plain => (true, false),
        KaczFlag::Vel => (true, true),
    };
    let (b, pred) = update::alloc_mat(
        b,
        1,
        d4,
        24,
        opt,
        update::MatFlags {
            residual: false,
            mnd: opt.default_mnd(),
            kacz: with_kacz,
            kacz_vel,
        },
    )?;
    let v24 = emit::make_view(&[24], "ms_24")?;
    let v4 = emit::make_view(&[4], "ms_4")?;
    let vd = emit::make_view(&[u64::from(d)], "ms_d")?;
    let (b, [bias, bias_m, ctrl, ctrl_m, norm, norm_m]) =
        emit::pers_many(b, [v24, v24, v4, v4, vd, vd]);
    let (b, bias_v, ctrl_v, norm_v) = if matches!(norm_kind, update::NormKind::VecNorm) {
        (b, None, None, None)
    } else {
        let (b, [bv, cv, nv]) = emit::pers_many(b, [v24, v4, vd]);
        (b, Some(bv), Some(cv), Some(nv))
    };
    Ok((
        b,
        SiteSlots {
            pred,
            bias,
            bias_m,
            bias_v,
            ctrl,
            ctrl_m,
            ctrl_v,
            norm,
            norm_m,
            norm_v,
        },
    ))
}

pub fn init_site<T: Target>(
    st: &mut State<T>,
    rng: readout::SplitRng,
    site: SiteSlots,
    d: u32,
    num_visits: usize,
) -> Result<readout::SplitRng, T::Err> {
    let d4 = (d as usize) * 4;
    let (rng, raw) = rng.normals(d4 * 24, 1.0);
    let w = readout::sphere_cols(raw, d4, 24, 1.0);
    st.write_f32(site.pred.w, &w)?;
    update::init_cond(st, site.pred)?;
    let mut bias = vec![0.0f32; 24];
    let neg_ln3 = -(Real::ln(3.0) as f32);
    for b in &mut bias[..4] {
        *b = neg_ln3;
    }
    st.write_f32(site.bias, &bias)?;
    let pc = (1.0 / Real::sqrt(d4 as f64)) as f32;
    let sites = (2 * num_visits.max(1)) as f32;
    let lam = 1.0 / (8.0 * sites);
    st.write_f32(site.ctrl, &[pc, pc, pc, lam])?;
    st.write_f32(site.norm, &vec![1.0f32; d as usize])?;
    Ok(rng)
}

pub fn alloc_mtbl(b: PlanBuilder, t: u32, d: u32) -> Result<(PlanBuilder, MhcTbl), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let t4 = t.checked_mul(4).ok_or("mhc4 t4 overflow")?;
    let t16 = t.checked_mul(16).ok_or("mhc4 t16 overflow")?;
    let vd4 = emit::make_view(&[u64::from(d4)], "mt_d4")?;
    let v24 = emit::make_view(&[24], "mt_24")?;
    let v16 = emit::make_view(&[16], "mt_16")?;
    let vt4 = emit::make_view(&[u64::from(t4)], "mt_t4")?;
    let vt16 = emit::make_view(&[u64::from(t16)], "mt_t16")?;
    let (b, ids) = emit::pers_many(
        b,
        [
            vd4, vd4, v24, v24, v24, v16, v16, v16, vt4, vt4, vt16, vt16, vt16,
        ],
    );
    Ok((
        b,
        MhcTbl {
            d4_s: ids[0],
            d4_d: ids[1],
            c24_grp: ids[2],
            c24_k4: ids[3],
            c24_k16: ids[4],
            s16_r: ids[5],
            s16_c: ids[6],
            s16_eye: ids[7],
            t4_t: ids[8],
            t4_s: ids[9],
            t16_t: ids[10],
            t16_i: ids[11],
            t16_j: ids[12],
        },
    ))
}

pub fn write_mtbl<T: Target>(st: &mut State<T>, mt: MhcTbl, t: u32, d: u32) -> Result<(), T::Err> {
    let (du, tu) = (d as usize, t as usize);
    let d4_s: Vec<u32> = (0..4 * du).map(|i| (i / du) as u32).collect();
    let d4_d: Vec<u32> = (0..4 * du).map(|i| (i % du) as u32).collect();
    st.write_u32(mt.d4_s, &d4_s)?;
    st.write_u32(mt.d4_d, &d4_d)?;

    let (mut c24_grp, mut c24_k4, mut c24_k16) = ([0u32; 24], [0u32; 24], [0u32; 24]);
    for c_i in 0..24 {
        if c_i < 4 {
            c24_grp[c_i] = 0;
            c24_k4[c_i] = c_i as u32;
        } else if c_i < 20 {
            c24_grp[c_i] = 1;
            c24_k16[c_i] = (c_i - 4) as u32;
        } else {
            c24_grp[c_i] = 2;
            c24_k4[c_i] = (c_i - 20) as u32;
        }
    }
    st.write_u32(mt.c24_grp, &c24_grp)?;
    st.write_u32(mt.c24_k4, &c24_k4)?;
    st.write_u32(mt.c24_k16, &c24_k16)?;

    let s16_r: Vec<u32> = (0..16).map(|i| (i / 4) as u32).collect();
    let s16_c: Vec<u32> = (0..16).map(|i| (i % 4) as u32).collect();
    let s16_eye: Vec<f32> = (0..16)
        .map(|i| if i / 4 == i % 4 { 1.0 } else { 0.0 })
        .collect();
    st.write_u32(mt.s16_r, &s16_r)?;
    st.write_u32(mt.s16_c, &s16_c)?;
    st.write_f32(mt.s16_eye, &s16_eye)?;

    let t4_t: Vec<u32> = (0..4 * tu).map(|i| (i / 4) as u32).collect();
    let t4_s: Vec<u32> = (0..4 * tu).map(|i| (i % 4) as u32).collect();
    st.write_u32(mt.t4_t, &t4_t)?;
    st.write_u32(mt.t4_s, &t4_s)?;

    let t16_t: Vec<u32> = (0..16 * tu).map(|i| (i / 16) as u32).collect();
    let t16_i: Vec<u32> = (0..16 * tu).map(|i| ((i % 16) / 4) as u32).collect();
    let t16_j: Vec<u32> = (0..16 * tu).map(|i| (i % 4) as u32).collect();
    st.write_u32(mt.t16_t, &t16_t)?;
    st.write_u32(mt.t16_i, &t16_i)?;
    st.write_u32(mt.t16_j, &t16_j)
}

pub fn stream_init(dt: DType) -> uop::KernelSpec {
    let (t, d4, d) = (Dim::Sym("t"), Dim::Sym("d4"), Dim::Sym("d"));
    let col_d = Expr::load(1, Expr::Col);
    let val = Expr::load(0, Expr::fma(Expr::Row, Expr::dim(d), col_d));
    let name = if dt == DType::Bf16 {
        "st_init_bf"
    } else {
        "stream_init"
    };
    uop::KernelSpec {
        name,
        dims: vec!["t", "d4", "d"],
        bufs: vec![
            uop::buf("x0", DType::F32, Shape::Mat(t, d), Access::Read),
            uop::buf("d4_d", DType::U32, Shape::Vec(d4), Access::Read),
            uop::buf("out", dt, Shape::Mat(t, d4), Access::Write),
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

pub fn stream_sum(dt: DType) -> uop::KernelSpec {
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
    let name = if dt == DType::Bf16 {
        "st_sum_bf"
    } else {
        "stream_sum"
    };
    uop::KernelSpec {
        name,
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            uop::buf("dst", dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("dx0", DType::F32, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(1, Expr::add(Expr::add(s0, s1), Expr::add(s2, s3)))],
        },
    }
}

fn mhc_upd(dt: DType) -> uop::KernelSpec {
    let (t, d, d4) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("d4"));
    let (c16, c4) = (Dim::Lit(16), Dim::Lit(4));
    let name = if dt == DType::Bf16 {
        "mhc_updbf"
    } else {
        "mhc_upd"
    };
    uop::KernelSpec {
        name,
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            uop::buf("st", dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("branch", DType::F32, Shape::Mat(t, d), Access::Read),
            uop::buf("hres", DType::F32, Shape::Mat(t, c16), Access::Read),
            uop::buf("hpost", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("out", dt, Shape::Mat(t, d4), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule {
            threads: 256,
            ..uop::TileSchedule::default()
        },
        pattern: uop::Pattern::MhcUpd {
            tokens: t,
            dim: d,
            op: uop::MhcOp::Fwd,
        },
    }
}

fn mhc_bwd(st_dt: DType, dbr_dt: DType) -> uop::KernelSpec {
    let (t, d, d4) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("d4"));
    let (c16, c4) = (Dim::Lit(16), Dim::Lit(4));
    let name = match (st_dt, dbr_dt) {
        (DType::Bf16, DType::Bf16) => "mhc_bwdbo",
        (DType::Bf16, _) => "mhc_bwdbf",
        (_, DType::Bf16) => "mhc_bwdb",
        _ => "mhc_bwd",
    };
    uop::KernelSpec {
        name,
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            uop::buf("dout", st_dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("st_in", st_dt, Shape::Mat(t, d4), Access::Read),
            uop::buf("branch", DType::F32, Shape::Mat(t, d), Access::Read),
            uop::buf("hres", DType::F32, Shape::Mat(t, c16), Access::Read),
            uop::buf("hpost", DType::F32, Shape::Mat(t, c4), Access::Read),
            uop::buf("dst", st_dt, Shape::Mat(t, d4), Access::Write),
            uop::buf("dbr", dbr_dt, Shape::Mat(t, d), Access::Write),
            uop::buf("dhpost", DType::F32, Shape::Mat(t, c4), Access::Write),
            uop::buf("dhres", DType::F32, Shape::Mat(t, c16), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule {
            threads: 128,
            ..uop::TileSchedule::default()
        },
        pattern: uop::Pattern::MhcUpd {
            tokens: t,
            dim: d,
            op: uop::MhcOp::Bwd,
        },
    }
}

pub fn emit_siteupd(
    ctx: emit::LowerCtx,
    sv: &SiteSaved,
    branch: ValId,
    t: u32,
    d: u32,
    st_bf: Option<DType>,
) -> Result<(emit::LowerCtx, ValId), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let v_td4 = emit::make_view(&[u64::from(t), u64::from(d4)], "su_td4")?;
    let (ctx, st_out) = ctx.scratch_bf(st_bf, v_td4);
    let ctx = ctx.run(
        mhc_upd(st_bf.unwrap_or(DType::F32)),
        vec![("t", t), ("d", d), ("d4", d4)],
        vec![],
        vec![sv.st_in, branch, sv.hres, sv.hpost],
        vec![st_out],
    );
    Ok((ctx, st_out))
}

#[allow(clippy::too_many_arguments)]
pub fn emit_updbwd(
    ctx: emit::LowerCtx,
    sv: &SiteSaved,
    branch: ValId,
    d_out: ValId,
    t: u32,
    d: u32,
    st_bf: Option<DType>,
    dbr_bf: Option<DType>,
) -> Result<(emit::LowerCtx, [ValId; 4]), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let v_td4 = emit::make_view(&[u64::from(t), u64::from(d4)], "ub_td4")?;
    let v_td = emit::make_view(&[u64::from(t), u64::from(d)], "ub_td")?;
    let st_lay = if st_bf.is_some() {
        BlockLayout::f16()
    } else {
        BlockLayout::f32()
    };
    let (ctx, d_st_res) = ctx.scratch(st_lay, v_td4);
    let (ctx, d_branch) = ctx.scratch_bf(dbr_bf, v_td);
    let (ctx, d_hpost) = ctx.scratch_mat(t, 4, "ub_t4")?;
    let (ctx, d_hres) = ctx.scratch_mat(t, 16, "ub_t16")?;
    let ctx = ctx.run(
        mhc_bwd(st_bf.unwrap_or(DType::F32), dbr_bf.unwrap_or(DType::F32)),
        vec![("t", t), ("d", d), ("d4", d4)],
        vec![],
        vec![d_out, sv.st_in, branch, sv.hres, sv.hpost],
        vec![d_st_res, d_branch, d_hpost, d_hres],
    );
    Ok((ctx, [d_branch, d_st_res, d_hpost, d_hres]))
}

pub fn accum_opt(
    ctx: emit::LowerCtx,
    prev: Option<ValId>,
    cur: ValId,
    m: u32,
    n: u32,
) -> Result<(emit::LowerCtx, ValId), String> {
    let Some(p) = prev else {
        return Ok((ctx, cur));
    };
    let (ctx, sum) = ctx.scratch_mat(m, n, "ac_g")?;
    let ctx = ctx.run(
        ops::axpby(),
        vec![("m", m), ("n", n)],
        vec![1.0, 1.0, 0.0],
        vec![p, cur],
        vec![sum],
    );
    Ok((ctx, sum))
}

pub fn accum_site(
    ctx: emit::LowerCtx,
    prev: Option<SiteGrads>,
    cur: SiteGrads,
    d: u32,
) -> Result<(emit::LowerCtx, SiteGrads), String> {
    let Some(p) = prev else {
        return Ok((ctx, cur));
    };
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let (ctx, g_pred) = accum_opt(ctx, Some(p.g_pred), cur.g_pred, d4, 24)?;
    let (ctx, g_bias) = accum_opt(ctx, Some(p.g_bias), cur.g_bias, 24, 1)?;
    let (ctx, g_ctrl) = accum_opt(ctx, Some(p.g_ctrl), cur.g_ctrl, 4, 1)?;
    let (ctx, g_norm) = accum_opt(ctx, Some(p.g_norm), cur.g_norm, d, 1)?;
    Ok((
        ctx,
        SiteGrads {
            g_pred,
            pred_x: cur.pred_x,
            pred_dy: cur.pred_dy,
            g_bias,
            g_ctrl,
            g_norm,
        },
    ))
}

fn site_vec(
    ctx: emit::LowerCtx,
    site: SiteSlots,
    gs: SiteGrads,
    st: SiteStep,
) -> Result<emit::LowerCtx, String> {
    if matches!(st.norm, update::NormKind::VecNorm) {
        let beta = st.norm_beta;
        let decay = st.norm_decay;
        let ctx = opt_sub::emit_pvec(
            ctx,
            24,
            beta,
            decay,
            site.bias,
            site.bias_m,
            gs.g_bias,
            st.ctrl,
            st.gscale,
        )?;
        let ctx = opt_sub::emit_pvec(
            ctx,
            4,
            beta,
            decay,
            site.ctrl,
            site.ctrl_m,
            gs.g_ctrl,
            st.ctrl,
            st.gscale,
        )?;
        return opt_sub::emit_pvec(
            ctx,
            st.d,
            beta,
            decay,
            site.norm,
            site.norm_m,
            gs.g_norm,
            st.ctrl,
            st.gscale,
        );
    }
    let bv = site.bias_v.ok_or("missing site bias_v")?;
    let cv = site.ctrl_v.ok_or("missing site ctrl_v")?;
    let nv = site.norm_v.ok_or("missing site norm_v")?;
    let (ctx, [b_w1, b_m1, b_v1, c_w1, c_m1, c_v1, n_w1, n_m1, n_v1]) = ctx.linear_n([
        site.bias,
        site.bias_m,
        bv,
        site.ctrl,
        site.ctrl_m,
        cv,
        site.norm,
        site.norm_m,
        nv,
    ])?;
    Ok(ctx
        .run(
            readout::gated_adam(),
            vec![("m", 24), ("n", 1)],
            vec![
                st.norm_beta,
                readout::ADAM_BV,
                0.5,
                st.norm_decay,
                readout::ADAM_EPS,
                CTRL_NLR as f32,
            ],
            vec![
                site.bias,
                site.bias_m,
                bv,
                gs.g_bias,
                st.ctrl,
                st.gscale,
                st.bc1,
                st.bc2,
            ],
            vec![b_w1, b_m1, b_v1],
        )
        .run(
            readout::gated_adam(),
            vec![("m", 4), ("n", 1)],
            vec![
                st.norm_beta,
                readout::ADAM_BV,
                0.1,
                st.norm_decay,
                readout::ADAM_EPS,
                CTRL_NLR as f32,
            ],
            vec![
                site.ctrl,
                site.ctrl_m,
                cv,
                gs.g_ctrl,
                st.ctrl,
                st.gscale,
                st.bc1,
                st.bc2,
            ],
            vec![c_w1, c_m1, c_v1],
        )
        .run(
            readout::gated_adam(),
            vec![("m", st.d), ("n", 1)],
            vec![
                st.norm_beta,
                readout::ADAM_BV,
                0.5,
                st.norm_decay,
                readout::ADAM_EPS,
                CTRL_NLR as f32,
            ],
            vec![
                site.norm,
                site.norm_m,
                nv,
                gs.g_norm,
                st.ctrl,
                st.gscale,
                st.bc1,
                st.bc2,
            ],
            vec![n_w1, n_m1, n_v1],
        ))
}

pub fn step_site(
    ctx: emit::LowerCtx,
    site: SiteSlots,
    gs: SiteGrads,
    st: SiteStep,
) -> Result<emit::LowerCtx, String> {
    let (sched, dt) = (ctx.sched, ctx.gemm_dt);
    let (b, bag, mut casts) = ctx.into_parts();
    let (b, bag) = update::emit_matstep(
        b,
        bag,
        &mut casts,
        sched,
        site.pred,
        st.opt,
        gs.g_pred,
        Some((gs.pred_x, gs.pred_dy, st.t)),
        st.ctrl,
        st.gscale,
    )?;
    let ctx = emit::LowerCtx::new(b, bag, casts, sched, dt);
    site_vec(ctx, site, gs, st)
}
