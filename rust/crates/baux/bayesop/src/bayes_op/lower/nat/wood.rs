//! Woodbury rank-`k` spike-whitened inverse (`PolyPolar.woodnat_exact`,
//! `LogCov.wood_orth_inv`) and exact small-`d` (`d <= 24`) ridge OLS for
//! full-sample Stein-EKI (`0 B` persistent state, `0` `O(d^3)` inverse).

use alloc::string::String;
use alloc::vec;

use super::NatArgs;
use crate::lower::emit::{LowerCtx, low_gemm, make_view};
use baux_ir::ops;
use baux_ir::plan::ValId;
use baux_ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};
use baux_semantics::arena::BlockLayout;

const SPIKE_K: u32 = 8;

fn spd_tile(ctx: &LowerCtx, dim: u32) -> TileSchedule {
    TileSchedule {
        bm: if dim <= 16 && !ctx.sched.use_tensorops {
            16
        } else {
            32
        },
        bn: if dim <= 16 && !ctx.sched.use_tensorops {
            16
        } else {
            32
        },
        relax_fp: matches!(ctx.gemm_dt, Some(DType::F16 | DType::Bf16)) && !ctx.sched.use_tensorops,
        ..TileSchedule::default()
    }
}

/// Deterministic smooth full-rank Gaussian RBF probe frame `Q_0 [m, k]`
/// (`0 B` persistent storage, works for arbitrary runtime `m`).
#[must_use]
pub fn nat_probe() -> KernelSpec {
    let (m, k) = (Dim::Sym("m"), Dim::Sym("k"));
    let u = Expr::sub(
        Expr::mul(
            Expr::add(Expr::Row, Expr::c(0.5)),
            Expr::div(Expr::c(2.0), Expr::dim(m)),
        ),
        Expr::c(1.0),
    );
    let sc = Expr::sub(
        Expr::mul(
            Expr::add(Expr::Col, Expr::c(0.5)),
            Expr::div(Expr::c(2.0), Expr::dim(k)),
        ),
        Expr::c(1.0),
    );
    let diff = Expr::sub(u, sc);
    let val = Expr::un(
        UnOp::Exp,
        Expr::mul(Expr::c(-16.0), Expr::mul(diff.clone(), diff)),
    );
    KernelSpec {
        name: "nt_probe",
        dims: vec!["m", "k"],
        bufs: vec![buf("q0", DType::F32, Shape::Mat(m, k), Access::Write)],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: k,
            stores: vec![(0, val)],
        },
    }
}

/// Synthesizes `[d, d]` identity matrix `I_d` on device (`0 B` persistent
/// state).
#[must_use]
pub fn nat_eye() -> KernelSpec {
    let d = Dim::Sym("d");
    let is_d = Expr::sub(
        Expr::c(0.5),
        Expr::un(UnOp::Abs, Expr::sub(Expr::Row, Expr::Col)),
    );
    KernelSpec {
        name: "nt_eye",
        dims: vec!["d"],
        bufs: vec![buf("eye", DType::F32, Shape::Mat(d, d), Access::Write)],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: d,
            cols: d,
            stores: vec![(0, Expr::sel(is_d, Expr::c(1.0), Expr::c(0.0)))],
        },
    }
}

/// Batched trace `csq[b] = sum_{i < k} g_c[b, i, i]` (`||C_b||_F^2`).
#[must_use]
pub fn nat_btr() -> KernelSpec {
    let (b, k) = (Dim::Sym("b"), Dim::Sym("k"));
    let kk = Expr::mul(Expr::dim(k), Expr::dim(k));
    let off = Expr::fma(Expr::Col, Expr::dim(k), Expr::Col);
    let idx = Expr::fma(Expr::Row, kk, off);
    KernelSpec {
        name: "nt_btr",
        dims: vec!["b", "k"],
        bufs: vec![
            buf("g_c", DType::F32, Shape::BatchedMat(b, k, k), Access::Read),
            buf("csq", DType::F32, Shape::Vec(b), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: b,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::load(0, idx),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Computes per-batch spike ridge `lam_s[b]` and deflated bulk inverse
/// `inv_b[b] = 1 / s_bulk[b]` (`PolyPolar.woodnat_exact`), zeroing empty
/// batches.
#[must_use]
pub fn nat_wstat() -> KernelSpec {
    let b = Dim::Sym("b");
    let one = Dim::Lit(1);
    let xsq = Expr::max(Expr::mat(0), Expr::c(0.0));
    let csq = Expr::max(Expr::mat(1), Expr::c(0.0));
    let (c_lam, inv_bk, inv_m, floor) = (
        Expr::Param(0),
        Expr::Param(1),
        Expr::Param(2),
        Expr::Param(3),
    );
    let raw_bk = Expr::mul(Expr::max(Expr::sub(xsq.clone(), csq), Expr::c(0.0)), inv_bk);
    let fl_x = Expr::mul(Expr::mul(c_lam.clone(), xsq.clone()), inv_m);
    let s_bk = Expr::max(Expr::max(raw_bk, fl_x), floor);
    let lam_s = Expr::max(Expr::mul(c_lam, s_bk.clone()), Expr::c(1.0e-6));
    let inv_raw = Expr::div(Expr::c(1.0), s_bk);
    let inv_b = Expr::sel(Expr::sub(xsq, Expr::c(1.0e-6)), inv_raw, Expr::c(0.0));
    KernelSpec {
        name: "nt_wstat",
        dims: vec!["b"],
        bufs: vec![
            buf("x_ssq", DType::F32, Shape::Vec(b), Access::Read),
            buf("csq", DType::F32, Shape::Vec(b), Access::Read),
            buf("lam_s", DType::F32, Shape::Vec(b), Access::Write),
            buf("inv_b", DType::F32, Shape::Vec(b), Access::Write),
        ],
        scalars: vec![sp("c_lam"), sp("inv_bk"), sp("inv_m"), sp("floor")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: b,
            cols: one,
            stores: vec![(2, lam_s), (3, inv_b)],
        },
    }
}

/// Adds `sign * shift[b] * eye[idx]` to each `[d, d]` block of `g [b, d * d]`.
#[must_use]
pub fn nat_gshift() -> KernelSpec {
    let (b, dd) = (Dim::Sym("b"), Dim::Sym("dd"));
    let add = Expr::mul(
        Expr::Param(0),
        Expr::mul(Expr::load(1, Expr::Row), Expr::load(2, Expr::Col)),
    );
    KernelSpec {
        name: "nt_gshf",
        dims: vec!["b", "dd"],
        bufs: vec![
            buf("g", DType::F32, Shape::Mat(b, dd), Access::Read),
            buf("shift", DType::F32, Shape::Vec(b), Access::Read),
            buf("eye", DType::F32, Shape::Vec(dd), Access::Read),
            buf("dst", DType::F32, Shape::Mat(b, dd), Access::Write),
        ],
        scalars: vec![sp("sign")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: b,
            cols: dd,
            stores: vec![(3, Expr::add(Expr::mat(0), add))],
        },
    }
}

/// Fuses Woodbury bulk + spike correction `J_hat[b] = inv_b[b] * xy[b] +
/// q_kcy[b]` directly into `out_dt`.
#[must_use]
pub fn nat_wfuse(out_dt: DType) -> KernelSpec {
    let (b, io) = (Dim::Sym("b"), Dim::Sym("io"));
    let out = Expr::fma(Expr::load(2, Expr::Row), Expr::mat(0), Expr::mat(1));
    let name = match out_dt {
        DType::Bf16 => "nt_wfbf",
        DType::F16 => "nt_wfh16",
        _ => "nt_wff32",
    };
    KernelSpec {
        name,
        dims: vec!["b", "io"],
        bufs: vec![
            buf("xy", DType::F32, Shape::Mat(b, io), Access::Read),
            buf("q_kcy", DType::F32, Shape::Mat(b, io), Access::Read),
            buf("inv_b", DType::F32, Shape::Vec(b), Access::Read),
            buf("dst", out_dt, Shape::Mat(b, io), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: b,
            cols: io,
            stores: vec![(3, out)],
        },
    }
}

/// Per-batch explained cross-energy `fit[b] = sum_{idx} xy[b, idx] * j[b,
/// idx]`.
#[must_use]
pub fn nat_fit() -> KernelSpec {
    let (b, io) = (Dim::Sym("b"), Dim::Sym("io"));
    KernelSpec {
        name: "nt_fit",
        dims: vec!["b", "io"],
        bufs: vec![
            buf("xy", DType::F32, Shape::Mat(b, io), Access::Read),
            buf("j_raw", DType::F32, Shape::Mat(b, io), Access::Read),
            buf("fit", DType::F32, Shape::Vec(b), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: b,
            cols: io,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Per-batch energy-conserving James-Stein shrinkage gain (`[JS61]`):
/// `cap = min(1, y_ssq / fit)` enforces `<Y_c, X_c J_hat> <= ||Y_c||_F^2` and
/// `js = max(0, (r2 - d_null) / (r2 * (1 - d_null)))` eliminates pure-noise
/// bias while preserving `1.0` on exact linear maps.
#[must_use]
pub fn nat_jsgain() -> KernelSpec {
    let b = Dim::Sym("b");
    let one = Dim::Lit(1);
    let (xsq, ysq, fit) = (Expr::mat(0), Expr::mat(1), Expr::mat(2));
    let (d_null, om_d) = (Expr::Param(0), Expr::Param(1));
    let y_pos = Expr::max(ysq, Expr::c(1.0e-12));
    let f_pos = Expr::max(fit, Expr::c(0.0));
    let f_den = Expr::max(f_pos.clone(), Expr::c(1.0e-12));
    let cap_raw = Expr::div(y_pos.clone(), f_den);
    let cap = Expr::sel(
        Expr::sub(cap_raw.clone(), Expr::c(1.0)),
        Expr::c(1.0),
        cap_raw,
    );
    let r2_raw = Expr::div(f_pos, y_pos);
    let r2 = Expr::sel(
        Expr::sub(r2_raw.clone(), Expr::c(1.0)),
        Expr::c(1.0),
        r2_raw,
    );
    let num = Expr::max(Expr::sub(r2.clone(), d_null), Expr::c(0.0));
    let den = Expr::max(Expr::mul(r2, om_d), Expr::c(1.0e-12));
    let js_raw = Expr::div(num, den);
    let js = Expr::sel(
        Expr::sub(js_raw.clone(), Expr::c(1.0)),
        Expr::c(1.0),
        js_raw,
    );
    let gain = Expr::sel(
        Expr::sub(xsq, Expr::c(1.0e-6)),
        Expr::mul(cap, js),
        Expr::c(0.0),
    );
    KernelSpec {
        name: "nt_jsg",
        dims: vec!["b"],
        bufs: vec![
            buf("x_ssq", DType::F32, Shape::Vec(b), Access::Read),
            buf("y_ssq", DType::F32, Shape::Vec(b), Access::Read),
            buf("fit", DType::F32, Shape::Vec(b), Access::Read),
            buf("gain", DType::F32, Shape::Vec(b), Access::Write),
        ],
        scalars: vec![sp("d_null"), sp("om_d")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: b,
            cols: one,
            stores: vec![(3, gain)],
        },
    }
}

fn js_params(seq: u32, in_dim: u32) -> (f32, f32) {
    if seq > in_dim.saturating_mul(2).saturating_add(1) {
        let dn = (in_dim as f32) / ((seq - 1) as f32);
        (dn, (1.0 - dn).max(1.0e-6))
    } else {
        (0.0, 1.0)
    }
}

fn small_stat() -> KernelSpec {
    let b = Dim::Sym("b");
    let one = Dim::Lit(1);
    let xsq = Expr::max(Expr::mat(0), Expr::c(0.0));
    let lam = Expr::max(
        Expr::mul(Expr::mul(Expr::Param(0), xsq.clone()), Expr::Param(1)),
        Expr::Param(2),
    );
    let mask = Expr::sel(Expr::sub(xsq, Expr::c(1.0e-6)), Expr::c(1.0), Expr::c(0.0));
    KernelSpec {
        name: "nt_smst",
        dims: vec!["b"],
        bufs: vec![
            buf("x_ssq", DType::F32, Shape::Vec(b), Access::Read),
            buf("lam", DType::F32, Shape::Vec(b), Access::Write),
            buf("mask", DType::F32, Shape::Vec(b), Access::Write),
        ],
        scalars: vec![sp("c_lam"), sp("inv_m"), sp("floor")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: b,
            cols: one,
            stores: vec![(1, lam), (2, mask)],
        },
    }
}

fn mask_scale(out_dt: DType) -> KernelSpec {
    let (b, io) = (Dim::Sym("b"), Dim::Sym("io"));
    let name = match out_dt {
        DType::Bf16 => "nt_mkbf",
        DType::F16 => "nt_mkh16",
        _ => "nt_mkf32",
    };
    KernelSpec {
        name,
        dims: vec!["b", "io"],
        bufs: vec![
            buf("j_raw", DType::F32, Shape::Mat(b, io), Access::Read),
            buf("mask", DType::F32, Shape::Vec(b), Access::Read),
            buf("dst", out_dt, Shape::Mat(b, io), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: b,
            cols: io,
            stores: vec![(2, Expr::mul(Expr::mat(0), Expr::load(1, Expr::Row)))],
        },
    }
}

/// Exact small-`d` (`d <= 24`) full-sample ridge OLS `J_hat = (X_c^T X_c + lam
/// I)^-1 (X_c^T Y_c)` with energy-conserving James-Stein shrinkage (`[JS61]`).
pub(super) fn emit_small(
    ctx: LowerCtx,
    a: NatArgs,
    x_c: ValId,
    y_c: ValId,
    x_ssq: ValId,
    y_ssq: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (b, m, n) = (a.batch, a.in_dim, a.out_dim);
    let pull_dt = low_gemm(a.out_dt.or(ctx.gemm_dt), a.seq, m, n, 1.0);
    let spd_sc = spd_tile(&ctx, m);
    let (dn, om_d) = js_params(a.seq, m);
    let v_gm = make_view(&[u64::from(b * m), u64::from(m)], "nt_gm")?;
    let v_eye = make_view(&[u64::from(m), u64::from(m)], "nt_em")?;
    let v_j = make_view(&[u64::from(b * m), u64::from(n)], "nt_j")?;
    let v_b = make_view(&[u64::from(b)], "nt_b")?;
    let (ctx, [g_x, g_reg, g_half, g_inv]) = ctx.scratch_n(BlockLayout::f32(), [v_gm; 4]);
    let (ctx, eye) = ctx.scratch(BlockLayout::f32(), v_eye);
    let (ctx, [xy, j_raw]) = ctx.scratch_n(BlockLayout::f32(), [v_j; 2]);
    let (ctx, [lam, _mask, fit, gain]) = ctx.scratch_n(BlockLayout::f32(), [v_b; 4]);
    let floor = a.c_lam * (a.seq as f32) * 1.0e-4 + 1.0e-6;
    let ctx = ctx
        .run(nat_eye(), vec![("d", m)], vec![], vec![], vec![eye])
        .run(
            small_stat(),
            vec![("b", b)],
            vec![a.c_lam, 1.0 / (m.max(1) as f32), floor],
            vec![x_ssq],
            vec![lam, _mask],
        )
        .gemm_f32(true, false, 1.0, b, m, m, a.seq, x_c, x_c, g_x)?
        .run(
            nat_gshift(),
            vec![("b", b), ("dd", m * m)],
            vec![1.0],
            vec![g_x, lam, eye],
            vec![g_reg],
        )
        .run(
            ops::spd_tiny(spd_sc),
            vec![("batch", b), ("dim", m), ("steps", a.spd_steps.max(20))],
            vec![1.0e-6, 1.0e-5],
            vec![g_reg],
            vec![g_half, g_inv],
        )
        .gemm(true, false, 1.0, b, m, n, a.seq, x_c, y_c, xy)?
        .gemm_f32(false, false, 1.0, b, m, n, m, g_inv, xy, j_raw)?
        .run(
            nat_fit(),
            vec![("b", b), ("io", m * n)],
            vec![],
            vec![xy, j_raw],
            vec![fit],
        )
        .run(
            nat_jsgain(),
            vec![("b", b)],
            vec![dn, om_d],
            vec![x_ssq, y_ssq, fit],
            vec![gain],
        );
    let (ctx, j_hat) = ctx.scratch_bf(pull_dt, v_j);
    let ctx = ctx.run(
        mask_scale(pull_dt.unwrap_or(DType::F32)),
        vec![("b", b), ("io", m * n)],
        vec![],
        vec![j_raw, gain],
        vec![j_hat],
    );
    Ok((ctx, j_hat))
}

fn wood_basis(
    ctx: LowerCtx,
    a: NatArgs,
    x_c: ValId,
    x_ssq: ValId,
) -> Result<(LowerCtx, [ValId; 4]), String> {
    let (b, s, m, k) = (a.batch, a.seq, a.in_dim, SPIKE_K);
    let spd_sc = spd_tile(&ctx, k);
    let ns_st = a.spd_steps.max(24);
    let v_q0 = make_view(&[u64::from(m), u64::from(k)], "nt_q0")?;
    let v_bsk = make_view(&[u64::from(b * s), u64::from(k)], "nt_sk")?;
    let v_bmk = make_view(&[u64::from(b * m), u64::from(k)], "nt_mk")?;
    let v_bkk = make_view(&[u64::from(b * k), u64::from(k)], "nt_kk")?;
    let v_ek = make_view(&[u64::from(k), u64::from(k)], "nt_ek")?;
    let v_b = make_view(&[u64::from(b)], "nt_b")?;
    let (ctx, q0) = ctx.scratch(BlockLayout::f32(), v_q0);
    let (ctx, eye) = ctx.scratch(BlockLayout::f32(), v_ek);
    let (ctx, [c0, u0, c_mat]) = ctx.scratch_n(BlockLayout::f32(), [v_bsk; 3]);
    let (ctx, [z0, q_mat]) = ctx.scratch_n(BlockLayout::f32(), [v_bmk; 2]);
    let (ctx, [gy, gy_h, gy_i, g0, g0_h, g0_i, g_c, g_cs, s_h, s_i, k_diff]) =
        ctx.scratch_n(BlockLayout::f32(), [v_bkk; 11]);
    let (ctx, [csq, lam_s, inv_b]) = ctx.scratch_n(BlockLayout::f32(), [v_b; 3]);
    let eff_m = m.min(s.saturating_sub(1).max(1));
    let floor = a.c_lam * (s as f32) * 1.0e-4 + 1.0e-6;
    let ctx = ctx
        .run(
            nat_probe(),
            vec![("m", m), ("k", k)],
            vec![],
            vec![],
            vec![q0],
        )
        .run(nat_eye(), vec![("d", k)], vec![], vec![], vec![eye])
        .gemm_f32(false, false, 1.0, 1, b * s, k, m, x_c, q0, c0)?
        .gemm_f32(true, false, 1.0, b, k, k, s, c0, c0, gy)?
        .run(
            ops::spd_tiny(spd_sc),
            vec![("batch", b), ("dim", k), ("steps", ns_st)],
            vec![1.0e-5, 1.0e-5],
            vec![gy],
            vec![gy_h, gy_i],
        )
        .gemm_f32(false, false, 1.0, b, s, k, k, c0, gy_h, u0)?
        .gemm_f32(true, false, 1.0, b, m, k, s, x_c, u0, z0)?
        .gemm_f32(true, false, 1.0, b, k, k, m, z0, z0, g0)?
        .run(
            ops::spd_tiny(spd_sc),
            vec![("batch", b), ("dim", k), ("steps", ns_st)],
            vec![1.0e-5, 1.0e-5],
            vec![g0],
            vec![g0_h, g0_i],
        )
        .gemm_f32(false, false, 1.0, b, m, k, k, z0, g0_h, q_mat)?
        .gemm_f32(false, false, 1.0, b, s, k, m, x_c, q_mat, c_mat)?
        .gemm_f32(true, false, 1.0, b, k, k, s, c_mat, c_mat, g_c)?
        .run(
            nat_btr(),
            vec![("b", b), ("k", k)],
            vec![],
            vec![g_c],
            vec![csq],
        )
        .run(
            nat_wstat(),
            vec![("b", b)],
            vec![
                a.c_lam,
                1.0 / (eff_m.saturating_sub(k).max(1) as f32),
                1.0 / (eff_m.max(1) as f32),
                floor,
            ],
            vec![x_ssq, csq],
            vec![lam_s, inv_b],
        )
        .run(
            nat_gshift(),
            vec![("b", b), ("dd", k * k)],
            vec![1.0],
            vec![g_c, lam_s, eye],
            vec![g_cs],
        )
        .run(
            ops::spd_tiny(spd_sc),
            vec![("batch", b), ("dim", k), ("steps", ns_st)],
            vec![1.0e-6, 1.0e-5],
            vec![g_cs],
            vec![s_h, s_i],
        )
        .run(
            nat_gshift(),
            vec![("b", b), ("dd", k * k)],
            vec![-1.0],
            vec![s_i, inv_b, eye],
            vec![k_diff],
        );
    Ok((ctx, [q_mat, c_mat, k_diff, inv_b]))
}

/// Full-sample Woodbury rank-`k` spike-whitened Stein-EKI (`m > 24`,
/// `PolyPolar.woodnat_exact`, `LogCov.wood_orth_inv`) with energy-conserving
/// James-Stein shrinkage (`[JS61]`).
pub(super) fn emit_wood(
    ctx: LowerCtx,
    a: NatArgs,
    x_c: ValId,
    y_c: ValId,
    x_ssq: ValId,
    y_ssq: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (b, s, m, n, k) = (a.batch, a.seq, a.in_dim, a.out_dim, SPIKE_K);
    let pull_dt = low_gemm(a.out_dt.or(ctx.gemm_dt), s, m, n, 1.0);
    let (dn, om_d) = js_params(s, m);
    let (ctx, [q_mat, c_mat, k_diff, inv_b]) = wood_basis(ctx, a, x_c, x_ssq)?;
    let v_bkn = make_view(&[u64::from(b * k), u64::from(n)], "nt_kn")?;
    let v_j = make_view(&[u64::from(b * m), u64::from(n)], "nt_j")?;
    let v_b = make_view(&[u64::from(b)], "nt_b")?;
    let (ctx, [cy, kcy]) = ctx.scratch_n(BlockLayout::f32(), [v_bkn; 2]);
    let (ctx, [xy, q_kcy, j_raw]) = ctx.scratch_n(BlockLayout::f32(), [v_j; 3]);
    let (ctx, [fit, gain]) = ctx.scratch_n(BlockLayout::f32(), [v_b; 2]);
    let ctx = ctx
        .gemm_f32(true, false, 1.0, b, k, n, s, c_mat, y_c, cy)?
        .gemm_f32(false, false, 1.0, b, k, n, k, k_diff, cy, kcy)?
        .gemm_f32(false, false, 1.0, b, m, n, k, q_mat, kcy, q_kcy)?
        .gemm(true, false, 1.0, b, m, n, s, x_c, y_c, xy)?
        .run(
            nat_wfuse(DType::F32),
            vec![("b", b), ("io", m * n)],
            vec![],
            vec![xy, q_kcy, inv_b],
            vec![j_raw],
        )
        .run(
            nat_fit(),
            vec![("b", b), ("io", m * n)],
            vec![],
            vec![xy, j_raw],
            vec![fit],
        )
        .run(
            nat_jsgain(),
            vec![("b", b)],
            vec![dn, om_d],
            vec![x_ssq, y_ssq, fit],
            vec![gain],
        );
    let (ctx, j_hat) = ctx.scratch_bf(pull_dt, v_j);
    let ctx = ctx.run(
        mask_scale(pull_dt.unwrap_or(DType::F32)),
        vec![("b", b), ("io", m * n)],
        vec![],
        vec![j_raw, gain],
        vec![j_hat],
    );
    Ok((ctx, j_hat))
}
