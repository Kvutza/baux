use super::super::kacz;
use super::super::opt_ops;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::belief::ProxKind;
use baux_ir::ops;
use baux_ir::uop;
use baux_ir::uop::{Access, BinOp, DType, Dim, Expr, Shape, UnOp};

pub(crate) const RMS_EPS: f32 = 1.0e-5;

const SQRT_3: f32 = 1.732_050_8;

const INV_6: f32 = 1.0 / 6.0;

const TWO_THIRDS: f32 = 2.0 / 3.0;

const CAUSAL_NEG: f32 = -1.0e30;

pub(crate) const ROPE_BASE: f64 = 10_000.0;

pub(crate) fn c(v: f32) -> Expr {
    Expr::c(v)
}

fn silu_expr(x: Expr) -> Expr {
    Expr::div(
        x.clone(),
        Expr::add(c(1.0), Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, x))),
    )
}

fn rot_pair(off: Expr, pc: Expr, cs: Expr, sn: Expr, sgn: Expr) -> Expr {
    let x = Expr::load(0, Expr::add(off.clone(), Expr::Col));
    let p = Expr::load(0, Expr::add(off, pc));
    Expr::fma(x, cs, Expr::mul(sgn, Expr::mul(p, sn)))
}

fn inv_rot(buf: usize, base: Expr, ci: Expr, cp: Expr, cs: Expr, sn: Expr, isgn: Expr) -> Expr {
    let d0 = Expr::load(buf, Expr::add(base.clone(), ci));
    let dp = Expr::load(buf, Expr::add(base, cp));
    Expr::fma(d0, cs, Expr::mul(isgn, Expr::mul(dp, sn)))
}

/// Splits fused `[t, qkv_cols]` into `[qh * t, hd]` `(q, k, v)` with exact
/// rotary embeddings on `(q, k)` and GQA broadcast `kvh -> qh`.
#[must_use]
pub fn qkv_rope() -> uop::KernelSpec {
    let (ht, t, qc, qh, kvh, hd) = (
        Dim::Sym("ht"),
        Dim::Sym("t"),
        Dim::Sym("qc"),
        Dim::Sym("qh"),
        Dim::Sym("kvh"),
        Dim::Sym("hd"),
    );
    let (h_i, t_i, kvh_i) = (
        Expr::load(1, Expr::Row),
        Expr::load(2, Expr::Row),
        Expr::load(3, Expr::Row),
    );
    let (pc, sgn) = (Expr::load(4, Expr::Col), Expr::load(5, Expr::Col));
    let r_idx = Expr::fma(t_i.clone(), Expr::dim(hd), Expr::Col);
    let (cs, sn) = (Expr::load(6, r_idx.clone()), Expr::load(7, r_idx));
    let row_off = Expr::mul(t_i, Expr::dim(qc));
    let q_off = Expr::add(row_off.clone(), Expr::mul(h_i, Expr::dim(hd)));
    let q_rot = rot_pair(q_off, pc.clone(), cs.clone(), sn.clone(), sgn.clone());
    let k_h = Expr::add(Expr::dim(qh), kvh_i.clone());
    let k_off = Expr::add(row_off.clone(), Expr::mul(k_h, Expr::dim(hd)));
    let k_rot = rot_pair(k_off, pc, cs, sn, sgn);
    let v_h = Expr::add(Expr::add(Expr::dim(qh), Expr::dim(kvh)), kvh_i);
    let vx = Expr::load(
        0,
        Expr::add(Expr::add(row_off, Expr::mul(v_h, Expr::dim(hd))), Expr::Col),
    );
    uop::KernelSpec {
        name: "qkv_rope",
        dims: vec!["ht", "t", "qc", "qh", "kvh", "hd"],
        bufs: vec![
            uop::buf("qkv", DType::F32, Shape::Mat(t, qc), Access::Read),
            uop::buf("ht_h", DType::U32, Shape::Vec(ht), Access::Read),
            uop::buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            uop::buf("ht_kvh", DType::U32, Shape::Vec(ht), Access::Read),
            uop::buf("pair_c", DType::U32, Shape::Vec(hd), Access::Read),
            uop::buf("pair_s", DType::F32, Shape::Vec(hd), Access::Read),
            uop::buf("rcos", DType::F32, Shape::Mat(t, hd), Access::Read),
            uop::buf("rsin", DType::F32, Shape::Mat(t, hd), Access::Read),
            uop::buf("q", DType::F32, Shape::Mat(ht, hd), Access::Write),
            uop::buf("k", DType::F32, Shape::Mat(ht, hd), Access::Write),
            uop::buf("v", DType::F32, Shape::Mat(ht, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: ht,
            cols: hd,
            stores: vec![(8, q_rot), (9, k_rot), (10, vx)],
        },
    }
}

/// Merges `[qh * t, hd]` attention output into `[t, d]`.
#[must_use]
pub fn attn_pack() -> uop::KernelSpec {
    let (t, d, ht, hd) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("ht"), Dim::Sym("hd"));
    let h_i = Expr::load(1, Expr::Col);
    let c_i = Expr::load(2, Expr::Col);
    let row = Expr::fma(h_i, Expr::dim(t), Expr::Row);
    let val = Expr::load(0, Expr::fma(row, Expr::dim(hd), c_i));
    uop::KernelSpec {
        name: "attn_pack",
        dims: vec!["t", "d", "ht", "hd"],
        bufs: vec![
            uop::buf("src", DType::F32, Shape::Mat(ht, hd), Access::Read),
            uop::buf("d_h", DType::U32, Shape::Vec(d), Access::Read),
            uop::buf("d_c", DType::U32, Shape::Vec(d), Access::Read),
            uop::buf("dst", DType::F32, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(3, val)],
        },
    }
}

/// Splits `[t, d]` residual into `[qh * t, hd]`.
#[must_use]
pub fn attn_unpack() -> uop::KernelSpec {
    let (ht, t, d, hd) = (Dim::Sym("ht"), Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("hd"));
    let h_i = Expr::load(1, Expr::Row);
    let t_i = Expr::load(2, Expr::Row);
    let col = Expr::fma(h_i, Expr::dim(hd), Expr::Col);
    let val = Expr::load(0, Expr::fma(t_i, Expr::dim(d), col));
    uop::KernelSpec {
        name: "attn_unpack",
        dims: vec!["ht", "t", "d", "hd"],
        bufs: vec![
            uop::buf("src", DType::F32, Shape::Mat(t, d), Access::Read),
            uop::buf("ht_h", DType::U32, Shape::Vec(ht), Access::Read),
            uop::buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            uop::buf("dst", DType::F32, Shape::Mat(ht, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: ht,
            cols: hd,
            stores: vec![(3, val)],
        },
    }
}

/// Applies exact orthogonal inverse RoPE to `(dq, dk)` and joins `(dq, dk, dv)`
/// back into `[t, qkv_cols]` with bounds-safe head clamping for GQA.
#[must_use]
pub fn dqkv_join() -> uop::KernelSpec {
    let (t, qc, ht, kvt, hd) = (
        Dim::Sym("t"),
        Dim::Sym("qc"),
        Dim::Sym("ht"),
        Dim::Sym("kvt"),
        Dim::Sym("hd"),
    );
    let (kind, h_raw) = (Expr::load(3, Expr::Col), Expr::load(4, Expr::Col));
    let (ci, cp, isgn) = (
        Expr::load(5, Expr::Col),
        Expr::load(6, Expr::Col),
        Expr::load(7, Expr::Col),
    );
    let is_q = Expr::sub(c(0.5), kind.clone());
    let hq = Expr::sel(is_q.clone(), h_raw.clone(), c(0.0));
    let hk = Expr::sel(Expr::sub(kind.clone(), c(0.5)), h_raw, c(0.0));
    let q_base = Expr::mul(Expr::fma(hq, Expr::dim(t), Expr::Row), Expr::dim(hd));
    let k_base = Expr::mul(Expr::fma(hk, Expr::dim(t), Expr::Row), Expr::dim(hd));
    let r_idx = Expr::fma(Expr::Row, Expr::dim(hd), ci.clone());
    let (cs, sn) = (Expr::load(8, r_idx.clone()), Expr::load(9, r_idx));
    let dq_r = inv_rot(
        0,
        q_base,
        ci.clone(),
        cp.clone(),
        cs.clone(),
        sn.clone(),
        isgn.clone(),
    );
    let dk_r = inv_rot(1, k_base.clone(), ci.clone(), cp, cs, sn, isgn);
    let dv0 = Expr::load(2, Expr::add(k_base, ci));
    let out = Expr::sel(is_q, dq_r, Expr::sel(Expr::sub(c(1.5), kind), dk_r, dv0));
    uop::KernelSpec {
        name: "dqkv_join",
        dims: vec!["t", "qc", "ht", "kvt", "hd"],
        bufs: vec![
            uop::buf("dq", DType::F32, Shape::Mat(ht, hd), Access::Read),
            uop::buf("dk", DType::F32, Shape::Mat(kvt, hd), Access::Read),
            uop::buf("dv", DType::F32, Shape::Mat(kvt, hd), Access::Read),
            uop::buf("ckind", DType::U32, Shape::Vec(qc), Access::Read),
            uop::buf("chead", DType::U32, Shape::Vec(qc), Access::Read),
            uop::buf("cdim", DType::U32, Shape::Vec(qc), Access::Read),
            uop::buf("cpair", DType::U32, Shape::Vec(qc), Access::Read),
            uop::buf("cisgn", DType::F32, Shape::Vec(qc), Access::Read),
            uop::buf("rcos", DType::F32, Shape::Mat(t, hd), Access::Read),
            uop::buf("rsin", DType::F32, Shape::Mat(t, hd), Access::Read),
            uop::buf("dqkv", DType::F32, Shape::Mat(t, qc), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: qc,
            stores: vec![(10, out)],
        },
    }
}

/// Applies strict lower-triangular causal mask (`col > ht_t[row] -> -1e30`,
/// else `scale * score`).
#[must_use]
pub fn causal_mask() -> uop::KernelSpec {
    let (ht, t) = (Dim::Sym("ht"), Dim::Sym("t"));
    let ti = Expr::load(1, Expr::Row);
    let future = Expr::sub(Expr::Col, Expr::add(ti, c(0.5)));
    uop::KernelSpec {
        name: "causal_mask",
        dims: vec!["ht", "t"],
        bufs: vec![
            uop::buf("score", DType::F32, Shape::Mat(ht, t), Access::Read),
            uop::buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            uop::buf("masked", DType::F32, Shape::Mat(ht, t), Access::Write),
        ],
        scalars: vec![uop::sp("scale")],
        schedule: uop::TileSchedule::wide_row(),
        pattern: uop::Pattern::Map {
            rows: ht,
            cols: t,
            stores: vec![(
                2,
                Expr::sel(
                    future,
                    c(CAUSAL_NEG),
                    Expr::mul(Expr::Param(0), Expr::mat(0)),
                ),
            )],
        },
    }
}

/// Computes causal attention probabilities `p = col > ht_t[row] ? 0 : exp(s -
/// lse)`.
#[must_use]
pub fn causal_prob() -> uop::KernelSpec {
    let (ht, t) = (Dim::Sym("ht"), Dim::Sym("t"));
    let ti = Expr::load(2, Expr::Row);
    let future = Expr::sub(Expr::Col, Expr::add(ti, c(0.5)));
    let p = Expr::un(UnOp::Exp, Expr::sub(Expr::mat(0), Expr::load(1, Expr::Row)));
    uop::KernelSpec {
        name: "causal_prob",
        dims: vec!["ht", "t"],
        bufs: vec![
            uop::buf("masked", DType::F32, Shape::Mat(ht, t), Access::Read),
            uop::buf("lse", DType::F32, Shape::Vec(ht), Access::Read),
            uop::buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            uop::buf("probs", DType::F32, Shape::Mat(ht, t), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::wide_row(),
        pattern: uop::Pattern::Map {
            rows: ht,
            cols: t,
            stores: vec![(3, Expr::sel(future, c(0.0), p))],
        },
    }
}

/// Row dot product `d_i = sum_j p[i, j] * dp[i, j]` for EM attention credit.
#[must_use]
pub fn em_dot() -> uop::KernelSpec {
    let (ht, t) = (Dim::Sym("ht"), Dim::Sym("t"));
    uop::KernelSpec {
        name: "em_dot",
        dims: vec!["ht", "t"],
        bufs: vec![
            uop::buf("probs", DType::F32, Shape::Mat(ht, t), Access::Read),
            uop::buf("dp", DType::F32, Shape::Mat(ht, t), Access::Read),
            uop::buf("dot", DType::F32, Shape::Vec(ht), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::RowReduce {
            rows: ht,
            cols: t,
            op: uop::ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Centered causal EM attention posterior logit residual:
/// `ds[i, j] = scale * p[i, j] * (dp[i, j] - dot[i])`.
#[must_use]
pub fn em_score() -> uop::KernelSpec {
    let (ht, t) = (Dim::Sym("ht"), Dim::Sym("t"));
    let diff = Expr::sub(Expr::mat(1), Expr::load(2, Expr::Row));
    let ds = Expr::mul(Expr::Param(0), Expr::mul(Expr::mat(0), diff));
    uop::KernelSpec {
        name: "em_score",
        dims: vec!["ht", "t"],
        bufs: vec![
            uop::buf("probs", DType::F32, Shape::Mat(ht, t), Access::Read),
            uop::buf("dp", DType::F32, Shape::Mat(ht, t), Access::Read),
            uop::buf("dot", DType::F32, Shape::Vec(ht), Access::Read),
            uop::buf("ds", DType::F32, Shape::Mat(ht, t), Access::Write),
        ],
        scalars: vec![uop::sp("scale")],
        schedule: uop::TileSchedule::wide_row(),
        pattern: uop::Pattern::Map {
            rows: ht,
            cols: t,
            stores: vec![(3, ds)],
        },
    }
}

/// SwiGLU forward: `act[r, c] = silu(gu[r, c]) * gu[r, ff + c]`.
#[must_use]
pub fn swiglu_fwd() -> uop::KernelSpec {
    let (t, ff, gu) = (Dim::Sym("t"), Dim::Sym("ff"), Dim::Sym("gu"));
    let base = Expr::mul(Expr::Row, Expr::dim(gu));
    let g = Expr::load(0, Expr::add(base.clone(), Expr::Col));
    let u = Expr::load(0, Expr::add(base, Expr::add(Expr::dim(ff), Expr::Col)));
    uop::KernelSpec {
        name: "swiglu_fwd",
        dims: vec!["t", "ff", "gu"],
        bufs: vec![
            uop::buf("gu", DType::F32, Shape::Mat(t, gu), Access::Read),
            uop::buf("act", DType::F32, Shape::Mat(t, ff), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: ff,
            stores: vec![(1, Expr::mul(silu_expr(g), u))],
        },
    }
}

/// Strictly derivative-free 3-point Gauss--Hermite Parseval SwiGLU pullback
/// (`Order::Gh3`, zero symbolic derivatives of `silu`).
#[must_use]
pub fn swiglu_pull() -> uop::KernelSpec {
    let (t, ff, gu) = (Dim::Sym("t"), Dim::Sym("ff"), Dim::Sym("gu"));
    let is_gate = Expr::sub(Expr::sub(Expr::dim(ff), c(0.5)), Expr::Col);
    let col_f = Expr::sel(
        is_gate.clone(),
        Expr::Col,
        Expr::sub(Expr::Col, Expr::dim(ff)),
    );
    let base = Expr::mul(Expr::Row, Expr::dim(gu));
    let g = Expr::load(0, Expr::add(base.clone(), col_f.clone()));
    let u = Expr::load(0, Expr::add(base, Expr::add(Expr::dim(ff), col_f.clone())));
    let da = Expr::load(1, Expr::fma(Expr::Row, Expr::dim(ff), col_f));
    let step = Expr::mul(Expr::Param(0), c(SQRT_3));
    let fm = silu_expr(Expr::sub(g.clone(), step.clone()));
    let f0 = silu_expr(g.clone());
    let f_plus = silu_expr(Expr::add(g, step.clone()));
    let m1 = Expr::fma(
        c(INV_6),
        Expr::add(fm.clone(), f_plus.clone()),
        Expr::mul(c(TWO_THIRDS), f0),
    );
    let inv_den = Expr::div(
        c(1.0),
        Expr::max(Expr::mul(c(2.0), step), c(opt_ops::VAR_FLOOR)),
    );
    let alpha = Expr::mul(Expr::sub(f_plus, fm), inv_den);
    let d_gate = Expr::mul(Expr::mul(da.clone(), u), alpha);
    let d_up = Expr::mul(da, m1);
    uop::KernelSpec {
        name: "swiglu_gh3",
        dims: vec!["t", "ff", "gu"],
        bufs: vec![
            uop::buf("gu", DType::F32, Shape::Mat(t, gu), Access::Read),
            uop::buf("d_act", DType::F32, Shape::Mat(t, ff), Access::Read),
            uop::buf("d_gu", DType::F32, Shape::Mat(t, gu), Access::Write),
        ],
        scalars: vec![uop::sp("sigma")],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: gu,
            stores: vec![(2, Expr::sel(is_gate, d_gate, d_up))],
        },
    }
}

/// Forward pointwise evaluation of a non-smooth [`ProxKind`] operator.
#[must_use]
pub fn prox_fwd(kind: ProxKind, name: &'static str) -> uop::KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let y = Expr::mat(0);
    let z = match kind {
        ProxKind::Sign => Expr::sel(Expr::un(UnOp::Neg, y), c(-1.0), c(1.0)),
        ProxKind::Relu => Expr::max(y, c(0.0)),
        ProxKind::Clamp => Expr::bin(BinOp::Min, Expr::max(y, c(-1.0)), c(1.0)),
    };
    uop::KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            uop::buf("y", DType::F32, Shape::Mat(m, n), Access::Read),
            uop::buf("z", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, z)],
        },
    }
}

/// Canonical `lower_ir` kernel catalog for cross-target compiler audits.
#[must_use]
pub fn canonical_train() -> Vec<uop::KernelSpec> {
    vec![
        kacz::row_gather(),
        kacz::col_mean(),
        kacz::sub_mean(),
        opt_ops::vec_sum(),
        opt_ops::row_ssq(),
        opt_ops::mat_rnorm(),
        opt_ops::ada_scale(),
        opt_ops::mat_anorm(),
        opt_ops::tied_tau(),
        opt_ops::tied_clip(),
        opt_ops::tied_free(),
        opt_ops::tied_step(),
        opt_ops::mnd_apply(),
        opt_ops::mona_ssa(),
        opt_ops::gated_step(),
        opt_ops::gated_polya(),
        opt_ops::col_sqema(),
        opt_ops::gated_mom(),
        opt_ops::mnd_grows(),
        opt_ops::mnd_gcols(),
        kacz::gated_add(),
        opt_ops::norm_grad(),
        opt_ops::gated_norm(),
        opt_ops::gated_copy(),
        ops::cast_f16(),
        ops::cast_bf16(),
        ops::ftu_core(),
        ops::ftu_half(),
        ops::ftu_apply(),
        ops::ftu_tau(),
        ops::spd_rownorm(),
        qkv_rope(),
        attn_pack(),
        attn_unpack(),
        dqkv_join(),
        causal_mask(),
        causal_prob(),
        em_dot(),
        em_score(),
        swiglu_fwd(),
        swiglu_pull(),
        prox_fwd(ProxKind::Sign, "prox_fwd_s"),
        prox_fwd(ProxKind::Relu, "prox_fwd_r"),
        prox_fwd(ProxKind::Clamp, "prox_fwd_c"),
    ]
}

pub(crate) fn low_attn(gemm_dt: Option<DType>) -> Option<DType> {
    gemm_dt.filter(|dt| matches!(dt, DType::F16 | DType::Bf16))
}

pub(super) fn rope_dt(dt: Option<DType>) -> uop::KernelSpec {
    let mut s = qkv_rope();
    if let Some(d) = dt {
        s.name = if d == DType::Bf16 {
            "qkv_rope_bf16"
        } else {
            "qkv_rope_h16"
        };
        s.bufs[8].dtype = d;
        s.bufs[9].dtype = d;
        s.bufs[10].dtype = d;
    }
    s
}

pub(super) fn pack_dt(dt: Option<DType>) -> uop::KernelSpec {
    let mut s = attn_pack();
    if let Some(d) = dt {
        s.name = if d == DType::Bf16 {
            "attn_pack_bf16"
        } else {
            "attn_pack_h16"
        };
        s.bufs[0].dtype = d;
    }
    s
}

pub(crate) fn unpack_dt(dt: Option<DType>) -> uop::KernelSpec {
    let mut s = attn_unpack();
    if let Some(d) = dt {
        s.name = if d == DType::Bf16 {
            "attn_unpack_bf16"
        } else {
            "attn_unpack_h16"
        };
        s.bufs[3].dtype = d;
    }
    s
}

pub(crate) fn join_dt(dt: Option<DType>) -> uop::KernelSpec {
    let mut s = dqkv_join();
    if let Some(d) = dt {
        s.name = if d == DType::Bf16 {
            "dqkv_join_bf16"
        } else {
            "dqkv_join_h16"
        };
        s.bufs[0].dtype = d;
        s.bufs[1].dtype = d;
        s.bufs[2].dtype = d;
    }
    s
}

pub(super) fn flash_dt(
    causal: bool,
    dt: Option<DType>,
    sched: uop::TileSchedule,
) -> uop::KernelSpec {
    let mut s = ops::flash_attn(causal, sched);
    if let Some(d) = dt {
        s.name = if d == DType::Bf16 {
            "flash_attn_bf16"
        } else {
            "flash_attn_h16"
        };
        for idx in [0usize, 1, 2, 3] {
            s.bufs[idx].dtype = d;
        }
    }
    s
}

pub(super) fn flse_dt(
    causal: bool,
    dt: Option<DType>,
    sched: uop::TileSchedule,
) -> uop::KernelSpec {
    let mut s = ops::flash_lse(causal, sched);
    if let Some(d) = dt {
        s.name = if d == DType::Bf16 {
            "flash_lse_bf16"
        } else {
            "flash_lse_h16"
        };
        for idx in [0usize, 1, 2, 3] {
            s.bufs[idx].dtype = d;
        }
    }
    s
}
