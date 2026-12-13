//! Canonical `#![no_std]` Local Ordinary Kriging (`laGP`) and Stage-1
//! Lipschitz cone-filter [`KernelSpec`] builders.

use alloc::vec;
use alloc::vec::Vec;

use crate::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};
use baux_semantics::optimizer::krig::KrigKernel;

const SQRT_5: f32 = 2.236_068;
const FIVE_THIRDS: f32 = 5.0 / 3.0;
const SUM_FLOOR: f32 = 1.0e-12;

fn c(v: f32) -> Expr {
    Expr::c(v)
}

fn corr_expr(kind: KrigKernel, d2: Expr, inv_ell: Expr) -> Expr {
    match kind {
        KrigKernel::Matern52 => {
            let u = Expr::mul(Expr::un(UnOp::Sqrt, d2), inv_ell);
            let s = Expr::mul(c(SQRT_5), u.clone());
            let poly = Expr::add(
                Expr::add(c(1.0), s.clone()),
                Expr::mul(c(FIVE_THIRDS), Expr::mul(u.clone(), u)),
            );
            Expr::mul(poly, Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, s)))
        }
        KrigKernel::SquaredExp => {
            let inv_sq = Expr::mul(inv_ell.clone(), inv_ell);
            Expr::un(UnOp::Exp, Expr::mul(c(-0.5), Expr::mul(d2, inv_sq)))
        }
    }
}

/// Fused exact 24-bit FP32 pairwise neighbor squared distance and stationary
/// correlation: `d2[p] = sum_c (xs[pi[p], c] - xs[pj[p], c])^2`,
/// `kmat[p] = k(d2[p], inv_ell)`.
#[must_use]
pub fn krig_dist(kind: KrigKernel, name: &'static str) -> KernelSpec {
    let (qkk, qk, d) = (Dim::Sym("qkk"), Dim::Sym("qk"), Dim::Sym("d"));
    let ri = Expr::load(1, Expr::Row);
    let rj = Expr::load(2, Expr::Row);
    let xi = Expr::load(0, Expr::fma(ri, Expr::dim(d), Expr::Col));
    let xj = Expr::load(0, Expr::fma(rj, Expr::dim(d), Expr::Col));
    let diff = Expr::sub(xi, xj);
    let kval = corr_expr(kind, Expr::max(Expr::RedVal, c(0.0)), Expr::Param(0));
    KernelSpec {
        name,
        dims: vec!["qkk", "qk", "d"],
        bufs: vec![
            buf("xs", DType::F32, Shape::Mat(qk, d), Access::Read),
            buf("pi", DType::U32, Shape::Vec(qkk), Access::Read),
            buf("pj", DType::U32, Shape::Vec(qkk), Access::Read),
            buf("d2", DType::F32, Shape::Vec(qkk), Access::Write),
            buf("kmat", DType::F32, Shape::Vec(qkk), Access::Write),
        ],
        scalars: vec![sp("inv_ell")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qkk,
            cols: d,
            op: ReduceOp::Sum,
            map_in: Expr::mul(diff.clone(), diff),
            out_buf: 3,
            post: vec![(4, kval)],
        },
    }
}

/// Fused exact 24-bit FP32 query-to-neighbor squared distance and correlation:
/// `qd2[r] = sum_c (xs[r, c] - qs[qidx[r], c])^2`, `kq[r] = k(qd2[r],
/// inv_ell)`.
#[must_use]
pub fn krig_qdist(kind: KrigKernel, name: &'static str) -> KernelSpec {
    let (qk, q, d) = (Dim::Sym("qk"), Dim::Sym("q"), Dim::Sym("d"));
    let qi = Expr::load(2, Expr::Row);
    let qv = Expr::load(1, Expr::fma(qi, Expr::dim(d), Expr::Col));
    let diff = Expr::sub(Expr::mat(0), qv);
    let kval = corr_expr(kind, Expr::max(Expr::RedVal, c(0.0)), Expr::Param(0));
    KernelSpec {
        name,
        dims: vec!["qk", "q", "d"],
        bufs: vec![
            buf("xs", DType::F32, Shape::Mat(qk, d), Access::Read),
            buf("qs", DType::F32, Shape::Mat(q, d), Access::Read),
            buf("qidx", DType::U32, Shape::Vec(qk), Access::Read),
            buf("qd2", DType::F32, Shape::Vec(qk), Access::Write),
            buf("kq", DType::F32, Shape::Vec(qk), Access::Write),
        ],
        scalars: vec![sp("inv_ell")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qk,
            cols: d,
            op: ReduceOp::Sum,
            map_in: Expr::mul(diff.clone(), diff),
            out_buf: 3,
            post: vec![(4, kval)],
        },
    }
}

/// Per-query neighbor target mean `ybar[q] = scale * sum_j ys[q, j]`.
#[must_use]
pub fn krig_ymean() -> KernelSpec {
    let (q, k) = (Dim::Sym("q"), Dim::Sym("k"));
    KernelSpec {
        name: "krig_ymean",
        dims: vec!["q", "k"],
        bufs: vec![
            buf("ys", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("ybar", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![sp("scale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::Param(0)),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Centers target values per query: `yc[r] = ys[r] - ybar[qidx[r]]`.
#[must_use]
pub fn krig_ycent() -> KernelSpec {
    let (qk, q) = (Dim::Sym("qk"), Dim::Sym("q"));
    let one = Dim::Lit(1);
    let qi = Expr::load(2, Expr::Row);
    let yc = Expr::sub(Expr::load(0, Expr::Row), Expr::load(1, qi));
    KernelSpec {
        name: "krig_ycent",
        dims: vec!["qk", "q"],
        bufs: vec![
            buf("ys", DType::F32, Shape::Vec(qk), Access::Read),
            buf("ybar", DType::F32, Shape::Vec(q), Access::Read),
            buf("qidx", DType::U32, Shape::Vec(qk), Access::Read),
            buf("yc", DType::F32, Shape::Vec(qk), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: qk,
            cols: one,
            stores: vec![(3, yc)],
        },
    }
}

/// Exact 24-bit FP32 row sum `out[q*k + i] = sum_j inv[q*k + i, j]` (`A^{-1}
/// 1`).
#[must_use]
pub fn krig_rsum() -> KernelSpec {
    let (qk, k) = (Dim::Sym("qk"), Dim::Sym("k"));
    KernelSpec {
        name: "krig_rsum",
        dims: vec!["qk", "k"],
        bufs: vec![
            buf("inv", DType::F32, Shape::Mat(qk, k), Access::Read),
            buf("out", DType::F32, Shape::Vec(qk), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qk,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Exact 24-bit FP32 batched matvec `out[q*k + i] = sum_j inv[q*k + i, j] *
/// vec[q*k + j]`.
#[must_use]
pub fn krig_mv() -> KernelSpec {
    let (qk, k) = (Dim::Sym("qk"), Dim::Sym("k"));
    let qi = Expr::load(2, Expr::Row);
    let vj = Expr::load(1, Expr::fma(qi, Expr::dim(k), Expr::Col));
    KernelSpec {
        name: "krig_mv",
        dims: vec!["qk", "k"],
        bufs: vec![
            buf("inv", DType::F32, Shape::Mat(qk, k), Access::Read),
            buf("vec", DType::F32, Shape::Vec(qk), Access::Read),
            buf("qidx", DType::U32, Shape::Vec(qk), Access::Read),
            buf("out", DType::F32, Shape::Vec(qk), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qk,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), vj),
            out_buf: 3,
            post: vec![],
        },
    }
}

/// Exact 24-bit FP32 batched inner product `out[q] = sum_i a[q, i] * b[q, i]`.
#[must_use]
pub fn krig_dot() -> KernelSpec {
    let (q, k) = (Dim::Sym("q"), Dim::Sym("k"));
    KernelSpec {
        name: "krig_dot",
        dims: vec!["q", "k"],
        bufs: vec![
            buf("a", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("b", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("out", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Computes `tr_inv[q] = sum_i inv[q, i, i]` for exact effective degrees of
/// freedom `df_eff = max(k - eta * tr_inv, 1.0)`.
#[must_use]
pub fn krig_trace() -> KernelSpec {
    let (q, qk, k) = (Dim::Sym("q"), Dim::Sym("qk"), Dim::Sym("k"));
    let row = Expr::fma(Expr::Row, Expr::dim(k), Expr::Col);
    let diag = Expr::load(0, Expr::fma(row, Expr::dim(k), Expr::Col));
    KernelSpec {
        name: "krig_trace",
        dims: vec!["q", "qk", "k"],
        bufs: vec![
            buf("inv", DType::F32, Shape::Mat(qk, k), Access::Read),
            buf("tr_inv", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: k,
            op: ReduceOp::Sum,
            map_in: diag,
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Computes Ordinary Kriging `(mean, var, std)` in exact FP32 from the six
/// sufficient quadratic forms `(s00, s01, s02, s11, s12, s22)`, `ybar`, and
/// `tr_inv`.
#[must_use]
pub fn krig_pred() -> KernelSpec {
    let q = Dim::Sym("q");
    let one = Dim::Lit(1);
    let s00 = Expr::mat(0);
    let s01 = Expr::mat(1);
    let s02 = Expr::mat(2);
    let s11 = Expr::mat(3);
    let s12 = Expr::mat(4);
    let s22 = Expr::mat(5);
    let ybar = Expr::mat(6);
    let tr_inv = Expr::mat(7);
    let kf = Expr::Param(0);
    let eta = Expr::Param(1);
    let denom = Expr::max(s00, c(SUM_FLOOR));
    let mu_c = Expr::div(s01.clone(), denom.clone());
    let mean = Expr::add(
        ybar,
        Expr::sub(
            Expr::add(mu_c.clone(), s12),
            Expr::mul(mu_c.clone(), s02.clone()),
        ),
    );
    let quad = Expr::max(Expr::sub(s11, Expr::mul(s01, mu_c)), c(0.0));
    let df_eff = Expr::max(Expr::sub(kf, Expr::mul(eta, tr_inv)), c(1.0));
    let tau_sq = Expr::div(quad, df_eff);
    let u = Expr::sub(c(1.0), s02);
    let corr_var = Expr::max(
        Expr::add(
            Expr::sub(c(1.0), s22),
            Expr::div(Expr::mul(u.clone(), u), denom),
        ),
        c(0.0),
    );
    let var = Expr::max(Expr::mul(tau_sq, corr_var), c(0.0));
    let std = Expr::un(UnOp::Sqrt, var.clone());
    KernelSpec {
        name: "krig_pred",
        dims: vec!["q"],
        bufs: vec![
            buf("s00", DType::F32, Shape::Vec(q), Access::Read),
            buf("s01", DType::F32, Shape::Vec(q), Access::Read),
            buf("s02", DType::F32, Shape::Vec(q), Access::Read),
            buf("s11", DType::F32, Shape::Vec(q), Access::Read),
            buf("s12", DType::F32, Shape::Vec(q), Access::Read),
            buf("s22", DType::F32, Shape::Vec(q), Access::Read),
            buf("ybar", DType::F32, Shape::Vec(q), Access::Read),
            buf("tr_inv", DType::F32, Shape::Vec(q), Access::Read),
            buf("mean", DType::F32, Shape::Vec(q), Access::Write),
            buf("var", DType::F32, Shape::Vec(q), Access::Write),
            buf("std", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![sp("kf"), sp("eta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: q,
            cols: one,
            stores: vec![(8, mean), (9, var), (10, std)],
        },
    }
}

/// Stage-1 Lipschitz lower-bound cone filter:
/// `cone[q] = max_i (ys[q, i] - lip * sqrt(max(qd2[q, i], 0)))`.
#[must_use]
pub fn krig_cone() -> KernelSpec {
    let (q, k) = (Dim::Sym("q"), Dim::Sym("k"));
    let dist = Expr::un(UnOp::Sqrt, Expr::max(Expr::mat(0), c(0.0)));
    KernelSpec {
        name: "krig_cone",
        dims: vec!["q", "k"],
        bufs: vec![
            buf("qd2", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("ys", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("cone", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![sp("lip")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: k,
            op: ReduceOp::Max,
            map_in: Expr::sub(Expr::mat(1), Expr::mul(Expr::Param(0), dist)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Canonical `baux::ir::krig` kernel catalog for cross-target compiler audits.
#[must_use]
pub fn canonical_krig() -> Vec<KernelSpec> {
    vec![
        krig_dist(KrigKernel::Matern52, "krig_d2_m52"),
        krig_dist(KrigKernel::SquaredExp, "krig_d2_rbf"),
        krig_qdist(KrigKernel::Matern52, "krig_qd2_m52"),
        krig_qdist(KrigKernel::SquaredExp, "krig_qd2_rbf"),
        krig_ymean(),
        krig_ycent(),
        krig_rsum(),
        krig_mv(),
        krig_dot(),
        krig_trace(),
        krig_pred(),
        krig_cone(),
    ]
}
