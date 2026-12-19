//! Single-source `#![no_std]` multi-trust-region Bayesian Optimization
//! (`TuRBO-m` / `RAASP`), Epistemic Nearest-Neighbor (`ENN`) posterior
//! (`InversePrecision`, `BiasVariance`, `Geometric`), Affine location-scale
//! calibration, `MORBO` augmented Chebyshev scalarization, and UCB / Thompson
//! (`enn_draw`) acquisition expressed directly in `crate::ir` +
//! [`CompiledPlan`](crate::plan::CompiledPlan).
//!
//! Compiles identically to CPU (`State<Cpu>`), Apple Metal 4 (`State<Metal>` /
//! `MetalArena`), NVIDIA CUDA TileIR (`sm_80`/`sm_90`/`sm_100`), StableHLO
//! (`TVM`/`IREE`/`PJRT`), and Lean 4 `TensorIr` (`ir::cpu::emit_lean`).

use alloc::vec;
use alloc::vec::Vec;

use crate::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};

mod kernels;
mod knn;
mod lower;

use kernels::{NOISE_FLOOR, PREC_EPS, c};

pub use kernels::{
    bo_chebmin, bo_chebsum, bo_dot, bo_post, bo_qdist, bo_raasp, bo_regobj, bo_thompson, bo_topk,
    bo_trbest, bo_wnorm, bo_wsum,
};
pub use knn::{bo_knninit, bo_knnl2};
pub use lower::{BoCfg, BoPlan, BoShape, BoSlots, bo_indices, lower_bo};

/// Device-posterior ENN precision weights over `[qm, k]` from tree-kNN
/// `(dists [q, ink], ids [q, ink])`:
/// `wsum[r] = sum_j w_raw(r, j)`, `weights[r, j] = w_raw(r, j) / wsum[r]`.
#[must_use]
pub fn bo_momw() -> KernelSpec {
    let (qm, q, k, ink, nobs, met) = (
        Dim::Sym("qm"),
        Dim::Sym("q"),
        Dim::Sym("k"),
        Dim::Sym("ink"),
        Dim::Sym("nobs"),
        Dim::Sym("met"),
    );
    let qr = Expr::load(4, Expr::Row);
    let mr = Expr::load(5, Expr::Row);
    let at = Expr::add(Expr::fma(qr, Expr::dim(ink), Expr::Param(0)), Expr::Col);
    let row_id = Expr::load(1, at.clone());
    let obs = Expr::fma(row_id, Expr::dim(met), mr.clone());
    let sc = Expr::load(3, mr);
    let v = Expr::mul(
        Expr::Param(1),
        Expr::div(Expr::load(2, obs), Expr::mul(sc.clone(), sc)),
    );
    let d2 = Expr::load(0, at);
    let den = Expr::max(
        Expr::add(
            c(PREC_EPS),
            Expr::add(Expr::mul(Expr::Param(2), d2), Expr::add(Expr::Param(3), v)),
        ),
        c(PREC_EPS),
    );
    let wraw = Expr::div(c(1.0), den);
    let wnorm = Expr::div(wraw.clone(), Expr::RedVal);
    KernelSpec {
        name: "bo_momw",
        dims: vec!["qm", "q", "k", "ink", "nobs", "met"],
        bufs: vec![
            buf("dists", DType::F32, Shape::Mat(q, ink), Access::Read),
            buf("ids", DType::U32, Shape::Mat(q, ink), Access::Read),
            buf("vars", DType::F32, Shape::Mat(nobs, met), Access::Read),
            buf("scales", DType::F32, Shape::Vec(met), Access::Read),
            buf("qrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("mrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("wsum", DType::F32, Shape::Vec(qm), Access::Write),
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Write),
        ],
        scalars: vec![sp("skip"), sp("hasvar"), sp("epistemic"), sp("aleatoric")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: wraw,
            out_buf: 6,
            post: vec![(7, wnorm)],
        },
    }
}

/// Device-posterior ENN means `means[r] = sum_j weights[r, j] *
/// outcomes[ids[at] * met + m]`.
#[must_use]
pub fn bo_momy() -> KernelSpec {
    let (qm, q, k, ink, nobs, met) = (
        Dim::Sym("qm"),
        Dim::Sym("q"),
        Dim::Sym("k"),
        Dim::Sym("ink"),
        Dim::Sym("nobs"),
        Dim::Sym("met"),
    );
    let qr = Expr::load(3, Expr::Row);
    let mr = Expr::load(4, Expr::Row);
    let at = Expr::add(Expr::fma(qr, Expr::dim(ink), Expr::Param(0)), Expr::Col);
    let row_id = Expr::load(0, at);
    let obs = Expr::fma(row_id, Expr::dim(met), mr);
    let y = Expr::load(1, obs);
    KernelSpec {
        name: "bo_momy",
        dims: vec!["qm", "q", "k", "ink", "nobs", "met"],
        bufs: vec![
            buf("ids", DType::U32, Shape::Mat(q, ink), Access::Read),
            buf("outcomes", DType::F32, Shape::Mat(nobs, met), Access::Read),
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Read),
            buf("qrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("mrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("means", DType::F32, Shape::Vec(qm), Access::Write),
        ],
        scalars: vec![sp("skip")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(2), y),
            out_buf: 5,
            post: vec![],
        },
    }
}

/// Device-posterior ENN weight L2 norm `l2[r] = sqrt(sum_j weights[r, j]^2)`.
#[must_use]
pub fn bo_moml2() -> KernelSpec {
    let (qm, k) = (Dim::Sym("qm"), Dim::Sym("k"));
    let w = Expr::mat(0);
    KernelSpec {
        name: "bo_moml2",
        dims: vec!["qm", "k"],
        bufs: vec![
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Read),
            buf("w2sum", DType::F32, Shape::Vec(qm), Access::Write),
            buf("l2", DType::F32, Shape::Vec(qm), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(w.clone(), w),
            out_buf: 1,
            post: vec![(2, Expr::un(UnOp::Sqrt, Expr::max(Expr::RedVal, c(0.0))))],
        },
    }
}

/// Device-posterior ENN standard error:
/// `nsum[r] = sum_j weights[r, j] * noise_gate * (aleatoric + hasvar *
/// vars[obs] / scale[m]^2)`, `errors[r] = sqrt(max(1 / wsum[r] + nsum[r],
/// 1e-9)) * scale[m]`.
#[must_use]
pub fn bo_momse() -> KernelSpec {
    let (qm, q, k, ink, nobs, met) = (
        Dim::Sym("qm"),
        Dim::Sym("q"),
        Dim::Sym("k"),
        Dim::Sym("ink"),
        Dim::Sym("nobs"),
        Dim::Sym("met"),
    );
    let qr = Expr::load(4, Expr::Row);
    let mr = Expr::load(5, Expr::Row);
    let at = Expr::add(Expr::fma(qr, Expr::dim(ink), Expr::Param(0)), Expr::Col);
    let row_id = Expr::load(0, at);
    let obs = Expr::fma(row_id, Expr::dim(met), mr.clone());
    let sc = Expr::load(2, mr.clone());
    let v = Expr::mul(
        Expr::Param(1),
        Expr::div(Expr::load(1, obs), Expr::mul(sc.clone(), sc)),
    );
    let nz = Expr::mul(Expr::Param(2), Expr::add(Expr::Param(3), v));
    let inv_w = Expr::div(c(1.0), Expr::buf(6));
    let se = Expr::mul(
        Expr::un(
            UnOp::Sqrt,
            Expr::max(Expr::add(inv_w, Expr::RedVal), c(PREC_EPS)),
        ),
        Expr::load(2, mr),
    );
    KernelSpec {
        name: "bo_momse",
        dims: vec!["qm", "q", "k", "ink", "nobs", "met"],
        bufs: vec![
            buf("ids", DType::U32, Shape::Mat(q, ink), Access::Read),
            buf("vars", DType::F32, Shape::Mat(nobs, met), Access::Read),
            buf("scales", DType::F32, Shape::Vec(met), Access::Read),
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Read),
            buf("qrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("mrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("wsum", DType::F32, Shape::Vec(qm), Access::Read),
            buf("nsum", DType::F32, Shape::Vec(qm), Access::Write),
            buf("errors", DType::F32, Shape::Vec(qm), Access::Write),
        ],
        scalars: vec![sp("skip"), sp("hasvar"), sp("noise"), sp("aleatoric")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(3), nz),
            out_buf: 7,
            post: vec![(8, se)],
        },
    }
}

/// Multi-seed ENN Thompson draw over `[sqm, k]` (`sqm = seeds * qm`):
/// `zsum[r] = sum_j weights[rmod[r], j] * znorm[r, j]`,
/// `out[r] = means[rmod[r]] + (errors[rmod[r]] / max(l2[rmod[r]], 1e-12)) *
/// zsum[r]`.
#[must_use]
pub fn bo_draw() -> KernelSpec {
    let (sqm, qm, k) = (Dim::Sym("sqm"), Dim::Sym("qm"), Dim::Sym("k"));
    let rmod = Expr::load(5, Expr::Row);
    let w = Expr::load(0, Expr::fma(rmod.clone(), Expr::dim(k), Expr::Col));
    let mu = Expr::load(2, rmod.clone());
    let se = Expr::load(3, rmod.clone());
    let l2 = Expr::max(Expr::load(4, rmod), c(NOISE_FLOOR));
    let ts = Expr::add(mu, Expr::mul(Expr::div(se, l2), Expr::RedVal));
    KernelSpec {
        name: "bo_draw",
        dims: vec!["sqm", "qm", "k"],
        bufs: vec![
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Read),
            buf("znorm", DType::F32, Shape::Mat(sqm, k), Access::Read),
            buf("means", DType::F32, Shape::Vec(qm), Access::Read),
            buf("errors", DType::F32, Shape::Vec(qm), Access::Read),
            buf("l2", DType::F32, Shape::Vec(qm), Access::Read),
            buf("rmod", DType::U32, Shape::Vec(sqm), Access::Read),
            buf("zsum", DType::F32, Shape::Vec(sqm), Access::Write),
            buf("out", DType::F32, Shape::Vec(sqm), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: sqm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(w, Expr::mat(1)),
            out_buf: 6,
            post: vec![(7, ts)],
        },
    }
}

/// Canonical `baux::ir::bo` kernel catalog for cross-target compiler and Lean
/// `TensorIr` audits.
#[must_use]
pub fn canonical_bo() -> Vec<KernelSpec> {
    vec![
        bo_raasp(),
        bo_qdist(),
        bo_wsum(),
        bo_wnorm(),
        bo_dot(),
        bo_post(),
        bo_thompson(),
        bo_chebmin(),
        bo_chebsum(),
        bo_trbest(),
        bo_regobj(),
        bo_topk(false),
        bo_topk(true),
        bo_momw(),
        bo_momy(),
        bo_moml2(),
        bo_momse(),
        bo_draw(),
        bo_knninit(),
        bo_knnl2(),
    ]
}

#[cfg(test)]
mod tests;
