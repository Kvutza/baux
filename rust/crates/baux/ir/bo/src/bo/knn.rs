//! Portable KNN buffer-initialization and tiled squared-L2 distance
//! [`KernelSpec`] builders shared by Metal, CPU, StableHLO, and CUDA TileIR.

use alloc::vec;

use crate::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, buf, sp,
};

/// Initializes KNN result arrays to `(inf, fill[0])` across `total` entries.
#[must_use]
pub fn bo_knninit() -> KernelSpec {
    let total = Dim::Sym("total");
    let one = Dim::Lit(1);
    KernelSpec {
        name: "bo_knninit",
        dims: vec!["total"],
        bufs: vec![
            buf("dists", DType::F32, Shape::Vec(total), Access::Write),
            buf("ids", DType::U32, Shape::Vec(total), Access::Write),
            buf("fill", DType::U32, Shape::Scalar, Access::Read),
        ],
        scalars: vec![sp("inf")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: total,
            cols: one,
            stores: vec![(0, Expr::Param(0)), (1, Expr::load(2, Expr::ConstU32(0)))],
        },
    }
}

/// Tiled squared-L2 distance kernel for exact KNN scan:
/// `dists[p] = sum_c (rows[(tstart + t), c] - queries[q, c])^2`,
/// where `(q, t)` are supplied via `qids`/`tids` (`pairs = queries * tile`).
/// Callers mask `t >= trows` during top-k selection (matching `topk_16` and
/// `local_topk`), while `t` is clamped to `trows - 1` to keep loads in bounds.
#[must_use]
pub fn bo_knnl2() -> KernelSpec {
    let pairs = Dim::Sym("pairs");
    let dim = Dim::Sym("dim");
    let tstart = Dim::Sym("tstart");
    let trows = Dim::Sym("trows");
    let q = Expr::load(2, Expr::Row);
    let t = Expr::load(3, Expr::Row);
    let tlast = Expr::max(Expr::sub(Expr::dim(trows), Expr::c(1.0)), Expr::c(0.0));
    let tsafe = Expr::bin(BinOp::Min, t, tlast);
    let ridx = Expr::add(Expr::dim(tstart), tsafe);
    let r_at = Expr::fma(ridx, Expr::dim(dim), Expr::Col);
    let q_at = Expr::fma(q, Expr::dim(dim), Expr::Col);
    let diff = Expr::sub(Expr::load(0, r_at), Expr::load(1, q_at));
    KernelSpec {
        name: "bo_knnl2",
        dims: vec!["pairs", "dim", "tstart", "trows"],
        bufs: vec![
            buf("rows", DType::F32, Shape::Vec(dim), Access::Read),
            buf("queries", DType::F32, Shape::Vec(dim), Access::Read),
            buf("qids", DType::U32, Shape::Vec(pairs), Access::Read),
            buf("tids", DType::U32, Shape::Vec(pairs), Access::Read),
            buf("dists", DType::F32, Shape::Vec(pairs), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: pairs,
            cols: dim,
            op: ReduceOp::Sum,
            map_in: Expr::mul(diff.clone(), diff),
            out_buf: 4,
            post: vec![],
        },
    }
}
