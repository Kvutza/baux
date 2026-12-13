//! Reduction, Frobenius/`AdaNs` normalization, and RMSNorm gain update specs.

use alloc::vec;

use super::expr::{ada_next, anorm_inv, c, clamp_sym, fin_mask};
use baux_ir::target::{CTRL_ELR, CTRL_LEN};
use baux_ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};

/// Device-side scalar reduction `out[0] = scale * sum_j vec[j]`.
#[must_use]
pub fn vec_sum() -> KernelSpec {
    let one = Dim::Lit(1);
    let n = Dim::Sym("n");
    KernelSpec {
        name: "vec_sum",
        dims: vec!["n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(one, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(one), Access::Write),
        ],
        scalars: vec![sp("scale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: one,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::Param(0)),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Row-wise sum of squares `out[r] = sum_c src[r, c]^2` (`m` parallel CTAs).
#[must_use]
pub fn row_ssq() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let x = Expr::mat(0);
    KernelSpec {
        name: "row_ssq",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(x.clone(), x),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Per-block row reduction `out[b] = sum_j src[b, j]` over `m` independent
/// blocks.
#[must_use]
pub(crate) fn block_sum() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    KernelSpec {
        name: "block_sum",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Per-block Frobenius normalization `dst[b, j] = src[b, j] * rsqrt(ssq[b] +
/// eps)`.
#[must_use]
pub(crate) fn block_rnorm() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let inv = Expr::un(
        UnOp::Rsqrt,
        Expr::add(Expr::load(1, Expr::Row), Expr::Param(0)),
    );
    KernelSpec {
        name: "block_rnorm",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(2, Expr::mul(Expr::mat(0), inv))],
        },
    }
}

/// Parallel 2D Frobenius normalization `dst[r, c] = src[r, c] * rsqrt(ssq[0] +
/// eps)` fed by `row_ssq` + `vec_sum`.
#[must_use]
pub fn mat_rnorm() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let ssq = Expr::max(Expr::load(1, Expr::ConstU32(0)), c(0.0));
    let inv = Expr::un(UnOp::Rsqrt, Expr::add(ssq, Expr::Param(0)));
    KernelSpec {
        name: "mat_rnorm",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(one), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(2, Expr::mul(Expr::mat(0), inv))],
        },
    }
}

/// Device-gated EMA update-norm scale (`AdaNs`):
/// `C_{t+1} = beta * C_t + (1 - beta) * ||G_t||_F` (seeded to `||G_0||_F` on
/// first step), preserving `c_old` bit-identically when `gscale[0] == 0` or
/// inputs are non-finite.
#[must_use]
pub fn ada_scale() -> KernelSpec {
    let one = Dim::Lit(1);
    let c_next = ada_next(
        Expr::BufElem(0),
        Expr::BufElem(1),
        Expr::BufElem(2),
        Expr::Param(0),
    );
    KernelSpec {
        name: "ada_scale",
        dims: vec![],
        bufs: vec![
            buf("ssq", DType::F32, Shape::Vec(one), Access::Read),
            buf("c_old", DType::F32, Shape::Vec(one), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: one,
            cols: one,
            stores: vec![(1, c_next)],
        },
    }
}

/// Adaptive-scale Frobenius normalization (`AdaNs`): normalizes `src` by
/// `1 / max(ada_c[0], max(||src||_F, eps))`, guaranteeing `||dst||_F <= 1`
/// while preventing scale collapse on oscillating momentum.
#[must_use]
pub fn mat_anorm() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let inv = anorm_inv(
        Expr::load(1, Expr::ConstU32(0)),
        Expr::load(2, Expr::ConstU32(0)),
        Expr::Param(0),
    );
    KernelSpec {
        name: "mat_anorm",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(one), Access::Read),
            buf("ada_c", DType::F32, Shape::Vec(one), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, Expr::mul(Expr::mat(0), inv))],
        },
    }
}

/// Batched device-gated fitting-free `AdaNs` EMA norm scale
/// (`RelFaml.mat_ada`): updates `c[b] = beta * c[b] + (1 - beta) *
/// sqrt(ssq[b])` independently for each matrix `b < batch`, preserving `c[b]`
/// bit-identically on spike skip.
#[must_use]
pub fn ada_bscale() -> KernelSpec {
    let batch = Dim::Sym("batch");
    let one = Dim::Lit(1);
    let c_next = ada_next(
        Expr::mat(0),
        Expr::mat(1),
        Expr::load(2, Expr::ConstU32(0)),
        Expr::Param(0),
    );
    KernelSpec {
        name: "ada_bscale",
        dims: vec!["batch"],
        bufs: vec![
            buf("ssq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("c_old", DType::F32, Shape::Vec(batch), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: batch,
            cols: one,
            stores: vec![(1, c_next)],
        },
    }
}

/// Batched adaptive-scale Frobenius normalization (`AdaNs`): divides each
/// flattened matrix row `b < m` (`n = matrix_rows * cols`) by
/// `max(ada_c[b], max(sqrt(ssq[b]), eps))`.
#[must_use]
pub fn block_anorm() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let inv = anorm_inv(
        Expr::load(1, Expr::Row),
        Expr::load(2, Expr::Row),
        Expr::Param(0),
    );
    KernelSpec {
        name: "block_anorm",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(m), Access::Read),
            buf("ada_c", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, Expr::mul(Expr::mat(0), inv))],
        },
    }
}

/// Batched adaptive-scale Frobenius normalization emitting both `F32` and
/// low-precision (`BF16`/`FP16`) outputs in one pass, avoiding a separate
/// `cast_bf16` launch and global read of `n_mat`.
#[must_use]
pub fn anorm_dual(out_dt: DType) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let inv = anorm_inv(
        Expr::load(1, Expr::Row),
        Expr::load(2, Expr::Row),
        Expr::Param(0),
    );
    let val = Expr::mul(Expr::mat(0), inv);
    let name = if out_dt == DType::Bf16 {
        "anorm_bf16"
    } else {
        "anorm_f16"
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(m), Access::Read),
            buf("ada_c", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
            buf("dst_lo", out_dt, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, val.clone()), (4, val)],
        },
    }
}

/// Batched Frobenius normalization emitting both `F32` and low-precision
/// (`BF16`/`FP16`) outputs in one pass.
#[must_use]
pub(crate) fn rnorm_dual(out_dt: DType) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let inv = Expr::un(
        UnOp::Rsqrt,
        Expr::add(Expr::load(1, Expr::Row), Expr::Param(0)),
    );
    let val = Expr::mul(Expr::mat(0), inv);
    let name = if out_dt == DType::Bf16 {
        "rnorm_bf16"
    } else {
        "rnorm_f16"
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
            buf("dst_lo", out_dt, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(2, val.clone()), (3, val)],
        },
    }
}

/// RMSNorm scale cross-moment `gw[c] = sum_r dx[r, c] * x[r, c] * rsqrt(ss[r] *
/// inv_d + eps)`.
#[must_use]
pub fn norm_grad() -> KernelSpec {
    let (d, t) = (Dim::Sym("d"), Dim::Sym("t"));
    let idx = Expr::fma(Expr::Col, Expr::dim(d), Expr::Row);
    let x = Expr::load(0, idx.clone());
    let dx = Expr::load(1, idx);
    let ss = Expr::load(2, Expr::Col);
    let ir = Expr::un(UnOp::Rsqrt, Expr::fma(ss, Expr::Param(0), Expr::Param(1)));
    KernelSpec {
        name: "norm_grad",
        dims: vec!["d", "t"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(t, d), Access::Read),
            buf("dx", DType::F32, Shape::Mat(t, d), Access::Read),
            buf("ss", DType::F32, Shape::Vec(t), Access::Read),
            buf("gw", DType::F32, Shape::Vec(d), Access::Write),
        ],
        scalars: vec![sp("inv_d"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: d,
            cols: t,
            op: ReduceOp::Sum,
            map_in: Expr::mul(dx, Expr::mul(x, ir)),
            out_buf: 3,
            post: vec![],
        },
    }
}

/// Chooses a power-of-2 chunk count dividing `t` for coalesced two-stage
/// `norm_part` + `norm_sum` on CUDA (`>= 64` rows/chunk, `<= 512` parts).
#[must_use]
pub(crate) fn norm_parts(t: u32) -> Option<u32> {
    [512u32, 256, 128, 64, 32, 16, 8, 4]
        .into_iter()
        .find(|&p| t >= p.saturating_mul(64) && t.is_multiple_of(p))
}

/// Stage-1 coalesced RMSNorm gain gradient over `[parts, chunk, d]` into
/// `[parts, d]` (`100%` contiguous along `d`, zero strided gathers).
#[must_use]
pub fn norm_part() -> KernelSpec {
    let (parts, chunk, d) = (Dim::Sym("parts"), Dim::Sym("chunk"), Dim::Sym("d"));
    let ir = Expr::un(
        UnOp::Rsqrt,
        Expr::fma(Expr::mat(2), Expr::Param(0), Expr::Param(1)),
    );
    KernelSpec {
        name: "norm_part",
        dims: vec!["parts", "chunk", "d"],
        bufs: vec![
            buf(
                "x",
                DType::F32,
                Shape::BatchedMat(parts, chunk, d),
                Access::Read,
            ),
            buf(
                "dx",
                DType::F32,
                Shape::BatchedMat(parts, chunk, d),
                Access::Read,
            ),
            buf("ss", DType::F32, Shape::Mat(parts, chunk), Access::Read),
            buf("part", DType::F32, Shape::Mat(parts, d), Access::Write),
        ],
        scalars: vec![sp("inv_d"), sp("eps")],
        schedule: TileSchedule {
            threads: 128,
            ..TileSchedule::default()
        },
        pattern: Pattern::AxisReduce {
            outer: parts,
            reduce: chunk,
            inner: d,
            ops: vec![ReduceOp::Sum],
            map_in: vec![Expr::mul(Expr::buf(1), Expr::mul(Expr::buf(0), ir))],
            out_bufs: vec![3],
        },
    }
}

/// Stage-2 RMSNorm gain reduction summing `[parts, d]` -> `[d]`.
#[must_use]
pub fn norm_sum() -> KernelSpec {
    let (parts, d) = (Dim::Sym("parts"), Dim::Sym("d"));
    KernelSpec {
        name: "norm_sum",
        dims: vec!["parts", "d"],
        bufs: vec![
            buf("part", DType::F32, Shape::Mat(parts, d), Access::Read),
            buf("gw", DType::F32, Shape::Vec(d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule {
            threads: 128,
            ..TileSchedule::default()
        },
        pattern: Pattern::AxisReduce {
            outer: Dim::Lit(1),
            reduce: parts,
            inner: d,
            ops: vec![ReduceOp::Sum],
            map_in: vec![Expr::buf(0)],
            out_bufs: vec![1],
        },
    }
}

/// Device-gated clamped update for 1-D RMSNorm gain vectors `gamma [d]`.
#[must_use]
pub fn gated_norm() -> KernelSpec {
    let d = Dim::Sym("d");
    let one = Dim::Lit(1);
    let clen = Dim::Lit(CTRL_LEN as u32);
    let gs = Expr::load(3, Expr::ConstU32(0));
    let lr = Expr::mul(Expr::load(2, Expr::ConstU32(CTRL_ELR as u32)), gs.clone());
    let w_old = Expr::mat(0);
    let g_raw = Expr::mat(1);
    let g_ok = fin_mask(g_raw.clone());
    let g = clamp_sym(g_raw, 1.0e9);
    let cap = Expr::un(
        UnOp::Sqrt,
        Expr::fma(Expr::mul(g.clone(), g.clone()), c(1.0), c(1.0)),
    );
    let cand = Expr::max(
        Expr::sub(w_old.clone(), Expr::mul(lr, Expr::div(g, cap))),
        c(0.05),
    );
    let next = Expr::sel(gs, Expr::sel(g_ok, cand, w_old.clone()), w_old);
    KernelSpec {
        name: "gated_norm",
        dims: vec!["d"],
        bufs: vec![
            buf("w", DType::F32, Shape::Vec(d), Access::ReadWrite),
            buf("gw", DType::F32, Shape::Vec(d), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: d,
            cols: one,
            stores: vec![(0, next)],
        },
    }
}
