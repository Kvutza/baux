//! Canonical GEMM, grouped/ragged GEMM, split-K reduction, and precision cast
//! kernel specifications.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};
use super::build::{c, p, rd, ru, rw, wr};

/// Accumulation mode flag (`true` = add into existing `out`, `false` =
/// overwrite).
pub type Accum = bool;

/// Matrix transpose and accumulation mode for batched GEMM kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmMode {
    pub trans_a: bool,
    pub trans_b: bool,
    pub accum: bool,
}

const GEMM_NAMES: [&str; 8] = [
    "bgemm_nn",
    "bgemm_nn_acc",
    "bgemm_nt",
    "bgemm_nt_acc",
    "bgemm_tn",
    "bgemm_tn_acc",
    "bgemm_tt",
    "bgemm_tt_acc",
];

const BF16_NAMES: [&str; 8] = [
    "bgemm_nn_bf16",
    "bgemm_nn_bf16_acc",
    "bgemm_nt_bf16",
    "bgemm_nt_bf16_acc",
    "bgemm_tn_bf16",
    "bgemm_tn_bf16_acc",
    "bgemm_tt_bf16",
    "bgemm_tt_bf16_acc",
];

const H16_NAMES: [&str; 8] = [
    "bgemm_nn_h16",
    "bgemm_nn_h16_acc",
    "bgemm_nt_h16",
    "bgemm_nt_h16_acc",
    "bgemm_tn_h16",
    "bgemm_tn_h16_acc",
    "bgemm_tt_h16",
    "bgemm_tt_h16_acc",
];

const fn mode_idx(m: GemmMode) -> usize {
    ((m.trans_a as usize) << 2) | ((m.trans_b as usize) << 1) | (m.accum as usize)
}

/// Batched GEMM `out[b] = (accum ? out[b] : 0) + alpha * op(lhs[b]) @
/// op(rhs[b])`. `op(lhs)` is `[m, k]`, `op(rhs)` is `[k, n]`; stored `[k, m]` /
/// `[n, k]` when transposed. Covers `bgemm_{nn,nt,tn}`, `polar_gram` (`nt`),
/// `polar_poly`, `ro_logits`, and `krig_dist` by schedule.
pub fn bgemm(trans_a: bool, trans_b: bool, accum: Accum, sched: TileSchedule) -> KernelSpec {
    let mode = GemmMode {
        trans_a,
        trans_b,
        accum,
    };
    let (b, m, n, k) = (Dim::Var(0), Dim::Var(1), Dim::Var(2), Dim::Var(3));
    let lhs = if trans_a {
        Shape::BatchedMat(b, k, m)
    } else {
        Shape::BatchedMat(b, m, k)
    };
    let rhs = if trans_b {
        Shape::BatchedMat(b, n, k)
    } else {
        Shape::BatchedMat(b, k, n)
    };
    let out_shape = Shape::BatchedMat(b, m, n);
    let out = if accum {
        rw("out", out_shape)
    } else {
        wr("out", out_shape)
    };
    KernelSpec {
        name: GEMM_NAMES[mode_idx(mode)],
        dims: vec!["batch", "m", "n", "k"],
        bufs: vec![rd("lhs", lhs), rd("rhs", rhs), out],
        scalars: vec![sp("alpha")],
        schedule: sched,
        pattern: Pattern::Gemm {
            m,
            n,
            k,
            batch: b,
            trans_a,
            trans_b,
            accum,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: Some(0),
            epilogue: None,
        },
    }
}

/// Batched GEMM with lower-precision operands (`dt`, e.g. `F16` or `Bf16`) and
/// `F32` accumulator output (`alpha = 1.0`).
pub fn bgemm_dtype(
    dt: DType,
    trans_a: bool,
    trans_b: bool,
    accum: Accum,
    sched: TileSchedule,
) -> KernelSpec {
    let mode = GemmMode {
        trans_a,
        trans_b,
        accum,
    };
    let mut spec = bgemm(trans_a, trans_b, accum, sched);
    let idx = mode_idx(mode);
    spec.name = match dt {
        DType::Bf16 => BF16_NAMES[idx],
        _ => H16_NAMES[idx],
    };
    spec.bufs[0].dtype = dt;
    spec.bufs[1].dtype = dt;
    spec.scalars.clear();
    if let Pattern::Gemm { alpha_param, .. } = &mut spec.pattern {
        *alpha_param = None;
    }
    spec
}

/// FP16-operand TensorCore / Metal4-TensorOps batched GEMM (`F32` accumulator,
/// `alpha = 1.0`).
pub fn bgemm_half(trans_a: bool, trans_b: bool, accum: Accum, sched: TileSchedule) -> KernelSpec {
    bgemm_dtype(DType::F16, trans_a, trans_b, accum, sched)
}

/// BF16-operand TensorCore batched GEMM (`F32` accumulator, `alpha = 1.0`).
pub fn bgemm_bf16(trans_a: bool, trans_b: bool, accum: Accum, sched: TileSchedule) -> KernelSpec {
    bgemm_dtype(DType::Bf16, trans_a, trans_b, accum, sched)
}

/// Deterministic zero-atomic split-K `NT` GEMM (`out[s] = lhs[:, k0..k1] @
/// rhs[:, k0..k1]^T`) for tall-K contractions (`K >> M, N`) so each split keeps
/// its active `B` slice inside on-chip L2/SLC cache.
pub fn bgemm_splitk(dt: DType, sched: TileSchedule) -> KernelSpec {
    let (s, m, n, k) = (Dim::Var(0), Dim::Var(1), Dim::Var(2), Dim::Var(3));
    let name = match dt {
        DType::Bf16 => "bgemm_sk_bf16",
        _ => "bgemm_sk_h16",
    };
    KernelSpec {
        name,
        dims: vec!["splits", "m", "n", "k"],
        bufs: vec![
            buf("lhs", dt, Shape::Mat(m, k), Access::Read),
            buf("rhs", dt, Shape::Mat(n, k), Access::Read),
            wr("out", Shape::BatchedMat(s, m, n)),
        ],
        scalars: Vec::new(),
        schedule: sched.with_hint(super::super::uop::OpHint::SplitK),
        pattern: Pattern::Gemm {
            m,
            n,
            k,
            batch: s,
            trans_a: false,
            trans_b: true,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: None,
            epilogue: None,
        },
    }
}

/// Deterministic zero-atomic split-K partial reduction (`out[j] = sum_s
/// part[s, j]`) paired with [`bgemm_splitk`].
pub fn splitk_sum() -> KernelSpec {
    let (splits, inner) = (Dim::Var(0), Dim::Var(1));
    KernelSpec {
        name: "splitk_sum",
        dims: vec!["splits", "inner"],
        bufs: vec![
            rd("part", Shape::BatchedMat(Dim::Lit(1), splits, inner)),
            wr("out", Shape::Mat(Dim::Lit(1), inner)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::vectorized(256, 4, 1)
            .with_hint(super::super::uop::OpHint::SplitKSum),
        pattern: Pattern::AxisReduce {
            outer: Dim::Lit(1),
            reduce: splits,
            inner,
            ops: vec![ReduceOp::Sum],
            map_in: vec![Expr::buf(0)],
            out_bufs: vec![1],
        },
    }
}

/// Zero-atomic grouped/ragged MoE GEMM (`for p in off[e]..off[e+1]`):
/// `C[p, j] = (accum ? C[p, j] : 0) + alpha * sum_l A[tok[p], l] * op(B[e])[l,
/// j]`.
pub fn ragged_gemm(trans_b: bool, accum: bool, mut sched: TileSchedule) -> KernelSpec {
    if sched.bk == 0 {
        sched.bk = 16;
    }
    let (e, ep1, r, t, n, k) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
        Dim::Var(5),
    );
    let b_shape = if trans_b {
        Shape::BatchedMat(e, n, k)
    } else {
        Shape::BatchedMat(e, k, n)
    };
    let c_shape = Shape::Mat(t, n);
    let out = if accum {
        rw("out", c_shape)
    } else {
        wr("out", c_shape)
    };
    KernelSpec {
        name: match (trans_b, accum) {
            (false, false) => "ragged_gemm_nn",
            (true, false) => "ragged_gemm_nt",
            (false, true) => "ragged_gemm_nn_acc",
            (true, true) => "ragged_gemm_nt_acc",
        },
        dims: vec!["experts", "experts_p1", "rows", "tokens", "n", "k"],
        bufs: vec![
            rd("lhs", Shape::Mat(r, k)),
            rd("rhs", b_shape),
            out,
            ru("off", Shape::Vec(ep1)),
            ru("tok", Shape::Vec(t)),
        ],
        scalars: vec![sp("alpha")],
        schedule: sched,
        pattern: Pattern::RaggedGemm {
            experts: e,
            tokens: t,
            n,
            k,
            trans_b,
            accum,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            off_buf: 3,
            tok_buf: 4,
            alpha_param: Some(0),
        },
    }
}

/// Fused batched GEMM + residual bias add + scale + ReLU epilogue via
/// `Expr::Acc`: `out[b, i, j] = max(((lhs @ rhs)[b, i, j] + bias[j]) * scale,
/// 0)`.
pub fn gemm_epilogue(sched: TileSchedule) -> KernelSpec {
    let (b, m, n, k) = (Dim::Var(0), Dim::Var(1), Dim::Var(2), Dim::Var(3));
    let ep = Expr::max(
        Expr::mul(Expr::add(Expr::acc(), Expr::mat(2)), p(0)),
        c(0.0),
    );
    KernelSpec {
        name: "gemm_epilogue",
        dims: vec!["batch", "m", "n", "k"],
        bufs: vec![
            rd("lhs", Shape::BatchedMat(b, m, k)),
            rd("rhs", Shape::BatchedMat(b, k, n)),
            rd("bias", Shape::Vec(n)),
            wr("out", Shape::BatchedMat(b, m, n)),
        ],
        scalars: vec![sp("scale")],
        schedule: sched,
        pattern: Pattern::Gemm {
            m,
            n,
            k,
            batch: b,
            trans_a: false,
            trans_b: false,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 3,
            alpha_param: None,
            epilogue: Some(ep),
        },
    }
}

/// Elementwise `F32 -> dt` cast kernel (`dt` in `{F16, Bf16}`).
pub fn cast_dtype(dt: DType) -> KernelSpec {
    let name = match dt {
        DType::Bf16 => "cast_bf16",
        _ => "cast_f16",
    };
    let store_expr = if dt == DType::F16 {
        Expr::un(UnOp::ToF16, Expr::mat(0))
    } else {
        Expr::mat(0)
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            rd("src", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            buf(
                "dst",
                dt,
                Shape::Mat(Dim::Var(0), Dim::Var(1)),
                Access::Write,
            ),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::vectorized(256, 4, 1).with_hint(super::super::uop::OpHint::CastVec),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(1, store_expr)],
        },
    }
}

/// Elementwise `F32 -> dt` cast kernel with `[m, n] -> [n, m]` matrix
/// transpose so K-strided `TN`/`NN` GEMM inputs feed Metal 4's K-contiguous
/// `NT` fast path with zero extra memory passes.
pub fn cast_trans(dt: DType) -> KernelSpec {
    let name = match dt {
        DType::Bf16 => "cast_bf16_t",
        _ => "cast_f16_t",
    };
    let idx = Expr::fma(Expr::Col, Expr::dim(Dim::Var(1)), Expr::Row);
    let load = Expr::load(0, idx);
    let store_expr = if dt == DType::F16 {
        Expr::un(UnOp::ToF16, load)
    } else {
        load
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            rd("src", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            buf(
                "dst",
                dt,
                Shape::Mat(Dim::Var(1), Dim::Var(0)),
                Access::Write,
            ),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default().with_hint(super::super::uop::OpHint::CastTrans),
        pattern: Pattern::Map {
            rows: Dim::Var(1),
            cols: Dim::Var(0),
            stores: vec![(1, store_expr)],
        },
    }
}

/// Elementwise `F32 -> F16` cast kernel.
pub fn cast_f16() -> KernelSpec {
    cast_dtype(DType::F16)
}

/// Elementwise `F32 -> Bf16` cast kernel.
pub fn cast_bf16() -> KernelSpec {
    cast_dtype(DType::Bf16)
}

/// Elementwise `dt -> F32` upcast kernel (`dt` in `{F16, Bf16}`).
pub fn cast_f32(dt: DType) -> KernelSpec {
    let name = match dt {
        DType::Bf16 => "cast_bf32",
        _ => "cast_h32",
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf(
                "src",
                dt,
                Shape::Mat(Dim::Var(0), Dim::Var(1)),
                Access::Read,
            ),
            buf(
                "dst",
                DType::F32,
                Shape::Mat(Dim::Var(0), Dim::Var(1)),
                Access::Write,
            ),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::vectorized(256, 4, 1),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(1, Expr::mat(0))],
        },
    }
}
