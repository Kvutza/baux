//! Single-source `#![no_std]` batched Local Ordinary Kriging (`laGP`, Gramacy
//! & Apley 2015) and Stage-1 Lipschitz cone filter expressed directly in
//! `baux::semantics::ir` + [`CompiledPlan`].
//!
//! Compiles identically to CPU, Apple Metal 4, and NVIDIA CUDA TileIR
//! (`sm_80`/`sm_90`/`sm_100`) using fused exact 24-bit IEEE-754 FP32 pairwise
//! squared-distance + correlation kernels (`krig_dist`, `krig_qdist` — zero
//! origin cancellation, zero 10-bit TF32 truncation, bit-exact `k(x, x) = 1.0`
//! on duplicates), `ops::spd_tiny` (`Pattern::SmallSpd` with 6-term Ozaki
//! exact-FP32 TF32 splitting and unsymmetrized gauge-invariant `Q` on CUDA) for
//! fused SRAM `[Q, k, k]` inversion (`k <= 32`), exact FP32
//! `RowReduce` solves (`krig_rsum`, `krig_mv`, `krig_dot`), and
//! `tr(K_corr (K_corr + eta I)^{-1}) = k - eta * tr(A^{-1})` for exact `1.000x`
//! duplicate-point immunity.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
use crate::semantics::ir::ops;
use crate::semantics::ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};
use crate::semantics::optimizer::krig::{KrigKernel, MAX_K};
use crate::semantics::plan::{CompiledPlan, PlanBuilder, PlanOp, PlanStep, Sharding, ValId};

const SQRT_5: f32 = 2.236_068;
const FIVE_THIRDS: f32 = 5.0 / 3.0;
const SUM_FLOOR: f32 = 1.0e-12;
const TAU_FLOOR: f32 = 1.0e-9;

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

/// Static dimensions for batched Local Ordinary Kriging (`k <= MAX_K = 32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KrigShape {
    pub queries: u32,
    pub k: u32,
    pub dim: u32,
}

/// Hyperparameters for [`lower_krig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KrigCfg {
    pub kernel: KrigKernel,
    pub lengthscale: f32,
    pub nugget: f32,
    pub lip: f32,
    pub spd_steps: u32,
    pub spd_tol: f32,
}

impl Default for KrigCfg {
    fn default() -> Self {
        Self {
            kernel: KrigKernel::Matern52,
            lengthscale: 1.0,
            nugget: 1.0e-3,
            lip: 1.0,
            spd_steps: 48,
            spd_tol: 1.0e-5,
        }
    }
}

/// Persistent SSA slots exposed by [`lower_krig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KrigSlots {
    pub xs: ValId,
    pub qs: ValId,
    pub ys: ValId,
    pub qidx: ValId,
    pub pi: ValId,
    pub pj: ValId,
    pub mean: ValId,
    pub var: ValId,
    pub std: ValId,
    pub cone: ValId,
}

/// Compiled batched `laGP` plan runnable on `State<Cpu>`, `State<Metal>`, and
/// `State<Cuda>`.
#[derive(Clone, Debug)]
pub struct KrigPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: KrigSlots,
    pub shape: KrigShape,
}

/// Builds the constant index vectors `(qidx [q*k], pi [q*k*k], pj [q*k*k])`.
#[must_use]
pub fn krig_indices(queries: u32, k: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let qk = (queries as usize).saturating_mul(k as usize);
    let qkk = qk.saturating_mul(k as usize);
    let mut qidx = Vec::with_capacity(qk);
    let mut pi = Vec::with_capacity(qkk);
    let mut pj = Vec::with_capacity(qkk);
    for q in 0..queries {
        let base = q * k;
        for i in 0..k {
            qidx.push(q);
            for j in 0..k {
                pi.push(base + i);
                pj.push(base + j);
            }
        }
    }
    (qidx, pi, pj)
}

fn view(dims: &[u64], bytes: u64, label: &str) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(dims, bytes)
        .ok_or_else(|| format!("invalid krig view for {label}: dims={dims:?}"))
}

fn kstep(
    name: &'static str,
    spec_idx: usize,
    dims: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
    reads: Vec<ValId>,
    writes: Vec<ValId>,
    barrier: bool,
) -> PlanStep {
    PlanStep {
        op: PlanOp::Kernel {
            name,
            spec_idx,
            dims,
            scalars,
        },
        reads,
        writes,
        lane: ArenaLane::Compute,
        barrier,
    }
}

/// Lowers exact 24-bit FP32 batched Local Ordinary Kriging + Stage-1 Lipschitz
/// cone filter into one pure `#![no_std]` SSA [`CompiledPlan`].
pub fn lower_krig(
    shape: KrigShape,
    cfg: KrigCfg,
    _gemm_sched: TileSchedule,
) -> Result<KrigPlan, String> {
    if shape.queries == 0
        || shape.k == 0
        || (shape.k as usize) > MAX_K
        || shape.dim == 0
        || !cfg.lengthscale.is_finite()
        || cfg.lengthscale <= 0.0
        || !cfg.nugget.is_finite()
        || cfg.nugget < 0.0
        || !cfg.lip.is_finite()
        || cfg.lip < 0.0
        || !cfg.spd_tol.is_finite()
        || cfg.spd_tol < 0.0
    {
        return Err(format!("invalid lower_krig inputs: {shape:?} {cfg:?}"));
    }
    let q = shape.queries;
    let k = shape.k;
    let d = shape.dim;
    let qk = q
        .checked_mul(k)
        .ok_or_else(|| String::from("krig q * k overflow"))?;
    let qkk = qk
        .checked_mul(k)
        .ok_or_else(|| String::from("krig q * k * k overflow"))?;
    let steps = cfg.spd_steps.max(1);
    let inv_ell = 1.0 / cfg.lengthscale;
    let inv_k = 1.0 / (k as f32);
    let eta_eff = cfg.nugget.max(TAU_FLOOR);

    let v_xs = view(&[u64::from(qk), u64::from(d)], 4, "xs")?;
    let v_qs = view(&[u64::from(q), u64::from(d)], 4, "qs")?;
    let v_ys = view(&[u64::from(q), u64::from(k)], 4, "ys")?;
    let v_qk = view(&[u64::from(qk)], 4, "qk")?;
    let v_qkk = view(&[u64::from(qkk)], 4, "qkk")?;
    let v_q = view(&[u64::from(q)], 4, "q")?;
    let v_kk = view(&[u64::from(q), u64::from(k), u64::from(k)], 4, "kk")?;

    let (b, xs) =
        PlanBuilder::new("krig_batch").persistent(BlockLayout::f32(), v_xs, Sharding::Replicated);
    let (b, qs) = b.persistent(BlockLayout::f32(), v_qs, Sharding::Replicated);
    let (b, ys) = b.persistent(BlockLayout::f32(), v_ys, Sharding::Replicated);
    let (b, qidx) = b.persistent(BlockLayout::f32(), v_qk, Sharding::Replicated);
    let (b, pi) = b.persistent(BlockLayout::f32(), v_qkk, Sharding::Replicated);
    let (b, pj) = b.persistent(BlockLayout::f32(), v_qkk, Sharding::Replicated);
    let (b, mean0) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, mean1) = b.linear(mean0)?;
    let (b, var0) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, var1) = b.linear(var0)?;
    let (b, std0) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, std1) = b.linear(std0)?;
    let (b, cone0) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, cone1) = b.linear(cone0)?;

    let (b, d2) = b.scratch(BlockLayout::f32(), v_qkk, ArenaLane::Compute);
    let (b, kmat) = b.scratch(BlockLayout::f32(), v_kk, ArenaLane::Compute);
    let (b, qd2) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, kq) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, ybar) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, yc) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, qfac) = b.scratch(BlockLayout::f32(), v_kk, ArenaLane::Compute);
    let (b, inv) = b.scratch(BlockLayout::f32(), v_kk, ArenaLane::Compute);
    let (b, sol1) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, soly) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, solk) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, s00) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, s01) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, s02) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, s11) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, s12) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, s22) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, tr_inv) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);

    let (d2_nm, qd2_nm) = match cfg.kernel {
        KrigKernel::Matern52 => ("krig_d2_m52", "krig_qd2_m52"),
        KrigKernel::SquaredExp => ("krig_d2_rbf", "krig_qd2_rbf"),
    };

    let plan = b
        .step(kstep(
            d2_nm,
            0,
            vec![("qkk", qkk), ("qk", qk), ("d", d)],
            vec![inv_ell],
            vec![xs, pi, pj],
            vec![d2, kmat],
            false,
        ))
        .step(kstep(
            qd2_nm,
            1,
            vec![("qk", qk), ("q", q), ("d", d)],
            vec![inv_ell],
            vec![xs, qs, qidx],
            vec![qd2, kq],
            true,
        ))
        .step(kstep(
            "krig_cone",
            8,
            vec![("q", q), ("k", k)],
            vec![cfg.lip],
            vec![qd2, ys],
            vec![cone1],
            true,
        ))
        .step(kstep(
            "krig_ymean",
            2,
            vec![("q", q), ("k", k)],
            vec![inv_k],
            vec![ys],
            vec![ybar],
            true,
        ))
        .step(kstep(
            "krig_ycent",
            3,
            vec![("qk", qk), ("q", q)],
            vec![],
            vec![ys, ybar, qidx],
            vec![yc],
            true,
        ))
        .step(kstep(
            "spd_tiny",
            4,
            vec![("batch", q), ("dim", k), ("steps", steps)],
            vec![cfg.nugget, cfg.spd_tol],
            vec![kmat],
            vec![qfac, inv],
            true,
        ))
        .step(kstep(
            "krig_rsum",
            5,
            vec![("qk", qk), ("k", k)],
            vec![],
            vec![inv],
            vec![sol1],
            true,
        ))
        .step(kstep(
            "krig_mv",
            6,
            vec![("qk", qk), ("k", k)],
            vec![],
            vec![inv, yc, qidx],
            vec![soly],
            true,
        ))
        .step(kstep(
            "krig_mv",
            6,
            vec![("qk", qk), ("k", k)],
            vec![],
            vec![inv, kq, qidx],
            vec![solk],
            true,
        ))
        .step(kstep(
            "krig_trace",
            9,
            vec![("q", q), ("qk", qk), ("k", k)],
            vec![],
            vec![inv],
            vec![tr_inv],
            true,
        ))
        .step(kstep(
            "krig_ymean",
            2,
            vec![("q", q), ("k", k)],
            vec![1.0],
            vec![sol1],
            vec![s00],
            true,
        ))
        .step(kstep(
            "krig_dot",
            7,
            vec![("q", q), ("k", k)],
            vec![],
            vec![sol1, yc],
            vec![s01],
            true,
        ))
        .step(kstep(
            "krig_dot",
            7,
            vec![("q", q), ("k", k)],
            vec![],
            vec![sol1, kq],
            vec![s02],
            true,
        ))
        .step(kstep(
            "krig_dot",
            7,
            vec![("q", q), ("k", k)],
            vec![],
            vec![yc, soly],
            vec![s11],
            true,
        ))
        .step(kstep(
            "krig_dot",
            7,
            vec![("q", q), ("k", k)],
            vec![],
            vec![kq, soly],
            vec![s12],
            true,
        ))
        .step(kstep(
            "krig_dot",
            7,
            vec![("q", q), ("k", k)],
            vec![],
            vec![kq, solk],
            vec![s22],
            true,
        ))
        .step(kstep(
            "krig_pred",
            10,
            vec![("q", q)],
            vec![k as f32, eta_eff],
            vec![s00, s01, s02, s11, s12, s22, ybar, tr_inv],
            vec![mean1, var1, std1],
            true,
        ))
        .compile()?;

    let def = TileSchedule::default();
    let spd = ops::spd_tiny(def);
    let spd_sched = spd.schedule;
    let specs = vec![
        (krig_dist(cfg.kernel, d2_nm), def),
        (krig_qdist(cfg.kernel, qd2_nm), def),
        (krig_ymean(), def),
        (krig_ycent(), def),
        (spd, spd_sched),
        (krig_rsum(), def),
        (krig_mv(), def),
        (krig_dot(), def),
        (krig_cone(), def),
        (krig_trace(), def),
        (krig_pred(), def),
    ];

    Ok(KrigPlan {
        plan,
        specs,
        slots: KrigSlots {
            xs,
            qs,
            ys,
            qidx,
            pi,
            pj,
            mean: mean0,
            var: var0,
            std: std0,
            cone: cone0,
        },
        shape,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::ir::{hlo, metal, tileir};
    use crate::semantics::optimizer::krig::LocalKrig;
    use crate::semantics::target::{Cpu, State};

    #[test]
    fn krig_parity() {
        let shape = KrigShape {
            queries: 4,
            k: 8,
            dim: 6,
        };
        let cfg = KrigCfg {
            kernel: KrigKernel::Matern52,
            lengthscale: 1.5,
            nugget: 1.0e-3,
            lip: 2.0,
            spd_steps: 96,
            spd_tol: 1.0e-6,
        };
        let kp = lower_krig(shape, cfg, TileSchedule::default()).expect("lower_krig");
        let (qidx, pi, pj) = krig_indices(shape.queries, shape.k);
        let qn = shape.queries as usize;
        let kn = shape.k as usize;
        let dn = shape.dim as usize;
        let mut xs = vec![0.0f32; qn * kn * dn];
        let mut qs = vec![0.0f32; qn * dn];
        let mut ys = vec![0.0f32; qn * kn];
        for q in 0..qn {
            for c_i in 0..dn {
                let base = if q == 3 { 1000.0f32 } else { 0.0f32 };
                qs[q * dn + c_i] = base + ((q * 11 + c_i * 3) as f32 * 0.23).sin();
            }
            for i in 0..kn {
                for c_i in 0..dn {
                    let base = if q == 3 { 1000.0f32 } else { 0.0f32 };
                    let src_i = if q == 1 && i == 1 { 0 } else { i };
                    xs[(q * kn + i) * dn + c_i] =
                        base + ((q * 17 + src_i * 7 + c_i * 5) as f32 * 0.37).cos() * 0.8;
                }
                let src_i = if q == 1 && i == 1 { 0 } else { i };
                let y_off = if q == 3 { 5000.0f32 } else { 0.0f32 };
                ys[q * kn + i] = y_off + ((q * 13 + src_i * 5) as f32 * 0.41).sin() * 1.5;
            }
        }
        let mut st = State::new(Cpu, kp.plan, &kp.specs, Vec::new()).expect("state");
        st.write_f32(kp.slots.xs, &xs).expect("xs");
        st.write_f32(kp.slots.qs, &qs).expect("qs");
        st.write_f32(kp.slots.ys, &ys).expect("ys");
        st.write_u32(kp.slots.qidx, &qidx).expect("qidx");
        st.write_u32(kp.slots.pi, &pi).expect("pi");
        st.write_u32(kp.slots.pj, &pj).expect("pj");
        st = st.run().expect("run");
        let got_m = st.read_f32(kp.slots.mean, qn).expect("mean");
        let got_v = st.read_f32(kp.slots.var, qn).expect("var");
        let got_s = st.read_f32(kp.slots.std, qn).expect("std");
        let got_c = st.read_f32(kp.slots.cone, qn).expect("cone");
        for q in 0..qn {
            let x64: Vec<f64> = xs[q * kn * dn..(q + 1) * kn * dn]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let q64: Vec<f64> = qs[q * dn..(q + 1) * dn]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let y64: Vec<f64> = ys[q * kn..(q + 1) * kn]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let lk = LocalKrig::fit_flat(
                &x64,
                dn,
                kn,
                &y64,
                cfg.kernel,
                f64::from(cfg.lengthscale),
                f64::from(cfg.nugget),
            )
            .expect("LocalKrig");
            let pred = lk.predict_point(&x64, dn, &q64);
            let em = (f64::from(got_m[q]) - pred.mean).abs();
            let ev = (f64::from(got_v[q]) - pred.variance).abs();
            let es = (f64::from(got_s[q]) - pred.std).abs();
            assert!(
                em < 2e-2,
                "q={q} mean got={} want={} err={em}",
                got_m[q],
                pred.mean
            );
            assert!(
                ev < 2e-2,
                "q={q} var got={} want={} err={ev}",
                got_v[q],
                pred.variance
            );
            assert!(
                es < 2e-2,
                "q={q} std got={} want={} err={es}",
                got_s[q],
                pred.std
            );
            let mut want_c = f64::NEG_INFINITY;
            for i in 0..kn {
                let mut d2 = 0.0;
                for c_i in 0..dn {
                    let df = x64[i * dn + c_i] - q64[c_i];
                    d2 += df * df;
                }
                want_c = want_c.max(y64[i] - f64::from(cfg.lip) * d2.sqrt());
            }
            assert!(
                (f64::from(got_c[q]) - want_c).abs() < 1e-3,
                "q={q} cone got={} want={want_c}",
                got_c[q]
            );
        }
    }

    #[test]
    fn krig_emit() {
        let specs = canonical_krig();
        let env = [("q", 4), ("k", 8), ("qk", 32), ("qkk", 256), ("d", 6)];
        for spec in &specs {
            spec.validate().expect(spec.name);
            let _ = hlo::emit_hlo(spec, &env).expect(spec.name);
            for sm in [80u32, 90, 100] {
                let _ =
                    tileir::emit_bytecode(spec, sm, tileir::TileIrVersion::V13_3).expect(spec.name);
            }
        }
        let prog = crate::semantics::ir::Program {
            name: "krig_all",
            kernels: specs,
        };
        let msl = metal::emit_program(&prog).unwrap();
        assert!(msl.contains("krig_pred"));
    }

    #[test]
    fn krig_edges() {
        // Validation rejects bad spd_tol.
        let shape = KrigShape {
            queries: 2,
            k: 4,
            dim: 3,
        };
        for bad_tol in [f32::NAN, -1.0e-4, f32::INFINITY] {
            let cfg = KrigCfg {
                spd_tol: bad_tol,
                ..KrigCfg::default()
            };
            assert!(
                lower_krig(shape, cfg, TileSchedule::default()).is_err(),
                "spd_tol={bad_tol} must fail"
            );
        }

        // Edge regimes: k=1, k=32 (max spd_tiny dim), RBF kernel, all-duplicate
        // neighbors, and nugget=0.0.
        let cases: &[(&str, KrigShape, KrigCfg, bool)] = &[
            (
                "m52_k1",
                KrigShape {
                    queries: 3,
                    k: 1,
                    dim: 4,
                },
                KrigCfg {
                    kernel: KrigKernel::Matern52,
                    lengthscale: 1.5,
                    nugget: 1.0e-3,
                    lip: 2.0,
                    spd_steps: 32,
                    spd_tol: 1.0e-5,
                },
                false,
            ),
            (
                "rbf_k16",
                KrigShape {
                    queries: 3,
                    k: 16,
                    dim: 8,
                },
                KrigCfg {
                    kernel: KrigKernel::SquaredExp,
                    lengthscale: 1.8,
                    nugget: 1.0e-3,
                    lip: 1.0,
                    spd_steps: 64,
                    spd_tol: 1.0e-5,
                },
                false,
            ),
            (
                "m52_k32",
                KrigShape {
                    queries: 2,
                    k: 32,
                    dim: 6,
                },
                KrigCfg {
                    kernel: KrigKernel::Matern52,
                    lengthscale: 2.2,
                    nugget: 5.0e-3,
                    lip: 1.5,
                    spd_steps: 64,
                    spd_tol: 1.0e-5,
                },
                false,
            ),
            (
                "all_dup",
                KrigShape {
                    queries: 2,
                    k: 8,
                    dim: 4,
                },
                KrigCfg {
                    kernel: KrigKernel::Matern52,
                    lengthscale: 1.5,
                    nugget: 1.0e-3,
                    lip: 1.0,
                    spd_steps: 64,
                    spd_tol: 1.0e-5,
                },
                true,
            ),
            (
                "nug0",
                KrigShape {
                    queries: 2,
                    k: 8,
                    dim: 4,
                },
                KrigCfg {
                    kernel: KrigKernel::Matern52,
                    lengthscale: 1.5,
                    nugget: 0.0,
                    lip: 1.0,
                    spd_steps: 64,
                    spd_tol: 1.0e-5,
                },
                false,
            ),
        ];

        for &(label, sh, cfg, all_dup) in cases {
            let kp = lower_krig(sh, cfg, TileSchedule::default()).expect(label);
            let (qidx, pi, pj) = krig_indices(sh.queries, sh.k);
            let (qn, kn, dn) = (sh.queries as usize, sh.k as usize, sh.dim as usize);
            let mut xs = vec![0.0f32; qn * kn * dn];
            let mut qs = vec![0.0f32; qn * dn];
            let mut ys = vec![0.0f32; qn * kn];
            for q in 0..qn {
                for c_i in 0..dn {
                    qs[q * dn + c_i] = ((q * 13 + c_i * 5) as f32 * 0.31).sin();
                }
                for i in 0..kn {
                    let si = if all_dup { 0 } else { i };
                    for c_i in 0..dn {
                        xs[(q * kn + i) * dn + c_i] =
                            ((q * 19 + si * 7 + c_i * 3) as f32 * 0.43).cos() * 0.8;
                    }
                    ys[q * kn + i] = ((q * 11 + si * 5) as f32 * 0.37).sin() * 1.5;
                }
            }
            let mut st = State::new(Cpu, kp.plan, &kp.specs, Vec::new()).expect(label);
            st.write_f32(kp.slots.xs, &xs).unwrap();
            st.write_f32(kp.slots.qs, &qs).unwrap();
            st.write_f32(kp.slots.ys, &ys).unwrap();
            st.write_u32(kp.slots.qidx, &qidx).unwrap();
            st.write_u32(kp.slots.pi, &pi).unwrap();
            st.write_u32(kp.slots.pj, &pj).unwrap();
            st = st.run().expect(label);
            let got_m = st.read_f32(kp.slots.mean, qn).unwrap();
            let got_v = st.read_f32(kp.slots.var, qn).unwrap();
            let got_s = st.read_f32(kp.slots.std, qn).unwrap();
            for q in 0..qn {
                assert!(got_m[q].is_finite(), "{label} q={q} non-finite mean");
                assert!(
                    got_v[q].is_finite() && got_v[q] >= 0.0,
                    "{label} q={q} bad var={}",
                    got_v[q]
                );
                assert!(
                    got_s[q].is_finite() && got_s[q] >= 0.0,
                    "{label} q={q} bad std={}",
                    got_s[q]
                );
                let x64: Vec<f64> = xs[q * kn * dn..(q + 1) * kn * dn]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let y64: Vec<f64> = ys[q * kn..(q + 1) * kn]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let q64: Vec<f64> = qs[q * dn..(q + 1) * dn]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let lk = LocalKrig::fit_flat(
                    &x64,
                    dn,
                    kn,
                    &y64,
                    cfg.kernel,
                    f64::from(cfg.lengthscale),
                    f64::from(cfg.nugget),
                )
                .expect(label);
                let pred = lk.predict_point(&x64, dn, &q64);
                let em = (f64::from(got_m[q]) - pred.mean).abs();
                let ev = (f64::from(got_v[q]) - pred.variance).abs();
                let rv = ev / (1.0 + pred.variance.abs());
                assert!(
                    em < 5.0e-2,
                    "{label} q={q} mean got={} want={} err={em}",
                    got_m[q],
                    pred.mean
                );
                assert!(
                    rv < 1.0e-2,
                    "{label} q={q} var got={} want={} abs={ev} rel={rv}",
                    got_v[q],
                    pred.variance
                );
            }
        }
    }
}
