//! Single-source `#![no_std]` training lowering for arbitrary declarative
//! [`GraphSpec`] dense Pre-LN Transformers (`lower_train`, `lower_eval`) and
//! multi-layer discontinuous non-smooth networks (`lower_prox`).
//!
//! Built strictly on the six numerically verified `baux::semantics::ir`
//! patterns (`Map`, `RowReduce`, `Gemm`, `SmallSpd`), so CPU, Apple Metal 4,
//! and NVIDIA CUDA TileIR (`sm_80`/`sm_90`/`sm_100`, with `CudaGraph` capture)
//! execute the exact same pure SSA [`CompiledPlan`]:
//! - Zero `[V, V]` Gram matrices (`O(V * D)` tied expectation or Dual Block
//!   Kaczmarz).
//! - Zero `W^T` hidden reads (Dual Block Kaczmarz with `r <= 32` fused SRAM
//!   `ops::spd_tiny` and optional rank-1 mean-spike deflation).
//! - Zero symbolic derivatives (exact causal EM attention pullback, 3-point
//!   Gauss--Hermite Parseval SwiGLU pullback, closed-form 1D composite Moreau
//!   `belief::prox_step` for `Sign`/`Relu`/`Clamp`).
//! - Zero host readbacks inside the step (`ctrl` slots + pre-commit
//!   `belief::ctrl_guard` gate every parameter update on-device).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::lower_mhc::mat_flip;
use crate::semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
use crate::semantics::bayes_op::exec::{
    DUAL_RIDGE, LinearExec, SpdScratchRefs, SpikeScratchRefs, SpikeStateRefs, half_left,
    half_right, kacz_blocks, spike_apply, spike_right, spike_warm,
};
use crate::semantics::bayes_op::model::{BlockOp, GraphSpec};
use crate::semantics::bayes_op::protocol::token_csr;
use crate::semantics::ir::belief::{self, ProxKind};
use crate::semantics::ir::fuse::{fuse_plan, fuse_split};
use crate::semantics::ir::ops;
use crate::semantics::ir::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf,
    sp,
};
use crate::semantics::muon::{MEQ_FLOOR, MUON_NS, POLAR};
use crate::semantics::plan::{CompiledPlan, PlanBuilder, PlanOp, PlanStep, Sharding, ValId};
use crate::semantics::real::Real;
use crate::semantics::target::{
    CTRL_ACC, CTRL_BETA, CTRL_DECAY, CTRL_ELR, CTRL_LEN, CTRL_LR, CTRL_PHASE, CTRL_RIDGE,
    CTRL_SCALE, State, Target,
};

const RMS_EPS: f32 = 1.0e-5;
const VAR_FLOOR: f32 = 1.0e-6;
const MND_FLOOR: f32 = 1.0e-18;
const MND_EPS: f32 = 1.0e-2;
const MND_HI: f32 = 1.0e2;
const SQRT_3: f32 = 1.732_050_8;
const INV_6: f32 = 1.0 / 6.0;
const TWO_THIRDS: f32 = 2.0 / 3.0;
const CAUSAL_NEG: f32 = -1.0e30;
const ROPE_BASE: f64 = 10_000.0;
const TIED_RIDGE: f32 = 1.0e-10;

fn c(v: f32) -> Expr {
    Expr::c(v)
}

fn fin_mask(x: Expr) -> Expr {
    Expr::add(Expr::sub(x.clone(), x), c(1.0))
}

fn clamp_sym(x: Expr, lim: f32) -> Expr {
    Expr::bin(BinOp::Min, Expr::max(x, c(-lim)), c(lim))
}

fn silu_expr(x: Expr) -> Expr {
    Expr::div(
        x.clone(),
        Expr::add(c(1.0), Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, x))),
    )
}

fn make_view(dims: &[u64], label: &str) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(dims, 4)
        .ok_or_else(|| format!("invalid f32/u32 view for {label}: dims={dims:?}"))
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

/// Optimizer conditioning family lowered identically across CPU, Metal, and
/// CUDA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptMode {
    /// Corrected Grothendieck--MND bi-diagonal scaling (`[PGO26]`) around
    /// Polar Express (`[AM+25]`).
    #[default]
    MndPolar,
    /// Pure `0-NS5` centered bi-diagonal MND scaling with RMS norm
    /// normalization.
    MndDiag,
    /// Rectangular Polar Express without MND bi-diagonal scaling.
    Polar,
    /// Pure `0-NS5` diagonal Polya--Gamma precision update.
    Polya,
    /// Two-sided `[FTU23]` `SpikeWhitener` (`KronScreen`) + Polar Express.
    KronPolar,
    /// Pure `0-NS5` two-sided `[FTU23]` `SpikeWhitener` (`KronScreen`) with
    /// RMS Frobenius scaling matching Polar's step scale.
    KronDiag,
    /// Input-only tail-floored Woodbury Newton--Muon (`[DS26]`): single-side
    /// `[FTU23]` `SpikeWhitener` on input activations (`spike_l` only) +
    /// Polar Express.
    NewtonPolar,
    /// Zero-inversion RMT Relativistic Newton-Polar (`SublinearRmt.lean`,
    /// `[DLNR25]`, `[LPJ+24]`, `[CEMT25]`): `0-W^T`, zero covariance, zero
    /// `O(d^3)` Newton--Schulz, `3` thin `k x m x n` GEMMs + `1`-step online
    /// subspace tracking (`6 k m n` FLOPs vs Muon's `30 d^3`).
    RmtPolar,
}

/// Terminal readout pullback mode (both strictly avoid `[V, V]` Gram matrices).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PullMode {
    /// Exact tied prototype expectation `dh = (p - e_y) @ embed`.
    #[default]
    Expect,
    /// Strict `0-W^T` Dual Block Kaczmarz operator `B_ro [V, D]` via
    /// `spd_tiny`.
    Kacz,
}

/// Configuration for [`lower_train`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainCfg {
    pub seq: u32,
    pub mode: OptMode,
    pub pull: PullMode,
    pub kacz_rows: u32,
    pub kacz_iters: u32,
    pub spd_steps: u32,
    pub ridge: f32,
    pub momentum: f32,
    pub mnd_beta: f32,
    pub mona_beta: Option<f32>,
    pub deflate: bool,
    pub decay: f32,
    pub gh_sigma: f32,
    pub guard_beta: f32,
    pub guard_spike: f32,
    pub guard_floor: f32,
    pub embed_beta: f32,
    pub embed_ridge: f32,
    pub kron_rank: u32,
    pub polar_steps: u32,
    pub metric_gs: bool,
    pub kacz_vel: f32,
    pub tied_cap: f32,
    pub ada_ns: bool,
    pub gemm_dtype: Option<DType>,
}

impl TrainCfg {
    #[must_use]
    pub const fn for_seq(seq: u32, mode: OptMode) -> Self {
        Self {
            seq,
            mode,
            pull: PullMode::Expect,
            kacz_rows: 32,
            kacz_iters: 0,
            spd_steps: 24,
            ridge: DUAL_RIDGE,
            momentum: 0.75,
            mnd_beta: 0.9,
            mona_beta: None,
            deflate: true,
            decay: 0.01,
            gh_sigma: 0.05,
            guard_beta: 0.9,
            guard_spike: 1.5,
            guard_floor: 0.5,
            embed_beta: 0.9,
            embed_ridge: 1.0e-2,
            kron_rank: 32,
            polar_steps: 5,
            metric_gs: false,
            kacz_vel: 0.0,
            tied_cap: 0.0,
            ada_ns: false,
            gemm_dtype: Some(DType::Bf16),
        }
    }
}

// =========================================================================
// Canonical Single-Source Training Kernel Specs
// =========================================================================

/// Gathers `r` rows indexed by `ridx: [r] (u32)` from `src: [t, n]`.
#[must_use]
pub fn row_gather() -> KernelSpec {
    let (r, t, n) = (Dim::Sym("r"), Dim::Sym("t"), Dim::Sym("n"));
    let src_row = Expr::load(1, Expr::Row);
    let idx = Expr::fma(src_row, Expr::dim(n), Expr::Col);
    KernelSpec {
        name: "row_gather",
        dims: vec!["r", "t", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(t, n), Access::Read),
            buf("ridx", DType::U32, Shape::Vec(r), Access::Read),
            buf("dst", DType::F32, Shape::Mat(r, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: n,
            stores: vec![(2, Expr::load(0, idx))],
        },
    }
}

/// Column mean `mean[j] = inv_r * sum_i src[i, j]` without transpose copy
/// (rank-1 Kaczmarz mean-spike deflation).
#[must_use]
pub fn col_mean() -> KernelSpec {
    let (n, r) = (Dim::Sym("n"), Dim::Sym("r"));
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    KernelSpec {
        name: "col_mean",
        dims: vec!["n", "r"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(r, n), Access::Read),
            buf("mean", DType::F32, Shape::Vec(n), Access::Write),
        ],
        scalars: vec![sp("inv_r")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: r,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::load(0, idx), Expr::Param(0)),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Subtracts column vector `mean[j]` from each row of `src: [r, n]`.
#[must_use]
pub fn sub_mean() -> KernelSpec {
    let (r, n) = (Dim::Sym("r"), Dim::Sym("n"));
    KernelSpec {
        name: "sub_mean",
        dims: vec!["r", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(r, n), Access::Read),
            buf("mean", DType::F32, Shape::Vec(n), Access::Read),
            buf("dst", DType::F32, Shape::Mat(r, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: n,
            stores: vec![(2, Expr::sub(Expr::mat(0), Expr::load(1, Expr::Col)))],
        },
    }
}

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

/// Device-gated EMA gradient-norm scale update (`AdaNs`):
/// `C_{t+1} = beta * C_t + (1 - beta) * ||G_t||_F` (seeded to `||G_0||_F` on
/// first step), preserving `c_old` bit-identically when `gscale[0] == 0` or
/// inputs are non-finite.
#[must_use]
pub fn ada_scale() -> KernelSpec {
    let one = Dim::Lit(1);
    let ssq = Expr::BufElem(0);
    let c_old = Expr::BufElem(1);
    let gs = Expr::BufElem(2);
    let beta = Expr::Param(0);
    let gnrm = Expr::un(UnOp::Sqrt, Expr::max(ssq.clone(), c(0.0)));
    let ema = Expr::fma(
        beta.clone(),
        c_old.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), gnrm.clone()),
    );
    let cand = Expr::sel(c_old.clone(), ema, gnrm);
    let ok = fin_mask(Expr::add(ssq, cand.clone()));
    let c_next = Expr::sel(gs, Expr::sel(ok, cand, c_old.clone()), c_old);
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
    let ssq = Expr::max(Expr::load(1, Expr::ConstU32(0)), c(0.0));
    let nrm = Expr::un(UnOp::Sqrt, ssq);
    let c_val = Expr::load(2, Expr::ConstU32(0));
    let denom = Expr::max(c_val, Expr::max(nrm, Expr::Param(0)));
    let inv = Expr::div(c(1.0), denom);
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

/// Initial `TiedAlias` row LMO multiplier (`[LHZ+26]`): computes row sum of
/// squares `s0 = sum_j b[v, j]^2` and `tau[v] = sqrt(d / (s0 + ridge^2))` when
/// `s0 > 0`, else `0.0`.
#[must_use]
pub fn tied_tau() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let x = Expr::mat(0);
    let s0 = Expr::RedVal;
    let r = Expr::Param(0);
    let r2 = Expr::mul(r.clone(), r);
    let cand = Expr::un(
        UnOp::Sqrt,
        Expr::div(Expr::dim(n), Expr::add(Expr::max(s0.clone(), c(0.0)), r2)),
    );
    let tau = Expr::let_in(
        0,
        cand,
        Expr::sel(
            s0,
            Expr::sel(fin_mask(Expr::var(0)), Expr::var(0), c(0.0)),
            c(0.0),
        ),
    );
    KernelSpec {
        name: "tied_tau",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(m), Access::Write),
            buf("tau", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("ridge")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(x.clone(), x),
            out_buf: 1,
            post: vec![(2, tau)],
        },
    }
}

/// `TiedAlias` clipped-entry counter (`[LHZ+26]`): counts entries per row with
/// `tau[v] * |b[v, j]| >= cap`.
#[must_use]
pub fn tied_clip() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let mag = Expr::mul(Expr::mat(1), Expr::un(UnOp::Abs, Expr::mat(0)));
    let diff = Expr::sub(Expr::Param(0), mag);
    KernelSpec {
        name: "tied_clip",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("tau", DType::F32, Shape::Vec(m), Access::Read),
            buf("cnt", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("cap")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::sel(diff, c(0.0), c(1.0)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// `TiedAlias` unclipped-square accumulator and KKT multiplier update
/// (`[LHZ+26]`): sums `b[v, j]^2` over `tau[v] * |b[v, j]| < cap` and updates
/// `tau_out[v] = sqrt((d - cap^2 * cnt[v]) / free_ssq[v])` when active.
#[must_use]
pub fn tied_free() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let b = Expr::mat(0);
    let tau_map = Expr::mat(1);
    let tau_old = Expr::buf(1);
    let cnt = Expr::buf(2);
    let cap = Expr::Param(0);
    let mag = Expr::mul(tau_map, Expr::un(UnOp::Abs, b.clone()));
    let diff = Expr::sub(cap.clone(), mag);
    let fssq = Expr::RedVal;
    let rem = Expr::sub(
        Expr::dim(n),
        Expr::mul(Expr::mul(cap.clone(), cap), cnt.clone()),
    );
    let cand = Expr::un(
        UnOp::Sqrt,
        Expr::div(
            Expr::max(rem.clone(), c(0.0)),
            Expr::max(fssq.clone(), c(1.0e-20)),
        ),
    );
    let ok_c = Expr::sel(fin_mask(cand.clone()), cand, tau_old.clone());
    let tau_next = Expr::sel(
        Expr::sub(cnt, c(0.5)),
        Expr::sel(
            Expr::sub(fssq, c(1.0e-20)),
            Expr::sel(rem, ok_c, tau_old.clone()),
            tau_old.clone(),
        ),
        tau_old,
    );
    KernelSpec {
        name: "tied_free",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("tau", DType::F32, Shape::Vec(m), Access::Read),
            buf("cnt", DType::F32, Shape::Vec(m), Access::Read),
            buf("fssq", DType::F32, Shape::Vec(m), Access::Write),
            buf("tau_out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("cap")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::sel(diff, Expr::mul(b.clone(), b), c(0.0)),
            out_buf: 3,
            post: vec![(4, tau_next)],
        },
    }
}

/// Device-gated `TiedAlias` clipped-row LMO embedding step (`[LHZ+26]`):
/// computes `u = clamp(tau[v] * b[v, j], -cap, cap)` and applies decoupled
/// weight decay with `lr = ctrl[lr_slot] * gscale[0]`.
#[must_use]
pub fn tied_step() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let cap = Expr::Param(0);
    let base_lr = Expr::load(3, Expr::Param(1));
    let gs = Expr::load(4, Expr::ConstU32(0));
    let lr = Expr::mul(base_lr, gs.clone());
    let decay = Expr::Param(2);
    let w_old = Expr::mat(0);
    let b_val = Expr::mat(1);
    let tau_v = Expr::load(2, Expr::Row);
    let raw = Expr::mul(tau_v, b_val);
    let neg_cap = Expr::un(UnOp::Neg, cap.clone());
    let u = Expr::bin(BinOp::Min, Expr::max(raw, neg_cap), cap);
    let keep = Expr::sub(c(1.0), Expr::mul(lr.clone(), decay));
    let cand = Expr::sub(Expr::mul(w_old.clone(), keep), Expr::mul(lr, u));
    let w_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(cand.clone()), cand, w_old.clone()),
        w_old,
    );
    KernelSpec {
        name: "tied_step",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("w", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("tau", DType::F32, Shape::Vec(m), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("cap"), sp("lr_slot"), sp("decay")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_next)],
        },
    }
}

/// Pure-SSA device-resident Grothendieck--MND bi-diagonal scaling (`[PGO26]`):
/// reads `r_mean[0]` and `c_mean[0]` from device buffers (zero host readback).
/// Uses `MND_FLOOR` (`1e-18`) so zero-initialized variance EMAs activate from
/// step 1 without clamping small (`~1e-6`) centered gradient variances, while
/// clamping normalized ratios symmetrically to `[eps, MND_HI]`.
#[must_use]
pub fn mnd_apply() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let rm = Expr::max(Expr::load(3, Expr::ConstU32(0)), c(MND_FLOOR));
    let cm = Expr::max(Expr::load(4, Expr::ConstU32(0)), c(MND_FLOOR));
    let eps = Expr::max(Expr::Param(0), c(MND_FLOOR));
    let hi = c(MND_HI);
    let rn = Expr::bin(
        BinOp::Min,
        Expr::max(Expr::div(Expr::load(1, Expr::Row), rm), eps.clone()),
        hi.clone(),
    );
    let cn = Expr::bin(
        BinOp::Min,
        Expr::max(Expr::div(Expr::load(2, Expr::Col), cm), eps),
        hi,
    );
    let fac = Expr::un(UnOp::Rsqrt, Expr::un(UnOp::Sqrt, Expr::mul(rn, cn)));
    KernelSpec {
        name: "mnd_apply",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("row_v", DType::F32, Shape::Vec(m), Access::Read),
            buf("col_v", DType::F32, Shape::Vec(n), Access::Read),
            buf("r_mean", DType::F32, Shape::Vec(one), Access::Read),
            buf("c_mean", DType::F32, Shape::Vec(one), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(5, Expr::mul(Expr::mat(0), fac))],
        },
    }
}

/// Pure-SSA dual-EMA blend (`[LTX+26]` MONA): reads `grad`, updates `ema`
/// in-place when `gscale[0] > 0` and candidate is finite, writes
/// `out = 0.5 * (grad + ema)`.
#[must_use]
pub fn mona_ssa() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let g = Expr::mat(0);
    let e = Expr::mat(1);
    let gs = Expr::load(3, Expr::ConstU32(0));
    let beta = Expr::Param(0);
    let blended = Expr::mul(c(0.5), Expr::add(g.clone(), e.clone()));
    let e_cand = Expr::fma(
        beta.clone(),
        e.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), g),
    );
    let e_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(e_cand.clone()), e_cand, e.clone()),
        e,
    );
    KernelSpec {
        name: "mona_ssa",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ema", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("out", DType::F32, Shape::Mat(m, n), Access::Write),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, e_next), (2, blended)],
        },
    }
}

/// Device-gated decoupled weight update reading `lr = ctrl[slot] * gscale[0]`:
/// when `ctrl_guard` zeroes `gscale` or candidate is non-finite, `w` stays
/// bit-identical (pre-commit).
#[must_use]
pub fn gated_step() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let base_lr = Expr::load(2, Expr::Param(0));
    let gs = Expr::load(3, Expr::ConstU32(0));
    let lr = Expr::mul(base_lr, gs.clone());
    let decay = Expr::Param(1);
    let gain = Expr::Param(2);
    let w_old = Expr::mat(0);
    let upd = Expr::mat(1);
    let keep = Expr::sub(c(1.0), Expr::mul(lr.clone(), decay));
    let step = Expr::mul(Expr::mul(lr, gain), upd);
    let cand = Expr::sub(Expr::mul(w_old.clone(), keep), step);
    let w_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(cand.clone()), cand, w_old.clone()),
        w_old,
    );
    KernelSpec {
        name: "gated_step",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("w", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("upd", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("lr_slot"), sp("decay"), sp("gain")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_next)],
        },
    }
}

/// Device-gated diagonal Polya--Gamma natural-precision belief update.
#[must_use]
pub fn gated_polya() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let beta = Expr::Param(0);
    let ridge = Expr::Param(1);
    let gs = Expr::load(5, Expr::ConstU32(0));
    let lr = Expr::mul(Expr::load(4, Expr::Param(2)), gs.clone());
    let decay = Expr::Param(3);
    let w_old = Expr::mat(0);
    let m_old = Expr::mat(1);
    let g_in = Expr::mat(2);
    let p_in = Expr::load(3, Expr::Col);
    // Gate directly on leaf finiteness (`g_in`, `p_in`) so the expression tree
    // stays linear in size (`0 B` register spills on TileIR) while rejecting
    // NaN/Inf inputs bit-identically and clamping huge finite inputs cleanly.
    let g_ok = fin_mask(g_in.clone());
    let gp_ok = fin_mask(Expr::add(g_in.clone(), p_in.clone()));
    let msg_cand = Expr::fma(
        beta.clone(),
        m_old.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), g_in),
    );
    let msg = Expr::sel(gs.clone(), Expr::sel(g_ok, msg_cand, m_old.clone()), m_old);
    let s0_raw = Expr::div(msg.clone(), Expr::add(ridge, p_in));
    // Clamp `s0` to `[-1e9, 1e9]` before squaring: at `|s0| = 1e9`,
    // `s0 / sqrt(1 + 0.0625 * s0^2) == +-4.0` to 0 ULP in FP32 without
    // overflowing `s0 * s0`.
    let s0_val = clamp_sym(s0_raw, 1.0e9);
    let s0 = Expr::var(0);
    let lr_v = Expr::var(1);
    let cap = Expr::un(
        UnOp::Sqrt,
        Expr::fma(Expr::mul(s0.clone(), s0.clone()), c(0.0625), c(1.0)),
    );
    let s = Expr::div(s0, cap);
    let keep = Expr::sub(c(1.0), Expr::mul(lr_v.clone(), decay));
    let w_cand = Expr::sub(Expr::mul(w_old.clone(), keep), Expr::mul(lr_v, s));
    let w_next = Expr::let_in(
        0,
        s0_val,
        Expr::let_in(
            1,
            lr,
            Expr::sel(gs, Expr::sel(gp_ok, w_cand, w_old.clone()), w_old),
        ),
    );
    KernelSpec {
        name: "gated_polya",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("w", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("msg", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("prec", DType::F32, Shape::Vec(n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta"), sp("ridge"), sp("lr_slot"), sp("decay")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_next), (1, msg)],
        },
    }
}

/// Device-gated column squared-residual EMA for diagonal Polya--Gamma
/// precision tracking: preserves `prec` bit-identically when `gscale[0] == 0`
/// or the batch reduction is non-finite.
#[must_use]
pub fn col_sqema() -> KernelSpec {
    let (n, m) = (Dim::Sym("n"), Dim::Sym("m"));
    let one = Dim::Lit(1);
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    let g = Expr::load(0, idx);
    let inv_m = Expr::div(c(1.0), Expr::max(Expr::dim(m), c(1.0)));
    let beta = Expr::Param(0);
    let p_old = Expr::buf(2);
    let gs = Expr::load(3, Expr::ConstU32(0));
    let cand = Expr::fma(
        beta.clone(),
        p_old.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), Expr::RedVal),
    );
    let next = Expr::sel(
        gs,
        Expr::sel(
            fin_mask(cand.clone()),
            Expr::max(cand, c(VAR_FLOOR)),
            p_old.clone(),
        ),
        p_old,
    );
    KernelSpec {
        name: "col_sqema",
        dims: vec!["n", "m"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("batch_p", DType::F32, Shape::Vec(n), Access::Write),
            buf("prec", DType::F32, Shape::Vec(n), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mul(g.clone(), g), inv_m),
            out_buf: 1,
            post: vec![(2, next)],
        },
    }
}

/// Device-gated Nesterov momentum update: preserves `mom` bit-identically when
/// `gscale[0] == 0` or the candidate is non-finite.
#[must_use]
pub fn gated_mom() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let mu = Expr::Param(0);
    let g = Expr::mat(0);
    let m_old = Expr::mat(1);
    let gs = Expr::load(2, Expr::ConstU32(0));
    let m_cand = Expr::fma(mu.clone(), m_old.clone(), g.clone());
    let m_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(m_cand.clone()), m_cand, m_old.clone()),
        m_old,
    );
    let upd = Expr::fma(mu, m_next.clone(), g);
    KernelSpec {
        name: "gated_mom",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mom", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
            buf("upd", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("mu")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, m_next), (3, upd)],
        },
    }
}

/// Device-gated centered row-variance EMA for MND (`[PGO26]` Prop. 5.1) with
/// `mean_scale = 1 - mu` normalizing the unnormalized `gated_mom` sum:
/// preserves `row_v` bit-identically on spike or non-finite batches.
#[must_use]
pub fn mnd_grows() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let beta = Expr::Param(0);
    let mscale = Expr::Param(1);
    let diff = Expr::sub(Expr::mat(0), Expr::mul(mscale, Expr::mat(1)));
    let inv_n = Expr::div(c(1.0), Expr::max(Expr::dim(n), c(1.0)));
    let r_old = Expr::buf(3);
    let gs = Expr::load(4, Expr::ConstU32(0));
    let cand = Expr::fma(
        beta.clone(),
        r_old.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), Expr::RedVal),
    );
    let next = Expr::sel(
        gs,
        Expr::sel(
            fin_mask(cand.clone()),
            Expr::max(cand, c(MND_FLOOR)),
            r_old.clone(),
        ),
        r_old,
    );
    KernelSpec {
        name: "mnd_grows",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mean", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("batch_v", DType::F32, Shape::Vec(m), Access::Write),
            buf("row_v", DType::F32, Shape::Vec(m), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta"), sp("mscale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mul(diff.clone(), diff), inv_n),
            out_buf: 2,
            post: vec![(3, next)],
        },
    }
}

/// Device-gated centered column-variance EMA for MND (`[PGO26]` Prop. 5.1)
/// directly on row-major `[m, n]`: preserves `col_v` bit-identically on spike
/// or non-finite batches.
#[must_use]
pub fn mnd_gcols() -> KernelSpec {
    let (n, m) = (Dim::Sym("n"), Dim::Sym("m"));
    let one = Dim::Lit(1);
    let beta = Expr::Param(0);
    let mscale = Expr::Param(1);
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    let diff = Expr::sub(
        Expr::load(0, idx.clone()),
        Expr::mul(mscale, Expr::load(1, idx)),
    );
    let inv_m = Expr::div(c(1.0), Expr::max(Expr::dim(m), c(1.0)));
    let c_old = Expr::buf(3);
    let gs = Expr::load(4, Expr::ConstU32(0));
    let cand = Expr::fma(
        beta.clone(),
        c_old.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), Expr::RedVal),
    );
    let next = Expr::sel(
        gs,
        Expr::sel(
            fin_mask(cand.clone()),
            Expr::max(cand, c(MND_FLOOR)),
            c_old.clone(),
        ),
        c_old,
    );
    KernelSpec {
        name: "mnd_gcols",
        dims: vec!["n", "m"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mean", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("batch_v", DType::F32, Shape::Vec(n), Access::Write),
            buf("col_v", DType::F32, Shape::Vec(n), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta"), sp("mscale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mul(diff.clone(), diff), inv_m),
            out_buf: 2,
            post: vec![(3, next)],
        },
    }
}

/// Device-gated in-place residual accumulation `dst += delta` guarded by
/// `gscale[0] > 0` and candidate finiteness (protects persistent Kaczmarz duals
/// `B` on spike/NaN batches).
#[must_use]
pub fn gated_add() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let d_old = Expr::mat(0);
    let delta = Expr::mat(1);
    let gs = Expr::load(2, Expr::ConstU32(0));
    let cand = Expr::add(d_old.clone(), delta);
    let next = Expr::sel(
        gs,
        Expr::sel(fin_mask(cand.clone()), cand, d_old.clone()),
        d_old,
    );
    KernelSpec {
        name: "gated_add",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("dst", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("delta", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, next)],
        },
    }
}

/// Velocity-extrapolated `0-W^T` Kaczmarz prediction `dst = b_old + kappa *
/// v_old`, gated on `ctrl[CTRL_LR] * gscale[0] > 0` so cold-start (`lr = 0`)
/// and spike-skip (`gscale = 0`) leave `dst == b_old` bit-identically.
#[must_use]
pub fn kacz_pred() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let active = Expr::mul(
        Expr::load(2, Expr::ConstU32(CTRL_LR as u32)),
        Expr::load(3, Expr::ConstU32(0)),
    );
    let b0 = Expr::mat(0);
    let v0 = Expr::mat(1);
    let cand = Expr::fma(Expr::Param(0), v0, b0.clone());
    let out = Expr::sel(
        active,
        Expr::sel(fin_mask(cand.clone()), cand, b0.clone()),
        b0,
    );
    KernelSpec {
        name: "kacz_pred",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("b_old", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("v_old", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("kappa")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(4, out)],
        },
    }
}

/// Device-gated `KaczVel` alpha-beta observer commit matching
/// `BauxResearch.Bench.Theorems.KaczVel`: writes `b_next = b_fin` when
/// `gscale[0] > 0` and updates `v_next = v_old + kappa * (b_next - b_pred)`
/// when `ctrl[CTRL_LR] * gscale[0] > 0` (exact zero ramp lag with sharp
/// stochastic stability `0 < kappa < 2*gamma / (2 - gamma)`).
#[must_use]
pub fn kacz_vupd() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let gs = Expr::load(5, Expr::ConstU32(0));
    let active = Expr::mul(Expr::load(4, Expr::ConstU32(CTRL_LR as u32)), gs.clone());
    let b0 = Expr::mat(0);
    let v0 = Expr::mat(1);
    let bp = Expr::mat(2);
    let bf = Expr::mat(3);
    let kappa = Expr::Param(0);
    let b_next = Expr::sel(gs, Expr::sel(fin_mask(bf.clone()), bf, b0.clone()), b0);
    let innov = Expr::sub(b_next.clone(), bp);
    let v_cand = Expr::fma(kappa, innov, v0.clone());
    let v_next = Expr::sel(
        active,
        Expr::sel(fin_mask(v_cand.clone()), v_cand, v0.clone()),
        v0,
    );
    KernelSpec {
        name: "kacz_vupd",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("b_old", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("v_old", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("b_pred", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("b_fin", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("kappa")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, b_next), (1, v_next)],
        },
    }
}

/// Per-row Grothendieck--MND metric inner product
/// `out[r] = sum_c sqrt(rn[r] * cn[c]) * a[r, c] * b[r, c]` matching the exact
/// bi-diagonal scaling in [`mnd_apply`] (`MetricGS`).
#[must_use]
pub fn gs_mdot() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let rm = Expr::max(Expr::load(4, Expr::ConstU32(0)), c(MND_FLOOR));
    let cm = Expr::max(Expr::load(5, Expr::ConstU32(0)), c(MND_FLOOR));
    let eps = Expr::max(Expr::Param(0), c(MND_FLOOR));
    let hi = c(MND_HI);
    let rn = Expr::bin(
        BinOp::Min,
        Expr::max(Expr::div(Expr::load(2, Expr::Row), rm), eps.clone()),
        hi.clone(),
    );
    let cn = Expr::bin(
        BinOp::Min,
        Expr::max(Expr::div(Expr::load(3, Expr::Col), cm), eps),
        hi,
    );
    let wt = Expr::un(UnOp::Sqrt, Expr::mul(rn, cn));
    KernelSpec {
        name: "gs_mdot",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("a", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("b", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("row_v", DType::F32, Shape::Vec(m), Access::Read),
            buf("col_v", DType::F32, Shape::Vec(n), Access::Read),
            buf("r_mean", DType::F32, Shape::Vec(one), Access::Read),
            buf("c_mean", DType::F32, Shape::Vec(one), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(wt, Expr::mul(Expr::mat(0), Expr::mat(1))),
            out_buf: 6,
            post: vec![],
        },
    }
}

/// Per-row Euclidean inner product `out[r] = sum_c a[r, c] * b[r, c]` for
/// tangent-space Gram--Schmidt projection (`[GLH26]` `MuonGS`).
#[must_use]
pub fn gs_edot() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    KernelSpec {
        name: "gs_edot",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("a", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("b", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Metric tangent-space projection `dst = upd - (num / max(den, eps)) * w`
/// yielding exact `M`-orthogonality `<dst, w>_M = 0` (`MetricGS`).
#[must_use]
pub fn gs_proj() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let num = Expr::load(2, Expr::ConstU32(0));
    let den = Expr::load(3, Expr::ConstU32(0));
    let eps = Expr::Param(0);
    let raw_a = Expr::div(num, Expr::max(den.clone(), eps));
    let alpha = Expr::sel(
        den,
        Expr::sel(fin_mask(raw_a.clone()), raw_a, c(0.0)),
        c(0.0),
    );
    let out = Expr::sub(Expr::mat(0), Expr::mul(alpha, Expr::mat(1)));
    KernelSpec {
        name: "gs_proj",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("upd", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("w", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("num", DType::F32, Shape::Vec(one), Access::Read),
            buf("den", DType::F32, Shape::Vec(one), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(4, out)],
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

/// First power-iteration pass `out[r] = sum_c src[r, c] * seed(c, n)` using a
/// smooth asymmetric strictly-positive column seed supported across all axes.
#[must_use]
pub fn mv_init() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let t = Expr::div(Expr::Col, Expr::max(Expr::dim(n), c(1.0)));
    let w = Expr::add(
        c(1.0),
        Expr::add(
            Expr::mul(
                c(0.5),
                Expr::un(UnOp::Tanh, Expr::fma(t.clone(), c(6.0), c(-3.0))),
            ),
            Expr::div(c(0.2), Expr::add(c(1.0), t)),
        ),
    );
    KernelSpec {
        name: "mv_init",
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
            map_in: Expr::mul(Expr::mat(0), w),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Matrix-vector product `out[r] = sum_c src[r, c] * v[c]`.
#[must_use]
pub fn mv_row() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    KernelSpec {
        name: "mv_row",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("v", DType::F32, Shape::Vec(n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::load(1, Expr::Col)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Transpose matrix-vector product `out[c] = sum_r src[r, c] * u[r]`.
#[must_use]
pub fn mv_col() -> KernelSpec {
    let (n, m) = (Dim::Sym("n"), Dim::Sym("m"));
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    KernelSpec {
        name: "mv_col",
        dims: vec!["n", "m"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("u", DType::F32, Shape::Vec(m), Access::Read),
            buf("out", DType::F32, Shape::Vec(n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::load(0, idx), Expr::load(1, Expr::Col)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Clamped spectral normalization on unit-Frobenius matrix `src [m, n]`:
/// `dst = src * rsqrt(max(sig_sq[0], inv_min) + eps)`, bounding `||dst||_2 <=
/// 1` while preserving `Polar`'s scale on isotropic directions.
#[must_use]
pub fn mat_snorm() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let inv_min = Expr::Param(0);
    let eps = Expr::Param(1);
    let sig_sq = Expr::load(1, Expr::ConstU32(0));
    let scale = Expr::un(UnOp::Rsqrt, Expr::add(Expr::max(sig_sq, inv_min), eps));
    KernelSpec {
        name: "mat_snorm",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("sig_sq", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("inv_min"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(2, Expr::mul(Expr::mat(0), scale))],
        },
    }
}

fn norm_vec(
    b: PlanBuilder,
    s_rssq: usize,
    s_rn: usize,
    len: u32,
    eps: f32,
    src: ValId,
) -> Result<(PlanBuilder, ValId), String> {
    let v1 = make_view(&[1], "nv_1")?;
    let vv = make_view(&[u64::from(len)], "nv_v")?;
    let (nb, ssq) = b.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
    let (nb, dst) = nb.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
    Ok((
        nb.step(kstep(
            "row_ssq",
            s_rssq,
            vec![("m", 1), ("n", len)],
            vec![],
            vec![src],
            vec![ssq],
            true,
        ))
        .step(kstep(
            "mat_rnorm",
            s_rn,
            vec![("m", 1), ("n", len)],
            vec![eps],
            vec![src, ssq],
            vec![dst],
            true,
        )),
        dst,
    ))
}

/// Matrix-free spectral normalization (`||out||_2 <= 1.0`) for `0-NS5` updates
/// via Frobenius pre-scaling + 3-step power iteration (`[KW92]`), preventing
/// low-rank step explosion while preserving `Polar`'s scale on flat spectra.
fn emit_snorm(
    b: PlanBuilder,
    bag: SpecBag,
    rows: u32,
    cols: u32,
    eps: f32,
    src: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (nb, bag, normed) = emit_rnorm(b, bag, rows, cols, eps, src)?;
    let (bag, s_rssq) = bag.def(row_ssq());
    let (bag, s_rn) = bag.def(mat_rnorm());
    let (bag, s_mvi) = bag.def(mv_init());
    let (bag, s_mvr) = bag.def(mv_row());
    let (bag, s_mvc) = bag.def(mv_col());
    let (bag, s_msn) = bag.def(mat_snorm());

    let v_row = make_view(&[u64::from(rows)], "sn_r")?;
    let v_col = make_view(&[u64::from(cols)], "sn_c")?;
    let v_one = make_view(&[1], "sn_1")?;
    let v_mat = make_view(&[u64::from(rows), u64::from(cols)], "sn_w")?;

    let (nb, u1) = nb.scratch(BlockLayout::f32(), v_row.clone(), ArenaLane::Compute);
    let nb = nb.step(kstep(
        "mv_init",
        s_mvi,
        vec![("m", rows), ("n", cols)],
        vec![],
        vec![normed],
        vec![u1],
        true,
    ));
    let (nb, u1n) = norm_vec(nb, s_rssq, s_rn, rows, eps, u1)?;

    let (nb, v1) = nb.scratch(BlockLayout::f32(), v_col.clone(), ArenaLane::Compute);
    let nb = nb.step(kstep(
        "mv_col",
        s_mvc,
        vec![("n", cols), ("m", rows)],
        vec![],
        vec![normed, u1n],
        vec![v1],
        true,
    ));
    let (nb, v1n) = norm_vec(nb, s_rssq, s_rn, cols, eps, v1)?;

    let (nb, u2) = nb.scratch(BlockLayout::f32(), v_row.clone(), ArenaLane::Compute);
    let nb = nb.step(kstep(
        "mv_row",
        s_mvr,
        vec![("m", rows), ("n", cols)],
        vec![],
        vec![normed, v1n],
        vec![u2],
        true,
    ));
    let (nb, u2n) = norm_vec(nb, s_rssq, s_rn, rows, eps, u2)?;

    let (nb, v2) = nb.scratch(BlockLayout::f32(), v_col, ArenaLane::Compute);
    let nb = nb.step(kstep(
        "mv_col",
        s_mvc,
        vec![("n", cols), ("m", rows)],
        vec![],
        vec![normed, u2n],
        vec![v2],
        true,
    ));
    let (nb, v2n) = norm_vec(nb, s_rssq, s_rn, cols, eps, v2)?;

    let (nb, u3) = nb.scratch(BlockLayout::f32(), v_row, ArenaLane::Compute);
    let (nb, sig_sq) = nb.scratch(BlockLayout::f32(), v_one, ArenaLane::Compute);
    let (nb, dst) = nb.scratch(BlockLayout::f32(), v_mat, ArenaLane::Compute);
    let inv_min = (1.0 / (rows.min(cols).max(1) as f32)).max(0.0625);
    let nb = nb
        .step(kstep(
            "mv_row",
            s_mvr,
            vec![("m", rows), ("n", cols)],
            vec![],
            vec![normed, v2n],
            vec![u3],
            true,
        ))
        .step(kstep(
            "row_ssq",
            s_rssq,
            vec![("m", 1), ("n", rows)],
            vec![],
            vec![u3],
            vec![sig_sq],
            true,
        ))
        .step(kstep(
            "mat_snorm",
            s_msn,
            vec![("m", rows), ("n", cols)],
            vec![inv_min, eps],
            vec![normed, sig_sq],
            vec![dst],
            true,
        ));
    Ok((nb, bag, dst))
}

/// Splits fused `[t, qkv_cols]` into `[qh * t, hd]` `(q, k, v)` with exact
/// rotary embeddings on `(q, k)` and GQA broadcast `kvh -> qh`.
#[must_use]
pub fn qkv_rope() -> KernelSpec {
    let (ht, t, qc, qh, kvh, hd) = (
        Dim::Sym("ht"),
        Dim::Sym("t"),
        Dim::Sym("qc"),
        Dim::Sym("qh"),
        Dim::Sym("kvh"),
        Dim::Sym("hd"),
    );
    let h_i = Expr::load(1, Expr::Row);
    let t_i = Expr::load(2, Expr::Row);
    let kvh_i = Expr::load(3, Expr::Row);
    let pc = Expr::load(4, Expr::Col);
    let sgn = Expr::load(5, Expr::Col);
    let r_idx = Expr::fma(t_i.clone(), Expr::dim(hd), Expr::Col);
    let cs = Expr::load(6, r_idx.clone());
    let sn = Expr::load(7, r_idx);
    let row_off = Expr::mul(t_i, Expr::dim(qc));
    let q_off = Expr::add(row_off.clone(), Expr::mul(h_i, Expr::dim(hd)));
    let qx = Expr::load(0, Expr::add(q_off.clone(), Expr::Col));
    let qp = Expr::load(0, Expr::add(q_off, pc.clone()));
    let q_rot = Expr::fma(
        qx,
        cs.clone(),
        Expr::mul(sgn.clone(), Expr::mul(qp, sn.clone())),
    );
    let k_h = Expr::add(Expr::dim(qh), kvh_i.clone());
    let k_off = Expr::add(row_off.clone(), Expr::mul(k_h, Expr::dim(hd)));
    let kx = Expr::load(0, Expr::add(k_off.clone(), Expr::Col));
    let kp = Expr::load(0, Expr::add(k_off, pc));
    let k_rot = Expr::fma(kx, cs, Expr::mul(sgn, Expr::mul(kp, sn)));
    let v_h = Expr::add(Expr::add(Expr::dim(qh), Expr::dim(kvh)), kvh_i);
    let v_off = Expr::add(row_off, Expr::mul(v_h, Expr::dim(hd)));
    let vx = Expr::load(0, Expr::add(v_off, Expr::Col));
    KernelSpec {
        name: "qkv_rope",
        dims: vec!["ht", "t", "qc", "qh", "kvh", "hd"],
        bufs: vec![
            buf("qkv", DType::F32, Shape::Mat(t, qc), Access::Read),
            buf("ht_h", DType::U32, Shape::Vec(ht), Access::Read),
            buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            buf("ht_kvh", DType::U32, Shape::Vec(ht), Access::Read),
            buf("pair_c", DType::U32, Shape::Vec(hd), Access::Read),
            buf("pair_s", DType::F32, Shape::Vec(hd), Access::Read),
            buf("rcos", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("rsin", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("q", DType::F32, Shape::Mat(ht, hd), Access::Write),
            buf("k", DType::F32, Shape::Mat(ht, hd), Access::Write),
            buf("v", DType::F32, Shape::Mat(ht, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: ht,
            cols: hd,
            stores: vec![(8, q_rot), (9, k_rot), (10, vx)],
        },
    }
}

/// Merges `[qh * t, hd]` attention output into `[t, d]`.
#[must_use]
pub fn attn_pack() -> KernelSpec {
    let (t, d, ht, hd) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("ht"), Dim::Sym("hd"));
    let h_i = Expr::load(1, Expr::Col);
    let c_i = Expr::load(2, Expr::Col);
    let row = Expr::fma(h_i, Expr::dim(t), Expr::Row);
    let val = Expr::load(0, Expr::fma(row, Expr::dim(hd), c_i));
    KernelSpec {
        name: "attn_pack",
        dims: vec!["t", "d", "ht", "hd"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(ht, hd), Access::Read),
            buf("d_h", DType::U32, Shape::Vec(d), Access::Read),
            buf("d_c", DType::U32, Shape::Vec(d), Access::Read),
            buf("dst", DType::F32, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(3, val)],
        },
    }
}

/// Splits `[t, d]` residual into `[qh * t, hd]`.
#[must_use]
pub fn attn_unpack() -> KernelSpec {
    let (ht, t, d, hd) = (Dim::Sym("ht"), Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("hd"));
    let h_i = Expr::load(1, Expr::Row);
    let t_i = Expr::load(2, Expr::Row);
    let col = Expr::fma(h_i, Expr::dim(hd), Expr::Col);
    let val = Expr::load(0, Expr::fma(t_i, Expr::dim(d), col));
    KernelSpec {
        name: "attn_unpack",
        dims: vec!["ht", "t", "d", "hd"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(t, d), Access::Read),
            buf("ht_h", DType::U32, Shape::Vec(ht), Access::Read),
            buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            buf("dst", DType::F32, Shape::Mat(ht, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: ht,
            cols: hd,
            stores: vec![(3, val)],
        },
    }
}

/// Applies exact orthogonal inverse RoPE to `(dq, dk)` and joins `(dq, dk, dv)`
/// back into `[t, qkv_cols]` with bounds-safe head clamping for GQA.
#[must_use]
pub fn dqkv_join() -> KernelSpec {
    let (t, qc, ht, kvt, hd) = (
        Dim::Sym("t"),
        Dim::Sym("qc"),
        Dim::Sym("ht"),
        Dim::Sym("kvt"),
        Dim::Sym("hd"),
    );
    let kind = Expr::load(3, Expr::Col);
    let h_raw = Expr::load(4, Expr::Col);
    let ci = Expr::load(5, Expr::Col);
    let cp = Expr::load(6, Expr::Col);
    let isgn = Expr::load(7, Expr::Col);
    let hq = Expr::sel(Expr::sub(c(0.5), kind.clone()), h_raw.clone(), c(0.0));
    let hk = Expr::sel(Expr::sub(kind.clone(), c(0.5)), h_raw, c(0.0));
    let q_base = Expr::mul(Expr::fma(hq, Expr::dim(t), Expr::Row), Expr::dim(hd));
    let k_base = Expr::mul(Expr::fma(hk, Expr::dim(t), Expr::Row), Expr::dim(hd));
    let r_idx = Expr::fma(Expr::Row, Expr::dim(hd), ci.clone());
    let cs = Expr::load(8, r_idx.clone());
    let sn = Expr::load(9, r_idx);
    let dq0 = Expr::load(0, Expr::add(q_base.clone(), ci.clone()));
    let dqp = Expr::load(0, Expr::add(q_base, cp.clone()));
    let dq_r = Expr::fma(
        dq0,
        cs.clone(),
        Expr::mul(isgn.clone(), Expr::mul(dqp, sn.clone())),
    );
    let dk0 = Expr::load(1, Expr::add(k_base.clone(), ci.clone()));
    let dkp = Expr::load(1, Expr::add(k_base.clone(), cp));
    let dk_r = Expr::fma(dk0, cs, Expr::mul(isgn, Expr::mul(dkp, sn)));
    let dv0 = Expr::load(2, Expr::add(k_base, ci));
    let is_q = Expr::sub(c(0.5), kind.clone());
    let is_k = Expr::sub(c(1.5), kind);
    let out = Expr::sel(is_q, dq_r, Expr::sel(is_k, dk_r, dv0));
    KernelSpec {
        name: "dqkv_join",
        dims: vec!["t", "qc", "ht", "kvt", "hd"],
        bufs: vec![
            buf("dq", DType::F32, Shape::Mat(ht, hd), Access::Read),
            buf("dk", DType::F32, Shape::Mat(kvt, hd), Access::Read),
            buf("dv", DType::F32, Shape::Mat(kvt, hd), Access::Read),
            buf("ckind", DType::U32, Shape::Vec(qc), Access::Read),
            buf("chead", DType::U32, Shape::Vec(qc), Access::Read),
            buf("cdim", DType::U32, Shape::Vec(qc), Access::Read),
            buf("cpair", DType::U32, Shape::Vec(qc), Access::Read),
            buf("cisgn", DType::F32, Shape::Vec(qc), Access::Read),
            buf("rcos", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("rsin", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("dqkv", DType::F32, Shape::Mat(t, qc), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: qc,
            stores: vec![(10, out)],
        },
    }
}

/// Applies strict lower-triangular causal mask (`col > ht_t[row] -> -1e30`,
/// else `scale * score`).
#[must_use]
pub fn causal_mask() -> KernelSpec {
    let (ht, t) = (Dim::Sym("ht"), Dim::Sym("t"));
    let ti = Expr::load(1, Expr::Row);
    let future = Expr::sub(Expr::Col, Expr::add(ti, c(0.5)));
    KernelSpec {
        name: "causal_mask",
        dims: vec!["ht", "t"],
        bufs: vec![
            buf("score", DType::F32, Shape::Mat(ht, t), Access::Read),
            buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            buf("masked", DType::F32, Shape::Mat(ht, t), Access::Write),
        ],
        scalars: vec![sp("scale")],
        schedule: TileSchedule::wide_row(),
        pattern: Pattern::Map {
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

/// Device-gated state copy: when `gscale[0] > 0` and `src` is finite, stores
/// `src` into `dst`; otherwise keeps `dst` bit-identical.
#[must_use]
pub fn gated_copy() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let gs = Expr::load(2, Expr::ConstU32(0));
    let src = Expr::mat(0);
    let dst_old = Expr::mat(1);
    let kept = Expr::sel(
        gs,
        Expr::sel(fin_mask(src.clone()), src, dst_old.clone()),
        dst_old,
    );
    KernelSpec {
        name: "gated_copy",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, kept)],
        },
    }
}

/// Computes causal attention probabilities `p = col > ht_t[row] ? 0 : exp(s -
/// lse)`.
#[must_use]
pub fn causal_prob() -> KernelSpec {
    let (ht, t) = (Dim::Sym("ht"), Dim::Sym("t"));
    let ti = Expr::load(2, Expr::Row);
    let future = Expr::sub(Expr::Col, Expr::add(ti, c(0.5)));
    let p = Expr::un(UnOp::Exp, Expr::sub(Expr::mat(0), Expr::load(1, Expr::Row)));
    KernelSpec {
        name: "causal_prob",
        dims: vec!["ht", "t"],
        bufs: vec![
            buf("masked", DType::F32, Shape::Mat(ht, t), Access::Read),
            buf("lse", DType::F32, Shape::Vec(ht), Access::Read),
            buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            buf("probs", DType::F32, Shape::Mat(ht, t), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_row(),
        pattern: Pattern::Map {
            rows: ht,
            cols: t,
            stores: vec![(3, Expr::sel(future, c(0.0), p))],
        },
    }
}

/// Row dot product `d_i = sum_j p[i, j] * dp[i, j]` for EM attention credit.
#[must_use]
pub fn em_dot() -> KernelSpec {
    let (ht, t) = (Dim::Sym("ht"), Dim::Sym("t"));
    KernelSpec {
        name: "em_dot",
        dims: vec!["ht", "t"],
        bufs: vec![
            buf("probs", DType::F32, Shape::Mat(ht, t), Access::Read),
            buf("dp", DType::F32, Shape::Mat(ht, t), Access::Read),
            buf("dot", DType::F32, Shape::Vec(ht), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: ht,
            cols: t,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Centered causal EM attention posterior logit residual:
/// `ds[i, j] = scale * p[i, j] * (dp[i, j] - dot[i])`.
#[must_use]
pub fn em_score() -> KernelSpec {
    let (ht, t) = (Dim::Sym("ht"), Dim::Sym("t"));
    let diff = Expr::sub(Expr::mat(1), Expr::load(2, Expr::Row));
    let ds = Expr::mul(Expr::Param(0), Expr::mul(Expr::mat(0), diff));
    KernelSpec {
        name: "em_score",
        dims: vec!["ht", "t"],
        bufs: vec![
            buf("probs", DType::F32, Shape::Mat(ht, t), Access::Read),
            buf("dp", DType::F32, Shape::Mat(ht, t), Access::Read),
            buf("dot", DType::F32, Shape::Vec(ht), Access::Read),
            buf("ds", DType::F32, Shape::Mat(ht, t), Access::Write),
        ],
        scalars: vec![sp("scale")],
        schedule: TileSchedule::wide_row(),
        pattern: Pattern::Map {
            rows: ht,
            cols: t,
            stores: vec![(3, ds)],
        },
    }
}

/// SwiGLU forward: `act[r, c] = silu(gu[r, c]) * gu[r, ff + c]`.
#[must_use]
pub fn swiglu_fwd() -> KernelSpec {
    let (t, ff, gu) = (Dim::Sym("t"), Dim::Sym("ff"), Dim::Sym("gu"));
    let base = Expr::mul(Expr::Row, Expr::dim(gu));
    let g = Expr::load(0, Expr::add(base.clone(), Expr::Col));
    let u = Expr::load(0, Expr::add(base, Expr::add(Expr::dim(ff), Expr::Col)));
    KernelSpec {
        name: "swiglu_fwd",
        dims: vec!["t", "ff", "gu"],
        bufs: vec![
            buf("gu", DType::F32, Shape::Mat(t, gu), Access::Read),
            buf("act", DType::F32, Shape::Mat(t, ff), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: ff,
            stores: vec![(1, Expr::mul(silu_expr(g), u))],
        },
    }
}

/// Strictly derivative-free 3-point Gauss--Hermite Parseval SwiGLU pullback
/// (`Order::Gh3`, zero symbolic derivatives of `silu`).
#[must_use]
pub fn swiglu_pull() -> KernelSpec {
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
    let inv_den = Expr::div(c(1.0), Expr::max(Expr::mul(c(2.0), step), c(VAR_FLOOR)));
    let alpha = Expr::mul(Expr::sub(f_plus, fm), inv_den);
    let d_gate = Expr::mul(Expr::mul(da.clone(), u), alpha);
    let d_up = Expr::mul(da, m1);
    KernelSpec {
        name: "swiglu_gh3",
        dims: vec!["t", "ff", "gu"],
        bufs: vec![
            buf("gu", DType::F32, Shape::Mat(t, gu), Access::Read),
            buf("d_act", DType::F32, Shape::Mat(t, ff), Access::Read),
            buf("d_gu", DType::F32, Shape::Mat(t, gu), Access::Write),
        ],
        scalars: vec![sp("sigma")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: gu,
            stores: vec![(2, Expr::sel(is_gate, d_gate, d_up))],
        },
    }
}

/// Forward pointwise evaluation of a non-smooth [`ProxKind`] operator.
#[must_use]
pub fn prox_fwd(kind: ProxKind, name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let y = Expr::mat(0);
    let z = match kind {
        ProxKind::Sign => Expr::sel(Expr::un(UnOp::Neg, y), c(-1.0), c(1.0)),
        ProxKind::Relu => Expr::max(y, c(0.0)),
        ProxKind::Clamp => Expr::bin(BinOp::Min, Expr::max(y, c(-1.0)), c(1.0)),
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("y", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("z", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, z)],
        },
    }
}

/// Canonical `lower_ir` kernel catalog for cross-target compiler audits.
#[must_use]
pub fn canonical_train() -> Vec<KernelSpec> {
    vec![
        row_gather(),
        col_mean(),
        sub_mean(),
        vec_sum(),
        row_ssq(),
        mat_rnorm(),
        ada_scale(),
        mat_anorm(),
        tied_tau(),
        tied_clip(),
        tied_free(),
        tied_step(),
        mnd_apply(),
        mona_ssa(),
        gated_step(),
        gated_polya(),
        col_sqema(),
        gated_mom(),
        mnd_grows(),
        mnd_gcols(),
        gated_add(),
        norm_grad(),
        gated_norm(),
        gated_copy(),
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

// =========================================================================
// Shared Spec Registry & Reusable Subgraph Lowerers
// =========================================================================

struct SpecBag {
    items: Vec<(KernelSpec, TileSchedule)>,
}

impl SpecBag {
    fn new() -> Self {
        Self { items: Vec::new() }
    }

    #[must_use]
    fn intern(mut self, spec: KernelSpec, sched: TileSchedule) -> (Self, usize) {
        if let Some(pos) = self
            .items
            .iter()
            .position(|(s, sc)| s.name == spec.name && *sc == sched)
        {
            return (self, pos);
        }
        let idx = self.items.len();
        self.items.push((spec, sched));
        (self, idx)
    }

    #[must_use]
    fn def(self, spec: KernelSpec) -> (Self, usize) {
        let sched = spec.schedule;
        self.intern(spec, sched)
    }

    #[must_use]
    fn gemm(self, ta: bool, tb: bool, acc: bool, sched: TileSchedule) -> (Self, usize) {
        self.intern(ops::bgemm(ta, tb, acc, sched), sched)
    }
}

pub(crate) type CastCache = BTreeMap<(ValId, DType, bool), ValId>;

fn low_attn(gemm_dt: Option<DType>) -> Option<DType> {
    gemm_dt.filter(|dt| matches!(dt, DType::F16 | DType::Bf16))
}

fn rope_dt(dt: Option<DType>) -> KernelSpec {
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

fn pack_dt(dt: Option<DType>) -> KernelSpec {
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

fn unpack_dt(dt: Option<DType>) -> KernelSpec {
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

fn join_dt(dt: Option<DType>) -> KernelSpec {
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

fn flash_dt(causal: bool, dt: Option<DType>, sched: TileSchedule) -> KernelSpec {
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

fn flse_dt(causal: bool, dt: Option<DType>, sched: TileSchedule) -> KernelSpec {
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

fn fdot_dt(dt: Option<DType>) -> KernelSpec {
    let mut s = ops::flash_dot();
    if let Some(d) = dt {
        s.name = if d == DType::Bf16 {
            "flash_dot_bf16"
        } else {
            "flash_dot_h16"
        };
        s.bufs[0].dtype = d;
        s.bufs[1].dtype = d;
    }
    s
}

fn fpull_dt(causal: bool, dt: Option<DType>, sched: TileSchedule) -> KernelSpec {
    let mut s = ops::flash_pull(causal, sched);
    if let Some(d) = dt {
        s.name = if d == DType::Bf16 {
            "flash_pull_bf16"
        } else {
            "flash_pull_h16"
        };
        for idx in [0usize, 1, 2, 3, 5, 6, 7] {
            s.bufs[idx].dtype = d;
        }
    }
    s
}

fn low_gemm(gemm_dt: Option<DType>, m: u32, n: u32, k: u32, alpha: f32) -> Option<DType> {
    let dt = gemm_dt?;
    let vol = u64::from(m) * u64::from(n) * u64::from(k);
    if matches!(dt, DType::F16 | DType::Bf16)
        && alpha == 1.0
        && m >= 32
        && n >= 32
        && k >= 32
        && vol >= 32 * 32 * 64
    {
        Some(dt)
    } else {
        None
    }
}

fn adapt_gemm(sched: TileSchedule, m: u32, n: u32, k: u32, trans_b: bool) -> TileSchedule {
    if sched.use_tensorops {
        // K-contiguous `NT` clears Apple M4's 30 FLOP/B ridge point with
        // 64x128 / 128x64 (`8` simdgroups, `bk = 0`, 65%+ peak) and
        // `minor_m = (n > m)` so serpentine `planar_snake` streams the larger
        // matrix once through L2 while keeping the smaller matrix resident.
        let (bm, bn, sg, swz) = if m >= 128 && n >= 128 {
            if n >= m {
                (64, 128, 8, 2)
            } else {
                (128, 64, 8, 2)
            }
        } else if m >= 64 && n >= 64 {
            (64, 64, if k >= 1024 { 8 } else { 4 }, 1)
        } else {
            (32, 32, 4, 0)
        };
        let bk = if trans_b { 0 } else { 32 };
        return TileSchedule {
            bm,
            bn,
            bk,
            sg,
            threads: sg * 32,
            swizzle_log: swz,
            minor_m: n > m,
            ..sched
        };
    }
    // Keep `bm >= 64` and `bn >= 64` so Hopper `sm_90` always emits native
    // warpgroup WGMMA (`m64n64k16` / `m64n128k16`) with 0 B register spills.
    let (bm, bn, bk, swz, lat) = if m <= 64 && n <= 64 {
        (64, 64, 32, 0, 2)
    } else if m.div_ceil(64).saturating_mul(n.div_ceil(128)) < 132 {
        (64, 64, 32, 1, 2)
    } else if m.div_ceil(128).saturating_mul(n.div_ceil(128)) < 256 || k < 64 {
        (64, sched.bn.clamp(64, 128), 32, sched.swizzle_log.min(1), 2)
    } else {
        (
            sched.bm.max(64),
            sched.bn.max(64),
            sched.bk.max(32),
            sched.swizzle_log,
            sched.load_latency,
        )
    };
    TileSchedule {
        bm: bm.min(sched.bm.max(64)),
        bn: bn.min(sched.bn.max(64)),
        bk: bk.min(sched.bk.max(32)),
        swizzle_log: swz,
        load_latency: lat,
        minor_m: n > m,
        ..sched
    }
}

fn bgemm_out(dt: DType, ta: bool, tb: bool, sched: TileSchedule) -> KernelSpec {
    let mut s = ops::bgemm_dtype(dt, ta, tb, false, sched);
    s.name = match (dt, ta, tb) {
        (DType::Bf16, false, false) => "bgemm_nn_bfo",
        (DType::Bf16, false, true) => "bgemm_nt_bfo",
        (DType::Bf16, true, false) => "bgemm_tn_bfo",
        (DType::Bf16, true, true) => "bgemm_tt_bfo",
        (_, false, false) => "bgemm_nn_h16o",
        (_, false, true) => "bgemm_nt_h16o",
        (_, true, false) => "bgemm_tn_h16o",
        (_, true, true) => "bgemm_tt_h16o",
    };
    s.bufs[2].dtype = dt;
    s
}

fn cast_cached(
    mut b: PlanBuilder,
    mut bag: SpecBag,
    casts: &mut CastCache,
    dt: DType,
    val: ValId,
    rows: u32,
    cols: u32,
    trans: bool,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    if let Some(&hit) = casts.get(&(val, dt, trans)) {
        return Ok((b, bag, hit));
    }
    let spec = if trans {
        ops::cast_trans(dt)
    } else {
        ops::cast_dtype(dt)
    };
    let nm = spec.name;
    let (nbag, s_cast) = bag.def(spec);
    bag = nbag;
    let vh = if trans {
        make_view(&[u64::from(cols), u64::from(rows)], "cast_t")?
    } else {
        make_view(&[u64::from(rows), u64::from(cols)], "cast_m")?
    };
    let (nb, dst) = b.scratch(BlockLayout::f16(), vh, ArenaLane::Compute);
    b = nb.step(kstep(
        nm,
        s_cast,
        vec![("m", rows), ("n", cols)],
        vec![],
        vec![val],
        vec![dst],
        true,
    ));
    casts.insert((val, dt, trans), dst);
    Ok((b, bag, dst))
}

fn f32_sched(sched: TileSchedule) -> TileSchedule {
    TileSchedule {
        bm: sched.bm.min(64),
        bn: sched.bn.min(128),
        bk: sched.bk.min(32),
        ..sched
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mhc_gemm(
    b: PlanBuilder,
    items: Vec<(KernelSpec, TileSchedule)>,
    casts: &mut CastCache,
    sched: TileSchedule,
    gemm_dt: Option<DType>,
    ta: bool,
    tb: bool,
    alpha: f32,
    batch: u32,
    m: u32,
    n: u32,
    k: u32,
    a_id: ValId,
    b_id: ValId,
    c_id: ValId,
) -> Result<(PlanBuilder, Vec<(KernelSpec, TileSchedule)>), String> {
    let (nb, nbag) = emit_gemm(
        b,
        SpecBag { items },
        casts,
        sched,
        gemm_dt,
        ta,
        tb,
        alpha,
        batch,
        m,
        n,
        k,
        a_id,
        b_id,
        c_id,
    )?;
    Ok((nb, nbag.items))
}

#[allow(clippy::too_many_arguments)]
fn emit_gemm(
    mut b: PlanBuilder,
    bag: SpecBag,
    casts: &mut CastCache,
    sched: TileSchedule,
    gemm_dt: Option<DType>,
    ta: bool,
    tb: bool,
    alpha: f32,
    batch: u32,
    m: u32,
    n: u32,
    k: u32,
    a_id: ValId,
    b_id: ValId,
    c_id: ValId,
) -> Result<(PlanBuilder, SpecBag), String> {
    if let Some(dt) = low_gemm(gemm_dt, m, n, k, alpha) {
        let a_rows = batch * if ta { k } else { m };
        let a_cols = if ta { m } else { k };
        let b_rows = batch * if tb { n } else { k };
        let b_cols = if tb { k } else { n };
        let fold_nt = batch == 1 && sched.use_tensorops;
        let a_is_low = casts.get(&(a_id, dt, false)) == Some(&a_id);
        let b_is_low = casts.get(&(b_id, dt, false)) == Some(&b_id);
        let trans_a = fold_nt && ta && !a_is_low;
        let trans_b = fold_nt && !tb && !b_is_low;
        let eff_ta = if trans_a { false } else { ta };
        let eff_tb = if trans_b { true } else { tb };
        let (nb, nbag, ah) = cast_cached(b, bag, casts, dt, a_id, a_rows, a_cols, trans_a)?;
        let (nb, nbag, bh) = cast_cached(nb, nbag, casts, dt, b_id, b_rows, b_cols, trans_b)?;
        let g_sched = adapt_gemm(sched, m, n, k, eff_tb);
        if batch == 1
            && sched.use_tensorops
            && !eff_ta
            && eff_tb
            && k >= 8192
            && k >= 4 * m.max(n)
            && let Some(inner) = m.checked_mul(n)
        {
            let splits = (k / 3072).clamp(4, 16);
            let vp = make_view(&[u64::from(splits), u64::from(m), u64::from(n)], "sk_part")?;
            let (nb, c_part) = nb.scratch(BlockLayout::f32(), vp, ArenaLane::Compute);
            let sk_spec = ops::bgemm_splitk(dt, g_sched);
            let sk_nm = sk_spec.name;
            let (nbag, s_sk) = nbag.intern(sk_spec, g_sched);
            let sum_spec = ops::splitk_sum();
            let sum_nm = sum_spec.name;
            let (nbag, s_sum) = nbag.def(sum_spec);
            b = nb
                .step(kstep(
                    sk_nm,
                    s_sk,
                    vec![("splits", splits), ("m", m), ("n", n), ("k", k)],
                    vec![],
                    vec![ah, bh],
                    vec![c_part],
                    true,
                ))
                .step(kstep(
                    sum_nm,
                    s_sum,
                    vec![("splits", splits), ("inner", inner)],
                    vec![],
                    vec![c_part],
                    vec![c_id],
                    true,
                ));
            return Ok((b, nbag));
        }
        let spec = ops::bgemm_dtype(dt, eff_ta, eff_tb, false, g_sched);
        let nm = spec.name;
        let (nbag, s_gemm) = nbag.intern(spec, g_sched);
        b = nb.step(kstep(
            nm,
            s_gemm,
            vec![("batch", batch), ("m", m), ("n", n), ("k", k)],
            vec![],
            vec![ah, bh],
            vec![c_id],
            true,
        ));
        return Ok((b, nbag));
    }
    let fsched = f32_sched(sched);
    let (nbag, s_gemm) = bag.gemm(ta, tb, false, fsched);
    let nm = nbag.items[s_gemm].0.name;
    b = b.step(kstep(
        nm,
        s_gemm,
        vec![("batch", batch), ("m", m), ("n", n), ("k", k)],
        vec![alpha],
        vec![a_id, b_id],
        vec![c_id],
        true,
    ));
    Ok((b, nbag))
}

#[allow(clippy::too_many_arguments)]
fn gemm_bf(
    b: PlanBuilder,
    bag: SpecBag,
    casts: &mut CastCache,
    sched: TileSchedule,
    gemm_dt: Option<DType>,
    ta: bool,
    tb: bool,
    m: u32,
    n: u32,
    k: u32,
    a_id: ValId,
    b_id: ValId,
    view: ViewSpec,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    if let Some(dt) = low_gemm(gemm_dt, m, n, k, 1.0) {
        let a_rows = if ta { k } else { m };
        let a_cols = if ta { m } else { k };
        let b_rows = if tb { n } else { k };
        let b_cols = if tb { k } else { n };
        let fold_nt = sched.use_tensorops;
        let a_is_low = casts.get(&(a_id, dt, false)) == Some(&a_id);
        let b_is_low = casts.get(&(b_id, dt, false)) == Some(&b_id);
        let trans_a = fold_nt && ta && !a_is_low;
        let trans_b = fold_nt && !tb && !b_is_low;
        let eff_ta = if trans_a { false } else { ta };
        let eff_tb = if trans_b { true } else { tb };
        let (nb, c_id) = b.scratch(BlockLayout::f16(), view, ArenaLane::Compute);
        let (nb, nbag, ah) = cast_cached(nb, bag, casts, dt, a_id, a_rows, a_cols, trans_a)?;
        let (nb, nbag, bh) = cast_cached(nb, nbag, casts, dt, b_id, b_rows, b_cols, trans_b)?;
        let g_sched = adapt_gemm(sched, m, n, k, eff_tb);
        let spec = bgemm_out(dt, eff_ta, eff_tb, g_sched);
        let nm = spec.name;
        let (nbag, s_gemm) = nbag.intern(spec, g_sched);
        let nb = nb.step(kstep(
            nm,
            s_gemm,
            vec![("batch", 1), ("m", m), ("n", n), ("k", k)],
            vec![],
            vec![ah, bh],
            vec![c_id],
            true,
        ));
        casts.insert((c_id, dt, false), c_id);
        return Ok((nb, nbag, c_id));
    }
    let (nb, c_id) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let (nb, nbag) = emit_gemm(
        nb, bag, casts, sched, gemm_dt, ta, tb, 1.0, 1, m, n, k, a_id, b_id, c_id,
    )?;
    Ok((nb, nbag, c_id))
}

/// Persistent `[FTU23]` `SpikeWhitener` SSA buffers for one side (`in_dim` or
/// `out_dim`) of a linear operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpikeSlots {
    pub dim: u32,
    pub rank: u32,
    pub u_mat: ValId,
    pub c_mat: ValId,
    pub m_mat: ValId,
    pub q_orth: ValId,
    pub q_core: ValId,
    pub p_core_inv: ValId,
    pub tau_stats: ValId,
}

/// Persistent SSA handles for zero-inversion RMT Relativistic Polar
/// (`SublinearRmt.lean`): thin online left spike basis `q_mat [m, k]` paired
/// with bi-diagonal `row_v` / `col_v` MND variance slots (`(k + 2) * d` state).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmtSlots {
    pub batch: u32,
    pub eye: ValId,
    pub dim: u32,
    pub rank: u32,
    pub q_mat: ValId,
}

/// Allocates persistent `RmtSlots` buffer (`k * dim` floats total).
pub(crate) fn alloc_rmt(
    b: PlanBuilder,
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    rank: u32,
) -> Result<(PlanBuilder, RmtSlots), String> {
    let k = rank.min(in_dim).min(out_dim).max(1);
    let rows = batch.checked_mul(in_dim).ok_or("RMT basis size overflow")?;
    let vq = make_view(&[u64::from(rows), u64::from(k)], "rmt_q")?;
    let vi = make_view(&[u64::from(k), u64::from(k)], "rmt_eye")?;
    let (b, eye) = b.persistent(BlockLayout::f32(), vi, Sharding::Replicated);
    let (b, q_mat) = b.persistent(BlockLayout::f32(), vq, Sharding::Replicated);
    Ok((
        b,
        RmtSlots {
            batch,
            eye,
            dim: in_dim,
            rank: k,
            q_mat,
        },
    ))
}

/// Initializes `RmtSlots`: `q_mat` = canonical orthonormal columns.
pub(crate) fn init_rmt<T: Target>(st: &mut State<T>, rmt: RmtSlots) -> Result<(), T::Err> {
    let m = rmt.dim as usize;
    let k = rmt.rank as usize;
    let mut eye = vec![0.; k * k];
    for j in 0..k {
        eye[j * k + j] = 1.;
    }
    st.write_f32(rmt.eye, &eye)?;
    let mut q = vec![0.0f32; rmt.batch as usize * m * k];
    for block in q.chunks_exact_mut(m * k) {
        block[..k * k].copy_from_slice(&eye);
    }
    st.write_f32(rmt.q_mat, &q)
}

/// Zero-inversion per-spike Relativistic Polar difference
/// (`SublinearRmt.lean`): `C_diff[r, j] = (1 / sqrt(c_rsq[r] + s^2) - 1 /
/// s_eff) * C_raw[r, j]` on unit-Frobenius `N_hat` (`nsq = 1`), zero `k x k`
/// matrix inversion.
/// Adds diagonal spectral mass `s^2 I` to `G_c = C C^T` (`[k, k]`):
/// `G_s = G_c + s^2 * I`.
#[must_use]
pub fn rmt_shift() -> KernelSpec {
    let k = Dim::Sym("kk");
    let batch = Dim::Sym("batch");
    let out = Expr::fma(Expr::load(1, Expr::Col), Expr::Param(0), Expr::mat(0));
    KernelSpec {
        name: "rmt_shift",
        dims: vec!["batch", "kk"],
        bufs: vec![
            buf("g_c", DType::F32, Shape::Mat(batch, k), Access::Read),
            buf("eye", DType::F32, Shape::Vec(k), Access::Read),
            buf("dst", DType::F32, Shape::Mat(batch, k), Access::Write),
        ],
        scalars: vec![sp("s2")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: batch,
            cols: k,
            stores: vec![(2, out)],
        },
    }
}

/// Computes exact rotation-invariant relativistic spike correction kernel
/// `K_diff = (C C^T + s^2 I)^{-1/2} - (1 / s_eff) I` (`[k, k]`) from
/// `spd_tiny` factor `s_half` and captured energy `csq = tr(C C^T)`.
#[must_use]
pub fn rmt_kdiff() -> KernelSpec {
    let k = Dim::Sym("kk");
    let batch = Dim::Sym("batch");
    let csq = Expr::load(1, Expr::Row);
    let s2 = Expr::Param(0);
    let rem = Expr::max(Expr::sub(c(1.0), csq), c(0.0));
    let inv_seff = Expr::un(
        UnOp::Rsqrt,
        Expr::max(Expr::fma(rem, Expr::Param(1), s2), c(1.0e-12)),
    );
    let out = Expr::sub(Expr::mat(0), Expr::mul(Expr::load(2, Expr::Col), inv_seff));
    KernelSpec {
        name: "rmt_kdiff",
        dims: vec!["batch", "kk"],
        bufs: vec![
            buf("s_half", DType::F32, Shape::Mat(batch, k), Access::Read),
            buf("csq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("eye", DType::F32, Shape::Vec(k), Access::Read),
            buf("dst", DType::F32, Shape::Mat(batch, k), Access::Write),
        ],
        scalars: vec![sp("inv_d"), sp("inv_bulk")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: batch,
            cols: k,
            stores: vec![(3, out)],
        },
    }
}

/// Fuses smooth relativistic spike and bulk components on unit-Frobenius
/// `N_hat`: `U = (1 / s_eff) * N_hat + Q @ C_diff` (`SublinearRmt.rel_ball`).
#[must_use]
pub fn rmt_fuse() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let csq = Expr::load(2, Expr::Row);
    let s2 = Expr::Param(0);
    let rem = Expr::max(Expr::sub(c(1.0), csq), c(0.0));
    let inv_seff = Expr::un(
        UnOp::Rsqrt,
        Expr::max(Expr::fma(rem, Expr::Param(1), s2), c(1.0e-12)),
    );
    let out = Expr::fma(inv_seff, Expr::mat(0), Expr::mat(1));
    KernelSpec {
        name: "rmt_fuse",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("n_mat", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("q_cdiff", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("csq", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("inv_d"), sp("inv_bulk")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, out)],
        },
    }
}

/// Bit-exact spike-skip and zero-norm guard for `rmt_q` subspace commit.
#[must_use]
pub fn rmt_qgate() -> KernelSpec {
    let (m, k) = (Dim::Sym("m"), Dim::Sym("k"));
    let one = Dim::Lit(1);
    let qo = Expr::mat(0);
    let qn = Expr::mat(1);
    let q_ok = Expr::sub(Expr::load(2, Expr::Row), c(1.0e-12));
    let gs = Expr::load(3, Expr::ConstU32(0));
    let next = Expr::sel(
        gs,
        Expr::sel(
            q_ok,
            Expr::sel(fin_mask(qn.clone()), qn, qo.clone()),
            qo.clone(),
        ),
        qo,
    );
    KernelSpec {
        name: "rmt_qgate",
        dims: vec!["m", "k"],
        bufs: vec![
            buf("q_old", DType::F32, Shape::Mat(m, k), Access::ReadWrite),
            buf("q_new", DType::F32, Shape::Mat(m, k), Access::Read),
            buf("q_ssq", DType::F32, Shape::Vec(m), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: k,
            stores: vec![(0, next)],
        },
    }
}

/// Persistent SSA handles for one linear operator and its belief state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinSlots {
    pub in_dim: u32,
    pub out_dim: u32,
    pub residual: bool,
    pub w: ValId,
    pub kacz: ValId,
    pub kacz_v: Option<ValId>,
    pub mom: ValId,
    pub row_v: Option<ValId>,
    pub col_v: Option<ValId>,
    pub mona: Option<ValId>,
    pub prec: Option<ValId>,
    pub spike_l: Option<SpikeSlots>,
    pub spike_r: Option<SpikeSlots>,
    pub rmt: Option<RmtSlots>,
    pub ada_c: Option<ValId>,
}

/// Persistent SSA handles for one RMSNorm gain vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormSlots {
    pub dim: u32,
    pub w: ValId,
}

/// Persistent SSA handles for constant attention / RoPE index tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnTables {
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub ht_h: ValId,
    pub ht_t: ValId,
    pub ht_kvh: ValId,
    pub pair_c: ValId,
    pub pair_s: ValId,
    pub rcos: ValId,
    pub rsin: ValId,
    pub d_h: ValId,
    pub d_c: ValId,
    pub ckind: ValId,
    pub chead: ValId,
    pub cdim: ValId,
    pub cpair: ValId,
    pub cisgn: ValId,
    pub fold: Option<ValId>,
}

/// Persistent SSA handles exposed by [`lower_train`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainSlots {
    pub tokens: ValId,
    pub labels: ValId,
    pub csr_uniq: ValId,
    pub csr_off: ValId,
    pub csr_cnt: ValId,
    pub csr_rows: ValId,
    pub ctrl: ValId,
    pub g_ema: ValId,
    pub g_bk: ValId,
    pub g_scale: ValId,
    pub g_acc: ValId,
    pub nll: ValId,
    pub embed: ValId,
    pub emb_mom: ValId,
    pub emb_prec: ValId,
    pub ro_kacz: Option<ValId>,
    pub final_norm: NormSlots,
    pub norms: Vec<NormSlots>,
    pub linears: Vec<LinSlots>,
    pub ridx: Vec<ValId>,
    pub attn: Option<AttnTables>,
}

/// Compiled single-source Transformer training plan executable identically on
/// `State<Cpu>`, `State<Metal>`, and `State<Cuda>`.
#[derive(Clone, Debug)]
pub struct TrainPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: TrainSlots,
    pub eval_steps: usize,
    pub fused_pairs: usize,
    pub barriers_cut: usize,
    pub seq: u32,
    pub width: u32,
    pub vocab: u32,
    pub layers: u32,
    pub kacz_rows: u32,
}

pub(crate) fn alloc_spike(
    b: PlanBuilder,
    dim: u32,
    kron_rank: u32,
) -> Result<(PlanBuilder, SpikeSlots), String> {
    let rank = kron_rank.clamp(1, 32).min(dim.max(1));
    let vu = make_view(&[u64::from(dim), u64::from(rank)], "sp_u")?;
    let vr = make_view(&[u64::from(rank), u64::from(rank)], "sp_r")?;
    let v1 = make_view(&[1], "sp_tau")?;
    let (b, u_mat) = b.persistent(BlockLayout::f32(), vu, Sharding::Replicated);
    let (b, c_mat) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, m_mat) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, q_orth) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, q_core) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, p_core_inv) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, tau_stats) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    Ok((
        b,
        SpikeSlots {
            dim,
            rank,
            u_mat,
            c_mat,
            m_mat,
            q_orth,
            q_core,
            p_core_inv,
            tau_stats,
        },
    ))
}

pub(crate) fn init_spike<T: Target>(st: &mut State<T>, sp: SpikeSlots) -> Result<(), T::Err> {
    let r = sp.rank as usize;
    let mut u = vec![0.0f32; (sp.dim as usize) * r];
    let mut eye = vec![0.0f32; r * r];
    for i in 0..r {
        u[i * r + i] = 1.0;
        eye[i * r + i] = 1.0;
    }
    st.write_f32(sp.u_mat, &u)?;
    st.write_f32(sp.q_orth, &eye)?;
    st.write_f32(sp.q_core, &eye)?;
    st.write_f32(sp.p_core_inv, &eye)?;
    st.write_f32(sp.tau_stats, &[1.0])
}

#[allow(clippy::too_many_arguments)]
fn alloc_lin(
    b: PlanBuilder,
    in_dim: u32,
    out_dim: u32,
    residual: bool,
    mode: OptMode,
    mona: bool,
    kron_rank: u32,
    kacz_vel: bool,
    ada_ns: bool,
) -> Result<(PlanBuilder, LinSlots), String> {
    let vw = make_view(&[u64::from(in_dim), u64::from(out_dim)], "lin_w")?;
    let vb = make_view(&[u64::from(out_dim), u64::from(in_dim)], "lin_b")?;
    let vr = make_view(&[u64::from(in_dim)], "lin_rv")?;
    let vc = make_view(&[u64::from(out_dim)], "lin_cv")?;
    let v1 = make_view(&[1], "lin_1")?;
    let (b, w) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, kacz) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
    let (b, kacz_v) = if kacz_vel {
        let (b, kv) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
        (b, Some(kv))
    } else {
        (b, None)
    };
    let (b, mom) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, row_v, col_v) = if matches!(mode, OptMode::MndPolar | OptMode::MndDiag) {
        let (b, rv) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        let (b, cv) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        (b, Some(rv), Some(cv))
    } else {
        (b, None, None)
    };
    let (b, mona_id) = if mona {
        let (b, em) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        (b, Some(em))
    } else {
        (b, None)
    };
    let (b, prec_id) = if matches!(mode, OptMode::Polya) {
        let (b, p) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        (b, Some(p))
    } else {
        (b, None)
    };
    let (b, spike_l, spike_r) = if matches!(mode, OptMode::KronPolar | OptMode::KronDiag) {
        let (b, sl) = alloc_spike(b, in_dim, kron_rank)?;
        let (b, sr) = alloc_spike(b, out_dim, kron_rank)?;
        (b, Some(sl), Some(sr))
    } else if matches!(mode, OptMode::NewtonPolar) {
        let (b, sl) = alloc_spike(b, in_dim, kron_rank)?;
        (b, Some(sl), None)
    } else {
        (b, None, None)
    };
    let (b, rmt) = if matches!(mode, OptMode::RmtPolar) {
        let (b, slot) = alloc_rmt(b, 1, in_dim, out_dim, kron_rank)?;
        (b, Some(slot))
    } else {
        (b, None)
    };
    let (b, ada_c) = if ada_ns {
        let (b, ac) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        (b, Some(ac))
    } else {
        (b, None)
    };
    Ok((
        b,
        LinSlots {
            in_dim,
            out_dim,
            residual,
            w,
            kacz,
            kacz_v,
            mom,
            row_v,
            col_v,
            mona: mona_id,
            prec: prec_id,
            spike_l,
            spike_r,
            rmt,
            ada_c,
        },
    ))
}

#[derive(Clone, Copy)]
struct IrBuf(usize);

struct IrSlot {
    cur: ValId,
    view: ViewSpec,
}

struct IrCtx {
    b: Option<PlanBuilder>,
    bag: Option<SpecBag>,
    casts: CastCache,
    slots: Vec<IrSlot>,
}

fn ir_ctx(b: PlanBuilder, bag: SpecBag, casts: CastCache) -> IrCtx {
    IrCtx {
        b: Some(b),
        bag: Some(bag),
        casts,
        slots: Vec::new(),
    }
}

fn ir_bind(ctx: &mut IrCtx, val: ValId, view: ViewSpec) -> IrBuf {
    let idx = ctx.slots.len();
    ctx.slots.push(IrSlot { cur: val, view });
    IrBuf(idx)
}

fn ir_scratch(ctx: &mut IrCtx, view: ViewSpec) -> Result<IrBuf, String> {
    let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
    let (nb, v) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    ctx.b = Some(nb);
    Ok(ir_bind(ctx, v, view))
}

fn ir_read(ctx: &IrCtx, buf: &IrBuf) -> ValId {
    ctx.slots[buf.0].cur
}

fn ir_write(ctx: &mut IrCtx, buf: &IrBuf) -> Result<ValId, String> {
    let view = ctx.slots[buf.0].view;
    let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
    let (nb, v) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    ctx.b = Some(nb);
    ctx.slots[buf.0].cur = v;
    Ok(v)
}

struct IrExec {
    sched: TileSchedule,
    gemm_dt: Option<DType>,
}

impl IrExec {
    fn dir_gemm(
        &self,
        ctx: &mut IrCtx,
        ta: bool,
        tb: bool,
        a: &IrBuf,
        b_in: &IrBuf,
        c: &IrBuf,
        dims: [u32; 4],
    ) -> Result<(), String> {
        let va = ir_read(ctx, a);
        let vb = ir_read(ctx, b_in);
        let vc = ir_write(ctx, c)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nb, nbag) = emit_gemm(
            b,
            bag,
            &mut ctx.casts,
            self.sched,
            self.gemm_dt,
            ta,
            tb,
            1.0,
            dims[3],
            dims[0],
            dims[1],
            dims[2],
            va,
            vb,
            vc,
        )?;
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }
}

impl LinearExec for IrExec {
    type Buf = IrBuf;
    type Ctx<'a> = IrCtx;
    type Err = String;

    fn bgemm_nn(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err> {
        self.dir_gemm(ctx, false, false, a, b, c, dims)
    }

    fn bgemm_nt(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err> {
        self.dir_gemm(ctx, false, true, a, b, c, dims)
    }

    fn bgemm_tn(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err> {
        self.dir_gemm(ctx, true, false, a, b, c, dims)
    }

    fn bgemm_tna(
        &self,
        _ctx: &mut Self::Ctx<'_>,
        _a: &Self::Buf,
        _b: &Self::Buf,
        _c: &Self::Buf,
        _dims: [u32; 4],
    ) -> Result<(), Self::Err> {
        Err(String::from(
            "IrExec does not support accumulating bgemm_tna",
        ))
    }

    fn ftu_core(
        &self,
        ctx: &mut Self::Ctx<'_>,
        p_core_inv: &Self::Buf,
        tau_stats: &Self::Buf,
        m_mat: &Self::Buf,
        _scratch: &Self::Buf,
        rank: u32,
    ) -> Result<(), Self::Err> {
        let vp = ir_read(ctx, p_core_inv);
        let vt = ir_read(ctx, tau_stats);
        let vm = ir_write(ctx, m_mat)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nbag, s_core) = bag.def(ops::ftu_core());
        let nb = b.step(kstep(
            "ftu_core",
            s_core,
            vec![("m", rank), ("n", rank)],
            vec![],
            vec![vp, vt],
            vec![vm],
            true,
        ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }

    fn ftu_apply(
        &self,
        ctx: &mut Self::Ctx<'_>,
        v_in: &Self::Buf,
        tau_stats: &Self::Buf,
        sub: &Self::Buf,
        dst: &Self::Buf,
        rows: u32,
        cols: u32,
    ) -> Result<(), Self::Err> {
        let vv = ir_read(ctx, v_in);
        let vt = ir_read(ctx, tau_stats);
        let vs = ir_read(ctx, sub);
        let vd = ir_write(ctx, dst)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nbag, s_app) = bag.def(ops::ftu_apply());
        let nb = b.step(kstep(
            "ftu_apply",
            s_app,
            vec![("m", rows), ("n", cols)],
            vec![],
            vec![vv, vt, vs],
            vec![vd],
            true,
        ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }

    fn spd_stats(
        &self,
        ctx: &mut Self::Ctx<'_>,
        src: &Self::Buf,
        row_stats: &Self::Buf,
        mat_stats: &Self::Buf,
        dim: u32,
        _batch: u32,
        aux: u32,
        ridge: f32,
    ) -> Result<(), Self::Err> {
        if aux != 2 {
            return Err(format!("IrExec spd_stats only supports aux=2, got {aux}"));
        }
        let vsrc = ir_read(ctx, src);
        let vrs = ir_write(ctx, row_stats)?;
        let v1 = make_view(&[1], "sp_uinf")?;
        let vu_inf = ir_scratch(ctx, v1)?;
        let vu = ir_read(ctx, &vu_inf);
        let vmat = ir_write(ctx, mat_stats)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nbag, s_rn) = bag.def(ops::spd_rownorm());
        let (nbag, s_tau) = nbag.def(ops::ftu_tau());
        let inv_ridge = if ridge > 0.0 { 1.0 / ridge } else { 1.0e34 };
        let nb = b
            .step(kstep(
                "spd_rownorm",
                s_rn,
                vec![("n", dim)],
                vec![],
                vec![vsrc],
                vec![vrs],
                true,
            ))
            .step(kstep(
                "ftu_tau",
                s_tau,
                vec![("n", dim)],
                vec![inv_ridge],
                vec![vrs],
                vec![vu, vmat],
                true,
            ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }

    fn spd_apply(
        &self,
        _ctx: &mut Self::Ctx<'_>,
        _src: &Self::Buf,
        _mat_stats: &Self::Buf,
        _dst: &Self::Buf,
        _p_buf: &Self::Buf,
        _dim: u32,
        _batch: u32,
        _aux: u32,
        _accum: u32,
    ) -> Result<(), Self::Err> {
        Err(String::from("IrExec does not support general spd_apply"))
    }

    fn axpby(
        &self,
        ctx: &mut Self::Ctx<'_>,
        x: &Self::Buf,
        y: &Self::Buf,
        dst: &Self::Buf,
        rows: u32,
        cols: u32,
        scale: f32,
        beta: f32,
        ident: bool,
    ) -> Result<(), Self::Err> {
        let vx = ir_read(ctx, x);
        let vy = ir_read(ctx, y);
        let vd = ir_write(ctx, dst)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nbag, s_ax) = bag.def(ops::axpby());
        let scalars = if ident {
            vec![0.0, beta, scale]
        } else {
            vec![scale, beta, 0.0]
        };
        let nb = b.step(kstep(
            "axpby",
            s_ax,
            vec![("m", rows), ("n", cols)],
            scalars,
            vec![vx, vy],
            vec![vd],
            true,
        ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }

    fn spd_tiny(
        &self,
        ctx: &mut Self::Ctx<'_>,
        g_buf: &Self::Buf,
        q_fac: &Self::Buf,
        inv_buf: &Self::Buf,
        dim: u32,
        batch: u32,
        steps: u32,
        ridge: f32,
        tol: f32,
    ) -> Result<(), Self::Err> {
        let vg = ir_read(ctx, g_buf);
        let vq = ir_write(ctx, q_fac)?;
        let vinv = ir_write(ctx, inv_buf)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let low_spd = matches!(self.gemm_dt, Some(DType::F16 | DType::Bf16));
        let spd_sched = TileSchedule {
            relax_fp: low_spd,
            ..TileSchedule::default()
        };
        let eff_steps = if low_spd {
            steps.clamp(1, 12)
        } else {
            steps.max(1)
        };
        let (nbag, s_spd) = bag.def(ops::spd_tiny(spd_sched));
        let nb = b.step(kstep(
            "spd_tiny",
            s_spd,
            vec![("batch", batch), ("dim", dim), ("steps", eff_steps)],
            vec![ridge, tol],
            vec![vg],
            vec![vq, vinv],
            true,
        ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_kacz(
    mut b: PlanBuilder,
    mut bag: SpecBag,
    casts: &mut CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    seq: u32,
    in_dim: u32,
    out_dim: u32,
    r: u32,
    iters: u32,
    spd_steps: u32,
    ridge: f32,
    deflate: bool,
    x_act: ValId,
    y_act: ValId,
    dy: ValId,
    b_root: ValId,
    kacz_v: Option<ValId>,
    kacz_vel: f32,
    ridx: &[ValId],
    ctrl: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (nbag, s_gather) = bag.def(row_gather());
    let (nbag, s_cmean) = nbag.def(col_mean());
    let (nbag, s_smean) = nbag.def(sub_mean());
    let (nbag, s_ax) = nbag.def(ops::axpby());
    let low_spd = matches!(gemm_dt, Some(DType::F16 | DType::Bf16));
    let spd_sched = TileSchedule {
        relax_fp: low_spd,
        ..TileSchedule::default()
    };
    let eff_spd = spd_steps.max(1);
    let (nbag, s_spd) = nbag.def(ops::spd_tiny(spd_sched));
    let (nbag, s_gadd) = nbag.def(gated_add());
    bag = nbag;

    let v_xr = make_view(&[u64::from(r), u64::from(in_dim)], "kz_x")?;
    let v_yr = make_view(&[u64::from(r), u64::from(out_dim)], "kz_y")?;
    let v_rr = make_view(&[u64::from(r), u64::from(r)], "kz_rr")?;
    let v_in = make_view(&[u64::from(in_dim)], "kz_xm")?;
    let v_out = make_view(&[u64::from(out_dim)], "kz_ym")?;
    let v_db = make_view(&[u64::from(out_dim), u64::from(in_dim)], "kz_db")?;
    let v_dx = make_view(&[u64::from(seq), u64::from(in_dim)], "kz_dx")?;
    let inv_r = 1.0 / (r as f32);

    let vel_slot = if kacz_vel > 0.0 { kacz_v } else { None };
    let (mut b_cur, pred_slot) = if let Some(v_root) = vel_slot {
        let (nbag, s_pred) = bag.def(kacz_pred());
        bag = nbag;
        let (nb, b_pred) = b.scratch(BlockLayout::f32(), v_db, ArenaLane::Compute);
        b = nb.step(kstep(
            "kacz_pred",
            s_pred,
            vec![("m", out_dim), ("n", in_dim)],
            vec![1.0],
            vec![b_root, v_root, ctrl, gscale],
            vec![b_pred],
            true,
        ));
        (b_pred, Some(b_pred))
    } else {
        (b_root, None)
    };
    for it in 0..iters as usize {
        let ri = ridx[it % ridx.len()];
        let (nb, xs_raw) = b.scratch(BlockLayout::f32(), v_xr, ArenaLane::Compute);
        let (nb, ys_raw) = nb.scratch(BlockLayout::f32(), v_yr, ArenaLane::Compute);
        let mut nb = nb
            .step(kstep(
                "row_gather",
                s_gather,
                vec![("r", r), ("t", seq), ("n", in_dim)],
                vec![],
                vec![x_act, ri],
                vec![xs_raw],
                true,
            ))
            .step(kstep(
                "row_gather",
                s_gather,
                vec![("r", r), ("t", seq), ("n", out_dim)],
                vec![],
                vec![y_act, ri],
                vec![ys_raw],
                true,
            ));
        // Keep block 0 uncentered to identify the mean direction; deflate the
        // rank-1 mean spike on subsequent blocks when `deflate && r >= 2`.
        let (xs, ys) = if deflate && it > 0 && r >= 2 {
            let (t, xm) = nb.scratch(BlockLayout::f32(), v_in, ArenaLane::Compute);
            let (t, ym) = t.scratch(BlockLayout::f32(), v_out, ArenaLane::Compute);
            let (t, xc) = t.scratch(BlockLayout::f32(), v_xr, ArenaLane::Compute);
            let (t, yc) = t.scratch(BlockLayout::f32(), v_yr, ArenaLane::Compute);
            nb = t
                .step(kstep(
                    "col_mean",
                    s_cmean,
                    vec![("n", in_dim), ("r", r)],
                    vec![inv_r],
                    vec![xs_raw],
                    vec![xm],
                    true,
                ))
                .step(kstep(
                    "col_mean",
                    s_cmean,
                    vec![("n", out_dim), ("r", r)],
                    vec![inv_r],
                    vec![ys_raw],
                    vec![ym],
                    true,
                ))
                .step(kstep(
                    "sub_mean",
                    s_smean,
                    vec![("r", r), ("n", in_dim)],
                    vec![],
                    vec![xs_raw, xm],
                    vec![xc],
                    true,
                ))
                .step(kstep(
                    "sub_mean",
                    s_smean,
                    vec![("r", r), ("n", out_dim)],
                    vec![],
                    vec![ys_raw, ym],
                    vec![yc],
                    true,
                ));
            (xc, yc)
        } else {
            (xs_raw, ys_raw)
        };
        let (nb, u_sub) = nb.scratch(BlockLayout::f32(), v_yr, ArenaLane::Compute);
        let (nb, res) = nb.scratch(BlockLayout::f32(), v_yr, ArenaLane::Compute);
        let (nb, grr) = nb.scratch(BlockLayout::f32(), v_rr, ArenaLane::Compute);
        let (nb, qrr) = nb.scratch(BlockLayout::f32(), v_rr, ArenaLane::Compute);
        let (nb, kinv) = nb.scratch(BlockLayout::f32(), v_rr, ArenaLane::Compute);
        let (nb, db) = nb.scratch(BlockLayout::f32(), v_db, ArenaLane::Compute);
        let (nb, nbag) = emit_gemm(
            nb, bag, casts, gsched, gemm_dt, false, true, 1.0, 1, r, out_dim, in_dim, xs, b_cur,
            u_sub,
        )?;
        // Keep the tiny `[r, r]` Gram matrix `grr` and ill-conditioned solve
        // `kinv @ res` in FP32 so `ridge <= 1e-4` does not amplify BF16
        // truncation noise (<0.1% of forward FLOPs).
        let (nb, nbag) = emit_gemm(
            nb, nbag, casts, gsched, None, false, true, 1.0, 1, r, r, in_dim, xs, xs, grr,
        )?;
        let nb = nb
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", r), ("n", out_dim)],
                vec![1.0, -1.0, 0.0],
                vec![ys, u_sub],
                vec![res],
                true,
            ))
            .step(kstep(
                "spd_tiny",
                s_spd,
                vec![("batch", 1), ("dim", r), ("steps", eff_spd)],
                vec![ridge, 1.0e-4],
                vec![grr],
                vec![qrr, kinv],
                true,
            ));
        let (nb, nbag, z_rn) = gemm_bf(
            nb, nbag, casts, gsched, None, false, false, r, out_dim, r, kinv, res, v_yr,
        )?;
        let (nb, nbag) = emit_gemm(
            nb, nbag, casts, gsched, gemm_dt, true, false, 1.0, 1, out_dim, in_dim, r, z_rn, xs, db,
        )?;
        let (nb, b_next) = if vel_slot.is_some() {
            let (nb, bn) = nb.scratch(BlockLayout::f32(), v_db, ArenaLane::Compute);
            let nb = nb.step(kstep(
                "axpby",
                s_ax,
                vec![("m", out_dim), ("n", in_dim)],
                vec![1.0, 1.0, 0.0],
                vec![b_cur, db],
                vec![bn],
                true,
            ));
            (nb, bn)
        } else {
            let (nb, bn) = nb.linear(b_cur)?;
            let nb = nb.step(kstep(
                "gated_add",
                s_gadd,
                vec![("m", out_dim), ("n", in_dim)],
                vec![],
                vec![b_cur, db, gscale],
                vec![bn],
                true,
            ));
            (nb, bn)
        };
        b = nb;
        bag = nbag;
        b_cur = b_next;
    }
    if let (Some(v_root), Some(b_pred)) = (vel_slot, pred_slot) {
        let (nbag, s_vupd) = bag.def(kacz_vupd());
        bag = nbag;
        // Exact Lean-verified per-layer gain `kappa = kacz_vel * gamma`
        // strictly inside the sharp stochastic stability region
        // `0 < kappa < 2*gamma / (2 - gamma)`
        // (`BauxResearch.Bench.Theorems.KaczVel`).
        let gamma = ((iters.saturating_mul(r)) as f32 / (in_dim.max(1) as f32)).clamp(1.0e-3, 1.0);
        let k_max = 0.95 * (2.0 * gamma) / (2.0 - gamma);
        let kappa = (kacz_vel * gamma).clamp(0.0, k_max);
        let (nb, b_commit) = b.linear(b_root)?;
        let (nb, v_commit) = nb.linear(v_root)?;
        b = nb.step(kstep(
            "kacz_vupd",
            s_vupd,
            vec![("m", out_dim), ("n", in_dim)],
            vec![kappa],
            vec![b_root, v_root, b_pred, b_cur, ctrl, gscale],
            vec![b_commit, v_commit],
            true,
        ));
        b_cur = b_commit;
    }
    let (nb, dx) = b.scratch(BlockLayout::f32(), v_dx, ArenaLane::Compute);
    let (nb, bag) = emit_gemm(
        nb, bag, casts, gsched, gemm_dt, false, false, 1.0, 1, seq, in_dim, out_dim, dy, b_cur, dx,
    )?;
    Ok((nb, bag, dx))
}

/// Parallel 2-stage Frobenius normalization over `[rows, cols]`: reduces each
/// row across `rows` parallel CTAs (`row_ssq`), sums the short `rows`-element
/// vector (`vec_sum`), and scales in a 2D parallel `Map` (`mat_rnorm`).
fn emit_rnorm(
    b: PlanBuilder,
    bag: SpecBag,
    rows: u32,
    cols: u32,
    eps: f32,
    src: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (bag, s_rssq) = bag.def(row_ssq());
    let (bag, s_vsum) = bag.def(vec_sum());
    let (bag, s_rn) = bag.def(mat_rnorm());
    let vr = make_view(&[u64::from(rows)], "rn_r")?;
    let v1 = make_view(&[1], "rn_1")?;
    let vw = make_view(&[u64::from(rows), u64::from(cols)], "rn_w")?;
    let (nb, rsq) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
    let (nb, ssq) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
    let (nb, dst) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
    let nb = nb
        .step(kstep(
            "row_ssq",
            s_rssq,
            vec![("m", rows), ("n", cols)],
            vec![],
            vec![src],
            vec![rsq],
            true,
        ))
        .step(kstep(
            "vec_sum",
            s_vsum,
            vec![("n", rows)],
            vec![1.0],
            vec![rsq],
            vec![ssq],
            true,
        ))
        .step(kstep(
            "mat_rnorm",
            s_rn,
            vec![("m", rows), ("n", cols)],
            vec![eps],
            vec![src, ssq],
            vec![dst],
            true,
        ));
    Ok((nb, bag, dst))
}

/// Adaptive-scale Frobenius normalization over `[rows, cols]` (`AdaNs`):
/// divides `src` by `max(ada_c[0], max(||src||_F, eps))`.
fn emit_anorm(
    b: PlanBuilder,
    bag: SpecBag,
    rows: u32,
    cols: u32,
    eps: f32,
    src: ValId,
    ada_c: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (bag, s_rssq) = bag.def(row_ssq());
    let (bag, s_vsum) = bag.def(vec_sum());
    let (bag, s_an) = bag.def(mat_anorm());
    let vr = make_view(&[u64::from(rows)], "an_r")?;
    let v1 = make_view(&[1], "an_1")?;
    let vw = make_view(&[u64::from(rows), u64::from(cols)], "an_w")?;
    let (nb, rsq) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
    let (nb, ssq) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
    let (nb, dst) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
    let nb = nb
        .step(kstep(
            "row_ssq",
            s_rssq,
            vec![("m", rows), ("n", cols)],
            vec![],
            vec![src],
            vec![rsq],
            true,
        ))
        .step(kstep(
            "vec_sum",
            s_vsum,
            vec![("n", rows)],
            vec![1.0],
            vec![rsq],
            vec![ssq],
            true,
        ))
        .step(kstep(
            "mat_anorm",
            s_an,
            vec![("m", rows), ("n", cols)],
            vec![eps],
            vec![src, ssq, ada_c],
            vec![dst],
            true,
        ));
    Ok((nb, bag, dst))
}

fn axpby_pol(dt: DType) -> KernelSpec {
    let mut s = ops::axpby();
    s.name = if dt == DType::Bf16 {
        "axpby_pol_bf"
    } else {
        "axpby_pol_h16"
    };
    s.bufs[0].dtype = dt;
    s.bufs[2].dtype = dt;
    s
}

#[allow(clippy::too_many_arguments)]
fn emit_polar(
    b: PlanBuilder,
    bag: SpecBag,
    casts: &mut CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    polar_steps: u32,
    rows: u32,
    cols: u32,
    src: ValId,
    ada_c: Option<ValId>,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (bag, s_ax) = bag.def(ops::axpby());
    let vw = make_view(&[u64::from(rows), u64::from(cols)], "pol_w")?;
    let small = rows.min(cols);
    let vss = make_view(&[u64::from(small), u64::from(small)], "pol_a")?;
    let (mut b, mut bag, mut cur) = if let Some(c_slot) = ada_c {
        emit_anorm(b, bag, rows, cols, MEQ_FLOOR, src, c_slot)?
    } else {
        emit_rnorm(b, bag, rows, cols, MEQ_FLOOR, src)?
    };
    let wide = rows <= cols;
    let pol_dt = low_gemm(gemm_dt, small, small, small, 1.0);
    let s_axp = if let Some(dt) = pol_dt {
        let (nbag, idx) = bag.def(axpby_pol(dt));
        bag = nbag;
        Some((dt, idx))
    } else {
        None
    };
    let steps = (polar_steps as usize).clamp(1, POLAR.len());
    let polys: Vec<_> = if steps == POLAR.len() {
        POLAR.to_vec()
    } else {
        vec![MUON_NS; steps]
    };
    for (pidx, poly) in polys.into_iter().enumerate() {
        let (nb, nbag, a) = if s_axp.is_some() {
            if wide {
                gemm_bf(
                    b, bag, casts, gsched, gemm_dt, false, true, rows, rows, cols, cur, cur, vss,
                )?
            } else {
                gemm_bf(
                    b, bag, casts, gsched, gemm_dt, true, false, cols, cols, rows, cur, cur, vss,
                )?
            }
        } else {
            let (nb, a) = b.scratch(BlockLayout::f32(), vss, ArenaLane::Compute);
            let (nb, nbag) = if wide {
                emit_gemm(
                    nb, bag, casts, gsched, gemm_dt, false, true, 1.0, 1, rows, rows, cols, cur,
                    cur, a,
                )?
            } else {
                emit_gemm(
                    nb, bag, casts, gsched, gemm_dt, true, false, 1.0, 1, cols, cols, rows, cur,
                    cur, a,
                )?
            };
            (nb, nbag, a)
        };
        let (nb, a2) = nb.scratch(BlockLayout::f32(), vss, ArenaLane::Compute);
        let (nb, nbag) = emit_gemm(
            nb, nbag, casts, gsched, gemm_dt, false, false, 1.0, 1, small, small, small, a, a, a2,
        )?;
        let (nb, pmat) = if let Some((dt, s_pol)) = s_axp {
            let (nb, pm) = nb.scratch(BlockLayout::f16(), vss, ArenaLane::Compute);
            let nm = nbag.items[s_pol].0.name;
            let nb = nb.step(kstep(
                nm,
                s_pol,
                vec![("m", small), ("n", small)],
                vec![poly.b, poly.c, poly.a],
                vec![a, a2],
                vec![pm],
                true,
            ));
            casts.insert((pm, dt, false), pm);
            (nb, pm)
        } else {
            let (nb, pm) = nb.scratch(BlockLayout::f32(), vss, ArenaLane::Compute);
            let nb = nb.step(kstep(
                "axpby",
                s_ax,
                vec![("m", small), ("n", small)],
                vec![poly.b, poly.c, poly.a],
                vec![a, a2],
                vec![pm],
                true,
            ));
            (nb, pm)
        };
        let last = pidx + 1 == steps;
        let (nb, nbag, nxt) = if last {
            let (nb, nxt) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            let (nb, nbag) = if wide {
                emit_gemm(
                    nb, nbag, casts, gsched, gemm_dt, false, false, 1.0, 1, rows, cols, rows, pmat,
                    cur, nxt,
                )?
            } else {
                emit_gemm(
                    nb, nbag, casts, gsched, gemm_dt, false, false, 1.0, 1, rows, cols, cols, cur,
                    pmat, nxt,
                )?
            };
            (nb, nbag, nxt)
        } else if wide {
            gemm_bf(
                nb, nbag, casts, gsched, gemm_dt, false, false, rows, cols, rows, pmat, cur, vw,
            )?
        } else {
            gemm_bf(
                nb, nbag, casts, gsched, gemm_dt, false, false, rows, cols, cols, cur, pmat, vw,
            )?
        };
        b = nb;
        bag = nbag;
        cur = nxt;
    }
    Ok((b, bag, cur))
}

fn spike_work(
    ctx: &mut IrCtx,
    rows: u32,
    dim: u32,
    rank: u32,
    cols_apply: u32,
) -> Result<(IrBuf, [IrBuf; 15]), String> {
    let v_tr = make_view(&[u64::from(rows), u64::from(rank)], "sw_tr")?;
    let v_dr = make_view(&[u64::from(dim), u64::from(rank)], "sw_dr")?;
    let v_rr = make_view(&[u64::from(rank), u64::from(rank)], "sw_rr")?;
    let v_rn = make_view(&[u64::from(cols_apply), u64::from(rank)], "sw_rn")?;
    let v_dn = make_view(&[u64::from(dim), u64::from(cols_apply)], "sw_dn")?;
    let v_r = make_view(&[u64::from(rank)], "sw_r")?;
    let v_1 = make_view(&[1], "sw_1")?;
    let un = ir_scratch(ctx, v_1)?;
    let views = [
        v_tr, v_dr, v_dr, v_dr, v_rr, v_rr, v_rn, v_rn, v_dn, v_rr, v_rr, v_rr, v_rr, v_r, v_1,
    ];
    let mut bufs = [un; 15];
    for (slot, vw) in bufs.iter_mut().zip(views) {
        *slot = ir_scratch(ctx, vw)?;
    }
    Ok((un, bufs))
}

fn scratch_refs(bufs: &[IrBuf; 15]) -> SpikeScratchRefs<'_, IrBuf> {
    SpikeScratchRefs {
        proj_tr: &bufs[0],
        y_dr: &bufs[1],
        uc_dr: &bufs[2],
        z_dr: &bufs[3],
        g_rr: &bufs[4],
        c_lam: &bufs[5],
        tmp_rn: &bufs[6],
        tmp_rn2: &bufs[7],
        tmp_dn: &bufs[8],
        spd_r: SpdScratchRefs {
            s_mat: &bufs[9],
            tmp: &bufs[10],
            a_mat: &bufs[11],
            m_mat: &bufs[12],
            row_stats: &bufs[13],
            mat_stats: &bufs[14],
        },
    }
}

fn commit_gate(
    b: PlanBuilder,
    s_gcopy: usize,
    old: ValId,
    cand: ValId,
    gscale: ValId,
    rr: u32,
    cc: u32,
) -> Result<(PlanBuilder, ValId), String> {
    let (nb, nxt) = b.linear(old)?;
    let nb = nb.step(kstep(
        "gated_copy",
        s_gcopy,
        vec![("m", rr), ("n", cc)],
        vec![],
        vec![cand, old, gscale],
        vec![nxt],
        true,
    ));
    Ok((nb, nxt))
}

#[allow(clippy::too_many_arguments)]
fn warm_spike(
    b: PlanBuilder,
    bag: SpecBag,
    casts: CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    sp: SpikeSlots,
    x_act: ValId,
    rows: u32,
    beta: f32,
    ridge: f32,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag, CastCache, ValId, ValId, ValId, ValId), String> {
    let mut ctx = ir_ctx(b, bag, casts);
    let v_dr = make_view(&[u64::from(sp.dim), u64::from(sp.rank)], "sp_u")?;
    let v_rr = make_view(&[u64::from(sp.rank), u64::from(sp.rank)], "sp_r")?;
    let v_1 = make_view(&[1], "sp_tau")?;
    let v_x = make_view(&[u64::from(rows), u64::from(sp.dim)], "sp_x")?;
    let u_b = ir_bind(&mut ctx, sp.u_mat, v_dr);
    let c_b = ir_bind(&mut ctx, sp.c_mat, v_rr);
    let m_b = ir_bind(&mut ctx, sp.m_mat, v_rr);
    let qo_b = ir_bind(&mut ctx, sp.q_orth, v_rr);
    let qc_b = ir_bind(&mut ctx, sp.q_core, v_rr);
    let pi_b = ir_bind(&mut ctx, sp.p_core_inv, v_rr);
    let tau_b = ir_bind(&mut ctx, sp.tau_stats, v_1);
    let x_b = ir_bind(&mut ctx, x_act, v_x);

    let (_un, bufs) = spike_work(&mut ctx, rows, sp.dim, sp.rank, 1)?;
    let st_refs = SpikeStateRefs {
        u_mat: &u_b,
        c_mat: &c_b,
        m_mat: &m_b,
        q_orth: &qo_b,
        q_core: &qc_b,
        p_core_inv: &pi_b,
        tau_stats: &tau_b,
    };
    let work_refs = scratch_refs(&bufs);
    let exec = IrExec {
        sched: gsched,
        gemm_dt,
    };
    let _ = spike_warm(
        &exec,
        &mut ctx,
        &st_refs,
        &work_refs,
        &x_b,
        sp.dim,
        sp.rank,
        rows,
        beta,
        -ridge.clamp(1.0e-4, 0.1),
        [true, true, true],
    )?;

    let u_cand = ir_read(&ctx, &u_b);
    let c_cand = ir_read(&ctx, &c_b);
    let m_cand = ir_read(&ctx, &m_b);
    let qo_cand = ir_read(&ctx, &qo_b);
    let qc_cand = ir_read(&ctx, &qc_b);
    let pi_cand = ir_read(&ctx, &pi_b);
    let tau_cand = ir_read(&ctx, &tau_b);

    let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
    let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
    let (bag, s_gcopy) = bag.def(gated_copy());
    let (b, u1) = commit_gate(b, s_gcopy, sp.u_mat, u_cand, gscale, sp.dim, sp.rank)?;
    let (b, _) = commit_gate(b, s_gcopy, sp.c_mat, c_cand, gscale, sp.rank, sp.rank)?;
    let (b, m1) = commit_gate(b, s_gcopy, sp.m_mat, m_cand, gscale, sp.rank, sp.rank)?;
    let (b, _) = commit_gate(b, s_gcopy, sp.q_orth, qo_cand, gscale, sp.rank, sp.rank)?;
    let (b, qc1) = commit_gate(b, s_gcopy, sp.q_core, qc_cand, gscale, sp.rank, sp.rank)?;
    let (b, _) = commit_gate(b, s_gcopy, sp.p_core_inv, pi_cand, gscale, sp.rank, sp.rank)?;
    let (b, tau1) = commit_gate(b, s_gcopy, sp.tau_stats, tau_cand, gscale, 1, 1)?;
    Ok((b, bag, ctx.casts, u1, m1, qc1, tau1))
}

fn emit_halfcore(
    b: PlanBuilder,
    bag: SpecBag,
    rank: u32,
    q_core: ValId,
    tau_stats: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (bag, s_fh) = bag.def(ops::ftu_half());
    let vr = make_view(&[u64::from(rank), u64::from(rank)], "fh_m")?;
    let (nb, m_half) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
    let nb = nb.step(kstep(
        "ftu_half",
        s_fh,
        vec![("m", rank), ("n", rank)],
        vec![],
        vec![q_core, tau_stats],
        vec![m_half],
        true,
    ));
    Ok((nb, bag, m_half))
}

/// Ultra-fast zero-inversion RMT Relativistic Polar (`SublinearRmt.lean`,
/// `[DLNR25]`, `[LPJ+24]`, `[CEMT25]`):
/// - `0` `O(d^3)` Newton--Schulz GEMMs (`3` thin `k x m x n` GEMMs = `6 k m n`
///   FLOPs)
/// - `0` `d x d` covariance matrices, `0` `k x k` matrix inversions, `0`
///   28-kernel loops
/// - Exact per-spike relativistic polar `(1 / sqrt(sigma_r^2 + s^2))` + smooth
///   bulk
/// - 3-step `Q <- Q (1.5 I_k - 0.5 Q^T Q)` thin subspace tracking
///   (`SublinearRmt.track_bound`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rmt_polar(
    b: PlanBuilder,
    items: Vec<(KernelSpec, TileSchedule)>,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    rmt: RmtSlots,
    pre: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, Vec<(KernelSpec, TileSchedule)>, ValId), String> {
    let mut bag = SpecBag { items };
    let mut casts = CastCache::new();
    let k = rmt.rank;
    let batch = rmt.batch;
    let bm = batch.checked_mul(m).ok_or("RMT stacked rows overflow")?;
    let bk = batch.checked_mul(k).ok_or("RMT stacked rank overflow")?;
    let mn = m.checked_mul(n).ok_or("RMT matrix size overflow")?;
    let mk = m.checked_mul(k).ok_or("RMT basis size overflow")?;
    let kk = k * k;
    let d = m.min(n).max(1);
    let inv_d = 1.0 / (d as f32);
    let inv_bulk = if d > k { 1.0 / ((d - k) as f32) } else { 0.0 };

    let (nbag, s_vsum) = bag.def(super::lower_mhc::block_sum());
    let (nbag, s_rssq) = nbag.def(row_ssq());
    let (nbag, s_shift) = nbag.def(rmt_shift());
    let (nbag, s_kdiff) = nbag.def(rmt_kdiff());
    let (nbag, s_fuse) = nbag.def(rmt_fuse());
    let (nbag, s_qgate) = nbag.def(rmt_qgate());
    let (nbag, s_spd) = nbag.def(ops::spd_tiny(gsched));
    bag = nbag;

    let vm = make_view(&[u64::from(bm)], "rp_m")?;
    let vk = make_view(&[u64::from(bk)], "rp_k")?;
    let v1 = make_view(&[u64::from(batch)], "rp_1")?;
    let vmn = make_view(&[u64::from(bm), u64::from(n)], "rp_mn")?;
    let vkn = make_view(&[u64::from(bk), u64::from(n)], "rp_kn")?;
    let vmk = make_view(&[u64::from(bm), u64::from(k)], "rp_mk")?;
    let vkk = make_view(&[u64::from(bk), u64::from(k)], "rp_kk")?;

    // 1. Scale-invariant Frobenius normalization ||N_hat||_F = 1.
    let (nb, norm_specs, n_mat) = super::lower_mhc::emit_frob(
        b,
        super::lower_mhc::SpecSet { items: bag.items },
        batch,
        m,
        n,
        MEQ_FLOOR,
        pre,
    )?;
    let bag = SpecBag {
        items: norm_specs.items,
    };

    // 2. Thin spike projection C = Q^T N_hat (`2 k m n` FLOPs) and tiny `k x k`
    //    Gram matrix `G_c = C C^T` (`2 k^2 n`).
    let (nb, c_raw) = nb.scratch(BlockLayout::f32(), vkn.clone(), ArenaLane::Compute);
    let (nb, bag) = emit_gemm(
        nb, bag, &mut casts, gsched, gemm_dt, true, false, 1.0, batch, k, n, m, rmt.q_mat, n_mat,
        c_raw,
    )?;
    let (nb, c_rsq) = nb.scratch(BlockLayout::f32(), vk, ArenaLane::Compute);
    let (nb, csq) = nb.scratch(BlockLayout::f32(), v1.clone(), ArenaLane::Compute);
    let nb = nb
        .step(kstep(
            "row_ssq",
            s_rssq,
            vec![("m", bk), ("n", n)],
            vec![],
            vec![c_raw],
            vec![c_rsq],
            true,
        ))
        .step(kstep(
            "block_sum",
            s_vsum,
            vec![("m", batch), ("n", k)],
            vec![],
            vec![c_rsq],
            vec![csq],
            true,
        ));

    // 3. Exact rotation-invariant relativistic polar on `span(Q)`: `S_half = (C C^T
    //    + s^2 I_k)^{-1/2}` via single-CTA `spd_tiny` (`O(k^3)`, zero matrix
    //    inversion), `K_diff = S_half - (1 / s_eff) I_k`, `U = (1 / s_eff) N_hat +
    //    Q (K_diff C)` (`SublinearRmt.rel_ball`).
    let (nb, g_c) = nb.scratch(BlockLayout::f32(), vkk.clone(), ArenaLane::Compute);
    let (nb, bag) = emit_gemm(
        nb, bag, &mut casts, gsched, None, false, true, 1.0, batch, k, k, n, c_raw, c_raw, g_c,
    )?;
    let (nb, g_cs) = nb.scratch(BlockLayout::f32(), vkk.clone(), ArenaLane::Compute);
    let (nb, s_half) = nb.scratch(BlockLayout::f32(), vkk.clone(), ArenaLane::Compute);
    let (nb, s_inv) = nb.scratch(BlockLayout::f32(), vkk.clone(), ArenaLane::Compute);
    let (nb, k_diff) = nb.scratch(BlockLayout::f32(), vkk.clone(), ArenaLane::Compute);
    let nb = nb
        .step(kstep(
            "rmt_shift",
            s_shift,
            vec![("batch", batch), ("kk", kk)],
            vec![inv_d],
            vec![g_c, rmt.eye],
            vec![g_cs],
            true,
        ))
        .step(kstep(
            "spd_tiny",
            s_spd,
            vec![("batch", batch), ("dim", k), ("steps", 12)],
            vec![1.0e-6, 1.0e-6],
            vec![g_cs],
            vec![s_half, s_inv],
            true,
        ))
        .step(kstep(
            "rmt_kdiff",
            s_kdiff,
            vec![("batch", batch), ("kk", kk)],
            vec![inv_d, inv_bulk],
            vec![s_half, csq, rmt.eye],
            vec![k_diff],
            true,
        ));
    let (nb, c_diff) = nb.scratch(BlockLayout::f32(), vkn, ArenaLane::Compute);
    let (nb, bag) = emit_gemm(
        nb, bag, &mut casts, gsched, None, false, false, 1.0, batch, k, n, k, k_diff, c_raw, c_diff,
    )?;
    let (nb, q_cdiff) = nb.scratch(BlockLayout::f32(), vmn.clone(), ArenaLane::Compute);
    let (nb, bag) = emit_gemm(
        nb, bag, &mut casts, gsched, gemm_dt, false, false, 1.0, batch, m, n, k, rmt.q_mat, c_diff,
        q_cdiff,
    )?;
    let (nb, u_out) = nb.scratch(BlockLayout::f32(), vmn, ArenaLane::Compute);
    let nb = nb.step(kstep(
        "rmt_fuse",
        s_fuse,
        vec![("m", batch), ("n", mn)],
        vec![inv_d, inv_bulk],
        vec![n_mat, q_cdiff, csq],
        vec![u_out],
        true,
    ));

    // 4. 1-step online subspace tracking `Q_next = Q_raw (Q_raw^T Q_raw)^{-1/2}`
    //    via single-CTA `spd_tiny` (`2 k m n` FLOPs, zero matrix inversion).
    let (nb, q_raw) = nb.scratch(BlockLayout::f32(), vmk.clone(), ArenaLane::Compute);
    let (nb, bag) = emit_gemm(
        nb, bag, &mut casts, gsched, gemm_dt, false, true, 1.0, batch, m, k, n, n_mat, c_raw, q_raw,
    )?;
    let (nb, q_rsq) = nb.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
    let (nb, q_ssq) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
    let nb = nb
        .step(kstep(
            "row_ssq",
            s_rssq,
            vec![("m", bm), ("n", k)],
            vec![],
            vec![q_raw],
            vec![q_rsq],
            true,
        ))
        .step(kstep(
            "block_sum",
            s_vsum,
            vec![("m", batch), ("n", m)],
            vec![],
            vec![q_rsq],
            vec![q_ssq],
            true,
        ));
    let (nb, g_q) = nb.scratch(BlockLayout::f32(), vkk.clone(), ArenaLane::Compute);
    let (nb, bag) = emit_gemm(
        nb, bag, &mut casts, gsched, None, true, false, 1.0, batch, k, k, m, q_raw, q_raw, g_q,
    )?;
    let (nb, sq_half) = nb.scratch(BlockLayout::f32(), vkk.clone(), ArenaLane::Compute);
    let (nb, sq_inv) = nb.scratch(BlockLayout::f32(), vkk, ArenaLane::Compute);
    let nb = nb.step(kstep(
        "spd_tiny",
        s_spd,
        vec![("batch", batch), ("dim", k), ("steps", 12)],
        vec![1.0e-5, 1.0e-6],
        vec![g_q],
        vec![sq_half, sq_inv],
        true,
    ));
    let (nb, q_cur) = nb.scratch(BlockLayout::f32(), vmk, ArenaLane::Compute);
    let (nb, bag) = emit_gemm(
        nb, bag, &mut casts, gsched, None, false, false, 1.0, batch, m, k, k, q_raw, sq_half, q_cur,
    )?;
    let (nb, q_next) = nb.linear(rmt.q_mat)?;
    let nb = nb.step(kstep(
        "rmt_qgate",
        s_qgate,
        vec![("m", batch), ("k", mk)],
        vec![],
        vec![rmt.q_mat, q_cur, q_ssq, gscale],
        vec![q_next],
        true,
    ));
    Ok((nb, bag.items, u_out))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spike_pull(
    b: PlanBuilder,
    items: Vec<(KernelSpec, TileSchedule)>,
    sched: TileSchedule,
    m: u32,
    n: u32,
    seq: u32,
    sp_l: SpikeSlots,
    sp_r: Option<SpikeSlots>,
    x_act: ValId,
    dy: ValId,
    upd0: ValId,
    beta: f32,
    ridge: f32,
    gscale: ValId,
) -> Result<(PlanBuilder, Vec<(KernelSpec, TileSchedule)>, ValId), String> {
    let bag = SpecBag { items };
    let casts = CastCache::new();
    let (nb, bag, next_casts, ul, _, qcl, tl) = warm_spike(
        b, bag, casts, sched, None, sp_l, x_act, seq, beta, ridge, gscale,
    )?;
    let (nb, bag, mhl) = emit_halfcore(nb, bag, sp_l.rank, qcl, tl)?;
    let left = Some((ul, mhl, sp_l.rank));
    let (nb, bag, next_casts, right) = if let Some(sr) = sp_r {
        let (nb, bag, nc, ur, _, qcr, tr) = warm_spike(
            nb, bag, next_casts, sched, None, sr, dy, seq, beta, ridge, gscale,
        )?;
        let (nb, bag, mhr) = emit_halfcore(nb, bag, sr.rank, qcr, tr)?;
        (nb, bag, nc, Some((ur, mhr, sr.rank)))
    } else {
        (nb, bag, next_casts, None)
    };
    let (nb, bag, mut casts, pre) =
        apply_half(nb, bag, next_casts, sched, None, m, n, left, right, upd0)?;
    let (nb, bag, pol) = emit_polar(nb, bag, &mut casts, sched, None, 5, m, n, pre, None)?;
    let (nb, bag, _casts, pulled) =
        apply_half(nb, bag, casts, sched, None, m, n, left, right, pol)?;
    let (nb, bag, unit) = emit_rnorm(nb, bag, m, n, MEQ_FLOOR, pulled)?;
    Ok((nb, bag.items, unit))
}

#[allow(clippy::too_many_arguments)]
fn apply_half(
    b: PlanBuilder,
    bag: SpecBag,
    casts: CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    left: Option<(ValId, ValId, u32)>,
    right: Option<(ValId, ValId, u32)>,
    inp: ValId,
) -> Result<(PlanBuilder, SpecBag, CastCache, ValId), String> {
    let mut ctx = ir_ctx(b, bag, casts);
    let v_mn = make_view(&[u64::from(m), u64::from(n)], "ah_mn")?;
    let mut cur = ir_bind(&mut ctx, inp, v_mn);
    let exec = IrExec {
        sched: gsched,
        gemm_dt,
    };
    if let Some((ul, mhl, rl)) = left {
        let v_ul = make_view(&[u64::from(m), u64::from(rl)], "ah_ul")?;
        let v_ml = make_view(&[u64::from(rl), u64::from(rl)], "ah_ml")?;
        let ul_b = ir_bind(&mut ctx, ul, v_ul);
        let ml_b = ir_bind(&mut ctx, mhl, v_ml);
        let out = ir_scratch(&mut ctx, v_mn)?;
        let (_un_l, bufs_l) = spike_work(&mut ctx, 1, m, rl, n)?;
        let work_l = scratch_refs(&bufs_l);
        half_left(&exec, &mut ctx, &ul_b, &ml_b, &work_l, &cur, &out, m, rl, n)?;
        cur = out;
    }
    if let Some((ur, mhr, rr)) = right {
        let v_ur = make_view(&[u64::from(n), u64::from(rr)], "ah_ur")?;
        let v_mr = make_view(&[u64::from(rr), u64::from(rr)], "ah_mr")?;
        let ur_b = ir_bind(&mut ctx, ur, v_ur);
        let mr_b = ir_bind(&mut ctx, mhr, v_mr);
        let out = ir_scratch(&mut ctx, v_mn)?;
        let (_un_r, bufs_r) = spike_work(&mut ctx, 1, n, rr, m)?;
        let work_r = scratch_refs(&bufs_r);
        half_right(&exec, &mut ctx, &ur_b, &mr_b, &work_r, &cur, &out, m, n, rr)?;
        cur = out;
    }
    let out_val = ir_read(&ctx, &cur);
    let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
    let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
    Ok((b, bag, ctx.casts, out_val))
}

#[allow(clippy::too_many_arguments)]
fn kron_pre(
    b: PlanBuilder,
    bag: SpecBag,
    casts: CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    sp_l: SpikeSlots,
    sp_r: SpikeSlots,
    seq: u32,
    x_act: ValId,
    dy: ValId,
    upd: ValId,
    beta: f32,
    ridge: f32,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag, CastCache, ValId), String> {
    let (m, n) = (sp_l.dim, sp_r.dim);
    let (b, bag, casts, ul, ml, _, tl) = warm_spike(
        b, bag, casts, gsched, gemm_dt, sp_l, x_act, seq, beta, ridge, gscale,
    )?;
    let (b, bag, casts, ur, mr, _, tr) = warm_spike(
        b, bag, casts, gsched, gemm_dt, sp_r, dy, seq, beta, ridge, gscale,
    )?;

    let mut ctx = ir_ctx(b, bag, casts);
    let v_mn = make_view(&[u64::from(m), u64::from(n)], "kp_mn")?;
    let v_ul = make_view(&[u64::from(m), u64::from(sp_l.rank)], "kp_ul")?;
    let v_ur = make_view(&[u64::from(n), u64::from(sp_r.rank)], "kp_ur")?;
    let v_ml = make_view(&[u64::from(sp_l.rank), u64::from(sp_l.rank)], "kp_ml")?;
    let v_mr = make_view(&[u64::from(sp_r.rank), u64::from(sp_r.rank)], "kp_mr")?;
    let v_1 = make_view(&[1], "kp_1")?;
    let ul_b = ir_bind(&mut ctx, ul, v_ul);
    let ml_b = ir_bind(&mut ctx, ml, v_ml);
    let tl_b = ir_bind(&mut ctx, tl, v_1);
    let ur_b = ir_bind(&mut ctx, ur, v_ur);
    let mr_b = ir_bind(&mut ctx, mr, v_mr);
    let tr_b = ir_bind(&mut ctx, tr, v_1);
    let upd_b = ir_bind(&mut ctx, upd, v_mn);
    let left_out = ir_scratch(&mut ctx, v_mn)?;
    let right_out = ir_scratch(&mut ctx, v_mn)?;

    let (_un_l, bufs_l) = spike_work(&mut ctx, 1, m, sp_l.rank, n)?;
    let work_l = scratch_refs(&bufs_l);
    let (_un_r, bufs_r) = spike_work(&mut ctx, 1, n, sp_r.rank, m)?;
    let work_r = scratch_refs(&bufs_r);
    let exec = IrExec {
        sched: gsched,
        gemm_dt,
    };
    spike_apply(
        &exec, &mut ctx, &ul_b, &ml_b, &tl_b, &work_l, &upd_b, &left_out, m, sp_l.rank, n,
    )?;
    spike_right(
        &exec, &mut ctx, &ur_b, &mr_b, &tr_b, &work_r, &left_out, &right_out, m, n, sp_r.rank,
    )?;
    let out_val = ir_read(&ctx, &right_out);
    let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
    let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
    Ok((b, bag, ctx.casts, out_val))
}

/// Lowers `TiedAlias` clipped-row LMO (`tied_tau` + 3x `(tied_clip, tied_free)`
/// + `tied_step`) on `[v, d]` momentum `b_emb` into persistent `embed0`.
#[allow(clippy::too_many_arguments)]
fn emit_tied(
    mut b: PlanBuilder,
    bag: SpecBag,
    v: u32,
    d: u32,
    embed0: ValId,
    b_emb: ValId,
    cap: f32,
    ridge: f32,
    decay: f32,
    ctrl: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag), String> {
    let (bag, s_tau) = bag.def(tied_tau());
    let (bag, s_clip) = bag.def(tied_clip());
    let (bag, s_free) = bag.def(tied_free());
    let (bag, s_step) = bag.def(tied_step());
    let vv = make_view(&[u64::from(v)], "ta_v")?;
    let (nb, ssq) = b.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
    let (nb, mut tau_cur) = nb.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
    b = nb.step(kstep(
        "tied_tau",
        s_tau,
        vec![("m", v), ("n", d)],
        vec![ridge],
        vec![b_emb],
        vec![ssq, tau_cur],
        true,
    ));
    for _ in 0..3 {
        let (nb, cnt) = b.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
        let (nb, fssq) = nb.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
        let (nb, tau_nxt) = nb.scratch(BlockLayout::f32(), vv, ArenaLane::Compute);
        b = nb
            .step(kstep(
                "tied_clip",
                s_clip,
                vec![("m", v), ("n", d)],
                vec![cap],
                vec![b_emb, tau_cur],
                vec![cnt],
                true,
            ))
            .step(kstep(
                "tied_free",
                s_free,
                vec![("m", v), ("n", d)],
                vec![cap],
                vec![b_emb, tau_cur, cnt],
                vec![fssq, tau_nxt],
                true,
            ));
        tau_cur = tau_nxt;
    }
    let (nb, embed1) = b.linear(embed0)?;
    b = nb.step(kstep(
        "tied_step",
        s_step,
        vec![("m", v), ("n", d)],
        vec![cap, CTRL_ELR as f32, decay],
        vec![embed0, b_emb, tau_cur, ctrl, gscale],
        vec![embed1],
        true,
    ));
    Ok((b, bag))
}

/// Metric-geodesic tangent-space projection (`MetricGS`): removes the exact
/// `M`-radial component `<upd, w>_M / ||w||_M^2 * w` using the Grothendieck--
/// MND metric when `mnd_state` is present, or Euclidean (`[GLH26]` `MuonGS`)
/// otherwise.
#[allow(clippy::too_many_arguments)]
fn emit_mgs(
    b: PlanBuilder,
    bag: SpecBag,
    rows: u32,
    cols: u32,
    w: ValId,
    upd: ValId,
    mnd_state: Option<(ValId, ValId, ValId, ValId)>,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (bag, s_vs) = bag.def(vec_sum());
    let (bag, s_proj) = bag.def(gs_proj());
    let vr = make_view(&[u64::from(rows)], "mgs_r")?;
    let v1 = make_view(&[1], "mgs_1")?;
    let vw = make_view(&[u64::from(rows), u64::from(cols)], "mgs_w")?;
    let (nb, rdot) = b.scratch(BlockLayout::f32(), vr.clone(), ArenaLane::Compute);
    let (nb, rnrm) = nb.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
    let (nb, num) = nb.scratch(BlockLayout::f32(), v1.clone(), ArenaLane::Compute);
    let (nb, den) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
    let (nb, dst) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
    let (nb, bag) = if let Some((rv, cv, rm, cm)) = mnd_state {
        let (bag, s_md) = bag.def(gs_mdot());
        let nb = nb
            .step(kstep(
                "gs_mdot",
                s_md,
                vec![("m", rows), ("n", cols)],
                vec![MND_EPS],
                vec![w, upd, rv, cv, rm, cm],
                vec![rdot],
                true,
            ))
            .step(kstep(
                "gs_mdot",
                s_md,
                vec![("m", rows), ("n", cols)],
                vec![MND_EPS],
                vec![w, w, rv, cv, rm, cm],
                vec![rnrm],
                true,
            ));
        (nb, bag)
    } else {
        let (bag, s_ed) = bag.def(gs_edot());
        let (bag, s_rs) = bag.def(row_ssq());
        let nb = nb
            .step(kstep(
                "gs_edot",
                s_ed,
                vec![("m", rows), ("n", cols)],
                vec![],
                vec![w, upd],
                vec![rdot],
                true,
            ))
            .step(kstep(
                "row_ssq",
                s_rs,
                vec![("m", rows), ("n", cols)],
                vec![],
                vec![w],
                vec![rnrm],
                true,
            ));
        (nb, bag)
    };
    let nb = nb
        .step(kstep(
            "vec_sum",
            s_vs,
            vec![("n", rows)],
            vec![1.0],
            vec![rdot],
            vec![num],
            true,
        ))
        .step(kstep(
            "vec_sum",
            s_vs,
            vec![("n", rows)],
            vec![1.0],
            vec![rnrm],
            vec![den],
            true,
        ))
        .step(kstep(
            "gs_proj",
            s_proj,
            vec![("m", rows), ("n", cols)],
            vec![MEQ_FLOOR],
            vec![upd, w, num, den],
            vec![dst],
            true,
        ));
    Ok((nb, bag, dst))
}

#[allow(clippy::too_many_arguments)]
fn emit_update(
    mut b: PlanBuilder,
    mut bag: SpecBag,
    casts: &mut CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    lin: LinSlots,
    grad_raw: ValId,
    seq: u32,
    x_act: ValId,
    dy: ValId,
    mode: OptMode,
    polar_steps: u32,
    metric_gs: bool,
    momentum: f32,
    mnd_beta: f32,
    mona_beta: Option<f32>,
    decay: f32,
    ridge: f32,
    ctrl: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag), String> {
    let (m, n) = (lin.in_dim, lin.out_dim);
    let vw = make_view(&[u64::from(m), u64::from(n)], "up_w")?;
    let vr = make_view(&[u64::from(m)], "up_r")?;
    let vc = make_view(&[u64::from(n)], "up_c")?;
    let v1 = make_view(&[1], "up_1")?;

    let grad = if let (Some(em0), Some(mb)) = (lin.mona, mona_beta) {
        let (nbag, s_mona) = bag.def(mona_ssa());
        bag = nbag;
        let (nb, em1) = b.linear(em0)?;
        let (nb, g_t) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
        b = nb.step(kstep(
            "mona_ssa",
            s_mona,
            vec![("m", m), ("n", n)],
            vec![mb],
            vec![grad_raw, em0, gscale],
            vec![em1, g_t],
            true,
        ));
        g_t
    } else {
        grad_raw
    };

    // Fitting-free AdaNs EMA gradient-norm scale: C_{t+1} = beta * C_t +
    // (1 - beta) * ||G_t||_F, preserving `ada_c` bit-identically on spike
    // skip (`gscale == 0`) or non-finite gradients.
    let ada_c = if let Some(c0) = lin.ada_c {
        let (nbag, s_rssq) = bag.def(row_ssq());
        let (nbag, s_vsum) = nbag.def(vec_sum());
        let (nbag, s_ada) = nbag.def(ada_scale());
        bag = nbag;
        let (nb, rsq) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
        let (nb, gssq) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
        let (nb, c1) = nb.linear(c0)?;
        b = nb
            .step(kstep(
                "row_ssq",
                s_rssq,
                vec![("m", m), ("n", n)],
                vec![],
                vec![grad],
                vec![rsq],
                true,
            ))
            .step(kstep(
                "vec_sum",
                s_vsum,
                vec![("n", m)],
                vec![1.0],
                vec![rsq],
                vec![gssq],
                true,
            ))
            .step(kstep(
                "ada_scale",
                s_ada,
                vec![],
                vec![mnd_beta],
                vec![gssq, c0, gscale],
                vec![c1],
                true,
            ));
        Some(c1)
    } else {
        None
    };

    if matches!(mode, OptMode::Polya) {
        let p0 = lin.prec.ok_or("Polya missing prec slot")?;
        let (bag, s_csq) = bag.def(col_sqema());
        let (bag, s_gp) = bag.def(gated_polya());
        let (nb, bp) = b.scratch(BlockLayout::f32(), vc, ArenaLane::Compute);
        let (nb, p1) = nb.linear(p0)?;
        let (nb, w1) = nb.linear(lin.w)?;
        let (nb, m1) = nb.linear(lin.mom)?;
        return Ok((
            nb.step(kstep(
                "col_sqema",
                s_csq,
                vec![("n", n), ("m", m)],
                vec![mnd_beta],
                vec![grad, p0, gscale],
                vec![bp, p1],
                true,
            ))
            .step(kstep(
                "gated_polya",
                s_gp,
                vec![("m", m), ("n", n)],
                vec![momentum, ridge.max(1.0e-4), CTRL_LR as f32, decay],
                vec![lin.w, lin.mom, grad, p1, ctrl, gscale],
                vec![w1, m1],
                true,
            )),
            bag,
        ));
    }

    // Update MND centered row/col variances against `(1 - mu) * lin.mom` before
    // updating momentum, matching `[PGO26]` Prop. 5.1 and preserving `row_v` /
    // `col_v` bit-identically on rejected or non-finite batches.
    let mnd_state = if let (Some(rv0), Some(cv0)) = (lin.row_v, lin.col_v) {
        let (nbag, s_mr) = bag.def(mnd_grows());
        let (nbag, s_mc) = nbag.def(mnd_gcols());
        let (nbag, s_vs) = nbag.def(vec_sum());
        bag = nbag;
        let mscale = (1.0 - momentum).max(0.0);
        let (nb, brv) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
        let (nb, bcv) = nb.scratch(BlockLayout::f32(), vc, ArenaLane::Compute);
        let (nb, rv1) = nb.linear(rv0)?;
        let (nb, cv1) = nb.linear(cv0)?;
        let (nb, rm) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
        let (nb, cm) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
        b = nb
            .step(kstep(
                "mnd_grows",
                s_mr,
                vec![("m", m), ("n", n)],
                vec![mnd_beta, mscale],
                vec![grad, lin.mom, rv0, gscale],
                vec![brv, rv1],
                true,
            ))
            .step(kstep(
                "mnd_gcols",
                s_mc,
                vec![("n", n), ("m", m)],
                vec![mnd_beta, mscale],
                vec![grad, lin.mom, cv0, gscale],
                vec![bcv, cv1],
                true,
            ))
            .step(kstep(
                "vec_sum",
                s_vs,
                vec![("n", m)],
                vec![1.0 / (m as f32)],
                vec![rv1],
                vec![rm],
                true,
            ))
            .step(kstep(
                "vec_sum",
                s_vs,
                vec![("n", n)],
                vec![1.0 / (n as f32)],
                vec![cv1],
                vec![cm],
                true,
            ));
        Some((rv1, cv1, rm, cm))
    } else {
        None
    };

    let (bag, s_mom) = bag.def(gated_mom());
    let (nb, m1) = b.linear(lin.mom)?;
    let (nb, upd0) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
    b = nb.step(kstep(
        "gated_mom",
        s_mom,
        vec![("m", m), ("n", n)],
        vec![momentum],
        vec![grad, lin.mom, gscale],
        vec![m1, upd0],
        true,
    ));

    let aspect = Real::sqrt(f64::from(n) / f64::from(m.max(1))) as f32;
    let (bag, final_upd, gain) = match (mode, mnd_state) {
        (OptMode::MndPolar, Some((rv1, cv1, rm, cm))) => {
            let (bag, s_ma) = bag.def(mnd_apply());
            let (nb, pre) = b.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            b = nb.step(kstep(
                "mnd_apply",
                s_ma,
                vec![("m", m), ("n", n)],
                vec![MND_EPS],
                vec![upd0, rv1, cv1, rm, cm],
                vec![pre],
                true,
            ));
            let (nb, bag, pol) = emit_polar(
                b,
                bag,
                casts,
                gsched,
                gemm_dt,
                polar_steps,
                m,
                n,
                pre,
                ada_c,
            )?;
            let (nb, post) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            b = nb.step(kstep(
                "mnd_apply",
                s_ma,
                vec![("m", m), ("n", n)],
                vec![MND_EPS],
                vec![pol, rv1, cv1, rm, cm],
                vec![post],
                true,
            ));
            (bag, post, aspect)
        }
        (OptMode::MndDiag, Some((rv1, cv1, rm, cm))) => {
            // Pure 0-NS5: D_nu^{-1/2} (D_nu^{-1/2} upd D_mu^{-1/2}) D_mu^{-1/2}
            // normalized to RMS unit scale matching Polar's Frobenius scale
            // sqrt(min(m, n)).
            let (bag, s_ma) = bag.def(mnd_apply());
            let (nb, s1) = b.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            let (nb, s2) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            let nb = nb
                .step(kstep(
                    "mnd_apply",
                    s_ma,
                    vec![("m", m), ("n", n)],
                    vec![MND_EPS],
                    vec![upd0, rv1, cv1, rm, cm],
                    vec![s1],
                    true,
                ))
                .step(kstep(
                    "mnd_apply",
                    s_ma,
                    vec![("m", m), ("n", n)],
                    vec![MND_EPS],
                    vec![s1, rv1, cv1, rm, cm],
                    vec![s2],
                    true,
                ));
            let (nb, bag, normed) = emit_snorm(nb, bag, m, n, MEQ_FLOOR, s2)?;
            b = nb;
            (bag, normed, aspect)
        }
        (OptMode::KronPolar, _) => {
            // Exact `GL(m) x GL(n)` inverse-square-root metric pullback
            // (`AffinePolar.affine_cov`, `AffinePolar.spike_exact`):
            // `ΔW = -η L_norm msign(L_norm G R_norm) R_norm`.
            let sp_l = lin.spike_l.ok_or("KronPolar missing spike_l")?;
            let sp_r = lin.spike_r.ok_or("KronPolar missing spike_r")?;
            let owned_casts = core::mem::take(casts);
            let (nb, bag, next_casts, ul, _, qcl, tl) = warm_spike(
                b,
                bag,
                owned_casts,
                gsched,
                gemm_dt,
                sp_l,
                x_act,
                seq,
                mnd_beta,
                ridge,
                gscale,
            )?;
            let (nb, bag, next_casts, ur, _, qcr, tr) = warm_spike(
                nb, bag, next_casts, gsched, gemm_dt, sp_r, dy, seq, mnd_beta, ridge, gscale,
            )?;
            let (nb, bag, mhl) = emit_halfcore(nb, bag, sp_l.rank, qcl, tl)?;
            let (nb, bag, mhr) = emit_halfcore(nb, bag, sp_r.rank, qcr, tr)?;
            let left = Some((ul, mhl, sp_l.rank));
            let right = Some((ur, mhr, sp_r.rank));
            let (nb, bag, next_casts, pre) = apply_half(
                nb, bag, next_casts, gsched, gemm_dt, m, n, left, right, upd0,
            )?;
            *casts = next_casts;
            let (nb, bag, pol) = emit_polar(
                nb,
                bag,
                casts,
                gsched,
                gemm_dt,
                polar_steps,
                m,
                n,
                pre,
                ada_c,
            )?;
            let owned_casts = core::mem::take(casts);
            let (nb, bag, next_casts, pulled) = apply_half(
                nb,
                bag,
                owned_casts,
                gsched,
                gemm_dt,
                m,
                n,
                left,
                right,
                pol,
            )?;
            *casts = next_casts;
            let (nb, bag, unit) = emit_rnorm(nb, bag, m, n, MEQ_FLOOR, pulled)?;
            let frob_gain = aspect * (Real::sqrt(f64::from(m.min(n).max(1))) as f32);
            b = nb;
            (bag, unit, frob_gain)
        }
        (OptMode::NewtonPolar, _) => {
            // Exact left-side `GL(m)` inverse-square-root metric pullback
            // (`AffinePolar.pullback_diag`, `AffinePolar.spike_exact`):
            // `ΔW = -η L_norm msign(L_norm G)`.
            let sp_l = lin.spike_l.ok_or("NewtonPolar missing spike_l")?;
            let owned_casts = core::mem::take(casts);
            let (nb, bag, next_casts, ul, _, qcl, tl) = warm_spike(
                b,
                bag,
                owned_casts,
                gsched,
                gemm_dt,
                sp_l,
                x_act,
                seq,
                mnd_beta,
                ridge,
                gscale,
            )?;
            let (nb, bag, mhl) = emit_halfcore(nb, bag, sp_l.rank, qcl, tl)?;
            let left = Some((ul, mhl, sp_l.rank));
            let (nb, bag, next_casts, pre) =
                apply_half(nb, bag, next_casts, gsched, gemm_dt, m, n, left, None, upd0)?;
            *casts = next_casts;
            let (nb, bag, pol) = emit_polar(
                nb,
                bag,
                casts,
                gsched,
                gemm_dt,
                polar_steps,
                m,
                n,
                pre,
                ada_c,
            )?;
            let owned_casts = core::mem::take(casts);
            let (nb, bag, next_casts, pulled) =
                apply_half(nb, bag, owned_casts, gsched, gemm_dt, m, n, left, None, pol)?;
            *casts = next_casts;
            let (nb, bag, unit) = emit_rnorm(nb, bag, m, n, MEQ_FLOOR, pulled)?;
            let frob_gain = aspect * (Real::sqrt(f64::from(m.min(n).max(1))) as f32);
            b = nb;
            (bag, unit, frob_gain)
        }
        (OptMode::RmtPolar, _) => {
            let rmt = lin.rmt.ok_or("RmtPolar missing rmt slots")?;
            let (nb, items, u_out) =
                rmt_polar(b, bag.items, gsched, gemm_dt, m, n, rmt, upd0, gscale)?;
            b = nb;
            (SpecBag { items }, u_out, aspect)
        }
        (OptMode::KronDiag, _) => {
            let sp_l = lin.spike_l.ok_or("KronDiag missing spike_l")?;
            let sp_r = lin.spike_r.ok_or("KronDiag missing spike_r")?;
            let owned_casts = core::mem::take(casts);
            let (nb, bag, next_casts, pre) = kron_pre(
                b,
                bag,
                owned_casts,
                gsched,
                gemm_dt,
                sp_l,
                sp_r,
                seq,
                x_act,
                dy,
                upd0,
                mnd_beta,
                ridge,
                gscale,
            )?;
            *casts = next_casts;
            let (nb, bag, normed) = emit_snorm(nb, bag, m, n, MEQ_FLOOR, pre)?;
            b = nb;
            (bag, normed, aspect)
        }
        _ => {
            let (nb, bag, pol) = emit_polar(
                b,
                bag,
                casts,
                gsched,
                gemm_dt,
                polar_steps,
                m,
                n,
                upd0,
                ada_c,
            )?;
            b = nb;
            (bag, pol, aspect)
        }
    };

    let (bag, final_upd) = if metric_gs {
        let (nb, bag, proj) = emit_mgs(b, bag, m, n, lin.w, final_upd, mnd_state)?;
        b = nb;
        (bag, proj)
    } else {
        (bag, final_upd)
    };

    let (bag, s_gs) = bag.def(gated_step());
    let (nb, w1) = b.linear(lin.w)?;
    Ok((
        nb.step(kstep(
            "gated_step",
            s_gs,
            vec![("m", m), ("n", n)],
            vec![CTRL_LR as f32, decay, gain],
            vec![lin.w, final_upd, ctrl, gscale],
            vec![w1],
            true,
        )),
        bag,
    ))
}

fn alloc_tables(
    b: PlanBuilder,
    seq: u32,
    width: u32,
    qh: u32,
    kvh: u32,
) -> Result<(PlanBuilder, AttnTables), String> {
    let hd = width / qh.max(1);
    let ht = qh.saturating_mul(seq);
    let qc = (qh + 2 * kvh).saturating_mul(hd);
    let v_ht = make_view(&[u64::from(ht)], "at_ht")?;
    let v_hd = make_view(&[u64::from(hd)], "at_hd")?;
    let v_thd = make_view(&[u64::from(seq), u64::from(hd)], "at_thd")?;
    let v_d = make_view(&[u64::from(width)], "at_d")?;
    let v_qc = make_view(&[u64::from(qc)], "at_qc")?;
    let (b, ht_h) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, ht_t) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, ht_kvh) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, pair_c) = b.persistent(BlockLayout::f32(), v_hd, Sharding::Replicated);
    let (b, pair_s) = b.persistent(BlockLayout::f32(), v_hd, Sharding::Replicated);
    let (b, rcos) = b.persistent(BlockLayout::f32(), v_thd, Sharding::Replicated);
    let (b, rsin) = b.persistent(BlockLayout::f32(), v_thd, Sharding::Replicated);
    let (b, d_h) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, d_c) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, ckind) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, chead) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cdim) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cpair) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cisgn) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, fold) = if kvh < qh {
        let vf = make_view(&[u64::from(kvh), u64::from(qh)], "at_fold")?;
        let (b, f) = b.persistent(BlockLayout::f32(), vf, Sharding::Replicated);
        (b, Some(f))
    } else {
        (b, None)
    };
    Ok((
        b,
        AttnTables {
            q_heads: qh,
            kv_heads: kvh,
            head_dim: hd,
            ht_h,
            ht_t,
            ht_kvh,
            pair_c,
            pair_s,
            rcos,
            rsin,
            d_h,
            d_c,
            ckind,
            chead,
            cdim,
            cpair,
            cisgn,
            fold,
        },
    ))
}

fn write_tables<T: Target>(
    st: &mut State<T>,
    at: AttnTables,
    seq: u32,
    width: u32,
) -> Result<(), T::Err> {
    let (qh, kvh, hd) = (at.q_heads, at.kv_heads, at.head_dim);
    let ht = (qh * seq) as usize;
    let mut ht_h = Vec::with_capacity(ht);
    let mut ht_t = Vec::with_capacity(ht);
    let mut ht_kvh = Vec::with_capacity(ht);
    for h in 0..qh {
        let kv = (h * kvh) / qh.max(1);
        for t in 0..seq {
            ht_h.push(h);
            ht_t.push(t);
            ht_kvh.push(kv);
        }
    }
    let mut pair_c = Vec::with_capacity(hd as usize);
    let mut pair_s = Vec::with_capacity(hd as usize);
    for c_i in 0..hd {
        pair_c.push(if c_i % 2 == 0 {
            (c_i + 1).min(hd - 1)
        } else {
            c_i - 1
        });
        pair_s.push(if c_i % 2 == 0 { -1.0 } else { 1.0 });
    }
    let mut rcos = Vec::with_capacity((seq * hd) as usize);
    let mut rsin = Vec::with_capacity((seq * hd) as usize);
    let ln_base = Real::ln(ROPE_BASE);
    for t in 0..seq {
        for c_i in 0..hd {
            let pair = (c_i / 2) * 2;
            let inv_f = Real::exp(-f64::from(pair) / f64::from(hd.max(2)) * ln_base);
            let ang = f64::from(t) * inv_f;
            rcos.push(Real::cos(ang) as f32);
            rsin.push(Real::sin(ang) as f32);
        }
    }
    let mut d_h = Vec::with_capacity(width as usize);
    let mut d_c = Vec::with_capacity(width as usize);
    for col in 0..width {
        d_h.push(col / hd.max(1));
        d_c.push(col % hd.max(1));
    }
    let qc = ((qh + 2 * kvh) * hd) as usize;
    let mut ckind = Vec::with_capacity(qc);
    let mut chead = Vec::with_capacity(qc);
    let mut cdim = Vec::with_capacity(qc);
    let mut cpair = Vec::with_capacity(qc);
    let mut cisgn = Vec::with_capacity(qc);
    for h in 0..qh {
        for c_i in 0..hd {
            ckind.push(0);
            chead.push(h);
            cdim.push(c_i);
            cpair.push(pair_c[c_i as usize]);
            cisgn.push(-pair_s[c_i as usize]);
        }
    }
    for kind in 1..=2u32 {
        for kv in 0..kvh {
            for c_i in 0..hd {
                ckind.push(kind);
                chead.push(kv);
                cdim.push(c_i);
                cpair.push(pair_c[c_i as usize]);
                cisgn.push(-pair_s[c_i as usize]);
            }
        }
    }
    st.write_u32(at.ht_h, &ht_h)?;
    st.write_u32(at.ht_t, &ht_t)?;
    st.write_u32(at.ht_kvh, &ht_kvh)?;
    st.write_u32(at.pair_c, &pair_c)?;
    st.write_f32(at.pair_s, &pair_s)?;
    st.write_f32(at.rcos, &rcos)?;
    st.write_f32(at.rsin, &rsin)?;
    st.write_u32(at.d_h, &d_h)?;
    st.write_u32(at.d_c, &d_c)?;
    st.write_u32(at.ckind, &ckind)?;
    st.write_u32(at.chead, &chead)?;
    st.write_u32(at.cdim, &cdim)?;
    st.write_u32(at.cpair, &cpair)?;
    st.write_f32(at.cisgn, &cisgn)?;
    if let Some(fold_id) = at.fold {
        let mut fmat = vec![0.0f32; (kvh * qh) as usize];
        for h in 0..qh {
            let kv = (h * kvh) / qh.max(1);
            fmat[(kv * qh + h) as usize] = 1.0;
        }
        st.write_f32(fold_id, &fmat)?;
    }
    Ok(())
}

/// Deterministic `#![no_std]` splitmix64 PRNG for reproducible seeded init.
#[derive(Clone, Copy)]
struct SplitMix(u64);

impl SplitMix {
    #[must_use]
    fn next_u64(self) -> (Self, u64) {
        let st = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (Self(st), z ^ (z >> 31))
    }

    #[must_use]
    fn unit_f32(self) -> (Self, f32) {
        let (nxt, raw) = self.next_u64();
        let bits = (raw >> 40) as u32;
        (nxt, ((bits as f32) + 0.5) / 16_777_216.0)
    }

    #[must_use]
    fn normal(self, std: f32) -> (Self, f32) {
        let (s1, v1) = self.unit_f32();
        let (s2, v2) = s1.unit_f32();
        let u1 = f64::from(v1.max(1.0e-7));
        let u2 = f64::from(v2);
        let r = Real::sqrt(-2.0 * Real::ln(u1));
        let th = core::f64::consts::TAU * u2;
        (s2, (r * Real::cos(th)) as f32 * std)
    }

    #[must_use]
    fn vec_normal(mut self, len: usize, std: f32) -> (Self, Vec<f32>) {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let (nxt, val) = self.normal(std);
            self = nxt;
            out.push(val);
        }
        (self, out)
    }
}

enum SavedBlock {
    Attn {
        norm_idx: usize,
        qkv_idx: usize,
        out_idx: usize,
        x_in: ValId,
        ss: ValId,
        x_norm: ValId,
        y_qkv: ValId,
        q: ValId,
        k: ValId,
        v: ValId,
        out_ht: ValId,
        lse_ht: ValId,
        x_attn: ValId,
        y_out: ValId,
    },
    Mlp {
        norm_idx: usize,
        gu_idx: usize,
        dn_idx: usize,
        ff_dim: u32,
        x_in: ValId,
        ss: ValId,
        x_norm: ValId,
        pre_gu: ValId,
        x_act: ValId,
        y_dn: ValId,
    },
}

fn pick_iters(in_dim: u32, seq: u32, r: u32, override_n: u32) -> u32 {
    if override_n > 0 {
        override_n
    } else {
        kacz_blocks(in_dim, seq, r, u32::MAX)
    }
}

fn validate_graph(graph: &GraphSpec, seq: u32) -> Result<(Option<(u32, u32)>, Vec<u32>), String> {
    let d = graph.width;
    let mut attn_geom: Option<(u32, u32)> = None;
    let mut dims_to_check = Vec::new();
    for blk in &graph.blocks {
        match blk {
            BlockOp::Attn {
                qkv,
                out,
                q_heads,
                kv_heads,
                ..
            } => {
                if *q_heads == 0 || *kv_heads == 0 || *kv_heads > *q_heads || d % *q_heads != 0 {
                    return Err(format!(
                        "invalid attention heads q={q_heads} kv={kv_heads} for width={d}"
                    ));
                }
                if (d / *q_heads) % 2 != 0 {
                    return Err(format!("RoPE requires even head_dim, got {}", d / *q_heads));
                }
                let want_qc = (*q_heads + 2 * *kv_heads) * (d / *q_heads);
                if qkv.out_dim != want_qc {
                    return Err(format!(
                        "attn qkv.out_dim {} != expected {want_qc}",
                        qkv.out_dim
                    ));
                }
                if let Some((pq, pk)) = attn_geom
                    && (pq != *q_heads || pk != *kv_heads)
                {
                    return Err(String::from(
                        "lower_train requires uniform (q_heads, kv_heads) across blocks",
                    ));
                }
                attn_geom = Some((*q_heads, *kv_heads));
                dims_to_check.push(qkv.in_dim);
                dims_to_check.push(out.in_dim);
            }
            BlockOp::SwiGluMlp {
                gate_up,
                down,
                ff_dim,
                ..
            } => {
                if *ff_dim == 0 || gate_up.out_dim != 2 * *ff_dim || down.in_dim != *ff_dim {
                    return Err(format!(
                        "SwiGLU dims mismatch: ff={} gate_up.out={} down.in={}",
                        ff_dim, gate_up.out_dim, down.in_dim
                    ));
                }
                dims_to_check.push(gate_up.in_dim);
                dims_to_check.push(down.in_dim);
            }
        }
    }
    let _ = seq;
    Ok((attn_geom, dims_to_check))
}

#[allow(clippy::too_many_arguments)]
fn block_fwd(
    mut b: PlanBuilder,
    mut bag: SpecBag,
    casts: &mut CastCache,
    gemm_sched: TileSchedule,
    gemm_dt: Option<DType>,
    blk: &BlockOp,
    t: u32,
    d: u32,
    cur_x: ValId,
    norm_w: ValId,
    w1: ValId,
    w2: ValId,
    attn_tables: Option<AttnTables>,
    flash: bool,
    ni: usize,
    li: usize,
) -> Result<(PlanBuilder, SpecBag, ValId, Option<SavedBlock>), String> {
    let vt = make_view(&[u64::from(t)], "seq")?;
    let v_td = make_view(&[u64::from(t), u64::from(d)], "td")?;
    let (nbag, s_rms) = bag.def(ops::rms_norm());
    let (nbag, s_ax) = nbag.def(ops::axpby());
    bag = nbag;
    let inv_d = 1.0 / (d as f32);

    match blk {
        BlockOp::Attn { qkv, out, .. } => {
            let at = attn_tables.ok_or("missing AttnTables")?;
            let (qh, kvh, hd) = (at.q_heads, at.kv_heads, at.head_dim);
            let ht = qh * t;
            let qc = qkv.out_dim;
            let attn_scale = (1.0 / Real::sqrt(f64::from(hd))) as f32;
            let attn_dt = if kvh == qh { low_attn(gemm_dt) } else { None };
            let attn_lay = if attn_dt.is_some() {
                BlockLayout::f16()
            } else {
                BlockLayout::f32()
            };
            let qkv_spec = rope_dt(attn_dt);
            let qkv_nm = qkv_spec.name;
            let pack_spec = pack_dt(attn_dt);
            let pack_nm = pack_spec.name;
            let (nbag, s_qkv) = bag.def(qkv_spec);
            let (nbag, s_pack) = nbag.def(pack_spec);
            bag = nbag;

            let v_qc = make_view(&[u64::from(t), u64::from(qc)], "y_qkv")?;
            let v_htd = make_view(&[u64::from(ht), u64::from(hd)], "htd")?;
            let (nb, ss) = b.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
            let (nb, x_norm) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, y_qkv) = nb.scratch(BlockLayout::f32(), v_qc, ArenaLane::Compute);
            let (nb, q) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
            let (nb, k) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
            let (nb, v_act) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
            let (nb, o_ht) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
            let (nb, x_attn) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, y_out) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, nxt_x) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);

            let nb = nb.step(kstep(
                "rms_norm",
                s_rms,
                vec![("m", t), ("n", d)],
                vec![inv_d, RMS_EPS],
                vec![cur_x, norm_w],
                vec![ss, x_norm],
                true,
            ));
            let (nb, nbag) = emit_gemm(
                nb, bag, casts, gemm_sched, gemm_dt, false, false, 1.0, 1, t, qc, qkv.in_dim,
                x_norm, w1, y_qkv,
            )?;
            let nb = nb.step(kstep(
                qkv_nm,
                s_qkv,
                vec![
                    ("ht", ht),
                    ("t", t),
                    ("qc", qc),
                    ("qh", qh),
                    ("kvh", kvh),
                    ("hd", hd),
                ],
                vec![],
                vec![
                    y_qkv, at.ht_h, at.ht_t, at.ht_kvh, at.pair_c, at.pair_s, at.rcos, at.rsin,
                ],
                vec![q, k, v_act],
                true,
            ));

            let (nb, nbag, saved_lse) = if flash {
                let fspec = flash_dt(true, attn_dt, gemm_sched);
                let fnm = fspec.name;
                let (nbag, s_flash) = nbag.def(fspec);
                let nb = nb.step(kstep(
                    fnm,
                    s_flash,
                    vec![("heads", qh), ("seq_q", t), ("seq_kv", t), ("head_dim", hd)],
                    vec![attn_scale],
                    vec![q, k, v_act],
                    vec![o_ht],
                    true,
                ));
                (nb, nbag, None)
            } else {
                let v_ht = make_view(&[u64::from(ht)], "ht_lse")?;
                let lspec = flse_dt(true, attn_dt, gemm_sched);
                let lnm = lspec.name;
                let (nbag, s_flse) = nbag.def(lspec);
                let (nb, lse_ht) = nb.scratch(BlockLayout::f32(), v_ht, ArenaLane::Compute);
                let nb = nb.step(kstep(
                    lnm,
                    s_flse,
                    vec![("heads", qh), ("seq_q", t), ("seq_kv", t), ("head_dim", hd)],
                    vec![attn_scale],
                    vec![q, k, v_act],
                    vec![o_ht, lse_ht],
                    true,
                ));
                (nb, nbag, Some(lse_ht))
            };

            let nb = nb.step(kstep(
                pack_nm,
                s_pack,
                vec![("t", t), ("d", d), ("ht", ht), ("hd", hd)],
                vec![],
                vec![o_ht, at.d_h, at.d_c],
                vec![x_attn],
                true,
            ));
            let (nb, nbag) = emit_gemm(
                nb,
                nbag,
                casts,
                gemm_sched,
                gemm_dt,
                false,
                false,
                1.0,
                1,
                t,
                out.out_dim,
                out.in_dim,
                x_attn,
                w2,
                y_out,
            )?;
            b = nb.step(kstep(
                "axpby",
                s_ax,
                vec![("m", t), ("n", d)],
                vec![1.0, 1.0, 0.0],
                vec![cur_x, y_out],
                vec![nxt_x],
                true,
            ));
            bag = nbag;
            let sb = saved_lse.map(|lse_ht| SavedBlock::Attn {
                norm_idx: ni,
                qkv_idx: li,
                out_idx: li + 1,
                x_in: cur_x,
                ss,
                x_norm,
                y_qkv,
                q,
                k,
                v: v_act,
                out_ht: o_ht,
                lse_ht,
                x_attn,
                y_out,
            });
            Ok((b, bag, nxt_x, sb))
        }
        BlockOp::SwiGluMlp {
            gate_up,
            down,
            ff_dim,
            ..
        } => {
            let (nbag, s_sw) = bag.def(swiglu_fwd());
            bag = nbag;
            let ff = *ff_dim;
            let gu = gate_up.out_dim;
            let v_gu = make_view(&[u64::from(t), u64::from(gu)], "pre_gu")?;
            let v_ff = make_view(&[u64::from(t), u64::from(ff)], "x_act")?;
            let (nb, ss) = b.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
            let (nb, x_norm) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, pre_gu) = nb.scratch(BlockLayout::f32(), v_gu, ArenaLane::Compute);
            let (nb, x_act) = nb.scratch(BlockLayout::f32(), v_ff, ArenaLane::Compute);
            let (nb, y_dn) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, nxt_x) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let nb = nb.step(kstep(
                "rms_norm",
                s_rms,
                vec![("m", t), ("n", d)],
                vec![inv_d, RMS_EPS],
                vec![cur_x, norm_w],
                vec![ss, x_norm],
                true,
            ));
            let (nb, nbag) = emit_gemm(
                nb,
                bag,
                casts,
                gemm_sched,
                gemm_dt,
                false,
                false,
                1.0,
                1,
                t,
                gu,
                gate_up.in_dim,
                x_norm,
                w1,
                pre_gu,
            )?;
            let nb = nb.step(kstep(
                "swiglu_fwd",
                s_sw,
                vec![("t", t), ("ff", ff), ("gu", gu)],
                vec![],
                vec![pre_gu],
                vec![x_act],
                true,
            ));
            let (nb, nbag) = emit_gemm(
                nb,
                nbag,
                casts,
                gemm_sched,
                gemm_dt,
                false,
                false,
                1.0,
                1,
                t,
                down.out_dim,
                down.in_dim,
                x_act,
                w2,
                y_dn,
            )?;
            b = nb.step(kstep(
                "axpby",
                s_ax,
                vec![("m", t), ("n", d)],
                vec![1.0, 1.0, 0.0],
                vec![cur_x, y_dn],
                vec![nxt_x],
                true,
            ));
            bag = nbag;
            let sb = if flash {
                None
            } else {
                Some(SavedBlock::Mlp {
                    norm_idx: ni,
                    gu_idx: li,
                    dn_idx: li + 1,
                    ff_dim: ff,
                    x_in: cur_x,
                    ss,
                    x_norm,
                    pre_gu,
                    x_act,
                    y_dn,
                })
            };
            Ok((b, bag, nxt_x, sb))
        }
    }
}

/// Forward-only `O(T D)` `FlashAttn` evaluation plan runnable identically
/// across `Cpu`, `Metal`, and `Cuda`.
#[derive(Clone, Debug)]
pub struct EvalPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub tokens: ValId,
    pub labels: ValId,
    pub nll: ValId,
    pub embed: ValId,
    pub final_norm: NormSlots,
    pub norms: Vec<NormSlots>,
    pub weights: Vec<(ValId, u32, u32)>,
    pub attn: Option<AttnTables>,
    pub seq: u32,
    pub width: u32,
    pub vocab: u32,
}

impl EvalPlan {
    /// Copies trained parameters (`embed`, RMSNorms, linear weights) from a
    /// live [`TrainPlan`] [`State`].
    pub fn sync_train<T: Target>(
        &self,
        dst: &mut State<T>,
        tp: &TrainPlan,
        src: &State<T>,
    ) -> Result<(), T::Err> {
        let emb = src.read_f32(
            tp.slots.embed,
            (self.vocab as usize) * (self.width as usize),
        )?;
        dst.write_f32(self.embed, &emb)?;
        let fn_w = src.read_f32(tp.slots.final_norm.w, self.final_norm.dim as usize)?;
        dst.write_f32(self.final_norm.w, &fn_w)?;
        for (dn, sn) in self.norms.iter().zip(&tp.slots.norms) {
            let nw = src.read_f32(sn.w, sn.dim as usize)?;
            dst.write_f32(dn.w, &nw)?;
        }
        for (&(dw, m, n), sl) in self.weights.iter().zip(&tp.slots.linears) {
            let w = src.read_f32(sl.w, (m as usize) * (n as usize))?;
            dst.write_f32(dw, &w)?;
        }
        if let Some(dat) = self.attn {
            write_tables(dst, dat, self.seq, self.width)?;
        }
        Ok(())
    }

    /// Evaluates mean causal NLL over `(tokens, labels)` using fused
    /// `FlashAttn` (`ops::flash_attn`).
    pub fn eval_loss<T: Target>(
        &self,
        mut st: State<T>,
        tokens: &[u32],
        labels: &[u32],
    ) -> Result<(State<T>, f64), T::Err> {
        st.write_u32(self.tokens, tokens)?;
        st.write_u32(self.labels, labels)?;
        st = st.run()?;
        let nll = st.read_f32(self.nll, self.seq as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / f64::from(self.seq.max(1));
        Ok((st, mean))
    }
}

/// Lowers any [`GraphSpec`] Transformer into a memory-optimal `O(T D)` causal
/// `FlashAttn` evaluation plan (`ops::flash_attn`).
pub fn lower_eval(
    graph: &GraphSpec,
    seq: u32,
    gemm_sched: TileSchedule,
    gemm_dt: Option<DType>,
) -> Result<EvalPlan, String> {
    if graph.width == 0 || graph.vocab == 0 || seq == 0 {
        return Err(String::from(
            "lower_eval requires positive width, vocab, and seq",
        ));
    }
    let (attn_geom, _) = validate_graph(graph, seq)?;
    let (d, v, t) = (graph.width, graph.vocab, seq);
    let vt = make_view(&[u64::from(t)], "ev_t")?;
    let vd = make_view(&[u64::from(d)], "ev_d")?;
    let v_emb = make_view(&[u64::from(v), u64::from(d)], "ev_emb")?;
    let v_td = make_view(&[u64::from(t), u64::from(d)], "ev_td")?;
    let v_tv = make_view(&[u64::from(t), u64::from(v)], "ev_tv")?;

    let (b, tokens) =
        PlanBuilder::new("boep_eval").persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, labels) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, nll) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, embed) = b.persistent(BlockLayout::f32(), v_emb, Sharding::Replicated);
    let (mut b, fn_w) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
    let final_norm = NormSlots { dim: d, w: fn_w };
    let attn = if let Some((qh, kvh)) = attn_geom {
        let (nb, at) = alloc_tables(b, t, d, qh, kvh)?;
        b = nb;
        Some(at)
    } else {
        None
    };

    let mut norms = Vec::new();
    let mut weights = Vec::new();
    for blk in &graph.blocks {
        let (nb, nw) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
        norms.push(NormSlots { dim: d, w: nw });
        b = nb;
        let ((m1, n1), (m2, n2)) = match blk {
            BlockOp::Attn { qkv, out, .. } => {
                ((qkv.in_dim, qkv.out_dim), (out.in_dim, out.out_dim))
            }
            BlockOp::SwiGluMlp { gate_up, down, .. } => (
                (gate_up.in_dim, gate_up.out_dim),
                (down.in_dim, down.out_dim),
            ),
        };
        let vw1 = make_view(&[u64::from(m1), u64::from(n1)], "ev_w1")?;
        let vw2 = make_view(&[u64::from(m2), u64::from(n2)], "ev_w2")?;
        let (nb, pw1) = b.persistent(BlockLayout::f32(), vw1, Sharding::Replicated);
        let (nb, pw2) = nb.persistent(BlockLayout::f32(), vw2, Sharding::Replicated);
        weights.push((pw1, m1, n1));
        weights.push((pw2, m2, n2));
        b = nb;
    }

    let mut bag = SpecBag::new();
    let mut casts = CastCache::new();
    let (nbag, s_emb) = bag.def(ops::embed_gather());
    let (nbag, s_rms) = nbag.def(ops::rms_norm());
    let (nbag, s_lmax) = nbag.def(ops::lse_max());
    let (nbag, s_lrow) = nbag.def(ops::lse_row());
    let (nbag, s_nll) = nbag.def(ops::nll_loss());
    bag = nbag;

    let (nb, mut cur_x) = b.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    b = nb.step(kstep(
        "embed_gather",
        s_emb,
        vec![("rows", t), ("dim", d), ("vocab", v)],
        vec![],
        vec![embed, tokens],
        vec![cur_x],
        false,
    ));

    for (bi, blk) in graph.blocks.iter().enumerate() {
        let (pw1, _, _) = weights[bi * 2];
        let (pw2, _, _) = weights[bi * 2 + 1];
        let (nb, nbag, nxt_x, _) = block_fwd(
            b,
            bag,
            &mut casts,
            gemm_sched,
            gemm_dt,
            blk,
            t,
            d,
            cur_x,
            norms[bi].w,
            pw1,
            pw2,
            attn,
            true,
            bi,
            bi * 2,
        )?;
        b = nb;
        bag = nbag;
        cur_x = nxt_x;
    }

    let (nb, f_ss) = b.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, h_fin) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (nb, logits) = nb.scratch(BlockLayout::f32(), v_tv, ArenaLane::Compute);
    let (nb, lmax) = nb.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, lsum_r) = nb.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, lse) = nb.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, nll1) = nb.linear(nll)?;
    let nb = nb.step(kstep(
        "rms_norm",
        s_rms,
        vec![("m", t), ("n", d)],
        vec![1.0 / (d as f32), RMS_EPS],
        vec![cur_x, final_norm.w],
        vec![f_ss, h_fin],
        true,
    ));
    let (nb, nbag) = emit_gemm(
        nb, bag, &mut casts, gemm_sched, gemm_dt, false, true, 1.0, 1, t, v, d, h_fin, embed,
        logits,
    )?;
    let nb = nb
        .step(kstep(
            "lse_max",
            s_lmax,
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits],
            vec![lmax],
            true,
        ))
        .step(kstep(
            "lse_row",
            s_lrow,
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits, lmax],
            vec![lsum_r, lse],
            true,
        ))
        .step(kstep(
            "nll_loss",
            s_nll,
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits, lse, labels],
            vec![nll1],
            true,
        ));
    let (fsteps, fspecs, _) = fuse_plan(nb.steps().to_vec(), nb.values(), nbag.items)?;
    let plan = nb.with_steps(fsteps).compile()?;
    Ok(EvalPlan {
        plan,
        specs: fspecs,
        tokens,
        labels,
        nll,
        embed,
        final_norm,
        norms,
        weights,
        attn,
        seq: t,
        width: d,
        vocab: v,
    })
}

/// Lowers any declarative [`GraphSpec`] dense Pre-LN Transformer into ONE pure
/// `#![no_std]` SSA [`TrainPlan`] executable identically across `Cpu`, `Metal`,
/// and `Cuda` (`CudaGraph`-capturable).
pub fn lower_train(
    graph: &GraphSpec,
    cfg: TrainCfg,
    gemm_sched: TileSchedule,
) -> Result<TrainPlan, String> {
    if graph.width == 0
        || graph.vocab == 0
        || cfg.seq == 0
        || !cfg.gh_sigma.is_finite()
        || cfg.gh_sigma <= 0.0
        || !cfg.ridge.is_finite()
        || cfg.ridge < 0.0
        || !cfg.kacz_vel.is_finite()
        || !(0.0..=1.0).contains(&cfg.kacz_vel)
        || !cfg.tied_cap.is_finite()
        || cfg.tied_cap < 0.0
    {
        return Err(format!(
            "lower_train invalid config: width={} vocab={} seq={} gh_sigma={} ridge={} kacz_vel={} tied_cap={}",
            graph.width, graph.vocab, cfg.seq, cfg.gh_sigma, cfg.ridge, cfg.kacz_vel, cfg.tied_cap
        ));
    }
    let d = graph.width;
    let v = graph.vocab;
    let t = cfg.seq;
    let r = cfg.kacz_rows.clamp(1, 32).min(t);
    let mona_on = cfg.mona_beta.is_some();
    let vel_on = cfg.kacz_vel > 0.0;

    let (attn_geom, dims_chk) = validate_graph(graph, t)?;
    let mut max_iters = 1u32;
    if matches!(cfg.pull, PullMode::Kacz) {
        max_iters = max_iters.max(pick_iters(d, t, r, cfg.kacz_iters));
    }
    for d_in in dims_chk {
        max_iters = max_iters.max(pick_iters(d_in, t, r, cfg.kacz_iters));
    }

    let vt = make_view(&[u64::from(t)], "seq")?;
    let vd = make_view(&[u64::from(d)], "dim")?;
    let v1 = make_view(&[1], "one")?;
    let vc = make_view(&[CTRL_LEN as u64], "ctrl")?;
    let v_emb = make_view(&[u64::from(v), u64::from(d)], "embed")?;
    let v_dv = make_view(&[u64::from(d), u64::from(v)], "embt")?;
    let v_td = make_view(&[u64::from(t), u64::from(d)], "td")?;
    let v_tv = make_view(&[u64::from(t), u64::from(v)], "tv")?;
    let v_r = make_view(&[u64::from(r)], "ridx")?;

    let (b, tokens) =
        PlanBuilder::new("boep_train").persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, labels) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, csr_uniq) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, csr_off) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, csr_cnt) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, csr_rows) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, ctrl) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
    let (b, g_ema0) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, g_bk0) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, g_scale0) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, g_acc0) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, nll0) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, embed0) = b.persistent(BlockLayout::f32(), v_emb, Sharding::Replicated);
    let (b, emb_mom0) = b.persistent(BlockLayout::f32(), v_emb, Sharding::Replicated);
    let (b, emb_prec0) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
    let (mut b, ro_kacz) = if matches!(cfg.pull, PullMode::Kacz) {
        let (nb, bk) = b.persistent(BlockLayout::f32(), v_emb, Sharding::Replicated);
        (nb, Some(bk))
    } else {
        (b, None)
    };
    let (nb, fn_w0) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
    b = nb;
    let final_norm = NormSlots { dim: d, w: fn_w0 };

    let mut ridx = Vec::with_capacity(max_iters as usize);
    for _ in 0..max_iters {
        let (nb, ri) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
        b = nb;
        ridx.push(ri);
    }
    let attn_tables = if let Some((qh, kvh)) = attn_geom {
        let (nb, at) = alloc_tables(b, t, d, qh, kvh)?;
        b = nb;
        Some(at)
    } else {
        None
    };

    let mut norms = Vec::new();
    let mut linears = Vec::new();
    let mut layers = 0u32;
    for blk in &graph.blocks {
        match blk {
            BlockOp::Attn { qkv, out, .. } => {
                layers += 1;
                let (nb, nw) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
                norms.push(NormSlots { dim: d, w: nw });
                let (nb, l_qkv) = alloc_lin(
                    nb,
                    qkv.in_dim,
                    qkv.out_dim,
                    false,
                    cfg.mode,
                    mona_on,
                    cfg.kron_rank,
                    vel_on,
                    cfg.ada_ns,
                )?;
                let (nb, l_out) = alloc_lin(
                    nb,
                    out.in_dim,
                    out.out_dim,
                    true,
                    cfg.mode,
                    mona_on,
                    cfg.kron_rank,
                    vel_on,
                    cfg.ada_ns,
                )?;
                linears.push(l_qkv);
                linears.push(l_out);
                b = nb;
            }
            BlockOp::SwiGluMlp { gate_up, down, .. } => {
                let (nb, nw) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
                norms.push(NormSlots { dim: d, w: nw });
                let (nb, l_gu) = alloc_lin(
                    nb,
                    gate_up.in_dim,
                    gate_up.out_dim,
                    false,
                    cfg.mode,
                    mona_on,
                    cfg.kron_rank,
                    vel_on,
                    cfg.ada_ns,
                )?;
                let (nb, l_dn) = alloc_lin(
                    nb,
                    down.in_dim,
                    down.out_dim,
                    true,
                    cfg.mode,
                    mona_on,
                    cfg.kron_rank,
                    vel_on,
                    cfg.ada_ns,
                )?;
                linears.push(l_gu);
                linears.push(l_dn);
                b = nb;
            }
        }
    }

    let mut bag = SpecBag::new();
    let mut casts = CastCache::new();
    let (nbag, s_emb) = bag.def(ops::embed_gather());
    let (nbag, s_rms) = nbag.def(ops::rms_norm());
    let (nbag, s_rmst) = nbag.def(ops::rms_tangent());
    let (nbag, s_ax) = nbag.def(ops::axpby());
    let (nbag, s_lmax) = nbag.def(ops::lse_max());
    let (nbag, s_lrow) = nbag.def(ops::lse_row());
    let (nbag, s_nll) = nbag.def(ops::nll_loss());
    let (nbag, s_sdel) = nbag.def(ops::softmax_delta());
    let (nbag, s_vsum) = nbag.def(vec_sum());
    let (nbag, s_guard) = nbag.def(belief::ctrl_guard("ctrl_guard"));
    let (nbag, s_ng) = nbag.def(norm_grad());
    let (nbag, s_gn) = nbag.def(gated_norm());
    let (nbag, s_nn) = nbag.gemm(false, false, false, f32_sched(gemm_sched));
    bag = nbag;

    let inv_d = 1.0 / (d as f32);
    let inv_t = 1.0 / (t as f32);

    // ---- Forward pass ----
    let (nb, mut cur_x) = b.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    b = nb.step(kstep(
        "embed_gather",
        s_emb,
        vec![("rows", t), ("dim", d), ("vocab", v)],
        vec![],
        vec![embed0, tokens],
        vec![cur_x],
        false,
    ));

    let mut saved = Vec::with_capacity(graph.blocks.len());
    let mut ni = 0usize;
    let mut li = 0usize;
    for blk in &graph.blocks {
        let (nb, nbag, nxt_x, sb) = block_fwd(
            b,
            bag,
            &mut casts,
            gemm_sched,
            cfg.gemm_dtype,
            blk,
            t,
            d,
            cur_x,
            norms[ni].w,
            linears[li].w,
            linears[li + 1].w,
            attn_tables,
            false,
            ni,
            li,
        )?;
        b = nb;
        bag = nbag;
        cur_x = nxt_x;
        if let Some(sblk) = sb {
            saved.push(sblk);
        }
        ni += 1;
        li += 2;
    }

    // ---- Final RMSNorm + tied readout (ZERO [V, V] Gram matrix) ----
    let (nb, f_ss) = b.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, h_fin) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (nb, logits) = nb.scratch(BlockLayout::f32(), v_tv, ArenaLane::Compute);
    let (nb, lmax) = nb.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, lsum_r) = nb.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, lse) = nb.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, nll1) = nb.linear(nll0)?;
    let (nb, loss_sum) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
    let (nb, g_ema1) = nb.linear(g_ema0)?;
    let (nb, g_bk1) = nb.linear(g_bk0)?;
    let (nb, g_scale1) = nb.linear(g_scale0)?;
    let (nb, g_acc1) = nb.linear(g_acc0)?;
    let (nb, delta) = nb.scratch(BlockLayout::f32(), v_tv, ArenaLane::Compute);
    let (nb, g_emb_t) = nb.scratch(BlockLayout::f32(), v_dv, ArenaLane::Compute);

    let nb = nb.step(kstep(
        "rms_norm",
        s_rms,
        vec![("m", t), ("n", d)],
        vec![inv_d, RMS_EPS],
        vec![cur_x, final_norm.w],
        vec![f_ss, h_fin],
        true,
    ));
    let (nb, nbag) = emit_gemm(
        nb,
        bag,
        &mut casts,
        gemm_sched,
        cfg.gemm_dtype,
        false,
        true,
        1.0,
        1,
        t,
        v,
        d,
        h_fin,
        embed0,
        logits,
    )?;
    bag = nbag;
    b = nb
        .step(kstep(
            "lse_max",
            s_lmax,
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits],
            vec![lmax],
            true,
        ))
        .step(kstep(
            "lse_row",
            s_lrow,
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits, lmax],
            vec![lsum_r, lse],
            true,
        ))
        .step(kstep(
            "nll_loss",
            s_nll,
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits, lse, labels],
            vec![nll1],
            true,
        ));
    let eval_steps = b.step_count();
    let nb = b
        .step(kstep(
            "vec_sum",
            s_vsum,
            vec![("n", t)],
            vec![1.0],
            vec![nll1],
            vec![loss_sum],
            true,
        ))
        .step(kstep(
            "ctrl_guard",
            s_guard,
            vec![],
            vec![inv_t, cfg.guard_beta, cfg.guard_spike, cfg.guard_floor],
            vec![loss_sum, g_ema0, g_bk0, g_acc0],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
            true,
        ))
        .step(kstep(
            "softmax_delta",
            s_sdel,
            vec![("m", t), ("n", v)],
            vec![inv_t],
            vec![logits, lse, labels],
            vec![delta],
            true,
        ));
    let (nb, nbag) = emit_gemm(
        nb,
        bag,
        &mut casts,
        gemm_sched,
        cfg.gemm_dtype,
        true,
        false,
        1.0,
        1,
        d,
        v,
        t,
        h_fin,
        delta,
        g_emb_t,
    )?;
    b = nb;
    bag = nbag;

    // Readout pullback in FP32 (either tied prototype expectation or strict
    // 0-W^T Dual Block Kaczmarz with [r, r] SRAM solve).
    let dh_fin = if let Some(bk_ro) = ro_kacz {
        let iters = pick_iters(d, t, r, cfg.kacz_iters);
        let (nb, nbag, dh) = emit_kacz(
            b,
            bag,
            &mut casts,
            gemm_sched,
            cfg.gemm_dtype,
            t,
            d,
            v,
            r,
            iters,
            cfg.spd_steps,
            cfg.ridge,
            cfg.deflate,
            h_fin,
            logits,
            delta,
            bk_ro,
            None,
            0.0,
            &ridx,
            ctrl,
            g_scale1,
        )?;
        b = nb;
        bag = nbag;
        dh
    } else {
        let (nb, dh) = b.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, nbag) = emit_gemm(
            nb,
            bag,
            &mut casts,
            gemm_sched,
            cfg.gemm_dtype,
            false,
            false,
            1.0,
            1,
            t,
            d,
            v,
            delta,
            embed0,
            dh,
        )?;
        b = nb;
        bag = nbag;
        dh
    };

    // Final RMSNorm pullback + gated gain update.
    let (nb, fn_dot) = b.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, mut dx_cur) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (nb, fn_gw) = nb.scratch(BlockLayout::f32(), vd, ArenaLane::Compute);
    let (nb, fn_w1) = nb.linear(final_norm.w)?;
    b = nb
        .step(kstep(
            "rms_tangent",
            s_rmst,
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![cur_x, final_norm.w, dh_fin, f_ss],
            vec![fn_dot, dx_cur],
            true,
        ))
        .step(kstep(
            "norm_grad",
            s_ng,
            vec![("d", d), ("t", t)],
            vec![inv_d, RMS_EPS],
            vec![cur_x, dh_fin, f_ss],
            vec![fn_gw],
            true,
        ))
        .step(kstep(
            "gated_norm",
            s_gn,
            vec![("d", d)],
            vec![],
            vec![final_norm.w, fn_gw, ctrl, g_scale1],
            vec![fn_w1],
            true,
        ));

    // ---- Reverse-order belief pullback & operator updates (0-BP, 0-W^T) ----
    for blk in saved.into_iter().rev() {
        match blk {
            SavedBlock::Mlp {
                norm_idx,
                gu_idx,
                dn_idx,
                ff_dim,
                x_in,
                ss,
                x_norm,
                pre_gu,
                x_act,
                y_dn,
            } => {
                let (nbag, s_gh) = bag.def(swiglu_pull());
                bag = nbag;
                let l_dn = linears[dn_idx];
                let l_gu = linears[gu_idx];
                let nm = norms[norm_idx];
                let gu = l_gu.out_dim;

                let v_gdn = make_view(&[u64::from(l_dn.in_dim), u64::from(l_dn.out_dim)], "gdn")?;
                let (nb, g_dn) = b.scratch(BlockLayout::f32(), v_gdn, ArenaLane::Compute);
                let (nb, nbag) = emit_gemm(
                    nb,
                    bag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    true,
                    false,
                    1.0,
                    1,
                    l_dn.in_dim,
                    l_dn.out_dim,
                    t,
                    x_act,
                    dx_cur,
                    g_dn,
                )?;
                bag = nbag;
                let it_dn = pick_iters(l_dn.in_dim, t, r, cfg.kacz_iters);
                let (nb, nbag, d_act) = emit_kacz(
                    nb,
                    bag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    t,
                    l_dn.in_dim,
                    l_dn.out_dim,
                    r,
                    it_dn,
                    cfg.spd_steps,
                    cfg.ridge,
                    cfg.deflate,
                    x_act,
                    y_dn,
                    dx_cur,
                    l_dn.kacz,
                    l_dn.kacz_v,
                    cfg.kacz_vel,
                    &ridx,
                    ctrl,
                    g_scale1,
                )?;
                let (nb, nbag) = emit_update(
                    nb,
                    nbag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    l_dn,
                    g_dn,
                    t,
                    x_act,
                    dx_cur,
                    cfg.mode,
                    cfg.polar_steps,
                    cfg.metric_gs,
                    cfg.momentum,
                    cfg.mnd_beta,
                    cfg.mona_beta,
                    cfg.decay,
                    cfg.ridge,
                    ctrl,
                    g_scale1,
                )?;
                b = nb;
                bag = nbag;

                let v_gu = make_view(&[u64::from(t), u64::from(gu)], "d_gu")?;
                let v_ggu = make_view(&[u64::from(l_gu.in_dim), u64::from(gu)], "ggu")?;
                let (nb, d_gu) = b.scratch(BlockLayout::f32(), v_gu, ArenaLane::Compute);
                let (nb, g_gu) = nb.scratch(BlockLayout::f32(), v_ggu, ArenaLane::Compute);
                let nb = nb.step(kstep(
                    "swiglu_gh3",
                    s_gh,
                    vec![("t", t), ("ff", ff_dim), ("gu", gu)],
                    vec![cfg.gh_sigma],
                    vec![pre_gu, d_act],
                    vec![d_gu],
                    true,
                ));
                let (nb, nbag) = emit_gemm(
                    nb,
                    bag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    true,
                    false,
                    1.0,
                    1,
                    l_gu.in_dim,
                    gu,
                    t,
                    x_norm,
                    d_gu,
                    g_gu,
                )?;
                bag = nbag;
                let it_gu = pick_iters(l_gu.in_dim, t, r, cfg.kacz_iters);
                let (nb, nbag, dx_n) = emit_kacz(
                    nb,
                    bag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    t,
                    l_gu.in_dim,
                    gu,
                    r,
                    it_gu,
                    cfg.spd_steps,
                    cfg.ridge,
                    cfg.deflate,
                    x_norm,
                    pre_gu,
                    d_gu,
                    l_gu.kacz,
                    l_gu.kacz_v,
                    cfg.kacz_vel,
                    &ridx,
                    ctrl,
                    g_scale1,
                )?;
                let (nb, nbag) = emit_update(
                    nb,
                    nbag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    l_gu,
                    g_gu,
                    t,
                    x_norm,
                    d_gu,
                    cfg.mode,
                    cfg.polar_steps,
                    cfg.metric_gs,
                    cfg.momentum,
                    cfg.mnd_beta,
                    cfg.mona_beta,
                    cfg.decay,
                    cfg.ridge,
                    ctrl,
                    g_scale1,
                )?;
                b = nb;
                bag = nbag;

                let (nb, ndot) = b.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
                let (nb, dm) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
                let (nb, ngw) = nb.scratch(BlockLayout::f32(), vd, ArenaLane::Compute);
                let (nb, nw1) = nb.linear(nm.w)?;
                let (nb, dx_nxt) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
                b = nb
                    .step(kstep(
                        "rms_tangent",
                        s_rmst,
                        vec![("m", t), ("n", d)],
                        vec![inv_d, RMS_EPS],
                        vec![x_in, nm.w, dx_n, ss],
                        vec![ndot, dm],
                        true,
                    ))
                    .step(kstep(
                        "norm_grad",
                        s_ng,
                        vec![("d", d), ("t", t)],
                        vec![inv_d, RMS_EPS],
                        vec![x_in, dx_n, ss],
                        vec![ngw],
                        true,
                    ))
                    .step(kstep(
                        "gated_norm",
                        s_gn,
                        vec![("d", d)],
                        vec![],
                        vec![nm.w, ngw, ctrl, g_scale1],
                        vec![nw1],
                        true,
                    ))
                    .step(kstep(
                        "axpby",
                        s_ax,
                        vec![("m", t), ("n", d)],
                        vec![1.0, 1.0, 0.0],
                        vec![dx_cur, dm],
                        vec![dx_nxt],
                        true,
                    ));
                dx_cur = dx_nxt;
            }
            SavedBlock::Attn {
                norm_idx,
                qkv_idx,
                out_idx,
                x_in,
                ss,
                x_norm,
                y_qkv,
                q,
                k,
                v: v_act,
                out_ht,
                lse_ht,
                x_attn,
                y_out,
            } => {
                let at = attn_tables.ok_or("missing AttnTables")?;
                let (qh, kvh, hd) = (at.q_heads, at.kv_heads, at.head_dim);
                let ht = qh * t;
                let kvt = kvh * t;
                let attn_scale = (1.0 / Real::sqrt(f64::from(hd))) as f32;
                let l_out = linears[out_idx];
                let l_qkv = linears[qkv_idx];
                let nm = norms[norm_idx];
                let qc = l_qkv.out_dim;

                let attn_dt = if at.fold.is_none() {
                    low_attn(cfg.gemm_dtype)
                } else {
                    None
                };
                let attn_lay = if attn_dt.is_some() {
                    BlockLayout::f16()
                } else {
                    BlockLayout::f32()
                };
                let unp_spec = unpack_dt(attn_dt);
                let unp_nm = unp_spec.name;
                let fdot_spec = fdot_dt(attn_dt);
                let fdot_nm = fdot_spec.name;
                let fpull_spec = fpull_dt(true, attn_dt, gemm_sched);
                let fpull_nm = fpull_spec.name;
                let join_spec = join_dt(attn_dt);
                let join_nm = join_spec.name;
                let (nbag, s_unp) = bag.def(unp_spec);
                let (nbag, s_fdot) = nbag.def(fdot_spec);
                let (nbag, s_fpull) = nbag.def(fpull_spec);
                let (nbag, s_join) = nbag.def(join_spec);
                bag = nbag;

                let v_go = make_view(&[u64::from(l_out.in_dim), u64::from(l_out.out_dim)], "gout")?;
                let (nb, g_out) = b.scratch(BlockLayout::f32(), v_go, ArenaLane::Compute);
                let (nb, nbag) = emit_gemm(
                    nb,
                    bag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    true,
                    false,
                    1.0,
                    1,
                    l_out.in_dim,
                    l_out.out_dim,
                    t,
                    x_attn,
                    dx_cur,
                    g_out,
                )?;
                bag = nbag;
                let it_o = pick_iters(l_out.in_dim, t, r, cfg.kacz_iters);
                let (nb, nbag, d_attn) = emit_kacz(
                    nb,
                    bag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    t,
                    l_out.in_dim,
                    l_out.out_dim,
                    r,
                    it_o,
                    cfg.spd_steps,
                    cfg.ridge,
                    cfg.deflate,
                    x_attn,
                    y_out,
                    dx_cur,
                    l_out.kacz,
                    l_out.kacz_v,
                    cfg.kacz_vel,
                    &ridx,
                    ctrl,
                    g_scale1,
                )?;
                let (nb, nbag) = emit_update(
                    nb,
                    nbag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    l_out,
                    g_out,
                    t,
                    x_attn,
                    dx_cur,
                    cfg.mode,
                    cfg.polar_steps,
                    cfg.metric_gs,
                    cfg.momentum,
                    cfg.mnd_beta,
                    cfg.mona_beta,
                    cfg.decay,
                    cfg.ridge,
                    ctrl,
                    g_scale1,
                )?;
                b = nb;
                bag = nbag;

                let v_htd = make_view(&[u64::from(ht), u64::from(hd)], "dhtd")?;
                let v_kvtd = make_view(&[u64::from(kvt), u64::from(hd)], "dkvtd")?;
                let v_ht = make_view(&[u64::from(ht)], "dht")?;
                let v_qc = make_view(&[u64::from(t), u64::from(qc)], "dqkv")?;
                let v_gqkv = make_view(&[u64::from(l_qkv.in_dim), u64::from(qc)], "gqkv")?;

                let (nb, d_o) = b.scratch(attn_lay, v_htd, ArenaLane::Compute);
                let (nb, d_dot) = nb.scratch(BlockLayout::f32(), v_ht, ArenaLane::Compute);
                let (nb, dq) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
                let (nb, dk_q) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
                let (nb, dv_q) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);

                b = nb
                    .step(kstep(
                        unp_nm,
                        s_unp,
                        vec![("ht", ht), ("t", t), ("d", d), ("hd", hd)],
                        vec![],
                        vec![d_attn, at.ht_h, at.ht_t],
                        vec![d_o],
                        true,
                    ))
                    .step(kstep(
                        fdot_nm,
                        s_fdot,
                        vec![("ht", ht), ("hd", hd)],
                        vec![],
                        vec![out_ht, d_o],
                        vec![d_dot],
                        true,
                    ))
                    .step(kstep(
                        fpull_nm,
                        s_fpull,
                        vec![
                            ("heads", qh),
                            ("kv_heads", qh),
                            ("seq_q", t),
                            ("seq_kv", t),
                            ("head_dim", hd),
                            ("block_size", t),
                            ("sel_k", 1),
                        ],
                        vec![attn_scale],
                        vec![q, k, v_act, d_o, tokens, lse_ht, d_dot],
                        vec![dq, dk_q, dv_q],
                        true,
                    ));

                let (dk_kv, dv_kv) = if let Some(fold_id) = at.fold {
                    let (nb, dk_f) = b.scratch(BlockLayout::f32(), v_kvtd, ArenaLane::Compute);
                    let (nb, dv_f) = nb.scratch(BlockLayout::f32(), v_kvtd, ArenaLane::Compute);
                    let thd = t * hd;
                    b = nb
                        .step(kstep(
                            "bgemm_nn",
                            s_nn,
                            vec![("batch", 1), ("m", kvh), ("n", thd), ("k", qh)],
                            vec![1.0],
                            vec![fold_id, dk_q],
                            vec![dk_f],
                            true,
                        ))
                        .step(kstep(
                            "bgemm_nn",
                            s_nn,
                            vec![("batch", 1), ("m", kvh), ("n", thd), ("k", qh)],
                            vec![1.0],
                            vec![fold_id, dv_q],
                            vec![dv_f],
                            true,
                        ));
                    (dk_f, dv_f)
                } else {
                    (dk_q, dv_q)
                };

                let (nb, dqkv) = b.scratch(BlockLayout::f32(), v_qc, ArenaLane::Compute);
                let (nb, g_qkv) = nb.scratch(BlockLayout::f32(), v_gqkv, ArenaLane::Compute);
                let nb = nb.step(kstep(
                    join_nm,
                    s_join,
                    vec![("t", t), ("qc", qc), ("ht", ht), ("kvt", kvt), ("hd", hd)],
                    vec![],
                    vec![
                        dq, dk_kv, dv_kv, at.ckind, at.chead, at.cdim, at.cpair, at.cisgn, at.rcos,
                        at.rsin,
                    ],
                    vec![dqkv],
                    true,
                ));
                let (nb, nbag) = emit_gemm(
                    nb,
                    bag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    true,
                    false,
                    1.0,
                    1,
                    l_qkv.in_dim,
                    qc,
                    t,
                    x_norm,
                    dqkv,
                    g_qkv,
                )?;
                let it_q = pick_iters(l_qkv.in_dim, t, r, cfg.kacz_iters);
                let (nb, nbag, dx_n) = emit_kacz(
                    nb,
                    nbag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    t,
                    l_qkv.in_dim,
                    qc,
                    r,
                    it_q,
                    cfg.spd_steps,
                    cfg.ridge,
                    cfg.deflate,
                    x_norm,
                    y_qkv,
                    dqkv,
                    l_qkv.kacz,
                    l_qkv.kacz_v,
                    cfg.kacz_vel,
                    &ridx,
                    ctrl,
                    g_scale1,
                )?;
                let (nb, nbag) = emit_update(
                    nb,
                    nbag,
                    &mut casts,
                    gemm_sched,
                    cfg.gemm_dtype,
                    l_qkv,
                    g_qkv,
                    t,
                    x_norm,
                    dqkv,
                    cfg.mode,
                    cfg.polar_steps,
                    cfg.metric_gs,
                    cfg.momentum,
                    cfg.mnd_beta,
                    cfg.mona_beta,
                    cfg.decay,
                    cfg.ridge,
                    ctrl,
                    g_scale1,
                )?;
                b = nb;
                bag = nbag;

                let (nb, ndot) = b.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
                let (nb, dm) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
                let (nb, ngw) = nb.scratch(BlockLayout::f32(), vd, ArenaLane::Compute);
                let (nb, nw1) = nb.linear(nm.w)?;
                let (nb, dx_nxt) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
                b = nb
                    .step(kstep(
                        "rms_tangent",
                        s_rmst,
                        vec![("m", t), ("n", d)],
                        vec![inv_d, RMS_EPS],
                        vec![x_in, nm.w, dx_n, ss],
                        vec![ndot, dm],
                        true,
                    ))
                    .step(kstep(
                        "norm_grad",
                        s_ng,
                        vec![("d", d), ("t", t)],
                        vec![inv_d, RMS_EPS],
                        vec![x_in, dx_n, ss],
                        vec![ngw],
                        true,
                    ))
                    .step(kstep(
                        "gated_norm",
                        s_gn,
                        vec![("d", d)],
                        vec![],
                        vec![nm.w, ngw, ctrl, g_scale1],
                        vec![nw1],
                        true,
                    ))
                    .step(kstep(
                        "axpby",
                        s_ax,
                        vec![("m", t), ("n", d)],
                        vec![1.0, 1.0, 0.0],
                        vec![dx_cur, dm],
                        vec![dx_nxt],
                        true,
                    ));
                dx_cur = dx_nxt;
            }
        }
    }

    // Zero-atomic CSR input-embedding belief scatter-add (`dx_cur [T, D]` ->
    // `g_emb_t [D, V]`) followed by transpose `[D, V] -> [V, D]` and either
    // zero-second-moment `TiedAlias` clipped-row LMO (`cfg.tied_cap > 0`) or
    // legacy gated Polya--Gamma natural-precision tied-embedding update.
    let (bag, s_csr) = bag.def(ops::lbl_accum());
    let (bag, s_flip) = bag.def(mat_flip());
    let (nb, g_emb) = b.scratch(BlockLayout::f32(), v_emb, ArenaLane::Compute);
    let nb = nb
        .step(kstep(
            "lbl_accum",
            s_csr,
            vec![
                ("width", d),
                ("vocab", v),
                ("slots", t),
                ("tokens", t),
                ("pairs", t),
            ],
            vec![1.0],
            vec![g_emb_t, csr_uniq, dx_cur, csr_off, csr_cnt, csr_rows],
            vec![g_emb_t],
            true,
        ))
        .step(kstep(
            "mat_flip",
            s_flip,
            vec![("n", v), ("m", d)],
            vec![],
            vec![g_emb_t],
            vec![g_emb],
            true,
        ));
    let (b, bag) = if cfg.tied_cap > 0.0 {
        let (bag, s_mom) = bag.def(gated_mom());
        let (nb, emb_mom1) = nb.linear(emb_mom0)?;
        let (nb, b_emb) = nb.scratch(BlockLayout::f32(), v_emb, ArenaLane::Compute);
        let nb = nb.step(kstep(
            "gated_mom",
            s_mom,
            vec![("m", v), ("n", d)],
            vec![cfg.embed_beta],
            vec![g_emb, emb_mom0, g_scale1],
            vec![emb_mom1, b_emb],
            true,
        ));
        emit_tied(
            nb,
            bag,
            v,
            d,
            embed0,
            b_emb,
            cfg.tied_cap,
            TIED_RIDGE,
            cfg.decay,
            ctrl,
            g_scale1,
        )?
    } else {
        let (bag, s_csq) = bag.def(col_sqema());
        let (bag, s_gp) = bag.def(gated_polya());
        let (nb, emb_bp) = nb.scratch(BlockLayout::f32(), vd, ArenaLane::Compute);
        let (nb, emb_prec1) = nb.linear(emb_prec0)?;
        let (nb, embed1) = nb.linear(embed0)?;
        let (nb, emb_mom1) = nb.linear(emb_mom0)?;
        let nb = nb
            .step(kstep(
                "col_sqema",
                s_csq,
                vec![("n", d), ("m", v)],
                vec![cfg.embed_beta],
                vec![g_emb, emb_prec0, g_scale1],
                vec![emb_bp, emb_prec1],
                true,
            ))
            .step(kstep(
                "gated_polya",
                s_gp,
                vec![("m", v), ("n", d)],
                vec![cfg.embed_beta, cfg.embed_ridge, CTRL_ELR as f32, cfg.decay],
                vec![embed0, emb_mom0, g_emb, emb_prec1, ctrl, g_scale1],
                vec![embed1, emb_mom1],
                true,
            ));
        (nb, bag)
    };

    let (fsteps, fspecs, fused_pairs, eval_steps) =
        fuse_split(b.steps().to_vec(), b.values(), bag.items, eval_steps)?;
    let b = b.with_steps(fsteps);
    let raw_barriers = b.barrier_count();
    let plan = b.compile()?;
    let barriers_cut = raw_barriers.saturating_sub(plan.barrier_count());
    Ok(TrainPlan {
        plan,
        specs: fspecs,
        slots: TrainSlots {
            tokens,
            labels,
            csr_uniq,
            csr_off,
            csr_cnt,
            csr_rows,
            ctrl,
            g_ema: g_ema0,
            g_bk: g_bk0,
            g_scale: g_scale0,
            g_acc: g_acc0,
            nll: nll0,
            embed: embed0,
            emb_mom: emb_mom0,
            emb_prec: emb_prec0,
            ro_kacz,
            final_norm,
            norms,
            linears,
            ridx,
            attn: attn_tables,
        },
        eval_steps,
        fused_pairs,
        barriers_cut,
        seq: t,
        width: d,
        vocab: v,
        layers: layers.max(1),
        kacz_rows: r,
    })
}

impl TrainPlan {
    /// Seeds all Transformer weights, sets Kaczmarz duals strictly to zero
    /// (`0-W^T`), initializes `MND` variance EMAs to `1.0`, and writes constant
    /// RoPE / head-routing tables once.
    pub fn init_state<T: Target>(
        &self,
        st: &mut State<T>,
        seed: u64,
        lr: f32,
        elr: f32,
    ) -> Result<(), T::Err> {
        let rng = SplitMix(seed ^ 0x517c_c1b7_2722_0a95);
        let emb_std = 0.02f32;
        let (mut rng, emb) = rng.vec_normal((self.vocab as usize) * (self.width as usize), emb_std);
        st.write_f32(self.slots.embed, &emb)?;
        st.write_f32(self.slots.emb_prec, &vec![1.0f32; self.width as usize])?;
        st.write_f32(self.slots.final_norm.w, &vec![1.0f32; self.width as usize])?;
        for nm in &self.slots.norms {
            st.write_f32(nm.w, &vec![1.0f32; nm.dim as usize])?;
        }
        let res_scale = (1.0 / Real::sqrt(2.0 * f64::from(self.layers))) as f32;
        for lin in &self.slots.linears {
            let base = (1.0 / Real::sqrt(f64::from(lin.in_dim.max(1)))) as f32;
            let std = if lin.residual { base * res_scale } else { base };
            let (nrng, w) = rng.vec_normal((lin.in_dim as usize) * (lin.out_dim as usize), std);
            rng = nrng;
            st.write_f32(lin.w, &w)?;
            if let Some(kv) = lin.kacz_v {
                st.write_f32(
                    kv,
                    &vec![0.0f32; (lin.in_dim as usize) * (lin.out_dim as usize)],
                )?;
            }
            if let Some(rv) = lin.row_v {
                st.write_f32(rv, &vec![0.0f32; lin.in_dim as usize])?;
            }
            if let Some(cv) = lin.col_v {
                st.write_f32(cv, &vec![0.0f32; lin.out_dim as usize])?;
            }
            if let Some(p) = lin.prec {
                st.write_f32(p, &vec![1.0f32; lin.out_dim as usize])?;
            }
            if let Some(sp) = lin.spike_l {
                init_spike(st, sp)?;
            }
            if let Some(sp) = lin.spike_r {
                init_spike(st, sp)?;
            }
            if let Some(rmt) = lin.rmt {
                init_rmt(st, rmt)?;
            }
            if let Some(ac) = lin.ada_c {
                st.write_f32(ac, &[0.0])?;
            }
        }
        if let Some(at) = self.slots.attn {
            write_tables(st, at, self.seq, self.width)?;
        }
        st.write_f32(self.slots.g_scale, &[1.0])?;
        let z_csr = vec![0u32; self.seq as usize];
        st.write_u32(self.slots.csr_uniq, &z_csr)?;
        st.write_u32(self.slots.csr_off, &z_csr)?;
        st.write_u32(self.slots.csr_cnt, &z_csr)?;
        st.write_u32(self.slots.csr_rows, &z_csr)?;
        self.set_lr(st, lr, elr, 0.0)?;
        self.rotate_kacz(st, 0)
    }

    /// Writes `(tokens, labels)` and their zero-atomic CSR index arrays
    /// (`csr_uniq`, `csr_off`, `csr_cnt`, `csr_rows`, padded to static length
    /// `seq` with `cnt = 0` so `CudaGraph` never recaptures).
    pub fn write_batch<T: Target>(
        &self,
        st: &mut State<T>,
        tokens: &[u32],
        labels: &[u32],
    ) -> Result<(), T::Err> {
        st.write_u32(self.slots.tokens, tokens)?;
        st.write_u32(self.slots.labels, labels)?;
        let cap = self.seq as usize;
        let csr = token_csr(tokens, self.vocab as usize);
        let mut uniq = csr.uniq;
        let mut off = csr.off;
        let mut cnt = csr.cnt;
        let mut rows = csr.rows;
        uniq.resize(cap, 0);
        off.resize(cap, 0);
        cnt.resize(cap, 0);
        rows.resize(cap, 0);
        st.write_u32(self.slots.csr_uniq, &uniq)?;
        st.write_u32(self.slots.csr_off, &off)?;
        st.write_u32(self.slots.csr_cnt, &cnt)?;
        st.write_u32(self.slots.csr_rows, &rows)
    }

    /// Updates device-resident `ctrl` learning rates (`32 B` write, zero
    /// `CudaGraph` recapture).
    pub fn set_lr<T: Target>(
        &self,
        st: &mut State<T>,
        lr: f32,
        elr: f32,
        phase: f32,
    ) -> Result<(), T::Err> {
        let mut v = [0.0f32; CTRL_LEN];
        v[CTRL_LR] = lr;
        v[CTRL_ELR] = elr;
        v[CTRL_ACC] = 1.0;
        v[CTRL_PHASE] = phase;
        v[CTRL_SCALE] = 1.0;
        v[CTRL_BETA] = 0.9;
        v[CTRL_DECAY] = 0.01;
        v[CTRL_RIDGE] = DUAL_RIDGE;
        st.write_f32(self.slots.ctrl, &v)
    }

    /// Rotates the disjoint `r`-row Kaczmarz token blocks across `[0..seq)`.
    pub fn rotate_kacz<T: Target>(&self, st: &mut State<T>, step: u64) -> Result<(), T::Err> {
        let r = self.kacz_rows;
        let t = self.seq.max(1);
        let n_blk = self.slots.ridx.len() as u64;
        let mut buf = Vec::with_capacity(r as usize);
        for (bi, &slot) in self.slots.ridx.iter().enumerate() {
            buf.clear();
            let base = ((step.wrapping_mul(n_blk) + bi as u64) * u64::from(r)) % u64::from(t);
            for i in 0..r {
                buf.push(((base + u64::from(i)) % u64::from(t)) as u32);
            }
            st.write_u32(slot, &buf)?;
        }
        Ok(())
    }

    /// Evaluates forward-only mean NLL over `(tokens, labels)` without running
    /// backward, `ctrl_guard`, Kaczmarz, or optimizer kernels (strictly zero
    /// mutation of persistent weights, duals, momentum, MND, or guard state).
    pub fn eval_loss<T: Target>(
        &self,
        mut st: State<T>,
        tokens: &[u32],
        labels: &[u32],
    ) -> Result<(State<T>, f64), T::Err> {
        st.write_u32(self.slots.tokens, tokens)?;
        st.write_u32(self.slots.labels, labels)?;
        st = st.run_prefix(self.eval_steps)?;
        let nll = st.read_f32(self.slots.nll, self.seq as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / f64::from(self.seq.max(1));
        Ok((st, mean))
    }
}

// =========================================================================
// Non-Smooth Composite Moreau Proximal Multi-Layer Network (`lower_prox`)
// =========================================================================

/// Shape of a multi-layer non-smooth classifier (`Sign` / `Relu` / `Clamp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProxShape {
    pub seq: u32,
    pub dim: u32,
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
}

/// Configuration for [`lower_prox`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProxCfg {
    pub kind: ProxKind,
    pub mode: OptMode,
    pub pull: PullMode,
    pub gamma: f32,
    pub gamma_p: f32,
    pub tgt_step: f32,
    pub kacz_rows: u32,
    pub kacz_iters: u32,
    pub spd_steps: u32,
    pub ridge: f32,
    pub momentum: f32,
    pub mnd_beta: f32,
    pub decay: f32,
    pub kron_rank: u32,
    pub polar_steps: u32,
    pub gemm_dtype: Option<DType>,
}

impl Default for ProxCfg {
    fn default() -> Self {
        Self {
            kind: ProxKind::Sign,
            mode: OptMode::MndPolar,
            pull: PullMode::Kacz,
            gamma: 1.0,
            gamma_p: 4.0,
            tgt_step: 2.5,
            kacz_rows: 32,
            kacz_iters: 2,
            spd_steps: 20,
            ridge: DUAL_RIDGE,
            momentum: 0.8,
            mnd_beta: 0.9,
            decay: 0.0,
            kron_rank: 32,
            polar_steps: 5,
            gemm_dtype: Some(DType::Bf16),
        }
    }
}

/// Persistent SSA handles exposed by [`lower_prox`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProxSlots {
    pub x: ValId,
    pub labels: ValId,
    pub ctrl: ValId,
    pub g_ema: ValId,
    pub g_bk: ValId,
    pub g_scale: ValId,
    pub g_acc: ValId,
    pub nll: ValId,
    pub hidden: Vec<LinSlots>,
    pub head: LinSlots,
    pub ridx: Vec<ValId>,
}

/// Compiled non-smooth Moreau proximal network runnable on `Cpu`, `Metal`, and
/// `Cuda`.
#[derive(Clone, Debug)]
pub struct ProxPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: ProxSlots,
    pub shape: ProxShape,
    pub kacz_rows: u32,
}

/// Lowers a multi-layer discontinuous network (`ProxKind::{Sign, Relu, Clamp}`)
/// trained with exact 1D composite Moreau proximal pullbacks (`prox_step`) and
/// `0-W^T` Dual Block Kaczmarz (`spd_tiny`) — zero derivatives, zero Stein
/// smoothing, zero straight-through estimators.
pub fn lower_prox(
    shape: ProxShape,
    cfg: ProxCfg,
    gemm_sched: TileSchedule,
) -> Result<ProxPlan, String> {
    if shape.seq == 0
        || shape.dim == 0
        || shape.hidden == 0
        || shape.layers == 0
        || shape.vocab == 0
        || !cfg.tgt_step.is_finite()
        || cfg.tgt_step <= 0.0
        || !cfg.gamma.is_finite()
        || cfg.gamma <= 0.0
        || !cfg.gamma_p.is_finite()
        || cfg.gamma_p <= 0.0
        || !cfg.ridge.is_finite()
        || cfg.ridge < 0.0
    {
        return Err(format!("invalid lower_prox config: {shape:?} {cfg:?}"));
    }
    let (t, d, h, v) = (shape.seq, shape.dim, shape.hidden, shape.vocab);
    let r = cfg.kacz_rows.clamp(1, 32).min(t);
    let iters = cfg.kacz_iters.max(1);

    let vx = make_view(&[u64::from(t), u64::from(d)], "px_x")?;
    let vt = make_view(&[u64::from(t)], "px_t")?;
    let v1 = make_view(&[1], "px_1")?;
    let vc = make_view(&[CTRL_LEN as u64], "px_ctrl")?;
    let vth = make_view(&[u64::from(t), u64::from(h)], "px_h")?;
    let vtv = make_view(&[u64::from(t), u64::from(v)], "px_v")?;
    let vr = make_view(&[u64::from(r)], "px_r")?;

    let (b, x) =
        PlanBuilder::new("prox_train").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
    let (b, labels) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, ctrl) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
    let (b, g_ema0) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, g_bk0) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, g_scale0) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, g_acc0) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (mut b, nll0) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);

    let mut ridx = Vec::with_capacity(iters as usize);
    for _ in 0..iters {
        let (nb, ri) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        b = nb;
        ridx.push(ri);
    }

    let mut hidden = Vec::with_capacity(shape.layers as usize);
    for l in 0..shape.layers {
        let in_d = if l == 0 { d } else { h };
        let (nb, lin) = alloc_lin(
            b,
            in_d,
            h,
            false,
            cfg.mode,
            false,
            cfg.kron_rank,
            false,
            false,
        )?;
        b = nb;
        hidden.push(lin);
    }
    let (nb, head) = alloc_lin(b, h, v, false, cfg.mode, false, cfg.kron_rank, false, false)?;
    b = nb;

    let mut bag = SpecBag::new();
    let mut casts = CastCache::new();
    let (nbag, s_ax) = bag.def(ops::axpby());
    let (nbag, s_lmax) = nbag.def(ops::lse_max());
    let (nbag, s_lrow) = nbag.def(ops::lse_row());
    let (nbag, s_nll) = nbag.def(ops::nll_loss());
    let (nbag, s_sdel) = nbag.def(ops::softmax_delta());
    let (nbag, s_vsum) = nbag.def(vec_sum());
    let (nbag, s_guard) = nbag.def(belief::ctrl_guard("ctrl_guard"));
    let (fwd_nm, prx_nm) = match cfg.kind {
        ProxKind::Sign => ("prox_fwd_s", "prox_step_s"),
        ProxKind::Relu => ("prox_fwd_r", "prox_step_r"),
        ProxKind::Clamp => ("prox_fwd_c", "prox_step_c"),
    };
    let (nbag, s_pfwd) = nbag.def(prox_fwd(cfg.kind, fwd_nm));
    let (nbag, s_pbwd) = nbag.def(belief::prox_step(cfg.kind, prx_nm));
    bag = nbag;

    let mut acts = Vec::with_capacity(shape.layers as usize);
    let mut cur = x;
    for &lin in &hidden {
        let (nb, y0) = b.scratch(BlockLayout::f32(), vth, ArenaLane::Compute);
        let (nb, z0) = nb.scratch(BlockLayout::f32(), vth, ArenaLane::Compute);
        let (nb, nbag) = emit_gemm(
            nb,
            bag,
            &mut casts,
            gemm_sched,
            cfg.gemm_dtype,
            false,
            false,
            1.0,
            1,
            t,
            h,
            lin.in_dim,
            cur,
            lin.w,
            y0,
        )?;
        b = nb.step(kstep(
            fwd_nm,
            s_pfwd,
            vec![("m", t), ("n", h)],
            vec![],
            vec![y0],
            vec![z0],
            true,
        ));
        bag = nbag;
        acts.push((cur, y0, z0));
        cur = z0;
    }

    let inv_t = 1.0 / (t as f32);
    let (nb, logits) = b.scratch(BlockLayout::f32(), vtv, ArenaLane::Compute);
    let (nb, lmax) = nb.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, lsum) = nb.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, lse) = nb.scratch(BlockLayout::f32(), vt, ArenaLane::Compute);
    let (nb, nll1) = nb.linear(nll0)?;
    let (nb, loss_sum) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
    let (nb, g_ema1) = nb.linear(g_ema0)?;
    let (nb, g_bk1) = nb.linear(g_bk0)?;
    let (nb, g_scale1) = nb.linear(g_scale0)?;
    let (nb, g_acc1) = nb.linear(g_acc0)?;
    let (nb, delta) = nb.scratch(BlockLayout::f32(), vtv, ArenaLane::Compute);
    let v_gh = make_view(&[u64::from(h), u64::from(v)], "px_gh")?;
    let (nb, g_head) = nb.scratch(BlockLayout::f32(), v_gh, ArenaLane::Compute);
    let (nb, nbag) = emit_gemm(
        nb,
        bag,
        &mut casts,
        gemm_sched,
        cfg.gemm_dtype,
        false,
        false,
        1.0,
        1,
        t,
        v,
        h,
        cur,
        head.w,
        logits,
    )?;
    let nb = nb
        .step(kstep(
            "lse_max",
            s_lmax,
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits],
            vec![lmax],
            true,
        ))
        .step(kstep(
            "lse_row",
            s_lrow,
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits, lmax],
            vec![lsum, lse],
            true,
        ))
        .step(kstep(
            "nll_loss",
            s_nll,
            vec![("m", t), ("n", v)],
            vec![],
            vec![logits, lse, labels],
            vec![nll1],
            true,
        ))
        .step(kstep(
            "vec_sum",
            s_vsum,
            vec![("n", t)],
            vec![1.0],
            vec![nll1],
            vec![loss_sum],
            true,
        ))
        .step(kstep(
            "ctrl_guard",
            s_guard,
            vec![],
            vec![inv_t, 0.9, 2.5, 0.5],
            vec![loss_sum, g_ema0, g_bk0, g_acc0],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
            true,
        ))
        .step(kstep(
            "softmax_delta",
            s_sdel,
            vec![("m", t), ("n", v)],
            vec![inv_t],
            vec![logits, lse, labels],
            vec![delta],
            true,
        ));
    let (nb, nbag) = emit_gemm(
        nb,
        nbag,
        &mut casts,
        gemm_sched,
        cfg.gemm_dtype,
        true,
        false,
        1.0,
        1,
        h,
        v,
        t,
        cur,
        delta,
        g_head,
    )?;
    b = nb;
    bag = nbag;

    let mut dz = match cfg.pull {
        PullMode::Kacz => {
            let (nb, nbag, dh) = emit_kacz(
                b,
                bag,
                &mut casts,
                gemm_sched,
                cfg.gemm_dtype,
                t,
                h,
                v,
                r,
                iters,
                cfg.spd_steps,
                cfg.ridge,
                false,
                cur,
                logits,
                delta,
                head.kacz,
                None,
                0.0,
                &ridx,
                ctrl,
                g_scale1,
            )?;
            b = nb;
            bag = nbag;
            dh
        }
        PullMode::Expect => {
            let (nb, dh) = b.scratch(BlockLayout::f32(), vth, ArenaLane::Compute);
            let (nb, nbag) = emit_gemm(
                nb,
                bag,
                &mut casts,
                gemm_sched,
                cfg.gemm_dtype,
                false,
                true,
                1.0,
                1,
                t,
                h,
                v,
                delta,
                head.w,
                dh,
            )?;
            bag = nbag;
            b = nb;
            dh
        }
    };
    let (nb, nbag) = emit_update(
        b,
        bag,
        &mut casts,
        gemm_sched,
        cfg.gemm_dtype,
        head,
        g_head,
        t,
        cur,
        delta,
        cfg.mode,
        POLAR.len() as u32,
        false,
        cfg.momentum,
        cfg.mnd_beta,
        None,
        cfg.decay,
        cfg.ridge,
        ctrl,
        g_scale1,
    )?;
    b = nb;
    let mut bag = nbag;
    let rms_scale = Real::sqrt(f64::from(t.saturating_mul(h))) as f32;
    let tgt_gain = -cfg.tgt_step * rms_scale;
    let neg_inv_step = -1.0 / cfg.tgt_step;
    for l in (0..shape.layers as usize).rev() {
        let lin = hidden[l];
        let (x_in, y0, z0) = acts[l];
        let (nb, nbag, dz_hat) = emit_rnorm(b, bag, t, h, MEQ_FLOOR, dz)?;
        bag = nbag;
        let (nb, z_star) = nb.scratch(BlockLayout::f32(), vth, ArenaLane::Compute);
        let (nb, y_star) = nb.scratch(BlockLayout::f32(), vth, ArenaLane::Compute);
        let (nb, move_y) = nb.scratch(BlockLayout::f32(), vth, ArenaLane::Compute);
        let (nb, dy) = nb.scratch(BlockLayout::f32(), vth, ArenaLane::Compute);
        let v_gl = make_view(&[u64::from(lin.in_dim), u64::from(h)], "px_gl")?;
        let (nb, g_l) = nb.scratch(BlockLayout::f32(), v_gl, ArenaLane::Compute);
        let nb = nb
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", t), ("n", h)],
                vec![1.0, tgt_gain, 0.0],
                vec![z0, dz_hat],
                vec![z_star],
                true,
            ))
            .step(kstep(
                prx_nm,
                s_pbwd,
                vec![("m", t), ("n", h)],
                vec![cfg.gamma, cfg.gamma_p],
                vec![y0, z_star],
                vec![y_star, move_y],
                true,
            ))
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", t), ("n", h)],
                vec![neg_inv_step, 0.0, 0.0],
                vec![move_y, move_y],
                vec![dy],
                true,
            ));
        let (nb, nbag) = emit_gemm(
            nb,
            bag,
            &mut casts,
            gemm_sched,
            cfg.gemm_dtype,
            true,
            false,
            1.0,
            1,
            lin.in_dim,
            h,
            t,
            x_in,
            dy,
            g_l,
        )?;
        b = nb;
        bag = nbag;
        if l > 0 {
            let (nb, nbag, dx_prev) = emit_kacz(
                b,
                bag,
                &mut casts,
                gemm_sched,
                cfg.gemm_dtype,
                t,
                lin.in_dim,
                h,
                r,
                iters,
                cfg.spd_steps,
                cfg.ridge,
                false,
                x_in,
                y0,
                dy,
                lin.kacz,
                None,
                0.0,
                &ridx,
                ctrl,
                g_scale1,
            )?;
            b = nb;
            bag = nbag;
            dz = dx_prev;
        }
        let (nb, nbag) = emit_update(
            b,
            bag,
            &mut casts,
            gemm_sched,
            cfg.gemm_dtype,
            lin,
            g_l,
            t,
            x_in,
            dy,
            cfg.mode,
            POLAR.len() as u32,
            false,
            cfg.momentum,
            cfg.mnd_beta,
            None,
            cfg.decay,
            cfg.ridge,
            ctrl,
            g_scale1,
        )?;
        b = nb;
        bag = nbag;
    }

    let (fsteps, fspecs, _) = fuse_plan(b.steps().to_vec(), b.values(), bag.items)?;
    let plan = b.with_steps(fsteps).compile()?;
    Ok(ProxPlan {
        plan,
        specs: fspecs,
        slots: ProxSlots {
            x,
            labels,
            ctrl,
            g_ema: g_ema0,
            g_bk: g_bk0,
            g_scale: g_scale0,
            g_acc: g_acc0,
            nll: nll0,
            hidden,
            head,
            ridx,
        },
        shape,
        kacz_rows: r,
    })
}

impl ProxPlan {
    /// Seeds weights with `B = 0` (`0-W^T`) and writes initial Kaczmarz blocks.
    pub fn init_state<T: Target>(
        &self,
        st: &mut State<T>,
        seed: u64,
        lr: f32,
    ) -> Result<(), T::Err> {
        let mut rng = SplitMix(seed ^ 0xa076_1d64_78bd_642f);
        for lin in self
            .slots
            .hidden
            .iter()
            .chain(core::iter::once(&self.slots.head))
        {
            let std = (0.5 / Real::sqrt(f64::from(lin.in_dim.max(1)))) as f32;
            let (nrng, w) = rng.vec_normal((lin.in_dim as usize) * (lin.out_dim as usize), std);
            rng = nrng;
            st.write_f32(lin.w, &w)?;
            if let Some(kv) = lin.kacz_v {
                st.write_f32(
                    kv,
                    &vec![0.0f32; (lin.in_dim as usize) * (lin.out_dim as usize)],
                )?;
            }
            if let Some(rv) = lin.row_v {
                st.write_f32(rv, &vec![0.0f32; lin.in_dim as usize])?;
            }
            if let Some(cv) = lin.col_v {
                st.write_f32(cv, &vec![0.0f32; lin.out_dim as usize])?;
            }
            if let Some(p) = lin.prec {
                st.write_f32(p, &vec![1.0f32; lin.out_dim as usize])?;
            }
            if let Some(sp) = lin.spike_l {
                init_spike(st, sp)?;
            }
            if let Some(sp) = lin.spike_r {
                init_spike(st, sp)?;
            }
            if let Some(rmt) = lin.rmt {
                init_rmt(st, rmt)?;
            }
            if let Some(ac) = lin.ada_c {
                st.write_f32(ac, &[0.0])?;
            }
        }
        let mut cvec = [0.0f32; CTRL_LEN];
        cvec[CTRL_LR] = lr;
        cvec[CTRL_ELR] = lr;
        cvec[CTRL_SCALE] = 1.0;
        st.write_f32(self.slots.ctrl, &cvec)?;
        st.write_f32(self.slots.g_scale, &[1.0])?;
        let r = self.kacz_rows;
        let t = self.shape.seq.max(1);
        for (bi, &slot) in self.slots.ridx.iter().enumerate() {
            let rows: Vec<u32> = (0..r).map(|i| (bi as u32 * r + i) % t).collect();
            st.write_u32(slot, &rows)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::ir::{hlo, metal, tileir};
    use crate::semantics::target::Cpu;

    #[test]
    fn train_emit() {
        let specs = canonical_train();
        let env = [
            ("r", 8),
            ("t", 16),
            ("n", 16),
            ("m", 16),
            ("d", 16),
            ("ht", 32),
            ("kvt", 16),
            ("qc", 32),
            ("qh", 2),
            ("kvh", 1),
            ("hd", 8),
            ("ff", 32),
            ("gu", 64),
        ];
        for spec in &specs {
            spec.validate().expect(spec.name);
            let _ = hlo::emit_hlo(spec, &env).expect(spec.name);
            for sm in [80u32, 90, 100] {
                let _ =
                    tileir::emit_bytecode(spec, sm, tileir::TileIrVersion::V13_3).expect(spec.name);
            }
        }
        let prog = crate::semantics::ir::Program {
            name: "train_all",
            kernels: specs,
        };
        let msl = metal::emit_program(&prog).unwrap();
        assert!(msl.contains("qkv_rope"));
        assert!(msl.contains("swiglu_gh3"));
    }

    #[test]
    fn train_gqa() {
        let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
        let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
        for (mode, pull, mona) in [
            (OptMode::MndPolar, PullMode::Expect, Some(0.8)),
            (OptMode::MndDiag, PullMode::Expect, None),
            (OptMode::Polar, PullMode::Kacz, None),
            (OptMode::Polya, PullMode::Expect, None),
            (OptMode::KronPolar, PullMode::Kacz, None),
            (OptMode::KronDiag, PullMode::Expect, None),
        ] {
            let mut cfg = TrainCfg::for_seq(16, mode);
            cfg.pull = pull;
            cfg.mona_beta = mona;
            cfg.kacz_rows = 8;
            cfg.kacz_iters = 2;
            let tp = lower_train(&g, cfg, TileSchedule::default()).expect("lower_train");
            let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).expect("state");
            let lr = match mode {
                OptMode::MndDiag | OptMode::KronDiag => 0.03,
                OptMode::Polya => 0.08,
                _ => 0.05,
            };
            tp.init_state(&mut st, 42, lr, 0.15).expect("init");
            tp.write_batch(&mut st, &tokens, &labels).expect("batch");
            // Verify FlashAttn lower_eval matches TrainPlan::eval_loss.
            if matches!(mode, OptMode::KronPolar) {
                let ep = lower_eval(&g, 16, TileSchedule::default(), cfg.gemm_dtype)
                    .expect("lower_eval");
                let mut es = State::new(Cpu, ep.plan.clone(), &ep.specs, Vec::new()).expect("es");
                ep.sync_train(&mut es, &tp, &st).expect("sync");
                let (ns, t_eval) = tp.eval_loss(st, &tokens, &labels).expect("t_eval");
                st = ns;
                let (_es, f_eval) = ep.eval_loss(es, &tokens, &labels).expect("f_eval");
                assert!(
                    (t_eval - f_eval).abs() < 1.0e-3,
                    "lower_eval FlashAttn mismatch: train={t_eval} flash={f_eval}"
                );
            }
            // Cold-start Kaczmarz duals with lr = 0.
            tp.set_lr(&mut st, 0.0, 0.0, 0.0).expect("zero lr");
            for w in 0..2u64 {
                tp.rotate_kacz(&mut st, w).expect("rot");
                st = st.run().expect("warm");
            }
            let l0: f32 = st
                .read_f32(tp.slots.nll, 16)
                .expect("nll0")
                .iter()
                .sum::<f32>()
                / 16.0;
            tp.set_lr(&mut st, lr, 0.15, 1.0).expect("lr");
            for s in 0..8u64 {
                tp.rotate_kacz(&mut st, s + 2).expect("rot");
                st = st.run().expect("step");
            }
            let l1: f32 = st
                .read_f32(tp.slots.nll, 16)
                .expect("nll1")
                .iter()
                .sum::<f32>()
                / 16.0;
            assert!(
                l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
                "mode={mode:?} pull={pull:?} expected drop: l0={l0:.4} l1={l1:.4}"
            );
        }
    }

    #[test]
    fn prox_sign() {
        let shape = ProxShape {
            seq: 32,
            dim: 8,
            hidden: 16,
            layers: 2,
            vocab: 4,
        };
        let cfg = ProxCfg {
            kind: ProxKind::Sign,
            mode: OptMode::MndPolar,
            pull: PullMode::Kacz,
            gamma: 1.0,
            gamma_p: 4.0,
            tgt_step: 2.5,
            kacz_rows: 16,
            kacz_iters: 2,
            ..ProxCfg::default()
        };
        let pp = lower_prox(shape, cfg, TileSchedule::default()).expect("lower_prox");
        let mut st = State::new(Cpu, pp.plan.clone(), &pp.specs, Vec::new()).expect("state");
        pp.init_state(&mut st, 7, 0.05).expect("init");
        let mut x = vec![0.0f32; 32 * 8];
        let mut labels = vec![0u32; 32];
        for i in 0..32 {
            let cls = (i % 4) as u32;
            labels[i] = cls;
            for c_i in 0..8 {
                let sig = if c_i / 2 == cls as usize { 1.0 } else { -0.5 };
                x[i * 8 + c_i] = sig + 0.1 * ((i * 11 + c_i * 3) as f32).sin();
            }
        }
        st.write_f32(pp.slots.x, &x).expect("x");
        st.write_u32(pp.slots.labels, &labels).expect("lbl");
        let w0_before = st.read_f32(pp.slots.hidden[0].w, 8 * 16).expect("w0");
        st = st.run().expect("step 0");
        let l0: f32 = st
            .read_f32(pp.slots.nll, 32)
            .expect("nll0")
            .iter()
            .sum::<f32>()
            / 32.0;
        let mut best = l0;
        for _ in 0..15 {
            st = st.run().expect("step");
            let ls: f32 = st
                .read_f32(pp.slots.nll, 32)
                .expect("nll")
                .iter()
                .sum::<f32>()
                / 32.0;
            assert!(ls.is_finite(), "Sign step non-finite loss: {ls}");
            best = best.min(ls);
        }
        let l1 = best;
        let w0_after = st.read_f32(pp.slots.hidden[0].w, 8 * 16).expect("w0a");
        let moved = w0_before
            .iter()
            .zip(w0_after.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            moved > 1.0e-2,
            "Sign hidden layer failed to move across zero-derivative plateau: max_dw={moved}"
        );
        assert!(
            l0.is_finite() && l1.is_finite() && l1 < l0 - 0.2,
            "Sign network failed to descend: l0={l0:.4} l1={l1:.4}"
        );
    }

    #[test]
    fn rope_adjoint() {
        use crate::semantics::ir::cpu::eval_kernel;

        for (seq, qh, kvh, hd) in [(1u32, 2u32, 2u32, 4u32), (7, 4, 4, 8), (17, 6, 2, 8)] {
            let ht = qh * seq;
            let kvt = kvh * seq;
            let qc = (qh + 2 * kvh) * hd;
            let mut ht_h = Vec::with_capacity(ht as usize);
            let mut ht_t = Vec::with_capacity(ht as usize);
            let mut ht_kvh = Vec::with_capacity(ht as usize);
            for h in 0..qh {
                let kv = (h * kvh) / qh;
                for ti in 0..seq {
                    ht_h.push(h);
                    ht_t.push(ti);
                    ht_kvh.push(kv);
                }
            }
            let mut pair_c = Vec::with_capacity(hd as usize);
            let mut pair_s = Vec::with_capacity(hd as usize);
            for c_i in 0..hd {
                pair_c.push(if c_i % 2 == 0 { c_i + 1 } else { c_i - 1 });
                pair_s.push(if c_i % 2 == 0 { -1.0f32 } else { 1.0f32 });
            }
            let ln_base = Real::ln(ROPE_BASE);
            let mut rcos = Vec::with_capacity((seq * hd) as usize);
            let mut rsin = Vec::with_capacity((seq * hd) as usize);
            for ti in 0..seq {
                for c_i in 0..hd {
                    let pair = (c_i / 2) * 2;
                    let inv_f = Real::exp(-f64::from(pair) / f64::from(hd) * ln_base);
                    let ang = f64::from(ti) * inv_f;
                    rcos.push(Real::cos(ang) as f32);
                    rsin.push(Real::sin(ang) as f32);
                }
            }
            let mut ckind = Vec::with_capacity(qc as usize);
            let mut chead = Vec::with_capacity(qc as usize);
            let mut cdim = Vec::with_capacity(qc as usize);
            let mut cpair = Vec::with_capacity(qc as usize);
            let mut cisgn = Vec::with_capacity(qc as usize);
            for h in 0..qh {
                for c_i in 0..hd {
                    ckind.push(0);
                    chead.push(h);
                    cdim.push(c_i);
                    cpair.push(pair_c[c_i as usize]);
                    cisgn.push(-pair_s[c_i as usize]);
                }
            }
            for kind in 1..=2u32 {
                for kv in 0..kvh {
                    for c_i in 0..hd {
                        ckind.push(kind);
                        chead.push(kv);
                        cdim.push(c_i);
                        cpair.push(pair_c[c_i as usize]);
                        cisgn.push(-pair_s[c_i as usize]);
                    }
                }
            }
            let rng = SplitMix(12345 ^ u64::from(seq * 100 + qh * 10 + kvh));
            let (rng, x) = rng.vec_normal((seq * qc) as usize, 1.0);
            let (rng, dq) = rng.vec_normal((ht * hd) as usize, 1.0);
            let (rng, dk_q) = rng.vec_normal((ht * hd) as usize, 1.0);
            let (_, dv_q) = rng.vec_normal((ht * hd) as usize, 1.0);

            // Forward: qkv_rope(x) -> (q, k, v).
            let mut bf = vec![
                x.clone(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                pair_s,
                rcos.clone(),
                rsin.clone(),
                vec![0.0; (ht * hd) as usize],
                vec![0.0; (ht * hd) as usize],
                vec![0.0; (ht * hd) as usize],
            ];
            let uf = vec![
                Vec::new(),
                ht_h,
                ht_t,
                ht_kvh,
                pair_c,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ];
            eval_kernel(
                &qkv_rope(),
                &[
                    ("ht", ht),
                    ("t", seq),
                    ("qc", qc),
                    ("qh", qh),
                    ("kvh", kvh),
                    ("hd", hd),
                ],
                &[],
                &mut bf,
                &uf,
            )
            .unwrap();
            let lhs: f64 = bf[8]
                .iter()
                .zip(&dq)
                .chain(bf[9].iter().zip(&dk_q))
                .chain(bf[10].iter().zip(&dv_q))
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();

            // GQA fold [kvh, qh] @ [qh, t*hd] -> [kvh*t, hd].
            let (dk_kv, dv_kv) = if kvh < qh {
                let mut fmat = vec![0.0f32; (kvh * qh) as usize];
                for h in 0..qh {
                    let kv = (h * kvh) / qh;
                    fmat[(kv * qh + h) as usize] = 1.0;
                }
                let gemm = ops::bgemm(false, false, false, TileSchedule::default());
                let z3 = vec![Vec::<u32>::new(); 3];
                let env_f = [("batch", 1), ("m", kvh), ("n", seq * hd), ("k", qh)];
                let mut bk = vec![fmat.clone(), dk_q.clone(), vec![0.0; (kvt * hd) as usize]];
                eval_kernel(&gemm, &env_f, &[1.0], &mut bk, &z3).unwrap();
                let mut bv = vec![fmat, dv_q.clone(), vec![0.0; (kvt * hd) as usize]];
                eval_kernel(&gemm, &env_f, &[1.0], &mut bv, &z3).unwrap();
                (bk[2].clone(), bv[2].clone())
            } else {
                (dk_q, dv_q)
            };

            let mut bb = vec![
                dq,
                dk_kv,
                dv_kv,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                cisgn,
                rcos,
                rsin,
                vec![0.0; (seq * qc) as usize],
            ];
            let ub = vec![
                Vec::new(),
                Vec::new(),
                Vec::new(),
                ckind,
                chead,
                cdim,
                cpair,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ];
            eval_kernel(
                &dqkv_join(),
                &[("t", seq), ("qc", qc), ("ht", ht), ("kvt", kvt), ("hd", hd)],
                &[],
                &mut bb,
                &ub,
            )
            .unwrap();
            let rhs: f64 = x
                .iter()
                .zip(&bb[10])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let rel = (lhs - rhs).abs() / (1.0 + lhs.abs());
            assert!(
                rel < 1.0e-5,
                "qkv_rope/dqkv_join adjoint mismatch (seq={seq} qh={qh} kvh={kvh}): lhs={lhs} rhs={rhs} rel={rel}"
            );
        }
    }

    #[test]
    fn swiglu_gh() {
        use crate::semantics::ir::cpu::eval_kernel;

        let sigma = 0.05f32;
        let g_vals = [-2.0f32, -0.5, 0.0, 0.7, 2.5];
        let u_vals = [1.2f32, -0.8, 0.5, 1.7, -1.1];
        let da_vals = [0.6f32, -1.3, 0.9, -0.4, 1.5];
        let mut gu = Vec::with_capacity(10);
        gu.extend_from_slice(&g_vals);
        gu.extend_from_slice(&u_vals);
        let mut bs = vec![gu, da_vals.to_vec(), vec![0.0; 10]];
        eval_kernel(
            &swiglu_pull(),
            &[("t", 1), ("ff", 5), ("gu", 10)],
            &[sigma],
            &mut bs,
            &vec![Vec::new(); 3],
        )
        .unwrap();
        // Compare against exact 5-point Gauss-Hermite expectation in f64.
        let gh5 = belief::Order::Gh5.nodes();
        for i in 0..5 {
            let g = f64::from(g_vals[i]);
            let u = f64::from(u_vals[i]);
            let da = f64::from(da_vals[i]);
            let s = f64::from(sigma);
            let mut m1 = 0.0f64;
            let mut cov = 0.0f64;
            for &(tk, wk, _) in gh5 {
                let z = g + s * f64::from(tk);
                let silu = z / (1.0 + Real::exp(-z));
                m1 += f64::from(wk) * silu;
                cov += f64::from(wk) * f64::from(tk) * silu;
            }
            let want_dg = da * u * (cov / s);
            let want_du = da * m1;
            assert!(
                (f64::from(bs[2][i]) - want_dg).abs() < 1e-4,
                "swiglu_pull d_gate[{i}]: got={} want={want_dg}",
                bs[2][i]
            );
            assert!(
                (f64::from(bs[2][5 + i]) - want_du).abs() < 1e-4,
                "swiglu_pull d_up[{i}]: got={} want={want_du}",
                bs[2][5 + i]
            );
        }
    }

    #[test]
    fn guard_pure() {
        let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
        let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
        let mut cfg = TrainCfg::for_seq(16, OptMode::MndDiag);
        cfg.pull = PullMode::Kacz;
        cfg.mona_beta = Some(0.8);
        cfg.kacz_rows = 8;
        cfg.kacz_iters = 2;
        cfg.kacz_vel = 0.25;
        cfg.guard_spike = 1.05;
        let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();

        // Strict 0-W^T verification: NO step after `eval_steps` reads `lin.w`
        // for any linear layer (or `embed` for `PullMode::Kacz`) except the
        // parameter update (`gated_step` / `gated_polya`) itself.
        for (idx, step) in tp.plan.steps.iter().enumerate().skip(tp.eval_steps) {
            let PlanOp::Kernel { name, .. } = step.op else {
                continue;
            };
            let updates_val = |v: ValId| {
                step.writes
                    .iter()
                    .any(|&w| crate::semantics::target::root_val(&tp.plan, w).ok() == Some(v))
            };
            if name != "gated_step" && name != "gated_polya" {
                for lin in &tp.slots.linears {
                    assert!(
                        !step.reads.contains(&lin.w) || updates_val(lin.w),
                        "0-W^T violated at step {idx} ({name}): reads weight {:?}",
                        lin.w
                    );
                }
                assert!(
                    !step.reads.contains(&tp.slots.embed) || updates_val(tp.slots.embed),
                    "PullMode::Kacz 0-W^T violated at step {idx} ({name}): reads embed"
                );
            }
        }

        let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
        tp.init_state(&mut st, 77, 0.05, 0.1).unwrap();
        tp.write_batch(&mut st, &tokens, &labels).unwrap();
        // Force a spike (warmed EMA = 0.5, loss ~ 3.2 > 1.05 * 0.5).
        st.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
        st.write_f32(tp.slots.g_acc, &[1.0]).unwrap();

        let wl = tp.slots.linears[0];
        let wlen = (wl.in_dim * wl.out_dim) as usize;
        let elen = (tp.vocab * tp.width) as usize;
        let snap = |s: &State<Cpu>| {
            (
                s.read_f32(wl.w, wlen).unwrap(),
                s.read_f32(wl.mom, wlen).unwrap(),
                s.read_f32(wl.kacz, wlen).unwrap(),
                s.read_f32(wl.kacz_v.unwrap(), wlen).unwrap(),
                s.read_f32(wl.row_v.unwrap(), wl.in_dim as usize).unwrap(),
                s.read_f32(wl.col_v.unwrap(), wl.out_dim as usize).unwrap(),
                s.read_f32(wl.mona.unwrap(), wlen).unwrap(),
                s.read_f32(tp.slots.embed, elen).unwrap(),
                s.read_f32(tp.slots.emb_mom, elen).unwrap(),
                s.read_f32(tp.slots.emb_prec, tp.width as usize).unwrap(),
                s.read_f32(tp.slots.ro_kacz.unwrap(), elen).unwrap(),
            )
        };
        let pre = snap(&st);
        st = st.run().unwrap();
        assert_eq!(st.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
        assert_eq!(st.read_f32(tp.slots.g_bk, 1).unwrap()[0], 1.0);
        assert_eq!(
            snap(&st),
            pre,
            "ctrl_guard spike skip must keep ALL persistent optimizer/dual state bit-identical"
        );

        // Verify `eval_loss` leaves ALL persistent state (including guard
        // slots) bit-identical.
        let ema_b = st.read_f32(tp.slots.g_ema, 1).unwrap();
        let bk_b = st.read_f32(tp.slots.g_bk, 1).unwrap();
        let acc_b = st.read_f32(tp.slots.g_acc, 1).unwrap();
        let vtok: Vec<u32> = (0..16).map(|i| (i * 7 + 5) % 24).collect();
        let vlbl: Vec<u32> = (0..16).map(|i| (i * 7 + 6) % 24).collect();
        let (st2, vl) = tp.eval_loss(st, &vtok, &vlbl).unwrap();
        assert!(vl.is_finite() && vl > 0.0);
        assert_eq!(snap(&st2), pre, "eval_loss mutated optimizer/dual state");
        assert_eq!(st2.read_f32(tp.slots.g_ema, 1).unwrap(), ema_b);
        assert_eq!(st2.read_f32(tp.slots.g_bk, 1).unwrap(), bk_b);
        assert_eq!(st2.read_f32(tp.slots.g_acc, 1).unwrap(), acc_b);
    }

    #[test]
    fn mnd_center() {
        use crate::semantics::ir::cpu::eval_kernel;

        // Constant gradient g with steady-state mom = g / (1 - mu): centered
        // variance with mscale = 1 - mu must equal 0 (clamped to VAR_FLOOR).
        let mu = 0.9f32;
        let mscale = 1.0 - mu;
        let g = vec![2.0f32, -3.0, 4.0, -1.0, 5.0, -2.0];
        let mom: Vec<f32> = g.iter().map(|&v| v / mscale).collect();
        let mut br = vec![
            g.clone(),
            mom.clone(),
            vec![0.0; 2],
            vec![1.0; 2],
            vec![1.0],
        ];
        eval_kernel(
            &mnd_grows(),
            &[("m", 2), ("n", 3)],
            &[0.0, mscale],
            &mut br,
            &vec![Vec::new(); 5],
        )
        .unwrap();
        assert!(
            br[2].iter().all(|&v| v.abs() < 1e-6),
            "centered batch_v={:?}",
            br[2]
        );
        assert!(
            br[3].iter().all(|&v| (v - MND_FLOOR).abs() < 1e-20),
            "centered row_v={:?}",
            br[3]
        );
        // With gscale=0, row_v must stay bit-identical even if grad is NaN.
        let mut br_nan = vec![
            vec![f32::NAN; 6],
            mom,
            vec![0.0; 2],
            vec![2.5, 3.5],
            vec![0.0],
        ];
        eval_kernel(
            &mnd_grows(),
            &[("m", 2), ("n", 3)],
            &[0.9, mscale],
            &mut br_nan,
            &vec![Vec::new(); 5],
        )
        .unwrap();
        assert_eq!(br_nan[3], vec![2.5, 3.5]);
    }

    #[test]
    fn mnd_warmup() {
        use crate::semantics::ir::cpu::eval_kernel;

        // Zero-initialized row_v/col_v must activate on step 1 even for tiny
        // (~1e-6) centered gradient variances with beta = 0.95 (no 1.0 init
        // swamp and no 1e-6 floor collapse).
        let g = vec![1.0e-3f32, 1.0e-3, 1.0e-4, 1.0e-4];
        let zero_m = vec![0.0f32; 4];
        let mut br = vec![
            g.clone(),
            zero_m.clone(),
            vec![0.0; 2],
            vec![0.0; 2],
            vec![1.0],
        ];
        eval_kernel(
            &mnd_grows(),
            &[("m", 2), ("n", 2)],
            &[0.95, 0.1],
            &mut br,
            &vec![Vec::new(); 5],
        )
        .unwrap();
        let rm = 0.5 * (br[3][0] + br[3][1]);
        let ratio = br[3][0] / br[3][1];
        assert!(
            (ratio - 100.0).abs() < 1e-3,
            "step-1 row variance ratio collapsed: rv={:?} ratio={ratio}",
            br[3]
        );
        let mut ba = vec![
            vec![1.0f32; 4],
            br[3].clone(),
            vec![rm, rm],
            vec![rm],
            vec![rm],
            vec![0.0; 4],
        ];
        eval_kernel(
            &mnd_apply(),
            &[("m", 2), ("n", 2)],
            &[MND_EPS],
            &mut ba,
            &vec![Vec::new(); 6],
        )
        .unwrap();
        // Row 0 has 100x larger variance than row 1 -> 100^{-1/4} = 1/sqrt(10).
        let f_ratio = ba[5][2] / ba[5][0];
        let want = (100.0f32).powf(0.25);
        assert!(
            (f_ratio - want).abs() < 1e-4,
            "mnd_apply ratio={f_ratio} want={want} dst={:?}",
            ba[5]
        );
        // Zero gradient -> both rows sit at MND_FLOOR -> exact identity 1.0.
        let mut bz = vec![
            zero_m.clone(),
            zero_m,
            vec![0.0; 2],
            vec![0.0; 2],
            vec![1.0],
        ];
        eval_kernel(
            &mnd_grows(),
            &[("m", 2), ("n", 2)],
            &[0.95, 0.1],
            &mut bz,
            &vec![Vec::new(); 5],
        )
        .unwrap();
        let mut bi = vec![
            vec![3.0f32; 4],
            bz[3].clone(),
            bz[3].clone(),
            vec![MND_FLOOR],
            vec![MND_FLOOR],
            vec![0.0; 4],
        ];
        eval_kernel(
            &mnd_apply(),
            &[("m", 2), ("n", 2)],
            &[MND_EPS],
            &mut bi,
            &vec![Vec::new(); 6],
        )
        .unwrap();
        assert!(
            bi[5].iter().all(|&v| (v - 3.0).abs() < 1e-6),
            "bi={:?}",
            bi[5]
        );
        // Extreme ratios clamp symmetrically into [0.1, 10.0].
        let mut bc = vec![
            vec![1.0f32; 4],
            vec![1.0e-12, 1.0e6],
            vec![1.0e-12, 1.0e6],
            vec![1.0],
            vec![1.0],
            vec![0.0; 4],
        ];
        eval_kernel(
            &mnd_apply(),
            &[("m", 2), ("n", 2)],
            &[MND_EPS],
            &mut bc,
            &vec![Vec::new(); 6],
        )
        .unwrap();
        assert!((bc[5][0] - 10.0).abs() < 1e-5, "lo clamp={}", bc[5][0]);
        assert!((bc[5][3] - 0.1).abs() < 1e-6, "hi clamp={}", bc[5][3]);
    }

    #[test]
    fn rnorm_exact() {
        use crate::semantics::ir::cpu::eval_kernel;

        let (m, n) = (5u32, 7u32);
        let x: Vec<f32> = (0..(m * n))
            .map(|i| ((i as f32) * 0.37 - 3.1).sin() * 2.5)
            .collect();
        let mut ref_b = vec![x.clone(), vec![0.0], vec![0.0; x.len()]];
        eval_kernel(
            &ops::muon_norm(),
            &[("n", m * n)],
            &[MEQ_FLOOR],
            &mut ref_b,
            &vec![Vec::new(); 3],
        )
        .unwrap();
        let mut r_b = vec![x.clone(), vec![0.0; m as usize]];
        eval_kernel(
            &row_ssq(),
            &[("m", m), ("n", n)],
            &[],
            &mut r_b,
            &vec![Vec::new(); 2],
        )
        .unwrap();
        let mut s_b = vec![r_b[1].clone(), vec![0.0]];
        eval_kernel(
            &vec_sum(),
            &[("n", m)],
            &[1.0],
            &mut s_b,
            &vec![Vec::new(); 2],
        )
        .unwrap();
        let mut o_b = vec![x, s_b[1].clone(), vec![0.0; (m * n) as usize]];
        eval_kernel(
            &mat_rnorm(),
            &[("m", m), ("n", n)],
            &[MEQ_FLOOR],
            &mut o_b,
            &vec![Vec::new(); 3],
        )
        .unwrap();
        let err = o_b[2]
            .iter()
            .zip(&ref_b[2])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-6, "rnorm max err={err}");
        // All-zero input stays finite and zero.
        let mut z_b = vec![vec![0.0; 6], vec![0.0], vec![0.0; 6]];
        eval_kernel(
            &mat_rnorm(),
            &[("m", 2), ("n", 3)],
            &[MEQ_FLOOR],
            &mut z_b,
            &vec![Vec::new(); 3],
        )
        .unwrap();
        assert!(z_b[2].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn prox_edges() {
        use crate::semantics::ir::cpu::eval_kernel;

        // Verify Relu and Clamp exact global minimizer against dense grid
        // search across ties and boundaries.
        for (kind, sigma_fn) in [
            (ProxKind::Relu, (|y: f32| y.max(0.0)) as fn(f32) -> f32),
            (
                ProxKind::Clamp,
                (|y: f32| y.clamp(-1.0, 1.0)) as fn(f32) -> f32,
            ),
        ] {
            let spec = belief::prox_step(kind, "px_chk");
            let ys = [-2.0f32, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0];
            let zs = [-1.5f32, -1.0, 0.0, 0.5, 1.0, 2.0];
            for &y0 in &ys {
                for &z_star in &zs {
                    let mut b = vec![vec![y0], vec![z_star], vec![0.0], vec![0.0]];
                    eval_kernel(
                        &spec,
                        &[("m", 1), ("n", 1)],
                        &[1.0, 3.0],
                        &mut b,
                        &vec![Vec::new(); 4],
                    )
                    .unwrap();
                    let y_got = b[2][0];
                    let cost =
                        |y: f32| 0.5 * (y - y0).powi(2) + 1.5 * (sigma_fn(y) - z_star).powi(2);
                    let mut best_c = cost(y_got);
                    for k in -400..=400 {
                        let cand = k as f32 * 0.01;
                        best_c = best_c.min(cost(cand));
                    }
                    assert!(
                        cost(y_got) <= best_c + 1e-4,
                        "{kind:?} y0={y0} zs={z_star}: got y={y_got} cost={} > best={best_c}",
                        cost(y_got)
                    );
                }
            }
        }
        // Reject invalid gamma <= 0 / gamma_p <= 0.
        let mut bad = ProxCfg::default();
        bad.gamma = 0.0;
        assert!(
            lower_prox(
                ProxShape {
                    seq: 4,
                    dim: 4,
                    hidden: 4,
                    layers: 1,
                    vocab: 2
                },
                bad,
                TileSchedule::default()
            )
            .is_err()
        );
    }

    #[test]
    fn idx_exact() {
        use crate::semantics::ir::cpu::eval_kernel;

        // Verify U32 index > 2^24 (16_777_219) does not lose precision via f32.
        let n = Dim::Sym("n");
        let spec = KernelSpec {
            name: "u32_idx",
            dims: vec!["n"],
            bufs: vec![
                buf("src", DType::F32, Shape::Vec(n), Access::Read),
                buf("idx", DType::U32, Shape::Vec(Dim::Lit(1)), Access::Read),
                buf("dst", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: Dim::Lit(1),
                cols: Dim::Lit(1),
                stores: vec![(
                    2,
                    Expr::load(
                        0,
                        Expr::sub(Expr::load(1, Expr::ConstU32(0)), Expr::ConstU32(16_777_216)),
                    ),
                )],
            },
        };
        let mut f = vec![vec![10.0, 20.0, 30.0, 40.0], Vec::new(), vec![0.0]];
        let u = vec![Vec::new(), vec![16_777_219u32], Vec::new()];
        eval_kernel(&spec, &[("n", 4)], &[], &mut f, &u).unwrap();
        assert_eq!(f[2][0], 40.0, "U32 index > 2^24 rounded via f32!");

        // Verify TileIR rejects ConstU32 > i32::MAX.
        let bad_spec = KernelSpec {
            name: "bad_const",
            dims: vec!["n"],
            bufs: vec![
                buf("src", DType::F32, Shape::Vec(n), Access::Read),
                buf("dst", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: Dim::Lit(1),
                cols: Dim::Lit(1),
                stores: vec![(1, Expr::load(0, Expr::ConstU32(u32::MAX)))],
            },
        };
        assert!(tileir::emit_bytecode(&bad_spec, 90, tileir::TileIrVersion::V13_3).is_err());
    }

    #[test]
    fn specnorm_exact() {
        let env = [("m", 12), ("n", 16)];
        for spec in [mv_init(), mv_row(), mv_col(), mat_snorm()] {
            spec.validate().expect(spec.name);
            let _ = hlo::emit_hlo(&spec, &env).expect(spec.name);
            for sm in [80u32, 90, 100] {
                let _ = tileir::emit_bytecode(&spec, sm, tileir::TileIrVersion::V13_3)
                    .expect(spec.name);
            }
            let _ = metal::emit_program(&crate::semantics::ir::Program {
                name: spec.name,
                kernels: vec![spec],
            })
            .expect("metal program");
        }

        // Run full emit_snorm plan on (1) spiked rank-1 matrix and (2)
        // orthogonal matrix.
        let (rows, cols) = (8u32, 12u32);
        let vx = make_view(&[u64::from(rows), u64::from(cols)], "sx").unwrap();
        let (b, x_in) =
            PlanBuilder::new("sn").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
        let bag = SpecBag::new();
        let (b, bag, y_out) = emit_snorm(b, bag, rows, cols, MEQ_FLOOR, x_in).unwrap();
        let (b, y_slot) = b.persistent(BlockLayout::f32(), vx, Sharding::Replicated);
        let (bag, s_ax) = bag.def(ops::axpby());
        let b = b.step(kstep(
            "axpby",
            s_ax,
            vec![("m", rows), ("n", cols)],
            vec![1.0, 0.0, 0.0],
            vec![y_out, y_out],
            vec![y_slot],
            true,
        ));
        let plan = b.compile().unwrap();

        // Case 1: rank-1 matrix a * b^T -> spectral norm of output must be ~1.0
        // (NOT sqrt(8)).
        let mut mat1 = vec![0.0f32; (rows * cols) as usize];
        let a = [1.0f32, -2.0, 0.5, 1.5, -0.7, 2.2, -1.1, 0.3];
        let bvec = [
            0.4f32, -1.2, 0.8, 1.7, -0.3, 0.9, -1.5, 0.2, 1.1, -0.6, 0.7, -0.9,
        ];
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                mat1[r * cols as usize + c] = 50.0 * a[r] * bvec[c];
            }
        }
        let mut st = State::new(Cpu, plan.clone(), &bag.items, Vec::new()).unwrap();
        st.write_f32(x_in, &mat1).unwrap();
        st = st.run().unwrap();
        let out1 = st.read_f32(y_slot, mat1.len()).unwrap();
        let frob1 = out1.iter().map(|&v| v * v).sum::<f32>().sqrt();
        assert!((frob1 - 1.0).abs() < 1e-3, "rank-1 ||out||_2={frob1}");

        // Case 2: zero matrix -> exact finite zero.
        let zeros = vec![0.0f32; mat1.len()];
        st.write_f32(x_in, &zeros).unwrap();
        st = st.run().unwrap();
        let out0 = st.read_f32(y_slot, mat1.len()).unwrap();
        assert!(out0.iter().all(|&v| v == 0.0), "zero out={out0:?}");

        // Case 3: rows with equal singular values (8x12 partial identity) ->
        // ||out||_F = sqrt(8).
        let mut eye = vec![0.0f32; mat1.len()];
        for i in 0..rows as usize {
            eye[i * cols as usize + i] = 3.0;
        }
        st.write_f32(x_in, &eye).unwrap();
        st = st.run().unwrap();
        let out2 = st.read_f32(y_slot, mat1.len()).unwrap();
        let frob2 = out2.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let want = (rows as f32).sqrt();
        assert!(
            (frob2 - want).abs() < 1e-2,
            "isotropic ||out||_F={frob2} want={want}"
        );
    }

    #[test]
    fn mgs_pythag() {
        let env = [("m", 8), ("n", 12)];
        for spec in [gs_mdot(), gs_edot(), gs_proj(), kacz_pred(), kacz_vupd()] {
            spec.validate().expect(spec.name);
            let _ = hlo::emit_hlo(&spec, &env).expect(spec.name);
            for sm in [80u32, 90, 100] {
                let _ = tileir::emit_bytecode(&spec, sm, tileir::TileIrVersion::V13_3)
                    .expect(spec.name);
            }
            let _ = metal::emit_program(&crate::semantics::ir::Program {
                name: spec.name,
                kernels: vec![spec],
            })
            .expect("metal program");
        }

        // Exact M-orthogonality and Pythagorean M-norm growth under strongly
        // ill-conditioned bi-diagonal MND metric (kappa_diag = 100x).
        let (rows, cols) = (6u32, 10u32);
        let vw = make_view(&[u64::from(rows), u64::from(cols)], "mw").unwrap();
        let vr = make_view(&[u64::from(rows)], "mr").unwrap();
        let vc = make_view(&[u64::from(cols)], "mc").unwrap();
        let v1 = make_view(&[1], "m1").unwrap();

        let (b, w_id) =
            PlanBuilder::new("mgs").persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, o_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, rv_id) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        let (b, cv_id) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, rm_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, cm_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let bag = SpecBag::new();
        let (b, bag, proj_id) = emit_mgs(
            b,
            bag,
            rows,
            cols,
            w_id,
            o_id,
            Some((rv_id, cv_id, rm_id, cm_id)),
        )
        .unwrap();
        let (b, out_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", rows), ("n", cols)],
                vec![1.0, 0.0, 0.0],
                vec![proj_id, proj_id],
                vec![out_id],
                true,
            ))
            .compile()
            .unwrap();

        let rng = SplitMix(0x4d47_5301);
        let (rng, w) = rng.vec_normal((rows * cols) as usize, 1.0);
        let (_, upd) = rng.vec_normal((rows * cols) as usize, 1.0);
        let rv = vec![0.05f32, 0.2, 1.0, 4.0, 20.0, 50.0];
        let cv = vec![0.02f32, 0.1, 0.3, 0.8, 1.5, 3.0, 7.0, 15.0, 30.0, 60.0];
        let rm = rv.iter().sum::<f32>() / (rows as f32);
        let cm = cv.iter().sum::<f32>() / (cols as f32);

        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        st.write_f32(w_id, &w).unwrap();
        st.write_f32(o_id, &upd).unwrap();
        st.write_f32(rv_id, &rv).unwrap();
        st.write_f32(cv_id, &cv).unwrap();
        st.write_f32(rm_id, &[rm]).unwrap();
        st.write_f32(cm_id, &[cm]).unwrap();
        st = st.run().unwrap();
        let proj = st.read_f32(out_id, (rows * cols) as usize).unwrap();

        let mut dot_m = 0.0f64;
        let mut nrm_w = 0.0f64;
        let mut nrm_p = 0.0f64;
        let mut nrm_nxt = 0.0f64;
        let eta = 0.15f64;
        for r in 0..rows as usize {
            let rn = (rv[r] / rm.max(MND_FLOOR)).clamp(MND_EPS, MND_HI);
            for col in 0..cols as usize {
                let cn = (cv[col] / cm.max(MND_FLOOR)).clamp(MND_EPS, MND_HI);
                let wt = f64::from((rn * cn).sqrt());
                let idx = r * (cols as usize) + col;
                let wi = f64::from(w[idx]);
                let pi = f64::from(proj[idx]);
                dot_m += wt * wi * pi;
                nrm_w += wt * wi * wi;
                nrm_p += wt * pi * pi;
                let wn = wi - eta * pi;
                nrm_nxt += wt * wn * wn;
            }
        }
        assert!(
            dot_m.abs() < 1e-4 * nrm_w.sqrt() * nrm_p.sqrt(),
            "MetricGS failed M-orthogonality: dot_m={dot_m:.3e}"
        );
        let pyth = (nrm_nxt - (nrm_w + eta * eta * nrm_p)).abs();
        assert!(
            pyth < 1e-4 * nrm_nxt,
            "MetricGS failed Pythagorean M-norm identity: diff={pyth:.3e}"
        );

        // Verify strict 0-W^T invariance when metric_gs=true: lin.w is ONLY
        // read in parameter-update kernels, never during pullback.
        let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
        let mut cfg = TrainCfg::for_seq(16, OptMode::MndPolar);
        cfg.metric_gs = true;
        cfg.kacz_rows = 8;
        cfg.kacz_iters = 2;
        let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();
        let allowed = [
            "gated_step",
            "gated_polya",
            "gs_mdot",
            "gs_edot",
            "gs_proj",
            "row_ssq",
        ];
        for (idx, step) in tp.plan.steps.iter().enumerate().skip(tp.eval_steps) {
            let PlanOp::Kernel { name, .. } = step.op else {
                continue;
            };
            if !allowed.contains(&name) {
                for lin in &tp.slots.linears {
                    let updates = step.writes.iter().any(|&w| {
                        crate::semantics::target::root_val(&tp.plan, w).ok() == Some(lin.w)
                    });
                    assert!(
                        !step.reads.contains(&lin.w) || updates,
                        "0-W^T violated with metric_gs at step {idx} ({name})"
                    );
                }
            }
        }
    }

    #[test]
    fn kvel_ramp() {
        // Verify 2nd-order velocity-extrapolated KaczVel achieves strictly
        // lower steady-state tracking error than 1st-order Kaczmarz on a moving
        // linear operator W_t = W_0 + t * V (strictly 0-W^T, no W reads).
        let (seq, in_d, out_d, r) = (16u32, 8u32, 6u32, 4u32);
        let vx = make_view(&[u64::from(seq), u64::from(in_d)], "kv_x").unwrap();
        let vy = make_view(&[u64::from(seq), u64::from(out_d)], "kv_y").unwrap();
        let vb = make_view(&[u64::from(out_d), u64::from(in_d)], "kv_b").unwrap();
        let vr = make_view(&[u64::from(r)], "kv_r").unwrap();
        let vc = make_view(&[CTRL_LEN as u64], "kv_c").unwrap();
        let v1 = make_view(&[1], "kv_1").unwrap();

        let run_track = |kappa: f32| -> f64 {
            let (b, x_id) =
                PlanBuilder::new("kv").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
            let (b, y_id) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
            let (b, dy_id) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
            let (b, b_id) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
            let (b, v_id) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
            let (b, r_id) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
            let (b, c_id) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
            let (b, g_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
            let mut casts = CastCache::new();
            let (b, bag, _) = emit_kacz(
                b,
                SpecBag::new(),
                &mut casts,
                TileSchedule::default(),
                None,
                seq,
                in_d,
                out_d,
                r,
                1,
                24,
                1.0e-4,
                false,
                x_id,
                y_id,
                dy_id,
                b_id,
                (kappa > 0.0).then_some(v_id),
                kappa,
                &[r_id],
                c_id,
                g_id,
            )
            .unwrap();
            let plan = b.compile().unwrap();
            let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
            let mut ctrl = [0.0f32; CTRL_LEN];
            ctrl[CTRL_LR] = 0.01;
            st.write_f32(c_id, &ctrl).unwrap();
            st.write_f32(g_id, &[1.0]).unwrap();
            st.write_f32(dy_id, &vec![0.0; (seq * out_d) as usize])
                .unwrap();

            let rng = SplitMix(0x7a71_0001);
            let (rng, mut w) = rng.vec_normal((in_d * out_d) as usize, 1.0);
            let (mut rng, vel) = rng.vec_normal((in_d * out_d) as usize, 0.08);
            // Initialize B = W_0^T to measure pure steady-state tracking lag.
            let mut b0 = vec![0.0f32; (out_d * in_d) as usize];
            for i in 0..in_d as usize {
                for j in 0..out_d as usize {
                    b0[j * (in_d as usize) + i] = w[i * (out_d as usize) + j];
                }
            }
            st.write_f32(b_id, &b0).unwrap();

            let mut err_sum = 0.0f64;
            for step in 0..60u32 {
                for (wi, &vi) in w.iter_mut().zip(&vel) {
                    *wi += vi;
                }
                let (nrng, x) = rng.vec_normal((seq * in_d) as usize, 1.0);
                rng = nrng;
                let mut y = vec![0.0f32; (seq * out_d) as usize];
                for t in 0..seq as usize {
                    for j in 0..out_d as usize {
                        let mut s = 0.0f32;
                        for i in 0..in_d as usize {
                            s += x[t * (in_d as usize) + i] * w[i * (out_d as usize) + j];
                        }
                        y[t * (out_d as usize) + j] = s;
                    }
                }
                let base = (step * r) % seq;
                let ridx: Vec<u32> = (0..r).map(|k| (base + k) % seq).collect();
                st.write_f32(x_id, &x).unwrap();
                st.write_f32(y_id, &y).unwrap();
                st.write_u32(r_id, &ridx).unwrap();
                st = st.run().unwrap();
                if step >= 30 {
                    let b_cur = st.read_f32(b_id, (out_d * in_d) as usize).unwrap();
                    let mut sq = 0.0f64;
                    for i in 0..in_d as usize {
                        for j in 0..out_d as usize {
                            let d = f64::from(
                                b_cur[j * (in_d as usize) + i] - w[i * (out_d as usize) + j],
                            );
                            sq += d * d;
                        }
                    }
                    err_sum += sq.sqrt();
                }
            }
            err_sum / 30.0
        };

        let e0 = run_track(0.0);
        let ev = run_track(0.25);
        assert!(
            ev < 0.25 * e0,
            "Exact alpha-beta KaczVel must crush 1st-order ramp lag: e0={e0:.4} ev={ev:.4}"
        );
    }

    #[test]
    fn tied_kkt() {
        let (v, d) = (5u32, 24u32);
        let cap = 3.0f32;
        let vw = make_view(&[u64::from(v), u64::from(d)], "tk_w").unwrap();
        let vc = make_view(&[CTRL_LEN as u64], "tk_c").unwrap();
        let v1 = make_view(&[1], "tk_1").unwrap();

        let (b, w_id) =
            PlanBuilder::new("tk").persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, b_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, c_id) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, g_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, bag) = emit_tied(
            b,
            SpecBag::new(),
            v,
            d,
            w_id,
            b_id,
            cap,
            TIED_RIDGE,
            0.0,
            c_id,
            g_id,
        )
        .unwrap();
        let plan = b.compile().unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();

        // Row 0: two-stage active-set outlier (j=0 clips on iter 1, j=1 clips
        // on iter 2 since 2 * 3^2 = 18 < 24 = d).
        // Row 1: exact zero row (tiedLmo_zero).
        // Row 2: mild row with no clipped coordinates.
        // Row 3: 100 * Row 0 (Zipf head scale invariance).
        // Row 4: 1e-4 * Row 0 (Zipf tail scale invariance).
        let row0: [f32; 24] = [
            120.0, -40.0, 2.0, -1.5, 1.0, 0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.25, -0.2, 0.15, -0.1,
            0.05, 0.45, -0.35, 0.3, -0.25, 0.2, -0.15, 0.1, -0.05,
        ];
        let mut b_in = vec![0.0f32; (v * d) as usize];
        for j in 0..d as usize {
            b_in[j] = row0[j];
            b_in[d as usize + j] = 0.0;
            b_in[2 * d as usize + j] = if j % 2 == 0 { 0.5 } else { -0.5 };
            b_in[3 * d as usize + j] = 100.0 * row0[j];
            b_in[4 * d as usize + j] = 1.0e-4 * row0[j];
        }
        let mut ctrl = [0.0f32; CTRL_LEN];
        ctrl[CTRL_ELR] = 1.0;
        st.write_f32(w_id, &vec![0.0; (v * d) as usize]).unwrap();
        st.write_f32(b_id, &b_in).unwrap();
        st.write_f32(c_id, &ctrl).unwrap();
        st.write_f32(g_id, &[1.0]).unwrap();
        st = st.run().unwrap();
        // With w_0 = 0, lr = 1, decay = 0: w_1 = -u, so u = -w_1.
        let w_out = st.read_f32(w_id, (v * d) as usize).unwrap();
        let u: Vec<f32> = w_out.iter().map(|&x| -x).collect();

        // Check norm and box constraints for every row.
        for r in 0..v as usize {
            let row = &u[r * d as usize..(r + 1) * d as usize];
            let ssq: f32 = row.iter().map(|&x| x * x).sum();
            let linf = row.iter().map(|&x| x.abs()).fold(0.0f32, f32::max);
            assert!(
                ssq <= (d as f32) + 1.0e-3,
                "row {r} violated ||u||_2^2 <= d: ssq={ssq} d={d}"
            );
            assert!(
                linf <= cap + 1.0e-5,
                "row {r} violated |u_j| <= cap: linf={linf} cap={cap}"
            );
            if r != 1 {
                assert!(
                    (ssq - (d as f32)).abs() < 1.0e-2,
                    "row {r} non-zero KKT norm mismatch: ssq={ssq} want={d}"
                );
            }
        }
        // Row 0 must have clipped entries at +-cap.
        assert!((u[0] - cap).abs() < 1.0e-5, "u[0]={} want={cap}", u[0]);
        assert!((u[1] + cap).abs() < 1.0e-5, "u[1]={} want=-{cap}", u[1]);
        // Exact tiedLmo_zero on zero row.
        assert!(
            u[d as usize..2 * d as usize].iter().all(|&x| x == 0.0),
            "zero row must remain exact 0.0"
        );
        // Exact Zipf scale invariance: tiedLmo(100 * b) == tiedLmo(b) and
        // tiedLmo(1e-4 * b) == tiedLmo(b).
        for j in 0..d as usize {
            let err_hi = (u[3 * d as usize + j] - u[j]).abs();
            let err_lo = (u[4 * d as usize + j] - u[j]).abs();
            assert!(
                err_hi < 1.0e-5,
                "Zipf 100x invariance failed at j={j}: u0={} u100={}",
                u[j],
                u[3 * d as usize + j]
            );
            assert!(
                err_lo < 1.0e-5,
                "Zipf 1e-4x invariance failed at j={j}: u0={} u_lo={}",
                u[j],
                u[4 * d as usize + j]
            );
        }

        // Verify gscale = 0 preserves w bit-identically.
        let w_pre = st.read_f32(w_id, (v * d) as usize).unwrap();
        st.write_f32(g_id, &[0.0]).unwrap();
        st = st.run().unwrap();
        assert_eq!(st.read_f32(w_id, (v * d) as usize).unwrap(), w_pre);

        // Full transformer lowering with tied_cap = 3.0 skips col_sqema /
        // gated_polya and descends cleanly.
        let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
        let mut cfg = TrainCfg::for_seq(16, OptMode::MndPolar);
        cfg.tied_cap = 3.0;
        cfg.kacz_rows = 8;
        cfg.kacz_iters = 2;
        let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();
        assert!(
            tp.specs
                .iter()
                .all(|(s, _)| s.name != "col_sqema" && s.name != "gated_polya"),
            "TiedAlias must skip col_sqema and gated_polya"
        );
        let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
        let mut ts = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
        tp.init_state(&mut ts, 42, 0.0, 0.0).unwrap();
        tp.write_batch(&mut ts, &tokens, &labels).unwrap();
        for w in 0..2u64 {
            tp.rotate_kacz(&mut ts, w).unwrap();
            ts = ts.run().unwrap();
        }
        let l0: f32 = ts.read_f32(tp.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
        tp.set_lr(&mut ts, 0.05, 0.02, 1.0).unwrap();
        for s in 0..8u64 {
            tp.rotate_kacz(&mut ts, s + 2).unwrap();
            ts = ts.run().unwrap();
        }
        let l1: f32 = ts.read_f32(tp.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
        assert!(
            l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
            "TiedAlias transformer failed to descend: l0={l0:.4} l1={l1:.4}"
        );
    }

    #[test]
    fn newton_polar() {
        let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
        let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
        let mut cfg = TrainCfg::for_seq(16, OptMode::NewtonPolar);
        cfg.pull = PullMode::Kacz;
        cfg.kacz_rows = 8;
        cfg.kacz_iters = 2;
        cfg.kron_rank = 8;
        cfg.guard_spike = 1.05;
        let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();

        // Input-only spike allocation: spike_l present, spike_r strictly None.
        for lin in &tp.slots.linears {
            assert!(lin.spike_l.is_some(), "NewtonPolar missing spike_l");
            assert!(lin.spike_r.is_none(), "NewtonPolar must not alloc spike_r");
        }
        // Strict 0-W^T verification.
        for (idx, step) in tp.plan.steps.iter().enumerate().skip(tp.eval_steps) {
            let PlanOp::Kernel { name, .. } = step.op else {
                continue;
            };
            if name != "gated_step" && name != "gated_polya" {
                for lin in &tp.slots.linears {
                    let updates = step.writes.iter().any(|&w| {
                        crate::semantics::target::root_val(&tp.plan, w).ok() == Some(lin.w)
                    });
                    assert!(
                        !step.reads.contains(&lin.w) || updates,
                        "NewtonPolar 0-W^T violated at step {idx} ({name})"
                    );
                }
            }
        }

        // Guard bit-exact reject on spike batch (including all spike_l slots).
        let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
        tp.init_state(&mut st, 77, 0.05, 0.1).unwrap();
        tp.write_batch(&mut st, &tokens, &labels).unwrap();
        st.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
        st.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
        let wl = tp.slots.linears[0];
        let sp = wl.spike_l.unwrap();
        let wlen = (wl.in_dim * wl.out_dim) as usize;
        let ulen = (sp.dim * sp.rank) as usize;
        let rlen = (sp.rank * sp.rank) as usize;
        let snap = |s: &State<Cpu>| {
            (
                s.read_f32(wl.w, wlen).unwrap(),
                s.read_f32(wl.mom, wlen).unwrap(),
                s.read_f32(wl.kacz, wlen).unwrap(),
                s.read_f32(sp.u_mat, ulen).unwrap(),
                s.read_f32(sp.c_mat, rlen).unwrap(),
                s.read_f32(sp.m_mat, rlen).unwrap(),
                s.read_f32(sp.q_orth, rlen).unwrap(),
                s.read_f32(sp.q_core, rlen).unwrap(),
                s.read_f32(sp.p_core_inv, rlen).unwrap(),
                s.read_f32(sp.tau_stats, 1).unwrap(),
            )
        };
        let pre = snap(&st);
        st = st.run().unwrap();
        assert_eq!(st.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
        assert_eq!(snap(&st), pre, "NewtonPolar spike skip mutated state");

        // Descent check on tiny transformer.
        let mut cfg2 = TrainCfg::for_seq(16, OptMode::NewtonPolar);
        cfg2.pull = PullMode::Expect;
        cfg2.kacz_rows = 8;
        cfg2.kacz_iters = 2;
        cfg2.kron_rank = 8;
        let tp2 = lower_train(&g, cfg2, TileSchedule::default()).unwrap();
        let mut st2 = State::new(Cpu, tp2.plan.clone(), &tp2.specs, Vec::new()).unwrap();
        tp2.init_state(&mut st2, 42, 0.0, 0.0).unwrap();
        tp2.write_batch(&mut st2, &tokens, &labels).unwrap();
        for w in 0..2u64 {
            tp2.rotate_kacz(&mut st2, w).unwrap();
            st2 = st2.run().unwrap();
        }
        let l0: f32 = st2.read_f32(tp2.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
        tp2.set_lr(&mut st2, 0.05, 0.15, 1.0).unwrap();
        for s in 0..8u64 {
            tp2.rotate_kacz(&mut st2, s + 2).unwrap();
            st2 = st2.run().unwrap();
        }
        let l1: f32 = st2.read_f32(tp2.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
        assert!(
            l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
            "NewtonPolar failed to descend: l0={l0:.4} l1={l1:.4}"
        );
    }

    #[test]
    fn rmt_zero() {
        let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
        let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
        let mut cfg = TrainCfg::for_seq(16, OptMode::RmtPolar);
        cfg.pull = PullMode::Kacz;
        cfg.kacz_rows = 8;
        cfg.kacz_iters = 2;
        cfg.kron_rank = 8;
        cfg.guard_spike = 1.05;
        let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();

        // RMT slots present, zero SpikeSlots, zero dense Polar Express.
        for lin in &tp.slots.linears {
            assert!(lin.rmt.is_some(), "RmtPolar missing rmt slots");
            assert!(lin.spike_l.is_none(), "RmtPolar must not alloc spike_l");
            assert!(lin.spike_r.is_none(), "RmtPolar must not alloc spike_r");
        }
        // Strict 0-W^T verification.
        for (idx, step) in tp.plan.steps.iter().enumerate().skip(tp.eval_steps) {
            let PlanOp::Kernel { name, .. } = step.op else {
                continue;
            };
            if name != "gated_step" && name != "gated_polya" {
                for lin in &tp.slots.linears {
                    let updates = step.writes.iter().any(|&w| {
                        crate::semantics::target::root_val(&tp.plan, w).ok() == Some(lin.w)
                    });
                    assert!(
                        !step.reads.contains(&lin.w) || updates,
                        "RmtPolar 0-W^T violated at step {idx} ({name})"
                    );
                }
            }
        }

        // Guard bit-exact reject on spike batch (including row_v and q_mat).
        let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
        tp.init_state(&mut st, 77, 0.05, 0.1).unwrap();
        tp.write_batch(&mut st, &tokens, &labels).unwrap();
        st.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
        st.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
        let wl = tp.slots.linears[0];
        let wlen = (wl.in_dim as usize) * (wl.out_dim as usize);
        let rmt = wl.rmt.unwrap();
        let rlen = (rmt.dim as usize) * (rmt.rank as usize);
        assert!(wl.row_v.is_none() && wl.col_v.is_none());
        let snap = |s: &State<Cpu>| {
            (
                s.read_f32(wl.w, wlen).unwrap(),
                s.read_f32(wl.mom, wlen).unwrap(),
                s.read_f32(wl.kacz, wlen).unwrap(),
                s.read_f32(rmt.q_mat, rlen).unwrap(),
            )
        };
        let pre = snap(&st);
        st = st.run().unwrap();
        assert_eq!(st.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
        assert_eq!(snap(&st), pre, "RmtPolar spike skip mutated state");

        // Descent check on tiny transformer.
        let mut cfg2 = TrainCfg::for_seq(16, OptMode::RmtPolar);
        cfg2.pull = PullMode::Expect;
        cfg2.kacz_rows = 8;
        cfg2.kacz_iters = 2;
        cfg2.kron_rank = 8;
        let tp2 = lower_train(&g, cfg2, TileSchedule::default()).unwrap();
        let mut st2 = State::new(Cpu, tp2.plan.clone(), &tp2.specs, Vec::new()).unwrap();
        tp2.init_state(&mut st2, 42, 0.0, 0.0).unwrap();
        tp2.write_batch(&mut st2, &tokens, &labels).unwrap();
        for w in 0..2u64 {
            tp2.rotate_kacz(&mut st2, w).unwrap();
            st2 = st2.run().unwrap();
        }
        let l0: f32 = st2.read_f32(tp2.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
        tp2.set_lr(&mut st2, 0.05, 0.15, 1.0).unwrap();
        for s in 0..8u64 {
            tp2.rotate_kacz(&mut st2, s + 2).unwrap();
            st2 = st2.run().unwrap();
        }
        let l1: f32 = st2.read_f32(tp2.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
        assert!(
            l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
            "RmtPolar failed to descend: l0={l0:.4} l1={l1:.4}"
        );
    }

    #[test]
    fn adans_scale() {
        use crate::semantics::ir::cpu::eval_kernel;

        // 1. Exact recurrence C_{t+1} = beta * C_t + (1 - beta) * ||G_t||_F, first-step
        //    seeding from 0, and bit-exact gscale=0 / NaN preserve.
        let beta = 0.9f32;
        let mut c_cur = 0.0f32;
        let norms = [10.0f32, 10.0, 20.0, 20.0];
        let mut want = 0.0f32;
        for &gn in &norms {
            let mut bs = vec![vec![gn * gn], vec![c_cur], vec![1.0]];
            eval_kernel(&ada_scale(), &[], &[beta], &mut bs, &vec![Vec::new(); 3]).unwrap();
            want = if want > 0.0 {
                beta * want + (1.0 - beta) * gn
            } else {
                gn
            };
            c_cur = bs[1][0];
            assert!(
                (c_cur - want).abs() < 1.0e-5,
                "ada_scale mismatch: got={c_cur} want={want}"
            );
        }
        // gscale = 0 preserves c_old bit-identically even on NaN ssq.
        let mut bs_zero = vec![vec![f32::NAN], vec![c_cur], vec![0.0]];
        eval_kernel(
            &ada_scale(),
            &[],
            &[beta],
            &mut bs_zero,
            &vec![Vec::new(); 3],
        )
        .unwrap();
        assert_eq!(bs_zero[1][0].to_bits(), c_cur.to_bits());

        // 2. Alternating gradients (+G, -G): momentum M_t cancels (||M_t||_F <<
        //    ||G||_F), while AdaNs keeps C_t = ||G||_F so mat_anorm scales by 1 / C_t
        //    (||out||_F < 0.25) instead of collapsing to ||M_t||_F!
        let (rows, cols) = (4u32, 4u32);
        let vw = make_view(&[u64::from(rows), u64::from(cols)], "ad_w").unwrap();
        let v1 = make_view(&[1], "ad_1").unwrap();
        let (b, src_id) =
            PlanBuilder::new("ad").persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, c_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, out_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, bag, norm_id) =
            emit_anorm(b, SpecBag::new(), rows, cols, MEQ_FLOOR, src_id, c_id).unwrap();
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", rows), ("n", cols)],
                vec![1.0, 0.0, 0.0],
                vec![norm_id, norm_id],
                vec![out_id],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();

        // Alternating +g / -g with ||g||_F = 16.0 -> small momentum ||m||_F =
        // 1.6.
        let g_norm = 16.0f32;
        let m_small = vec![0.4f32; 16]; // ||m||_F = 1.6 = 0.1 * g_norm
        st.write_f32(src_id, &m_small).unwrap();
        st.write_f32(c_id, &[g_norm]).unwrap();
        st = st.run().unwrap();
        let out_small = st.read_f32(out_id, 16).unwrap();
        let nrm_small = out_small.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!(
            (nrm_small - 0.1).abs() < 1.0e-4,
            "AdaNs collapsed to ||M_t||_F on oscillating momentum: got ||out||_F={nrm_small}"
        );
        // Persistent large momentum ||m||_F = 40.0 > C_t = 16.0 -> clamped to
        // ||out||_F == 1.0.
        let m_big = vec![10.0f32; 16]; // ||m||_F = 40.0
        st.write_f32(src_id, &m_big).unwrap();
        st = st.run().unwrap();
        let out_big = st.read_f32(out_id, 16).unwrap();
        let nrm_big = out_big.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!(
            (nrm_big - 1.0).abs() < 1.0e-5,
            "AdaNs must guarantee ||src/scale||_F <= 1: got {nrm_big}"
        );

        // 3. End-to-end lower_train with ada_ns = true + guard_spike reject.
        let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
        let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
        let mut cfg = TrainCfg::for_seq(16, OptMode::MndPolar);
        cfg.ada_ns = true;
        cfg.kacz_rows = 8;
        cfg.kacz_iters = 2;
        cfg.guard_spike = 1.05;
        let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();
        assert!(tp.slots.linears.iter().all(|l| l.ada_c.is_some()));
        let mut ts = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
        tp.init_state(&mut ts, 55, 0.05, 0.1).unwrap();
        tp.write_batch(&mut ts, &tokens, &labels).unwrap();
        let ac_slot = tp.slots.linears[0].ada_c.unwrap();
        // Run 1 normal step: ada_c becomes > 0.
        ts = ts.run().unwrap();
        let c1 = ts.read_f32(ac_slot, 1).unwrap()[0];
        assert!(c1.is_finite() && c1 > 0.0, "ada_c did not update: c1={c1}");
        // Force spike skip: ada_c stays bit-identical.
        ts.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
        ts.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
        ts = ts.run().unwrap();
        assert_eq!(ts.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
        assert_eq!(
            ts.read_f32(ac_slot, 1).unwrap()[0].to_bits(),
            c1.to_bits(),
            "ada_c mutated on gscale=0 spike skip"
        );
    }
}
