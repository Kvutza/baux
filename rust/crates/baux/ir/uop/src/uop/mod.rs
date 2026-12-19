//! Typed, shape-polymorphic, pure FBIP UOp and 15-pattern scheduled kernel IR.
//!
//! Covers every GPU/CPU/RTL kernel family in BAUX (`Map`, `RowReduce`, `Gemm`,
//! `CsrAccum`, `FlashAttn`) with symbolic dimensions (zero hardcoded model
//! sizes) and explicit `TileSchedule` parameters driven directly by
//! `ContextTuner`.

mod check;
mod effect;
mod expr;
mod pattern;
mod scalar;
mod sched;
mod spec;

/// Scalar element type shared across Metal 4, CUDA/PTX, StableHLO, Rust, and
/// Hardcaml.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DType {
    F32,
    F16,
    Bf16,
    Fp8E4M3,
    Fp8E5M2,
    Fp4E2M1,
    U32,
    I32,
}

impl DType {
    pub const fn bits(self) -> u32 {
        match self {
            Self::F32 | Self::U32 | Self::I32 => 32,
            Self::F16 | Self::Bf16 => 16,
            Self::Fp8E4M3 | Self::Fp8E5M2 => 8,
            Self::Fp4E2M1 => 4,
        }
    }

    pub const fn bytes(self) -> u32 {
        match self {
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Fp8E4M3 | Self::Fp8E5M2 | Self::Fp4E2M1 => 1,
        }
    }
}

/// Typed GEMM operand transpose layout replacing positional `(ta, tb)` bools.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GemmOp {
    #[default]
    Nn,
    Nt,
    Tn,
    Tt,
}

impl GemmOp {
    pub const fn from_trans(ta: bool, tb: bool) -> Self {
        match (ta, tb) {
            (false, false) => Self::Nn,
            (false, true) => Self::Nt,
            (true, false) => Self::Tn,
            (true, true) => Self::Tt,
        }
    }

    pub const fn trans(self) -> (bool, bool) {
        match self {
            Self::Nn => (false, false),
            Self::Nt => (false, true),
            Self::Tn => (true, false),
            Self::Tt => (true, true),
        }
    }
}

/// Typed floating-point accumulation mode replacing raw `relax_fp: bool`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FpMode {
    #[default]
    Strict,
    Relaxed,
}

impl FpMode {
    pub const fn from_relax(relax: bool) -> Self {
        if relax { Self::Relaxed } else { Self::Strict }
    }

    pub const fn is_relaxed(self) -> bool {
        matches!(self, Self::Relaxed)
    }
}

/// Typed kernel specialization hint replacing string-based `spec.name`
/// dispatch across CPU, Metal 4, CUDA TileIR, and schedule/work estimators.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OpHint {
    #[default]
    None,
    SplitK,
    SplitKSum,
    CastTrans,
    CastVec,
    GqaSum,
    MoeSum,
    /// The lowering guarantees a symmetric product (Gram or its square).
    Symmetric,
}

/// Explicit tile and launch schedule tuned by `ContextTuner`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileSchedule {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub sg: u32,
    pub split_k: u32,
    pub threads: u32,
    pub unroll: u32,
    /// Vector load/store width (`1 | 2 | 4`; MLX `WorkPerThread` / CubeCL
    /// `Vector`).
    pub vec_width: u32,
    /// Emit Metal 4 `mpp::tensor_ops::matmul2d` (`0 B` TGEM, `0 B` spills).
    pub use_tensorops: bool,
    /// Allow relaxed FP accumulation inside Metal 4 `matmul2d_descriptor`.
    pub relax_fp: bool,
    /// Shared-memory / SLC staging precision (`F16 | Bf16 | F32`).
    pub stage_dtype: DType,
    /// Bank-conflict padding elements per staged row (MLX `16 / sizeof(T)`).
    pub smem_pad: u32,
    /// 2D L2 tile swizzle / M-band width log2 (`0` disables swizzle).
    pub swizzle_log: u32,
    /// CUDA Tile IR per-load pipeline latency hint (`0` = default, `1..=10`).
    pub load_latency: u32,
    /// GQA / group head packing factor (`1 | 2 | 4 | 8`).
    pub group_fuse: u32,
    /// Multi-stage pipeline ring depth (`1..=4`; Mosaic
    /// `max_concurrent_steps`).
    pub stages: u32,
    /// Epilogue sub-tile rows (`0` = full `bm`, otherwise divides `bm`).
    pub epi_m: u32,
    /// Epilogue sub-tile columns (`0` = full `bn`, otherwise divides `bn`).
    pub epi_n: u32,
    /// Collective cluster width (`1` = single CTA, `2` = Blackwell 2-CTA MMA).
    pub collective: u32,
    /// Serpentine `planar_snake` orientation (`true` = M minor, `false` = N
    /// minor).
    pub minor_m: bool,
    /// Split compute warp-groups along M (`true`) vs N (`false`).
    pub wg_m: bool,
    /// Hardware work-stealing dynamic grid (`clusterlaunchcontrol` / atomic).
    pub dynamic_grid: bool,
    /// Ping-pong compute/TMA schedule barrier (`sched_barrier`).
    pub sched_barrier: bool,
    /// Compute warp-group register budget (`0` = compiler default, else
    /// `128..=256`).
    pub compute_regs: u32,
    /// Asymmetric backward attention query tile rows.
    pub bwd_bm: u32,
    /// Asymmetric backward attention key/value tile columns.
    pub bwd_bn: u32,
    /// Typed specialization hint (replaces string-based `spec.name` dispatch).
    pub hint: OpHint,
}

impl Default for TileSchedule {
    fn default() -> Self {
        Self {
            bm: 32,
            bn: 64,
            bk: 32,
            sg: 4,
            split_k: 1,
            threads: 256,
            unroll: 1,
            vec_width: 1,
            use_tensorops: false,
            relax_fp: false,
            stage_dtype: DType::F32,
            smem_pad: 4,
            swizzle_log: 0,
            load_latency: 0,
            group_fuse: 1,
            stages: 1,
            epi_m: 0,
            epi_n: 0,
            collective: 1,
            minor_m: false,
            wg_m: false,
            dynamic_grid: false,
            sched_barrier: false,
            compute_regs: 0,
            bwd_bm: 32,
            bwd_bn: 32,
            hint: OpHint::None,
        }
    }
}

impl TileSchedule {
    /// Attach a typed [`OpHint`] to this schedule.
    pub const fn with_hint(mut self, hint: OpHint) -> Self {
        self.hint = hint;
        self
    }

    /// Preserve `orig` when replacing a kernel's schedule with a tuned one
    /// whose own `hint` is [`OpHint::None`].
    pub const fn keep_hint(mut self, orig: OpHint) -> Self {
        if matches!(self.hint, OpHint::None) {
            self.hint = orig;
        }
        self
    }

    /// Metal 4 `mpp::tensor_ops::matmul2d` schedule (`0 B` TGEM, `0 B` spills).
    /// Uses `bk = 0` (`dynamic_extent`) so Metal 4 selects hardware K-tiling.
    pub const fn metal4_tops(bm: u32, bn: u32, sg: u32, relax_fp: bool) -> Self {
        Self {
            bm,
            bn,
            bk: 0,
            sg,
            split_k: 1,
            threads: sg * 32,
            unroll: 1,
            vec_width: 4,
            use_tensorops: true,
            relax_fp,
            stage_dtype: DType::F16,
            smem_pad: 0,
            swizzle_log: 2,
            load_latency: 0,
            group_fuse: 1,
            stages: 1,
            epi_m: 0,
            epi_n: 0,
            collective: 1,
            minor_m: false,
            wg_m: false,
            dynamic_grid: false,
            sched_barrier: false,
            compute_regs: 0,
            bwd_bm: 32,
            bwd_bn: 32,
            hint: OpHint::None,
        }
    }

    /// Wide 2D tile schedule (`32 x 128`) for memory-bandwidth `Pattern::Map`
    /// kernels (`cast_*`, `axpby`, `causal_*`, elementwise updates).
    pub const fn wide_map() -> Self {
        Self {
            bm: 32,
            bn: 128,
            bk: 32,
            sg: 4,
            split_k: 1,
            threads: 256,
            unroll: 1,
            vec_width: 4,
            use_tensorops: false,
            relax_fp: false,
            stage_dtype: DType::F32,
            smem_pad: 4,
            swizzle_log: 0,
            load_latency: 0,
            group_fuse: 1,
            stages: 1,
            epi_m: 0,
            epi_n: 0,
            collective: 1,
            minor_m: false,
            wg_m: false,
            dynamic_grid: false,
            sched_barrier: false,
            compute_regs: 0,
            bwd_bm: 32,
            bwd_bn: 32,
            hint: OpHint::None,
        }
    }

    /// Wide 16x128 tile schedule for multi-input `Pattern::Map` kernels with
    /// tight register budgets (`causal_mask`, `causal_prob`, `em_score`).
    pub const fn wide_row() -> Self {
        Self {
            bm: 16,
            ..Self::wide_map()
        }
    }

    /// Vectorized elementwise/reduction schedule (`Line<T, vec_width>`).
    pub const fn vectorized(threads: u32, vec_width: u32, unroll: u32) -> Self {
        Self {
            bm: 32,
            bn: 64,
            bk: 32,
            sg: threads / 32,
            split_k: 1,
            threads,
            unroll,
            vec_width,
            use_tensorops: false,
            relax_fp: false,
            stage_dtype: DType::F32,
            smem_pad: 4,
            swizzle_log: 0,
            load_latency: 0,
            group_fuse: 1,
            stages: 1,
            epi_m: 0,
            epi_n: 0,
            collective: 1,
            minor_m: false,
            wg_m: false,
            dynamic_grid: false,
            sched_barrier: false,
            compute_regs: 0,
            bwd_bm: 32,
            bwd_bn: 32,
            hint: OpHint::None,
        }
    }
}

/// Symbolic or concrete dimension (eliminates hardcoded 512 / 262144
/// constants). `Var(i)` indexes into the owning spec's declared `dims`
/// list; `env` slices passed to [`Dim::resolve`] must follow that order
/// when `Var` is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    Lit(u32),
    Sym(&'static str),
    Var(u16),
}

/// Logical tensor shape over symbolic dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    Scalar,
    Vec(Dim),
    Mat(Dim, Dim),
    BatchedMat(Dim, Dim, Dim),
}

/// Buffer access mode for contract/hazard checking and immutable-mask
/// synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
}

/// Typed buffer parameter in a `KernelSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufParam {
    pub name: &'static str,
    pub dtype: DType,
    pub shape: Shape,
    pub access: Access,
}

/// Typed scalar uniform parameter in a `KernelSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarParam {
    pub name: &'static str,
    pub dtype: DType,
}

/// Construct a typed buffer parameter for a [`KernelSpec`].
pub const fn buf(name: &'static str, dtype: DType, shape: Shape, access: Access) -> BufParam {
    BufParam {
        name,
        dtype,
        shape,
        access,
    }
}

/// Construct an `f32` scalar parameter for a [`KernelSpec`].
pub const fn sp(name: &'static str) -> ScalarParam {
    ScalarParam {
        name,
        dtype: DType::F32,
    }
}

#[doc(hidden)]
pub use expr::expr_bufs;
#[doc(hidden)]
pub use expr::is_colpost;
pub use expr::{BinOp, Expr, ReduceOp, UnOp};
pub use pattern::{AttnMask, MhcOp, Pattern};
pub use sched::PrecisionContract;
pub use spec::{KernelSpec, Program};
