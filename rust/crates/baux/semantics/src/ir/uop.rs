//! Typed, shape-polymorphic, pure FBIP UOp & 5-pattern scheduled kernel IR.
//!
//! Covers every GPU/CPU/RTL kernel family in BAUX (`Map`, `RowReduce`, `Gemm`,
//! `CsrAccum`, `FlashAttn`) with symbolic dimensions (zero hardcoded model
//! sizes) and explicit `TileSchedule` parameters driven directly by
//! `ContextTuner`.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::kernel::{
    Access as KAccess, ArgKind, Contract, Elem, GridKind, Scale, Slot, Space,
};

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

    pub const fn metal(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "half",
            Self::Bf16 => "bfloat",
            Self::Fp8E4M3 | Self::Fp8E5M2 | Self::Fp4E2M1 => "uchar",
            Self::U32 => "uint",
            Self::I32 => "int",
        }
    }

    pub const fn cuda(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "__half",
            Self::Bf16 => "__nv_bfloat16",
            Self::Fp8E4M3 | Self::Fp8E5M2 | Self::Fp4E2M1 => "unsigned char",
            Self::U32 => "unsigned int",
            Self::I32 => "int",
        }
    }

    pub const fn hlo(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Fp8E4M3 => "f8E4M3FN",
            Self::Fp8E5M2 => "f8E5M2",
            Self::Fp4E2M1 => "f4E2M1FN",
            Self::U32 => "ui32",
            Self::I32 => "i32",
        }
    }

    pub const fn rust(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 | Self::Bf16 => "u16",
            Self::Fp8E4M3 | Self::Fp8E5M2 | Self::Fp4E2M1 => "u8",
            Self::U32 => "u32",
            Self::I32 => "i32",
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

impl Dim {
    pub fn expr(self) -> String {
        match self {
            Self::Lit(n) => format!("{n}u"),
            Self::Sym(s) => format!("arg.{s}"),
            Self::Var(i) => format!("arg_var{i}"),
        }
    }

    /// Dims-aware form of [`Dim::expr`]: `Var(i)` renders as
    /// `arg.<dims[i]>` (the arg-struct field name), falling back to the
    /// bare `arg_var<i>` spelling when out of range. `expr()` alone
    /// cannot render `Var` correctly without the owning spec's dims.
    pub fn expr_in(self, dims: &[&str]) -> String {
        match self {
            Self::Lit(n) => format!("{n}u"),
            Self::Sym(s) => format!("arg.{s}"),
            Self::Var(i) => match dims.get(i as usize) {
                Some(name) => format!("arg.{name}"),
                None => format!("arg_var{i}"),
            },
        }
    }

    pub fn resolve(self, env: &[(&str, u32)]) -> Result<u32, String> {
        self.resolve_in(&[], env)
    }

    /// Resolve against `dims` (the owning spec's declared dim names):
    /// `Var(i)` looks up `dims[i]` by name in `env`, so env entry order is
    /// irrelevant. Falls back to positional `env[i]` when `dims` is empty
    /// (legacy callers).
    pub fn resolve_in(self, dims: &[&str], env: &[(&str, u32)]) -> Result<u32, String> {
        match self {
            Self::Lit(n) => Ok(n),
            Self::Sym(name) => env
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| *v)
                .ok_or_else(|| format!("unresolved symbolic dim '{name}'")),
            Self::Var(i) => {
                if let Some(name) = dims.get(i as usize) {
                    env.iter()
                        .find(|(k, _)| k == name)
                        .map(|(_, v)| *v)
                        .ok_or_else(|| format!("unresolved symbolic dim '{name}'"))
                } else {
                    env.get(i as usize)
                        .map(|(_, v)| *v)
                        .ok_or_else(|| format!("dim var {i} out of env range"))
                }
            }
        }
    }

    /// Declared name of this dim under `dims`: `Sym` is its own name,
    /// `Var(i)` is `dims[i]`, `Lit` has none. Total for non-`Lit` dims
    /// in any `validate()`-passing spec.
    pub fn name_in<'a>(self, dims: &[&'a str]) -> Option<&'a str> {
        match self {
            Self::Sym(s) => Some(s),
            Self::Var(i) => dims.get(i as usize).copied(),
            Self::Lit(_) => None,
        }
    }

    /// Representation-invariant dim identity within one spec (`dims` is
    /// the spec's declared names): literals compare by value, all other
    /// dims by declared name, so `Sym("m")` and `Var(0)` (for
    /// `dims[0] == "m"`) are the same dim. Use at every site comparing a
    /// pattern dim against a buffer-shape dim; raw `==` is only sound
    /// when both sides share one construction representation.
    pub fn same_in(self, other: Self, dims: &[&str]) -> bool {
        match (self, other) {
            (Self::Lit(a), Self::Lit(b)) => a == b,
            _ => match (self.name_in(dims), other.name_in(dims)) {
                (Some(a), Some(b)) => a == b,
                _ => false,
            },
        }
    }
}

/// Logical tensor shape over symbolic dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    Scalar,
    Vec(Dim),
    Mat(Dim, Dim),
    BatchedMat(Dim, Dim, Dim),
}

impl Shape {
    pub fn elems(self, env: &[(&str, u32)]) -> Result<usize, String> {
        self.elems_in(&[], env)
    }

    pub fn elems_in(self, dims: &[&str], env: &[(&str, u32)]) -> Result<usize, String> {
        Ok(match self {
            Self::Scalar => 1,
            Self::Vec(n) => n.resolve_in(dims, env)? as usize,
            Self::Mat(m, n) => {
                m.resolve_in(dims, env)? as usize * n.resolve_in(dims, env)? as usize
            }
            Self::BatchedMat(b, m, n) => {
                b.resolve_in(dims, env)? as usize
                    * m.resolve_in(dims, env)? as usize
                    * n.resolve_in(dims, env)? as usize
            }
        })
    }

    pub fn hlo_type(self, dtype: DType, env: &[(&str, u32)]) -> Result<String, String> {
        self.hlo_in(dtype, &[], env)
    }

    pub fn hlo_in(
        self,
        dtype: DType,
        dims: &[&str],
        env: &[(&str, u32)],
    ) -> Result<String, String> {
        let dt = dtype.hlo();
        Ok(match self {
            Self::Scalar => format!("tensor<{dt}>"),
            Self::Vec(n) => format!("tensor<{}x{dt}>", n.resolve_in(dims, env)?),
            Self::Mat(m, n) => format!(
                "tensor<{}x{}x{dt}>",
                m.resolve_in(dims, env)?,
                n.resolve_in(dims, env)?
            ),
            Self::BatchedMat(b, m, n) => format!(
                "tensor<{}x{}x{}x{dt}>",
                b.resolve_in(dims, env)?,
                m.resolve_in(dims, env)?,
                n.resolve_in(dims, env)?
            ),
        })
    }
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
        }
    }
}

/// Precision budget issued by the semantics layer and spent by scheduling:
/// the only FP-relaxation freedoms the autotuner may exercise. `EXACT`
/// forbids relaxed accumulation and split-K reassociation (both change FP
/// rounding vs the denotation). SRAM accounting knobs such as
/// `TileSchedule::stage_dtype` are not precision freedoms and stay in the
/// schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrecisionContract {
    pub relax_fp: bool,
    pub split_k: bool,
}

impl PrecisionContract {
    pub const EXACT: Self = Self {
        relax_fp: false,
        split_k: false,
    };
}

impl Default for PrecisionContract {
    fn default() -> Self {
        Self::EXACT
    }
}

impl TileSchedule {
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
        }
    }
}

/// Unary scalar operations in `Expr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnOp {
    Neg,
    Abs,
    Sqrt,
    Rsqrt,
    Exp,
    Log,
    Tanh,
    ToF32,
    ToF16,
}

/// Binary scalar operations in `Expr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

/// Deterministic tree-reduction operations (`0` FP atomics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

/// Pure functional scalar expression DAG for fused map/reduce/epilogue bodies.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// Element `buf[idx]` loaded as `f32` (auto-widening FP16/BF16).
    BufElem(usize),
    /// Element `buf[row * stride + col]` loaded as `f32`.
    BufRowCol(usize),
    /// Indexed load `buf[u32(idx)]` cast to `f32` (gather, RoPE pairs, mHC
    /// streams, SwiGLU split).
    Load(usize, Box<Expr>),
    /// Scalar uniform parameter index into `KernelSpec::scalars`.
    Param(usize),
    /// Symbolic or literal dimension value cast to `f32`.
    Dim(Dim),
    /// Reduced scalar value produced by `RowReduce` (available in `post`
    /// stores).
    RedVal,
    /// Current register tile accumulator value inside a `Gemm` epilogue.
    Acc,
    /// Constant `f32` literal.
    ConstF32(f32),
    /// Constant `u32` literal.
    ConstU32(u32),
    /// Flat element index (as `f32`).
    Idx,
    /// Row index (as `f32`).
    Row,
    /// Column index (as `f32`).
    Col,
    /// Diagonal predicate `row == col ? 1.0 : 0.0`.
    IsDiag,
    /// Unary op.
    Un(UnOp, Box<Expr>),
    /// Binary op.
    Bin(BinOp, Box<Expr>, Box<Expr>),
    /// Fused multiply-add `a * b + c`.
    Fma(Box<Expr>, Box<Expr>, Box<Expr>),
    /// Branchless select `cond > 0 ? t : f`.
    Select(Box<Expr>, Box<Expr>, Box<Expr>),
    /// Scoped shared subexpression binding `let v{id} = rhs in body`.
    Let(u32, Box<Expr>, Box<Expr>),
    /// Reference to an enclosing `Expr::Let(id, ..)` binding.
    Var(u32),
}

impl Expr {
    pub fn buf(i: usize) -> Self {
        Self::BufElem(i)
    }

    pub fn mat(i: usize) -> Self {
        Self::BufRowCol(i)
    }

    pub fn load(buf: usize, idx: Self) -> Self {
        Self::Load(buf, Box::new(idx))
    }

    pub fn param(i: usize) -> Self {
        Self::Param(i)
    }

    pub fn dim(d: Dim) -> Self {
        Self::Dim(d)
    }

    pub fn acc() -> Self {
        Self::Acc
    }

    pub fn c(v: f32) -> Self {
        Self::ConstF32(v)
    }

    pub fn un(op: UnOp, x: Self) -> Self {
        Self::Un(op, Box::new(x))
    }

    pub fn bin(op: BinOp, a: Self, b: Self) -> Self {
        Self::Bin(op, Box::new(a), Box::new(b))
    }

    pub fn add(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Add, a, b)
    }

    pub fn sub(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Sub, a, b)
    }

    pub fn mul(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Mul, a, b)
    }

    pub fn div(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Div, a, b)
    }

    pub fn max(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Max, a, b)
    }

    pub fn fma(a: Self, b: Self, c: Self) -> Self {
        Self::Fma(Box::new(a), Box::new(b), Box::new(c))
    }

    pub fn sel(cond: Self, t: Self, f: Self) -> Self {
        Self::Select(Box::new(cond), Box::new(t), Box::new(f))
    }

    pub fn let_in(id: u32, rhs: Self, body: Self) -> Self {
        Self::Let(id, Box::new(rhs), Box::new(body))
    }

    pub fn var(id: u32) -> Self {
        Self::Var(id)
    }

    /// Returns true if `self` references element coordinates or buffer loads
    /// that cannot be evaluated purely inside a `matmul2d` register tile.
    pub fn needs_coords(&self) -> bool {
        match self {
            Self::BufElem(_)
            | Self::BufRowCol(_)
            | Self::Load(_, _)
            | Self::RedVal
            | Self::Idx
            | Self::Row
            | Self::Col
            | Self::IsDiag => true,
            Self::Param(_)
            | Self::Dim(_)
            | Self::Acc
            | Self::ConstF32(_)
            | Self::ConstU32(_)
            | Self::Var(_) => false,
            Self::Un(_, x) => x.needs_coords(),
            Self::Bin(_, a, b) | Self::Let(_, a, b) => a.needs_coords() || b.needs_coords(),
            Self::Fma(a, b, c) | Self::Select(a, b, c) => {
                a.needs_coords() || b.needs_coords() || c.needs_coords()
            }
        }
    }
}

/// The 5 composable kernel patterns covering BAUX's entire GPU/CPU/RTL stack.
#[derive(Clone, Debug, PartialEq)]
pub enum Pattern {
    /// Fused 1D/2D pointwise map writing `(buf_idx, expr)` pairs.
    Map {
        rows: Dim,
        cols: Dim,
        stores: Vec<(usize, Expr)>,
    },
    /// Deterministic warp/simdgroup row reduction (`0` FP atomics) with fused
    /// pre-map `map_in` and optional post-reduction stores `(buf_idx, expr)`.
    RowReduce {
        rows: Dim,
        cols: Dim,
        op: ReduceOp,
        map_in: Expr,
        out_buf: usize,
        post: Vec<(usize, Expr)>,
    },
    /// Parameterized tiled Tensor-Core GEMM / Batched GEMM:
    /// `C[b, m, n] = epilogue((accum ? C : 0) + alpha * op(A) @ op(B))`.
    Gemm {
        m: Dim,
        n: Dim,
        k: Dim,
        batch: Dim,
        trans_a: bool,
        trans_b: bool,
        accum: bool,
        a_buf: usize,
        b_buf: usize,
        c_buf: usize,
        alpha_param: Option<usize>,
        epilogue: Option<Expr>,
    },
    /// Zero-atomic CSR gather/scatter accumulation (1 TG/CTA per unique slot):
    /// `dst[r, tok] += scale * sum_{p in slot} src[rows[p], r]`.
    CsrAccum {
        slots: Dim,
        width: Dim,
        vocab: Dim,
        dst_buf: usize,
        uniq_buf: usize,
        src_buf: usize,
        off_buf: usize,
        cnt_buf: usize,
        rows_buf: usize,
        scale_param: usize,
    },
    /// Tiled online-softmax Flash / causal / sparse-mask attention.
    FlashAttn {
        seq_q: Dim,
        seq_kv: Dim,
        heads: Dim,
        head_dim: Dim,
        causal: bool,
        q_buf: usize,
        k_buf: usize,
        v_buf: usize,
        out_buf: usize,
    },
    /// Zero-atomic grouped/ragged MoE GEMM (`for p in off[e]..off[e+1]`):
    /// `C[p, j] = (accum ? C[p, j] : 0) + alpha * sum_l A[tok[p], l] *
    /// op(B[e])[l, j]`. Lowers to MLX warp-parallel `schedule_row_tile<BM>` on
    /// Metal and `cutile-rs` / SIMT grouped GEMM on CUDA (`0` host sync, `0` FP
    /// atomics).
    RaggedGemm {
        experts: Dim,
        tokens: Dim,
        n: Dim,
        k: Dim,
        trans_b: bool,
        accum: bool,
        a_buf: usize,
        b_buf: usize,
        c_buf: usize,
        off_buf: usize,
        tok_buf: usize,
        alpha_param: Option<usize>,
    },
    /// GQA + block-sparse online-softmax attention (`4K` -> `1M` hierarchical
    /// PISA) with `log2`-domain `exp2`, reduce-before-scale, and causal skip.
    BlockSparseAttn {
        seq_q: Dim,
        seq_kv: Dim,
        heads: Dim,
        kv_heads: Dim,
        head_dim: Dim,
        block_size: Dim,
        sel_k: Dim,
        causal: bool,
        q_buf: usize,
        k_buf: usize,
        v_buf: usize,
        sel_buf: usize,
        cnt_buf: usize,
        out_buf: usize,
        scale_param: Option<usize>,
    },
    /// General multi-accumulator tree reduction over `(outer, reduce, inner)`
    /// (`0` FP atomics).
    AxisReduce {
        outer: Dim,
        reduce: Dim,
        inner: Dim,
        ops: Vec<ReduceOp>,
        map_in: Vec<Expr>,
        out_bufs: Vec<usize>,
    },
    /// Zero-atomic GQA block-sparse EM attention pullback (`dQ` + `dK` + `dV`)
    /// over `4K` -> `1M` PISA `sel_buf`/`cnt_buf` with `log2`-domain `exp2` and
    /// causal skip.
    SparseAttnPull {
        seq_q: Dim,
        seq_kv: Dim,
        heads: Dim,
        kv_heads: Dim,
        head_dim: Dim,
        block_size: Dim,
        sel_k: Dim,
        causal: bool,
        q_buf: usize,
        k_buf: usize,
        v_buf: usize,
        do_buf: usize,
        sel_buf: usize,
        cnt_buf: usize,
        dq_buf: usize,
        dk_buf: usize,
        dv_buf: usize,
        scale_param: Option<usize>,
    },
    /// Single-TG / single-CTA fused SRAM `[Li24]` left-Lie SPD whitener and
    /// inverse (`LogCov.lie_spd`, `lie_below`, `lie_above`, `spd_min_bound`)
    /// for small matrices (`dim <= 32`): computes `Q ≈ S^{-1/2}` and
    /// `inv = Q^T Q ⪯ (sym(G) + max(ridge * mean_d, 1e-9) * I)^{-1}` in one
    /// launch with zero global DRAM roundtrips between iterations.
    SmallSpd {
        batch: Dim,
        dim: Dim,
        steps: Dim,
        g_buf: usize,
        q_buf: usize,
        inv_buf: usize,
        ridge_param: usize,
        tol_param: usize,
    },
    /// Stable row-wise top-k selection (borrowed tie semantics from JAX
    /// `lax.top_k` with `is_stable=True`): for each row of `in_buf`
    /// `[rows, cols]`, writes the `k` smallest (`largest=false`) or largest
    /// (`largest=true`) values to `val_buf [rows, k]` and their column indices
    /// to `idx_buf [rows, k]`. Ties prefer the smaller column index, matching
    /// `neighbor::TopK`. Requires `k <= cols` at evaluation (CPU/HLO/Metal
    /// launch reject larger). NaN is never "better" than a finite candidate;
    /// an all-NaN remainder picks the first unused index (CPU/Metal/TileIR;
    /// StableHLO defers to `stablehlo.top_k` ordering).
    TopK {
        rows: Dim,
        cols: Dim,
        k: Dim,
        largest: bool,
        in_buf: usize,
        val_buf: usize,
        idx_buf: usize,
    },
    /// Segmented reduction over ragged ranges `off[s] .. off[s + 1]`
    /// (`off_buf` is U32 of length `segments + 1`): `out[s]` folds `op`
    /// over `map_in` evaluated at flat `idx = off[s] + k`, `row = s`,
    /// `col = k` for `k < off[s + 1] - off[s]`. `lane` declares the
    /// maximum segment length (schedule bound only; actual lengths come
    /// from `off_buf`). Flat inputs are read via `BufElem`/`Load(Idx)`.
    /// Reads see the pre-state; `out_buf` is written after all segments
    /// fold (snapshot semantics).
    SegmentReduce {
        segments: Dim,
        lane: Dim,
        op: ReduceOp,
        map_in: Expr,
        off_buf: usize,
        out_buf: usize,
    },
    /// Linear recurrence scan: `h_t = a_t * h_{t-1} + b_t` per lane,
    /// storing every step. `a_buf`/`b_buf`/`out_buf` are
    /// `[rows, steps, lane]` (BatchedMat), `h_buf` is `[rows, lane]`
    /// (Mat) initial state. Covers cumulative sums (`a = 1`), decay
    /// filters, and SSM selective-scan recurrences (with `a`/`b`
    /// materialized by upstream Map/Gemm kernels). Snapshot semantics:
    /// every step reads pre-state inputs; `out_buf` must not alias
    /// `a_buf`/`b_buf`/`h_buf` (rejected by `validate`).
    Scan {
        rows: Dim,
        steps: Dim,
        lane: Dim,
        a_buf: usize,
        b_buf: usize,
        h_buf: usize,
        out_buf: usize,
    },
}

impl Pattern {
    /// Contract name of this pattern (implementation-pool identity:
    /// implementations compete within one contract).
    pub fn kind(&self) -> &'static str {
        match self {
            Pattern::Map { .. } => "map",
            Pattern::RowReduce { .. } => "row_reduce",
            Pattern::Gemm { .. } => "gemm",
            Pattern::CsrAccum { .. } => "csr_accum",
            Pattern::FlashAttn { .. } => "flash_attn",
            Pattern::RaggedGemm { .. } => "ragged_gemm",
            Pattern::BlockSparseAttn { .. } => "block_sparse_attn",
            Pattern::AxisReduce { .. } => "axis_reduce",
            Pattern::SparseAttnPull { .. } => "sparse_pull",
            Pattern::TopK { .. } => "topk",
            Pattern::SegmentReduce { .. } => "segment_reduce",
            Pattern::Scan { .. } => "scan",
            Pattern::SmallSpd { .. } => "small_spd",
        }
    }
}

fn pattern_dims(pattern: &Pattern) -> Vec<Dim> {
    match pattern {
        Pattern::Map { rows, cols, .. } | Pattern::RowReduce { rows, cols, .. } => {
            vec![*rows, *cols]
        }
        Pattern::Gemm { m, n, k, batch, .. } => vec![*m, *n, *k, *batch],
        Pattern::CsrAccum {
            slots,
            width,
            vocab,
            ..
        } => vec![*slots, *width, *vocab],
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            ..
        } => vec![*seq_q, *seq_kv, *heads, *head_dim],
        Pattern::RaggedGemm {
            experts,
            tokens,
            n,
            k,
            ..
        } => vec![*experts, *tokens, *n, *k],
        Pattern::BlockSparseAttn {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            ..
        }
        | Pattern::SparseAttnPull {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            ..
        } => vec![
            *seq_q,
            *seq_kv,
            *heads,
            *kv_heads,
            *head_dim,
            *block_size,
            *sel_k,
        ],
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ..
        } => vec![*outer, *reduce, *inner],
        Pattern::SmallSpd {
            batch, dim, steps, ..
        } => vec![*batch, *dim, *steps],
        Pattern::TopK { rows, cols, k, .. } => vec![*rows, *cols, *k],
        Pattern::SegmentReduce { segments, lane, .. } => vec![*segments, *lane],
        Pattern::Scan {
            rows, steps, lane, ..
        } => vec![*rows, *steps, *lane],
    }
}

pub(super) fn expr_bufs(e: &Expr, out: &mut Vec<usize>) {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => out.push(*i),
        Expr::Load(i, idx) => {
            out.push(*i);
            expr_bufs(idx, out);
        }
        Expr::Un(_, x) => expr_bufs(x, out),
        Expr::Bin(_, a, b) | Expr::Let(_, a, b) => {
            expr_bufs(a, out);
            expr_bufs(b, out);
        }
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            expr_bufs(a, out);
            expr_bufs(b, out);
            expr_bufs(c, out);
        }
        Expr::Param(_)
        | Expr::Dim(_)
        | Expr::RedVal
        | Expr::Acc
        | Expr::ConstF32(_)
        | Expr::ConstU32(_)
        | Expr::Idx
        | Expr::Row
        | Expr::Col
        | Expr::IsDiag
        | Expr::Var(_) => {}
    }
}

fn check_expr(
    name: &str,
    e: &Expr,
    n_bufs: usize,
    n_scalars: usize,
    allow_acc: bool,
    dims: &[&str],
) -> Result<(), String> {
    let mut env = Vec::new();
    check_scoped(name, e, n_bufs, n_scalars, allow_acc, dims, &mut env)
}

fn check_scoped(
    name: &str,
    e: &Expr,
    n_bufs: usize,
    n_scalars: usize,
    allow_acc: bool,
    dims: &[&str],
    env: &mut Vec<u32>,
) -> Result<(), String> {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => {
            if *i >= n_bufs {
                return Err(format!("{name}: expr buf {i} >= {n_bufs}"));
            }
        }
        Expr::Load(i, idx) => {
            if *i >= n_bufs {
                return Err(format!("{name}: load buf {i} >= {n_bufs}"));
            }
            check_scoped(name, idx, n_bufs, n_scalars, allow_acc, dims, env)?;
        }
        Expr::Param(i) => {
            if *i >= n_scalars {
                return Err(format!("{name}: expr param {i} >= {n_scalars}"));
            }
        }
        Expr::Acc => {
            if !allow_acc {
                return Err(format!("{name}: Expr::Acc is only valid in Gemm epilogue"));
            }
        }
        Expr::Dim(Dim::Sym(sym)) => {
            if !dims.contains(sym) {
                return Err(format!("{name}: undeclared dim '{sym}' in expr"));
            }
        }
        Expr::Dim(Dim::Var(i)) => {
            if *i as usize >= dims.len() {
                return Err(format!("{name}: dim var {i} out of declared dims"));
            }
        }
        Expr::Dim(Dim::Lit(_))
        | Expr::RedVal
        | Expr::ConstF32(_)
        | Expr::ConstU32(_)
        | Expr::Idx
        | Expr::Row
        | Expr::Col
        | Expr::IsDiag => {}
        Expr::Un(_, x) => check_scoped(name, x, n_bufs, n_scalars, allow_acc, dims, env)?,
        Expr::Bin(_, a, b) => {
            check_scoped(name, a, n_bufs, n_scalars, allow_acc, dims, env)?;
            check_scoped(name, b, n_bufs, n_scalars, allow_acc, dims, env)?;
        }
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            check_scoped(name, a, n_bufs, n_scalars, allow_acc, dims, env)?;
            check_scoped(name, b, n_bufs, n_scalars, allow_acc, dims, env)?;
            check_scoped(name, c, n_bufs, n_scalars, allow_acc, dims, env)?;
        }
        Expr::Let(id, rhs, body) => {
            check_scoped(name, rhs, n_bufs, n_scalars, allow_acc, dims, env)?;
            env.push(*id);
            let res = check_scoped(name, body, n_bufs, n_scalars, allow_acc, dims, env);
            env.pop();
            res?;
        }
        Expr::Var(id) => {
            if !env.contains(id) {
                return Err(format!("{name}: unbound Expr::Var({id})"));
            }
        }
    }
    Ok(())
}

/// Complete, backend-independent kernel specification.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelSpec {
    pub name: &'static str,
    pub dims: Vec<&'static str>,
    pub bufs: Vec<BufParam>,
    pub scalars: Vec<ScalarParam>,
    pub schedule: TileSchedule,
    pub pattern: Pattern,
}

impl KernelSpec {
    /// Verifies structural invariants (`0` buffer index OOB, valid tile dims).
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() {
            return Err("kernel name must be non-empty".into());
        }
        if self.schedule.threads == 0 || !self.schedule.threads.is_multiple_of(32) {
            return Err(format!(
                "{}: threads ({}) must be a positive multiple of 32",
                self.name, self.schedule.threads
            ));
        }
        for dim in pattern_dims(&self.pattern) {
            match dim {
                Dim::Sym(sym) => {
                    if !self.dims.contains(&sym) {
                        return Err(format!("{}: undeclared dim '{sym}' in pattern", self.name));
                    }
                }
                Dim::Var(i) => {
                    if i as usize >= self.dims.len() {
                        return Err(format!(
                            "{}: dim var {i} out of declared dims ({})",
                            self.name,
                            self.dims.len()
                        ));
                    }
                }
                Dim::Lit(_) => {}
            }
        }
        let n_bufs = self.bufs.len();
        let n_scalars = self.scalars.len();
        let check_buf = |idx: usize, label: &str| -> Result<(), String> {
            if idx >= n_bufs {
                Err(format!("{}: {label} buf {idx} >= {n_bufs}", self.name))
            } else {
                Ok(())
            }
        };
        match &self.pattern {
            Pattern::Map { stores, .. } => {
                if stores.is_empty() {
                    return Err(format!("{}: Map must have >= 1 store", self.name));
                }
                let mut written = Vec::with_capacity(stores.len());
                for (dst, e) in stores {
                    check_buf(*dst, "store")?;
                    if self.bufs[*dst].access == Access::Read {
                        return Err(format!(
                            "{}: Map store targets read-only buf {} ({})",
                            self.name, *dst, self.bufs[*dst].name
                        ));
                    }
                    if written.contains(dst) {
                        return Err(format!(
                            "{}: Map writes duplicate dst buf {} ({}) under simultaneous-store semantics",
                            self.name, *dst, self.bufs[*dst].name
                        ));
                    }
                    written.push(*dst);
                    check_expr(self.name, e, n_bufs, n_scalars, false, &self.dims)?;
                }
            }
            Pattern::RowReduce {
                map_in,
                out_buf,
                post,
                ..
            } => {
                check_expr(self.name, map_in, n_bufs, n_scalars, false, &self.dims)?;
                check_buf(*out_buf, "out")?;
                for (dst, e) in post {
                    check_buf(*dst, "post")?;
                    check_expr(self.name, e, n_bufs, n_scalars, false, &self.dims)?;
                }
            }
            Pattern::Gemm {
                a_buf,
                b_buf,
                c_buf,
                alpha_param,
                epilogue,
                ..
            } => {
                check_buf(*a_buf, "a")?;
                check_buf(*b_buf, "b")?;
                check_buf(*c_buf, "c")?;
                if let Some(p) = alpha_param
                    && *p >= n_scalars
                {
                    return Err(format!("{}: alpha_param OOB", self.name));
                }
                if let Some(ep) = epilogue {
                    check_expr(self.name, ep, n_bufs, n_scalars, true, &self.dims)?;
                }
                if self.schedule.bm == 0
                    || self.schedule.bn == 0
                    || (!self.schedule.use_tensorops && self.schedule.bk == 0)
                {
                    return Err(format!("{}: GEMM tile dims must be nonzero", self.name));
                }
            }
            Pattern::CsrAccum {
                dst_buf,
                uniq_buf,
                src_buf,
                off_buf,
                cnt_buf,
                rows_buf,
                scale_param,
                ..
            } => {
                check_buf(*dst_buf, "dst")?;
                check_buf(*uniq_buf, "uniq")?;
                check_buf(*src_buf, "src")?;
                check_buf(*off_buf, "off")?;
                check_buf(*cnt_buf, "cnt")?;
                check_buf(*rows_buf, "rows")?;
                if *scale_param >= n_scalars {
                    return Err(format!("{}: scale_param OOB", self.name));
                }
            }
            Pattern::FlashAttn {
                q_buf,
                k_buf,
                v_buf,
                out_buf,
                ..
            } => {
                check_buf(*q_buf, "q")?;
                check_buf(*k_buf, "k")?;
                check_buf(*v_buf, "v")?;
                check_buf(*out_buf, "out")?;
            }
            Pattern::RaggedGemm {
                a_buf,
                b_buf,
                c_buf,
                off_buf,
                tok_buf,
                alpha_param,
                ..
            } => {
                check_buf(*a_buf, "a")?;
                check_buf(*b_buf, "b")?;
                check_buf(*c_buf, "c")?;
                check_buf(*off_buf, "off")?;
                check_buf(*tok_buf, "tok")?;
                if let Some(p) = alpha_param
                    && *p >= n_scalars
                {
                    return Err(format!("{}: alpha_param OOB", self.name));
                }
                if self.schedule.bm == 0 || self.schedule.bn == 0 || self.schedule.bk == 0 {
                    return Err(format!(
                        "{}: RaggedGemm tile dims must be nonzero",
                        self.name
                    ));
                }
            }
            Pattern::BlockSparseAttn {
                q_buf,
                k_buf,
                v_buf,
                sel_buf,
                cnt_buf,
                out_buf,
                scale_param,
                ..
            } => {
                check_buf(*q_buf, "q")?;
                check_buf(*k_buf, "k")?;
                check_buf(*v_buf, "v")?;
                check_buf(*sel_buf, "sel")?;
                check_buf(*cnt_buf, "cnt")?;
                check_buf(*out_buf, "out")?;
                if let Some(p) = scale_param
                    && *p >= n_scalars
                {
                    return Err(format!("{}: scale_param OOB", self.name));
                }
            }
            Pattern::AxisReduce {
                ops,
                map_in,
                out_bufs,
                ..
            } => {
                if ops.is_empty() || ops.len() != map_in.len() || ops.len() != out_bufs.len() {
                    return Err(format!(
                        "{}: AxisReduce ops/map_in/out_bufs lengths must match and be >= 1",
                        self.name
                    ));
                }
                for (e, dst) in map_in.iter().zip(out_bufs) {
                    check_expr(self.name, e, n_bufs, n_scalars, false, &self.dims)?;
                    check_buf(*dst, "out")?;
                }
            }
            Pattern::SparseAttnPull {
                q_buf,
                k_buf,
                v_buf,
                do_buf,
                sel_buf,
                cnt_buf,
                dq_buf,
                dk_buf,
                dv_buf,
                scale_param,
                ..
            } => {
                check_buf(*q_buf, "q")?;
                check_buf(*k_buf, "k")?;
                check_buf(*v_buf, "v")?;
                check_buf(*do_buf, "do")?;
                check_buf(*sel_buf, "sel")?;
                check_buf(*cnt_buf, "cnt")?;
                check_buf(*dq_buf, "dq")?;
                check_buf(*dk_buf, "dk")?;
                check_buf(*dv_buf, "dv")?;
                if let Some(p) = scale_param
                    && *p >= n_scalars
                {
                    return Err(format!("{}: scale_param OOB", self.name));
                }
            }
            Pattern::SmallSpd {
                g_buf,
                q_buf,
                inv_buf,
                ridge_param,
                tol_param,
                ..
            } => {
                check_buf(*g_buf, "g")?;
                check_buf(*q_buf, "q")?;
                check_buf(*inv_buf, "inv")?;
                if *ridge_param >= n_scalars || *tol_param >= n_scalars {
                    return Err(format!("{}: SmallSpd scalar param OOB", self.name));
                }
            }
            Pattern::TopK {
                in_buf,
                val_buf,
                idx_buf,
                ..
            } => {
                check_buf(*in_buf, "in")?;
                check_buf(*val_buf, "val")?;
                check_buf(*idx_buf, "idx")?;
            }
            Pattern::SegmentReduce {
                map_in,
                off_buf,
                out_buf,
                ..
            } => {
                check_buf(*off_buf, "off")?;
                check_buf(*out_buf, "out")?;
                check_expr(self.name, map_in, n_bufs, n_scalars, false, &self.dims)?;
            }
            Pattern::Scan {
                a_buf,
                b_buf,
                h_buf,
                out_buf,
                ..
            } => {
                check_buf(*a_buf, "a")?;
                check_buf(*b_buf, "b")?;
                check_buf(*h_buf, "h")?;
                check_buf(*out_buf, "out")?;
                if *out_buf == *a_buf || *out_buf == *b_buf || *out_buf == *h_buf {
                    return Err(format!(
                        "{}: Scan out_buf must not alias a/b/h inputs",
                        self.name
                    ));
                }
            }
        }
        Ok(())
    }

    /// Static read/write buffer footprint (sorted, deduped): the effect
    /// signature of this kernel, used for fusion legality and plan barriers.
    /// Accumulating outputs (`accum`, `CsrAccum` dst) count as read+write.
    pub fn footprint(&self) -> (Vec<usize>, Vec<usize>) {
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        match &self.pattern {
            Pattern::Map { stores, .. } => {
                for (dst, e) in stores {
                    expr_bufs(e, &mut reads);
                    writes.push(*dst);
                }
            }
            Pattern::RowReduce {
                map_in,
                out_buf,
                post,
                ..
            } => {
                expr_bufs(map_in, &mut reads);
                writes.push(*out_buf);
                for (dst, e) in post {
                    expr_bufs(e, &mut reads);
                    writes.push(*dst);
                }
            }
            Pattern::Gemm {
                accum,
                a_buf,
                b_buf,
                c_buf,
                epilogue,
                ..
            } => {
                reads.push(*a_buf);
                reads.push(*b_buf);
                if *accum {
                    reads.push(*c_buf);
                }
                if let Some(ep) = epilogue {
                    expr_bufs(ep, &mut reads);
                }
                writes.push(*c_buf);
            }
            Pattern::CsrAccum {
                dst_buf,
                uniq_buf,
                src_buf,
                off_buf,
                cnt_buf,
                rows_buf,
                ..
            } => {
                reads.extend([*dst_buf, *uniq_buf, *src_buf, *off_buf, *cnt_buf, *rows_buf]);
                writes.push(*dst_buf);
            }
            Pattern::FlashAttn {
                q_buf,
                k_buf,
                v_buf,
                out_buf,
                ..
            } => {
                reads.extend([*q_buf, *k_buf, *v_buf]);
                writes.push(*out_buf);
            }
            Pattern::RaggedGemm {
                accum,
                a_buf,
                b_buf,
                c_buf,
                off_buf,
                tok_buf,
                ..
            } => {
                reads.extend([*a_buf, *b_buf, *off_buf, *tok_buf]);
                if *accum {
                    reads.push(*c_buf);
                }
                writes.push(*c_buf);
            }
            Pattern::BlockSparseAttn {
                q_buf,
                k_buf,
                v_buf,
                sel_buf,
                cnt_buf,
                out_buf,
                ..
            } => {
                reads.extend([*q_buf, *k_buf, *v_buf, *sel_buf, *cnt_buf]);
                writes.push(*out_buf);
            }
            Pattern::AxisReduce {
                map_in, out_bufs, ..
            } => {
                for e in map_in {
                    expr_bufs(e, &mut reads);
                }
                writes.extend(out_bufs.iter().copied());
            }
            Pattern::SparseAttnPull {
                q_buf,
                k_buf,
                v_buf,
                do_buf,
                sel_buf,
                cnt_buf,
                dq_buf,
                dk_buf,
                dv_buf,
                ..
            } => {
                reads.extend([*q_buf, *k_buf, *v_buf, *do_buf, *sel_buf, *cnt_buf]);
                writes.extend([*dq_buf, *dk_buf, *dv_buf]);
            }
            Pattern::SmallSpd {
                g_buf,
                q_buf,
                inv_buf,
                ..
            } => {
                reads.push(*g_buf);
                writes.extend([*q_buf, *inv_buf]);
            }
            Pattern::TopK {
                in_buf,
                val_buf,
                idx_buf,
                ..
            } => {
                reads.push(*in_buf);
                writes.extend([*val_buf, *idx_buf]);
            }
            Pattern::SegmentReduce {
                map_in,
                off_buf,
                out_buf,
                ..
            } => {
                expr_bufs(map_in, &mut reads);
                reads.push(*off_buf);
                writes.push(*out_buf);
            }
            Pattern::Scan {
                a_buf,
                b_buf,
                h_buf,
                out_buf,
                ..
            } => {
                reads.extend([*a_buf, *b_buf, *h_buf]);
                writes.push(*out_buf);
            }
        }
        reads.sort_unstable();
        reads.dedup();
        writes.sort_unstable();
        writes.dedup();
        (reads, writes)
    }

    /// Synthesizes a `baux::semantics::kernel::Contract` automatically (zero
    /// hand-maintained contract tables; always deterministic & spill-audited).
    pub fn contract(&self) -> Contract {
        let slots: Vec<Slot> = self
            .bufs
            .iter()
            .map(|b| Slot {
                name: b.name,
                elem: match b.dtype {
                    DType::F32 => Elem::F32,
                    DType::F16 => Elem::F16,
                    DType::Bf16 => Elem::Bf16,
                    DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => Elem::I8,
                    DType::U32 | DType::I32 => Elem::U32,
                },
                scale: Scale::UNIT,
                access: match b.access {
                    Access::Read => KAccess::Read,
                    Access::Write => KAccess::WriteUnique,
                    Access::ReadWrite => KAccess::ReadWriteUnique,
                },
                space: Space::Device,
            })
            .collect();
        let (grid, smem) = match &self.pattern {
            Pattern::Map { .. } => (
                GridKind::Flat {
                    tile: self.schedule.threads,
                },
                0,
            ),
            Pattern::RowReduce { .. } => {
                (GridKind::Flat { tile: 1 }, (self.schedule.threads / 32) * 4)
            }
            Pattern::Gemm { .. } => {
                let smem = if self.schedule.use_tensorops {
                    0
                } else {
                    let pad = self.schedule.smem_pad;
                    let eb = self.schedule.stage_dtype.bytes();
                    (self.schedule.bm * (self.schedule.bk + pad)
                        + self.schedule.bk * (self.schedule.bn + pad))
                        * eb
                };
                (
                    GridKind::Tile3D {
                        bx: self.schedule.bn,
                        by: self.schedule.bm,
                    },
                    smem,
                )
            }
            Pattern::CsrAccum { .. } => (GridKind::Flat { tile: 1 }, 0),
            Pattern::FlashAttn { .. } => (
                GridKind::Flat { tile: 1 },
                self.schedule.bm * self.schedule.bn * self.schedule.stage_dtype.bytes(),
            ),
            Pattern::RaggedGemm { .. } => (
                GridKind::Tile2D {
                    bx: self.schedule.bn,
                    by: self.schedule.bm,
                },
                (self.schedule.bm * (self.schedule.bk + self.schedule.smem_pad)
                    + self.schedule.bk * (self.schedule.bn + self.schedule.smem_pad))
                    * self.schedule.stage_dtype.bytes(),
            ),
            Pattern::BlockSparseAttn { .. } | Pattern::SparseAttnPull { .. } => (
                GridKind::Flat { tile: 1 },
                (self.schedule.threads + self.schedule.threads / 32) * 4,
            ),
            Pattern::AxisReduce { ops, .. } => (
                GridKind::Flat { tile: 1 },
                (self.schedule.threads / 32) * 4 * (ops.len() as u32).max(1),
            ),
            Pattern::SmallSpd { .. } => (GridKind::Flat { tile: 1 }, 4 * 32 * 32 * 4 + 64),
            Pattern::TopK { k, .. } => (
                GridKind::Flat { tile: 1 },
                // Compile-time bound when k is literal; symbolic k falls back
                // to one rank slot.
                match k {
                    Dim::Lit(n) => (n + 1) * 8,
                    Dim::Sym(_) | Dim::Var(_) => 8,
                },
            ),
            Pattern::SegmentReduce { .. } | Pattern::Scan { .. } => {
                (GridKind::Flat { tile: 1 }, (self.schedule.threads / 32) * 4)
            }
        };
        Contract {
            name: self.name,
            slots,
            arg: ArgKind::Gemm,
            threads: self.schedule.threads,
            smem,
            grid,
        }
    }
}

/// A multi-kernel backend-independent program (pure FBIP value).
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub name: &'static str,
    pub kernels: Vec<KernelSpec>,
}

impl Program {
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            kernels: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_kernel(mut self, spec: KernelSpec) -> Self {
        self.kernels.push(spec);
        self
    }

    pub fn validate(&self) -> Result<(), String> {
        for k in &self.kernels {
            k.validate()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::semantics::ir::cpu::{emit_rust, eval_kernel};
    use crate::semantics::ir::hardcaml::{RtlConfig, emit_hardcaml};
    use crate::semantics::ir::hlo::emit_hlo;
    use crate::semantics::ir::metal::emit_metal;
    use crate::semantics::ir::tileir::{TILEIR_MAGIC, TileIrVersion, decode_header, emit_bytecode};

    #[test]
    fn expr_let() {
        let m = Dim::Sym("m");
        let n = Dim::Sym("n");
        let mat = Shape::Mat(m, n);

        // Unbound Var rejected by validate().
        let bad = KernelSpec {
            name: "bad_var",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("y", DType::F32, mat, Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::add(Expr::mat(0), Expr::var(7)))],
            },
        };
        assert!(bad.validate().is_err());

        // Self-reference inside Let rhs rejected unless outer bound.
        let bad_rhs = KernelSpec {
            name: "bad_rhs",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("y", DType::F32, mat, Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::let_in(0, Expr::var(0), Expr::var(0)))],
            },
        };
        assert!(bad_rhs.validate().is_err());

        // Nested Let + shadowing + multi-use shared subexpression:
        // let v0 = x + 1.5 in
        //   let v1 = v0 * v0 in
        //     (let v0 = v1 + 0.5 in v0 * v0) + v0
        let shared = Expr::let_in(
            0,
            Expr::add(Expr::mat(0), Expr::c(1.5)),
            Expr::let_in(
                1,
                Expr::mul(Expr::var(0), Expr::var(0)),
                Expr::add(
                    Expr::let_in(
                        0,
                        Expr::add(Expr::var(1), Expr::c(0.5)),
                        Expr::mul(Expr::var(0), Expr::var(0)),
                    ),
                    Expr::var(0),
                ),
            ),
        );
        let spec = KernelSpec {
            name: "let_poly",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("y", DType::F32, mat, Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, shared)],
            },
        };
        spec.validate().unwrap();

        // 1. CPU reference execution.
        let env = [("m", 4u32), ("n", 4u32)];
        let x: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let mut bufs = vec![x.clone(), vec![0.0; 16]];
        eval_kernel(&spec, &env, &[], &mut bufs, &vec![Vec::new(); 2]).unwrap();
        for (&xi, &yi) in x.iter().zip(&bufs[1]) {
            let v0 = xi + 1.5;
            let v1 = v0 * v0;
            let inner = v1 + 0.5;
            let want = inner * inner + v0;
            assert!((yi - want).abs() < 1e-5, "xi={xi} got={yi} want={want}");
        }

        // 2. Rust emission.
        let rs = emit_rust(&spec).unwrap();
        assert!(rs.contains("let lv_0: f32 = "));
        assert!(rs.contains("let lv_1: f32 = "));

        // 3. Metal 4 MSL emission (hoisted const float _v0, _v1, _v2).
        let msl = emit_metal(&spec).unwrap();
        assert!(msl.contains("const float _v0 = "), "msl:\n{msl}");
        assert!(msl.contains("const float _v1 = "), "msl:\n{msl}");
        assert!(msl.contains("const float _v2 = "), "msl:\n{msl}");

        // 4. StableHLO MLIR emission (%let_0, %let_1, %let_0_1 reused).
        let hlo = emit_hlo(&spec, &env).unwrap();
        assert!(hlo.contains("%let_0 = "), "hlo:\n{hlo}");
        assert!(hlo.contains("%let_1 = "), "hlo:\n{hlo}");
        assert!(hlo.contains("%let_0_1 = "), "hlo:\n{hlo}");
        assert!(hlo.contains("%let_0, %let_0"), "hlo:\n{hlo}");

        // 5. CUDA TileIR binary bytecode emission.
        let bc = emit_bytecode(&spec, 100, TileIrVersion::V13_2).unwrap();
        assert_eq!(&bc[..8], &TILEIR_MAGIC);
        assert!(decode_header(&bc).is_ok());

        // 6. Hardcaml OCaml RTL emission.
        let cfg = RtlConfig {
            bits: 16,
            frac_bits: 8,
            lanes: 2,
            pipeline: false,
        };
        let ml = emit_hardcaml(&spec, &env, cfg).unwrap();
        assert!(ml.contains("let v0 = "), "ml:\n{ml}");
        assert!(ml.contains("let v1 = "), "ml:\n{ml}");
    }
}
