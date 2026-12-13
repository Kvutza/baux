//! Typed, shape-polymorphic, pure FBIP UOp & 5-pattern scheduled kernel IR.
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

pub(super) use expr::expr_bufs;
pub(crate) use expr::is_colpost;
pub use expr::{BinOp, Expr, ReduceOp, UnOp};
pub use pattern::{AttnMask, MhcOp, Pattern};
pub use sched::PrecisionContract;
pub use spec::{KernelSpec, Program};

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::cpu::{emit_rust, eval_kernel};
    use crate::hardcaml::{RtlConfig, emit_hardcaml};
    use crate::hlo::emit_hlo;
    use crate::metal::emit_metal;
    use crate::tileir::{TILEIR_MAGIC, TileIrVersion, decode_header, emit_bytecode};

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
