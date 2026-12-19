//! Composable tile-graph intermediate representation, constraint-based layout
//! inference solver, and multi-target lowering (`#![no_std]`).
//!
//! Replaces opaque macro-op templates with six composable tile primitives
//! (`AsyncCopy`, `Mma`, `Reduce`, `Map`, `Cast`, `Relayout`) inside explicit
//! persistent/pipelined [`StageLoop`] regions with producer/consumer
//! [`TileRole`] register budgets and [`ProfileRegion`] annotations.
//!
//! Layout inference follows a fuel-bounded constraint propagation solver over
//! [`MemorySpace`] (`Global`, `Shared`, `Reg`, `Tensor`), propagating
//! [`TiledLayout`] and [`SharedTransform`] across `Mma -> Reduce -> Map -> Mma`
//! chains (FlashAttention, GEMM+epilogue, and fused on-chip Polar Express) and
//! verifying `Divides` and `SharedPlan` SRAM budgets at compile time.

use alloc::vec;

use super::layout::{SharedTransform, Swizzle, TiledLayout};
use super::uop::DType;

mod cpu;
mod emit;
mod graph;
mod graphs;
mod liveness;
mod lower;
mod opt;
mod sched;
mod solve;
mod target;

pub use lower::{
    axis_graph, csr_graph, lower_opt, lower_spec, map_graph, mhc_graph, ragged_graph, red_graph,
    scan_graph, seg_graph, sink_graph, sparse_graph, spd_graph, spull_graph, topk_graph,
};

/// Per-CTA shared-memory budget (bytes) of NVIDIA `sm`: `>= 90` 227 KB, `80`
/// 163 KB, Ada `86`/`89` and everything else 99 KB.
pub const fn sm_sram(sm: u32) -> u32 {
    match sm {
        90.. => 227 * 1024,
        86 | 89 => 99 * 1024,
        80 => 163 * 1024,
        _ => 99 * 1024,
    }
}

/// Hardware target controlling native MMA layouts, SRAM limits, and
/// asynchronous pipeline capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileTarget {
    /// Apple Metal 4 (`mpp::tensor_ops::matmul2d` + `cooperative_tensor`, 32 KB
    /// SRAM, 96 GPRs/thread).
    Metal4 { simdgroups: u32, sram_bytes: u32 },
    /// NVIDIA Ada (`sm_89`: L4/RTX 4090, 99 KB SRAM, 255 regs/thread).
    AdaSm89 { sram_bytes: u32 },
    /// NVIDIA Hopper (`sm_90`: `wgmma` + TMA + `setmaxregister`, 227 KB SRAM).
    HopperSm90 { sram_bytes: u32 },
    /// NVIDIA Blackwell (`sm_100`: `tcgen05` + TMEM + collective TMA, 227 KB
    /// SRAM).
    BlackwellSm100 { sram_bytes: u32, collective: bool },
}

impl TileTarget {
    pub const fn metal_apple() -> Self {
        Self::Metal4 {
            simdgroups: 4,
            sram_bytes: 32 * 1024,
        }
    }

    pub const fn ada() -> Self {
        Self::AdaSm89 {
            sram_bytes: 99 * 1024,
        }
    }

    pub const fn hopper() -> Self {
        Self::HopperSm90 {
            sram_bytes: 227 * 1024,
        }
    }

    pub const fn blackwell(collective: bool) -> Self {
        Self::BlackwellSm100 {
            sram_bytes: 227 * 1024,
            collective,
        }
    }

    pub const fn sram_limit(self) -> u32 {
        match self {
            Self::Metal4 { sram_bytes, .. }
            | Self::AdaSm89 { sram_bytes }
            | Self::HopperSm90 { sram_bytes }
            | Self::BlackwellSm100 { sram_bytes, .. } => sram_bytes,
        }
    }

    /// CTAs per SM (`1..=2`) allowed by both the SRAM budget for `smem_bytes`
    /// and the 64K-register file for `peak_regs` per thread.
    pub const fn max_occupancy(self, smem_bytes: u32, peak_regs: u32) -> u32 {
        let by_sram = match self.sram_limit().checked_div(smem_bytes) {
            Some(v) => v,
            None => 2,
        };
        let by_regs = 65536 / (self.threads() * if peak_regs == 0 { 1 } else { peak_regs });
        let n = if by_sram < by_regs { by_sram } else { by_regs };
        if n < 1 {
            1
        } else if n > 2 {
            2
        } else {
            n
        }
    }

    pub const fn max_regs(self) -> u32 {
        match self {
            Self::Metal4 { .. } => 96,
            Self::AdaSm89 { .. } | Self::HopperSm90 { .. } | Self::BlackwellSm100 { .. } => 255,
        }
    }

    pub const fn threads(self) -> u32 {
        match self {
            Self::Metal4 { simdgroups, .. } => simdgroups * 32,
            Self::AdaSm89 { .. } | Self::HopperSm90 { .. } | Self::BlackwellSm100 { .. } => 128,
        }
    }

    /// True on targets where tensor-core MMA throughput outpaces SFU `exp2`.
    pub const fn sfu_bound(self) -> bool {
        true
    }

    pub fn mma_layout(self) -> TiledLayout {
        match self {
            Self::Metal4 { .. } | Self::AdaSm89 { .. } => TiledLayout::metal_tile(),
            Self::HopperSm90 { .. } => TiledLayout::wgmma(),
            Self::BlackwellSm100 { .. } => TiledLayout::tcgen(),
        }
    }

    pub fn row_layout(self) -> TiledLayout {
        match self {
            Self::Metal4 { .. } | Self::AdaSm89 { .. } => TiledLayout::metal_row(),
            Self::HopperSm90 { .. } | Self::BlackwellSm100 { .. } => TiledLayout::wgmma_row(),
        }
    }

    pub fn shared_tf(self, dtype: DType) -> SharedTransform {
        match self {
            Self::Metal4 { .. } => SharedTransform::untiled(),
            Self::AdaSm89 { .. } => {
                let sw_elems = (64 / dtype.bytes().max(1)).max(8);
                SharedTransform::new(vec![32, sw_elems], Swizzle::B64).unwrap()
            }
            Self::HopperSm90 { .. } => {
                let sw_elems = (128 / dtype.bytes().max(1)).max(8);
                SharedTransform::new(vec![64, sw_elems], Swizzle::B128).unwrap()
            }
            Self::BlackwellSm100 { .. } => {
                let sw_elems = (128 / dtype.bytes().max(1)).max(8);
                SharedTransform::new(vec![8, sw_elems], Swizzle::B128).unwrap()
            }
        }
    }

    /// True if MMA operands can read directly from `Global` device tensors
    /// without explicit shared-memory staging (Apple Silicon cache hierarchy).
    pub const fn direct_mma(self) -> bool {
        matches!(self, Self::Metal4 { .. })
    }
}

pub use cpu::{eval_cpu, exp2_cubic};
pub use emit::emit_cuda;
pub use graph::{
    BufferMode, BufferedRef, PipelineCb, TileGraph, TileHints, TileOp, TileType, TileVal,
};
pub use graphs::{collective_graph, flash_graph, gemm_graph, polar_graph};
pub use liveness::{RegReport, check_regs, reg_report};
pub use opt::{OptConfig, OptReport, opt_graph};
pub use sched::check_sched;
pub use solve::{Constraint, LayoutSolution, solve_layouts};
pub use target::{GridPolicy, TileRole, WarpRole};

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeMap;
    use alloc::vec;

    use super::super::layout::{BlockSpec, LayoutExpr, MemorySpace, TiledLayout};
    use super::super::uop::{DType, Dim, TileSchedule};
    use super::*;

    #[test]
    fn flash_targets() {
        for target in [
            TileTarget::metal_apple(),
            TileTarget::hopper(),
            TileTarget::blackwell(true),
        ] {
            let g = flash_graph(target, DType::Bf16, 64);
            let sol = solve_layouts(&g, target).unwrap();
            assert!(sol.relayout_edges.is_empty());
            assert!(sol.shared_plan.total_bytes <= target.sram_limit());
            assert!(sol.iterations >= 1);
            // Metal 4 direct global MMA requires zero shared staging bytes.
            if matches!(target, TileTarget::Metal4 { .. }) {
                assert_eq!(sol.shared_plan.total_bytes, 0);
            } else {
                assert!(sol.shared_plan.total_bytes > 0);
            }
        }
    }

    #[test]
    fn polar_emit() {
        let g_m4 = polar_graph(TileTarget::metal_apple(), 32, 5, DType::Bf16);
        let sol_m4 = solve_layouts(&g_m4, TileTarget::metal_apple()).unwrap();
        // Union overlays x_stage and epilogue_stage at offset 0.
        assert_eq!(sol_m4.shared_plan.offset("x_stage"), Some(0));
        assert_eq!(sol_m4.shared_plan.offset("epilogue_stage"), Some(0));
        assert_eq!(sol_m4.shared_plan.total_bytes, 32 * 32 * 2);

        let g_b200 = polar_graph(TileTarget::blackwell(true), 128, 5, DType::Bf16);
        let mlir = emit_cuda(&g_b200, TileTarget::blackwell(true), 100).unwrap();
        assert!(mlir.contains("cuda_tile.mmaf"));
        assert!(mlir.contains("cuda_tile.for %iv_polar_iters"));
        assert!(mlir.contains("num_cta_in_cga = 2"));
    }

    #[test]
    fn map_bridge() {
        let spec = crate::ops::axpby();
        let g = map_graph(&spec, &[("m", 4), ("n", 3)]).unwrap();
        assert_eq!(g.values.len(), 3);
        assert_eq!(g.ty(TileVal(0)).shape, vec![4, 3]);
        assert_eq!(g.ops.len(), 1);
        let sol = solve_layouts(&g, TileTarget::hopper()).unwrap();
        assert_eq!(sol.shared_plan.total_bytes, 0);
        let mlir = emit_cuda(&g, TileTarget::hopper(), 90).unwrap();
        assert!(mlir.contains("axpby"), "{mlir}");
        let gemm = crate::ops::bgemm(false, false, false, TileSchedule::default());
        assert!(map_graph(&gemm, &[("batch", 1), ("m", 4), ("n", 4), ("k", 4)]).is_err());
    }

    #[test]
    fn bad_divides() {
        let target = TileTarget::hopper();
        let mut g = TileGraph::new(
            "bad_div",
            GridPolicy::Tiled {
                x: Dim::Lit(1),
                y: Dim::Lit(1),
                z: Dim::Lit(1),
            },
        );
        let a_g = g.val("a_g", vec![64, 50], DType::Bf16, MemorySpace::Global);
        let a_s = g.val("a_s", vec![64, 50], DType::Bf16, MemorySpace::Shared);
        g.ops.push(TileOp::AsyncCopy {
            src: a_g,
            dst: a_s,
            barrier: None,
            collective: false,
        });
        let err = solve_layouts(&g, target).unwrap_err();
        assert!(err.contains("not divisible"));
    }

    #[test]
    fn collective_pipeline() {
        let bw = TileTarget::blackwell(true);
        let cg = collective_graph(bw, DType::Bf16, 128, 128, 64, 4);
        let mlir = emit_cuda(&cg, bw, 100).unwrap();
        assert!(mlir.contains("remote_store_tko"));
        assert!(mlir.contains("dynamic_sched = true"));
        assert!(mlir.contains("num_cta_in_cga = 2"));
        assert!(mlir.contains("cuda_tile.warp_map"));
        assert!(mlir.contains("acc_slots = 2"));

        // Symbolic LayoutExpr algebra and transferability predicate.
        let mut env = BTreeMap::new();
        env.insert(0, TiledLayout::metal_tile());
        let red_expr = LayoutExpr::Reduce {
            src: alloc::boxed::Box::new(LayoutExpr::Var(0)),
            axis: 1,
        };
        assert_eq!(red_expr.eval(&env).unwrap(), Some(TiledLayout::metal_row()));
        assert!(TiledLayout::metal_tile().is_transferable(&TiledLayout::metal_tile()));
        assert!(!TiledLayout::metal_tile().is_transferable(&TiledLayout::wgmma()));

        // BufferedRef classifies invariant Q as Hoisted, Metal 4 global as
        // DirectGlobal, and Blackwell K/V as RingStaged with static in-bounds
        // proof.
        let q_spec = BlockSpec::new(vec![64, 64], vec![Some(0), None], MemorySpace::Global);
        let k_spec = BlockSpec::new(vec![64, 64], vec![Some(1), None], MemorySpace::Global);
        let q_ref = BufferedRef::classify(TileVal(0), q_spec, 1, &[4096, 64], 3, bw);
        assert_eq!(q_ref.mode, BufferMode::Hoisted);
        let k_bw = BufferedRef::classify(TileVal(1), k_spec.clone(), 1, &[4096, 64], 3, bw);
        assert_eq!(
            k_bw.mode,
            BufferMode::RingStaged {
                slots: 3,
                in_bounds: true
            }
        );
        let k_m4 = BufferedRef::classify(
            TileVal(1),
            k_spec,
            1,
            &[4096, 64],
            3,
            TileTarget::metal_apple(),
        );
        assert_eq!(k_m4.mode, BufferMode::DirectGlobal);

        // Compile-time check_sched gate accepts legal schedules and prunes SRAM
        // overflow.
        let ok_m4 = TileSchedule::metal4_tops(32, 32, 4, false);
        assert!(check_sched(ok_m4, TileTarget::metal_apple(), DType::Bf16, true).is_ok());
        // Direct O_tg accumulate fits 64x32 (29 KB) while 64x64 overflows 32 KB.
        let fit_attn_m4 = TileSchedule::metal4_tops(64, 32, 8, false);
        assert!(check_sched(fit_attn_m4, TileTarget::metal_apple(), DType::Bf16, true).is_ok());
        let big_attn_m4 = TileSchedule::metal4_tops(64, 64, 8, false);
        assert!(check_sched(big_attn_m4, TileTarget::metal_apple(), DType::Bf16, true).is_err());
        let big_gemm_m4 = TileSchedule::metal4_tops(128, 128, 8, false);
        assert!(check_sched(big_gemm_m4, TileTarget::metal_apple(), DType::Bf16, false).is_err());
        let mut bad_epi = TileSchedule::default();
        bad_epi.bm = 64;
        bad_epi.epi_m = 48;
        assert!(check_sched(bad_epi, bw, DType::Bf16, false).is_err());
    }
}
