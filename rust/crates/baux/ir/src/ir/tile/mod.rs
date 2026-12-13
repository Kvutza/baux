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
pub(crate) mod metal;
pub(crate) mod metal_gemm;
pub(crate) mod metal_ops;
mod opt;
mod sched;
mod solve;
mod target;

pub use lower::{lower_spec, map_graph, red_graph};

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
        let by_sram = if smem_bytes == 0 {
            2
        } else {
            self.sram_limit() / smem_bytes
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
pub use metal::{MetalTile, emit_metal};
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
    fn test_flashgraph() {
        use super::super::tileir::{TileIrVersion, decode_header, emit_tilegraph};

        let (n, d) = (32usize, 32usize);
        let scale = 0.25f32;
        let fill = |seed: usize| -> Vec<f32> {
            (0..n * d)
                .map(|i| (((i * 7 + seed * 13) % 17) as f32 - 8.0) * 0.1)
                .collect()
        };
        let (q, k, v) = (fill(1), fill(2), fill(3));
        for target in [TileTarget::metal_apple(), TileTarget::ada()] {
            let g = flash_graph(target, DType::F32, 32);
            let env = [("seq_kv", 32u32)];
            let out = eval_cpu(&g, &[q.clone(), k.clone(), v.clone()], &[scale], &env).unwrap();
            let mut want = vec![0.0f32; n * d];
            for i in 0..n {
                let s: Vec<f32> = (0..n)
                    .map(|j| (0..d).map(|p| q[i * d + p] * k[j * d + p]).sum::<f32>() * scale)
                    .collect();
                let mx = s.iter().copied().fold(f32::MIN, f32::max);
                let e: Vec<f32> = s.iter().map(|x| (x - mx).exp()).collect();
                let z: f32 = e.iter().sum();
                for p in 0..d {
                    want[i * d + p] = (0..n).map(|j| e[j] * v[j * d + p]).sum::<f32>() / z;
                }
            }
            for (a, b) in out[3].iter().zip(&want) {
                assert!(a.is_finite() && (a - b).abs() < 1e-4, "{a} vs {b}");
            }
        }

        let m4 = TileTarget::metal_apple();
        let mt = emit_metal(&flash_graph(m4, DType::F32, 32), m4, &[("seq_kv", 32)]).unwrap();
        assert!(mt.msl.contains("kernel void tile_flash_attn"));
        assert!(mt.smem_bytes <= m4.sram_limit() && mt.peak_regs <= 96);

        for sm in [89u32, 90] {
            let target = if sm == 89 {
                TileTarget::ada()
            } else {
                TileTarget::hopper()
            };
            let g = flash_graph(target, DType::F32, 32);
            let bin =
                emit_tilegraph(&g, target, sm, TileIrVersion::V13_3, &[("seq_kv", 32)]).unwrap();
            assert!(decode_header(&bin).is_ok());
            let sol = solve_layouts(&g, target).unwrap();
            let regs = reg_report(&g, target);
            let occ = target.max_occupancy(sol.shared_plan.total_bytes, regs.peak_regs);
            assert!((1..=2).contains(&occ));
        }
        assert_eq!(sm_sram(89), 99 * 1024);
        assert_eq!(sm_sram(90), 227 * 1024);
        assert_eq!(TileTarget::ada().max_occupancy(52 * 1024, 32), 1);
        assert_eq!(TileTarget::hopper().max_occupancy(52 * 1024, 32), 2);
        assert_eq!(TileTarget::ada().max_occupancy(0, 32), 2);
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
        let big_attn_m4 = TileSchedule::metal4_tops(64, 64, 8, false);
        assert!(check_sched(big_attn_m4, TileTarget::metal_apple(), DType::Bf16, true).is_err());
        let mut bad_epi = TileSchedule::default();
        bad_epi.bm = 64;
        bad_epi.epi_m = 48;
        assert!(check_sched(bad_epi, bw, DType::Bf16, false).is_err());
    }

    #[test]
    fn test_tilepipe() {
        use super::super::tileir::{TileIrVersion, decode_header, emit_tilegraph};

        // 1. Register-liveness gate catches 96-GPR overflow on Metal 4.
        let big_m4 = gemm_graph(
            TileTarget::metal_apple(),
            128,
            128,
            32,
            DType::F32,
            false,
            false,
        );
        assert!(check_regs(&big_m4, TileTarget::metal_apple()).is_err());

        // 2. Single GEMM TileGraph lowers to CPU, Metal 4 MSL, and CUDA TileIR binary.
        let mut g_gemm = gemm_graph(
            TileTarget::metal_apple(),
            32,
            32,
            32,
            DType::F32,
            false,
            false,
        );
        opt_graph(&mut g_gemm, TileTarget::metal_apple(), OptConfig::default()).unwrap();
        let a: Vec<f32> = (0..1024).map(|i| (i % 7) as f32 * 0.25).collect();
        let b: Vec<f32> = (0..1024).map(|i| ((i * 3) % 5) as f32 * 0.2).collect();
        let cpu_out = eval_cpu(&g_gemm, &[a.clone(), b.clone()], &[], &[("k", 32)]).unwrap();
        let mut ref_c = vec![0.0f32; 1024];
        for i in 0..32 {
            for j in 0..32 {
                for p in 0..32 {
                    ref_c[i * 32 + j] += a[i * 32 + p] * b[p * 32 + j];
                }
            }
        }
        for i in 0..1024 {
            assert!((cpu_out[2][i] - ref_c[i]).abs() < 1e-4);
        }
        let m4_gemm = emit_metal(&g_gemm, TileTarget::metal_apple(), &[("k", 32)]).unwrap();
        assert!(m4_gemm.msl.contains("kernel void tile_gemm"));
        assert!(m4_gemm.peak_regs <= 96);

        let g_gemm_cu = gemm_graph(TileTarget::ada(), 32, 32, 32, DType::F32, false, false);
        let bin = emit_tilegraph(
            &g_gemm_cu,
            TileTarget::ada(),
            89,
            TileIrVersion::V13_3,
            &[("k", 32)],
        )
        .unwrap();
        let hdr = decode_header(&bin).unwrap();
        assert_eq!((hdr.major, hdr.minor), (13, 3));

        // 3. Shared opt_graph enables FA4 [ZHS+26] conditional rescaling + FMA exp2 and
        //    Colfax spare-SRAM de-aliasing on polar_graph.
        let mut g_flash = flash_graph(TileTarget::ada(), DType::Bf16, 64);
        let frep = opt_graph(&mut g_flash, TileTarget::ada(), OptConfig::default()).unwrap();
        assert!(frep.cond_rescale && frep.partial_fma_exp2);
        assert_eq!(g_flash.hints.rescale_tau, Some(8.0));
        assert!(frep.ping_pong_loops >= 1);

        let mut g_pol = polar_graph(TileTarget::metal_apple(), 32, 2, DType::Bf16);
        let prep = opt_graph(&mut g_pol, TileTarget::metal_apple(), OptConfig::default()).unwrap();
        assert_eq!(prep.dealiased_unions, 1);
        let m4_pol = emit_metal(&g_pol, TileTarget::metal_apple(), &[]).unwrap();
        assert!(m4_pol.msl.contains("kernel void tile_polar_express"));
        let bin_pol =
            emit_tilegraph(&g_pol, TileTarget::ada(), 89, TileIrVersion::V13_3, &[]).unwrap();
        assert!(decode_header(&bin_pol).is_ok());

        // 4. Verify [ZHS+26] degree-3 minimax exp2_cubic accuracy on [0, 1).
        let mut max_rel = 0.0f32;
        for i in 0..1024 {
            let x = (i as f32) / 1024.0;
            let got = exp2_cubic(x);
            let want = baux_semantics::real::Real::exp(x * core::f32::consts::LN_2);
            max_rel = max_rel.max(((got - want) / want).abs());
        }
        assert!(max_rel < 1e-4, "exp2_cubic max_rel={max_rel}");
    }

    #[test]
    fn test_tilem4() {
        let m4_8 = TileTarget::Metal4 {
            simdgroups: 8,
            sram_bytes: 32 * 1024,
        };
        let g = gemm_graph(m4_8, 64, 64, 32, DType::F16, false, false);
        let mt = emit_metal(&g, m4_8, &[("m", 1024), ("n", 1024), ("k", 1024)]).unwrap();
        assert_eq!(mt.groups, [16, 16, 1]);
        assert_eq!(mt.threads, 256);
        assert_eq!(mt.smem_bytes, 0);
        assert!(mt.peak_regs <= 96);
        assert!(mt.msl.contains("matmul2d_descriptor(64, 64, 32"));
        assert!(mt.msl.contains("planar_snake"));
        assert!(mt.msl.contains("device half* a_gmem"));
    }
}
