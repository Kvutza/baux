//! Compile-time microsecond autotuner schedule legality and SRAM capacity
//! verification against [`TileTarget`].

use alloc::format;
use alloc::string::String;
use alloc::vec;

use super::super::layout::{SharedNode, SharedPlan};
use super::super::uop::{DType, TileSchedule};
use super::target::TileTarget;

fn check_bounds(sc: TileSchedule, is_attn: bool) -> Result<(), String> {
    if sc.bm < 16 || sc.bn < 16 {
        return Err(format!("tile {}x{} below 16x16 minimum", sc.bm, sc.bn));
    }
    if sc.threads < 32 || !sc.threads.is_multiple_of(32) {
        return Err(format!("threads {} must be a multiple of 32", sc.threads));
    }
    if sc.epi_m > 0 && !sc.bm.is_multiple_of(sc.epi_m) {
        return Err(format!("epi_m {} does not divide bm {}", sc.epi_m, sc.bm));
    }
    if sc.epi_n > 0 && !sc.bn.is_multiple_of(sc.epi_n) {
        return Err(format!("epi_n {} does not divide bn {}", sc.epi_n, sc.bn));
    }
    if is_attn && (sc.bwd_bm < 16 || sc.bwd_bn < 16) {
        return Err(format!(
            "backward attention tile {}x{} below 16x16",
            sc.bwd_bm, sc.bwd_bn
        ));
    }
    Ok(())
}

fn metal_tree(sc: TileSchedule, eb: u32, stages: u32, is_attn: bool) -> SharedNode {
    if is_attn && sc.use_tensorops {
        let p_eb = sc.stage_dtype.bytes().max(eb).min(4);
        let d_tile = if eb <= 2 { 64 } else { 32 };
        SharedNode::Seq(vec![
            SharedNode::Buffer {
                name: "s_tg",
                bytes: sc.bm * sc.bn * 4,
                align: 16,
            },
            SharedNode::Buffer {
                name: "p_tg",
                bytes: sc.bm * sc.bn * p_eb,
                align: 16,
            },
            SharedNode::Buffer {
                name: "o_tg",
                bytes: sc.bm * d_tile * 4,
                align: 16,
            },
            SharedNode::Buffer {
                name: "meta_tg",
                bytes: sc.bm * 8,
                align: 16,
            },
        ])
    } else if is_attn {
        SharedNode::Buffer {
            name: "attn_sm",
            bytes: sc.threads * 4,
            align: 16,
        }
    } else {
        let bk = sc.bk.max(16);
        let pad = sc.smem_pad.max(4).next_multiple_of(4);
        let sg = (sc.threads / 32).max(1);
        let stage_eb = sc.stage_dtype.bytes().max(1);
        let elems = (sc.bm * (bk + pad) + bk * (sc.bn + pad)).max(sg * 64);
        SharedNode::Buffer {
            name: "simd_sm",
            bytes: elems * stage_eb * stages,
            align: 16,
        }
    }
}

fn check_metal(
    sc: TileSchedule,
    sram_bytes: u32,
    eb: u32,
    stages: u32,
    is_attn: bool,
) -> Result<u32, String> {
    if sc.collective > 1 {
        return Err(String::from("Metal 4 does not support CTA clusters"));
    }
    if sc.dynamic_grid {
        return Err(String::from("Metal 4 does not support CUDA dynamic grid"));
    }
    if is_attn && sc.use_tensorops && sc.bm >= 32 && sc.bn >= 32 && sc.threads < 128 {
        return Err(format!(
            "Metal 4 cooperative 32x32 attention requires >= 128 threads (4 simdgroups) to stay under 96 GPRs (got {})",
            sc.threads
        ));
    }
    if !is_attn && sc.use_tensorops {
        if sc.bm.saturating_mul(sc.bn) > sc.threads.saturating_mul(32) {
            return Err(format!(
                "Metal 4 GEMM tile {}x{} exceeds 32 FP32 accumulators/thread at {} threads",
                sc.bm, sc.bn, sc.threads
            ));
        }
        return Ok(0);
    }
    let tree = metal_tree(sc, eb, stages, is_attn);
    Ok(SharedPlan::compile(&tree, sram_bytes)?.total_bytes)
}

fn cuda_main(sc: TileSchedule, eb: u32, stages: u32, is_attn: bool) -> SharedNode {
    if is_attn {
        SharedNode::Seq(vec![
            SharedNode::Buffer {
                name: "q_smem",
                bytes: sc.bm * 64 * eb,
                align: 128,
            },
            SharedNode::Buffer {
                name: "k_smem",
                bytes: stages * sc.bn * 64 * eb,
                align: 128,
            },
            SharedNode::Buffer {
                name: "v_smem",
                bytes: stages * sc.bn * 64 * eb,
                align: 128,
            },
        ])
    } else {
        let bk = sc.bk.max(16);
        let a_part = if sc.collective == 2 { sc.bm / 2 } else { sc.bm };
        SharedNode::Seq(vec![
            SharedNode::Buffer {
                name: "a_smem",
                bytes: stages * a_part * bk * eb,
                align: 128,
            },
            SharedNode::Buffer {
                name: "b_smem",
                bytes: stages * bk * sc.bn * eb,
                align: 128,
            },
        ])
    }
}

fn check_cuda(
    sc: TileSchedule,
    sram_bytes: u32,
    is_bw: bool,
    eb: u32,
    stages: u32,
    is_attn: bool,
) -> Result<u32, String> {
    if sc.collective > 2 {
        return Err(format!("collective {} exceeds 2-CTA limit", sc.collective));
    }
    if sc.collective == 2 && !is_bw {
        return Err(String::from("2-CTA collective MMA requires Blackwell"));
    }
    if sc.collective == 2 && !is_attn && !sc.bm.is_multiple_of(64) {
        return Err(format!("2-CTA collective requires 64 | bm (got {})", sc.bm));
    }
    if sc.compute_regs > 0
        && (!(128..=256).contains(&sc.compute_regs) || !sc.compute_regs.is_multiple_of(8))
    {
        return Err(format!(
            "compute_regs {} must be in 128..=256 and multiple of 8",
            sc.compute_regs
        ));
    }
    let epi_m = if sc.epi_m > 0 { sc.epi_m } else { sc.bm };
    let epi_n = if sc.epi_n > 0 { sc.epi_n } else { sc.bn };
    let main_node = cuda_main(sc, eb, stages, is_attn);
    let epi_node = SharedNode::Buffer {
        name: "epi_smem",
        bytes: epi_m * epi_n * eb,
        align: 128,
    };
    let tree = SharedNode::Seq(vec![
        SharedNode::Union(vec![main_node, epi_node]),
        SharedNode::Barrier {
            name: "pipe_mbar",
            count: stages * 2 + 2,
        },
    ]);
    Ok(SharedPlan::compile(&tree, sram_bytes)?.total_bytes)
}

/// Compile-time microsecond autotuner legality gate verifying tile
/// divisibility, epilogue tiling, cluster legality, register budget, and
/// `SharedPlan` SRAM capacity before invoking Metal or CUDA compilation.
pub fn check_sched(
    sc: TileSchedule,
    target: TileTarget,
    dtype: DType,
    is_attn: bool,
) -> Result<u32, String> {
    check_bounds(sc, is_attn)?;
    let stages = sc.stages.max(1);
    let eb = dtype.bytes().max(1);
    match target {
        TileTarget::Metal4 { sram_bytes, .. } => check_metal(sc, sram_bytes, eb, stages, is_attn),
        TileTarget::AdaSm89 { sram_bytes } | TileTarget::HopperSm90 { sram_bytes } => {
            check_cuda(sc, sram_bytes, false, eb, stages, is_attn)
        }
        TileTarget::BlackwellSm100 { sram_bytes, .. } => {
            check_cuda(sc, sram_bytes, true, eb, stages, is_attn)
        }
    }
}
