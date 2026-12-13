//! Hardware target mapping, legality gating, human-readable schedule tags,
//! and roofline-ranked warm-start prior selection.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::tile::{TileTarget, check_sched};
use super::super::uop::{KernelSpec, Pattern, TileSchedule};
use super::decode::{ACTION_DIM, decode_ctx};
use super::work::workload;
use baux_semantics::autotune::{
    HardwareCaps, HardwareProfile, LaunchShape, OpFamily, OpWorkload, rank_launches, tile_grid,
};

const PROBES: [[f64; ACTION_DIM]; 12] = [
    // Metal 32x32 dynamic K, sg=4, tops, snake_n (also CUDA 64x64x16)
    [
        0.35, 0.35, 0.05, 0.20, 0.50, 0.60, 0.25, 0.25, 0.60, 0.10, 0.10, 0.10, 0.20, 0.20, 0.20,
        0.10,
    ],
    // Metal 32x64 bk=32 sg=4 tops (CUDA 64x128x32)
    [
        0.35, 0.60, 0.45, 0.20, 0.50, 0.60, 0.25, 0.35, 0.60, 0.10, 0.50, 0.10, 0.20, 0.20, 0.20,
        0.35,
    ],
    // Metal 64x64 bk=64 sg=8 tops (CUDA 128x128x64, stages=3, collective=2)
    [
        0.60, 0.60, 0.65, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.50, 0.50, 0.80, 0.20, 0.20, 0.80,
        0.60,
    ],
    // Metal 64x64 bk=128 sg=8 tops, minor_m (CUDA 128x128x128, stages=3)
    [
        0.60, 0.60, 0.90, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.50, 0.50, 0.80, 0.80, 0.80, 0.80,
        0.85,
    ],
    // Metal 64x128 bk=0 sg=8 tops (CUDA 128x256x16)
    [
        0.60, 0.85, 0.05, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.50, 0.50, 0.80, 0.20, 0.20, 0.80,
        0.60,
    ],
    // Metal 64x128 bk=64 sg=8 tops (CUDA 128x256x64, stages=3,
    // collective=2, dynamic)
    [
        0.60, 0.85, 0.65, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.50, 0.85, 0.80, 0.20, 0.20, 0.80,
        0.85,
    ],
    // Metal 128x64 bk=64 sg=8 tops, minor_m (CUDA 256x128x64, collective=2)
    [
        0.85, 0.60, 0.65, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.85, 0.50, 0.80, 0.80, 0.80, 0.80,
        0.85,
    ],
    // Metal 128x128 bk=64 sg=8 tops (CUDA 256x256x64, stages=2,
    // collective=2)
    [
        0.85, 0.85, 0.65, 0.80, 0.50, 0.60, 0.25, 0.60, 0.35, 0.85, 0.85, 0.80, 0.20, 0.20, 0.80,
        0.85,
    ],
    // Metal 32x32 bk=0 sg=4 tops relax_fp=true (CUDA 64x64x32 stages=4)
    [
        0.35, 0.35, 0.45, 0.20, 0.50, 0.60, 0.80, 0.60, 0.90, 0.10, 0.10, 0.10, 0.80, 0.20, 0.80,
        0.60,
    ],
    // Metal 16x64 bk=0 sg=4 tops (skinny M decode / small batch)
    [
        0.10, 0.60, 0.05, 0.20, 0.50, 0.35, 0.25, 0.25, 0.35, 0.10, 0.10, 0.10, 0.20, 0.20, 0.20,
        0.10,
    ],
    // Metal 32x64 bk=32 sg=4 simdgroup / CUDA fallback
    [
        0.35, 0.60, 0.45, 0.20, 0.10, 0.60, 0.50, 0.35, 0.35, 0.10, 0.10, 0.10, 0.20, 0.20, 0.20,
        0.10,
    ],
    // Metal 64x64 bk=32 sg=8 simdgroup / CUDA 128x128x32 stages=4
    [
        0.60, 0.60, 0.45, 0.80, 0.10, 0.60, 0.90, 0.60, 0.90, 0.50, 0.50, 0.10, 0.20, 0.20, 0.80,
        0.60,
    ],
];

/// Map a [`KernelSpec`] pattern to its canonical [`OpFamily`].
pub const fn op_family(spec: &KernelSpec) -> OpFamily {
    match spec.pattern {
        Pattern::Map { .. } => OpFamily::Elementwise,
        Pattern::RowReduce { .. }
        | Pattern::AxisReduce { .. }
        | Pattern::SmallSpd { .. }
        | Pattern::Sink4 { .. }
        | Pattern::MhcUpd { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. } => OpFamily::Update,
        Pattern::TopK { .. } => OpFamily::Scan,
        Pattern::Gemm { .. } | Pattern::RaggedGemm { .. } => OpFamily::Gemm,
        Pattern::CsrAccum { .. } => OpFamily::Scan,
        Pattern::FlashAttn { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::SparseAttnPull { .. } => OpFamily::Attention,
    }
}

/// Map a [`HardwareProfile`] to its corresponding [`TileTarget`] for
/// compile-time legality and SRAM capacity checking.
pub const fn tile_target(hw: HardwareProfile) -> TileTarget {
    match hw {
        HardwareProfile::CudaSm100a => TileTarget::blackwell(true),
        HardwareProfile::CudaSm80 | HardwareProfile::CudaSm90a => TileTarget::hopper(),
        HardwareProfile::Metal4 | HardwareProfile::CpuNeon | HardwareProfile::CpuAvx512 => {
            TileTarget::metal_apple()
        }
    }
}

/// Compile-time microsecond legality gate pruning illegal tiles, epilogue
/// non-divisors, cluster violations, and SRAM overflows before compilation.
pub fn legal_sched(
    spec: &KernelSpec,
    sc: TileSchedule,
    hw: HardwareProfile,
) -> Result<u32, String> {
    if sc.threads == 0 || !sc.threads.is_multiple_of(32) {
        return Err(format!("threads {} must be a multiple of 32", sc.threads));
    }
    if !matches!(sc.vec_width, 1 | 2 | 4) {
        return Err(format!("vec_width {} must be 1, 2, or 4", sc.vec_width));
    }
    if sc.epi_m > 0 && (sc.bm == 0 || !sc.bm.is_multiple_of(sc.epi_m)) {
        return Err(format!("epi_m {} must divide bm {}", sc.epi_m, sc.bm));
    }
    if sc.epi_n > 0 && (sc.bn == 0 || !sc.bn.is_multiple_of(sc.epi_n)) {
        return Err(format!("epi_n {} must divide bn {}", sc.epi_n, sc.bn));
    }
    match &spec.pattern {
        Pattern::Gemm { a_buf, .. } | Pattern::RaggedGemm { a_buf, .. } => {
            check_sched(sc, tile_target(hw), spec.bufs[*a_buf].dtype, false)
        }
        Pattern::FlashAttn { q_buf, .. }
        | Pattern::BlockSparseAttn { q_buf, .. }
        | Pattern::SparseAttnPull { q_buf, .. } => {
            check_sched(sc, tile_target(hw), spec.bufs[*q_buf].dtype, true)
        }
        _ => Ok(0),
    }
}

fn tag_head(s: TileSchedule, out: &mut String) {
    if s.stages > 1 {
        out.push_str(&format!("_st{}", s.stages));
    }
    if s.epi_m > 0 || s.epi_n > 0 {
        out.push_str(&format!("_e{}x{}", s.epi_m, s.epi_n));
    }
    if s.collective > 1 {
        out.push_str(&format!("_c{}", s.collective));
    }
    if s.minor_m {
        out.push_str("_mm");
    }
    if s.wg_m {
        out.push_str("_wm");
    }
    if s.dynamic_grid {
        out.push_str("_dg");
    }
}

fn tag_tail(s: TileSchedule, out: &mut String) {
    if s.sched_barrier {
        out.push_str("_sb");
    }
    if s.compute_regs > 0 {
        out.push_str(&format!("_cr{}", s.compute_regs));
    }
    if s.bwd_bm != 32 || s.bwd_bn != 32 {
        out.push_str(&format!("_b{}x{}", s.bwd_bm, s.bwd_bn));
    }
    if s.group_fuse > 1 {
        out.push_str(&format!("_gf{}", s.group_fuse));
    }
    if s.load_latency > 0 {
        out.push_str(&format!("_l{}", s.load_latency));
    }
}

/// Concise human-readable schedule identifier for `ScheduleManifest` & logs.
pub fn schedule_tag(s: TileSchedule) -> String {
    let mut base = if s.use_tensorops {
        format!(
            "tops_m{}_n{}_k{}_sg{}_r{}_sw{}",
            s.bm,
            s.bn,
            s.bk,
            s.sg,
            u8::from(s.relax_fp),
            s.swizzle_log
        )
    } else if s.split_k > 1 {
        format!(
            "m{}_n{}_k{}_sk{}_t{}_v{}_u{}_p{}_sw{}",
            s.bm,
            s.bn,
            s.bk,
            s.split_k,
            s.threads,
            s.vec_width,
            s.unroll,
            s.smem_pad,
            s.swizzle_log
        )
    } else {
        format!(
            "m{}_n{}_k{}_t{}_v{}_u{}_p{}_sw{}",
            s.bm, s.bn, s.bk, s.threads, s.vec_width, s.unroll, s.smem_pad, s.swizzle_log
        )
    };
    tag_head(s, &mut base);
    tag_tail(s, &mut base);
    base
}

fn launch_shape(
    spec: &KernelSpec,
    work: OpWorkload,
    sc: TileSchedule,
    smem_est: u32,
) -> LaunchShape {
    let (ctas, smem, est_bytes) = match &spec.pattern {
        Pattern::Gemm { .. } | Pattern::RaggedGemm { .. } => {
            let gx = tile_grid(work.n, sc.bn);
            let gy = tile_grid(work.m, sc.bm);
            let ctas = gx
                .saturating_mul(gy)
                .saturating_mul(work.batch.max(1))
                .saturating_mul(sc.split_k.max(1));
            let tile_bytes = u64::from(ctas)
                * (u64::from(sc.bm + sc.bn) * u64::from(work.k))
                * u64::from(work.dtype.elem_bytes());
            (ctas, smem_est, tile_bytes.max(work.min_bytes))
        }
        Pattern::Map { .. } => {
            let elems = work.m.saturating_mul(work.n);
            let ctas = tile_grid(elems, sc.threads.saturating_mul(sc.vec_width.max(1)));
            (ctas, 0, work.min_bytes)
        }
        _ => (
            work.m.saturating_mul(work.batch.max(1)),
            smem_est.max(sc.threads * 4),
            work.min_bytes,
        ),
    };
    LaunchShape {
        ctas: ctas.max(1),
        threads: sc.threads,
        regs: if sc.compute_regs > 0 {
            sc.compute_regs
        } else if sc.use_tensorops {
            48
        } else {
            64
        },
        smem,
        est_bytes,
        split_k: sc.split_k.max(1),
    }
}

/// Roofline-ranked warm-start `[0, 1]^16` prior actions fed directly into
/// `ContextTuner::seed_design` (pruning illegal and low-occupancy configs in
/// `< 0.1 ms`).
pub fn roofline_priors(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    hw: HardwareProfile,
    caps: HardwareCaps,
) -> Vec<Vec<f64>> {
    let Some(work) = workload(spec, env) else {
        return Vec::new();
    };
    let mut valid_idx = Vec::with_capacity(PROBES.len());
    let mut launches = Vec::with_capacity(PROBES.len());
    for (idx, p) in PROBES.iter().enumerate() {
        let sc = decode_ctx(spec, p, hw, env);
        let Ok(smem_est) = legal_sched(spec, sc, hw) else {
            continue;
        };
        valid_idx.push(idx);
        launches.push(launch_shape(spec, work, sc, smem_est));
    }
    let mut order = [0usize; 12];
    let count = rank_launches(work, caps, &launches, &mut order);
    order[..count.min(4)]
        .iter()
        .map(|&pos| PROBES[valid_idx[pos]].to_vec())
        .collect()
}
