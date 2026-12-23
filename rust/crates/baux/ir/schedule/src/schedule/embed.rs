//! Active-subspace schedule embeddings (`arXiv:2212.11142`, `arXiv:2307.00618`)
//! and schedule-dependent analytical latency priors (`arXiv:2511.03125`,
//! `arXiv:2204.11051`).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, KernelSpec, MhcOp, Pattern, PrecisionContract, TileSchedule};
use super::decode::{gemm_tops, is_cuda};
use super::prior::{launch_shape, legal_sched};
use super::work::workload;
use semantics::autotune::{HardwareCaps, HardwareProfile, OpDtype, model_ns};

fn log_norm(val: u32, lo: u32, hi: u32) -> f64 {
    if hi <= lo {
        return 0.0;
    }
    let lg = val.max(1).ilog2().clamp(lo, hi);
    f64::from(lg - lo) / f64::from(hi - lo)
}

const fn bit_val(flag: bool) -> f64 {
    if flag { 1.0 } else { 0.0 }
}

fn embed_gemm(
    spec: &KernelSpec,
    sc: TileSchedule,
    hw: HardwareProfile,
    contract: PrecisionContract,
) -> Vec<f64> {
    if is_cuda(hw) {
        let mut phi = vec![
            log_norm(sc.bm, 5, 8),
            log_norm(sc.bn, 5, 8),
            log_norm(sc.bk, 4, 7),
            log_norm(sc.sg, 0, 3),
            f64::from(sc.stages.saturating_sub(1).min(3)) / 3.0,
            f64::from(sc.swizzle_log.min(3)) / 3.0,
            f64::from(sc.load_latency.min(6)) / 6.0,
            bit_val(sc.minor_m),
        ];
        if contract.split_k {
            phi.push(log_norm(sc.split_k, 0, 3));
        }
        if matches!(hw, HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a) {
            phi.push(bit_val(sc.dynamic_grid));
        }
        if hw == HardwareProfile::CudaSm100a {
            phi.push(bit_val(sc.collective > 1));
        }
        return phi;
    }
    let mut phi = vec![
        log_norm(sc.bm, 4, 7),
        log_norm(sc.bn, 4, 7),
        log_norm(sc.sg, 0, 3),
        f64::from(sc.swizzle_log.min(3)) / 3.0,
        bit_val(sc.minor_m),
    ];
    if gemm_tops(spec, hw) {
        phi.push(bit_val(sc.use_tensorops));
        phi.push(bit_val(sc.bk > 0));
        phi.push(if sc.bk > 0 {
            log_norm(sc.bk, 4, 7)
        } else {
            0.0
        });
        phi.push(if sc.use_tensorops {
            0.0
        } else {
            f64::from(sc.smem_pad.min(8)) / 8.0
        });
        if contract.relax_fp {
            phi.push(bit_val(sc.use_tensorops && sc.relax_fp));
        }
    } else {
        phi.push(log_norm(sc.bk, 4, 5));
        phi.push(f64::from(sc.smem_pad.min(8)) / 8.0);
    }
    phi
}

fn embed_attn(
    spec: &KernelSpec,
    q_buf: usize,
    sc: TileSchedule,
    hw: HardwareProfile,
    contract: PrecisionContract,
) -> Vec<f64> {
    if !is_cuda(hw) {
        let dt = spec.bufs[q_buf].dtype;
        let can_tops =
            hw == HardwareProfile::Metal4 && matches!(dt, DType::F16 | DType::Bf16 | DType::F32);
        let mut phi = vec![log_norm(sc.threads, 6, 8), bit_val(sc.use_tensorops)];
        if can_tops && matches!(spec.pattern, Pattern::FlashAttn { .. }) {
            phi.push(log_norm(sc.bm, 5, 6));
            phi.push(log_norm(sc.bn, 5, 6));
            if dt != DType::F32 {
                phi.push(bit_val(sc.use_tensorops && sc.stage_dtype == DType::F32));
            }
        }
        if can_tops && contract.relax_fp {
            phi.push(bit_val(sc.use_tensorops && sc.relax_fp));
        }
        return phi;
    }
    let mut phi = vec![
        log_norm(sc.bm, 5, 7),
        log_norm(sc.bn, 5, 7),
        log_norm(sc.bwd_bm, 5, 7),
        log_norm(sc.bwd_bn, 5, 7),
        f64::from(sc.stages.saturating_sub(1).min(3)) / 3.0,
        f64::from(sc.load_latency.min(6)) / 6.0,
        bit_val(sc.minor_m),
    ];
    if matches!(hw, HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a) {
        phi.push(bit_val(sc.dynamic_grid));
    }
    if hw == HardwareProfile::CudaSm100a {
        phi.push(bit_val(sc.collective > 1));
    }
    phi
}

/// Active-subspace `[0, 1]^{d_eff}` schedule embedding (`arXiv:2212.11142`,
/// `arXiv:2307.00618`) with $\log_2$-scaled ordinals, separated binary
/// categoricals (`bk == 0` vs static K-tiling), wedge masking on inactive
/// branches, and zero dead axes.
pub fn embed_sched(
    spec: &KernelSpec,
    sc: TileSchedule,
    hw: HardwareProfile,
    contract: PrecisionContract,
) -> Vec<f64> {
    let cuda = is_cuda(hw);
    match &spec.pattern {
        Pattern::Gemm { .. } => embed_gemm(spec, sc, hw, contract),
        Pattern::FlashAttn { q_buf, .. }
        | Pattern::BlockSparseAttn { q_buf, .. }
        | Pattern::SparseAttnPull { q_buf, .. } => embed_attn(spec, *q_buf, sc, hw, contract),
        Pattern::RaggedGemm { .. } => {
            let mut phi = vec![
                log_norm(sc.bm, 5, 6),
                log_norm(sc.bn, 5, 6),
                log_norm(sc.bk, 4, 5),
                f64::from(sc.smem_pad.min(8)) / 8.0,
            ];
            if cuda {
                phi.push(f64::from(sc.stages.saturating_sub(1).min(3)) / 3.0);
                phi.push(f64::from(sc.load_latency.min(6)) / 6.0);
            }
            phi
        }
        Pattern::Map { .. } => {
            let mut phi = vec![log_norm(sc.threads, 6, 9), log_norm(sc.vec_width, 0, 2)];
            if cuda {
                phi.push(log_norm(sc.unroll, 0, 2));
            }
            phi
        }
        Pattern::RowReduce { .. } | Pattern::AxisReduce { .. } | Pattern::CsrAccum { .. } => {
            let mut phi = vec![log_norm(sc.threads, 6, 9)];
            if cuda {
                phi.push(log_norm(sc.vec_width, 0, 2));
                phi.push(log_norm(sc.unroll, 0, 2));
            }
            phi
        }
        Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::MhcUpd { op: MhcOp::Bwd, .. } => vec![log_norm(sc.threads, 5, 8)],
        Pattern::Sink4 { .. } | Pattern::MhcUpd { .. } => vec![log_norm(sc.threads, 6, 9)],
        Pattern::SmallSpd { .. } => vec![0.0],
    }
}

/// Schedule-dependent analytical execution time in nanoseconds
/// (`arXiv:2511.03125` $\Delta$BO baseline and `arXiv:2204.11051` $\pi$BO
/// prior) accounting for tile grid waves, occupancy, memory traffic, and
/// TensorOps vs FP32 SIMD throughput.
pub fn model_sched(
    spec: &KernelSpec,
    sc: TileSchedule,
    env: &[(&str, u32)],
    hw: HardwareProfile,
    caps: HardwareCaps,
) -> Option<f64> {
    let mut work = workload(spec, env)?;
    let smem = legal_sched(spec, sc, hw).ok()?;
    if hw == HardwareProfile::Metal4
        && !sc.use_tensorops
        && matches!(
            spec.pattern,
            Pattern::Gemm { .. } | Pattern::RaggedGemm { .. }
        )
    {
        work.dtype = OpDtype::F32;
    }
    let ls = launch_shape(spec, work, sc, smem);
    let ns = model_ns(work, ls, caps);
    (ns.is_finite() && ns > 0.0).then_some(ns)
}
