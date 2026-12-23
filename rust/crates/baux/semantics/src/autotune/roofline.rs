//! Deterministic analytical roofline, occupancy, and wave-quantization model
//! (`#![no_std]`, zero-allocation, mirrored in
//! `BauxResearch.Semantics.Autotune`).

use super::HardwareCaps;

/// Numeric precision family governing Tensor Core / ALU throughput and bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpDtype {
    F16,
    Bf16,
    Tf32,
    F32,
}

impl OpDtype {
    pub const fn elem_bytes(self) -> u32 {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::Tf32 | Self::F32 => 4,
        }
    }

    pub const fn peak_gflops(self, caps: HardwareCaps) -> u32 {
        match self {
            Self::F16 | Self::Bf16 => caps.peak_gflops,
            Self::Tf32 | Self::F32 => caps.tf32_gflops,
        }
    }
}

/// Problem geometry and minimum algorithmic FLOP / byte footprint of one op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpWorkload {
    pub flops: u64,
    pub min_bytes: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub batch: u32,
    pub dtype: OpDtype,
}

impl OpWorkload {
    /// Dense or batched GEMM `[batch, m, k] x [batch, k, n]` with FP32 output.
    pub const fn gemm(m: u32, n: u32, k: u32, batch: u32, dtype: OpDtype, accum: bool) -> Self {
        let b = batch as u64;
        let flops = 2u64 * b * (m as u64) * (n as u64) * (k as u64);
        let eb = dtype.elem_bytes() as u64;
        let ab = b * ((m as u64) * (k as u64) + (k as u64) * (n as u64)) * eb;
        let c_mult = if accum { 8u64 } else { 4u64 };
        let c_bytes = b * (m as u64) * (n as u64) * c_mult;
        Self {
            flops,
            min_bytes: ab + c_bytes,
            m,
            n,
            k,
            batch,
            dtype,
        }
    }

    /// Full 3-GEMM BO-EP vocabulary readout (`logits + delta + g_ro`) at
    /// `rows x width x vocab` with minimum fused HBM traffic (`X, E, delta,
    /// g_ro`).
    pub const fn readout(rows: u32, width: u32, vocab: u32) -> Self {
        let flops = 6u64 * (rows as u64) * (width as u64) * (vocab as u64);
        let x_bytes = (rows as u64) * (width as u64) * 2;
        let e_bytes = (width as u64) * (vocab as u64) * 2;
        let del_bytes = (rows as u64) * (width as u64) * 4;
        let g_bytes = (width as u64) * (vocab as u64) * 8;
        Self {
            flops,
            min_bytes: x_bytes + e_bytes + del_bytes + g_bytes,
            m: rows,
            n: vocab,
            k: width,
            batch: 1,
            dtype: OpDtype::Bf16,
        }
    }
}

/// Candidate launch geometry and static hardware resource footprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaunchShape {
    pub ctas: u32,
    pub threads: u32,
    pub regs: u32,
    pub smem: u32,
    pub est_bytes: u64,
    pub split_k: u32,
}

/// Active threadblocks / threadgroups per compute unit (SM or GPU core).
#[inline(always)]
pub const fn occ_blocks(regs: u32, smem: u32, threads: u32, caps: HardwareCaps) -> u32 {
    if threads == 0 || threads > caps.max_threads || caps.max_tg_per_cu == 0 {
        return 0;
    }
    let by_threads = caps.max_threads / threads;
    let by_regs = if regs == 0 {
        caps.max_tg_per_cu
    } else {
        let req = (regs as u64) * (threads as u64);
        if req == 0 || req > caps.regs_per_cu as u64 {
            0
        } else {
            (caps.regs_per_cu as u64 / req) as u32
        }
    };
    let by_smem = if smem == 0 {
        caps.max_tg_per_cu
    } else if smem > caps.smem_bytes {
        0
    } else {
        caps.smem_bytes / smem
    };
    let a = if by_threads < by_regs {
        by_threads
    } else {
        by_regs
    };
    let b = if a < by_smem { a } else { by_smem };
    if b < caps.max_tg_per_cu {
        b
    } else {
        caps.max_tg_per_cu
    }
}

/// Ceiling wave count `ceil(ctas / slots)` (`0` if either input is zero).
#[inline(always)]
pub const fn wave_count(ctas: u32, slots: u32) -> u32 {
    if ctas == 0 || slots == 0 {
        0
    } else {
        ctas.div_ceil(slots)
    }
}

/// Tail-wave quantization overhead `>= 1.0` (`+inf` when infeasible).
#[inline(always)]
pub fn wave_factor(ctas: u32, cu_count: u32, occ: u32) -> f64 {
    let slots = cu_count.saturating_mul(occ);
    if ctas == 0 || slots == 0 {
        return f64::INFINITY;
    }
    let waves = wave_count(ctas, slots) as f64;
    (waves * f64::from(slots)) / f64::from(ctas)
}

/// Exact hardware roofline floor in nanoseconds (`max(compute_ns, bw_ns)`).
#[inline(always)]
pub fn roofline_ns(work: OpWorkload, caps: HardwareCaps) -> f64 {
    let peak = work.dtype.peak_gflops(caps).max(1) as f64;
    let bw = caps.bw_gbs.max(1) as f64;
    let comp_ns = (work.flops as f64) / peak;
    let bw_ns = (work.min_bytes as f64) / bw;
    if comp_ns >= bw_ns { comp_ns } else { bw_ns }
}

/// Achieved hardware roofline efficiency `floor_ns / measured_ns` in `[0, 2]`.
#[inline(always)]
pub fn roofline_eff(work: OpWorkload, caps: HardwareCaps, measured_ns: f64) -> f64 {
    if !measured_ns.is_finite() || measured_ns <= 0.0 {
        return 0.0;
    }
    let ratio = roofline_ns(work, caps) / measured_ns;
    if !ratio.is_finite() || ratio <= 0.0 {
        0.0
    } else if ratio > 2.0 {
        2.0
    } else {
        ratio
    }
}

/// Predicted execution time in nanoseconds under occupancy, wave quantization,
/// estimated tile traffic, and Split-K reduction traffic.
#[inline(always)]
pub fn model_ns(work: OpWorkload, launch: LaunchShape, caps: HardwareCaps) -> f64 {
    let occ = occ_blocks(launch.regs, launch.smem, launch.threads, caps);
    if occ == 0 || launch.ctas == 0 {
        return f64::INFINITY;
    }
    let wf = wave_factor(launch.ctas, caps.compute_units, occ);
    let peak = work.dtype.peak_gflops(caps).max(1) as f64;
    let bw = caps.bw_gbs.max(1) as f64;
    let comp_ns = (work.flops as f64) / peak;
    let bytes = if launch.est_bytes > work.min_bytes {
        launch.est_bytes
    } else {
        work.min_bytes
    };
    let mem_ns = (bytes as f64) / bw;
    let base = if comp_ns >= mem_ns { comp_ns } else { mem_ns };
    let red_bytes = if launch.split_k > 1 {
        let out_elems = (work.batch as u64) * (work.m as u64) * (work.n as u64);
        out_elems * ((launch.split_k as u64) + 1) * 4
    } else {
        0
    };
    wf * base + (red_bytes as f64) / bw
}

/// Deterministically writes candidate indices sorted by `(model_ns, index)`
/// into `out` (`#![no_std]`, zero-allocation), returning the count written.
pub fn rank_launches(
    work: OpWorkload,
    caps: HardwareCaps,
    candidates: &[LaunchShape],
    out: &mut [usize],
) -> usize {
    let n = candidates.len().min(out.len());
    let mut i = 0;
    while i < n {
        out[i] = i;
        let mut j = i;
        while j > 0 {
            let a = model_ns(work, candidates[out[j - 1]], caps);
            let b = model_ns(work, candidates[out[j]], caps);
            let less = b
                .total_cmp(&a)
                .then_with(|| out[j].cmp(&out[j - 1]))
                .is_lt();
            if less {
                out.swap(j - 1, j);
                j -= 1;
            } else {
                break;
            }
        }
        i += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::super::HardwareProfile;
    use super::*;

    #[test]
    fn roofline_checks() {
        let h200 = HardwareProfile::CudaSm90a.caps();
        let ro = OpWorkload::readout(4096, 512, 262_144);
        let floor_ms = roofline_ns(ro, h200) / 1e6;
        assert!(
            (floor_ms - 3.335).abs() < 0.05,
            "h200 readout floor={floor_ms}"
        );
        assert!(roofline_eff(ro, h200, 27.5e6) < 0.15);

        let m4 = HardwareCaps::apple_gpu(10, 120, 32_768);
        let occ_big = occ_blocks(64, 17_408, 128, m4);
        let occ_fit = occ_blocks(64, 8_704, 128, m4);
        assert_eq!(occ_big, 1);
        assert!(occ_fit >= 3);
        assert!(wave_factor(512, 132, 2) >= 1.0);

        let nt = OpWorkload::gemm(4096, 512, 262_144, 1, OpDtype::Bf16, false);
        let slow = LaunchShape {
            ctas: 512,
            threads: 256,
            regs: 64,
            smem: 24_576,
            est_bytes: 12_000_000_000,
            split_k: 1,
        };
        let fast = LaunchShape {
            ctas: 1056,
            threads: 256,
            regs: 64,
            smem: 24_576,
            est_bytes: 2_500_000_000,
            split_k: 2,
        };
        let mut order = [0usize; 2];
        assert_eq!(rank_launches(nt, h200, &[slow, fast], &mut order), 2);
        assert_eq!(order, [1, 0]);
    }
}
