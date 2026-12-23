//! Action-space decoding from unit-cube `[0, 1]^16` vectors into
//! hardware-legal [`TileSchedule`] configurations.

use super::super::uop::{DType, Dim, KernelSpec, MhcOp, Pattern, PrecisionContract, TileSchedule};
use semantics::autotune::{HardwareProfile, pick_index};

/// Action dimension of the Pallas/Mosaic Chain-of-Trees schedule space.
pub const ACTION_DIM: usize = 16;

pub(super) const BM_METAL: [u32; 4] = [16, 32, 64, 128];
pub(super) const BN_METAL: [u32; 4] = [16, 32, 64, 128];
pub(super) const BM_CUDA: [u32; 4] = [32, 64, 128, 256];
pub(super) const BN_CUDA: [u32; 4] = [32, 64, 128, 256];
pub(super) const BK_TOPS: [u32; 5] = [0, 16, 32, 64, 128];
pub(super) const BK_CUDA: [u32; 4] = [16, 32, 64, 128];
pub(super) const BK_SIMD: [u32; 2] = [16, 32];
pub(super) const SG_VALS: [u32; 4] = [1, 2, 4, 8];
pub(super) const STAGES_CUDA: [u32; 4] = [1, 2, 3, 4];
pub(super) const EPI_DIVS: [u32; 3] = [1, 2, 4];
pub(super) const ATTN_METAL: [u32; 3] = [16, 32, 64];
pub(super) const ATTN_CUDA: [u32; 3] = [32, 64, 128];
pub(super) const REGS_BARRIER: [(bool, u32); 4] =
    [(false, 0), (true, 168), (true, 200), (true, 232)];
pub(super) const RAGGED_TILES: [(u32, u32, u32, u32); 6] = [
    (32, 32, 16, 4),
    (32, 64, 16, 4),
    (32, 64, 32, 4),
    (64, 32, 32, 4),
    (64, 64, 16, 4),
    (64, 64, 32, 4),
];

pub(super) const VEC_WIDTHS: [u32; 3] = [1, 2, 4];
pub(super) const UNROLLS: [u32; 3] = [1, 2, 4];
pub(super) const ROW_THREADS: [u32; 4] = [32, 64, 128, 256];
pub(super) const THREADS: [u32; 4] = [64, 128, 256, 512];
pub(super) const PADS: [u32; 3] = [0, 4, 8];
pub(super) const SWIZZLES: [u32; 4] = [0, 1, 2, 3];
pub(super) const LATENCIES: [u32; 4] = [0, 2, 4, 6];
pub(super) const GROUP_FUSES: [u32; 4] = [1, 2, 4, 8];
pub(super) const SPLIT_KS: [u32; 4] = [1, 2, 4, 8];

fn at(u: &[f64], i: usize) -> f64 {
    u.get(i).copied().unwrap_or(0.5)
}

pub(super) const fn is_cuda(hw: HardwareProfile) -> bool {
    matches!(
        hw,
        HardwareProfile::CudaSm80 | HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a
    )
}

pub(super) fn epi_dim(tile: u32, u: f64) -> u32 {
    let div = EPI_DIVS[pick_index(u, EPI_DIVS.len())];
    if div <= 1 {
        return 0;
    }
    let sub = tile / div;
    if sub >= 16 && tile.is_multiple_of(sub) {
        sub
    } else {
        0
    }
}

fn decode_flat(u: &[f64]) -> TileSchedule {
    let threads = THREADS[pick_index(at(u, 0), THREADS.len())];
    let vec_width = VEC_WIDTHS[pick_index(at(u, 1), VEC_WIDTHS.len())];
    let unroll = UNROLLS[pick_index(at(u, 2), UNROLLS.len())];
    TileSchedule {
        threads,
        sg: threads / 32,
        vec_width,
        unroll,
        ..TileSchedule::default()
    }
}

pub(super) fn gemm_tops(spec: &KernelSpec, hw: HardwareProfile) -> bool {
    let Pattern::Gemm {
        accum,
        a_buf,
        b_buf,
        c_buf,
        alpha_param,
        epilogue,
        ..
    } = &spec.pattern
    else {
        return false;
    };
    let ok_dt = |i: usize| matches!(spec.bufs[i].dtype, DType::F16 | DType::Bf16 | DType::F32);
    let (a_dt, b_dt, c_dt) = (
        spec.bufs[*a_buf].dtype,
        spec.bufs[*b_buf].dtype,
        spec.bufs[*c_buf].dtype,
    );
    hw == HardwareProfile::Metal4
        && !(*accum && (alpha_param.is_some() || epilogue.is_some()))
        && !((a_dt == DType::F32 || b_dt == DType::F32) && c_dt != DType::F32)
        && ok_dt(*a_buf)
        && ok_dt(*b_buf)
        && ok_dt(*c_buf)
}

fn gemm_splitk(spec: &KernelSpec, u: &[f64], cuda: bool, contract: PrecisionContract) -> u32 {
    let Pattern::Gemm {
        m, n, k, epilogue, ..
    } = &spec.pattern
    else {
        return 1;
    };
    let k_tall = match (*m, *n, *k) {
        (Dim::Lit(mv), Dim::Lit(nv), Dim::Lit(kv)) => kv >= 4 * mv.max(nv),
        _ => true,
    };
    if contract.split_k && cuda && epilogue.is_none() && k_tall {
        SPLIT_KS[pick_index(at(u, 4), SPLIT_KS.len())]
    } else {
        1
    }
}

fn gemm_bk(use_tensorops: bool, cuda: bool, u: &[f64]) -> u32 {
    if use_tensorops {
        BK_TOPS[pick_index(at(u, 2), BK_TOPS.len())]
    } else if cuda {
        BK_CUDA[pick_index(at(u, 2), BK_CUDA.len())]
    } else {
        BK_SIMD[pick_index(at(u, 2), BK_SIMD.len())]
    }
}

fn gemm_tail(sc: TileSchedule, u: &[f64], hw: HardwareProfile) -> TileSchedule {
    let cuda = is_cuda(hw);
    let stages = if cuda {
        STAGES_CUDA[pick_index(at(u, 8), STAGES_CUDA.len())]
    } else {
        1
    };
    let epi_m = if cuda { epi_dim(sc.bm, at(u, 9)) } else { 0 };
    let epi_n = if cuda { epi_dim(sc.bn, at(u, 10)) } else { 0 };
    let collective = if hw == HardwareProfile::CudaSm100a
        && sc.bm >= 64
        && sc.bm.is_multiple_of(64)
        && at(u, 11) >= 0.5
    {
        2
    } else {
        1
    };
    let (sched_barrier, compute_regs) = if cuda {
        REGS_BARRIER[pick_index(at(u, 15), REGS_BARRIER.len())]
    } else {
        (false, 0)
    };
    TileSchedule {
        stages,
        epi_m,
        epi_n,
        collective,
        minor_m: at(u, 12) >= 0.5,
        wg_m: cuda && at(u, 13) >= 0.5,
        dynamic_grid: matches!(hw, HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a)
            && at(u, 14) >= 0.5,
        sched_barrier,
        compute_regs,
        ..sc
    }
}

fn decode_gemm(
    spec: &KernelSpec,
    a_buf: usize,
    u: &[f64],
    hw: HardwareProfile,
    contract: PrecisionContract,
) -> TileSchedule {
    let cuda = is_cuda(hw);
    let bm = if cuda {
        BM_CUDA[pick_index(at(u, 0), BM_CUDA.len())]
    } else {
        BM_METAL[pick_index(at(u, 0), BM_METAL.len())]
    };
    let bn = if cuda {
        BN_CUDA[pick_index(at(u, 1), BN_CUDA.len())]
    } else {
        BN_METAL[pick_index(at(u, 1), BN_METAL.len())]
    };
    let use_tensorops = gemm_tops(spec, hw) && at(u, 4) >= 0.25;
    let sg_raw = SG_VALS[pick_index(at(u, 3), SG_VALS.len())];
    let sg = if bm.saturating_mul(bn) >= 4096 {
        sg_raw.max(8)
    } else {
        sg_raw
    };
    let base = TileSchedule {
        bm,
        bn,
        bk: gemm_bk(use_tensorops, cuda, u),
        sg,
        split_k: gemm_splitk(spec, u, cuda, contract),
        threads: sg * 32,
        unroll: if cuda {
            UNROLLS[pick_index(at(u, 6), UNROLLS.len())]
        } else {
            1
        },
        vec_width: 4,
        use_tensorops,
        relax_fp: contract.relax_fp && use_tensorops && at(u, 6) >= 0.5,
        stage_dtype: if use_tensorops {
            spec.bufs[a_buf].dtype
        } else {
            DType::F32
        },
        smem_pad: if !use_tensorops && !cuda {
            PADS[pick_index(at(u, 6), PADS.len())]
        } else {
            0
        },
        swizzle_log: SWIZZLES[pick_index(at(u, 5), SWIZZLES.len())],
        load_latency: LATENCIES[pick_index(at(u, 7), LATENCIES.len())],
        group_fuse: 1,
        ..TileSchedule::default()
    };
    gemm_tail(base, u, hw)
}

fn decode_ragged(u: &[f64], cuda: bool) -> TileSchedule {
    let (bm, bn, bk, sg) = RAGGED_TILES[pick_index(at(u, 0), RAGGED_TILES.len())];
    let stages = if cuda {
        STAGES_CUDA[pick_index(at(u, 8), STAGES_CUDA.len())]
    } else {
        1
    };
    TileSchedule {
        bm,
        bn,
        bk,
        sg,
        split_k: 1,
        threads: sg * 32,
        unroll: UNROLLS[pick_index(at(u, 6), UNROLLS.len())],
        vec_width: VEC_WIDTHS[pick_index(at(u, 1), VEC_WIDTHS.len())],
        use_tensorops: false,
        relax_fp: false,
        stage_dtype: DType::F32,
        smem_pad: PADS[pick_index(at(u, 4), PADS.len())],
        swizzle_log: 0,
        load_latency: LATENCIES[pick_index(at(u, 7), LATENCIES.len())],
        group_fuse: 1,
        stages,
        minor_m: at(u, 12) >= 0.5,
        ..TileSchedule::default()
    }
}

fn attn_tiles(u: &[f64], cuda: bool, use_tensorops: bool) -> (u32, u32, u32, u32) {
    if cuda {
        (
            ATTN_CUDA[pick_index(at(u, 0), ATTN_CUDA.len())],
            ATTN_CUDA[pick_index(at(u, 1), ATTN_CUDA.len())],
            ATTN_CUDA[pick_index(at(u, 9), ATTN_CUDA.len())],
            ATTN_CUDA[pick_index(at(u, 10), ATTN_CUDA.len())],
        )
    } else if use_tensorops {
        (
            ATTN_METAL[pick_index(at(u, 0), ATTN_METAL.len())],
            ATTN_METAL[pick_index(at(u, 1), ATTN_METAL.len())],
            ATTN_METAL[pick_index(at(u, 9), ATTN_METAL.len())],
            ATTN_METAL[pick_index(at(u, 10), ATTN_METAL.len())],
        )
    } else {
        (32, 32, 32, 32)
    }
}

fn decode_attn(
    spec: &KernelSpec,
    q_buf: usize,
    u: &[f64],
    hw: HardwareProfile,
    contract: PrecisionContract,
) -> TileSchedule {
    let cuda = is_cuda(hw);
    let dt = spec.bufs[q_buf].dtype;
    let can_tops =
        hw == HardwareProfile::Metal4 && matches!(dt, DType::F16 | DType::Bf16 | DType::F32);
    let use_tensorops = can_tops && at(u, 4) >= 0.25;
    let (bm, bn, bwd_bm, bwd_bn) = attn_tiles(u, cuda, use_tensorops);
    let threads = if use_tensorops {
        if at(u, 3) >= 0.5 { 256 } else { 128 }
    } else {
        THREADS[pick_index(at(u, 0), 3)]
    };
    let stage_dtype = if use_tensorops && dt != DType::F32 && at(u, 8) >= 0.5 {
        DType::F32
    } else {
        dt
    };
    let (sched_barrier, compute_regs) = if cuda {
        REGS_BARRIER[pick_index(at(u, 15), REGS_BARRIER.len())]
    } else {
        (false, 0)
    };
    TileSchedule {
        bm,
        bn,
        bk: 32,
        sg: threads / 32,
        split_k: 1,
        threads,
        unroll: UNROLLS[pick_index(at(u, 2), UNROLLS.len())],
        vec_width: if use_tensorops {
            2
        } else {
            VEC_WIDTHS[pick_index(at(u, 1), VEC_WIDTHS.len())]
        },
        use_tensorops,
        relax_fp: contract.relax_fp && use_tensorops && at(u, 6) >= 0.5,
        stage_dtype,
        smem_pad: if use_tensorops { 0 } else { 4 },
        swizzle_log: 0,
        load_latency: LATENCIES[pick_index(at(u, 7), LATENCIES.len())],
        group_fuse: GROUP_FUSES[pick_index(at(u, 5), GROUP_FUSES.len())],
        stages: if cuda {
            STAGES_CUDA[pick_index(at(u, 8), STAGES_CUDA.len())].max(2)
        } else {
            1
        },
        epi_m: 0,
        epi_n: 0,
        collective: if hw == HardwareProfile::CudaSm100a && bm >= 64 && at(u, 11) >= 0.5 {
            2
        } else {
            1
        },
        minor_m: at(u, 12) >= 0.5,
        wg_m: cuda && at(u, 13) >= 0.5,
        dynamic_grid: matches!(hw, HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a)
            && at(u, 14) >= 0.5,
        sched_barrier,
        compute_regs,
        bwd_bm,
        bwd_bn,
        hint: super::super::uop::OpHint::None,
    }
}

fn decode_fixed(pattern: &Pattern, u: &[f64]) -> TileSchedule {
    match pattern {
        Pattern::SmallSpd { .. } => TileSchedule {
            bm: 32,
            bn: 32,
            bk: 32,
            sg: 4,
            threads: 128,
            ..TileSchedule::default()
        },
        Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::MhcUpd { op: MhcOp::Bwd, .. } => {
            let threads = ROW_THREADS[pick_index(at(u, 0), ROW_THREADS.len())];
            TileSchedule {
                threads,
                sg: threads / 32,
                ..TileSchedule::default()
            }
        }
        Pattern::Sink4 { .. } | Pattern::MhcUpd { .. } => {
            let threads = THREADS[pick_index(at(u, 0), THREADS.len())];
            TileSchedule {
                threads,
                sg: threads / 32,
                ..TileSchedule::default()
            }
        }
        _ => TileSchedule::default(),
    }
}

/// Decode a unit-cube action `u` (`[0, 1]^16`) into a hardware-legal
/// [`TileSchedule`] for `spec` on `hw` under the exact-precision contract.
pub fn decode_schedule(spec: &KernelSpec, u: &[f64], hw: HardwareProfile) -> TileSchedule {
    decode_sched(spec, u, hw, PrecisionContract::EXACT)
}

/// Contract-gated decode: the tuner may spend only the FP relaxations the
/// semantics layer budgeted (`relax_fp`, split-K reassociation).
pub fn decode_sched(
    spec: &KernelSpec,
    u: &[f64],
    hw: HardwareProfile,
    contract: PrecisionContract,
) -> TileSchedule {
    match &spec.pattern {
        Pattern::Map { .. }
        | Pattern::RowReduce { .. }
        | Pattern::AxisReduce { .. }
        | Pattern::CsrAccum { .. } => decode_flat(u),
        Pattern::Gemm { a_buf, .. } => decode_gemm(spec, *a_buf, u, hw, contract),
        Pattern::RaggedGemm { .. } => decode_ragged(u, is_cuda(hw)),
        Pattern::FlashAttn { q_buf, .. }
        | Pattern::BlockSparseAttn { q_buf, .. }
        | Pattern::SparseAttnPull { q_buf, .. } => decode_attn(spec, *q_buf, u, hw, contract),
        _ => decode_fixed(&spec.pattern, u),
    }
}

/// Shape-aware schedule decode enforcing CUDA `split_k > 1` only when
/// `K >= 4 * M.max(N)`.
pub fn decode_ctx(
    spec: &KernelSpec,
    u: &[f64],
    hw: HardwareProfile,
    env: &[(&str, u32)],
) -> TileSchedule {
    ctx_decode(spec, u, hw, env, PrecisionContract::EXACT)
}

pub(super) fn index_of(arr: &[u32], val: u32) -> Option<f64> {
    arr.iter()
        .position(|&v| v == val)
        .map(|i| (i as f64 + 0.5) / arr.len() as f64)
}

fn encode_gemm(sched: TileSchedule, hw: HardwareProfile) -> Option<Vec<f64>> {
    let cuda = is_cuda(hw);
    let mut u = alloc::vec![0.5f64; ACTION_DIM];
    u[0] = index_of(if cuda { &BM_CUDA } else { &BM_METAL }, sched.bm)?;
    u[1] = index_of(if cuda { &BN_CUDA } else { &BN_METAL }, sched.bn)?;
    u[3] = index_of(&SG_VALS, sched.sg)?;
    u[5] = index_of(&SWIZZLES, sched.swizzle_log)?;
    u[7] = index_of(&LATENCIES, sched.load_latency)?;
    u[12] = if sched.minor_m { 0.8 } else { 0.2 };
    if cuda {
        u[2] = index_of(&BK_CUDA, sched.bk)?;
        u[4] = index_of(&SPLIT_KS, sched.split_k)?;
        u[6] = index_of(&UNROLLS, sched.unroll)?;
        u[8] = index_of(&STAGES_CUDA, sched.stages)?;
        let ed = |t: u32, e: u32| if e == 0 { 1 } else { (t / e).clamp(1, 4) };
        u[9] = index_of(&EPI_DIVS, ed(sched.bm, sched.epi_m))?;
        u[10] = index_of(&EPI_DIVS, ed(sched.bn, sched.epi_n))?;
        u[11] = if sched.collective > 1 { 0.8 } else { 0.2 };
        u[13] = if sched.wg_m { 0.8 } else { 0.2 };
        u[14] = if sched.dynamic_grid { 0.8 } else { 0.2 };
        let rb = REGS_BARRIER
            .iter()
            .position(|&(sb, cr)| sb == sched.sched_barrier && cr == sched.compute_regs)?;
        u[15] = (rb as f64 + 0.5) / REGS_BARRIER.len() as f64;
    } else if sched.use_tensorops {
        u[2] = index_of(&BK_TOPS, sched.bk)?;
        u[4] = 0.6;
        u[6] = if sched.relax_fp { 0.8 } else { 0.2 };
    } else {
        u[2] = index_of(&BK_SIMD, sched.bk)?;
        u[4] = 0.1;
        u[6] = index_of(&PADS, sched.smem_pad)?;
    }
    Some(u)
}

fn encode_other(pattern: &Pattern, sched: TileSchedule, hw: HardwareProfile) -> Option<Vec<f64>> {
    let mut u = alloc::vec![0.5f64; ACTION_DIM];
    match pattern {
        Pattern::Map { .. }
        | Pattern::RowReduce { .. }
        | Pattern::AxisReduce { .. }
        | Pattern::CsrAccum { .. } => {
            u[0] = index_of(&THREADS, sched.threads)?;
            u[1] = index_of(&VEC_WIDTHS, sched.vec_width)?;
            u[2] = index_of(&UNROLLS, sched.unroll)?;
        }
        Pattern::RaggedGemm { .. } => {
            let ti = RAGGED_TILES.iter().position(|&(m, n, k, sg)| {
                (m, n, k, sg) == (sched.bm, sched.bn, sched.bk, sched.sg)
            })?;
            u[0] = (ti as f64 + 0.5) / RAGGED_TILES.len() as f64;
            u[1] = index_of(&VEC_WIDTHS, sched.vec_width)?;
            u[4] = index_of(&PADS, sched.smem_pad)?;
            u[6] = index_of(&UNROLLS, sched.unroll)?;
            u[7] = index_of(&LATENCIES, sched.load_latency)?;
            if is_cuda(hw) {
                u[8] = index_of(&STAGES_CUDA, sched.stages)?;
            }
            u[12] = if sched.minor_m { 0.8 } else { 0.2 };
        }
        Pattern::FlashAttn { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::SparseAttnPull { .. } => {
            let cuda = is_cuda(hw);
            u[1] = index_of(&VEC_WIDTHS, sched.vec_width)?;
            u[2] = index_of(&UNROLLS, sched.unroll)?;
            u[4] = if sched.use_tensorops { 0.6 } else { 0.1 };
            u[5] = index_of(&GROUP_FUSES, sched.group_fuse)?;
            u[6] = if sched.relax_fp { 0.8 } else { 0.2 };
            u[7] = index_of(&LATENCIES, sched.load_latency)?;
            u[12] = if sched.minor_m { 0.8 } else { 0.2 };
            if cuda {
                u[0] = index_of(&ATTN_CUDA, sched.bm)?;
                u[1] = index_of(&ATTN_CUDA, sched.bn)?;
                u[8] = index_of(&STAGES_CUDA, sched.stages)?;
                u[9] = index_of(&ATTN_CUDA, sched.bwd_bm)?;
                u[10] = index_of(&ATTN_CUDA, sched.bwd_bn)?;
                u[11] = if sched.collective > 1 { 0.8 } else { 0.2 };
                u[13] = if sched.wg_m { 0.8 } else { 0.2 };
                u[14] = if sched.dynamic_grid { 0.8 } else { 0.2 };
                let rb = REGS_BARRIER
                    .iter()
                    .position(|&(sb, cr)| sb == sched.sched_barrier && cr == sched.compute_regs)?;
                u[15] = (rb as f64 + 0.5) / REGS_BARRIER.len() as f64;
            } else if sched.use_tensorops {
                u[0] = index_of(&ATTN_METAL, sched.bm)?;
                u[1] = index_of(&ATTN_METAL, sched.bn)?;
                u[3] = if sched.threads >= 256 { 0.8 } else { 0.2 };
                u[8] = if sched.stage_dtype == DType::F32 {
                    0.8
                } else {
                    0.2
                };
                u[9] = index_of(&ATTN_METAL, sched.bwd_bm)?;
                u[10] = index_of(&ATTN_METAL, sched.bwd_bn)?;
            } else {
                u[0] = index_of(&THREADS[..3], sched.threads)?;
            }
        }
        Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::MhcUpd { op: MhcOp::Bwd, .. } => {
            u[0] = index_of(&ROW_THREADS, sched.threads)?;
        }
        Pattern::Sink4 { .. } | Pattern::MhcUpd { .. } => {
            u[0] = index_of(&THREADS, sched.threads)?;
        }
        Pattern::SmallSpd { .. } => {}
        Pattern::Gemm { .. } => return None,
    }
    Some(u)
}

/// Invert [`ctx_decode`] for a legal [`TileSchedule`] across all patterns,
/// returning a canonical `[0, 1]^16` action vector that round-trips back to
/// `sched` under `contract`.
pub fn encode_sched(
    spec: &KernelSpec,
    sched: TileSchedule,
    hw: HardwareProfile,
    env: &[(&str, u32)],
    contract: PrecisionContract,
) -> Option<Vec<f64>> {
    let u = match &spec.pattern {
        Pattern::Gemm { .. } => encode_gemm(sched, hw)?,
        p => encode_other(p, sched, hw)?,
    };
    let d = ctx_decode(spec, &u, hw, env, contract);
    let same = d.bm == sched.bm
        && d.bn == sched.bn
        && d.bk == sched.bk
        && d.sg == sched.sg
        && d.threads == sched.threads
        && d.split_k == sched.split_k
        && d.use_tensorops == sched.use_tensorops
        && d.relax_fp == sched.relax_fp
        && (!matches!(spec.pattern, Pattern::FlashAttn { .. })
            || !sched.use_tensorops
            || d.stage_dtype == sched.stage_dtype)
        && d.swizzle_log == sched.swizzle_log
        && d.load_latency == sched.load_latency
        && d.minor_m == sched.minor_m
        && d.smem_pad == sched.smem_pad
        && d.vec_width == sched.vec_width
        && d.unroll == sched.unroll
        && d.stages == sched.stages
        && d.epi_m == sched.epi_m
        && d.epi_n == sched.epi_n
        && d.collective == sched.collective
        && d.group_fuse == sched.group_fuse
        && d.wg_m == sched.wg_m
        && d.dynamic_grid == sched.dynamic_grid
        && d.sched_barrier == sched.sched_barrier
        && d.compute_regs == sched.compute_regs;
    same.then_some(u)
}

/// Invert the schedule decode under [`PrecisionContract::EXACT`].
pub fn encode_ctx(
    spec: &KernelSpec,
    sched: TileSchedule,
    hw: HardwareProfile,
    env: &[(&str, u32)],
) -> Option<Vec<f64>> {
    encode_sched(spec, sched, hw, env, PrecisionContract::EXACT)
}

/// Contract-gated [`decode_ctx`]: precision freedoms come from `contract`.
pub fn ctx_decode(
    spec: &KernelSpec,
    u: &[f64],
    hw: HardwareProfile,
    env: &[(&str, u32)],
    contract: PrecisionContract,
) -> TileSchedule {
    let mut sc = decode_sched(spec, u, hw, contract);
    if let Pattern::Gemm { m, n, k, .. } = &spec.pattern
        && sc.split_k > 1
        && let (Ok(mv), Ok(nv), Ok(kv)) = (
            m.resolve_in(&spec.dims, env),
            n.resolve_in(&spec.dims, env),
            k.resolve_in(&spec.dims, env),
        )
        && kv < 4u32.saturating_mul(mv.max(nv))
    {
        sc.split_k = 1;
    }
    sc
}
