//! Action-space decoding from unit-cube `[0, 1]^16` vectors into
//! hardware-legal [`TileSchedule`] configurations.

use super::super::uop::{DType, Dim, KernelSpec, MhcOp, Pattern, PrecisionContract, TileSchedule};
use baux_semantics::autotune::{HardwareProfile, pick_index};

/// Action dimension of the Pallas/Mosaic Chain-of-Trees schedule space.
pub const ACTION_DIM: usize = 16;

const BM_METAL: [u32; 4] = [16, 32, 64, 128];
const BN_METAL: [u32; 4] = [16, 32, 64, 128];
const BM_CUDA: [u32; 4] = [32, 64, 128, 256];
const BN_CUDA: [u32; 4] = [32, 64, 128, 256];
const BK_TOPS: [u32; 5] = [0, 16, 32, 64, 128];
const BK_CUDA: [u32; 4] = [16, 32, 64, 128];
const BK_SIMD: [u32; 2] = [16, 32];
const SG_VALS: [u32; 4] = [1, 2, 4, 8];
const STAGES_CUDA: [u32; 4] = [1, 2, 3, 4];
const EPI_DIVS: [u32; 3] = [1, 2, 4];
const ATTN_METAL: [u32; 3] = [16, 32, 64];
const ATTN_CUDA: [u32; 3] = [32, 64, 128];
const REGS_BARRIER: [(bool, u32); 4] = [(false, 0), (true, 168), (true, 200), (true, 232)];
const RAGGED_TILES: [(u32, u32, u32, u32); 6] = [
    (32, 32, 16, 4),
    (32, 64, 16, 4),
    (32, 64, 32, 4),
    (64, 32, 32, 4),
    (64, 64, 16, 4),
    (64, 64, 32, 4),
];

const VEC_WIDTHS: [u32; 3] = [1, 2, 4];
const UNROLLS: [u32; 3] = [1, 2, 4];
const THREADS: [u32; 4] = [64, 128, 256, 512];
const PADS: [u32; 3] = [0, 4, 8];
const SWIZZLES: [u32; 4] = [0, 1, 2, 3];
const LATENCIES: [u32; 4] = [0, 2, 4, 6];
const GROUP_FUSES: [u32; 4] = [1, 2, 4, 8];
const SPLIT_KS: [u32; 4] = [1, 2, 4, 8];

fn at(u: &[f64], i: usize) -> f64 {
    u.get(i).copied().unwrap_or(0.5)
}

const fn is_cuda(hw: HardwareProfile) -> bool {
    matches!(
        hw,
        HardwareProfile::CudaSm80 | HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a
    )
}

fn epi_dim(tile: u32, u: f64) -> u32 {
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

fn gemm_tops(spec: &KernelSpec, hw: HardwareProfile) -> bool {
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
    hw == HardwareProfile::Metal4
        && !(*accum && (alpha_param.is_some() || epilogue.is_some()))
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
        128
    } else {
        THREADS[pick_index(at(u, 0), 3)]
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
        vec_width: VEC_WIDTHS[pick_index(at(u, 1), VEC_WIDTHS.len())],
        use_tensorops,
        relax_fp: contract.relax_fp && use_tensorops && at(u, 6) >= 0.5,
        stage_dtype: dt,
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

fn decode_fixed(pattern: &Pattern) -> TileSchedule {
    match pattern {
        Pattern::SmallSpd { .. } => TileSchedule {
            bm: 32,
            bn: 32,
            bk: 32,
            sg: 4,
            threads: 128,
            ..TileSchedule::default()
        },
        Pattern::TopK { .. } | Pattern::SegmentReduce { .. } | Pattern::Scan { .. } => {
            TileSchedule {
                threads: 32,
                ..TileSchedule::default()
            }
        }
        Pattern::Sink4 { .. } => TileSchedule {
            threads: 256,
            ..TileSchedule::default()
        },
        Pattern::MhcUpd { op, .. } => TileSchedule {
            threads: if *op == MhcOp::Bwd { 128 } else { 256 },
            ..TileSchedule::default()
        },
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
        _ => decode_fixed(&spec.pattern),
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

fn index_of(arr: &[u32], val: u32) -> Option<f64> {
    arr.iter()
        .position(|&v| v == val)
        .map(|i| (i as f64 + 0.5) / arr.len() as f64)
}

/// Invert the Metal 4 GEMM schedule decode for an existing [`TileSchedule`],
/// returning an action vector that decodes back to the same codegen-affecting
/// fields. Used to seed autotuning with the current production schedule so a
/// search never silently discards a faster incumbent.
pub fn encode_ctx(
    spec: &KernelSpec,
    sched: TileSchedule,
    hw: HardwareProfile,
    env: &[(&str, u32)],
) -> Option<Vec<f64>> {
    if hw != HardwareProfile::Metal4 || sched.split_k != 1 || sched.relax_fp {
        return None;
    }
    let Pattern::Gemm { .. } = &spec.pattern else {
        return None;
    };
    let mut u = vec![0.5f64; ACTION_DIM];
    u[0] = index_of(&BM_METAL, sched.bm)?;
    u[1] = index_of(&BN_METAL, sched.bn)?;
    if sched.use_tensorops {
        u[2] = index_of(&BK_TOPS, sched.bk)?;
        u[4] = 0.5;
        u[6] = 0.0;
    } else {
        u[2] = index_of(&BK_SIMD, sched.bk)?;
        u[4] = 0.1;
        u[6] = index_of(&PADS, sched.smem_pad)?;
    }
    u[3] = index_of(&SG_VALS, sched.sg)?;
    u[5] = index_of(&SWIZZLES, sched.swizzle_log)?;
    u[7] = index_of(&LATENCIES, sched.load_latency)?;
    u[12] = if sched.minor_m { 0.8 } else { 0.2 };
    let d = decode_ctx(spec, &u, hw, env);
    let same = d.bm == sched.bm
        && d.bn == sched.bn
        && d.bk == sched.bk
        && d.sg == sched.sg
        && d.threads == sched.threads
        && d.split_k == sched.split_k
        && d.use_tensorops == sched.use_tensorops
        && d.relax_fp == sched.relax_fp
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
