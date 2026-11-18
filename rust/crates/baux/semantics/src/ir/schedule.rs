//! Pure `#![no_std]` hardware schedule space and analytical roofline prior
//! ranker for ANY `baux::ir::KernelSpec` (driven by BAUX `ContextTuner`).
//!
//! Maps a compact 8D `[0, 1]^8` vector onto legal hardware `TileSchedule`
//! configurations covering Apple Metal 4 (`matmul2d` + `simdgroup` +
//! `Line<T,W>`) and NVIDIA CUDA (`mma.sync` / CUDA Tile IR), with analytical
//! warm-start ranking via `baux::semantics::autotune::roofline`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::tile::{TileTarget, check_sched};
use super::uop::{DType, Dim, Expr, KernelSpec, Pattern, PrecisionContract, TileSchedule};
use crate::semantics::autotune::{
    HardwareCaps, HardwareProfile, LaunchShape, OpDtype, OpFamily, OpWorkload, pick_index,
    rank_launches, tile_grid,
};

/// Action dimension of the Pallas/Mosaic Chain-of-Trees schedule space.
pub const ACTION_DIM: usize = 16;

const BM_METAL: [u32; 4] = [16, 32, 64, 128];
const BN_METAL: [u32; 4] = [16, 32, 64, 128];
const BM_CUDA: [u32; 4] = [32, 64, 128, 256];
const BN_CUDA: [u32; 4] = [32, 64, 128, 256];
const BK_TOPS: [u32; 5] = [0, 16, 32, 64, 128];
const BK_CUDA: [u32; 4] = [16, 32, 64, 128];
const BK_SIMD: [u32; 2] = [16, 32];
const SG_VALS: [u32; 2] = [4, 8];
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

/// Map a [`KernelSpec`] pattern to its canonical [`OpFamily`].
pub const fn op_family(spec: &KernelSpec) -> OpFamily {
    match spec.pattern {
        Pattern::Map { .. } => OpFamily::Elementwise,
        Pattern::RowReduce { .. }
        | Pattern::AxisReduce { .. }
        | Pattern::SmallSpd { .. }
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
    let at = |i: usize| u.get(i).copied().unwrap_or(0.5);
    let is_cuda = matches!(
        hw,
        HardwareProfile::CudaSm80 | HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a
    );
    match &spec.pattern {
        Pattern::Map { .. } => {
            let threads = THREADS[pick_index(at(0), THREADS.len())];
            let vec_width = VEC_WIDTHS[pick_index(at(1), VEC_WIDTHS.len())];
            let unroll = UNROLLS[pick_index(at(2), UNROLLS.len())];
            TileSchedule {
                threads,
                sg: threads / 32,
                vec_width,
                unroll,
                ..TileSchedule::default()
            }
        }
        Pattern::RowReduce { .. } | Pattern::AxisReduce { .. } | Pattern::CsrAccum { .. } => {
            let threads = THREADS[pick_index(at(0), THREADS.len())];
            let vec_width = VEC_WIDTHS[pick_index(at(1), VEC_WIDTHS.len())];
            let unroll = UNROLLS[pick_index(at(2), UNROLLS.len())];
            TileSchedule {
                threads,
                sg: threads / 32,
                vec_width,
                unroll,
                ..TileSchedule::default()
            }
        }
        Pattern::Gemm {
            m,
            n,
            k,
            accum,
            a_buf,
            b_buf,
            c_buf,
            alpha_param,
            epilogue,
            ..
        } => {
            let bm = if is_cuda {
                BM_CUDA[pick_index(at(0), BM_CUDA.len())]
            } else {
                BM_METAL[pick_index(at(0), BM_METAL.len())]
            };
            let bn = if is_cuda {
                BN_CUDA[pick_index(at(1), BN_CUDA.len())]
            } else {
                BN_METAL[pick_index(at(1), BN_METAL.len())]
            };
            let ok_dt =
                |i: usize| matches!(spec.bufs[i].dtype, DType::F16 | DType::Bf16 | DType::F32);
            let can_tops = hw == HardwareProfile::Metal4
                && !(*accum && (alpha_param.is_some() || epilogue.is_some()))
                && !epilogue.as_ref().is_some_and(Expr::needs_coords)
                && ok_dt(*a_buf)
                && ok_dt(*b_buf)
                && ok_dt(*c_buf);
            let use_tensorops = can_tops && at(4) >= 0.25;
            let k_tall = match (*m, *n, *k) {
                (Dim::Lit(mv), Dim::Lit(nv), Dim::Lit(kv)) => kv >= 4 * mv.max(nv),
                _ => true,
            };
            let split_k = if contract.split_k && is_cuda && epilogue.is_none() && k_tall {
                SPLIT_KS[pick_index(at(4), SPLIT_KS.len())]
            } else {
                1
            };
            let bk = if use_tensorops {
                BK_TOPS[pick_index(at(2), BK_TOPS.len())]
            } else if is_cuda {
                BK_CUDA[pick_index(at(2), BK_CUDA.len())]
            } else {
                BK_SIMD[pick_index(at(2), BK_SIMD.len())]
            };
            let sg_raw = SG_VALS[pick_index(at(3), SG_VALS.len())];
            let sg = if bm.saturating_mul(bn) >= 4096 {
                sg_raw.max(8)
            } else {
                sg_raw
            };
            let swizzle_log = SWIZZLES[pick_index(at(5), SWIZZLES.len())];
            let relax_fp = contract.relax_fp && use_tensorops && at(6) >= 0.5;
            let stage_dtype = if use_tensorops {
                spec.bufs[*a_buf].dtype
            } else {
                DType::F32
            };
            let smem_pad = if !use_tensorops && !is_cuda {
                PADS[pick_index(at(6), PADS.len())]
            } else {
                0
            };
            let unroll = if is_cuda {
                UNROLLS[pick_index(at(6), UNROLLS.len())]
            } else {
                1
            };
            let load_latency = LATENCIES[pick_index(at(7), LATENCIES.len())];
            let stages = if is_cuda {
                STAGES_CUDA[pick_index(at(8), STAGES_CUDA.len())]
            } else {
                1
            };
            let epi_m = if is_cuda { epi_dim(bm, at(9)) } else { 0 };
            let epi_n = if is_cuda { epi_dim(bn, at(10)) } else { 0 };
            let collective = if hw == HardwareProfile::CudaSm100a
                && bm >= 64
                && bm.is_multiple_of(64)
                && at(11) >= 0.5
            {
                2
            } else {
                1
            };
            let minor_m = at(12) >= 0.5;
            let wg_m = is_cuda && at(13) >= 0.5;
            let dynamic_grid =
                matches!(hw, HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a)
                    && at(14) >= 0.5;
            let (sched_barrier, compute_regs) = if is_cuda {
                REGS_BARRIER[pick_index(at(15), REGS_BARRIER.len())]
            } else {
                (false, 0)
            };
            TileSchedule {
                bm,
                bn,
                bk,
                sg,
                split_k,
                threads: sg * 32,
                unroll,
                vec_width: 4,
                use_tensorops,
                relax_fp,
                stage_dtype,
                smem_pad,
                swizzle_log,
                load_latency,
                group_fuse: 1,
                stages,
                epi_m,
                epi_n,
                collective,
                minor_m,
                wg_m,
                dynamic_grid,
                sched_barrier,
                compute_regs,
                ..TileSchedule::default()
            }
        }
        Pattern::RaggedGemm { .. } => {
            let (bm, bn, bk, sg) = RAGGED_TILES[pick_index(at(0), RAGGED_TILES.len())];
            let vec_width = VEC_WIDTHS[pick_index(at(1), VEC_WIDTHS.len())];
            let smem_pad = PADS[pick_index(at(4), PADS.len())];
            let unroll = UNROLLS[pick_index(at(6), UNROLLS.len())];
            let stages = if is_cuda {
                STAGES_CUDA[pick_index(at(8), STAGES_CUDA.len())]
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
                unroll,
                vec_width,
                use_tensorops: false,
                relax_fp: false,
                stage_dtype: DType::F32,
                smem_pad,
                swizzle_log: 0,
                load_latency: LATENCIES[pick_index(at(7), LATENCIES.len())],
                group_fuse: 1,
                stages,
                minor_m: at(12) >= 0.5,
                ..TileSchedule::default()
            }
        }
        Pattern::SmallSpd { .. } => TileSchedule {
            bm: 32,
            bn: 32,
            bk: 32,
            sg: 4,
            threads: 128,
            ..TileSchedule::default()
        },
        Pattern::TopK { .. } => TileSchedule {
            threads: 32,
            ..TileSchedule::default()
        },
        Pattern::SegmentReduce { .. } => TileSchedule {
            threads: 32,
            ..TileSchedule::default()
        },
        Pattern::Scan { .. } => TileSchedule {
            threads: 32,
            ..TileSchedule::default()
        },
        Pattern::FlashAttn { q_buf, .. }
        | Pattern::BlockSparseAttn { q_buf, .. }
        | Pattern::SparseAttnPull { q_buf, .. } => {
            let can_tops = hw == HardwareProfile::Metal4
                && matches!(
                    spec.bufs[*q_buf].dtype,
                    DType::F16 | DType::Bf16 | DType::F32
                );
            let use_tensorops = can_tops && at(4) >= 0.25;
            let (bm, bn, bwd_bm, bwd_bn) = if is_cuda {
                (
                    ATTN_CUDA[pick_index(at(0), ATTN_CUDA.len())],
                    ATTN_CUDA[pick_index(at(1), ATTN_CUDA.len())],
                    ATTN_CUDA[pick_index(at(9), ATTN_CUDA.len())],
                    ATTN_CUDA[pick_index(at(10), ATTN_CUDA.len())],
                )
            } else if use_tensorops {
                (
                    ATTN_METAL[pick_index(at(0), ATTN_METAL.len())],
                    ATTN_METAL[pick_index(at(1), ATTN_METAL.len())],
                    ATTN_METAL[pick_index(at(9), ATTN_METAL.len())],
                    ATTN_METAL[pick_index(at(10), ATTN_METAL.len())],
                )
            } else {
                (32, 32, 32, 32)
            };
            let threads = if use_tensorops {
                128
            } else {
                THREADS[pick_index(at(0), 3)]
            };
            let vec_width = VEC_WIDTHS[pick_index(at(1), VEC_WIDTHS.len())];
            let unroll = UNROLLS[pick_index(at(2), UNROLLS.len())];
            let group_fuse = GROUP_FUSES[pick_index(at(5), GROUP_FUSES.len())];
            let relax_fp = contract.relax_fp && use_tensorops && at(6) >= 0.5;
            let load_latency = LATENCIES[pick_index(at(7), LATENCIES.len())];
            let stages = if is_cuda {
                STAGES_CUDA[pick_index(at(8), STAGES_CUDA.len())].max(2)
            } else {
                1
            };
            let collective = if hw == HardwareProfile::CudaSm100a && bm >= 64 && at(11) >= 0.5 {
                2
            } else {
                1
            };
            let dynamic_grid =
                matches!(hw, HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a)
                    && at(14) >= 0.5;
            let (sched_barrier, compute_regs) = if is_cuda {
                REGS_BARRIER[pick_index(at(15), REGS_BARRIER.len())]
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
                unroll,
                vec_width,
                use_tensorops,
                relax_fp,
                stage_dtype: spec.bufs[*q_buf].dtype,
                smem_pad: if use_tensorops { 0 } else { 4 },
                swizzle_log: 0,
                load_latency,
                group_fuse,
                stages,
                epi_m: 0,
                epi_n: 0,
                collective,
                minor_m: at(12) >= 0.5,
                wg_m: is_cuda && at(13) >= 0.5,
                dynamic_grid,
                sched_barrier,
                compute_regs,
                bwd_bm,
                bwd_bn,
            }
        }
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
    if s.stages > 1 {
        base.push_str(&format!("_st{}", s.stages));
    }
    if s.epi_m > 0 || s.epi_n > 0 {
        base.push_str(&format!("_e{}x{}", s.epi_m, s.epi_n));
    }
    if s.collective > 1 {
        base.push_str(&format!("_c{}", s.collective));
    }
    if s.minor_m {
        base.push_str("_mm");
    }
    if s.wg_m {
        base.push_str("_wm");
    }
    if s.dynamic_grid {
        base.push_str("_dg");
    }
    if s.sched_barrier {
        base.push_str("_sb");
    }
    if s.compute_regs > 0 {
        base.push_str(&format!("_cr{}", s.compute_regs));
    }
    if s.bwd_bm != 32 || s.bwd_bn != 32 {
        base.push_str(&format!("_b{}x{}", s.bwd_bm, s.bwd_bn));
    }
    if s.group_fuse > 1 {
        base.push_str(&format!("_gf{}", s.group_fuse));
    }
    if s.load_latency > 0 {
        base.push_str(&format!("_l{}", s.load_latency));
    }
    base
}

fn op_dtype(dt: DType) -> OpDtype {
    match dt {
        DType::F16 => OpDtype::F16,
        DType::Bf16 => OpDtype::Bf16,
        _ => OpDtype::F32,
    }
}

/// Exact algorithmic FLOP and minimum byte workload for roofline efficiency
/// reporting and analytical prior ranking.
pub fn workload(spec: &KernelSpec, env: &[(&str, u32)]) -> Option<OpWorkload> {
    match &spec.pattern {
        Pattern::Map { rows, cols, .. } => {
            let r = rows.resolve_in(&spec.dims, env).ok()?;
            let c = cols.resolve_in(&spec.dims, env).ok()?;
            let elems = u64::from(r) * u64::from(c);
            let mut bytes = 0u64;
            for b in &spec.bufs {
                let n = b.shape.elems_in(&spec.dims, env).ok()? as u64;
                bytes = bytes.saturating_add(n * u64::from(b.dtype.bytes()));
            }
            Some(OpWorkload {
                flops: elems.saturating_mul(4),
                min_bytes: bytes.max(1),
                m: r,
                n: c,
                k: 1,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::RowReduce { rows, cols, .. } => {
            let r = rows.resolve_in(&spec.dims, env).ok()?;
            let c = cols.resolve_in(&spec.dims, env).ok()?;
            let elems = u64::from(r) * u64::from(c);
            let mut bytes = 0u64;
            for b in &spec.bufs {
                let n = b.shape.elems_in(&spec.dims, env).ok()? as u64;
                bytes = bytes.saturating_add(n * u64::from(b.dtype.bytes()));
            }
            Some(OpWorkload {
                flops: elems.saturating_mul(3),
                min_bytes: bytes.max(1),
                m: r,
                n: c,
                k: 1,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::Gemm {
            m,
            n,
            k,
            batch,
            accum,
            a_buf,
            ..
        } => {
            let mv = m.resolve_in(&spec.dims, env).ok()?;
            let nv = n.resolve_in(&spec.dims, env).ok()?;
            let kv = k.resolve_in(&spec.dims, env).ok()?;
            let bv = batch.resolve_in(&spec.dims, env).ok()?;
            let is_sk = spec.name.starts_with("bgemm_sk_");
            let mut w = OpWorkload::gemm(
                mv,
                nv,
                kv,
                if is_sk { 1 } else { bv },
                op_dtype(spec.bufs[*a_buf].dtype),
                *accum,
            );
            if is_sk {
                let extra_c = u64::from(bv.saturating_sub(1)) * u64::from(mv) * u64::from(nv) * 4;
                w.min_bytes = w.min_bytes.saturating_add(extra_c);
            }
            Some(w)
        }
        Pattern::RaggedGemm {
            tokens,
            n,
            k,
            accum,
            a_buf,
            ..
        } => {
            let tv = tokens.resolve_in(&spec.dims, env).ok()?;
            let nv = n.resolve_in(&spec.dims, env).ok()?;
            let kv = k.resolve_in(&spec.dims, env).ok()?;
            Some(OpWorkload::gemm(
                tv,
                nv,
                kv,
                1,
                op_dtype(spec.bufs[*a_buf].dtype),
                *accum,
            ))
        }
        Pattern::CsrAccum { slots, width, .. } => {
            let s = slots.resolve_in(&spec.dims, env).ok()?;
            let w = width.resolve_in(&spec.dims, env).ok()?;
            let bytes = u64::from(s) * u64::from(w) * 12;
            Some(OpWorkload {
                flops: u64::from(s) * u64::from(w) * 2,
                min_bytes: bytes.max(1),
                m: s,
                n: w,
                k: 1,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            causal,
            q_buf,
            ..
        } => {
            let sq = seq_q.resolve_in(&spec.dims, env).ok()?;
            let sk = seq_kv.resolve_in(&spec.dims, env).ok()?;
            let h = heads.resolve_in(&spec.dims, env).ok()?;
            let d = head_dim.resolve_in(&spec.dims, env).ok()?;
            let eff_k = if *causal { (sk / 2).max(1) } else { sk };
            let flops = 4u64 * u64::from(h) * u64::from(sq) * u64::from(eff_k) * u64::from(d);
            let eb = u64::from(spec.bufs[*q_buf].dtype.bytes());
            let min_bytes = 2 * u64::from(h) * (u64::from(sq) + u64::from(sk)) * u64::from(d) * eb;
            Some(OpWorkload {
                flops,
                min_bytes: min_bytes.max(1),
                m: sq,
                n: sk,
                k: d,
                batch: h,
                dtype: op_dtype(spec.bufs[*q_buf].dtype),
            })
        }
        Pattern::BlockSparseAttn {
            seq_q,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            q_buf,
            ..
        } => {
            let sq = seq_q.resolve_in(&spec.dims, env).ok()?;
            let h = heads.resolve_in(&spec.dims, env).ok()?;
            let kvh = kv_heads.resolve_in(&spec.dims, env).ok()?;
            let d = head_dim.resolve_in(&spec.dims, env).ok()?;
            let bs = block_size.resolve_in(&spec.dims, env).ok()?;
            let sk = sel_k.resolve_in(&spec.dims, env).ok()?;
            let active_kv = u64::from(bs) * u64::from(sk);
            let flops = 4u64 * u64::from(h) * u64::from(sq) * active_kv * u64::from(d);
            let eb = u64::from(spec.bufs[*q_buf].dtype.bytes());
            let q_bytes = 2 * u64::from(h) * u64::from(sq) * u64::from(d) * eb;
            let kv_bytes = 2 * u64::from(kvh) * active_kv * u64::from(d) * eb;
            Some(OpWorkload {
                flops,
                min_bytes: (q_bytes + kv_bytes).max(1),
                m: sq,
                n: (bs * sk).max(1),
                k: d,
                batch: h,
                dtype: op_dtype(spec.bufs[*q_buf].dtype),
            })
        }
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops,
            ..
        } => {
            let o = outer.resolve_in(&spec.dims, env).ok()?;
            let r = reduce.resolve_in(&spec.dims, env).ok()?;
            let j = inner.resolve_in(&spec.dims, env).ok()?;
            let elems = u64::from(o) * u64::from(r) * u64::from(j);
            let mut bytes = 0u64;
            for b in &spec.bufs {
                let n = b.shape.elems_in(&spec.dims, env).ok()? as u64;
                bytes = bytes.saturating_add(n * u64::from(b.dtype.bytes()));
            }
            Some(OpWorkload {
                flops: elems.saturating_mul(ops.len() as u64 * 2 + 1),
                min_bytes: bytes.max(1),
                m: o.saturating_mul(j),
                n: r,
                k: 1,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::SmallSpd {
            batch, dim, steps, ..
        } => {
            let b = batch.resolve_in(&spec.dims, env).ok()?;
            let d = dim.resolve_in(&spec.dims, env).ok()?;
            let st = steps.resolve_in(&spec.dims, env).ok()?;
            // 3 GEMMs per [Li24] step + final Q^T Q -> (3*steps + 1) * 2 * d^3
            // per batch.
            let flops = u64::from(b)
                * (3 * u64::from(st) + 1)
                * 2
                * u64::from(d)
                * u64::from(d)
                * u64::from(d);
            let bytes = 3 * u64::from(b) * u64::from(d) * u64::from(d) * 4;
            Some(OpWorkload {
                flops,
                min_bytes: bytes.max(1),
                m: d,
                n: d,
                k: d,
                batch: b,
                dtype: OpDtype::F32,
            })
        }
        Pattern::TopK { rows, cols, k, .. } => {
            let r = rows.resolve_in(&spec.dims, env).ok()?;
            let c = cols.resolve_in(&spec.dims, env).ok()?;
            let kk = k.resolve_in(&spec.dims, env).ok()?;
            // Repeated-selection cost model: k passes over each row.
            let flops = u64::from(r) * u64::from(c) * u64::from(kk.max(1));
            let bytes = (u64::from(r) * u64::from(c) + 2 * u64::from(r) * u64::from(kk)) * 4;
            Some(OpWorkload {
                flops,
                min_bytes: bytes.max(1),
                m: r,
                n: kk,
                k: c,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::SegmentReduce { segments, lane, .. } => {
            let sg = segments.resolve_in(&spec.dims, env).ok()?;
            let ln = lane.resolve_in(&spec.dims, env).ok()?;
            // Upper-bound cost model: every segment at max lane length.
            let flops = u64::from(sg) * u64::from(ln) * 4;
            let mut bytes = 0u64;
            for b in &spec.bufs {
                let n = b.shape.elems_in(&spec.dims, env).ok()? as u64;
                bytes = bytes.saturating_add(n * u64::from(b.dtype.bytes()));
            }
            Some(OpWorkload {
                flops,
                min_bytes: bytes.max(1),
                m: sg,
                n: ln,
                k: 1,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::Scan {
            rows, steps, lane, ..
        } => {
            let r = rows.resolve_in(&spec.dims, env).ok()?;
            let t = steps.resolve_in(&spec.dims, env).ok()?;
            let l = lane.resolve_in(&spec.dims, env).ok()?;
            // Sequential recurrence: one FMA pair per element (latency-bound
            // along steps; flops are the dense lower bound).
            let flops = u64::from(r) * u64::from(t) * u64::from(l) * 2;
            let mut bytes = 0u64;
            for b in &spec.bufs {
                let n = b.shape.elems_in(&spec.dims, env).ok()? as u64;
                bytes = bytes.saturating_add(n * u64::from(b.dtype.bytes()));
            }
            Some(OpWorkload {
                flops,
                min_bytes: bytes.max(1),
                m: r,
                n: l,
                k: t,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::SparseAttnPull {
            seq_q,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            q_buf,
            ..
        } => {
            let sq = seq_q.resolve_in(&spec.dims, env).ok()?;
            let h = heads.resolve_in(&spec.dims, env).ok()?;
            let kvh = kv_heads.resolve_in(&spec.dims, env).ok()?;
            let d = head_dim.resolve_in(&spec.dims, env).ok()?;
            let bs = block_size.resolve_in(&spec.dims, env).ok()?;
            let sk = sel_k.resolve_in(&spec.dims, env).ok()?;
            let active_kv = u64::from(bs) * u64::from(sk);
            let flops = 10u64 * u64::from(h) * u64::from(sq) * active_kv * u64::from(d);
            let eb = u64::from(spec.bufs[*q_buf].dtype.bytes());
            let q_bytes = 3 * u64::from(h) * u64::from(sq) * u64::from(d) * eb;
            let kv_bytes = 4 * u64::from(kvh) * active_kv * u64::from(d) * eb;
            Some(OpWorkload {
                flops,
                min_bytes: (q_bytes + kv_bytes).max(1),
                m: sq,
                n: (bs * sk).max(1),
                k: d,
                batch: h,
                dtype: op_dtype(spec.bufs[*q_buf].dtype),
            })
        }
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
    // Probe a compact 16D grid spanning Apple Metal 4 (`matmul2d` +
    // `planar_snake`
    // + `32x32` tiled attention) and NVIDIA Hopper/Blackwell (`128x256x64`,
    // `stages = 3..4`, 2-CTA collective, dynamic work-stealing) and sort by
    // analytical `model_ns` via `#![no_std]` `rank_launches`.
    let probes: [[f64; ACTION_DIM]; 12] = [
        // Metal 32x32 dynamic K, sg=4, tops, snake_n (also CUDA 64x64x16)
        [
            0.35, 0.35, 0.05, 0.20, 0.50, 0.60, 0.25, 0.25, 0.60, 0.10, 0.10, 0.10, 0.20, 0.20,
            0.20, 0.10,
        ],
        // Metal 32x64 bk=32 sg=4 tops (CUDA 64x128x32)
        [
            0.35, 0.60, 0.45, 0.20, 0.50, 0.60, 0.25, 0.35, 0.60, 0.10, 0.50, 0.10, 0.20, 0.20,
            0.20, 0.35,
        ],
        // Metal 64x64 bk=64 sg=8 tops (CUDA 128x128x64, stages=3, collective=2)
        [
            0.60, 0.60, 0.65, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.50, 0.50, 0.80, 0.20, 0.20,
            0.80, 0.60,
        ],
        // Metal 64x64 bk=128 sg=8 tops, minor_m (CUDA 128x128x128, stages=3)
        [
            0.60, 0.60, 0.90, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.50, 0.50, 0.80, 0.80, 0.80,
            0.80, 0.85,
        ],
        // Metal 64x128 bk=0 sg=8 tops (CUDA 128x256x16)
        [
            0.60, 0.85, 0.05, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.50, 0.50, 0.80, 0.20, 0.20,
            0.80, 0.60,
        ],
        // Metal 64x128 bk=64 sg=8 tops (CUDA 128x256x64, stages=3,
        // collective=2, dynamic)
        [
            0.60, 0.85, 0.65, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.50, 0.85, 0.80, 0.20, 0.20,
            0.80, 0.85,
        ],
        // Metal 128x64 bk=64 sg=8 tops, minor_m (CUDA 256x128x64, collective=2)
        [
            0.85, 0.60, 0.65, 0.80, 0.50, 0.60, 0.25, 0.60, 0.65, 0.85, 0.50, 0.80, 0.80, 0.80,
            0.80, 0.85,
        ],
        // Metal 128x128 bk=64 sg=8 tops (CUDA 256x256x64, stages=2,
        // collective=2)
        [
            0.85, 0.85, 0.65, 0.80, 0.50, 0.60, 0.25, 0.60, 0.35, 0.85, 0.85, 0.80, 0.20, 0.20,
            0.80, 0.85,
        ],
        // Metal 32x32 bk=0 sg=4 tops relax_fp=true (CUDA 64x64x32 stages=4)
        [
            0.35, 0.35, 0.45, 0.20, 0.50, 0.60, 0.80, 0.60, 0.90, 0.10, 0.10, 0.10, 0.80, 0.20,
            0.80, 0.60,
        ],
        // Metal 16x64 bk=0 sg=4 tops (skinny M decode / small batch)
        [
            0.10, 0.60, 0.05, 0.20, 0.50, 0.35, 0.25, 0.25, 0.35, 0.10, 0.10, 0.10, 0.20, 0.20,
            0.20, 0.10,
        ],
        // Metal 32x64 bk=32 sg=4 simdgroup / CUDA fallback
        [
            0.35, 0.60, 0.45, 0.20, 0.10, 0.60, 0.50, 0.35, 0.35, 0.10, 0.10, 0.10, 0.20, 0.20,
            0.20, 0.10,
        ],
        // Metal 64x64 bk=32 sg=8 simdgroup / CUDA 128x128x32 stages=4
        [
            0.60, 0.60, 0.45, 0.80, 0.10, 0.60, 0.90, 0.60, 0.90, 0.50, 0.50, 0.10, 0.20, 0.20,
            0.80, 0.60,
        ],
    ];
    let mut valid_idx = Vec::with_capacity(probes.len());
    let mut launches = Vec::with_capacity(probes.len());
    for (idx, p) in probes.iter().enumerate() {
        let sc = decode_ctx(spec, p, hw, env);
        let Ok(smem_est) = legal_sched(spec, sc, hw) else {
            continue;
        };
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
        valid_idx.push(idx);
        launches.push(LaunchShape {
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
        });
    }
    let mut order = [0usize; 12];
    let count = rank_launches(work, caps, &launches, &mut order);
    order[..count.min(4)]
        .iter()
        .map(|&pos| probes[valid_idx[pos]].to_vec())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::ir::ops;

    #[test]
    fn mosaic_decode() {
        let env = [("batch", 1), ("m", 2048), ("n", 2048), ("k", 2048)];
        let gemm = ops::bgemm_bf16(false, true, false, TileSchedule::default());
        let bw = HardwareProfile::CudaSm100a;
        let hi = decode_ctx(&gemm, &[1.0; ACTION_DIM], bw, &env);
        assert_eq!((hi.bm, hi.bn, hi.bk, hi.collective), (256, 256, 128, 2));
        assert!(hi.dynamic_grid && hi.sched_barrier && hi.minor_m);
        assert!(hi.epi_m > 0 && hi.bm.is_multiple_of(hi.epi_m));
        assert!(hi.epi_n > 0 && hi.bn.is_multiple_of(hi.epi_n));
        // 256x256x128x4 stages overflows 227 KB SRAM -> caught in microseconds!
        assert!(legal_sched(&gemm, hi, bw).is_err());

        for hw in [HardwareProfile::Metal4, HardwareProfile::CudaSm100a] {
            let priors = roofline_priors(&gemm, &env, hw, hw.caps());
            assert!(!priors.is_empty());
            for p in &priors {
                assert_eq!(p.len(), ACTION_DIM);
                let sc = decode_ctx(&gemm, p, hw, &env);
                assert!(legal_sched(&gemm, sc, hw).is_ok());
            }
        }

        // Metal 4 attention autotuning is now active (no longer hardcoded off).
        let attn = ops::flash_attn(true, TileSchedule::default());
        let a_env = [
            ("heads", 4),
            ("seq_q", 4096),
            ("seq_kv", 4096),
            ("head_dim", 64),
        ];
        let m4_ok = decode_ctx(&attn, &[0.5; ACTION_DIM], HardwareProfile::Metal4, &a_env);
        assert!(m4_ok.use_tensorops);
        assert_eq!((m4_ok.bm, m4_ok.bn), (32, 32));
        assert!(legal_sched(&attn, m4_ok, HardwareProfile::Metal4).is_ok());
    }
}
