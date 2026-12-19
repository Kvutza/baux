//! Constraint-propagated feasible schedule spaces (`arXiv:2509.26253`),
//! active-subspace embeddings without dead coordinates (`arXiv:2212.11142`,
//! `arXiv:2307.00618`), and schedule-dependent analytical latency models
//! (`arXiv:2511.03125`, `arXiv:2204.11051`).

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{
    DType, KernelSpec, MhcOp, OpHint, Pattern, PrecisionContract, TileSchedule,
};
use super::decode::{
    ATTN_CUDA, BK_TOPS, BM_METAL, BN_METAL, RAGGED_TILES, ROW_THREADS, SPLIT_KS, THREADS, UNROLLS,
    VEC_WIDTHS, encode_sched, gemm_tops, is_cuda,
};
use super::prior::{legal_sched, schedule_tag};
use semantics::autotune::HardwareProfile;

fn take_axis<T: Copy>(xs: &[T], idx: &mut usize) -> T {
    let val = xs[*idx % xs.len()];
    *idx /= xs.len();
    val
}

fn push_sched(
    spec: &KernelSpec,
    mut sc: TileSchedule,
    hw: HardwareProfile,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<TileSchedule>,
) {
    sc.hint = spec.schedule.hint;
    if legal_sched(spec, sc, hw).is_err() {
        return;
    }
    let tag = schedule_tag(sc);
    if seen.insert(tag) {
        out.push(sc);
    }
}

fn tops_space(
    spec: &KernelSpec,
    a_buf: usize,
    contract: PrecisionContract,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<TileSchedule>,
) {
    if !gemm_tops(spec, HardwareProfile::Metal4) {
        return;
    }
    let coord_epi = matches!(
        &spec.pattern,
        Pattern::Gemm {
            epilogue: Some(ep),
            ..
        } if ep.needs_coords()
    );
    let rfps: &[bool] = if contract.relax_fp {
        &[false, true]
    } else {
        &[false]
    };
    let sgs_all = [2u32, 4, 8];
    let sws = [0u32, 2];
    let total = BM_METAL.len()
        * BN_METAL.len()
        * sgs_all.len()
        * BK_TOPS.len()
        * sws.len()
        * 2
        * rfps.len();
    for raw in 0..total {
        let mut idx = raw;
        let bm = take_axis(&BM_METAL, &mut idx);
        let bn = take_axis(&BN_METAL, &mut idx);
        let sg = take_axis(&sgs_all, &mut idx);
        let bk = take_axis(&BK_TOPS, &mut idx);
        let sw = take_axis(&sws, &mut idx);
        let minor_m = take_axis(&[false, true], &mut idx);
        let relax_fp = take_axis(rfps, &mut idx);
        if (coord_epi && bm * bn > 4096) || (bm * bn >= 4096 && sg < 8) {
            continue;
        }
        push_sched(
            spec,
            TileSchedule {
                bm,
                bn,
                bk,
                sg,
                threads: sg * 32,
                vec_width: 4,
                unroll: 1,
                use_tensorops: true,
                relax_fp,
                stage_dtype: spec.bufs[a_buf].dtype,
                smem_pad: 0,
                swizzle_log: sw,
                minor_m,
                ..TileSchedule::default()
            },
            HardwareProfile::Metal4,
            seen,
            out,
        );
    }
}

fn simd_space(spec: &KernelSpec, seen: &mut BTreeSet<String>, out: &mut Vec<TileSchedule>) {
    let sgs_all = [2u32, 4, 8];
    let bks = [16u32, 32];
    let pads = [4u32, 8];
    let sws = [0u32, 2];
    let total =
        BM_METAL.len() * BN_METAL.len() * sgs_all.len() * bks.len() * pads.len() * sws.len() * 2;
    for raw in 0..total {
        let mut idx = raw;
        let bm = take_axis(&BM_METAL, &mut idx);
        let bn = take_axis(&BN_METAL, &mut idx);
        let sg = take_axis(&sgs_all, &mut idx);
        let bk = take_axis(&bks, &mut idx);
        let smem_pad = take_axis(&pads, &mut idx);
        let sw = take_axis(&sws, &mut idx);
        let minor_m = take_axis(&[false, true], &mut idx);
        if bm * bn >= 4096 && sg < 8 {
            continue;
        }
        push_sched(
            spec,
            TileSchedule {
                bm,
                bn,
                bk,
                sg,
                threads: sg * 32,
                vec_width: 4,
                unroll: 1,
                stage_dtype: DType::F32,
                smem_pad,
                swizzle_log: sw,
                minor_m,
                ..TileSchedule::default()
            },
            HardwareProfile::Metal4,
            seen,
            out,
        );
    }
}

fn can_splitk(spec: &KernelSpec, env: &[(&str, u32)], contract: PrecisionContract) -> bool {
    let Pattern::Gemm {
        m, n, k, epilogue, ..
    } = &spec.pattern
    else {
        return false;
    };
    if !contract.split_k || epilogue.is_some() {
        return false;
    }
    match (
        m.resolve_in(&spec.dims, env),
        n.resolve_in(&spec.dims, env),
        k.resolve_in(&spec.dims, env),
    ) {
        (Ok(mv), Ok(nv), Ok(kv)) => kv >= 4u32.saturating_mul(mv.max(nv)),
        _ => false,
    }
}

fn gemm_cuda(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    hw: HardwareProfile,
    contract: PrecisionContract,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<TileSchedule>,
) {
    let tiles = [64u32, 128, 256];
    let sgs = [4u32, 8];
    let bks = [32u32, 64, 128];
    let sts = [2u32, 3, 4];
    let sks: &[u32] = if can_splitk(spec, env, contract) {
        &SPLIT_KS
    } else {
        &[1]
    };
    let sws = [0u32, 2];
    let lats = [0u32, 4];
    let cols: &[u32] = if hw == HardwareProfile::CudaSm100a {
        &[1, 2]
    } else {
        &[1]
    };
    let dgs: &[bool] = if matches!(hw, HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a) {
        &[false, true]
    } else {
        &[false]
    };
    let outer = tiles.len() * tiles.len() * sgs.len() * bks.len() * sts.len();
    let inner = sks.len() * sws.len() * lats.len() * 2 * cols.len() * dgs.len();
    for o_raw in 0..outer {
        let mut o = o_raw;
        let bm = take_axis(&tiles, &mut o);
        let bn = take_axis(&tiles, &mut o);
        let sg = take_axis(&sgs, &mut o);
        let bk = take_axis(&bks, &mut o);
        let stages = take_axis(&sts, &mut o);
        if bm * bn >= 4096 && sg < 8 {
            continue;
        }
        let probe = TileSchedule {
            bm,
            bn,
            bk,
            sg,
            threads: sg * 32,
            smem_pad: 0,
            stages,
            ..TileSchedule::default()
        };
        if legal_sched(spec, probe, hw).is_err() {
            continue;
        }
        for i_raw in 0..inner {
            let mut idx = i_raw;
            let split_k = take_axis(sks, &mut idx);
            let swizzle_log = take_axis(&sws, &mut idx);
            let load_latency = take_axis(&lats, &mut idx);
            let minor_m = take_axis(&[false, true], &mut idx);
            let collective = take_axis(cols, &mut idx);
            let dynamic_grid = take_axis(dgs, &mut idx);
            if collective > 1 && !bm.is_multiple_of(64) {
                continue;
            }
            push_sched(
                spec,
                TileSchedule {
                    bm,
                    bn,
                    bk,
                    sg,
                    split_k,
                    threads: sg * 32,
                    vec_width: 4,
                    unroll: 1,
                    stage_dtype: DType::F32,
                    smem_pad: 0,
                    swizzle_log,
                    load_latency,
                    stages,
                    collective,
                    minor_m,
                    dynamic_grid,
                    ..TileSchedule::default()
                },
                hw,
                seen,
                out,
            );
        }
    }
}

fn attn_metal(
    spec: &KernelSpec,
    dt: DType,
    hw: HardwareProfile,
    contract: PrecisionContract,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<TileSchedule>,
) {
    let can_tops =
        hw == HardwareProfile::Metal4 && matches!(dt, DType::F16 | DType::Bf16 | DType::F32);
    if can_tops {
        let rfps: &[bool] = if contract.relax_fp {
            &[false, true]
        } else {
            &[false]
        };
        let is_flash = matches!(spec.pattern, Pattern::FlashAttn { .. });
        let tiles: &[(u32, u32)] = if is_flash {
            &[(32, 32), (32, 64), (64, 32)]
        } else {
            &[(32, 32)]
        };
        let sgs: &[u32] = if is_flash { &[4, 8] } else { &[4] };
        let pdts: &[DType] = if is_flash && dt != DType::F32 {
            &[dt, DType::F32]
        } else {
            &[dt]
        };
        let total = tiles.len() * sgs.len() * pdts.len() * rfps.len();
        for raw in 0..total {
            let mut idx = raw;
            let (bm, bn) = take_axis(tiles, &mut idx);
            let sg = take_axis(sgs, &mut idx);
            let stage_dtype = take_axis(pdts, &mut idx);
            let relax_fp = take_axis(rfps, &mut idx);
            push_sched(
                spec,
                TileSchedule {
                    bm,
                    bn,
                    bk: 32,
                    sg,
                    threads: sg * 32,
                    vec_width: 2,
                    unroll: 1,
                    use_tensorops: true,
                    relax_fp,
                    stage_dtype,
                    smem_pad: 0,
                    ..TileSchedule::default()
                },
                hw,
                seen,
                out,
            );
        }
    }
    let ts: &[u32] = if matches!(spec.pattern, Pattern::FlashAttn { .. }) && can_tops {
        &[64]
    } else {
        &[64, 128, 256]
    };
    for &threads in ts {
        push_sched(
            spec,
            TileSchedule {
                bm: 32,
                bn: 32,
                bk: 32,
                sg: threads / 32,
                threads,
                vec_width: 2,
                unroll: 1,
                stage_dtype: dt,
                smem_pad: 4,
                ..TileSchedule::default()
            },
            hw,
            seen,
            out,
        );
    }
}

fn attn_cuda(
    spec: &KernelSpec,
    dt: DType,
    hw: HardwareProfile,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<TileSchedule>,
) {
    let sts = [2u32, 3, 4];
    let lats = [0u32, 2, 4];
    let cols: &[u32] = if hw == HardwareProfile::CudaSm100a {
        &[1, 2]
    } else {
        &[1]
    };
    let dgs: &[bool] = if matches!(hw, HardwareProfile::CudaSm90a | HardwareProfile::CudaSm100a) {
        &[false, true]
    } else {
        &[false]
    };
    let total =
        ATTN_CUDA.len() * ATTN_CUDA.len() * sts.len() * lats.len() * 2 * cols.len() * dgs.len();
    for raw in 0..total {
        let mut idx = raw;
        let bm = take_axis(&ATTN_CUDA, &mut idx);
        let bn = take_axis(&ATTN_CUDA, &mut idx);
        let stages = take_axis(&sts, &mut idx);
        let load_latency = take_axis(&lats, &mut idx);
        let minor_m = take_axis(&[false, true], &mut idx);
        let collective = take_axis(cols, &mut idx);
        let dynamic_grid = take_axis(dgs, &mut idx);
        if collective > 1 && bm < 64 {
            continue;
        }
        let vw = VEC_WIDTHS[ATTN_CUDA.iter().position(|&x| x == bn).unwrap_or(1)];
        push_sched(
            spec,
            TileSchedule {
                bm,
                bn,
                bk: 32,
                sg: 4,
                threads: 128,
                vec_width: vw,
                unroll: 1,
                stage_dtype: dt,
                smem_pad: 4,
                load_latency,
                stages,
                collective,
                minor_m,
                dynamic_grid,
                bwd_bm: bm,
                bwd_bn: bn,
                ..TileSchedule::default()
            },
            hw,
            seen,
            out,
        );
    }
}

fn flat_axes(
    spec: &KernelSpec,
    hw: HardwareProfile,
    vws: &[u32],
    us: &[u32],
    seen: &mut BTreeSet<String>,
    out: &mut Vec<TileSchedule>,
) {
    let total = THREADS.len() * vws.len() * us.len();
    for raw in 0..total {
        let mut idx = raw;
        let threads = take_axis(&THREADS, &mut idx);
        let vec_width = take_axis(vws, &mut idx);
        let unroll = take_axis(us, &mut idx);
        push_sched(
            spec,
            TileSchedule {
                threads,
                sg: threads / 32,
                vec_width,
                unroll,
                ..TileSchedule::default()
            },
            hw,
            seen,
            out,
        );
    }
}

fn ragged_space(
    spec: &KernelSpec,
    hw: HardwareProfile,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<TileSchedule>,
) {
    let cuda = is_cuda(hw);
    let pads = [4u32, 8];
    let sts: &[u32] = if cuda { &[1, 2, 3] } else { &[1] };
    let lats: &[u32] = if cuda { &[0, 2, 4] } else { &[0] };
    let total = RAGGED_TILES.len() * pads.len() * sts.len() * lats.len();
    for raw in 0..total {
        let mut idx = raw;
        let (bm, bn, bk, sg) = take_axis(&RAGGED_TILES, &mut idx);
        let smem_pad = take_axis(&pads, &mut idx);
        let stages = take_axis(sts, &mut idx);
        let load_latency = take_axis(lats, &mut idx);
        push_sched(
            spec,
            TileSchedule {
                bm,
                bn,
                bk,
                sg,
                threads: sg * 32,
                vec_width: 1,
                unroll: 1,
                stage_dtype: DType::F32,
                smem_pad,
                load_latency,
                stages,
                ..TileSchedule::default()
            },
            hw,
            seen,
            out,
        );
    }
}

fn other_space(
    spec: &KernelSpec,
    hw: HardwareProfile,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<TileSchedule>,
) {
    let cuda = is_cuda(hw);
    match &spec.pattern {
        Pattern::Map { .. } => {
            if !cuda && spec.schedule.hint == OpHint::CastTrans && spec.bufs.len() == 2 {
                push_sched(
                    spec,
                    TileSchedule {
                        threads: 256,
                        sg: 8,
                        ..TileSchedule::default()
                    },
                    hw,
                    seen,
                    out,
                );
            } else {
                flat_axes(
                    spec,
                    hw,
                    &VEC_WIDTHS,
                    if cuda { &UNROLLS } else { &[1] },
                    seen,
                    out,
                );
            }
        }
        Pattern::RowReduce { .. } | Pattern::AxisReduce { .. } | Pattern::CsrAccum { .. } => {
            flat_axes(
                spec,
                hw,
                if cuda { &VEC_WIDTHS } else { &[1] },
                if cuda { &UNROLLS } else { &[1] },
                seen,
                out,
            );
        }
        Pattern::RaggedGemm { .. } => ragged_space(spec, hw, seen, out),
        Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::MhcUpd { op: MhcOp::Bwd, .. } => {
            for &threads in &ROW_THREADS {
                push_sched(
                    spec,
                    TileSchedule {
                        threads,
                        sg: threads / 32,
                        ..TileSchedule::default()
                    },
                    hw,
                    seen,
                    out,
                );
            }
        }
        Pattern::Sink4 { .. } | Pattern::MhcUpd { .. } => {
            for &threads in &THREADS {
                push_sched(
                    spec,
                    TileSchedule {
                        threads,
                        sg: threads / 32,
                        ..TileSchedule::default()
                    },
                    hw,
                    seen,
                    out,
                );
            }
        }
        Pattern::SmallSpd { .. } => push_sched(
            spec,
            TileSchedule {
                bm: 32,
                bn: 32,
                bk: 32,
                sg: 4,
                threads: 128,
                ..TileSchedule::default()
            },
            hw,
            seen,
            out,
        ),
        _ => {}
    }
}

fn norm_incumbent(
    spec: &KernelSpec,
    mut sc: TileSchedule,
    hw: HardwareProfile,
    contract: PrecisionContract,
) -> TileSchedule {
    if !contract.relax_fp {
        sc.relax_fp = false;
    }
    if !is_cuda(hw) {
        sc.load_latency = 0;
        sc.stages = 1;
        sc.split_k = 1;
        if let Pattern::Gemm { .. } = &spec.pattern {
            if sc.use_tensorops {
                sc.smem_pad = 0;
            } else {
                sc.smem_pad = sc.smem_pad.max(4).next_multiple_of(4).min(8);
            }
        }
    }
    sc
}

/// Construct the deduplicated hardware-feasible schedule space
/// (`arXiv:2509.26253`) via eager constraint propagation and `legal_sched`
/// pruning.
pub fn csp_schedules(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    hw: HardwareProfile,
    contract: PrecisionContract,
) -> Vec<TileSchedule> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let inc = norm_incumbent(spec, spec.schedule, hw, contract);
    if encode_sched(spec, inc, hw, env, contract).is_some() {
        push_sched(spec, inc, hw, &mut seen, &mut out);
    }
    match &spec.pattern {
        Pattern::Gemm { .. } if is_cuda(hw) => {
            gemm_cuda(spec, env, hw, contract, &mut seen, &mut out);
        }
        Pattern::Gemm { a_buf, .. } => {
            tops_space(spec, *a_buf, contract, &mut seen, &mut out);
            simd_space(spec, &mut seen, &mut out);
        }
        Pattern::FlashAttn { q_buf, .. }
        | Pattern::BlockSparseAttn { q_buf, .. }
        | Pattern::SparseAttnPull { q_buf, .. } => {
            let dt = spec.bufs[*q_buf].dtype;
            if is_cuda(hw) {
                attn_cuda(spec, dt, hw, &mut seen, &mut out);
            } else {
                attn_metal(spec, dt, hw, contract, &mut seen, &mut out);
            }
        }
        _ => other_space(spec, hw, &mut seen, &mut out),
    }
    out
}
