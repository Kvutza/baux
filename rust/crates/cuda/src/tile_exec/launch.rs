use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use ::schedule::schedule;
use ::tileir::tileir;
use ::uop::uop;
use baux_opt::semantics::{plan, profile, target as sem_tgt};
use cuda_core::{CudaContext, CudaEvent, CudaStream, DeviceBuffer};

use super::{arena, dag, nvtx};
use crate::capture::{CudaResult, cuda_error, timing_event};
use crate::graph::CudaGraph;

/// Pre-resolved immutable CUDA device pointers and optional captured
/// [`CudaGraph`]s (full plan plus cached prefix lengths) for zero-allocation
/// single-launch [`State::run`] and [`State::run_prefix`] replay.
pub struct CudaExec {
    pub(super) graph: Option<CudaGraph>,
    pub(super) prefix_graphs: HashMap<usize, CudaGraph>,
    pub(super) steps: Vec<dag::CudaStep>,
}

fn resolve_refs(
    refs: Vec<sem_tgt::StorageRef>,
    base_p: u64,
    arena: &arena::CudaArena,
) -> CudaResult<(Vec<u64>, Vec<(u64, u64)>)> {
    let mut row = Vec::with_capacity(refs.len());
    let mut spans = Vec::with_capacity(refs.len());
    for store in refs {
        let (ptr, bytes) = match store {
            sem_tgt::StorageRef::Persistent { offset, bytes } => (
                base_p
                    .checked_add(offset)
                    .ok_or_else(|| String::from("CUDA persistent pointer overflow"))?,
                bytes,
            ),
            sem_tgt::StorageRef::Scratch { slot, bytes, .. } => (
                arena
                    .slot_ptr(slot)
                    .ok_or_else(|| format!("CUDA arena slot {slot} missing"))?,
                bytes,
            ),
        };
        row.push(ptr);
        spans.push((ptr, ptr.saturating_add(bytes.max(1))));
    }
    Ok((row, spans))
}

fn resolve_bound(
    bound: Vec<sem_tgt::BoundStep>,
    base_p: u64,
    arena: &arena::CudaArena,
) -> CudaResult<Vec<dag::CudaStep>> {
    let mut out = Vec::with_capacity(bound.len());
    for bs in bound {
        match bs {
            sem_tgt::BoundStep::Kernel { spec_idx, refs } => {
                let (ptrs, spans) = resolve_refs(refs, base_p, arena)?;
                out.push(dag::CudaStep::Kernel {
                    spec_idx,
                    ptrs,
                    spans,
                });
            }
            sem_tgt::BoundStep::Repeat { body, .. } => {
                out.push(dag::CudaStep::Repeat {
                    body: resolve_bound(body, base_p, arena)?,
                });
            }
        }
    }
    Ok(out)
}

pub(super) fn resolve_exec(
    plan: &plan::CompiledPlan,
    pmap: &sem_tgt::PersistentMap,
    arena: &arena::CudaArena,
    persistent: &DeviceBuffer<u8>,
    kernels: &[dag::CudaKernel],
) -> CudaResult<Vec<dag::CudaStep>> {
    let specs: Vec<&uop::KernelSpec> = kernels.iter().map(|k| &k.spec).collect();
    let bound = sem_tgt::resolve_plan(plan, pmap, &specs)?;
    let base_p: u64 = persistent.cu_deviceptr();
    resolve_bound(bound, base_p, arena)
}

pub(super) fn spec_masks(
    steps: &[plan::PlanStep],
    specs: &[(uop::KernelSpec, uop::TileSchedule)],
    masks: &mut [u32],
    used: &mut [bool],
) {
    for step in steps {
        match &step.op {
            plan::PlanOp::Kernel { spec_idx, dims, .. } => {
                if *spec_idx >= specs.len() {
                    continue;
                }
                let spec = &specs[*spec_idx].0;
                used[*spec_idx] = true;
                for b in &spec.bufs {
                    if let uop::Shape::Mat(_, cols) | uop::Shape::BatchedMat(_, _, cols) = b.shape {
                        match cols.resolve_in(&spec.dims, dims) {
                            Ok(v) if v > 0 => masks[*spec_idx] |= v,
                            _ => masks[*spec_idx] |= 1,
                        }
                    }
                }
                if let uop::Pattern::Gemm { m, n, k, .. } = &spec.pattern {
                    for d in [*m, *n, *k] {
                        match d.resolve_in(&spec.dims, dims) {
                            Ok(v) if v > 0 => masks[*spec_idx] |= v,
                            _ => masks[*spec_idx] |= 1,
                        }
                    }
                }
            }
            plan::PlanOp::Repeat { body, .. } => spec_masks(body, specs, masks, used),
            _ => {}
        }
    }
}

pub(super) fn sched_cands(
    spec: &uop::KernelSpec,
    sched: uop::TileSchedule,
) -> Vec<uop::TileSchedule> {
    let mut cands = vec![sched];
    if matches!(spec.pattern, uop::Pattern::Gemm { .. }) {
        let wgmma = uop::TileSchedule {
            bm: 64,
            bn: 128,
            bk: 32,
            swizzle_log: 1,
            load_latency: 2,
            ..sched
        };
        if wgmma != sched {
            cands.push(wgmma);
        }
        let base = uop::TileSchedule::default();
        if base != sched {
            cands.push(base);
        }
    } else if matches!(
        spec.pattern,
        uop::Pattern::BlockSparseAttn { .. }
            | uop::Pattern::SparseAttnPull { .. }
            | uop::Pattern::FlashAttn { .. }
    ) {
        let base = uop::TileSchedule::default();
        if base != sched {
            cands.push(base);
        }
    } else if matches!(spec.pattern, uop::Pattern::Map { .. }) {
        let small = uop::TileSchedule {
            bm: 16,
            bn: 64,
            load_latency: 0,
            ..sched
        };
        if small != sched {
            cands.push(small);
        }
    }
    cands
}

pub(super) fn emit_active(
    specs: &[(uop::KernelSpec, uop::TileSchedule)],
    masks: &[u32],
    used: &[bool],
    sm: u32,
    ver: tileir::TileIrVersion,
) -> CudaResult<Vec<(usize, uop::KernelSpec, Vec<u8>)>> {
    let mut active = Vec::new();
    for (si, (spec, sched)) in specs.iter().enumerate() {
        if !used[si] {
            continue;
        }
        let mut ks = spec.clone();
        ks.schedule = sched.keep_hint(ks.schedule.hint);
        let aligned = matches!(
            ks.pattern,
            uop::Pattern::Gemm { .. }
                | uop::Pattern::FlashAttn { .. }
                | uop::Pattern::BlockSparseAttn { .. }
                | uop::Pattern::SparseAttnPull { .. }
                | uop::Pattern::RaggedGemm { .. }
                | uop::Pattern::RowReduce { .. }
                | uop::Pattern::Sink4 { .. }
                | uop::Pattern::MhcUpd { .. }
                | uop::Pattern::Map { .. }
        );
        let div = if masks[si] != 0 && aligned {
            1u64 << masks[si].trailing_zeros().min(4)
        } else {
            1
        };
        let code = if div >= 2 {
            tileir::emit_aligned(&ks, sm, ver, div)
                .or_else(|_| tileir::emit_bytecode(&ks, sm, ver))?
        } else {
            tileir::emit_bytecode(&ks, sm, ver)?
        };
        active.push((si, ks, code));
    }
    Ok(active)
}

pub(super) fn enqueue_slice(
    stream: &CudaStream,
    steps: &[plan::PlanStep],
    kernels: &[dag::CudaKernel],
    exec: &[dag::CudaStep],
) -> CudaResult<()> {
    for (step, cs) in steps.iter().zip(exec.iter()) {
        match (&step.op, cs) {
            (
                plan::PlanOp::Kernel { dims, scalars, .. },
                dag::CudaStep::Kernel { spec_idx, ptrs, .. },
            ) => {
                let kernel = &kernels[*spec_idx];
                let (Some(module), Some(func)) = (&kernel.module, kernel.func) else {
                    return Err(format!(
                        "CUDA kernel '{}' (spec_idx={spec_idx}) was not compiled",
                        kernel.spec.name
                    ));
                };
                module.launch_func(func, stream, &kernel.spec, dims, scalars, ptrs)?;
            }
            (plan::PlanOp::Repeat { trips, body, .. }, dag::CudaStep::Repeat { body: cbody }) => {
                for _ in 0..*trips {
                    enqueue_slice(stream, body, kernels, cbody)?;
                }
            }
            _ => return Err(format!("Cuda target does not support op {:?}", step.op)),
        }
    }
    Ok(())
}

fn capture_dag(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    dag: &dag::DagPlan,
    steps: &[plan::PlanStep],
    kernels: &[dag::CudaKernel],
    exec: &[dag::CudaStep],
) -> CudaResult<CudaGraph> {
    let mut streams: Vec<Arc<CudaStream>> = Vec::with_capacity(dag.used);
    streams.push(Arc::clone(stream));
    for _ in 1..dag.used {
        streams.push(ctx.new_stream().map_err(cuda_error)?);
    }
    let start_ev = ctx.new_event(None).map_err(cuda_error)?;
    let mut step_evs: Vec<cuda_core::CudaEvent> = Vec::with_capacity(dag.ev_count);
    for _ in 0..dag.ev_count {
        step_evs.push(ctx.new_event(None).map_err(cuda_error)?);
    }
    let mut join_evs: Vec<cuda_core::CudaEvent> = Vec::with_capacity(dag.used - 1);
    for _ in 1..dag.used {
        join_evs.push(ctx.new_event(None).map_err(cuda_error)?);
    }
    CudaGraph::capture(Arc::clone(ctx), Arc::clone(stream), || {
        start_ev.record(&streams[0]).map_err(cuda_error)?;
        for s in &streams[1..] {
            s.wait(&start_ev).map_err(cuda_error)?;
        }
        for (i, (step, cs)) in steps.iter().zip(exec.iter()).enumerate() {
            let w = dag.streams[i];
            for &p in &dag.waits[i] {
                if let Some(slot) = dag.ev_slot[p] {
                    streams[w].wait(&step_evs[slot]).map_err(cuda_error)?;
                }
            }
            if let (
                plan::PlanOp::Kernel { dims, scalars, .. },
                dag::CudaStep::Kernel { spec_idx, ptrs, .. },
            ) = (&step.op, cs)
            {
                let kernel = &kernels[*spec_idx];
                let (Some(module), Some(func)) = (&kernel.module, kernel.func) else {
                    return Err(format!(
                        "CUDA kernel '{}' (spec_idx={spec_idx}) was not compiled",
                        kernel.spec.name
                    ));
                };
                module.launch_func(func, &streams[w], &kernel.spec, dims, scalars, ptrs)?;
            }
            if let Some(slot) = dag.ev_slot[i] {
                step_evs[slot].record(&streams[w]).map_err(cuda_error)?;
            }
        }
        for (s, ev) in streams[1..].iter().zip(join_evs.iter()) {
            ev.record(s).map_err(cuda_error)?;
            streams[0].wait(ev).map_err(cuda_error)?;
        }
        Ok(())
    })
}

pub(super) fn capture_slice(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    steps: &[plan::PlanStep],
    kernels: &[dag::CudaKernel],
    exec: &[dag::CudaStep],
) -> CudaResult<CudaGraph> {
    if let Some(dag) = dag::build_dag(steps, kernels, exec) {
        capture_dag(ctx, stream, &dag, steps, kernels, exec)
    } else {
        CudaGraph::capture(Arc::clone(ctx), Arc::clone(stream), || {
            enqueue_slice(stream, steps, kernels, exec)
        })
    }
}

struct SpanRec {
    name: &'static str,
    spec_idx: u32,
    flops: u64,
    min_bytes: u64,
    regs: u32,
    smem: u32,
    spills: u32,
    ev_start: CudaEvent,
    ev_end: CudaEvent,
}

fn enqueue_profiled(
    stream: &CudaStream,
    steps: &[plan::PlanStep],
    kernels: &[dag::CudaKernel],
    resolved: &[dag::CudaStep],
    recs: &mut Vec<SpanRec>,
) -> CudaResult<()> {
    for (step, cstep) in steps.iter().zip(resolved) {
        match (&step.op, cstep) {
            (
                plan::PlanOp::Kernel {
                    name,
                    dims,
                    scalars,
                    ..
                },
                dag::CudaStep::Kernel {
                    spec_idx: si,
                    ptrs: row,
                    ..
                },
            ) => {
                let kernel = &kernels[*si];
                let (Some(module), Some(func)) = (&kernel.module, kernel.func) else {
                    continue;
                };
                let _g = nvtx::range(name);
                let ev_start = timing_event(stream)?;
                module.launch_func(func, stream, &kernel.spec, dims, scalars, row)?;
                let ev_end = timing_event(stream)?;
                let work = schedule::workload(&kernel.spec, dims);
                let (flops, min_bytes) = work.map_or((0, 0), |w| (w.flops, w.min_bytes));
                recs.push(SpanRec {
                    name: *name,
                    spec_idx: *si as u32,
                    flops,
                    min_bytes,
                    regs: kernel.regs,
                    smem: kernel.smem,
                    spills: kernel.spills,
                    ev_start,
                    ev_end,
                });
            }
            (plan::PlanOp::Repeat { trips, body, .. }, dag::CudaStep::Repeat { body: cbody }) => {
                for _ in 0..*trips {
                    enqueue_profiled(stream, body, kernels, cbody, recs)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Pipelined hardware GPU profiling using async `CUevent` pairs with a single
/// `stream.synchronize()` at step end (no per-kernel host roundtrip overhead).
pub(super) fn event_profile(
    stream: &CudaStream,
    steps: &[plan::PlanStep],
    kernels: &[dag::CudaKernel],
    resolved: &[dag::CudaStep],
) -> CudaResult<profile::StepProfile> {
    let _step_g = nvtx::range("baux.profile");
    let t0_host = Instant::now();
    let origin = timing_event(stream)?;
    let mut recs = Vec::with_capacity(steps.len());
    enqueue_profiled(stream, steps, kernels, resolved, &mut recs)?;
    stream.synchronize().map_err(cuda_error)?;
    let wall_ms = t0_host.elapsed().as_secs_f64() * 1.0e3;
    let mut gpu_ms = 0.0f64;
    let mut spans = Vec::with_capacity(recs.len());
    for r in &recs {
        let start_us = f64::from(origin.elapsed_ms(&r.ev_start).map_err(cuda_error)?) * 1.0e3;
        let dur_us = f64::from(r.ev_start.elapsed_ms(&r.ev_end).map_err(cuda_error)?) * 1.0e3;
        gpu_ms += dur_us / 1.0e3;
        spans.push(profile::KernelSpan {
            name: String::from(r.name),
            spec_idx: r.spec_idx,
            stream: 0,
            start_us: start_us.max(0.0),
            dur_us: dur_us.max(0.0),
            flops: r.flops,
            min_bytes: r.min_bytes,
            regs: r.regs,
            smem: r.smem,
            spills: r.spills,
        });
    }
    Ok(profile::StepProfile {
        target: String::from("cuda"),
        wall_ms,
        gpu_ms,
        peak_gflops: 0,
        bw_gbs: 0,
        spans,
    })
}

pub(super) fn sync_profile(
    stream: &CudaStream,
    steps: &[plan::PlanStep],
    kernels: &[dag::CudaKernel],
    resolved: &[dag::CudaStep],
    eval_steps: usize,
) -> CudaResult<(f64, f64, Vec<(&'static str, usize, f64)>)> {
    let prof = event_profile(stream, steps, kernels, resolved)?;
    let mut by_name: BTreeMap<&'static str, (usize, f64)> = BTreeMap::new();
    let mut fwd_ms = 0.0f64;
    for (idx, span) in prof.spans.iter().enumerate() {
        let dt = span.dur_us / 1.0e3;
        if idx < eval_steps {
            fwd_ms += dt;
        }
        let kname = kernels[span.spec_idx as usize].spec.name;
        let entry = by_name.entry(kname).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += dt;
    }
    let mut rows: Vec<(&'static str, usize, f64)> =
        by_name.into_iter().map(|(k, (c, ms))| (k, c, ms)).collect();
    rows.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok((prof.gpu_ms, fwd_ms, rows))
}
