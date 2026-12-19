//! Per-kernel Apple Metal 4 hardware timeline capture
//! (`GPUStartTime`/`GPUEndTime`
//! + Xcode Metal System Trace labels) and profile-guided autotuning filter.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use metal::{MTLCommandBufferStatus, MTLSize};

use super::cache::{ArenaStep, MetalArena, SlotRef};
use super::metal::ManifestTuner;
use ::msl::metal as metal_m;
use ::plan::plan::{CompiledPlan, PlanOp, PlanStep};
use ::uop::uop::Pattern;
use baux::apple_gpu;
use baux::semantics::profile::{KernelSpan, StepProfile};

fn span_label(name: &str, env: &[(&str, u32)]) -> String {
    if !name.starts_with("bgemm") {
        return String::from(name);
    }
    let mut dims = String::from(name);
    for (k, v) in env {
        if matches!(*k, "batch" | "b" | "m" | "n" | "k") {
            dims.push_str(&format!("_{v}"));
        }
    }
    dims
}

/// Execute `steps` on Apple Metal 4 while recording per-kernel hardware
/// `GPUStartTime`/`GPUEndTime` spans, Xcode debug labels, and roofline work.
pub(super) fn exec_spans(
    rt: &apple_gpu::Runtime,
    arena: &MetalArena,
    steps: &[(usize, ArenaStep<'_>)],
) -> Result<StepProfile, String> {
    let arena_buf = arena.buffer();
    let mut prepped = Vec::with_capacity(steps.len());
    for (spec_idx, step) in steps {
        let spec = &step.kernel.spec;
        let grid = metal_m::launch(spec, step.env)?;
        let words = metal_m::arg_words(spec, step.env, step.scalars)?;
        let mut bufs = Vec::with_capacity(step.bindings.len());
        for (param, slot_ref) in spec.bufs.iter().zip(step.bindings.iter()) {
            let need = u64::try_from(param.shape.elems_in(&spec.dims, step.env)?)
                .map_err(|e| e.to_string())?
                .saturating_mul(u64::from(param.dtype.bytes()));
            match *slot_ref {
                SlotRef::Arena(id) => {
                    let (off, cap) = arena
                        .slot_info(id)
                        .ok_or_else(|| format!("{}: unknown arena slot {id}", spec.name))?;
                    if need > cap {
                        return Err(format!(
                            "{}: buf '{}' needs {need}B > slot {id} ({cap}B)",
                            spec.name, param.name
                        ));
                    }
                    bufs.push((arena_buf, off));
                }
                SlotRef::Ext(ext, off) => bufs.push((ext, off)),
            }
        }
        let work = ::schedule::schedule::workload(spec, step.env);
        let work = work.map_or((0, 0), |w| (w.flops, w.min_bytes));
        let stats = step.kernel.stats;
        prepped.push((
            *spec_idx as u32,
            span_label(spec.name, step.env),
            &step.kernel.pipe,
            grid,
            words,
            bufs,
            work,
            (stats.regs, stats.smem, stats.spill_bytes),
        ));
    }

    spans_events(rt, &prepped)
}

/// One fully prepared dispatch: spec index, label, pipeline, grid, uniform
/// words, bound buffers, and analytical `(FLOPs, minimum bytes)`.
type Prepped<'a> = (
    u32,
    String,
    &'a metal::ComputePipelineState,
    metal_m::Launch,
    Vec<u32>,
    Vec<(&'a metal::BufferRef, u64)>,
    (u64, u64),
    (u32, u32, u32),
);

fn encode_dispatch(
    enc: &metal::ComputeCommandEncoderRef,
    pipe: &metal::ComputePipelineState,
    grid: metal_m::Launch,
    words: &[u32],
    bufs: &[(&metal::BufferRef, u64)],
) {
    enc.set_compute_pipeline_state(pipe);
    apple_gpu::bind_buffers(enc, bufs);
    enc.set_bytes(
        bufs.len() as u64,
        (words.len() * 4) as u64,
        words.as_ptr().cast(),
    );
    enc.dispatch_thread_groups(
        MTLSize {
            width: u64::from(grid.groups[0]),
            height: u64::from(grid.groups[1]),
            depth: u64::from(grid.groups[2]),
        },
        MTLSize {
            width: u64::from(grid.threads),
            height: 1,
            depth: 1,
        },
    );
}

fn finish(
    rt: &apple_gpu::Runtime,
    spans: Vec<KernelSpan>,
    gpu_ms: f64,
    last_end: f64,
) -> StepProfile {
    let caps = apple_gpu::metal_caps(rt);
    StepProfile {
        target: String::from("metal4"),
        wall_ms: (last_end * 1.0e3).max(gpu_ms),
        gpu_ms,
        peak_gflops: caps.peak_gflops,
        bw_gbs: caps.bw_gbs,
        spans,
    }
}

/// Per-dispatch command buffers with host waits.
fn spans_events(rt: &apple_gpu::Runtime, prepped: &[Prepped<'_>]) -> Result<StepProfile, String> {
    let mut spans = Vec::with_capacity(prepped.len());
    let mut origin: Option<f64> = None;
    let mut last_end = 0.0f64;
    let mut gpu_ms = 0.0f64;
    metal::objc::rc::autoreleasepool(|| {
        for (spec_idx, label, pipe, grid, words, bufs, (flops, min_bytes), (regs, smem, spills)) in
            prepped
        {
            let cmd = rt.queue.new_command_buffer();
            cmd.set_label(label);
            let enc = cmd.new_compute_command_encoder();
            enc.set_label(label);
            encode_dispatch(enc, pipe, *grid, words, bufs);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            if cmd.status() != MTLCommandBufferStatus::Completed {
                return Err(format!("Metal profile status {:?}", cmd.status()));
            }
            let (start_us, dur_us) = match apple_gpu::gpu_interval(cmd) {
                Some((s, e)) => {
                    let base = *origin.get_or_insert(s);
                    last_end = last_end.max(e - base);
                    ((s - base).max(0.0) * 1.0e6, (e - s).max(0.0) * 1.0e6)
                }
                None => (gpu_ms * 1.0e3, 0.0),
            };
            gpu_ms += dur_us / 1.0e3;
            spans.push(KernelSpan {
                name: label.clone(),
                spec_idx: *spec_idx,
                stream: 0,
                start_us,
                dur_us,
                flops: *flops,
                min_bytes: *min_bytes,
                regs: *regs,
                smem: *smem,
                spills: *spills,
            });
        }
        Ok(())
    })?;
    Ok(finish(rt, spans, gpu_ms, last_end))
}

#[derive(Clone)]
struct Site {
    idx: usize,
    dims: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
}

fn collect_sites(steps: &[PlanStep], out: &mut Vec<Site>) {
    for step in steps {
        match &step.op {
            PlanOp::Kernel {
                spec_idx,
                dims,
                scalars,
                ..
            } => out.push(Site {
                idx: *spec_idx,
                dims: dims.clone(),
                scalars: scalars.clone(),
            }),
            PlanOp::Repeat { body, .. } => collect_sites(body, out),
            _ => {}
        }
    }
}

fn rewrite_site(
    steps: &mut [PlanStep],
    old: usize,
    dims: &[(&'static str, u32)],
    new: usize,
) -> usize {
    let mut n = 0usize;
    for step in steps {
        match &mut step.op {
            PlanOp::Kernel {
                spec_idx, dims: d, ..
            } => {
                if *spec_idx == old && d.as_slice() == dims {
                    *spec_idx = new;
                    n += 1;
                }
            }
            PlanOp::Repeat { body, .. } => n += rewrite_site(body, old, dims, new),
            _ => {}
        }
    }
    n
}

fn site_work(spec: &::uop::uop::KernelSpec, dims: &[(&'static str, u32)]) -> u64 {
    ::schedule::schedule::workload(spec, dims).map_or(0, |w| w.flops.max(w.min_bytes))
}

/// Rank eligible `specs` by analytical roofline headroom from `profile`,
/// skipping kernels under `0.5%` step share or already `>= 85%` efficient, and
/// focusing tuning on the top `max_kernels` bottlenecks (+ any spilling specs).
///
/// A symbolic kernel spec can be invoked at several concrete environments
/// (e.g. 512³ expert stacks and 256³ stacks). Selection picks the highest-cost
/// environment for each selected spec, clones the spec for that site, and
/// rewrites only that site's plan steps so other environments keep their
/// baseline schedule.
pub fn tune_profiled(
    rt: Arc<apple_gpu::Runtime>,
    plan: &mut CompiledPlan,
    specs: &mut Vec<(::uop::uop::KernelSpec, ::uop::uop::TileSchedule)>,
    manifest: &Path,
    trials: usize,
    profile: &StepProfile,
    max_kernels: usize,
) -> Result<usize, String> {
    let ranked = profile.headroom(apple_gpu::metal_caps(&rt));
    let min_ms = profile.gpu_ms * 0.005;
    let mut times: HashMap<(usize, String), f64> = HashMap::new();
    for s in &profile.spans {
        *times
            .entry((s.spec_idx as usize, s.name.clone()))
            .or_insert(0.0) += s.dur_us / 1.0e3;
    }
    let mut all = Vec::new();
    collect_sites(&plan.steps, &mut all);
    let mut selected = Vec::new();
    for h in ranked {
        if selected.len() >= max_kernels.max(1) {
            break;
        }
        let eligible = h.spills > 0 || (h.gpu_ms >= min_ms && h.eff < 0.85);
        let idx = h.spec_idx as usize;
        let Some((spec, _)) = specs.get(idx) else {
            continue;
        };
        if !eligible
            || !matches!(
                spec.pattern,
                Pattern::Map { .. }
                    | Pattern::RowReduce { .. }
                    | Pattern::AxisReduce { .. }
                    | Pattern::Gemm { .. }
                    | Pattern::RaggedGemm { .. }
                    | Pattern::FlashAttn { .. }
                    | Pattern::TopK { .. }
            )
            || selected.contains(&idx)
        {
            continue;
        }
        let mut best: Option<(&Site, (f64, u64))> = None;
        for site in all.iter().filter(|s| s.idx == idx) {
            let label = span_label(spec.name, &site.dims);
            let ms = times.get(&(idx, label.clone())).copied().unwrap_or(0.0);
            let score = (ms, site_work(spec, &site.dims));
            if best.is_none_or(|(_, b)| score > b) {
                best = Some((site, score));
            }
        }
        if let Some((site, _)) = best {
            selected.push(idx);
            let _ = site;
        }
    }
    if selected.is_empty() {
        return Ok(0);
    }
    let digest = super::metal::pipe_digest(specs);
    let mut new_idxs = Vec::with_capacity(selected.len());
    let mut items = Vec::with_capacity(selected.len());
    for idx in selected {
        let spec = specs[idx].0.clone();
        let Some(site) = all
            .iter()
            .filter(|s| s.idx == idx)
            .max_by(|a, b| {
                let sa = (
                    times
                        .get(&(idx, span_label(spec.name, &a.dims)))
                        .copied()
                        .unwrap_or(0.0),
                    site_work(&spec, &a.dims),
                );
                let sb = (
                    times
                        .get(&(idx, span_label(spec.name, &b.dims)))
                        .copied()
                        .unwrap_or(0.0),
                    site_work(&spec, &b.dims),
                );
                sa.0.total_cmp(&sb.0).then_with(|| sa.1.cmp(&sb.1))
            })
            .cloned()
        else {
            continue;
        };
        let new_idx = specs.len();
        if rewrite_site(&mut plan.steps, idx, &site.dims, new_idx) == 0 {
            continue;
        }
        specs.push((spec.clone(), spec.schedule));
        debug_assert_eq!(new_idx, specs.len() - 1);
        new_idxs.push(new_idx);
        items.push((spec, site.dims, site.scalars));
    }
    if items.is_empty() {
        return Ok(0);
    }
    let (_, locked) = ManifestTuner::new(rt)
        .with_manifest(manifest)
        .with_digest(digest)
        .with_trials(trials.max(4))
        .tune_all(items)?;
    let mut updated = 0usize;
    for (idx, win) in new_idxs.into_iter().zip(locked) {
        let prev = specs[idx].0.schedule;
        let next = win.schedule.keep_hint(prev.hint);
        specs[idx].0.schedule = next;
        if specs[idx].0.validate().is_ok() {
            specs[idx].1 = next;
            updated += 1;
        } else {
            specs[idx].0.schedule = prev;
        }
    }
    Ok(updated)
}
