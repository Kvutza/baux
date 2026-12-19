use super::super::engine::{AuditStats, RejectReason};
use super::super::metal as mcompile;
use super::flat;
use ::executor::target::{self as target_m, BoundStep, Target as PlanTarget};
use ::msl::metal as metal_m;
use ::plan::plan::{CompiledPlan, PlanOp};
use ::uop::uop::KernelSpec;
use ::uop::uop::TileSchedule;
use baux::apple_gpu;
use baux::semantics::arena;
use baux::semantics::profile::StepProfile;
use metal::{
    Buffer, BufferRef, ComputePipelineState, MTLCommandBufferStatus, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::sync::Arc;

/// Single-allocation Apple Metal 4 scratch arena backed by ONE
/// `StorageModeShared` buffer laid out statically by [`arena::ArenaPlan`].
pub struct MetalArena {
    pub(crate) rt: Arc<apple_gpu::Runtime>,
    pub(crate) plan: arena::ArenaPlan,
    pub(crate) buf: Buffer,
    slot_map: HashMap<u32, (u64, u64)>,
}

impl MetalArena {
    /// Allocate ONE Metal `StorageModeShared` buffer covering `plan`
    /// (`>= arena::ARENA_ALIGN` bytes) with compute, copy, and collective lanes
    /// isolated.
    pub fn allocate(rt: Arc<apple_gpu::Runtime>, plan: arena::ArenaPlan) -> Self {
        let align = plan.align.max(arena::ARENA_ALIGN);
        let copy_base = if plan.copy_peak == 0 {
            plan.compute_peak
        } else {
            plan.compute_peak.next_multiple_of(align)
        };
        let after_copy = copy_base.saturating_add(plan.copy_peak);
        let coll_base = if plan.collective_peak == 0 {
            after_copy
        } else {
            after_copy.next_multiple_of(align)
        };
        let bytes = coll_base
            .saturating_add(plan.collective_peak)
            .max(arena::ARENA_ALIGN);
        let opts =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        let buf = rt.device.new_buffer(bytes, opts);
        let mut slot_map = HashMap::with_capacity(plan.slots.len());
        for s in &plan.slots {
            let off = match s.lane {
                arena::ArenaLane::Compute => s.offset,
                arena::ArenaLane::Copy => copy_base.saturating_add(s.offset),
                arena::ArenaLane::Collective => coll_base.saturating_add(s.offset),
            };
            slot_map.insert(s.id, (off, s.bytes));
        }
        Self {
            rt,
            plan,
            buf,
            slot_map,
        }
    }

    /// Borrow the owning Metal runtime.
    pub fn runtime(&self) -> &Arc<apple_gpu::Runtime> {
        &self.rt
    }

    /// Borrow the static [`arena::ArenaPlan`] backing this arena.
    pub fn plan(&self) -> &arena::ArenaPlan {
        &self.plan
    }

    /// Borrow the underlying single Metal buffer.
    pub fn buffer(&self) -> &BufferRef {
        &self.buf
    }

    /// Allocated byte capacity of the underlying Metal buffer.
    pub fn bytes(&self) -> u64 {
        self.buf.length()
    }

    pub(super) fn slot_info(&self, id: u32) -> Option<(u64, u64)> {
        self.slot_map.get(&id).copied()
    }

    /// Look up arena slot `id`, returning `(&buffer, byte_offset)`.
    pub fn slot(&self, id: u32) -> Option<(&BufferRef, u64)> {
        let buf: &BufferRef = &self.buf;
        self.slot_info(id).map(|(off, _)| (buf, off))
    }

    /// Zero the entire arena buffer safely via `slice_mut::<u8>`.
    pub fn zero(&self) -> Result<(), String> {
        let len = usize::try_from(self.buf.length()).map_err(|e| e.to_string())?;
        // SAFETY: Host zero-init of the whole arena while no GPU work is active.
        unsafe { apple_gpu::slice_mut::<u8>(&self.buf, len)? }.fill(0);
        Ok(())
    }

    /// Copy `data` into arena slot `id` at its aligned `f32` offset.
    pub fn write_f32(&self, id: u32, data: &[f32]) -> Result<(), String> {
        let (off, cap) = self
            .slot_info(id)
            .ok_or_else(|| format!("unknown arena slot {id}"))?;
        if !off.is_multiple_of(4) {
            return Err(format!(
                "arena slot {id} offset {off} is not 4-byte aligned"
            ));
        }
        let need = u64::try_from(data.len())
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| format!("arena slot {id} write byte size overflow"))?;
        if need > cap {
            return Err(format!(
                "arena slot {id} write {need}B exceeds slot capacity {cap}B"
            ));
        }
        if data.is_empty() {
            return Ok(());
        }
        let start = usize::try_from(off / 4).map_err(|e| e.to_string())?;
        let end = start
            .checked_add(data.len())
            .ok_or_else(|| format!("arena slot {id} element range overflow"))?;
        // SAFETY: `start..end` is bounds-checked against this slot before host copy.
        let full = unsafe { apple_gpu::slice_mut::<f32>(&self.buf, end)? };
        full[start..end].copy_from_slice(data);
        Ok(())
    }

    /// Read `count` `f32` elements out of arena slot `id`.
    pub fn read_f32(&self, id: u32, count: usize) -> Result<Vec<f32>, String> {
        let (off, cap) = self
            .slot_info(id)
            .ok_or_else(|| format!("unknown arena slot {id}"))?;
        if !off.is_multiple_of(4) {
            return Err(format!(
                "arena slot {id} offset {off} is not 4-byte aligned"
            ));
        }
        let need = u64::try_from(count)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| format!("arena slot {id} read byte size overflow"))?;
        if need > cap {
            return Err(format!(
                "arena slot {id} read {need}B exceeds slot capacity {cap}B"
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let start = usize::try_from(off / 4).map_err(|e| e.to_string())?;
        let end = start
            .checked_add(count)
            .ok_or_else(|| format!("arena slot {id} element range overflow"))?;
        let full = apple_gpu::buffer_slice::<f32>(&self.buf, end)?;
        Ok(full[start..end].to_vec())
    }
}

/// Binding source for one kernel buffer parameter inside [`exec_arena`].
#[derive(Clone, Copy)]
pub enum SlotRef<'a> {
    /// Sub-allocated slot inside the active [`MetalArena`].
    Arena(u32),
    /// External Metal buffer and byte offset (inputs, weights, persistent
    /// state).
    Ext(&'a BufferRef, u64),
}

/// Validated, spill-audited (`0 B` spills, `0` FP atomics) Metal 4 kernel.
pub struct CompiledKernel {
    pub spec: KernelSpec,
    pub pipe: ComputePipelineState,
    pub stats: AuditStats,
}

/// One step inside a single-command-buffer [`exec_arena`] dispatch chain.
pub struct ArenaStep<'a> {
    pub kernel: &'a CompiledKernel,
    pub env: &'a [(&'a str, u32)],
    pub scalars: &'a [f32],
    pub bindings: &'a [SlotRef<'a>],
    pub barrier: bool,
}

/// Validate `spec`, emit Metal 4 MSL via `emit_metal`, compile through
/// `compile_safe` (IEEE-safe `NaN`/`Inf` semantics) or `compile_audited` (when
/// `spec.schedule.relax_fp` is explicitly enabled), and enforce
/// `spill_bytes == 0 && fp_atomics == 0`.
pub fn build_kernel(
    rt: &apple_gpu::Runtime,
    spec: KernelSpec,
) -> Result<CompiledKernel, RejectReason> {
    spec.validate().map_err(RejectReason::Build)?;
    let src = metal_m::emit_metal(&spec).map_err(RejectReason::Build)?;
    let (pipe, stats) = mcompile::compile_contract(
        rt,
        &src,
        &[],
        spec.name,
        spec.name,
        apple_gpu::PipeSpec::default(),
        spec.schedule.relax_fp,
    )?;
    if stats.spill_bytes > 0 {
        return Err(RejectReason::Spill(stats.spill_bytes));
    }
    if stats.fp_atomics > 0 {
        return Err(RejectReason::Atomic(stats.fp_atomics));
    }
    Ok(CompiledKernel { spec, pipe, stats })
}

type PreparedStep<'a> = (
    &'a ComputePipelineState,
    metal_m::Launch,
    Vec<u32>,
    Vec<(&'a BufferRef, u64)>,
);

/// Encode and execute all `steps` in **ONE Metal command buffer** and **ONE
/// compute command encoder**, separating consecutive steps with in-pass buffer
/// memory barriers (`MTLBarrierScopeBuffers`) and committing/waiting once.
pub fn exec_arena(
    rt: &apple_gpu::Runtime,
    arena: &MetalArena,
    steps: &[ArenaStep<'_>],
) -> Result<(), String> {
    if steps.is_empty() {
        return Ok(());
    }
    let arena_buf: &BufferRef = &arena.buf;
    let mut prepared: Vec<PreparedStep<'_>> = Vec::with_capacity(steps.len());

    for step in steps {
        let spec = &step.kernel.spec;
        if step.bindings.len() != spec.bufs.len() {
            return Err(format!(
                "{}: {} bindings given, {} expected",
                spec.name,
                step.bindings.len(),
                spec.bufs.len()
            ));
        }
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
                            "{}: buf '{}' needs {need}B > arena slot {id} capacity {cap}B",
                            spec.name, param.name
                        ));
                    }
                    bufs.push((arena_buf, off));
                }
                SlotRef::Ext(ext, off) => {
                    if off.saturating_add(need) > ext.length() {
                        return Err(format!(
                            "{}: buf '{}' range [{off}, {}) exceeds external buffer {}B",
                            spec.name,
                            param.name,
                            off.saturating_add(need),
                            ext.length()
                        ));
                    }
                    bufs.push((ext, off));
                }
            }
        }
        prepared.push((&step.kernel.pipe, grid, words, bufs));
    }

    metal::objc::rc::autoreleasepool(|| {
        let cmd = rt.queue.new_command_buffer();
        cmd.set_label("baux.step");
        let enc = apple_gpu::concurrent_encoder(cmd);
        enc.set_label("baux.step");
        for (idx, (step, (pipe, grid, words, bufs))) in
            steps.iter().zip(prepared.iter()).enumerate()
        {
            if idx > 0 && step.barrier {
                apple_gpu::barrier_buffers(enc);
            }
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
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        if cmd.status() != MTLCommandBufferStatus::Completed {
            return Err(format!(
                "Metal arena command buffer ended with status {:?}",
                cmd.status()
            ));
        }
        Ok(())
    })
}

/// Per-kernel roofline timing entry collected by [`Metal::with_profile`].
#[derive(Clone, Debug, PartialEq)]
pub struct KernelProfile {
    pub name: String,
    pub calls: u32,
    pub gpu_ms: f64,
    pub flops: u64,
    pub min_bytes: u64,
    pub regs: u32,
    pub smem: u32,
    pub spills: u32,
}

fn exec_profiled(
    rt: &apple_gpu::Runtime,
    arena: &MetalArena,
    steps: &[ArenaStep<'_>],
) -> Result<Vec<KernelProfile>, String> {
    let arena_buf = arena.buffer();
    let mut prepared = Vec::with_capacity(steps.len());
    for step in steps {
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
                            "{}: buf '{}' needs {need}B > arena slot {id} capacity {cap}B",
                            spec.name, param.name
                        ));
                    }
                    bufs.push((arena_buf, off));
                }
                SlotRef::Ext(ext, off) => {
                    bufs.push((ext, off));
                }
            }
        }
        let work = ::schedule::schedule::workload(spec, step.env);
        prepared.push((
            spec.name,
            step.env,
            &step.kernel.pipe,
            grid,
            words,
            bufs,
            work,
            step.kernel.stats,
        ));
    }

    type ProfAgg = (u32, f64, u64, u64, u32, u32, u32);
    let mut agg: HashMap<String, ProfAgg> = HashMap::new();
    metal::objc::rc::autoreleasepool(|| {
        for (name, env, pipe, grid, words, bufs, work, stats) in &prepared {
            let cmd = rt.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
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
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            if cmd.status() != MTLCommandBufferStatus::Completed {
                return Err(format!(
                    "Metal profile command buffer ended with status {:?}",
                    cmd.status()
                ));
            }
            let ms = apple_gpu::gpu_seconds(cmd).unwrap_or(0.0) * 1.0e3;
            let (fl, mb) = work.map_or((0, 0), |w| (w.flops, w.min_bytes));
            let key = if name.starts_with("bgemm") {
                let mut dims = String::from(*name);
                for (k, v) in *env {
                    if matches!(*k, "batch" | "b" | "m" | "n" | "k") {
                        dims.push_str(&format!("_{v}"));
                    }
                }
                dims
            } else {
                String::from(*name)
            };
            let e = agg.entry(key).or_insert((0, 0.0, 0, 0, 0, 0, 0));
            e.0 += 1;
            e.1 += ms;
            e.2 = e.2.saturating_add(fl);
            e.3 = e.3.saturating_add(mb);
            e.4 = e.4.max(stats.regs);
            e.5 = e.5.max(stats.smem);
            e.6 = e.6.max(stats.spill_bytes);
        }
        Ok(())
    })?;

    let mut out: Vec<KernelProfile> = agg
        .into_iter()
        .map(
            |(name, (calls, gpu_ms, flops, min_bytes, regs, smem, spills))| KernelProfile {
                name,
                calls,
                gpu_ms,
                flops,
                min_bytes,
                regs,
                smem,
                spills,
            },
        )
        .collect();
    out.sort_by(|a, b| b.gpu_ms.total_cmp(&a.gpu_ms));
    Ok(out)
}

type BoundRow<'a> = (
    usize,
    &'a [(&'static str, u32)],
    &'a [f32],
    Vec<SlotRef<'a>>,
    bool,
);

fn push_bound<'a>(
    steps: &'a [::plan::plan::PlanStep],
    prep: &[BoundStep],
    persistent: &'a Buffer,
    out: &mut Vec<BoundRow<'a>>,
) -> Result<(), String> {
    for (step, bound) in steps.iter().zip(prep.iter()) {
        match (&step.op, bound) {
            (
                PlanOp::Kernel { dims, scalars, .. },
                BoundStep::Kernel {
                    spec_idx,
                    refs: brefs,
                },
            ) => {
                let mut refs = Vec::with_capacity(brefs.len());
                for &store in brefs {
                    match store {
                        target_m::StorageRef::Persistent { offset, .. } => {
                            refs.push(SlotRef::Ext(persistent.as_ref(), offset));
                        }
                        target_m::StorageRef::Scratch { slot, .. } => {
                            refs.push(SlotRef::Arena(slot));
                        }
                    }
                }
                out.push((
                    *spec_idx,
                    dims.as_slice(),
                    scalars.as_slice(),
                    refs,
                    step.barrier,
                ));
            }
            (PlanOp::Repeat { trips, body, .. }, BoundStep::Repeat { body: b_body, .. }) => {
                for _ in 0..*trips {
                    push_bound(body, b_body, persistent, out)?;
                }
            }
            _ => return Err(format!("Metal target does not support op {:?}", step.op)),
        }
    }
    Ok(())
}

/// Apple Metal 4 compilation and single-arena FBIP execution [`PlanTarget`].
#[derive(Clone)]
pub struct Metal {
    pub(crate) rt: Arc<apple_gpu::Runtime>,
    pub(crate) prof: Option<std::sync::mpsc::Sender<Vec<KernelProfile>>>,
}

impl Metal {
    /// Wrap an existing Apple Metal [`Runtime`].
    pub fn new(rt: Arc<apple_gpu::Runtime>) -> Self {
        Self { rt, prof: None }
    }

    /// Acquire the process-wide shared Metal 4 runtime.
    pub fn shared() -> Result<Self, String> {
        apple_gpu::Runtime::shared().map(Self::new)
    }

    /// Clone with per-kernel GPU hardware profiling enabled, returning a
    /// channel receiver delivering each execution's [`KernelProfile`] list.
    pub fn with_profile(&self) -> (Self, std::sync::mpsc::Receiver<Vec<KernelProfile>>) {
        let (tx, rx) = std::sync::mpsc::channel();
        (
            Self {
                rt: Arc::clone(&self.rt),
                prof: Some(tx),
            },
            rx,
        )
    }

    /// Borrow the underlying Metal [`Runtime`].
    pub fn runtime(&self) -> &Arc<apple_gpu::Runtime> {
        &self.rt
    }
}

impl PlanTarget for Metal {
    type Arena = MetalArena;
    type Persistent = Buffer;
    type Kernel = CompiledKernel;
    type Prepared = flat::MetalPrep;
    type Err = String;

    fn allocate_arena(&self, plan: &arena::ArenaPlan) -> Result<Self::Arena, Self::Err> {
        Ok(MetalArena::allocate(Arc::clone(&self.rt), plan.clone()))
    }

    fn allocate_persistent(&self, bytes: u64) -> Result<Self::Persistent, Self::Err> {
        let len = bytes.max(arena::ARENA_ALIGN);
        let opts =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        let buf = self.rt.device.new_buffer(len, opts);
        // SAFETY: Freshly allocated buffer with no active GPU work or aliases.
        let slice = unsafe { apple_gpu::slice_mut::<u8>(&buf, len as usize)? };
        slice.fill(0);
        Ok(buf)
    }

    fn compile_kernel(
        &self,
        spec: &KernelSpec,
        sched: TileSchedule,
    ) -> Result<Self::Kernel, Self::Err> {
        let mut tuned = spec.clone();
        tuned.schedule = sched.keep_hint(spec.schedule.hint);
        build_kernel(&self.rt, tuned).map_err(|e| format!("{e:?}"))
    }

    fn prepare_plan(
        &self,
        plan: &CompiledPlan,
        pmap: &target_m::PersistentMap,
        arena: &Self::Arena,
        persistent: &Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<Self::Prepared, Self::Err> {
        let specs: Vec<&KernelSpec> = kernels.iter().map(|k| &k.spec).collect();
        let bound = target_m::resolve_plan(plan, pmap, &specs)?;
        let mut flat = Vec::with_capacity(plan.steps.len());
        let mut prefix_end = Vec::with_capacity(plan.steps.len() + 1);
        prefix_end.push(0);
        let pers_len = persistent.length();
        for (st, bd) in plan.steps.iter().zip(bound.iter()) {
            flat::bake_flat(
                std::slice::from_ref(st),
                std::slice::from_ref(bd),
                arena,
                pers_len,
                kernels,
                &mut flat,
            )?;
            prefix_end.push(flat.len());
        }
        Ok(flat::MetalPrep {
            bound,
            flat,
            prefix_end,
        })
    }

    fn run_prefix(
        &self,
        plan: &CompiledPlan,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
        steps: usize,
    ) -> Result<(), Self::Err> {
        if steps > plan.steps.len() || steps > prep.bound.len() {
            return Err(format!(
                "Metal run_prefix steps {steps} exceeds plan len {}",
                plan.steps.len()
            ));
        }
        if let Some(tx) = &self.prof {
            let mut owned: Vec<BoundRow<'_>> = Vec::with_capacity(steps);
            push_bound(
                &plan.steps[..steps],
                &prep.bound[..steps],
                persistent,
                &mut owned,
            )?;
            let asteps: Vec<ArenaStep<'_>> = owned
                .iter()
                .map(|(idx, env, scalars, refs, barrier)| ArenaStep {
                    kernel: &kernels[*idx],
                    env,
                    scalars,
                    bindings: refs.as_slice(),
                    barrier: *barrier,
                })
                .collect();
            let prof = exec_profiled(&self.rt, arena, &asteps)?;
            let _ = tx.send(prof);
            Ok(())
        } else {
            flat::exec_flat(
                &self.rt,
                arena,
                persistent,
                kernels,
                &prep.flat[..prep.prefix_end[steps]],
            )
        }
    }

    fn profile_plan(
        &self,
        plan: &CompiledPlan,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
    ) -> Result<StepProfile, Self::Err> {
        let mut owned: Vec<BoundRow<'_>> = Vec::with_capacity(plan.steps.len());
        push_bound(&plan.steps, &prep.bound, persistent, &mut owned)?;
        let steps: Vec<(usize, ArenaStep<'_>)> = owned
            .iter()
            .map(|(idx, env, scalars, refs, barrier)| {
                (
                    *idx,
                    ArenaStep {
                        kernel: &kernels[*idx],
                        env,
                        scalars,
                        bindings: refs.as_slice(),
                        barrier: *barrier,
                    },
                )
            })
            .collect();
        super::prof::exec_spans(&self.rt, arena, &steps)
    }

    fn read_persistent(
        &self,
        persistent: &Self::Persistent,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Self::Err> {
        let start = offset as usize;
        let end = start
            .checked_add(dst.len())
            .ok_or_else(|| String::from("Metal persistent read overflow"))?;
        let src = apple_gpu::buffer_slice::<u8>(persistent, end)?;
        dst.copy_from_slice(&src[start..end]);
        Ok(())
    }

    fn write_persistent(
        &self,
        persistent: &mut Self::Persistent,
        offset: u64,
        src: &[u8],
    ) -> Result<(), Self::Err> {
        let start = offset as usize;
        let end = start
            .checked_add(src.len())
            .ok_or_else(|| String::from("Metal persistent write overflow"))?;
        // SAFETY: Caller synchronized persistent buffer before host upload.
        let dst = unsafe { apple_gpu::slice_mut::<u8>(persistent, end)? };
        dst[start..end].copy_from_slice(src);
        Ok(())
    }
}
