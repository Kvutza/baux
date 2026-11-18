//! Single-arena FBIP Apple Metal 4 executor (`MetalArena`) and manifest-locked
//! multi-kernel BAUX autotuner (`ManifestTuner` / `IrManifestTuner`).
//!
//! Backs every intermediate tensor inside ONE `StorageModeShared` Metal buffer
//! planned by `baux::semantics::arena::ArenaPlan::solve`, dispatches chained
//! kernels inside ONE command buffer and ONE compute command encoder with
//! in-pass `MTLBarrierScopeBuffers` barriers (zero host sync), and locks tuned
//! `TileSchedule` winners across `TuRBO-ENN`, `RAASP`, and 2-objective
//! `(p50, p99)` `MORBO` using extent-free `SpecBits` + `anchor_size` keys.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use metal::{
    Buffer, BufferRef, ComputePipelineState, MTLCommandBufferStatus, MTLResourceOptions, MTLSize,
};
use ndarray::Array2;

use crate::apple_gpu::{
    PipeSpec, Runtime, Target, barrier_buffers, bind_buffers, buffer_slice, concurrent_encoder,
    gpu_seconds, slice_mut,
};
use crate::config::{InitStrategy, turbo_enn};
use crate::morbo::{MorboTRSettings, Rescalarize};
use crate::optimizer::BayesOptimizer;
use crate::optimizer_config::CandidateSampler;
use crate::semantics::arena::{ARENA_ALIGN, ArenaLane, ArenaPlan, SpecBits, ViewSpec, anchor_size};
use crate::semantics::autotune::{self as sa, ImplPool, ShapeContext};
use crate::semantics::ir::metal::{Launch, arg_words, emit_metal, launch};
use crate::semantics::ir::schedule::op_family;
use crate::semantics::ir::{Access, DType, Dim, KernelSpec, Pattern, Shape, TileSchedule};
use crate::semantics::plan::{CompiledPlan, PlanOp};
use crate::semantics::target::{
    BoundStep, PersistentMap, StorageRef, Target as PlanTarget, resolve_plan,
};
use crate::sense::Minimize;
use crate::strategy::Strategy;
use crate::trust_region::{TRLengthConfig, TrustRegionConfig};
use crate::typestate::TypedOptimizer;

use super::ab::{BenchConfig, BenchSample, compare_abba, measure_steady};
use super::cache::TuneCache;
use super::engine::{AuditStats, ContextTuner, RejectReason, Tunable};
use super::ir_metal::{IrMetalHandle, IrMetalTarget};
use super::manifest::{
    ManifestEntry, ScheduleManifest, code_digest, load_manifest, save_manifest, seed_key,
};
use super::metal::{compile_audited, compile_safe};

// =========================================================================
// Single-Allocation FBIP Metal 4 Scratch Arena
// =========================================================================

/// Single-allocation Apple Metal 4 scratch arena backed by ONE
/// `StorageModeShared` buffer laid out statically by [`ArenaPlan`].
pub struct MetalArena {
    rt: Arc<Runtime>,
    plan: ArenaPlan,
    buf: Buffer,
    copy_base: u64,
    coll_base: u64,
}

impl MetalArena {
    /// Allocate ONE Metal `StorageModeShared` buffer covering `plan`
    /// (`>= ARENA_ALIGN` bytes) with compute, copy, and collective lanes
    /// isolated.
    pub fn allocate(rt: Arc<Runtime>, plan: ArenaPlan) -> Self {
        let align = plan.align.max(ARENA_ALIGN);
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
            .max(ARENA_ALIGN);
        let opts =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeTracked;
        let buf = rt.device.new_buffer(bytes, opts);
        Self {
            rt,
            plan,
            buf,
            copy_base,
            coll_base,
        }
    }

    /// Borrow the owning Metal runtime.
    pub fn runtime(&self) -> &Arc<Runtime> {
        &self.rt
    }

    /// Borrow the static [`ArenaPlan`] backing this arena.
    pub fn plan(&self) -> &ArenaPlan {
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

    fn slot_info(&self, id: u32) -> Option<(u64, u64)> {
        let slot = self.plan.slots.iter().find(|s| s.id == id)?;
        let off = match slot.lane {
            ArenaLane::Compute => slot.offset,
            ArenaLane::Copy => self.copy_base.saturating_add(slot.offset),
            ArenaLane::Collective => self.coll_base.saturating_add(slot.offset),
        };
        Some((off, slot.bytes))
    }

    /// Look up arena slot `id`, returning `(&buffer, byte_offset)`.
    pub fn slot(&self, id: u32) -> Option<(&BufferRef, u64)> {
        let buf: &BufferRef = &self.buf;
        self.slot_info(id).map(|(off, _)| (buf, off))
    }

    /// Zero the entire arena buffer safely via `slice_mut::<u8>`.
    pub fn zero(&self) -> Result<(), String> {
        let len = usize::try_from(self.buf.length()).map_err(|e| e.to_string())?;
        slice_mut::<u8>(&self.buf, len)?.fill(0);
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
        let full = slice_mut::<f32>(&self.buf, end)?;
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
        let full = buffer_slice::<f32>(&self.buf, end)?;
        Ok(full[start..end].to_vec())
    }
}

// =========================================================================
// Single-Command-Buffer Zero-CPU-Sync Multi-Kernel Dispatch
// =========================================================================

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
pub fn build_kernel(rt: &Runtime, spec: KernelSpec) -> Result<CompiledKernel, RejectReason> {
    spec.validate().map_err(RejectReason::Build)?;
    let src = emit_metal(&spec).map_err(RejectReason::Build)?;
    let (pipe, stats) = if spec.schedule.relax_fp {
        compile_audited(rt, &src, &[], spec.name, spec.name, PipeSpec::default())?
    } else {
        compile_safe(rt, &src, &[], spec.name, spec.name, PipeSpec::default())?
    };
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
    Launch,
    Vec<u32>,
    Vec<(&'a BufferRef, u64)>,
);

/// Encode and execute all `steps` in **ONE Metal command buffer** and **ONE
/// compute command encoder**, separating consecutive steps with in-pass buffer
/// memory barriers (`MTLBarrierScopeBuffers`) and committing/waiting once.
pub fn exec_arena(rt: &Runtime, arena: &MetalArena, steps: &[ArenaStep<'_>]) -> Result<(), String> {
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
        let grid = launch(spec, step.env)?;
        let words = arg_words(spec, step.env, step.scalars)?;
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
        let enc = concurrent_encoder(cmd);
        for (idx, (step, (pipe, grid, words, bufs))) in
            steps.iter().zip(prepared.iter()).enumerate()
        {
            if idx > 0 && step.barrier {
                barrier_buffers(enc);
            }
            enc.set_compute_pipeline_state(pipe);
            bind_buffers(enc, bufs);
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

/// Tuple-slice convenience entry point delegating to [`exec_arena`].
pub fn run_chain(
    rt: &Runtime,
    arena: &MetalArena,
    steps: &[(&CompiledKernel, &[(&str, u32)], &[f32], &[SlotRef<'_>])],
) -> Result<(), String> {
    let mapped: Vec<ArenaStep<'_>> = steps
        .iter()
        .map(|&(kernel, env, scalars, bindings)| ArenaStep {
            kernel,
            env,
            scalars,
            bindings,
            barrier: true,
        })
        .collect();
    exec_arena(rt, arena, &mapped)
}

// =========================================================================
// Extent-Free Cache Keys (`SpecBits` + `anchor_size`) & Schedule Encoding
// =========================================================================

const fn arch_tag(target: Target) -> &'static str {
    match target {
        Target::G13 => "apple-g13",
        Target::G14 => "apple-g14",
        Target::G15 => "apple-g15",
        Target::G16 => "apple-g16",
        Target::Unknown => "apple-gpu",
    }
}

fn is_batch(name: &str) -> bool {
    matches!(
        name,
        "batch" | "heads" | "kv_heads" | "experts" | "experts_p1"
    )
}

fn anchor_dim(name: &str, value: u32) -> u64 {
    let lo = if is_batch(name) { 1 } else { 32 };
    anchor_size(u64::from(value), lo, 1 << 20)
}

fn buf_dims(shape: Shape, dims: &[&str], env: &[(&str, u32)]) -> Vec<u64> {
    match shape {
        Shape::Scalar => vec![1],
        Shape::Vec(n) => vec![u64::from(n.resolve_in(dims, env).unwrap_or(0))],
        Shape::Mat(m, n) => vec![
            u64::from(m.resolve_in(dims, env).unwrap_or(0)),
            u64::from(n.resolve_in(dims, env).unwrap_or(0)),
        ],
        Shape::BatchedMat(b, m, n) => vec![
            u64::from(b.resolve_in(dims, env).unwrap_or(0)),
            u64::from(m.resolve_in(dims, env).unwrap_or(0)),
            u64::from(n.resolve_in(dims, env).unwrap_or(0)),
        ],
    }
}

const fn dtype_tag(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::Bf16 => "bf16",
        DType::Fp8E4M3 => "fp8e4m3",
        DType::Fp8E5M2 => "fp8e5m2",
        DType::Fp4E2M1 => "fp4e2m1",
        DType::U32 => "u32",
        DType::I32 => "i32",
    }
}

fn parse_dtype(raw: &str) -> Result<DType, String> {
    match raw {
        "f32" => Ok(DType::F32),
        "f16" => Ok(DType::F16),
        "bf16" => Ok(DType::Bf16),
        "fp8e4m3" => Ok(DType::Fp8E4M3),
        "fp8e5m2" => Ok(DType::Fp8E5M2),
        "fp4e2m1" => Ok(DType::Fp4E2M1),
        "u32" => Ok(DType::U32),
        "i32" => Ok(DType::I32),
        other => Err(format!("unknown stage dtype '{other}'")),
    }
}

fn parse_u32(val: &str, field: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|e| format!("invalid schedule field '{field}={val}': {e}"))
}

fn parse_bool(val: &str, field: &str) -> Result<bool, String> {
    match val {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!("invalid schedule bool '{field}={val}'")),
    }
}

/// Lossless canonical string encoding for every field of [`TileSchedule`]
/// stored inside [`ManifestEntry::winner`].
pub fn encode_sched(s: TileSchedule) -> String {
    format!(
        "bm={};bn={};bk={};sg={};sk={};th={};un={};vw={};to={};rf={};dt={};pd={};sw={};ll={};gf={};st={};em={};en={};cl={};mm={};wm={};dg={};sb={};cr={};bbm={};bbn={}",
        s.bm,
        s.bn,
        s.bk,
        s.sg,
        s.split_k,
        s.threads,
        s.unroll,
        s.vec_width,
        u8::from(s.use_tensorops),
        u8::from(s.relax_fp),
        dtype_tag(s.stage_dtype),
        s.smem_pad,
        s.swizzle_log,
        s.load_latency,
        s.group_fuse,
        s.stages,
        s.epi_m,
        s.epi_n,
        s.collective,
        u8::from(s.minor_m),
        u8::from(s.wg_m),
        u8::from(s.dynamic_grid),
        u8::from(s.sched_barrier),
        s.compute_regs,
        s.bwd_bm,
        s.bwd_bn,
    )
}

/// Parse a [`TileSchedule`] previously written by [`encode_sched`] (accepting
/// both legacy 15-field and expanded 26-field Pallas/Mosaic records).
pub fn parse_sched(raw: &str) -> Result<TileSchedule, String> {
    let mut s = TileSchedule::default();
    let mut seen = 0u32;
    for part in raw.split(';') {
        let Some((k, v)) = part.split_once('=') else {
            return Err(format!("malformed schedule entry '{part}'"));
        };
        match k {
            "bm" => s.bm = parse_u32(v, k)?,
            "bn" => s.bn = parse_u32(v, k)?,
            "bk" => s.bk = parse_u32(v, k)?,
            "sg" => s.sg = parse_u32(v, k)?,
            "sk" => s.split_k = parse_u32(v, k)?,
            "th" => s.threads = parse_u32(v, k)?,
            "un" => s.unroll = parse_u32(v, k)?,
            "vw" => s.vec_width = parse_u32(v, k)?,
            "to" => s.use_tensorops = parse_bool(v, k)?,
            "rf" => s.relax_fp = parse_bool(v, k)?,
            "dt" => s.stage_dtype = parse_dtype(v)?,
            "pd" => s.smem_pad = parse_u32(v, k)?,
            "sw" => s.swizzle_log = parse_u32(v, k)?,
            "ll" => s.load_latency = parse_u32(v, k)?,
            "gf" => s.group_fuse = parse_u32(v, k)?,
            "st" => s.stages = parse_u32(v, k)?,
            "em" => s.epi_m = parse_u32(v, k)?,
            "en" => s.epi_n = parse_u32(v, k)?,
            "cl" => s.collective = parse_u32(v, k)?,
            "mm" => s.minor_m = parse_bool(v, k)?,
            "wm" => s.wg_m = parse_bool(v, k)?,
            "dg" => s.dynamic_grid = parse_bool(v, k)?,
            "sb" => s.sched_barrier = parse_bool(v, k)?,
            "cr" => s.compute_regs = parse_u32(v, k)?,
            "bbm" => s.bwd_bm = parse_u32(v, k)?,
            "bbn" => s.bwd_bn = parse_u32(v, k)?,
            _ => return Err(format!("unknown schedule key '{k}'")),
        }
        seen += 1;
    }
    if seen != 15 && seen != 26 {
        return Err(format!(
            "incomplete schedule record ({seen} not in {{15, 26}} fields)"
        ));
    }
    Ok(s)
}

/// Compute an extent-free cache key combining `spec.name`, buffer `SpecBits`
/// (unit-stride mask + power-of-2 divisibility clamped to `16`), and
/// `anchor_size`-bucketed symbolic dimensions so similar aligned shapes reuse
/// compiled binaries and locked manifests.
pub fn spec_key(spec: &KernelSpec, env: &[(&str, u32)]) -> String {
    let mut raw = Vec::with_capacity(128);
    raw.extend_from_slice(b"baux-spec-key-v1:");
    raw.extend_from_slice(spec.name.as_bytes());
    raw.push(0);
    raw.extend_from_slice(&(spec.scalars.len() as u32).to_le_bytes());
    raw.extend_from_slice(&(spec.bufs.len() as u32).to_le_bytes());
    for b in &spec.bufs {
        raw.extend_from_slice(dtype_tag(b.dtype).as_bytes());
        raw.push(0);
        let dims = buf_dims(b.shape, &spec.dims, env);
        let bits = ViewSpec::contiguous(&dims, u64::from(b.dtype.bytes()))
            .map(|v| SpecBits::from_view(&v, 4))
            .unwrap_or_default();
        raw.push(bits.stride_one_mask);
        raw.extend_from_slice(&bits.dim_div_log2);
        raw.push(bits.offset_div_log2);
    }
    for &name in &spec.dims {
        let val = Dim::Sym(name).resolve_in(&spec.dims, env).unwrap_or(0);
        let bucket = anchor_dim(name, val);
        raw.extend_from_slice(name.as_bytes());
        raw.push(b'=');
        raw.extend_from_slice(&bucket.to_le_bytes());
    }
    let hash = code_digest(&[&raw]);
    format!("{}:{}", spec.name, &hash[..16])
}

fn shape_ctx(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<ShapeContext, String> {
    let res = |d: Dim| d.resolve_in(&spec.dims, env);
    Ok(match &spec.pattern {
        Pattern::Gemm { m, n, k, batch, .. } => ShapeContext::new(
            anchor_dim("m", res(*m)?),
            anchor_dim("n", res(*n)?),
            anchor_dim("batch", res(*batch)?),
            anchor_dim("k", res(*k)?),
        ),
        Pattern::RaggedGemm {
            experts,
            tokens,
            n,
            k,
            ..
        } => ShapeContext::new(
            anchor_dim("tokens", res(*tokens)?),
            anchor_dim("n", res(*n)?),
            anchor_dim("experts", res(*experts)?),
            anchor_dim("k", res(*k)?),
        ),
        Pattern::Map { rows, cols, .. } | Pattern::RowReduce { rows, cols, .. } => {
            ShapeContext::new(
                anchor_dim("m", res(*rows)?),
                anchor_dim("n", res(*cols)?),
                1,
                1,
            )
        }
        Pattern::TopK { rows, cols, k, .. } => ShapeContext::new(
            anchor_dim("m", res(*rows)?),
            anchor_dim("n", res(*cols)?),
            1,
            anchor_dim("k", res(*k)?),
        ),
        Pattern::CsrAccum {
            slots,
            width,
            vocab,
            ..
        } => ShapeContext::new(
            anchor_dim("slots", res(*slots)?),
            anchor_dim("width", res(*width)?),
            1,
            anchor_dim("vocab", res(*vocab)?),
        ),
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            ..
        } => ShapeContext::new(
            anchor_dim("seq_q", res(*seq_q)?),
            anchor_dim("head_dim", res(*head_dim)?),
            anchor_dim("heads", res(*heads)?),
            anchor_dim("seq_kv", res(*seq_kv)?),
        ),
        Pattern::BlockSparseAttn {
            seq_q,
            heads,
            head_dim,
            block_size,
            sel_k,
            ..
        } => {
            let eff_k = res(*block_size)?.saturating_mul(res(*sel_k)?);
            ShapeContext::new(
                anchor_dim("seq_q", res(*seq_q)?),
                anchor_dim("head_dim", res(*head_dim)?),
                anchor_dim("heads", res(*heads)?),
                anchor_dim("k", eff_k),
            )
        }
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ..
        } => ShapeContext::new(
            anchor_dim("outer", res(*outer)?),
            anchor_dim("reduce", res(*reduce)?),
            anchor_dim("inner", res(*inner)?),
            0,
        ),
        Pattern::SegmentReduce { segments, lane, .. } => ShapeContext::new(
            anchor_dim("segments", res(*segments)?),
            anchor_dim("lane", res(*lane)?),
            1,
            1,
        ),
        Pattern::Scan {
            rows, steps, lane, ..
        } => ShapeContext::new(
            anchor_dim("rows", res(*rows)?),
            anchor_dim("steps", res(*steps)?),
            anchor_dim("lane", res(*lane)?),
            1,
        ),
        Pattern::SmallSpd { batch, dim, .. } => {
            let d = res(*dim)?;
            ShapeContext::new(
                anchor_dim("dim", d),
                anchor_dim("dim", d),
                anchor_dim("batch", res(*batch)?),
                0,
            )
        }
        Pattern::SparseAttnPull {
            seq_q,
            heads,
            head_dim,
            block_size,
            sel_k,
            ..
        } => {
            let eff_k = res(*block_size)?.saturating_mul(res(*sel_k)?);
            ShapeContext::new(
                anchor_dim("seq_q", res(*seq_q)?),
                anchor_dim("head_dim", res(*head_dim)?),
                anchor_dim("heads", res(*heads)?),
                anchor_dim("k", eff_k),
            )
        }
    })
}

fn spec_src(spec: &KernelSpec) -> String {
    let mut canonical = spec.clone();
    canonical.schedule = TileSchedule::default();
    emit_metal(&canonical).expect("canonical spec")
}

fn spec_digest(spec: &KernelSpec) -> String {
    let src = spec_src(spec);
    code_digest(&[b"baux-ir-metal4-v1", src.as_bytes()])
}

fn fill_f32(n: usize, seed: u64, positive: bool) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            if positive { 0.1 + 0.8 * u } else { u - 0.5 }
        })
        .collect()
}

fn synth_bufs(
    spec: &KernelSpec,
    env: &[(&str, u32)],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<u32>>), String> {
    let mut f32s = Vec::with_capacity(spec.bufs.len());
    let mut u32s = Vec::with_capacity(spec.bufs.len());
    for (idx, b) in spec.bufs.iter().enumerate() {
        let elems = b.shape.elems_in(&spec.dims, env)?;
        match b.dtype {
            DType::U32 | DType::I32 => {
                f32s.push(Vec::new());
                u32s.push(vec![0u32; elems]);
            }
            DType::F32
            | DType::F16
            | DType::Bf16
            | DType::Fp8E4M3
            | DType::Fp8E5M2
            | DType::Fp4E2M1 => {
                let data = if b.access == Access::Write {
                    vec![0.0f32; elems]
                } else {
                    let positive = matches!(b.shape, Shape::Vec(_))
                        || matches!(b.name, "w" | "quantile" | "prec_ema");
                    fill_f32(elems, 0x9e37_79b9u64.wrapping_add(idx as u64), positive)
                };
                f32s.push(data);
                u32s.push(Vec::new());
            }
        }
    }
    match &spec.pattern {
        Pattern::RaggedGemm {
            experts,
            tokens,
            off_buf,
            tok_buf,
            ..
        } => {
            let ne = experts.resolve_in(&spec.dims, env)?.max(1) as usize;
            let nt = tokens.resolve_in(&spec.dims, env)? as usize;
            let rows = Dim::Sym("rows")
                .resolve_in(&spec.dims, env)
                .unwrap_or(1)
                .max(1) as usize;
            if let Some(off) = u32s.get_mut(*off_buf) {
                for (e, slot) in off.iter_mut().enumerate().take(ne + 1) {
                    *slot = ((e * nt) / ne) as u32;
                }
            }
            if let Some(tok) = u32s.get_mut(*tok_buf) {
                for (p, slot) in tok.iter_mut().enumerate() {
                    *slot = (p % rows) as u32;
                }
            }
        }
        Pattern::CsrAccum {
            vocab,
            uniq_buf,
            off_buf,
            cnt_buf,
            rows_buf,
            ..
        } => {
            let v = vocab.resolve_in(&spec.dims, env)?.max(1) as usize;
            let toks = Dim::Sym("tokens")
                .resolve_in(&spec.dims, env)
                .unwrap_or(1)
                .max(1) as usize;
            let pairs = Dim::Sym("pairs").resolve_in(&spec.dims, env).unwrap_or(0);
            if let Some(uniq) = u32s.get_mut(*uniq_buf) {
                for (s, slot) in uniq.iter_mut().enumerate() {
                    *slot = (s % v) as u32;
                }
            }
            if let Some(off) = u32s.get_mut(*off_buf) {
                off.fill(0);
            }
            if let Some(cnt) = u32s.get_mut(*cnt_buf) {
                cnt.fill(pairs.min(1));
            }
            if let Some(rows) = u32s.get_mut(*rows_buf) {
                for (q, slot) in rows.iter_mut().enumerate() {
                    *slot = (q % toks) as u32;
                }
            }
        }
        Pattern::BlockSparseAttn {
            sel_k,
            sel_buf,
            cnt_buf,
            ..
        } => {
            let sk = sel_k.resolve_in(&spec.dims, env)?.min(1);
            if let Some(sel) = u32s.get_mut(*sel_buf) {
                sel.fill(0);
            }
            if let Some(cnt) = u32s.get_mut(*cnt_buf) {
                cnt.fill(sk);
            }
        }
        _ => {}
    }
    Ok((f32s, u32s))
}

// =========================================================================
// Locked Schedule Output & Multi-Kernel Manifest Autotuner
// =========================================================================

/// Locked, parity-verified, `0 B`-spill winning schedule for one kernel key.
#[derive(Clone, Debug, PartialEq)]
pub struct LockedSpec {
    pub key: String,
    pub schedule: TileSchedule,
    pub p50_ns: f64,
    pub p99_ns: f64,
    pub regs: u32,
    pub smem: u32,
}

/// BAUX Bayesian search algorithm driving [`ManifestTuner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchMode {
    /// TuRBO-ENN with Sobol candidate pool and latency+tail scalarized score.
    TurboEnn,
    /// TuRBO-ENN with RAASP subspace perturbation and latency+tail score.
    #[default]
    Raasp,
    /// 2-objective MORBO (`(p50_ns, p99_ns)`) with RAASP + Chebyshev
    /// rescalarization and guarded interleaved A/B/B/A promotion.
    Morbo,
}

struct SearchOut {
    schedule: TileSchedule,
    sample: BenchSample,
    stats: AuditStats,
    floor_ns: f64,
    eff: f64,
}

struct MorboBest {
    spec: TileSchedule,
    handle: IrMetalHandle,
    stats: AuditStats,
    sample: BenchSample,
}

fn roofline_pair(target: &IrMetalTarget, ctx: ShapeContext, p50_ns: f64) -> (f64, f64) {
    match target.workload(ctx) {
        Some(work) => {
            let caps = target.caps();
            (
                sa::roofline_ns(work, caps),
                sa::roofline_eff(work, caps, p50_ns),
            )
        }
        None => (0.0, 0.0),
    }
}

fn reject_ns(best: Option<&MorboBest>, reason: &RejectReason) -> [f64; 2] {
    let base = best
        .map(|b| b.sample.score)
        .filter(|v| v.is_finite())
        .unwrap_or(1.0e8)
        .max(1.0e6);
    let pen = match reason {
        RejectReason::Spill(bytes) => base * 4.0 + f64::from(*bytes) * 1.0e3,
        RejectReason::Atomic(cnt) => base * 5.0 + f64::from(*cnt) * 1.0e3,
        RejectReason::Parity(_) => base * 6.0,
        RejectReason::Build(_) => base * 8.0,
    };
    [pen, pen]
}

fn eval_morbo(
    target: &IrMetalTarget,
    spec: TileSchedule,
    action: &[f64],
    ctx: ShapeContext,
    bench: BenchConfig,
    best: &mut Option<MorboBest>,
    seen: &mut HashMap<String, [f64; 2]>,
    pool: &mut ImplPool,
) -> [f64; 2] {
    let tag = target.tag(spec);
    if let Some(&cached) = seen.get(&tag) {
        return cached;
    }
    let (handle, stats) = match target.audit(spec, ctx) {
        Ok(v) => v,
        Err(reason) => {
            let pen = reject_ns(best.as_ref(), &reason);
            seen.insert(tag, pen);
            return pen;
        }
    };
    if stats.spill_bytes > 0 {
        let pen = reject_ns(best.as_ref(), &RejectReason::Spill(stats.spill_bytes));
        seen.insert(tag, pen);
        return pen;
    }
    if stats.fp_atomics > 0 {
        let pen = reject_ns(best.as_ref(), &RejectReason::Atomic(stats.fp_atomics));
        seen.insert(tag, pen);
        return pen;
    }
    if let Err(reason) = target.verify(&handle, ctx) {
        let pen = reject_ns(best.as_ref(), &reason);
        seen.insert(tag, pen);
        return pen;
    }
    if let Some(cur) = best.as_mut() {
        if cur.spec == spec {
            let pair = [cur.sample.p50_ns, cur.sample.p99_ns];
            seen.insert(tag, pair);
            return pair;
        }
        let verdict = compare_abba(
            bench,
            || target.run(&cur.handle, ctx),
            || target.run(&handle, ctx),
        );
        cur.sample = verdict.base;
        if verdict.promoted {
            *cur = MorboBest {
                spec,
                handle,
                stats,
                sample: verdict.cand,
            };
        }
        let pair = [verdict.cand.p50_ns, verdict.cand.p99_ns];
        {
            let mut full = target.base().clone();
            full.schedule = spec;
            pool.register(
                full,
                action.to_vec(),
                &ctx,
                target.hw(),
                pair[0],
                pair[1],
                stats.regs,
                stats.smem,
                stats.spill_bytes,
                stats.fp_atomics,
            );
        }
        seen.insert(tag, pair);
        pair
    } else {
        let sample = measure_steady(bench, || target.run(&handle, ctx));
        let pair = [sample.p50_ns, sample.p99_ns];
        {
            let mut full = target.base().clone();
            full.schedule = spec;
            pool.register(
                full,
                action.to_vec(),
                &ctx,
                target.hw(),
                pair[0],
                pair[1],
                stats.regs,
                stats.smem,
                stats.spill_bytes,
                stats.fp_atomics,
            );
        }
        *best = Some(MorboBest {
            spec,
            handle,
            stats,
            sample,
        });
        seen.insert(tag, pair);
        pair
    }
}

fn tune_morbo(
    target: &IrMetalTarget,
    ctx: ShapeContext,
    trials: usize,
    bench: BenchConfig,
    roofline: f64,
    digest: &str,
    pool: &mut ImplPool,
) -> Result<SearchOut, String> {
    let dim = target.action_dim().max(1);
    let total = trials.max(4);
    let init_n = (dim + 1).clamp(3, total.min(8));
    let k0 = seed_key(target.hw(), target.family(), ctx, digest.as_bytes());
    let (draw_key, k0) = k0.step();
    let bounds = Array2::from_shape_fn((dim, 2), |(_, c)| if c == 0 { 0.0 } else { 1.0 });

    let mut opt_cfg = turbo_enn();
    opt_cfg.candidates.candidate_rv = CandidateSampler::RAASP;
    opt_cfg.noise_aware = true;
    opt_cfg.trust_region = TrustRegionConfig::Morbo(MorboTRSettings {
        num_metrics: 2,
        alpha: 0.05,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnPropose,
        noise_aware: true,
    });

    let (inner, _) = BayesOptimizer::new_strategy(
        bounds,
        opt_cfg,
        Strategy::hybrid(InitStrategy::LHD, init_n),
        draw_key.prng(),
    )
    .map_err(|e| e.to_string())?;
    let warmup = TypedOptimizer::new(inner, Minimize);
    let (mut x_init, warmup, k1) = warmup.design_step(init_n, k0).map_err(|e| e.to_string())?;
    for (row, prior) in target.priors(ctx).into_iter().enumerate() {
        if row >= x_init.nrows() {
            break;
        }
        if prior.len() == dim {
            for (j, &val) in prior.iter().enumerate() {
                x_init[[row, j]] = val;
            }
        }
    }
    // Pool-seeded design points: measured winners for this contract take
    // precedence over static priors (trace transfer warm start).
    for (row, e) in pool
        .top(target.base(), &ctx, target.hw(), init_n)
        .into_iter()
        .enumerate()
    {
        if e.action.len() == dim {
            for (j, &val) in e.action.iter().enumerate() {
                x_init[[row, j]] = val;
            }
        }
    }

    let mut seen: HashMap<String, [f64; 2]> = HashMap::new();
    let mut best: Option<MorboBest> = None;
    let mut y_init = Array2::<f64>::zeros((init_n, 2));
    for row in 0..init_n {
        let action = x_init.row(row).to_vec();
        let spec = target.decode(&action, ctx);
        let pair = eval_morbo(
            target, spec, &action, ctx, bench, &mut best, &mut seen, pool,
        );
        y_init[[row, 0]] = pair[0];
        y_init[[row, 1]] = pair[1];
    }

    let (mut opt, mut cur_key) = warmup
        .activate_ready(&x_init.view(), &y_init.view(), k1)
        .map_err(|e| e.to_string())?;
    let mut done = init_n;

    while done < total {
        if roofline.is_finite()
            && roofline > 0.0
            && let Some(cur) = best.as_ref()
        {
            let (_, eff) = roofline_pair(target, ctx, cur.sample.p50_ns);
            if eff >= roofline {
                break;
            }
        }
        let (pending, ticket, k_mid) = opt.ask_step(1, cur_key).map_err(|e| e.to_string())?;
        let action = ticket.as_array().row(0).to_vec();
        let spec = target.decode(&action, ctx);
        let pair = eval_morbo(
            target, spec, &action, ctx, bench, &mut best, &mut seen, pool,
        );
        let y =
            Array2::from_shape_vec((1, 2), vec![pair[0], pair[1]]).map_err(|e| e.to_string())?;
        let (ready, k_next) = pending
            .tell_step(ticket, &y.view(), k_mid)
            .map_err(|e| e.to_string())?;
        opt = ready;
        cur_key = k_next;
        done += 1;
    }

    let win = best.ok_or_else(|| "all MORBO autotune candidates rejected".to_string())?;
    let (floor_ns, eff) = roofline_pair(target, ctx, win.sample.p50_ns);
    Ok(SearchOut {
        schedule: win.spec,
        sample: win.sample,
        stats: win.stats,
        floor_ns,
        eff,
    })
}

fn cache_sig(spec: &KernelSpec, env: &[(&str, u32)]) -> String {
    let mut raw = Vec::with_capacity(96);
    raw.extend_from_slice(spec.name.as_bytes());
    raw.push(0);
    raw.extend_from_slice(&(spec.scalars.len() as u32).to_le_bytes());
    for b in &spec.bufs {
        raw.extend_from_slice(dtype_tag(b.dtype).as_bytes());
        raw.push(0);
        let dims = buf_dims(b.shape, &spec.dims, env);
        let bits = ViewSpec::contiguous(&dims, u64::from(b.dtype.bytes()))
            .map(|v| SpecBits::from_view(&v, 4))
            .unwrap_or_default();
        raw.push(bits.stride_one_mask);
        raw.extend_from_slice(&bits.dim_div_log2);
        raw.push(bits.offset_div_log2);
    }
    code_digest(&[&raw])
}

/// Manifest-locked multi-kernel BAUX autotuner over live Apple Metal 4.
///
/// Combines extent-free `SpecBits` + `anchor_size` cache keys,
/// `ScheduleManifest` persistence, `0 B` spill + `0` FP atomic + CPU parity
/// gates, interleaved `A/B/B/A` timing, and `TuRBO-ENN` / `RAASP` / `MORBO`
/// latency+tail optimization.
pub struct ManifestTuner {
    rt: Arc<Runtime>,
    trials: usize,
    mode: SearchMode,
    bench: BenchConfig,
    roofline: f64,
    batch_reps: usize,
    manifest: Option<PathBuf>,
    caches: HashMap<String, TuneCache>,
    pool: ImplPool,
}

/// Alias matching IR-level multi-kernel autotuner naming.
pub type IrManifestTuner = ManifestTuner;

impl ManifestTuner {
    /// Construct a manifest-locked autotuner with interleaved `A/B/B/A`
    /// (`warmup: 2, pairs: 3, iters: 4`) and `0.90` roofline early-stop.
    pub fn new(rt: Arc<Runtime>) -> Self {
        Self {
            rt,
            trials: 12,
            mode: SearchMode::Raasp,
            bench: BenchConfig {
                warmup: 2,
                pairs: 3,
                iters: 4,
                ..BenchConfig::default()
            },
            roofline: 0.90,
            batch_reps: 4,
            manifest: None,
            caches: HashMap::new(),
            pool: ImplPool::new(),
        }
    }

    #[must_use]
    pub fn with_trials(mut self, trials: usize) -> Self {
        self.trials = trials.max(4);
        self
    }

    #[must_use]
    pub fn with_mode(mut self, mode: SearchMode) -> Self {
        self.mode = mode;
        self
    }

    #[must_use]
    pub fn with_bench(mut self, bench: BenchConfig) -> Self {
        self.bench = bench;
        self
    }

    #[must_use]
    pub fn with_roofline(mut self, target_eff: f64) -> Self {
        self.roofline = target_eff;
        self
    }

    #[must_use]
    pub fn with_reps(mut self, batch_reps: usize) -> Self {
        self.batch_reps = batch_reps.max(1);
        self
    }

    #[must_use]
    pub fn with_manifest(mut self, path: impl Into<PathBuf>) -> Self {
        self.manifest = Some(path.into());
        self
    }

    fn search_one(
        mut self,
        spec: KernelSpec,
        env: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
        ctx: ShapeContext,
        digest: &str,
    ) -> Result<(Self, SearchOut), String> {
        let sig = cache_sig(&spec, &env);
        let (f32s, u32s) = synth_bufs(&spec, &env)?;
        let target = IrMetalTarget::new(spec, env, scalars, f32s, u32s, self.batch_reps)?;
        let out = match self.mode {
            SearchMode::Morbo => tune_morbo(
                &target,
                ctx,
                self.trials,
                self.bench,
                self.roofline,
                digest,
                &mut self.pool,
            )?,
            SearchMode::TurboEnn | SearchMode::Raasp => {
                let mut opt_cfg = turbo_enn();
                opt_cfg.candidates.candidate_rv = match self.mode {
                    SearchMode::TurboEnn => CandidateSampler::Sobol,
                    SearchMode::Raasp | SearchMode::Morbo => CandidateSampler::RAASP,
                };
                let cache = self.caches.remove(&sig).unwrap_or_else(TuneCache::memory);
                let tuner = ContextTuner::new(target, cache, self.bench)
                    .with_optimizer(opt_cfg, Strategy::turbo())
                    .roofline_stop(self.roofline)
                    .with_domain(digest.as_bytes());
                let (next_tuner, rep) = tuner.tune(ctx, self.trials).map_err(|e| e.to_string())?;
                self.caches.insert(sig, next_tuner.cache().clone());
                SearchOut {
                    schedule: rep.winner,
                    sample: rep.sample,
                    stats: rep.stats,
                    floor_ns: rep.floor_ns,
                    eff: rep.eff,
                }
            }
        };
        if out.stats.spill_bytes > 0 || out.stats.fp_atomics > 0 {
            return Err(format!(
                "tuned schedule violated determinism gate (spill={}B, fp_atomics={})",
                out.stats.spill_bytes, out.stats.fp_atomics
            ));
        }
        Ok((self, out))
    }

    /// Resolve a locked schedule from the manifest on `(key, code_digest)` hit
    /// or tune, verify (`0 B` spills, `0` FP atomics, CPU parity), and persist.
    #[must_use = "updated ManifestTuner carries contextual cache state"]
    pub fn tune_one(
        self,
        spec: KernelSpec,
        env: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
    ) -> Result<(Self, LockedSpec), String> {
        spec.validate()?;
        let key = spec_key(&spec, &env);
        let ctx = shape_ctx(&spec, &env)?;
        let digest = spec_digest(&spec);
        let arch = arch_tag(self.rt.info().target);

        let hit = self
            .manifest
            .as_deref()
            .and_then(|path| load_manifest(path).ok())
            .filter(|man| man.verify_lock("metal4", arch, &digest).is_ok())
            .and_then(|man| {
                let entry = man.lookup(&key, ctx)?;
                let schedule = parse_sched(&entry.winner).ok()?;
                Some(LockedSpec {
                    key: key.clone(),
                    schedule,
                    p50_ns: entry.p50_ns,
                    p99_ns: entry.p99_ns,
                    regs: entry.regs,
                    smem: entry.smem,
                })
            });
        if let Some(locked) = hit {
            return Ok((self, locked));
        }

        let family = op_family(&spec).tag().to_owned();
        let (this, out) = self.search_one(spec, env, scalars, ctx, &digest)?;
        let entry = ManifestEntry {
            op: key.clone(),
            family,
            n: ctx.n,
            d: ctx.d,
            batch: ctx.batch,
            k: ctx.k,
            winner: encode_sched(out.schedule),
            regs: out.stats.regs,
            smem: out.stats.smem,
            spill_bytes: out.stats.spill_bytes,
            fp_atomics: out.stats.fp_atomics,
            parity_err: 0.0,
            floor_ns: out.floor_ns,
            p50_ns: out.sample.p50_ns,
            p99_ns: out.sample.p99_ns,
            eff: out.eff,
        };
        if let Some(path) = &this.manifest {
            let base = load_manifest(path)
                .ok()
                .filter(|m| m.verify_lock("metal4", arch, &digest).is_ok())
                .unwrap_or_else(|| {
                    ScheduleManifest::new("metal4", &this.rt.info().name, arch, &digest)
                });
            save_manifest(path, &base.upsert(entry))?;
        }
        let locked = LockedSpec {
            key,
            schedule: out.schedule,
            p50_ns: out.sample.p50_ns,
            p99_ns: out.sample.p99_ns,
            regs: out.stats.regs,
            smem: out.stats.smem,
        };
        Ok((this, locked))
    }

    /// Tune or resolve a multi-kernel pipeline locked under ONE combined
    /// [`ScheduleManifest`] code digest.
    #[must_use = "updated ManifestTuner carries contextual cache state"]
    pub fn tune_all(
        mut self,
        specs: Vec<(KernelSpec, Vec<(&'static str, u32)>, Vec<f32>)>,
    ) -> Result<(Self, Vec<LockedSpec>), String> {
        let mut meta = Vec::with_capacity(specs.len());
        let mut sources = Vec::with_capacity(specs.len());
        for (spec, env, _) in &specs {
            spec.validate()?;
            let key = spec_key(spec, env);
            let ctx = shape_ctx(spec, env)?;
            sources.push(spec_src(spec));
            meta.push((key, ctx));
        }
        let mut parts: Vec<&[u8]> = Vec::with_capacity(sources.len() + 1);
        parts.push(b"baux-ir-metal4-pipeline-v1");
        for src in &sources {
            parts.push(src.as_bytes());
        }
        let digest = code_digest(&parts);
        let arch = arch_tag(self.rt.info().target);

        let existing = self
            .manifest
            .as_deref()
            .and_then(|p| load_manifest(p).ok())
            .filter(|m| m.verify_lock("metal4", arch, &digest).is_ok());

        if let Some(man) = &existing {
            let mut hits = Vec::with_capacity(meta.len());
            let mut all_hit = true;
            for (key, ctx) in &meta {
                if let Some(entry) = man.lookup(key, *ctx)
                    && let Ok(schedule) = parse_sched(&entry.winner)
                {
                    hits.push(LockedSpec {
                        key: key.clone(),
                        schedule,
                        p50_ns: entry.p50_ns,
                        p99_ns: entry.p99_ns,
                        regs: entry.regs,
                        smem: entry.smem,
                    });
                } else {
                    all_hit = false;
                    break;
                }
            }
            if all_hit {
                return Ok((self, hits));
            }
        }

        let mut man = existing.unwrap_or_else(|| {
            ScheduleManifest::new("metal4", &self.rt.info().name, arch, &digest)
        });
        let mut locked = Vec::with_capacity(specs.len());
        for ((spec, env, scalars), (key, ctx)) in specs.into_iter().zip(meta) {
            if let Some(entry) = man.lookup(&key, ctx)
                && let Ok(schedule) = parse_sched(&entry.winner)
            {
                locked.push(LockedSpec {
                    key,
                    schedule,
                    p50_ns: entry.p50_ns,
                    p99_ns: entry.p99_ns,
                    regs: entry.regs,
                    smem: entry.smem,
                });
                continue;
            }
            let family = op_family(&spec).tag().to_owned();
            let (next_self, out) = self.search_one(spec, env, scalars, ctx, &digest)?;
            self = next_self;
            let entry = ManifestEntry {
                op: key.clone(),
                family,
                n: ctx.n,
                d: ctx.d,
                batch: ctx.batch,
                k: ctx.k,
                winner: encode_sched(out.schedule),
                regs: out.stats.regs,
                smem: out.stats.smem,
                spill_bytes: out.stats.spill_bytes,
                fp_atomics: out.stats.fp_atomics,
                parity_err: 0.0,
                floor_ns: out.floor_ns,
                p50_ns: out.sample.p50_ns,
                p99_ns: out.sample.p99_ns,
                eff: out.eff,
            };
            man = man.upsert(entry);
            locked.push(LockedSpec {
                key,
                schedule: out.schedule,
                p50_ns: out.sample.p50_ns,
                p99_ns: out.sample.p99_ns,
                regs: out.stats.regs,
                smem: out.stats.smem,
            });
        }
        if let Some(path) = &self.manifest {
            save_manifest(path, &man)?;
        }
        Ok((self, locked))
    }
}

/// Tune `spec` at `(env, scalars)` on live Apple Metal 4 using BAUX
/// `ContextTuner` (`RAASP` + `TuRBO-ENN`, `roofline_stop(0.90)`, interleaved
/// `A/B/B/A` timing), or hit a locked `ScheduleManifest` on `(key,
/// code_digest)` without re-searching.
pub fn tune_spec(
    rt: Arc<Runtime>,
    spec: KernelSpec,
    env: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
    trials: usize,
    manifest_path: Option<&Path>,
) -> Result<LockedSpec, String> {
    let mut tuner = ManifestTuner::new(rt).with_trials(trials);
    if let Some(path) = manifest_path {
        tuner = tuner.with_manifest(path);
    }
    let (_, locked) = tuner.tune_one(spec, env, scalars)?;
    Ok(locked)
}

// =========================================================================
// Metal 4 Target (`baux::semantics::target::Target`)
// =========================================================================

/// Per-kernel roofline timing entry collected by [`Metal::with_profile`].
#[derive(Clone, Debug, PartialEq)]
pub struct KernelProfile {
    pub name: String,
    pub calls: u32,
    pub gpu_ms: f64,
    pub flops: u64,
    pub min_bytes: u64,
}

fn exec_profiled(
    rt: &Runtime,
    arena: &MetalArena,
    steps: &[ArenaStep<'_>],
) -> Result<Vec<KernelProfile>, String> {
    let arena_buf = arena.buffer();
    let mut prepared = Vec::with_capacity(steps.len());
    for step in steps {
        let spec = &step.kernel.spec;
        let grid = launch(spec, step.env)?;
        let words = arg_words(spec, step.env, step.scalars)?;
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
        let work = crate::semantics::ir::schedule::workload(spec, step.env);
        prepared.push((
            spec.name,
            step.env,
            &step.kernel.pipe,
            grid,
            words,
            bufs,
            work,
        ));
    }

    let mut agg: HashMap<String, (u32, f64, u64, u64)> = HashMap::new();
    metal::objc::rc::autoreleasepool(|| {
        for (name, env, pipe, grid, words, bufs, work) in &prepared {
            let cmd = rt.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(pipe);
            bind_buffers(enc, bufs);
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
            let ms = gpu_seconds(cmd).unwrap_or(0.0) * 1.0e3;
            let (fl, mb) = work.map_or((0, 0), |w| (w.flops, w.min_bytes));
            let key = if name.starts_with("bgemm") {
                let mut dims = String::from(*name);
                for (k, v) in *env {
                    if matches!(*k, "m" | "n" | "k") {
                        dims.push_str(&format!("_{v}"));
                    }
                }
                dims
            } else {
                String::from(*name)
            };
            let e = agg.entry(key).or_insert((0, 0.0, 0, 0));
            e.0 += 1;
            e.1 += ms;
            e.2 = e.2.saturating_add(fl);
            e.3 = e.3.saturating_add(mb);
        }
        Ok(())
    })?;

    let mut out: Vec<KernelProfile> = agg
        .into_iter()
        .map(|(name, (calls, gpu_ms, flops, min_bytes))| KernelProfile {
            name,
            calls,
            gpu_ms,
            flops,
            min_bytes,
        })
        .collect();
    out.sort_by(|a, b| b.gpu_ms.total_cmp(&a.gpu_ms));
    Ok(out)
}

/// Apple Metal 4 compilation and single-arena FBIP execution [`PlanTarget`].
#[derive(Clone)]
pub struct Metal {
    rt: Arc<Runtime>,
    prof: Option<std::sync::mpsc::Sender<Vec<KernelProfile>>>,
}

impl Metal {
    /// Wrap an existing Apple Metal [`Runtime`].
    pub fn new(rt: Arc<Runtime>) -> Self {
        Self { rt, prof: None }
    }

    /// Acquire the process-wide shared Metal 4 runtime.
    pub fn shared() -> Result<Self, String> {
        Runtime::shared().map(Self::new)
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
    pub fn runtime(&self) -> &Arc<Runtime> {
        &self.rt
    }
}

impl PlanTarget for Metal {
    type Arena = MetalArena;
    type Persistent = Buffer;
    type Kernel = CompiledKernel;
    type Prepared = Vec<BoundStep>;
    type Err = String;

    fn allocate_arena(&self, plan: &ArenaPlan) -> Result<Self::Arena, Self::Err> {
        Ok(MetalArena::allocate(Arc::clone(&self.rt), plan.clone()))
    }

    fn allocate_persistent(&self, bytes: u64) -> Result<Self::Persistent, Self::Err> {
        let len = bytes.max(ARENA_ALIGN);
        let opts =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        let buf = self.rt.device.new_buffer(len, opts);
        let slice = slice_mut::<u8>(&buf, len as usize)?;
        slice.fill(0);
        Ok(buf)
    }

    fn compile_kernel(
        &self,
        spec: &KernelSpec,
        sched: TileSchedule,
    ) -> Result<Self::Kernel, Self::Err> {
        let mut tuned = spec.clone();
        tuned.schedule = sched;
        build_kernel(&self.rt, tuned).map_err(|e| format!("{e:?}"))
    }

    fn prepare_plan(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        _arena: &Self::Arena,
        _persistent: &Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<Self::Prepared, Self::Err> {
        let specs: Vec<&KernelSpec> = kernels.iter().map(|k| &k.spec).collect();
        resolve_plan(plan, pmap, &specs)
    }

    fn run_plan(
        &self,
        plan: &CompiledPlan,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
    ) -> Result<(), Self::Err> {
        self.run_prefix(plan, arena, persistent, kernels, prep, plan.steps.len())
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
        if steps > plan.steps.len() || steps > prep.len() {
            return Err(format!(
                "Metal run_prefix steps {steps} exceeds plan len {}",
                plan.steps.len()
            ));
        }
        let mut owned: Vec<(usize, &[(&str, u32)], &[f32], Vec<SlotRef<'_>>, bool)> =
            Vec::with_capacity(steps);
        fn push_steps<'a>(
            steps: &'a [crate::semantics::plan::PlanStep],
            prep: &[BoundStep],
            persistent: &'a Buffer,
            out: &mut Vec<(
                usize,
                &'a [(&'static str, u32)],
                &'a [f32],
                Vec<SlotRef<'a>>,
                bool,
            )>,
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
                                StorageRef::Persistent { offset, .. } => {
                                    refs.push(SlotRef::Ext(persistent.as_ref(), offset));
                                }
                                StorageRef::Scratch { slot, .. } => {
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
                    (
                        PlanOp::Repeat { trips, body, .. },
                        BoundStep::Repeat { body: b_body, .. },
                    ) => {
                        for _ in 0..*trips {
                            push_steps(body, b_body, persistent, out)?;
                        }
                    }
                    _ => return Err(format!("Metal target does not support op {:?}", step.op)),
                }
            }
            Ok(())
        }
        push_steps(&plan.steps[..steps], &prep[..steps], persistent, &mut owned)?;
        let steps: Vec<ArenaStep<'_>> = owned
            .iter()
            .map(|(idx, env, scalars, refs, barrier)| ArenaStep {
                kernel: &kernels[*idx],
                env,
                scalars,
                bindings: refs.as_slice(),
                barrier: *barrier,
            })
            .collect();
        if let Some(tx) = &self.prof {
            let prof = exec_profiled(&self.rt, arena, &steps)?;
            let _ = tx.send(prof);
            Ok(())
        } else {
            exec_arena(&self.rt, arena, &steps)
        }
    }

    fn execute(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<(), Self::Err> {
        let mut prep = self.prepare_plan(plan, pmap, arena, persistent, kernels)?;
        self.run_plan(plan, arena, persistent, kernels, &mut prep)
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
        let src = buffer_slice::<u8>(persistent, end)?;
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
        let dst = slice_mut::<u8>(persistent, end)?;
        dst[start..end].copy_from_slice(src);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::arena::LiveSpan;
    use crate::semantics::ir::cpu::eval_kernel;
    use crate::semantics::ir::ops;

    struct TempGuard(PathBuf);

    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn test_vec(n: usize, seed: u64, positive: bool) -> Vec<f32> {
        fill_f32(n, seed, positive)
    }

    #[test]
    fn spec_bucket() {
        let g = ops::bgemm(false, true, false, TileSchedule::default());
        let k96 = spec_key(&g, &[("batch", 1), ("m", 96), ("n", 96), ("k", 96)]);
        let k112 = spec_key(&g, &[("batch", 1), ("m", 112), ("n", 112), ("k", 112)]);
        let k113 = spec_key(&g, &[("batch", 1), ("m", 113), ("n", 113), ("k", 113)]);
        let k64 = spec_key(&g, &[("batch", 1), ("m", 64), ("n", 64), ("k", 64)]);
        assert_eq!(k96, k112);
        assert_ne!(k112, k113);
        assert_ne!(k64, k112);
    }

    #[test]
    fn sched_roundtrip() {
        let sched = TileSchedule::metal4_tops(64, 64, 8, true);
        let raw = encode_sched(sched);
        assert_eq!(parse_sched(&raw).unwrap(), sched);
    }

    #[test]
    fn arena_chain() {
        let Ok(rt) = Runtime::shared() else { return };
        let (m, k, n) = (64usize, 64usize, 64usize);
        let ss_bytes = (m * 4) as u64;
        let mat_bytes = (m * n * 4) as u64;

        // 3-step pipeline: rms_norm -> bgemm_nn (Metal 4 matmul2d) ->
        // pinball_loss. Slot 0 (ss, step 0..0) and Slot 1 (norm_y, step 0..1)
        // close before step 2, so Slot 3 (loss, step 2..2) reuses their exact
        // bytes inside ONE MetalArena.
        let spans = [
            LiveSpan::new(0, ss_bytes, 0, 0),
            LiveSpan::new(1, mat_bytes, 0, 1),
            LiveSpan::new(2, mat_bytes, 1, 2),
            LiveSpan::new(3, mat_bytes, 2, 2),
        ];
        let plan = ArenaPlan::solve(&spans, ARENA_ALIGN);
        assert!(plan.verify(&spans));
        assert!(
            plan.total_peak() < plan.raw_bytes,
            "expected arena reuse: peak={} raw={}",
            plan.total_peak(),
            plan.raw_bytes
        );

        let arena = MetalArena::allocate(Arc::clone(&rt), plan);
        assert_eq!(arena.slot(0).unwrap().1, arena.slot(3).unwrap().1);
        let probe = [1.25f32, -2.5, 3.75, 4.0];
        arena.write_f32(0, &probe).unwrap();
        assert_eq!(arena.read_f32(0, probe.len()).unwrap(), probe);
        arena.zero().unwrap();
        assert_eq!(arena.read_f32(0, probe.len()).unwrap(), [0.0f32; 4]);

        let k_rms = build_kernel(&rt, ops::rms_norm()).unwrap();
        let k_gemm = build_kernel(
            &rt,
            ops::bgemm(
                false,
                false,
                false,
                TileSchedule::metal4_tops(32, 32, 4, false),
            ),
        )
        .unwrap();
        let k_pin = build_kernel(&rt, ops::pinball_loss()).unwrap();
        assert_eq!(k_gemm.stats.smem, 0);
        assert_eq!(k_rms.stats.spill_bytes, 0);
        assert_eq!(k_gemm.stats.spill_bytes, 0);
        assert_eq!(k_pin.stats.spill_bytes, 0);

        let x = test_vec(m * k, 101, false);
        let w = test_vec(k, 102, true);
        let rhs = test_vec(k * n, 103, false);
        let target = test_vec(m * n, 104, false);
        let quantile: Vec<f32> = (0..n).map(|i| (i as f32 + 0.5) / n as f32).collect();

        let bx = rt.buffer_with(&x);
        let bw = rt.buffer_with(&w);
        let brhs = rt.buffer_with(&rhs);
        let btgt = rt.buffer_with(&target);
        let bq = rt.buffer_with(&quantile);

        let rms_env = [("m", m as u32), ("n", k as u32)];
        let gemm_env = [
            ("batch", 1),
            ("m", m as u32),
            ("n", n as u32),
            ("k", k as u32),
        ];
        let pin_env = [("m", m as u32), ("n", n as u32)];
        let rms_scalars = [1.0f32 / (k as f32), 1.0e-5f32];
        let gemm_scalars = [1.0f32];

        let rms_bind = [
            SlotRef::Ext(&bx, 0),
            SlotRef::Ext(&bw, 0),
            SlotRef::Arena(0),
            SlotRef::Arena(1),
        ];
        let gemm_bind = [SlotRef::Arena(1), SlotRef::Ext(&brhs, 0), SlotRef::Arena(2)];
        let pin_bind = [
            SlotRef::Arena(2),
            SlotRef::Ext(&btgt, 0),
            SlotRef::Ext(&bq, 0),
            SlotRef::Arena(3),
        ];

        let no_scalars: [f32; 0] = [];
        run_chain(
            &rt,
            &arena,
            &[
                (&k_rms, &rms_env[..], &rms_scalars[..], &rms_bind[..]),
                (&k_gemm, &gemm_env[..], &gemm_scalars[..], &gemm_bind[..]),
                (&k_pin, &pin_env[..], &no_scalars[..], &pin_bind[..]),
            ],
        )
        .unwrap();

        let got = arena.read_f32(3, m * n).unwrap();

        // Sequential CPU reference via `ir::cpu::eval_kernel`.
        let empty3: [Vec<u32>; 3] = Default::default();
        let empty4: [Vec<u32>; 4] = Default::default();
        let mut cpu_rms = vec![x, w, vec![0.0; m], vec![0.0; m * k]];
        eval_kernel(&k_rms.spec, &rms_env, &rms_scalars, &mut cpu_rms, &empty4).unwrap();
        let mut cpu_gemm = vec![cpu_rms[3].clone(), rhs, vec![0.0; m * n]];
        eval_kernel(
            &k_gemm.spec,
            &gemm_env,
            &gemm_scalars,
            &mut cpu_gemm,
            &empty3,
        )
        .unwrap();
        let mut cpu_pin = vec![cpu_gemm[2].clone(), target, quantile, vec![0.0; m * n]];
        eval_kernel(&k_pin.spec, &pin_env, &[], &mut cpu_pin, &empty4).unwrap();

        let mut worst = 0.0f64;
        for (&g, &want) in got.iter().zip(&cpu_pin[3]) {
            let err = (f64::from(g) - f64::from(want)).abs() / (1.0 + f64::from(want).abs());
            assert!(err.is_finite(), "non-finite output g={g} want={want}");
            worst = worst.max(err);
        }
        assert!(worst < 1.0e-4, "arena_chain parity error {worst:.3e}");
    }

    #[test]
    fn manifest_lock() {
        let Ok(rt) = Runtime::shared() else { return };
        let spec = ops::bgemm(false, true, false, TileSchedule::default());
        let env = vec![("batch", 1), ("m", 64), ("n", 64), ("k", 64)];
        let path =
            std::env::temp_dir().join(format!("baux_plan_metal_lock_{}.json", std::process::id()));
        let _guard = TempGuard(path.clone());
        let _ = std::fs::remove_file(&path);

        let first = tune_spec(
            Arc::clone(&rt),
            spec.clone(),
            env.clone(),
            vec![1.0],
            8,
            Some(&path),
        )
        .unwrap();
        assert!(first.p50_ns.is_finite() && first.p50_ns > 0.0);
        assert!(first.p99_ns >= first.p50_ns);
        let saved = load_manifest(&path).unwrap();
        assert!(
            saved
                .entries
                .iter()
                .all(|e| e.spill_bytes == 0 && e.fp_atomics == 0)
        );

        let mut locked_spec = spec.clone();
        locked_spec.schedule = first.schedule;
        let built = build_kernel(&rt, locked_spec).unwrap();
        assert_eq!(built.stats.spill_bytes, 0);
        assert_eq!(built.stats.fp_atomics, 0);

        let t0 = std::time::Instant::now();
        let second = tune_spec(Arc::clone(&rt), spec, env, vec![1.0], 8, Some(&path)).unwrap();
        let hit_elapsed = t0.elapsed();
        assert_eq!(second.schedule, first.schedule);
        assert_eq!(second.key, first.key);
        assert!(
            hit_elapsed < std::time::Duration::from_millis(1),
            "locked manifest hit took {:?} (>= 1ms)",
            hit_elapsed
        );
    }

    #[test]
    fn metal_parity() {
        use crate::semantics::plan::{PlanBuilder, PlanStep, Sharding};
        use crate::semantics::target::{Cpu, State};

        let Ok(metal) = Metal::shared() else { return };
        let (m, k, n) = (64u32, 64u32, 64u32);
        let vx = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 4).unwrap();
        let vw = ViewSpec::contiguous(&[u64::from(k), u64::from(n)], 4).unwrap();
        let vg = ViewSpec::contiguous(&[u64::from(k)], 4).unwrap();
        let vy = ViewSpec::contiguous(&[u64::from(m), u64::from(n)], 4).unwrap();
        let vs = ViewSpec::contiguous(&[u64::from(m)], 4).unwrap();

        let (b, x_id) = PlanBuilder::new("parity_chain").persistent(
            crate::semantics::arena::BlockLayout::f32(),
            vx,
            Sharding::Replicated,
        );
        let (b, g_id) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            vg,
            Sharding::Replicated,
        );
        let (b, w_id) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            vw,
            Sharding::Replicated,
        );
        let (b, t_id) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            vy,
            Sharding::Replicated,
        );
        let (b, out0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            vy,
            Sharding::Replicated,
        );
        let (b, out1) = b.linear(out0).unwrap();
        let (b, ss_id) = b.scratch(
            crate::semantics::arena::BlockLayout::f32(),
            vs,
            ArenaLane::Compute,
        );
        let (b, xn_id) = b.scratch(
            crate::semantics::arena::BlockLayout::f32(),
            vx,
            ArenaLane::Compute,
        );
        let (b, pred_id) = b.scratch(
            crate::semantics::arena::BlockLayout::f32(),
            vy,
            ArenaLane::Compute,
        );

        let plan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "rms_norm",
                    spec_idx: 0,
                    dims: vec![("m", m), ("n", k)],
                    scalars: vec![1.0 / (k as f32), 1.0e-5],
                },
                reads: vec![x_id, g_id],
                writes: vec![ss_id, xn_id],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "bgemm_nn",
                    spec_idx: 1,
                    dims: vec![("batch", 1), ("m", m), ("n", n), ("k", k)],
                    scalars: vec![1.0],
                },
                reads: vec![xn_id, w_id],
                writes: vec![pred_id],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "huber_loss",
                    spec_idx: 2,
                    dims: vec![("m", m), ("n", n)],
                    scalars: vec![1.0],
                },
                reads: vec![pred_id, t_id],
                writes: vec![out1],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .compile()
            .unwrap();

        let def = TileSchedule::default();
        let gemm_sched = TileSchedule::metal4_tops(32, 32, 4, false);
        let specs = vec![
            (ops::rms_norm(), def),
            (ops::bgemm(false, false, false, gemm_sched), gemm_sched),
            (ops::huber_loss(), def),
        ];

        let mut cpu_state = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
        let mut metal_state = State::new(metal, plan, &specs, Vec::new()).unwrap();

        let pack =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let x_bytes = pack(&test_vec((m * k) as usize, 11, false));
        let g_bytes = pack(&test_vec(k as usize, 22, true));
        let w_bytes = pack(&test_vec((k * n) as usize, 33, false));
        let t_bytes = pack(&test_vec((m * n) as usize, 44, false));

        for (id, bytes) in [
            (x_id, &x_bytes),
            (g_id, &g_bytes),
            (w_id, &w_bytes),
            (t_id, &t_bytes),
        ] {
            cpu_state.write_val(id, bytes).unwrap();
            metal_state.write_val(id, bytes).unwrap();
        }

        let cpu_state = cpu_state.run().unwrap();
        let metal_state = metal_state.run().unwrap();
        assert_eq!(cpu_state.step(), 1);
        assert_eq!(metal_state.step(), 1);

        let nbytes = (m * n * 4) as usize;
        let mut cpu_raw = vec![0u8; nbytes];
        let mut metal_raw = vec![0u8; nbytes];
        cpu_state.read_val(out0, &mut cpu_raw).unwrap();
        metal_state.read_val(out0, &mut metal_raw).unwrap();

        let unpack = |raw: &[u8]| -> Vec<f32> {
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let mut worst = 0.0f64;
        for (a, b) in unpack(&cpu_raw).into_iter().zip(unpack(&metal_raw)) {
            let err = (f64::from(a) - f64::from(b)).abs() / (1.0 + f64::from(a).abs());
            assert!(
                err.is_finite(),
                "non-finite Metal/CPU parity: cpu={a} metal={b}"
            );
            worst = worst.max(err);
        }
        assert!(
            worst < 1.0e-4,
            "State<Metal> vs State<Cpu> parity error {worst:.3e}"
        );
    }

    #[test]
    fn boep_parity() {
        use crate::semantics::arena::BlockLayout;
        use crate::semantics::plan::{PlanBuilder, PlanStep, Sharding};
        use crate::semantics::target::{Cpu, State};

        let Ok(metal) = Metal::shared() else { return };
        let (rows, dim, cells) = (16u32, 32u32, 4u32);
        let v_rm = ViewSpec::contiguous(&[u64::from(rows), u64::from(dim)], 4).unwrap();
        let v_w = ViewSpec::contiguous(&[u64::from(dim)], 4).unwrap();
        let v_r = ViewSpec::contiguous(&[u64::from(rows)], 4).unwrap();
        let v_dd = ViewSpec::contiguous(&[u64::from(dim), u64::from(dim)], 4).unwrap();
        let v_cm = ViewSpec::contiguous(&[u64::from(cells), u64::from(dim)], 4).unwrap();

        let (b, psi_id) =
            PlanBuilder::new("boep_ops").persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
        let (b, pg0) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
        let (b, pg1) = b.linear(pg0).unwrap();

        let (b, x_id) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
        let (b, w_id) = b.persistent(BlockLayout::f32(), v_w, Sharding::Replicated);
        let (b, dx_id) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
        let (b, dm0) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
        let (b, dm1) = b.linear(dm0).unwrap();
        let (b, ss_id) = b.scratch(BlockLayout::f32(), v_r, ArenaLane::Compute);
        let (b, xn_id) = b.scratch(BlockLayout::f32(), v_rm, ArenaLane::Compute);
        let (b, dot_id) = b.scratch(BlockLayout::f32(), v_r, ArenaLane::Compute);

        let (b, s_id) = b.persistent(BlockLayout::f32(), v_dd, Sharding::Replicated);
        let (b, rl0) = b.persistent(BlockLayout::f32(), v_w, Sharding::Replicated);
        let (b, rl1) = b.linear(rl0).unwrap();
        let (b, mc0) = b.persistent(BlockLayout::f32(), v_dd, Sharding::Replicated);
        let (b, mc1) = b.linear(mc0).unwrap();

        let (b, cnt_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
        let (b, sa_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
        let (b, sb_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
        let (b, sz_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
        let (b, saa_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
        let (b, sab_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
        let (b, sbb_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
        let (b, saz_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
        let (b, sbz_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
        let (b, ia_id) = b.persistent(BlockLayout::f32(), v_w, Sharding::Replicated);
        let (b, ib_id) = b.persistent(BlockLayout::f32(), v_w, Sharding::Replicated);
        let (b, rz_id) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
        let (b, cid_id) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
        let (b, ba_id) = b.scratch(BlockLayout::f32(), v_cm, ArenaLane::Compute);
        let (b, bb_id) = b.scratch(BlockLayout::f32(), v_cm, ArenaLane::Compute);
        let (b, da0) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
        let (b, da1) = b.linear(da0).unwrap();
        let (b, db0) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
        let (b, db1) = b.linear(db0).unwrap();

        let plan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "polya_prec",
                    spec_idx: 0,
                    dims: vec![("m", rows), ("n", dim)],
                    scalars: Vec::new(),
                },
                reads: vec![psi_id],
                writes: vec![pg1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "rms_norm",
                    spec_idx: 1,
                    dims: vec![("m", rows), ("n", dim)],
                    scalars: vec![1.0 / (dim as f32), 1.0e-5],
                },
                reads: vec![x_id, w_id],
                writes: vec![ss_id, xn_id],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "rms_tangent",
                    spec_idx: 2,
                    dims: vec![("m", rows), ("n", dim)],
                    scalars: vec![1.0 / (dim as f32), 1.0e-5],
                },
                reads: vec![x_id, w_id, dx_id, ss_id],
                writes: vec![dot_id, dm1],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "spd_rownorm",
                    spec_idx: 3,
                    dims: vec![("n", dim)],
                    scalars: Vec::new(),
                },
                reads: vec![s_id],
                writes: vec![rl1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "spd_congruence",
                    spec_idx: 4,
                    dims: vec![("n", dim)],
                    scalars: vec![0.125],
                },
                reads: vec![s_id],
                writes: vec![mc1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "quantile_solve",
                    spec_idx: 5,
                    dims: vec![("m", cells), ("n", dim)],
                    scalars: vec![1.0e-5],
                },
                reads: vec![
                    cnt_id, sa_id, sb_id, sz_id, saa_id, sab_id, sbb_id, saz_id, sbz_id, ia_id,
                    ib_id,
                ],
                writes: vec![ba_id, bb_id],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "quantile_pull",
                    spec_idx: 6,
                    dims: vec![("m", rows), ("n", dim), ("cells", cells)],
                    scalars: Vec::new(),
                },
                reads: vec![rz_id, cid_id, ba_id, bb_id],
                writes: vec![da1, db1],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .compile()
            .unwrap();

        let def = TileSchedule::default();
        let specs = vec![
            (ops::polya_prec(), def),
            (ops::rms_norm(), def),
            (ops::rms_tangent(), def),
            (ops::spd_rownorm(), def),
            (ops::spd_congruence(), def),
            (ops::quantile_solve(), def),
            (ops::quantile_pull(), def),
        ];

        let mut cpu_s = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
        let mut met_s = State::new(metal, plan, &specs, Vec::new()).unwrap();

        let pack_f =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let pack_u =
            |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut psi = test_vec((rows * dim) as usize, 101, false);
        psi[0] = 0.0;
        psi[1] = 1.0e-4;
        let x = test_vec((rows * dim) as usize, 102, false);
        let w = test_vec(dim as usize, 103, true);
        let dx = test_vec((rows * dim) as usize, 104, false);
        let s_mat = test_vec((dim * dim) as usize, 105, false);

        // Exact bilinear moments for z = 2.0 * a - 3.0 * b in every (cell, ch).
        let n_cm = (cells * dim) as usize;
        let cnt = vec![10.0f32; n_cm];
        let zero_cm = vec![0.0f32; n_cm];
        let saa = vec![10.0f32; n_cm];
        let sbb = vec![10.0f32; n_cm];
        let saz = vec![20.0f32; n_cm];
        let sbz = vec![-30.0f32; n_cm];
        let ones_w = vec![1.0f32; dim as usize];
        let rz = test_vec((rows * dim) as usize, 106, false);
        let cids: Vec<u32> = (0..(rows * dim)).map(|i| i % cells).collect();

        for (id, bytes) in [
            (psi_id, pack_f(&psi)),
            (x_id, pack_f(&x)),
            (w_id, pack_f(&w)),
            (dx_id, pack_f(&dx)),
            (s_id, pack_f(&s_mat)),
            (cnt_id, pack_f(&cnt)),
            (sa_id, pack_f(&zero_cm)),
            (sb_id, pack_f(&zero_cm)),
            (sz_id, pack_f(&zero_cm)),
            (saa_id, pack_f(&saa)),
            (sab_id, pack_f(&zero_cm)),
            (sbb_id, pack_f(&sbb)),
            (saz_id, pack_f(&saz)),
            (sbz_id, pack_f(&sbz)),
            (ia_id, pack_f(&ones_w)),
            (ib_id, pack_f(&ones_w)),
            (rz_id, pack_f(&rz)),
            (cid_id, pack_u(&cids)),
        ] {
            cpu_s.write_val(id, &bytes).unwrap();
            met_s.write_val(id, &bytes).unwrap();
        }

        let cpu_s = cpu_s.run().unwrap();
        let met_s = met_s.run().unwrap();

        let check = |label: &str, id: crate::semantics::plan::ValId, len: usize| -> Vec<f32> {
            let mut cr = vec![0u8; len * 4];
            let mut mr = vec![0u8; len * 4];
            cpu_s.read_val(id, &mut cr).unwrap();
            met_s.read_val(id, &mut mr).unwrap();
            let cv: Vec<f32> = cr
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mv: Vec<f32> = mr
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut worst = 0.0f64;
            for (&a, &b) in cv.iter().zip(&mv) {
                let err = (f64::from(a) - f64::from(b)).abs() / (1.0 + f64::from(a).abs());
                assert!(err.is_finite(), "{label}: non-finite cpu={a} metal={b}");
                worst = worst.max(err);
            }
            assert!(worst < 1.0e-4, "{label} parity error {worst:.3e}");
            mv
        };

        let pg = check("polya_prec", pg0, (rows * dim) as usize);
        assert!(pg.iter().all(|&v| v > 0.0 && v <= 0.25 + 1.0e-6));
        assert!((pg[0] - 0.25).abs() < 1.0e-6);

        let _ = check("rms_tangent", dm0, (rows * dim) as usize);
        let _ = check("spd_rownorm", rl0, dim as usize);
        let mc = check("spd_congruence", mc0, (dim * dim) as usize);
        for r in 0..dim as usize {
            for c in 0..dim as usize {
                assert!(
                    (mc[r * dim as usize + c] - mc[c * dim as usize + r]).abs() < 1.0e-5,
                    "spd_congruence must preserve symmetry"
                );
            }
        }
        let da = check("quantile_pull.da", da0, (rows * dim) as usize);
        let db = check("quantile_pull.db", db0, (rows * dim) as usize);
        for i in 0..rz.len() {
            assert!((da[i] - 2.0 * rz[i]).abs() < 1.0e-3);
            assert!((db[i] - (-3.0) * rz[i]).abs() < 1.0e-3);
        }
    }

    #[test]
    fn boep_train() {
        use crate::semantics::bayes_op::{StepShape, lower_boep};
        use crate::semantics::target::{Cpu, State};

        let Ok(metal) = Metal::shared() else { return };
        let shape = StepShape {
            seq: 64,
            dim: 32,
            hidden: 32,
            vocab: 32,
        };
        let sp = lower_boep(
            shape,
            0.05,
            0.1,
            0.5,
            0.0,
            0.05,
            TileSchedule::metal4_tops(32, 32, 4, false),
        )
        .unwrap();
        assert!(
            sp.plan.scratch_bytes() < sp.plan.arena.raw_bytes,
            "expected TLSF scratch reuse in BO-EP plan: peak={} raw={}",
            sp.plan.scratch_bytes(),
            sp.plan.arena.raw_bytes
        );

        let mut cpu_s = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new()).unwrap();
        let mut met_s = State::new(metal, sp.plan, &sp.specs, Vec::new()).unwrap();

        let pack_f =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let pack_u =
            |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let x = test_vec((shape.seq * shape.dim) as usize, 201, false);
        let labels: Vec<u32> = (0..shape.seq).map(|i| (i * 7 + 3) % shape.vocab).collect();
        let norm_w = vec![1.0f32; shape.dim as usize];
        let w1: Vec<f32> = test_vec((shape.dim * shape.hidden) as usize, 202, false)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let w2: Vec<f32> = test_vec((shape.hidden * shape.vocab) as usize, 203, false)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let mut eye = vec![0.0f32; (shape.vocab * shape.vocab) as usize];
        for i in 0..shape.vocab as usize {
            eye[i * shape.vocab as usize + i] = 1.0;
        }

        for (id, bytes) in [
            (sp.slots.x, pack_f(&x)),
            (sp.slots.labels, pack_u(&labels)),
            (sp.slots.norm_w, pack_f(&norm_w)),
            (sp.slots.w_in, pack_f(&w1)),
            (sp.slots.w_out, pack_f(&w2)),
            (sp.slots.whitener.unwrap(), pack_f(&eye)),
        ] {
            cpu_s.write_val(id, &bytes).unwrap();
            met_s.write_val(id, &bytes).unwrap();
        }

        let read_mean = |raw: &[u8]| -> f64 {
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            vals.iter().map(|&v| f64::from(v)).sum::<f64>() / (vals.len() as f64)
        };
        let mut cpu_losses = Vec::new();
        let mut met_losses = Vec::new();
        for _ in 0..10 {
            cpu_s = cpu_s.run().unwrap();
            met_s = met_s.run().unwrap();
            let mut cr = vec![0u8; (shape.seq * 4) as usize];
            let mut mr = vec![0u8; (shape.seq * 4) as usize];
            cpu_s.read_val(sp.slots.nll, &mut cr).unwrap();
            met_s.read_val(sp.slots.nll, &mut mr).unwrap();
            let cl = read_mean(&cr);
            let ml = read_mean(&mr);
            assert!(cl.is_finite() && ml.is_finite());
            assert!(
                (cl - ml).abs() / (1.0 + cl.abs()) < 1.0e-3,
                "BO-EP step {} parity mismatch: cpu={cl:.6} metal={ml:.6}",
                cpu_s.step()
            );
            cpu_losses.push(cl);
            met_losses.push(ml);
        }
        assert!(
            met_losses[9] < met_losses[0] - 0.1,
            "expected strict BO-EP loss descent: start={:.4} end={:.4}",
            met_losses[0],
            met_losses[9]
        );
    }

    #[test]
    fn muon_train() {
        use crate::semantics::bayes_op::{StepShape, lower_muon};
        use crate::semantics::target::{Cpu, State};

        let Ok(metal) = Metal::shared() else { return };
        let shape = StepShape {
            seq: 64,
            dim: 32,
            hidden: 32,
            vocab: 32,
        };
        let sp = lower_muon(
            shape,
            0.05,
            0.9,
            0.0,
            TileSchedule::metal4_tops(32, 32, 4, false),
        )
        .unwrap();
        assert!(
            sp.plan.scratch_bytes() < sp.plan.arena.raw_bytes,
            "expected TLSF scratch reuse in Muon plan: peak={} raw={}",
            sp.plan.scratch_bytes(),
            sp.plan.arena.raw_bytes
        );

        let mut cpu_s = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new()).unwrap();
        let mut met_s = State::new(metal, sp.plan, &sp.specs, Vec::new()).unwrap();

        let pack_f =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let pack_u =
            |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let x = test_vec((shape.seq * shape.dim) as usize, 301, false);
        let labels: Vec<u32> = (0..shape.seq).map(|i| (i * 5 + 1) % shape.vocab).collect();
        let norm_w = vec![1.0f32; shape.dim as usize];
        let w1: Vec<f32> = test_vec((shape.dim * shape.hidden) as usize, 302, false)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let w2: Vec<f32> = test_vec((shape.hidden * shape.vocab) as usize, 303, false)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();

        for (id, bytes) in [
            (sp.slots.x, pack_f(&x)),
            (sp.slots.labels, pack_u(&labels)),
            (sp.slots.norm_w, pack_f(&norm_w)),
            (sp.slots.w_in, pack_f(&w1)),
            (sp.slots.w_out, pack_f(&w2)),
        ] {
            cpu_s.write_val(id, &bytes).unwrap();
            met_s.write_val(id, &bytes).unwrap();
        }

        let read_mean = |raw: &[u8]| -> f64 {
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            vals.iter().map(|&v| f64::from(v)).sum::<f64>() / (vals.len() as f64)
        };
        let mut met_losses = Vec::new();
        for _ in 0..10 {
            cpu_s = cpu_s.run().unwrap();
            met_s = met_s.run().unwrap();
            let mut cr = vec![0u8; (shape.seq * 4) as usize];
            let mut mr = vec![0u8; (shape.seq * 4) as usize];
            cpu_s.read_val(sp.slots.nll, &mut cr).unwrap();
            met_s.read_val(sp.slots.nll, &mut mr).unwrap();
            let cl = read_mean(&cr);
            let ml = read_mean(&mr);
            let rel = (cl - ml).abs() / (1.0 + cl.abs());
            assert!(cl.is_finite() && ml.is_finite());
            assert!(
                rel < 1.0e-4,
                "Muon step {} parity mismatch: cpu={cl:.6} metal={ml:.6} rel={rel:.3e}",
                cpu_s.step()
            );
            met_losses.push(ml);
        }
        assert!(
            met_losses[9] < met_losses[0] - 0.1,
            "expected strict Muon loss descent: start={:.4} end={:.4}",
            met_losses[0],
            met_losses[9]
        );
    }

    #[test]
    fn train_metal() {
        use crate::semantics::bayes_op::{
            GraphSpec, OptMode, PullMode, TrainCfg, lower_eval, lower_train,
        };
        use crate::semantics::target::{Cpu, State};

        let Ok(metal) = Metal::shared() else { return };
        let g = GraphSpec::dense_transformer(32, 2, 4, 2, 64, 48);
        let seq = 32u32;
        let tokens: Vec<u32> = (0..seq).map(|i| (i * 5 + 1) % 48).collect();
        let labels: Vec<u32> = (0..seq).map(|i| (i * 5 + 2) % 48).collect();
        let gsched = TileSchedule::metal4_tops(32, 32, 4, false);
        for (mode, pull, mona, lr, tied_cap, ada_ns) in [
            (
                OptMode::MndPolar,
                PullMode::Expect,
                Some(0.8),
                0.04,
                0.0,
                false,
            ),
            (OptMode::MndDiag, PullMode::Expect, None, 0.025, 0.0, false),
            (OptMode::Polar, PullMode::Kacz, None, 0.04, 0.0, false),
            (OptMode::KronPolar, PullMode::Expect, None, 0.04, 0.0, false),
            (OptMode::KronDiag, PullMode::Expect, None, 0.025, 0.0, false),
            (
                OptMode::NewtonPolar,
                PullMode::Expect,
                None,
                0.04,
                3.0,
                true,
            ),
        ] {
            let mut cfg = TrainCfg::for_seq(seq, mode);
            cfg.pull = pull;
            cfg.mona_beta = mona;
            cfg.kacz_rows = 16;
            cfg.kacz_iters = 2;
            cfg.kron_rank = 16;
            cfg.tied_cap = tied_cap;
            cfg.ada_ns = ada_ns;
            let tp = lower_train(&g, cfg, gsched).expect("lower_train");
            let mut cs = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).expect("cpu");
            let mut ms =
                State::new(metal.clone(), tp.plan.clone(), &tp.specs, Vec::new()).expect("metal");
            tp.init_state(&mut cs, 42, 0.0, 0.0).expect("cinit");
            tp.init_state(&mut ms, 42, 0.0, 0.0).expect("minit");
            tp.write_batch(&mut cs, &tokens, &labels).unwrap();
            tp.write_batch(&mut ms, &tokens, &labels).unwrap();
            // 2 cold-start Kaczmarz steps with lr=0.
            for w in 0..2u64 {
                tp.rotate_kacz(&mut cs, w).unwrap();
                tp.rotate_kacz(&mut ms, w).unwrap();
                cs = cs.run().unwrap();
                ms = ms.run().unwrap();
            }
            let c0: f32 = cs
                .read_f32(tp.slots.nll, seq as usize)
                .unwrap()
                .iter()
                .sum::<f32>()
                / (seq as f32);
            let m0: f32 = ms
                .read_f32(tp.slots.nll, seq as usize)
                .unwrap()
                .iter()
                .sum::<f32>()
                / (seq as f32);
            assert!(
                (c0 - m0).abs() < 5.0e-3,
                "init {mode:?}: cpu={c0} metal={m0}"
            );
            tp.set_lr(&mut cs, lr, 0.12, 1.0).unwrap();
            tp.set_lr(&mut ms, lr, 0.12, 1.0).unwrap();
            let mut m_end = m0;
            for s in 0..6u64 {
                tp.rotate_kacz(&mut cs, s + 2).unwrap();
                tp.rotate_kacz(&mut ms, s + 2).unwrap();
                cs = cs.run().unwrap();
                ms = ms.run().unwrap();
                let cl: f32 = cs
                    .read_f32(tp.slots.nll, seq as usize)
                    .unwrap()
                    .iter()
                    .sum::<f32>()
                    / (seq as f32);
                let ml: f32 = ms
                    .read_f32(tp.slots.nll, seq as usize)
                    .unwrap()
                    .iter()
                    .sum::<f32>()
                    / (seq as f32);
                let rel = (cl - ml).abs() / (1.0 + cl.abs());
                assert!(cl.is_finite() && ml.is_finite());
                assert!(
                    rel < 5.0e-2,
                    "mode={mode:?} step={s} cpu={cl:.5} metal={ml:.5} rel={rel:.3e}"
                );
                m_end = ml;
            }
            assert!(
                m_end < m0 - 0.1,
                "mode={mode:?} metal expected drop: m0={m0:.4} m_end={m_end:.4}"
            );
            eprintln!(
                "train_metal {mode:?} pull={pull:?} mona={mona:?}: {m0:.4} -> {m_end:.4} steps={} fused={} barriers={} cut={} scratch={}B",
                tp.plan.steps.len(),
                tp.fused_pairs,
                tp.plan.barrier_count(),
                tp.barriers_cut,
                tp.plan.scratch_bytes()
            );
        }
        // Verify pre-commit ctrl_guard spike skip leaves weights AND all
        // persistent optimizer/dual states bit-identical, and `eval_loss`
        // mutates zero persistent state.
        let mut gcfg = TrainCfg::for_seq(seq, OptMode::MndDiag);
        gcfg.mona_beta = Some(0.8);
        gcfg.kacz_rows = 16;
        gcfg.kacz_iters = 1;
        gcfg.guard_spike = 1.05;
        let tp = lower_train(&g, gcfg, gsched).unwrap();
        let mut ms = State::new(metal.clone(), tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
        tp.init_state(&mut ms, 99, 0.05, 0.1).unwrap();
        tp.write_batch(&mut ms, &tokens, &labels).unwrap();
        // Pretend EMA is artificially tiny (0.5) and already warmed (acc=1.0).
        ms.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
        ms.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
        let w_slot = tp.slots.linears[0];
        let w_len = (w_slot.in_dim * w_slot.out_dim) as usize;
        let w_before = ms.read_f32(w_slot.w, w_len).unwrap();
        let mom_before = ms.read_f32(w_slot.mom, w_len).unwrap();
        let kz_before = ms.read_f32(w_slot.kacz, w_len).unwrap();
        let rv_before = ms
            .read_f32(w_slot.row_v.unwrap(), w_slot.in_dim as usize)
            .unwrap();
        let cv_before = ms
            .read_f32(w_slot.col_v.unwrap(), w_slot.out_dim as usize)
            .unwrap();
        let mona_before = ms.read_f32(w_slot.mona.unwrap(), w_len).unwrap();
        let ep_before = ms.read_f32(tp.slots.emb_prec, tp.width as usize).unwrap();
        ms = ms.run().unwrap();
        let gs = ms.read_f32(tp.slots.g_scale, 1).unwrap()[0];
        let bk = ms.read_f32(tp.slots.g_bk, 1).unwrap()[0];
        assert_eq!(gs, 0.0, "expected ctrl_guard spike zero scale");
        assert_eq!(bk, 1.0, "expected ctrl_guard backoff count 1");
        assert_eq!(w_before, ms.read_f32(w_slot.w, w_len).unwrap());
        assert_eq!(mom_before, ms.read_f32(w_slot.mom, w_len).unwrap());
        assert_eq!(kz_before, ms.read_f32(w_slot.kacz, w_len).unwrap());
        assert_eq!(
            rv_before,
            ms.read_f32(w_slot.row_v.unwrap(), w_slot.in_dim as usize)
                .unwrap()
        );
        assert_eq!(
            cv_before,
            ms.read_f32(w_slot.col_v.unwrap(), w_slot.out_dim as usize)
                .unwrap()
        );
        assert_eq!(
            mona_before,
            ms.read_f32(w_slot.mona.unwrap(), w_len).unwrap()
        );
        assert_eq!(
            ep_before,
            ms.read_f32(tp.slots.emb_prec, tp.width as usize).unwrap()
        );
        // Verify forward-only eval_loss mutates zero persistent state on Metal
        // 4.
        let ema_b = ms.read_f32(tp.slots.g_ema, 1).unwrap();
        let (ms_e, ev) = tp.eval_loss(ms, &tokens, &labels).unwrap();
        assert!(ev.is_finite() && ev > 0.0);
        assert_eq!(ema_b, ms_e.read_f32(tp.slots.g_ema, 1).unwrap());
        assert_eq!(bk, ms_e.read_f32(tp.slots.g_bk, 1).unwrap()[0]);
        assert_eq!(mom_before, ms_e.read_f32(w_slot.mom, w_len).unwrap());
        assert_eq!(kz_before, ms_e.read_f32(w_slot.kacz, w_len).unwrap());
        for dt in [None, gcfg.gemm_dtype] {
            let ep = lower_eval(&g, seq, gsched, dt).expect("lower_eval");
            let mut me = State::new(metal.clone(), ep.plan.clone(), &ep.specs, Vec::new()).unwrap();
            ep.sync_train(&mut me, &tp, &ms_e).unwrap();
            let (_, ev_flash) = ep.eval_loss(me, &tokens, &labels).unwrap();
            assert!(
                (ev - ev_flash).abs() < 5.0e-3,
                "FlashAttn lower_eval dt={dt:?}: train={ev:.6} flash={ev_flash:.6}"
            );
        }
    }

    #[test]
    fn prox_metal() {
        use crate::semantics::bayes_op::{OptMode, ProxCfg, ProxShape, PullMode, lower_prox};
        use crate::semantics::ir::belief::ProxKind;
        use crate::semantics::target::{Cpu, State};

        let Ok(metal) = Metal::shared() else { return };
        let shape = ProxShape {
            seq: 32,
            dim: 16,
            hidden: 32,
            layers: 2,
            vocab: 4,
        };
        let cfg = ProxCfg {
            kind: ProxKind::Sign,
            mode: OptMode::MndPolar,
            pull: PullMode::Kacz,
            gamma: 1.0,
            gamma_p: 4.0,
            tgt_step: 2.5,
            kacz_rows: 16,
            kacz_iters: 2,
            ..ProxCfg::default()
        };
        let pp = lower_prox(shape, cfg, TileSchedule::metal4_tops(32, 32, 4, false)).unwrap();
        let mut cs = State::new(Cpu, pp.plan.clone(), &pp.specs, Vec::new()).unwrap();
        let mut ms = State::new(metal, pp.plan.clone(), &pp.specs, Vec::new()).unwrap();
        pp.init_state(&mut cs, 7, 0.015).unwrap();
        pp.init_state(&mut ms, 7, 0.015).unwrap();
        let mut x = vec![0.0f32; 32 * 16];
        let mut labels = vec![0u32; 32];
        for i in 0..32 {
            let cls = (i % 4) as u32;
            labels[i] = cls;
            for c_i in 0..16 {
                let sig = if c_i / 4 == cls as usize { 1.0 } else { -0.5 };
                x[i * 16 + c_i] = sig + 0.1 * ((i * 11 + c_i * 3) as f32).sin();
            }
        }
        cs.write_f32(pp.slots.x, &x).unwrap();
        ms.write_f32(pp.slots.x, &x).unwrap();
        cs.write_u32(pp.slots.labels, &labels).unwrap();
        ms.write_u32(pp.slots.labels, &labels).unwrap();
        let w0_pre = ms.read_f32(pp.slots.hidden[0].w, 16 * 32).unwrap();
        cs = cs.run().unwrap();
        ms = ms.run().unwrap();
        let c0: f32 = cs.read_f32(pp.slots.nll, 32).unwrap().iter().sum::<f32>() / 32.0;
        let m0: f32 = ms.read_f32(pp.slots.nll, 32).unwrap().iter().sum::<f32>() / 32.0;
        assert!((c0 - m0).abs() < 1.0e-2, "prox step0 cpu={c0} metal={m0}");
        for _ in 0..20 {
            ms = ms.run().unwrap();
        }
        let m1: f32 = ms.read_f32(pp.slots.nll, 32).unwrap().iter().sum::<f32>() / 32.0;
        let w0_post = ms.read_f32(pp.slots.hidden[0].w, 16 * 32).unwrap();
        let max_dw = w0_pre
            .iter()
            .zip(w0_post.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_dw > 1.0e-2,
            "Sign hidden layer stagnant: max_dw={max_dw}"
        );
        assert!(
            m1 < m0 - 0.15,
            "prox_metal Sign drop: m0={m0:.4} m1={m1:.4}"
        );
        eprintln!("prox_metal Sign (0-BP, 0-W^T, 0-STE): {m0:.4} -> {m1:.4} max_dw={max_dw:.4}");
    }

    #[test]
    fn mhc_metal() {
        use crate::semantics::bayes_op::lower::{MhcCfg, lower_mhc, lower_readout, lower_stream};
        use crate::semantics::bayes_op::model::{HeadKind, ModelConfig, YarnConfig};
        use crate::semantics::ir::belief::ProxKind;
        use crate::semantics::target::{Cpu, State};

        let Ok(metal) = Metal::shared() else { return };
        let gsched = TileSchedule::metal4_tops(32, 32, 4, false);

        // 1. GumbelSoftmax K=8 shortlist readout on Metal 4 vs Cpu.
        let (rows, dim, vocab, k_top) = (16u32, 16u32, 256u32, 8u32);
        let rp = lower_readout(
            rows,
            dim,
            HeadKind::GumbelSoftmax { vocab, k: k_top },
            MhcCfg::default(),
            gsched,
        )
        .expect("lower_readout");
        let mut r_cpu = State::new(Cpu, rp.plan.clone(), &rp.specs, Vec::new()).unwrap();
        let mut r_met = State::new(metal.clone(), rp.plan.clone(), &rp.specs, Vec::new()).unwrap();
        rp.init_readout(&mut r_cpu, 17, 0.25).unwrap();
        rp.init_readout(&mut r_met, 17, 0.25).unwrap();
        let mut x_in = vec![0.0f32; (rows * dim) as usize];
        let mut r_lbl = vec![0u32; rows as usize];
        for r in 0..rows as usize {
            r_lbl[r] = ((r * 13 + 5) % vocab as usize) as u32;
            for c_i in 0..dim as usize {
                x_in[r * dim as usize + c_i] = (((r + 1) * (c_i + 3)) as f32 * 0.37).sin();
            }
        }
        let mut r_first = 0.0f64;
        let mut r_last = 0.0f64;
        for step in 0..6u64 {
            let (nc, cl) = rp.step_readout(r_cpu, &x_in, &r_lbl, 100 + step).unwrap();
            let (nm, ml) = rp.step_readout(r_met, &x_in, &r_lbl, 100 + step).unwrap();
            r_cpu = nc;
            r_met = nm;
            let rel = (cl - ml).abs() / (1.0 + cl.abs());
            assert!(
                cl.is_finite() && ml.is_finite() && rel < 5.0e-2,
                "gumbel metal step={step} cpu={cl:.5} metal={ml:.5} rel={rel:.3e}"
            );
            if step == 0 {
                r_first = ml;
            }
            r_last = ml;
        }
        assert!(
            r_last < r_first - 0.3,
            "gumbel metal loss drop: {r_first:.4} -> {r_last:.4}"
        );

        // 2. Full mHC4 (PISA + routed SwiGLU MoE + Moreau + Gumbel K=8) on Metal 4 vs
        //    Cpu.
        let model = ModelConfig {
            d_model: 16,
            layers: 2,
            kv_anchors: 2,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            ffn_width: 16,
            experts: 4,
            top_k: 2,
            context: 16,
            chunk_rows: 16,
            yarn: YarnConfig::default(),
            head: HeadKind::GumbelSoftmax { vocab: 256, k: 8 },
        };
        let cfg = MhcCfg::default().with_prox(ProxKind::Clamp);
        let mp = lower_mhc(&model, cfg, gsched).expect("lower_mhc");
        let mut m_cpu = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
        let mut m_met = State::new(metal.clone(), mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
        mp.init_mhc(&mut m_cpu, 42, 0.08, 0.22).unwrap();
        mp.init_mhc(&mut m_met, 42, 0.08, 0.22).unwrap();
        let tokens: Vec<u32> = (0..16).map(|i| (i * 11 + 3) % 256).collect();
        let labels: Vec<u32> = (0..16).map(|i| (i * 11 + 7) % 256).collect();
        let mut m_first = 0.0f64;
        let mut m_last = 0.0f64;
        for step in 0..6u64 {
            let (nc, cl) = mp.step_mhc(m_cpu, &tokens, &labels, 500 + step).unwrap();
            let (nm, ml) = mp.step_mhc(m_met, &tokens, &labels, 500 + step).unwrap();
            m_cpu = nc;
            m_met = nm;
            let rel = (cl - ml).abs() / (1.0 + cl.abs());
            assert!(
                cl.is_finite() && ml.is_finite() && rel < 5.0e-2,
                "mhc metal step={step} cpu={cl:.5} metal={ml:.5} rel={rel:.3e}"
            );
            if step == 0 {
                m_first = ml;
            }
            m_last = ml;
        }
        assert!(
            m_last < m_first - 0.15,
            "mhc metal loss drop: {m_first:.4} -> {m_last:.4}"
        );

        // Compare the expert weights after a Muon step. Forward loss alone
        // cannot detect an optimizer mismatch on the first step.
        let muon = lower_mhc(
            &model,
            MhcCfg {
                mode: crate::semantics::bayes_op::lower::OptMode::Polar,
                ..cfg
            },
            gsched,
        )
        .unwrap();
        let mut cpu = State::new(Cpu, muon.plan.clone(), &muon.specs, Vec::new()).unwrap();
        let mut gpu =
            State::new(metal.clone(), muon.plan.clone(), &muon.specs, Vec::new()).unwrap();
        muon.init_mhc(&mut cpu, 42, 0.08, 0.22).unwrap();
        muon.init_mhc(&mut gpu, 42, 0.08, 0.22).unwrap();
        let (cpu, _) = muon.step_mhc(cpu, &tokens, &labels, 500).unwrap();
        let (gpu, _) = muon.step_mhc(gpu, &tokens, &labels, 500).unwrap();
        for layer in &muon.slots.layers {
            for slot in [layer.moe.w_gu, layer.moe.w_dn] {
                let len = (slot.in_dim * slot.out_dim) as usize;
                let expected = cpu.read_f32(slot.w, len).unwrap();
                let actual = gpu.read_f32(slot.w, len).unwrap();
                for (a, b) in actual.iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 1e-3,
                        "expert Muon weight: CPU={b}, Metal={a}"
                    );
                }
            }
        }

        // 3. 4-chunk cross-chunk streaming mHC4 on Metal 4 vs Cpu.
        let smodel = ModelConfig {
            d_model: 16,
            layers: 2,
            kv_anchors: 2,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            ffn_width: 16,
            experts: 4,
            top_k: 2,
            context: 32,
            chunk_rows: 8,
            yarn: YarnConfig::for_context(8, 32, 10_000.0),
            head: HeadKind::GumbelSoftmax { vocab: 128, k: 8 },
        };
        let sp = lower_stream(&smodel, cfg, gsched).expect("lower_stream");
        let mut s_cpu = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new()).unwrap();
        let mut s_met = State::new(metal, sp.plan.clone(), &sp.specs, Vec::new()).unwrap();
        sp.init_stream(&mut s_cpu, 77, 0.08, 0.22).unwrap();
        sp.init_stream(&mut s_met, 77, 0.08, 0.22).unwrap();
        let s_toks: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % 128).collect();
        let s_lbls: Vec<u32> = (0..32).map(|i| (i * 7 + 11) % 128).collect();
        let mut s_first = 0.0f64;
        let mut s_last = 0.0f64;
        for step in 0..6u64 {
            let (nc, cl) = sp
                .step_stream(s_cpu, &s_toks, &s_lbls, 900 + step * 17)
                .unwrap();
            let (nm, ml) = sp
                .step_stream(s_met, &s_toks, &s_lbls, 900 + step * 17)
                .unwrap();
            s_cpu = nc;
            s_met = nm;
            let rel = (cl - ml).abs() / (1.0 + cl.abs());
            assert!(
                cl.is_finite() && ml.is_finite() && rel < 5.0e-2,
                "stream metal step={step} cpu={cl:.5} metal={ml:.5} rel={rel:.3e}"
            );
            if step == 0 {
                s_first = ml;
            }
            s_last = ml;
        }
        assert!(
            s_last < s_first - 0.1,
            "stream metal loss drop: {s_first:.4} -> {s_last:.4}"
        );
        let kw = (smodel.kv_heads * smodel.head_dim) as usize;
        for lyr in &sp.slots.layers {
            let dk = s_met.read_f32(lyr.dk_cache, kw * 32).unwrap();
            let dv = s_met.read_f32(lyr.dv_cache, kw * 32).unwrap();
            assert!(
                dk.iter().all(|&v| v == 0.0) && dv.iter().all(|&v| v == 0.0),
                "stream metal dkv cache not zeroed after chunk 0"
            );
        }
        eprintln!(
            "mhc_metal PASS: gumbel {r_first:.4}->{r_last:.4} | mhc {m_first:.4}->{m_last:.4} | stream {s_first:.4}->{s_last:.4}"
        );
    }

    #[test]
    fn krig_metal() {
        use crate::semantics::ir::krig::{KrigCfg, KrigShape, krig_indices, lower_krig};
        use crate::semantics::optimizer::krig::{KrigKernel, LocalKrig};
        use crate::semantics::target::{Cpu, State};
        use std::time::Instant;

        let Ok(metal) = Metal::shared() else { return };
        let shape = KrigShape {
            queries: 16,
            k: 16,
            dim: 32,
        };
        let cfg = KrigCfg {
            kernel: KrigKernel::Matern52,
            lengthscale: 2.0,
            nugget: 1.0e-3,
            lip: 1.5,
            spd_steps: 64,
            spd_tol: 1.0e-5,
        };
        let kp = lower_krig(shape, cfg, TileSchedule::default()).unwrap();
        let (qidx, pi, pj) = krig_indices(shape.queries, shape.k);
        let (qn, kn, dn) = (shape.queries as usize, shape.k as usize, shape.dim as usize);
        let mut xs = vec![0.0f32; qn * kn * dn];
        let mut qs = vec![0.0f32; qn * dn];
        let mut ys = vec![0.0f32; qn * kn];
        for q in 0..qn {
            for c_i in 0..dn {
                qs[q * dn + c_i] = ((q * 11 + c_i * 3) as f32 * 0.23).sin();
            }
            for i in 0..kn {
                let si = if q == 1 && i == 1 { 0 } else { i };
                for c_i in 0..dn {
                    xs[(q * kn + i) * dn + c_i] =
                        ((q * 17 + si * 7 + c_i * 5) as f32 * 0.37).cos() * 0.6;
                }
                ys[q * kn + i] = ((q * 13 + si * 5) as f32 * 0.41).sin() * 2.0;
            }
        }
        let mut cs = State::new(Cpu, kp.plan.clone(), &kp.specs, Vec::new()).unwrap();
        let mut ms = State::new(metal.clone(), kp.plan.clone(), &kp.specs, Vec::new()).unwrap();
        for st in [&mut cs] {
            st.write_f32(kp.slots.xs, &xs).unwrap();
            st.write_f32(kp.slots.qs, &qs).unwrap();
            st.write_f32(kp.slots.ys, &ys).unwrap();
            st.write_u32(kp.slots.qidx, &qidx).unwrap();
            st.write_u32(kp.slots.pi, &pi).unwrap();
            st.write_u32(kp.slots.pj, &pj).unwrap();
        }
        ms.write_f32(kp.slots.xs, &xs).unwrap();
        ms.write_f32(kp.slots.qs, &qs).unwrap();
        ms.write_f32(kp.slots.ys, &ys).unwrap();
        ms.write_u32(kp.slots.qidx, &qidx).unwrap();
        ms.write_u32(kp.slots.pi, &pi).unwrap();
        ms.write_u32(kp.slots.pj, &pj).unwrap();
        cs = cs.run().unwrap();
        ms = ms.run().unwrap();
        let cm = cs.read_f32(kp.slots.mean, qn).unwrap();
        let mm = ms.read_f32(kp.slots.mean, qn).unwrap();
        let cv = cs.read_f32(kp.slots.var, qn).unwrap();
        let mv = ms.read_f32(kp.slots.var, qn).unwrap();
        let cc = cs.read_f32(kp.slots.cone, qn).unwrap();
        let mc = ms.read_f32(kp.slots.cone, qn).unwrap();
        let mut max_em = 0.0f32;
        let mut max_ev = 0.0f32;
        let mut max_ec = 0.0f32;
        let mut max_rv = 0.0f32;
        for q in 0..qn {
            max_em = max_em.max((cm[q] - mm[q]).abs());
            let dv = (cv[q] - mv[q]).abs();
            max_ev = max_ev.max(dv);
            max_rv = max_rv.max(dv / (1.0 + cv[q].abs()));
            max_ec = max_ec.max((cc[q] - mc[q]).abs());
        }
        assert!(max_em < 5.0e-3, "krig mean cpu vs metal: {max_em}");
        assert!(
            max_rv < 1.0e-2,
            "krig var rel cpu vs metal: abs={max_ev} rel={max_rv}"
        );
        assert!(max_ec < 1.0e-4, "krig cone cpu vs metal: {max_ec}");
        // Pre-warmed latency benchmark at Q=256, k=16, dim=64.
        let bshape = KrigShape {
            queries: 256,
            k: 16,
            dim: 64,
        };
        let bkp = lower_krig(bshape, cfg, TileSchedule::default()).unwrap();
        let (bq, bpi, bpj) = krig_indices(256, 16);
        let bxs = vec![0.1f32; 256 * 16 * 64];
        let bqs = vec![0.2f32; 256 * 64];
        let bys = vec![0.3f32; 256 * 16];
        let mut bms = State::new(metal, bkp.plan, &bkp.specs, Vec::new()).unwrap();
        bms.write_f32(bkp.slots.xs, &bxs).unwrap();
        bms.write_f32(bkp.slots.qs, &bqs).unwrap();
        bms.write_f32(bkp.slots.ys, &bys).unwrap();
        bms.write_u32(bkp.slots.qidx, &bq).unwrap();
        bms.write_u32(bkp.slots.pi, &bpi).unwrap();
        bms.write_u32(bkp.slots.pj, &bpj).unwrap();
        bms = bms.run().unwrap(); // warmup
        let t0 = Instant::now();
        for _ in 0..5 {
            bms = bms.run().unwrap();
        }
        let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        let x64 = vec![0.1f64; 16 * 64];
        let q64 = vec![0.2f64; 64];
        let y64 = vec![0.3f64; 16];
        let t1 = Instant::now();
        for _ in 0..256 {
            let lk = LocalKrig::fit_flat(&x64, 64, 16, &y64, cfg.kernel, 2.0, 1.0e-3).unwrap();
            std::hint::black_box(lk.predict_point(&x64, 64, &q64));
        }
        let cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "krig_metal parity: mean={max_em:.2e} var={max_ev:.2e} cone={max_ec:.2e} | Q=256 k=16 d=64 gpu={gpu_ms:.2}ms cpu={cpu_ms:.2}ms"
        );
    }

    #[test]
    fn bo_metal() {
        use crate::semantics::ir::bo::{BoCfg, BoShape, bo_indices, lower_bo};
        use crate::semantics::neighbor::UncertaintyLaw;
        use crate::semantics::target::{Cpu, State};

        let Ok(metal) = Metal::shared() else { return };
        let shape = BoShape {
            regions: 4,
            qtr: 8,
            k: 8,
            dim: 16,
        };
        for law in [
            UncertaintyLaw::InversePrecision,
            UncertaintyLaw::BiasVariance,
            UncertaintyLaw::Geometric,
        ] {
            let cfg = BoCfg {
                epistemic: 0.75,
                aleatoric: 0.04,
                law,
                aff_a: -0.15,
                aff_b: 1.25,
                aff_c: 0.85,
                beta: 1.96,
            };
            let bp = lower_bo(shape, cfg).unwrap();
            let (trid, qidx) = bo_indices(shape);
            let m = shape.regions as usize;
            let q = shape.queries() as usize;
            let k = shape.k as usize;
            let d = shape.dim as usize;
            let qk = q * k;

            let cen: Vec<f32> = (0..m * d)
                .map(|i| ((i * 7 + 3) % 19) as f32 / 19.0)
                .collect();
            let rad: Vec<f32> = vec![0.25; m * d];
            let lo: Vec<f32> = vec![0.0; d];
            let hi: Vec<f32> = vec![1.0; d];
            let udraw: Vec<f32> = (0..q * d)
                .map(|i| ((i * 11 + 5) % 23) as f32 / 23.0)
                .collect();
            let mask: Vec<f32> = (0..q * d)
                .map(|i| if (i + 1) % 3 != 0 { 1.0 } else { 0.0 })
                .collect();
            let xs: Vec<f32> = (0..qk * d)
                .map(|i| ((i * 13 + 7) % 29) as f32 / 29.0)
                .collect();
            let ard: Vec<f32> = (0..d).map(|c_i| 0.5 + 0.1 * (c_i as f32)).collect();
            let sscale: Vec<f32> = (0..qk).map(|i| 0.8 + 0.1 * ((i % 5) as f32)).collect();
            let nvar: Vec<f32> = (0..qk).map(|i| 0.01 * ((i % 4) as f32 + 1.0)).collect();
            let ys: Vec<f32> = (0..qk)
                .map(|i| (((i * 17 + 2) % 31) as f32 / 15.5) - 1.0)
                .collect();
            let znorm: Vec<f32> = (0..qk)
                .map(|i| (((i * 19 + 1) % 37) as f32 / 18.5) - 1.0)
                .collect();

            let mut cs = State::new(Cpu, bp.plan.clone(), &bp.specs, Vec::new()).unwrap();
            let mut ms = State::new(metal.clone(), bp.plan, &bp.specs, Vec::new()).unwrap();
            for st_f32 in [
                (bp.slots.cen, &cen),
                (bp.slots.rad, &rad),
                (bp.slots.lo, &lo),
                (bp.slots.hi, &hi),
                (bp.slots.udraw, &udraw),
                (bp.slots.mask, &mask),
                (bp.slots.xs, &xs),
                (bp.slots.ard, &ard),
                (bp.slots.sscale, &sscale),
                (bp.slots.nvar, &nvar),
                (bp.slots.ys, &ys),
                (bp.slots.znorm, &znorm),
            ] {
                cs.write_f32(st_f32.0, st_f32.1).unwrap();
                ms.write_f32(st_f32.0, st_f32.1).unwrap();
            }
            for st_u32 in [(bp.slots.trid, &trid), (bp.slots.qidx, &qidx)] {
                cs.write_u32(st_u32.0, st_u32.1).unwrap();
                ms.write_u32(st_u32.0, st_u32.1).unwrap();
            }
            cs = cs.run().unwrap();
            ms = ms.run().unwrap();

            for (slot, n, label) in [
                (bp.slots.qs, q * d, "qs"),
                (bp.slots.mean, q, "mean"),
                (bp.slots.se, q, "se"),
                (bp.slots.l2, q, "l2"),
                (bp.slots.ucb, q, "ucb"),
                (bp.slots.ts, q, "ts"),
                (bp.slots.trbest, m, "trbest"),
            ] {
                let cv = cs.read_f32(slot, n).unwrap();
                let mv = ms.read_f32(slot, n).unwrap();
                for i in 0..n {
                    let err = (cv[i] - mv[i]).abs();
                    assert!(
                        err < 2.0e-4,
                        "bo_metal {law:?} {label}[{i}] cpu={} metal={} err={err}",
                        cv[i],
                        mv[i]
                    );
                }
            }
        }
    }

    #[test]
    fn nan_metal() {
        use crate::semantics::bayes_op::lower::lower_ir::{gated_norm, gated_polya, gated_step};
        use crate::semantics::ir::belief::ctrl_guard;
        use crate::semantics::plan::{PlanBuilder, PlanStep, Sharding};
        use crate::semantics::target::{CTRL_LEN, Cpu, State};

        let Ok(metal) = Metal::shared() else { return };

        // 1. ctrl_guard on NaN, +Inf, -Inf, 0.0, negative loss.
        let gspec = ctrl_guard("m_guard");
        let v1 = ViewSpec::contiguous(&[1], 4).unwrap();
        let (b, lsum) = PlanBuilder::new("nan_guard").persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v1,
            Sharding::Replicated,
        );
        let (b, ema0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v1,
            Sharding::Replicated,
        );
        let (b, bk0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v1,
            Sharding::Replicated,
        );
        let (b, sc0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v1,
            Sharding::Replicated,
        );
        let (b, acc0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v1,
            Sharding::Replicated,
        );
        let (b, ema1) = b.linear(ema0).unwrap();
        let (b, bk1) = b.linear(bk0).unwrap();
        let (b, sc1) = b.linear(sc0).unwrap();
        let (b, acc1) = b.linear(acc0).unwrap();
        let plan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "m_guard",
                    spec_idx: 0,
                    dims: vec![],
                    scalars: vec![0.5, 0.9, 1.5, 1.0],
                },
                reads: vec![lsum, ema0, bk0, acc0],
                writes: vec![ema1, bk1, sc1, acc1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .compile()
            .unwrap();
        let specs = vec![(gspec, TileSchedule::default())];
        for (label, bad_loss) in [
            ("nan", f32::NAN),
            ("pos_inf", f32::INFINITY),
            ("neg_inf", f32::NEG_INFINITY),
        ] {
            let mut cs = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
            let mut ms = State::new(metal.clone(), plan.clone(), &specs, Vec::new()).unwrap();
            for st_acc in [0.0f32, 1.0f32] {
                cs.write_f32(lsum, &[bad_loss]).unwrap();
                cs.write_f32(ema0, &[3.0]).unwrap();
                cs.write_f32(bk0, &[0.0]).unwrap();
                cs.write_f32(acc0, &[st_acc]).unwrap();
                ms.write_f32(lsum, &[bad_loss]).unwrap();
                ms.write_f32(ema0, &[3.0]).unwrap();
                ms.write_f32(bk0, &[0.0]).unwrap();
                ms.write_f32(acc0, &[st_acc]).unwrap();
                cs = cs.run().unwrap();
                ms = ms.run().unwrap();
                let c_sc = cs.read_f32(sc0, 1).unwrap()[0];
                let m_sc = ms.read_f32(sc0, 1).unwrap()[0];
                let m_bk = ms.read_f32(bk0, 1).unwrap()[0];
                let m_ema = ms.read_f32(ema0, 1).unwrap()[0];
                let m_acc = ms.read_f32(acc0, 1).unwrap()[0];
                assert_eq!(c_sc, 0.0, "cpu ctrl_guard failed on {label} acc={st_acc}");
                assert_eq!(
                    m_sc, 0.0,
                    "metal ctrl_guard failed on {label} acc={st_acc}: scale={m_sc} bk={m_bk} ema={m_ema} acc={m_acc}"
                );
                assert_eq!(m_bk, 1.0, "metal ctrl_guard bk on {label} acc={st_acc}");
                assert_eq!(m_ema, 3.0, "metal ctrl_guard ema on {label} acc={st_acc}");
                assert_eq!(
                    m_acc, st_acc,
                    "metal ctrl_guard acc on {label} acc={st_acc}"
                );
            }
        }

        // 2. gated_step on NaN / +Inf / -Inf updates with gscale=1.0.
        let v4 = ViewSpec::contiguous(&[2, 2], 4).unwrap();
        let vc = ViewSpec::contiguous(&[CTRL_LEN as u64], 4).unwrap();
        let (b, w0) = PlanBuilder::new("nan_step").persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v4,
            Sharding::Replicated,
        );
        let (b, u0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v4,
            Sharding::Replicated,
        );
        let (b, ctrl) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            vc,
            Sharding::Replicated,
        );
        let (b, gs) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v1,
            Sharding::Replicated,
        );
        let (b, w1) = b.linear(w0).unwrap();
        let splan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "gated_step",
                    spec_idx: 0,
                    dims: vec![("m", 2), ("n", 2)],
                    scalars: vec![0.0, 0.01, 1.0],
                },
                reads: vec![w0, u0, ctrl, gs],
                writes: vec![w1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .compile()
            .unwrap();
        let sspecs = vec![(gated_step(), TileSchedule::default())];
        let mut ms = State::new(metal.clone(), splan, &sspecs, Vec::new()).unwrap();
        let w_init = [1.0f32, -2.0, 3.0, -4.0];
        let u_bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e-40];
        let mut cv = [0.0f32; CTRL_LEN];
        cv[0] = 0.1;
        ms.write_f32(w0, &w_init).unwrap();
        ms.write_f32(u0, &u_bad).unwrap();
        ms.write_f32(ctrl, &cv).unwrap();
        ms.write_f32(gs, &[1.0]).unwrap();
        ms = ms.run().unwrap();
        let w_out = ms.read_f32(w0, 4).unwrap();
        for i in 0..3 {
            assert_eq!(
                w_out[i], w_init[i],
                "metal gated_step corrupted lane {i} on non-finite upd: got {}",
                w_out[i]
            );
        }
        assert!(w_out[3].is_finite(), "subnormal lane 3 non-finite");

        // 3. spd_tiny with NaN / Inf entry on Metal 4.
        let v_spd = ViewSpec::contiguous(&[1, 4, 4], 4).unwrap();
        let (b, g0) = PlanBuilder::new("nan_spd").persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v_spd,
            Sharding::Replicated,
        );
        let (b, q0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v_spd,
            Sharding::Replicated,
        );
        let (b, i0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v_spd,
            Sharding::Replicated,
        );
        let (b, q1) = b.linear(q0).unwrap();
        let (b, i1) = b.linear(i0).unwrap();
        let spd_plan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "spd_tiny",
                    spec_idx: 0,
                    dims: vec![("batch", 1), ("dim", 4), ("steps", 20)],
                    scalars: vec![1.0e-2, 1.0e-4],
                },
                reads: vec![g0],
                writes: vec![q1, i1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .compile()
            .unwrap();
        let sp = ops::spd_tiny(TileSchedule::default());
        let sc = sp.schedule;
        let spd_specs = vec![(sp, sc)];
        let mut ms = State::new(metal.clone(), spd_plan.clone(), &spd_specs, Vec::new()).unwrap();
        let mut g_bad = vec![0.0f32; 16];
        for i in 0..4 {
            g_bad[i * 4 + i] = 2.0;
        }
        g_bad[0] = f32::NAN;
        g_bad[5] = f32::INFINITY;
        ms.write_f32(g0, &g_bad).unwrap();
        ms = ms.run().unwrap();
        let q_out = ms.read_f32(q0, 16).unwrap();
        let inv_out = ms.read_f32(i0, 16).unwrap();
        assert!(
            q_out.iter().all(|v| v.is_finite()) && inv_out.iter().all(|v| v.is_finite()),
            "metal spd_tiny failed to sanitize NaN/Inf: q={q_out:?} inv={inv_out:?}"
        );

        // 3b. Scale-invariant spd_tiny at 1e-11 (right-side dy covariance
        // regime).
        let mut g_tiny = vec![0.0f32; 16];
        g_tiny[0] = 1.0e-11;
        g_tiny[5] = 1.0e-13;
        g_tiny[10] = 1.0e-13;
        g_tiny[15] = 1.0e-13;
        let mut cs = State::new(Cpu, spd_plan, &spd_specs, Vec::new()).unwrap();
        cs.write_f32(g0, &g_tiny).unwrap();
        ms.write_f32(g0, &g_tiny).unwrap();
        cs = cs.run().unwrap();
        ms = ms.run().unwrap();
        let cq = cs.read_f32(q0, 16).unwrap();
        let mq = ms.read_f32(q0, 16).unwrap();
        let ci = cs.read_f32(i0, 16).unwrap();
        let mi = ms.read_f32(i0, 16).unwrap();
        assert!(
            mi[0] / mi[5] < 0.05,
            "metal spd_tiny collapsed 1e-11 spike: inv_diag=[{}, {}]",
            mi[0],
            mi[5]
        );
        for k in 0..16 {
            let rel_q = (cq[k] - mq[k]).abs() / cq[k].abs().max(1.0);
            let rel_i = (ci[k] - mi[k]).abs() / ci[k].abs().max(1.0);
            assert!(
                rel_q < 1.0e-3 && rel_i < 1.0e-3,
                "spd_tiny 1e-11 CPU/Metal drift at {k}: q=({},{}) inv=({},{})",
                cq[k],
                mq[k],
                ci[k],
                mi[k]
            );
        }

        // 4. gated_polya on NaN, +Inf, -Inf, and huge finite (1e20) gradients.
        let v2 = ViewSpec::contiguous(&[2], 4).unwrap();
        let (b, pw0) = PlanBuilder::new("nan_polya").persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v4,
            Sharding::Replicated,
        );
        let (b, pm0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v4,
            Sharding::Replicated,
        );
        let (b, pg0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v4,
            Sharding::Replicated,
        );
        let (b, pp0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v2,
            Sharding::Replicated,
        );
        let (b, pc0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            vc,
            Sharding::Replicated,
        );
        let (b, pgs) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v1,
            Sharding::Replicated,
        );
        let (b, pw1) = b.linear(pw0).unwrap();
        let (b, pm1) = b.linear(pm0).unwrap();
        let pplan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "gated_polya",
                    spec_idx: 0,
                    dims: vec![("m", 2), ("n", 2)],
                    scalars: vec![0.9, 1.0e-3, 0.0, 0.0],
                },
                reads: vec![pw0, pm0, pg0, pp0, pc0, pgs],
                writes: vec![pw1, pm1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .compile()
            .unwrap();
        let pspecs = vec![(gated_polya(), TileSchedule::default())];
        let mut pms = State::new(metal.clone(), pplan, &pspecs, Vec::new()).unwrap();
        let pw_init = [1.0f32, -2.0, 3.0, -4.0];
        let pm_init = [0.0f32, 0.0, 0.0, 0.0];
        let pg_bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e20];
        pms.write_f32(pw0, &pw_init).unwrap();
        pms.write_f32(pm0, &pm_init).unwrap();
        pms.write_f32(pg0, &pg_bad).unwrap();
        pms.write_f32(pp0, &[1.0, 1.0]).unwrap();
        pms.write_f32(pc0, &cv).unwrap();
        pms.write_f32(pgs, &[1.0]).unwrap();
        pms = pms.run().unwrap();
        let pw_out = pms.read_f32(pw0, 4).unwrap();
        let pm_out = pms.read_f32(pm0, 4).unwrap();
        for i in 0..3 {
            assert_eq!(
                pw_out[i], pw_init[i],
                "metal gated_polya corrupted w lane {i}: {}",
                pw_out[i]
            );
            assert_eq!(
                pm_out[i], pm_init[i],
                "metal gated_polya corrupted msg lane {i}: {}",
                pm_out[i]
            );
        }
        assert!(
            pw_out[3].is_finite() && (pw_out[3] - (-4.4)).abs() < 1.0e-3,
            "metal gated_polya 1e20 lane expected ~-4.4, got {}",
            pw_out[3]
        );

        // 5. gated_norm on NaN, +Inf, -Inf, and 1e20 gradients.
        let v4_1d = ViewSpec::contiguous(&[4], 4).unwrap();
        let (b, nw0) = PlanBuilder::new("nan_norm").persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v4_1d,
            Sharding::Replicated,
        );
        let (b, ng0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v4_1d,
            Sharding::Replicated,
        );
        let (b, nc0) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            vc,
            Sharding::Replicated,
        );
        let (b, ngs) = b.persistent(
            crate::semantics::arena::BlockLayout::f32(),
            v1,
            Sharding::Replicated,
        );
        let (b, nw1) = b.linear(nw0).unwrap();
        let nplan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "gated_norm",
                    spec_idx: 0,
                    dims: vec![("d", 4)],
                    scalars: vec![],
                },
                reads: vec![nw0, ng0, nc0, ngs],
                writes: vec![nw1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .compile()
            .unwrap();
        let nspecs = vec![(gated_norm(), TileSchedule::default())];
        let mut nms = State::new(metal, nplan, &nspecs, Vec::new()).unwrap();
        let nw_init = [1.0f32, 1.5, 2.0, 1.0];
        let mut ncv = [0.0f32; CTRL_LEN];
        ncv[crate::semantics::target::CTRL_ELR] = 0.1;
        nms.write_f32(nw0, &nw_init).unwrap();
        nms.write_f32(ng0, &pg_bad).unwrap();
        nms.write_f32(nc0, &ncv).unwrap();
        nms.write_f32(ngs, &[1.0]).unwrap();
        nms = nms.run().unwrap();
        let nw_out = nms.read_f32(nw0, 4).unwrap();
        for i in 0..3 {
            assert_eq!(
                nw_out[i], nw_init[i],
                "metal gated_norm corrupted lane {i}: {}",
                nw_out[i]
            );
        }
        assert!(
            nw_out[3].is_finite() && (nw_out[3] - 0.9).abs() < 1.0e-3,
            "metal gated_norm 1e20 lane expected ~0.9, got {}",
            nw_out[3]
        );
    }

    #[test]
    fn lowprec_metal() {
        use crate::semantics::arena::{ArenaLane, BlockLayout};
        use crate::semantics::ir::{DType, ops};
        use crate::semantics::plan::{PlanBuilder, PlanOp, PlanStep, Sharding};
        use crate::semantics::target::{Cpu, State};

        let Ok(metal) = Metal::shared() else { return };
        let (m, n, k) = (32u32, 32u32, 32u32);
        let a_dat: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 13 + 3) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let b_dat: Vec<f32> = (0..(k * n))
            .map(|i| (((i * 7 + 5) % 89) as f32 - 44.0) * 0.01)
            .collect();
        let gsched = TileSchedule::metal4_tops(32, 32, 4, false);
        for (dt, name) in [(DType::F16, "f16"), (DType::Bf16, "bf16")] {
            let v_a = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 4).unwrap();
            let v_b = ViewSpec::contiguous(&[u64::from(k), u64::from(n)], 4).unwrap();
            let v_ah = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 2).unwrap();
            let v_bh = ViewSpec::contiguous(&[u64::from(k), u64::from(n)], 2).unwrap();
            let v_c = ViewSpec::contiguous(&[u64::from(m), u64::from(n)], 4).unwrap();
            let (b, src_a) = PlanBuilder::new("low_prec").persistent(
                BlockLayout::f32(),
                v_a,
                Sharding::Replicated,
            );
            let (b, src_b) = b.persistent(BlockLayout::f32(), v_b, Sharding::Replicated);
            let (b, dst_c) = b.persistent(BlockLayout::f32(), v_c, Sharding::Replicated);
            let (b, dst_c1) = b.linear(dst_c).unwrap();
            let (b, tmp_a) = b.scratch(BlockLayout::f16(), v_ah, ArenaLane::Compute);
            let (b, tmp_b) = b.scratch(BlockLayout::f16(), v_bh, ArenaLane::Compute);
            let plan = b
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: if dt == DType::Bf16 {
                            "cast_bf16"
                        } else {
                            "cast_f16"
                        },
                        spec_idx: 0,
                        dims: vec![("m", m), ("n", k)],
                        scalars: vec![],
                    },
                    reads: vec![src_a],
                    writes: vec![tmp_a],
                    lane: ArenaLane::Compute,
                    barrier: true,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: if dt == DType::Bf16 {
                            "cast_bf16"
                        } else {
                            "cast_f16"
                        },
                        spec_idx: 0,
                        dims: vec![("m", k), ("n", n)],
                        scalars: vec![],
                    },
                    reads: vec![src_b],
                    writes: vec![tmp_b],
                    lane: ArenaLane::Compute,
                    barrier: true,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: if dt == DType::Bf16 {
                            "bgemm_nt_bf16"
                        } else {
                            "bgemm_nt_h16"
                        },
                        spec_idx: 1,
                        dims: vec![("batch", 1), ("m", m), ("n", n), ("k", k)],
                        scalars: vec![],
                    },
                    reads: vec![tmp_a, tmp_b],
                    writes: vec![dst_c1],
                    lane: ArenaLane::Compute,
                    barrier: true,
                })
                .compile()
                .unwrap();
            let cspec = ops::cast_dtype(dt);
            let specs = vec![
                (cspec.clone(), cspec.schedule),
                (ops::bgemm_dtype(dt, false, true, false, gsched), gsched),
            ];
            let mut cs = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
            let mut ms = State::new(metal.clone(), plan, &specs, Vec::new()).unwrap();
            cs.write_f32(src_a, &a_dat).unwrap();
            cs.write_f32(src_b, &b_dat).unwrap();
            ms.write_f32(src_a, &a_dat).unwrap();
            ms.write_f32(src_b, &b_dat).unwrap();
            cs = cs.run().unwrap();
            ms = ms.run().unwrap();
            let cc = cs.read_f32(dst_c, (m * n) as usize).unwrap();
            let mc = ms.read_f32(dst_c, (m * n) as usize).unwrap();
            let err = cc
                .iter()
                .zip(mc.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1.0e-3, "{name} cpu vs metal max_err={err}");
            eprintln!("lowprec_metal {name}: max_err={err:.2e} ok");
        }
        // Verify deterministic split-K `bgemm_sk_bf16` + `splitk_sum` CPU vs
        // Metal 4 parity.
        let (m, n, k, splits) = (64u32, 64u32, 320u32, 4u32);
        let a_dat: Vec<f32> = (0..(m * k) as usize)
            .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let b_dat: Vec<f32> = (0..(n * k) as usize)
            .map(|i| (((i * 29 + 11) % 89) as f32 - 44.0) * 0.01)
            .collect();
        let gsched = TileSchedule::metal4_tops(64, 64, 4, true);
        let cspec = ops::cast_dtype(DType::Bf16);
        let sspec = ops::splitk_sum();
        let specs = vec![
            (cspec.clone(), cspec.schedule),
            (ops::bgemm_splitk(DType::Bf16, gsched), gsched),
            (sspec.clone(), sspec.schedule),
        ];
        let mut b = PlanBuilder::new("split_k");
        let va = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 4).unwrap();
        let vb = ViewSpec::contiguous(&[u64::from(n), u64::from(k)], 4).unwrap();
        let vah = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 2).unwrap();
        let vbh = ViewSpec::contiguous(&[u64::from(n), u64::from(k)], 2).unwrap();
        let vp = ViewSpec::contiguous(&[u64::from(splits), u64::from(m), u64::from(n)], 4).unwrap();
        let vc = ViewSpec::contiguous(&[u64::from(m), u64::from(n)], 4).unwrap();
        let (nb, src_a) = b.persistent(BlockLayout::f32(), va, Sharding::Replicated);
        let (nb, src_b) = nb.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
        let (nb, dst_c) = nb.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (nb, dst_c1) = nb.linear(dst_c).unwrap();
        let (nb, ah) = nb.scratch(BlockLayout::f16(), vah, ArenaLane::Compute);
        let (nb, bh) = nb.scratch(BlockLayout::f16(), vbh, ArenaLane::Compute);
        let (nb, part) = nb.scratch(BlockLayout::f32(), vp, ArenaLane::Compute);
        b = nb;
        let plan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "cast_bf16",
                    spec_idx: 0,
                    dims: vec![("m", m), ("n", k)],
                    scalars: vec![],
                },
                reads: vec![src_a],
                writes: vec![ah],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "cast_bf16",
                    spec_idx: 0,
                    dims: vec![("m", n), ("n", k)],
                    scalars: vec![],
                },
                reads: vec![src_b],
                writes: vec![bh],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "bgemm_sk_bf16",
                    spec_idx: 1,
                    dims: vec![("splits", splits), ("m", m), ("n", n), ("k", k)],
                    scalars: vec![],
                },
                reads: vec![ah, bh],
                writes: vec![part],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "splitk_sum",
                    spec_idx: 2,
                    dims: vec![("splits", splits), ("inner", m * n)],
                    scalars: vec![],
                },
                reads: vec![part],
                writes: vec![dst_c1],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .compile()
            .unwrap();
        let mut cs = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
        let mut ms = State::new(metal.clone(), plan, &specs, Vec::new()).unwrap();
        cs.write_f32(src_a, &a_dat).unwrap();
        cs.write_f32(src_b, &b_dat).unwrap();
        ms.write_f32(src_a, &a_dat).unwrap();
        ms.write_f32(src_b, &b_dat).unwrap();
        cs = cs.run().unwrap();
        ms = ms.run().unwrap();
        let cc = cs.read_f32(dst_c, (m * n) as usize).unwrap();
        let mc = ms.read_f32(dst_c, (m * n) as usize).unwrap();
        let err = cc
            .iter()
            .zip(mc.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1.0e-2, "splitk_bf16 cpu vs metal max_err={err}");
        eprintln!("lowprec_metal splitk_bf16: max_err={err:.2e} ok");
    }
}
