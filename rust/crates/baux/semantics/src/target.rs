//! Statically monomorphized compilation and FBIP execution target (`Target`),
//! linear-ownership resident state (`State<T>`), and `#![no_std]` CPU reference
//! oracle (`Cpu`) over verified [`CompiledPlan`] schedules.
//!
//! Zero `dyn`, zero vtables, zero `unsafe`, and zero runtime scratch allocation
//! during execution: every target (`Cpu`, `Metal`, `Cuda`) compiles the exact
//! same [`CompiledPlan`] and [`KernelSpec`]s into one static `Persistent`
//! buffer plus one single-allocation TLSF `Arena`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::semantics::arena::{ARENA_ALIGN, ArenaPlan};
use crate::semantics::bayes_op::lower::{TensorEntry, WeightStats};
use crate::semantics::ir::cpu::eval_kernel;
use crate::semantics::ir::uop::{Access, DType, KernelSpec, TileSchedule};
use crate::semantics::plan::{CompiledPlan, Ownership, PlanOp, PlanStep, ValId};

/// Static byte offsets for every `Ownership::Persistent` root (and aliased
/// `Ownership::Linear` successor) inside one contiguous persistent buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistentMap {
    total: u64,
    offsets: Vec<Option<u64>>,
}

impl PersistentMap {
    /// Compute aligned byte offsets for all persistent roots in `plan`.
    pub fn build(plan: &CompiledPlan) -> Result<Self, String> {
        let n = plan.values.len();
        let mut offsets = vec![None; n];
        let mut cursor = 0u64;
        for desc in &plan.values {
            if matches!(desc.ownership, Ownership::Persistent) {
                let off = cursor.next_multiple_of(ARENA_ALIGN);
                let end = off
                    .checked_add(desc.bytes)
                    .ok_or_else(|| String::from("persistent buffer size overflow"))?;
                offsets[desc.id.0 as usize] = Some(off);
                cursor = end;
            }
        }
        for desc in &plan.values {
            if let Ownership::Linear(src) = desc.ownership {
                let root = root_val(plan, src)?;
                offsets[desc.id.0 as usize] = offsets[root.0 as usize];
            }
        }
        Ok(Self {
            total: cursor.next_multiple_of(ARENA_ALIGN).max(ARENA_ALIGN),
            offsets,
        })
    }

    /// Total aligned persistent allocation size in bytes.
    pub const fn total_bytes(&self) -> u64 {
        self.total
    }

    /// Byte offset of `id` inside the persistent buffer, or `None` if scratch.
    pub fn offset(&self, id: ValId) -> Option<u64> {
        self.offsets.get(id.0 as usize).copied().flatten()
    }
}

/// Follow `Ownership::Linear` chains back to their `Ownership::Persistent`
/// root.
pub fn root_val(plan: &CompiledPlan, mut id: ValId) -> Result<ValId, String> {
    let limit = plan.values.len();
    for _ in 0..=limit {
        let desc = plan
            .values
            .get(id.0 as usize)
            .ok_or_else(|| format!("ValId({}) out of range", id.0))?;
        match desc.ownership {
            Ownership::Persistent => return Ok(id),
            Ownership::Linear(parent) => id = parent,
            Ownership::Scratch => {
                return Err(format!(
                    "ValId({}) resolves to Scratch, not Persistent",
                    id.0
                ));
            }
        }
    }
    Err(String::from(
        "cyclic Ownership::Linear chain in CompiledPlan",
    ))
}

/// Resolved storage location for one SSA [`ValId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageRef {
    Persistent { offset: u64, bytes: u64 },
    Scratch { slot: u32, offset: u64, bytes: u64 },
}

/// Resolve an SSA [`ValId`] to its exact persistent or scratch byte span.
pub fn resolve_val(
    plan: &CompiledPlan,
    pmap: &PersistentMap,
    id: ValId,
) -> Result<StorageRef, String> {
    let desc = plan
        .values
        .get(id.0 as usize)
        .ok_or_else(|| format!("ValId({}) out of range", id.0))?;
    match desc.ownership {
        Ownership::Persistent | Ownership::Linear(_) => {
            let offset = pmap
                .offset(id)
                .ok_or_else(|| format!("persistent ValId({}) missing offset", id.0))?;
            Ok(StorageRef::Persistent {
                offset,
                bytes: desc.bytes,
            })
        }
        Ownership::Scratch => {
            let offset = plan
                .arena
                .flat_offset(id.0)
                .ok_or_else(|| format!("scratch ValId({}) missing arena slot", id.0))?;
            Ok(StorageRef::Scratch {
                slot: id.0,
                offset,
                bytes: desc.bytes,
            })
        }
    }
}

/// Resolve `step.reads` / `step.writes` into positional buffer bindings
/// matching `spec.bufs` so every target (`Cpu`, `Metal`, `Cuda`) binds
/// identically.
///
/// When `spec.bufs` declares `Access::ReadWrite` slots, `same_root` read/write
/// pairs bind to those slots first; any remaining linear in-place pairs stay
/// split across `Access::Read` and `Access::Write` slots.
pub fn bind_step(
    spec: &KernelSpec,
    step: &PlanStep,
    plan: &CompiledPlan,
) -> Result<Vec<ValId>, String> {
    let same_root = |a: ValId, b: ValId| -> bool {
        a == b
            || matches!(
                (root_val(plan, a), root_val(plan, b)),
                (Ok(ra), Ok(rb)) if ra == rb
            )
    };
    let need_rw = spec
        .bufs
        .iter()
        .filter(|b| matches!(b.access, Access::ReadWrite))
        .count();
    let mut rw_vals = Vec::with_capacity(need_rw);
    let mut paired_w = vec![false; step.writes.len()];
    let mut read_only = Vec::new();
    for &r in &step.reads {
        if rw_vals.len() < need_rw
            && let Some(wi) = step
                .writes
                .iter()
                .enumerate()
                .position(|(idx, &w)| !paired_w[idx] && same_root(r, w))
        {
            paired_w[wi] = true;
            rw_vals.push(r);
        } else {
            read_only.push(r);
        }
    }
    let mut write_only = Vec::new();
    for (idx, &w) in step.writes.iter().enumerate() {
        if !paired_w[idx] {
            write_only.push(w);
        }
    }
    let (mut ri, mut wi, mut rwi) = (0usize, 0usize, 0usize);
    let mut bound = Vec::with_capacity(spec.bufs.len());
    for buf in &spec.bufs {
        let id = match buf.access {
            Access::Read => {
                let v = read_only.get(ri).copied().ok_or_else(|| {
                    format!(
                        "step for '{}' missing Read buffer '{}'",
                        spec.name, buf.name
                    )
                })?;
                ri += 1;
                v
            }
            Access::Write => {
                let v = write_only.get(wi).copied().ok_or_else(|| {
                    format!(
                        "step for '{}' missing Write buffer '{}'",
                        spec.name, buf.name
                    )
                })?;
                wi += 1;
                v
            }
            Access::ReadWrite => {
                let v = rw_vals.get(rwi).copied().ok_or_else(|| {
                    format!(
                        "step for '{}' missing ReadWrite buffer '{}'",
                        spec.name, buf.name
                    )
                })?;
                rwi += 1;
                v
            }
        };
        bound.push(id);
    }
    if ri != read_only.len() || wi != write_only.len() || rwi != rw_vals.len() {
        return Err(format!(
            "step for '{}' has unbound buffers (read {}/{}, write {}/{}, rw {}/{})",
            spec.name,
            ri,
            read_only.len(),
            wi,
            write_only.len(),
            rwi,
            rw_vals.len()
        ));
    }
    Ok(bound)
}

/// Number of `f32` lanes in a persistent device-resident step-control vector.
pub const CTRL_LEN: usize = 8;
/// Base learning rate slot in the `ctrl` vector.
pub const CTRL_LR: usize = 0;
/// Embedding / readout learning rate slot in the `ctrl` vector.
pub const CTRL_ELR: usize = 1;
/// Accumulation flag (`0.0` on step 0, `1.0` after) in the `ctrl` vector.
pub const CTRL_ACC: usize = 2;
/// Streaming block phase counter in the `ctrl` vector.
pub const CTRL_PHASE: usize = 3;
/// Pre-commit `StepGuard` scale multiplier (`0.0` skips update) in `ctrl`.
pub const CTRL_SCALE: usize = 4;
/// EMA momentum coefficient slot in the `ctrl` vector.
pub const CTRL_BETA: usize = 5;
/// Decoupled weight decay slot in the `ctrl` vector.
pub const CTRL_DECAY: usize = 6;
/// Regularization ridge slot in the `ctrl` vector.
pub const CTRL_RIDGE: usize = 7;

/// Immutable pre-resolved storage bindings for one [`PlanStep`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundStep {
    Kernel {
        spec_idx: usize,
        refs: Vec<StorageRef>,
    },
    Repeat {
        trips: u32,
        body: Vec<BoundStep>,
    },
}

fn resolve_steps(
    steps: &[PlanStep],
    plan: &CompiledPlan,
    pmap: &PersistentMap,
    specs: &[&KernelSpec],
) -> Result<Vec<BoundStep>, String> {
    let mut out = Vec::with_capacity(steps.len());
    for step in steps {
        match &step.op {
            PlanOp::Kernel { spec_idx, .. } => {
                let spec = specs
                    .get(*spec_idx)
                    .ok_or_else(|| format!("kernel spec_idx {spec_idx} out of range"))?;
                let bound = bind_step(spec, step, plan)?;
                let mut refs = Vec::with_capacity(bound.len());
                for vid in bound {
                    refs.push(resolve_val(plan, pmap, vid)?);
                }
                out.push(BoundStep::Kernel {
                    spec_idx: *spec_idx,
                    refs,
                });
            }
            PlanOp::Repeat { trips, body, .. } => {
                out.push(BoundStep::Repeat {
                    trips: *trips,
                    body: resolve_steps(body, plan, pmap, specs)?,
                });
            }
            _ => return Err(format!("target does not support op {:?}", step.op)),
        }
    }
    Ok(out)
}

/// Pre-resolve every [`PlanOp::Kernel`] and [`PlanOp::Repeat`] step in `plan`
/// once against `pmap` and `specs` so repeated executions skip `bind_step` and
/// `resolve_val`.
pub fn resolve_plan(
    plan: &CompiledPlan,
    pmap: &PersistentMap,
    specs: &[&KernelSpec],
) -> Result<Vec<BoundStep>, String> {
    resolve_steps(&plan.steps, plan, pmap, specs)
}

/// Statically monomorphized compilation and FBIP execution target (`Cpu`,
/// `Metal`, `Cuda`).
pub trait Target {
    type Arena;
    type Persistent;
    type Kernel;
    type Prepared;
    type Err: From<String>;

    /// Allocate one single-buffer TLSF scratch arena matching `plan`.
    fn allocate_arena(&self, plan: &ArenaPlan) -> Result<Self::Arena, Self::Err>;

    /// Allocate one zero-initialized contiguous persistent buffer of `bytes`.
    fn allocate_persistent(&self, bytes: u64) -> Result<Self::Persistent, Self::Err>;

    /// Compile one canonical [`KernelSpec`] under `sched` for this target.
    fn compile_kernel(
        &self,
        spec: &KernelSpec,
        sched: TileSchedule,
    ) -> Result<Self::Kernel, Self::Err>;

    /// Compile all `(spec, sched)` pairs used by `plan` for this target.
    /// Targets with external assemblers (such as CUDA `tileiras`) override
    /// this to skip unused specs, specialize static alignment once, and
    /// assemble independent kernels in parallel before binding to the device.
    fn compile_kernels(
        &self,
        _plan: &CompiledPlan,
        specs: &[(KernelSpec, TileSchedule)],
    ) -> Result<Vec<Self::Kernel>, Self::Err> {
        let mut kernels = Vec::with_capacity(specs.len());
        for (spec, sched) in specs {
            kernels.push(self.compile_kernel(spec, *sched)?);
        }
        Ok(kernels)
    }

    /// Pre-resolve immutable arena/persistent bindings (and optionally capture
    /// a device execution graph) once during [`State::new`].
    fn prepare_plan(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        arena: &Self::Arena,
        persistent: &Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<Self::Prepared, Self::Err>;

    /// Execute a previously prepared `plan` in place using `prep`.
    fn run_plan(
        &self,
        plan: &CompiledPlan,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
    ) -> Result<(), Self::Err>;

    /// Execute only the first `steps` steps of a prepared `plan` without
    /// running the tail (e.g. forward-only evaluation with zero optimizer or
    /// dual mutation).
    fn run_prefix(
        &self,
        plan: &CompiledPlan,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
        steps: usize,
    ) -> Result<(), Self::Err>;

    /// Execute `plan` inside `arena` over `persistent` using compiled
    /// `kernels`.
    fn execute(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<(), Self::Err>;

    /// Copy persistent bytes `[offset..offset + dst.len()]` to host memory.
    fn read_persistent(
        &self,
        persistent: &Self::Persistent,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Self::Err>;

    /// Copy host bytes `src` into persistent storage starting at `offset`.
    fn write_persistent(
        &self,
        persistent: &mut Self::Persistent,
        offset: u64,
        src: &[u8],
    ) -> Result<(), Self::Err>;
}

/// Exact `#![no_std]` IEEE-754 binary16 decode to `f32`.
pub fn decode_half(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// Exact `#![no_std]` round-to-nearest-even `f32` encode to IEEE-754 binary16.
pub fn encode_half(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        let nan_bit = if frac != 0 { 0x0200 } else { 0 };
        return sign | 0x7c00 | nan_bit | ((frac >> 13) as u16);
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7c00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let shift = (14 - unbiased) as u32;
        let full = frac | 0x0080_0000;
        let lsb = (full >> shift) & 1;
        let round_bias = (1u32 << (shift - 1)) - 1 + lsb;
        let mant = (full + round_bias) >> shift;
        return sign | (mant as u16);
    }
    let lsb = (frac >> 13) & 1;
    let round = (frac + 0x0000_0fff + lsb) >> 13;
    if round >= 0x0400 {
        sign | (((unbiased + 1) as u16) << 10)
    } else {
        sign | ((unbiased as u16) << 10) | (round as u16)
    }
}

fn slice_bytes<'a>(
    store: StorageRef,
    arena: &'a [u8],
    persistent: &'a [u8],
) -> Result<&'a [u8], String> {
    let (buf, off, len) = match store {
        StorageRef::Persistent { offset, bytes } => (persistent, offset as usize, bytes as usize),
        StorageRef::Scratch { offset, bytes, .. } => (arena, offset as usize, bytes as usize),
    };
    let end = off
        .checked_add(len)
        .ok_or_else(|| String::from("storage slice overflow"))?;
    buf.get(off..end)
        .ok_or_else(|| format!("storage span {off}..{end} exceeds buffer len {}", buf.len()))
}

fn slice_mut<'a>(
    store: StorageRef,
    arena: &'a mut [u8],
    persistent: &'a mut [u8],
) -> Result<&'a mut [u8], String> {
    let (buf, off, len) = match store {
        StorageRef::Persistent { offset, bytes } => (persistent, offset as usize, bytes as usize),
        StorageRef::Scratch { offset, bytes, .. } => (arena, offset as usize, bytes as usize),
    };
    let end = off
        .checked_add(len)
        .ok_or_else(|| String::from("storage slice overflow"))?;
    let total = buf.len();
    buf.get_mut(off..end)
        .ok_or_else(|| format!("storage span {off}..{end} exceeds buffer len {total}"))
}

fn load_f32(raw: &[u8], dtype: DType) -> Result<Vec<f32>, String> {
    match dtype {
        DType::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        DType::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| decode_half(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        DType::Bf16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 | DType::U32 | DType::I32 => {
            Err(format!("unsupported float buffer dtype {dtype:?} on Cpu"))
        }
    }
}

fn load_u32(raw: &[u8]) -> Vec<u32> {
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn store_f32(vals: &[f32], dtype: DType, dst: &mut [u8]) -> Result<(), String> {
    match dtype {
        DType::F32 => {
            if dst.len() < vals.len() * 4 {
                return Err(format!(
                    "f32 output buffer too small: {} < {}",
                    dst.len(),
                    vals.len() * 4
                ));
            }
            for (i, &v) in vals.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        DType::F16 => {
            if dst.len() < vals.len() * 2 {
                return Err(format!(
                    "f16 output buffer too small: {} < {}",
                    dst.len(),
                    vals.len() * 2
                ));
            }
            for (i, &v) in vals.iter().enumerate() {
                dst[i * 2..(i + 1) * 2].copy_from_slice(&encode_half(v).to_le_bytes());
            }
            Ok(())
        }
        DType::Bf16 => {
            if dst.len() < vals.len() * 2 {
                return Err(format!(
                    "bf16 output buffer too small: {} < {}",
                    dst.len(),
                    vals.len() * 2
                ));
            }
            for (i, &v) in vals.iter().enumerate() {
                let bits = v.to_bits();
                let bf = if v.is_nan() {
                    ((bits >> 16) as u16) | 0x0040
                } else {
                    let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                    (round >> 16) as u16
                };
                dst[i * 2..(i + 1) * 2].copy_from_slice(&bf.to_le_bytes());
            }
            Ok(())
        }
        DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 | DType::U32 | DType::I32 => {
            Err(format!("cannot store f32 values into {dtype:?}"))
        }
    }
}

/// `#![no_std]` CPU reference target interpreting [`CompiledPlan`] through
/// `baux::semantics::ir::cpu::eval_kernel`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cpu;

fn run_cpu(
    steps: &[PlanStep],
    prep: &[BoundStep],
    arena: &mut [u8],
    persistent: &mut [u8],
    kernels: &[KernelSpec],
) -> Result<(), String> {
    for (step, bound) in steps.iter().zip(prep.iter()) {
        match (&step.op, bound) {
            (PlanOp::Kernel { dims, scalars, .. }, BoundStep::Kernel { spec_idx, refs }) => {
                let spec = &kernels[*spec_idx];
                let mut f32_bufs: Vec<Vec<f32>> = Vec::with_capacity(spec.bufs.len());
                let mut u32_bufs: Vec<Vec<u32>> = Vec::with_capacity(spec.bufs.len());
                for (bp, &store) in spec.bufs.iter().zip(refs.iter()) {
                    let raw = slice_bytes(store, arena, persistent)?;
                    match bp.dtype {
                        DType::F32 | DType::F16 | DType::Bf16 => {
                            f32_bufs.push(load_f32(raw, bp.dtype)?);
                            u32_bufs.push(Vec::new());
                        }
                        DType::U32 | DType::I32 => {
                            f32_bufs.push(Vec::new());
                            u32_bufs.push(load_u32(raw));
                        }
                        DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => {
                            return Err(format!(
                                "Cpu target does not execute {:?} buffers",
                                bp.dtype
                            ));
                        }
                    }
                }
                eval_kernel(spec, dims, scalars, &mut f32_bufs, &u32_bufs)?;
                for ((bp, &store), vals) in spec.bufs.iter().zip(refs.iter()).zip(f32_bufs.iter()) {
                    if matches!(bp.access, Access::Write | Access::ReadWrite) {
                        let dst = slice_mut(store, arena, persistent)?;
                        store_f32(vals, bp.dtype, dst)?;
                    }
                }
            }
            (PlanOp::Repeat { trips, body, .. }, BoundStep::Repeat { body: b_body, .. }) => {
                for _ in 0..*trips {
                    run_cpu(body, b_body, arena, persistent, kernels)?;
                }
            }
            _ => return Err(format!("Cpu target does not support op {:?}", step.op)),
        }
    }
    Ok(())
}

impl Target for Cpu {
    type Arena = Vec<u8>;
    type Persistent = Vec<u8>;
    type Kernel = KernelSpec;
    type Prepared = Vec<BoundStep>;
    type Err = String;

    fn allocate_arena(&self, plan: &ArenaPlan) -> Result<Self::Arena, Self::Err> {
        let (_, _, total) = plan.lane_bases();
        Ok(vec![0u8; total as usize])
    }

    fn allocate_persistent(&self, bytes: u64) -> Result<Self::Persistent, Self::Err> {
        Ok(vec![0u8; (bytes.max(ARENA_ALIGN)) as usize])
    }

    fn compile_kernel(
        &self,
        spec: &KernelSpec,
        sched: TileSchedule,
    ) -> Result<Self::Kernel, Self::Err> {
        let mut cloned = spec.clone();
        cloned.schedule = sched;
        cloned.validate()?;
        Ok(cloned)
    }

    fn prepare_plan(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        _arena: &Self::Arena,
        _persistent: &Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<Self::Prepared, Self::Err> {
        let refs: Vec<&KernelSpec> = kernels.iter().collect();
        resolve_plan(plan, pmap, &refs)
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
                "Cpu run_prefix steps {steps} exceeds plan len {}",
                plan.steps.len()
            ));
        }
        run_cpu(
            &plan.steps[..steps],
            &prep[..steps],
            arena,
            persistent,
            kernels,
        )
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
            .ok_or_else(|| String::from("persistent read overflow"))?;
        let src = persistent.get(start..end).ok_or_else(|| {
            format!(
                "read {start}..{end} exceeds persistent len {}",
                persistent.len()
            )
        })?;
        dst.copy_from_slice(src);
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
            .ok_or_else(|| String::from("persistent write overflow"))?;
        let total = persistent.len();
        let dst = persistent
            .get_mut(start..end)
            .ok_or_else(|| format!("write {start}..{end} exceeds persistent len {total}"))?;
        dst.copy_from_slice(src);
        Ok(())
    }
}

/// Pure FBIP linear-ownership resident state over any compiled [`Target`].
///
/// `prep` is declared before `arena`, `persistent`, and `kernels` so captured
/// device execution graphs drop before the backing buffers and modules.
pub struct State<T: Target> {
    prep: T::Prepared,
    target: T,
    plan: CompiledPlan,
    pmap: PersistentMap,
    arena: T::Arena,
    persistent: T::Persistent,
    kernels: Vec<T::Kernel>,
    entries: Vec<TensorEntry>,
    step: u64,
}

impl<T: Target> State<T> {
    /// Compile `specs` for `target`, allocate the single persistent and single
    /// TLSF scratch buffers required by `plan`, and pre-resolve every step.
    pub fn new(
        target: T,
        plan: CompiledPlan,
        specs: &[(KernelSpec, TileSchedule)],
        entries: Vec<TensorEntry>,
    ) -> Result<Self, T::Err> {
        let pmap = PersistentMap::build(&plan).map_err(T::Err::from)?;
        let arena = target.allocate_arena(&plan.arena)?;
        let persistent = target.allocate_persistent(pmap.total_bytes())?;
        let kernels = target.compile_kernels(&plan, specs)?;
        let prep = target.prepare_plan(&plan, &pmap, &arena, &persistent, &kernels)?;
        Ok(Self {
            prep,
            target,
            plan,
            pmap,
            arena,
            persistent,
            kernels,
            entries,
            step: 0,
        })
    }

    /// Linear-ownership FBIP transition: consumes `self`, executes `plan`
    /// in place over `persistent` and `arena`, and returns the updated `State`.
    pub fn run(mut self) -> Result<Self, T::Err> {
        self.target.run_plan(
            &self.plan,
            &mut self.arena,
            &mut self.persistent,
            &self.kernels,
            &mut self.prep,
        )?;
        self.step = self.step.saturating_add(1);
        Ok(self)
    }

    /// Execute only the first `steps` steps of `plan` without advancing `step`.
    pub fn run_prefix(mut self, steps: usize) -> Result<Self, T::Err> {
        if steps > self.plan.steps.len() {
            return Err(T::Err::from(format!(
                "run_prefix steps {steps} exceeds plan len {}",
                self.plan.steps.len()
            )));
        }
        self.target.run_prefix(
            &self.plan,
            &mut self.arena,
            &mut self.persistent,
            &self.kernels,
            &mut self.prep,
            steps,
        )?;
        Ok(self)
    }

    /// Read raw bytes of persistent [`ValId`] into `dst`.
    pub fn read_val(&self, id: ValId, dst: &mut [u8]) -> Result<(), T::Err> {
        let desc = self
            .plan
            .values
            .get(id.0 as usize)
            .ok_or_else(|| T::Err::from(format!("ValId({}) out of range", id.0)))?;
        if (dst.len() as u64) > desc.bytes {
            return Err(T::Err::from(format!(
                "ValId({}) read {} B exceeds value size {} B",
                id.0,
                dst.len(),
                desc.bytes
            )));
        }
        let offset = self
            .pmap
            .offset(id)
            .ok_or_else(|| T::Err::from(format!("ValId({}) is not persistent", id.0)))?;
        self.target.read_persistent(&self.persistent, offset, dst)
    }

    /// Write raw bytes `src` into persistent [`ValId`].
    pub fn write_val(&mut self, id: ValId, src: &[u8]) -> Result<(), T::Err> {
        let desc = self
            .plan
            .values
            .get(id.0 as usize)
            .ok_or_else(|| T::Err::from(format!("ValId({}) out of range", id.0)))?;
        if (src.len() as u64) > desc.bytes {
            return Err(T::Err::from(format!(
                "ValId({}) write {} B exceeds value size {} B",
                id.0,
                src.len(),
                desc.bytes
            )));
        }
        let offset = self
            .pmap
            .offset(id)
            .ok_or_else(|| T::Err::from(format!("ValId({}) is not persistent", id.0)))?;
        self.target
            .write_persistent(&mut self.persistent, offset, src)
    }

    /// Write a slice of `f32` values into persistent [`ValId`].
    pub fn write_f32(&mut self, id: ValId, vals: &[f32]) -> Result<(), T::Err> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_val(id, &raw)
    }

    /// Write a slice of `u32` values into persistent [`ValId`].
    pub fn write_u32(&mut self, id: ValId, vals: &[u32]) -> Result<(), T::Err> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_val(id, &raw)
    }

    /// Read `len` `f32` values from persistent [`ValId`].
    pub fn read_f32(&self, id: ValId, len: usize) -> Result<Vec<f32>, T::Err> {
        let mut raw = vec![0u8; len * 4];
        self.read_val(id, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Read `len` `u32` values from persistent [`ValId`].
    pub fn read_u32(&self, id: ValId, len: usize) -> Result<Vec<u32>, T::Err> {
        let mut raw = vec![0u8; len * 4];
        self.read_val(id, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Audit all named FP16 persistent tensors for NaN/Inf and `max_abs`.
    pub fn stats_half(&self, base_val: ValId) -> Result<WeightStats, T::Err> {
        let base_off = self
            .pmap
            .offset(base_val)
            .ok_or_else(|| T::Err::from(format!("ValId({}) is not persistent", base_val.0)))?;
        let mut nans = 0usize;
        let mut infs = 0usize;
        let mut max_abs = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let elems: usize = entry.shape.iter().product();
            let mut raw = vec![0u8; elems * 2];
            self.target.read_persistent(
                &self.persistent,
                base_off + (entry.offset * 2) as u64,
                &mut raw,
            )?;
            let mut mx = 0.0f32;
            for chunk in raw.chunks_exact(2) {
                let v = decode_half(u16::from_le_bytes([chunk[0], chunk[1]]));
                if v.is_nan() {
                    nans += 1;
                } else if v.is_infinite() {
                    infs += 1;
                } else {
                    mx = mx.max(v.abs());
                }
            }
            max_abs.push((entry.name.clone(), mx));
        }
        Ok(WeightStats {
            finite: nans == 0 && infs == 0,
            nans,
            infs,
            max_abs,
        })
    }

    /// Target-independent SafeTensors serialization of all named FP16 tensors.
    pub fn encode_safetensors(&self, base_val: ValId) -> Result<Vec<u8>, T::Err> {
        let base_off = self
            .pmap
            .offset(base_val)
            .ok_or_else(|| T::Err::from(format!("ValId({}) is not persistent", base_val.0)))?;
        let mut header = String::from("{");
        let mut data_off = 0usize;
        let mut payloads = Vec::with_capacity(self.entries.len());
        for (i, entry) in self.entries.iter().enumerate() {
            let elems: usize = entry.shape.iter().product();
            let byte_len = elems * 2;
            let mut raw = vec![0u8; byte_len];
            self.target.read_persistent(
                &self.persistent,
                base_off + (entry.offset * 2) as u64,
                &mut raw,
            )?;
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{}\":{{\"dtype\":\"F16\",\"shape\":{:?},\"data_offsets\":[{},{}]}}",
                entry.name,
                entry.shape,
                data_off,
                data_off + byte_len
            ));
            data_off += byte_len;
            payloads.push(raw);
        }
        header.push('}');
        let mut out = Vec::with_capacity(8 + header.len() + data_off);
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for raw in payloads {
            out.extend_from_slice(&raw);
        }
        Ok(out)
    }

    pub fn plan(&self) -> &CompiledPlan {
        &self.plan
    }

    pub fn persistent_map(&self) -> &PersistentMap {
        &self.pmap
    }

    pub fn entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    pub const fn step(&self) -> u64 {
        self.step
    }

    pub fn arena(&self) -> &T::Arena {
        &self.arena
    }

    pub fn persistent(&self) -> &T::Persistent {
        &self.persistent
    }

    pub fn kernels(&self) -> &[T::Kernel] {
        &self.kernels
    }

    pub fn target(&self) -> &T {
        &self.target
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
    use crate::semantics::ir::ops;
    use crate::semantics::plan::{PlanBuilder, Sharding};

    #[test]
    fn cpu_chain() {
        let (m, n, k) = (4u32, 4u32, 4u32);
        let vx = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 4).unwrap();
        let vw = ViewSpec::contiguous(&[u64::from(k), u64::from(n)], 4).unwrap();
        let vg = ViewSpec::contiguous(&[u64::from(k)], 4).unwrap();
        let vy = ViewSpec::contiguous(&[u64::from(m), u64::from(n)], 4).unwrap();
        let vs = ViewSpec::contiguous(&[u64::from(m)], 4).unwrap();

        let (b, x_id) =
            PlanBuilder::new("cpu_chain").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
        let (b, g_id) = b.persistent(BlockLayout::f32(), vg, Sharding::Replicated);
        let (b, w_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, t_id) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
        let (b, out0) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
        let (b, out1) = b.linear(out0).unwrap();
        let (b, ss_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
        let (b, xn_id) = b.scratch(BlockLayout::f32(), vx, ArenaLane::Compute);
        let (b, pred_id) = b.scratch(BlockLayout::f32(), vy, ArenaLane::Compute);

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

        let sched = TileSchedule::default();
        let specs = vec![
            (ops::rms_norm(), sched),
            (ops::bgemm(false, false, false, sched), sched),
            (ops::huber_loss(), sched),
        ];
        let mut state = State::new(Cpu, plan, &specs, Vec::new()).unwrap();

        let x_data = [1.0f32; 16];
        let g_data = [1.0f32; 4];
        let w_data = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let t_data = [0.0f32; 16];
        let pack =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        state.write_val(x_id, &pack(&x_data)).unwrap();
        state.write_val(g_id, &pack(&g_data)).unwrap();
        state.write_val(w_id, &pack(&w_data)).unwrap();
        state.write_val(t_id, &pack(&t_data)).unwrap();

        let state = state.run().unwrap();
        assert_eq!(state.step(), 1);
        let mut raw = vec![0u8; 64];
        state.read_val(out0, &mut raw).unwrap();
        let loss: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for v in loss {
            assert!(
                (v - 0.5).abs() < 1.0e-4,
                "expected Huber(1.0, 0.0) ~= 0.5, got {v}"
            );
        }
    }

    #[test]
    fn val_bounds() {
        let v1 = ViewSpec::contiguous(&[1], 4).unwrap();
        let v4 = ViewSpec::contiguous(&[4], 4).unwrap();
        let (b, a) =
            PlanBuilder::new("bounds").persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, c_id) = b.persistent(BlockLayout::f32(), v4, Sharding::Replicated);
        let (b, c1) = b.linear(c_id).unwrap();
        let plan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "axpby",
                    spec_idx: 0,
                    dims: vec![("m", 1), ("n", 4)],
                    scalars: vec![2.0, 0.0, 1.0],
                },
                reads: vec![c_id, c_id],
                writes: vec![c1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .compile()
            .unwrap();
        let specs = vec![(ops::axpby(), TileSchedule::default())];
        let mut st = State::new(Cpu, plan, &specs, Vec::new()).unwrap();
        st.write_f32(a, &[7.0]).unwrap();
        st.write_f32(c_id, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        // Oversized write/read on `a` (4 B) must fail without corrupting
        // `c_id`.
        assert!(st.write_f32(a, &[9.0, 9.0]).is_err());
        assert!(st.read_f32(a, 2).is_err());
        assert_eq!(st.read_f32(c_id, 4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        // `run_prefix(0)` runs zero steps and leaves `step() == 0` and `c_id`
        // unchanged.
        st = st.run_prefix(0).unwrap();
        assert_eq!(st.step(), 0);
        assert_eq!(st.read_f32(c_id, 4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(st.run_prefix(2).is_err());
    }
}
