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

use crate::plan::{CompiledPlan, Ownership, PlanOp, PlanStep, ValId};
use crate::uop::{Access, KernelSpec, TileSchedule};
use semantics::arena::{ARENA_ALIGN, ArenaPlan};
use semantics::profile::StepProfile;

/// Per-step scalar observables returned by resident execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metrics {
    pub loss: f64,
    pub bpb: f64,
    pub tokens: usize,
    pub elapsed_ms: f64,
    pub step: u64,
}

/// Finite/NaN/Inf numerical health summary across resident parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightStats {
    pub finite: bool,
    pub nans: usize,
    pub infs: usize,
    pub max_abs: Vec<(String, f32)>,
}

/// Static descriptor of one named tensor inside a persistent parameter buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub offset: usize,
    pub shape: Vec<usize>,
}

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
pub const CTRL_LEN: usize = 10;
/// Base trunk matrix learning rate slot in the `ctrl` vector.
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
/// Routed MoE expert matrix learning rate slot in the `ctrl` vector.
pub const CTRL_XLR: usize = 8;
/// 1D norm, bias, and site-control learning rate slot in the `ctrl` vector.
pub const CTRL_NLR: usize = 9;

/// Per-group learning rates written into the device-resident `ctrl` vector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupLrs {
    pub trunk: f32,
    pub experts: f32,
    pub embed: f32,
    pub norms: f32,
}

impl GroupLrs {
    #[must_use]
    pub const fn from_pair(lr: f32, elr: f32) -> Self {
        Self {
            trunk: lr,
            experts: lr,
            embed: elr,
            norms: elr,
        }
    }

    #[must_use]
    pub fn scale(self, factor: f32) -> Self {
        Self {
            trunk: self.trunk * factor,
            experts: self.experts * factor,
            embed: self.embed * factor,
            norms: self.norms * factor,
        }
    }

    #[must_use]
    pub fn from_ctrl(ctrl: &[f32]) -> Self {
        Self {
            trunk: ctrl.get(CTRL_LR).copied().unwrap_or(0.0),
            experts: ctrl.get(CTRL_XLR).copied().unwrap_or(0.0),
            embed: ctrl.get(CTRL_ELR).copied().unwrap_or(0.0),
            norms: ctrl.get(CTRL_NLR).copied().unwrap_or(0.0),
        }
    }

    pub fn write_into(self, ctrl: &mut [f32]) {
        ctrl[CTRL_LR] = self.trunk;
        ctrl[CTRL_XLR] = self.experts;
        ctrl[CTRL_ELR] = self.embed;
        ctrl[CTRL_NLR] = self.norms;
    }
}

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
    ) -> Result<(), Self::Err> {
        self.run_prefix(plan, arena, persistent, kernels, prep, plan.steps.len())
    }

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
    ) -> Result<(), Self::Err> {
        let mut prep = self.prepare_plan(plan, pmap, arena, persistent, kernels)?;
        self.run_plan(plan, arena, persistent, kernels, &mut prep)
    }

    /// Execute a previously prepared `plan` in place and return per-kernel
    /// hardware timing spans when supported by the target.
    fn profile_plan(
        &self,
        plan: &CompiledPlan,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
    ) -> Result<StepProfile, Self::Err> {
        self.run_plan(plan, arena, persistent, kernels, prep)?;
        Ok(StepProfile::empty("cpu", 0.0))
    }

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

mod cpu;
mod state;
#[cfg(test)]
mod tests;

pub use cpu::{Cpu, decode_half, encode_half};
pub use state::State;
