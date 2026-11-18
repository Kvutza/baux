//! Algorithm-agnostic pure SSA execution plan (`ExecPlan` / `CompiledPlan`)
//! connecting 3-lane TLSF arena planning (`arena`) with intra-epoch memory
//! hazard verification (`hazard`) (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Enforces four compile-time invariants without runtime allocation or
//! interior mutability:
//! - Bounds, SSA well-formedness, and strict single-use linearity for in-place
//!   persistent buffer updates (`Ownership::Linear`).
//! - Intra-epoch RAW/WAR/WAW hazard checking across persistent roots and
//!   per-lane scratch arena byte spans (`baux::semantics::hazard::flush`).
//! - Automatic scratch liveness extraction and 3-lane `O(1)` bitmap-TLSF arena
//!   planning (`Compute`, `Copy`, `Collective`) with disjointness verification.
//! - Extent-free kernel cache keys (`StepKey`) derived from `SpecBits` and
//!   power-of-two `anchor_size` buckets.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use baux::semantics::arena::{
    ARENA_ALIGN, ArenaLane, ArenaPlan, ArenaSlot, BlockLayout, LiveSpan, SpecBits, ViewSpec,
    anchor_size,
};
use baux::semantics::hazard::{Access as HazardAccess, flush as hazard_flush};

/// Dense SSA value handle within a [`PlanBuilder`] or [`CompiledPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValId(pub u32);

/// Storage lifetime and aliasing contract for an SSA value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ownership {
    /// Long-lived external or resident buffer allocated outside the scratch
    /// arena.
    Persistent,
    /// Single-use linear in-place successor aliasing the persistent root of
    /// `ValId`.
    Linear(ValId),
    /// Transient intermediate buffer statically placed in the TLSF scratch
    /// arena.
    Scratch,
}

/// Logical sharding tag across a device mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sharding {
    Replicated,
    Shard(u8),
}

/// Collective communication primitive executed on [`ArenaLane::Collective`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CollectiveOp {
    AllReduce,
    ReduceScatter,
    AllGather,
    AllToAll,
    RingSwap,
}

/// Algorithm-agnostic operation descriptor for one step of an [`ExecPlan`].
#[derive(Clone, Debug, PartialEq)]
pub enum PlanOp {
    Kernel {
        name: &'static str,
        spec_idx: usize,
        dims: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
    },
    Opaque {
        name: &'static str,
        symbol: &'static str,
    },
    Collective {
        kind: CollectiveOp,
        axis: u8,
    },
    Indirect {
        name: &'static str,
        grid_val: ValId,
        spec_idx: usize,
    },
    Repeat {
        name: &'static str,
        trips: u32,
        body: Vec<PlanStep>,
    },
}

/// Static value metadata resolved into a [`CompiledPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValDesc {
    pub id: ValId,
    pub bytes: u64,
    pub layout: BlockLayout,
    pub view: ViewSpec,
    pub ownership: Ownership,
    pub lane: ArenaLane,
    pub sharding: Sharding,
    pub epoch: u32,
}

/// One linearized dispatch or collective step inside an execution plan.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanStep {
    pub op: PlanOp,
    pub reads: Vec<ValId>,
    pub writes: Vec<ValId>,
    pub lane: ArenaLane,
    /// When `true`, inserts a memory barrier before this step, flushing the
    /// open hazard epoch.
    pub barrier: bool,
}

/// Extent-free specialization and shape-bucket cache key for one [`PlanStep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepKey {
    pub spec_bits: SpecBits,
    pub anchor: u64,
}

/// Verified, statically arena-planned SSA execution plan.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledPlan {
    pub name: &'static str,
    pub values: Vec<ValDesc>,
    pub steps: Vec<PlanStep>,
    pub arena: ArenaPlan,
    pub persistent_bytes: u64,
    pub step_keys: Vec<StepKey>,
}

/// Canonical alias for a verified [`CompiledPlan`].
pub type ExecPlan = CompiledPlan;

impl CompiledPlan {
    /// Assigned TLSF scratch [`ArenaSlot`] for `id`, or `None` for persistent
    /// or unused values.
    pub fn slot_of(&self, id: ValId) -> Option<ArenaSlot> {
        self.arena.slot_of(id.0)
    }

    /// Total peak scratch arena bytes across all execution lanes.
    pub fn scratch_bytes(&self) -> u64 {
        self.arena.peak_bytes
    }

    /// Persistent and constant per-chunk scratch byte budget across `chunks`
    /// streaming invocations (`(persistent_bytes, arena.peak_bytes)`).
    pub fn chunk_budget(&self, _chunks: u32) -> (u64, u64) {
        (self.persistent_bytes, self.arena.peak_bytes)
    }

    /// Number of active memory barriers across top-level steps.
    #[must_use]
    pub fn barrier_count(&self) -> usize {
        self.steps.iter().filter(|s| s.barrier).count()
    }

    /// Drop redundant `barrier = true` flags that protect no intra-epoch
    /// RAW/WAR/WAW hazard across persistent roots or per-lane scratch arena
    /// spans, re-verifying zero hazards with
    /// [`baux::semantics::hazard::flush`].
    ///
    /// Returns the number of eliminated barriers.
    pub fn minimize_barriers(&mut self) -> Result<usize, String> {
        let (roots, _) = resolve_roots(&self.values)?;
        let mut slot_map: Vec<Option<ArenaSlot>> = vec![None; self.values.len()];
        for &slot in &self.arena.slots {
            slot_map[slot.id as usize] = Some(slot);
        }
        let removed = minimize_seq(&mut self.steps, 1, &self.values, &roots, &slot_map);
        check_hazards(&self.steps, &mut self.values, &roots, &slot_map)?;
        Ok(removed)
    }
}

/// Pure functional FBIP builder for constructing and verifying a
/// [`CompiledPlan`].
#[derive(Clone, Debug, PartialEq)]
pub struct PlanBuilder {
    name: &'static str,
    values: Vec<ValDesc>,
    steps: Vec<PlanStep>,
    error: Option<String>,
}

impl PlanBuilder {
    /// Create an empty plan builder named `name`.
    #[must_use]
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            values: Vec::new(),
            steps: Vec::new(),
            error: None,
        }
    }

    /// Declare a persistent resident tensor buffer with block-scaled `layout`,
    /// strided `view`, and mesh `sharding`.
    #[must_use]
    pub fn persistent(
        mut self,
        layout: BlockLayout,
        view: ViewSpec,
        sharding: Sharding,
    ) -> (Self, ValId) {
        let id = ValId(self.values.len() as u32);
        let bytes = match view.numel().and_then(|n| layout.total_bytes(n)) {
            Some(b) => b,
            None => {
                if self.error.is_none() {
                    self.error = Some(format!(
                        "persistent value v{} has invalid layout or overflowing element count",
                        id.0
                    ));
                }
                0
            }
        };
        self.values.push(ValDesc {
            id,
            bytes,
            layout,
            view,
            ownership: Ownership::Persistent,
            lane: ArenaLane::Compute,
            sharding,
            epoch: 0,
        });
        (self, id)
    }

    /// Declare a transient scratch buffer placed in `lane`'s TLSF arena.
    #[must_use]
    pub fn scratch(
        mut self,
        layout: BlockLayout,
        view: ViewSpec,
        lane: ArenaLane,
    ) -> (Self, ValId) {
        let id = ValId(self.values.len() as u32);
        let bytes = match view.numel().and_then(|n| layout.total_bytes(n)) {
            Some(b) => b,
            None => {
                if self.error.is_none() {
                    self.error = Some(format!(
                        "scratch value v{} has invalid layout or overflowing element count",
                        id.0
                    ));
                }
                0
            }
        };
        self.values.push(ValDesc {
            id,
            bytes,
            layout,
            view,
            ownership: Ownership::Scratch,
            lane,
            sharding: Sharding::Replicated,
            epoch: 0,
        });
        (self, id)
    }

    /// Declare a linear in-place successor aliasing `src`'s persistent buffer.
    pub fn linear(mut self, src: ValId) -> Result<(Self, ValId), String> {
        let Some(&base) = self.values.get(src.0 as usize) else {
            return Err(format!("linear source v{} does not exist", src.0));
        };
        if matches!(base.ownership, Ownership::Scratch) {
            return Err(format!(
                "cannot create linear successor of scratch value v{}",
                src.0
            ));
        }
        let id = ValId(self.values.len() as u32);
        self.values.push(ValDesc {
            id,
            bytes: base.bytes,
            layout: base.layout,
            view: base.view,
            ownership: Ownership::Linear(src),
            lane: base.lane,
            sharding: base.sharding,
            epoch: base.epoch,
        });
        Ok((self, id))
    }

    /// Append one linearized [`PlanStep`] to the plan.
    #[must_use]
    pub fn step(mut self, step: PlanStep) -> Self {
        self.steps.push(step);
        self
    }

    /// Number of steps appended so far.
    #[must_use]
    pub fn step_count(&self) -> usize {
        self.steps.len()
    }

    /// Number of active barriers appended so far.
    #[must_use]
    pub fn barrier_count(&self) -> usize {
        self.steps.iter().filter(|s| s.barrier).count()
    }

    /// Read-only view of declared SSA values.
    #[must_use]
    pub fn values(&self) -> &[ValDesc] {
        &self.values
    }

    /// Read-only view of appended steps.
    #[must_use]
    pub fn steps(&self) -> &[PlanStep] {
        &self.steps
    }

    /// Replace the step list after an IR optimization pass (e.g. kernel
    /// fusion).
    #[must_use]
    pub fn with_steps(mut self, steps: Vec<PlanStep>) -> Self {
        self.steps = steps;
        self
    }

    /// Verify linearity, bounds, intra-epoch memory hazards, 3-lane TLSF arena
    /// disjointness, minimal hazard-derived barriers, and extent-free cache
    /// keys, producing a [`CompiledPlan`].
    pub fn compile(self) -> Result<CompiledPlan, String> {
        if let Some(err) = self.error {
            return Err(err);
        }
        if self.values.len() > u32::MAX as usize || self.steps.len() > u32::MAX as usize {
            return Err(String::from("plan exceeds u32 value or step capacity"));
        }

        let mut values = self.values;
        let steps = self.steps;
        let n_vals = values.len();

        let (roots, persistent_bytes) = resolve_roots(&values)?;

        // Pass 1: Bounds, SSA well-formedness, single-use linearity, and
        // scratch liveness intervals [first, last].
        let mut liveness = Liveness {
            written_at: vec![None; n_vals],
            consumed_at: vec![None; n_vals],
            first_use: vec![None; n_vals],
            last_use: vec![None; n_vals],
        };

        for (step_idx, step) in steps.iter().enumerate() {
            check_liveness(step, step_idx as u32, false, &values, &mut liveness)?;
        }

        // Pass 2: Automatic scratch liveness + 3-lane TLSF arena planning.
        let mut spans: Vec<LiveSpan> = Vec::new();
        for i in 0..n_vals {
            if !matches!(values[i].ownership, Ownership::Scratch) {
                continue;
            }
            if let (Some(first), Some(last)) = (liveness.first_use[i], liveness.last_use[i]) {
                let d = values[i];
                let span = match d.lane {
                    ArenaLane::Compute => LiveSpan::new(d.id.0, d.bytes, first, last),
                    ArenaLane::Copy => LiveSpan::copy(d.id.0, d.bytes, first, last),
                    ArenaLane::Collective => LiveSpan::collective(d.id.0, d.bytes, first, last),
                };
                spans.push(span);
            }
        }

        let arena = ArenaPlan::solve_tlsf(&spans, ARENA_ALIGN);
        if !arena.verify_disjoint(&spans) {
            return Err(String::from("TLSF arena disjointness verification failed"));
        }

        let mut slot_map: Vec<Option<ArenaSlot>> = vec![None; n_vals];
        for &slot in &arena.slots {
            slot_map[slot.id as usize] = Some(slot);
        }

        // Pass 3: Intra-epoch RAW/WAR/WAW hazard check + barrier epoch stamps.
        check_hazards(&steps, &mut values, &roots, &slot_map)?;

        // Pass 4: Extent-free specialization & anchor cache keys.
        let step_keys: Vec<StepKey> = steps.iter().map(|s| step_key(s, &values)).collect();

        let mut plan = CompiledPlan {
            name: self.name,
            values,
            steps,
            arena,
            persistent_bytes,
            step_keys,
        };
        plan.minimize_barriers()?;
        Ok(plan)
    }
}

struct Liveness {
    written_at: Vec<Option<u32>>,
    consumed_at: Vec<Option<u32>>,
    first_use: Vec<Option<u32>>,
    last_use: Vec<Option<u32>>,
}

fn check_liveness(
    step: &PlanStep,
    s: u32,
    multi_trip: bool,
    values: &[ValDesc],
    lv: &mut Liveness,
) -> Result<(), String> {
    let n_vals = values.len();
    for rid in step_reads(step) {
        let r = rid.0 as usize;
        if r >= n_vals {
            return Err(format!("step {s}: read value v{} does not exist", rid.0));
        }
        if let Some(c) = lv.consumed_at[r] {
            return Err(format!(
                "step {s}: reads consumed linear value v{} (consumed at step {c})",
                rid.0
            ));
        }
        match values[r].ownership {
            Ownership::Scratch => {
                if lv.written_at[r].is_none() {
                    return Err(format!(
                        "step {s}: reads unwritten scratch value v{}",
                        rid.0
                    ));
                }
                lv.first_use[r] = Some(lv.first_use[r].map_or(s, |f| f.min(s)));
                lv.last_use[r] = Some(lv.last_use[r].map_or(s, |l| l.max(s)));
            }
            Ownership::Linear(_) => {
                if lv.written_at[r].is_none() {
                    return Err(format!("step {s}: reads unwritten linear value v{}", rid.0));
                }
            }
            Ownership::Persistent => {}
        }
    }

    for (wi, &wid) in step.writes.iter().enumerate() {
        let w = wid.0 as usize;
        if w >= n_vals {
            return Err(format!("step {s}: write value v{} does not exist", wid.0));
        }
        if step.writes[..wi].contains(&wid) {
            return Err(format!("step {s}: duplicate write to value v{}", wid.0));
        }
        if let Some(c) = lv.consumed_at[w] {
            return Err(format!(
                "step {s}: writes consumed value v{} (consumed at step {c})",
                wid.0
            ));
        }
        match values[w].ownership {
            Ownership::Scratch => {
                if lv.written_at[w].is_none() {
                    lv.written_at[w] = Some(s);
                }
                lv.first_use[w] = Some(lv.first_use[w].map_or(s, |f| f.min(s)));
                lv.last_use[w] = Some(lv.last_use[w].map_or(s, |l| l.max(s)));
            }
            Ownership::Linear(src) => {
                if multi_trip {
                    return Err(format!(
                        "step {s}: linear write v{} is disallowed inside multi-trip Repeat",
                        wid.0
                    ));
                }
                let src_idx = src.0 as usize;
                if lv.written_at[w].is_some() {
                    return Err(format!(
                        "step {s}: linear value v{} written more than once",
                        wid.0
                    ));
                }
                if matches!(values[src_idx].ownership, Ownership::Linear(_))
                    && lv.written_at[src_idx].is_none()
                {
                    return Err(format!(
                        "step {s}: linear value v{} consumes unwritten linear source v{}",
                        wid.0, src.0
                    ));
                }
                if step.writes.contains(&src) {
                    return Err(format!(
                        "step {s}: writes both linear source v{} and successor v{}",
                        src.0, wid.0
                    ));
                }
                if let Some(prev) = lv.consumed_at[src_idx] {
                    return Err(format!(
                        "step {s}: linear source v{} already consumed at step {prev}",
                        src.0
                    ));
                }
                lv.written_at[w] = Some(s);
                lv.consumed_at[src_idx] = Some(s);
            }
            Ownership::Persistent => {}
        }
    }

    if let PlanOp::Repeat { name, trips, body } = &step.op {
        if *trips == 0 {
            return Err(format!("step {s}: Repeat '{name}' must have trips >= 1"));
        }
        let inner_multi = multi_trip || *trips > 1;
        for inner in body {
            check_liveness(inner, s, inner_multi, values, lv)?;
        }
    }
    Ok(())
}

/// Resolve each value's persistent root ID (`None` for scratch), reject any
/// duplicate linear successor of the same source, and sum persistent bytes.
fn resolve_roots(values: &[ValDesc]) -> Result<(Vec<Option<u32>>, u64), String> {
    let n = values.len();
    let mut roots: Vec<Option<u32>> = vec![None; n];
    let mut linear_child: Vec<Option<u32>> = vec![None; n];
    let mut persistent_bytes = 0u64;

    for (i, desc) in values.iter().enumerate() {
        if desc.id.0 as usize != i {
            return Err(format!(
                "value descriptor {} has mismatched id v{}",
                i, desc.id.0
            ));
        }
        match desc.ownership {
            Ownership::Persistent => {
                roots[i] = Some(desc.id.0);
                persistent_bytes = persistent_bytes
                    .checked_add(desc.bytes)
                    .ok_or_else(|| String::from("persistent byte total overflow"))?;
            }
            Ownership::Linear(src) => {
                let s = src.0 as usize;
                if s >= i {
                    return Err(format!(
                        "linear value v{} references invalid or forward source v{}",
                        desc.id.0, src.0
                    ));
                }
                let Some(root) = roots[s] else {
                    return Err(format!(
                        "linear value v{} cannot alias scratch source v{}",
                        desc.id.0, src.0
                    ));
                };
                if let Some(prev) = linear_child[s] {
                    return Err(format!(
                        "linear source v{} consumed more than once (v{prev} and v{})",
                        src.0, desc.id.0
                    ));
                }
                linear_child[s] = Some(desc.id.0);
                roots[i] = Some(root);
            }
            Ownership::Scratch => {
                roots[i] = None;
            }
        }
    }

    Ok((roots, persistent_bytes))
}

/// Distinct synthetic buffer identifier for each isolated scratch arena lane.
///
/// Persistent root IDs are `u32` values (`<= u32::MAX as u64`), so `u64::MAX`,
/// `u64::MAX - 1`, and `u64::MAX - 2` can never collide with persistent roots.
const fn scratch_buffer(lane: ArenaLane) -> u64 {
    match lane {
        ArenaLane::Compute => u64::MAX,
        ArenaLane::Copy => u64::MAX - 1,
        ArenaLane::Collective => u64::MAX - 2,
    }
}

/// Collect all values read by `step`, including the indirect grid buffer of
/// [`PlanOp::Indirect`].
fn step_reads(step: &PlanStep) -> Vec<ValId> {
    let mut reads = step.reads.clone();
    if let PlanOp::Indirect { grid_val, .. } = step.op
        && !reads.contains(&grid_val)
    {
        reads.push(grid_val);
    }
    reads
}

fn step_accesses(
    step: &PlanStep,
    values: &[ValDesc],
    roots: &[Option<u32>],
    slot_map: &[Option<ArenaSlot>],
    out: &mut Vec<HazardAccess>,
) {
    for rid in step_reads(step) {
        let idx = rid.0 as usize;
        if let Some(root) = roots[idx] {
            out.push(HazardAccess {
                buffer: u64::from(root),
                start: 0,
                end: values[idx].bytes,
                write: false,
            });
        } else if let Some(slot) = slot_map[idx] {
            out.push(HazardAccess {
                buffer: scratch_buffer(slot.lane),
                start: slot.offset,
                end: slot.offset.saturating_add(slot.bytes),
                write: false,
            });
        }
    }
    for &wid in &step.writes {
        let idx = wid.0 as usize;
        if let Some(root) = roots[idx] {
            out.push(HazardAccess {
                buffer: u64::from(root),
                start: 0,
                end: values[idx].bytes,
                write: true,
            });
        } else if let Some(slot) = slot_map[idx] {
            out.push(HazardAccess {
                buffer: scratch_buffer(slot.lane),
                start: slot.offset,
                end: slot.offset.saturating_add(slot.bytes),
                write: true,
            });
        }
    }
    if let PlanOp::Repeat { body, .. } = &step.op {
        for inner in body {
            step_accesses(inner, values, roots, slot_map, out);
        }
    }
}

fn stamp_writes(step: &PlanStep, values: &mut [ValDesc], epoch: u32) {
    for &wid in &step.writes {
        values[wid.0 as usize].epoch = epoch;
    }
    if let PlanOp::Repeat { body, .. } = &step.op {
        for inner in body {
            stamp_writes(inner, values, epoch);
        }
    }
}

fn check_repeat(
    body: &[PlanStep],
    trips: u32,
    name: &str,
    outer_idx: usize,
    values: &[ValDesc],
    roots: &[Option<u32>],
    slot_map: &[Option<ArenaSlot>],
) -> Result<(), String> {
    let mut active: Vec<HazardAccess> = Vec::new();
    for (bi, step) in body.iter().enumerate() {
        if step.barrier {
            active.clear();
        }
        let mut pending = Vec::new();
        step_accesses(step, values, roots, slot_map, &mut pending);
        if hazard_flush(&active, &pending) {
            return Err(format!(
                "step {outer_idx}: intra-trip memory hazard in Repeat '{name}' at body step {bi} without barrier"
            ));
        }
        if let PlanOp::Repeat {
            name: nested,
            trips: ntrips,
            body: nbody,
        } = &step.op
        {
            check_repeat(nbody, *ntrips, nested, outer_idx, values, roots, slot_map)?;
        }
        active.extend_from_slice(&pending);
    }
    if trips > 1 && !body.is_empty() && !body[0].barrier {
        let mut tail = active;
        for (bi, step) in body.iter().enumerate() {
            if bi > 0 && step.barrier {
                break;
            }
            let mut pending = Vec::new();
            step_accesses(step, values, roots, slot_map, &mut pending);
            if hazard_flush(&tail, &pending) {
                return Err(format!(
                    "step {outer_idx}: cross-trip wrap-around hazard in Repeat '{name}' without barrier"
                ));
            }
            tail.extend_from_slice(&pending);
        }
    }
    Ok(())
}

fn is_sync(op: &PlanOp) -> bool {
    matches!(
        op,
        PlanOp::Collective { .. } | PlanOp::Indirect { .. } | PlanOp::Repeat { .. }
    )
}

fn minimize_seq(
    steps: &mut [PlanStep],
    wrap_trips: u32,
    values: &[ValDesc],
    roots: &[Option<u32>],
    slot_map: &[Option<ArenaSlot>],
) -> usize {
    let mut removed = 0usize;
    for step in steps.iter_mut() {
        if let PlanOp::Repeat { trips, body, .. } = &mut step.op {
            removed += minimize_seq(body, *trips, values, roots, slot_map);
        }
    }

    let mut active: Vec<HazardAccess> = Vec::new();
    let mut epoch_lane: Option<ArenaLane> = None;

    for (idx, step) in steps.iter_mut().enumerate() {
        let mut pending = Vec::new();
        step_accesses(step, values, roots, slot_map, &mut pending);
        let special = is_sync(&step.op);
        let cross_lane = epoch_lane.is_some_and(|l| l != step.lane);
        let hazard = hazard_flush(&active, &pending);

        let defer_head = idx == 0 && wrap_trips > 1;
        if step.barrier && !defer_head && !special && !cross_lane && !hazard {
            step.barrier = false;
            removed += 1;
        }

        if step.barrier {
            active.clear();
            epoch_lane = Some(step.lane);
        } else if epoch_lane.is_none() {
            epoch_lane = Some(step.lane);
        }
        active.extend_from_slice(&pending);
    }

    if wrap_trips > 1 && !steps.is_empty() && steps[0].barrier {
        let mut need_wrap = is_sync(&steps[0].op) || epoch_lane.is_some_and(|l| l != steps[0].lane);
        if !need_wrap {
            let mut tail = active;
            for (bi, step) in steps.iter().enumerate() {
                if bi > 0 && step.barrier {
                    break;
                }
                let mut pending = Vec::new();
                step_accesses(step, values, roots, slot_map, &mut pending);
                if hazard_flush(&tail, &pending) {
                    need_wrap = true;
                    break;
                }
                tail.extend_from_slice(&pending);
            }
        }
        if !need_wrap {
            steps[0].barrier = false;
            removed += 1;
        }
    }
    removed
}

/// Enforce intra-epoch RAW/WAR/WAW hazard freedom across persistent roots and
/// per-lane TLSF scratch slots using [`baux::semantics::hazard::flush`].
fn check_hazards(
    steps: &[PlanStep],
    values: &mut [ValDesc],
    roots: &[Option<u32>],
    slot_map: &[Option<ArenaSlot>],
) -> Result<(), String> {
    let mut active: Vec<HazardAccess> = Vec::new();
    let mut epoch = 0u32;

    for (step_idx, step) in steps.iter().enumerate() {
        if step.barrier {
            active.clear();
            epoch = epoch.saturating_add(1);
        }

        let mut pending: Vec<HazardAccess> = Vec::new();
        step_accesses(step, values, roots, slot_map, &mut pending);

        if hazard_flush(&active, &pending) {
            return Err(format!(
                "step {step_idx}: intra-epoch memory hazard in epoch {epoch} without barrier"
            ));
        }

        if let PlanOp::Repeat { name, trips, body } = &step.op {
            check_repeat(body, *trips, name, step_idx, values, roots, slot_map)?;
        }

        active.extend_from_slice(&pending);
        stamp_writes(step, values, epoch);
    }

    Ok(())
}

fn first_val(step: &PlanStep) -> Option<ValId> {
    step.writes
        .first()
        .copied()
        .or_else(|| step.reads.first().copied())
        .or_else(|| match &step.op {
            PlanOp::Indirect { grid_val, .. } => Some(*grid_val),
            PlanOp::Repeat { body, .. } => body.iter().find_map(first_val),
            _ => None,
        })
}

/// Compute the extent-free [`StepKey`] from a step's primary output (or first
/// input) [`ViewSpec`].
fn step_key(step: &PlanStep, values: &[ValDesc]) -> StepKey {
    match first_val(step) {
        Some(vid) => {
            let view = &values[vid.0 as usize].view;
            StepKey {
                spec_bits: SpecBits::from_view(view, 4),
                anchor: anchor_size(view.numel().unwrap_or(0), 64, 1_048_576),
            }
        }
        None => StepKey {
            spec_bits: SpecBits::default(),
            anchor: anchor_size(0, 64, 1_048_576),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baux::semantics::memory::overlaps;

    fn kernel_step(
        name: &'static str,
        spec_idx: usize,
        reads: Vec<ValId>,
        writes: Vec<ValId>,
        barrier: bool,
    ) -> PlanStep {
        PlanStep {
            op: PlanOp::Kernel {
                name,
                spec_idx,
                dims: vec![("m", 4096)],
                scalars: vec![1.0],
            },
            reads,
            writes,
            lane: ArenaLane::Compute,
            barrier,
        }
    }

    #[test]
    fn plan_linearity() {
        let view = ViewSpec::contiguous(&[1024, 512], 2).unwrap();
        let bytes = BlockLayout::f16().total_bytes(1024 * 512).unwrap();

        // 1. Valid single-use linear chain across barrier epochs.
        let (b, p0) = PlanBuilder::new("linear_ok").persistent(
            BlockLayout::f16(),
            view,
            Sharding::Replicated,
        );
        let (b, p1) = b.linear(p0).unwrap();
        let (b, p2) = b.linear(p1).unwrap();
        let b = b
            .step(kernel_step("update_a", 0, vec![p0], vec![p1], false))
            .step(kernel_step("update_b", 1, vec![p1], vec![p2], true));
        let plan = b.compile().unwrap();
        assert_eq!(plan.persistent_bytes, bytes);
        assert_eq!(plan.values[p1.0 as usize].epoch, 0);
        assert_eq!(plan.values[p2.0 as usize].epoch, 1);
        assert_eq!(plan.slot_of(p0), None);
        assert_eq!(plan.slot_of(p1), None);

        // 2. Double-consume of p0 rejected.
        let (b, p0) = PlanBuilder::new("double_linear").persistent(
            BlockLayout::f16(),
            view,
            Sharding::Replicated,
        );
        let (b, p1) = b.linear(p0).unwrap();
        let (b, p2) = b.linear(p0).unwrap();
        let b = b
            .step(kernel_step("first", 0, vec![p0], vec![p1], false))
            .step(kernel_step("second", 1, vec![p0], vec![p2], true));
        assert!(b.compile().is_err());

        // 3. Post-update read of consumed p0 rejected even after a barrier.
        let (b, p0) = PlanBuilder::new("use_after").persistent(
            BlockLayout::f16(),
            view,
            Sharding::Replicated,
        );
        let (b, p1) = b.linear(p0).unwrap();
        let (b, s0) = b.scratch(BlockLayout::f16(), view, ArenaLane::Compute);
        let b = b
            .step(kernel_step("update", 0, vec![p0], vec![p1], false))
            .step(kernel_step("stale_read", 1, vec![p0], vec![s0], true));
        assert!(b.compile().is_err());

        // 4. Same-epoch hazard on persistent root without barrier rejected.
        let (b, p0) = PlanBuilder::new("no_barrier").persistent(
            BlockLayout::f16(),
            view,
            Sharding::Replicated,
        );
        let (b, p1) = b.linear(p0).unwrap();
        let (b, s0) = b.scratch(BlockLayout::f16(), view, ArenaLane::Compute);
        let b = b
            .step(kernel_step("write_p1", 0, vec![p0], vec![p1], false))
            .step(kernel_step("read_p1", 1, vec![p1], vec![s0], false));
        assert!(b.compile().is_err());

        // 5. Linear successor of scratch and unwritten scratch reads rejected.
        let (b, s0) =
            PlanBuilder::new("bad_scratch").scratch(BlockLayout::f16(), view, ArenaLane::Compute);
        assert!(b.clone().linear(s0).is_err());
        let (b, out) = b.persistent(BlockLayout::f16(), view, Sharding::Replicated);
        let b = b.step(kernel_step("read_uninit", 0, vec![s0], vec![out], false));
        assert!(b.compile().is_err());
    }

    #[test]
    fn plan_tlsf() {
        let mib = 1024u64 * 1024;
        let v_small = ViewSpec::contiguous(&[4096, 1024], 2).unwrap(); // 8 MiB
        let v_wide = ViewSpec::contiguous(&[4096, 2048], 2).unwrap(); // 16 MiB

        let (b, x) = PlanBuilder::new("transformer_6").persistent(
            BlockLayout::f16(),
            v_small,
            Sharding::Replicated,
        );
        let (b, out) = b.persistent(BlockLayout::f16(), v_small, Sharding::Replicated);
        let (b, s_rms) = b.scratch(BlockLayout::f16(), v_small, ArenaLane::Compute);
        let (b, s_gemm) = b.scratch(BlockLayout::f16(), v_wide, ArenaLane::Compute);
        let (b, s_res) = b.scratch(BlockLayout::f16(), v_small, ArenaLane::Compute);
        let (b, s_attn) = b.scratch(BlockLayout::f16(), v_wide, ArenaLane::Compute);
        let (b, s_moe) = b.scratch(BlockLayout::f16(), v_small, ArenaLane::Compute);

        let b = b
            .step(kernel_step("rms", 0, vec![x], vec![s_rms], false))
            .step(kernel_step("gemm", 1, vec![s_rms], vec![s_gemm], true))
            .step(kernel_step(
                "residual",
                2,
                vec![x, s_gemm],
                vec![s_res],
                true,
            ))
            .step(kernel_step("attn", 3, vec![s_res], vec![s_attn], true))
            .step(kernel_step("moe", 4, vec![s_attn], vec![s_moe], true))
            .step(kernel_step("head", 5, vec![s_moe], vec![out], true));

        let plan = b.compile().unwrap();
        assert_eq!(plan.steps.len(), 6);
        assert_eq!(plan.step_keys.len(), 6);
        assert_eq!(plan.persistent_bytes, 16 * mib);
        assert_eq!(plan.arena.raw_bytes, 56 * mib);
        assert_eq!(plan.scratch_bytes(), 24 * mib);
        assert!(
            plan.arena.reuse_ratio() > 1.5,
            "reuse_ratio={}",
            plan.arena.reuse_ratio()
        );

        for sid in [s_rms, s_gemm, s_res, s_attn, s_moe] {
            let slot = plan.slot_of(sid).expect("scratch value has arena slot");
            assert_eq!(slot.lane, ArenaLane::Compute);
            assert_eq!(slot.offset % ARENA_ALIGN, 0);
            assert_eq!(slot.bytes, plan.values[sid.0 as usize].bytes);
        }
        assert_eq!(plan.slot_of(x), None);
        assert_eq!(plan.slot_of(out), None);
    }

    #[test]
    fn plan_lanes() {
        let mib = 1024u64 * 1024;
        let view = ViewSpec::contiguous(&[1024, 512], 2).unwrap(); // 1 MiB

        let (b, x) = PlanBuilder::new("three_lanes").persistent(
            BlockLayout::f16(),
            view,
            Sharding::Shard(0),
        );
        let (b, out) = b.persistent(BlockLayout::f16(), view, Sharding::Shard(0));
        let (b, c_stage) = b.scratch(BlockLayout::f16(), view, ArenaLane::Copy);
        let (b, comp_buf) = b.scratch(BlockLayout::f16(), view, ArenaLane::Compute);
        let (b, ring_a) = b.scratch(BlockLayout::f16(), view, ArenaLane::Collective);
        let (b, ring_b) = b.scratch(BlockLayout::f16(), view, ArenaLane::Collective);

        let b = b
            .step(PlanStep {
                op: PlanOp::Opaque {
                    name: "prefetch",
                    symbol: "dma_copy",
                },
                reads: vec![x],
                writes: vec![c_stage],
                lane: ArenaLane::Copy,
                barrier: false,
            })
            .step(kernel_step(
                "attn_local",
                0,
                vec![c_stage],
                vec![comp_buf],
                true,
            ))
            .step(PlanStep {
                op: PlanOp::Collective {
                    kind: CollectiveOp::RingSwap,
                    axis: 0,
                },
                reads: vec![comp_buf],
                writes: vec![ring_a],
                lane: ArenaLane::Collective,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Collective {
                    kind: CollectiveOp::RingSwap,
                    axis: 0,
                },
                reads: vec![ring_a],
                writes: vec![ring_b],
                lane: ArenaLane::Collective,
                barrier: true,
            })
            .step(kernel_step("merge_ring", 1, vec![ring_b], vec![out], true));

        let plan = b.compile().unwrap();
        assert_eq!(plan.arena.compute_peak, mib);
        assert_eq!(plan.arena.copy_peak, mib);
        assert_eq!(plan.arena.collective_peak, 2 * mib);
        assert_eq!(plan.scratch_bytes(), 4 * mib);

        let sc = plan.slot_of(comp_buf).unwrap();
        let sp = plan.slot_of(c_stage).unwrap();
        let sa = plan.slot_of(ring_a).unwrap();
        let sb = plan.slot_of(ring_b).unwrap();
        assert_eq!(sc.lane, ArenaLane::Compute);
        assert_eq!(sp.lane, ArenaLane::Copy);
        assert_eq!(sa.lane, ArenaLane::Collective);
        assert_eq!(sb.lane, ArenaLane::Collective);
        assert!(!overlaps(
            sa.offset,
            sa.offset + sa.bytes,
            sb.offset,
            sb.offset + sb.bytes,
        ));

        // Concurrent same-epoch writes across all three isolated lanes succeed.
        let (b, x) = PlanBuilder::new("concurrent_lanes").persistent(
            BlockLayout::f16(),
            view,
            Sharding::Shard(0),
        );
        let (b, s_comp) = b.scratch(BlockLayout::f16(), view, ArenaLane::Compute);
        let (b, s_copy) = b.scratch(BlockLayout::f16(), view, ArenaLane::Copy);
        let (b, s_coll) = b.scratch(BlockLayout::f16(), view, ArenaLane::Collective);
        let b = b
            .step(kernel_step("comp", 0, vec![x], vec![s_comp], false))
            .step(PlanStep {
                op: PlanOp::Opaque {
                    name: "copy",
                    symbol: "dma",
                },
                reads: vec![x],
                writes: vec![s_copy],
                lane: ArenaLane::Copy,
                barrier: false,
            })
            .step(PlanStep {
                op: PlanOp::Collective {
                    kind: CollectiveOp::RingSwap,
                    axis: 0,
                },
                reads: vec![x],
                writes: vec![s_coll],
                lane: ArenaLane::Collective,
                barrier: false,
            });
        let conc = b.compile().unwrap();
        assert_eq!(conc.arena.compute_peak, mib);
        assert_eq!(conc.arena.copy_peak, mib);
        assert_eq!(conc.arena.collective_peak, mib);
    }

    #[test]
    fn plan_stream() {
        let mib = 1024u64 * 1024;
        // 1M-context MXFP4 KV cache: 256 chunks x 4096 tokens = 1_048_576.
        let kv_view = ViewSpec::contiguous(&[3, 1_048_576, 64, 2], 1).unwrap();
        let chunk_tok = ViewSpec::contiguous(&[4096, 1024], 2).unwrap(); // 8 MiB
        let qkv_view = ViewSpec::contiguous(&[4096, 1536], 2).unwrap(); // 12 MiB
        let kv_chunk = ViewSpec::contiguous(&[3, 4096, 64, 2], 1).unwrap(); // 816 KiB MXFP4
        let ffn_view = ViewSpec::contiguous(&[4096, 2048], 2).unwrap(); // 16 MiB
        let grid_view = ViewSpec::contiguous(&[3], 4).unwrap(); // 12 B indirect grid

        let (b, kv0) = PlanBuilder::new("stream_kv").persistent(
            BlockLayout::mx_fp4(),
            kv_view,
            Sharding::Shard(0),
        );
        let (b, kv1) = b.linear(kv0).unwrap();
        let (b, chunk_in) = b.scratch(BlockLayout::f16(), chunk_tok, ArenaLane::Copy);
        let (b, qkv_buf) = b.scratch(BlockLayout::f16(), qkv_view, ArenaLane::Compute);
        let (b, kv_tile) = b.scratch(BlockLayout::mx_fp4(), kv_chunk, ArenaLane::Compute);
        let (b, grid_buf) = b.scratch(BlockLayout::f32(), grid_view, ArenaLane::Compute);
        let (b, attn_out) = b.scratch(BlockLayout::f16(), chunk_tok, ArenaLane::Compute);
        let (b, ffn_buf) = b.scratch(BlockLayout::f16(), ffn_view, ArenaLane::Compute);
        let (b, chunk_out) = b.scratch(BlockLayout::f16(), chunk_tok, ArenaLane::Compute);

        let b = b
            .step(PlanStep {
                op: PlanOp::Opaque {
                    name: "load_chunk",
                    symbol: "dma_chunk",
                },
                reads: vec![],
                writes: vec![chunk_in],
                lane: ArenaLane::Copy,
                barrier: false,
            })
            .step(kernel_step(
                "qkv_proj",
                0,
                vec![chunk_in],
                vec![qkv_buf],
                true,
            ))
            .step(kernel_step(
                "quant_kv",
                1,
                vec![qkv_buf],
                vec![kv_tile, grid_buf],
                true,
            ))
            .step(kernel_step(
                "kv_append",
                2,
                vec![kv0, kv_tile],
                vec![kv1],
                true,
            ))
            .step(PlanStep {
                op: PlanOp::Indirect {
                    name: "chunk_attn",
                    grid_val: grid_buf,
                    spec_idx: 3,
                },
                reads: vec![qkv_buf, kv1],
                writes: vec![attn_out],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(kernel_step(
                "chunk_ffn",
                4,
                vec![attn_out],
                vec![ffn_buf],
                true,
            ))
            .step(kernel_step(
                "chunk_out",
                5,
                vec![ffn_buf],
                vec![chunk_out],
                true,
            ));

        let plan = b.compile().unwrap();
        let (pers_1, scratch_1) = plan.chunk_budget(1);
        let (pers_256, scratch_256) = plan.chunk_budget(256);

        assert_eq!(pers_1, 204 * mib);
        assert_eq!(pers_256, 204 * mib);
        assert_eq!(scratch_1, scratch_256);
        assert!(
            scratch_256 < 64 * mib,
            "chunk scratch={} MiB",
            scratch_256 / mib
        );

        // Extent-free specialization invariance across chunk sizes (4096 vs
        // 16384).
        let big_tok = ViewSpec::contiguous(&[16_384, 1024], 2).unwrap();
        assert_eq!(
            plan.step_keys[0].spec_bits,
            SpecBits::from_view(&big_tok, 4)
        );
    }

    #[test]
    fn min_barriers() {
        let view = ViewSpec::contiguous(&[256, 64], 4).unwrap();
        let (b, x) =
            PlanBuilder::new("min_bar").persistent(BlockLayout::f32(), view, Sharding::Replicated);
        let (b, y) = b.persistent(BlockLayout::f32(), view, Sharding::Replicated);
        let (b, z) = b.persistent(BlockLayout::f32(), view, Sharding::Replicated);
        let (b, s0) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
        let (b, s1) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
        let (b, s2) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
        let (b, c0) = b.scratch(BlockLayout::f32(), view, ArenaLane::Copy);

        let b = b
            // Step 0: leading barrier is redundant.
            .step(kernel_step("par_0", 0, vec![x], vec![s0], true))
            // Step 1: independent parallel write to s1 (no hazard with s0 or x) -> barrier dropped!
            .step(kernel_step("par_1", 0, vec![x], vec![s1], true))
            // Step 2: independent parallel write to s2 -> barrier dropped!
            .step(kernel_step("par_2", 0, vec![x], vec![s2], true))
            // Step 3: RAW hazard on s0 -> barrier MUST stay true!
            .step(kernel_step("raw_s0", 1, vec![s0], vec![y], true))
            // Step 4: WAR hazard on x (step 0..2 read x; Wait: step 3 flushed epoch, so read y then
            // write y). Step 4 reads s1, writes z (disjoint from step 3's s0/y -> barrier
            // dropped!).
            .step(kernel_step("par_z", 1, vec![s1], vec![z], true))
            // Step 5: WAR hazard on s1? No, step 4 read s1; write s1 -> WAR hazard! Barrier MUST
            // stay true!
            .step(kernel_step("war_s1", 2, vec![s2], vec![s1], true))
            // Step 6: WAW hazard on s1 -> barrier MUST stay true!
            .step(kernel_step("waw_s1", 2, vec![x], vec![s1], true))
            // Step 7: Cross-lane transition to Copy -> barrier MUST stay true!
            .step(PlanStep {
                op: PlanOp::Opaque {
                    name: "dma",
                    symbol: "copy",
                },
                reads: vec![x],
                writes: vec![c0],
                lane: ArenaLane::Copy,
                barrier: true,
            });

        assert_eq!(b.barrier_count(), 8);
        let mut plan = b.compile().unwrap();
        // Steps 0, 1, 2, 4 dropped (4 eliminated); steps 3 (RAW), 5 (WAR),
        // 6 (WAW), 7 (cross-lane) strictly preserved!
        assert!(!plan.steps[0].barrier);
        assert!(!plan.steps[1].barrier);
        assert!(!plan.steps[2].barrier);
        assert!(plan.steps[3].barrier);
        assert!(!plan.steps[4].barrier);
        assert!(plan.steps[5].barrier);
        assert!(plan.steps[6].barrier);
        assert!(plan.steps[7].barrier);
        assert_eq!(plan.barrier_count(), 4);
        // Idempotent second pass removes 0 barriers.
        assert_eq!(plan.minimize_barriers().unwrap(), 0);
    }

    #[test]
    fn plan_repeat() {
        use crate::semantics::ir::uop::{
            Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf, sp,
        };
        use crate::semantics::target::{Cpu, State};

        let n = 16u32;
        let view = ViewSpec::contiguous(&[u64::from(n)], 4).unwrap();
        let d_n = Dim::Sym("n");
        let spec_a = KernelSpec {
            name: "step_a",
            dims: vec!["n"],
            bufs: vec![
                buf("x", DType::F32, Shape::Vec(d_n), Access::Read),
                buf("tmp", DType::F32, Shape::Vec(d_n), Access::Write),
            ],
            scalars: vec![sp("a"), sp("b")],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: Dim::Lit(1),
                cols: d_n,
                stores: vec![(1, Expr::fma(Expr::mat(0), Expr::param(0), Expr::param(1)))],
            },
        };
        let spec_b = KernelSpec {
            name: "step_b",
            dims: vec!["n"],
            bufs: vec![
                buf("tmp", DType::F32, Shape::Vec(d_n), Access::Read),
                buf("x", DType::F32, Shape::Vec(d_n), Access::Write),
            ],
            scalars: vec![sp("c")],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: Dim::Lit(1),
                cols: d_n,
                stores: vec![(1, Expr::mul(Expr::mat(0), Expr::param(0)))],
            },
        };

        let mk_a = |x: ValId, tmp: ValId, barrier: bool| PlanStep {
            op: PlanOp::Kernel {
                name: "step_a",
                spec_idx: 0,
                dims: vec![("n", n)],
                scalars: vec![0.99, 0.05],
            },
            reads: vec![x],
            writes: vec![tmp],
            lane: ArenaLane::Compute,
            barrier,
        };
        let mk_b = |tmp: ValId, x: ValId, barrier: bool| PlanStep {
            op: PlanOp::Kernel {
                name: "step_b",
                spec_idx: 1,
                dims: vec![("n", n)],
                scalars: vec![1.005],
            },
            reads: vec![tmp],
            writes: vec![x],
            lane: ArenaLane::Compute,
            barrier,
        };

        // 1. Missing wrap-around barrier rejected.
        let (b, x) =
            PlanBuilder::new("bad_wrap").persistent(BlockLayout::f32(), view, Sharding::Replicated);
        let (b, tmp) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
        let bad_wrap = b.step(PlanStep {
            op: PlanOp::Repeat {
                name: "iter",
                trips: 64,
                body: vec![mk_a(x, tmp, false), mk_b(tmp, x, true)],
            },
            reads: vec![],
            writes: vec![],
            lane: ArenaLane::Compute,
            barrier: false,
        });
        assert!(bad_wrap.compile().is_err());

        // 2. Missing intra-trip barrier rejected.
        let (b, x) = PlanBuilder::new("bad_intra").persistent(
            BlockLayout::f32(),
            view,
            Sharding::Replicated,
        );
        let (b, tmp) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
        let bad_intra = b.step(PlanStep {
            op: PlanOp::Repeat {
                name: "iter",
                trips: 64,
                body: vec![mk_a(x, tmp, true), mk_b(tmp, x, false)],
            },
            reads: vec![],
            writes: vec![],
            lane: ArenaLane::Compute,
            barrier: false,
        });
        assert!(bad_intra.compile().is_err());

        // 3. Valid O(1)-step Repeat { trips: 64 } vs 64x unrolled plan (bit-exact!).
        let (b, x_rep) =
            PlanBuilder::new("rep64").persistent(BlockLayout::f32(), view, Sharding::Replicated);
        let (b, tmp_rep) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
        let plan_rep = b
            .step(PlanStep {
                op: PlanOp::Repeat {
                    name: "iter64",
                    trips: 64,
                    body: vec![mk_a(x_rep, tmp_rep, true), mk_b(tmp_rep, x_rep, true)],
                },
                reads: vec![],
                writes: vec![],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .compile()
            .unwrap();
        assert_eq!(plan_rep.steps.len(), 1);
        assert!(plan_rep.slot_of(tmp_rep).is_some());

        let (bu, x_unr) =
            PlanBuilder::new("unr64").persistent(BlockLayout::f32(), view, Sharding::Replicated);
        let (mut bu, tmp_unr) = bu.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
        for _ in 0..64 {
            bu = bu
                .step(mk_a(x_unr, tmp_unr, true))
                .step(mk_b(tmp_unr, x_unr, true));
        }
        let plan_unr = bu.compile().unwrap();
        assert_eq!(plan_unr.steps.len(), 128);

        let specs = [
            (spec_a, TileSchedule::default()),
            (spec_b, TileSchedule::default()),
        ];
        let init: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 - 0.5).collect();

        let mut st_rep = State::new(Cpu, plan_rep, &specs, Vec::new()).unwrap();
        st_rep.write_f32(x_rep, &init).unwrap();
        let st_rep = st_rep.run().unwrap();
        let got_rep = st_rep.read_f32(x_rep, n as usize).unwrap();

        let mut st_unr = State::new(Cpu, plan_unr, &specs, Vec::new()).unwrap();
        st_unr.write_f32(x_unr, &init).unwrap();
        let st_unr = st_unr.run().unwrap();
        let got_unr = st_unr.read_f32(x_unr, n as usize).unwrap();

        for (a, b) in got_rep.iter().zip(&got_unr) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
