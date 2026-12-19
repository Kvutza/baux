use super::dag::{CollectiveOp, Liveness, Sharding};
use super::liveness::{check_hazards, check_liveness, minimize_seq, resolve_roots, step_key};
use crate::uop::DType;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::{
    ARENA_ALIGN, ArenaLane, ArenaPlan, ArenaSlot, BlockLayout, LiveSpan, SpecBits, ViewSpec,
};

const fn layout_dt(layout: BlockLayout) -> DType {
    match layout.elem_bits {
        16 => DType::F16,
        8 => DType::Fp8E4M3,
        4 => DType::Fp4E2M1,
        _ => DType::F32,
    }
}

const fn dt_layout(dt: DType) -> BlockLayout {
    match dt {
        DType::F16 | DType::Bf16 => BlockLayout::f16(),
        _ => BlockLayout::f32(),
    }
}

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
    pub dtype: DType,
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

impl PlanStep {
    /// Constructs a compute-lane kernel dispatch step.
    #[must_use]
    pub fn kernel(
        name: &'static str,
        spec_idx: usize,
        dims: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
        reads: Vec<ValId>,
        writes: Vec<ValId>,
        barrier: bool,
    ) -> Self {
        Self {
            op: PlanOp::Kernel {
                name,
                spec_idx,
                dims,
                scalars,
            },
            reads,
            writes,
            lane: ArenaLane::Compute,
            barrier,
        }
    }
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
    /// [`semantics::hazard::flush`].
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
    pub(crate) name: &'static str,
    pub(crate) values: Vec<ValDesc>,
    pub(crate) steps: Vec<PlanStep>,
    pub(crate) groups: Vec<(ValId, Vec<ValId>)>,
    pub(crate) delay_steps: u32,
    pub(crate) delay_bytes: u64,
    pub(crate) opt_step: u32,
    pub(crate) opt_span: u32,
    pub(crate) opt_cap: u64,
    pub(crate) error: Option<String>,
}

impl PlanBuilder {
    /// Create an empty plan builder named `name`.
    #[must_use]
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            values: Vec::new(),
            steps: Vec::new(),
            groups: Vec::new(),
            delay_steps: 0,
            delay_bytes: 0,
            opt_step: u32::MAX,
            opt_span: 0,
            opt_cap: 0,
            error: None,
        }
    }

    /// Delay TLSF arena reuse by `steps` for scratch buffers `<= max_bytes`
    /// so independent CUDA Graph branches avoid false WAR aliasing.
    #[must_use]
    pub const fn reuse_delay(mut self, steps: u32, max_bytes: u64) -> Self {
        self.delay_steps = steps;
        self.delay_bytes = max_bytes;
        self
    }

    /// Delay TLSF arena reuse for scratch buffers first used at or after
    /// `start` (e.g. optimizer phase) up to `max_bytes` so parallel optimizer
    /// pipelines avoid false WAR aliasing without inflating fwd/bwd VRAM.
    #[must_use]
    pub const fn opt_delay(mut self, start: u32, steps: u32, max_bytes: u64) -> Self {
        self.opt_step = start;
        self.opt_span = steps;
        self.opt_cap = max_bytes;
        self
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
            dtype: layout_dt(layout),
            view,
            ownership: Ownership::Persistent,
            lane: ArenaLane::Compute,
            sharding,
            epoch: 0,
        });
        (self, id)
    }

    /// Declare a transient scratch buffer with explicit [`DType`].
    #[must_use]
    pub fn scratch_dt(self, dtype: DType, view: ViewSpec, lane: ArenaLane) -> (Self, ValId) {
        let (mut b, id) = self.scratch(dt_layout(dtype), view, lane);
        if let Some(d) = b.values.get_mut(id.0 as usize) {
            d.dtype = dtype;
        }
        (b, id)
    }

    /// Query the static [`DType`] recorded on SSA value `id`.
    #[must_use]
    pub fn val_dtype(&self, id: ValId) -> Option<DType> {
        self.values.get(id.0 as usize).map(|v| v.dtype)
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
            dtype: layout_dt(layout),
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
            dtype: base.dtype,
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

    /// Move the schedule into a rewriting pass while retaining SSA values.
    #[must_use]
    pub fn take_steps(&mut self) -> Vec<PlanStep> {
        core::mem::take(&mut self.steps)
    }

    /// Co-allocate `members` (identical-byte `Ownership::Scratch` compute
    /// buffers) contiguously inside `group` (`members.len() * member_bytes`),
    /// so batched kernels operate on `group` while individual steps address
    /// `members[i]` at `base + i * member_bytes`.
    pub fn pack_group(mut self, group: ValId, members: Vec<ValId>) -> Result<Self, String> {
        if members.len() < 2 {
            return Err(String::from("pack_group requires at least 2 members"));
        }
        let gdesc = self
            .values
            .get(group.0 as usize)
            .ok_or_else(|| format!("pack_group missing group v{}", group.0))?;
        if !matches!(gdesc.ownership, Ownership::Scratch) || gdesc.lane != ArenaLane::Compute {
            return Err(format!("pack_group v{} must be compute scratch", group.0));
        }
        let mbytes = self
            .values
            .get(members[0].0 as usize)
            .ok_or_else(|| format!("pack_group missing member v{}", members[0].0))?
            .bytes;
        if mbytes == 0 || !mbytes.is_multiple_of(4) {
            return Err(format!("pack_group member bytes {mbytes} invalid"));
        }
        if gdesc.bytes != mbytes.saturating_mul(members.len() as u64) {
            return Err(format!(
                "pack_group v{} bytes {} != {} * {mbytes}",
                group.0,
                gdesc.bytes,
                members.len()
            ));
        }
        for (i, &m) in members.iter().enumerate() {
            if m == group || members[..i].contains(&m) {
                return Err(format!("pack_group duplicate/self member v{}", m.0));
            }
            let md = self
                .values
                .get(m.0 as usize)
                .ok_or_else(|| format!("pack_group missing member v{}", m.0))?;
            if !matches!(md.ownership, Ownership::Scratch)
                || md.lane != ArenaLane::Compute
                || md.bytes != mbytes
            {
                return Err(format!("pack_group member v{} incompatible", m.0));
            }
            if self
                .groups
                .iter()
                .any(|(g, ms)| *g == group || *g == m || ms.contains(&group) || ms.contains(&m))
            {
                return Err(format!("pack_group v{} already grouped", m.0));
            }
        }
        self.groups.push((group, members));
        Ok(self)
    }

    /// Atomically validate and allocate a contiguous compute-scratch
    /// super-buffer packing `members` in order, returning the new group
    /// [`ValId`] without mutating `self` on error.
    pub fn alloc_group(
        &mut self,
        dtype: DType,
        view: ViewSpec,
        members: Vec<ValId>,
    ) -> Result<ValId, String> {
        if members.len() < 2 {
            return Err(String::from("alloc_group requires at least 2 members"));
        }
        let layout = dt_layout(dtype);
        let gbytes = view
            .numel()
            .and_then(|n| layout.total_bytes(n))
            .ok_or_else(|| String::from("alloc_group invalid view"))?;
        let mbytes = self
            .values
            .get(members[0].0 as usize)
            .ok_or_else(|| format!("alloc_group missing member v{}", members[0].0))?
            .bytes;
        if mbytes == 0
            || !mbytes.is_multiple_of(4)
            || gbytes != mbytes.saturating_mul(members.len() as u64)
        {
            return Err(format!("alloc_group bytes {gbytes} invalid for {mbytes}"));
        }
        for (i, &m) in members.iter().enumerate() {
            if members[..i].contains(&m) {
                return Err(format!("alloc_group duplicate member v{}", m.0));
            }
            let md = self
                .values
                .get(m.0 as usize)
                .ok_or_else(|| format!("alloc_group missing member v{}", m.0))?;
            if !matches!(md.ownership, Ownership::Scratch)
                || md.lane != ArenaLane::Compute
                || md.bytes != mbytes
            {
                return Err(format!("alloc_group member v{} incompatible", m.0));
            }
            if self.groups.iter().any(|(g, ms)| *g == m || ms.contains(&m)) {
                return Err(format!("alloc_group v{} already grouped", m.0));
            }
        }
        let id = ValId(self.values.len() as u32);
        self.values.push(ValDesc {
            id,
            bytes: gbytes,
            layout,
            dtype,
            view,
            ownership: Ownership::Scratch,
            lane: ArenaLane::Compute,
            sharding: Sharding::Replicated,
            epoch: 0,
        });
        self.groups.push((id, members));
        Ok(id)
    }

    /// Reorder the independent `steps[start..]` suffix into memory-bounded
    /// waves using the current value/group dependency graph.
    pub fn wave_order(
        &self,
        steps: &mut [PlanStep],
        start: usize,
        budget: u64,
    ) -> Result<bool, String> {
        let (roots, _) = resolve_roots(&self.values)?;
        let gmap = Self::group_map(self.values.len(), &self.groups);
        let sw = super::wave::wave_opt(steps, &self.values, &roots, &gmap, start, budget);
        Ok(!sw.is_empty())
    }

    fn group_map(n_vals: usize, groups: &[(ValId, Vec<ValId>)]) -> Vec<Option<u32>> {
        let mut out = vec![None; n_vals];
        for (g, members) in groups {
            for m in members {
                if (m.0 as usize) < n_vals {
                    out[m.0 as usize] = Some(g.0);
                }
            }
        }
        out
    }

    /// Replace the step list after an IR optimization pass (e.g. kernel
    /// fusion).
    #[must_use]
    pub fn with_steps(mut self, steps: Vec<PlanStep>) -> Self {
        self.steps = steps;
        self
    }

    fn build_spans(
        delay: (u32, u64, u32, u32, u64),
        values: &[ValDesc],
        groups: &[(ValId, Vec<ValId>)],
        liveness: &Liveness,
        step_wave: &[(u32, u32)],
        last_cap: u32,
    ) -> Vec<LiveSpan> {
        let (dsteps, dbytes, ostep, ospan, ocap) = delay;
        let allow_opt = step_wave.is_empty();
        let mut is_member = vec![false; values.len()];
        let mut group_idx = vec![None; values.len()];
        for (gi, (g, members)) in groups.iter().enumerate() {
            if (g.0 as usize) < values.len() {
                group_idx[g.0 as usize] = Some(gi);
            }
            for m in members {
                if (m.0 as usize) < values.len() {
                    is_member[m.0 as usize] = true;
                }
            }
        }
        let mut spans = Vec::new();
        for (i, d) in values.iter().enumerate() {
            if !matches!(d.ownership, Ownership::Scratch) || is_member[i] {
                continue;
            }
            let (first, last) = if let Some(gi) = group_idx[i] {
                let mut f = liveness.first_use[i];
                let mut l = liveness.last_use[i];
                for m in &groups[gi].1 {
                    let mi = m.0 as usize;
                    if let Some(mf) = liveness.first_use[mi] {
                        f = Some(f.map_or(mf, |cur| cur.min(mf)));
                    }
                    if let Some(ml) = liveness.last_use[mi] {
                        l = Some(l.map_or(ml, |cur| cur.max(ml)));
                    }
                }
                match (f, l) {
                    (Some(f), Some(l)) => (f, l),
                    _ => continue,
                }
            } else {
                match (liveness.first_use[i], liveness.last_use[i]) {
                    (Some(f), Some(l)) => (f, l),
                    _ => continue,
                }
            };
            let start = step_wave
                .get(first as usize)
                .map_or(first, |&(ws, _)| first.min(ws));
            let mut end = step_wave
                .get(last as usize)
                .map_or(last, |&(_, we)| last.max(we));
            let mut extra = 0u32;
            if dsteps > 0 && d.bytes <= dbytes {
                extra = extra.max(dsteps);
            }
            if allow_opt && ospan > 0 && first >= ostep && d.bytes <= ocap {
                extra = extra.max(ospan);
            }
            if extra > 0 {
                end = end.saturating_add(extra).min(last_cap);
            }
            let span = match d.lane {
                ArenaLane::Compute => LiveSpan::new(d.id.0, d.bytes, start, end),
                ArenaLane::Copy => LiveSpan::copy(d.id.0, d.bytes, start, end),
                ArenaLane::Collective => LiveSpan::collective(d.id.0, d.bytes, start, end),
            };
            spans.push(span);
        }
        spans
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
        let mut steps = self.steps;
        let groups = self.groups;
        let n_vals = values.len();

        let (roots, persistent_bytes) = resolve_roots(&values)?;
        let gmap = Self::group_map(n_vals, &groups);
        let step_wave = if self.opt_span > 0 {
            super::wave::wave_opt(
                &mut steps,
                &values,
                &roots,
                &gmap,
                self.opt_step as usize,
                768 * 1024 * 1024,
            )
        } else {
            Vec::new()
        };

        // Pass 1: Bounds, SSA well-formedness, single-use linearity, and
        // scratch liveness intervals [first, last].
        let mut liveness = Liveness {
            written_at: vec![None; n_vals],
            consumed_at: vec![None; n_vals],
            first_use: vec![None; n_vals],
            last_use: vec![None; n_vals],
        };

        for (step_idx, step) in steps.iter().enumerate() {
            check_liveness(
                step,
                step_idx as u32,
                false,
                &values,
                &groups,
                &mut liveness,
            )?;
        }

        // Pass 2: Automatic scratch liveness + 3-lane TLSF arena planning.
        let last_cap = steps.len().saturating_sub(1) as u32;
        let delay = (
            self.delay_steps,
            self.delay_bytes,
            self.opt_step,
            self.opt_span,
            self.opt_cap,
        );
        let spans = Self::build_spans(delay, &values, &groups, &liveness, &step_wave, last_cap);

        let mut arena = ArenaPlan::solve_tlsf(&spans, ARENA_ALIGN);
        if !arena.verify_disjoint(&spans) {
            return Err(String::from("TLSF arena disjointness verification failed"));
        }
        for (gval, members) in &groups {
            if let Some(gslot) = arena.slot_of(gval.0) {
                for (idx, &m) in members.iter().enumerate() {
                    let mb = values[m.0 as usize].bytes;
                    arena.slots.push(ArenaSlot {
                        id: m.0,
                        lane: gslot.lane,
                        offset: gslot.offset.saturating_add((idx as u64) * mb),
                        bytes: mb,
                    });
                }
            }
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
