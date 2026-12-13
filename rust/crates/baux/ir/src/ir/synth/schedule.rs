//! Device schedule specialization of live dispatches.

use super::{Kernels, Policy};
use crate::plan::{CompiledPlan, PlanOp, PlanStep};
use crate::{KernelSpec, OpHint, Pattern, TileSchedule, schedule};
use alloc::collections::BTreeMap;
use baux_semantics::autotune::HardwareProfile;

type Environment = Vec<(&'static str, u32)>;

struct Specialize<'a> {
    source: &'a Kernels,
    live: Kernels,
    cache: BTreeMap<(usize, Environment), usize>,
    profile: HardwareProfile,
    rank: Option<usize>,
}

fn ranked(
    spec: &KernelSpec,
    env: &Environment,
    hw: HardwareProfile,
    rank: usize,
) -> Option<TileSchedule> {
    if env.is_empty() || spec.schedule.hint != OpHint::None || spec.schedule.split_k > 1 {
        return None;
    }
    if !matches!(
        spec.pattern,
        Pattern::Map { .. }
            | Pattern::RowReduce { .. }
            | Pattern::AxisReduce { .. }
            | Pattern::Gemm { .. }
            | Pattern::RaggedGemm { .. }
            | Pattern::FlashAttn { .. }
            | Pattern::BlockSparseAttn { .. }
            | Pattern::SparseAttnPull { .. }
            | Pattern::CsrAccum { .. }
    ) {
        return None;
    }
    let mut distinct = Vec::new();
    for action in schedule::roofline_priors(spec, env, hw, hw.caps()) {
        let sc = schedule::decode_ctx(spec, &action, hw, env);
        if !distinct.contains(&sc) && schedule::legal_sched(spec, sc, hw).is_ok() {
            distinct.push(sc);
        }
    }
    distinct.get(rank).copied()
}

impl Specialize<'_> {
    fn bind(&mut self, idx: usize, env: &Environment) -> Result<usize, String> {
        let key = (idx, env.clone());
        if let Some(&slot) = self.cache.get(&key) {
            return Ok(slot);
        }
        let (spec, sc) = self
            .source
            .get(idx)
            .ok_or("dispatch index outside catalog")?;
        let sched = self
            .rank
            .and_then(|r| ranked(spec, env, self.profile, r))
            .unwrap_or(*sc)
            .keep_hint(spec.schedule.hint);
        let mut spec = spec.clone();
        spec.schedule = sched;
        let slot = self
            .live
            .iter()
            .position(|(s, sc)| *sc == sched && *s == spec)
            .unwrap_or_else(|| {
                self.live.push((spec, sched));
                self.live.len() - 1
            });
        self.cache.insert(key, slot);
        Ok(slot)
    }

    fn visit(&mut self, steps: &mut [PlanStep]) -> Result<(), String> {
        for step in steps {
            match &mut step.op {
                PlanOp::Kernel { spec_idx, dims, .. } => *spec_idx = self.bind(*spec_idx, dims)?,
                PlanOp::Indirect { spec_idx, .. } => *spec_idx = self.bind(*spec_idx, &vec![])?,
                PlanOp::Repeat { body, .. } => self.visit(body)?,
                _ => (),
            }
        }
        Ok(())
    }
}

impl Policy {
    /// Drop unreferenced kernels. A shared operation can receive different
    /// schedules at different shapes, including inside repeated blocks.
    pub fn specialize(
        &self,
        plan: &mut CompiledPlan,
        specs: &mut Kernels,
        rank: Option<usize>,
    ) -> Result<(), String> {
        if plan.scratch_bytes() > self.scratch {
            return Err(format!(
                "scratch requirement {} exceeds {}",
                plan.scratch_bytes(),
                self.scratch
            ));
        }
        let mut pass = Specialize {
            source: specs,
            live: Vec::new(),
            cache: BTreeMap::new(),
            profile: self.hardware,
            rank,
        };
        let mut steps = plan.steps.clone();
        pass.visit(&mut steps)?;
        plan.steps = steps;
        *specs = pass.live;
        Ok(())
    }
}
