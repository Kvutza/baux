//! Producer motion inside a single execution phase.

use super::bind;
use crate::plan::{PlanOp, PlanStep, ValDesc};

/// Include implicit grid reads and loop bodies in the initial count. Fusion
/// only replaces plain dispatches, so subsequent edits are local deltas.
pub(super) struct Uses {
    pub reads: Vec<u32>,
    pub writes: Vec<u32>,
}

impl Uses {
    pub fn new(steps: &[PlanStep], n: usize) -> Self {
        let mut uses = Self {
            reads: vec![0; n],
            writes: vec![0; n],
        };
        bind::count_uses(steps, &mut uses.reads, &mut uses.writes);
        uses
    }

    pub fn remove(&mut self, step: &PlanStep) {
        debug_assert!(matches!(step.op, PlanOp::Kernel { .. }));
        for id in &step.reads {
            self.reads[id.0 as usize] -= 1;
        }
        for id in &step.writes {
            self.writes[id.0 as usize] -= 1;
        }
    }

    pub fn replace(&mut self, old: &PlanStep, new: &PlanStep) {
        self.remove(old);
        bind::count_uses(
            core::slice::from_ref(new),
            &mut self.reads,
            &mut self.writes,
        );
    }
}

/// The producer writes only the scratch value consumed by the selected
/// readers. A mutation through *any* linear successor clobbers its input.
/// Control effects and other lanes are opaque to this proof.
pub(super) fn stable(producer: &PlanStep, span: &[PlanStep], values: &[ValDesc]) -> bool {
    for step in span {
        if !matches!(step.op, PlanOp::Kernel { .. }) || producer.lane != step.lane {
            return false;
        }
        for &w in &step.writes {
            if producer
                .reads
                .iter()
                .chain(&producer.writes)
                .any(|&r| bind::same_root(values, w, r))
            {
                return false;
            }
        }
    }
    true
}
