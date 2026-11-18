//! Construction, center sampling, and lifecycle management for regional search.

use super::*;
use crate::config::{
    RegionAllocation, RegionController, RegionMemory, RegionalSearchSpec, RestartCenter,
};
use crate::objective_observation::ObjectiveObservation;
use crate::optimizer::multi_tr::SharingPolicy;
use baux::semantics::optimizer::portfolio::{Allocation, RegionalLedger};
use std::sync::Arc;

fn map_allocation(allocation: RegionAllocation) -> Allocation {
    match allocation {
        RegionAllocation::IncumbentUcb1 => Allocation::IncumbentUcb1 { exploration: 1.0 },
        RegionAllocation::LeastTrials => Allocation::LeastTrials,
        RegionAllocation::JointAcquisition => Allocation::JointAcquisition,
    }
}

fn seed_retained(
    states: &[SearchState],
) -> Result<Vec<(Arc<Buffer>, ObjectiveObservation)>, String> {
    let mut retained = Vec::new();
    for st in states {
        if st.history > 0 {
            let snap = st.runtime.buffer::<u16>(st.dimensions);
            st.copy(&st.base, &snap)?;
            let obs = st
                .incumbent_objectives()?
                .map(|r| r.observation)
                .unwrap_or_else(|| ObjectiveObservation::scalar_adapter(st.best, st.best_variance));
            retained.push((Arc::new(snap), obs));
        }
    }
    Ok(retained)
}

fn encode_unit(u: f32, fp16: bool) -> u16 {
    if fp16 {
        crate::unified_opt::encode_half(u)
    } else {
        let bits = u.to_bits();
        (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
}

fn configure_tolerances(
    states: Vec<SearchState>,
    spec: &RegionalSearchSpec,
) -> Result<Vec<SearchState>, String> {
    let fixed_radius = spec.controller == RegionController::FixedRadius;
    let successes = usize::try_from(spec.success_tolerance)
        .ok()
        .filter(|&v| v > 0)
        .ok_or("regional success tolerance must be positive")?;
    let explicit_failures = usize::try_from(spec.failure_tolerance).ok();
    states
        .into_iter()
        .map(|state| {
            let failures = match explicit_failures {
                Some(f) if f > 0 => f,
                _ => SearchState::failure_tolerance(
                    state.dimensions,
                    state.pool_layout.arms() as usize,
                ),
            };
            state
                .set_tolerance(failures)?
                .set_successes(successes)?
                .fix_radius(fixed_radius)
        })
        .collect()
}

impl RegionalSearch {
    /// Build resident regional search from the same typed policy as host
    /// search.
    pub fn from_spec(
        mut states: Vec<SearchState>,
        spec: &RegionalSearchSpec,
    ) -> Result<Self, String> {
        spec.validate()?;
        if states.len() != spec.count {
            return Err("regional search state count does not match its policy".into());
        }
        if !spec.acquisitions.is_empty() {
            states = objectives::configure(states, &spec.acquisitions)?;
        }
        states = configure_tolerances(states, spec)?;
        let mut search = Self::with_sharing(
            states,
            map_allocation(spec.allocation),
            crate::optimizer::multi_tr::spec::map_sharing(spec.sharing),
        )?;
        search.restart_memory = spec.restart_memory;
        search.restart_candidates = spec.restart_candidates.max(1);
        search.restart_center = spec.restart_center;
        search.region_acquisitions = spec.acquisitions.clone();
        if search.restart_memory == RegionMemory::RetainRelevant {
            search.retained_archive = seed_retained(&search.states)?;
        }
        Ok(search)
    }

    pub fn new(states: Vec<SearchState>, allocation: Allocation) -> Result<Self, String> {
        Self::with_sharing(states, allocation, SharingPolicy::OriginOnly)
    }

    pub fn with_sharing(
        states: Vec<SearchState>,
        allocation: Allocation,
        sharing: SharingPolicy,
    ) -> Result<Self, String> {
        let dimensions = states
            .first()
            .ok_or("regional search needs a starting state")?
            .dimensions;
        if states
            .iter()
            .any(|state| state.dimensions != dimensions || state.axis.is_some())
        {
            return Err(
                "resident sharing requires equal weight dimensions and no scalar axis".into(),
            );
        }
        let starts = states
            .iter()
            .map(|state| {
                state.check_idle()?;
                let best = if state
                    .incumbent_objectives()?
                    .is_some_and(|record| record.observation.is_vector())
                {
                    0.0
                } else {
                    f64::from(state.best()?)
                };
                Ok(best)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let count = starts.len();
        let joint_acquisition = matches!(allocation, Allocation::JointAcquisition);
        Ok(Self {
            ledger: RegionalLedger::new(&starts, allocation).map_err(|error| error.to_string())?,
            states,
            sharing,
            joint_acquisition,
            restart_memory: RegionMemory::Fresh,
            restart_candidates: 1,
            restart_center: RestartCenter::First,
            region_acquisitions: Vec::new(),
            retained_archive: Vec::new(),
            pending_imports: (0..count).map(|_| Vec::new()).collect(),
            pending_proposals: (0..count).map(|_| None).collect(),
            pending_tickets: (0..count).map(|_| None).collect(),
            delivered_imports: 0,
        })
    }

    pub fn fork(&self) -> Result<Self, String> {
        Ok(self.clone())
    }

    /// Select a restart center among `candidates` using `RestartCenter::First`
    /// or `RestartCenter::Maximin` (maximizing minimum GPU distance to
    /// active region centers).
    pub fn choose_center(&self, slot: usize, candidates: &[Buffer]) -> Result<usize, String> {
        if candidates.is_empty() {
            return Err("restart center candidates must be non-empty".into());
        }
        if self.restart_center == RestartCenter::First || candidates.len() == 1 || self.len() <= 1 {
            return Ok(0);
        }
        let mut best_idx = 0usize;
        let mut best_min_dist = f64::NEG_INFINITY;
        for (idx, cand) in candidates.iter().enumerate() {
            let mut min_dist = f64::INFINITY;
            for (other_slot, state) in self.states.iter().enumerate() {
                if other_slot == slot || state.history == 0 || state.async_command.is_some() {
                    continue;
                }
                let d = f64::from(state.measure_center(cand)?);
                min_dist = min_dist.min(d);
            }
            if min_dist > best_min_dist {
                best_min_dist = min_dist;
                best_idx = idx;
            }
        }
        Ok(best_idx)
    }

    /// Deterministically generate `restart_candidates` candidate centers in
    /// `[0, 1]^D` and return the winning `u16` row under `RestartCenter`
    /// (`First` or `Maximin`).
    pub fn sample_center(&self, slot: usize, seed: u64) -> Result<Vec<u16>, String> {
        let ref_state = self.states.get(slot).ok_or("unknown region")?;
        let dims = ref_state.dimensions;
        let fp16 = ref_state.independent_fp16;
        let k = self.restart_candidates.max(1);
        let mut rows = Vec::with_capacity(k);
        let mut bufs = Vec::with_capacity(k);
        for c in 0..k {
            let root = crate::hash::splitmix64(
                seed ^ ((slot as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    ^ ((c as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)),
            );
            let row: Vec<u16> = (0..dims)
                .map(|j| {
                    let h = crate::hash::splitmix64(
                        root.wrapping_add((j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                    );
                    let u = ((h >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
                    encode_unit(u, fp16)
                })
                .collect();
            if k > 1 && self.restart_center == RestartCenter::Maximin {
                bufs.push(ref_state.runtime.buffer_with(&row));
            }
            rows.push(row);
        }
        if bufs.is_empty() {
            return Ok(rows.swap_remove(0));
        }
        let chosen = self.choose_center(slot, &bufs)?;
        Ok(rows.swap_remove(chosen))
    }

    pub fn restart(mut self, slot: usize, mut state: SearchState) -> Result<Self, String> {
        state.check_idle()?;
        let best = if state
            .incumbent_objectives()?
            .is_some_and(|record| record.observation.is_vector())
        {
            0.0
        } else {
            f64::from(state.best()?)
        };
        let pending = self
            .pending_proposals
            .get(slot)
            .ok_or("unknown region")?
            .clone();
        if let Some(old_proposal) = pending {
            let ticket = self
                .pending_tickets
                .get(slot)
                .copied()
                .flatten()
                .ok_or("region has no outstanding ticket")?;
            self.ledger
                .validate(ticket)
                .map_err(|error| error.to_string())?;
            let old_ref = self.states.get_mut(slot).ok_or("unknown region")?;
            let old = std::mem::replace(old_ref, old_ref.clone());
            if let Ok(cancelled) = old.cancel_round(&old_proposal) {
                *old_ref = cancelled;
            }
            let (ledger, _) = self
                .ledger
                .restart(slot, best)
                .map_err(|error| error.to_string())?;
            self.ledger = ledger;
            self.pending_proposals[slot] = None;
        } else {
            let (ledger, _) = self
                .ledger
                .restart(slot, best)
                .map_err(|error| error.to_string())?;
            self.ledger = ledger;
        }
        if self.restart_memory == RegionMemory::RetainRelevant && state.has_surrogate() {
            for (arc_row, obs) in &self.retained_archive {
                if routing::state_relevant(&state, self.sharing, arc_row).unwrap_or(false)
                    && let Ok(imported) = state.clone().import_objectives(arc_row, *obs)
                {
                    state = imported;
                }
            }
        }
        self.states[slot] = state;
        self.pending_imports[slot].clear();
        self.pending_tickets[slot] = None;
        Ok(self)
    }

    pub fn resize_idle(
        mut self,
        pool: crate::procedural_pool::ProceduralPool,
    ) -> Result<Self, String> {
        for slot in 0..self.states.len() {
            if self.pending_tickets[slot].is_none() && self.states[slot].check_idle().is_ok() {
                let state = self.states[slot].clone();
                self.states[slot] = state.resize_pool(pool)?;
            }
        }
        Ok(self)
    }
}
