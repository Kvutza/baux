//! Multi-arm completion, imports, cancellation, and inspection for regional
//! search.

use super::*;
use crate::config::RegionMemory;
use crate::objective_observation::ObjectiveObservation;
use crate::optimizer::multi_tr::SharingPolicy;
use baux::semantics::optimizer::surrogate::BetterScore;
use std::sync::Arc;

fn select_arm(
    state: &SearchState,
    proposal: &RegionalProposal,
    obs: &[ObjectiveObservation],
) -> Result<usize, String> {
    let mut best_arm = 0usize;
    let mut best_key = (
        false,
        BetterScore(f64::NEG_INFINITY),
        std::cmp::Reverse(0usize),
    );
    for (arm, &item) in obs.iter().enumerate() {
        let (accepted, gain) = match state.objective_decision(item)? {
            Some(pair) => pair,
            None => {
                let val = item.control().mean;
                let acc = if state.implicit_history
                    && state.history >= state.initial_observations
                    && proposal.proposal.incumbent_mean.is_finite()
                {
                    val > proposal.proposal.incumbent_mean
                } else {
                    val > state.best
                };
                (acc, f64::from(val))
            }
        };
        let key = (accepted, BetterScore(gain), std::cmp::Reverse(arm));
        if arm == 0 || key > best_key {
            best_key = key;
            best_arm = arm;
        }
    }
    Ok(best_arm)
}

fn promote_arm(
    mut search: RegionalSearch,
    slot: usize,
    proposal: &RegionalProposal,
    rows: &[DeviceRow],
    win: usize,
) -> Result<(RegionalSearch, RegionalProposal), String> {
    let mut win_prop = proposal.clone();
    if win == 0 || win >= proposal.proposal.selected_indices.len() {
        return Ok((search, win_prop));
    }
    let cand_idx = proposal.proposal.selected_indices[win];
    let win_buf = rows[win].wait()?;
    let state = search.states.get_mut(slot).ok_or("unknown region")?;
    propose::cow_buffer(&state.runtime, &mut state.proposal)?;
    state.copy(win_buf, &state.proposal)?;
    win_prop.proposal.index = cand_idx;
    if let Some(entry) = win_prop.proposal.pool.get(cand_idx) {
        win_prop.proposal.seed = entry.1;
        win_prop.proposal.length = entry.2;
        win_prop.proposal.history_distances = entry.4.clone();
    }
    if let Some(&(pm, pse, sc)) = win_prop.proposal.pool_predictions.get(cand_idx) {
        if pm.is_finite() {
            win_prop.proposal.predicted_mean = pm;
        }
        if pse.is_finite() {
            win_prop.proposal.predicted_standard_error = pse;
        }
        if sc.is_finite() {
            win_prop.proposal.score = sc;
        }
    }
    let rad = win_prop
        .proposal
        .candidate_radii
        .get(cand_idx)
        .copied()
        .unwrap_or(0.0);
    win_prop.proposal.direction_norm = rad * rad;
    let root_seed = read::<Decision>(&state.decision, 1)[0].root_seed;
    win_prop.proposal.axis_coordinate = state.axis_candidate(root_seed, cand_idx);
    win_prop.proposal.axis_value = state
        .axis
        .as_ref()
        .zip(win_prop.proposal.axis_coordinate)
        .map(|(axis, coord)| axis.value(coord));
    win_prop.proposal.device_row =
        DeviceRow::new(Arc::clone(&state.proposal), None, state.dimensions);
    state.pending = Some(win_prop.proposal.clone());
    search.pending_proposals[slot] = Some(win_prop.proposal.clone());
    Ok((search, win_prop))
}

fn record_extra(
    mut search: RegionalSearch,
    slot: usize,
    buf: &Buffer,
    item: ObjectiveObservation,
) -> Result<RegionalSearch, String> {
    if search.states[slot].has_surrogate() {
        search = objectives::import(search, slot, buf, item)?;
    }
    if search.restart_memory == RegionMemory::RetainRelevant {
        let st = &search.states[slot];
        let snap = st.runtime.buffer::<u16>(st.dimensions);
        st.copy(buf, &snap)?;
        if search.retained_archive.len() >= 2 * MAX_HISTORY {
            search.retained_archive.remove(0);
        }
        search.retained_archive.push((Arc::new(snap), item));
    }
    if search.sharing != SharingPolicy::OriginOnly {
        let routes = routing::routes(&search, Some(slot), buf)?;
        if !routes.is_empty() {
            let st = &search.states[slot];
            let stable = st.runtime.buffer::<u16>(st.dimensions);
            st.copy(buf, &stable)?;
            for peer in routes {
                if search.pending_imports[peer].len() < MAX_HISTORY {
                    search.pending_imports[peer].push(PendingImport {
                        row: stable.clone(),
                        observation: item,
                        from_region: true,
                    });
                }
            }
        }
    }
    Ok(search)
}

impl RegionalSearch {
    pub fn tell_arms(
        self,
        proposal: &RegionalProposal,
        rows: &[DeviceRow],
        obs: &[ObjectiveObservation],
    ) -> Result<(Self, NoisyDecision), String> {
        if rows.is_empty() || rows.len() != obs.len() {
            return Err("tell_arms requires non-empty matching rows and observations".into());
        }
        self.ledger
            .validate(proposal.ticket)
            .map_err(|error| error.to_string())?;
        let slot = proposal.ticket.region.slot;
        if self.pending_tickets.get(slot).copied().flatten() != Some(proposal.ticket) {
            return Err("regional proposal is no longer pending in its generation".into());
        }
        for item in obs {
            item.validate()?;
        }
        let state = self.states.get(slot).ok_or("unknown region")?;
        let win = select_arm(state, proposal, obs)?;
        let (promoted, win_prop) = promote_arm(self, slot, proposal, rows, win)?;
        let (mut next, dec) = promoted.tell_objectives(&win_prop, obs[win])?;
        for (arm, &item) in obs.iter().enumerate() {
            if arm != win {
                let buf = rows[arm].wait()?;
                next = record_extra(next, slot, buf, item)?;
            }
        }
        Ok((next, dec))
    }

    pub fn tell_batch(
        mut self,
        items: &[(RegionalProposal, f32, f32)],
    ) -> Result<(Self, Vec<NoisyDecision>), String> {
        let mut decisions = Vec::with_capacity(items.len());
        for (proposal, value, variance) in items {
            let (next_self, decision) = self.tell(proposal, *value, *variance)?;
            self = next_self;
            decisions.push(decision);
        }
        Ok((self, decisions))
    }

    pub fn batch_refs(
        mut self,
        items: &[(&RegionalProposal, f32, f32)],
    ) -> Result<(Self, Vec<NoisyDecision>), String> {
        let mut decisions = Vec::with_capacity(items.len());
        for &(proposal, value, variance) in items {
            let (next_self, decision) = self.tell(proposal, value, variance)?;
            self = next_self;
            decisions.push(decision);
        }
        Ok((self, decisions))
    }

    pub fn cancel(mut self, proposal: &RegionalProposal) -> Result<Self, String> {
        self.ledger
            .validate(proposal.ticket)
            .map_err(|error| error.to_string())?;
        let slot = proposal.ticket.region.slot;
        let state_ref = self.states.get_mut(slot).ok_or("unknown region")?;
        let state = std::mem::replace(state_ref, state_ref.clone());
        *state_ref = state.cancel_round(&proposal.proposal)?;
        self.ledger = self
            .ledger
            .retire(proposal.ticket)
            .map_err(|error| error.to_string())?;
        self.pending_proposals[slot] = None;
        self.pending_tickets[slot] = None;
        Ok(self)
    }

    pub fn import_region(
        self,
        slot: usize,
        row: &Buffer,
        value: f32,
        variance: f32,
    ) -> Result<Self, String> {
        objectives::import(
            self,
            slot,
            row,
            ObjectiveObservation::scalar_adapter(value, variance),
        )
    }

    pub fn import(
        self,
        slot: usize,
        row: &Buffer,
        value: f32,
        variance: f32,
    ) -> Result<Self, String> {
        self.import_region(slot, row, value, variance)
    }

    pub fn import_external(
        mut self,
        row: &Buffer,
        value: f32,
        variance: f32,
    ) -> Result<(Self, Vec<usize>), String> {
        check_scores(&[value], &[variance])?;
        if self.sharing == SharingPolicy::OriginOnly {
            return Err("origin-only sharing needs an explicit import_region target".into());
        }
        let routes = routing::routes(&self, None, row)?;
        for &slot in &routes {
            if self.pending_imports[slot].len() == MAX_HISTORY {
                return Err("resident sharing queue is full; flush a recipient".into());
            }
        }
        if routes.is_empty() {
            return Ok((self, routes));
        }
        let stable = {
            let state = self.states.get(routes[0]).ok_or("unknown region")?;
            let buf = state.runtime.buffer::<u16>(state.dimensions);
            state.copy(row, &buf)?;
            buf
        };
        for &slot in &routes {
            self.pending_imports[slot].push(PendingImport {
                row: stable.clone(),
                observation: ObjectiveObservation::scalar_adapter(value, variance),
                from_region: false,
            });
        }
        Ok((self, routes))
    }

    pub fn sharing_backlog(&self) -> Vec<usize> {
        self.pending_imports.iter().map(Vec::len).collect()
    }

    pub fn delivered_imports(&self) -> u64 {
        self.delivered_imports
    }

    pub fn flush_sharing(self, slot: usize) -> Result<Self, String> {
        routing::flush_region(self, slot, false)
    }

    pub fn memory_bytes(&self) -> u64 {
        let engines: u64 = self
            .states
            .iter()
            .map(|state| state.memory_info().resident_bytes)
            .sum();
        let queued = self
            .pending_imports
            .iter()
            .flatten()
            .map(|entry| entry.row.length())
            .sum::<u64>();
        engines + queued
    }

    pub fn is_idle(&self, slot: usize) -> bool {
        self.pending_tickets.get(slot).copied().flatten().is_none()
            && self
                .states
                .get(slot)
                .is_some_and(|state| state.check_idle().is_ok())
    }

    pub fn tr_length(&self) -> f64 {
        self.states.first().map_or(0.8, |s| s.length)
    }

    pub fn fitted_enn(&self) -> Option<(usize, f32, f32, f32)> {
        self.states.iter().find_map(SearchState::fitted_enn)
    }

    pub fn shares_buffers(&self, other: &Self) -> bool {
        self.states.len() == other.states.len()
            && self
                .states
                .iter()
                .zip(&other.states)
                .all(|(a, b)| Arc::ptr_eq(&a.base, &b.base))
    }

    pub fn hash_state(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&(self.states.len() as u64).to_le_bytes());
        for (slot, st) in self.states.iter().enumerate() {
            buf.extend_from_slice(&self.ledger.generation(slot).unwrap_or(0).to_le_bytes());
            buf.extend_from_slice(&u8::from(self.pending_tickets[slot].is_some()).to_le_bytes());
            buf.extend_from_slice(&st.length.to_bits().to_le_bytes());
            buf.extend_from_slice(&st.best.to_bits().to_le_bytes());
            buf.extend_from_slice(&(st.history as u64).to_le_bytes());
            buf.extend_from_slice(&st.base_id.to_le_bytes());
            buf.extend_from_slice(&(st.restart_count as u64).to_le_bytes());
        }
    }
}
