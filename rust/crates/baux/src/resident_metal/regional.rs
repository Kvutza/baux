//! Multiple resident trajectories using the shared transaction ledger.

use super::*;
use crate::{
    config::{RegionMemory, RestartCenter},
    optimizer::multi_tr::SharingPolicy,
};
use baux::semantics::optimizer::portfolio::{RegionTicket, RegionalLedger};
use std::sync::Arc;

mod arms;
mod build;
pub mod objectives;
pub mod routing;
mod tell;

#[derive(Clone)]
struct PendingImport {
    row: Buffer,
    observation: crate::objective_observation::ObjectiveObservation,
    from_region: bool,
}

#[derive(Clone, Debug)]
pub struct RegionalProposal {
    ticket: RegionTicket,
    pub(super) proposal: Proposals,
}

/// Whether a failed tell can safely be retried with the same observation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TellFailure {
    Retryable(String),
    Retired(String),
    Stale(String),
}

#[cfg(test)]
mod tests;

impl RegionalProposal {
    pub fn ticket(&self) -> RegionTicket {
        self.ticket
    }

    pub fn proposal(&self) -> &Proposals {
        &self.proposal
    }
}

#[derive(Clone)]
pub struct RegionalSearch {
    ledger: RegionalLedger,
    states: Vec<SearchState>,
    sharing: SharingPolicy,
    joint_acquisition: bool,
    restart_memory: RegionMemory,
    restart_candidates: usize,
    restart_center: RestartCenter,
    region_acquisitions: Vec<Option<crate::config::AcquisitionSpec>>,
    retained_archive: Vec<(
        Arc<Buffer>,
        crate::objective_observation::ObjectiveObservation,
    )>,
    pending_imports: Vec<Vec<PendingImport>>,
    pending_proposals: Vec<Option<Proposals>>,
    pending_tickets: Vec<Option<RegionTicket>>,
    delivered_imports: u64,
}

fn ask_joint(
    mut search: RegionalSearch,
    seed: u64,
    config: RoundConfig,
) -> Result<(RegionalSearch, RegionalProposal), String> {
    let mut candidates: Vec<(usize, SearchState, Proposals)> = Vec::new();
    let mut eligible = vec![false; search.len()];
    for slot in 0..search.len() {
        if search.pending_tickets[slot].is_some() || search.states[slot].check_idle().is_err() {
            continue;
        }
        let r_cfg = objectives::region_acquisition(
            config,
            search
                .region_acquisitions
                .get(slot)
                .and_then(Option::as_ref),
        );
        let adopt = r_cfg.acquisition.kind == AcquisitionKind::Random;
        search = routing::flush_region(search, slot, adopt)?;
        let pool = search.states[slot].pool_layout();
        let r_seed =
            crate::hash::splitmix64(seed ^ ((slot as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let branched = search.states[slot].clone();
        if let Ok((asked_state, prop)) =
            branched.ask_round(pool.arms() as usize, pool.slots() as usize, r_seed, r_cfg)
        {
            eligible[slot] = true;
            candidates.push((slot, asked_state, prop));
        }
    }
    if candidates.is_empty() {
        return Err("no eligible idle region produced a finite joint-acquisition candidate".into());
    }
    let scores: Vec<f64> = candidates
        .iter()
        .map(|(_, _, p)| f64::from(p.score))
        .collect();
    let regions: Vec<usize> = candidates.iter().map(|(s, _, _)| *s).collect();
    let mut chosen = [0usize; 1];
    let n_sel = baux::semantics::optimizer::portfolio::joint_select(
        &scores,
        &regions,
        &eligible,
        baux::semantics::key::Key::new(seed),
        &mut chosen,
    );
    let win_pos = if n_sel > 0 { chosen[0] } else { 0 };
    let (win_slot, win_state, win_prop) = candidates.swap_remove(win_pos);
    let (ledger, ticket) = search
        .ledger
        .issue(win_slot)
        .map_err(|error| error.to_string())?;
    search.ledger = ledger;
    search.states[win_slot] = win_state;
    search.pending_proposals[win_slot] = Some(win_prop.clone());
    search.pending_tickets[win_slot] = Some(ticket);
    Ok((
        search,
        RegionalProposal {
            ticket,
            proposal: win_prop,
        },
    ))
}

impl RegionalSearch {
    pub fn len(&self) -> usize {
        self.ledger.len()
    }

    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    pub fn trials(&self) -> Vec<u64> {
        self.ledger.trials()
    }

    pub fn best(&self) -> (usize, f64) {
        self.ledger.best_region()
    }

    pub fn ask(self, seed: u64, config: RoundConfig) -> Result<(Self, RegionalProposal), String> {
        if self.joint_acquisition {
            return ask_joint(self, seed, config);
        }
        let eligible: Vec<bool> = (0..self.len())
            .map(|slot| {
                self.pending_tickets[slot].is_none() && self.states[slot].check_idle().is_ok()
            })
            .collect();
        let slot = self
            .ledger
            .allocate(1, &eligible)
            .map_err(|error| error.to_string())?[0]
            .region;
        self.ask_region(slot, seed, config)
    }

    pub fn ask_region(
        self,
        slot: usize,
        seed: u64,
        config: RoundConfig,
    ) -> Result<(Self, RegionalProposal), String> {
        let config = objectives::region_acquisition(
            config,
            self.region_acquisitions.get(slot).and_then(Option::as_ref),
        );
        let adopt = config.acquisition.kind == AcquisitionKind::Random;
        let mut search = routing::flush_region(self, slot, adopt)?;
        let (ledger, ticket) = search
            .ledger
            .issue(slot)
            .map_err(|error| error.to_string())?;
        search.ledger = ledger;
        let state_ref = match search.states.get_mut(slot) {
            Some(state) => state,
            None => {
                let _ = search.ledger.retire(ticket).map_err(|retire| {
                    format!("unknown region; ticket retirement failed: {retire}")
                })?;
                return Err("unknown region".into());
            }
        };
        let pool = state_ref.pool_layout();
        let state = std::mem::replace(state_ref, state_ref.clone());
        let (state, proposal) =
            match state.ask_round(pool.arms() as usize, pool.slots() as usize, seed, config) {
                Ok(pair) => pair,
                Err(error) => {
                    let _ = search
                        .ledger
                        .retire(ticket)
                        .map_err(|retire| format!("{error}; ticket retirement failed: {retire}"))?;
                    return Err(error);
                }
            };
        search.states[slot] = state;
        search.pending_proposals[slot] = Some(proposal.clone());
        search.pending_tickets[slot] = Some(ticket);
        Ok((search, RegionalProposal { ticket, proposal }))
    }

    pub fn propose(
        self,
        seed: u64,
        config: RoundConfig,
    ) -> Result<(Self, RegionalProposal), String> {
        self.ask(seed, config)
    }

    pub fn propose_region(
        self,
        slot: usize,
        seed: u64,
        config: RoundConfig,
    ) -> Result<(Self, RegionalProposal), String> {
        self.ask_region(slot, seed, config)
    }

    pub fn buffer(&self, proposal: &RegionalProposal) -> Result<Buffer, String> {
        self.ledger
            .validate(proposal.ticket)
            .map_err(|error| error.to_string())?;
        self.states
            .get(proposal.ticket.region.slot)
            .ok_or("unknown region")?
            .propose_buffer(&proposal.proposal)
    }

    pub fn materialize_batch(&self, proposal: &RegionalProposal) -> Result<Vec<DeviceRow>, String> {
        self.ledger
            .validate(proposal.ticket)
            .map_err(|error| error.to_string())?;
        self.states
            .get(proposal.ticket.region.slot)
            .ok_or("unknown region")?
            .materialize_batch(&proposal.proposal)
    }

    pub fn incumbent(&self, slot: usize) -> Result<Buffer, String> {
        let state = self.states.get(slot).ok_or("unknown region")?;
        state.check_healthy()?;
        Ok(state.base_buffer())
    }

    pub fn dimensions(&self, slot: usize) -> Result<usize, String> {
        Ok(self.states.get(slot).ok_or("unknown region")?.len())
    }

    pub fn tell(
        self,
        proposal: &RegionalProposal,
        value: f32,
        variance: f32,
    ) -> Result<(Self, NoisyDecision), String> {
        self.tell_result(proposal, value, variance)
            .map_err(|failure| match failure {
                TellFailure::Retryable(message)
                | TellFailure::Retired(message)
                | TellFailure::Stale(message) => message,
            })
    }

    pub fn tell_result(
        self,
        proposal: &RegionalProposal,
        value: f32,
        variance: f32,
    ) -> Result<(Self, NoisyDecision), TellFailure> {
        tell::complete(
            self,
            proposal,
            crate::objective_observation::ObjectiveObservation::scalar_adapter(value, variance),
        )
    }

    pub fn tell_objectives(
        self,
        proposal: &RegionalProposal,
        observation: crate::objective_observation::ObjectiveObservation,
    ) -> Result<(Self, NoisyDecision), String> {
        objectives::tell(self, proposal, observation)
    }

    pub fn import_vec(
        self,
        slot: usize,
        row: &Buffer,
        observation: crate::objective_observation::ObjectiveObservation,
    ) -> Result<Self, String> {
        objectives::import(self, slot, row, observation)
    }
}
