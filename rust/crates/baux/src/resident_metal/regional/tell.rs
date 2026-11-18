use super::*;
use crate::objective_observation::ObjectiveObservation;
use std::sync::Arc;

pub(super) struct TellPlan {
    pub(super) source: usize,
    pub(super) routes: Vec<usize>,
    pub(super) staged: Option<Buffer>,
    pub(super) archive_copy: Option<Arc<Buffer>>,
}

pub(super) fn retire_aftertell(
    ledger: &mut RegionalLedger,
    states: &mut [SearchState],
    pending_proposals: &mut [Option<Proposals>],
    pending_tickets: &mut [Option<RegionTicket>],
    slot: usize,
    ticket: RegionTicket,
    error: String,
) -> TellFailure {
    if let Some(state_ref) = states.get_mut(slot)
        && let Some(prop) = pending_proposals.get(slot).and_then(Option::as_ref)
    {
        let clean = state_ref.clone();
        if let Ok(cancelled) = clean.cancel_round(prop) {
            *state_ref = cancelled;
        }
    }
    let retirement = ledger.clone().retire(ticket);
    pending_proposals[slot] = None;
    pending_tickets[slot] = None;
    let detail = match retirement {
        Ok(retired) => {
            *ledger = retired;
            format!("{error}; ticket retired without poisoning resident engine")
        }
        Err(retire_error) => {
            format!("{error}; ticket retirement also failed: {retire_error}")
        }
    };
    TellFailure::Retired(detail)
}

fn prepare(
    search: &RegionalSearch,
    proposal: &RegionalProposal,
    observation: ObjectiveObservation,
) -> Result<TellPlan, TellFailure> {
    let source = proposal.ticket.region.slot;
    if search.pending_tickets.get(source).copied().flatten() != Some(proposal.ticket) {
        return Err(TellFailure::Stale(
            "regional proposal is no longer pending in its generation".into(),
        ));
    }
    search
        .ledger
        .validate(proposal.ticket)
        .map_err(|error| TellFailure::Stale(error.to_string()))?;
    observation.validate().map_err(TellFailure::Retryable)?;
    let state = search
        .states
        .get(source)
        .ok_or_else(|| TellFailure::Retryable("unknown region".into()))?;
    let candidate = state
        .propose_buffer(&proposal.proposal)
        .map_err(TellFailure::Retryable)?;
    let routes =
        routing::routes(search, Some(source), &candidate).map_err(TellFailure::Retryable)?;
    if routes
        .iter()
        .any(|&slot| search.pending_imports[slot].len() == MAX_HISTORY)
    {
        return Err(TellFailure::Retryable(
            "resident sharing queue is full; complete the pending recipient".into(),
        ));
    }
    let staged = if routes.is_empty() {
        None
    } else {
        let stable = state.runtime.buffer::<u16>(state.dimensions);
        state
            .copy(&candidate, &stable)
            .map_err(TellFailure::Retryable)?;
        Some(stable)
    };
    let archive_copy = if search.restart_memory == RegionMemory::RetainRelevant {
        let snap = state.runtime.buffer::<u16>(state.dimensions);
        state
            .copy(&candidate, &snap)
            .map_err(TellFailure::Retryable)?;
        Some(Arc::new(snap))
    } else {
        None
    };
    Ok(TellPlan {
        source,
        routes,
        staged,
        archive_copy,
    })
}

fn apply_tell(
    state: SearchState,
    proposal: &Proposals,
    observation: ObjectiveObservation,
) -> Result<(SearchState, NoisyDecision), String> {
    if state.implicit_history && state.history < state.initial_observations {
        state.initial_objectives(proposal, observation)
    } else if state.implicit_history {
        state.modeled_objectives(proposal, observation)
    } else {
        state.noisy_objectives(proposal, observation)
    }
}

fn sync_state(
    mut search: RegionalSearch,
    source: usize,
    proposal: &RegionalProposal,
    state: SearchState,
    pre_sync: SearchState,
) -> Result<(RegionalSearch, SearchState), TellFailure> {
    match state.sync() {
        Ok((synced, _queued)) => Ok((search, synced)),
        Err(error) => {
            let restored = pre_sync
                .clone()
                .cancel_round(&proposal.proposal)
                .unwrap_or(pre_sync);
            search.states.insert(source, restored);
            let _ = search
                .ledger
                .retire(proposal.ticket)
                .map_err(|retire| TellFailure::Retired(retire.to_string()))?;
            search.pending_proposals[source] = None;
            search.pending_tickets[source] = None;
            Err(TellFailure::Retired(format!(
                "{error}; resident tell failed sync and its ticket was retired"
            )))
        }
    }
}

fn incumbent_value(
    ledger: &RegionalLedger,
    source: usize,
    state: &SearchState,
    vector: bool,
    improvement: f64,
) -> Result<f64, TellFailure> {
    if vector {
        return Ok(ledger.best(source).unwrap_or(0.0) + improvement.max(0.0));
    }
    state.best().map(f64::from).map_err(|error| {
        TellFailure::Retired(format!(
            "{error}; resident tell completed but ticket must be retired"
        ))
    })
}

fn enqueue_outputs(
    mut search: RegionalSearch,
    observation: ObjectiveObservation,
    routes: Vec<usize>,
    staged: Option<Buffer>,
    archive_copy: Option<Arc<Buffer>>,
) -> RegionalSearch {
    if let Some(arc_row) = archive_copy {
        if search.retained_archive.len() >= 2 * MAX_HISTORY {
            search.retained_archive.remove(0);
        }
        search.retained_archive.push((arc_row, observation));
    }
    if let Some(stable) = staged {
        for slot in routes {
            search.pending_imports[slot].push(PendingImport {
                row: stable.clone(),
                observation,
                from_region: true,
            });
        }
    }
    search
}

pub(super) fn complete(
    mut search: RegionalSearch,
    proposal: &RegionalProposal,
    observation: ObjectiveObservation,
) -> Result<(RegionalSearch, NoisyDecision), TellFailure> {
    let TellPlan {
        source,
        routes,
        staged,
        archive_copy,
    } = prepare(&search, proposal, observation)?;
    if source >= search.states.len() {
        return Err(TellFailure::Retryable("unknown region".into()));
    }
    let state = search.states.remove(source);
    let backup = state.clone();
    let (state, decision) = match apply_tell(state, &proposal.proposal, observation) {
        Ok(pair) => pair,
        Err(error) => {
            search.states.insert(source, backup);
            return Err(TellFailure::Retryable(error));
        }
    };
    let (mut search, state) = sync_state(search, source, proposal, state, backup)?;
    let vector = observation.is_vector();
    let incumbent =
        match incumbent_value(&search.ledger, source, &state, vector, decision.improvement) {
            Ok(value) => value,
            Err(failure) => {
                search.states.insert(source, state);
                return Err(failure);
            }
        };
    search.states.insert(source, state);
    let utility = if vector {
        decision.improvement
    } else {
        f64::from(observation.control().mean)
    };
    let backup_ledger = search.ledger.clone();
    match search
        .ledger
        .complete(proposal.ticket, &[utility], incumbent)
    {
        Ok(ledger) => search.ledger = ledger,
        Err(error) => {
            search.ledger = backup_ledger;
            return Err(retire_aftertell(
                &mut search.ledger,
                &mut search.states,
                &mut search.pending_proposals,
                &mut search.pending_tickets,
                source,
                proposal.ticket,
                error.to_string(),
            ));
        }
    }
    search.pending_proposals[source] = None;
    search.pending_tickets[source] = None;
    let search = enqueue_outputs(search, observation, routes, staged, archive_copy);
    Ok((search, decision))
}
