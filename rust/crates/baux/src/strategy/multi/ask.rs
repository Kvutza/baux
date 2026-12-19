//! Issue regional proposals while respecting per-slot capacity.

use baux::semantics::key::Key;

use super::super::selection::{CandidateSegment, pool_region, pool_scores};
use super::*;
use crate::candidates::{SobolStep, build_pool};
use crate::hash::Prng;
use crate::optimizer::multi_tr::MultiTrustRegionState;
use crate::posterior::{RemappedPool, materialize_selected};

fn restart_slot(
    multi_tr: MultiTrustRegionState,
    region: usize,
    rng: Prng,
) -> Result<(MultiTrustRegionState, Prng), ENNError> {
    let (center, rng) = multi_tr
        .choose_center(region, rng)
        .map_err(|error| ENNError::InvalidParameter(error.to_string()))?;
    let next = multi_tr
        .restart_region(region, &center.view())
        .map_err(|error| ENNError::InvalidParameter(error.to_string()))?;
    Ok((next, rng))
}

pub(super) fn restart_inactive(
    mut multi_tr: MultiTrustRegionState,
    mut rng: Prng,
) -> Result<(MultiTrustRegionState, Prng), ENNError> {
    for region in 0..multi_tr.num_regions() {
        if !multi_tr.active_mask[region] {
            let (next_tr, next_rng) = restart_slot(multi_tr, region, rng)?;
            multi_tr = next_tr;
            rng = next_rng;
        }
    }
    Ok((multi_tr, rng))
}

struct RegionSpec {
    region: usize,
    arms: usize,
    num_candidates: usize,
    key: Key,
    sobol: Option<SobolStep>,
    center: Array1<f64>,
    lower: Array1<f64>,
    upper: Array1<f64>,
}

type CollectedSpecs = (BayesOptimizer, Vec<RegionSpec>, Option<Array2<f64>>, Prng);

fn collect_specs(
    mut optimizer: BayesOptimizer,
    batches: Vec<crate::optimizer::RegionBatch>,
    ls_ref: Option<ArrayView1<f64>>,
    mut rng: Prng,
) -> Result<CollectedSpecs, ENNError> {
    let num_dim = optimizer.num_dim();
    let config = optimizer.proposals.config().clone();
    let pending_points = match optimizer.regions.as_ref() {
        TrustRegionState::Multi {
            pending: Some(proposal),
            ..
        } => {
            let rows = proposal
                .outcomes
                .iter()
                .enumerate()
                .filter_map(|(row, outcome)| {
                    matches!(outcome, EvaluationStatus::Pending).then_some(row)
                })
                .collect::<Vec<_>>();
            Some(proposal.x.select(Axis(0), &rows))
        }
        _ => None,
    };

    let mut specs = Vec::with_capacity(batches.len());
    for batch in batches {
        let (center, (lower, upper)) = match optimizer.regions.as_ref() {
            TrustRegionState::Multi { state, .. } => (
                state.centers.row(batch.region).to_owned(),
                state.compute_bounds(batch.region, ls_ref.as_ref()),
            ),
            _ => unreachable!("multi-region ask requires TrustRegionState::Multi"),
        };
        let num_candidates = config.num_candidates(num_dim, batch.len);
        optimizer.telemetry.num_candidates += num_candidates;
        let (next_rng, seed) = rng.next_u64();
        rng = next_rng;
        let key = Key::new(seed);
        let (proposals, sobol) = optimizer.proposals.advance_sobol(num_candidates)?;
        optimizer.proposals = proposals;
        specs.push(RegionSpec {
            region: batch.region,
            arms: batch.len,
            num_candidates,
            key,
            sobol,
            center,
            lower,
            upper,
        });
    }
    Ok((optimizer, specs, pending_points, rng))
}

fn select_regions(
    optimizer: &BayesOptimizer,
    specs: &[RegionSpec],
    pending_points: Option<&Array2<f64>>,
    mut rng: Prng,
) -> Result<(Array2<f64>, Vec<CandidateSegment>, Prng), ENNError> {
    let TrustRegionState::Multi { state, .. } = optimizer.regions.as_ref() else {
        unreachable!("select_regions requires TrustRegionState::Multi");
    };
    let config = optimizer.proposals.config();
    let mut blocks = Vec::with_capacity(specs.len());
    let mut segments = Vec::with_capacity(specs.len());
    let mut offset = 0usize;

    for spec in specs {
        let pool = build_pool(
            spec.key,
            spec.center.as_slice().expect("center contiguous"),
            spec.lower.as_slice().expect("lower contiguous"),
            spec.upper.as_slice().expect("upper contiguous"),
            spec.num_candidates,
            config.candidate_rv,
            config.coord_system,
            &config.tied_dims,
            false,
            config.num_pert,
            spec.sobol.as_ref(),
        )?;
        let (selected, next_rng) = match pending_points {
            Some(points) => {
                let remapped = RemappedPool::exclude_pending(&pool, points, spec.arms)?;
                pool_region(optimizer, state, spec.region, &remapped, spec.arms, rng)?
            }
            None => pool_region(optimizer, state, spec.region, &pool, spec.arms, rng)?,
        };
        rng = next_rng;
        let end = offset + selected.nrows();
        segments.push(CandidateSegment {
            start: offset,
            end,
            arms: selected.nrows(),
            region: spec.region,
        });
        offset = end;
        blocks.push(selected);
    }

    let views = blocks.iter().map(|b| b.view()).collect::<Vec<_>>();
    let combined = ndarray::concatenate(Axis(0), &views)
        .map_err(|error| ENNError::InvalidParameter(error.to_string()))?;
    Ok((combined, segments, rng))
}

fn joint_regions(
    optimizer: &BayesOptimizer,
    specs: &[RegionSpec],
    pending_points: Option<&Array2<f64>>,
    num_arms: usize,
    mut rng: Prng,
) -> Result<(Array2<f64>, Vec<CandidateSegment>, Prng), ENNError> {
    let TrustRegionState::Multi { state, .. } = optimizer.regions.as_ref() else {
        unreachable!("joint_regions requires TrustRegionState::Multi");
    };
    let config = optimizer.proposals.config();
    let mut scored = Vec::new();

    for (spec_idx, spec) in specs.iter().enumerate() {
        let pool = build_pool(
            spec.key,
            spec.center.as_slice().expect("center contiguous"),
            spec.lower.as_slice().expect("lower contiguous"),
            spec.upper.as_slice().expect("upper contiguous"),
            spec.num_candidates,
            config.candidate_rv,
            config.coord_system,
            &config.tied_dims,
            false,
            config.num_pert,
            spec.sobol.as_ref(),
        )?;
        let (scores, next_rng) = match pending_points {
            Some(points) => {
                let remapped = RemappedPool::exclude_pending(&pool, points, spec.arms)?;
                pool_scores(optimizer, state, spec.region, &remapped, rng)?
            }
            None => pool_scores(optimizer, state, spec.region, &pool, rng)?,
        };
        rng = next_rng;
        for (cand, score) in scores.into_iter().enumerate() {
            scored.push((score, spec_idx, cand));
        }
    }

    let (rng, mut scored) = rng.shuffle(scored);
    scored.sort_by(|left, right| {
        use baux::semantics::optimizer::surrogate::BetterScore;
        BetterScore(right.0).cmp(&BetterScore(left.0))
    });
    let chosen = &scored[..num_arms.min(scored.len())];

    let mut blocks = Vec::new();
    let mut winners = Vec::new();
    let mut offset = 0usize;
    for (spec_idx, spec) in specs.iter().enumerate() {
        let group: Vec<usize> = chosen
            .iter()
            .filter(|&&(_, idx, _)| idx == spec_idx)
            .map(|&(_, _, cand)| cand)
            .collect();
        if group.is_empty() {
            continue;
        }
        let pool = build_pool(
            spec.key,
            spec.center.as_slice().expect("center contiguous"),
            spec.lower.as_slice().expect("lower contiguous"),
            spec.upper.as_slice().expect("upper contiguous"),
            spec.num_candidates,
            config.candidate_rv,
            config.coord_system,
            &config.tied_dims,
            false,
            config.num_pert,
            spec.sobol.as_ref(),
        )?;
        let block = match pending_points {
            Some(points) => {
                let remapped = RemappedPool::exclude_pending(&pool, points, spec.arms)?;
                materialize_selected(&remapped, &group)
            }
            None => materialize_selected(&pool, &group),
        };
        let end = offset + block.nrows();
        winners.push(CandidateSegment {
            start: offset,
            end,
            arms: block.nrows(),
            region: spec.region,
        });
        offset = end;
        blocks.push(block);
    }

    let views = blocks.iter().map(|b| b.view()).collect::<Vec<_>>();
    let combined = ndarray::concatenate(Axis(0), &views)
        .map_err(|error| ENNError::InvalidParameter(error.to_string()))?;
    Ok((combined, winners, rng))
}

fn append_pending(
    state: &MultiTrustRegionState,
    existing: &PendingProposal,
    next: PendingProposal,
) -> Result<PendingProposal, ENNError> {
    let old_arms = existing.arms.as_ref().ok_or_else(|| {
        ENNError::InvalidParameter("regional ask cannot extend warm-up work".into())
    })?;
    let new_arms = next.arms.ok_or_else(|| {
        ENNError::InvalidParameter("regional ask requires region provenance".into())
    })?;
    // Retain resolved rows only until their region has received controller
    // credit. That keeps a slow region's group intact while fast regions issue
    // subsequent groups without double counting the old results.
    let keep = old_arms
        .iter()
        .enumerate()
        .filter_map(|(row, arm)| {
            (matches!(existing.outcomes[row], EvaluationStatus::Pending)
                || state.validate(arm.ticket).is_ok())
            .then_some(row)
        })
        .collect::<Vec<_>>();
    let old_x = existing.x.select(Axis(0), &keep);
    let x = ndarray::concatenate(Axis(0), &[old_x.view(), next.x.view()])
        .map_err(|error| ENNError::InvalidParameter(error.to_string()))?;
    let mut ids = keep
        .iter()
        .map(|&row| existing.ids[row])
        .collect::<Vec<_>>();
    ids.extend(next.ids);
    let mut outcomes = keep
        .iter()
        .map(|&row| existing.outcomes[row])
        .collect::<Vec<_>>();
    outcomes.extend(next.outcomes);
    let mut arms = keep.iter().map(|&row| old_arms[row]).collect::<Vec<_>>();
    arms.extend(new_arms);
    Ok(PendingProposal {
        ids,
        arms: Some(arms),
        x,
        outcomes,
        ordered_tell_allowed: false,
    })
}

fn allocate_idle(
    mut state: MultiTrustRegionState,
    num_arms: usize,
    mut rng: Prng,
) -> Result<
    (
        MultiTrustRegionState,
        Vec<crate::optimizer::RegionBatch>,
        Prng,
    ),
    ENNError,
> {
    if num_arms == 0 {
        return Err(ENNError::InvalidParameter(
            "regional allocation inputs are invalid".into(),
        ));
    }
    for slot in 0..state.num_regions() {
        if state.is_pending(slot) == Some(false) && !state.active_mask[slot] {
            let (next_state, next_rng) = restart_slot(state, slot, rng)?;
            state = next_state;
            rng = next_rng;
        }
    }
    if state.allocation_policy() == crate::optimizer::AllocationPolicy::JointAcquisition {
        let mut batches = Vec::new();
        let mut start = 0;
        for slot in 0..state.num_regions() {
            if state.active_mask[slot] && state.is_pending(slot) == Some(false) {
                batches.push(crate::optimizer::RegionBatch {
                    region: slot,
                    start,
                    len: num_arms,
                });
                start += num_arms;
            }
        }
        if batches.is_empty() {
            return Err(ENNError::InvalidParameter(
                "all regional slots have outstanding evaluations".into(),
            ));
        }
        return Ok((state, batches, rng));
    }
    let batches = state
        .allocate(num_arms)
        .map_err(|error| ENNError::InvalidParameter(error.to_string()))?;
    Ok((state, batches, rng))
}

fn ask_warmup(
    optimizer: BayesOptimizer,
    num_arms: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Option<Array2<f64>>, Prng), ENNError> {
    if matches!(
        optimizer.regions.as_ref(),
        TrustRegionState::Multi {
            pending: Some(PendingProposal { arms: None, .. }),
            ..
        }
    ) {
        return Err(ENNError::InvalidParameter(
            "finish the outstanding warm-up batch before asking again".into(),
        ));
    }
    if !optimizer.warmup.in_init() {
        return Ok((optimizer, None, rng));
    }
    let state = InitStrategyState::new(optimizer.warmup.kind, optimizer.warmup.budget);
    let (optimizer, x, rng) = ask_init(&state, optimizer, num_arms, rng)?;
    let (optimizer, ids) = optimizer.issue_ids(x.nrows())?;
    let x_saved = x.clone();
    let optimizer = optimizer.update_regions(|regions| match regions {
        TrustRegionState::Multi { state, .. } => TrustRegionState::Multi {
            state,
            pending: Some(PendingProposal {
                outcomes: vec![EvaluationStatus::Pending; x_saved.nrows()],
                ids,
                arms: None,
                x: x_saved,
                ordered_tell_allowed: true,
            }),
        },
        other => other,
    });
    Ok((optimizer, Some(x), rng))
}

fn record_proposal(
    optimizer: BayesOptimizer,
    segments: &[CandidateSegment],
    selected: &Array2<f64>,
) -> Result<BayesOptimizer, ENNError> {
    let (optimizer, ids) =
        optimizer.issue_ids(segments.iter().map(|segment| segment.arms).sum())?;
    optimizer.map_regions(|regions| {
        let TrustRegionState::Multi { mut state, pending } = regions else {
            unreachable!("ask_multi requires TrustRegionState::Multi");
        };
        let mut tickets = Vec::with_capacity(segments.len());
        for segment in segments {
            match state.issue(segment.region) {
                Ok((next_state, ticket)) => {
                    state = next_state;
                    tickets.push(ticket);
                }
                Err(error) => {
                    return Err(ENNError::InvalidParameter(error.to_string()));
                }
            }
        }
        let arms = segments
            .iter()
            .zip(tickets.iter().copied())
            .flat_map(|(segment, ticket)| {
                std::iter::repeat_n(
                    crate::optimizer::RegionProvenance {
                        slot: segment.region,
                        generation: ticket.region.generation,
                        ticket,
                    },
                    segment.arms,
                )
            })
            .collect::<Vec<_>>();
        let next = PendingProposal {
            ids,
            outcomes: vec![EvaluationStatus::Pending; arms.len()],
            arms: Some(arms),
            x: selected.clone(),
            ordered_tell_allowed: true,
        };
        let next_pending = if let Some(existing) = pending.as_ref() {
            Some(append_pending(&state, existing, next)?)
        } else {
            Some(next)
        };
        Ok(TrustRegionState::Multi {
            state,
            pending: next_pending,
        })
    })
}

fn sync_models(
    mut optimizer: BayesOptimizer,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    let Some(models) = optimizer.local_models.take() else {
        return Ok((optimizer, rng));
    };
    let TrustRegionState::Multi { state, .. } = optimizer.regions.as_ref() else {
        unreachable!("ask_multi requires TrustRegionState::Multi");
    };
    let (synced, next_rng) = models.sync(state, rng)?;
    optimizer.local_models = Some(synced);
    Ok((optimizer, next_rng))
}

pub(in crate::strategy) fn ask_multi(
    optimizer: BayesOptimizer,
    num_arms: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Array2<f64>, Prng), ENNError> {
    let (optimizer, warmup_x, rng) = ask_warmup(optimizer, num_arms, rng)?;
    if let Some(x) = warmup_x {
        return Ok((optimizer, x, rng));
    }

    let (optimizer, (batches, rng)) = optimizer.fold_regions(|regions| {
        let TrustRegionState::Multi { state, pending } = regions else {
            unreachable!("ask_multi requires TrustRegionState::Multi");
        };
        let (state, batches, rng) = allocate_idle(state, num_arms, rng)?;
        Ok((TrustRegionState::Multi { state, pending }, (batches, rng)))
    })?;
    let (mut optimizer, rng) = sync_models(optimizer, rng)?;

    let lengthscales = optimizer.surrogate().and_then(|s| s.lengthscales());
    optimizer.telemetry.num_candidates = 0;
    optimizer.telemetry.dt_sel = 0.0;
    let (mut optimizer, specs, pending_points, rng) = collect_specs(
        optimizer,
        batches,
        lengthscales.as_ref().map(|ls| ls.view()),
        rng,
    )?;

    if specs.is_empty() {
        return Err(ENNError::InvalidParameter(
            "experimental strategy produced no candidates".to_string(),
        ));
    }

    let is_joint = matches!(
        optimizer.regions.as_ref(),
        TrustRegionState::Multi { state, .. }
            if state.allocation_policy() == crate::optimizer::AllocationPolicy::JointAcquisition
    );
    let (selected, segments, rng) = if is_joint {
        joint_regions(&optimizer, &specs, pending_points.as_ref(), num_arms, rng)?
    } else {
        select_regions(&optimizer, &specs, pending_points.as_ref(), rng)?
    };
    optimizer.telemetry.dt_sel = 0.0;

    let optimizer = record_proposal(optimizer, &segments, &selected)?;
    Ok((optimizer, selected, rng))
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, Axis, array};

    use crate::error::ENNError;

    fn exclude_pending(
        candidates: Array2<f64>,
        pending: &Array2<f64>,
        arms: usize,
    ) -> Result<Array2<f64>, ENNError> {
        let keep = candidates
            .rows()
            .into_iter()
            .enumerate()
            .filter_map(|(row, candidate)| {
                pending
                    .rows()
                    .into_iter()
                    .all(|point| point != candidate)
                    .then_some(row)
            })
            .collect::<Vec<_>>();
        if keep.len() < arms {
            return Err(ENNError::InvalidParameter(
                "candidate pool has too few points distinct from pending evaluations".into(),
            ));
        }
        Ok(candidates.select(Axis(0), &keep))
    }

    #[test]
    fn pending_exclusion() {
        let candidates = array![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]];
        let pending = array![[0.3, 0.4]];
        let eligible = exclude_pending(candidates.clone(), &pending, 2).unwrap();
        assert_eq!(eligible, array![[0.1, 0.2], [0.5, 0.6]]);
        assert!(exclude_pending(candidates, &pending, 3).is_err());
    }
}
