//! Regional batch allocation and joint acquisition selection.

use super::{RegionalError, RegionalLedger};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionBatch {
    pub region: usize,
    pub start: usize,
    pub len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Allocation {
    LeastTrials,
    IncumbentUcb1 { exploration: f64 },
    JointAcquisition,
}

/// `#![no_std]` global `JointAcquisition` selector across eligible active
/// regions using NaN-safe
/// [`baux::semantics::optimizer::surrogate::BetterScore`] and `Key::fold`
/// tie-breaking over [`baux::semantics::real::Real`].
pub fn joint_select<T: baux::semantics::real::Real>(
    scores: &[T],
    regions: &[usize],
    eligible: &[bool],
    key: baux::semantics::key::Key,
    out: &mut [usize],
) -> usize {
    use baux::semantics::optimizer::surrogate::BetterScore;
    let n = scores.len().min(regions.len());
    let cap = out.len().min(n);
    if cap == 0 {
        return 0;
    }
    let mut len = 0usize;
    for idx in 0..n {
        let reg = regions[idx];
        if reg >= eligible.len() || !eligible[reg] {
            continue;
        }
        let sc = BetterScore(scores[idx]);
        let tie = key.fold(idx as u64).seed();
        let key_curr = (sc, tie, core::cmp::Reverse(idx));
        if len == cap {
            let last = out[len - 1];
            let key_last = (
                BetterScore(scores[last]),
                key.fold(last as u64).seed(),
                core::cmp::Reverse(last),
            );
            if key_curr <= key_last {
                continue;
            }
        } else {
            len += 1;
        }
        let mut pos = len - 1;
        while pos > 0 {
            let prev = out[pos - 1];
            let key_prev = (
                BetterScore(scores[prev]),
                key.fold(prev as u64).seed(),
                core::cmp::Reverse(prev),
            );
            if key_curr > key_prev {
                out[pos] = prev;
                pos -= 1;
            } else {
                break;
            }
        }
        out[pos] = idx;
    }
    len
}

impl RegionalLedger {
    pub fn allocate(
        &self,
        budget: usize,
        eligible: &[bool],
    ) -> Result<Vec<RegionBatch>, RegionalError> {
        let utility = self
            .regions
            .iter()
            .map(|region| {
                if region.best.is_finite() {
                    region.best
                } else {
                    region.mean
                }
            })
            .collect::<Vec<_>>();
        self.allocate_with(budget, eligible, &utility)
    }

    /// Allocate a positive candidate budget across eligible regions.
    ///
    /// Requires `budget > 0`, one `eligible` and `utility` entry per region,
    /// and finite utilities; otherwise returns `InvalidAllocation`.
    pub fn allocate_with(
        &self,
        budget: usize,
        eligible: &[bool],
        utility: &[f64],
    ) -> Result<Vec<RegionBatch>, RegionalError> {
        if budget == 0
            || eligible.len() != self.len()
            || utility.len() != self.len()
            || utility.iter().any(|value| !value.is_finite())
        {
            return Err(RegionalError::InvalidAllocation);
        }
        let available = self
            .regions
            .iter()
            .enumerate()
            .filter_map(|(slot, region)| {
                (eligible[slot] && region.pending.is_none()).then_some(slot)
            })
            .collect::<Vec<_>>();
        if available.is_empty() {
            return Err(RegionalError::NoAvailableRegion);
        }
        match self.allocation {
            Allocation::LeastTrials => self.allocate_least(budget, available),
            Allocation::IncumbentUcb1 { exploration } => {
                self.allocate_ucb(budget, available, utility, exploration)
            }
            Allocation::JointAcquisition => self.allocate_ucb(budget, available, utility, 0.0),
        }
    }

    fn allocate_least(
        &self,
        budget: usize,
        available: Vec<usize>,
    ) -> Result<Vec<RegionBatch>, RegionalError> {
        let mut counts = vec![0usize; self.len()];
        for _ in 0..budget {
            let slot = available
                .iter()
                .copied()
                .min_by_key(|&slot| {
                    (
                        u128::from(self.regions[slot].trials) + counts[slot] as u128,
                        slot,
                    )
                })
                .ok_or(RegionalError::NoAvailableRegion)?;
            counts[slot] += 1;
        }
        Ok(Self::batches(available, &counts))
    }

    fn allocate_ucb(
        &self,
        budget: usize,
        mut available: Vec<usize>,
        utility: &[f64],
        exploration: f64,
    ) -> Result<Vec<RegionBatch>, RegionalError> {
        let norm = norm_utility(&available, utility);
        let total = self
            .regions
            .iter()
            .map(|region| region.trials)
            .sum::<u64>()
            .max(1) as f64;
        if budget < available.len() {
            available.sort_by(|&left, &right| {
                self.priority(right, 0, total, norm[right], exploration)
                    .total_cmp(&self.priority(left, 0, total, norm[left], exploration))
                    .then_with(|| left.cmp(&right))
            });
            let mut counts = vec![0usize; self.len()];
            for &slot in available.iter().take(budget) {
                counts[slot] = 1;
            }
            return Ok(Self::batches(available, &counts));
        }
        let mut counts = vec![0usize; self.len()];
        for &slot in &available {
            counts[slot] = 1;
        }
        for _ in available.len()..budget {
            let slot = available
                .iter()
                .copied()
                .max_by(|&left, &right| {
                    self.priority(left, counts[left], total, norm[left], exploration)
                        .total_cmp(&self.priority(
                            right,
                            counts[right],
                            total,
                            norm[right],
                            exploration,
                        ))
                        .then_with(|| right.cmp(&left))
                })
                .ok_or(RegionalError::NoAvailableRegion)?;
            counts[slot] += 1;
        }
        Ok(Self::batches(available, &counts))
    }

    fn batches(available: Vec<usize>, counts: &[usize]) -> Vec<RegionBatch> {
        let mut start = 0;
        available
            .into_iter()
            .filter_map(|region| {
                let len = counts[region];
                if len == 0 {
                    return None;
                }
                let batch = RegionBatch { region, start, len };
                start += len;
                Some(batch)
            })
            .collect()
    }

    fn priority(
        &self,
        slot: usize,
        queued: usize,
        total: f64,
        utility: f64,
        exploration: f64,
    ) -> f64 {
        if exploration == 0.0 {
            return utility;
        }
        let trials = self.regions[slot].trials as f64;
        let effective = (trials + queued as f64).max(1e-6);
        utility + exploration * ((total + self.len() as f64 + 1.0).ln() / effective).sqrt()
    }
}

fn norm_utility(available: &[usize], utility: &[f64]) -> Vec<f64> {
    let lo = available
        .iter()
        .map(|&slot| utility[slot])
        .fold(f64::INFINITY, f64::min);
    let hi = available
        .iter()
        .map(|&slot| utility[slot])
        .fold(f64::NEG_INFINITY, f64::max);
    let span = hi - lo;
    if span > 1e-12 && span.is_finite() {
        utility
            .iter()
            .map(|&val| ((val - lo) / span).clamp(0.0, 1.0))
            .collect()
    } else {
        vec![0.5; utility.len()]
    }
}
