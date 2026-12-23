//! Regional lifecycle and scheduling shared by optimizer adapters.
//!
//! The ledger owns identities, outstanding-group capacity, reward statistics,
//! allocation, and restart generations. Host and resident adapters retain
//! their own numerical state and storage. This keeps execution-specific arrays
//! and device buffers out of the shared interface.

mod alloc;
mod policy;
mod ticket;

pub use alloc::{Allocation, RegionBatch, joint_select};
pub use policy::{
    AllocationPolicy, RegionController, RestartCenterPolicy, RestartCenterSelection,
    RestartMemoryPolicy, SharingPolicy, contains_ball, contains_box, maximin_idx, retain_mask,
};
pub use ticket::{RegionId, RegionSlotState, RegionTicket, RegionalError};

#[derive(Debug, Clone)]
pub(super) struct Region {
    pub(super) generation: u64,
    pub(super) pending: Option<RegionTicket>,
    pub(super) trials: u64,
    pub(super) mean: f64,
    pub(super) m2: f64,
    pub(super) best: f64,
}

#[derive(Debug, Clone)]
pub struct RegionalLedger {
    owner: u64,
    next_owner: u64,
    next_ticket: u64,
    pub(super) regions: Vec<Region>,
    pub(super) allocation: Allocation,
}

/// Type alias for [`RegionalLedger`].
pub type Portfolio = RegionalLedger;

impl RegionalLedger {
    pub fn new(initial_best: &[f64], allocation: Allocation) -> Result<Self, RegionalError> {
        if initial_best.is_empty()
            || initial_best
                .iter()
                .any(|value| value.is_nan() || *value == f64::INFINITY)
        {
            return Err(RegionalError::InvalidOutcome);
        }
        if matches!(
            allocation,
            Allocation::IncumbentUcb1 { exploration }
                if !exploration.is_finite() || exploration < 0.0
        ) {
            return Err(RegionalError::InvalidAllocation);
        }
        let owner = 1;
        let next_owner = 2;
        Ok(Self {
            owner,
            next_owner,
            next_ticket: 1,
            regions: initial_best
                .iter()
                .map(|&best| Region {
                    generation: 0,
                    pending: None,
                    trials: 0,
                    mean: 0.0,
                    m2: 0.0,
                    best,
                })
                .collect(),
            allocation,
        })
    }

    pub fn len(&self) -> usize {
        self.regions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    pub fn generation(&self, slot: usize) -> Option<u64> {
        self.regions.get(slot).map(|region| region.generation)
    }

    pub fn trials(&self) -> Vec<u64> {
        self.regions.iter().map(|region| region.trials).collect()
    }

    pub fn trial_count(&self, slot: usize) -> Option<u64> {
        self.regions.get(slot).map(|region| region.trials)
    }

    pub fn mean(&self, slot: usize) -> Option<f64> {
        self.regions.get(slot).map(|region| region.mean)
    }

    pub fn variance(&self, slot: usize) -> Option<f64> {
        let region = self.regions.get(slot)?;
        (region.trials > 1).then(|| region.m2 / (region.trials - 1) as f64)
    }

    pub fn best(&self, slot: usize) -> Option<f64> {
        self.regions.get(slot).map(|region| region.best)
    }

    pub fn best_region(&self) -> (usize, f64) {
        self.regions
            .iter()
            .enumerate()
            .max_by(|(left_slot, left), (right_slot, right)| {
                left.best
                    .total_cmp(&right.best)
                    .then_with(|| right_slot.cmp(left_slot))
            })
            .map(|(slot, region)| (slot, region.best))
            .expect("regional ledger is nonempty")
    }

    pub fn is_pending(&self, slot: usize) -> Option<bool> {
        self.regions
            .get(slot)
            .map(|region| region.pending.is_some())
    }

    pub fn issue(mut self, slot: usize) -> Result<(Self, RegionTicket), RegionalError> {
        let region = self
            .regions
            .get_mut(slot)
            .ok_or(RegionalError::InvalidRegion)?;
        if region.pending.is_some() {
            return Err(RegionalError::RegionBusy);
        }
        let sequence = self.next_ticket;
        self.next_ticket = sequence
            .checked_add(1)
            .ok_or(RegionalError::CounterExhausted)?;
        let ticket = RegionTicket::from_parts(self.owner, sequence, slot, region.generation);
        region.pending = Some(ticket);
        Ok((self, ticket))
    }

    pub fn validate(&self, ticket: RegionTicket) -> Result<(), RegionalError> {
        if ticket.owner != self.owner
            || self
                .regions
                .get(ticket.region.slot)
                .and_then(|region| region.pending)
                != Some(ticket)
        {
            return Err(RegionalError::StaleTicket);
        }
        Ok(())
    }

    pub fn complete(
        self,
        ticket: RegionTicket,
        rewards: &[f64],
        incumbent: f64,
    ) -> Result<Self, RegionalError> {
        self.validate(ticket)?;
        self.observe(ticket.region.slot, rewards, incumbent)?
            .finish(ticket)
    }

    pub fn observe(
        mut self,
        slot: usize,
        rewards: &[f64],
        incumbent: f64,
    ) -> Result<Self, RegionalError> {
        if rewards.iter().any(|value| !value.is_finite())
            || incumbent.is_nan()
            || incumbent == f64::INFINITY
        {
            return Err(RegionalError::InvalidOutcome);
        }
        let region = self
            .regions
            .get_mut(slot)
            .ok_or(RegionalError::InvalidRegion)?;
        let added = u64::try_from(rewards.len()).map_err(|_| RegionalError::CounterExhausted)?;
        region
            .trials
            .checked_add(added)
            .ok_or(RegionalError::CounterExhausted)?;
        for &reward in rewards {
            region.trials += 1;
            let count = region.trials as f64;
            let delta = reward - region.mean;
            region.mean += delta / count;
            region.m2 += delta * (reward - region.mean);
        }
        region.best = incumbent;
        Ok(self)
    }

    pub fn adopt_shared(mut self, slot: usize, reward: f64) -> Result<(Self, bool), RegionalError> {
        if !reward.is_finite() {
            return Err(RegionalError::InvalidOutcome);
        }
        let region = self
            .regions
            .get_mut(slot)
            .ok_or(RegionalError::InvalidRegion)?;
        let improved = reward > region.best;
        if improved {
            region.best = reward;
        }
        Ok((self, improved))
    }

    pub fn finish(mut self, ticket: RegionTicket) -> Result<Self, RegionalError> {
        self.validate(ticket)?;
        self.regions[ticket.region.slot].pending = None;
        Ok(self)
    }

    pub fn retire(self, ticket: RegionTicket) -> Result<Self, RegionalError> {
        self.finish(ticket)
    }

    pub fn restart(
        mut self,
        slot: usize,
        incumbent: f64,
    ) -> Result<(Self, Option<RegionTicket>), RegionalError> {
        if incumbent.is_nan() || incumbent == f64::INFINITY {
            return Err(RegionalError::InvalidOutcome);
        }
        let region = self
            .regions
            .get_mut(slot)
            .ok_or(RegionalError::InvalidRegion)?;
        let generation = region
            .generation
            .checked_add(1)
            .ok_or(RegionalError::CounterExhausted)?;
        let abandoned = region.pending;
        *region = Region {
            generation,
            pending: None,
            trials: 0,
            mean: 0.0,
            m2: 0.0,
            best: incumbent,
        };
        Ok((self, abandoned))
    }

    pub fn owner(&self) -> u64 {
        self.owner
    }

    pub fn next_owner(&self) -> u64 {
        self.next_owner
    }

    pub fn next_ticket(&self) -> u64 {
        self.next_ticket
    }

    pub fn slots(&self) -> Vec<RegionSlotState> {
        self.regions
            .iter()
            .map(|r| RegionSlotState {
                generation: r.generation,
                pending_seq: r.pending.map(|t| t.sequence),
                trials: r.trials,
                mean: r.mean,
                m2: r.m2,
                best: r.best,
            })
            .collect()
    }

    pub fn restore(
        mut self,
        next_ticket: u64,
        slots: &[RegionSlotState],
    ) -> Result<(Self, u64), RegionalError> {
        if slots.len() != self.regions.len() {
            return Err(RegionalError::InvalidRegion);
        }
        if next_ticket < 1 {
            return Err(RegionalError::StaleTicket);
        }
        for s in slots {
            if !s.mean.is_finite()
                || !s.m2.is_finite()
                || s.m2 < 0.0
                || s.best.is_nan()
                || s.best == f64::INFINITY
            {
                return Err(RegionalError::InvalidOutcome);
            }
            if let Some(seq) = s.pending_seq
                && (seq < 1 || seq >= next_ticket)
            {
                return Err(RegionalError::StaleTicket);
            }
        }
        let owner = self.next_owner;
        self.next_owner = self
            .next_owner
            .checked_add(1)
            .ok_or(RegionalError::CounterExhausted)?;
        self.owner = owner;
        self.next_ticket = next_ticket;
        for (idx, (region, s)) in self.regions.iter_mut().zip(slots.iter()).enumerate() {
            *region = Region {
                generation: s.generation,
                pending: s
                    .pending_seq
                    .map(|seq| RegionTicket::from_parts(owner, seq, idx, s.generation)),
                trials: s.trials,
                mean: s.mean,
                m2: s.m2,
                best: s.best,
            };
        }
        Ok((self, owner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle() {
        let ledger = RegionalLedger::new(&[f64::NEG_INFINITY], Allocation::LeastTrials).unwrap();
        let (ledger, ticket) = ledger.issue(0).unwrap();
        let ledger = ledger.complete(ticket, &[1.0, 3.0], 3.0).unwrap();
        assert_eq!(ledger.trials(), [2]);
        assert_eq!(ledger.mean(0), Some(2.0));
        assert_eq!(ledger.variance(0), Some(2.0));
        assert!(ledger.validate(ticket).is_err());
    }

    #[test]
    fn allocation() {
        let ledger = RegionalLedger::new(&[0.0; 3], Allocation::LeastTrials).unwrap();
        let ledger = ledger.observe(0, &[1.0], 1.0).unwrap();
        let (ledger, busy) = ledger.issue(1).unwrap();
        let batches = ledger.allocate(4, &[true; 3]).unwrap();
        assert_eq!(
            batches,
            [
                RegionBatch {
                    region: 0,
                    start: 0,
                    len: 2,
                },
                RegionBatch {
                    region: 2,
                    start: 2,
                    len: 2,
                },
            ]
        );
        let _ledger = ledger.retire(busy).unwrap();
    }

    #[test]
    fn restart_pending() {
        let ledger = RegionalLedger::new(&[1.0], Allocation::LeastTrials).unwrap();
        let (ledger, ticket) = ledger.issue(0).unwrap();
        let (ledger, abandoned) = ledger.restart(0, 3.0).unwrap();
        assert_eq!(abandoned, Some(ticket));
        assert_eq!(ledger.generation(0), Some(1));
        assert_eq!(ledger.best_region(), (0, 3.0));
        assert!(ledger.validate(ticket).is_err());
        assert_eq!(ledger.trials(), [0]);
    }

    #[test]
    fn owner_allocation() {
        let ledger = RegionalLedger::new(&[0.0], Allocation::LeastTrials).unwrap();
        assert_eq!(ledger.owner(), 1);
        assert_eq!(ledger.next_owner(), 2);

        let slots = ledger.slots();
        let (ledger, new_owner) = ledger.restore(10, &slots).unwrap();
        assert_eq!(new_owner, 2);
        assert_eq!(ledger.owner(), 2);
        assert_eq!(ledger.next_owner(), 3);
        assert_eq!(ledger.next_ticket(), 10);

        let ledger2 = RegionalLedger::new(&[0.0], Allocation::LeastTrials).unwrap();
        assert_eq!(ledger2.owner(), 1);
        assert_eq!(ledger2.next_owner(), 2);
    }
}
