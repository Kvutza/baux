//! BayesOptimizer state machine decomposed into orthogonal scientific roles.

mod build;
mod incumbent;
mod inspection;
pub mod multi_tr;
pub mod obs_access;
mod observation_delta;
mod proposal;
mod regional_models;
mod strategy;
mod tr_state;

pub use crate::scratch::ImLog;
pub use incumbent::{IncumbentLedger, IncumbentPoint};
pub use inspection::DomainFrame;
pub use multi_tr::{
    AllocationPolicy, EvaluationId, MultiTrustRegion, MultiTrustRegionConfig,
    MultiTrustRegionState, PendingProposal, RegionBatch, RegionCandidate, RegionController,
    RegionProvenance, RestartCenterPolicy, RestartCenterSelection, RestartMemoryPolicy,
    SharingPolicy,
};
pub use obs_access::{PosteriorBackend, PosteriorStore};
pub use observation_delta::{HostCursor, Lifecycle, ObservationDelta, WarmupMode, WarmupSchedule};
pub use proposal::ProposalEngine;
pub use regional_models::{RegionalModelFactory, RegionalModels};
pub use strategy::{InitStrategyState, Strategy, StrategyState, TurboStrategyState};
pub use tr_state::TrustRegionState;

use std::sync::Arc;

use ndarray::ArrayView2;

use crate::config::OptimizerConfig;
use crate::error::ENNError;

/// Fold a 32-byte optimizer digest with host cursor fields into lowercase hex.
pub fn fold_digest(digest: &[u8; 32], seed: u64, epoch: u64, identified: bool) -> String {
    let mut buf = [0u8; 49];
    buf[..32].copy_from_slice(digest);
    buf[32..40].copy_from_slice(&seed.to_le_bytes());
    buf[40..48].copy_from_slice(&epoch.to_le_bytes());
    buf[48] = u8::from(identified);
    wire::blake3::hash(&buf)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Telemetry for timing.
#[derive(Debug, Clone, Default)]
pub struct Telemetry {
    pub dt_fit: f64,
    pub dt_gen: f64,
    pub dt_sel: f64,
    pub dt_tell: f64,
    pub num_candidates: usize,
}

/// Role-decomposed Bayesian optimizer state machine with $O(1)$ structural
/// `Clone` / `fork()` and FBIP in-place transitions.
#[derive(Clone)]
pub struct BayesOptimizer {
    pub(crate) domain: Arc<DomainFrame>,
    pub(crate) config: Arc<OptimizerConfig>,
    pub(crate) warmup: WarmupSchedule,
    pub(crate) posterior: PosteriorStore,
    pub(crate) local_models: Option<RegionalModels>,
    pub(crate) incumbent: IncumbentLedger,
    pub(crate) regions: Arc<TrustRegionState>,
    pub(crate) proposals: ProposalEngine,
    pub(crate) telemetry: Telemetry,
    pub(crate) next_eval_id: u64,
}

impl BayesOptimizer {
    pub fn is_disk(&self) -> bool {
        self.posterior.is_disk()
    }
}

impl std::fmt::Debug for BayesOptimizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BayesOptimizer")
            .field("obs_count", &self.posterior.obs_count())
            .field("warmup", &self.warmup)
            .field("regions", &self.regions)
            .field("next_eval_id", &self.next_eval_id)
            .finish()
    }
}

const _: fn() = || {
    fn assert_sync<T: Send + Sync>() {}
    assert_sync::<BayesOptimizer>();
};

impl BayesOptimizer {
    #[inline(always)]
    pub fn update_regions<F>(mut self, f: F) -> Self
    where
        F: FnOnce(TrustRegionState) -> TrustRegionState,
    {
        let slot = Arc::make_mut(&mut self.regions);
        let prev = std::mem::replace(slot, TrustRegionState::sentinel());
        *slot = f(prev);
        self
    }

    #[inline(always)]
    pub fn map_regions<F>(mut self, f: F) -> Result<Self, ENNError>
    where
        F: FnOnce(TrustRegionState) -> Result<TrustRegionState, ENNError>,
    {
        let slot = Arc::make_mut(&mut self.regions);
        let prev = std::mem::replace(slot, TrustRegionState::sentinel());
        *slot = f(prev)?;
        Ok(self)
    }

    #[inline(always)]
    pub(crate) fn fold_regions<T, F>(mut self, f: F) -> Result<(Self, T), ENNError>
    where
        F: FnOnce(TrustRegionState) -> Result<(TrustRegionState, T), ENNError>,
    {
        let slot = Arc::make_mut(&mut self.regions);
        let prev = std::mem::replace(slot, TrustRegionState::sentinel());
        let (next, out) = f(prev)?;
        *slot = next;
        Ok((self, out))
    }

    /// True when `self` and `other` share identical `Arc`-backed domain,
    /// configuration, posterior store, and region state pointers.
    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.domain, &other.domain)
            && Arc::ptr_eq(&self.config, &other.config)
            && Arc::ptr_eq(&self.regions, &other.regions)
            && self.posterior.shares_storage(&other.posterior)
    }

    /// True when `self` and `other` share all sealed `ImLog` observation slabs.
    pub fn shares_slabs(&self, other: &Self) -> bool {
        self.posterior.shares_slabs(&other.posterior)
    }

    /// Adopt `donor`'s fitted `PosteriorStore` and `IncumbentLedger` in $O(1)$
    /// (`Arc::clone`) without mutating this policy arm's trust-region state.
    pub fn adopt_posterior(&self, donor: &Self) -> Result<Self, ENNError> {
        if self.num_dim() != donor.num_dim() {
            return Err(ENNError::InvalidShape {
                expected: vec![self.num_dim()],
                got: vec![donor.num_dim()],
            });
        }
        let mut next = self.clone();
        next.posterior = donor.posterior.clone();
        next.incumbent = donor.incumbent.clone();
        let done = donor.obs_count();
        if done > 0 {
            if next.warmup.in_init() {
                next.warmup = next.warmup.advance_init(done).check_transition();
            }
            next = if let Some(y_inc) = next.y_scalar().map(|y| y[0]) {
                next.update_regions(|r| r.seed_baseline(y_inc, done))
            } else {
                next.update_regions(|r| r.set_obs(done))
            };
        }
        Ok(next)
    }

    /// Deterministically issue sequential evaluation identities for pending
    /// batches.
    pub fn issue_ids(mut self, count: usize) -> Result<(Self, Vec<EvaluationId>), ENNError> {
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            ids.push(EvaluationId(self.next_eval_id));
            self.next_eval_id = self.next_eval_id.saturating_add(1);
        }
        Ok((self, ids))
    }

    /// Add observations with consumed-`self` value semantics.
    pub fn add_observations(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
    ) -> Result<(Self, ObservationDelta), ENNError> {
        let delta = self.prepare_observations(x, y)?;
        let next = self.commit_observations(&delta)?;
        Ok((next, delta))
    }

    pub(crate) fn prepare_observations(
        &self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
    ) -> Result<ObservationDelta, ENNError> {
        if x.nrows() != y.nrows() {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), y.ncols()],
                got: vec![y.nrows(), y.ncols()],
            });
        }
        let old_n = self.posterior.obs_count();
        observation_delta::observation_batch(old_n, x, y)
    }

    pub(crate) fn commit_views(
        mut self,
        old_n: usize,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
    ) -> Result<Self, ENNError> {
        let is_empirical = matches!(self.posterior.backend, PosteriorBackend::Empirical { .. });
        let is_disk = self.posterior.is_disk();
        if is_disk {
            self.posterior = self.posterior.append_disk(x, y)?;
            self.posterior = self.posterior.release_pages()?;
        }
        if is_empirical {
            self.posterior = self.posterior.append_empirical(x, y)?;
        }
        for i in 0..y.nrows() {
            self.incumbent = self.incumbent.tell_view(old_n + i, y.row(i));
        }
        Ok(self)
    }

    pub(crate) fn commit_observations(self, delta: &ObservationDelta) -> Result<Self, ENNError> {
        self.commit_views(delta.old_n, &delta.x_view(), &delta.y_view())
    }

    /// Fork this optimizer into an independent state branch in $O(1)$ via
    /// structural `Arc` sharing.
    pub fn fork(&self) -> Result<Self, ENNError> {
        Ok(self.clone())
    }

    /// Content-addressed BLAKE3 digest of canonical optimizer state.
    pub fn digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(512);
        for &v in self.domain.bounds().iter() {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        buf.push(u8::from(self.domain.clamped()));
        self.warmup.hash_state(&mut buf);
        self.proposals.hash_state(&mut buf);
        self.posterior.hash_state(&mut buf);
        self.incumbent.hash_state(&mut buf);
        self.regions.hash_state(&mut buf);
        match &self.local_models {
            Some(models) => {
                buf.push(1);
                models.hash_models(&mut buf);
            }
            None => buf.push(0),
        }
        buf.push(0);
        wire::blake3::hash(&buf)
    }

    /// Lowercase hexadecimal BLAKE3 digest of canonical optimizer state.
    pub fn digest_hex(&self) -> String {
        self.digest().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Lowercase hexadecimal BLAKE3 digest folding host cursor state.
    pub fn digest_host(&self, seed: u64, epoch: u64, identified: bool) -> String {
        fold_digest(&self.digest(), seed, epoch, identified)
    }

    /// Serialize canonical optimizer state with a BLAKE3 integrity tag.
    pub fn freeze(&self) -> Result<Vec<u8>, ENNError> {
        observation_delta::freeze_state(self)
    }

    /// Serialize canonical optimizer state plus host cursor metadata.
    pub fn freeze_host(&self, host: &HostCursor) -> Result<Vec<u8>, ENNError> {
        observation_delta::freeze_full(self, Some(host))
    }

    /// Restore an equivalent optimizer state from a BLAKE3-verified checkpoint.
    pub fn thaw(&self, bytes: &[u8]) -> Result<Self, ENNError> {
        let mut opt = observation_delta::thaw_state(self, bytes)?;
        if let TrustRegionState::Multi {
            pending: Some(ref mr),
            ..
        } = *opt.regions
        {
            opt.next_eval_id = opt.next_eval_id.max(mr.id_floor());
        }
        Ok(opt)
    }

    /// Restore optimizer state and optional host cursor metadata.
    pub fn thaw_host(&self, bytes: &[u8]) -> Result<(Self, Option<HostCursor>), ENNError> {
        let (mut opt, host) = observation_delta::thaw_full(self, bytes)?;
        if let TrustRegionState::Multi {
            pending: Some(ref mr),
            ..
        } = *opt.regions
        {
            opt.next_eval_id = opt.next_eval_id.max(mr.id_floor());
        }
        Ok((opt, host))
    }

    /// Issue an affine [`crate::ticket::ProposalTicket`] in natural domain
    /// coordinates.
    pub fn ask_ticket(
        mut self,
        num_arms: usize,
        rng: crate::hash::Prng,
    ) -> Result<(crate::ticket::ProposalTicket, Self, crate::hash::Prng), ENNError> {
        let (next, natural, rng) = self.ask_natural(num_arms, rng)?;
        self = next;
        let ids = match self.regions.as_ref() {
            TrustRegionState::Multi {
                pending: Some(prop),
                ..
            } => {
                let n = natural.nrows();
                let total = prop.ids.len();
                Some(prop.ids[total.saturating_sub(n)..].to_vec())
            }
            _ => None,
        };
        let mut raw = Vec::with_capacity(natural.len() * 8);
        for &v in natural.iter() {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.proposals.ticket_tag = Some(crate::artifact::blake3::hash(&raw));
        let origin_digest = Some(self.digest());
        Ok((
            crate::ticket::ProposalTicket::new_ticket(natural, ids, origin_digest),
            self,
            rng,
        ))
    }

    fn verify_ticket(mut self, origin_digest: Option<[u8; 32]>) -> Result<Self, ENNError> {
        if let Some(expected) = origin_digest
            && self.digest() != expected
        {
            return Err(ENNError::InvalidParameter(
                "ProposalTicket state digest mismatch: ticket belongs to a different optimizer branch or epoch"
                    .to_string(),
            ));
        }
        self.proposals.ticket_tag = None;
        Ok(self)
    }

    /// Consume an affine [`crate::ticket::ProposalTicket`] by value and record
    /// its measured outcomes.
    pub fn tell_ticket(
        self,
        ticket: crate::ticket::ProposalTicket,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: crate::hash::Prng,
    ) -> Result<(Self, crate::hash::Prng), ENNError> {
        let (x, ids, origin_digest) = ticket.into_parts();
        let this = self.verify_ticket(origin_digest)?;
        if let Some(eval_ids) = ids
            && this.regions.is_multi()
            && y.ncols() == 1
        {
            return this.complete_ids(&eval_ids, y, yvar, rng);
        }
        this.tell_natural(&x.as_array().view(), y, yvar, rng)
    }

    /// Consume an affine [`crate::ticket::ProposalTicket`] by value and retire
    /// its pending evaluations.
    pub fn cancel_ticket(
        self,
        ticket: crate::ticket::ProposalTicket,
        rng: crate::hash::Prng,
    ) -> Result<(Self, crate::hash::Prng), ENNError> {
        let (_, ids, origin_digest) = ticket.into_parts();
        let this = self.verify_ticket(origin_digest)?;
        if let Some(eval_ids) = ids
            && this.regions.is_multi()
        {
            return this.cancel_ids(&eval_ids, rng);
        }
        Ok((this, rng))
    }
}

#[cfg(test)]
mod tests;
