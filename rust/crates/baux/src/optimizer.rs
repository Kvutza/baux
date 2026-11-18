//! BayesOptimizer state machine decomposed into orthogonal scientific roles.

mod incumbent;
mod inspection;
pub mod multi_tr;
pub mod obs_access;
mod observation_delta;
mod regional_models;
mod tr_state;

pub use crate::scratch::ImLog;
pub use incumbent::{IncumbentLedger, IncumbentPoint, ProposalEngine};
pub use inspection::DomainFrame;
pub use multi_tr::{
    AllocationPolicy, EvaluationId, MultiTrustRegion, MultiTrustRegionConfig,
    MultiTrustRegionState, PendingProposal, RegionBatch, RegionCandidate, RegionController,
    RegionProvenance, RestartCenterPolicy, RestartCenterSelection, RestartMemoryPolicy,
    SharingPolicy,
};
pub use obs_access::{PosteriorBackend, PosteriorStore};
pub use observation_delta::{HostCursor, Lifecycle, ObservationDelta, WarmupMode, WarmupSchedule};
pub use regional_models::{RegionalModelFactory, RegionalModels};
pub use tr_state::TrustRegionState;

use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView2};
use rand::RngCore;

use crate::config::{CandidateConfig, InitStrategy, OptimizerConfig, OptimizerSpec};
use crate::error::ENNError;
use crate::surrogate::BoxedSurrogate;

fn resolved_candidates(
    config: &OptimizerConfig,
    num_dim: usize,
) -> Result<CandidateConfig, ENNError> {
    if let crate::optimizer_config::SurrogateConfig::ENN(enn) = &config.surrogate {
        enn.validate(num_dim)?;
    }
    let mut candidates = config.candidates.clone();
    if candidates.tied_dims.is_empty() {
        if let crate::optimizer_config::SurrogateConfig::ENN(enn) = &config.surrogate {
            if !enn.tied_dims.is_empty() {
                candidates.tied_dims.clone_from(&enn.tied_dims);
            }
        }
    }
    crate::metric_weights::validate_tied(&candidates.tied_dims, num_dim)?;
    Ok(candidates)
}

/// Strategy state for initialization phase.
#[derive(Debug, Clone)]
pub struct InitStrategyState {
    pub strategy_type: InitStrategy,
    pub num_init: usize,
    pub completed: usize,
}

impl InitStrategyState {
    pub fn new(strategy_type: InitStrategy, num_init: usize) -> Self {
        Self {
            strategy_type,
            num_init,
            completed: 0,
        }
    }
}

/// Strategy state for TuRBO normal phase.
#[derive(Debug, Clone, Default)]
pub struct TurboStrategyState;

/// Strategy state for the experimental multi-trust-region phase.
#[derive(Debug, Clone)]
pub struct StrategyState {
    pub init: InitStrategyState,
    pub multi_tr: MultiTrustRegionState,
    pub in_init: bool,
    pub pending_proposal: Option<PendingProposal>,
}

impl StrategyState {
    pub fn new(
        num_dim: usize,
        num_regions: usize,
        num_init: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        let mut config = MultiTrustRegionConfig::new(num_regions, Default::default());
        config.sharing_policy = SharingPolicy::BoxContain;
        Self::configured(num_dim, config, num_init, rng)
    }

    pub fn configured(
        num_dim: usize,
        config: MultiTrustRegionConfig,
        num_init: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        let multi_tr = MultiTrustRegionState::new(num_dim, config, None, rng)
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        Ok(Self {
            init: InitStrategyState::new(InitStrategy::LHD, num_init),
            multi_tr,
            in_init: num_init > 0,
            pending_proposal: None,
        })
    }
}

/// Strategy specification builder compiling into `WarmupSchedule` and
/// `TrustRegionState`.
#[derive(Debug, Clone)]
pub enum Strategy {
    /// Initialization-only strategy.
    Init(InitStrategyState),
    /// TuRBO normal strategy.
    Turbo(TurboStrategyState),
    /// Hybrid: initialization then TuRBO.
    Hybrid {
        init: InitStrategyState,
        turbo: TurboStrategyState,
        in_init: bool,
    },
    /// Experimental multi-trust-region strategy.
    Experimental(StrategyState),
}

impl Strategy {
    /// Create a new initialization-only strategy.
    pub fn init(strategy_type: InitStrategy, num_init: usize) -> Self {
        Strategy::Init(InitStrategyState::new(strategy_type, num_init))
    }

    /// Create a new TuRBO strategy.
    pub fn turbo() -> Self {
        Strategy::Turbo(TurboStrategyState)
    }

    /// Create a new experimental multi-trust-region strategy.
    pub fn experimental(
        num_dim: usize,
        num_regions: usize,
        num_init: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        Ok(Strategy::Experimental(StrategyState::new(
            num_dim,
            num_regions,
            num_init,
            rng,
        )?))
    }

    /// Create a new hybrid strategy.
    pub fn hybrid(init_strategy: InitStrategy, num_init: usize) -> Self {
        Strategy::Hybrid {
            init: InitStrategyState::new(init_strategy, num_init),
            turbo: TurboStrategyState,
            in_init: true,
        }
    }

    /// Get initialization progress if applicable.
    pub fn init_progress(&self) -> Option<(usize, usize)> {
        match self {
            Strategy::Init(state) => Some((state.completed, state.num_init)),
            Strategy::Hybrid {
                init,
                in_init: true,
                ..
            } => Some((init.completed, init.num_init)),
            Strategy::Experimental(state) if state.in_init => {
                Some((state.init.completed, state.init.num_init))
            }
            _ => None,
        }
    }

    pub(crate) fn into_roles(
        self,
    ) -> (
        WarmupSchedule,
        Option<(MultiTrustRegionState, Option<PendingProposal>)>,
    ) {
        match self {
            Strategy::Init(s) => (
                WarmupSchedule::design_only(s.strategy_type, s.num_init, s.completed),
                None,
            ),
            Strategy::Turbo(_) => (WarmupSchedule::active(InitStrategy::LHD, 0, 0, false), None),
            Strategy::Hybrid { init, in_init, .. } => (
                WarmupSchedule::active(init.strategy_type, init.num_init, init.completed, in_init),
                None,
            ),
            Strategy::Experimental(s) => (
                WarmupSchedule::active(
                    s.init.strategy_type,
                    s.init.num_init,
                    s.init.completed,
                    s.in_init,
                ),
                Some((s.multi_tr, s.pending_proposal)),
            ),
        }
    }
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

const _: () = {
    fn assert_sync<T: Send + Sync>() {}
    fn check() {
        assert_sync::<BayesOptimizer>();
    }
};

impl BayesOptimizer {
    /// Create a new optimizer.
    pub fn new(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        Self::new_strategy(bounds, config, Strategy::hybrid(InitStrategy::LHD, 10), rng)
    }

    /// Create a new optimizer directly from a closed v4 [`OptimizerSpec`].
    pub fn from_spec(
        bounds: Array2<f64>,
        spec: &OptimizerSpec,
        num_init: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        Self::from_domain(DomainFrame::new(bounds)?, spec, num_init, rng)
    }

    /// Create a new optimizer from a model-defined [`DomainFrame`] and v4
    /// [`OptimizerSpec`].
    pub fn from_domain(
        domain: DomainFrame,
        spec: &OptimizerSpec,
        num_init: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        let config = OptimizerConfig::from_spec(spec)?;
        Self::with_domain(domain, config, spec, num_init, rng)
    }

    /// Create an in-memory optimizer from a pre-customized [`OptimizerConfig`]
    /// and regional [`OptimizerSpec`].
    pub fn with_domain(
        domain: DomainFrame,
        config: OptimizerConfig,
        spec: &OptimizerSpec,
        num_init: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        let strategy = spec.strategy(domain.num_dim(), num_init, rng)?;
        Self::new_domain(domain, config, strategy, None, None, rng)
    }

    /// Create a disk-mapped (`DiskBpann`) optimizer with bounded host RSS for
    /// million-parameter ($D \ge 1\text{M}$) physics rollouts.
    pub fn from_disk(
        domain: DomainFrame,
        spec: &OptimizerSpec,
        num_init: usize,
        work_dir: std::path::PathBuf,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        let config = OptimizerConfig::from_spec(spec)?;
        Self::with_disk(domain, config, spec, num_init, work_dir, rng)
    }

    /// Create a disk-mapped (`DiskBpann`) optimizer from a pre-customized
    /// [`OptimizerConfig`] and regional [`OptimizerSpec`].
    pub fn with_disk(
        domain: DomainFrame,
        mut config: OptimizerConfig,
        spec: &OptimizerSpec,
        num_init: usize,
        work_dir: std::path::PathBuf,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        let num_dim = domain.num_dim();
        let global_enn = if let crate::config::SurrogateConfig::ENN(enn) = &mut config.surrogate {
            enn.storage = crate::backend::EnnStorage::Disk;
            enn.index_driver = crate::index::IndexDriver::BpAnnDisk;
            enn.work_dir = Some(work_dir.clone());
            let mut global_cfg = enn.clone();
            global_cfg.work_dir = Some(work_dir.join("global"));
            Some(crate::surrogate::ENNSurrogate::new(global_cfg))
        } else {
            None
        };
        let strategy = spec.strategy(num_dim, num_init, rng)?;
        let mut opt = if let Some(gs) = global_enn {
            let mut local_cfg = config.clone();
            let (warmup, multi_override) = strategy.into_roles();
            let (regions, local_models, strategy_rebuilt) = match multi_override {
                Some((mut multi_tr, pending)) => {
                    multi_tr.config.clamp_domain = domain.clamped();
                    let lm = RegionalModels::built_in(&local_cfg.surrogate, &multi_tr)?
                        .ok_or_else(|| {
                            ENNError::InvalidParameter(
                                "configured surrogate has no isolated regional model".into(),
                            )
                        })?;
                    let tr = TrustRegionState::multi(multi_tr, pending);
                    (tr, Some(lm), warmup)
                }
                None => {
                    let mut tr =
                        TrustRegionState::from_config(num_dim, &local_cfg.trust_region, rng)
                            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                    if let TrustRegionState::Turbo(t) = &mut tr {
                        t.clamp_domain = domain.clamped();
                        if let Some(dim) = local_cfg.failure_tolerance_dim {
                            t.set_dim(dim);
                        }
                    }
                    (tr, None, warmup)
                }
            };
            let cand_cfg = resolved_candidates(&local_cfg, num_dim)?;
            let posterior = PosteriorStore::new_enn(gs);
            let proposals = ProposalEngine::new(num_dim, cand_cfg, rng)?;
            let incumbent = IncumbentLedger::new(&local_cfg, regions.num_metrics());
            local_cfg.noise_aware = config.noise_aware;
            Self {
                domain: Arc::new(domain),
                config: Arc::new(local_cfg),
                warmup: strategy_rebuilt,
                posterior,
                local_models,
                incumbent,
                regions: Arc::new(regions),
                proposals,
                telemetry: Telemetry::default(),
                next_eval_id: 0,
            }
        } else {
            Self::new_domain(domain, config, strategy, None, None, rng)?
        };
        if matches!(opt.posterior.backend, PosteriorBackend::Empirical { .. }) {
            opt.posterior = PosteriorStore::new_disk(
                work_dir.join("empirical"),
                num_dim,
                opt.regions.num_metrics(),
            )?;
        }
        Ok(opt)
    }

    /// Create a new optimizer with an explicit strategy.
    pub fn new_strategy(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        strategy: Strategy,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        Self::new_inner(bounds, config, strategy, None, None, rng)
    }

    /// Create an optimizer whose surrogate is supplied by an external frontend.
    pub fn new_surrogate(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        strategy: Strategy,
        surrogate: BoxedSurrogate,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        Self::new_inner(bounds, config, strategy, Some(surrogate), None, rng)
    }

    /// Supply a global surrogate and one independent surrogate per region.
    pub fn new_regional(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        strategy: Strategy,
        surrogate: BoxedSurrogate,
        regional_factory: RegionalModelFactory,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        Self::new_inner(
            bounds,
            config,
            strategy,
            Some(surrogate),
            Some(regional_factory),
            rng,
        )
    }

    fn new_inner(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        strategy: Strategy,
        provided_surrogate: Option<BoxedSurrogate>,
        regional_factory: Option<RegionalModelFactory>,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        Self::new_domain(
            DomainFrame::new(bounds)?,
            config,
            strategy,
            provided_surrogate,
            regional_factory,
            rng,
        )
    }

    fn new_domain(
        domain: DomainFrame,
        config: OptimizerConfig,
        strategy: Strategy,
        provided_surrogate: Option<BoxedSurrogate>,
        regional_factory: Option<RegionalModelFactory>,
        rng: &mut dyn RngCore,
    ) -> Result<Self, ENNError> {
        let num_dim = domain.num_dim();
        let (warmup, multi_override) = strategy.into_roles();

        let mut regions = match multi_override {
            Some((mut multi_tr, pending)) => {
                multi_tr.config.clamp_domain = domain.clamped();
                TrustRegionState::multi(multi_tr, pending)
            }
            None => TrustRegionState::from_config(num_dim, &config.trust_region, rng)
                .map_err(|e| ENNError::InvalidParameter(e.to_string()))?,
        };
        if let TrustRegionState::Turbo(t) = &mut regions {
            t.clamp_domain = domain.clamped();
            if let Some(dim) = config.failure_tolerance_dim {
                t.set_dim(dim);
            }
        }

        let candidate_config = resolved_candidates(&config, num_dim)?;
        let has_external = provided_surrogate.is_some();
        let local_models = match (&regions, regional_factory) {
            (TrustRegionState::Multi { state, .. }, Some(factory)) => {
                Some(RegionalModels::from_factory(state, factory)?)
            }
            (TrustRegionState::Multi { .. }, None) if has_external => {
                return Err(ENNError::InvalidParameter(
                    "modeled multi-region search requires a regional surrogate factory".into(),
                ));
            }
            (TrustRegionState::Multi { state, .. }, None) => match &config.surrogate {
                crate::config::SurrogateConfig::None => None,
                _ => Some(
                    RegionalModels::built_in(&config.surrogate, state)?.ok_or_else(|| {
                        ENNError::InvalidParameter(
                            "configured surrogate has no isolated regional model implementation"
                                .into(),
                        )
                    })?,
                ),
            },
            (_, Some(_)) => {
                return Err(ENNError::InvalidParameter(
                    "regional surrogate factory requires a multi-region strategy".into(),
                ));
            }
            _ => None,
        };
        let posterior = PosteriorStore::new(&config.surrogate, provided_surrogate);
        let proposals = ProposalEngine::new(num_dim, candidate_config, rng)?;
        let incumbent = IncumbentLedger::new(&config, regions.num_metrics());

        Ok(Self {
            domain: Arc::new(domain),
            config: Arc::new(config),
            warmup,
            posterior,
            local_models,
            incumbent,
            regions: Arc::new(regions),
            proposals,
            telemetry: Telemetry::default(),
            next_eval_id: 0,
        })
    }

    #[inline(always)]
    pub(crate) fn update_regions<F>(&mut self, f: F)
    where
        F: FnOnce(TrustRegionState) -> TrustRegionState,
    {
        let placeholder = Arc::new(TrustRegionState::Turbo(
            crate::trust_region::TurboTrustRegion::new(
                1,
                crate::trust_region::TRLengthConfig::default(),
            ),
        ));
        let arc = std::mem::replace(&mut self.regions, placeholder);
        let inner = Arc::try_unwrap(arc).unwrap_or_else(|shared| (*shared).clone());
        self.regions = Arc::new(f(inner));
    }

    #[inline(always)]
    pub(crate) fn map_regions<F>(&mut self, f: F) -> Result<(), ENNError>
    where
        F: FnOnce(TrustRegionState) -> Result<TrustRegionState, ENNError>,
    {
        let placeholder = Arc::new(TrustRegionState::Turbo(
            crate::trust_region::TurboTrustRegion::new(
                1,
                crate::trust_region::TRLengthConfig::default(),
            ),
        ));
        let arc = std::mem::replace(&mut self.regions, placeholder);
        let inner = Arc::try_unwrap(arc).unwrap_or_else(|shared| (*shared).clone());
        self.regions = Arc::new(f(inner)?);
        Ok(())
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
                next.warmup.advance_init(done);
                next.warmup.check_transition();
            }
            if let Some(y_inc) = next.y_scalar().map(|y| y[0]) {
                next.update_regions(|r| r.seed_baseline(y_inc, done));
            } else {
                next.update_regions(|r| r.set_obs(done));
            }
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

    /// Add observations (internal).
    pub fn add_observations(
        &mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
    ) -> Result<ObservationDelta, ENNError> {
        let delta = self.prepare_observations(x, y)?;
        self.commit_observations(&delta)?;
        Ok(delta)
    }

    /// Add observations with consumed-`self` value semantics.
    pub fn with_observations(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
    ) -> Result<(Self, ObservationDelta), ENNError> {
        let delta = self.add_observations(x, y)?;
        Ok((self, delta))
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

    pub(crate) fn commit_observations(&mut self, delta: &ObservationDelta) -> Result<(), ENNError> {
        let is_empirical = matches!(self.posterior.backend, PosteriorBackend::Empirical { .. });
        let is_disk = self.posterior.is_disk();
        if is_disk {
            self.posterior
                .append_disk(&delta.x_view(), &delta.y_view())?;
            let _ = self.posterior.release_pages();
        }
        if is_empirical {
            self.posterior
                .append_empirical(&delta.x_view(), &delta.y_view())?;
        }
        let mut incumbent = std::mem::replace(
            &mut self.incumbent,
            IncumbentLedger::new(&self.config, self.regions.num_metrics()),
        );
        for i in 0..delta.y_new.nrows() {
            incumbent = incumbent.tell_view(delta.old_n + i, delta.y_new.row(i));
        }
        self.incumbent = incumbent;
        Ok(())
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
        crate::artifact::blake3::hash(&buf)
    }

    /// Lowercase hexadecimal BLAKE3 digest of canonical optimizer state.
    pub fn digest_hex(&self) -> String {
        self.digest().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Lowercase hexadecimal BLAKE3 digest folding host cursor state.
    pub fn digest_host(&self, seed: u64, epoch: u64, identified: bool) -> String {
        let mut buf = [0u8; 49];
        buf[..32].copy_from_slice(&self.digest());
        buf[32..40].copy_from_slice(&seed.to_le_bytes());
        buf[40..48].copy_from_slice(&epoch.to_le_bytes());
        buf[48] = u8::from(identified);
        crate::artifact::blake3::hash(&buf)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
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
}

#[cfg(test)]
mod tests;
