//! Constructors for `BayesOptimizer`.

use std::sync::Arc;

use ndarray::Array2;

use crate::config::{CandidateConfig, InitStrategy, OptimizerConfig, OptimizerSpec};
use crate::error::ENNError;
use crate::hash::Prng;
use crate::surrogate::BoxedSurrogate;

use super::{
    BayesOptimizer, DomainFrame, IncumbentLedger, PosteriorBackend, PosteriorStore, ProposalEngine,
    RegionalModelFactory, RegionalModels, Strategy, Telemetry, TrustRegionState,
};

fn resolved_candidates(
    config: &OptimizerConfig,
    num_dim: usize,
) -> Result<CandidateConfig, ENNError> {
    config.surrogate.validate(num_dim)?;
    let mut candidates = config.candidates.clone();
    if candidates.tied_dims.is_empty()
        && let crate::optimizer_config::SurrogateConfig::ENN(enn) = &config.surrogate
        && !enn.tied_dims.is_empty()
    {
        candidates.tied_dims.clone_from(&enn.tied_dims);
    }
    crate::metric_weights::validate_tied(&candidates.tied_dims, num_dim)?;
    Ok(candidates)
}

impl BayesOptimizer {
    /// Create a new optimizer.
    pub fn new(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        Self::new_strategy(bounds, config, Strategy::hybrid(InitStrategy::LHD, 10), rng)
    }

    /// Create a new optimizer directly from a closed v4 [`OptimizerSpec`].
    pub fn from_spec(
        bounds: Array2<f64>,
        spec: &OptimizerSpec,
        num_init: usize,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        Self::from_domain(DomainFrame::new(bounds)?, spec, num_init, rng)
    }

    /// Create a new optimizer from a model-defined [`DomainFrame`] and v4
    /// [`OptimizerSpec`].
    pub fn from_domain(
        domain: DomainFrame,
        spec: &OptimizerSpec,
        num_init: usize,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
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
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let (strategy, rng) = spec.strategy(domain.num_dim(), num_init, rng)?;
        Self::new_domain(domain, config, strategy, None, None, rng)
    }

    /// Create a disk-mapped (`DiskBpann`) optimizer with bounded host RSS for
    /// million-parameter ($D \ge 1\text{M}$) physics rollouts.
    pub fn from_disk(
        domain: DomainFrame,
        spec: &OptimizerSpec,
        num_init: usize,
        work_dir: std::path::PathBuf,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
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
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let num_dim = domain.num_dim();
        let global_enn = match &mut config.surrogate {
            crate::config::SurrogateConfig::ENN(enn) => {
                enn.storage = crate::backend::EnnStorage::Disk;
                enn.index_driver = crate::index::IndexDriver::BpAnnDisk;
                enn.work_dir = Some(work_dir.clone());
                let mut global_cfg = enn.clone();
                global_cfg.work_dir = Some(work_dir.join("global"));
                Some(crate::surrogate::ENNSurrogate::new(global_cfg))
            }
            crate::config::SurrogateConfig::Krig(_)
            | crate::config::SurrogateConfig::SignedCoreset(_)
            | crate::config::SurrogateConfig::None => None,
        };
        let (strategy, rng) = spec.strategy(num_dim, num_init, rng)?;
        let (mut opt, rng) = if let Some(gs) = global_enn {
            let mut local_cfg = config.clone();
            let (warmup, multi_override) = strategy.into_roles();
            let (regions, local_models, strategy_rebuilt, rng) = match multi_override {
                Some((mut multi_tr, pending)) => {
                    multi_tr.config.clamp_domain = domain.clamped();
                    let lm = RegionalModels::built_in(&local_cfg.surrogate, &multi_tr)?
                        .ok_or_else(|| {
                            ENNError::InvalidParameter(
                                "configured surrogate has no isolated regional model".into(),
                            )
                        })?;
                    let tr = TrustRegionState::multi(multi_tr, pending);
                    (tr, Some(lm), warmup, rng)
                }
                None => {
                    let (mut tr, rng) =
                        TrustRegionState::from_config(num_dim, &local_cfg.trust_region, rng)
                            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                    if let TrustRegionState::Turbo(t) = &mut tr {
                        t.clamp_domain = domain.clamped();
                        if let Some(dim) = local_cfg.failure_tolerance_dim {
                            *t = t.set_dim(dim);
                        }
                    }
                    (tr, None, warmup, rng)
                }
            };
            let cand_cfg = resolved_candidates(&local_cfg, num_dim)?;
            let posterior = PosteriorStore::new_enn(gs);
            let (proposals, rng) = ProposalEngine::new(num_dim, cand_cfg, rng)?;
            let incumbent = IncumbentLedger::new(&local_cfg, regions.num_metrics());
            local_cfg.noise_aware = config.noise_aware;
            (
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
                },
                rng,
            )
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
        Ok((opt, rng))
    }

    /// Create a new optimizer with an explicit strategy.
    pub fn new_strategy(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        strategy: Strategy,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        Self::new_inner(bounds, config, strategy, None, None, rng)
    }

    /// Create an optimizer whose surrogate is supplied by an external frontend.
    pub fn new_surrogate(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        strategy: Strategy,
        surrogate: BoxedSurrogate,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        Self::new_inner(bounds, config, strategy, Some(surrogate), None, rng)
    }

    /// Supply a global surrogate and one independent surrogate per region.
    pub fn new_regional(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        strategy: Strategy,
        surrogate: BoxedSurrogate,
        regional_factory: RegionalModelFactory,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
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
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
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
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        if let crate::config::AcquisitionConfig::UCB { beta } = &config.acquisition
            && (!beta.is_finite() || *beta <= 0.0)
        {
            return Err(ENNError::InvalidParameter(
                "UCB beta must be finite and > 0".into(),
            ));
        }
        let num_dim = domain.num_dim();
        let (warmup, multi_override) = strategy.into_roles();

        let (mut regions, rng) = match multi_override {
            Some((mut multi_tr, pending)) => {
                multi_tr.config.clamp_domain = domain.clamped();
                (TrustRegionState::multi(multi_tr, pending), rng)
            }
            None => TrustRegionState::from_config(num_dim, &config.trust_region, rng)
                .map_err(|e| ENNError::InvalidParameter(e.to_string()))?,
        };
        if let TrustRegionState::Turbo(t) = &mut regions {
            t.clamp_domain = domain.clamped();
            if let Some(dim) = config.failure_tolerance_dim {
                *t = t.set_dim(dim);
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
                crate::config::SurrogateConfig::ENN(_)
                | crate::config::SurrogateConfig::Krig(_)
                | crate::config::SurrogateConfig::SignedCoreset(_) => Some(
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
        let (proposals, rng) = ProposalEngine::new(num_dim, candidate_config, rng)?;
        let incumbent = IncumbentLedger::new(&config, regions.num_metrics());

        Ok((
            Self {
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
            },
            rng,
        ))
    }
}
