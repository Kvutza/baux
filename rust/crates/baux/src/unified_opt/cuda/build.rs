//! CUDA engine construction and strategy translation.

use std::sync::Arc;

use baux::semantics::morbo::RescalarizeMode;
use baux::semantics::neighbor::UncertaintyLaw;
use baux::semantics::optimizer::portfolio as port;
use baux::semantics::optimizer::surrogate::AcquisitionRule;
use baux::semantics::optimizer::trust_region::{PoolSampler, RoundPlan, WarmupKind};

use crate::candidates::CandidateSampler;
use crate::config;
use crate::coordinate::DomainFrame;
use crate::error::ENNError;
use crate::hash::Key;
use crate::morbo::{MorboTRSettings, Rescalarize};
use crate::optimizer::multi_tr as host_tr;
use crate::optimizer::{Strategy, Telemetry};
use crate::scratch::ImLog;
use crate::trust_region::TrustRegionConfig;

use super::{CudaDriver, CudaEngine};

fn map_sampler(rv: CandidateSampler, num_dim: usize) -> PoolSampler {
    match rv {
        CandidateSampler::RAASP => PoolSampler::Raasp {
            prob: RoundPlan::raasp_prob(num_dim),
        },
        CandidateSampler::Uniform => PoolSampler::Uniform,
        CandidateSampler::Sobol => PoolSampler::Sobol { base_idx: 0 },
    }
}

fn map_acq(acq: config::AcquisitionConfig, seed: u64) -> AcquisitionRule {
    match acq {
        config::AcquisitionConfig::UCB { beta } => AcquisitionRule::Ucb { beta: beta as f32 },
        config::AcquisitionConfig::Thompson => AcquisitionRule::Thompson { seed },
        config::AcquisitionConfig::Pareto => AcquisitionRule::Pareto { seed },
        config::AcquisitionConfig::Random => AcquisitionRule::Random { seed },
    }
}

fn map_warmup(kind: config::InitStrategy) -> WarmupKind {
    match kind {
        config::InitStrategy::LHD => WarmupKind::Lhd,
        config::InitStrategy::Random => WarmupKind::Uniform,
    }
}

fn base_spec(
    cfg: &config::OptimizerConfig,
    num_dim: usize,
    seed: u64,
) -> Result<(baux_cuda::TurboSpec, bool, Option<MorboTRSettings>), ENNError> {
    let mut tspec = baux_cuda::TurboSpec::for_dims(seed, num_dim);
    tspec.num_candidates = cfg.candidates.num_candidates(num_dim, 1).max(1);
    tspec.noise_aware = cfg.noise_aware;
    tspec.sampler = map_sampler(cfg.candidates.candidate_rv, num_dim);
    tspec.acquisition = map_acq(cfg.acquisition, seed);
    let has_surr = match &cfg.surrogate {
        config::SurrogateConfig::ENN(enn) => {
            tspec.mode = baux_cuda::TurboMode::TurboEnn;
            tspec.neighbors = enn.k.max(1) as usize;
            tspec.epistemic = enn.epistemic_scale as f32;
            tspec.aleatoric = enn.aleatoric_scale as f32;
            tspec.y_scale = enn.y_scale.unwrap_or(1.0) as f32;
            tspec.metric = enn.geometry;
            tspec.law = UncertaintyLaw::InversePrecision;
            true
        }
        config::SurrogateConfig::Krig(_) | config::SurrogateConfig::SignedCoreset(_) => {
            return Err(ENNError::InvalidParameter(
                "CUDA resident engine supports only ENN or None surrogates; use CpuBackend for Krig or SignedCoreset"
                    .into(),
            ));
        }
        config::SurrogateConfig::None => {
            tspec.mode = baux_cuda::TurboMode::TurboZero;
            false
        }
    };
    let (tr_len, morbo_opt) = match &cfg.trust_region {
        TrustRegionConfig::Turbo(l) => (*l, None),
        TrustRegionConfig::Morbo(m) => (m.length, Some(m.clone())),
    };
    tspec.initial_len = tr_len.length_init;
    tspec.min_len = tr_len.length_min;
    tspec.max_len = tr_len.length_max;
    Ok((tspec, has_surr, morbo_opt))
}

fn build_single_or_morbo(
    tspec: baux_cuda::TurboSpec,
    morbo_opt: Option<MorboTRSettings>,
) -> Result<CudaDriver, ENNError> {
    if let Some(m) = morbo_opt {
        let resc = match m.rescalarize {
            Rescalarize::OnRestart => RescalarizeMode::OnRestart,
            Rescalarize::OnPropose => RescalarizeMode::OnPropose,
        };
        let mc = baux_cuda::MorboCuda::with_gpu(
            tspec,
            m.num_metrics.max(2),
            4,
            resc,
            m.alpha as f32,
            baux_cuda::CudaKnnMode::Kernel,
        )
        .map_err(ENNError::InvalidParameter)?;
        return Ok(CudaDriver::Morbo {
            inner: mc,
            last_reg: None,
        });
    }
    let tc = baux_cuda::TurboCuda::with_gpu(tspec, baux_cuda::CudaKnnMode::Kernel)
        .map_err(ENNError::InvalidParameter)?;
    Ok(CudaDriver::Single(tc))
}

fn map_port_sharing(sharing: host_tr::SharingPolicy) -> port::SharingPolicy {
    match sharing {
        host_tr::SharingPolicy::BoxContain => port::SharingPolicy::BoxContain,
        host_tr::SharingPolicy::EllipsoidBall => port::SharingPolicy::EllipsoidBall,
        host_tr::SharingPolicy::NearestCenter => port::SharingPolicy::NearestCenter,
        host_tr::SharingPolicy::OriginOnly => port::SharingPolicy::OriginOnly,
    }
}

fn regional_spec(
    base: baux_cuda::TurboSpec,
    num_regions: usize,
    cfg: &host_tr::MultiTrustRegionConfig,
) -> baux_cuda::RegionalSpec {
    let allocation = match cfg.allocation_policy {
        host_tr::AllocationPolicy::IncumbentUcb1 => {
            port::Allocation::IncumbentUcb1 { exploration: 1.0 }
        }
        host_tr::AllocationPolicy::LeastTrials => port::Allocation::LeastTrials,
        host_tr::AllocationPolicy::JointAcquisition => port::Allocation::JointAcquisition,
    };
    let memory = match cfg.restart_memory_policy {
        host_tr::RestartMemoryPolicy::Fresh => port::RestartMemoryPolicy::Fresh,
        host_tr::RestartMemoryPolicy::RetainRelevant => port::RestartMemoryPolicy::RetainRelevant,
    };
    let selection = match cfg.restart_center_policy.selection {
        host_tr::RestartCenterSelection::First => port::RestartCenterSelection::First,
        host_tr::RestartCenterSelection::Maximin => port::RestartCenterSelection::Maximin,
    };
    let controller = match cfg.controller {
        host_tr::RegionController::Turbo => port::RegionController::Turbo,
        host_tr::RegionController::FixedRadius => port::RegionController::FixedRadius,
    };
    baux_cuda::RegionalSpec {
        base,
        num_regions,
        allocation,
        sharing: map_port_sharing(cfg.sharing_policy),
        memory,
        center_policy: port::RestartCenterPolicy {
            candidates: cfg.restart_center_policy.candidates.max(1),
            selection,
        },
        controller,
    }
}

fn build_driver(
    mut tspec: baux_cuda::TurboSpec,
    morbo_opt: Option<MorboTRSettings>,
    strategy: &Strategy,
) -> Result<(bool, bool, usize, usize, CudaDriver), ENNError> {
    match strategy {
        Strategy::Init(s) => {
            tspec.mode = baux_cuda::TurboMode::LhdOnly;
            tspec.warmup_obs = s.num_init;
            tspec.warmup_kind = map_warmup(s.strategy_type);
            let tc = baux_cuda::TurboCuda::with_gpu(tspec, baux_cuda::CudaKnnMode::Kernel)
                .map_err(ENNError::InvalidParameter)?;
            Ok((true, false, s.num_init, 1, CudaDriver::Single(tc)))
        }
        Strategy::Turbo(_) => {
            tspec.warmup_obs = 0;
            Ok((false, false, 0, 1, build_single_or_morbo(tspec, morbo_opt)?))
        }
        Strategy::Hybrid { init, in_init, .. } => {
            let goal = if *in_init { init.num_init } else { 0 };
            tspec.warmup_obs = goal;
            tspec.warmup_kind = map_warmup(init.strategy_type);
            Ok((
                false,
                false,
                goal,
                1,
                build_single_or_morbo(tspec, morbo_opt)?,
            ))
        }
        Strategy::Experimental(s) => {
            let goal = if s.in_init { s.init.num_init } else { 0 };
            tspec.warmup_obs = goal;
            let n_reg = s.multi_tr.num_regions().max(1);
            let rspec = regional_spec(tspec, n_reg, &s.multi_tr.config);
            let rc = baux_cuda::RegionalCuda::with_gpu(rspec, baux_cuda::CudaKnnMode::Kernel)
                .map_err(ENNError::InvalidParameter)?;
            Ok((false, true, goal, n_reg, CudaDriver::Regional(rc)))
        }
    }
}

impl CudaEngine {
    pub fn from_strategy(
        domain: DomainFrame,
        cfg: config::OptimizerConfig,
        strategy: Strategy,
        key: Key,
    ) -> Result<Self, ENNError> {
        let num_dim = domain.num_dim().max(1);
        let seed = key.seed();
        let (tspec, has_surr, morbo_opt) = base_spec(&cfg, num_dim, seed)?;
        let (init_only, identified, warmup_goal, num_regions, driver) =
            build_driver(tspec, morbo_opt, &strategy)?;
        Ok(Self {
            domain: Arc::new(domain),
            config: Arc::new(cfg),
            strategy_snap: strategy,
            driver,
            identified,
            init_only,
            has_surr,
            warmup_goal,
            num_regions,
            seed,
            step: 0,
            next_id: 0,
            pending: None,
            x_log: ImLog::with_cols(num_dim),
            y_log: ImLog::empty(),
            best_idx: None,
            best_val: f64::NEG_INFINITY,
            telemetry: Telemetry::default(),
        })
    }
}
