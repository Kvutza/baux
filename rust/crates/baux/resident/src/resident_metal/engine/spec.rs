//! Spec validation, ENN/manifold translation, and multi-region policy
//! conversion for `MetalEngine`.

use super::super::{ObjectiveAcquisition, ObjectivePolicy, ResidentManifold};
use baux::config::{self, OptimizerConfig, OptimizerSpec, RegionalSearchSpec, ResidentEnnConfig};
use baux::error::ENNError;
use baux::layout::MetricLearning;
use baux::objective_observation::{ObjectiveEstimate, ObjectiveObservation};
use baux::optimizer::multi_tr as host_tr;
use baux::procedural_pool::ProceduralPoolConfig;
use baux::proposal_distribution::{CoordSystem, ProposalDistribution};
use baux::trials::{AcquisitionParams, RoundConfig};
use baux::trust_region::TrustRegionConfig;
use baux::weights::AcquisitionKind;

pub fn obj_obs(scores: &[f64], variances: Option<&[f64]>) -> Result<ObjectiveObservation, String> {
    if scores.len() <= 1 {
        let v = variances.and_then(|vs| vs.first().copied()).unwrap_or(0.0);
        return Ok(ObjectiveObservation::scalar_adapter(
            scores.first().copied().unwrap_or(0.0) as f32,
            v.max(0.0) as f32,
        ));
    }
    let items: Vec<ObjectiveEstimate> = scores
        .iter()
        .enumerate()
        .map(|(i, &val)| ObjectiveEstimate {
            mean: val as f32,
            variance: variances
                .and_then(|vs| vs.get(i).copied())
                .unwrap_or(0.0)
                .max(0.0) as f32,
        })
        .collect();
    let mean = items.iter().map(|e| e.mean).sum::<f32>() / (items.len() as f32);
    let var = items.iter().map(|e| e.variance).sum::<f32>() / ((items.len() * items.len()) as f32);
    ObjectiveObservation::new(
        &items,
        ObjectiveEstimate {
            mean,
            variance: var,
        },
    )
}

pub fn check_spec(spec: &OptimizerSpec) -> Result<(), ENNError> {
    match spec {
        OptimizerSpec::SingleStateBo {
            perturbation: Some(_),
            ..
        } => Err(ENNError::InvalidParameter(
            "resident-metal single-state-bo does not accept [optimizer.perturbation]".into(),
        )),
        OptimizerSpec::SingleStateBo {
            surrogate,
            regional_search,
            ..
        } => {
            if !matches!(
                surrogate.family,
                config::SurrogateFamily::Enn | config::SurrogateFamily::None
            ) {
                return Err(ENNError::InvalidParameter(
                    "resident-metal backend supports only ENN or None surrogates; use host CPU for krig or signed-coreset"
                        .into(),
                ));
            }
            if let Some(rs) = regional_search {
                rs.validate().map_err(ENNError::InvalidParameter)?;
            }
            Ok(())
        }
        OptimizerSpec::BayesianSearch {
            candidates,
            arms,
            perturbation,
            acquisition,
            surrogate,
            regional_search,
            ..
        } => {
            if !matches!(acquisition, config::AcquisitionSpec::Random)
                && !matches!(
                    surrogate.family,
                    config::SurrogateFamily::Enn | config::SurrogateFamily::None
                )
            {
                return Err(ENNError::InvalidParameter(
                    "resident-metal backend supports only ENN or None surrogates; use host CPU for krig or signed-coreset"
                        .into(),
                ));
            }
            if let Some(pert) = perturbation {
                pert.validate().map_err(ENNError::InvalidParameter)?;
            }
            if *arms == 0 || *candidates == 0 || !candidates.is_multiple_of(*arms) {
                return Err(ENNError::InvalidParameter(
                    "bayesian-search requires positive candidates divisible by arms".into(),
                ));
            }
            if let Some(rs) = regional_search {
                rs.validate().map_err(ENNError::InvalidParameter)?;
            }
            Ok(())
        }
        _ => Err(ENNError::InvalidParameter(
            "resident-metal backend requires single-state-bo or bayesian-search".into(),
        )),
    }
}

pub(super) fn is_single(spec: &OptimizerSpec) -> bool {
    matches!(spec, OptimizerSpec::SingleStateBo { .. })
}

pub(super) fn explicit_dist(spec: &OptimizerSpec) -> bool {
    matches!(
        spec,
        OptimizerSpec::BayesianSearch {
            distribution: Some(_),
            perturbation: None,
            ..
        }
    )
}

pub(super) fn resolve_kernel(spec: &OptimizerSpec) -> ProposalDistribution {
    match spec {
        OptimizerSpec::SingleStateBo { distribution, .. }
        | OptimizerSpec::BayesianSearch {
            distribution: Some(distribution),
            ..
        } => *distribution,
        _ => ProposalDistribution::Gaussian,
    }
}

pub(super) fn default_reg(num_dim: usize, arms: usize) -> RegionalSearchSpec {
    let tol = baux::semantics::optimizer::turbo_tolerance(num_dim.max(1) as f64, arms.max(1));
    RegionalSearchSpec {
        count: 1,
        sharing: config::ObservationSharing::OriginOnly,
        allocation: config::RegionAllocation::LeastTrials,
        controller: config::RegionController::Turbo,
        acquisitions: Vec::new(),
        restart_memory: config::RegionMemory::Fresh,
        restart_candidates: 1,
        restart_center: config::RestartCenter::First,
        success_tolerance: 3,
        failure_tolerance: tol,
    }
}

fn map_sharing(policy: host_tr::SharingPolicy) -> config::ObservationSharing {
    match policy {
        host_tr::SharingPolicy::BoxContain => config::ObservationSharing::BoxContain,
        host_tr::SharingPolicy::EllipsoidBall => config::ObservationSharing::EllipsoidBall,
        host_tr::SharingPolicy::NearestCenter => config::ObservationSharing::NearestCenter,
        host_tr::SharingPolicy::OriginOnly => config::ObservationSharing::OriginOnly,
    }
}

fn map_allocation(policy: host_tr::AllocationPolicy) -> config::RegionAllocation {
    match policy {
        host_tr::AllocationPolicy::IncumbentUcb1 => config::RegionAllocation::IncumbentUcb1,
        host_tr::AllocationPolicy::LeastTrials => config::RegionAllocation::LeastTrials,
        host_tr::AllocationPolicy::JointAcquisition => config::RegionAllocation::JointAcquisition,
    }
}

fn map_acquisitions(
    items: &[Option<config::AcquisitionConfig>],
) -> Vec<Option<config::AcquisitionSpec>> {
    items
        .iter()
        .map(|opt| {
            opt.map(|acq| match acq {
                config::AcquisitionConfig::UCB { beta } => config::AcquisitionSpec::Ucb { beta },
                config::AcquisitionConfig::Thompson => config::AcquisitionSpec::Thompson,
                config::AcquisitionConfig::Random => config::AcquisitionSpec::Random,
                config::AcquisitionConfig::Pareto => {
                    config::AcquisitionSpec::Pareto { scales: Vec::new() }
                }
            })
        })
        .collect()
}

pub(super) fn convert_multi(cfg: &host_tr::MultiTrustRegionConfig) -> RegionalSearchSpec {
    let controller = match cfg.controller {
        host_tr::RegionController::Turbo => config::RegionController::Turbo,
        host_tr::RegionController::FixedRadius => config::RegionController::FixedRadius,
    };
    let restart_memory = match cfg.restart_memory_policy {
        host_tr::RestartMemoryPolicy::Fresh => config::RegionMemory::Fresh,
        host_tr::RestartMemoryPolicy::RetainRelevant => config::RegionMemory::RetainRelevant,
    };
    let restart_center = match cfg.restart_center_policy.selection {
        host_tr::RestartCenterSelection::First => config::RestartCenter::First,
        host_tr::RestartCenterSelection::Maximin => config::RestartCenter::Maximin,
    };
    RegionalSearchSpec {
        count: cfg.num_regions.max(1),
        sharing: map_sharing(cfg.sharing_policy),
        allocation: map_allocation(cfg.allocation_policy),
        controller,
        acquisitions: map_acquisitions(&cfg.region_acquisitions),
        restart_memory,
        restart_candidates: cfg.restart_center_policy.candidates.max(1),
        restart_center,
        success_tolerance: cfg.succ_tolerance.max(1),
        failure_tolerance: cfg.fail_tolerance.max(1),
    }
}

pub(super) fn morbo_policy(
    cfg: &OptimizerConfig,
    reg_count: usize,
    seed: u64,
) -> Option<ObjectivePolicy> {
    let TrustRegionConfig::Morbo(ms) = &cfg.trust_region else {
        return None;
    };
    let n_obj = ms.num_metrics.max(2);
    Some(ObjectivePolicy {
        acquisition: ObjectiveAcquisition::Morbo {
            weights: vec![1.0f32; n_obj],
            regions: if reg_count > 1 { reg_count } else { 4 },
            alpha: ms.alpha as f32,
            seed,
            rescalarize: ms.rescalarize,
            clip: true,
        },
        scales: vec![1.0f32; n_obj],
    })
}

fn acq_params(acq: &config::AcquisitionConfig, seed: u64) -> AcquisitionParams {
    let (kind, beta) = match acq {
        config::AcquisitionConfig::Random => (AcquisitionKind::Random, 0.0),
        config::AcquisitionConfig::UCB { beta } => (AcquisitionKind::Ucb, *beta as f32),
        config::AcquisitionConfig::Thompson => (AcquisitionKind::Thompson, 1.0),
        config::AcquisitionConfig::Pareto => (AcquisitionKind::Pareto, 1.0),
    };
    AcquisitionParams { kind, beta, seed }
}

fn geom_metric(g: baux::semantics::neighbor::DistanceMetric) -> (config::Dissimilarity, usize) {
    match g {
        baux::semantics::neighbor::DistanceMetric::Euclidean => {
            (config::Dissimilarity::Euclidean, 8)
        }
        baux::semantics::neighbor::DistanceMetric::Conformal { local_k } => {
            (config::Dissimilarity::Conformal, local_k)
        }
        baux::semantics::neighbor::DistanceMetric::Hyperbolic { local_k } => {
            (config::Dissimilarity::Hyperbolic, local_k)
        }
        baux::semantics::neighbor::DistanceMetric::Wasserstein { local_k } => {
            (config::Dissimilarity::Wasserstein, local_k)
        }
    }
}

pub fn make_enn(
    cfg_opt: &OptimizerConfig,
    num_dim: usize,
    arms: u32,
    single_state: bool,
    seed: u64,
) -> Result<ResidentEnnConfig, ENNError> {
    let arms = arms.max(1);
    let total = if single_state {
        arms as usize
    } else {
        cfg_opt
            .candidates
            .num_candidates(num_dim.max(1), arms as usize)
            .max(arms as usize)
    };
    let slots = total.div_ceil(arms as usize).max(1) as u32;
    let pool = ProceduralPoolConfig {
        arms,
        candidates_per_arm: slots,
    }
    .resolve_resident()
    .map_err(ENNError::InvalidParameter)?;
    let mut ask = RoundConfig::default();
    let tr_init = match &cfg_opt.trust_region {
        TrustRegionConfig::Turbo(l) => l.length_init,
        TrustRegionConfig::Morbo(m) => m.length.length_init,
    };
    ask.proposal.radius = tr_init as f32;
    ask.acquisition = acq_params(&cfg_opt.acquisition, seed);
    let enn = match cfg_opt.surrogate {
        config::SurrogateConfig::ENN(ref enn) => enn,
        config::SurrogateConfig::Krig(_) | config::SurrogateConfig::SignedCoreset(_) => {
            return Err(ENNError::InvalidParameter(
                "Metal resident engine supports only ENN or None surrogates; use CpuBackend for Krig or SignedCoreset"
                    .into(),
            ));
        }
        config::SurrogateConfig::None => {
            ask.surrogate.neighbors = 1;
            return Ok(ResidentEnnConfig {
                pool,
                ask,
                num_candidates: 1,
                num_samples: 1,
                fit_params: false,
                adapt_neighbors: false,
                distance_metric: config::Dissimilarity::Euclidean,
                local_scale_neighbors: 1,
            });
        }
    };
    if enn.k < 1 {
        return Err(ENNError::InvalidParameter(format!(
            "k (number of neighbors) must be > 0, got {}",
            enn.k
        )));
    }
    ask.surrogate.neighbors = usize::try_from(enn.k.max(1)).unwrap_or(10).min(128);
    ask.surrogate.epistemic_scale = enn.epistemic_scale as f32;
    ask.surrogate.aleatoric_scale = enn.aleatoric_scale as f32;
    ask.surrogate.output_scale = enn.y_scale.unwrap_or(1.0) as f32;
    let (distance_metric, local_scale_neighbors) = geom_metric(enn.geometry);
    Ok(ResidentEnnConfig {
        pool,
        ask,
        num_candidates: enn.num_candidates.max(1),
        num_samples: enn.num_samples.max(1),
        fit_params: enn.num_candidates > 0 && enn.num_samples > 0,
        adapt_neighbors: enn.adapt_neighbors,
        distance_metric,
        local_scale_neighbors,
    })
}

pub(super) fn make_manifold(cfg_opt: &OptimizerConfig, no_tr: bool) -> Option<ResidentManifold> {
    let coord_system = cfg_opt.candidates.coord_system;
    let noise_aware = cfg_opt.noise_aware;
    let (
        scale_x,
        metric_learning,
        tied_dims,
        unscaled_dims,
        stiefel_rank,
        calibrate_alpha,
        y_bounds,
    ) = match &cfg_opt.surrogate {
        config::SurrogateConfig::ENN(enn) => {
            let tied = if !enn.tied_dims.is_empty() {
                enn.tied_dims.clone()
            } else {
                cfg_opt.candidates.tied_dims.clone()
            };
            let yb = enn.y_bounds.as_ref().map(|arr| {
                (0..arr.nrows())
                    .map(|r| (arr[[r, 0]], arr[[r, 1]]))
                    .collect()
            });
            (
                enn.scale_x,
                enn.metric_learning,
                tied,
                enn.unscaled_dims.clone(),
                enn.stiefel_rank,
                enn.calibrate_alpha,
                yb,
            )
        }
        config::SurrogateConfig::Krig(_)
        | config::SurrogateConfig::SignedCoreset(_)
        | config::SurrogateConfig::None => (
            false,
            MetricLearning::None,
            cfg_opt.candidates.tied_dims.clone(),
            Vec::new(),
            None,
            None,
            None,
        ),
    };
    let active = scale_x
        || metric_learning != MetricLearning::None
        || !tied_dims.is_empty()
        || !unscaled_dims.is_empty()
        || coord_system != CoordSystem::Cartesian
        || stiefel_rank.is_some()
        || calibrate_alpha.is_some()
        || y_bounds.is_some()
        || noise_aware
        || no_tr;
    if !active {
        return None;
    }
    Some(ResidentManifold {
        scale_x,
        metric_learning,
        tied_dims,
        unscaled_dims,
        categories: Vec::new(),
        coord_system,
        stiefel_rank,
        calibrate_alpha,
        y_bounds,
        noise_aware,
        no_trust_region: no_tr,
    })
}
