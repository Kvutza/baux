//! Configuration surface used directly by the ask/tell optimizer.

use std::path::PathBuf;

use deser::{Deserialize, Serialize};
use ndarray::Array2;

use crate::error::ENNError;
use crate::knn::driver::IndexDriver;
use crate::layout::{EnnStorage, MetricLearning};
use crate::proposal_distribution::CoordSystem;
use crate::semantics::optimizer::{KrigConfig, SignedCoresetConfig};
use crate::trust_region::TrustRegionConfig;

/// Sampling construction used to generate bounded candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[deser(rename_all = "snake_case")]
pub enum CandidateSampler {
    /// Sobol quasi-random sequence.
    Sobol,
    /// Uniform random sampling.
    #[default]
    Uniform,
    /// RAASP (Random Axis-Aligned Subspace Perturbation; Rashidi,
    /// Johnstonbaugh, and Gao, AISTATS 2024, PMLR 238:3502-3510; Regis and
    /// Shoemaker, Eng. Optim. 45(5):529-555, 2013).
    #[deser(rename = "raasp")]
    RAASP,
}

/// Upstream candidate random variable alias.
pub type CandidateRV = CandidateSampler;

#[derive(Debug, Clone)]
pub struct ENNSurrogateConfig {
    pub k: i32,
    pub scale_x: bool,
    pub num_candidates: usize,
    pub num_samples: usize,
    pub infer_aleatoric_variance: bool,
    pub epistemic_scale: f64,
    pub aleatoric_scale: f64,
    pub y_scale: Option<f64>,
    pub adapt_neighbors: bool,
    pub index_driver: IndexDriver,
    pub storage: EnnStorage,
    pub work_dir: Option<PathBuf>,
    pub y_bounds: Option<Array2<f64>>,
    pub metric_learning: MetricLearning,
    pub tied_dims: Vec<Vec<usize>>,
    pub unscaled_dims: Vec<usize>,
    pub geometry: crate::semantics::neighbor::DistanceMetric,
    pub stiefel: Option<crate::semantics::stiefel::Stiefel>,
    pub affine: Option<crate::semantics::affine::Affine>,
    pub stiefel_rank: Option<usize>,
    pub calibrate_alpha: Option<f64>,
}

impl Default for ENNSurrogateConfig {
    fn default() -> Self {
        Self {
            k: 10,
            scale_x: false,
            num_candidates: 30,
            num_samples: 10,
            infer_aleatoric_variance: true,
            epistemic_scale: 1.0,
            aleatoric_scale: 0.0,
            y_scale: None,
            adapt_neighbors: false,
            index_driver: IndexDriver::Exact,
            storage: EnnStorage::InMemory,
            work_dir: None,
            y_bounds: None,
            metric_learning: MetricLearning::None,
            tied_dims: Vec::new(),
            unscaled_dims: Vec::new(),
            geometry: crate::semantics::neighbor::DistanceMetric::Euclidean,
            stiefel: None,
            affine: None,
            stiefel_rank: None,
            calibrate_alpha: None,
        }
    }
}

impl ENNSurrogateConfig {
    pub fn validate(&self, num_dim: usize) -> Result<(), ENNError> {
        crate::metric_weights::validate_tied(&self.tied_dims, num_dim)?;
        if self.unscaled_dims.iter().any(|&d| d >= num_dim) {
            return Err(ENNError::InvalidParameter(
                "unscaled_dims contains out-of-range dimension".into(),
            ));
        }
        Ok(())
    }
}

/// Non-myopic two-step Bellman fantasy lookahead parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookaheadSpec {
    pub beta: f64,
    pub num_fantasies: usize,
    pub num_batches: usize,
}

/// Optimizer configuration decomposed by role.
#[derive(Debug, Clone)]
pub struct OptimizerConfig {
    pub surrogate: SurrogateConfig,
    pub trust_region: TrustRegionConfig,
    pub candidates: CandidateConfig,
    pub acquisition: AcquisitionConfig,
    pub lookahead: Option<LookaheadSpec>,
    pub noise_aware: bool,
    pub failure_tolerance_dim: Option<f64>,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            surrogate: SurrogateConfig::ENN(ENNSurrogateConfig::default()),
            trust_region: TrustRegionConfig::default(),
            candidates: CandidateConfig::default(),
            acquisition: AcquisitionConfig::default(),
            lookahead: None,
            noise_aware: false,
            failure_tolerance_dim: None,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum SurrogateConfig {
    ENN(ENNSurrogateConfig),
    Krig(KrigConfig),
    SignedCoreset(SignedCoresetConfig),
    None,
}

impl Default for SurrogateConfig {
    fn default() -> Self {
        SurrogateConfig::ENN(ENNSurrogateConfig::default())
    }
}

impl SurrogateConfig {
    pub fn validate(&self, num_dim: usize) -> Result<(), ENNError> {
        match self {
            Self::ENN(enn) => enn.validate(num_dim),
            Self::Krig(krig) => krig
                .validate()
                .map(|_| ())
                .map_err(|e| ENNError::InvalidParameter(e.to_string())),
            Self::SignedCoreset(coreset) => coreset
                .validate()
                .map(|_| ())
                .map_err(|e| ENNError::InvalidParameter(e.to_string())),
            Self::None => Ok(()),
        }
    }

    pub fn from_name(name: &str) -> Result<Self, ENNError> {
        match name.trim() {
            "enn" => Ok(Self::ENN(ENNSurrogateConfig::default())),
            "krig" | "kriging" | "lagp" => Ok(Self::Krig(KrigConfig::default())),
            "signed-coreset" | "signed_coreset" | "coreset" => {
                Ok(Self::SignedCoreset(SignedCoresetConfig::default()))
            }
            "none" | "zero" => Ok(Self::None),
            other => Err(ENNError::InvalidParameter(format!(
                "unknown surrogate family '{other}'; expected 'enn', 'krig', 'signed-coreset', or 'none'"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CandidateConfig {
    pub num_candidates_factor: f64,
    pub min_candidates: usize,
    pub max_candidates: Option<usize>,
    pub num_candidates_per_arm: Option<usize>,
    pub num_pert: usize,
    pub candidate_rv: CandidateSampler,
    pub raasp_fast: bool,
    pub coord_system: CoordSystem,
    pub tied_dims: Vec<Vec<usize>>,
}

impl Default for CandidateConfig {
    fn default() -> Self {
        Self {
            num_candidates_factor: 100.0,
            min_candidates: 10,
            max_candidates: Some(5000),
            num_candidates_per_arm: Some(0),
            num_pert: 20,
            candidate_rv: CandidateSampler::Uniform,
            raasp_fast: false,
            coord_system: CoordSystem::Cartesian,
            tied_dims: Vec::new(),
        }
    }
}

impl CandidateConfig {
    pub fn num_candidates(&self, num_dim: usize, num_arms: usize) -> usize {
        let is_exact_fixed = self.num_candidates_factor == 1.0
            && self.max_candidates == Some(self.min_candidates)
            && self.num_candidates_per_arm.is_none();

        let mut base = if is_exact_fixed {
            self.min_candidates
        } else {
            let raw = (self.num_candidates_factor * num_dim as f64) as usize;
            let formula = match self.max_candidates {
                Some(cap) if self.num_candidates_per_arm.is_some() => raw.min(cap),
                Some(cap) if (self.num_candidates_factor - 100.0).abs() < f64::EPSILON => {
                    raw.min(cap)
                }
                _ => raw,
            };
            formula.max(self.min_candidates)
        };

        if let Some(multiplier) = self.num_candidates_per_arm {
            base = base.max(num_arms * multiplier);
        }
        base
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[deser(rename_all = "snake_case")]
pub enum AcquisitionConfig {
    #[deser(rename = "ucb")]
    UCB {
        beta: f64,
    },
    Thompson,
    Random,
    Pareto,
}

impl Default for AcquisitionConfig {
    fn default() -> Self {
        AcquisitionConfig::UCB { beta: 1.0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InitStrategy {
    #[default]
    LHD,
    Random,
}

pub fn turbo_enn() -> OptimizerConfig {
    OptimizerConfig {
        surrogate: SurrogateConfig::ENN(ENNSurrogateConfig {
            k: 10,
            num_candidates: 30,
            num_samples: 10,
            ..Default::default()
        }),
        trust_region: TrustRegionConfig::default(),
        candidates: CandidateConfig {
            candidate_rv: CandidateSampler::RAASP,
            ..CandidateConfig::default()
        },
        acquisition: AcquisitionConfig::UCB { beta: 1.0 },
        lookahead: None,
        noise_aware: false,
        failure_tolerance_dim: None,
    }
}

pub fn turbo_krig() -> OptimizerConfig {
    OptimizerConfig {
        surrogate: SurrogateConfig::Krig(KrigConfig::default()),
        trust_region: TrustRegionConfig::default(),
        candidates: CandidateConfig {
            candidate_rv: CandidateSampler::RAASP,
            ..CandidateConfig::default()
        },
        acquisition: AcquisitionConfig::UCB { beta: 1.0 },
        lookahead: None,
        noise_aware: false,
        failure_tolerance_dim: None,
    }
}

pub fn turbo_coreset() -> OptimizerConfig {
    OptimizerConfig {
        surrogate: SurrogateConfig::SignedCoreset(SignedCoresetConfig::default()),
        trust_region: TrustRegionConfig::default(),
        candidates: CandidateConfig {
            candidate_rv: CandidateSampler::RAASP,
            ..CandidateConfig::default()
        },
        acquisition: AcquisitionConfig::UCB { beta: 1.0 },
        lookahead: None,
        noise_aware: false,
        failure_tolerance_dim: None,
    }
}

pub fn turbo_zero() -> OptimizerConfig {
    OptimizerConfig {
        surrogate: SurrogateConfig::None,
        trust_region: TrustRegionConfig::default(),
        candidates: CandidateConfig {
            candidate_rv: CandidateSampler::RAASP,
            ..CandidateConfig::default()
        },
        acquisition: AcquisitionConfig::Random,
        lookahead: None,
        noise_aware: false,
        failure_tolerance_dim: None,
    }
}

pub fn lhd_only() -> OptimizerConfig {
    OptimizerConfig {
        surrogate: SurrogateConfig::None,
        trust_region: TrustRegionConfig::default(),
        candidates: CandidateConfig {
            num_candidates_factor: 1.0,
            min_candidates: 1,
            max_candidates: None,
            num_candidates_per_arm: None,
            num_pert: 20,
            candidate_rv: CandidateSampler::Uniform,
            raasp_fast: false,
            coord_system: CoordSystem::Cartesian,
            tied_dims: Vec::new(),
        },
        acquisition: AcquisitionConfig::Random,
        lookahead: None,
        noise_aware: false,
        failure_tolerance_dim: None,
    }
}
