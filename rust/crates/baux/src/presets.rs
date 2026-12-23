//! Factory functions for creating optimizers with preset configs.

use ndarray::Array2;

use crate::config::{
    InitStrategy, OptimizerSpec, RunConfig, SurrogateConfig, lhd_only, turbo_coreset, turbo_enn,
    turbo_krig, turbo_zero,
};
use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::BayesOptimizer;
use crate::strategy::Strategy;
use crate::surrogate::{KrigConfig, SignedCoresetConfig};

fn validate_k(k: i32) -> Result<(), ENNError> {
    if k < 1 {
        return Err(ENNError::InvalidParameter(format!(
            "k (number of neighbors) must be > 0, got {k}"
        )));
    }
    Ok(())
}

/// Create an optimizer directly from a closed [`OptimizerSpec`].
pub fn spec_optimizer(
    bounds: Array2<f64>,
    spec: &OptimizerSpec,
    num_init: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    BayesOptimizer::from_spec(bounds, spec, num_init, rng)
}

/// Create an optimizer for TuRBO-ENN.
pub fn enn_optimizer(
    bounds: Array2<f64>,
    k: i32,
    num_init: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    enn_configured(bounds, k, num_init, rng, None)
}

/// Create an experimental multi-trust-region optimizer for TuRBO-ENN.
pub fn enn_tr(
    bounds: Array2<f64>,
    k: i32,
    num_init: usize,
    num_regions: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    region_configured(bounds, k, num_init, num_regions, rng, None)
}

/// Create TuRBO-ENN from an optional resolved runtime configuration.
pub fn enn_configured(
    bounds: Array2<f64>,
    k: i32,
    num_init: usize,
    rng: Prng,
    settings: Option<&RunConfig>,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    validate_k(k)?;
    let mut config = turbo_enn();
    if let SurrogateConfig::ENN(enn_cfg) = &mut config.surrogate {
        enn_cfg.k = k;
    }
    if let Some(settings) = settings {
        config = settings.apply_to(config);
    }
    let strategy = Strategy::hybrid(InitStrategy::LHD, num_init);
    BayesOptimizer::new_strategy(bounds, config, strategy, rng)
}

/// Create experimental multi-trust-region TuRBO-ENN from resolved settings.
pub fn region_configured(
    bounds: Array2<f64>,
    k: i32,
    num_init: usize,
    num_regions: usize,
    rng: Prng,
    settings: Option<&RunConfig>,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    validate_k(k)?;
    let mut config = turbo_enn();
    if let SurrogateConfig::ENN(enn_cfg) = &mut config.surrogate {
        enn_cfg.k = k;
    }
    if let Some(settings) = settings {
        config = settings.apply_to(config);
    }
    let (strategy, rng) = Strategy::experimental(bounds.nrows(), num_regions, num_init, rng)?;
    BayesOptimizer::new_strategy(bounds, config, strategy, rng)
}

/// Create an optimizer backed by Local Ordinary Kriging (`laGP`).
pub fn krig_optimizer(
    bounds: Array2<f64>,
    krig: KrigConfig,
    num_init: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    let mut config = turbo_krig();
    config.surrogate = SurrogateConfig::Krig(krig);
    let strategy = Strategy::hybrid(InitStrategy::LHD, num_init);
    BayesOptimizer::new_strategy(bounds, config, strategy, rng)
}

/// Create an optimizer backed by [`crate::surrogate::SignedCoresetSurrogate`].
pub fn coreset_optimizer(
    bounds: Array2<f64>,
    coreset: SignedCoresetConfig,
    num_init: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    let mut config = turbo_coreset();
    config.surrogate = SurrogateConfig::SignedCoreset(coreset);
    let strategy = Strategy::hybrid(InitStrategy::LHD, num_init);
    BayesOptimizer::new_strategy(bounds, config, strategy, rng)
}

/// Create an optimizer for TuRBO-ZERO.
pub fn create_optimizer(
    bounds: Array2<f64>,
    num_init: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    create_configured(bounds, num_init, rng, None)
}

/// Create TuRBO-ZERO from an optional resolved runtime configuration.
pub fn create_configured(
    bounds: Array2<f64>,
    num_init: usize,
    rng: Prng,
    settings: Option<&RunConfig>,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    let mut config = turbo_zero();
    if let Some(settings) = settings {
        config = settings.apply_to(config);
    }
    let strategy = Strategy::hybrid(InitStrategy::LHD, num_init);
    BayesOptimizer::new_strategy(bounds, config, strategy, rng)
}

/// Create an optimizer for LHD-only.
pub fn create_lhd(
    bounds: Array2<f64>,
    num_init: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    lhd_configured(bounds, num_init, rng, None)
}

/// Create LHD-only from an optional resolved runtime configuration.
pub fn lhd_configured(
    bounds: Array2<f64>,
    num_init: usize,
    rng: Prng,
    settings: Option<&RunConfig>,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    let mut config = lhd_only();
    if let Some(settings) = settings {
        config = settings.apply_to(config);
    }
    let strategy = Strategy::init(InitStrategy::LHD, num_init);
    BayesOptimizer::new_strategy(bounds, config, strategy, rng)
}

#[cfg(test)]
mod tests {
    use super::{enn_configured, spec_optimizer};
    use crate::config::{
        AcquisitionSpec, DistanceMetric, OptimizerSpec, RunConfig, SurrogateFit, SurrogateRecipe,
        TrustRegionBounds,
    };
    use crate::hash::Prng;
    use ndarray::{Array2, array};

    #[derive(Debug, PartialEq)]
    struct Trajectory {
        candidates: Vec<u64>,
        incumbents: Vec<u64>,
        observations: usize,
        restarts: usize,
    }

    fn objective(x: &[f64], round: usize) -> f64 {
        let phase = round as f64 * 0.013;
        -x.iter()
            .enumerate()
            .map(|(axis, value)| {
                let target = 0.2 + 0.15 * axis as f64 + phase;
                (value - target).powi(2)
            })
            .sum::<f64>()
    }

    fn trajectory(seed: u64) -> Trajectory {
        let bounds = array![[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]];
        let overrides = RunConfig {
            noise_aware: Some(true),
            num_candidates_factor: Some(1.0),
            min_candidates: Some(32),
            max_candidates: Some(32),
            ..Default::default()
        };
        let rng = Prng::from_seed(seed);
        let (mut optimizer, mut rng) = enn_configured(bounds, 3, 4, rng, Some(&overrides)).unwrap();
        let mut candidates = Vec::new();
        let mut incumbents = Vec::new();
        let mut expected_observations = 0;

        for round in 0..16 {
            let arms = 1 + (round + seed as usize) % 4;
            let generation = optimizer.restart_generation();
            let (next_opt, x, next_rng) = optimizer.ask(arms, rng).unwrap();
            optimizer = next_opt;
            rng = next_rng;
            if optimizer.restart_generation() != generation {
                expected_observations = 0;
            }
            assert_eq!(x.shape(), &[arms, 3], "seed={seed} round={round}");
            assert!(
                x.iter()
                    .all(|value| value.is_finite() && (0.0..=1.0).contains(value)),
                "candidate escaped its declared domain: seed={seed} round={round}"
            );
            candidates.extend(x.iter().map(|value| value.to_bits()));

            let y = Array2::from_shape_fn((arms, 1), |(row, _)| {
                objective(x.row(row).as_slice().unwrap(), round)
            });
            let (next_opt, next_rng) = optimizer.tell(&x.view(), &y.view(), None, rng).unwrap();
            optimizer = next_opt;
            rng = next_rng;
            expected_observations += arms;

            assert_eq!(optimizer.obs_count(), expected_observations);
            assert_eq!(optimizer.x_obs().unwrap().nrows(), expected_observations);
            assert_eq!(optimizer.y_obs().unwrap().nrows(), expected_observations);
            assert_eq!(
                optimizer.incumbent.observation_count(),
                expected_observations,
                "posterior tracker diverged: seed={seed} round={round}"
            );
            assert!(optimizer.tr_length().is_finite() && optimizer.tr_length() > 0.0);
            let incumbent = optimizer
                .y_scalar()
                .expect("tell must establish an incumbent");
            assert!(incumbent.iter().all(|value| value.is_finite()));
            incumbents.extend(incumbent.iter().map(|value| value.to_bits()));
        }

        Trajectory {
            candidates,
            incumbents,
            observations: optimizer.obs_count(),
            restarts: optimizer.restart_generation(),
        }
    }

    #[test]
    fn trajectory_replay() {
        for seed in [0, 1, 17, 0x5eed] {
            assert_eq!(trajectory(seed), trajectory(seed), "replay seed={seed}");
        }
    }

    #[test]
    fn rejects_badk() {
        let bounds = array![[0.0, 1.0], [0.0, 1.0]];
        for k in [0, -3] {
            let rng = Prng::from_seed(0);
            let error = enn_configured(bounds.clone(), k, 3, rng, None)
                .err()
                .expect("k < 1 must be rejected at construction");
            assert_eq!(
                error.to_string(),
                format!("Invalid parameter: k (number of neighbors) must be > 0, got {k}")
            );
        }
    }

    #[test]
    fn tracker_restarts() {
        let bounds = array![[0.0, 1.0], [0.0, 1.0]];
        let overrides = RunConfig {
            noise_aware: Some(true),
            ..Default::default()
        };
        let rng = Prng::from_seed(57);
        let (mut optimizer, mut rng) = enn_configured(bounds, 3, 4, rng, Some(&overrides)).unwrap();

        for round in 0..64 {
            let x = array![[0.1 + 0.01 * round as f64, 0.2]];
            let y = array![[-(round as f64)]];
            let (next_opt, next_rng) = optimizer.tell(&x.view(), &y.view(), None, rng).unwrap();
            optimizer = next_opt;
            rng = next_rng;
            assert_eq!(
                optimizer.incumbent.observation_count(),
                optimizer.obs_count(),
                "tracker diverged after round {round}"
            );
        }
        assert_eq!(optimizer.restart_generation(), 0);
        let (next_opt, restart_sample, _) = optimizer.ask(1, rng).unwrap();
        optimizer = next_opt;
        assert_eq!(restart_sample.nrows(), 1);
        assert_eq!(optimizer.restart_generation(), 1);
        assert_eq!(optimizer.obs_count(), 0);
        assert_eq!(optimizer.incumbent.observation_count(), 0);
    }

    #[test]
    fn spec_builds() {
        let bounds = array![[-1.0, 1.0], [-2.0, 2.0]];
        let spec = OptimizerSpec::BayesianSearch {
            candidates: 16,
            arms: 2,
            distribution: None,
            perturbation: None,
            acquisition: AcquisitionSpec::Ucb { beta: 1.0 },
            surrogate: SurrogateRecipe {
                neighbors: 3,
                neighbor_rule: Default::default(),
                epistemic_scale: 0.7,
                aleatoric_scale: 0.05,
                y_scale: 1.0,
                metric: DistanceMetric::Euclidean,
                local_neighbors: None,
                fit: SurrogateFit::LeaveOneOut,
                fit_candidates: Some(8),
                fit_samples: Some(4),
                ..SurrogateRecipe::default()
            },
            trust_region: TrustRegionBounds::default(),
            regional_search: None,
        };
        let rng = Prng::from_seed(99);
        let (opt, rng) = spec_optimizer(bounds, &spec, 2, rng).unwrap();
        let (opt, x0, rng) = opt.ask_natural(2, rng).unwrap();
        assert_eq!(x0.shape(), &[2, 2]);
        let (opt, rng) = opt
            .tell_natural(&x0.view(), &array![[1.0], [2.0]].view(), None, rng)
            .unwrap();
        let (_opt, x1, rng) = opt.ask_natural(2, rng).unwrap();
        assert_eq!(x1.shape(), &[2, 2]);
        assert!(spec_optimizer(array![[0.0, 1.0]], &OptimizerSpec::Muon, 2, rng).is_err());
    }

    #[test]
    fn spec_regional() {
        let text = "\
version=4
experiment='end-to-end'
[optimizer]
algorithm='bayesian-search'
arms=1
candidates=4
acquisition='thompson'
[optimizer.surrogate]
neighbors=3
fit='fixed'
[optimizer.regional-search]
count=3
sharing='nearest-center'
allocation='least-trials'
failure-tolerance=4
";
        let spec = crate::config::ExperimentSpec::parse(text).unwrap();
        let rng = Prng::from_seed(41);
        let (optimizer, _) =
            spec_optimizer(array![[0.0, 1.0], [0.0, 1.0]], &spec.optimizer, 2, rng).unwrap();
        let crate::optimizer::TrustRegionState::Multi { state, .. } = optimizer.trust_region()
        else {
            panic!("regional recipe did not construct regional host search");
        };
        assert_eq!(state.num_regions(), 3);
    }
}
