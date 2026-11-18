//! Typed adaptation from authored experiment recipes to the runtime API.
use super::*;
use super::{spec_execution::*, spec_optimizer::*};

impl ExperimentSpec {
    pub fn from_runtime(config: &RunConfig) -> Result<Self, String> {
        config.validate_experiment()?;
        let matrix =
            config.optimizer().is_matrix() && config.experiment == Some(ExperimentKind::Pretrain);
        let fixed = config.window_tokens.is_some();
        Ok(Self {
            version: 4,
            experiment: config.experiment.unwrap(),
            model: config.model,
            output: config.output.clone(),
            recipe: config.data_recipe.clone(),
            train: config.dataset.clone(),
            validation: config.validation_dataset.clone(),
            objective: (matrix || fixed).then(|| config.objective_function()),
            window_tokens: config.window_tokens,
            rounds: config.rounds(),
            repetitions: config.reps(),
            round_target_ms: config.target_ms(),
            validation_interval: config.validation_interval,
            trace: config.trace(),
            stage_samples: config.scorer_stage_samples,
            optimizer: OptimizerSpec::from_config(config)?,
            generation: (!matrix).then(|| config.generation.clone()).flatten(),
        })
    }

    pub fn compile(&self) -> Result<RunConfig, String> {
        let optimizer = self.optimizer.training_optimizer();
        let generation = self.objective_generation(optimizer)?;
        let mut config = RunConfig {
            experiment: Some(self.experiment),
            model: self.model,
            data_recipe: self.recipe.clone(),
            output: self.output.clone(),
            optimizer: Some(optimizer),
            rounds: Some(self.rounds),
            reps: Some(self.repetitions),
            target_round_ms: Some(self.round_target_ms),
            validation_interval: self.validation_interval,
            dataset: self.train.clone(),
            validation_dataset: self.validation.clone(),
            window_tokens: self.window_tokens,
            objective_function: self.objective,
            trace: self.trace.then_some(true),
            scorer_stage_samples: self.stage_samples,
            generation,
            ..Default::default()
        };
        self.optimizer.apply(&mut config)?;
        config.validate_experiment()?;
        Ok(config)
    }

    fn objective_generation(
        &self,
        optimizer: TrainingOptimizer,
    ) -> Result<Option<GenerationConfig>, String> {
        let matrix = optimizer.is_matrix();
        if self.experiment != ExperimentKind::Pretrain {
            if self.objective.is_some() || self.window_tokens.is_some() {
                return Err("pretraining objective fields require experiment='pretrain'".into());
            }
            return Ok(self.generation.clone());
        }
        if matrix {
            if self.window_tokens.is_some() {
                if self.generation.is_some()
                    || self.objective != Some(ObjectiveFunction::CrossEntropy)
                {
                    return Err("fixed-corpus matrix training requires cross-entropy without generation fields".into());
                }
                return Ok(None);
            }
            if self.generation.is_some()
                || self.objective != Some(ObjectiveFunction::CrossEntropy)
                || self.window_tokens.is_some()
            {
                return Err(
                    "Muon and AdamW pretraining require objective='cross-entropy', \
                     with no generation fields"
                        .into(),
                );
            }
            return matrix_generation(self.model).map(Some);
        }
        if self.generation.is_none()
            && (!matches!(
                self.objective,
                Some(ObjectiveFunction::CrossEntropy | ObjectiveFunction::BoundedLogLikelihood)
            ) || self.window_tokens.is_none())
        {
            return Err(
                "Bayesian pretraining requires objective='cross-entropy' or \
                 'bounded-log-likelihood' and window-tokens"
                    .into(),
            );
        }
        if self.generation.is_some() && (self.objective.is_some() || self.window_tokens.is_some()) {
            return Err(
                "choose either a generated objective or a corpus cross-entropy objective".into(),
            );
        }
        Ok(self.generation.clone())
    }
}

fn matrix_generation(model: Option<ModelArchitecture>) -> Result<GenerationConfig, String> {
    if !matches!(
        model,
        Some(ModelArchitecture::Mhc4 | ModelArchitecture::Hnet)
    ) {
        return Err("natural Muon and AdamW pretraining require mhc4 or hnet".into());
    }
    Ok(GenerationConfig {
        purpose: GenerationPurpose::Pretrain,
        initialization: ModelInitialization::Mhc4,
        feedback_transition: FeedbackTransition::default(),
        max_tokens: crate::context::MAX_TOKENS,
        temperature: 1.0,
        temperature_bounds: None,
        temperature_step: None,
        eos_token: None,
        seed: None,
        checkpoint: None,
        qualification_manifest: None,
        save_checkpoint: None,
        save_final_checkpoint: false,
        record_tensor_updates: false,
        signal_gate: None,
        verify: VerifyConfig {
            mode: VerifyMode::AcceptedPrefix,
            window: crate::artifact::pretrain::CONTEXT,
            max_window: crate::artifact::pretrain::CONTEXT,
            passes: 1,
            unroll: 1,
            audit_candidate: false,
        },
        draft: None,
        reward: GenerationReward::ConditionalCrossEntropy,
        corpus_prompt: Vec::new(),
        corpus_prompt_tokens: Some(crate::context::MAX_TOKENS),
        episode_dataset: None,
        tasks: Vec::new(),
    })
}

impl OptimizerSpec {
    fn from_config(config: &RunConfig) -> Result<Self, String> {
        if config.optimizer() == TrainingOptimizer::Muon {
            return Ok(Self::Muon);
        }
        if config.optimizer() == TrainingOptimizer::MuonVs {
            return Ok(Self::MuonVs);
        }
        if config.optimizer() == TrainingOptimizer::Adamw {
            return Ok(Self::Adamw);
        }
        let candidate_generation = CandidateGenerationSpec::from_config(config)?;
        let surrogate = SurrogateRecipe::from_config(config)?;
        let trust_region = TrustRegionBounds::from_config(config);
        if config.optimizer() == TrainingOptimizer::SingleBo {
            if candidate_generation.candidates != 1 || candidate_generation.arms != 1 {
                return Err("single-bo requires 1 candidate and 1 arm".into());
            }
            return Ok(Self::SingleStateBo {
                distribution: candidate_generation.distribution.unwrap_or_default(),
                perturbation: candidate_generation.perturbation,
                surrogate,
                trust_region,
                regional_search: config.regional_search.clone(),
            });
        }
        let acquisition = AcquisitionSpec::from_config(config);
        Ok(Self::BayesianSearch {
            candidates: candidate_generation.candidates,
            arms: candidate_generation.arms,
            distribution: candidate_generation.distribution,
            perturbation: candidate_generation.perturbation,
            acquisition,
            surrogate,
            trust_region,
            regional_search: config.regional_search.clone(),
        })
    }

    const fn training_optimizer(&self) -> TrainingOptimizer {
        match self {
            Self::SingleStateBo { .. } => TrainingOptimizer::SingleBo,
            Self::BayesianSearch { .. } => TrainingOptimizer::Enn,
            Self::Muon => TrainingOptimizer::Muon,
            Self::MuonVs => TrainingOptimizer::MuonVs,
            Self::Adamw | Self::Ppo => TrainingOptimizer::Adamw,
        }
    }

    fn apply(&self, config: &mut RunConfig) -> Result<(), String> {
        match self {
            Self::Muon | Self::MuonVs | Self::Adamw | Self::Ppo => Ok(()),
            Self::SingleStateBo {
                distribution,
                perturbation,
                surrogate,
                trust_region,
                regional_search,
            } => {
                let candidate_generation = CandidateGenerationSpec {
                    candidates: 1,
                    arms: 1,
                    distribution: Some(*distribution),
                    perturbation: perturbation.clone(),
                };
                apply_bounds(config, trust_region)?;
                config.trust_region_kind = Some(TrustRegionKind::Turbo);
                candidate_generation.apply(config)?;
                surrogate.apply(config)?;
                config.regional_search.clone_from(regional_search);
                Ok(())
            }
            Self::BayesianSearch {
                candidates,
                arms,
                distribution,
                perturbation,
                acquisition,
                surrogate,
                trust_region,
                regional_search,
            } => {
                let candidate_generation = CandidateGenerationSpec {
                    candidates: *candidates,
                    arms: *arms,
                    distribution: *distribution,
                    perturbation: perturbation.clone(),
                };
                apply_bounds(config, trust_region)?;
                config.trust_region_kind = Some(TrustRegionKind::Turbo);
                candidate_generation.apply(config)?;
                surrogate.apply(config)?;
                acquisition.apply(config);
                config.regional_search.clone_from(regional_search);
                Ok(())
            }
        }
    }
}

impl CandidateGenerationSpec {
    fn from_config(config: &RunConfig) -> Result<Self, String> {
        let pool = config.resident_pool()?;
        let perturbation = if config.candidate_rv.is_some()
            || config.num_pert.is_some()
            || config.raasp_fast.is_some()
            || config.coord_system.is_some()
        {
            let pert = PerturbationSpec {
                sampler: config.candidate_rv.unwrap_or(CandidateSampler::RAASP),
                num_pert: config.num_pert.unwrap_or(20),
                raasp_fast: config.raasp_fast.unwrap_or(false),
                coord_system: config.coord_system.unwrap_or_default(),
            };
            pert.validate()?;
            Some(pert)
        } else {
            None
        };
        Ok(Self {
            candidates: pool.count(),
            arms: pool.arms(),
            distribution: config.perturbation,
            perturbation,
        })
    }

    fn apply(&self, config: &mut RunConfig) -> Result<(), String> {
        if self.arms == 0 || self.candidates == 0 || !self.candidates.is_multiple_of(self.arms) {
            return Err("optimizer.candidates must be positive and divisible by arms".into());
        }
        config.proposal_pool = Some(crate::procedural_pool::ProceduralPoolConfig {
            arms: self.arms,
            candidates_per_arm: self.candidates / self.arms,
        });
        config.perturbation = self.distribution;
        if let Some(pert) = &self.perturbation {
            pert.validate()?;
            config.candidate_rv = Some(pert.sampler);
            config.num_pert = Some(pert.num_pert);
            config.raasp_fast = Some(pert.raasp_fast);
            config.coord_system = Some(pert.coord_system);
        }
        Ok(())
    }
}

impl SurrogateRecipe {
    fn from_config(config: &RunConfig) -> Result<Self, String> {
        let family = config.surrogate_family.unwrap_or_default();
        if family != SurrogateFamily::Enn {
            let recipe = Self {
                family,
                neighbors: config.k_neighbors.unwrap_or_else(default_neighbors),
                epistemic_scale: config.epistemic_scale.unwrap_or_else(epistemic_default),
                aleatoric_scale: config.aleatoric_scale.unwrap_or_else(aleatoric_default),
                y_scale: config.y_scale.unwrap_or_else(default_scale),
                krig_kernel: config.krig_kernel,
                lengthscale: config.lengthscale,
                nugget: config.nugget,
                auto_tune: config.auto_tune,
                coreset_size: config.coreset_size,
                lambda: config.lambda,
                noise_eta: config.noise_eta,
                initial_radius: config.initial_radius,
                ..Self::default()
            };
            crate::optimizer_config::SurrogateConfig::from_recipe(&recipe)
                .map_err(|e| e.to_string())?;
            return Ok(recipe);
        }
        let resident = config.resident_enn(config.acquisition_seed())?;
        Ok(Self {
            family: SurrogateFamily::Enn,
            neighbors: config.k_neighbors.unwrap_or_else(default_neighbors),
            neighbor_rule: if resident.adapt_neighbors {
                NeighborRule::RiskPrefix
            } else {
                NeighborRule::Fixed
            },
            epistemic_scale: config.epistemic_scale.unwrap_or_else(epistemic_default),
            aleatoric_scale: config.aleatoric_scale.unwrap_or_else(aleatoric_default),
            y_scale: config.y_scale.unwrap_or_else(default_scale),
            metric: resident.distance_metric,
            local_neighbors: (resident.distance_metric != DistanceMetric::Euclidean)
                .then_some(resident.local_scale_neighbors),
            fit: if resident.fit_params {
                SurrogateFit::LeaveOneOut
            } else {
                SurrogateFit::Fixed
            },
            fit_candidates: resident.fit_params.then_some(resident.num_candidates),
            fit_samples: resident.fit_params.then_some(resident.num_samples),
            krig_kernel: None,
            lengthscale: None,
            nugget: None,
            auto_tune: None,
            coreset_size: None,
            lambda: None,
            noise_eta: None,
            initial_radius: None,
        })
    }

    fn apply(&self, config: &mut RunConfig) -> Result<(), String> {
        config.surrogate_family =
            (self.family != SurrogateFamily::default()).then_some(self.family);
        if self.family != SurrogateFamily::Enn {
            crate::optimizer_config::SurrogateConfig::from_recipe(self)
                .map_err(|e| e.to_string())?;
            config.k_neighbors = Some(self.neighbors);
            config.krig_kernel = self.krig_kernel;
            config.lengthscale = self.lengthscale;
            config.nugget = self.nugget;
            config.auto_tune = self.auto_tune;
            config.coreset_size = self.coreset_size;
            config.lambda = self.lambda;
            config.noise_eta = self.noise_eta;
            config.initial_radius = self.initial_radius;
            return Ok(());
        }
        let (fit_candidates, fit_samples) = self.fit_budget()?;
        config.k_neighbors = Some(self.neighbors);
        config.local_scale_neighbors = self.local_neighbors;
        config.epistemic_scale = Some(self.epistemic_scale);
        config.aleatoric_scale = Some(self.aleatoric_scale);
        config.y_scale = Some(self.y_scale);
        config.adapt_neighbors = Some(self.neighbor_rule == NeighborRule::RiskPrefix);
        config.distance_metric = (self.metric != DistanceMetric::default()).then_some(self.metric);
        match self.fit {
            SurrogateFit::Fixed => {
                config.fit_params = Some(false);
            }
            SurrogateFit::LeaveOneOut => {
                config.fit_params = Some(true);
                config.num_candidates = Some(fit_candidates);
                config.num_samples = Some(fit_samples);
            }
        }
        Ok(())
    }
}

impl AcquisitionSpec {
    fn from_config(config: &RunConfig) -> Self {
        if config.selection == Some(PretrainSelection::Random) {
            return Self::Random;
        }
        match config.objective_acquisition.as_ref() {
            Some(vector) => Self::Pareto {
                scales: vector.scales.clone(),
            },
            None => match config.acquisition.unwrap_or_default() {
                AcquisitionConfig::UCB { beta } => Self::Ucb { beta },
                AcquisitionConfig::Thompson => Self::Thompson,
                AcquisitionConfig::Random | AcquisitionConfig::Pareto => {
                    unreachable!("validated resident acquisition")
                }
            },
        }
    }

    fn apply(&self, config: &mut RunConfig) {
        config.selection = matches!(self, Self::Random).then_some(PretrainSelection::Random);
        config.acquisition = Some(match self {
            Self::Ucb { beta } => AcquisitionConfig::UCB { beta: *beta },
            Self::Thompson => AcquisitionConfig::Thompson,
            Self::Random | Self::Pareto { .. } => AcquisitionConfig::default(),
        });
        config.objective_acquisition = match self {
            Self::Pareto { scales } => Some(ResidentObjectiveConfig {
                mode: ResidentObjectiveMode::Pareto,
                scales: scales.clone(),
                preferences: None,
                regions: None,
                alpha: None,
                seed_domain: None,
                rescalarize: None,
                clip: None,
            }),
            Self::Ucb { .. } | Self::Thompson | Self::Random => None,
        };
    }
}

impl TrustRegionBounds {
    fn from_config(config: &RunConfig) -> Self {
        let length = config.length();
        Self {
            initial: length.length_init,
            min: length.length_min,
            max: length.length_max,
        }
    }
}

fn apply_bounds(config: &mut RunConfig, bounds: &TrustRegionBounds) -> Result<(), String> {
    bounds.validate()?;
    config.length_init = Some(bounds.initial);
    config.length_min = Some(bounds.min);
    config.length_max = Some(bounds.max);
    Ok(())
}
