use super::*;

const PRETRAIN_MUON: &str = "version=4\n\
    experiment='pretrain'\n\
    model='mhc4'\n\
    recipe='stack-v3-rust-go-v1'\n\
    objective='cross-entropy'\n\
    [optimizer]\n\
    algorithm='muon'\n";

const GAUSSIAN: &str = "version = 4\n\
    experiment = \"pretrain\"\n\
    model = \"mhc4\"\n\
    recipe = \"stack-v3-rust-go-v1\"\n\
    objective = \"cross-entropy\"\n\
    window-tokens = 32768\n\
    rounds = 128\n\
    round-target-ms = 200\n\
    validation-interval = 128\n\
    stage-samples = 3\n\
    [optimizer]\n\
    algorithm = \"operator-bo\"\n\
    distribution = \"gaussian\"\n\
    [optimizer.surrogate]\n\
    metric = \"euclidean\"\n\
    neighbors = 32\n\
    epistemic-scale = 0.05\n\
    aleatoric-scale = 0.05\n\
    fit = \"leave-one-out\"\n\
    fit-candidates = 4\n\
    fit-samples = 4\n\
    [optimizer.trust-region]\n\
    initial = 0.001\n\
    min = 0.0001\n\
    max = 0.016\n";

const OPERATOR_BO: &str = "version = 4\n\
    experiment = \"pretrain\"\n\
    model = \"mhc4\"\n\
    recipe = \"stack-v3-rust-go-v1\"\n\
    objective = \"cross-entropy\"\n\
    window-tokens = 1048576\n\
    rounds = 256\n\
    round-target-ms = 1000\n\
    validation-interval = 64\n\
    stage-samples = 3\n\
    [optimizer]\n\
    algorithm = \"bayesian-search\"\n\
    arms = 2\n\
    candidates = 4\n\
    distribution = \"gaussian\"\n\
    acquisition = \"upper-confidence-bound\"\n\
    [optimizer.surrogate]\n\
    neighbors = 10\n\
    epistemic-scale = 0.05\n\
    aleatoric-scale = 0.05\n\
    fit = \"leave-one-out\"\n\
    fit-candidates = 30\n\
    fit-samples = 10\n\
    [optimizer.trust-region]\n\
    initial = 0.002\n\
    min = 0.001\n\
    max = 0.032\n";

const WASSERSTEIN_BO: &str = "version = 4\n\
    experiment = \"pretrain\"\n\
    model = \"mhc4\"\n\
    recipe = \"fineweb-slowrun-100m-v1\"\n\
    objective = \"cross-entropy\"\n\
    window-tokens = 32768\n\
    rounds = 128\n\
    round-target-ms = 200\n\
    validation-interval = 1\n\
    [optimizer]\n\
    algorithm = \"single-state-bo\"\n\
    distribution = \"gaussian\"\n\
    [optimizer.surrogate]\n\
    metric = \"wasserstein\"\n\
    neighbors = 10\n\
    epistemic-scale = 0.1\n\
    aleatoric-scale = 0.05\n\
    y-scale = 0.005\n\
    fit = \"leave-one-out\"\n\
    fit-candidates = 30\n\
    fit-samples = 10\n\
    [optimizer.trust-region]\n\
    initial = 0.004\n\
    min = 0.001\n\
    max = 0.032\n";

const CONFORMAL_HNET: &str = "version = 4\n\
    experiment = \"pretrain\"\n\
    model = \"hnet\"\n\
    recipe = \"fineweb-bytes-100m-v1\"\n\
    objective = \"cross-entropy\"\n\
    window-tokens = 32768\n\
    rounds = 1000\n\
    round-target-ms = 250\n\
    validation-interval = 100\n\
    stage-samples = 3\n\
    [optimizer]\n\
    algorithm = \"single-state-bo\"\n\
    distribution = \"gaussian\"\n\
    [optimizer.surrogate]\n\
    metric = \"conformal\"\n\
    neighbors = 16\n\
    epistemic-scale = 0.1\n\
    aleatoric-scale = 0.05\n\
    y-scale = 0.005\n\
    fit = \"leave-one-out\"\n\
    fit-candidates = 30\n\
    fit-samples = 10\n\
    [optimizer.trust-region]\n\
    initial = 0.004\n\
    min = 0.001\n\
    max = 0.032\n";

fn resident(acquisition: &str, candidates: u32, arms: u32, fit: &str) -> String {
    format!(
        "version=4\n\
            experiment='end-to-end'\n\
            [optimizer]\n\
            algorithm='bayesian-search'\n\
            candidates={candidates}\n\
            arms={arms}\n\
            {acquisition}\n\
            [optimizer.surrogate]\n\
            {fit}\n"
    )
}

#[test]
fn roundtrip() {
    for (name, text) in [
        ("muon", PRETRAIN_MUON),
        (
            "muon_vs",
            &PRETRAIN_MUON.replace("algorithm='muon'", "algorithm='muon-vs'"),
        ),
        ("gaussian", GAUSSIAN),
        ("operator_bo", OPERATOR_BO),
        ("wasserstein", WASSERSTEIN_BO),
        ("conformal_hnet", CONFORMAL_HNET),
    ] {
        let spec = ExperimentSpec::parse(text).unwrap_or_else(|error| panic!("{name}: {error}"));
        let resolved = spec.to_toml().unwrap();
        let restored = ExperimentSpec::parse(&resolved).unwrap();
        assert_eq!(resolved, restored.to_toml().unwrap(), "{name}");
    }
}

#[test]
fn hnet_long() {
    let text = GAUSSIAN
        .replace("\"mhc4\"", "\"hnet\"")
        .replace("stack-v3-rust-go-v1", "fineweb-bytes-100m-v1");
    assert!(ExperimentSpec::parse(&text).is_ok());
    assert!(
        ExperimentSpec::parse(&text.replace("window-tokens = 32768", "window-tokens = 1048576"))
            .is_ok()
    );
    assert!(
        ExperimentSpec::parse(&text.replace("window-tokens = 32768", "window-tokens = 2097152"))
            .is_err()
    );
    assert!(
        ExperimentSpec::parse(&text.replace("window-tokens = 32768", "window-tokens = 4096"))
            .is_err()
    );
    assert!(ExperimentSpec::parse(&text.replace("cross-entropy", "simpo")).is_err());
}

#[test]
fn fixed_data() {
    let spec = ExperimentSpec::parse(GAUSSIAN).unwrap();
    assert_eq!(spec.window_tokens, Some(32_768));
    assert!(spec.generation.is_none());
    let restored = ExperimentSpec::parse(&spec.to_toml().unwrap()).unwrap();
    assert_eq!(restored.window_tokens, Some(32_768));
}

#[test]
fn closed() {
    for text in [
        format!("{PRETRAIN_MUON}neighbor=10"),
        format!("{PRETRAIN_MUON}[run]\nround=10"),
        PRETRAIN_MUON.replace("algorithm='muon'", "algorithm='unknown'"),
        PRETRAIN_MUON.replace("algorithm='muon'", "algorithm='muon-v1'"),
        format!("{PRETRAIN_MUON}[run]\nselection='enn'"),
        PRETRAIN_MUON.replace("stack-v3-rust-go-v1", "../fineweb"),
        PRETRAIN_MUON.replace(
            "algorithm='muon'",
            "algorithm='muon'\nacquisition='thompson'",
        ),
        GAUSSIAN.replace(
            "distribution = \"gaussian\"",
            "distribution = \"gaussian\"\ncandidate = 4",
        ),
        GAUSSIAN.replace(
            "distribution = \"gaussian\"",
            "distribution = \"gaussian\"\ncandidates = 4",
        ),
        GAUSSIAN.replace(
            "distribution = \"gaussian\"",
            "distribution = \"gaussian\"\narms = 2",
        ),
        GAUSSIAN.replace("neighbors = 32", "neighbors = 32\nneigbors = 10"),
        GAUSSIAN.replace("fit = \"leave-one-out\"", "procedure = \"leave-one-out\""),
        GAUSSIAN.replace("fit = \"leave-one-out\"\n", ""),
        OPERATOR_BO.replace("neighbors = 10", "estimator = \"sub-nn\""),
        GAUSSIAN.replace(
            "distribution = \"gaussian\"",
            "distribution = \"gaussian\"\nacquisition = \"upper-confidence-bound\"",
        ),
        OPERATOR_BO.replace(
            "acquisition = \"upper-confidence-bound\"",
            "acquisition = \"thompson\"\nbeta = 1.0",
        ),
        GAUSSIAN.replace("initial = 0.001", "initial = 0.001\nunknown-field = 0.9"),
    ] {
        assert!(parse_tune(&text).is_err(), "accepted:\n{text}");
    }
}

#[test]
fn recipe_names() {
    let text = PRETRAIN_MUON.replace("stack-v3-rust-go-v1", "code-mixture-v1");
    assert!(ExperimentSpec::parse(&text).is_ok());
    let slowrun = PRETRAIN_MUON.replace("stack-v3-rust-go-v1", "fineweb-slowrun-100m-v1");
    let slowrun_cfg = parse_tune(&slowrun).unwrap();
    let stack_cfg = parse_tune(PRETRAIN_MUON).unwrap();
    assert_ne!(slowrun_cfg.model_seed(), stack_cfg.model_seed());
    for name in ["123", "Code-Mixture", "code--mixture", "code-mixture-"] {
        assert!(
            ExperimentSpec::parse(&PRETRAIN_MUON.replace("stack-v3-rust-go-v1", name)).is_err()
        );
    }
}

#[test]
fn guards() {
    for text in [
        PRETRAIN_MUON.replace(
            "objective='cross-entropy'",
            "objective='cross-entropy'\nrounds=0",
        ),
        resident("acquisition='upper-confidence-bound'", 0, 1, "fit='fixed'"),
        resident("acquisition='upper-confidence-bound'", 4, 3, "fit='fixed'"),
        GAUSSIAN.replace("neighbors = 32", "neighbors = 0"),
        GAUSSIAN.replace("epistemic-scale = 0.05", "epistemic-scale = nan"),
        GAUSSIAN.replace("min = 0.0001", "min = 0.2"),
        GAUSSIAN.replace(
            "initial = 0.001",
            "policy = \"reliability\"\ninitial = 0.001",
        ),
        GAUSSIAN.replace("min = 0.0001", "min = nan"),
        GAUSSIAN.replace("max = 0.016", "max = 0.00001"),
        GAUSSIAN.replace("initial = 0.001", "initial = -1.0"),
    ] {
        assert!(
            parse_tune(&text).is_err(),
            "accepted invalid document:\n{text}"
        );
    }
}

#[test]
fn distinct_roles() {
    assert!(parse_tune(&GAUSSIAN.replace("operator-bo", "bayesian-search")).is_err());
    assert!(parse_tune(&OPERATOR_BO.replace("bayesian-search", "single-state-bo")).is_err());
    assert!(parse_tune(&OPERATOR_BO.replace("bayesian-search", "operator-bo")).is_err());
}

#[test]
fn single_bo() {
    let spec_single =
        ExperimentSpec::parse(&GAUSSIAN.replace("operator-bo", "single-state-bo")).unwrap();
    let spec_legacy = ExperimentSpec::parse(GAUSSIAN).unwrap();
    assert!(matches!(
        spec_single.optimizer,
        OptimizerSpec::SingleStateBo { .. }
    ));
    assert!(matches!(
        spec_legacy.optimizer,
        OptimizerSpec::SingleStateBo { .. }
    ));

    let toml_single = spec_single.to_toml().unwrap();
    assert!(
        toml_single.contains("algorithm = \"single-state-bo\"")
            || toml_single.contains("algorithm='single-state-bo'")
    );

    let toml_legacy = spec_legacy.to_toml().unwrap();
    assert!(
        toml_legacy.contains("algorithm = \"single-state-bo\"")
            || toml_legacy.contains("algorithm='single-state-bo'")
    );
}

#[test]
fn random_acquisition() {
    let text = OPERATOR_BO.replace("upper-confidence-bound", "random");
    let config = parse_tune(&text).unwrap();
    assert_eq!(config.selection, Some(PretrainSelection::Random));
    let spec = ExperimentSpec::from_runtime(&config).unwrap();
    let OptimizerSpec::BayesianSearch { acquisition, .. } = spec.optimizer else {
        panic!("expected Bayesian search");
    };
    assert!(matches!(acquisition, AcquisitionSpec::Random));
}

#[test]
fn regional_recipe() {
    let text = format!(
        "{}[optimizer.regional-search]\ncount=3\nsharing='nearest-center'\nallocation='least-trials'\nfailure-tolerance=4\n",
        resident("acquisition='thompson'", 3, 3, "fit='fixed'")
    );
    let spec = ExperimentSpec::parse(&text).unwrap();
    let regional = spec.optimizer.regional_search().unwrap();
    assert_eq!(regional.count, 3);
    assert_eq!(regional.sharing, ObservationSharing::NearestCenter);
    assert_eq!(regional.allocation, RegionAllocation::LeastTrials);
    assert_eq!(regional.failure_tolerance, 4);

    let resolved = spec.to_toml().unwrap();
    let restored = ExperimentSpec::parse(&resolved).unwrap();
    assert_eq!(resolved, restored.to_toml().unwrap());
    assert_eq!(
        restored.compile().unwrap().regional_search.unwrap().count,
        3
    );
}

#[test]
fn turbo_radius() {
    let config = parse_tune(GAUSSIAN).unwrap();
    let spec = ExperimentSpec::from_runtime(&config).unwrap();
    let _roundtrip = parse_tune(&spec.to_toml().unwrap()).unwrap();
    assert!(
        parse_tune(&GAUSSIAN.replace(
            "initial = 0.001",
            "policy = \"reliability\"\ninitial = 0.001"
        ))
        .is_err()
    );
}

#[test]
fn hyperbolic_metric() {
    let text = GAUSSIAN.replace(
        "metric = \"euclidean\"",
        "metric = \"hyperbolic\"\nlocal-neighbors = 8",
    );
    let config = parse_tune(&text).unwrap();
    assert_eq!(config.distance_metric, Some(DistanceMetric::Hyperbolic));
    assert_eq!(config.local_scale_neighbors, Some(8));
    let spec = ExperimentSpec::from_runtime(&config).unwrap();
    let roundtrip = parse_tune(&spec.to_toml().unwrap()).unwrap();
    assert_eq!(roundtrip.distance_metric, Some(DistanceMetric::Hyperbolic));
    assert_eq!(roundtrip.local_scale_neighbors, Some(8));
}

#[test]
fn bounded_likelihood() {
    let text = GAUSSIAN.replace(
        "objective = \"cross-entropy\"",
        "objective = \"bounded-log-likelihood\"",
    );
    let config = parse_tune(&text).unwrap();
    assert_eq!(
        config.objective_function(),
        ObjectiveFunction::BoundedLogLikelihood
    );
    let spec = ExperimentSpec::from_runtime(&config).unwrap();
    let roundtrip = parse_tune(&spec.to_toml().unwrap()).unwrap();
    assert_eq!(
        roundtrip.objective_function(),
        ObjectiveFunction::BoundedLogLikelihood
    );
    let bll = ObjectiveFunction::BoundedLogLikelihood;
    assert_eq!(bll.token_loss(0.0), 0.0);
    let small = bll.token_loss(1e-4);
    assert!((small - 1e-4).abs() < 1e-7);
    let large = bll.token_loss(50.0);
    assert!((large - std::f32::consts::LN_2).abs() < 1e-6);
}

#[test]
fn paths() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("experiment.toml");
    let text = resident("acquisition='thompson'", 4, 1, "fit='fixed'").replace(
        "experiment='end-to-end'",
        "experiment='end-to-end'\noutput='results'",
    );
    std::fs::write(&path, &text).unwrap();
    let authored = std::fs::read_to_string(&path).unwrap();
    let (config, text) = load_tune(&path).unwrap();
    let restored = parse_tune(&text).unwrap();
    assert_eq!(
        restored.output(),
        directory.path().canonicalize().unwrap().join("results")
    );
    assert_eq!(restored.length(), config.length());
    assert_eq!(restored.acquisition_seed(), config.acquisition_seed());
    assert!(matches!(
        restored.acquisition,
        Some(AcquisitionConfig::Thompson)
    ));
    assert!(text.contains("version = 4"));
    assert!(text.contains("[optimizer]"));
    assert_eq!(std::fs::read_to_string(path).unwrap(), authored);
}

#[test]
fn models() {
    assert_eq!(
        ModelArchitecture::ALL.map(ModelArchitecture::id),
        [
            "legacy", "res1", "proj", "hc4", "mhc4", "loop", "diff", "hnet",
        ]
    );
    // Legacy `-v1` model aliases deserialize cleanly to the short canonical
    // variants.
    for (alias, expected) in [
        ("fbt-pisa1-mhc4-v1", ModelArchitecture::Mhc4),
        ("pisa-mhc4-v1", ModelArchitecture::Mhc4),
        ("fbt-pisa1-hnet-mhc4-v1", ModelArchitecture::Hnet),
        ("pisa-hnet-mhc4-v1", ModelArchitecture::Hnet),
    ] {
        let text = PRETRAIN_MUON.replace("model='mhc4'", &format!("model='{alias}'"));
        assert_eq!(ExperimentSpec::parse(&text).unwrap().model, Some(expected));
    }
}

#[test]
fn budgets() {
    let config = parse_tune(&resident(
        "acquisition='upper-confidence-bound'",
        4,
        2,
        "fit='leave-one-out'\nfit-candidates=64\nfit-samples=32",
    ))
    .unwrap();
    let surrogate = config.device_enn(17).unwrap();
    assert_eq!(surrogate.pool.count(), 4);
    assert_eq!(surrogate.pool.arms(), 2);
    assert_eq!(surrogate.num_candidates, 64);
    assert_eq!(surrogate.num_samples, 32);
    assert!(surrogate.fit_params);
    assert!(!surrogate.adapt_neighbors);
}

#[test]
fn search_conflict() {
    let ambiguous = resident(
        "acquisition='upper-confidence-bound'",
        4,
        1,
        "fit='leave-one-out-neighbor-search-v1'\nfit-candidates=4\nfit-samples=4",
    );
    assert!(parse_tune(&ambiguous).is_err());
}

#[test]
fn neighbor_controls() {
    let fixed = resident("acquisition='upper-confidence-bound'", 4, 1, "fit='fixed'");
    let fixed = parse_tune(&fixed).unwrap().device_enn(17).unwrap();
    assert!(!fixed.fit_params);
    assert!(!fixed.adapt_neighbors);

    let fitted = resident(
        "acquisition='upper-confidence-bound'",
        4,
        1,
        "fit='leave-one-out'\nfit-candidates=4\nfit-samples=4",
    );
    let fitted = parse_tune(&fitted).unwrap().device_enn(17).unwrap();
    assert!(fitted.fit_params);
    assert!(!fitted.adapt_neighbors);

    let adaptive = resident(
        "acquisition='upper-confidence-bound'",
        4,
        1,
        "neighbor-rule='risk-prefix'\nfit='fixed'",
    );
    let adaptive = parse_tune(&adaptive).unwrap().device_enn(17).unwrap();
    assert!(!adaptive.fit_params);
    assert!(adaptive.adapt_neighbors);

    let fitted_adaptive = resident(
        "acquisition='upper-confidence-bound'",
        4,
        1,
        "neighbor-rule='risk-prefix'\nfit='leave-one-out'\nfit-candidates=4\nfit-samples=4",
    );
    let fitted_adaptive = parse_tune(&fitted_adaptive)
        .unwrap()
        .device_enn(17)
        .unwrap();
    assert!(fitted_adaptive.fit_params);
    assert!(fitted_adaptive.adapt_neighbors);
}

#[test]
fn vectors() {
    let generation = "\n\
        [generation]\n\
        purpose='systems-probe'\n\
        max-tokens=16\n\
        temperature=0.0\n\
        [[generation.tasks]]\n\
        prompt=[1]\n\
        [generation.reward]\n\
        kind='command-objectives'\n\
        program='score'\n\
        args=[]\n\
        timeout-ms=10\n";
    let base = resident(
        "acquisition='pareto'\nscales=[1.0,2.0]",
        4,
        1,
        "fit='fixed'",
    )
    .replace(
        "experiment='end-to-end'",
        "experiment='generation'\nmodel='legacy'",
    );
    let config = parse_tune(&(base.clone() + generation)).unwrap();
    assert_eq!(
        config.objective_acquisition.unwrap().mode,
        ObjectiveMode::Pareto
    );
    assert!(
        parse_tune(
            &(base.replace(
                "scales=[1.0,2.0]",
                "scales=[1.0,2.0]\npreferences=[1.0,1.0]"
            ) + generation)
        )
        .is_err()
    );
}

#[test]
fn causal_recipe() {
    let base = resident("acquisition='thompson'", 1, 1, "").replace(
        "experiment='end-to-end'",
        "experiment='pretrain'\n\
            model='mhc4'\n\
            recipe='stack-v3-rust-go-v1'\n\
            objective='cross-entropy'\n\
            window-tokens=1048576",
    );
    let config = parse_tune(&base).unwrap();
    assert_eq!(config.window_tokens, Some(1_048_576));
    assert!(config.generation.is_none());
    assert!(config.objective_acquisition.is_none());
    assert!(parse_tune(&base.replace("recipe=", "mixture=")).is_err());
    assert!(
        parse_tune(&base.replace(
            "window-tokens=1048576",
            "window-tokens=1048576\nreference='moving-incumbent'"
        ))
        .is_err()
    );
    assert!(
        parse_tune(
            &(base
                + "\n\
                    [generation]\n\
                    purpose='pretrain'\n\
                    max-tokens=16\n\
                    temperature=1.0\n\
                    [generation.reward]\n\
                    kind='causal-objectives'\n")
        )
        .is_err()
    );
}

#[test]
fn natural_objective() {
    let spec = ExperimentSpec::parse(PRETRAIN_MUON).unwrap();
    let authored = spec.to_toml().unwrap();
    assert!(authored.contains("objective = \"cross-entropy\""));
    assert!(!authored.contains("[generation]"));
    assert!(!authored.contains("max-tokens"));
    assert!(!authored.contains("corpus-prompt-tokens"));
}

#[test]
fn window_budget() {
    for tokens in [128, 2048, 4096, 8192, 16_384] {
        let invalid = GAUSSIAN.replace(
            "window-tokens = 32768",
            &format!("window-tokens = {tokens}"),
        );
        assert!(ExperimentSpec::parse(&invalid).is_err());
        let invalid_muon = PRETRAIN_MUON.replace(
            "objective='cross-entropy'\n",
            &format!("objective='cross-entropy'\nwindow-tokens={tokens}\n"),
        );
        assert!(ExperimentSpec::parse(&invalid_muon).is_err());
    }
    let invalid_muon_32k = PRETRAIN_MUON.replace(
        "objective='cross-entropy'\n",
        "objective='cross-entropy'\nwindow-tokens=32768\n",
    );
    assert!(ExperimentSpec::parse(&invalid_muon_32k).is_err());
    assert!(ExperimentSpec::parse(&GAUSSIAN.replace("window-tokens = 32768\n", "")).is_err());
    assert!(
        ExperimentSpec::parse(&GAUSSIAN.replace(
            "objective = \"cross-entropy\"",
            "objective = \"cross-entropy\"\nsampling = \"window\""
        ))
        .is_err()
    );
}

#[test]
fn perturbation_spec() {
    let text = format!(
        "{GAUSSIAN}\
        [optimizer.perturbation]\n\
        sampler = \"raasp\"\n\
        num-pert = 12\n\
        raasp-fast = true\n\
        coord-system = \"spherical\"\n"
    );
    let config = parse_tune(&text).unwrap();
    assert_eq!(config.candidate_rv, Some(CandidateSampler::RAASP));
    assert_eq!(config.num_pert, Some(12));
    assert_eq!(config.raasp_fast, Some(true));
    assert_eq!(config.coord_system, Some(crate::CoordSystem::Spherical));

    let spec = ExperimentSpec::from_runtime(&config).unwrap();
    let opt_cfg = OptimizerConfig::from_spec(&spec.optimizer).unwrap();
    assert_eq!(
        opt_cfg.candidates.coord_system,
        crate::CoordSystem::Spherical
    );
    assert_eq!(opt_cfg.candidates.num_pert, 12);
    assert!(opt_cfg.candidates.raasp_fast);

    let roundtrip = parse_tune(&spec.to_toml().unwrap()).unwrap();
    assert_eq!(roundtrip.coord_system, Some(crate::CoordSystem::Spherical));
    assert_eq!(roundtrip.num_pert, Some(12));
    assert_eq!(roundtrip.raasp_fast, Some(true));

    let invalid = text.replace("num-pert = 12", "num-pert = 0");
    assert!(parse_tune(&invalid).is_err());
}

#[test]
fn recipe_fidelity() {
    use crate::semantics::neighbor::DistanceMetric as GeomMetric;
    let recipe = SurrogateRecipe {
        neighbors: 12,
        neighbor_rule: NeighborRule::RiskPrefix,
        epistemic_scale: 2.5,
        aleatoric_scale: 0.05,
        y_scale: 3.0,
        metric: DistanceMetric::Hyperbolic,
        local_neighbors: Some(6),
        fit: SurrogateFit::Fixed,
        fit_candidates: None,
        fit_samples: None,
        ..SurrogateRecipe::default()
    };
    let SurrogateConfig::ENN(enn) = SurrogateConfig::from_recipe(&recipe).unwrap() else {
        panic!("expected ENN surrogate config");
    };
    assert_eq!(enn.k, 12);
    assert!(enn.adapt_neighbors);
    assert!((enn.epistemic_scale - 2.5).abs() < 1.0e-12);
    assert!((enn.aleatoric_scale - 0.05).abs() < 1.0e-12);
    assert_eq!(enn.y_scale, Some(3.0));
    assert_eq!(enn.geometry, GeomMetric::Hyperbolic { local_k: 6 });

    let bad_euclid = SurrogateRecipe {
        metric: DistanceMetric::Euclidean,
        local_neighbors: Some(4),
        ..SurrogateRecipe::default()
    };
    assert!(SurrogateConfig::from_recipe(&bad_euclid).is_err());
}

#[test]
fn recipe_krig() {
    let text = "\
version = 4
experiment = \"end-to-end\"
[optimizer]
algorithm = \"bayesian-search\"
candidates = 8
arms = 2
acquisition = \"upper-confidence-bound\"
[optimizer.surrogate]
family = \"krig\"
neighbors = 12
krig-kernel = \"squared-exp\"
lengthscale = 1.25
nugget = 1.0e-5
auto-tune = true
";
    let spec = ExperimentSpec::parse(text).unwrap();
    let resolved = spec.to_toml().unwrap();
    let restored = ExperimentSpec::parse(&resolved).unwrap();
    assert_eq!(resolved, restored.to_toml().unwrap());

    let opt_cfg = OptimizerConfig::from_spec(&restored.optimizer).unwrap();
    let SurrogateConfig::Krig(krig) = opt_cfg.surrogate else {
        panic!("expected Krig surrogate config");
    };
    assert_eq!(krig.k, 12);
    assert_eq!(
        krig.kernel,
        crate::semantics::optimizer::KrigKernel::SquaredExp
    );
    assert!((krig.lengthscale - 1.25).abs() < 1.0e-12);
    assert!((krig.nugget - 1.0e-5).abs() < 1.0e-12);
    assert!(krig.auto_tune);

    let by_name = SurrogateRecipe::from_name("krig").unwrap();
    assert!(matches!(
        SurrogateConfig::from_recipe(&by_name).unwrap(),
        SurrogateConfig::Krig(_)
    ));
    assert!(matches!(
        SurrogateConfig::from_name("krig").unwrap(),
        SurrogateConfig::Krig(_)
    ));

    let bounds = ndarray::array![[-1.0, 1.0], [-1.0, 1.0]];
    let rng = crate::Prng::from_seed(77);
    let (opt, rng) = crate::presets::spec_optimizer(bounds, &restored.optimizer, 4, rng).unwrap();
    let (opt, x0, rng) = opt.ask_natural(2, rng).unwrap();
    let (opt, rng) = opt
        .tell_natural(&x0.view(), &ndarray::array![[0.5], [1.2]].view(), None, rng)
        .unwrap();
    let (opt, x1, rng) = opt.ask_natural(2, rng).unwrap();
    let (opt, rng) = opt
        .tell_natural(&x1.view(), &ndarray::array![[0.8], [1.5]].view(), None, rng)
        .unwrap();
    let (_opt, x2, _) = opt.ask_natural(2, rng).unwrap();
    assert_eq!(x2.shape(), &[2, 2]);
}

#[test]
fn recipe_coreset() {
    for tag in ["signed-coreset", "signed_coreset"] {
        let text = format!(
            "\
version = 4
experiment = \"end-to-end\"
[optimizer]
algorithm = \"bayesian-search\"
candidates = 8
arms = 2
acquisition = \"thompson\"
[optimizer.surrogate]
family = \"{tag}\"
coreset-size = 16
lambda = 0.2
lengthscale = 0.75
noise-eta = 0.02
initial-radius = 1.5
"
        );
        let spec = ExperimentSpec::parse(&text).unwrap();
        let resolved = spec.to_toml().unwrap();
        let restored = ExperimentSpec::parse(&resolved).unwrap();
        assert_eq!(resolved, restored.to_toml().unwrap());

        let opt_cfg = OptimizerConfig::from_spec(&restored.optimizer).unwrap();
        let SurrogateConfig::SignedCoreset(coreset) = opt_cfg.surrogate else {
            panic!("expected SignedCoreset surrogate config");
        };
        assert_eq!(coreset.coreset_size, 16);
        assert!((coreset.lambda - 0.2).abs() < 1.0e-12);
        assert!((coreset.lengthscale - 0.75).abs() < 1.0e-12);
        assert!((coreset.noise_eta - 0.02).abs() < 1.0e-12);
        assert!((coreset.initial_radius - 1.5).abs() < 1.0e-12);

        let by_name = SurrogateRecipe::from_name(tag).unwrap();
        assert!(matches!(
            SurrogateConfig::from_recipe(&by_name).unwrap(),
            SurrogateConfig::SignedCoreset(_)
        ));
        assert!(matches!(
            SurrogateConfig::from_name(tag).unwrap(),
            SurrogateConfig::SignedCoreset(_)
        ));
    }

    let spec = ExperimentSpec::parse(
        "\
version = 4
experiment = \"end-to-end\"
[optimizer]
algorithm = \"bayesian-search\"
candidates = 8
arms = 2
acquisition = \"upper-confidence-bound\"
[optimizer.surrogate]
family = \"signed-coreset\"
coreset-size = 12
",
    )
    .unwrap();
    let bounds = ndarray::array![[-2.0, 2.0], [-2.0, 2.0]];
    let rng = crate::Prng::from_seed(88);
    let (opt, rng) = crate::presets::spec_optimizer(bounds, &spec.optimizer, 4, rng).unwrap();
    let (opt, x0, rng) = opt.ask_natural(2, rng).unwrap();
    let (opt, rng) = opt
        .tell_natural(&x0.view(), &ndarray::array![[0.3], [0.9]].view(), None, rng)
        .unwrap();
    let (opt, x1, rng) = opt.ask_natural(2, rng).unwrap();
    let (opt, rng) = opt
        .tell_natural(&x1.view(), &ndarray::array![[1.1], [0.4]].view(), None, rng)
        .unwrap();
    let (_opt, x2, _) = opt.ask_natural(2, rng).unwrap();
    assert_eq!(x2.shape(), &[2, 2]);
}
