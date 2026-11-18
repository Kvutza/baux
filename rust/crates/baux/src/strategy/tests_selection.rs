use super::{
    CandidateSegment, InitStrategy, InitStrategyState, Strategy, TurboStrategyState, ask_init,
    ask_turbo, pareto_segments, random_segments, select_indices, select_segment, tell_common,
    tell_turbo, thompson_segments, ucb_segments,
};
use crate::config::{AcquisitionConfig, turbo_enn, turbo_zero};
use crate::hash::Prng;
use crate::optimizer::BayesOptimizer;
use ndarray::array;

#[test]
fn test_001() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(77);
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_zero(), Strategy::turbo(), rng).unwrap();

    let init_state = InitStrategyState::new(InitStrategy::Random, 3);
    let (optimizer, x_init, rng) = ask_init(&init_state, optimizer, 2, rng).unwrap();
    assert_eq!(x_init.nrows(), 2);

    let init_state_h = InitStrategyState::new(InitStrategy::LHD, 3);
    let (optimizer, x_init_h, rng) = ask_init(&init_state_h, optimizer, 2, rng).unwrap();
    assert_eq!(x_init_h.nrows(), 2);

    let y_init = array![[0.1], [0.2]];
    let (optimizer, rng) =
        tell_common(optimizer, &x_init_h.view(), &y_init.view(), None, rng).unwrap();
    assert_eq!(optimizer.obs_count(), 2);

    let (optimizer, x_turbo, rng) = ask_turbo(optimizer, 2, rng).unwrap();
    assert_eq!(x_turbo.nrows(), 2);
    let y_turbo = array![[0.3], [0.4]];
    let (_optimizer, _) =
        tell_turbo(optimizer, &x_turbo.view(), &y_turbo.view(), None, rng).unwrap();
}

#[test]
fn test_002() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(42);

    let mut cfg = turbo_enn();
    cfg.acquisition = AcquisitionConfig::Thompson;
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, cfg, Strategy::turbo(), rng).unwrap();

    let x_fit = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8], [0.8, 0.2], [0.5, 0.5]];
    let y_fit = array![[0.0], [1.0], [0.5], [0.4], [0.6]];
    let (optimizer, rng) = optimizer
        .tell(&x_fit.view(), &y_fit.view(), None, rng)
        .unwrap();

    let tel_after_tell = optimizer.telemetry();
    assert_eq!(tel_after_tell.dt_fit, 0.0);

    let (optimizer, _candidates, rng) = optimizer.ask(2, rng).unwrap();
    let tel_after_ask = optimizer.telemetry();
    assert_eq!(tel_after_ask.dt_sel, 0.0);
    assert!(tel_after_ask.num_candidates > 0);

    let rng2 = Prng::from_seed(42);
    let mut cfg2 = turbo_enn();
    cfg2.acquisition = AcquisitionConfig::Thompson;
    let (optimizer2, rng2) = BayesOptimizer::new_strategy(
        array![[0.0, 1.0], [0.0, 1.0]],
        cfg2,
        Strategy::turbo(),
        rng2,
    )
    .unwrap();
    let (optimizer2, rng2) = optimizer2
        .tell(&x_fit.view(), &y_fit.view(), None, rng2)
        .unwrap();

    let (_optimizer, _candidates1, _) = optimizer.ask(2, rng).unwrap();
    let (_optimizer2, _candidates2, _) = optimizer2.ask(2, rng2).unwrap();
}

#[test]
fn test_003() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(123);

    let strategy = Strategy::hybrid(InitStrategy::Random, 4);
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_zero(), strategy, rng).unwrap();

    let (optimizer, x1, rng) = optimizer.ask(2, rng).unwrap();
    assert_eq!(x1.nrows(), 2);

    let y1 = array![[0.1], [0.2]];
    let (optimizer, rng) = optimizer.tell(&x1.view(), &y1.view(), None, rng).unwrap();

    let progress = optimizer.init_progress();
    assert!(progress.is_some(), "Should be in init phase");
    let (done, total) = progress.unwrap();
    assert_eq!(done, 2);
    assert_eq!(total, 4);

    let (optimizer, x2, rng) = optimizer.ask(2, rng).unwrap();
    let y2 = array![[0.3], [0.4]];
    let (optimizer, rng) = optimizer.tell(&x2.view(), &y2.view(), None, rng).unwrap();

    assert!(
        optimizer.init_progress().is_none(),
        "Should have exited init phase"
    );

    let (_optimizer, x3, _) = optimizer.ask(2, rng).unwrap();
    assert_eq!(x3.nrows(), 2);
}

#[test]
fn failed_state() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(124);
    let strategy = Strategy::hybrid(InitStrategy::LHD, 3);
    let (opt, rng) = BayesOptimizer::new_strategy(bounds, turbo_enn(), strategy, rng).unwrap();

    let (opt, x, rng) = opt.ask(1, rng).unwrap();
    let (opt, rng) = opt
        .tell(&x.view(), &array![[0.1, 0.2]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.init_progress(), Some((1, 3)));
    assert_eq!(opt.obs_count(), 1);

    let (opt, x, rng) = opt.ask(1, rng).unwrap();
    let fork = opt.fork().unwrap();
    assert!(
        fork.tell(&x.view(), &array![[0.3]].view(), None, rng)
            .is_err()
    );
    // Root optimizer is isolated from the failed fork
    assert_eq!(opt.init_progress(), Some((1, 3)));
    assert_eq!(opt.obs_count(), 1);
}

#[test]
fn test_005() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(99);

    let mut cfg = turbo_enn();
    cfg.acquisition = AcquisitionConfig::UCB { beta: 1.0 };
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, cfg, Strategy::turbo(), rng).unwrap();

    let tel0 = optimizer.telemetry();
    assert_eq!(tel0.dt_fit, 0.0);
    assert_eq!(tel0.dt_sel, 0.0);

    let x_fit = array![[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]];
    let y_fit = array![[0.0], [1.0], [0.5]];
    let (optimizer, rng) = optimizer
        .tell(&x_fit.view(), &y_fit.view(), None, rng)
        .unwrap();

    let tel1 = optimizer.telemetry();
    assert_eq!(tel1.dt_fit, 0.0);

    let (optimizer, _candidates, _) = optimizer.ask(2, rng).unwrap();

    let tel2 = optimizer.telemetry();
    assert_eq!(tel2.dt_sel, 0.0);
    assert!(tel2.num_candidates > 0);
}

#[test]
fn turbo_paths() {
    let _: TurboStrategyState = TurboStrategyState;

    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(200);
    let (opt_no_sur, rng) =
        BayesOptimizer::new_strategy(bounds.clone(), turbo_zero(), Strategy::turbo(), rng).unwrap();
    let x = array![[0.2, 0.3]];
    let y = array![[0.1]];
    let (_opt_no_sur, rng) = tell_common(opt_no_sur, &x.view(), &y.view(), None, rng).unwrap();

    let (opt_enn, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_enn(), Strategy::turbo(), rng).unwrap();
    let x2 = array![[0.0, 0.0], [1.0, 1.0]];
    let y2 = array![[0.0], [1.0]];
    let (opt_enn, _) = tell_common(opt_enn, &x2.view(), &y2.view(), None, rng).unwrap();
    assert_eq!(opt_enn.telemetry().dt_fit, 0.0);
    assert_eq!(opt_enn.obs_count(), 2);
}

#[test]
fn tr_trip() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(203);
    let (strategy, rng) = Strategy::experimental(2, 3, 2, rng).unwrap();
    let (opt, rng) = BayesOptimizer::new_strategy(bounds, turbo_zero(), strategy, rng).unwrap();

    let (opt, x_init, rng) = opt.ask(2, rng).unwrap();
    assert_eq!(x_init.nrows(), 2);
    let y_init = array![[0.0], [1.0]];
    let (opt, rng) = opt.tell(&x_init.view(), &y_init.view(), None, rng).unwrap();
    assert!(opt.init_progress().is_none());

    let (opt, x_next, rng) = opt.ask(2, rng).unwrap();
    assert_eq!(x_next.nrows(), 2);

    let y_next = array![[1.5], [2.0]];
    let (opt, _) = opt.tell(&x_next.view(), &y_next.view(), None, rng).unwrap();
    assert!(opt.telemetry().num_candidates > 0);
}

#[test]
fn ask_pool() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(201);
    let mut config = turbo_enn();
    let num_candidates = 37usize;
    config.candidates.num_candidates_factor = 1.0;
    config.candidates.num_candidates_per_arm = Some(num_candidates);
    let num_arms = 2usize;
    let expected_pool = config.candidates.num_candidates(2, num_arms);
    let (opt, rng) = BayesOptimizer::new_strategy(bounds, config, Strategy::turbo(), rng).unwrap();
    let xf = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8]];
    let yf = array![[0.0], [1.0], [0.5]];
    let (opt, rng) = opt.tell(&xf.view(), &yf.view(), None, rng).unwrap();
    let (opt, _arms, _) = opt.ask(num_arms, rng).unwrap();
    assert_eq!(
        opt.telemetry().num_candidates,
        expected_pool,
        "ask must score the full configured RAASP pool (no silent cap)"
    );
    assert!(
        expected_pool >= num_candidates * num_arms,
        "pool size must honor per-arm setting (got {expected_pool}, want at least {})",
        num_candidates * num_arms
    );
}

#[test]
fn select_smoke() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(202);
    let x_cand = array![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]];
    let seg = [CandidateSegment {
        start: 0,
        end: x_cand.nrows(),
        arms: 2,
        region: 0,
    }];

    let (idx_r, rng) = random_segments(&seg, rng).unwrap();
    assert_eq!(select_indices(&x_cand.view(), &idx_r).nrows(), 2);

    let (opt, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_enn(), Strategy::turbo(), rng).unwrap();
    let xf = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8]];
    let yf = array![[0.0], [1.0], [0.5]];
    let (opt, rng) = opt.tell(&xf.view(), &yf.view(), None, rng).unwrap();
    let sur = opt.surrogate().expect("enn surrogate");

    let (idx_ts, rng) = thompson_segments(&opt, sur, &x_cand.view(), &seg, rng).unwrap();
    assert_eq!(select_indices(&x_cand.view(), &idx_ts).nrows(), 2);

    let (idx_ucb, rng) = ucb_segments(&opt, sur, &x_cand.view(), &seg, 1.0, rng).unwrap();
    assert_eq!(select_indices(&x_cand.view(), &idx_ucb).nrows(), 2);

    let (idx_pf, _) = pareto_segments(sur, &x_cand.view(), &seg, rng).unwrap();
    assert_eq!(select_indices(&x_cand.view(), &idx_pf).nrows(), 2);
}

#[test]
fn segmented_acquisition() {
    let candidates = array![
        [0.1, 0.2],
        [0.3, 0.4],
        [0.5, 0.6],
        [0.7, 0.8],
        [0.9, 0.1],
        [0.2, 0.9]
    ];
    let segments = [
        CandidateSegment {
            start: 0,
            end: 3,
            arms: 1,
            region: 0,
        },
        CandidateSegment {
            start: 3,
            end: 6,
            arms: 2,
            region: 1,
        },
    ];
    let fit_x = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8]];
    let fit_y = array![[0.0], [1.0], [0.5]];
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let acquisitions = [
        AcquisitionConfig::Random,
        AcquisitionConfig::Thompson,
        AcquisitionConfig::UCB { beta: 1.0 },
        AcquisitionConfig::Pareto,
    ];

    for (seed, acquisition) in acquisitions.into_iter().enumerate() {
        let rng = Prng::from_seed(seed as u64 + 500);
        let mut config = turbo_enn();
        config.acquisition = acquisition;
        let (optimizer, rng) =
            BayesOptimizer::new_strategy(bounds.clone(), config, Strategy::turbo(), rng).unwrap();
        let (optimizer, rng) = optimizer
            .tell(&fit_x.view(), &fit_y.view(), None, rng)
            .unwrap();
        let (selected, _) = select_segment(&optimizer, &candidates.view(), &segments, rng).unwrap();
        assert_eq!(selected.len(), 3);
        assert!(selected[0] < 3);
        assert!(selected[1..].iter().all(|index| *index >= 3));
    }
}

#[test]
fn fork_isolation() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(777);
    let (opt, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_zero(), Strategy::turbo(), rng).unwrap();

    let fork_a = opt.fork().unwrap();
    let fork_b = opt.fork().unwrap();

    let (fork_a, x_a, rng) = fork_a.ask(2, rng).unwrap();
    let y_a = array![[1.0], [2.0]];
    let (fork_a, rng) = fork_a.tell(&x_a.view(), &y_a.view(), None, rng).unwrap();

    let (fork_b, x_b, rng) = fork_b.ask(2, rng).unwrap();
    let y_b = array![[3.0], [4.0]];
    let (fork_b, _) = fork_b.tell(&x_b.view(), &y_b.view(), None, rng).unwrap();

    assert_eq!(fork_a.obs_count(), 2);
    assert_eq!(fork_b.obs_count(), 2);
    assert_eq!(opt.obs_count(), 0);
}

#[test]
fn delayed_modes() {
    use crate::candidates::{CandidateSampler, CoordSystem};
    use crate::optimizer::{AllocationPolicy, MultiTrustRegionConfig, RestartMemoryPolicy};
    use crate::trust_region::{MorboTRSettings, Rescalarize, TRLengthConfig, TrustRegionConfig};
    use ndarray::Array2;

    // 1. High-D sparse RAASP (D=64, num_pert=4, C=128) + Thompson & UCB
    let d = 64usize;
    let bounds = Array2::from_shape_fn((d, 2), |(_, c)| if c == 0 { 0.0 } else { 1.0 });
    for sampler in [
        CandidateSampler::RAASP,
        CandidateSampler::Sobol,
        CandidateSampler::Uniform,
    ] {
        let rng = Prng::from_seed(901);
        let mut cfg = turbo_enn();
        cfg.candidates.candidate_rv = sampler;
        cfg.candidates.num_pert = 4;
        cfg.candidates.min_candidates = 128;
        cfg.candidates.max_candidates = Some(128);
        cfg.acquisition = AcquisitionConfig::UCB { beta: 1.0 };
        let (opt, rng) = BayesOptimizer::new_strategy(
            bounds.clone(),
            cfg,
            Strategy::hybrid(InitStrategy::LHD, 6),
            rng,
        )
        .unwrap();
        let (opt, x0, rng) = opt.ask(6, rng).unwrap();
        let y0 = Array2::from_shape_fn((6, 1), |(i, _)| -(i as f64));
        let (opt, rng) = opt.tell(&x0.view(), &y0.view(), None, rng).unwrap();
        let fork = opt.fork().unwrap();
        assert!(opt.shares_storage(&fork));
        let (opt, arms, _) = opt.ask(3, rng).unwrap();
        assert_eq!(arms.shape(), &[3, d]);
        assert_eq!(opt.telemetry().num_candidates, 128);
        assert!(arms.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }

    // 2. MORBO with SobolMasked DelayedPool + Rescalarize::OnPropose
    let rng = Prng::from_seed(902);
    let mut mcfg = turbo_enn();
    mcfg.candidates.candidate_rv = CandidateSampler::Sobol;
    mcfg.candidates.num_pert = 3;
    mcfg.candidates.min_candidates = 64;
    mcfg.candidates.max_candidates = Some(64);
    mcfg.acquisition = AcquisitionConfig::Thompson;
    mcfg.trust_region = TrustRegionConfig::Morbo(MorboTRSettings {
        num_metrics: 2,
        alpha: 0.05,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnPropose,
        noise_aware: false,
    });
    let (morbo, rng) = BayesOptimizer::new_strategy(
        Array2::from_shape_fn((16, 2), |(_, c)| if c == 0 { 0.0 } else { 1.0 }),
        mcfg,
        Strategy::hybrid(InitStrategy::LHD, 6),
        rng,
    )
    .unwrap();
    let (morbo, mx0, rng) = morbo.ask(6, rng).unwrap();
    let my0 = Array2::from_shape_fn((6, 2), |(i, m)| -((i + m) as f64));
    let (morbo, rng) = morbo.tell(&mx0.view(), &my0.view(), None, rng).unwrap();
    let (morbo, marms, _) = morbo.ask(2, rng).unwrap();
    assert_eq!(marms.shape(), &[2, 16]);
    assert_eq!(morbo.telemetry().num_candidates, 64);

    // 3. MultiTrustRegion (regions = 12 > 8) + JointAcquisition + RetainRelevant +
    //    Spherical + tied_dims
    let rng = Prng::from_seed(903);
    let mut multi_tr = MultiTrustRegionConfig::new(12, Default::default());
    multi_tr.allocation_policy = AllocationPolicy::JointAcquisition;
    multi_tr.restart_memory_policy = RestartMemoryPolicy::RetainRelevant;
    let (state, rng) = crate::optimizer::StrategyState::configured(8, multi_tr, 4, rng).unwrap();
    let mut jcfg = turbo_enn();
    jcfg.candidates.coord_system = CoordSystem::Spherical;
    jcfg.candidates.tied_dims = vec![vec![0, 1], vec![2, 3]];
    jcfg.candidates.min_candidates = 32;
    jcfg.candidates.max_candidates = Some(32);
    let (jopt, rng) = BayesOptimizer::new_strategy(
        Array2::from_shape_fn((8, 2), |(_, c)| if c == 0 { 0.0 } else { 1.0 }),
        jcfg,
        Strategy::Experimental(state),
        rng,
    )
    .unwrap();
    let (jopt, jx0, rng) = jopt.ask(4, rng).unwrap();
    let jy0 = array![[0.1], [0.5], [0.9], [0.3]];
    let (jopt, rng) = jopt.tell(&jx0.view(), &jy0.view(), None, rng).unwrap();
    let (jopt, jarms, _) = jopt.ask(2, rng).unwrap();
    assert_eq!(jarms.shape(), &[2, 8]);
    assert_eq!(jopt.telemetry().num_candidates, 12 * 32);
}
