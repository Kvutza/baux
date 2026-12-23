use super::{InitStrategy, Strategy, select_arms, select_indices};
use crate::config::{AcquisitionConfig, lhd_only, turbo_enn, turbo_zero};
use crate::hash::Prng;
use crate::optimizer::BayesOptimizer;
use ndarray::array;

#[test]
fn test_selectbyindices() {
    let x = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let indices = vec![0, 2];
    let selected = select_indices(&x.view(), &indices);

    assert_eq!(selected.nrows(), 2);
    assert_eq!(selected[[0, 0]], 1.0);
    assert_eq!(selected[[0, 1]], 2.0);
    assert_eq!(selected[[1, 0]], 5.0);
    assert_eq!(selected[[1, 1]], 6.0);
}

#[test]
fn test_002() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(7);
    let strategy = Strategy::init(InitStrategy::Random, 4);
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_zero(), strategy, rng).unwrap();
    let (optimizer, x, rng) = optimizer.ask(2, rng).unwrap();
    assert_eq!(x.nrows(), 2);
    assert!(optimizer.init_progress().is_some());
    let y = array![[1.0], [0.5]];
    let (optimizer, _) = optimizer.tell(&x.view(), &y.view(), None, rng).unwrap();
    let (done, total) = optimizer.init_progress().unwrap();
    assert_eq!(done, 2);
    assert_eq!(total, 4);
}

#[test]
fn natural_roundtrip() {
    let bounds = array![[2.0, 4.0], [10.0, 20.0]];
    let rng = Prng::from_seed(7);
    let strategy = Strategy::init(InitStrategy::Random, 4);
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_zero(), strategy, rng).unwrap();

    let (optimizer, x, rng) = optimizer.ask_natural(2, rng).unwrap();
    assert!(
        x.rows()
            .into_iter()
            .all(|row| { (2.0..=4.0).contains(&row[0]) && (10.0..=20.0).contains(&row[1]) })
    );
    let y = array![[1.0], [0.5]];
    let (optimizer, _) = optimizer
        .tell_natural(&x.view(), &y.view(), None, rng)
        .unwrap();
    let stored = optimizer.x_obs().unwrap();
    assert_eq!(stored.shape(), x.shape());
    for (actual, expected) in stored.iter().zip(x.iter()) {
        assert!((actual - expected).abs() <= 1e-12);
    }
}

#[test]
fn test_003() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(11);
    let strategy = Strategy::hybrid(InitStrategy::LHD, 2);
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_zero(), strategy, rng).unwrap();
    let (optimizer, x0, rng) = optimizer.ask(2, rng).unwrap();
    let y0 = array![[0.1], [0.2]];
    let (optimizer, rng) = optimizer.tell(&x0.view(), &y0.view(), None, rng).unwrap();
    assert!(optimizer.init_progress().is_none());
    let (optimizer, x1, rng) = optimizer.ask(2, rng).unwrap();
    assert_eq!(x1.nrows(), 2);
    let y1 = array![[0.3], [0.4]];
    let (_optimizer, _) = optimizer.tell(&x1.view(), &y1.view(), None, rng).unwrap();
}

#[test]
fn test_004() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(13);
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, lhd_only(), Strategy::turbo(), rng).unwrap();

    let (optimizer, x, rng) = optimizer.ask(2, rng).unwrap();
    let y = array![[1.0], [1.1]];
    let (optimizer, _) = optimizer.tell(&x.view(), &y.view(), None, rng).unwrap();
    assert!(optimizer.tr_length() > 0.0);
}

#[test]
fn test_strategyinitlhdpath() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(31);
    let strategy = Strategy::init(InitStrategy::LHD, 3);
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_zero(), strategy, rng).unwrap();
    let (optimizer, x, rng) = optimizer.ask(2, rng).unwrap();
    let y = array![[0.2], [0.1]];
    let (optimizer, _) = optimizer.tell(&x.view(), &y.view(), None, rng).unwrap();
    assert_eq!(optimizer.init_progress().unwrap(), (2, 3));
}

#[test]
fn variance_stable() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(37);
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_zero(), Strategy::turbo(), rng).unwrap();
    let x = array![[0.2, 0.3]];
    let y = array![[1.0]];
    let yvar = array![[0.1]];
    let (optimizer, rng) = optimizer
        .tell(&x.view(), &y.view(), Some(&yvar.view()), rng)
        .unwrap();
    let error = optimizer.tell(&x.view(), &y.view(), None, rng).unwrap_err();
    assert!(error.to_string().contains("y_var must be provided"));
}

#[test]
fn failed_variance() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(38);
    let (optimizer, rng) =
        BayesOptimizer::new_strategy(bounds, turbo_zero(), Strategy::turbo(), rng).unwrap();
    let x = array![[0.2, 0.3]];
    let invalid_y = array![[1.0, 2.0]];
    let invalid_yvar = array![[0.1, 0.1]];

    let fork = optimizer.fork().unwrap();
    assert!(
        fork.tell(
            &x.view(),
            &invalid_y.view(),
            Some(&invalid_yvar.view()),
            rng.clone(),
        )
        .is_err()
    );
    let valid_y = array![[1.0]];
    let valid_yvar = array![[0.1]];
    let (optimizer, rng) = optimizer
        .tell(&x.view(), &valid_y.view(), Some(&valid_yvar.view()), rng)
        .unwrap();
    let error = optimizer
        .tell(&x.view(), &array![[1.0]].view(), None, rng)
        .unwrap_err();
    assert!(error.to_string().contains("y_var must be provided"));
}

#[test]
fn test_006() {
    let x_cand = array![[0.1, 0.1], [0.9, 0.9], [0.5, 0.5], [0.2, 0.8]];
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(41);

    let mut cfg_random = turbo_zero();
    cfg_random.acquisition = AcquisitionConfig::Random;
    let (opt_random, rng) =
        BayesOptimizer::new_strategy(bounds.clone(), cfg_random, Strategy::turbo(), rng).unwrap();
    let (out_random, rng) = select_arms(&opt_random, &x_cand.view(), 2, rng).unwrap();
    assert_eq!(out_random.nrows(), 2);

    let mut cfg_ucb = turbo_enn();
    cfg_ucb.acquisition = AcquisitionConfig::UCB { beta: 1.0 };
    let (opt_ucb, rng) =
        BayesOptimizer::new_strategy(bounds.clone(), cfg_ucb, Strategy::turbo(), rng).unwrap();
    let x_fit = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8], [0.8, 0.2]];
    let y_fit = array![[0.0], [1.0], [0.5], [0.4]];
    let (opt_ucb, rng) = opt_ucb
        .tell(&x_fit.view(), &y_fit.view(), None, rng)
        .unwrap();
    let (out_ucb, rng) = select_arms(&opt_ucb, &x_cand.view(), 2, rng).unwrap();
    assert_eq!(out_ucb.nrows(), 2);

    let mut cfg_ts = turbo_enn();
    cfg_ts.acquisition = AcquisitionConfig::Thompson;
    let (opt_ts, rng) =
        BayesOptimizer::new_strategy(bounds.clone(), cfg_ts, Strategy::turbo(), rng).unwrap();
    let (opt_ts, rng) = opt_ts
        .tell(&x_fit.view(), &y_fit.view(), None, rng)
        .unwrap();
    let (out_ts, rng) = select_arms(&opt_ts, &x_cand.view(), 2, rng).unwrap();
    assert_eq!(out_ts.nrows(), 2);

    let mut cfg_pareto = turbo_enn();
    cfg_pareto.acquisition = AcquisitionConfig::Pareto;
    let (opt_pareto, rng) =
        BayesOptimizer::new_strategy(bounds, cfg_pareto, Strategy::turbo(), rng).unwrap();
    let (opt_pareto, rng) = opt_pareto
        .tell(&x_fit.view(), &y_fit.view(), None, rng)
        .unwrap();
    let (out_pareto, _) = select_arms(&opt_pareto, &x_cand.view(), 2, rng).unwrap();
    assert_eq!(out_pareto.nrows(), 2);
}

#[test]
fn fork_isolation() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(101);
    let strategy = Strategy::hybrid(InitStrategy::Random, 4);
    let (opt, rng) = BayesOptimizer::new_strategy(bounds, turbo_zero(), strategy, rng).unwrap();

    let fork_a = opt.fork().unwrap();
    let fork_b = opt.fork().unwrap();

    let (fork_a, x_a, rng) = fork_a.ask(2, rng).unwrap();
    let y_a = array![[0.5], [0.6]];
    let (fork_a, _) = fork_a.tell(&x_a.view(), &y_a.view(), None, rng).unwrap();

    assert_eq!(fork_a.obs_count(), 2);
    assert_eq!(fork_b.obs_count(), 0);
    assert_eq!(opt.obs_count(), 0);

    assert_eq!(fork_a.init_progress().unwrap(), (2, 4));
    assert_eq!(fork_b.init_progress().unwrap(), (0, 4));
    assert_eq!(opt.init_progress().unwrap(), (0, 4));
}

#[test]
fn restart_isolation() {
    let bounds = array![[0.0, 10.0], [0.0, 10.0]];
    let rng = Prng::from_seed(42);
    let (strategy, rng) = Strategy::experimental(2, 2, 2, rng).unwrap();
    let (opt, rng) = BayesOptimizer::new_strategy(bounds, turbo_zero(), strategy, rng).unwrap();

    let (opt, x, rng) = opt.ask_natural(2, rng).unwrap();
    let y = array![[1.0], [2.0]];
    let (opt, rng) = opt.tell_natural(&x.view(), &y.view(), None, rng).unwrap();

    let center = array![5.0, 5.0];
    let (opt, ids, _) = opt.restart_natural(0, &center.view(), rng).unwrap();
    assert!(ids.is_empty());

    let fork = opt.fork().unwrap();
    assert_eq!(fork.obs_count(), opt.obs_count());
}
