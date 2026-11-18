use ndarray::{Array2, array, s};

use baux::hash::{Prng, prng};
use baux::optimizer::{
    BayesOptimizer, MultiTrustRegionConfig, MultiTrustRegionState, SharingPolicy, Strategy,
    TrustRegionState,
};
use baux::trust_region::TRLengthConfig;

fn optimizer(bounds: Array2<f64>, rng: Prng) -> (BayesOptimizer, Prng) {
    let (strategy, rng) = Strategy::experimental(bounds.nrows(), 2, 0, rng).unwrap();
    BayesOptimizer::new_strategy(bounds, baux::turbo_zero(), strategy, rng).unwrap()
}

#[path = "provenance/overlap.rs"]
mod overlap;

#[test]
fn cancelled_evaluations() {
    let rng = prng(53);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, _x, rng) = opt.ask(3, rng).unwrap();
    let ids = opt.pending_ids().unwrap();
    let (opt, rng) = opt
        .complete_ids(&ids[2..], &array![[1.0]].view(), None, rng)
        .unwrap();
    assert!(
        opt.clone()
            .cancel_ids(&[ids[0], ids[0]], rng.clone())
            .is_err()
    );
    assert_eq!(opt.pending_ids().unwrap(), ids[..2]);
    let (opt, rng) = opt.cancel_ids(&ids[..2], rng).unwrap();
    assert!(opt.pending_ids().is_none());
    assert_eq!(opt.obs_count(), 1);
    if let TrustRegionState::Multi { state, .. } = opt.trust_region() {
        assert_eq!(state.trial_counts().iter().sum::<u64>(), 1);
    }
    assert!(opt.ask(1, rng).is_ok());
}

#[test]
fn cancelled_warmup() {
    let rng = prng(59);
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let (strategy, rng) = Strategy::experimental(bounds.nrows(), 2, 1, rng).unwrap();
    let (opt, rng) =
        BayesOptimizer::new_strategy(bounds, baux::turbo_zero(), strategy, rng).unwrap();
    let (opt, _x, rng) = opt.ask(1, rng).unwrap();
    let first = opt.pending_ids().unwrap();
    let (opt, rng) = opt.cancel_ids(&first, rng).unwrap();
    assert_eq!(opt.obs_count(), 0);
    let (opt, _x, rng) = opt.ask(1, rng).unwrap();
    let second = opt.pending_ids().unwrap();
    assert_ne!(first, second);
    let (opt, rng) = opt
        .complete_ids(&second, &array![[1.0]].view(), None, rng)
        .unwrap();
    assert!(opt.ask(1, rng).is_ok());
}

#[test]
fn natural_roundtrip() {
    let rng = prng(19);
    let (opt, rng) = optimizer(array![[-2.7, 3.1], [100.1, 101.3]], rng);
    let (opt, x, rng) = opt.ask_natural(2, rng).unwrap();
    let (opt, _rng) = opt
        .tell_natural(&x.view(), &array![[1.0], [2.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.obs_count(), 2);
}

#[test]
fn natural_overlap() {
    let rng = prng(79);
    let (opt, rng) = optimizer(array![[-2.7, 3.1], [100.1, 101.3]], rng);
    let (opt, x, rng) = opt.ask_natural(2, rng).unwrap();
    let first_ids = opt.pending_ids().unwrap();
    let (opt, rng) = opt
        .complete_ids(&first_ids[..1], &array![[1.0]].view(), None, rng)
        .unwrap();
    let (opt, _x, rng) = opt.ask_natural(1, rng).unwrap();
    let (opt, _rng) = opt
        .complete_ids(&first_ids[1..], &array![[2.0]].view(), None, rng)
        .unwrap();
    let observed = opt.x_obs().unwrap();
    for dimension in 0..2 {
        assert!((observed[[1, dimension]] - x[[1, dimension]]).abs() < 1e-12);
    }
}

#[test]
fn modeled_completion() {
    let rng = prng(19);
    let (opt, rng) = baux::optimizer_factory::region_configured(
        array![[0.0, 1.0], [0.0, 1.0]],
        1,
        0,
        2,
        rng,
        None,
    )
    .unwrap();
    let (opt, rng) = opt
        .import_variance(
            &array![[0.2, 0.2], [0.8, 0.8]].view(),
            &array![[1.0], [2.0]].view(),
            None,
            rng,
        )
        .unwrap();
    let (opt, x, rng) = opt.ask_natural(2, rng).unwrap();
    let y = array![[3.0], [4.0]];
    assert!(
        opt.clone()
            .tell_natural(&x.slice(s![..;-1, ..]), &y.view(), None, rng.clone())
            .is_err()
    );
    assert_eq!(opt.obs_count(), 2);
    let (opt, rng) = opt.tell_natural(&x.view(), &y.view(), None, rng).unwrap();
    assert_eq!(opt.obs_count(), 4);
    assert!(opt.ask_natural(1, rng).is_ok());
}

#[test]
fn imported_observations() {
    let rng = prng(7);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, rng) = opt
        .import_variance(&array![[0.5, 0.5]].view(), &array![[1.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.obs_count(), 1);
    if let TrustRegionState::Multi { state, pending } = opt.trust_region() {
        assert_eq!(state.trial_counts(), vec![0, 0]);
        assert_eq!(state.fail_counts, vec![0, 0]);
        assert_eq!(state.succ_counts, vec![0, 0]);
        assert!(pending.is_none());
    } else {
        panic!("expected multi-region state");
    }
    assert!(opt.ask(2, rng).is_ok());
}

#[test]
fn explicit_import() {
    let rng = prng(7);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, x, rng) = opt.ask(2, rng).unwrap();
    let (opt, rng) = opt
        .import_variance(&array![[0.5, 0.5]].view(), &array![[1.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.obs_count(), 1);
    let (opt, rng) = opt
        .tell(&x.view(), &array![[2.0], [3.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.obs_count(), 3);
    let duplicate = opt
        .clone()
        .tell(&x.view(), &array![[2.0], [3.0]].view(), None, rng);
    assert!(
        duplicate
            .unwrap_err()
            .to_string()
            .contains("explicit import")
    );
    assert_eq!(opt.obs_count(), 3);
}

#[test]
fn invalid_observations() {
    let rng = prng(7);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, x, rng) = opt.ask(2, rng).unwrap();
    let y = array![[1.0], [2.0]];
    assert!(
        opt.clone()
            .import_variance(
                &array![[0.5, 0.5]].view(),
                &array![[1.0, f64::NAN]].view(),
                None,
                rng.clone(),
            )
            .unwrap_err()
            .to_string()
            .contains("finite")
    );
    assert_eq!(opt.obs_count(), 0);
    for variance in [
        array![[0.1]],
        array![[-0.1], [0.1]],
        array![[f64::NAN], [0.1]],
    ] {
        assert!(
            opt.clone()
                .tell_variance(&x.view(), &y.view(), Some(&variance.view()), rng.clone())
                .is_err()
        );
        assert_eq!(opt.obs_count(), 0);
    }
    assert!(
        opt.clone()
            .tell(
                &x.view(),
                &array![[f64::NAN], [2.0]].view(),
                None,
                rng.clone()
            )
            .is_err()
    );
    let (opt, _rng) = opt.tell(&x.view(), &y.view(), None, rng).unwrap();
    assert_eq!(opt.obs_count(), 2);
}

#[test]
fn stale_generation() {
    let rng = prng(7);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, x, rng) = opt.ask(2, rng).unwrap();
    let opt = opt
        .map_regions(|regions| match regions {
            TrustRegionState::Multi { state, pending } => {
                let state = state
                    .restart_region(0, &array![0.5, 0.5].view())
                    .map_err(|e| baux::ENNError::InvalidParameter(e.to_string()))?;
                Ok(TrustRegionState::Multi { state, pending })
            }
            other => Ok(other),
        })
        .unwrap();
    let error = opt
        .clone()
        .tell(&x.view(), &array![[1.0], [2.0]].view(), None, rng)
        .unwrap_err();
    assert!(error.to_string().contains("stale region"));
    assert_eq!(opt.obs_count(), 0);
    assert!(matches!(
        opt.trust_region(),
        TrustRegionState::Multi {
            pending: Some(_),
            ..
        }
    ));
}

#[test]
fn abandon_restart() {
    let rng = prng(89);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, x, rng) = opt.ask(3, rng).unwrap();
    let ids = opt.pending_ids().unwrap();
    let (opt, rng) = opt
        .complete_ids(&ids[..1], &array![[1.0]].view(), None, rng)
        .unwrap();
    let old_generation = match opt.trust_region() {
        TrustRegionState::Multi { state, .. } => state.generation(0).unwrap(),
        _ => panic!("expected multi-region state"),
    };
    let (opt, abandoned, rng) = opt
        .restart_region(0, &array![0.4, 0.4].view(), rng)
        .unwrap();
    assert_eq!(abandoned, ids[1..2]);
    assert_eq!(opt.pending_ids().unwrap(), ids[2..]);
    assert!(
        opt.clone()
            .complete_ids(&abandoned, &array![[2.0]].view(), None, rng.clone())
            .is_err()
    );
    if let TrustRegionState::Multi { state, .. } = opt.trust_region() {
        assert_eq!(state.generation(0), Some(old_generation + 1));
        assert_eq!(state.trial_counts()[0], 0);
    }
    let (opt, rng) = opt
        .import_variance(&x.slice(s![1..2, ..]), &array![[2.0]].view(), None, rng)
        .unwrap();
    if let TrustRegionState::Multi { state, .. } = opt.trust_region() {
        assert_eq!(state.trial_counts()[0], 0);
    }
    let (opt, _rng) = opt
        .complete_ids(&ids[2..], &array![[3.0]].view(), None, rng)
        .unwrap();
    assert!(opt.pending_ids().is_none());
}
