use super::*;

#[test]
fn automatic_restart() {
    use baux::optimizer::{InitStrategyState, StrategyState};

    let rng = prng(97);
    let mut config = MultiTrustRegionConfig::new(1, TRLengthConfig::new(0.8, 0.5, 1.6));
    config.fail_tolerance = 1;
    let (state, rng) = MultiTrustRegionState::new(1, config, None, rng).unwrap();
    let strategy = Strategy::Experimental(StrategyState {
        init: InitStrategyState::new(baux::InitStrategy::LHD, 0),
        multi_tr: state,
        in_init: false,
        pending_proposal: None,
    });
    let (mut opt, mut rng) =
        BayesOptimizer::new_strategy(array![[0.0, 1.0]], baux::turbo_enn(), strategy, rng).unwrap();
    for reward in [10.0, 0.0] {
        let (opt_next, _x, next_rng) = opt.ask(1, rng).unwrap();
        opt = opt_next;
        rng = next_rng;
        let ids = opt.pending_ids().unwrap();
        let (opt_next, next_rng) = opt
            .complete_ids(&ids, &array![[reward]].view(), None, rng)
            .unwrap();
        opt = opt_next;
        rng = next_rng;
    }
    let TrustRegionState::Multi { state, .. } = opt.trust_region() else {
        panic!("expected multi-region state");
    };
    assert_eq!(state.generation(0), Some(1));
    assert!(state.active_mask[0]);
    assert_eq!(state.trial_counts()[0], 0);
    assert!(state.centers[[0, 0]].is_finite());
    assert_eq!(opt.model_counts(), Some(vec![0]));
    assert!(opt.ask(1, rng).is_ok());
}

#[test]
fn automatic_retention() {
    use baux::optimizer::{InitStrategyState, RestartMemoryPolicy, StrategyState};

    let rng = prng(101);
    let mut config = MultiTrustRegionConfig::new(1, TRLengthConfig::new(0.8, 0.5, 1.6));
    config.fail_tolerance = 1;
    config.restart_memory_policy = RestartMemoryPolicy::RetainRelevant;
    let (state, rng) = MultiTrustRegionState::new(1, config, None, rng).unwrap();
    let strategy = Strategy::Experimental(StrategyState {
        init: InitStrategyState::new(baux::InitStrategy::LHD, 0),
        multi_tr: state,
        in_init: false,
        pending_proposal: None,
    });
    let (mut opt, mut rng) =
        BayesOptimizer::new_strategy(array![[0.0, 1.0]], baux::turbo_enn(), strategy, rng).unwrap();
    for reward in [10.0, 0.0] {
        let (opt_next, _x, next_rng) = opt.ask(1, rng).unwrap();
        opt = opt_next;
        rng = next_rng;
        let ids = opt.pending_ids().unwrap();
        let (opt_next, next_rng) = opt
            .complete_ids(&ids, &array![[reward]].view(), None, rng)
            .unwrap();
        opt = opt_next;
        rng = next_rng;
    }
    assert_eq!(opt.model_counts(), Some(vec![2]));
    assert!(
        matches!(opt.trust_region(), TrustRegionState::Multi { state, .. } if state.generation(0) == Some(1))
    );
}

#[test]
fn restartfailure() {
    use baux::config::{OptimizerConfig, SurrogateConfig};
    use baux::error::ENNError;
    use baux::optimizer::{AllocationPolicy, RegionalModelFactory, StrategyState};
    use baux::surrogate::{BoxedSurrogate, ENNSurrogate, ENNSurrogateConfig};

    let rng = prng(103);
    let mut config = MultiTrustRegionConfig::new(2, TRLengthConfig::new(0.8, 0.5, 1.6));
    config.allocation_policy = AllocationPolicy::LeastTrials;
    config.fail_tolerance = 1;
    let (state, rng) = StrategyState::configured(1, config, 0, rng).unwrap();
    let strategy = Strategy::Experimental(state);
    let model_config = ENNSurrogateConfig::default();
    let local_config = model_config.clone();
    let factory: RegionalModelFactory = Box::new(move |_, generation| {
        if generation > 0 {
            return Err(ENNError::InvalidParameter("restart factory failed".into()));
        }
        Ok(Box::new(ENNSurrogate::new(local_config.clone())) as BoxedSurrogate)
    });
    let (opt, rng) = BayesOptimizer::new_regional(
        array![[0.0, 1.0]],
        OptimizerConfig {
            surrogate: SurrogateConfig::None,
            ..Default::default()
        },
        strategy,
        Box::new(ENNSurrogate::new(model_config)),
        factory,
        rng,
    )
    .unwrap();
    let (opt, _x, rng) = opt.ask(2, rng).unwrap();
    let first = opt.pending_ids().unwrap();
    let (opt, rng) = opt
        .complete_ids(&first[..1], &array![[10.0]].view(), None, rng)
        .unwrap();
    let (opt, _x, rng) = opt.ask(1, rng).unwrap();
    let second = *opt.pending_ids().unwrap().last().unwrap();
    let (opt, rng) = opt
        .complete_ids(&[second], &array![[0.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.pending_ids(), Some(first[1..].to_vec()));
    assert!(
        opt.clone()
            .ask(1, rng.clone())
            .unwrap_err()
            .to_string()
            .contains("restart factory failed")
    );
    assert!(opt.ingestion_failure().is_none());
    assert!(
        opt.ask(1, rng)
            .unwrap_err()
            .to_string()
            .contains("restart factory failed")
    );
}

#[test]
fn pending_overwrite() {
    let rng = prng(7);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, proposal, rng) = opt.ask(2, rng).unwrap();
    assert_eq!(proposal.shape(), &[2, 2]);
    let error = opt.clone().ask(1, rng.clone()).unwrap_err().to_string();
    assert!(error.contains("all regional slots have outstanding evaluations"));
    let (opt, rng) = opt
        .tell(&proposal.view(), &array![[1.0], [2.0]].view(), None, rng)
        .unwrap();
    assert!(opt.ask(1, rng).is_ok());
}

#[test]
fn overlapping_asks() {
    let rng = prng(71);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, _x, rng) = opt.ask(2, rng).unwrap();
    let first = opt.pending_ids().unwrap();
    let (opt, rng) = opt
        .complete_ids(&first[..1], &array![[1.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.pending_ids().unwrap(), first[1..]);
    let (opt, _x, rng) = opt.ask(1, rng).unwrap();
    let pending = opt.pending_ids().unwrap();
    assert_eq!(pending.len(), 2);
    let ordered_error = opt
        .clone()
        .tell(
            &array![[0.5, 0.5]].view(),
            &array![[8.0]].view(),
            None,
            rng.clone(),
        )
        .unwrap_err();
    assert!(
        ordered_error
            .to_string()
            .contains("completion by evaluation ID")
    );
    assert_eq!(pending[0], first[1]);
    assert_ne!(pending[1], first[0]);
    assert_ne!(pending[1], first[1]);
    let (opt, rng) = opt
        .complete_ids(&pending[1..], &array![[2.0]].view(), None, rng)
        .unwrap();
    if let TrustRegionState::Multi { state, .. } = opt.trust_region() {
        assert_eq!(state.trial_counts(), vec![2, 0]);
    } else {
        panic!("expected multi-region state");
    }
    let (opt, _x, rng) = opt.ask(1, rng).unwrap();
    let pending = opt.pending_ids().unwrap();
    assert_eq!(pending.len(), 2);
    let (opt, rng) = opt
        .complete_ids(&pending[1..], &array![[4.0]].view(), None, rng)
        .unwrap();
    let (opt, _rng) = opt
        .complete_ids(&pending[..1], &array![[3.0]].view(), None, rng)
        .unwrap();
    assert!(opt.pending_ids().is_none());
    if let TrustRegionState::Multi { state, .. } = opt.trust_region() {
        assert_eq!(state.trial_counts(), vec![3, 1]);
    } else {
        panic!("expected multi-region state");
    }
}

#[test]
fn arrival_order() {
    let rng = prng(83);
    let centers = array![[0.5], [0.5]];
    let mut config = MultiTrustRegionConfig::new(2, TRLengthConfig::default());
    config.sharing_policy = SharingPolicy::BoxContain;
    let (first_high, rng) =
        MultiTrustRegionState::new(1, config.clone(), Some(&centers.view()), rng).unwrap();
    let (first_low, _rng) =
        MultiTrustRegionState::new(1, config, Some(&centers.view()), rng).unwrap();
    let x = array![[0.5]];
    let first_high = first_high
        .tell(&x.view(), &array![10.0].view(), Some(&[0]))
        .unwrap();
    let first_high = first_high
        .tell(&x.view(), &array![5.0].view(), Some(&[1]))
        .unwrap();
    let first_low = first_low
        .tell(&x.view(), &array![5.0].view(), Some(&[1]))
        .unwrap();
    let first_low = first_low
        .tell(&x.view(), &array![10.0].view(), Some(&[0]))
        .unwrap();
    assert_eq!(first_high.trial_counts(), vec![1, 1]);
    assert_eq!(first_low.trial_counts(), vec![1, 1]);
    assert_eq!(first_high.incumbents(), first_low.incumbents());
    assert_eq!(first_high.succ_counts, vec![1, 0]);
    assert_eq!(first_low.succ_counts, vec![1, 1]);
}

#[test]
fn ordered_completion() {
    let rng = prng(7);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, x, rng) = opt.ask(2, rng).unwrap();
    let y = array![[1.0], [2.0]];
    let reversed = x.slice(s![..;-1, ..]);
    let error = opt
        .clone()
        .tell_variance(&reversed, &y.view(), Some(&y.view()), rng.clone())
        .unwrap_err();
    assert!(error.to_string().contains("original order"));
    assert_eq!(opt.obs_count(), 0);
    let mut unrelated = x.clone();
    unrelated[[0, 0]] += 0.01;
    assert!(
        opt.clone()
            .tell(&unrelated.view(), &y.view(), None, rng.clone())
            .is_err()
    );
    assert!(
        opt.clone()
            .tell(
                &x.slice(s![..1, ..]),
                &y.slice(s![..1, ..]),
                None,
                rng.clone()
            )
            .is_err()
    );
    let (opt, _rng) = opt.tell(&x.view(), &y.view(), None, rng).unwrap();
    assert_eq!(opt.obs_count(), 2);
    if let TrustRegionState::Multi { state, pending } = opt.trust_region() {
        assert!(pending.is_none());
        assert_eq!(state.trial_counts().iter().sum::<u64>(), 2);
    } else {
        panic!("expected multi-region state");
    }
}

#[test]
fn partial_completion() {
    let rng = prng(29);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, _x, rng) = opt.ask(3, rng).unwrap();
    let ids = opt.pending_ids().unwrap();
    assert_eq!(ids.len(), 3);

    let (opt, rng) = opt
        .complete_ids(&ids[2..], &array![[3.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.obs_count(), 1);
    assert_eq!(opt.pending_ids().unwrap(), ids[..2]);
    assert!(
        opt.clone()
            .complete_ids(&ids[2..], &array![[3.0]].view(), None, rng.clone())
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    let (opt, _x, rng) = opt.ask(1, rng).unwrap();
    let extra = *opt.pending_ids().unwrap().last().unwrap();
    let (opt, rng) = opt.cancel_ids(&[extra], rng).unwrap();
    if let TrustRegionState::Multi { state, .. } = opt.trust_region() {
        // The second region has finished its own issued group. Its controller
        // need not wait for the first region's outstanding rows.
        assert_eq!(state.trial_counts().iter().sum::<u64>(), 1);
    }

    let (opt, rng) = opt
        .complete_ids(&ids[..2], &array![[1.0], [2.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.obs_count(), 3);
    assert!(opt.pending_ids().is_none());
    if let TrustRegionState::Multi { state, .. } = opt.trust_region() {
        assert_eq!(state.trial_counts().iter().sum::<u64>(), 3);
    }
    assert!(opt.ask(1, rng).is_ok());
}

#[test]
fn regional_settlement() {
    let rng = prng(67);
    let (opt, rng) = optimizer(array![[0.0, 1.0], [0.0, 1.0]], rng);
    let (opt, _x, rng) = opt.ask(2, rng).unwrap();
    let ids = opt.pending_ids().unwrap();
    let (opt, rng) = opt
        .complete_ids(&ids[..1], &array![[1.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.pending_ids().unwrap(), ids[1..]);
    if let TrustRegionState::Multi { state, .. } = opt.trust_region() {
        assert_eq!(state.trial_counts(), vec![1, 0]);
    } else {
        panic!("expected multi-region state");
    }
    let (opt, _rng) = opt.cancel_ids(&ids[1..], rng).unwrap();
    if let TrustRegionState::Multi { state, pending } = opt.trust_region() {
        assert!(pending.is_none());
        assert_eq!(state.trial_counts(), vec![1, 0]);
    } else {
        panic!("expected multi-region state");
    }
}

#[test]
fn warmup_completion() {
    let rng = prng(41);
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let (strategy, rng) = Strategy::experimental(bounds.nrows(), 2, 2, rng).unwrap();
    let (opt, rng) =
        BayesOptimizer::new_strategy(bounds, baux::turbo_zero(), strategy, rng).unwrap();
    let (opt, _x, rng) = opt.ask(2, rng).unwrap();
    let ids = opt.pending_ids().unwrap();
    assert_eq!(ids.len(), 2);
    assert!(opt.clone().ask(1, rng.clone()).is_err());
    let (opt, rng) = opt
        .import_variance(&array![[0.5, 0.5]].view(), &array![[4.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.pending_ids().unwrap(), ids);
    let (opt, rng) = opt
        .complete_ids(&ids[1..], &array![[2.0]].view(), None, rng)
        .unwrap();
    assert_eq!(opt.pending_ids().unwrap(), ids[..1]);
    let (opt, rng) = opt
        .complete_ids(&ids[..1], &array![[1.0]].view(), None, rng)
        .unwrap();
    assert!(opt.pending_ids().is_none());
    assert_eq!(opt.obs_count(), 3);
    assert!(opt.ask(1, rng).is_ok());
}
