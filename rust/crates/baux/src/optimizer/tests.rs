use super::BayesOptimizer;
use crate::config::turbo_zero;
use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::Strategy;
use crate::surrogate::{BoxedSurrogate, Surrogate, SurrogatePrediction};
use ndarray::{Array1, Array2, Array3, ArrayView2, array};

struct CoordinateSurrogate;

impl Surrogate for CoordinateSurrogate {
    fn with_fit(
        self: Box<Self>,
        _x: &ArrayView2<f64>,
        _y: &ArrayView2<f64>,
        _yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(BoxedSurrogate, Prng), ENNError> {
        Ok((self, rng))
    }

    fn clone_box(&self) -> Result<BoxedSurrogate, ENNError> {
        Ok(Box::new(CoordinateSurrogate))
    }

    fn predict(&self, x: &ArrayView2<f64>) -> Result<SurrogatePrediction, ENNError> {
        Ok(SurrogatePrediction {
            mu: x.to_owned(),
            se: Array2::zeros(x.raw_dim()),
        })
    }

    fn sample(
        &self,
        x: &ArrayView2<f64>,
        num_samples: usize,
        rng: Prng,
    ) -> Result<(Array3<f64>, Prng), ENNError> {
        Ok((Array3::zeros((num_samples, x.nrows(), x.ncols())), rng))
    }

    fn lengthscales(&self) -> Option<Array1<f64>> {
        None
    }
}

#[test]
fn invalid_observation() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(42);
    let (optimizer, _) = BayesOptimizer::new(bounds, turbo_zero(), rng).unwrap();
    let x = array![[0.5, 0.5], [0.3, 0.7], [0.1, 0.9]];
    let y = array![[1.0], [2.0]];

    let error = optimizer
        .clone()
        .add_observations(&x.view(), &y.view())
        .expect_err("mismatched rows must fail");
    assert!(matches!(error, ENNError::InvalidShape { .. }));
    assert_eq!(optimizer.obs_count(), 0);
}

#[test]
fn posterior_natural() {
    let bounds = array![[-2.0, 2.0], [10.0, 20.0]];
    let rng = Prng::from_seed(42);
    let (optimizer, _) = BayesOptimizer::new_surrogate(
        bounds,
        turbo_zero(),
        Strategy::turbo(),
        Box::new(CoordinateSurrogate),
        rng,
    )
    .unwrap();

    assert!(optimizer.has_surrogate());
    let mu = optimizer.posterior_mu(&array![[0.0, 15.0]].view()).unwrap();
    assert_eq!(mu, array![[0.5, 0.5]]);
}

#[test]
fn posterior_errors() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(42);
    let (optimizer, _) = BayesOptimizer::new(bounds, turbo_zero(), rng).unwrap();

    assert!(!optimizer.has_surrogate());
    assert!(matches!(
        optimizer.posterior_mu(&array![[0.5]].view()),
        Err(ENNError::InvalidShape { .. })
    ));
    assert_eq!(
        optimizer.posterior_mu(&array![[0.5, 0.5]].view()),
        Err(ENNError::InvalidParameter("No surrogate".to_string()))
    );
}

#[test]
fn fork_transparency() {
    let bounds = array![[-2.0, 2.0], [-2.0, 2.0]];
    let rng = Prng::from_seed(42);
    let (branch_a, rng) = BayesOptimizer::new(bounds, turbo_zero(), rng).unwrap();
    let (branch_a, x0, rng) = branch_a.ask_natural(4, rng).unwrap();
    let y0 = array![[1.0], [2.0], [1.5], [0.5]];
    let (branch_a, _) = branch_a
        .tell_natural(&x0.view(), &y0.view(), None, rng)
        .unwrap();

    let branch_b = branch_a.fork().unwrap();
    assert_eq!(branch_a.digest(), branch_b.digest());
    assert_eq!(branch_a.digest_hex().len(), 64);

    let key = crate::hash::Key::new(777);
    let (prop_a, branch_a, rng_a) = branch_a.ask_ticket(2, key.prng()).unwrap();
    let (prop_b, branch_b, rng_b) = branch_b.ask_ticket(2, key.prng()).unwrap();
    assert_eq!(prop_a.as_array(), prop_b.as_array());
    assert_eq!(branch_a.digest(), branch_b.digest());
    assert_eq!(prop_a.origin_digest(), Some(branch_a.digest()));
    let _ = branch_a.cancel_ticket(prop_a, rng_a);
    let _ = branch_b.cancel_ticket(prop_b, rng_b);
}

#[test]
fn ticket_rejection() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(99);
    let (branch_a, rng) = BayesOptimizer::new(bounds, turbo_zero(), rng).unwrap();
    let branch_b = branch_a.fork().unwrap();

    let (stale, branch_a, _) = branch_a
        .ask_ticket(2, crate::hash::Key::new(1).prng())
        .unwrap();
    let (fresh, branch_a, _) = branch_a
        .ask_ticket(2, crate::hash::Key::new(2).prng())
        .unwrap();
    let y = array![[1.0], [2.0]];
    let (branch_a, rng) = branch_a.tell_ticket(fresh, &y.view(), None, rng).unwrap();

    let err_stale = branch_a
        .fork()
        .unwrap()
        .tell_ticket(stale, &y.view(), None, rng.clone())
        .expect_err("stale ticket must be rejected");
    assert!(err_stale.to_string().contains("digest mismatch"));

    let (ticket_b, _next_b, _) = branch_b
        .ask_ticket(2, crate::hash::Key::new(3).prng())
        .unwrap();
    let err_cross = branch_a
        .tell_ticket(ticket_b, &y.view(), None, rng)
        .expect_err("cross-branch ticket must be rejected");
    assert!(err_cross.to_string().contains("digest mismatch"));
}

#[test]
fn freeze_checkpoint() {
    let bounds = array![[-1.0, 1.0], [0.0, 2.0]];
    let rng = Prng::from_seed(17);
    let (opt, rng) = BayesOptimizer::new(bounds, turbo_zero(), rng).unwrap();
    let (opt, x, rng) = opt.ask_natural(3, rng).unwrap();
    let y = array![[0.2], [0.8], [0.5]];
    let (opt, _) = opt.tell_natural(&x.view(), &y.view(), None, rng).unwrap();

    let mut frozen = opt.freeze().unwrap();
    let thawed = opt.thaw(&frozen).unwrap();
    assert_eq!(thawed.obs_count(), opt.obs_count());
    assert_eq!(thawed.digest(), opt.digest());

    frozen[16] ^= 0xFF;
    assert!(opt.thaw(&frozen).is_err());
}

fn bits_equal(a: &Array2<f64>, b: &Array2<f64>) -> bool {
    a.shape() == b.shape()
        && a.iter()
            .zip(b.iter())
            .all(|(u, v)| u.to_bits() == v.to_bits())
}

fn seal_test(mut payload: Vec<u8>) -> Vec<u8> {
    let tag = crate::artifact::blake3::hash(&payload);
    payload.extend_from_slice(&tag);
    payload
}

#[test]
fn freeze_turbo() {
    use crate::candidates::CandidateSampler;
    use crate::config::{SurrogateConfig, turbo_enn};

    let bounds = Array2::from_shape_fn((40, 2), |(i, j)| {
        if j == 0 {
            -3.0
        } else {
            3.0 + 0.05 * (i as f64)
        }
    });
    let mut cfg = turbo_enn();
    cfg.candidates.candidate_rv = CandidateSampler::Sobol;
    cfg.noise_aware = true;
    if let SurrogateConfig::ENN(ref mut enn) = cfg.surrogate {
        enn.k = 5;
        enn.scale_x = true;
    }

    let init_rng = Prng::from_seed(101);
    let (template, _) =
        BayesOptimizer::new(bounds.clone(), cfg.clone(), Prng::from_seed(1)).unwrap();
    let (mut live, _) = BayesOptimizer::new_strategy(
        bounds,
        cfg,
        Strategy::hybrid(crate::config::InitStrategy::LHD, 8),
        init_rng,
    )
    .unwrap();

    // 10 rounds * 8 arms = 80 observations (d = 40, arms = 8 =>
    // failure_tolerance = 5): round 0 sets high warmup rewards; rounds 1..=9
    // strictly deteriorate so TuRBO contracts tr_length once (0.8 -> 0.4).
    for step in 0..10u64 {
        let step_rng = Prng::from_seed(1000 + step);
        let (next_live, x, step_rng) = live.ask_natural(8, step_rng).unwrap();
        let mut y = Array2::zeros((8, 1));
        let mut yvar = Array2::zeros((8, 1));
        for r in 0..8 {
            let norm: f64 = x.row(r).iter().map(|v| v * v).sum();
            y[[r, 0]] = if step == 0 {
                100.0 - 1e-3 * norm
            } else {
                -50.0 * (step as f64) - 1e-3 * norm
            };
            yvar[[r, 0]] = 0.01 + 0.005 * (r as f64);
        }
        let (next_live, _) = next_live
            .tell_natural(&x.view(), &y.view(), Some(&yvar.view()), step_rng)
            .unwrap();
        live = next_live;
    }

    assert_eq!(live.obs_count(), 80);
    assert!((live.tr_length() - 0.4).abs() < 1e-12);

    let frozen = live.freeze().unwrap();
    let mut restored = template.thaw(&frozen).unwrap();
    assert_eq!(restored.obs_count(), 80);
    assert_eq!(restored.tr_length().to_bits(), live.tr_length().to_bits());
    assert_eq!(restored.digest(), live.digest());
    assert_eq!(restored.freeze().unwrap(), frozen);

    let xq = Array2::from_shape_fn((2, 40), |(r, c)| {
        0.25 * ((r + 1) as f64) - 0.02 * (c as f64)
    });
    let mu_live = live.posterior_mu(&xq.view()).unwrap();
    let mu_rest = restored.posterior_mu(&xq.view()).unwrap();
    assert!(bits_equal(&mu_live, &mu_rest));

    for step in 20..24u64 {
        let rng_a = Prng::from_seed(step);
        let rng_b = Prng::from_seed(step);
        let (next_live, xa, rng_a) = live.ask_natural(8, rng_a).unwrap();
        let (next_rest, xb, rng_b) = restored.ask_natural(8, rng_b).unwrap();
        assert!(bits_equal(&xa, &xb));

        let mut y = Array2::zeros((8, 1));
        let mut yv = Array2::from_elem((8, 1), 0.02);
        for r in 0..8 {
            y[[r, 0]] = -500.0 - xa.row(r).iter().map(|v| (v - 0.3).powi(2)).sum::<f64>();
            yv[[r, 0]] += 0.001 * (r as f64);
        }
        let (next_live, _) = next_live
            .tell_natural(&xa.view(), &y.view(), Some(&yv.view()), rng_a)
            .unwrap();
        let (next_rest, _) = next_rest
            .tell_natural(&xb.view(), &y.view(), Some(&yv.view()), rng_b)
            .unwrap();
        live = next_live;
        restored = next_rest;
        if step == 21 {
            assert!((restored.tr_length() - 0.2).abs() < 1e-12);
        }
        assert_eq!(restored.tr_length().to_bits(), live.tr_length().to_bits());
        assert_eq!(restored.digest(), live.digest());
    }
}

#[test]
fn freeze_morbo() {
    use crate::config::turbo_enn;
    use crate::morbo::{MorboTRSettings, Rescalarize};
    use crate::trust_region::{TRLengthConfig, TrustRegionConfig};

    let bounds = array![[-2.0, 2.0], [-2.0, 2.0], [-2.0, 2.0]];
    let mut cfg = turbo_enn();
    cfg.trust_region = TrustRegionConfig::Morbo(MorboTRSettings {
        num_metrics: 2,
        alpha: 0.05,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnPropose,
        noise_aware: false,
    });

    let (template, _) =
        BayesOptimizer::new(bounds.clone(), cfg.clone(), Prng::from_seed(7)).unwrap();
    let (mut live, _) = BayesOptimizer::new_strategy(
        bounds,
        cfg,
        Strategy::hybrid(crate::config::InitStrategy::LHD, 6),
        Prng::from_seed(77),
    )
    .unwrap();

    for step in 0..4u64 {
        let step_rng = Prng::from_seed(500 + step);
        let (next_live, x, step_rng) = live.ask_natural(3, step_rng).unwrap();
        let mut y = Array2::zeros((3, 2));
        for r in 0..3 {
            y[[r, 0]] = -x.row(r).iter().map(|v| (v - 0.5).powi(2)).sum::<f64>();
            y[[r, 1]] = -x.row(r).iter().map(|v| (v + 0.5).powi(2)).sum::<f64>();
        }
        let (next_live, _) = next_live
            .tell_natural(&x.view(), &y.view(), None, step_rng)
            .unwrap();
        live = next_live;
    }

    let frozen = live.freeze().unwrap();
    let mut restored = template.thaw(&frozen).unwrap();
    assert_eq!(restored.digest(), live.digest());
    assert_eq!(restored.freeze().unwrap(), frozen);

    for step in 10..14u64 {
        let rng_a = Prng::from_seed(step);
        let rng_b = Prng::from_seed(step);
        let (next_live, xa, rng_a) = live.ask_natural(3, rng_a).unwrap();
        let (next_rest, xb, rng_b) = restored.ask_natural(3, rng_b).unwrap();
        assert!(bits_equal(&xa, &xb));
        let mut y = Array2::zeros((3, 2));
        for r in 0..3 {
            y[[r, 0]] = -xa.row(r).iter().map(|v| v * v).sum::<f64>();
            y[[r, 1]] = -xa.row(r).iter().map(|v| (v - 1.0).powi(2)).sum::<f64>();
        }
        let (next_live, _) = next_live
            .tell_natural(&xa.view(), &y.view(), None, rng_a)
            .unwrap();
        let (next_rest, _) = next_rest
            .tell_natural(&xb.view(), &y.view(), None, rng_b)
            .unwrap();
        live = next_live;
        restored = next_rest;
        assert_eq!(restored.digest(), live.digest());
    }
}

#[test]
fn freeze_portfolio() {
    use crate::config::turbo_enn;
    use crate::optimizer::{
        MultiTrustRegionConfig, RestartMemoryPolicy, SharingPolicy, StrategyState,
    };
    use crate::trust_region::TRLengthConfig;

    let bounds = array![[-2.0, 2.0], [-2.0, 2.0], [-2.0, 2.0]];
    let cfg = turbo_enn();
    let mut mcfg = MultiTrustRegionConfig::new(4, TRLengthConfig::default());
    mcfg.sharing_policy = SharingPolicy::EllipsoidBall;
    mcfg.restart_memory_policy = RestartMemoryPolicy::RetainRelevant;

    let (t_state, _) = StrategyState::configured(3, mcfg.clone(), 6, Prng::from_seed(3)).unwrap();
    let (template, _) = BayesOptimizer::new_strategy(
        bounds.clone(),
        cfg.clone(),
        Strategy::Experimental(t_state),
        Prng::from_seed(3),
    )
    .unwrap();

    let l_rng = Prng::from_seed(33);
    let (l_state, l_rng) = StrategyState::configured(3, mcfg, 6, l_rng).unwrap();
    let (live, _) =
        BayesOptimizer::new_strategy(bounds, cfg, Strategy::Experimental(l_state), l_rng).unwrap();

    // Warm-up
    let (live, x_warm, _) = live.ask_natural(6, Prng::from_seed(100)).unwrap();
    let warm_ids = live.pending_ids().unwrap();
    let mut y_warm = Array2::zeros((6, 1));
    for r in 0..6 {
        y_warm[[r, 0]] = -x_warm.row(r).iter().map(|v| v * v).sum::<f64>();
    }
    let (live, _) = live
        .complete_ids(&warm_ids, &y_warm.view(), None, Prng::from_seed(101))
        .unwrap();

    // Overlapping regional asks with partial completion and cancellation
    let (live, x_first, _) = live.ask_natural(2, Prng::from_seed(102)).unwrap();
    let ids_first = live.pending_ids().unwrap();
    let (live, x_second, _) = live.ask_natural(2, Prng::from_seed(103)).unwrap();
    let all_ids = live.pending_ids().unwrap();
    let ids_second = all_ids[2..].to_vec();

    let y_one = array![[-x_second.row(0).iter().map(|v| v * v).sum::<f64>()]];
    let (live, _) = live
        .complete_ids(&[ids_second[0]], &y_one.view(), None, Prng::from_seed(104))
        .unwrap();
    let (live, _) = live
        .cancel_ids(&[ids_second[1]], Prng::from_seed(105))
        .unwrap();

    // Freeze while `ids_first` are STILL pending!
    assert_eq!(live.pending_ids(), Some(ids_first.clone()));
    let frozen = live.freeze().unwrap();
    let restored = template.thaw(&frozen).unwrap();

    assert_eq!(restored.pending_ids(), live.pending_ids());
    assert_eq!(restored.digest(), live.digest());
    assert_eq!(restored.freeze().unwrap(), frozen);

    // Complete remaining `ids_first` on both live and restored, then continue
    // rollouts
    let mut y_rem = Array2::zeros((2, 1));
    for r in 0..2 {
        y_rem[[r, 0]] = -x_first
            .row(r)
            .iter()
            .map(|v| (v - 0.25).powi(2))
            .sum::<f64>();
    }
    let (mut live, _) = live
        .complete_ids(&ids_first, &y_rem.view(), None, Prng::from_seed(106))
        .unwrap();
    let (mut restored, _) = restored
        .complete_ids(&ids_first, &y_rem.view(), None, Prng::from_seed(106))
        .unwrap();
    assert_eq!(restored.pending_ids(), None);
    assert_eq!(restored.digest(), live.digest());

    for step in 200..203u64 {
        let rng_a = Prng::from_seed(step);
        let rng_b = Prng::from_seed(step);
        let (next_live, xa, rng_a) = live.ask_natural(2, rng_a).unwrap();
        let (next_rest, xb, rng_b) = restored.ask_natural(2, rng_b).unwrap();
        assert!(bits_equal(&xa, &xb));
        assert_eq!(next_rest.digest(), next_live.digest());

        let ids_a = next_live.pending_ids().unwrap();
        let ids_b = next_rest.pending_ids().unwrap();
        let mut y = Array2::zeros((2, 1));
        for r in 0..2 {
            y[[r, 0]] = -xa.row(r).iter().map(|v| v * v).sum::<f64>();
        }
        let (next_live, _) = next_live
            .complete_ids(&ids_a, &y.view(), None, rng_a)
            .unwrap();
        let (next_rest, _) = next_rest
            .complete_ids(&ids_b, &y.view(), None, rng_b)
            .unwrap();
        live = next_live;
        restored = next_rest;
        assert_eq!(restored.digest(), live.digest());
    }
}

#[test]
fn thaw_adversarial() {
    let bounds = array![[-1.0, 1.0], [0.0, 2.0]];
    let rng = Prng::from_seed(19);
    let (opt, rng) = BayesOptimizer::new(bounds, turbo_zero(), rng).unwrap();
    let (opt, x, rng) = opt.ask_natural(2, rng).unwrap();
    let (opt, _) = opt
        .tell_natural(&x.view(), &array![[1.0], [2.0]].view(), None, rng)
        .unwrap();
    let valid = opt.freeze().unwrap();

    // 1. Empty and truncated inputs
    assert!(opt.thaw(&[]).is_err());
    assert!(opt.thaw(&[0u8; 47]).is_err());
    assert!(opt.thaw(&valid[..valid.len() - 1]).is_err());

    // 2. Legacy BAUXFRZ1 magic with valid BLAKE3 tag
    let mut legacy = b"BAUXFRZ1".to_vec();
    legacy.extend_from_slice(&[0u8; 32]);
    assert!(opt.thaw(&seal_test(legacy)).is_err());

    // 3. Unsupported wire version with valid BLAKE3 tag
    let mut bad_ver = valid[..valid.len() - 32].to_vec();
    bad_ver[8..16].copy_from_slice(&99u64.to_le_bytes());
    assert!(opt.thaw(&seal_test(bad_ver)).is_err());

    // 4. Dimension and bounds mismatch
    let (other_dim, _) =
        BayesOptimizer::new(array![[-1.0, 1.0]], turbo_zero(), Prng::from_seed(1)).unwrap();
    assert!(other_dim.thaw(&valid).is_err());
    let (other_bounds, _) = BayesOptimizer::new(
        array![[-1.0, 1.0], [0.0, 3.0]],
        turbo_zero(),
        Prng::from_seed(1),
    )
    .unwrap();
    assert!(other_bounds.thaw(&valid).is_err());

    // 5. Invalid boolean tag (clamped = 2) with valid BLAKE3 tag
    let mut bad_bool = valid[..valid.len() - 32].to_vec();
    bad_bool[24] = 2;
    assert!(opt.thaw(&seal_test(bad_bool)).is_err());

    // 6. Crafted huge row count (u64::MAX and MAX_OBS) on tiny payload: must fail
    //    cleanly without OOM
    let mut huge_len = valid[..valid.len() - 32].to_vec();
    // Overwrite empirical observation count `n` with MAX_OBS (2_000_000) while
    // keeping payload tiny
    for pos in (40..huge_len.len().saturating_sub(16)).step_by(1) {
        if u64::from_le_bytes(huge_len[pos..pos + 8].try_into().unwrap()) == 2
            && u64::from_le_bytes(huge_len[pos + 8..pos + 16].try_into().unwrap()) == 1
        {
            huge_len[pos..pos + 8].copy_from_slice(&(2_000_000u64).to_le_bytes());
            break;
        }
    }
    assert!(opt.thaw(&seal_test(huge_len)).is_err());

    // 7. Trailing garbage byte with recomputed valid BLAKE3 tag
    let mut trailing = valid[..valid.len() - 32].to_vec();
    trailing.push(0xAA);
    assert!(opt.thaw(&seal_test(trailing)).is_err());
}

#[test]
fn fork_isolation() {
    use crate::config::turbo_enn;
    use crate::optimizer::{MultiTrustRegionConfig, StrategyState};
    use crate::trust_region::TRLengthConfig;

    let bounds = array![[-2.0, 2.0], [-2.0, 2.0]];
    let cfg = turbo_enn();
    let mcfg = MultiTrustRegionConfig::new(2, TRLengthConfig::default());
    let rng = Prng::from_seed(42);

    let (state, rng) = StrategyState::configured(2, mcfg, 4, rng).unwrap();
    let (opt, _) =
        BayesOptimizer::new_strategy(bounds, cfg, Strategy::Experimental(state), rng).unwrap();

    // Fork root before any asks
    let fork_a = opt.fork().unwrap();
    let fork_b = opt.fork().unwrap();

    // Both forks should have identical digests initially
    assert_eq!(fork_a.digest(), fork_b.digest());

    // Propose from fork_a with a deterministic RNG
    let rng_a = Prng::from_seed(100);
    let (prop_a1, fork_a, rng_a) = fork_a.ask_ticket(2, rng_a).unwrap();

    // Propose from fork_b with the exact same deterministic RNG
    let rng_b = Prng::from_seed(100);
    let (prop_b1, fork_b, rng_b) = fork_b.ask_ticket(2, rng_b).unwrap();

    // Both should produce identical proposal coordinates and deterministic
    // evaluation IDs
    assert_eq!(prop_a1.as_array(), prop_b1.as_array());
    assert_eq!(prop_a1.ids(), prop_b1.ids());

    // Tell divergent evaluations to fork_a vs fork_b
    let y_a = array![[10.0], [20.0]];
    let y_b = array![[-10.0], [-20.0]];
    let (fork_a, _) = fork_a
        .tell_ticket(prop_a1, &y_a.view(), None, rng_a)
        .unwrap();
    let (fork_b, _) = fork_b
        .tell_ticket(prop_b1, &y_b.view(), None, rng_b)
        .unwrap();

    // Divergent branches must not interfere: digests must differ!
    assert_ne!(fork_a.digest(), fork_b.digest());
    assert_eq!(fork_a.obs_count(), 2);
    assert_eq!(fork_b.obs_count(), 2);

    // Root optimizer was never mutated (remains 0 observations)
    assert_eq!(opt.obs_count(), 0);

    // Sub-forking from fork_a produces another isolated branch
    let fork_a_sub = fork_a.fork().unwrap();
    assert_eq!(fork_a.digest(), fork_a_sub.digest());
    assert!(fork_a.shares_storage(&fork_a_sub));
}

#[test]
fn fbip_lifecycle() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]];
    let rng = Prng::from_seed(314);

    // 1. Empirical (`turbo_zero`) O(1) structural fork & FBIP in-place append
    let (emp, rng) = BayesOptimizer::new_strategy(
        bounds.clone(),
        crate::turbo_zero(),
        Strategy::hybrid(crate::config::InitStrategy::LHD, 2),
        rng,
    )
    .unwrap();
    assert_eq!(emp.warmup.mode, crate::optimizer::Lifecycle::Warmup);
    let (emp, x0, rng) = emp.ask(2, rng).unwrap();
    let (emp, rng) = emp
        .tell(&x0.view(), &array![[1.0], [2.0]].view(), None, rng)
        .unwrap();
    assert_eq!(emp.warmup.mode, crate::optimizer::Lifecycle::Active);
    assert!(emp.ingestion_failure().is_none());

    let emp_fork = emp.fork().unwrap();
    assert!(emp.shares_storage(&emp_fork));

    // 2. Built-in ENN (`turbo_enn`) O(1) structural fork & FBIP slab sharing
    let (enn_opt, rng) = BayesOptimizer::new_strategy(
        bounds,
        crate::turbo_enn(),
        Strategy::hybrid(crate::config::InitStrategy::LHD, 3),
        rng,
    )
    .unwrap();
    let (enn_opt, x_init, rng) = enn_opt.ask(3, rng).unwrap();
    let (enn_opt, _) = enn_opt
        .tell(
            &x_init.view(),
            &array![[0.5], [1.5], [2.5]].view(),
            None,
            rng,
        )
        .unwrap();
    let enn_fork = enn_opt.fork().unwrap();
    assert!(enn_opt.shares_storage(&enn_fork));
    assert_eq!(enn_opt.digest(), enn_fork.digest());
}

#[test]
fn scalex_sharing() {
    let bounds = Array2::from_shape_fn((6, 2), |(_, c)| if c == 0 { 0.0 } else { 1.0 });
    let mut cfg = crate::turbo_enn();
    if let crate::SurrogateConfig::ENN(ref mut enn) = cfg.surrogate {
        enn.scale_x = true;
        enn.num_samples = 10;
        enn.num_candidates = 8;
    }
    let rng = Prng::from_seed(314);
    let (opt, rng) = BayesOptimizer::new_strategy(
        bounds.clone(),
        cfg.clone(),
        Strategy::hybrid(crate::config::InitStrategy::LHD, 10),
        rng,
    )
    .unwrap();
    let x_bulk = Array2::from_shape_fn((300, 6), |(i, j)| ((i * 17 + j * 13) % 97) as f64 / 97.0);
    let y_bulk = Array2::from_shape_fn((300, 1), |(i, _)| ((i as f64) * 0.1).sin());
    let (opt, rng) = opt.tell(&x_bulk.view(), &y_bulk.view(), None, rng).unwrap();

    // Fork and append on one branch under scale_x = true: sealed ImLog slabs
    // MUST stay shared!
    let fork_a = opt.fork().unwrap();
    let (fork_b, x_ask, rng) = opt.ask(4, rng).unwrap();
    let y_ask = array![[0.2], [0.4], [0.6], [0.8]];
    let (fork_b, rng) = fork_b
        .tell(&x_ask.view(), &y_ask.view(), None, rng)
        .unwrap();
    assert!(fork_a.shares_slabs(&fork_b));
    assert_eq!(fork_a.obs_count(), 300);
    assert_eq!(fork_b.obs_count(), 304);

    // Single-region import_observations & adopt_posterior across portfolio
    // arms:
    let (imported, rng) = fork_a
        .fork()
        .unwrap()
        .import_observations(&x_ask.view(), &y_ask.view(), None, rng)
        .unwrap();
    assert_eq!(imported.obs_count(), 304);
    assert!(fork_a.shares_slabs(&imported));
    let (imp2, x_imp, rng) = imported.ask(2, rng).unwrap();
    let y_imp = array![[0.5], [0.7]];
    let (imp2, rng) = imp2.tell(&x_imp.view(), &y_imp.view(), None, rng).unwrap();
    assert_eq!(imp2.obs_count(), 306);

    let mut alt_cfg = cfg;
    alt_cfg.lookahead = Some(crate::LookaheadSpec {
        beta: 1.0,
        num_fantasies: 3,
        num_batches: 5,
    });
    let (arm2, rng) = BayesOptimizer::new_strategy(
        bounds,
        alt_cfg,
        Strategy::hybrid(crate::config::InitStrategy::LHD, 10),
        rng,
    )
    .unwrap();
    let arm2 = arm2.adopt_posterior(&fork_b).unwrap();
    assert_eq!(arm2.obs_count(), 304);
    assert!(arm2.shares_slabs(&fork_b));
    let (arm2, x_la, rng) = arm2.ask(2, rng).unwrap();
    assert_eq!(x_la.dim(), (2, 6));
    // Second post-warmup adopt_posterior -> ask -> tell cycle:
    let arm2 = arm2.adopt_posterior(&imp2).unwrap();
    let (arm2, x_la2, rng) = arm2.ask(2, rng).unwrap();
    let (arm2, _) = arm2.tell(&x_la2.view(), &y_imp.view(), None, rng).unwrap();
    assert_eq!(arm2.obs_count(), 308);
}

#[test]
fn krig_asktell() {
    let bounds = array![[-2.0, 2.0], [-2.0, 2.0], [-2.0, 2.0]];
    let mut cfg = crate::turbo_krig();
    cfg.noise_aware = true;
    cfg.surrogate = crate::SurrogateConfig::Krig(crate::KrigConfig {
        kernel: crate::KrigKernel::Matern52,
        k: 8,
        lengthscale: 1.0,
        nugget: 1.0e-6,
        auto_tune: true,
    });
    let rng = Prng::from_seed(101);
    let (mut opt, mut rng) = BayesOptimizer::new_strategy(
        bounds,
        cfg,
        Strategy::hybrid(crate::config::InitStrategy::LHD, 6),
        rng,
    )
    .unwrap();
    let empty_clone = opt.fork().unwrap();

    for _ in 0..5 {
        let (next_opt, x_nat, next_rng) = opt.ask_natural(2, rng).unwrap();
        let y = Array2::from_shape_fn((x_nat.nrows(), 1), |(r, _)| {
            let mut s = 0.0;
            for c in 0..x_nat.ncols() {
                let d = x_nat[[r, c]] - 0.35;
                s -= d * d;
            }
            s
        });
        let (next_opt, next_rng) = next_opt
            .tell_natural(&x_nat.view(), &y.view(), None, next_rng)
            .unwrap();
        opt = next_opt;
        rng = next_rng;
    }

    assert_eq!(opt.obs_count(), 10);
    assert!(opt.surrogate().is_some());
    assert!(opt.y_scalar().unwrap()[0].is_finite());
    let frozen = opt.freeze().unwrap();
    let thawed = empty_clone.thaw(&frozen).unwrap();
    assert_eq!(thawed.obs_count(), 10);
    assert_eq!(opt.digest(), thawed.digest());
}

#[test]
fn coreset_asktell() {
    let bounds = array![[-3.0, 3.0], [-3.0, 3.0], [-3.0, 3.0]];
    let mut cfg = crate::turbo_coreset();
    cfg.acquisition = crate::AcquisitionConfig::Thompson;
    cfg.noise_aware = true;
    cfg.surrogate = crate::SurrogateConfig::SignedCoreset(crate::SignedCoresetConfig {
        coreset_size: 12,
        lambda: 0.15,
        lengthscale: 1.0,
        noise_eta: 0.01,
        initial_radius: 2.0,
    });
    let rng = Prng::from_seed(202);
    let (mut opt, mut rng) = BayesOptimizer::new_strategy(
        bounds,
        cfg,
        Strategy::hybrid(crate::config::InitStrategy::LHD, 6),
        rng,
    )
    .unwrap();
    let empty_clone = opt.fork().unwrap();

    for _ in 0..5 {
        let (next_opt, x_nat, next_rng) = opt.ask_natural(2, rng).unwrap();
        let y = Array2::from_shape_fn((x_nat.nrows(), 1), |(r, _)| {
            let mut s = 0.0;
            for c in 0..x_nat.ncols() {
                let d = x_nat[[r, c]] + 0.25;
                s -= d * d;
            }
            s
        });
        let (next_opt, next_rng) = next_opt
            .tell_natural(&x_nat.view(), &y.view(), None, next_rng)
            .unwrap();
        opt = next_opt;
        rng = next_rng;
    }

    assert_eq!(opt.obs_count(), 10);
    assert!(opt.surrogate().is_some());
    assert!(opt.y_scalar().unwrap()[0].is_finite());
    let frozen = opt.freeze().unwrap();
    let thawed = empty_clone.thaw(&frozen).unwrap();
    assert_eq!(thawed.obs_count(), 10);
    assert_eq!(opt.digest(), thawed.digest());
}

#[test]
fn krig_regional() {
    let bounds = array![[-2.0, 2.0], [-2.0, 2.0]];
    let cfg = crate::turbo_krig();
    let rng = Prng::from_seed(303);
    let (strategy, rng) = Strategy::experimental(2, 2, 4, rng).unwrap();
    let (mut opt, mut rng) = BayesOptimizer::new_strategy(bounds, cfg, strategy, rng).unwrap();
    let empty_clone = opt.fork().unwrap();

    for _ in 0..4 {
        let (next_opt, x_nat, next_rng) = opt.ask_natural(2, rng).unwrap();
        let y = Array2::from_shape_fn((x_nat.nrows(), 1), |(r, _)| {
            -(x_nat[[r, 0]].powi(2) + x_nat[[r, 1]].powi(2))
        });
        let (next_opt, next_rng) = next_opt
            .tell_natural(&x_nat.view(), &y.view(), None, next_rng)
            .unwrap();
        opt = next_opt;
        rng = next_rng;
    }

    assert_eq!(opt.obs_count(), 8);
    let frozen = opt.freeze().unwrap();
    let thawed = empty_clone.thaw(&frozen).unwrap();
    assert_eq!(opt.digest(), thawed.digest());
}

#[test]
fn coreset_regional() {
    let bounds = array![[-2.0, 2.0], [-2.0, 2.0]];
    let cfg = crate::turbo_coreset();
    let rng = Prng::from_seed(404);
    let (strategy, rng) = Strategy::experimental(2, 2, 4, rng).unwrap();
    let (mut opt, mut rng) = BayesOptimizer::new_strategy(bounds, cfg, strategy, rng).unwrap();
    let empty_clone = opt.fork().unwrap();

    for _ in 0..4 {
        let (next_opt, x_nat, next_rng) = opt.ask_natural(2, rng).unwrap();
        let y = Array2::from_shape_fn((x_nat.nrows(), 1), |(r, _)| {
            -(x_nat[[r, 0]].powi(2) + x_nat[[r, 1]].powi(2))
        });
        let (next_opt, next_rng) = next_opt
            .tell_natural(&x_nat.view(), &y.view(), None, next_rng)
            .unwrap();
        opt = next_opt;
        rng = next_rng;
    }

    assert_eq!(opt.obs_count(), 8);
    let frozen = opt.freeze().unwrap();
    let thawed = empty_clone.thaw(&frozen).unwrap();
    assert_eq!(opt.digest(), thawed.digest());
}
