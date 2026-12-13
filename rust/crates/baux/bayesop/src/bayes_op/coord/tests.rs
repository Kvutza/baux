#![allow(unused_imports)]
use super::super::exec::StepGuard;
use super::super::protocol::BoepConfig;
use alloc::vec::Vec;
use baux_semantics::key::Key;
use baux_semantics::optimizer::krig::{
    KrigKernel, KrigPred, LocalKrig, MAX_K, sq_dist, tune_local,
};
use baux_semantics::real::Real;

extern crate std;
use std::println;

use super::*;

/// Realistic non-smooth BO-EP validation-NLL surrogate landscape:
/// - Smooth log-LR / log-ridge valley with coupled optimum around `lr ≈ 0.004`,
///   `lr_embed ≈ 0.0025`, `ridge ≈ 0.12`, `forgetting ≈ 0.92`, `decay ≈ 3e-4`
///   (minimum NLL ≈ `6.45`).
/// - Sharp non-smooth divergence cliff when `lr / sqrt(ridge)` is too high
///   (returns `f64::NAN` or `f64::INFINITY`).
/// - Non-smooth piecewise kink in `forgetting` and `ridge`.
fn boep_nll(cfg: &BoepConfig) -> f64 {
    let lr = cfg.lr as f64;
    let lre = cfg.lr_embed as f64;
    let ridge = cfg.ridge as f64;
    let forg = cfg.momentum as f64;
    let decay = (cfg.decay as f64).max(1.0e-6);

    // Sharp stability cliff: high lr + low ridge diverges.
    let ratio = lr / Real::sqrt(ridge.max(1.0e-9));
    if ratio > 0.18 {
        return f64::NAN;
    }
    if ratio > 0.14 {
        return f64::INFINITY;
    }

    let log_lr = Real::ln(lr / 0.0040);
    let log_lre = Real::ln(lre / 0.0025);
    let log_r = Real::ln(ridge / 0.12);
    let log_d = Real::ln(decay / 3.0e-4);

    // Coupled curved valley between lr and ridge + non-smooth L1 kink.
    let coupled = log_lr - 0.55 * log_r;
    let valley = 0.85 * coupled * coupled
        + 0.28 * log_r * log_r
        + 0.35 * (log_lre - 0.3 * log_lr) * (log_lre - 0.3 * log_lr)
        + 0.12 * log_d * log_d
        + 0.25 * (log_r.abs());

    // Asymmetric forgetting penalty (steeper near 1.0).
    let df = forg - 0.92;
    let forg_pen = if df > 0.0 {
        18.0 * df * df + 0.6 * df
    } else {
        4.5 * df * df
    };

    // Soft warning wall just before the cliff.
    let wall = if ratio > 0.10 {
        let excess = (ratio - 0.10) / 0.04;
        2.5 * excess * excess
    } else {
        0.0
    };

    6.45 + valley + forg_pen + wall
}

fn vec_med(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_unstable_by(|a, b| a.total_cmp(b));
    let m = s.len() / 2;
    if s.len().is_multiple_of(2) {
        0.5 * (s[m - 1] + s[m])
    } else {
        s[m]
    }
}

fn vec_iqr(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_unstable_by(|a, b| a.total_cmp(b));
    s[(3 * s.len()) / 4] - s[s.len() / 4]
}

#[test]
fn coord_bounds() {
    let bounds = CoordBounds::default();
    let base = BoepConfig::seeded(42);
    let u = bounds.encode(&base);
    for &v in &u {
        assert!((0.0..=1.0).contains(&v), "encoded coord out of [0,1]: {v}");
    }
    let dec = bounds.decode(&u, &base);
    assert!(bounds.contains(&dec));
    assert!((dec.lr - base.lr).abs() < 1.0e-5);
    assert!((dec.lr_embed - base.lr_embed).abs() < 1.0e-5);
    assert!((dec.ridge - base.ridge).abs() < 1.0e-5);
    assert!((dec.momentum - base.momentum).abs() < 1.0e-5);

    // Out-of-bounds unit coordinates must clip cleanly to [0, 1]^5.
    let clipped = bounds.decode(&[-0.5, 1.8, f64::NAN, 2.0, -3.0], &base);
    assert!(bounds.contains(&clipped));
}

#[test]
fn coord_diverged() {
    let bounds = CoordBounds::default();
    let base = BoepConfig::seeded(7);
    let mut coord = BoepCoord::new(bounds);

    // Feed pure NaN / +Inf / -Inf first: best() stays None and ask() stays
    // finite.
    coord = coord.tell(&base, f64::NAN);
    coord = coord.tell(&base, f64::INFINITY);
    coord = coord.tell(&base, f64::NEG_INFINITY);
    assert!(coord.best().is_none());
    assert_eq!(coord.guard().backoffs, 3);
    let c0 = coord.ask(11, &base);
    assert!(bounds.contains(&c0));

    // Now mix finite trials with diverged trials and confirm no NaN poisons
    // LocalKrig.
    for i in 0..10 {
        let cand = coord.ask(100 + i as u64, &base);
        assert!(bounds.contains(&cand));
        let y = if i % 3 == 0 {
            f64::NAN
        } else {
            7.0 + 0.1 * i as f64
        };
        coord = coord.tell(&cand, y);
    }
    let (_, best_y) = coord.best().expect("expected finite incumbent");
    assert!(best_y.is_finite());
    let pred = coord
        .predict(&base)
        .expect("expected finite Kriging prediction");
    assert!(pred.mean.is_finite() && pred.variance.is_finite() && pred.std.is_finite());
}

#[test]
fn coord_dup() {
    let bounds = CoordBounds::default();
    let base = BoepConfig::seeded(19);
    let mut orig = BoepCoord::new(bounds);
    let mut dup = BoepCoord::new(bounds);

    let mut samples = Vec::new();
    for i in 0..10 {
        let u = rseq_point(2026, i);
        let cfg = bounds.decode(&u, &base);
        let y = 6.5 + 0.4 * (u[0] - 0.5) * (u[0] - 0.5) + 0.3 * (u[2] - 0.4) * (u[2] - 0.4);
        samples.push((cfg, y));
        orig = orig.tell(&cfg, y);
    }

    // Insert 6 exact duplicate copies of trial 0 into `dup` (total 16 <=
    // MAX_K).
    for _ in 0..6 {
        dup = dup.tell(&samples[0].0, samples[0].1);
    }
    for (cfg, y) in &samples {
        dup = dup.tell(cfg, *y);
    }

    let mut max_ratio_err = 0.0_f64;
    for q_idx in 0..8 {
        let q_u = rseq_point(9001, q_idx);
        let q_cfg = bounds.decode(&q_u, &base);
        let pa = orig.predict(&q_cfg).expect("orig pred");
        let pb = dup.predict(&q_cfg).expect("dup pred");
        assert!(pa.std > 0.0 && pb.std > 0.0);
        let ratio = pb.std / pa.std;
        max_ratio_err = max_ratio_err.max((ratio - 1.0).abs());
        assert!(
            (pa.mean - pb.mean).abs() < 1.0e-5,
            "duplicate mean drift: orig={} dup={}",
            pa.mean,
            pb.mean
        );
        assert!(
            (ratio - 1.0).abs() < 1.0e-4,
            "duplicate variance ratio drift: orig_std={} dup_std={} ratio={ratio}",
            pa.std,
            pb.std
        );
    }
    println!("coord_dup (6x copy): std_ratio=1.000±{max_ratio_err:.3e}");
}

#[test]
fn coord_regret() {
    const SEEDS: [u64; 5] = [11, 22, 33, 44, 55];
    const BUDGET: usize = 36;
    const OPT_NLL: f64 = 6.45;

    let bounds = CoordBounds::default();
    let mut krig_regrets = Vec::with_capacity(SEEDS.len());
    let mut rand_regrets = Vec::with_capacity(SEEDS.len());

    for &seed in &SEEDS {
        let base = BoepConfig::seeded(seed);
        let mut coord = BoepCoord::new(bounds);
        for t in 0..BUDGET {
            let cand = coord.ask(seed.wrapping_mul(1000) + t as u64, &base);
            assert!(bounds.contains(&cand), "candidate escaped bounds at t={t}");
            let y = boep_nll(&cand);
            coord = coord.tell(&cand, y);
        }
        let (_, k_best) = coord
            .best()
            .expect("krig coordinator must find finite trial");
        krig_regrets.push((k_best - OPT_NLL).max(0.0));

        // Matched-budget uniform random search over the same CoordBounds.
        let r_key = Key::new(seed).fold(0x5241_4E44_u64);
        let mut r_best = f64::INFINITY;
        for t in 0..BUDGET {
            let tk = r_key.fold(t as u64);
            let mut u = [0.0; COORD_DIM];
            for (d, slot) in u.iter_mut().enumerate() {
                *slot = tk.fold(d as u64).uniform();
            }
            let cand = bounds.decode(&u, &base);
            let y = boep_nll(&cand);
            if y.is_finite() && y < r_best {
                r_best = y;
            }
        }
        rand_regrets.push((r_best - OPT_NLL).max(0.0));
    }

    let k_mean = krig_regrets.iter().sum::<f64>() / krig_regrets.len() as f64;
    let k_med = vec_med(&krig_regrets);
    let k_iqr = vec_iqr(&krig_regrets);

    let r_mean = rand_regrets.iter().sum::<f64>() / rand_regrets.len() as f64;
    let r_med = vec_med(&rand_regrets);
    let r_iqr = vec_iqr(&rand_regrets);

    println!(
        "coord_regret (5 seeds, budget={BUDGET}):\n  BoepCoord: mean={k_mean:.5}, median={k_med:.5}, IQR={k_iqr:.5}, per_seed={krig_regrets:.5?}\n  Random:    mean={r_mean:.5}, median={r_med:.5}, IQR={r_iqr:.5}, per_seed={rand_regrets:.5?}"
    );

    assert!(
        k_mean < r_mean,
        "BoepCoord mean regret ({k_mean:.5}) must beat Random ({r_mean:.5})"
    );
    assert!(
        k_med < r_med,
        "BoepCoord median regret ({k_med:.5}) must beat Random ({r_med:.5})"
    );
}
