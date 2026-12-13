#![allow(unused_imports)]
use crate::error::ENNError;
use crate::hash::Prng;
use crate::semantics::optimizer::krig::{KrigConfig, KrigPred, LocalKrig, MAX_K, sq_dist};
use crate::surrogate_api::{BoxedSurrogate, Surrogate, SurrogatePrediction};
use ndarray::{Array1, Array2, Array3, ArrayView2};
use std::cmp::Ordering;

use ndarray::array;

use super::*;
use crate::optimizer_config::ENNSurrogateConfig;
use crate::semantics::optimizer::krig::KrigKernel;
use crate::surrogate::ENNSurrogate;

fn sample_box(n: usize, dim: usize, mut rng: Prng) -> (Array2<f64>, Prng) {
    let mut data = Vec::with_capacity(n * dim);
    for _ in 0..(n * dim) {
        let (next, word) = rng.next_u64();
        rng = next;
        let u = ((word >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        data.push(2.0 * u - 1.0);
    }
    (Array2::from_shape_vec((n, dim), data).unwrap(), rng)
}

fn eval_ellipsoid(x: &ArrayView2<f64>) -> Array2<f64> {
    let n = x.nrows();
    let d = x.ncols();
    let mut y = Array2::zeros((n, 1));
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..d {
            let frac = if d > 1 {
                j as f64 / (d - 1) as f64
            } else {
                0.0
            };
            let w = 10.0_f64.powf(3.0 * frac);
            let v = x[[i, j]];
            sum += w * v * v;
        }
        y[[i, 0]] = sum;
    }
    y
}

fn eval_rosenbrock(x: &ArrayView2<f64>) -> Array2<f64> {
    let n = x.nrows();
    let d = x.ncols();
    let mut y = Array2::zeros((n, 1));
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..(d - 1) {
            let z0 = 2.0 * x[[i, j]];
            let z1 = 2.0 * x[[i, j + 1]];
            let t1 = z1 - z0 * z0;
            let t2 = 1.0 - z0;
            sum += 100.0 * t1 * t1 + t2 * t2;
        }
        y[[i, 0]] = sum;
    }
    y
}

fn vec_median(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_unstable_by(|a, b| a.total_cmp(b));
    let mid = s.len() / 2;
    if s.len().is_multiple_of(2) {
        0.5 * (s[mid - 1] + s[mid])
    } else {
        s[mid]
    }
}

fn vec_iqr(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_unstable_by(|a, b| a.total_cmp(b));
    let q1 = s[s.len() / 4];
    let q3 = s[(3 * s.len()) / 4];
    q3 - q1
}

#[test]
fn krig_extrap() {
    // Linear trend f(x) = 2 * x_0 + 1 on [0, 1] -> max observed y_j = 3.0.
    let xs = array![
        [0.0, 0.0],
        [0.2, 0.0],
        [0.4, 0.0],
        [0.6, 0.0],
        [0.8, 0.0],
        [1.0, 0.0]
    ];
    let ys = array![[1.0], [1.4], [1.8], [2.2], [2.6], [3.0]];
    let max_y = 3.0;

    let krig = KrigSurrogate::new(KrigConfig {
        kernel: KrigKernel::Matern52,
        k: 6,
        lengthscale: 1.5,
        nugget: 1.0e-8,
        auto_tune: false,
    })
    .fit(&xs.view(), &ys.view())
    .unwrap();

    // Query outside the convex hull at x = [1.2, 0.0] (true y = 3.4).
    let q = [1.2, 0.0];
    let pred = krig.predict_one(&q).unwrap()[0];
    println!(
        "krig_extrap linear: max_y={max_y:.4}, true=3.4000, krig_mean={:.6}, krig_std={:.6}",
        pred.mean, pred.std
    );
    assert!(
        pred.mean > max_y + 0.2,
        "Kriging must escape convex hull (> {max_y}), got {}",
        pred.mean
    );

    // Quadratic trend f(x) = x_0^2 on [0, 1] -> max observed y_j = 1.0.
    let y_quad = array![[0.0], [0.04], [0.16], [0.36], [0.64], [1.0]];
    let krig = krig.fit(&xs.view(), &y_quad.view()).unwrap();
    let pred_q = krig.predict_one(&q).unwrap()[0];
    println!(
        "krig_extrap quad:   max_y=1.0000, true=1.4400, krig_mean={:.6}, krig_std={:.6}",
        pred_q.mean, pred_q.std
    );
    assert!(
        pred_q.mean > 1.2,
        "Kriging must escape quadratic convex hull (> 1.0), got {}",
        pred_q.mean
    );
}

#[test]
fn krig_duplicates() {
    let rng = Prng::from_seed(1337);
    let (x_base, rng) = sample_box(8, 4, rng);
    let y_base = Array2::from_shape_fn((8, 1), |(i, _)| {
        let mut s = 0.0;
        for c in 0..4 {
            let v = x_base[[i, c]];
            s += (c as f64 + 1.0) * v * v;
        }
        0.25 * s
    });

    // Duplicate row 0 ten times (10 total copies of row 0 -> 17 total rows
    // <= k = 32).
    let mut x_dup_rows = Vec::with_capacity(17 * 4);
    let mut y_dup_rows = Vec::with_capacity(17);
    for _ in 0..10 {
        for c in 0..4 {
            x_dup_rows.push(x_base[[0, c]]);
        }
        y_dup_rows.push(y_base[[0, 0]]);
    }
    for i in 1..8 {
        for c in 0..4 {
            x_dup_rows.push(x_base[[i, c]]);
        }
        y_dup_rows.push(y_base[[i, 0]]);
    }
    let x_dup = Array2::from_shape_vec((17, 4), x_dup_rows).unwrap();
    let y_dup = Array2::from_shape_vec((17, 1), y_dup_rows).unwrap();

    let cfg = KrigConfig {
        kernel: KrigKernel::Matern52,
        k: 32,
        lengthscale: 2.0,
        nugget: 1.0e-10,
        auto_tune: false,
    };
    let orig = KrigSurrogate::new(cfg)
        .fit(&x_base.view(), &y_base.view())
        .unwrap();

    let dup = KrigSurrogate::new(cfg)
        .fit(&x_dup.view(), &y_dup.view())
        .unwrap();

    let (queries, _) = sample_box(16, 4, rng);
    let (mu_a, sd_a) = orig.predict_batch(&queries.view()).unwrap();
    let (mu_b, sd_b) = dup.predict_batch(&queries.view()).unwrap();

    let mut max_mu_diff = 0.0_f64;
    let mut max_sd_diff = 0.0_f64;
    let mut max_ratio_err = 0.0_f64;
    for i in 0..queries.nrows() {
        let dm = (mu_a[[i, 0]] - mu_b[[i, 0]]).abs();
        let ds = (sd_a[[i, 0]] - sd_b[[i, 0]]).abs();
        let ratio = sd_b[[i, 0]] / sd_a[[i, 0]];
        max_mu_diff = max_mu_diff.max(dm);
        max_sd_diff = max_sd_diff.max(ds);
        max_ratio_err = max_ratio_err.max((ratio - 1.0).abs());
        assert!(
            dm < 1.0e-6,
            "duplicate mean drift at query {i}: orig={} dup={} diff={dm}",
            mu_a[[i, 0]],
            mu_b[[i, 0]]
        );
        assert!(
            ds < 1.0e-6,
            "duplicate std drift at query {i}: orig={} dup={} diff={ds}",
            sd_a[[i, 0]],
            sd_b[[i, 0]]
        );
    }
    println!(
        "krig_duplicates (10x copy): max_mu_diff={max_mu_diff:.3e}, max_sd_diff={max_sd_diff:.3e}, std_ratio=1.000±{max_ratio_err:.3e}"
    );
}

#[test]
fn krig_dubrule() {
    let rng = Prng::from_seed(2026);
    let k = 12usize;
    let dim = 4usize;
    let (xs, _) = sample_box(k, dim, rng);
    let ys = eval_rosenbrock(&xs.view());
    let x_flat: Vec<f64> = xs.iter().copied().collect();
    let y_vec: Vec<f64> = ys.iter().copied().collect();

    for kernel in [KrigKernel::Matern52, KrigKernel::SquaredExp] {
        let ell = 1.75;
        let nug = 1.0e-5;
        let full = LocalKrig::fit_flat(&x_flat, dim, k, &y_vec, kernel, ell, nug).unwrap();
        let loo = full.dubrule_loo();
        assert_eq!(loo.count, k);

        let mut max_err = 0.0_f64;
        for hold in 0..k {
            let mut sub_x = Vec::with_capacity((k - 1) * dim);
            let mut sub_y = Vec::with_capacity(k - 1);
            for i in 0..k {
                if i == hold {
                    continue;
                }
                sub_x.extend_from_slice(&x_flat[i * dim..(i + 1) * dim]);
                sub_y.push(y_vec[i]);
            }
            let sub = LocalKrig::fit_flat(&sub_x, dim, k - 1, &sub_y, kernel, ell, nug).unwrap();
            let q = &x_flat[hold * dim..(hold + 1) * dim];
            let brute_pred = sub.predict_point(&sub_x, dim, q).mean;
            let brute_err = y_vec[hold] - brute_pred;
            let diff = (loo.errors[hold] - brute_err).abs();
            max_err = max_err.max(diff);
            assert!(
                diff < 1.0e-9,
                "Dubrule LOO mismatch on {:?} fold {hold}: dubrule={} brute={} diff={diff}",
                kernel,
                loo.errors[hold],
                brute_err
            );
        }
        println!(
            "krig_dubrule {:?}: max_abs_diff={max_err:.3e}, loo_mse={:.6}",
            kernel, loo.mse
        );
    }
}

fn run_suite<F>(name: &str, dim: usize, f: F)
where
    F: Fn(&ArrayView2<f64>) -> Array2<f64>,
{
    const SEEDS: [u64; 5] = [11, 22, 33, 44, 55];
    const N_TRAIN: usize = 80;
    const N_TEST: usize = 40;

    let mut krig_rmses = Vec::with_capacity(SEEDS.len());
    let mut enn_rmses = Vec::with_capacity(SEEDS.len());

    for &seed in &SEEDS {
        let rng = Prng::from_seed(seed);
        let (x_train, rng) = sample_box(N_TRAIN, dim, rng);
        let y_train = f(&x_train.view());
        let (x_test, _) = sample_box(N_TEST, dim, rng);
        let y_test = f(&x_test.view());

        let krig = KrigSurrogate::new(KrigConfig {
            kernel: KrigKernel::Matern52,
            k: 16,
            lengthscale: 1.0,
            nugget: 1.0e-8,
            auto_tune: true,
        })
        .fit(&x_train.view(), &y_train.view())
        .unwrap();
        let (k_mu, _) = krig.predict_batch(&x_test.view()).unwrap();

        let enn_cfg = ENNSurrogateConfig {
            k: 16,
            num_candidates: 16,
            num_samples: 8,
            ..Default::default()
        };
        let (enn, _) = ENNSurrogate::new(enn_cfg)
            .fit(
                &x_train.view(),
                &y_train.view(),
                None,
                Prng::from_seed(seed),
            )
            .unwrap();
        let e_pred = enn.predict(&x_test.view()).unwrap();

        let mut k_sq = 0.0;
        let mut e_sq = 0.0;
        for i in 0..N_TEST {
            let yt = y_test[[i, 0]];
            let kd = k_mu[[i, 0]] - yt;
            let ed = e_pred.mu[[i, 0]] - yt;
            k_sq += kd * kd;
            e_sq += ed * ed;
        }
        krig_rmses.push((k_sq / N_TEST as f64).sqrt());
        enn_rmses.push((e_sq / N_TEST as f64).sqrt());
    }

    let k_mean = krig_rmses.iter().sum::<f64>() / krig_rmses.len() as f64;
    let e_mean = enn_rmses.iter().sum::<f64>() / enn_rmses.len() as f64;
    let k_med = vec_median(&krig_rmses);
    let e_med = vec_median(&enn_rmses);
    let k_iqr = vec_iqr(&krig_rmses);
    let e_iqr = vec_iqr(&enn_rmses);
    let ratio = e_mean / k_mean;
    println!(
        "krig_bench {name:<16} D={dim:<2} | Krig RMSE mean={k_mean:10.3} med={k_med:10.3} iqr={k_iqr:8.3} | ENN RMSE mean={e_mean:10.3} med={e_med:10.3} iqr={e_iqr:8.3} | gain={ratio:.2}x"
    );
    assert!(
        k_mean < e_mean && k_med < e_med,
        "{name} D={dim}: expected KrigSurrogate (mean={k_mean:.3}, med={k_med:.3}) to beat ENN (mean={e_mean:.3}, med={e_med:.3})"
    );
}

#[test]
fn krig_benchmark() {
    run_suite("Ellipsoid", 8, eval_ellipsoid);
    run_suite("Rosenbrock", 8, eval_rosenbrock);
    run_suite("Ellipsoid", 64, eval_ellipsoid);
    run_suite("Rosenbrock", 64, eval_rosenbrock);
}
