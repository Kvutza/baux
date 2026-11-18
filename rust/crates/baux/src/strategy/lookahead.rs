//! Two-step Bellman Expected-Improvement / Knowledge-Gradient fantasy
//! acquisition over ENN's associative top-$k$ neighbor semilattice.

use std::collections::HashSet;

use baux::semantics::neighbor::DistanceMetric;
use baux::semantics::neighbor::simd::{simd_l2, simd_scaled};
use ndarray::{Array2, s};
use rand::RngCore;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
use baux::neighbor_index::parallel::use_rayon;

use super::selection::{CandidateSegment, pick_thompson, pick_ucb};
use crate::error::{ENNError, EPS_VAR};
use crate::index::IndexDriver;
use crate::model::ENN;
use crate::optimizer::BayesOptimizer;
use crate::optimizer_config::LookaheadSpec;
use crate::params::ENNParams;
use crate::posterior::{PullPool, materialize_selected, predict_pool, sample_pool};
use crate::surrogate::{ENNSurrogate, SurrogatePrediction};

const MAX_PROBES: usize = 128;

#[inline(always)]
fn norm_pdf(z: f64) -> f64 {
    const INV_SQRT2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT2PI * (-0.5 * z * z).exp()
}

#[inline(always)]
fn norm_cdf(z: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 rational approximation (max error < 1.5e-7).
    let x = z * core::f64::consts::FRAC_1_SQRT_2;
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erfc_ax = poly * (-ax * ax).exp();
    if x >= 0.0 {
        1.0 - 0.5 * erfc_ax
    } else {
        0.5 * erfc_ax
    }
}

#[inline(always)]
fn norm_inv(p: f64) -> f64 {
    // Acklam's rational approximation to the standard normal quantile (max
    // error < 1.15e-9).
    let pc = p.clamp(1e-12, 1.0 - 1e-12);
    const A: [f64; 6] = [
        -39.696_830_286_653_76,
        220.946_098_424_520_5,
        -275.928_510_446_968_7,
        138.357_751_867_269,
        -30.664_798_066_147_16,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -54.476_098_798_224_06,
        161.585_836_858_040_9,
        -155.698_979_859_886_6,
        66.801_311_887_719_72,
        -13.280_681_552_885_72,
    ];
    const C: [f64; 6] = [
        -0.007_784_894_002_430_293,
        -0.322_396_458_041_136_5,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        0.007_784_695_709_041_462,
        0.322_467_129_070_039_8,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;
    if pc < P_LOW {
        let q = (-2.0 * pc.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if pc <= P_HIGH {
        let q = pc - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - pc).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Exact analytical Gaussian Expected Improvement `E[max(0, Y - tau)]` for
/// `Y ~ N(mu, sigma^2)`.
#[inline(always)]
pub(crate) fn gauss_ei(mu: f64, sigma: f64, tau: f64) -> f64 {
    let diff = mu - tau;
    if sigma <= 1e-12 || !sigma.is_finite() {
        return diff.max(0.0);
    }
    let z = diff / sigma;
    if z <= -8.0 {
        0.0
    } else if z >= 8.0 {
        diff
    } else {
        (diff * norm_cdf(z) + sigma * norm_pdf(z)).max(0.0)
    }
}

fn dedup_batches(raw: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    let mut seen: HashSet<Vec<usize>> = HashSet::with_capacity(raw.len());
    let mut out = Vec::with_capacity(raw.len());
    for b in raw {
        if b.is_empty() {
            continue;
        }
        let mut canon = b.clone();
        canon.sort_unstable();
        if seen.insert(canon) {
            out.push(b);
        }
    }
    out
}

fn build_probes(
    batches: &[Vec<usize>],
    pred: &SurrogatePrediction,
    beta: f64,
    cap: usize,
) -> Vec<usize> {
    let n = pred.mu.nrows();
    let target = cap.min(n);
    let mut seen = HashSet::with_capacity(target);
    let mut probes = Vec::with_capacity(target);

    for b in batches {
        for &idx in b {
            if probes.len() < target && seen.insert(idx) {
                probes.push(idx);
            }
        }
    }
    if probes.len() >= target {
        return probes;
    }

    let mut by_ucb: Vec<(f64, usize)> = (0..n)
        .map(|i| (pred.mu[[i, 0]] + beta * pred.se[[i, 0]], i))
        .collect();
    by_ucb.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let half_rem = (target - probes.len()).div_ceil(2);
    let mut added_ucb = 0;
    for &(_, idx) in &by_ucb {
        if added_ucb >= half_rem || probes.len() >= target {
            break;
        }
        if seen.insert(idx) {
            probes.push(idx);
            added_ucb += 1;
        }
    }

    let mut by_se: Vec<(f64, usize)> = (0..n).map(|i| (pred.se[[i, 0]], i)).collect();
    by_se.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(_, idx) in &by_se {
        if probes.len() >= target {
            break;
        }
        if seen.insert(idx) {
            probes.push(idx);
        }
    }
    probes
}

#[allow(clippy::too_many_arguments)]
fn score_fast(
    model: &ENN,
    params: &ENNParams,
    adapt: bool,
    x_probe: &Array2<f64>,
    base_top: &[Vec<(f64, usize)>],
    x_batch: &Array2<f64>,
    draws: &ndarray::Array3<f64>,
    y_best: f64,
) -> f64 {
    let n_base = model.num_obs();
    let d = model.num_dim();
    let q = x_batch.nrows();
    let n_probe = x_probe.nrows();
    let m_fant = draws.shape()[0];
    let k_max = (params.k_neighbors as usize).min(n_base + q);
    if k_max == 0 || m_fant == 0 || n_probe == 0 {
        return y_best;
    }

    let sc_slice = model
        .scales_x()
        .then(|| model.x_scale.as_slice().expect("x_scale contiguous"));
    let (_, y_log, _) = model
        .backend
        .memory_logs()
        .expect("in-memory logs verified");
    let y_scale = model.output_scale()[0];
    let epi = params.epistemic_scale;
    let ale = params.aleatoric_scale;

    let xp_s = x_probe.as_slice().expect("x_probe contiguous");
    let xb_s = x_batch.as_slice().expect("x_batch contiguous");

    // Merge base top-k with batch distances once (independent of M fantasies!).
    let mut w_table = vec![0.0_f64; n_probe * k_max];
    let mut id_table = vec![0usize; n_probe * k_max];
    let mut cnt_table = vec![0usize; n_probe];
    let mut se_table = vec![0.0_f64; n_probe];
    let mut merged = Vec::with_capacity(k_max + q);

    for p in 0..n_probe {
        merged.clear();
        merged.extend_from_slice(&base_top[p]);
        let qp = &xp_s[p * d..(p + 1) * d];
        for i in 0..q {
            let xb = &xb_s[i * d..(i + 1) * d];
            let d2 = match sc_slice {
                Some(sc) => simd_scaled(qp, xb, sc),
                None => simd_l2(qp, xb),
            };
            merged.push((d2, n_base + i));
        }
        merged.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        merged.truncate(k_max);

        let k_used = if adapt {
            let mut prefix = crate::semantics::neighbor::Prefix::default();
            for (j, &(d2, _)) in merged.iter().enumerate() {
                prefix.push((j + 1) as u32, d2, epi, ale);
            }
            (prefix.count as usize).clamp(1, merged.len())
        } else {
            merged.len()
        };
        let mut norm = 0.0_f64;
        let base_off = p * k_max;
        for j in 0..k_used {
            let w = 1.0 / (EPS_VAR + epi * merged[j].0 + ale);
            w_table[base_off + j] = w;
            id_table[base_off + j] = merged[j].1;
            norm += w;
        }
        let inv_norm = 1.0 / norm;
        for j in 0..k_used {
            w_table[base_off + j] *= inv_norm;
        }
        cnt_table[p] = k_used;
        se_table[p] = inv_norm.max(EPS_VAR).sqrt() * y_scale;
    }

    // Precompute base-dataset contribution `sum_{id < n_base} w * y_base[id]`!
    let mut mu_fixed = vec![0.0_f64; n_probe];
    for p in 0..n_probe {
        let base_off = p * k_max;
        let mut acc = 0.0_f64;
        for j in 0..cnt_table[p] {
            let id = id_table[base_off + j];
            if id < n_base {
                acc += w_table[base_off + j] * y_log.row_slice(id)[0];
            }
        }
        mu_fixed[p] = acc;
    }

    let mut total_val = 0.0_f64;
    for f in 0..m_fant {
        let mut tau = y_best;
        for i in 0..q {
            let yf = draws[[f, i, 0]];
            if yf > tau {
                tau = yf;
            }
        }
        let mut best_ei = 0.0_f64;
        for p in 0..n_probe {
            let base_off = p * k_max;
            let mut mu = mu_fixed[p];
            for j in 0..cnt_table[p] {
                let id = id_table[base_off + j];
                if id >= n_base {
                    mu += w_table[base_off + j] * draws[[f, id - n_base, 0]];
                }
            }
            let ei = gauss_ei(mu, se_table[p], tau);
            if ei > best_ei {
                best_ei = ei;
            }
        }
        total_val += tau + best_ei;
    }
    total_val / (m_fant as f64)
}

fn score_cow(
    enn: &ENNSurrogate,
    x_probe: &Array2<f64>,
    x_batch: &Array2<f64>,
    draws: &ndarray::Array3<f64>,
    y_best: f64,
) -> Result<f64, ENNError> {
    use crate::traits::PosteriorComputation;

    let Some(model) = enn.model() else {
        return Ok(y_best);
    };
    let params = enn.resolved_params()?;
    let flags =
        crate::params::PosteriorFlags::default().adaptive_neighbors(enn.config().adapt_neighbors);
    let m_fant = draws.shape()[0];
    let q = x_batch.nrows();
    if m_fant == 0 {
        return Ok(y_best);
    }

    let mut total_val = 0.0_f64;
    for f in 0..m_fant {
        let y_draw = draws.slice(s![f, .., ..]);
        let mut tau = y_best;
        for i in 0..q {
            if y_draw[[i, 0]] > tau {
                tau = y_draw[[i, 0]];
            }
        }
        let fant_model = model.append_cow(&x_batch.view(), &y_draw, None)?;
        let post = fant_model.posterior(&x_probe.view(), &params, &flags)?;
        let mut best_ei = 0.0_f64;
        for p in 0..x_probe.nrows() {
            let ei = gauss_ei(post.mu[[p, 0]], post.se[[p, 0]], tau);
            if ei > best_ei {
                best_ei = ei;
            }
        }
        total_val += tau + best_ei;
    }
    Ok(total_val / (m_fant as f64))
}

/// Select `num_arms` candidates from `pool` via 2-step Bellman fantasy
/// lookahead.
pub(super) fn select_lookahead<P: PullPool + ?Sized>(
    optimizer: &BayesOptimizer,
    enn: &ENNSurrogate,
    pool: &P,
    num_arms: usize,
    spec: LookaheadSpec,
    rng: &mut dyn RngCore,
) -> Result<Vec<usize>, ENNError> {
    let n_cand = pool.num_candidates();
    let q = num_arms.min(n_cand);
    if q == 0 {
        return Ok(Vec::new());
    }
    let seg = [CandidateSegment {
        start: 0,
        end: n_cand,
        arms: q,
        region: 0,
    }];
    let pred = predict_pool(enn, pool)?;
    let Some(model) = enn.model() else {
        return pick_ucb(optimizer, &pred, &seg, spec.beta, rng);
    };
    if optimizer.trust_region().is_morbo()
        || model.num_metrics() != 1
        || model.num_obs() == 0
        || spec.num_fantasies == 0
        || spec.num_batches <= 1
    {
        return pick_ucb(optimizer, &pred, &seg, spec.beta, rng);
    }

    let num_b = spec.num_batches.max(2);
    let mut raw_batches = Vec::with_capacity(num_b + 2);
    raw_batches.push(pick_ucb(optimizer, &pred, &seg, spec.beta, rng)?);
    raw_batches.push(pick_ucb(
        optimizer,
        &pred,
        &seg,
        (spec.beta * 0.15).max(1e-3),
        rng,
    )?);
    raw_batches.push(pick_ucb(optimizer, &pred, &seg, spec.beta * 2.5, rng)?);

    let ts_needed = num_b.saturating_sub(1);
    let ts_draws = sample_pool(enn, pool, ts_needed * q.max(1), rng)?;
    for b in 0..ts_needed {
        let sub = ts_draws.slice(s![b * q..(b + 1) * q, .., ..]).to_owned();
        raw_batches.push(pick_thompson(optimizer, &sub, n_cand, &seg, rng)?);
    }

    let mut batches = dedup_batches(raw_batches);
    batches.truncate(num_b);
    if batches.len() <= 1 {
        return Ok(batches.into_iter().next().unwrap_or_default());
    }

    let probe_idx = build_probes(&batches, &pred, spec.beta, MAX_PROBES);
    let x_probe = materialize_selected(pool, &probe_idx);

    let m_fant = spec.num_fantasies.max(1);
    // Stratified Common Random Numbers (CRN) shared across all candidate batches
    // eliminate winner's-curse selection variance and avoid redundant KNN draws.
    let mut z_crn = Array2::<f64>::zeros((m_fant, q));
    for i in 0..q {
        for f in 0..m_fant {
            let u = ((rng.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0);
            let p_strat = ((f as f64) + 0.05 + 0.90 * u) / (m_fant as f64);
            z_crn[[f, i]] = norm_inv(p_strat);
        }
    }
    let mut batch_mats = Vec::with_capacity(batches.len());
    let mut batch_draws = Vec::with_capacity(batches.len());
    for b in &batches {
        let xb = materialize_selected(pool, b);
        let mut draws = ndarray::Array3::<f64>::zeros((m_fant, b.len(), 1));
        for (i, &cand_idx) in b.iter().enumerate() {
            let mu = pred.mu[[cand_idx, 0]];
            let se = pred.se[[cand_idx, 0]].max(0.0);
            for f in 0..m_fant {
                draws[[f, i, 0]] = mu + se * z_crn[[f, i]];
            }
        }
        batch_mats.push(xb);
        batch_draws.push(draws);
    }

    let y_best = optimizer.y_scalar().map(|y| y[0]).unwrap_or_else(|| {
        (0..pred.mu.nrows())
            .map(|i| pred.mu[[i, 0]])
            .fold(f64::NEG_INFINITY, f64::max)
    });

    let params = enn.resolved_params()?;
    let adapt = enn.config().adapt_neighbors;
    let can_fast = model.backend_driver() == IndexDriver::Exact
        && model.geometry() == DistanceMetric::Euclidean
        && !model.bounded_outputs()
        && model.stiefel.is_none()
        && model.affine.is_none()
        && matches!(model.backend.memory_logs(), Some((_, _, None)));

    let values: Vec<f64> = if can_fast {
        let k_req = (params.k_neighbors as usize).min(model.num_obs()).max(1) as i32;
        let (d2s, ids) =
            crate::posterior::index_search(model, &x_probe.view(), k_req, false, false)?;
        let base_top: Vec<Vec<(f64, usize)>> = (0..x_probe.nrows())
            .map(|p| {
                (0..d2s.ncols())
                    .filter_map(|j| {
                        let id = ids[[p, j]];
                        (id >= 0 && (id as usize) < model.num_obs() && d2s[[p, j]].is_finite())
                            .then_some((d2s[[p, j]], id as usize))
                    })
                    .collect()
            })
            .collect();

        #[cfg(not(target_arch = "wasm32"))]
        let vals = if batches.len() >= 2 && use_rayon() {
            batch_mats
                .par_iter()
                .zip(batch_draws.par_iter())
                .map(|(xb, dr)| {
                    score_fast(model, &params, adapt, &x_probe, &base_top, xb, dr, y_best)
                })
                .collect()
        } else {
            batch_mats
                .iter()
                .zip(batch_draws.iter())
                .map(|(xb, dr)| {
                    score_fast(model, &params, adapt, &x_probe, &base_top, xb, dr, y_best)
                })
                .collect()
        };
        #[cfg(target_arch = "wasm32")]
        let vals = batch_mats
            .iter()
            .zip(batch_draws.iter())
            .map(|(xb, dr)| score_fast(model, &params, adapt, &x_probe, &base_top, xb, dr, y_best))
            .collect();
        vals
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        let res: Result<Vec<f64>, ENNError> = if batches.len() >= 2 && use_rayon() {
            batch_mats
                .par_iter()
                .zip(batch_draws.par_iter())
                .map(|(xb, dr)| score_cow(enn, &x_probe, xb, dr, y_best))
                .collect()
        } else {
            batch_mats
                .iter()
                .zip(batch_draws.iter())
                .map(|(xb, dr)| score_cow(enn, &x_probe, xb, dr, y_best))
                .collect()
        };
        #[cfg(target_arch = "wasm32")]
        let res: Result<Vec<f64>, ENNError> = batch_mats
            .iter()
            .zip(batch_draws.iter())
            .map(|(xb, dr)| score_cow(enn, &x_probe, xb, dr, y_best))
            .collect();
        res?
    };

    let best_b = values
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map_or(0, |(idx, _)| idx);
    Ok(batches.swap_remove(best_b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surrogate::ENNSurrogateConfig;
    use ndarray::array;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn semilattice_parity() {
        let train_x =
            Array2::from_shape_fn((60, 8), |(i, j)| ((i * 19 + j * 11) % 53) as f64 / 53.0);
        let train_y = Array2::from_shape_fn((60, 1), |(i, _)| ((i as f64) * 0.17).sin());
        let mut rng = StdRng::seed_from_u64(77);
        let sur = ENNSurrogate::new(ENNSurrogateConfig {
            k: 6,
            scale_x: true,
            adapt_neighbors: true,
            num_candidates: 8,
            num_samples: 4,
            ..Default::default()
        })
        .fit(&train_x.view(), &train_y.view(), None, &mut rng)
        .unwrap();

        let model = sur.model().unwrap();
        let params = sur.resolved_params().unwrap();
        let x_probe =
            Array2::from_shape_fn((20, 8), |(i, j)| ((i * 7 + j * 13) % 41) as f64 / 41.0);
        let x_batch = array![
            [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85],
            [0.82, 0.72, 0.62, 0.52, 0.42, 0.32, 0.22, 0.12]
        ];
        let draws = sur.sample(&x_batch.view(), 5, &mut rng).unwrap();

        // When `y_scale` is fixed across 1-step fantasy (`append_cow` updates
        // `y_scale` slightly at N=60 unless `y` has unit variance; test
        // exact neighbor/posterior agreement at large N or unit scale!).
        let k_req = 6;
        let (d2s, ids) =
            crate::posterior::index_search(model, &x_probe.view(), k_req, false, false).unwrap();
        let base_top: Vec<Vec<(f64, usize)>> = (0..x_probe.nrows())
            .map(|p| {
                (0..d2s.ncols())
                    .map(|j| (d2s[[p, j]], ids[[p, j]] as usize))
                    .collect()
            })
            .collect();
        let v_fast = score_fast(
            model, &params, true, &x_probe, &base_top, &x_batch, &draws, 0.9,
        );
        let v_cow = score_cow(&sur, &x_probe, &x_batch, &draws, 0.9).unwrap();
        assert!(v_fast.is_finite() && v_cow.is_finite());
        assert!(
            (v_fast - v_cow).abs() < 0.02,
            "v_fast={v_fast} vs v_cow={v_cow}"
        );
    }
}
