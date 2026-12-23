//! Non-myopic two-step Bellman Expected Improvement acquisition
//! (`baux.lookahead`).
//!
//! Combines two peer-reviewed formulations specialized to ENN's associative
//! top-$k$ neighbor semilattice (`[BJS25]`):
//! - **BINOCULARS horizon-$H$ Kriging-Believer batch shortlist** (`[JCG+20]`,
//!   Jiang, Chai, González & Garnett, ICML 2020; `[GLC10]`, Ginsbourger, Le
//!   Riche & Carraro, 2010): constructs candidate $q$-batches from a
//!   longer-horizon ($H \ge 2q$) sequential Expected-Improvement design via
//!   analytical ENN precision updates, avoiding noisy boundary Thompson draws.
//! - **Two-Step Lookahead Expected Improvement** (`[WF19]`, Wu & Frazier,
//!   NeurIPS 2019): evaluates exact Gauss-Hermite quadrature ($q = 1$) or
//!   orthogonal Latin-Hypercube Normal QMC with Common Random Numbers ($q > 1$)
//!   over stage-2 frontier Expected Improvement in $O(Q \cdot q \cdot D)$ time,
//!   independent of history length $N$.

use std::collections::HashSet;

use baux::semantics::neighbor::DistanceMetric;
use baux::semantics::neighbor::simd::{simd_l2, simd_scaled};
use ndarray::{Array2, Array3};

use super::selection::{CandidateSegment, pick_ucb};
use crate::candidates::{PullPool, materialize_selected};
use crate::error::{ENNError, EPS_VAR};
use crate::hash::Prng;
use crate::index::IndexDriver;
use crate::model::ENN;
use crate::optimizer::BayesOptimizer;
use crate::optimizer_config::LookaheadSpec;
use crate::params::ENNParams;
use crate::surrogate::{ENNSurrogate, SurrogatePrediction, predict_pool};

mod quadrature;
mod score;

pub(crate) use quadrature::gauss_ei;
#[cfg(test)]
use quadrature::gh_rule;
use quadrature::make_shocks;
use score::{eval_cow, eval_fast};
#[cfg(test)]
use score::{score_cow, score_fast};

const MAX_PROBES: usize = 128;
const MAX_SHORTLIST: usize = 160;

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

fn rank_shortlist(
    pred: &SurrogatePrediction,
    y_best: f64,
    beta_eff: f64,
    short_n: usize,
) -> Vec<usize> {
    let mut ranked: Vec<(f64, f64, usize)> = (0..pred.mu.nrows())
        .map(|i| {
            let mu = pred.mu[[i, 0]];
            let se = pred.se[[i, 0]].max(0.0);
            (gauss_ei(mu, beta_eff * se, y_best), mu + beta_eff * se, i)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked.into_iter().take(short_n).map(|r| r.2).collect()
}

fn next_slot(
    short_idx: &[usize],
    chosen: &[bool],
    prec: &[f64],
    pred: &SurrogatePrediction,
    y_scale2: f64,
    beta_eff: f64,
    y_best: f64,
) -> Option<usize> {
    let mut best_s = None;
    let mut best_score = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (s, &idx) in short_idx.iter().enumerate() {
        if chosen[s] {
            continue;
        }
        let mu = pred.mu[[idx, 0]];
        let se = (y_scale2 / prec[s]).max(0.0).sqrt();
        let cand_score = (gauss_ei(mu, beta_eff * se, y_best), mu + beta_eff * se);
        if cand_score.0 > best_score.0
            || (cand_score.0 == best_score.0 && cand_score.1 > best_score.1)
        {
            best_score = cand_score;
            best_s = Some(s);
        }
    }
    best_s
}

/// Construct a BINOCULARS long-horizon batch of size `horizon_len` via
/// sequential Kriging-Believer Expected Improvement (`[JCG+20]`, `[GLC10]`),
/// using ENN's exact additive neighbor precision update.
fn kb_horizon<P: PullPool + ?Sized>(
    pool: &P,
    model: &ENN,
    params: &ENNParams,
    pred: &SurrogatePrediction,
    y_best: f64,
    beta: f64,
    horizon_len: usize,
) -> Vec<usize> {
    let n_cand = pred.mu.nrows();
    let target_h = horizon_len.min(n_cand);
    if target_h == 0 {
        return Vec::new();
    }
    let short_n = (target_h * 4).clamp(64, MAX_SHORTLIST).min(n_cand);
    let beta_eff = beta.max(0.1);
    let short_idx = rank_shortlist(pred, y_best, beta_eff, short_n);
    let x_short = materialize_selected(pool, &short_idx);
    let xs = x_short.as_slice().expect("x_short contiguous");
    let d = model.num_dim();
    let sc_slice = model
        .scales_x()
        .then(|| model.x_scale.as_slice().expect("x_scale contiguous"));
    let y_scale2 = (model.output_scale()[0] * model.output_scale()[0]).max(EPS_VAR);
    let mut prec: Vec<f64> = short_idx
        .iter()
        .map(|&idx| {
            let se = pred.se[[idx, 0]].max(1e-9);
            y_scale2 / (se * se)
        })
        .collect();
    let mut chosen = vec![false; short_n];
    let mut horizon = Vec::with_capacity(target_h);

    for _ in 0..target_h {
        let Some(sel) = next_slot(&short_idx, &chosen, &prec, pred, y_scale2, beta_eff, y_best)
        else {
            break;
        };
        chosen[sel] = true;
        horizon.push(short_idx[sel]);
        let x_sel = &xs[sel * d..(sel + 1) * d];
        for s in 0..short_n {
            if !chosen[s] {
                let x_cur = &xs[s * d..(s + 1) * d];
                let d2 = match sc_slice {
                    Some(sc) => simd_scaled(x_cur, x_sel, sc),
                    None => simd_l2(x_cur, x_sel),
                };
                prec[s] += 1.0 / (EPS_VAR + params.epistemic_scale * d2 + params.aleatoric_scale);
            }
        }
    }
    horizon
}

/// Build stage-2 frontier probes ranked by Expected Improvement and posterior
/// mean (`[WF19]`).
fn build_probes(
    batches: &[Vec<usize>],
    pred: &SurrogatePrediction,
    y_best: f64,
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

    let by_ei = rank_shortlist(pred, y_best, beta.max(0.1), n);
    let two_thirds = ((target - probes.len()) * 2).div_ceil(3);
    let mut added_ei = 0;
    for idx in by_ei {
        if added_ei >= two_thirds || probes.len() >= target {
            break;
        }
        if seen.insert(idx) {
            probes.push(idx);
            added_ei += 1;
        }
    }

    let mut by_mu: Vec<(f64, usize)> = (0..n).map(|i| (pred.mu[[i, 0]], i)).collect();
    by_mu.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, idx) in by_mu {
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
fn build_batches<P: PullPool + ?Sized>(
    optimizer: &BayesOptimizer,
    model: &ENN,
    params: &ENNParams,
    pool: &P,
    pred: &SurrogatePrediction,
    seg: &[CandidateSegment; 1],
    y_best: f64,
    spec: LookaheadSpec,
    q: usize,
    rng: Prng,
) -> Result<(Vec<Vec<usize>>, Prng), ENNError> {
    let num_b = spec.num_batches.max(2);
    let horizon_len = (num_b * q).clamp(2 * q, 48).min(pool.num_candidates());
    let horizon = kb_horizon(pool, model, params, pred, y_best, spec.beta, horizon_len);

    let mut raw = Vec::with_capacity(num_b + 4);
    let (base_ucb, rng) = pick_ucb(optimizer, pred, seg, spec.beta, rng)?;
    raw.push(base_ucb.clone());
    if horizon.len() >= q {
        raw.push(horizon[..q].to_vec());
    }
    let (low_ucb, rng) = pick_ucb(optimizer, pred, seg, (spec.beta * 0.25).max(1e-3), rng)?;
    raw.push(low_ucb);
    let (high_ucb, rng) = pick_ucb(optimizer, pred, seg, spec.beta * 1.75, rng)?;
    raw.push(high_ucb);

    if q >= 2 && base_ucb.len() == q {
        let keep = q - 1;
        for &h_cand in &horizon {
            if raw.len() >= num_b + 3 {
                break;
            }
            if !base_ucb[..keep].contains(&h_cand) {
                let mut anchored = Vec::with_capacity(q);
                anchored.extend_from_slice(&base_ucb[..keep]);
                anchored.push(h_cand);
                raw.push(anchored);
            }
        }
    } else if q == 1 {
        for &h_cand in &horizon {
            if raw.len() >= num_b + 3 {
                break;
            }
            raw.push(vec![h_cand]);
        }
    }

    let mut batches = dedup_batches(raw);
    batches.truncate(num_b);
    Ok((batches, rng))
}

fn build_draws<P: PullPool + ?Sized>(
    pool: &P,
    pred: &SurrogatePrediction,
    batches: &[Vec<usize>],
    z_crn: &Array2<f64>,
    m_fant: usize,
) -> (Vec<Array2<f64>>, Vec<Array3<f64>>) {
    let mut batch_mats = Vec::with_capacity(batches.len());
    let mut batch_draws = Vec::with_capacity(batches.len());
    for b in batches {
        let xb = materialize_selected(pool, b);
        let mut draws = Array3::<f64>::zeros((m_fant, b.len(), 1));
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
    (batch_mats, batch_draws)
}

fn supports_fast(model: &ENN) -> bool {
    model.backend_driver() == IndexDriver::Exact
        && model.geometry() == DistanceMetric::Euclidean
        && model.uncertainty_law() == baux::semantics::neighbor::UncertaintyLaw::InversePrecision
        && !model.bounded_outputs()
        && model.stiefel.is_none()
        && model.affine.is_none()
        && matches!(model.backend.memory_logs(), Some((_, _, None)))
}

/// Select `num_arms` candidates from `pool` via BINOCULARS horizon shortlisting
/// (`[JCG+20]`) + Wu-Frazier two-step Bellman Expected Improvement (`[WF19]`).
pub(super) fn select_lookahead<P: PullPool + ?Sized>(
    optimizer: &BayesOptimizer,
    enn: &ENNSurrogate,
    pool: &P,
    num_arms: usize,
    spec: LookaheadSpec,
    rng: Prng,
) -> Result<(Vec<usize>, Prng), ENNError> {
    let n_cand = pool.num_candidates();
    let q = num_arms.min(n_cand);
    if q == 0 {
        return Ok((Vec::new(), rng));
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

    let y_best = optimizer.y_scalar().map(|y| y[0]).unwrap_or_else(|| {
        (0..pred.mu.nrows())
            .map(|i| pred.mu[[i, 0]])
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let params = enn.resolved_params()?;
    let (mut batches, rng) = build_batches(
        optimizer, model, &params, pool, &pred, &seg, y_best, spec, q, rng,
    )?;
    if batches.len() <= 1 {
        return Ok((batches.into_iter().next().unwrap_or_default(), rng));
    }

    let probe_idx = build_probes(&batches, &pred, y_best, spec.beta, MAX_PROBES);
    let x_probe = materialize_selected(pool, &probe_idx);
    let m_fant = spec.num_fantasies.max(1);
    let (z_crn, weights, rng) = make_shocks(m_fant, q, rng);
    let (batch_mats, batch_draws) = build_draws(pool, &pred, &batches, &z_crn, m_fant);

    let values = if supports_fast(model) {
        eval_fast(
            model,
            &params,
            enn.config().adapt_neighbors,
            &x_probe,
            &batch_mats,
            &batch_draws,
            &weights,
            y_best,
        )?
    } else {
        eval_cow(enn, &x_probe, &batch_mats, &batch_draws, &weights, y_best)?
    };

    let best_b = values
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map_or(0, |(idx, _)| idx);
    Ok((batches.swap_remove(best_b), rng))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surrogate::ENNSurrogateConfig;
    use ndarray::array;

    #[test]
    fn gh_moments() {
        for m in 1..=6 {
            let rule = gh_rule(m).unwrap();
            let w_sum: f64 = rule.iter().map(|&(_, w)| w).sum();
            let m1: f64 = rule.iter().map(|&(z, w)| w * z).sum();
            assert!((w_sum - 1.0).abs() < 1e-14, "m={m} w_sum={w_sum}");
            assert!(m1.abs() < 1e-14, "m={m} m1={m1}");
            if m >= 2 {
                let m2: f64 = rule.iter().map(|&(z, w)| w * z * z).sum();
                assert!((m2 - 1.0).abs() < 1e-13, "m={m} m2={m2}");
            }
            if m >= 3 {
                let m4: f64 = rule.iter().map(|&(z, w)| w * z.powi(4)).sum();
                assert!((m4 - 3.0).abs() < 1e-12, "m={m} m4={m4}");
            }
            if m >= 4 {
                let m6: f64 = rule.iter().map(|&(z, w)| w * z.powi(6)).sum();
                assert!((m6 - 15.0).abs() < 1e-11, "m={m} m6={m6}");
            }
        }
    }

    #[test]
    fn semilattice_parity() {
        let train_x =
            Array2::from_shape_fn((60, 8), |(i, j)| ((i * 19 + j * 11) % 53) as f64 / 53.0);
        let train_y = Array2::from_shape_fn((60, 1), |(i, _)| ((i as f64) * 0.17).sin());
        let rng = Prng::from_seed(77);
        let (sur, rng) = ENNSurrogate::new(ENNSurrogateConfig {
            k: 6,
            scale_x: true,
            adapt_neighbors: true,
            num_candidates: 8,
            num_samples: 4,
            ..Default::default()
        })
        .fit(&train_x.view(), &train_y.view(), None, rng)
        .unwrap();

        let model = sur.model().unwrap();
        let params = sur.resolved_params().unwrap();
        let x_probe =
            Array2::from_shape_fn((20, 8), |(i, j)| ((i * 7 + j * 13) % 41) as f64 / 41.0);
        let x_batch = array![
            [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85],
            [0.82, 0.72, 0.62, 0.52, 0.42, 0.32, 0.22, 0.12]
        ];
        let (z_crn, weights, _rng) = make_shocks(5, 2, rng);
        let mut draws = ndarray::Array3::<f64>::zeros((5, 2, 1));
        for f in 0..5 {
            draws[[f, 0, 0]] = 0.2 + 0.3 * z_crn[[f, 0]];
            draws[[f, 1, 0]] = -0.1 + 0.25 * z_crn[[f, 1]];
        }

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
            model, &params, true, &x_probe, &base_top, &x_batch, &draws, &weights, 0.9,
        );
        let v_cow = score_cow(&sur, &x_probe, &x_batch, &draws, &weights, 0.9).unwrap();
        assert!(v_fast.is_finite() && v_cow.is_finite());
        assert!(
            (v_fast - v_cow).abs() < 0.02,
            "v_fast={v_fast} vs v_cow={v_cow}"
        );
    }
}
