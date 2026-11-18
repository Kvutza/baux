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
use ndarray::{Array2, s};
use rand::RngCore;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
use baux::neighbor_index::parallel::use_rayon;

use super::selection::{CandidateSegment, pick_ucb};
use crate::error::{ENNError, EPS_VAR};
use crate::index::IndexDriver;
use crate::model::ENN;
use crate::optimizer::BayesOptimizer;
use crate::optimizer_config::LookaheadSpec;
use crate::params::ENNParams;
use crate::posterior::{PullPool, materialize_selected, predict_pool};
use crate::surrogate::{ENNSurrogate, SurrogatePrediction};

const MAX_PROBES: usize = 128;
const MAX_SHORTLIST: usize = 160;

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

/// Exact probabilist's Gauss-Hermite quadrature nodes and weights $(z_m, w_m)$
/// integrating $\mathbb{E}_{Z \sim \mathcal{N}(0,1)}[g(Z)] \approx \sum_m w_m
/// g(z_m)$ (`[WF19]`, Wu & Frazier, NeurIPS 2019).
fn gh_rule(m: usize) -> Option<Vec<(f64, f64)>> {
    match m {
        1 => Some(vec![(0.0, 1.0)]),
        2 => Some(vec![(-1.0, 0.5), (1.0, 0.5)]),
        3 => {
            let r = 3.0_f64.sqrt();
            Some(vec![(-r, 1.0 / 6.0), (0.0, 2.0 / 3.0), (r, 1.0 / 6.0)])
        }
        4 => {
            let s6 = 6.0_f64.sqrt();
            let z1 = (3.0 - s6).sqrt();
            let z2 = (3.0 + s6).sqrt();
            let w1 = (3.0 + s6) / 12.0;
            let w2 = (3.0 - s6) / 12.0;
            Some(vec![(-z2, w2), (-z1, w1), (z1, w1), (z2, w2)])
        }
        5 => {
            let s10 = 10.0_f64.sqrt();
            let z1 = (5.0 - s10).sqrt();
            let z2 = (5.0 + s10).sqrt();
            let w1 = (7.0 + 2.0 * s10) / 60.0;
            let w2 = (7.0 - 2.0 * s10) / 60.0;
            Some(vec![
                (-z2, w2),
                (-z1, w1),
                (0.0, 8.0 / 15.0),
                (z1, w1),
                (z2, w2),
            ])
        }
        6 => {
            // Exact trigonometric roots of He_6(z) = z^6 - 15 z^4 + 45 z^2 - 15
            // via u = z^2 - 5: u^3 - 30 u - 40 = 0 => u_k = 2
            // sqrt(10) cos((acos(sqrt(2/5)) + 2 pi k) / 3).
            let theta = (0.4_f64.sqrt()).acos();
            let amp = 2.0 * 10.0_f64.sqrt();
            let mut pos = [0.0_f64; 3];
            for (k, slot) in pos.iter_mut().enumerate() {
                let u = amp * ((theta + 2.0 * core::f64::consts::PI * (k as f64)) / 3.0).cos();
                *slot = (u + 5.0).max(0.0).sqrt();
            }
            pos.sort_by(|a, b| a.total_cmp(b));
            let weight = |z: f64| {
                let z2 = z * z;
                let he5 = z * (z2 * z2 - 10.0 * z2 + 15.0);
                20.0 / (he5 * he5)
            };
            let (z1, z2, z3) = (pos[0], pos[1], pos[2]);
            let (w1, w2, w3) = (weight(z1), weight(z2), weight(z3));
            Some(vec![
                (-z3, w3),
                (-z2, w2),
                (-z1, w1),
                (z1, w1),
                (z2, w2),
                (z3, w3),
            ])
        }
        _ => None,
    }
}

/// Construct standardized Common Random Number shocks `(z_crn, weights)` of
/// shape `((m_fant, q), m_fant)`:
/// - For `q == 1` and `m_fant <= 6`: exact deterministic Gauss-Hermite
///   quadrature (`[WF19]`).
/// - Otherwise: orthogonal Latin-Hypercube Normal QMC with independent
///   Fisher-Yates stratum permutations per arm slot `i` (`100%` unbiased
///   marginals, zero comonotonic lockstep bias on `max_i Y_i`, shared CRN
///   across candidate batches).
fn make_shocks(m_fant: usize, q: usize, rng: &mut dyn RngCore) -> (Array2<f64>, Vec<f64>) {
    if q == 1
        && let Some(rule) = gh_rule(m_fant)
    {
        let mut z = Array2::<f64>::zeros((m_fant, 1));
        let mut w = Vec::with_capacity(m_fant);
        for (f, &(zf, wf)) in rule.iter().enumerate() {
            z[[f, 0]] = zf;
            w.push(wf);
        }
        return (z, w);
    }

    let mut z = Array2::<f64>::zeros((m_fant, q));
    let mut perm: Vec<usize> = (0..m_fant).collect();
    for i in 0..q {
        // Fisher-Yates shuffle so arm `i` traverses strata independently of arm
        // `j != i`.
        for f in (1..m_fant).rev() {
            let swap_idx = (rng.next_u64() as usize) % (f + 1);
            perm.swap(f, swap_idx);
        }
        for f in 0..m_fant {
            // Exact open-interval uniform u in (0, 1) -> exact N(0, 1)
            // pushforward on each stratum.
            let u = (((rng.next_u64() >> 11) as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0);
            let p_lhs = ((perm[f] as f64) + u) / (m_fant as f64);
            z[[f, i]] = norm_inv(p_lhs);
        }
    }
    let w = vec![1.0 / (m_fant as f64); m_fant];
    (z, w)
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
    let short_n = (target_h * 4).max(64).min(MAX_SHORTLIST).min(n_cand);
    let beta_eff = beta.max(0.1);

    let mut ranked: Vec<(f64, f64, usize)> = (0..n_cand)
        .map(|i| {
            let mu = pred.mu[[i, 0]];
            let se = pred.se[[i, 0]].max(0.0);
            let ei = gauss_ei(mu, beta_eff * se, y_best);
            let ucb = mu + beta_eff * se;
            (ei, ucb, i)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let short_idx: Vec<usize> = ranked.iter().take(short_n).map(|r| r.2).collect();
    let x_short = materialize_selected(pool, &short_idx);
    let xs = x_short.as_slice().expect("x_short contiguous");
    let d = model.num_dim();
    let sc_slice = model
        .scales_x()
        .then(|| model.x_scale.as_slice().expect("x_scale contiguous"));

    let y_scale2 = (model.output_scale()[0] * model.output_scale()[0]).max(EPS_VAR);
    let epi = params.epistemic_scale;
    let ale = params.aleatoric_scale;

    // Track current precision `tau_s = y_scale^2 / se_s^2` under
    // Kriging-Believer hallucinations.
    let mut prec: Vec<f64> = short_idx
        .iter()
        .map(|&idx| {
            let se = pred.se[[idx, 0]].max(1e-9);
            y_scale2 / (se * se)
        })
        .collect();
    let mut chosen_mask = vec![false; short_n];
    let mut horizon = Vec::with_capacity(target_h);

    for _ in 0..target_h {
        let mut best_s = None;
        let mut best_score = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for s in 0..short_n {
            if chosen_mask[s] {
                continue;
            }
            let idx = short_idx[s];
            let mu = pred.mu[[idx, 0]];
            let se = (y_scale2 / prec[s]).max(0.0).sqrt();
            let ei = gauss_ei(mu, beta_eff * se, y_best);
            let ucb = mu + beta_eff * se;
            let cand_score = (ei, ucb);
            if cand_score.0 > best_score.0
                || (cand_score.0 == best_score.0 && cand_score.1 > best_score.1)
            {
                best_score = cand_score;
                best_s = Some(s);
            }
        }
        let Some(sel) = best_s else {
            break;
        };
        chosen_mask[sel] = true;
        horizon.push(short_idx[sel]);
        let x_sel = &xs[sel * d..(sel + 1) * d];
        for s in 0..short_n {
            if !chosen_mask[s] {
                let x_cur = &xs[s * d..(s + 1) * d];
                let d2 = match sc_slice {
                    Some(sc) => simd_scaled(x_cur, x_sel, sc),
                    None => simd_l2(x_cur, x_sel),
                };
                prec[s] += 1.0 / (EPS_VAR + epi * d2 + ale);
            }
        }
    }
    horizon
}

/// Build stage-2 frontier probes ranked by Expected Improvement and posterior
/// mean (`[WF19]`), ensuring $\max_{z \in X_{\text{probe}}}
/// \mathrm{EI}_{n+q}(z)$ concentrates on genuine optimum contenders rather than
/// boundary corners.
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

    let beta_eff = beta.max(0.1);
    let mut by_ei: Vec<(f64, f64, usize)> = (0..n)
        .map(|i| {
            let mu = pred.mu[[i, 0]];
            let se = pred.se[[i, 0]].max(0.0);
            (gauss_ei(mu, beta_eff * se, y_best), mu + beta_eff * se, i)
        })
        .collect();
    by_ei.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let two_thirds = ((target - probes.len()) * 2).div_ceil(3);
    let mut added_ei = 0;
    for &(_, _, idx) in &by_ei {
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
    for &(_, idx) in &by_mu {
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
    weights: &[f64],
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
        let wf = weights[f];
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
        total_val += wf * (tau + best_ei);
    }
    total_val
}

fn score_cow(
    enn: &ENNSurrogate,
    x_probe: &Array2<f64>,
    x_batch: &Array2<f64>,
    draws: &ndarray::Array3<f64>,
    weights: &[f64],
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
        let wf = weights[f];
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
        total_val += wf * (tau + best_ei);
    }
    Ok(total_val)
}

/// Select `num_arms` candidates from `pool` via BINOCULARS horizon shortlisting
/// (`[JCG+20]`) + Wu-Frazier two-step Bellman Expected Improvement (`[WF19]`).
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

    let y_best = optimizer.y_scalar().map(|y| y[0]).unwrap_or_else(|| {
        (0..pred.mu.nrows())
            .map(|i| pred.mu[[i, 0]])
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let params = enn.resolved_params()?;

    // 1. Construct BINOCULARS long-horizon Kriging-Believer shortlist
    //    (`[JCG+20]`, `[GLC10]`)
    // plus multi-scale UCB batches so all candidate actions lie on the
    // Pareto-efficient frontier.
    let num_b = spec.num_batches.max(2);
    let horizon_len = (num_b * q).clamp(2 * q, 48).min(n_cand);
    let horizon = kb_horizon(pool, model, &params, &pred, y_best, spec.beta, horizon_len);

    let mut raw_batches = Vec::with_capacity(num_b + 4);
    // Batch 0 MUST be the diversified 1-step baseline (`[WF19]`, Sec. 3.4
    // warm-start guarantee): if all 2-step EIs vanish (`z <= -8` deep
    // inside a narrow funnel), tie-breaking selects `raw_batches[0]` rather
    // than an un-diversified tie.
    let base_ucb = pick_ucb(optimizer, &pred, &seg, spec.beta, rng)?;
    raw_batches.push(base_ucb.clone());
    if horizon.len() >= q {
        raw_batches.push(horizon[..q].to_vec());
    }
    raw_batches.push(pick_ucb(
        optimizer,
        &pred,
        &seg,
        (spec.beta * 0.25).max(1e-3),
        rng,
    )?);
    raw_batches.push(pick_ucb(optimizer, &pred, &seg, spec.beta * 1.75, rng)?);

    // BINOCULARS anchored horizon subsets (`[JCG+20]`, Sec. 3.2; `[WF19]`, Sec.
    // 3.3): retain the top stage-1 anchors `base_ucb[..keep]` so local
    // funnel descent never stalls, while sweeping the non-myopic lookahead
    // slot across `horizon`.
    if q >= 2 && base_ucb.len() == q {
        let keep = q - 1;
        for &h_cand in &horizon {
            if raw_batches.len() >= num_b + 3 {
                break;
            }
            if base_ucb[..keep].contains(&h_cand) {
                continue;
            }
            let mut anchored = Vec::with_capacity(q);
            anchored.extend_from_slice(&base_ucb[..keep]);
            anchored.push(h_cand);
            raw_batches.push(anchored);
        }
    } else if q == 1 {
        for &h_cand in &horizon {
            if raw_batches.len() >= num_b + 3 {
                break;
            }
            raw_batches.push(vec![h_cand]);
        }
    }

    let mut batches = dedup_batches(raw_batches);
    batches.truncate(num_b);
    if batches.len() <= 1 {
        return Ok(batches.into_iter().next().unwrap_or_default());
    }

    // 2. Frontier probes (`[WF19]`) + Gauss-Hermite / Orthogonal-LHS CRN
    //    shocks.
    let probe_idx = build_probes(&batches, &pred, y_best, spec.beta, MAX_PROBES);
    let x_probe = materialize_selected(pool, &probe_idx);

    let m_fant = spec.num_fantasies.max(1);
    let (z_crn, weights) = make_shocks(m_fant, q, rng);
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
                    score_fast(
                        model, &params, adapt, &x_probe, &base_top, xb, dr, &weights, y_best,
                    )
                })
                .collect()
        } else {
            batch_mats
                .iter()
                .zip(batch_draws.iter())
                .map(|(xb, dr)| {
                    score_fast(
                        model, &params, adapt, &x_probe, &base_top, xb, dr, &weights, y_best,
                    )
                })
                .collect()
        };
        #[cfg(target_arch = "wasm32")]
        let vals = batch_mats
            .iter()
            .zip(batch_draws.iter())
            .map(|(xb, dr)| {
                score_fast(
                    model, &params, adapt, &x_probe, &base_top, xb, dr, &weights, y_best,
                )
            })
            .collect();
        vals
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        let res: Result<Vec<f64>, ENNError> = if batches.len() >= 2 && use_rayon() {
            batch_mats
                .par_iter()
                .zip(batch_draws.par_iter())
                .map(|(xb, dr)| score_cow(enn, &x_probe, xb, dr, &weights, y_best))
                .collect()
        } else {
            batch_mats
                .iter()
                .zip(batch_draws.iter())
                .map(|(xb, dr)| score_cow(enn, &x_probe, xb, dr, &weights, y_best))
                .collect()
        };
        #[cfg(target_arch = "wasm32")]
        let res: Result<Vec<f64>, ENNError> = batch_mats
            .iter()
            .zip(batch_draws.iter())
            .map(|(xb, dr)| score_cow(enn, &x_probe, xb, dr, &weights, y_best))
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
        let (z_crn, weights) = make_shocks(5, 2, &mut rng);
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
