//! Decoupled feasibility (`arXiv:2212.11142`), $\Delta$BO analytical-residual
//! ENN surrogate (`arXiv:2506.12818`, `arXiv:2511.03125`), and $\pi$BO
//! decaying-belief acquisition (`arXiv:2204.11051`) over CSP-pruned active
//! schedule subspaces (`arXiv:2509.26253`).

use ndarray::{Array2, IxDyn};

use baux::fitter::fit_model;
use baux::hash::{AffineKey, Key};
use baux::index::IndexDriver;
use baux::model::ENN;
use baux::params::{ENNParams, PosteriorFlags};
use baux::traits::PosteriorComputation;

const ELL_SQ: f64 = 0.0625;
const PIBO_BETA: f64 = 4.0;

#[derive(Clone, Debug)]
pub struct FeasPoint {
    pub phi: Vec<f64>,
    pub feasible: bool,
}

#[derive(Clone, Debug)]
pub struct PerfPoint {
    pub phi: Vec<f64>,
    pub delta: f64,
    pub y_log: f64,
}

#[derive(Clone, Debug)]
pub struct CspEntry<S> {
    pub spec: S,
    pub tag: String,
    pub action: Vec<f64>,
    pub phi: Vec<f64>,
    pub m_base: f64,
    pub excess_m: f64,
}

/// Kernel-weighted Laplace Probability of Feasibility (`arXiv:2212.11142`) in
/// `(0, 1)`, returning `0.5` on empty history and decreasing smoothly near
/// rejected (`Spill`/`Atomic`/`Parity`/`Build`) schedules without poisoning the
/// objective surrogate.
pub fn laplace_pof(phi: &[f64], obs: &[FeasPoint]) -> f64 {
    let dim = phi.len().max(1) as f64;
    let inv_two = 0.5 / ELL_SQ;
    let mut num = 0.0;
    let mut den = 0.0;
    for pt in obs {
        if pt.phi.len() != phi.len() {
            continue;
        }
        let dist2: f64 = phi
            .iter()
            .zip(&pt.phi)
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f64>()
            / dim;
        let w = (-dist2 * inv_two).exp();
        if pt.feasible {
            num += w;
        }
        den += w;
    }
    (1.0 + num) / (2.0 + den)
}

/// $\Delta$BO log-latency residual $\delta(s) = y(s) - m_0(s)$
/// (`arXiv:2511.03125`).
#[inline(always)]
pub fn delta_res(y_log: f64, m_base: f64) -> f64 {
    y_log - m_base
}

/// $\pi$BO decaying analytical roofline prior weight $\pi(s)^{\beta / t} =
/// \exp(-(\beta / t) \Delta m_0(s)) \in (0, 1]$ (`arXiv:2204.11051`).
#[inline(always)]
pub fn pibo_weight(excess_m: f64, beta: f64, step: usize) -> f64 {
    let dm = excess_m.max(0.0);
    let b = beta.max(0.0);
    let t = (step.max(1)) as f64;
    (-b * dm / t).exp()
}

fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn norm_pdf(z: f64) -> f64 {
    const INV_SQRT2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT2PI * (-0.5 * z * z).exp()
}

fn norm_cdf(z: f64) -> f64 {
    const INV_SQRT2: f64 = core::f64::consts::FRAC_1_SQRT_2;
    0.5 * (1.0 + erf_approx(z * INV_SQRT2))
}

/// Expected Improvement for minimization against `best_y` under predictive
/// mean `mu_y` and standard deviation `sigma_y`.
pub fn expected_imp(best_y: f64, mu_y: f64, sigma_y: f64) -> f64 {
    let sig = sigma_y.max(1.0e-6);
    let z = (best_y - mu_y) / sig;
    if z < -8.0 {
        return 1.0e-12 * norm_pdf(-8.0) / (8.0 + z.abs());
    }
    (sig * (z * norm_cdf(z) + norm_pdf(z))).max(1.0e-12)
}

/// Build the initial warm-start index order over `entries`: incumbent `0`,
/// `cached` nearest tags, top analytical `m_base` schedules, and farthest-point
/// active-subspace exploration up to `init_n`.
pub fn seed_queue<S>(entries: &[CspEntry<S>], cached: &[String], init_n: usize) -> Vec<usize> {
    let n = entries.len();
    let target = init_n.min(n);
    let mut picked = Vec::with_capacity(target);
    if n == 0 || target == 0 {
        return picked;
    }
    picked.push(0);
    for tag in cached {
        if picked.len() >= target {
            return picked;
        }
        if let Some(pos) = entries.iter().position(|e| &e.tag == tag)
            && !picked.contains(&pos)
        {
            picked.push(pos);
        }
    }
    let mut by_prior: Vec<usize> = (0..n).collect();
    by_prior.sort_by(|&a, &b| {
        entries[a]
            .m_base
            .total_cmp(&entries[b].m_base)
            .then_with(|| a.cmp(&b))
    });
    let prior_cap = ((target + 1) / 2).max(2).min(target);
    for idx in by_prior {
        if picked.len() >= prior_cap {
            break;
        }
        if !picked.contains(&idx) {
            picked.push(idx);
        }
    }
    while picked.len() < target {
        let mut best_i = None;
        let mut best_d = -1.0f64;
        for (i, cand) in entries.iter().enumerate() {
            if picked.contains(&i) {
                continue;
            }
            let min_d = picked
                .iter()
                .map(|&p| {
                    cand.phi
                        .iter()
                        .zip(&entries[p].phi)
                        .map(|(&a, &b)| (a - b) * (a - b))
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min);
            if min_d > best_d {
                best_d = min_d;
                best_i = Some(i);
            }
        }
        match best_i {
            Some(i) => picked.push(i),
            None => break,
        }
    }
    picked
}

fn enn_scores<S>(
    entries: &[CspEntry<S>],
    unvisited: &[usize],
    perf: &[PerfPoint],
    feas: &[FeasPoint],
    step: usize,
    warm: &mut Option<ENNParams>,
    key: Key,
) -> Option<Vec<f64>> {
    let n_obs = perf.len();
    let dim = perf.first()?.phi.len().max(1);
    if n_obs < 3 {
        return None;
    }
    let train_x = Array2::from_shape_fn((n_obs, dim), |(r, c)| {
        perf[r].phi.get(c).copied().unwrap_or(0.0)
    });
    let train_y = Array2::from_shape_fn((n_obs, 1), |(r, _)| perf[r].delta);
    let enn = ENN::new(train_x, train_y, None, true, IndexDriver::Exact).ok()?;
    let k_nn = (n_obs - 1).clamp(2, 8) as i32;
    let params = fit_model(&enn, k_nn, 16, 16, true, warm.clone(), key)
        .or_else(|_| ENNParams::new(k_nn, 1.0, 0.01))
        .ok()?;
    *warm = Some(params.clone());

    let cand_x = Array2::from_shape_fn((unvisited.len(), dim), |(r, c)| {
        entries[unvisited[r]].phi.get(c).copied().unwrap_or(0.0)
    });
    let post = enn
        .posterior(&cand_x.view(), &params, &PosteriorFlags::default())
        .ok()?;
    let best_y = perf.iter().map(|p| p.y_log).fold(f64::INFINITY, f64::min);

    let mut scores = Vec::with_capacity(unvisited.len());
    for (row, &idx) in unvisited.iter().enumerate() {
        let item = &entries[idx];
        let mu_delta = post.mu[IxDyn(&[row, 0])];
        let se_epi = post.se_epi[IxDyn(&[row, 0])];
        let se_tot = post.se[IxDyn(&[row, 0])];
        let sigma = if se_epi.is_finite() && se_epi > 1.0e-5 {
            se_epi
        } else if se_tot.is_finite() && se_tot > 1.0e-5 {
            se_tot
        } else {
            0.05
        };
        let mu_y = item.m_base + if mu_delta.is_finite() { mu_delta } else { 0.0 };
        let ei = expected_imp(best_y, mu_y, sigma);
        let pof = laplace_pof(&item.phi, feas);
        let pibo = pibo_weight(item.excess_m, PIBO_BETA, step);
        scores.push(ei * pof * pibo);
    }
    Some(scores)
}

fn prior_scores<S>(
    entries: &[CspEntry<S>],
    unvisited: &[usize],
    feas: &[FeasPoint],
    step: usize,
) -> Vec<f64> {
    unvisited
        .iter()
        .map(|&idx| {
            let item = &entries[idx];
            laplace_pof(&item.phi, feas) * pibo_weight(item.excess_m, PIBO_BETA, step)
        })
        .collect()
}

/// Select the next unvisited CSP schedule index maximizing Constrained $\pi$BO
/// Expected Improvement over the $\Delta$BO ENN residual posterior
/// (`arXiv:2506.12818`, `arXiv:2212.11142`, `arXiv:2204.11051`,
/// `arXiv:2511.03125`).
pub fn select_next<S>(
    entries: &[CspEntry<S>],
    visited: &[bool],
    perf: &[PerfPoint],
    feas: &[FeasPoint],
    step: usize,
    warm: &mut Option<ENNParams>,
    key: AffineKey,
) -> (Option<usize>, AffineKey) {
    let (draw_key, next_key) = key.step();
    let unvisited: Vec<usize> = (0..entries.len()).filter(|&i| !visited[i]).collect();
    if unvisited.is_empty() {
        return (None, next_key);
    }
    let k_raw = draw_key;
    let scores = enn_scores(entries, &unvisited, perf, feas, step, warm, k_raw)
        .unwrap_or_else(|| prior_scores(entries, &unvisited, feas, step));
    let mut best_pos = 0usize;
    let mut best_val = scores[0];
    let mut best_tie = k_raw.fold(unvisited[0] as u64).seed();
    for (pos, &val) in scores.iter().enumerate().skip(1) {
        let tie = k_raw.fold(unvisited[pos] as u64).seed();
        if val > best_val || (val == best_val && tie > best_tie) {
            best_val = val;
            best_tie = tie;
            best_pos = pos;
        }
    }
    (Some(unvisited[best_pos]), next_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pof() {
        let q = vec![0.5, 0.5];
        assert!((laplace_pof(&q, &[]) - 0.5).abs() < 1.0e-12);
        let ok = vec![FeasPoint {
            phi: q.clone(),
            feasible: true,
        }];
        let bad = vec![FeasPoint {
            phi: q.clone(),
            feasible: false,
        }];
        let p_ok = laplace_pof(&q, &ok);
        let p_bad = laplace_pof(&q, &bad);
        assert!(p_ok > 0.5 && p_ok < 1.0);
        assert!(p_bad > 0.0 && p_bad < 0.5);
    }

    #[test]
    fn test_deltabo() {
        for (y, m) in [(1.25, 0.90), (0.40, 2.10), (-0.15, 0.0)] {
            let d = delta_res(y, m);
            assert!(((m + d) - y).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_pibo() {
        let w1 = pibo_weight(1.2, 4.0, 1);
        let w4 = pibo_weight(1.2, 4.0, 4);
        let w64 = pibo_weight(1.2, 4.0, 64);
        assert!(0.0 < w1 && w1 < w4 && w4 < w64 && w64 <= 1.0);
        assert!((pibo_weight(0.0, 4.0, 1) - 1.0).abs() < 1.0e-12);
    }
}
