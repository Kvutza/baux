//! Fast semilattice and general copy-on-write two-step lookahead evaluators.

use baux::semantics::neighbor::simd::{simd_l2, simd_scaled};
use ndarray::{Array2, Array3, s};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
use baux::neighbor_index::parallel::use_rayon;

use crate::error::{ENNError, EPS_VAR};
use crate::model::ENN;
use crate::params::ENNParams;
use crate::surrogate::ENNSurrogate;

use super::quadrature::gauss_ei;

struct ProbeTable {
    k_max: usize,
    n_probe: usize,
    w_table: Vec<f64>,
    id_table: Vec<usize>,
    cnt_table: Vec<usize>,
    se_table: Vec<f64>,
    mu_fixed: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn merge_probe(
    base: &[(f64, usize)],
    qp: &[f64],
    xb_s: &[f64],
    q: usize,
    d: usize,
    n_base: usize,
    k_max: usize,
    sc_slice: Option<&[f64]>,
) -> Vec<(f64, usize)> {
    let mut merged = Vec::with_capacity(k_max + q);
    merged.extend_from_slice(base);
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
    merged
}

fn used_count(merged: &[(f64, usize)], adapt: bool, epi: f64, ale: f64) -> usize {
    if !adapt {
        return merged.len();
    }
    let mut prefix = crate::semantics::neighbor::Prefix::default();
    for (j, &(d2, _)) in merged.iter().enumerate() {
        prefix = prefix.push((j + 1) as u32, d2, epi, ale);
    }
    (prefix.count as usize).clamp(1, merged.len())
}

#[allow(clippy::too_many_arguments)]
fn fill_probe(
    merged: &[(f64, usize)],
    adapt: bool,
    y_log: &crate::scratch::ImLog,
    n_base: usize,
    y_scale: f64,
    epi: f64,
    ale: f64,
    w_row: &mut [f64],
    id_row: &mut [usize],
) -> (usize, f64, f64) {
    let k_used = used_count(merged, adapt, epi, ale);
    let mut norm = 0.0_f64;
    for j in 0..k_used {
        let w = 1.0 / (EPS_VAR + epi * merged[j].0 + ale);
        w_row[j] = w;
        id_row[j] = merged[j].1;
        norm += w;
    }
    let inv_norm = 1.0 / norm;
    let mut acc = 0.0_f64;
    for j in 0..k_used {
        let w = w_row[j] * inv_norm;
        w_row[j] = w;
        let id = id_row[j];
        if id < n_base {
            acc += w * y_log.row_slice(id)[0];
        }
    }
    (k_used, inv_norm.max(EPS_VAR).sqrt() * y_scale, acc)
}

fn build_table(
    model: &ENN,
    params: &ENNParams,
    adapt: bool,
    x_probe: &Array2<f64>,
    base_top: &[Vec<(f64, usize)>],
    x_batch: &Array2<f64>,
    k_max: usize,
) -> ProbeTable {
    let (n_base, d, q, n_probe) = (
        model.num_obs(),
        model.num_dim(),
        x_batch.nrows(),
        x_probe.nrows(),
    );
    let sc_slice = model
        .scales_x()
        .then(|| model.x_scale.as_slice().expect("x_scale contiguous"));
    let (_, y_log, _) = model
        .backend
        .memory_logs()
        .expect("in-memory logs verified");
    let xp_s = x_probe.as_slice().expect("x_probe contiguous");
    let xb_s = x_batch.as_slice().expect("x_batch contiguous");
    let mut w_table = vec![0.0_f64; n_probe * k_max];
    let mut id_table = vec![0usize; n_probe * k_max];
    let mut cnt_table = vec![0usize; n_probe];
    let mut se_table = vec![0.0_f64; n_probe];
    let mut mu_fixed = vec![0.0_f64; n_probe];
    for p in 0..n_probe {
        let merged = merge_probe(
            &base_top[p],
            &xp_s[p * d..(p + 1) * d],
            xb_s,
            q,
            d,
            n_base,
            k_max,
            sc_slice,
        );
        let off = p * k_max;
        let (k_used, se, mu) = fill_probe(
            &merged,
            adapt,
            y_log,
            n_base,
            model.output_scale()[0],
            params.epistemic_scale,
            params.aleatoric_scale,
            &mut w_table[off..off + k_max],
            &mut id_table[off..off + k_max],
        );
        cnt_table[p] = k_used;
        se_table[p] = se;
        mu_fixed[p] = mu;
    }
    ProbeTable {
        k_max,
        n_probe,
        w_table,
        id_table,
        cnt_table,
        se_table,
        mu_fixed,
    }
}

fn eval_fantasy(
    table: &ProbeTable,
    draws: &Array3<f64>,
    f: usize,
    n_base: usize,
    q: usize,
    y_best: f64,
) -> f64 {
    let mut tau = y_best;
    for i in 0..q {
        let yf = draws[[f, i, 0]];
        if yf > tau {
            tau = yf;
        }
    }
    let mut best_ei = 0.0_f64;
    for p in 0..table.n_probe {
        let base_off = p * table.k_max;
        let mut mu = table.mu_fixed[p];
        for j in 0..table.cnt_table[p] {
            let id = table.id_table[base_off + j];
            if id >= n_base {
                mu += table.w_table[base_off + j] * draws[[f, id - n_base, 0]];
            }
        }
        let ei = gauss_ei(mu, table.se_table[p], tau);
        if ei > best_ei {
            best_ei = ei;
        }
    }
    tau + best_ei
}

#[allow(clippy::too_many_arguments)]
pub(super) fn score_fast(
    model: &ENN,
    params: &ENNParams,
    adapt: bool,
    x_probe: &Array2<f64>,
    base_top: &[Vec<(f64, usize)>],
    x_batch: &Array2<f64>,
    draws: &Array3<f64>,
    weights: &[f64],
    y_best: f64,
) -> f64 {
    let n_base = model.num_obs();
    let q = x_batch.nrows();
    let m_fant = draws.shape()[0];
    let k_max = (params.k_neighbors as usize).min(n_base + q);
    if k_max == 0 || m_fant == 0 || x_probe.nrows() == 0 {
        return y_best;
    }
    let table = build_table(model, params, adapt, x_probe, base_top, x_batch, k_max);
    weights
        .iter()
        .enumerate()
        .take(m_fant)
        .map(|(f, &wf)| wf * eval_fantasy(&table, draws, f, n_base, q, y_best))
        .sum()
}

pub(super) fn score_cow(
    enn: &ENNSurrogate,
    x_probe: &Array2<f64>,
    x_batch: &Array2<f64>,
    draws: &Array3<f64>,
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

    let zero_yvar = model
        .has_yvar()
        .then(|| Array2::<f64>::zeros((q, model.num_metrics())));
    let mut total_val = 0.0_f64;
    for (f, &wf) in weights.iter().enumerate().take(m_fant) {
        let mut y_draw = draws.slice(s![f, .., ..]).to_owned();
        if model.bounded_outputs() {
            let bounds = model.y_bounds();
            for i in 0..q {
                for m in 0..y_draw.ncols() {
                    y_draw[[i, m]] =
                        crate::y_bounds::project_mu(y_draw[[i, m]], bounds[[m, 0]], bounds[[m, 1]]);
                }
            }
        }
        let mut tau = y_best;
        for i in 0..q {
            if y_draw[[i, 0]] > tau {
                tau = y_draw[[i, 0]];
            }
        }
        let yvar_view = zero_yvar.as_ref().map(|z| z.view());
        let fant_model = model.append_cow(&x_batch.view(), &y_draw.view(), yvar_view.as_ref())?;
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

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_fast(
    model: &ENN,
    params: &ENNParams,
    adapt: bool,
    x_probe: &Array2<f64>,
    batch_mats: &[Array2<f64>],
    batch_draws: &[Array3<f64>],
    weights: &[f64],
    y_best: f64,
) -> Result<Vec<f64>, ENNError> {
    let k_req = (params.k_neighbors as usize).min(model.num_obs()).max(1) as i32;
    let (d2s, ids) = crate::posterior::index_search(model, &x_probe.view(), k_req, false, false)?;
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
    if batch_mats.len() >= 2 && use_rayon() {
        return Ok(batch_mats
            .par_iter()
            .zip(batch_draws.par_iter())
            .map(|(xb, dr)| {
                score_fast(
                    model, params, adapt, x_probe, &base_top, xb, dr, weights, y_best,
                )
            })
            .collect());
    }
    Ok(batch_mats
        .iter()
        .zip(batch_draws.iter())
        .map(|(xb, dr)| {
            score_fast(
                model, params, adapt, x_probe, &base_top, xb, dr, weights, y_best,
            )
        })
        .collect())
}

pub(super) fn eval_cow(
    enn: &ENNSurrogate,
    x_probe: &Array2<f64>,
    batch_mats: &[Array2<f64>],
    batch_draws: &[Array3<f64>],
    weights: &[f64],
    y_best: f64,
) -> Result<Vec<f64>, ENNError> {
    #[cfg(not(target_arch = "wasm32"))]
    if batch_mats.len() >= 2 && use_rayon() {
        return batch_mats
            .par_iter()
            .zip(batch_draws.par_iter())
            .map(|(xb, dr)| score_cow(enn, x_probe, xb, dr, weights, y_best))
            .collect();
    }
    batch_mats
        .iter()
        .zip(batch_draws.iter())
        .map(|(xb, dr)| score_cow(enn, x_probe, xb, dr, weights, y_best))
        .collect()
}
