//! Manifold refresh: input scaling, ARD metric learning, Affine conformal
//! calibration, and Stiefel subspace fitting.

use super::*;
use crate::metric_auto::AutoMetric;
use crate::objective_observation::ObjectiveRecord;
use baux::semantics::affine::Affine;
use baux::semantics::stiefel::Stiefel;
use std::sync::Arc;

fn decode_rows(rows: &[Arc<Buffer>], res_n: usize, d: usize, fp16: bool) -> ndarray::Array2<f64> {
    let mut x_rows = ndarray::Array2::<f64>::zeros((res_n, d));
    for r in 0..res_n {
        let raw = read::<u16>(&rows[r], d);
        for j in 0..d {
            x_rows[[r, j]] = decode_coord(raw[j], fp16);
        }
    }
    x_rows
}

fn inv_variance(x_rows: &ndarray::Array2<f64>, unscaled: &[usize]) -> Vec<f64> {
    let (res_n, d) = x_rows.dim();
    let mut scale_inv_sq = vec![1.0f64; d];
    for j in 0..d {
        if unscaled.contains(&j) {
            continue;
        }
        let mean = (0..res_n).map(|r| x_rows[[r, j]]).sum::<f64>() / (res_n as f64);
        let var = (0..res_n)
            .map(|r| (x_rows[[r, j]] - mean).powi(2))
            .sum::<f64>()
            / ((res_n - 1).max(1) as f64);
        let std = var.sqrt().max(1.0e-3);
        scale_inv_sq[j] = (1.0 / (std * std)).clamp(1.0e-3, 1.0e3);
    }
    scale_inv_sq
}

fn fit_auto(
    state: &SearchState,
    cfg: &ResidentManifold,
    x_rows: &ndarray::Array2<f64>,
    res_n: usize,
) -> (Option<AutoMetric>, Vec<f64>) {
    let d = state.dimensions;
    let n = state.history;
    let mut ard = vec![1.0f64; d];
    let fit_seed = state
        .fit_seed
        .unwrap_or_else(|| crate::hash::resolve_seed(None));
    let Ok(mut am) = AutoMetric::new(
        d.max(1),
        1,
        cfg.tied_dims.clone(),
        fit_seed ^ 0x4d45_5452_4943_u64,
    ) else {
        return (None, ard);
    };
    if !cfg.unscaled_dims.is_empty()
        && let Ok(next_am) = am.clone().set_unscaled(cfg.unscaled_dims.clone())
    {
        am = next_am;
    }
    let mut x_flat = Vec::with_capacity(res_n * d);
    let mut y_flat = Vec::with_capacity(res_n);
    for r in 0..res_n {
        for j in 0..d {
            x_flat.push(x_rows[[r, j]]);
        }
        let logical = if state.implicit_history {
            state.identities[..n]
                .iter()
                .position(|&id| id == state.resident_identities[r])
                .unwrap_or(0)
        } else {
            r.min(n.saturating_sub(1))
        };
        y_flat.push(f64::from(state.outcomes[logical]));
    }
    if let Ok((next_am, _)) = am.clone().observe(&x_flat, &y_flat, res_n) {
        am = next_am;
    }
    for (j, &w) in am.weights().iter().take(d).enumerate() {
        ard[j] = w.clamp(1.0e-3, 1.0e3);
    }
    (Some(am), ard)
}

fn scale_dims(
    dim_meta: &mut [DimMeta],
    tied: &[Vec<usize>],
    base_weight: f32,
    inv_var: &[f64],
    ard: &[f64],
) {
    let d = dim_meta.len();
    let log_mean_l =
        ard.iter().map(|&w| -0.5 * w.max(1.0e-12).ln()).sum::<f64>() / (d.max(1) as f64);
    for j in 0..d {
        let raw_l = (-0.5 * ard[j].max(1.0e-12).ln() - log_mean_l)
            .exp()
            .clamp(0.1, 10.0);
        dim_meta[j].weight = (f64::from(base_weight) * inv_var[j] * ard[j]) as f32;
        dim_meta[j].tr_half_scale = raw_l as f32;
    }
    for group in tied {
        if let Some(&leader) = group.first()
            && leader < d
        {
            let w = dim_meta[leader].weight;
            let s = dim_meta[leader].tr_half_scale;
            for &member in group {
                if member < d {
                    dim_meta[member].weight = w;
                    dim_meta[member].tr_half_scale = s;
                }
            }
        }
    }
}

fn rebuild_pairwise(
    pairwise: &mut [f32],
    x_rows: &ndarray::Array2<f64>,
    dim_meta: &[DimMeta],
    n: usize,
) {
    let d = dim_meta.len();
    for r in 0..n {
        pairwise[r * MAX_HISTORY + r] = 0.0;
        for c in 0..r {
            let mut dist = 0.0f64;
            for j in 0..d {
                let diff = x_rows[[r, j]] - x_rows[[c, j]];
                dist += diff * diff * f64::from(dim_meta[j].weight);
            }
            let df = dist as f32;
            pairwise[r * MAX_HISTORY + c] = df;
            pairwise[c * MAX_HISTORY + r] = df;
        }
    }
}

fn refresh_weights(mut state: SearchState, mut ms: ManifoldState) -> (SearchState, ManifoldState) {
    let n = state.history;
    let res_n = state.resident_history.min(state.history_rows.len());
    let d = state.dimensions;
    if !(ms.config.scale_x || ms.auto_metric.is_some()) || res_n < 2 || d > 65_536 {
        return (state, ms);
    }
    let base_weight = state
        .blocks
        .first()
        .map_or(1.0 / (d.max(1) as f32), |b| b.weight);
    let x_rows = decode_rows(&state.history_rows, res_n, d, state.independent_fp16);
    let inv_var = if ms.config.scale_x {
        inv_variance(&x_rows, &ms.config.unscaled_dims)
    } else {
        vec![1.0f64; d]
    };
    let ard = if ms.auto_metric.is_some() && res_n >= 4 {
        let (fitted, weights) = fit_auto(&state, &ms.config, &x_rows, res_n);
        if let Some(am) = fitted {
            ms.auto_metric = Some(am);
        }
        weights
    } else {
        vec![1.0f64; d]
    };
    scale_dims(
        &mut ms.dim_meta,
        &ms.config.tied_dims,
        base_weight,
        &inv_var,
        &ard,
    );
    ms.dim_meta_gpu = Arc::new(state.runtime.buffer_with(&ms.dim_meta));
    if !state.implicit_history && res_n == n {
        rebuild_pairwise(&mut state.pairwise_distances, &x_rows, &ms.dim_meta, n);
    }
    (state, ms)
}

fn warp_column(
    state: &SearchState,
    cfg: &ResidentManifold,
    records: &[ObjectiveRecord],
    col: usize,
    cols: usize,
    ys: f32,
) -> (Vec<f32>, Vec<f32>, f32) {
    let n = state.history;
    if cols == 1 {
        let bounds = cfg.y_bounds.as_ref().and_then(|b| b.first().copied());
        let warped: Vec<(f32, f32)> = (0..n)
            .map(|i| {
                let var = if state.noise_aware {
                    state.variances[i]
                } else {
                    0.0
                };
                warp_observation(state.outcomes[i], var, bounds)
            })
            .collect();
        return (
            warped.iter().map(|p| p.0).collect(),
            warped.iter().map(|p| p.1).collect(),
            ys,
        );
    }
    let bounds = cfg.y_bounds.as_ref().and_then(|b| b.get(col).copied());
    let sc = state
        .objective_selector
        .as_ref()
        .and_then(|s| s.scales().get(col).copied())
        .unwrap_or(1.0);
    let warped: Vec<(f32, f32)> = records
        .iter()
        .map(|rec| {
            let est = rec.observation.estimates()[col];
            let var = if state.noise_aware { est.variance } else { 0.0 };
            warp_observation(est.mean, var, bounds)
        })
        .collect();
    (
        warped.iter().map(|p| p.0).collect(),
        warped.iter().map(|p| p.1).collect(),
        sc,
    )
}

fn fit_affine(state: &SearchState, cfg: &ResidentManifold, alpha: f64) -> Option<Affine> {
    let n = state.history;
    if n < 4 {
        return None;
    }
    let records: Vec<_> = state.objective_history.rows().copied().collect();
    let cols = if records.len() == n && records[0].observation.is_vector() {
        records[0].observation.estimates().len()
    } else {
        1
    };
    let (k_loo, ep, al, ys) =
        state
            .fitted_enn
            .unwrap_or((state.initial_observations.clamp(1, n - 1), 0.05, 0.05, 1.0));
    let mut mu = vec![0.0f64; n * cols];
    let mut se = vec![1.0f64; n * cols];
    let mut y = vec![0.0f64; n * cols];
    for row in 0..n {
        let dists: Vec<f64> = (0..n)
            .map(|col| f64::from(state.total_distance(row, col)))
            .collect();
        for col in 0..cols {
            let (outcomes_col, vars_col, scale_col) =
                warp_column(state, cfg, &records, col, cols, ys);
            y[row * cols + col] = f64::from(outcomes_col[row]);
            if let Ok(pred) = (baux::semantics::neighbor::query::Query {
                distances: &dists,
                outcomes: &outcomes_col,
                variances: &vars_col,
                draws: None,
                neighbors: k_loo.min(n - 1).max(1),
                epistemic: ep,
                aleatoric: al,
                scale: scale_col,
                beta: 1.0,
                excluded: Some(row),
                incumbent: 0,
                adaptive: state.adapt_neighbors,
            })
            .predict()
            {
                mu[row * cols + col] = f64::from(pred.mean);
                se[row * cols + col] = f64::from(pred.standard_error).max(1.0e-6);
            }
        }
    }
    let aff = Affine::fit_wls(&mu, &y, &se, n, cols).ok()?;
    let mut c_conf = aff.c.clone();
    for col in 0..cols {
        let scores: Vec<f64> = (0..n)
            .map(|r| {
                let pred = aff.a[col] + aff.b[col] * mu[r * cols + col];
                (y[r * cols + col] - pred).abs() / se[r * cols + col].max(1.0e-6)
            })
            .collect();
        if let Ok(q) = baux::semantics::affine::conformal_quantile(&scores, alpha)
            && q > 1.0e-6
        {
            c_conf[col] = q;
        }
    }
    Affine::new(aff.a, aff.b, c_conf).ok()
}

fn fit_stiefel(state: &SearchState, rank: usize) -> Option<Stiefel> {
    let records: Vec<_> = state.objective_history.rows().collect();
    if records.len() < 3 || !records[0].observation.is_vector() {
        return None;
    }
    let cols = records[0].observation.estimates().len();
    let r_eff = rank.clamp(1, cols);
    let mut y_flat = Vec::with_capacity(records.len() * cols);
    for rec in &records {
        for est in rec.observation.estimates() {
            y_flat.push(f64::from(est.mean));
        }
    }
    Stiefel::from_cov(&y_flat, records.len(), cols, r_eff).ok()
}

pub(super) fn run(mut state: SearchState) -> Result<SearchState, String> {
    let Some(ms) = state.manifold.take() else {
        return Ok(state);
    };
    let (mut state, mut ms) = refresh_weights(state, ms);
    if let Some(alpha) = ms.config.calibrate_alpha
        && let Some(calibrated) = fit_affine(&state, &ms.config, alpha)
    {
        ms.affine = Some(calibrated);
    }
    if let Some(rank) = ms.config.stiefel_rank
        && let Some(st) = fit_stiefel(&state, rank)
    {
        ms.stiefel = Some(st);
    }
    state.manifold = Some(ms);
    Ok(state)
}
