use baux::semantics::neighbor::UncertaintyLaw;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2};

use crate::draw::DrawInternals;
use crate::error::{ENNError, EPS_VAR};
use crate::model::ENN;
use crate::params::ENNParams;
use crate::stats::WeightedStats;

/// Split total variance into `se`, `se_epi`, and `se_ale` per the EPS_VAR floor
/// rule.
pub(crate) fn se_components(
    epistemic_var: f64,
    aleatoric_var: f64,
    y_scale: f64,
) -> (f64, f64, f64) {
    let sum = epistemic_var + aleatoric_var;
    if sum < EPS_VAR {
        let se = EPS_VAR.sqrt() * y_scale;
        (se, se, 0.0)
    } else {
        let se = sum.sqrt() * y_scale;
        let se_epi = epistemic_var.sqrt() * y_scale;
        let se_ale = aleatoric_var.sqrt() * y_scale;
        (se, se_epi, se_ale)
    }
}

/// Evaluate `(se, se_epi, se_ale)` for a configured [`UncertaintyLaw`],
/// matching `baux::semantics::neighbor::query::error_law` bit-for-bit.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn law_components(
    law: UncertaintyLaw,
    inv_norm: f64,
    dist_var: f64,
    weighted_noise: f64,
    sq_noise_norm: f64,
    epistemic_scale: f64,
    observation_noise: bool,
    y_scale: f64,
) -> (f64, f64, f64) {
    match law {
        UncertaintyLaw::InversePrecision => {
            let ale = if observation_noise {
                weighted_noise
            } else {
                0.0
            };
            se_components(inv_norm, ale, y_scale)
        }
        UncertaintyLaw::BiasVariance => {
            let geom_var = (epistemic_scale * dist_var).max(0.0);
            let noise_var = sq_noise_norm.max(0.0)
                + if observation_noise {
                    weighted_noise.max(0.0)
                } else {
                    0.0
                };
            se_components(geom_var, noise_var, y_scale)
        }
        UncertaintyLaw::Geometric => {
            let geom_var = (epistemic_scale * dist_var).max(0.0);
            let ale = if observation_noise {
                weighted_noise.max(0.0)
            } else {
                0.0
            };
            se_components(geom_var, ale, y_scale)
        }
    }
}

/// Data for weighted posterior computation.
pub struct WeightedPosteriorData<'a> {
    pub dist2s: &'a ArrayView2<'a, f64>,
    pub idx: &'a [Vec<usize>],
    pub y_neighbors: &'a ArrayView2<'a, f64>,
    pub params: &'a ENNParams,
    pub observation_noise: bool,
    pub adaptive_neighbors: bool,
    /// When set, use this instead of gathering from model (for conditional with
    /// whatif).
    pub yvar_neighbors_override: Option<&'a Array2<f64>>,
}

pub fn compute_posterior(
    model: &ENN,
    data: WeightedPosteriorData<'_>,
    y_scale_override: Option<&ArrayView1<'_, f64>>,
) -> Result<DrawInternals, ENNError> {
    let y_scale: Array1<f64> = y_scale_override
        .map(|v| v.to_owned())
        .unwrap_or_else(|| model.output_scale().clone());

    let yvar_neighbors: Option<Array2<f64>> = if let Some(ov) = data.yvar_neighbors_override {
        Some(ov.clone())
    } else if model.has_yvar() {
        let n_query = data.dist2s.nrows();
        // Handle empty query case (n_query == 0 or data.idx is empty)
        let k = if data.idx.is_empty() {
            0
        } else {
            data.idx[0].len()
        };
        let n_train = model.num_obs();
        let mut yvar_neighbors = Array2::zeros((n_query * k, model.num_metrics()));
        for i in 0..n_query {
            for (j, &neighbor_idx) in data.idx[i].iter().enumerate() {
                if neighbor_idx >= n_train {
                    continue;
                }
                {
                    let yvar_row = model
                        .rows()
                        .row_yvar(neighbor_idx)
                        .expect("row_yvar")
                        .expect("yvar");
                    for m in 0..model.num_metrics() {
                        yvar_neighbors[[i * k + j, m]] = yvar_row[m];
                    }
                }
                // else: whatif point, keep 0
            }
        }
        Some(yvar_neighbors)
    } else {
        None
    };

    let stats = compute_law(
        data.dist2s,
        data.y_neighbors,
        yvar_neighbors.as_ref().map(|v| v.view()),
        data.params,
        data.observation_noise,
        data.adaptive_neighbors,
        model.uncertainty_law(),
        &y_scale.view(),
    )?;

    Ok(DrawInternals::new(
        data.idx.to_vec(),
        stats.w_normalized,
        stats.l2,
        stats.mu,
        stats.se,
        stats.se_epi,
        stats.se_ale,
    ))
}

struct WeightSpec<'a> {
    observation_noise: bool,
    epistemic_scale: f64,
    aleatoric_scale: f64,
    law: UncertaintyLaw,
    y_scale: &'a ArrayView1<'a, f64>,
    y_scale_sq: &'a [f64],
}

#[allow(clippy::type_complexity)]
fn stats_weights(
    w: &Array2<f64>,
    dist2s: &ArrayView2<f64>,
    y_neighbors: &ArrayView2<f64>,
    yvar_neighbors: Option<ArrayView2<f64>>,
    spec: &WeightSpec<'_>,
) -> (
    Array3<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
) {
    let n_query = dist2s.nrows();
    let k = dist2s.ncols();
    let num_metrics = spec.y_scale.len();
    let yvar_ref = yvar_neighbors.as_ref();
    let mut w_normalized = Array3::zeros((n_query, k, num_metrics));
    let mut l2 = Array2::zeros((n_query, num_metrics));
    let mut mu = Array2::zeros((n_query, num_metrics));
    let mut se = Array2::zeros((n_query, num_metrics));
    let mut se_epi = Array2::zeros((n_query, num_metrics));
    let mut se_ale = Array2::zeros((n_query, num_metrics));

    for i in 0..n_query {
        let dist_row = dist2s.row(i);
        for m in 0..num_metrics {
            let base_idx = i * k;
            let norm: f64 = (0..k).map(|j| w[[base_idx + j, m]]).sum();
            let inv_norm = 1.0 / norm;

            let mut l2_sq = 0.0;
            let mut mu_val = 0.0;
            let mut dist_var = 0.0;
            let mut weighted_noise = 0.0;
            let mut sq_noise_norm = 0.0;

            for j in 0..k {
                let w_norm = w[[base_idx + j, m]] * inv_norm;
                w_normalized[[i, j, m]] = w_norm;
                l2_sq += w_norm * w_norm;
                mu_val += w_norm * y_neighbors[[base_idx + j, m]];
                dist_var += w_norm * dist_row[j];
                let var_ale_j = spec.aleatoric_scale
                    + if let Some(yv) = yvar_ref {
                        yv[[base_idx + j, m]] / spec.y_scale_sq[m]
                    } else {
                        0.0
                    };
                weighted_noise += w_norm * var_ale_j;
                sq_noise_norm += w_norm * w_norm * var_ale_j;
            }

            l2[[i, m]] = l2_sq.sqrt();
            mu[[i, m]] = mu_val;

            let (se_val, se_epi_val, se_ale_val) = law_components(
                spec.law,
                inv_norm,
                dist_var,
                weighted_noise,
                sq_noise_norm,
                spec.epistemic_scale,
                spec.observation_noise,
                spec.y_scale[m],
            );
            se[[i, m]] = se_val;
            se_epi[[i, m]] = se_epi_val;
            se_ale[[i, m]] = se_ale_val;
        }
    }

    (w_normalized, l2, mu, se, se_epi, se_ale)
}

pub fn compute_impl(
    dist2s: &ArrayView2<f64>,
    y_neighbors: &ArrayView2<f64>,
    yvar_neighbors: Option<ArrayView2<f64>>,
    params: &ENNParams,
    observation_noise: bool,
    y_scale: &ArrayView1<f64>,
) -> Result<WeightedStats, ENNError> {
    compute_law(
        dist2s,
        y_neighbors,
        yvar_neighbors,
        params,
        observation_noise,
        false,
        UncertaintyLaw::InversePrecision,
        y_scale,
    )
}

fn raw_weights(
    dist2s: &ArrayView2<f64>,
    yvar_neighbors: Option<ArrayView2<f64>>,
    params: &ENNParams,
    adapt_neighbors: bool,
    y_scale_sq: &[f64],
) -> Array2<f64> {
    let n_query = dist2s.nrows();
    let k = dist2s.ncols();
    let num_metrics = y_scale_sq.len();
    let epistemic_scale = params.epistemic_scale;
    let aleatoric_scale = params.aleatoric_scale;
    let mut w = Array2::zeros((n_query * k, num_metrics));
    let yvar_ref = yvar_neighbors.as_ref();

    for i in 0..n_query {
        let dist_row = dist2s.row(i);
        for m in 0..num_metrics {
            let k_used = if adapt_neighbors && k > 0 {
                let mut prefix = crate::semantics::neighbor::Prefix::default();
                for j in 0..k {
                    let var_y = yvar_ref.map_or(0.0, |yv| yv[[i * k + j, m]] / y_scale_sq[m]);
                    prefix = prefix.push(
                        (j + 1) as u32,
                        dist_row[j],
                        epistemic_scale,
                        aleatoric_scale + var_y,
                    );
                }
                (prefix.count as usize).clamp(1, k)
            } else {
                k
            };
            for j in 0..k_used {
                let idx = i * k + j;
                let var_y = yvar_ref.map_or(0.0, |yv| yv[[idx, m]] / y_scale_sq[m]);
                let var_total = EPS_VAR + epistemic_scale * dist_row[j] + aleatoric_scale + var_y;
                w[[idx, m]] = 1.0 / var_total;
            }
        }
    }
    w
}

#[allow(clippy::too_many_arguments)]
pub fn compute_law(
    dist2s: &ArrayView2<f64>,
    y_neighbors: &ArrayView2<f64>,
    yvar_neighbors: Option<ArrayView2<f64>>,
    params: &ENNParams,
    observation_noise: bool,
    adapt_neighbors: bool,
    law: UncertaintyLaw,
    y_scale: &ArrayView1<f64>,
) -> Result<WeightedStats, ENNError> {
    let y_scale_sq: Vec<f64> = y_scale.iter().map(|&v| v * v).collect();
    let w = raw_weights(dist2s, yvar_neighbors, params, adapt_neighbors, &y_scale_sq);
    let spec = WeightSpec {
        observation_noise,
        epistemic_scale: params.epistemic_scale,
        aleatoric_scale: params.aleatoric_scale,
        law,
        y_scale,
        y_scale_sq: &y_scale_sq,
    };
    let (w_normalized, l2, mu, se, se_epi, se_ale) =
        stats_weights(&w, dist2s, y_neighbors, yvar_neighbors, &spec);

    Ok(WeightedStats::new(w_normalized, l2, mu, se, se_epi, se_ale))
}
