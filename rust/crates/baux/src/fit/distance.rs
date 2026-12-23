//! Pairwise-distance geometry and distance-matrix leave-one-out log-likelihood.

use std::collections::HashSet;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::error::ENNError;
use crate::hash::{Key, Prng};
use crate::params::ENNParams;

fn metric_distances(
    distances: &ArrayView2<f64>,
    k: usize,
    metric: baux::semantics::neighbor::DistanceMetric,
    label: &str,
) -> Result<Array2<f64>, ENNError> {
    let n = distances.nrows();
    if distances.ncols() != n || k == 0 {
        return Err(ENNError::InvalidParameter(format!(
            "{label} distances require a square matrix and positive local k"
        )));
    }
    if distances
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(ENNError::InvalidParameter(format!(
            "{label} distances must be finite and nonnegative"
        )));
    }
    if n <= 1 {
        return Ok(distances.to_owned());
    }
    let scales = baux::semantics::neighbor::local_scales(n, k, |row, col| distances[[row, col]]);
    Ok(Array2::from_shape_fn((n, n), |(row, column)| {
        if row == column {
            0.0
        } else {
            baux::semantics::neighbor::metric_delta(
                metric,
                distances[[row, column]],
                scales[row].sqrt(),
                scales[column].sqrt(),
            )
        }
    }))
}

/// Conformally normalize a square matrix of squared distances by per-row local
/// radii (Zelnik-Manor and Perona, 2004, *Self-Tuning Spectral Clustering*,
/// NeurIPS 17, pp. 1601-1608).
pub fn conformal_distances(distances: &ArrayView2<f64>, k: usize) -> Result<Array2<f64>, ENNError> {
    metric_distances(
        distances,
        k,
        baux::semantics::neighbor::DistanceMetric::Conformal { local_k: k },
        "conformal",
    )
}

/// Upper half-space Poincaré hyperbolic dissimilarity matrix.
pub fn hyperbolic_distances(
    distances: &ArrayView2<f64>,
    k: usize,
) -> Result<Array2<f64>, ENNError> {
    metric_distances(
        distances,
        k,
        baux::semantics::neighbor::DistanceMetric::Hyperbolic { local_k: k },
        "hyperbolic",
    )
}

/// Local-scale transport dissimilarity matrix.
pub fn wasserstein_distances(
    distances: &ArrayView2<f64>,
    k: usize,
) -> Result<Array2<f64>, ENNError> {
    metric_distances(
        distances,
        k,
        baux::semantics::neighbor::DistanceMetric::Wasserstein { local_k: k },
        "wasserstein",
    )
}

/// Pure `O(p)` uniform subset sampling without replacement driven by
/// `Key::fold`.
pub fn sampled_key(n: usize, p: usize, key: Key) -> Vec<usize> {
    if p == 0 || n == 0 {
        return Vec::new();
    }
    if p >= n {
        return (0..n).collect();
    }
    let mut out = Vec::with_capacity(p);
    let mut seen = HashSet::with_capacity(p);
    for j in (n - p)..n {
        let word = key.fold(j as u64).seed();
        let pick = ((u128::from(word) * (j as u128 + 1)) >> 64) as usize;
        let chosen = if seen.insert(pick) {
            pick
        } else {
            seen.insert(j);
            j
        };
        out.push(chosen);
    }
    let perm_key = key.fold(0x517C_C1B7_2722_0A95);
    for i in (1..out.len()).rev() {
        let word = perm_key.fold(i as u64).seed();
        let swap = ((u128::from(word) * (i as u128 + 1)) >> 64) as usize;
        out.swap(i, swap);
    }
    out
}

fn validate_loglik(
    distances: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
    paramss: &[ENNParams],
    p: usize,
) -> Result<(), ENNError> {
    let n = y.nrows();
    if distances.nrows() != n || distances.ncols() != n {
        return Err(ENNError::InvalidShape {
            expected: vec![n, n],
            got: distances.shape().to_vec(),
        });
    }
    if p == 0 || paramss.is_empty() {
        return Err(ENNError::InvalidParameter(
            "nonempty parameters and p > 0 required".into(),
        ));
    }
    if y.ncols() == 0
        || y.iter().any(|value| !value.is_finite())
        || distances
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(ENNError::InvalidParameter(
            "distance fitting requires finite outcomes and finite nonnegative distances".into(),
        ));
    }
    if yvar.is_some_and(|values| {
        values.raw_dim() != y.raw_dim()
            || values
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
    }) {
        return Err(ENNError::InvalidParameter(
            "distance fitting variances must match outcomes and be finite and nonnegative".into(),
        ));
    }
    for params in paramss {
        ENNParams::new(
            params.k_neighbors,
            params.epistemic_scale,
            params.aleatoric_scale,
        )
        .map_err(|error| ENNError::InvalidParameter(error.to_string()))?;
    }
    Ok(())
}

fn distance_neighbors(
    distances: &ArrayView2<f64>,
    selected: &[usize],
    max_k: usize,
) -> Vec<Vec<(f64, u32)>> {
    selected
        .iter()
        .map(|&held| {
            let mut row = (0..distances.nrows())
                .filter(|&candidate| candidate != held)
                .map(|candidate| (distances[[held, candidate]], candidate as u32))
                .collect::<Vec<_>>();
            row.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
            row.truncate(max_k);
            row
        })
        .collect()
}

fn output_scale(y: &ArrayView2<f64>, y_std: Option<&ArrayView1<f64>>) -> Array1<f64> {
    y_std
        .map(|values| values.to_owned())
        .unwrap_or_else(|| y.std_axis(Axis(0), 0.0))
        .mapv(|value| {
            if value.is_finite() && value > 0.0 {
                value
            } else {
                1.0
            }
        })
}

fn transpose_cols(matrix: &ArrayView2<f64>) -> Vec<Vec<f64>> {
    let rows = matrix.nrows();
    (0..matrix.ncols())
        .map(|col| (0..rows).map(|row| matrix[[row, col]]).collect())
        .collect()
}

struct DistanceScore<'a> {
    y_cols: Vec<Vec<f64>>,
    yvar_cols: Option<Vec<Vec<f64>>>,
    selected: &'a [usize],
    neighbors: &'a [Vec<(f64, u32)>],
    scale: &'a Array1<f64>,
    max_k: usize,
}

impl DistanceScore<'_> {
    fn score(&self, params: &ENNParams) -> Result<f64, ENNError> {
        use baux::semantics::neighbor::{UncertaintyLaw, query::posterior_topk};
        use baux::semantics::optimizer::surrogate::loo_point;

        let used = (params.k_neighbors as usize).min(self.max_k);
        let mut total = 0.0;
        for (row, &held) in self.selected.iter().enumerate() {
            let topk = &self.neighbors[row][..used];
            for (metric, outcomes) in self.y_cols.iter().enumerate() {
                let vars = self.yvar_cols.as_ref().map(|cols| cols[metric].as_slice());
                let post = posterior_topk::<{ UncertaintyLaw::InversePrecision.tag() }, f64>(
                    topk,
                    outcomes,
                    vars,
                    params.epistemic_scale,
                    params.aleatoric_scale,
                    self.scale[metric],
                    false,
                );
                let ll = loo_point(post.mu, post.se_total, outcomes[held], self.scale[metric]);
                if !ll.is_finite() {
                    return Ok(f64::NEG_INFINITY);
                }
                total += ll;
            }
        }
        Ok(if total.is_finite() {
            total
        } else {
            f64::NEG_INFINITY
        })
    }
}

pub(crate) fn dist_rows(
    distances: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
    paramss: &[ENNParams],
    selected: &[usize],
    y_std: Option<&ArrayView1<f64>>,
) -> Result<Vec<f64>, ENNError> {
    let n = y.nrows();
    validate_loglik(distances, y, yvar, paramss, selected.len().max(1))?;
    if n <= 1 || selected.is_empty() {
        return Ok(vec![0.0; paramss.len()]);
    }
    let max_k = paramss
        .iter()
        .map(|params| params.k_neighbors as usize)
        .max()
        .unwrap()
        .min(n - 1);
    let neighbors = distance_neighbors(distances, selected, max_k);
    let scale = output_scale(y, y_std);
    if scale.len() != y.ncols() {
        return Err(ENNError::InvalidParameter(
            "y_std must match the number of outputs".into(),
        ));
    }
    let y_cols = transpose_cols(y);
    let yvar_cols = yvar.map(transpose_cols);
    let scorer = DistanceScore {
        y_cols,
        yvar_cols,
        selected,
        neighbors: &neighbors,
        scale: &scale,
        max_k,
    };
    paramss.iter().map(|params| scorer.score(params)).collect()
}

/// Pure leave-one-out likelihood from an exact pairwise squared-distance
/// matrix.
pub fn dist_loglik(
    distances: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
    paramss: &[ENNParams],
    p: usize,
    key: Key,
    y_std: Option<&ArrayView1<f64>>,
) -> Result<Vec<f64>, ENNError> {
    let n = y.nrows();
    validate_loglik(distances, y, yvar, paramss, p)?;
    if n <= 1 {
        return Ok(vec![0.0; paramss.len()]);
    }
    let selected = sampled_key(n, p, key);
    dist_rows(distances, y, yvar, paramss, &selected, y_std)
}

pub fn distance_loglik(
    distances: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
    paramss: &[ENNParams],
    p: usize,
    rng: Prng,
    y_std: Option<&ArrayView1<f64>>,
) -> Result<(Vec<f64>, Prng), ENNError> {
    let n = y.nrows();
    validate_loglik(distances, y, yvar, paramss, p)?;
    if n <= 1 {
        return Ok((vec![0.0; paramss.len()], rng));
    }
    let (selected, rng) = baux::semantics::neighbor::sampled_rows(n, p, rng);
    let scores = dist_rows(distances, y, yvar, paramss, &selected, y_std)?;
    Ok((scores, rng))
}
