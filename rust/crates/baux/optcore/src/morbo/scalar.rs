//! Chebyshev scalarization, observation updates, and hypervolume region
//! selection for MORBO.

use std::sync::Arc;

use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::trust_region::TrustRegionError;

use super::MorboTrustRegion;

impl MorboTrustRegion {
    /// Zero-allocation Chebyshev scalarization of a single objective slice.
    pub fn scalarize_row(&self, row: &[f64], clip: bool) -> Result<f64, TrustRegionError> {
        if row.len() != self.num_metrics {
            return Err(TrustRegionError::InvalidParameter(format!(
                "row len {} != num_metrics {}",
                row.len(),
                self.num_metrics
            )));
        }
        let (y_min, y_max) = self
            .y_min
            .as_deref()
            .zip(self.y_max.as_deref())
            .ok_or_else(|| {
                TrustRegionError::InvalidState("scalarize called before observations".to_string())
            })?;
        Ok(chebyshev_point(
            row,
            y_min.as_slice().expect("contiguous y_min"),
            y_max.as_slice().expect("contiguous y_max"),
            self.weights.as_slice().expect("contiguous weights"),
            self.alpha,
            clip,
        ))
    }

    pub fn scalarize(
        &self,
        y: &ArrayView2<f64>,
        clip: bool,
    ) -> Result<Array1<f64>, TrustRegionError> {
        let (y_min, y_max) = self
            .y_min
            .as_deref()
            .zip(self.y_max.as_deref())
            .ok_or_else(|| {
                TrustRegionError::InvalidState("scalarize called before observations".to_string())
            })?;
        scalarize_ranges(
            y,
            &y_min.view(),
            &y_max.view(),
            &self.weights.view(),
            self.alpha,
            self.num_metrics,
            clip,
        )
    }

    /// Noise-aware Chebyshev scalarization shifting `mu` by `beta * sqrt(yvar)`
    /// when heteroscedastic observation variances are supplied.
    pub fn scalarize_noisy(
        &self,
        mu: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        beta: f64,
        clip: bool,
    ) -> Result<Array1<f64>, TrustRegionError> {
        let Some(yv) = yvar.filter(|_| self.noise_aware || beta != 0.0) else {
            return self.scalarize(mu, clip);
        };
        if mu.shape() != yv.shape() || mu.ncols() != self.num_metrics {
            return Err(TrustRegionError::InvalidParameter(format!(
                "shape mismatch in scalarize_noisy: mu {:?}, yvar {:?}",
                mu.shape(),
                yv.shape()
            )));
        }
        let (y_min, y_max) = self
            .y_min
            .as_deref()
            .zip(self.y_max.as_deref())
            .ok_or_else(|| {
                TrustRegionError::InvalidState("scalarize called before observations".to_string())
            })?;
        let min_s = y_min.as_slice().expect("contiguous y_min");
        let max_s = y_max.as_slice().expect("contiguous y_max");
        let w_s = self.weights.as_slice().expect("contiguous weights");
        let n = mu.nrows();
        let mut scores = Array1::zeros(n);
        let mut shifted = vec![0.0; self.num_metrics];
        for row in 0..n {
            for m in 0..self.num_metrics {
                let var = yv[[row, m]];
                shifted[m] = if var.is_finite() && var >= 0.0 {
                    mu[[row, m]] + beta * var.sqrt()
                } else {
                    f64::NAN
                };
            }
            scores[row] = chebyshev_point(&shifted, min_s, max_s, w_s, self.alpha, clip);
        }
        Ok(scores)
    }

    /// Chebyshev scores using the minimum and maximum of `y` itself.
    pub fn scalarize_local(&self, y: &ArrayView2<f64>) -> Result<Array1<f64>, TrustRegionError> {
        let m = y.ncols();
        let mut y_min = Array1::from_elem(m, f64::INFINITY);
        let mut y_max = Array1::from_elem(m, f64::NEG_INFINITY);
        for i in 0..y.nrows() {
            for j in 0..m {
                let v = y[[i, j]];
                if v.is_finite() {
                    y_min[j] = y_min[j].min(v);
                    y_max[j] = y_max[j].max(v);
                }
            }
        }
        for j in 0..m {
            if !y_min[j].is_finite() || !y_max[j].is_finite() {
                y_min[j] = 0.0;
                y_max[j] = 0.0;
            }
        }
        scalarize_ranges(
            y,
            &y_min.view(),
            &y_max.view(),
            &self.weights.view(),
            self.alpha,
            self.num_metrics,
            true,
        )
    }

    /// FBIP incremental range update using `Arc::make_mut` when unshared.
    pub fn update_incremental(mut self, y_new: &ArrayView2<f64>) -> Self {
        if y_new.nrows() == 0 || y_new.ncols() != self.num_metrics {
            return self;
        }
        if self.y_min.is_none() || self.y_max.is_none() {
            let mut y_min = Array1::from_elem(self.num_metrics, f64::INFINITY);
            let mut y_max = Array1::from_elem(self.num_metrics, f64::NEG_INFINITY);
            for row in 0..y_new.nrows() {
                for m in 0..self.num_metrics {
                    let v = y_new[[row, m]];
                    if v.is_finite() {
                        y_min[m] = y_min[m].min(v);
                        y_max[m] = y_max[m].max(v);
                    }
                }
            }
            if y_min.iter().any(|v| !v.is_finite()) || y_max.iter().any(|v| !v.is_finite()) {
                return self;
            }
            self.y_min = Some(Arc::new(y_min));
            self.y_max = Some(Arc::new(y_max));
            return self;
        }
        let y_min = Arc::make_mut(self.y_min.as_mut().expect("y_min"));
        let y_max = Arc::make_mut(self.y_max.as_mut().expect("y_max"));
        for row in 0..y_new.nrows() {
            for m in 0..self.num_metrics {
                let v = y_new[[row, m]];
                if v.is_finite() {
                    y_min[m] = y_min[m].min(v);
                    y_max[m] = y_max[m].max(v);
                }
            }
        }
        self
    }

    pub fn update_only(
        mut self,
        y_incumbent: &ArrayView1<f64>,
        num_obs: usize,
    ) -> Result<Self, TrustRegionError> {
        if y_incumbent.len() != self.num_metrics {
            return Err(TrustRegionError::InvalidParameter(format!(
                "y_incumbent len {} != num_metrics {}",
                y_incumbent.len(),
                self.num_metrics
            )));
        }
        if num_obs == 0 {
            self.y_min = None;
            self.y_max = None;
            self.incumbent_y_raw = None;
            self.inner = self.inner.restart();
            return Ok(self);
        }
        let (min_arr, max_arr) = self
            .y_min
            .as_deref()
            .zip(self.y_max.as_deref())
            .ok_or_else(|| {
                TrustRegionError::InvalidState("update_only before ranges initialized".to_string())
            })?;
        let min_s = min_arr.as_slice().expect("contiguous y_min");
        let max_s = max_arr.as_slice().expect("contiguous y_max");
        let w_s = self.weights.as_slice().expect("contiguous weights");

        if self.incumbent_y_raw.is_none() {
            let owned = y_incumbent.to_owned();
            let score = chebyshev_point(
                owned.as_slice().expect("contiguous"),
                min_s,
                max_s,
                w_s,
                self.alpha,
                true,
            );
            self.incumbent_y_raw = Some(Arc::new(owned));
            return push_score(self, num_obs, score);
        }

        let old_score = chebyshev_point(
            self.incumbent_y_raw
                .as_deref()
                .expect("incumbent")
                .as_slice()
                .expect("contiguous"),
            min_s,
            max_s,
            w_s,
            self.alpha,
            true,
        );
        let new_score = chebyshev_view(y_incumbent, min_s, max_s, w_s, self.alpha, true);
        self.inner = self.inner.set_best(old_score);
        self = push_score(self, num_obs, new_score)?;
        if new_score > old_score {
            if let Some(inc) = self.incumbent_y_raw.as_mut() {
                Arc::make_mut(inc).assign(y_incumbent);
            } else {
                self.incumbent_y_raw = Some(Arc::new(y_incumbent.to_owned()));
            }
        }
        Ok(self)
    }

    pub fn rescalarize_weights(
        mut self,
        num_obs: usize,
        incumbent: Option<Array1<f64>>,
    ) -> Result<Self, TrustRegionError> {
        if let Some(y_inc) = incumbent
            && y_inc.len() == self.num_metrics
            && y_inc.iter().all(|v| v.is_finite())
        {
            if let Some(inc) = self.incumbent_y_raw.as_mut() {
                *Arc::make_mut(inc) = y_inc;
            } else {
                self.incumbent_y_raw = Some(Arc::new(y_inc));
            }
        }
        let Some(y_inc) = self.incumbent_y_raw.as_deref() else {
            return Ok(self);
        };
        let (Some(y_min), Some(y_max)) = (self.y_min.as_deref(), self.y_max.as_deref()) else {
            return Ok(self);
        };
        let score = chebyshev_point(
            y_inc.as_slice().expect("contiguous"),
            y_min.as_slice().expect("contiguous"),
            y_max.as_slice().expect("contiguous"),
            self.weights.as_slice().expect("contiguous"),
            self.alpha,
            true,
        );
        self.inner = self.inner.set_best(score);
        if num_obs > self.inner.prev_obs() {
            self = push_score(self, num_obs, score)?;
        }
        Ok(self)
    }

    pub fn update(
        mut self,
        y_obs: &ArrayView2<f64>,
        y_incumbent: &ArrayView1<f64>,
    ) -> Result<Self, TrustRegionError> {
        let n = y_obs.nrows();
        if y_obs.ncols() != self.num_metrics {
            return Err(TrustRegionError::InvalidParameter(format!(
                "y_obs cols {} != num_metrics {}",
                y_obs.ncols(),
                self.num_metrics
            )));
        }
        if y_incumbent.len() != self.num_metrics {
            return Err(TrustRegionError::InvalidParameter(format!(
                "y_incumbent len {} != num_metrics {}",
                y_incumbent.len(),
                self.num_metrics
            )));
        }
        if n == 0 {
            self.y_min = None;
            self.y_max = None;
            self.incumbent_y_raw = None;
            self.inner = self.inner.restart();
            return Ok(self);
        }
        let prev_n = self.inner.prev_obs();
        if n < prev_n {
            return Err(TrustRegionError::InvalidState(format!(
                "num_obs went backwards: {} < {}",
                n, prev_n
            )));
        }
        let y_min =
            Arc::make_mut(self.y_min.get_or_insert_with(|| {
                Arc::new(Array1::from_elem(self.num_metrics, f64::INFINITY))
            }));
        y_min.fill(f64::INFINITY);
        let y_max = Arc::make_mut(self.y_max.get_or_insert_with(|| {
            Arc::new(Array1::from_elem(self.num_metrics, f64::NEG_INFINITY))
        }));
        y_max.fill(f64::NEG_INFINITY);
        for m in 0..self.num_metrics {
            for row in 0..n {
                let v = y_obs[[row, m]];
                if v.is_finite() {
                    y_min[m] = y_min[m].min(v);
                    y_max[m] = y_max[m].max(v);
                }
            }
        }

        let min_s = self.y_min.as_deref().unwrap().as_slice().unwrap();
        let max_s = self.y_max.as_deref().unwrap().as_slice().unwrap();
        let w_s = self.weights.as_slice().unwrap();

        if prev_n == 0 || self.incumbent_y_raw.is_none() {
            let owned = y_incumbent.to_owned();
            let score = chebyshev_point(
                owned.as_slice().unwrap(),
                min_s,
                max_s,
                w_s,
                self.alpha,
                true,
            );
            if let Some(inc) = self.incumbent_y_raw.as_mut() {
                *Arc::make_mut(inc) = owned;
            } else {
                self.incumbent_y_raw = Some(Arc::new(owned));
            }
            return push_score(self, n, score);
        }

        let old_score = chebyshev_point(
            self.incumbent_y_raw.as_deref().unwrap().as_slice().unwrap(),
            min_s,
            max_s,
            w_s,
            self.alpha,
            true,
        );
        let new_score = chebyshev_view(y_incumbent, min_s, max_s, w_s, self.alpha, true);
        self.inner = self.inner.set_best(old_score);
        self = push_score(self, n, new_score)?;
        if new_score > old_score {
            if let Some(inc) = self.incumbent_y_raw.as_mut() {
                Arc::make_mut(inc).assign(y_incumbent);
            } else {
                self.incumbent_y_raw = Some(Arc::new(y_incumbent.to_owned()));
            }
        }
        Ok(self)
    }
}

/// Select the active MORBO trust-region slot over an arbitrary region count
/// (`1..=usize::MAX`) via exact exclusive hypervolume UCB1.
pub fn select_region(
    trials: &[u64],
    y: &ArrayView2<f64>,
    ref_point: &ArrayView1<f64>,
) -> Result<usize, TrustRegionError> {
    if trials.is_empty() || trials.len() != y.nrows() {
        return Err(TrustRegionError::InvalidParameter(
            "MORBO region trials must be non-empty and match incumbent rows".into(),
        ));
    }
    if let Some(untried) = trials.iter().position(|&t| t == 0) {
        return Ok(untried);
    }
    let contrib = crate::hypervolume::hv_contributions(y, ref_point)
        .map_err(|e| TrustRegionError::InvalidParameter(e.to_string()))?;
    let total_trials = (trials.iter().sum::<u64>() as f64).max(1.0);
    Ok((0..trials.len())
        .max_by(|&left, &right| {
            let l_score = contrib[left] + (2.0 * total_trials.ln() / trials[left] as f64).sqrt();
            let r_score = contrib[right] + (2.0 * total_trials.ln() / trials[right] as f64).sqrt();
            l_score.total_cmp(&r_score).then_with(|| right.cmp(&left))
        })
        .unwrap_or(0))
}

/// Select the restart source slot maximizing exclusive hypervolume over an
/// arbitrary number of MORBO regions (`1..=usize::MAX`).
pub fn max_region(
    y: &ArrayView2<f64>,
    ref_point: &ArrayView1<f64>,
    excluded: Option<usize>,
) -> Result<usize, TrustRegionError> {
    if y.nrows() == 0 {
        return Err(TrustRegionError::InvalidParameter(
            "MORBO max_region requires at least one region".into(),
        ));
    }
    let contrib = crate::hypervolume::hv_contributions(y, ref_point)
        .map_err(|e| TrustRegionError::InvalidParameter(e.to_string()))?;
    (0..y.nrows())
        .filter(|&idx| Some(idx) != excluded)
        .max_by(|&left, &right| {
            contrib[left]
                .total_cmp(&contrib[right])
                .then_with(|| right.cmp(&left))
        })
        .ok_or_else(|| {
            TrustRegionError::InvalidParameter("no eligible MORBO region remaining".into())
        })
}

fn push_score(
    mut morbo: MorboTrustRegion,
    num_obs: usize,
    score: f64,
) -> Result<MorboTrustRegion, TrustRegionError> {
    let scale = if morbo.score_count >= 2 {
        match (morbo.score_min, morbo.score_max) {
            (Some(low), Some(high)) => (high - low).max(1e-6),
            _ => 0.0,
        }
    } else {
        0.0
    };
    morbo.inner = morbo.inner.update_scalar(num_obs, score, scale)?;
    morbo.score_min = Some(
        morbo
            .score_min
            .map(|value| value.min(score))
            .unwrap_or(score),
    );
    morbo.score_max = Some(
        morbo
            .score_max
            .map(|value| value.max(score))
            .unwrap_or(score),
    );
    morbo.score_count += 1;
    Ok(morbo)
}

#[inline]
fn chebyshev_point(
    row: &[f64],
    y_min: &[f64],
    y_max: &[f64],
    weights: &[f64],
    alpha: f64,
    clip: bool,
) -> f64 {
    crate::baux::semantics::morbo::chebyshev(row, y_min, y_max, weights, alpha, clip)
}

#[inline]
fn chebyshev_view(
    row: &ArrayView1<f64>,
    y_min: &[f64],
    y_max: &[f64],
    weights: &[f64],
    alpha: f64,
    clip: bool,
) -> f64 {
    if let Some(slice) = row.as_slice() {
        return chebyshev_point(slice, y_min, y_max, weights, alpha, clip);
    }
    let buf: Vec<f64> = row.iter().copied().collect();
    chebyshev_point(&buf, y_min, y_max, weights, alpha, clip)
}

pub fn scalarize_ranges(
    y: &ArrayView2<f64>,
    y_min: &ArrayView1<f64>,
    y_max: &ArrayView1<f64>,
    weights: &ArrayView1<f64>,
    alpha: f64,
    num_metrics: usize,
    clip: bool,
) -> Result<Array1<f64>, TrustRegionError> {
    if y.ncols() != num_metrics
        || y_min.len() != num_metrics
        || y_max.len() != num_metrics
        || weights.len() != num_metrics
    {
        return Err(TrustRegionError::InvalidParameter(format!(
            "shape mismatch: y {:?}, y_min {}, y_max {}, weights {}",
            y.shape(),
            y_min.len(),
            y_max.len(),
            weights.len()
        )));
    }
    let n = y.nrows();
    let mut scores = Array1::zeros(n);
    let min_std = y_min.as_standard_layout();
    let max_std = y_max.as_standard_layout();
    let w_std = weights.as_standard_layout();
    let min_s = min_std.as_slice().expect("standard layout");
    let max_s = max_std.as_slice().expect("standard layout");
    let w_s = w_std.as_slice().expect("standard layout");
    if let Some(y_slice) = y.as_slice() {
        crate::baux::semantics::morbo::scalarize_slice(
            y_slice,
            n,
            num_metrics,
            min_s,
            max_s,
            w_s,
            alpha,
            clip,
            scores.as_slice_mut().expect("contiguous"),
        );
    } else {
        for r in 0..n {
            scores[r] = chebyshev_view(&y.row(r), min_s, max_s, w_s, alpha, clip);
        }
    }
    Ok(scores)
}
