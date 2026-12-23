//! Optional upstream AUTO metric on ordinary disk ENN, not full model-weight
//! rows.
use std::sync::Arc;

use ndarray::{Array1, ArrayView2};

use super::inspection::ENN;
use crate::error::ENNError;
use crate::index::disk_driver;
use crate::metric_auto::{AutoMetric, DiagonalMetric, ScaleUpdate};

const SCALE_TOL: f64 = 0.01;
const SCALE_DRIFT: f64 = std::f64::consts::LN_2;

fn log_ratio(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x / y.max(1e-12)).ln().abs())
        .fold(0.0_f64, f64::max)
}

impl ENN {
    /// Enable the pinned upstream dependence estimator, Algorithm R reservoir,
    /// LOO gate and geometric refit schedule. The caller supplies the seed.
    /// This does not select the resident optimizer's tied-family metric policy.
    pub fn learn_metric(self, tied: Vec<Vec<usize>>, seed: u64) -> Result<Self, ENNError> {
        if !self.backend.is_disk() {
            return Err(ENNError::InvalidParameter(
                "Enable AUTO once on disk BPANN".into(),
            ));
        }
        self.enable_metric(tied, seed)
    }

    pub(crate) fn enable_metric(
        mut self,
        tied: Vec<Vec<usize>>,
        seed: u64,
    ) -> Result<Self, ENNError> {
        if self.metric_fixed || self.metric.is_some() {
            return Err(ENNError::InvalidParameter(
                "Enable AUTO metric once per model".into(),
            ));
        }
        let mut uniq: Vec<usize> = tied.iter().flatten().copied().collect();
        uniq.sort_unstable();
        uniq.dedup();
        self = self.set_unscaled(uniq)?;
        self.tied_groups = Arc::new(tied.clone());
        let mut metric = AutoMetric::new(self.num_dim, self.num_metrics, tied, seed)?;
        // Observe in bounded chunks; never gather the whole persisted dataset.
        for start in (0..self.num_obs).step_by(64) {
            let ids = (start..(start + 64).min(self.num_obs)).collect::<Vec<_>>();
            let (x, y, _) = self.backend.train_rows(&ids)?;
            let (next_metric, _) =
                metric.observe(x.as_slice().unwrap(), y.as_slice().unwrap(), ids.len())?;
            metric = next_metric;
        }
        let weights = metric.weights();
        let scale = Array1::from_iter(weights.iter().map(|v| 1.0 / v.sqrt()));
        if self.backend.is_disk() {
            self.backend = self.backend.with_metric(&scale, true)?;
        } else {
            self.backend = self.backend.mark_stale();
        }
        let shared = Arc::new(scale);
        self.built_scale = self.backend.is_disk().then(|| shared.clone());
        self.x_scale = shared;
        self.scale_x = true;
        self.metric_fixed = true;
        self.metric = Some(metric);
        self = self.refresh_scales();
        Ok(self)
    }

    pub fn diagonal_metric(&self) -> Option<DiagonalMetric> {
        self.metric.as_ref().map(AutoMetric::diagonal_metric)
    }

    pub fn current_weights(&self) -> Option<&[f64]> {
        self.metric.as_ref().map(AutoMetric::weights)
    }

    pub fn trust_sides(&self) -> Option<Vec<f64>> {
        self.current_weights()
            .map(crate::metric_weights::trust_sides)
    }

    pub fn set_unscaled(mut self, dims: Vec<usize>) -> Result<Self, ENNError> {
        if dims.iter().any(|&j| j >= self.num_dim) {
            return Err(ENNError::InvalidParameter(
                "unscaled dimension out of range".into(),
            ));
        }
        if let Some(metric) = self.metric.take() {
            let extra: Vec<usize> = dims
                .iter()
                .copied()
                .filter(|j| !metric.tied().iter().flatten().any(|t| t == j))
                .collect();
            self.metric = Some(metric.set_unscaled(extra)?);
        }
        self.unscaled_dims = Arc::new(dims);
        if self.scale_x && !self.metric_fixed {
            let n = self.num_obs;
            self = self.refresh_scale(n)?;
        }
        Ok(self)
    }

    pub fn set_tied(mut self, groups: Vec<Vec<usize>>) -> Result<Self, ENNError> {
        crate::metric_weights::validate_tied(&groups, self.num_dim)?;
        self.tied_groups = Arc::new(groups);
        Ok(self)
    }

    pub fn tied_groups(&self) -> &[Vec<usize>] {
        if let Some(m) = self.metric.as_ref() {
            m.tied()
        } else {
            &self.tied_groups
        }
    }

    pub(super) fn data_scale(&self, n: usize) -> Array1<f64> {
        let mut x_scale = super::scale_moments(n, self.num_dim, &self.x_sum, &self.x_sumsq, 1e-12);
        for &j in self.unscaled_dims.iter() {
            x_scale[j] = 1.0;
        }
        x_scale
    }

    pub(super) fn refresh_scale(mut self, n: usize) -> Result<Self, ENNError> {
        if disk_driver(self.backend.driver()) {
            let x_scale = self.data_scale(n);
            self.incremental_scale(x_scale)
        } else {
            let dst = Arc::make_mut(&mut self.x_scale);
            super::scale_into(dst, n, &self.x_sum, &self.x_sumsq, 1e-12);
            for &j in self.unscaled_dims.iter() {
                dst[j] = 1.0;
            }
            self.backend = self.backend.mark_stale();
            self = self.refresh_scales();
            Ok(self)
        }
    }

    fn incremental_scale(mut self, x_scale: Array1<f64>) -> Result<Self, ENNError> {
        if log_ratio(&x_scale, &self.x_scale) <= SCALE_TOL {
            return Ok(self);
        }
        let built = self.built_scale.as_deref().unwrap_or(&self.x_scale);
        let rebuild = log_ratio(&x_scale, built) > SCALE_DRIFT;
        self.backend = self.backend.with_metric(&x_scale, rebuild)?;
        let shared = Arc::new(x_scale);
        if rebuild {
            self.built_scale = Some(shared.clone());
        }
        self.x_scale = shared;
        self = self.refresh_scales();
        Ok(self)
    }

    pub fn metric_config(
        mut self,
        growth: Option<f64>,
        drift: Option<f64>,
        seed: Option<u64>,
        capacity: Option<usize>,
    ) -> Result<Self, ENNError> {
        let metric = self
            .metric
            .take()
            .ok_or_else(|| ENNError::InvalidParameter("AUTO metric is not enabled".into()))?;
        self.metric = Some(metric.configure(growth, drift, seed, capacity)?);
        Ok(self)
    }

    pub fn metric_weights(mut self, weights: &[f64]) -> Result<Self, ENNError> {
        let update = self
            .metric
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("AUTO metric is not enabled".into()))?
            .preview(weights)?;
        self = self.apply_metric(update)?;
        let (next_metric, _) = self.metric.take().unwrap().set_weights(weights)?;
        self.metric = Some(next_metric);
        Ok(self)
    }

    pub(super) fn observe_metric(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
    ) -> Result<Self, ENNError> {
        let Some(metric) = self.metric.take() else {
            return Ok(self);
        };
        let x_std = x.as_standard_layout();
        let (metric, ready) = if self.bounded_outputs {
            let warped = crate::y_bounds::warp_y(*y, &self.y_bounds)?;
            metric.ingest(
                x_std.as_slice().expect("standard layout"),
                warped.as_slice().expect("standard layout"),
                x.nrows(),
            )?
        } else {
            let y_std = y.as_standard_layout();
            metric.ingest(
                x_std.as_slice().expect("standard layout"),
                y_std.as_slice().expect("standard layout"),
                x.nrows(),
            )?
        };
        let (metric, proposed) = if ready {
            metric.propose()?
        } else {
            (metric, None)
        };
        self.metric = Some(metric);
        if let Some(weights) = proposed {
            self = self.metric_weights(&weights)?;
        }
        Ok(self)
    }

    fn apply_metric(mut self, update: ScaleUpdate) -> Result<Self, ENNError> {
        let scale = Array1::from(update.x_scale);
        if self.backend.is_disk() {
            self.backend = self.backend.with_metric(&scale, update.rebuild)?;
        } else {
            self.backend = self.backend.mark_stale();
        }
        let shared = Arc::new(scale);
        if update.rebuild {
            self.built_scale = self.backend.is_disk().then(|| shared.clone());
        }
        self.x_scale = shared;
        self = self.refresh_scales();
        Ok(self)
    }

    pub(crate) fn refresh_finite(mut self, k: usize, unscaled: &[usize]) -> Result<Self, ENNError> {
        let n = self.num_obs;
        let d = self.num_dim;
        let m = self.num_metrics;
        if self.metric.is_none() || !(9..crate::metric_sobol::DEPENDENCE_ROWS).contains(&n) || d < 2
        {
            return Ok(self);
        }
        let ids: Vec<usize> = (0..n).collect();
        let (x, y, _) = self.backend.train_rows(&ids)?;
        let mut s = vec![0.0; d];
        for col in 0..m {
            let y_col = y.column(col);
            let sb = crate::enn_math::sobol_indices(&x.view(), &y_col);
            for j in 0..d {
                s[j] += sb[j] / m as f64;
            }
        }
        for g in self.tied_groups().to_vec() {
            let avg = g.iter().map(|&j| s[j]).sum::<f64>() / g.len().max(1) as f64;
            for j in g {
                s[j] = avg;
            }
        }
        let s_max = s.iter().copied().fold(0.0_f64, f64::max);
        if s_max <= 1.0e-12 {
            return Ok(self);
        }
        let mut w: Vec<f64> = s.into_iter().map(|v| v.max(0.05 * s_max)).collect();
        let mean = w.iter().sum::<f64>() / d as f64;
        for v in &mut w {
            *v /= mean.max(1.0e-12);
        }
        for &j in unscaled {
            if j < d {
                w[j] = 1.0;
            }
        }
        let k_use = k.min(n - 1).max(1);
        let xs = x.as_slice().expect("standard layout");
        let ys = y.as_slice().expect("standard layout");
        let ones = vec![1.0; d];
        if crate::metric_loo::loo_loglik(xs, n, d, ys, m, &w, k_use)
            > crate::metric_loo::loo_loglik(xs, n, d, ys, m, &ones, k_use)
        {
            self = self.metric_weights(&w)?;
        }
        Ok(self)
    }
}
