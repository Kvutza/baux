use crate::error::ENNError;
use crate::semantics::optimizer::krig::{KrigConfig, KrigPred, LocalKrig, MAX_K, sq_dist};
use ndarray::{Array2, ArrayView2};

/// Full-space Local Ordinary Kriging surrogate (`[Cat 3]` Stage 2 `laGP`).
///
/// Operates directly in ambient `R^D` with zero subspace or low-rank
/// truncation, exact `K_NN^{-1}` neighbor screening, signed-weight
/// extrapolation, `1.000x` duplicate-point immunity, and closed-form Dubrule
/// (1983) LOO tuning.
#[derive(Clone, Debug)]
pub struct KrigSurrogate {
    pub(crate) config: KrigConfig,
    pub(crate) x_obs: Vec<f64>,
    pub(crate) y_obs: Vec<f64>,
    pub(crate) n: usize,
    pub(crate) dim: usize,
    pub(crate) num_metrics: usize,
    pub(crate) tuned: Vec<(f64, f64)>,
}

impl KrigSurrogate {
    pub fn new(config: KrigConfig) -> Self {
        Self {
            config,
            x_obs: Vec::new(),
            y_obs: Vec::new(),
            n: 0,
            dim: 0,
            num_metrics: 0,
            tuned: Vec::new(),
        }
    }

    pub const fn config(&self) -> KrigConfig {
        self.config
    }

    /// Returns the per-metric `(lengthscale, nugget)` parameters currently
    /// active.
    pub fn tuned(&self) -> &[(f64, f64)] {
        &self.tuned
    }

    pub(crate) fn fit_mut(
        &mut self,
        xs: &ArrayView2<f64>,
        ys: &ArrayView2<f64>,
    ) -> Result<(), ENNError> {
        self.config
            .validate()
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        if xs.nrows() != ys.nrows() {
            return Err(ENNError::InvalidParameter(format!(
                "row count mismatch: x has {}, y has {}",
                xs.nrows(),
                ys.nrows()
            )));
        }
        if xs.nrows() == 0 || xs.ncols() == 0 || ys.ncols() == 0 {
            return Err(ENNError::InvalidParameter(
                "observations must be non-empty".to_string(),
            ));
        }
        if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
            return Err(ENNError::InvalidParameter(
                "observations must be finite".to_string(),
            ));
        }
        self.x_obs.clear();
        self.y_obs.clear();
        self.n = 0;
        self.dim = 0;
        self.num_metrics = 0;
        self.tuned.clear();
        self.ingest_mut(xs, ys)?;
        self.tune_mut();
        Ok(())
    }

    pub(crate) fn append_mut(
        &mut self,
        xs: &ArrayView2<f64>,
        ys: &ArrayView2<f64>,
    ) -> Result<(), ENNError> {
        self.config
            .validate()
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        self.ingest_mut(xs, ys)?;
        self.tune_mut();
        Ok(())
    }

    /// Fits the surrogate from scratch on full-space observations `(xs, ys)`.
    pub fn fit(mut self, xs: &ArrayView2<f64>, ys: &ArrayView2<f64>) -> Result<Self, ENNError> {
        self.fit_mut(xs, ys)?;
        Ok(self)
    }

    /// Appends new observations `(xs, ys)` and refreshes Dubrule LOO
    /// parameters.
    pub fn append(mut self, xs: &ArrayView2<f64>, ys: &ArrayView2<f64>) -> Result<Self, ENNError> {
        self.append_mut(xs, ys)?;
        Ok(self)
    }

    /// Predicts `(mean, variance, std)` for every output metric at a single
    /// query `q`.
    pub fn predict_one(&self, q: &[f64]) -> Result<Vec<KrigPred>, ENNError> {
        if self.n == 0 {
            return Err(ENNError::InvalidParameter(
                "KrigSurrogate not fitted".to_string(),
            ));
        }
        if q.len() != self.dim {
            return Err(ENNError::InvalidParameter(format!(
                "dimension mismatch: expected {}, got {}",
                self.dim,
                q.len()
            )));
        }
        let neighbors = self.knn_indices(q);
        let k_eff = neighbors.len();

        let mut dist_sq = [0.0; MAX_K * MAX_K];
        let mut q_dist_sq = [0.0; MAX_K];
        for i in 0..k_eff {
            let (idx_i, dq_i) = neighbors[i];
            q_dist_sq[i] = dq_i;
            let xi = &self.x_obs[idx_i * self.dim..(idx_i + 1) * self.dim];
            for j in (i + 1)..k_eff {
                let (idx_j, _) = neighbors[j];
                let xj = &self.x_obs[idx_j * self.dim..(idx_j + 1) * self.dim];
                let d2 = sq_dist(xi, xj);
                dist_sq[i * k_eff + j] = d2;
                dist_sq[j * k_eff + i] = d2;
            }
        }

        let mut out = Vec::with_capacity(self.num_metrics);
        let mut y_loc = [0.0; MAX_K];
        for m in 0..self.num_metrics {
            for i in 0..k_eff {
                let idx_i = neighbors[i].0;
                y_loc[i] = self.y_obs[idx_i * self.num_metrics + m];
            }
            let (ell, nug) = self
                .tuned
                .get(m)
                .copied()
                .unwrap_or((self.config.lengthscale, self.config.nugget));
            let model = LocalKrig::fit_dist(
                &dist_sq[..k_eff * k_eff],
                &y_loc[..k_eff],
                k_eff,
                self.config.kernel,
                ell,
                nug,
            )
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
            out.push(model.predict_sq(&q_dist_sq[..k_eff]));
        }
        Ok(out)
    }

    /// Predicts `(means, stds)` across a batch of query rows `(Q, D)`.
    pub fn predict_batch(
        &self,
        queries: &ArrayView2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), ENNError> {
        if self.n == 0 {
            return Err(ENNError::InvalidParameter(
                "KrigSurrogate not fitted".to_string(),
            ));
        }
        if queries.ncols() != self.dim {
            return Err(ENNError::InvalidParameter(format!(
                "dimension mismatch: expected {}, got {}",
                self.dim,
                queries.ncols()
            )));
        }
        let nq = queries.nrows();
        let mut means = Array2::zeros((nq, self.num_metrics));
        let mut stds = Array2::zeros((nq, self.num_metrics));
        let mut scratch = Vec::new();
        for i in 0..nq {
            let row = queries.row(i);
            let preds = if let Some(slice) = row.as_slice() {
                self.predict_one(slice)?
            } else {
                scratch.clear();
                scratch.extend(row.iter().copied());
                self.predict_one(&scratch)?
            };
            for (m, p) in preds.iter().enumerate() {
                means[[i, m]] = p.mean;
                stds[[i, m]] = p.std;
            }
        }
        Ok((means, stds))
    }

    fn ingest_mut(&mut self, xs: &ArrayView2<f64>, ys: &ArrayView2<f64>) -> Result<(), ENNError> {
        if xs.nrows() != ys.nrows() {
            return Err(ENNError::InvalidParameter(format!(
                "row count mismatch: x has {}, y has {}",
                xs.nrows(),
                ys.nrows()
            )));
        }
        if xs.nrows() == 0 || xs.ncols() == 0 || ys.ncols() == 0 {
            return Err(ENNError::InvalidParameter(
                "observations must be non-empty".to_string(),
            ));
        }
        if self.n > 0 {
            if xs.ncols() != self.dim {
                return Err(ENNError::InvalidParameter(format!(
                    "dimension mismatch: expected {}, got {}",
                    self.dim,
                    xs.ncols()
                )));
            }
            if ys.ncols() != self.num_metrics {
                return Err(ENNError::InvalidParameter(format!(
                    "metric count mismatch: expected {}, got {}",
                    self.num_metrics,
                    ys.ncols()
                )));
            }
        }
        if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
            return Err(ENNError::InvalidParameter(
                "observations must be finite".to_string(),
            ));
        }
        if self.n == 0 {
            self.dim = xs.ncols();
            self.num_metrics = ys.ncols();
        }
        self.x_obs.reserve(xs.nrows() * self.dim);
        self.y_obs.reserve(ys.nrows() * self.num_metrics);
        for row in xs.rows() {
            if let Some(s) = row.as_slice() {
                self.x_obs.extend_from_slice(s);
            } else {
                self.x_obs.extend(row.iter().copied());
            }
        }
        for row in ys.rows() {
            if let Some(s) = row.as_slice() {
                self.y_obs.extend_from_slice(s);
            } else {
                self.y_obs.extend(row.iter().copied());
            }
        }
        self.n += xs.nrows();
        Ok(())
    }

    /// Exact full-`R^D` `k`-nearest-neighbor retrieval returning `(index,
    /// sq_dist)`.
    pub(super) fn knn_indices(&self, q: &[f64]) -> Vec<(usize, f64)> {
        let k_eff = self.config.k.min(self.n).min(MAX_K);
        let mut pairs: Vec<(usize, f64)> = (0..self.n)
            .map(|i| {
                let xi = &self.x_obs[i * self.dim..(i + 1) * self.dim];
                (i, sq_dist(xi, q))
            })
            .collect();
        let cmp =
            |a: &(usize, f64), b: &(usize, f64)| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0));
        if k_eff < pairs.len() {
            pairs.select_nth_unstable_by(k_eff - 1, cmp);
            pairs.truncate(k_eff);
        }
        pairs.sort_unstable_by(cmp);
        pairs
    }
}
