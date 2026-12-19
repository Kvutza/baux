use super::fit::KrigSurrogate;
use crate::error::ENNError;
use crate::hash::Prng;
use crate::semantics::optimizer::krig::{LocalKrig, MAX_K, sq_dist};
use crate::surrogate_api::{BoxedSurrogate, Surrogate, SurrogatePrediction};
use ndarray::{Array1, Array2, Array3, ArrayView2};
use std::cmp::Ordering;

const ELL_MULT: [f64; 6] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
const NUGGETS: [f64; 5] = [1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0e-1];

impl KrigSurrogate {
    /// Characteristic neighbor distance scale in full `R^D` for
    /// dimension-invariant Dubrule LOO lengthscale grids.
    fn median_scale(&self, anchors: &[usize]) -> f64 {
        let mut dists = Vec::new();
        for &a in anchors {
            let xa = &self.x_obs[a * self.dim..(a + 1) * self.dim];
            let nbrs = self.knn_indices(xa);
            for &(idx, d2) in &nbrs {
                if idx != a && d2 > 0.0 {
                    dists.push(d2.sqrt());
                }
            }
        }
        if dists.is_empty() {
            return self.config.lengthscale;
        }
        dists.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let med = dists[dists.len() / 2];
        if med.is_finite() && med > 1.0e-12 {
            med
        } else {
            self.config.lengthscale
        }
    }

    fn build_hoods(&self, anchors: &[usize], k_eff: usize) -> Vec<(Vec<usize>, Vec<f64>)> {
        let mut hoods = Vec::with_capacity(anchors.len());
        for &a in anchors {
            let xa = &self.x_obs[a * self.dim..(a + 1) * self.dim];
            let idxs: Vec<usize> = self.knn_indices(xa).into_iter().map(|(i, _)| i).collect();
            let mut d2_mat = vec![0.0; k_eff * k_eff];
            for i in 0..k_eff {
                let xi = &self.x_obs[idxs[i] * self.dim..(idxs[i] + 1) * self.dim];
                for j in (i + 1)..k_eff {
                    let xj = &self.x_obs[idxs[j] * self.dim..(idxs[j] + 1) * self.dim];
                    let d2 = sq_dist(xi, xj);
                    d2_mat[i * k_eff + j] = d2;
                    d2_mat[j * k_eff + i] = d2;
                }
            }
            hoods.push((idxs, d2_mat));
        }
        hoods
    }

    fn hood_mse(
        &self,
        hoods: &[(Vec<usize>, Vec<f64>)],
        k_eff: usize,
        m: usize,
        ell: f64,
        eta: f64,
    ) -> Option<f64> {
        let mut y_loc = [0.0; MAX_K];
        let mut sum_mse = 0.0;
        let mut valid = 0usize;
        for (idxs, d2_mat) in hoods {
            for (i, &idx) in idxs.iter().enumerate() {
                y_loc[i] = self.y_obs[idx * self.num_metrics + m];
            }
            let Ok(model) =
                LocalKrig::fit_dist(d2_mat, &y_loc[..k_eff], k_eff, self.config.kernel, ell, eta)
            else {
                continue;
            };
            let mse = model.dubrule_loo().mse;
            if mse.is_finite() {
                sum_mse += mse;
                valid += 1;
            }
        }
        (valid > 0).then(|| sum_mse / valid as f64)
    }

    fn tune_one(
        &self,
        hoods: &[(Vec<usize>, Vec<f64>)],
        k_eff: usize,
        base_ell: f64,
        m: usize,
    ) -> (f64, f64) {
        let mut best_mse = f64::INFINITY;
        let mut best_pair = (base_ell, self.config.nugget);
        for &mult in &ELL_MULT {
            let ell = base_ell * mult;
            for &nug in &NUGGETS {
                let eta = nug.max(self.config.nugget);
                if let Some(avg_mse) = self.hood_mse(hoods, k_eff, m, ell, eta)
                    && avg_mse < best_mse
                {
                    best_mse = avg_mse;
                    best_pair = (ell, eta);
                }
            }
        }
        best_pair
    }

    /// Tunes `(lengthscale, nugget)` per output metric via closed-form Dubrule
    /// LOO across local calibration neighborhoods.
    pub(super) fn tune_mut(&mut self) {
        self.tuned.resize(
            self.num_metrics,
            (self.config.lengthscale, self.config.nugget),
        );
        if !self.config.auto_tune || self.n < 3 {
            self.tuned
                .fill((self.config.lengthscale, self.config.nugget));
            return;
        }
        let k_eff = self.config.k.min(self.n).min(MAX_K);
        if k_eff < 3 {
            return;
        }
        let num_anchors = if self.n <= k_eff { 1 } else { self.n.min(16) };
        let anchors: Vec<usize> = (0..num_anchors)
            .map(|a| (a * self.n) / num_anchors)
            .collect();
        let base_ell = self.median_scale(&anchors);
        let hoods = self.build_hoods(&anchors, k_eff);
        for m in 0..self.num_metrics {
            self.tuned[m] = self.tune_one(&hoods, k_eff, base_ell, m);
        }
    }
}

impl KrigSurrogate {
    pub(crate) fn clear_mut(&mut self) {
        self.x_obs.clear();
        self.y_obs.clear();
        self.n = 0;
        self.dim = 0;
        self.num_metrics = 0;
        self.tuned.clear();
    }

    pub(crate) fn thaw_mut(&mut self, bytes: &[u8], pos: &mut usize) -> Result<(), ENNError> {
        use crate::snapshot_io::{MAX_DIM, MAX_METRICS, MAX_OBS, WireReader, bad_state};
        let mut reader = WireReader::from_slice(bytes, *pos);
        let has_obs = reader.read_bool()?;
        if !has_obs {
            *pos = reader.position();
            self.clear_mut();
            return Ok(());
        }
        let x = reader.read_mat(MAX_OBS, MAX_DIM, true)?;
        let y = reader.read_mat(x.nrows(), MAX_METRICS, true)?;
        if x.nrows() == 0 || x.ncols() == 0 || y.nrows() != x.nrows() || y.ncols() == 0 {
            return Err(bad_state("invalid frozen KrigSurrogate matrix shape"));
        }
        self.fit_mut(&x.view(), &y.view())?;
        *pos = reader.position();
        Ok(())
    }
}

impl Surrogate for KrigSurrogate {
    fn with_fit(
        mut self: Box<Self>,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        _yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(BoxedSurrogate, Prng), ENNError> {
        self.fit_mut(x, y)?;
        Ok((self, rng))
    }

    fn with_append(
        mut self: Box<Self>,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        _yvar_new: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(BoxedSurrogate, Prng), ENNError> {
        self.append_mut(x_new, y_new)?;
        Ok((self, rng))
    }

    fn predict(&self, x: &ArrayView2<f64>) -> Result<SurrogatePrediction, ENNError> {
        let (mu, se) = self.predict_batch(x)?;
        Ok(SurrogatePrediction { mu, se })
    }

    fn sample(
        &self,
        x: &ArrayView2<f64>,
        num_samples: usize,
        mut rng: Prng,
    ) -> Result<(Array3<f64>, Prng), ENNError> {
        let pred = self.predict(x)?;
        let nq = x.nrows();
        let m = self.num_metrics;
        let mut samples = Array3::zeros((num_samples, nq, m));
        for s in 0..num_samples {
            for i in 0..nq {
                for j in 0..m {
                    let (next_rng, z) = rng.standard_normal();
                    rng = next_rng;
                    samples[[s, i, j]] = pred.mu[[i, j]] + pred.se[[i, j]] * z;
                }
            }
        }
        Ok((samples, rng))
    }

    fn lengthscales(&self) -> Option<Array1<f64>> {
        let ell = self
            .tuned
            .first()
            .map(|&(l, _)| l)
            .unwrap_or(self.config.lengthscale);
        (self.dim > 0).then(|| Array1::from_elem(self.dim, ell))
    }

    fn fitted_metrics(&self) -> Option<usize> {
        (self.num_metrics > 0).then_some(self.num_metrics)
    }

    fn observation_count(&self) -> Option<usize> {
        (self.n > 0).then_some(self.n)
    }

    fn x_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        if idx >= self.n {
            return Err(ENNError::InvalidParameter(
                "row index out of bounds".to_string(),
            ));
        }
        let start = idx * self.dim;
        Ok(Array1::from_vec(
            self.x_obs[start..start + self.dim].to_vec(),
        ))
    }

    fn y_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        if idx >= self.n {
            return Err(ENNError::InvalidParameter(
                "row index out of bounds".to_string(),
            ));
        }
        let start = idx * self.num_metrics;
        Ok(Array1::from_vec(
            self.y_obs[start..start + self.num_metrics].to_vec(),
        ))
    }

    fn x_slice(&self, idx: usize) -> Result<std::borrow::Cow<'_, [f64]>, ENNError> {
        if idx >= self.n {
            return Err(ENNError::InvalidParameter(
                "row index out of bounds".to_string(),
            ));
        }
        let start = idx * self.dim;
        Ok(std::borrow::Cow::Borrowed(
            &self.x_obs[start..start + self.dim],
        ))
    }

    fn y_slice(&self, idx: usize) -> Result<std::borrow::Cow<'_, [f64]>, ENNError> {
        if idx >= self.n {
            return Err(ENNError::InvalidParameter(
                "row index out of bounds".to_string(),
            ));
        }
        let start = idx * self.num_metrics;
        Ok(std::borrow::Cow::Borrowed(
            &self.y_obs[start..start + self.num_metrics],
        ))
    }

    fn observations_x(&self) -> Result<Option<Array2<f64>>, ENNError> {
        if self.n == 0 {
            return Ok(None);
        }
        Array2::from_shape_vec((self.n, self.dim), self.x_obs.clone())
            .map(Some)
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))
    }

    fn observations_y(&self) -> Result<Option<Array2<f64>>, ENNError> {
        if self.n == 0 {
            return Ok(None);
        }
        Array2::from_shape_vec((self.n, self.num_metrics), self.y_obs.clone())
            .map(Some)
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))
    }

    fn cleared(mut self: Box<Self>) -> Result<BoxedSurrogate, ENNError> {
        self.clear_mut();
        Ok(self)
    }

    fn clone_box(&self) -> Result<BoxedSurrogate, ENNError> {
        Ok(Box::new(self.clone()))
    }

    fn freeze_surrogate(&self, buf: &mut Vec<u8>) -> Result<(), ENNError> {
        use crate::snapshot_io::{write_bool, write_mat};
        match (self.observations_x()?, self.observations_y()?) {
            (Some(x), Some(y)) => {
                write_bool(buf, true);
                write_mat(buf, &x);
                write_mat(buf, &y);
            }
            _ => write_bool(buf, false),
        }
        Ok(())
    }

    fn with_thawed(
        mut self: Box<Self>,
        bytes: &[u8],
        pos: &mut usize,
    ) -> Result<BoxedSurrogate, ENNError> {
        self.thaw_mut(bytes, pos)?;
        Ok(self)
    }

    fn hash_surrogate(&self, buf: &mut Vec<u8>) {
        let _ = self.freeze_surrogate(buf);
    }
}
