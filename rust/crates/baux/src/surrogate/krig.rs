//! Host full-space `KrigSurrogate` backed by `#![no_std]` Local Ordinary
//! Kriging (`laGP`, Gramacy & Apley 2015) with exact full-`R^D`
//! `k`-nearest-neighbor retrieval and closed-form Dubrule (1983) LOO
//! hyperparameter selection.

use std::cmp::Ordering;

use ndarray::{Array1, Array2, Array3, ArrayView2};

use crate::error::ENNError;
use crate::hash::Prng;
use crate::semantics::optimizer::krig::{KrigConfig, KrigPred, LocalKrig, MAX_K, sq_dist};
use crate::surrogate_api::{BoxedSurrogate, Surrogate, SurrogatePrediction};

/// Full-space Local Ordinary Kriging surrogate (`[Cat 3]` Stage 2 `laGP`).
///
/// Operates directly in ambient `R^D` with zero subspace or low-rank
/// truncation, exact `K_NN^{-1}` neighbor screening, signed-weight
/// extrapolation, `1.000x` duplicate-point immunity, and closed-form Dubrule
/// (1983) LOO tuning.
#[derive(Clone, Debug)]
pub struct KrigSurrogate {
    config: KrigConfig,
    x_obs: Vec<f64>,
    y_obs: Vec<f64>,
    n: usize,
    dim: usize,
    num_metrics: usize,
    tuned: Vec<(f64, f64)>,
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

    /// Fits the surrogate from scratch on full-space observations `(xs, ys)`.
    #[must_use]
    pub fn fit(mut self, xs: &ArrayView2<f64>, ys: &ArrayView2<f64>) -> Result<Self, ENNError> {
        self.config
            .validate()
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        self.x_obs.clear();
        self.y_obs.clear();
        self.n = 0;
        self.dim = 0;
        self.num_metrics = 0;
        self.tuned.clear();
        let next = self.ingest(xs, ys)?;
        Ok(next.tune_metrics())
    }

    /// Appends new observations `(xs, ys)` and refreshes Dubrule LOO
    /// parameters.
    #[must_use]
    pub fn append(self, xs: &ArrayView2<f64>, ys: &ArrayView2<f64>) -> Result<Self, ENNError> {
        self.config
            .validate()
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        let next = self.ingest(xs, ys)?;
        Ok(next.tune_metrics())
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
        let mut scratch = Vec::with_capacity(self.dim);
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

    fn ingest(mut self, xs: &ArrayView2<f64>, ys: &ArrayView2<f64>) -> Result<Self, ENNError> {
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
        if self.n == 0 {
            self.dim = xs.ncols();
            self.num_metrics = ys.ncols();
        } else {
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
        Ok(self)
    }

    /// Exact full-`R^D` `k`-nearest-neighbor retrieval returning `(index,
    /// sq_dist)`.
    fn knn_indices(&self, q: &[f64]) -> Vec<(usize, f64)> {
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

    /// Tunes `(lengthscale, nugget)` per output metric via closed-form Dubrule
    /// LOO across local calibration neighborhoods.
    fn tune_metrics(mut self) -> Self {
        self.tuned.resize(
            self.num_metrics,
            (self.config.lengthscale, self.config.nugget),
        );
        if !self.config.auto_tune || self.n < 3 {
            for slot in &mut self.tuned {
                *slot = (self.config.lengthscale, self.config.nugget);
            }
            return self;
        }

        let k_eff = self.config.k.min(self.n).min(MAX_K);
        if k_eff < 3 {
            return self;
        }

        // Select up to 16 deterministic calibration anchors evenly across the
        // dataset.
        let num_anchors = if self.n <= k_eff { 1 } else { self.n.min(16) };
        let mut anchors = Vec::with_capacity(num_anchors);
        for a in 0..num_anchors {
            anchors.push((a * self.n) / num_anchors);
        }
        let base_ell = self.median_scale(&anchors);

        // Precompute local neighborhood indices and pairwise squared distances
        // once.
        let mut hoods: Vec<(Vec<usize>, Vec<f64>)> = Vec::with_capacity(num_anchors);
        for &a in &anchors {
            let xa = &self.x_obs[a * self.dim..(a + 1) * self.dim];
            let nbrs = self.knn_indices(xa);
            let idxs: Vec<usize> = nbrs.iter().map(|&(idx, _)| idx).collect();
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

        const ELL_MULT: [f64; 6] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
        const NUGGETS: [f64; 5] = [1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0e-1];

        let mut y_loc = [0.0; MAX_K];
        for m in 0..self.num_metrics {
            let mut best_mse = f64::INFINITY;
            let mut best_pair = (base_ell, self.config.nugget);
            for &mult in &ELL_MULT {
                let ell = base_ell * mult;
                for &nug in &NUGGETS {
                    let eta = nug.max(self.config.nugget);
                    let mut sum_mse = 0.0;
                    let mut valid = 0usize;
                    for (idxs, d2_mat) in &hoods {
                        for (i, &idx) in idxs.iter().enumerate() {
                            y_loc[i] = self.y_obs[idx * self.num_metrics + m];
                        }
                        if let Ok(model) = LocalKrig::fit_dist(
                            d2_mat,
                            &y_loc[..k_eff],
                            k_eff,
                            self.config.kernel,
                            ell,
                            eta,
                        ) {
                            let mse = model.dubrule_loo().mse;
                            if mse.is_finite() {
                                sum_mse += mse;
                                valid += 1;
                            }
                        }
                    }
                    if valid > 0 {
                        let avg_mse = sum_mse / valid as f64;
                        if avg_mse < best_mse {
                            best_mse = avg_mse;
                            best_pair = (ell, eta);
                        }
                    }
                }
            }
            self.tuned[m] = best_pair;
        }
        self
    }
}

impl Surrogate for KrigSurrogate {
    fn with_fit(
        self: Box<Self>,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        _yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(BoxedSurrogate, Prng), ENNError> {
        let fitted = (*self).fit(x, y)?;
        Ok((Box::new(fitted), rng))
    }

    fn with_append(
        self: Box<Self>,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        _yvar_new: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(BoxedSurrogate, Prng), ENNError> {
        let updated = (*self).append(x_new, y_new)?;
        Ok((Box::new(updated), rng))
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
        self.x_obs.clear();
        self.y_obs.clear();
        self.n = 0;
        self.dim = 0;
        self.num_metrics = 0;
        self.tuned.clear();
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
        self: Box<Self>,
        bytes: &[u8],
        pos: &mut usize,
    ) -> Result<BoxedSurrogate, ENNError> {
        use crate::snapshot_io::{MAX_DIM, MAX_METRICS, MAX_OBS, WireReader, bad_state};
        let mut reader = WireReader::from_slice(bytes, *pos);
        let has_obs = reader.read_bool()?;
        if !has_obs {
            *pos = reader.position();
            return self.cleared();
        }
        let x = reader.read_mat(MAX_OBS, MAX_DIM, true)?;
        let y = reader.read_mat(x.nrows(), MAX_METRICS, true)?;
        if x.nrows() == 0 || x.ncols() == 0 || y.nrows() != x.nrows() || y.ncols() == 0 {
            return Err(bad_state("invalid frozen KrigSurrogate matrix shape"));
        }
        let fitted = (*self).fit(&x.view(), &y.view())?;
        *pos = reader.position();
        Ok(Box::new(fitted))
    }

    fn hash_surrogate(&self, buf: &mut Vec<u8>) {
        let _ = self.freeze_surrogate(buf);
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, array};

    use super::*;
    use crate::optimizer_config::ENNSurrogateConfig;
    use crate::semantics::optimizer::krig::KrigKernel;
    use crate::surrogate::ENNSurrogate;

    fn sample_box(n: usize, dim: usize, mut rng: Prng) -> (Array2<f64>, Prng) {
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..(n * dim) {
            let (next, word) = rng.next_u64();
            rng = next;
            let u = ((word >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            data.push(2.0 * u - 1.0);
        }
        (Array2::from_shape_vec((n, dim), data).unwrap(), rng)
    }

    fn eval_ellipsoid(x: &ArrayView2<f64>) -> Array2<f64> {
        let n = x.nrows();
        let d = x.ncols();
        let mut y = Array2::zeros((n, 1));
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..d {
                let frac = if d > 1 {
                    j as f64 / (d - 1) as f64
                } else {
                    0.0
                };
                let w = 10.0_f64.powf(3.0 * frac);
                let v = x[[i, j]];
                sum += w * v * v;
            }
            y[[i, 0]] = sum;
        }
        y
    }

    fn eval_rosenbrock(x: &ArrayView2<f64>) -> Array2<f64> {
        let n = x.nrows();
        let d = x.ncols();
        let mut y = Array2::zeros((n, 1));
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..(d - 1) {
                let z0 = 2.0 * x[[i, j]];
                let z1 = 2.0 * x[[i, j + 1]];
                let t1 = z1 - z0 * z0;
                let t2 = 1.0 - z0;
                sum += 100.0 * t1 * t1 + t2 * t2;
            }
            y[[i, 0]] = sum;
        }
        y
    }

    fn vec_median(vals: &[f64]) -> f64 {
        let mut s = vals.to_vec();
        s.sort_unstable_by(|a, b| a.total_cmp(b));
        let mid = s.len() / 2;
        if s.len().is_multiple_of(2) {
            0.5 * (s[mid - 1] + s[mid])
        } else {
            s[mid]
        }
    }

    fn vec_iqr(vals: &[f64]) -> f64 {
        let mut s = vals.to_vec();
        s.sort_unstable_by(|a, b| a.total_cmp(b));
        let q1 = s[s.len() / 4];
        let q3 = s[(3 * s.len()) / 4];
        q3 - q1
    }

    #[test]
    fn krig_extrap() {
        // Linear trend f(x) = 2 * x_0 + 1 on [0, 1] -> max observed y_j = 3.0.
        let xs = array![
            [0.0, 0.0],
            [0.2, 0.0],
            [0.4, 0.0],
            [0.6, 0.0],
            [0.8, 0.0],
            [1.0, 0.0]
        ];
        let ys = array![[1.0], [1.4], [1.8], [2.2], [2.6], [3.0]];
        let max_y = 3.0;

        let krig = KrigSurrogate::new(KrigConfig {
            kernel: KrigKernel::Matern52,
            k: 6,
            lengthscale: 1.5,
            nugget: 1.0e-8,
            auto_tune: false,
        })
        .fit(&xs.view(), &ys.view())
        .unwrap();

        // Query outside the convex hull at x = [1.2, 0.0] (true y = 3.4).
        let q = [1.2, 0.0];
        let pred = krig.predict_one(&q).unwrap()[0];
        println!(
            "krig_extrap linear: max_y={max_y:.4}, true=3.4000, krig_mean={:.6}, krig_std={:.6}",
            pred.mean, pred.std
        );
        assert!(
            pred.mean > max_y + 0.2,
            "Kriging must escape convex hull (> {max_y}), got {}",
            pred.mean
        );

        // Quadratic trend f(x) = x_0^2 on [0, 1] -> max observed y_j = 1.0.
        let y_quad = array![[0.0], [0.04], [0.16], [0.36], [0.64], [1.0]];
        let krig = krig.fit(&xs.view(), &y_quad.view()).unwrap();
        let pred_q = krig.predict_one(&q).unwrap()[0];
        println!(
            "krig_extrap quad:   max_y=1.0000, true=1.4400, krig_mean={:.6}, krig_std={:.6}",
            pred_q.mean, pred_q.std
        );
        assert!(
            pred_q.mean > 1.2,
            "Kriging must escape quadratic convex hull (> 1.0), got {}",
            pred_q.mean
        );
    }

    #[test]
    fn krig_duplicates() {
        let rng = Prng::from_seed(1337);
        let (x_base, rng) = sample_box(8, 4, rng);
        let y_base = Array2::from_shape_fn((8, 1), |(i, _)| {
            let mut s = 0.0;
            for c in 0..4 {
                let v = x_base[[i, c]];
                s += (c as f64 + 1.0) * v * v;
            }
            0.25 * s
        });

        // Duplicate row 0 ten times (10 total copies of row 0 -> 17 total rows
        // <= k = 32).
        let mut x_dup_rows = Vec::with_capacity(17 * 4);
        let mut y_dup_rows = Vec::with_capacity(17);
        for _ in 0..10 {
            for c in 0..4 {
                x_dup_rows.push(x_base[[0, c]]);
            }
            y_dup_rows.push(y_base[[0, 0]]);
        }
        for i in 1..8 {
            for c in 0..4 {
                x_dup_rows.push(x_base[[i, c]]);
            }
            y_dup_rows.push(y_base[[i, 0]]);
        }
        let x_dup = Array2::from_shape_vec((17, 4), x_dup_rows).unwrap();
        let y_dup = Array2::from_shape_vec((17, 1), y_dup_rows).unwrap();

        let cfg = KrigConfig {
            kernel: KrigKernel::Matern52,
            k: 32,
            lengthscale: 2.0,
            nugget: 1.0e-10,
            auto_tune: false,
        };
        let orig = KrigSurrogate::new(cfg)
            .fit(&x_base.view(), &y_base.view())
            .unwrap();

        let dup = KrigSurrogate::new(cfg)
            .fit(&x_dup.view(), &y_dup.view())
            .unwrap();

        let (queries, _) = sample_box(16, 4, rng);
        let (mu_a, sd_a) = orig.predict_batch(&queries.view()).unwrap();
        let (mu_b, sd_b) = dup.predict_batch(&queries.view()).unwrap();

        let mut max_mu_diff = 0.0_f64;
        let mut max_sd_diff = 0.0_f64;
        let mut max_ratio_err = 0.0_f64;
        for i in 0..queries.nrows() {
            let dm = (mu_a[[i, 0]] - mu_b[[i, 0]]).abs();
            let ds = (sd_a[[i, 0]] - sd_b[[i, 0]]).abs();
            let ratio = sd_b[[i, 0]] / sd_a[[i, 0]];
            max_mu_diff = max_mu_diff.max(dm);
            max_sd_diff = max_sd_diff.max(ds);
            max_ratio_err = max_ratio_err.max((ratio - 1.0).abs());
            assert!(
                dm < 1.0e-6,
                "duplicate mean drift at query {i}: orig={} dup={} diff={dm}",
                mu_a[[i, 0]],
                mu_b[[i, 0]]
            );
            assert!(
                ds < 1.0e-6,
                "duplicate std drift at query {i}: orig={} dup={} diff={ds}",
                sd_a[[i, 0]],
                sd_b[[i, 0]]
            );
        }
        println!(
            "krig_duplicates (10x copy): max_mu_diff={max_mu_diff:.3e}, max_sd_diff={max_sd_diff:.3e}, std_ratio=1.000±{max_ratio_err:.3e}"
        );
    }

    #[test]
    fn krig_dubrule() {
        let rng = Prng::from_seed(2026);
        let k = 12usize;
        let dim = 4usize;
        let (xs, _) = sample_box(k, dim, rng);
        let ys = eval_rosenbrock(&xs.view());
        let x_flat: Vec<f64> = xs.iter().copied().collect();
        let y_vec: Vec<f64> = ys.iter().copied().collect();

        for kernel in [KrigKernel::Matern52, KrigKernel::SquaredExp] {
            let ell = 1.75;
            let nug = 1.0e-5;
            let full = LocalKrig::fit_flat(&x_flat, dim, k, &y_vec, kernel, ell, nug).unwrap();
            let loo = full.dubrule_loo();
            assert_eq!(loo.count, k);

            let mut max_err = 0.0_f64;
            for hold in 0..k {
                let mut sub_x = Vec::with_capacity((k - 1) * dim);
                let mut sub_y = Vec::with_capacity(k - 1);
                for i in 0..k {
                    if i == hold {
                        continue;
                    }
                    sub_x.extend_from_slice(&x_flat[i * dim..(i + 1) * dim]);
                    sub_y.push(y_vec[i]);
                }
                let sub =
                    LocalKrig::fit_flat(&sub_x, dim, k - 1, &sub_y, kernel, ell, nug).unwrap();
                let q = &x_flat[hold * dim..(hold + 1) * dim];
                let brute_pred = sub.predict_point(&sub_x, dim, q).mean;
                let brute_err = y_vec[hold] - brute_pred;
                let diff = (loo.errors[hold] - brute_err).abs();
                max_err = max_err.max(diff);
                assert!(
                    diff < 1.0e-9,
                    "Dubrule LOO mismatch on {:?} fold {hold}: dubrule={} brute={} diff={diff}",
                    kernel,
                    loo.errors[hold],
                    brute_err
                );
            }
            println!(
                "krig_dubrule {:?}: max_abs_diff={max_err:.3e}, loo_mse={:.6}",
                kernel, loo.mse
            );
        }
    }

    fn run_suite<F>(name: &str, dim: usize, f: F)
    where
        F: Fn(&ArrayView2<f64>) -> Array2<f64>,
    {
        const SEEDS: [u64; 5] = [11, 22, 33, 44, 55];
        const N_TRAIN: usize = 80;
        const N_TEST: usize = 40;

        let mut krig_rmses = Vec::with_capacity(SEEDS.len());
        let mut enn_rmses = Vec::with_capacity(SEEDS.len());

        for &seed in &SEEDS {
            let rng = Prng::from_seed(seed);
            let (x_train, rng) = sample_box(N_TRAIN, dim, rng);
            let y_train = f(&x_train.view());
            let (x_test, _) = sample_box(N_TEST, dim, rng);
            let y_test = f(&x_test.view());

            let krig = KrigSurrogate::new(KrigConfig {
                kernel: KrigKernel::Matern52,
                k: 16,
                lengthscale: 1.0,
                nugget: 1.0e-8,
                auto_tune: true,
            })
            .fit(&x_train.view(), &y_train.view())
            .unwrap();
            let (k_mu, _) = krig.predict_batch(&x_test.view()).unwrap();

            let enn_cfg = ENNSurrogateConfig {
                k: 16,
                num_candidates: 16,
                num_samples: 8,
                ..Default::default()
            };
            let (enn, _) = ENNSurrogate::new(enn_cfg)
                .fit(
                    &x_train.view(),
                    &y_train.view(),
                    None,
                    Prng::from_seed(seed),
                )
                .unwrap();
            let e_pred = enn.predict(&x_test.view()).unwrap();

            let mut k_sq = 0.0;
            let mut e_sq = 0.0;
            for i in 0..N_TEST {
                let yt = y_test[[i, 0]];
                let kd = k_mu[[i, 0]] - yt;
                let ed = e_pred.mu[[i, 0]] - yt;
                k_sq += kd * kd;
                e_sq += ed * ed;
            }
            krig_rmses.push((k_sq / N_TEST as f64).sqrt());
            enn_rmses.push((e_sq / N_TEST as f64).sqrt());
        }

        let k_mean = krig_rmses.iter().sum::<f64>() / krig_rmses.len() as f64;
        let e_mean = enn_rmses.iter().sum::<f64>() / enn_rmses.len() as f64;
        let k_med = vec_median(&krig_rmses);
        let e_med = vec_median(&enn_rmses);
        let k_iqr = vec_iqr(&krig_rmses);
        let e_iqr = vec_iqr(&enn_rmses);
        let ratio = e_mean / k_mean;
        println!(
            "krig_bench {name:<16} D={dim:<2} | Krig RMSE mean={k_mean:10.3} med={k_med:10.3} iqr={k_iqr:8.3} | ENN RMSE mean={e_mean:10.3} med={e_med:10.3} iqr={e_iqr:8.3} | gain={ratio:.2}x"
        );
        assert!(
            k_mean < e_mean && k_med < e_med,
            "{name} D={dim}: expected KrigSurrogate (mean={k_mean:.3}, med={k_med:.3}) to beat ENN (mean={e_mean:.3}, med={e_med:.3})"
        );
    }

    #[test]
    fn krig_benchmark() {
        run_suite("Ellipsoid", 8, eval_ellipsoid);
        run_suite("Rosenbrock", 8, eval_rosenbrock);
        run_suite("Ellipsoid", 64, eval_ellipsoid);
        run_suite("Rosenbrock", 64, eval_rosenbrock);
    }
}
