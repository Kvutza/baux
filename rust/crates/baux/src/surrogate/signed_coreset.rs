//! Host `Surrogate` adapter for the `#![no_std]` `SignedCoreset`
//! (`NoDim.norma_core`) and dead-zone RKHS Kaczmarz tilted-cone bounds
//! (`SecantOnline.{kacz_noisy, cone_cert}`).

use ndarray::{Array1, Array2, Array3, ArrayView2};

use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer_config::ENNSurrogateConfig;
use crate::semantics::optimizer::{ConeBound, KrigConfig, SignedCoreset, SignedCoresetConfig};
use crate::surrogate::{ENNSurrogate, KrigSurrogate};
use crate::surrogate_api::{BoxedSurrogate, Surrogate, SurrogatePrediction};

/// Selectable black-box surrogate mode in `baux`.
#[derive(Clone, Debug)]
pub enum SurrogateKind {
    Enn(ENNSurrogateConfig),
    Krig(KrigConfig),
    SignedCoreset(SignedCoresetConfig),
}

impl SurrogateKind {
    pub fn build(self) -> BoxedSurrogate {
        match self {
            Self::Enn(config) => Box::new(ENNSurrogate::new(config)),
            Self::Krig(config) => Box::new(KrigSurrogate::new(config)),
            Self::SignedCoreset(config) => Box::new(SignedCoresetSurrogate::new(config)),
        }
    }
}

/// Multi-output host surrogate backed by `#![no_std]` [`SignedCoreset`]
/// instances.
///
/// Uses zero Gram matrices and evaluates each output in `O(r)` kernel
/// evaluations, with uncertainty intervals derived from dead-zone RKHS Kaczmarz
/// tilted cones.
#[derive(Clone, Debug)]
pub struct SignedCoresetSurrogate {
    config: SignedCoresetConfig,
    coresets: Vec<SignedCoreset>,
    x_obs: Option<Array2<f64>>,
    y_obs: Option<Array2<f64>>,
}

impl SignedCoresetSurrogate {
    pub fn new(config: SignedCoresetConfig) -> Self {
        Self {
            config,
            coresets: Vec::new(),
            x_obs: None,
            y_obs: None,
        }
    }

    pub const fn config(&self) -> SignedCoresetConfig {
        self.config
    }

    pub fn coresets(&self) -> &[SignedCoreset] {
        &self.coresets
    }

    /// Computes multi-anchor dead-zone Kaczmarz tilted-cone bounds
    /// (`SecantOnline.cone_cert`) for each query row and each output metric
    /// `[query_idx][metric_idx]`.
    pub fn cone_bounds(&self, x: &ArrayView2<f64>) -> Result<Vec<Vec<ConeBound>>, ENNError> {
        if self.coresets.is_empty() {
            return Err(ENNError::InvalidParameter(
                "SignedCoresetSurrogate not fitted".to_string(),
            ));
        }
        let dim = self.coresets[0].dim();
        if x.ncols() != dim {
            return Err(ENNError::InvalidParameter(format!(
                "dimension mismatch: expected {dim}, got {}",
                x.ncols()
            )));
        }
        let mut out = Vec::with_capacity(x.nrows());
        for row in x.rows() {
            let q = row
                .as_slice()
                .map(|s| s.to_vec())
                .unwrap_or_else(|| row.to_vec());
            let bounds = self.coresets.iter().map(|c| c.cone_bounds(&q)).collect();
            out.push(bounds);
        }
        Ok(out)
    }

    fn ingest(mut self, x: &ArrayView2<f64>, y: &ArrayView2<f64>) -> Result<Self, ENNError> {
        if x.nrows() != y.nrows() {
            return Err(ENNError::InvalidParameter(format!(
                "row count mismatch: x has {}, y has {}",
                x.nrows(),
                y.nrows()
            )));
        }
        if x.nrows() == 0 || x.ncols() == 0 || y.ncols() == 0 {
            return Err(ENNError::InvalidParameter(
                "observations must be non-empty".to_string(),
            ));
        }
        if self.coresets.is_empty() {
            let dim = x.ncols();
            let mut coresets = Vec::with_capacity(y.ncols());
            for _ in 0..y.ncols() {
                coresets.push(
                    SignedCoreset::new(dim, self.config)
                        .map_err(|e| ENNError::InvalidParameter(e.to_string()))?,
                );
            }
            self.coresets = coresets;
        } else {
            let dim = self.coresets[0].dim();
            if x.ncols() != dim {
                return Err(ENNError::InvalidParameter(format!(
                    "dimension mismatch: expected {dim}, got {}",
                    x.ncols()
                )));
            }
            if y.ncols() != self.coresets.len() {
                return Err(ENNError::InvalidParameter(format!(
                    "metric count mismatch: expected {}, got {}",
                    self.coresets.len(),
                    y.ncols()
                )));
            }
        }

        let mut scratch = Vec::new();
        self.coresets = self
            .coresets
            .into_iter()
            .enumerate()
            .map(|(m, mut coreset)| {
                for row_idx in 0..x.nrows() {
                    let x_row = x.row(row_idx);
                    let q: &[f64] = if let Some(s) = x_row.as_slice() {
                        s
                    } else {
                        scratch.clear();
                        scratch.extend(x_row.iter().copied());
                        &scratch
                    };
                    let (next, _) = coreset
                        .observe(q, y[[row_idx, m]])
                        .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                    coreset = next;
                }
                Ok(coreset)
            })
            .collect::<Result<Vec<_>, ENNError>>()?;
        Ok(self)
    }
}

impl Surrogate for SignedCoresetSurrogate {
    fn with_fit(
        mut self: Box<Self>,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        _yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(BoxedSurrogate, Prng), ENNError> {
        self.coresets.clear();
        let mut next = (*self).ingest(x, y)?;
        next.x_obs = Some(x.to_owned());
        next.y_obs = Some(y.to_owned());
        Ok((Box::new(next), rng))
    }

    fn with_append(
        self: Box<Self>,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        _yvar_new: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(BoxedSurrogate, Prng), ENNError> {
        let mut next = (*self).ingest(x_new, y_new)?;
        match (&mut next.x_obs, &mut next.y_obs) {
            (Some(x_prev), Some(y_prev)) => {
                let x_cat = ndarray::concatenate(ndarray::Axis(0), &[x_prev.view(), x_new.view()])
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                let y_cat = ndarray::concatenate(ndarray::Axis(0), &[y_prev.view(), y_new.view()])
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                *x_prev = x_cat;
                *y_prev = y_cat;
            }
            _ => {
                next.x_obs = Some(x_new.to_owned());
                next.y_obs = Some(y_new.to_owned());
            }
        }
        Ok((Box::new(next), rng))
    }

    fn predict(&self, x: &ArrayView2<f64>) -> Result<SurrogatePrediction, ENNError> {
        if self.coresets.is_empty() {
            return Err(ENNError::InvalidParameter(
                "SignedCoresetSurrogate not fitted".to_string(),
            ));
        }
        let dim = self.coresets[0].dim();
        if x.ncols() != dim {
            return Err(ENNError::InvalidParameter(format!(
                "dimension mismatch: expected {dim}, got {}",
                x.ncols()
            )));
        }
        let n = x.nrows();
        let m = self.coresets.len();
        let mut mu = Array2::zeros((n, m));
        let mut se = Array2::zeros((n, m));
        for i in 0..n {
            let row = x.row(i);
            let q = row
                .as_slice()
                .map(|s| s.to_vec())
                .unwrap_or_else(|| row.to_vec());
            for (j, coreset) in self.coresets.iter().enumerate() {
                mu[[i, j]] = coreset.predict_coreset(&q);
                se[[i, j]] = coreset.cone_bounds(&q).radius;
            }
        }
        Ok(SurrogatePrediction { mu, se })
    }

    fn sample(
        &self,
        x: &ArrayView2<f64>,
        num_samples: usize,
        mut rng: Prng,
    ) -> Result<(Array3<f64>, Prng), ENNError> {
        let pred = self.predict(x)?;
        let n = x.nrows();
        let m = self.coresets.len();
        let mut samples = Array3::zeros((num_samples, n, m));
        for s in 0..num_samples {
            for i in 0..n {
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
        self.coresets
            .first()
            .map(|c| Array1::from_elem(c.dim(), self.config.lengthscale))
    }

    fn fitted_metrics(&self) -> Option<usize> {
        (!self.coresets.is_empty()).then_some(self.coresets.len())
    }

    fn observation_count(&self) -> Option<usize> {
        self.x_obs.as_ref().map(|x| x.nrows())
    }

    fn x_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        let x = self
            .x_obs
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        if idx >= x.nrows() {
            return Err(ENNError::InvalidParameter(
                "row index out of bounds".to_string(),
            ));
        }
        Ok(x.row(idx).to_owned())
    }

    fn y_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        let y = self
            .y_obs
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        if idx >= y.nrows() {
            return Err(ENNError::InvalidParameter(
                "row index out of bounds".to_string(),
            ));
        }
        Ok(y.row(idx).to_owned())
    }

    fn x_slice(&self, idx: usize) -> Result<std::borrow::Cow<'_, [f64]>, ENNError> {
        let x = self
            .x_obs
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        if idx >= x.nrows() {
            return Err(ENNError::InvalidParameter(
                "row index out of bounds".to_string(),
            ));
        }
        let row = x.row(idx);
        match row.to_slice() {
            Some(s) => Ok(std::borrow::Cow::Borrowed(s)),
            None => Ok(std::borrow::Cow::Owned(row.to_vec())),
        }
    }

    fn y_slice(&self, idx: usize) -> Result<std::borrow::Cow<'_, [f64]>, ENNError> {
        let y = self
            .y_obs
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        if idx >= y.nrows() {
            return Err(ENNError::InvalidParameter(
                "row index out of bounds".to_string(),
            ));
        }
        let row = y.row(idx);
        match row.to_slice() {
            Some(s) => Ok(std::borrow::Cow::Borrowed(s)),
            None => Ok(std::borrow::Cow::Owned(row.to_vec())),
        }
    }

    fn observations_x(&self) -> Result<Option<Array2<f64>>, ENNError> {
        Ok(self.x_obs.clone())
    }

    fn observations_y(&self) -> Result<Option<Array2<f64>>, ENNError> {
        Ok(self.y_obs.clone())
    }

    fn cleared(mut self: Box<Self>) -> Result<BoxedSurrogate, ENNError> {
        self.coresets.clear();
        self.x_obs = None;
        self.y_obs = None;
        Ok(self)
    }

    fn clone_box(&self) -> Result<BoxedSurrogate, ENNError> {
        Ok(Box::new(self.clone()))
    }

    fn freeze_surrogate(&self, buf: &mut Vec<u8>) -> Result<(), ENNError> {
        use crate::snapshot_io::{write_bool, write_mat};
        match (&self.x_obs, &self.y_obs) {
            (Some(x), Some(y)) => {
                write_bool(buf, true);
                write_mat(buf, x);
                write_mat(buf, y);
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
            return Err(bad_state(
                "invalid frozen SignedCoresetSurrogate matrix shape",
            ));
        }
        let (fitted, _) = self.with_fit(&x.view(), &y.view(), None, Prng::from_seed(0))?;
        *pos = reader.position();
        Ok(fitted)
    }

    fn hash_surrogate(&self, buf: &mut Vec<u8>) {
        let _ = self.freeze_surrogate(buf);
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;
    use crate::semantics::optimizer::rbf_kernel;

    #[test]
    fn signed_extrap() {
        // Matches NoDim.sign_extrap: signed L1 coreset can predict strictly
        // above max y_i, unlike convex-hull / Nadaraya-Watson / ENN averages.
        let config = SignedCoresetConfig {
            coreset_size: 8,
            lambda: 0.2,
            lengthscale: 0.5,
            noise_eta: 0.0,
            initial_radius: 2.0,
        };
        let coreset = SignedCoreset::new(2, config).unwrap();
        let x0 = [0.0, 0.0];
        let x1 = [10.0, 0.0];
        // Labels y = [1.0, 0.0], so max y_i = 1.0.
        let (coreset, _) = coreset.update_norma(&x0, 1.0).unwrap();
        let (coreset, _) = coreset.update_norma(&x1, 0.0).unwrap();

        let pred_at_x0 = coreset.predict_coreset(&x0);
        assert!(
            pred_at_x0 > 1.0,
            "expected signed extrapolation strictly past max y_i = 1.0, got {pred_at_x0}"
        );
    }

    #[test]
    fn coreset_eval() {
        let r = 16;
        let config = SignedCoresetConfig {
            coreset_size: r,
            lambda: 0.5,
            lengthscale: 1.0,
            noise_eta: 0.01,
            initial_radius: 2.0,
        };
        let mut coreset = SignedCoreset::new(4, config).unwrap();
        let n = 200;
        for i in 0..n {
            let t = i as f64 / n as f64;
            let x = [t, t * t, (t * 3.0).sin(), (t * 5.0).cos()];
            let y = (t * 2.0).sin();
            (coreset, _) = coreset.update_norma(&x, y).unwrap();
        }
        assert_eq!(coreset.step(), n);
        assert_eq!(coreset.coreset_len(), r);
        // NoDim.norma_core: L1 <= Me / lambda
        assert!(
            coreset.l1_weight() <= coreset.max_residual() / config.lambda + 1e-12,
            "L1 weight {} exceeded Me/lambda = {}",
            coreset.l1_weight(),
            coreset.max_residual() / config.lambda
        );
        // Evaluation uses O(r) points regardless of n = 200.
        let q = [0.25, 0.0625, 0.75_f64.sin(), 1.25_f64.cos()];
        let pred = coreset.predict_coreset(&q);
        assert!(pred.is_finite());
        assert!(coreset.error_bound() > 0.0);
    }

    #[test]
    fn kacz_noisy() {
        // SecantOnline.kacz_noisy + SecantOnline.cone_cert:
        // True function f(x) = 1.5 * k(x, c) with ||f||_H = 1.5, bounded noise
        // |xi| <= eta.
        let eta = 0.2;
        let ell = 1.0;
        let center = [0.0, 0.0];
        let f_true = |x: &[f64]| 1.5 * rbf_kernel(x, &center, ell);

        let config = SignedCoresetConfig {
            coreset_size: 16,
            lambda: 0.5,
            lengthscale: ell,
            noise_eta: eta,
            initial_radius: 1.5,
        };
        let coreset = SignedCoreset::new(2, config).unwrap();

        // 1. Pure noise within [-eta, eta] around f_hat = 0 at a point where f_true ~
        //    0: the dead-zone step (generated kacz kernel, proved by kacz_sound) must
        //    be 0 and perform zero updates.
        let far = [20.0, 20.0];
        let (coreset, step0) = coreset.update_kaczmarz(&far, 0.15).unwrap();
        assert_eq!(step0, 0.0);
        assert_eq!(coreset.kacz_updates(), 0);
        assert!((coreset.kacz_radius() - 1.5).abs() < 1e-12);

        // 2. Signal exceeding eta shrinks radius strictly (kacz_noisy).
        let r_before = coreset.kacz_radius();
        let noisy_y = f_true(&center) - 0.1; // |noise| = 0.1 <= eta = 0.2
        let (coreset, step1) = coreset.update_kaczmarz(&center, noisy_y).unwrap();
        assert!(step1 > 0.0);
        assert_eq!(coreset.kacz_updates(), 1);
        assert!(coreset.kacz_radius() < r_before);

        // 3. Tilted cone certificate (cone_cert) must enclose f_true(q) at arbitrary
        //    queries.
        for q in [[0.0, 0.0], [0.5, 0.0], [1.0, -0.5], [-0.3, 0.4]] {
            let cone = coreset.cone_bounds(&q);
            let true_val = f_true(&q);
            assert!(
                cone.lower - 1e-12 <= true_val && true_val <= cone.upper + 1e-12,
                "cone [{}, {}] failed to enclose f_true({:?}) = {}",
                cone.lower,
                cone.upper,
                q,
                true_val
            );
        }
    }

    #[test]
    fn surrogate_mode() {
        let cfg = SignedCoresetConfig {
            coreset_size: 8,
            lambda: 0.25,
            lengthscale: 1.0,
            noise_eta: 0.05,
            initial_radius: 2.0,
        };
        let surrogate = SurrogateKind::SignedCoreset(cfg).build();
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y = array![[1.0], [0.5], [0.2]];
        let rng = Prng::from_seed(42);
        let (fitted, rng) = surrogate.with_fit(&x.view(), &y.view(), None, rng).unwrap();
        assert_eq!(fitted.observation_count(), Some(3));
        assert_eq!(fitted.fitted_metrics(), Some(1));

        let x_new = array![[0.5, 0.5]];
        let y_new = array![[0.8]];
        let (updated, rng) = fitted
            .with_append(&x_new.view(), &y_new.view(), None, rng)
            .unwrap();
        assert_eq!(updated.observation_count(), Some(4));

        let q = array![[0.2, 0.2], [0.8, 0.1]];
        let pred = updated.predict(&q.view()).unwrap();
        assert_eq!(pred.mu.dim(), (2, 1));
        assert_eq!(pred.se.dim(), (2, 1));
        assert!(pred.mu.iter().all(|v| v.is_finite()));
        assert!(pred.se.iter().all(|v| v.is_finite() && *v >= 0.0));

        let (samples, _rng) = updated.sample(&q.view(), 5, rng).unwrap();
        assert_eq!(samples.dim(), (5, 2, 1));
    }
}
