//! Surrogate models for optimization.
//!
//! Reference:
//! - Mehul Bafna, Siddhant Anand Jadhav, and David Sweet, "Taking the GP Out of
//!   the Loop", ICML 2026 (PMLR 306:5179-5199, arXiv:2506.12818).

use ndarray::{Array3, ArrayView2};

use crate::error::ENNError;
use crate::fitter::ENNFitter;
use crate::hash::Prng;
use crate::knn::driver::IndexDriver;
use crate::layout::EnnStorage;
pub use crate::layout::MetricLearning;
use crate::model::ENN;
pub use crate::optimizer_config::ENNSurrogateConfig;
use crate::params::ENNParams;
pub use crate::surrogate_api::{BoxedSurrogate, Surrogate, SurrogatePrediction};

mod access;
mod krig;
mod protocol;
mod signed_coreset;

pub use crate::semantics::optimizer::{
    ConeBound, KRIG_MAX_K, KrigConfig, KrigKernel, KrigPred, LocalKrig, LooStats, SignedCoreset,
    SignedCoresetConfig,
};
pub use krig::KrigSurrogate;
pub use signed_coreset::{SignedCoresetSurrogate, SurrogateKind};

#[derive(Clone)]
pub struct ENNSurrogate {
    pub(super) config: ENNSurrogateConfig,
    pub(super) model: Option<ENN>,
    pub(super) params: Option<ENNParams>,
    pub(super) fitter: Option<ENNFitter>,
}

impl ENNSurrogate {
    pub fn new(config: ENNSurrogateConfig) -> Self {
        Self {
            config,
            model: None,
            params: None,
            fitter: None,
        }
    }

    pub fn config(&self) -> &ENNSurrogateConfig {
        &self.config
    }

    pub fn model(&self) -> Option<&ENN> {
        self.model.as_ref()
    }

    pub fn params(&self) -> Option<&ENNParams> {
        self.params.as_ref()
    }

    pub(crate) fn resolved_params(&self) -> Result<ENNParams, ENNError> {
        match self.params.as_ref() {
            Some(p) => Ok(*p),
            None => self.seed_params(),
        }
    }

    fn construct_model(
        &self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        mut rng: Prng,
    ) -> Result<(ENN, Prng), ENNError> {
        let mut model = ENN::new_options(
            x.to_owned(),
            y.to_owned(),
            yvar.map(|v| v.to_owned()),
            crate::ModelOptions {
                scale_x: self.config.scale_x,
                driver: self.config.index_driver,
                storage: self.config.storage,
                work_dir: self.config.work_dir.clone(),
                y_bounds: self.config.y_bounds.clone(),
            },
        )?;
        if self.config.metric_learning == MetricLearning::Auto {
            let (next, seed) = rng.next_u64();
            rng = next;
            model = model.enable_metric(self.config.tied_dims.clone(), seed)?;
        }
        if !self.config.tied_dims.is_empty() && model.tied_groups().is_empty() {
            model = model.set_tied(self.config.tied_dims.clone())?;
        }
        if !self.config.unscaled_dims.is_empty()
            && (self.config.scale_x || self.config.metric_learning == MetricLearning::Auto)
        {
            model = model.set_unscaled(self.config.unscaled_dims.clone())?;
        }
        if self.config.geometry != crate::semantics::neighbor::DistanceMetric::Euclidean {
            model = model.with_geometry(self.config.geometry);
        }
        if let Some(st) = self.config.stiefel.clone() {
            model = model.with_stiefel(st)?;
        }
        if let Some(aff) = self.config.affine.clone() {
            model = model.with_affine(aff)?;
        }
        Ok((model, rng))
    }

    fn refresh_mut(&mut self) -> Result<(), ENNError> {
        let Some(p) = self.params else {
            return Ok(());
        };
        let rank = self
            .config
            .stiefel
            .is_none()
            .then_some(self.config.stiefel_rank)
            .flatten();
        let cal = self
            .config
            .affine
            .is_none()
            .then_some(self.config.calibrate_alpha)
            .flatten();
        if let Some(model) = self.model.take() {
            self.model = Some(access::refresh_codomain(model, &p, rank, cal)?);
        }
        Ok(())
    }

    pub(super) fn seed_params(&self) -> Result<ENNParams, ENNError> {
        ENNParams::new(
            self.config.k,
            self.config.epistemic_scale,
            self.config.aleatoric_scale,
        )
        .map_err(|e| ENNError::InvalidParameter(e.to_string()))
    }

    fn fitter_mut(&mut self, rng: Prng) -> Result<Prng, ENNError> {
        if self.config.metric_learning == MetricLearning::Auto
            && let Some(model) = self.model.take()
        {
            self.model = Some(
                model.refresh_finite(self.config.k.max(1) as usize, &self.config.unscaled_dims)?,
            );
        }
        if self.config.num_candidates == 0 || self.config.num_samples == 0 {
            if self.params.is_none() {
                self.params = Some(self.seed_params()?);
            }
            self.refresh_mut()?;
            return Ok(rng);
        }
        let fitter = match self.fitter.take() {
            Some(f) => f,
            None => {
                let mut f = ENNFitter::new(self.config.k, self.config.infer_aleatoric_variance)
                    .with_bounds(self.config.y_bounds.clone());
                if let Some(p) = self.params {
                    f = f.with_params(p);
                }
                f
            }
        };
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
        let prior = match self.params {
            Some(p) => Some(p),
            None => Some(self.seed_params()?),
        };
        let (fitter, p, rng) = fitter.ask(
            model,
            self.config.num_candidates,
            self.config.num_samples,
            prior.as_ref(),
            rng,
        )?;
        self.params = Some(p);
        self.fitter = Some(fitter);
        self.refresh_mut()?;
        Ok(rng)
    }

    pub(crate) fn clear_mut(&mut self) -> Result<(), ENNError> {
        if let Some(model) = self.model.take() {
            model.backend.wait_flush()?;
            if matches!(self.config.storage, EnnStorage::Disk)
                && let Some(work_dir) = &self.config.work_dir
            {
                baux::neighbor_index::remove_store(work_dir)
                    .map_err(|error| ENNError::InvalidParameter(error.to_string()))?;
            }
        }
        self.params = None;
        self.fitter = None;
        Ok(())
    }

    pub fn cleared(mut self) -> Result<Self, ENNError> {
        self.clear_mut()?;
        Ok(self)
    }

    pub fn clear_observations(self) -> Result<Self, ENNError> {
        self.cleared()
    }

    pub(crate) fn fit_mut(
        &mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<Prng, ENNError> {
        let (rng, local_rng) = rng.fork();

        let (mut model, local_rng) = self.construct_model(x, y, yvar, local_rng)?;
        if self.config.metric_learning == MetricLearning::Auto {
            model =
                model.refresh_finite(self.config.k.max(1) as usize, &self.config.unscaled_dims)?;
        }

        if self.config.num_candidates == 0 || self.config.num_samples == 0 {
            if self.params.is_none() {
                self.params = Some(self.seed_params()?);
            }
            self.model = Some(model);
            self.fitter = None;
            self.refresh_mut()?;
            return Ok(rng);
        }

        let mut fitter = ENNFitter::new(self.config.k, self.config.infer_aleatoric_variance)
            .with_bounds(self.config.y_bounds.clone())
            .tell(x, y, yvar)?;
        if let Some(p) = self.params {
            fitter = fitter.with_params(p);
        }
        let prior = match self.params {
            Some(p) => Some(p),
            None => Some(self.seed_params()?),
        };
        let (fitter, p, _) = fitter.ask(
            &model,
            self.config.num_candidates,
            self.config.num_samples,
            prior.as_ref(),
            local_rng,
        )?;
        self.params = Some(p);
        self.model = Some(model);
        self.fitter = Some(fitter);
        self.refresh_mut()?;
        Ok(rng)
    }

    pub fn fit(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let rng = self.fit_mut(x, y, yvar, rng)?;
        Ok((self, rng))
    }

    pub(crate) fn append_mut(
        &mut self,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        yvar_new: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<Prng, ENNError> {
        const BULK_ROWS: usize = 4_096;
        let (rng, mut local_rng) = rng.fork();
        let is_disk = self.config.index_driver == IndexDriver::BpAnnDisk;
        let bulk_disk = is_disk && x_new.nrows() >= BULK_ROWS;
        let skip_fit = if let Some(model) = self.model.take() {
            let updated_model = model.add(x_new, y_new, yvar_new)?;
            self.model = Some(updated_model);
            if let Some(fitter) = self.fitter.take() {
                self.fitter = Some(fitter.tell(x_new, y_new, yvar_new)?);
            }
            bulk_disk || (is_disk && self.params.is_some())
        } else {
            let fitter = ENNFitter::new(self.config.k, self.config.infer_aleatoric_variance)
                .with_bounds(self.config.y_bounds.clone())
                .tell(x_new, y_new, yvar_new)?;
            let (model, next_local) = self.construct_model(x_new, y_new, yvar_new, local_rng)?;
            local_rng = next_local;
            self.model = Some(model);
            self.fitter = Some(fitter);
            bulk_disk
        };
        if (!skip_fit || bulk_disk)
            && let Some(model) = self.model.take()
        {
            self.model = Some(model.ensure_sync()?);
        }
        if !skip_fit {
            self.fitter_mut(local_rng)?;
        }
        if (!skip_fit || bulk_disk)
            && is_disk
            && let Some(model) = self.model.take()
        {
            self.model = Some(model.release_pages()?);
        }
        Ok(rng)
    }

    pub fn append(
        mut self,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        yvar_new: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let rng = self.append_mut(x_new, y_new, yvar_new, rng)?;
        Ok((self, rng))
    }

    pub fn fit_append(
        self,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        yvar_new: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        self.append(x_new, y_new, yvar_new, rng)
    }

    pub(crate) fn thaw_mut(&mut self, bytes: &[u8], pos: &mut usize) -> Result<(), ENNError> {
        use crate::snapshot_io::{WireReader, bad_state};
        let mut reader = WireReader::from_slice(bytes, *pos);
        self.clear_mut()?;
        if !reader.read_bool()? {
            *pos = reader.position();
            return Ok(());
        }
        let model = ENN::thaw_model(
            crate::ModelOptions {
                scale_x: self.config.scale_x,
                driver: self.config.index_driver,
                storage: self.config.storage,
                work_dir: self.config.work_dir.clone(),
                y_bounds: self.config.y_bounds.clone(),
            },
            self.config.tied_dims.clone(),
            if self.config.scale_x || self.config.metric_learning == MetricLearning::Auto {
                self.config.unscaled_dims.clone()
            } else {
                Vec::new()
            },
            self.config.geometry,
            self.config.stiefel.clone(),
            self.config.affine.clone(),
            &mut reader,
        )?;
        let params = if reader.read_bool()? {
            let kn = reader.read_int()?;
            let ep = reader.read_finite()?;
            let al = reader.read_finite()?;
            Some(ENNParams::new(kn, ep, al).map_err(|e| bad_state(e.to_string()))?)
        } else {
            None
        };
        let fitter = if reader.read_bool()? {
            Some(ENNFitter::thaw_fitter(
                self.config.y_bounds.clone(),
                &mut reader,
            )?)
        } else {
            None
        };
        self.model = Some(model);
        self.params = params;
        self.fitter = fitter;
        self.refresh_mut()?;
        *pos = reader.position();
        Ok(())
    }

    pub fn with_thawed(mut self, bytes: &[u8], pos: &mut usize) -> Result<Self, ENNError> {
        self.thaw_mut(bytes, pos)?;
        Ok(self)
    }
}

/// Evaluate posterior `(mu, se)` for all candidates in `pool` without
/// materializing a `(num_candidates, num_dim)` matrix.
pub fn predict_pool<P: crate::candidates::PullPool + ?Sized>(
    enn: &ENNSurrogate,
    pool: &P,
) -> Result<SurrogatePrediction, ENNError> {
    let model = enn
        .model()
        .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
    let params = enn.resolved_params()?;
    let config = enn.config();
    let fixed_y_scale = if config.num_candidates == 0 || config.num_samples == 0 {
        config.y_scale
    } else {
        None
    };
    crate::posterior::predict_model(model, &params, config.adapt_neighbors, fixed_y_scale, pool)
}

/// Draw Thompson posterior samples `(num_samples, num_candidates, num_metrics)`
/// for `pool` without materializing a `(num_candidates, num_dim)` matrix.
pub fn sample_pool<P: crate::candidates::PullPool + ?Sized>(
    enn: &ENNSurrogate,
    pool: &P,
    num_samples: usize,
    rng: Prng,
) -> Result<(Array3<f64>, Prng), ENNError> {
    let model = enn
        .model()
        .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))?;
    let params = enn.resolved_params()?;
    crate::posterior::sample_model(
        model,
        &params,
        enn.config().adapt_neighbors,
        pool,
        num_samples,
        rng,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn test_001() {
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 5,
            num_samples: 3,
            ..Default::default()
        };
        let surrogate = ENNSurrogate::new(config);

        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y = array![[0.0], [1.0], [1.0], [2.0]];

        let rng = Prng::from_seed(42);
        let (surrogate, _) = surrogate.fit(&x.view(), &y.view(), None, rng).unwrap();

        // Check model is fitted
        assert!(surrogate.model().is_some());
        assert!(surrogate.params().is_some());

        // Predict
        let x_query = array![[0.5, 0.5]];
        let pred = surrogate.predict(&x_query.view()).unwrap();
        assert_eq!(pred.mu.shape(), &[1, 1]);
        assert!(pred.mu[[0, 0]].is_finite());
    }

    /// Regression: incremental `fit` must not reuse stale `train_yvar` when the
    /// caller updates observation noise on prefix rows (same `x`/`y`, new
    /// `yvar` on old rows).
    #[test]
    fn regression_refit() {
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 4,
            num_samples: 2,
            ..Default::default()
        };
        let x0 = array![[0.0, 0.0], [1.0, 0.0]];
        let y0 = array![[0.0], [1.0]];
        let yvar0 = array![[1.0], [2.0]];
        let x1 = array![[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]];
        let y1 = array![[0.0], [1.0], [5.0]];
        let yvar1 = array![[1.0e6], [2.0], [1.0]];

        let rng_a = Prng::from_seed(11);
        let sur_inc = ENNSurrogate::new(config.clone());
        let (sur_inc, rng_a) = sur_inc
            .fit(&x0.view(), &y0.view(), Some(&yvar0.view()), rng_a)
            .unwrap();
        let (sur_inc, _) = sur_inc
            .fit(&x1.view(), &y1.view(), Some(&yvar1.view()), rng_a)
            .unwrap();
        let v_inc = sur_inc
            .model()
            .unwrap()
            .rows()
            .row_yvar(0)
            .unwrap()
            .unwrap()[[0]];

        let rng_b = Prng::from_seed(11);
        let sur_full = ENNSurrogate::new(config);
        let (sur_full, _) = sur_full
            .fit(&x1.view(), &y1.view(), Some(&yvar1.view()), rng_b)
            .unwrap();
        let v_full = sur_full
            .model()
            .unwrap()
            .rows()
            .row_yvar(0)
            .unwrap()
            .unwrap()[[0]];

        assert!(
            (v_inc - v_full).abs() < 1e-9,
            "train_yvar row0 incremental={v_inc} full_refit={v_full} (prefix yvar must refresh)"
        );
    }

    #[test]
    fn y_append() {
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 4,
            num_samples: 2,
            ..Default::default()
        };
        let x0 = array![[0.0, 0.0], [1.0, 0.0]];
        let y0 = array![[0.0], [1.0]];
        let x1 = array![[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]];
        let y1 = array![[0.0], [1.0], [f64::NAN]];

        let sur = ENNSurrogate::new(config);
        let rng = Prng::from_seed(42);
        let (sur, rng) = sur.fit(&x0.view(), &y0.view(), None, rng).unwrap();
        let result = sur.fit(&x1.view(), &y1.view(), None, rng);
        assert!(
            result.is_err(),
            "non-finite y on incremental append must be rejected (use tell)"
        );
    }

    #[test]
    fn test_004() {
        let pred = SurrogatePrediction {
            mu: array![[1.0], [2.0]],
            se: array![[0.1], [0.2]],
        };
        let cloned = pred.clone();
        assert_eq!(cloned.mu.shape(), &[2, 1]);
        assert_eq!(cloned.se.shape(), &[2, 1]);
        assert_eq!(cloned.mu[[1, 0]], 2.0);

        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 4,
            num_samples: 2,
            ..Default::default()
        };
        let sur = ENNSurrogate::new(config);
        let rng = Prng::from_seed(42);
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y = array![[0.0], [1.0], [2.0]];
        let (sur, rng) = sur.fit(&x.view(), &y.view(), None, rng).unwrap();
        let boxed = sur.clone_box().unwrap();
        let (boxed, _) = boxed
            .with_append(
                &array![[1.0, 1.0]].view(),
                &array![[10.0]].view(),
                None,
                rng,
            )
            .unwrap();
        assert_eq!(sur.observation_count(), Some(3));
        assert_eq!(boxed.observation_count(), Some(4));
        assert!(ENNSurrogateConfig::default().k >= 1);
    }

    #[test]
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    fn fit_search() {
        use crate::backend::EnnStorage;
        use crate::index::IndexDriver;
        use ndarray::Array2;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 2,
            num_samples: 2,
            index_driver: IndexDriver::BpAnnDisk,
            storage: EnnStorage::Disk,
            work_dir: Some(dir.path().to_path_buf()),
            scale_x: false,
            ..Default::default()
        };
        let sur = ENNSurrogate::new(config);
        let rng = Prng::from_seed(7);
        let x0 = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y0 = array![[0.0], [1.0], [0.5]];
        let (sur, rng) = sur.fit(&x0.view(), &y0.view(), None, rng).unwrap();

        let x1 = Array2::from_shape_fn((4_096, 2), |(i, j)| (i + j) as f64 * 0.001);
        let y1 = Array2::from_shape_fn((4_096, 1), |(i, _)| (i as f64) * 0.01);
        let (sur, _) = sur.append(&x1.view(), &y1.view(), None, rng).unwrap();

        let model = sur.model().expect("model");
        // Pending must be drained: otherwise disk search brute-forces
        // Θ(pending). Soft sync writes indexed_rows.bin; metadata may
        // lag until hard persist.
        let indexed = std::fs::read(dir.path().join("indexed_rows.bin"))
            .ok()
            .and_then(|b| {
                if b.len() >= 8 {
                    Some(u64::from_le_bytes(b[..8].try_into().ok()?) as usize)
                } else {
                    None
                }
            })
            .unwrap_or(0);
        assert_eq!(
            indexed,
            model.len(),
            "indexed_rows.bin must match num_obs after fit_append sync-before-fit"
        );
    }

    #[test]
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    fn disk_restart() {
        use crate::backend::EnnStorage;
        use crate::index::IndexDriver;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 2,
            num_samples: 2,
            index_driver: IndexDriver::BpAnnDisk,
            storage: EnnStorage::Disk,
            work_dir: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let surrogate = ENNSurrogate::new(config);
        let rng = Prng::from_seed(5);
        let x0 = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y0 = array![[0.0], [1.0], [0.5], [2.0]];
        let (surrogate, rng) = surrogate.fit(&x0.view(), &y0.view(), None, rng).unwrap();
        let other = dir.path().join("not_bpann.txt");
        std::fs::write(&other, "keep").unwrap();

        let surrogate = surrogate.cleared().unwrap();
        assert_eq!(surrogate.observation_count(), None);

        let x1 = array![[0.2, 0.2], [0.8, 0.3], [0.4, 0.9]];
        let y1 = array![[3.0], [4.0], [5.0]];
        let (surrogate, _) = surrogate.fit(&x1.view(), &y1.view(), None, rng).unwrap();
        assert_eq!(surrogate.observation_count(), Some(3));
        assert_eq!(surrogate.observations_y().unwrap().unwrap(), y1);
        assert_eq!(std::fs::read_to_string(other).unwrap(), "keep");
    }

    #[test]
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    fn fit_exist() {
        use crate::backend::EnnStorage;
        use crate::index::IndexDriver;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 2,
            num_samples: 2,
            index_driver: IndexDriver::BpAnnDisk,
            storage: EnnStorage::Disk,
            work_dir: Some(dir.path().to_path_buf()),
            scale_x: false,
            ..Default::default()
        };
        let sur = ENNSurrogate::new(config);
        let rng = Prng::from_seed(11);
        let x0 = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y0 = array![[0.0], [1.0], [0.5]];
        let (mut sur, mut rng) = sur.fit(&x0.view(), &y0.view(), None, rng).unwrap();
        assert!(sur.params().is_some(), "initial fit must set params");

        // One-row tells must not force soft-sync (tell-all path).
        let before = std::fs::metadata(dir.path().join("indexed_rows.bin"))
            .ok()
            .map(|m| m.len());
        for i in 0..20 {
            let x = array![[i as f64 * 0.01, 0.1]];
            let y = array![[i as f64 * 0.1]];
            let (next_sur, next_rng) = sur.append(&x.view(), &y.view(), None, rng).unwrap();
            sur = next_sur;
            rng = next_rng;
        }
        let after = std::fs::metadata(dir.path().join("indexed_rows.bin"))
            .ok()
            .map(|m| m.len());
        assert_eq!(
            before, after,
            "streaming one-row disk fit_append must not rewrite indexed_rows.bin"
        );
        assert_eq!(sur.model().expect("model").len(), 23);

        // wait_flush must not drain pending either.
        sur.wait_flush().unwrap();
        let after_wait = std::fs::metadata(dir.path().join("indexed_rows.bin"))
            .ok()
            .map(|m| m.len());
        assert_eq!(before, after_wait, "wait_flush must not force ensure_sync");
    }

    #[test]
    fn bounded_observations() {
        let bounds = array![[0.0, 1.0]];
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 4,
            num_samples: 3,
            y_bounds: Some(bounds.clone()),
            ..Default::default()
        };
        let sur = ENNSurrogate::new(config);
        let rng = Prng::from_seed(13);
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
        let y = array![[0.1], [0.3], [0.4], [0.8], [0.5]];
        let (sur, rng) = sur.fit(&x.view(), &y.view(), None, rng).unwrap();
        assert_eq!(sur.y_bounds(), Some(&bounds));
        assert!((sur.y_row(0).unwrap()[0] - 0.1).abs() < 1e-12);
        let obs_y = sur.observations_y().unwrap().unwrap();
        for i in 0..5 {
            assert!((obs_y[[i, 0]] - y[[i, 0]]).abs() < 1e-12);
        }
        let pred = sur.predict(&array![[0.25, 0.75]].view()).unwrap();
        assert!(pred.mu[[0, 0]] > 0.0 && pred.mu[[0, 0]] < 1.0);
        let (draws, _) = sur.sample(&array![[0.25, 0.75]].view(), 4, rng).unwrap();
        assert!(draws.iter().all(|&v| v > 0.0 && v < 1.0));
    }

    #[test]
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    fn auto_lengthscales() {
        use tempfile::TempDir;
        let dir = TempDir::new().unwrap();
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 2,
            num_samples: 2,
            index_driver: IndexDriver::BpAnnDisk,
            storage: EnnStorage::Disk,
            work_dir: Some(dir.path().to_path_buf()),
            metric_learning: MetricLearning::Auto,
            unscaled_dims: vec![1],
            ..Default::default()
        };
        let sur = ENNSurrogate::new(config);
        let rng = Prng::from_seed(23);
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y = array![[0.0], [1.0], [0.5], [1.5]];
        let (sur, _) = sur.fit(&x.view(), &y.view(), None, rng).unwrap();
        let ls = sur.lengthscales().unwrap();
        assert_eq!(ls.len(), 2);
        assert!((ls.mean().unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn recipe_surrogate() {
        use crate::config::{
            DistanceMetric, NeighborRule, SurrogateConfig, SurrogateFit, SurrogateRecipe,
        };
        let recipe = SurrogateRecipe {
            neighbors: 12,
            neighbor_rule: NeighborRule::RiskPrefix,
            epistemic_scale: 2.5,
            aleatoric_scale: 0.05,
            y_scale: 3.0,
            metric: DistanceMetric::Hyperbolic,
            local_neighbors: Some(6),
            fit: SurrogateFit::Fixed,
            fit_candidates: None,
            fit_samples: None,
            ..SurrogateRecipe::default()
        };
        let SurrogateConfig::ENN(enn) = SurrogateConfig::from_recipe(&recipe).unwrap() else {
            panic!("expected ENN surrogate config");
        };
        let sur = ENNSurrogate::new(enn);
        let x = Array2::from_shape_fn((8, 3), |(i, j)| (i as f64 * 0.2) + (j as f64 * 0.1));
        let y = Array2::from_shape_fn((8, 1), |(i, _)| (i as f64).sin());
        let rng = Prng::from_seed(7);
        let (sur, _) = sur.fit(&x.view(), &y.view(), None, rng).unwrap();
        let pred = sur.predict(&x.view()).unwrap();
        assert_eq!(pred.mu.shape(), &[8, 1]);
        assert!(pred.se.iter().all(|v| v.is_finite() && *v > 0.0));
        let params = sur.params().expect("seeded params");
        assert!((params.epistemic_scale - 2.5).abs() < 1.0e-12);
        assert!((params.aleatoric_scale - 0.05).abs() < 1.0e-12);
    }

    struct SparseMockPool {
        center: Vec<f64>,
        deltas: Vec<Vec<(usize, f64)>>,
    }

    impl crate::candidates::PullPool for SparseMockPool {
        fn num_candidates(&self) -> usize {
            self.deltas.len()
        }

        fn num_dim(&self) -> usize {
            self.center.len()
        }

        fn write_row(&self, cand: usize, out: &mut [f64]) {
            out[..self.center.len()].copy_from_slice(&self.center);
            for &(j, v) in &self.deltas[cand] {
                out[j] = v;
            }
        }

        fn sparse_center(&self) -> Option<&[f64]> {
            Some(&self.center)
        }

        fn pack_deltas(
            &self,
            cand: usize,
            out_idx: &mut [usize],
            out_val: &mut [f64],
        ) -> Option<usize> {
            let d = &self.deltas[cand];
            if d.len() > out_idx.len().min(out_val.len()) {
                return None;
            }
            for (k, &(j, v)) in d.iter().enumerate() {
                out_idx[k] = j;
                out_val[k] = v;
            }
            Some(d.len())
        }
    }

    #[test]
    fn streaming_parity() {
        use crate::candidates::materialize_selected;
        let d = 64usize;
        let n = 40usize;
        let c = 24usize;
        let train_x =
            Array2::from_shape_fn((n, d), |(i, j)| ((i * 31 + j * 17) % 97) as f64 / 97.0);
        let train_y = Array2::from_shape_fn((n, 2), |(i, m)| {
            ((i as f64) * 0.25 + (m as f64) * 1.5).sin()
        });
        let train_yvar = Array2::from_shape_fn((n, 2), |(i, m)| 0.01 * ((i + m + 1) as f64));

        for (scale_x, adapt, with_yvar) in [
            (false, false, false),
            (true, true, false),
            (true, true, true),
        ] {
            let cfg = ENNSurrogateConfig {
                k: 7,
                scale_x,
                adapt_neighbors: adapt,
                num_candidates: 8,
                num_samples: 4,
                y_bounds: Some(array![[-2.0, 2.0], [-2.0, 2.0]]),
                ..Default::default()
            };
            let rng = Prng::from_seed(123);
            let (sur, _) = ENNSurrogate::new(cfg)
                .fit(
                    &train_x.view(),
                    &train_y.view(),
                    with_yvar.then_some(&train_yvar.view()),
                    rng,
                )
                .unwrap();

            let center = vec![0.5; d];
            let deltas: Vec<Vec<(usize, f64)>> = (0..c)
                .map(|cand| {
                    vec![
                        (cand % d, 0.1 + 0.03 * (cand as f64)),
                        ((cand * 7 + 3) % d, 0.9 - 0.02 * (cand as f64)),
                    ]
                })
                .collect();
            let pool = SparseMockPool { center, deltas };
            let dense = materialize_selected(&pool, &(0..c).collect::<Vec<_>>());

            let pred_stream = predict_pool(&sur, &pool).unwrap();
            let pred_dense = sur.predict(&dense.view()).unwrap();
            for (a, b) in pred_stream.mu.iter().zip(pred_dense.mu.iter()) {
                assert!((a - b).abs() < 1e-12, "mu mismatch: {a} vs {b}");
            }
            for (a, b) in pred_stream.se.iter().zip(pred_dense.se.iter()) {
                assert!((a - b).abs() < 1e-12, "se mismatch: {a} vs {b}");
            }

            let rng_a = Prng::from_seed(999);
            let rng_b = Prng::from_seed(999);
            let (draws_stream, _) = sample_pool(&sur, &pool, 3, rng_a).unwrap();
            let (draws_dense, _) = sur.sample(&dense.view(), 3, rng_b).unwrap();
            for (a, b) in draws_stream.iter().zip(draws_dense.iter()) {
                assert!((a - b).abs() < 1e-12, "draw mismatch: {a} vs {b}");
            }
        }
    }

    #[test]
    fn sealed_slabs() {
        use crate::candidates::materialize_selected;
        let d = 99usize;
        let n = 650usize;
        let c = 150usize;
        let train_x = Array2::from_shape_fn((n, d), |(i, j)| {
            let u = ((i as f64) * 0.618_033_988_75 + (j as f64) * 0.414_213_562_37).fract();
            if i < 256 {
                0.05 + 0.1 * u
            } else if i < 512 {
                0.80 + 0.1 * u
            } else {
                u
            }
        });
        let train_y = Array2::from_shape_fn((n, 1), |(i, _)| ((i as f64) * 0.13).cos());
        let rng = Prng::from_seed(2026);
        let (sur, _) = ENNSurrogate::new(ENNSurrogateConfig {
            k: 10,
            scale_x: true,
            adapt_neighbors: true,
            num_candidates: 8,
            num_samples: 8,
            ..Default::default()
        })
        .fit(&train_x.view(), &train_y.view(), None, rng)
        .unwrap();

        let center = vec![0.84; d];
        let lo = vec![0.79; d];
        let hi = vec![0.89; d];
        let key = baux::semantics::key::Key::new(42);
        let raasp_pool = baux::semantics::pool::DelayedPool::Raasp {
            key,
            center: &center,
            lower: &lo,
            upper: &hi,
            num_candidates: c,
            num_pert: 20,
        };
        let dense_raasp = materialize_selected(&raasp_pool, &(0..c).collect::<Vec<_>>());
        let p_raasp = predict_pool(&sur, &raasp_pool).unwrap();
        let p_dense = sur.predict(&dense_raasp.view()).unwrap();
        for (a, b) in p_raasp.mu.iter().zip(p_dense.mu.iter()) {
            assert!((a - b).abs() < 1e-12, "raasp mu mismatch: {a} vs {b}");
        }
        for (a, b) in p_raasp.se.iter().zip(p_dense.se.iter()) {
            assert!((a - b).abs() < 1e-12, "raasp se mismatch: {a} vs {b}");
        }

        let unif_pool = baux::semantics::pool::DelayedPool::Uniform {
            key,
            lower: &lo,
            upper: &hi,
            num_candidates: c,
        };
        let dense_unif = materialize_selected(&unif_pool, &(0..c).collect::<Vec<_>>());
        let p_unif = predict_pool(&sur, &unif_pool).unwrap();
        let p_udense = sur.predict(&dense_unif.view()).unwrap();
        for (a, b) in p_unif.mu.iter().zip(p_udense.mu.iter()) {
            assert!((a - b).abs() < 1e-12, "dense sgemm mu mismatch: {a} vs {b}");
        }
    }
}
