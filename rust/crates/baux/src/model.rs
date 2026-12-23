//! Epistemic Nearest Neighbors (ENN) model implementation.
//!
//! Reference:
//! - Mehul Bafna, Siddhant Anand Jadhav, and David Sweet, "Taking the GP Out of
//!   the Loop", ICML 2026 (PMLR 306:5179-5199, arXiv:2506.12818).

use ndarray::{Array1, Array2, ArrayView2};
use std::sync::Arc;

use crate::error::ENNError;
use crate::index::IndexDriver;

pub type NaturalBatch = (Array2<f64>, Array2<f64>, Option<Array2<f64>>);

mod access;
mod build;
mod codomain;
mod inspection;
mod metric;
#[cfg(all(test, feature = "disk-bpann", not(target_arch = "wasm32")))]
mod metric_tests;
mod wire;
pub use access::{EnnIndexAccess, EnnRowAccess};
pub use inspection::{ENN, ModelOptions};

impl ENN {
    fn validate_add(
        &self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Option<ENNError> {
        if x.nrows() != y.nrows() || x.ncols() != self.num_dim || y.ncols() != self.num_metrics {
            return Some(ENNError::InvalidShape {
                expected: vec![y.nrows(), self.num_metrics],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        if y.ncols() != self.num_metrics {
            return Some(ENNError::InvalidParameter(format!(
                "y has {} metric columns but model expects {}",
                y.ncols(),
                self.num_metrics
            )));
        }
        match (yvar, self.rows().row_yvar(0).ok().flatten().is_some()) {
            (Some(yv), _) if yv.shape() != y.shape() => Some(ENNError::InvalidShape {
                expected: y.shape().to_vec(),
                got: yv.shape().to_vec(),
            }),
            (Some(_), false) if self.num_obs > 0 => Some(ENNError::InvalidParameter(
                "yvar provided but model has no existing yvar".to_string(),
            )),
            (None, true) if self.num_obs > 0 => Some(ENNError::InvalidParameter(
                "yvar must be provided if model has existing yvar".to_string(),
            )),
            _ => None,
        }
    }

    pub fn add(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<Self, ENNError> {
        if let Some(err) = self.validate_add(x, y, yvar) {
            return Err(err);
        }
        if self.metric.is_some() && x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
            return Err(ENNError::InvalidParameter(
                "AUTO metric needs finite observation rows".into(),
            ));
        }
        if x.nrows() > 0 {
            let old_obs = self.num_obs;
            let track_scale = !matches!(
                self.dist_metric,
                baux::semantics::neighbor::DistanceMetric::Euclidean
            );
            let old_scale = track_scale.then(|| Arc::clone(&self.x_scale));
            self.backend = self.backend.wait_flush()?;
            if self.bounded_outputs {
                let warped_y = crate::y_bounds::warp_y(*y, &self.y_bounds)?;
                let warped_yvar = yvar
                    .map(|yv| crate::y_bounds::warp_yvar(*y, *yv, &self.y_bounds))
                    .transpose()?;
                let warped_yvar_view = warped_yvar.as_ref().map(|v| v.view());
                self.backend =
                    self.backend
                        .append_rows(x, &warped_y.view(), warped_yvar_view.as_ref())?;
                accumulate_columns(
                    Arc::make_mut(&mut self.y_sum),
                    Arc::make_mut(&mut self.y_sumsq),
                    warped_y.view(),
                );
            } else {
                self.backend = self.backend.append_rows(x, y, yvar)?;
                accumulate_columns(
                    Arc::make_mut(&mut self.y_sum),
                    Arc::make_mut(&mut self.y_sumsq),
                    y.view(),
                );
            }
            let n = self.backend.len();
            scale_into(
                Arc::make_mut(&mut self.y_scale),
                n,
                &self.y_sum,
                &self.y_sumsq,
                0.0,
            );

            if self.scale_x && !self.metric_fixed {
                accumulate_columns(
                    Arc::make_mut(&mut self.x_sum),
                    Arc::make_mut(&mut self.x_sumsq),
                    x.view(),
                );
                self = self.refresh_scale(n)?;
            }

            self.num_obs = n;
            self.stiefel = self
                .stiefel
                .as_deref()
                .map(|s| Arc::new(s.with_count(self.num_obs)));
            self = self.observe_metric(x, y)?;
            if let Some(prev_scale) = old_scale.as_deref() {
                self = self.update_scales(old_obs, prev_scale);
            }
        }
        Ok(self)
    }

    pub fn append_cow(
        &self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<Self, ENNError> {
        self.clone().add(x, y, yvar)
    }

    /// Schedule a background index flush when pending rows exceed the disk
    /// threshold.
    pub fn schedule_flush(mut self) -> Result<Self, ENNError> {
        self.backend = self.backend.schedule_flush()?;
        Ok(self)
    }

    /// Merge in-memory index fragments and persist a single on-disk BPANN
    /// index.
    pub fn persist_index(mut self) -> Result<Self, ENNError> {
        self.backend = self.backend.persist_index()?;
        self.y_metadata()?;
        Ok(self)
    }

    pub fn natural_rows(&self, indices: &[usize]) -> Result<NaturalBatch, ENNError> {
        let (x, y_z, yvar_z) = self.rows().train_rows(indices)?;
        if !self.bounded_outputs {
            return Ok((x, y_z, yvar_z));
        }
        let y = crate::y_bounds::inv_y(y_z.view(), &self.y_bounds);
        let yvar = yvar_z
            .map(|zv| crate::y_bounds::naturalize_yvar(y_z.view(), zv.view(), &self.y_bounds));
        Ok((x, y, yvar))
    }

    pub fn natural_y(&self, index: usize) -> Result<Array1<f64>, ENNError> {
        let y_z = self.rows().row_y(index)?;
        if !self.bounded_outputs {
            return Ok(y_z);
        }
        let y_z_row = y_z.insert_axis(ndarray::Axis(0));
        Ok(crate::y_bounds::inv_y(y_z_row.view(), &self.y_bounds)
            .row(0)
            .to_owned())
    }

    pub(crate) fn y_metadata(&self) -> Result<(), ENNError> {
        #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
        match self.work_dir.as_deref() {
            Some(dir) => crate::disk_bpann::persist_bounds(dir, &self.y_bounds),
            None => Ok(()),
        }
        #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
        match self.work_dir.as_deref() {
            Some(_) => Err(crate::backend::disk_unavailable()),
            None => Ok(()),
        }
    }

    pub fn scales_x(&self) -> bool {
        self.scale_x
    }

    pub fn neighbors(
        &self,
        x: &ArrayView2<f64>,
        k: i32,
        exclude_nearest: bool,
    ) -> Result<Array2<usize>, ENNError> {
        if x.ncols() != self.num_dim {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), self.num_dim],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        if k < 0 {
            return Err(ENNError::InvalidParameter(format!(
                "k must be non-negative, got {k}"
            )));
        }
        if self.num_obs == 0 {
            return Ok(Array2::zeros((x.nrows(), 0)));
        }
        if exclude_nearest && self.num_obs <= 1 {
            return Err(ENNError::InvalidParameter(format!(
                "exclude_nearest=true requires at least 2 observations, got {}",
                self.num_obs
            )));
        }
        let k_usize = usize::try_from(k).unwrap_or(0);
        let search_k = if exclude_nearest {
            k_usize.saturating_add(1).min(self.num_obs)
        } else {
            k_usize.min(self.num_obs)
        };
        if search_k == 0 {
            return Ok(Array2::zeros((x.nrows(), 0)));
        }
        let synced = self.synced_backend()?;
        let (_, idx_full) = synced.search(x, search_k as i32, exclude_nearest)?;
        let k_out = k_usize.min(idx_full.ncols());
        let mut result = Array2::zeros((x.nrows(), k_out));
        for i in 0..x.nrows() {
            for j in 0..k_out {
                result[[i, j]] = idx_full[[i, j]] as usize;
            }
        }
        Ok(result)
    }

    pub(crate) fn backend_driver(&self) -> IndexDriver {
        self.backend.driver()
    }

    pub(crate) fn y_opt(&self) -> Option<ndarray::ArrayView2<'_, f64>> {
        self.backend.y_view()
    }

    pub(crate) fn x_opt(&self) -> Option<ndarray::ArrayView2<'_, f64>> {
        self.backend.x_view()
    }

    pub(crate) fn backend_search(
        &self,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<(Array2<f64>, Array2<i64>), ENNError> {
        let synced = self.synced_backend()?;
        synced.search(x, search_k, exclude_nearest)
    }
}

pub(super) fn column_sumsq(a: ArrayView2<f64>) -> (Array1<f64>, Array1<f64>) {
    let ncol = a.ncols();
    let mut sum = Array1::zeros(ncol);
    let mut sumsq = Array1::zeros(ncol);
    for row in a.axis_iter(ndarray::Axis(0)) {
        for j in 0..ncol {
            let v = row[j];
            sum[j] += v;
            sumsq[j] += v * v;
        }
    }
    (sum, sumsq)
}

pub(super) fn accumulate_columns(
    sum: &mut Array1<f64>,
    sumsq: &mut Array1<f64>,
    extra: ArrayView2<f64>,
) {
    let ncol = extra.ncols();
    for row in extra.axis_iter(ndarray::Axis(0)) {
        for j in 0..ncol {
            let v = row[j];
            sum[j] += v;
            sumsq[j] += v * v;
        }
    }
}

pub(crate) fn scale_into(
    dst: &mut Array1<f64>,
    n: usize,
    sum: &Array1<f64>,
    sumsq: &Array1<f64>,
    min_std: f64,
) {
    if n < 2 {
        dst.fill(1.0);
        return;
    }
    let nf = n as f64;
    for j in 0..dst.len() {
        let mean = sum[j] / nf;
        let var = (sumsq[j] / nf - mean * mean).max(0.0);
        let std = var.sqrt();
        dst[j] = if std.is_finite() && std > min_std {
            std
        } else {
            1.0
        };
    }
}

pub(crate) fn scale_moments(
    n: usize,
    ncol: usize,
    sum: &Array1<f64>,
    sumsq: &Array1<f64>,
    min_std: f64,
) -> Array1<f64> {
    let mut dst = Array1::ones(ncol);
    scale_into(&mut dst, n, sum, sumsq, min_std);
    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::EnnStorage;
    use crate::scratch::ImLog;
    use ndarray::array;
    use tempfile::TempDir;

    #[test]
    fn test_enncreation() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let train_y = array![[0.0], [1.0], [1.0], [2.0]];
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        assert_eq!(model.len(), 4);
        assert_eq!(model.num_outputs(), 1);
    }

    #[test]
    fn test_ennadd() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0]];
        let train_y = array![[0.0], [1.0]];
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        let model = model
            .add(&array![[0.0, 1.0]].view(), &array![[1.0]].view(), None)
            .unwrap();
        assert_eq!(model.len(), 3);
    }

    #[test]
    fn storage_helpers() {
        let rows = array![[1.0, 2.0], [3.0, 4.0]];
        let mut storage = ImLog::from_array(rows.clone());
        assert_eq!(storage.nrows(), 2);
        storage = storage.push_rows(&array![[5.0, 6.0]].view()).unwrap();
        assert_eq!(storage.nrows(), 3);
        let (sum, sumsq) = column_sumsq(rows.view());
        let mut sum2 = sum.clone();
        let mut sumsq2 = sumsq.clone();
        accumulate_columns(&mut sum2, &mut sumsq2, array![[0.0, 0.0]].view());
        let scale = scale_moments(2, 2, &sum, &sumsq, 1e-9);
        assert_eq!(scale.len(), 2);
    }

    #[test]
    fn test_004() {
        let model =
            ENN::new_empty(2, 1, IndexDriver::Exact, EnnStorage::InMemory, None, None).unwrap();
        let model = model
            .add(&array![[1.0, 2.0]].view(), &array![[3.0]].view(), None)
            .unwrap();
        let x = model.rows().row_x(0).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-12);
        let y = model.rows().row_y(0).unwrap();
        assert!((y[0] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn internal_index() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0]];
        let train_y = array![[0.0], [1.0]];
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        assert!(model.x_opt().is_some());
        assert!(model.y_opt().is_some());
        assert_eq!(model.index_access().len(), 2);
    }

    #[test]
    fn accessors_report() {
        let model = ENN::new(
            array![[0.0, 0.0], [1.0, 0.0]],
            array![[0.0], [1.0]],
            None,
            false,
            IndexDriver::Exact,
        )
        .unwrap();
        assert!(!model.scales_x());
        assert_eq!(model.backend_driver(), IndexDriver::Exact);
        let _ = model.x_scale();
        let model = model
            .add(&array![[0.5, 0.5]].view(), &array![[0.5]].view(), None)
            .unwrap();
        assert_eq!(model.len(), 3);
    }

    #[test]
    fn bounded_trip() {
        let bounds = array![[0.0, 1.0]];
        let model = ENN::new_options(
            array![[0.0], [1.0]],
            array![[0.2], [0.8]],
            None,
            ModelOptions {
                y_bounds: Some(bounds.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(model.bounded_outputs());
        assert_eq!(model.y_bounds(), &bounds);
        assert!((model.rows().row_y(0).unwrap()[0] - 0.2).abs() > 1e-6);
        assert!((model.natural_y(0).unwrap()[0] - 0.2).abs() < 1e-12);

        let model = model
            .add(&array![[2.0]].view(), &array![[0.6]].view(), None)
            .unwrap();
        assert!((model.natural_y(2).unwrap()[0] - 0.6).abs() < 1e-12);
        assert!(
            model
                .clone()
                .add(&array![[3.0]].view(), &array![[1.0]].view(), None)
                .is_err()
        );
    }

    #[test]
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    fn disk_reopen() {
        let dir = TempDir::new().unwrap();
        let bounds = array![[0.0, 1.0]];
        let model = ENN::new_options(
            array![[0.0], [1.0]],
            array![[0.2], [0.8]],
            None,
            ModelOptions {
                driver: IndexDriver::BpAnnDisk,
                storage: EnnStorage::Disk,
                work_dir: Some(dir.path().to_path_buf()),
                y_bounds: Some(bounds.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let model = model.persist_index().unwrap();
        drop(model);

        let reopened = ENN::new_options(
            Array2::zeros((0, 1)),
            Array2::zeros((0, 1)),
            None,
            ModelOptions {
                driver: IndexDriver::BpAnnDisk,
                storage: EnnStorage::Disk,
                work_dir: Some(dir.path().to_path_buf()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(reopened.y_bounds(), &bounds);
        assert!((reopened.natural_y(0).unwrap()[0] - 0.2).abs() < 1e-12);
    }

    #[test]
    fn clone_metric() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let train_y = array![[0.0], [1.0], [2.0], [3.0]];
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact)
            .unwrap()
            .enable_metric(vec![vec![0, 1]], 719)
            .unwrap();
        assert_eq!(model.diagonal_metric().unwrap().num_seen, 4);

        let forked = model.clone();
        assert_eq!(forked.diagonal_metric().unwrap().num_seen, 4);
        assert!(Arc::ptr_eq(&model.x_scale, &forked.x_scale));
        assert!(Arc::ptr_eq(&model.y_bounds, &forked.y_bounds));

        let next = forked
            .add(&array![[0.5, 0.5]].view(), &array![[1.5]].view(), None)
            .unwrap();
        assert_eq!(model.diagonal_metric().unwrap().num_seen, 4);
        assert_eq!(next.diagonal_metric().unwrap().num_seen, 5);
    }
}
