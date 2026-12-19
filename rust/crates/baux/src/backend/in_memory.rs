//! In-memory ENN backend (dev / small N).

use ndarray::{Array1, Array2, ArrayView2, Axis};

use crate::error::ENNError;
use crate::index::{ENNIndex, IndexDriver};
use crate::scratch::ImLog;

mod access;

#[derive(Clone)]
pub struct InMemoryEnnBackend {
    pub(super) train_x_rows: Option<ImLog>,
    pub(super) train_y_rows: ImLog,
    pub(super) train_yvar_rows: Option<ImLog>,
    pub(super) num_dim: usize,
    pub(super) num_metrics: usize,
    pub(super) index: ENNIndex,
    pub(super) index_stale: bool,
    pub(super) index_synced_obs: usize,
}

impl InMemoryEnnBackend {
    pub fn new(
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        scale_x: bool,
        x_scale: Array1<f64>,
        driver: IndexDriver,
    ) -> Result<Self, ENNError> {
        let num_obs = train_x.nrows();
        let num_dim = train_x.ncols();
        let num_metrics = train_y.ncols();

        let x_log = if num_obs == 0 {
            ImLog::with_cols(num_dim)
        } else {
            ImLog::from_array(train_x)
        };
        let (train_x_rows, index) = if driver == IndexDriver::Exact {
            (None, ENNIndex::from_log(x_log, num_dim, x_scale, scale_x))
        } else {
            let train_x = x_log.to_array();
            let train_x_scaled = if scale_x {
                (&train_x / &x_scale.view().insert_axis(Axis(0))).to_owned()
            } else {
                train_x
            };
            let idx = ENNIndex::new(train_x_scaled, num_dim, x_scale, scale_x, driver)
                .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
            (Some(x_log), idx)
        };
        let index_synced_obs = index.len().min(num_obs);
        let y_log = if num_obs == 0 {
            ImLog::with_cols(num_metrics)
        } else {
            ImLog::from_array(train_y)
        };

        Ok(Self {
            train_x_rows,
            train_y_rows: y_log,
            train_yvar_rows: train_yvar.map(ImLog::from_array),
            num_dim,
            num_metrics,
            index,
            index_stale: false,
            index_synced_obs,
        })
    }

    pub fn new_empty(
        num_dim: usize,
        num_metrics: usize,
        driver: IndexDriver,
    ) -> Result<Self, ENNError> {
        let empty_x = Array2::<f64>::zeros((0, num_dim));
        let empty_y = Array2::<f64>::zeros((0, num_metrics));
        Self::new(empty_x, empty_y, None, false, Array1::ones(num_dim), driver)
    }

    pub(crate) fn append_mut(
        &mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<(), ENNError> {
        if x.nrows() == 0 {
            return Ok(());
        }
        if x.ncols() != self.num_dim {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), self.num_dim],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        if y.nrows() != x.nrows() || y.ncols() != self.num_metrics {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), self.num_metrics],
                got: vec![y.nrows(), y.ncols()],
            });
        }
        if let Some(yv) = yvar
            && (yv.nrows() != x.nrows() || yv.ncols() != self.num_metrics)
        {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), self.num_metrics],
                got: vec![yv.nrows(), yv.ncols()],
            });
        }

        let prev_rows = self.len();
        let new_rows = if self.index.is_shared() {
            let n = self.index.push_shared(x)?;
            self.index_synced_obs = n;
            n
        } else {
            let x_log = self
                .train_x_rows
                .take()
                .expect("non-shared backend owns train_x_rows");
            let updated = x_log.push_rows(x)?;
            let n = updated.nrows();
            self.train_x_rows = Some(updated);
            if !self.index_stale && !self.index.scales_x() && self.index_synced_obs == prev_rows {
                let idx = std::mem::replace(
                    &mut self.index,
                    ENNIndex::from_log(ImLog::empty(), self.num_dim, Array1::zeros(0), false),
                );
                self.index = idx
                    .add(x)
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                self.index_synced_obs = n;
            } else {
                self.index_stale = true;
            }
            n
        };

        let y_log = std::mem::take(&mut self.train_y_rows);
        self.train_y_rows = y_log.push_rows(y)?;
        self.train_yvar_rows = match (self.train_yvar_rows.take(), yvar) {
            (Some(yvar_rows), Some(yv)) => Some(yvar_rows.push_rows(yv)?),
            (None, Some(yv)) => {
                let storage = ImLog::from_array(Array2::zeros((prev_rows, self.num_metrics)));
                Some(storage.push_rows(yv)?)
            }
            (Some(yvar_rows), None) => {
                let zeros = Array2::zeros((x.nrows(), self.num_metrics));
                Some(yvar_rows.push_rows(&zeros.view())?)
            }
            (None, None) => None,
        };
        debug_assert_eq!(self.train_y_rows.nrows(), new_rows);
        Ok(())
    }

    pub fn append_rows(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<Self, ENNError> {
        self.append_mut(x, y, yvar)?;
        Ok(self)
    }

    pub fn needs_sync(&self, scale_x: bool, x_scale: &Array1<f64>) -> bool {
        let num_obs = self.len();
        let scale_mismatch =
            self.index.scales_x() != scale_x || (scale_x && self.index.scale_ref() != x_scale);
        self.index_stale
            || scale_mismatch
            || self.index.len() != num_obs
            || self.index_synced_obs != num_obs
    }

    pub(crate) fn mark_mut(&mut self) {
        self.index_stale = true;
    }

    pub fn mark_stale(mut self) -> Self {
        self.mark_mut();
        self
    }

    pub(crate) fn sync_mut(
        &mut self,
        scale_x: bool,
        x_scale: &Array1<f64>,
    ) -> Result<(), ENNError> {
        let num_obs = self.len();
        if self.index.is_shared() {
            self.index.sync_scale(scale_x, x_scale);
            self.index_stale = false;
            self.index_synced_obs = num_obs;
            return Ok(());
        }
        let scale_mismatch =
            self.index.scales_x() != scale_x || (scale_x && self.index.scale_ref() != x_scale);

        if !self.index_stale
            && !scale_mismatch
            && self.index_synced_obs == self.index.len()
            && self.index.len() < num_obs
        {
            let pending_indices: Vec<usize> = (self.index_synced_obs..num_obs).collect();
            let pending = self.x_log().gather_rows(&pending_indices);
            if pending.nrows() > 0 {
                let idx = std::mem::replace(
                    &mut self.index,
                    ENNIndex::from_log(ImLog::empty(), self.num_dim, Array1::zeros(0), false),
                );
                self.index = idx
                    .add(&pending.view())
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
            }
            self.index_synced_obs = num_obs;
            return Ok(());
        }

        if self.index_stale
            || scale_mismatch
            || self.index.len() != num_obs
            || self.index_synced_obs != num_obs
        {
            let x_array = self.x_log().to_array();
            let scaled_x = if scale_x {
                (&x_array / &x_scale.view().insert_axis(Axis(0))).to_owned()
            } else {
                x_array
            };
            let idx = std::mem::replace(
                &mut self.index,
                ENNIndex::from_log(ImLog::empty(), self.num_dim, Array1::zeros(0), false),
            );
            self.index = idx
                .with_scaling(scale_x)
                .rebuild_scaled(scaled_x, x_scale.clone())?;
            self.index_stale = false;
            self.index_synced_obs = num_obs;
        }
        Ok(())
    }

    pub fn ensure_sync(mut self, scale_x: bool, x_scale: &Array1<f64>) -> Result<Self, ENNError> {
        self.sync_mut(scale_x, x_scale)?;
        Ok(self)
    }

    pub fn train_rows(&self, indices: &[usize]) -> Result<super::TrainRows, ENNError> {
        let n = self.len();
        for &i in indices {
            if i >= n {
                return Err(ENNError::InvalidParameter(format!(
                    "train_rows index {i} out of range [0, {n})"
                )));
            }
        }
        let x = self.x_log().gather_rows(indices);
        let y = self.train_y_rows.gather_rows(indices);
        let yvar = self
            .train_yvar_rows
            .as_ref()
            .map(|r| r.gather_rows(indices));
        Ok((x, y, yvar))
    }

    pub fn search(
        &self,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<(Array2<f64>, Array2<i64>), ENNError> {
        self.index
            .search(x, search_k, exclude_nearest)
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))
    }
}
