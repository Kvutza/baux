//! Read-only queries, row accessors, and threshold inspection for
//! [`DiskBpannEnnBackend`].

use baux::neighbor_index::BpannTuning;
use ndarray::{Array1, Array2, ArrayView2};

use super::super::TrainRows;
use super::{DiskBpannEnnBackend, bpann_err};
use crate::error::ENNError;

impl DiskBpannEnnBackend {
    pub fn tuning(&self) -> &BpannTuning {
        &self.tuning
    }

    pub fn train_rows(&self, indices: &[usize]) -> Result<TrainRows, ENNError> {
        self.inner.train_rows(indices).map_err(bpann_err)
    }

    pub fn row_x(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        Ok(Array1::from(
            self.inner.row_slice(i).map_err(bpann_err)?.to_vec(),
        ))
    }

    pub fn slice_x(&self, i: usize) -> Result<&[f64], ENNError> {
        self.inner.row_slice(i).map_err(bpann_err)
    }

    pub fn row_y(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        let (y, _) = self.inner.y_yvar(i).map_err(bpann_err)?;
        Ok(Array1::from(y.to_vec()))
    }

    pub fn row_yvar(&self, i: usize) -> Result<Option<Array1<f64>>, ENNError> {
        let (_, yvar) = self.inner.y_yvar(i).map_err(bpann_err)?;
        Ok(yvar.map(|row| Array1::from(row.to_vec())))
    }

    pub fn search(
        &self,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<(Array2<f64>, Array2<i64>), ENNError> {
        self.inner
            .search(x, search_k as usize, exclude_nearest)
            .map_err(bpann_err)
    }

    pub fn index_bytes(&self) -> Result<usize, ENNError> {
        Ok(self.inner.index_bytes())
    }

    pub fn pending_count(&self) -> usize {
        self.inner.pending_rows()
    }

    pub fn soft_threshold(&self) -> usize {
        self.tuning.soft_threshold
    }

    pub fn hard_threshold(&self) -> usize {
        self.tuning.hard_threshold
    }

    pub fn append_threshold(&self) -> bool {
        !self.inner.index_deferred()
    }
}
