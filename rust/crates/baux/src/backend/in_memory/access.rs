//! Read-only views and row accessors for [`InMemoryEnnBackend`].

use ndarray::{Array1, Array2, ArrayView2};

use super::InMemoryEnnBackend;
use crate::error::ENNError;
use crate::index::{ENNIndex, IndexDriver};
use crate::scratch::ImLog;

impl InMemoryEnnBackend {
    pub fn len(&self) -> usize {
        self.x_log().nrows()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn num_dim(&self) -> usize {
        self.num_dim
    }

    pub fn num_metrics(&self) -> usize {
        self.num_metrics
    }

    pub fn driver(&self) -> IndexDriver {
        self.index.driver()
    }

    pub fn index_len(&self) -> usize {
        self.index.len()
    }

    pub fn x_log(&self) -> &ImLog {
        self.train_x_rows
            .as_ref()
            .or_else(|| self.index.shared_log())
            .expect("in-memory backend always owns x_log")
    }

    pub fn y_log(&self) -> &ImLog {
        &self.train_y_rows
    }

    pub fn yvar_log(&self) -> Option<&ImLog> {
        self.train_yvar_rows.as_ref()
    }

    pub fn slice_x(&self, i: usize) -> Result<&[f64], ENNError> {
        self.x_log().checked_slice(i)
    }

    pub fn slice_y(&self, i: usize) -> Result<&[f64], ENNError> {
        self.train_y_rows.checked_slice(i)
    }

    pub fn slice_yvar(&self, i: usize) -> Result<Option<&[f64]>, ENNError> {
        match &self.train_yvar_rows {
            Some(log) => log.checked_slice(i).map(Some),
            None => {
                if i >= self.len() {
                    return Err(ENNError::InvalidParameter(format!(
                        "slice_yvar index {i} out of range [0, {})",
                        self.len()
                    )));
                }
                Ok(None)
            }
        }
    }

    pub fn x_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.x_log().view()
    }

    pub fn y_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.train_y_rows.view()
    }

    pub fn yvar_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.train_yvar_rows.as_ref().and_then(ImLog::view)
    }

    pub fn memory_x(&self) -> Array2<f64> {
        self.x_log().to_array()
    }

    pub fn memory_y(&self) -> Array2<f64> {
        self.train_y_rows.to_array()
    }

    pub fn memory_yvar(&self) -> Option<Array2<f64>> {
        self.train_yvar_rows.as_ref().map(|r| r.to_array())
    }

    pub fn index(&self) -> &ENNIndex {
        &self.index
    }

    pub fn index_stale(&self) -> bool {
        self.index_stale
    }

    pub fn row_x(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        if i >= self.len() {
            return Err(ENNError::InvalidParameter(format!(
                "row_x index {i} out of range [0, {})",
                self.len()
            )));
        }
        Ok(self.x_log().row_vec(i))
    }

    pub fn row_y(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        if i >= self.len() {
            return Err(ENNError::InvalidParameter(format!(
                "row_y index {i} out of range [0, {})",
                self.len()
            )));
        }
        Ok(self.train_y_rows.row_vec(i))
    }

    pub fn row_yvar(&self, i: usize) -> Result<Option<Array1<f64>>, ENNError> {
        if i >= self.len() {
            return Err(ENNError::InvalidParameter(format!(
                "row_yvar index {i} out of range [0, {})",
                self.len()
            )));
        }
        Ok(self.train_yvar_rows.as_ref().map(|r| r.row_vec(i)))
    }

    pub fn index_bytes(&self) -> Result<usize, ENNError> {
        Ok(self.index.memory_bytes())
    }
}
