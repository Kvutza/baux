//! Focused accessors for ENN row and index operations.

use ndarray::{Array1, Array2, ArrayView2};

use super::inspection::ENN;
use crate::backend::TrainRows;
use crate::error::ENNError;

/// Index search and sync operations on an ENN model.
pub struct EnnIndexAccess<'a> {
    pub(crate) model: &'a ENN,
}

impl<'a> EnnIndexAccess<'a> {
    pub(crate) fn new(model: &'a ENN) -> Self {
        Self { model }
    }

    pub fn ensure_sync(&self) -> Result<(), ENNError> {
        if self.model.backend.defers_search()
            || !self
                .model
                .backend
                .needs_sync(self.model.scale_x, &self.model.x_scale)
        {
            return Ok(());
        }
        let _ = self
            .model
            .backend
            .clone()
            .ensure_sync(self.model.scale_x, &self.model.x_scale)?;
        Ok(())
    }

    pub fn memory_bytes(&self) -> Result<usize, ENNError> {
        let synced = self.model.synced_backend()?;
        synced.index_bytes()
    }

    pub fn is_stale(&self) -> bool {
        self.model.backend.index_stale()
    }

    pub fn release_pages(&self) -> Result<(), ENNError> {
        crate::backend::enn_pages(&self.model.backend)
    }

    pub fn len(&self) -> usize {
        self.model.backend.index_len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn nearest_neighbors(
        &self,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<(Array2<f64>, Array2<i64>), ENNError> {
        let synced = self.model.synced_backend()?;
        synced.search(x, search_k, exclude_nearest)
    }
}

/// Row gather operations on an ENN model.
pub struct EnnRowAccess<'a> {
    model: &'a ENN,
}

impl<'a> EnnRowAccess<'a> {
    pub(crate) fn new(model: &'a ENN) -> Self {
        Self { model }
    }

    pub fn train_rows(&self, indices: &[usize]) -> Result<TrainRows, ENNError> {
        self.model.backend.train_rows(indices)
    }

    pub fn row_x(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        self.model.backend.row_x(i)
    }

    pub fn row_y(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        self.model.backend.row_y(i)
    }

    pub fn row_yvar(&self, i: usize) -> Result<Option<Array1<f64>>, ENNError> {
        self.model.backend.row_yvar(i)
    }
}

impl ENN {
    pub(crate) fn synced_backend(
        &self,
    ) -> Result<std::borrow::Cow<'_, crate::backend::EnnBackend>, ENNError> {
        if self.backend.defers_search() || !self.backend.needs_sync(self.scale_x, &self.x_scale) {
            Ok(std::borrow::Cow::Borrowed(&self.backend))
        } else {
            Ok(std::borrow::Cow::Owned(
                self.backend
                    .clone()
                    .ensure_sync(self.scale_x, &self.x_scale)?,
            ))
        }
    }

    pub fn index_access(&self) -> EnnIndexAccess<'_> {
        EnnIndexAccess::new(self)
    }

    pub fn rows(&self) -> EnnRowAccess<'_> {
        EnnRowAccess::new(self)
    }

    pub fn ensure_sync(mut self) -> Result<Self, ENNError> {
        self.backend = self.backend.ensure_sync(self.scale_x, &self.x_scale)?;
        Ok(self)
    }

    pub fn release_pages(mut self) -> Result<Self, ENNError> {
        self.backend = self.backend.release_pages()?;
        Ok(self)
    }
}
