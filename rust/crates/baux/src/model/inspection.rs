//! Observation shape and output bounds.

use ndarray::{Array1, Array2};
use std::path::PathBuf;
use std::sync::Arc;

use crate::backend::{EnnBackend, EnnStorage};
use crate::error::ENNError;
use crate::index::IndexDriver;

use super::codomain::PureScaleCache;

#[derive(Debug, Clone)]
pub struct ModelOptions {
    pub scale_x: bool,
    pub driver: IndexDriver,
    pub storage: EnnStorage,
    pub work_dir: Option<PathBuf>,
    pub y_bounds: Option<Array2<f64>>,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            scale_x: false,
            driver: IndexDriver::Exact,
            storage: EnnStorage::InMemory,
            work_dir: None,
            y_bounds: None,
        }
    }
}

/// FBIP persistent Epistemic Nearest Neighbors model (`O(1)` `Clone` / `fork`).
#[derive(Clone)]
pub struct ENN {
    pub(crate) backend: EnnBackend,
    pub(crate) num_obs: usize,
    pub(crate) num_dim: usize,
    pub(crate) num_metrics: usize,
    pub(crate) scale_x: bool,
    pub(crate) x_scale: Arc<Array1<f64>>,
    pub(crate) y_scale: Arc<Array1<f64>>,
    pub(crate) y_bounds: Arc<Array2<f64>>,
    pub(crate) bounded_outputs: bool,
    pub(crate) stiefel: Option<Arc<baux::semantics::stiefel::Stiefel>>,
    pub(crate) affine: Option<Arc<baux::semantics::affine::Affine>>,
    pub(crate) y_sum: Arc<Array1<f64>>,
    pub(crate) y_sumsq: Arc<Array1<f64>>,
    pub(super) x_sum: Arc<Array1<f64>>,
    pub(super) x_sumsq: Arc<Array1<f64>>,
    pub(super) work_dir: Option<Arc<PathBuf>>,
    pub(super) metric: Option<crate::metric_auto::AutoMetric>,
    pub(super) metric_fixed: bool,
    pub(super) built_scale: Option<Arc<Array1<f64>>>,
    pub(super) unscaled_dims: Arc<Vec<usize>>,
    pub(super) tied_groups: Arc<Vec<Vec<usize>>>,
    pub(crate) dist_metric: baux::semantics::neighbor::DistanceMetric,
    pub(crate) uncertainty_law: baux::semantics::neighbor::UncertaintyLaw,
    pub(crate) scale_table: Option<Arc<baux::semantics::neighbor::ScaleTable>>,
    pub(crate) scale_info: Arc<crate::distance::ScaleInfo>,
    pub(crate) scale_cache: PureScaleCache,
}

impl ENN {
    pub fn with_thresholds(mut self, soft: usize, hard: usize) -> Result<Self, ENNError> {
        if soft == 0 || hard == 0 || hard < soft {
            return Err(ENNError::InvalidParameter(
                "thresholds require 1 <= soft <= hard".to_string(),
            ));
        }
        self.backend = self.backend.with_thresholds(soft, hard)?;
        Ok(self)
    }

    pub fn len(&self) -> usize {
        self.num_obs
    }

    pub fn is_empty(&self) -> bool {
        self.num_obs == 0
    }

    pub fn num_outputs(&self) -> usize {
        self.num_metrics
    }

    pub fn y_bounds(&self) -> &Array2<f64> {
        &self.y_bounds
    }

    pub(crate) fn shared_bounds(&self) -> Arc<Array2<f64>> {
        self.y_bounds.clone()
    }

    pub fn bounded_outputs(&self) -> bool {
        self.bounded_outputs
    }

    pub(crate) fn output_scale(&self) -> &Array1<f64> {
        &self.y_scale
    }

    pub fn x_scale(&self) -> Array2<f64> {
        (*self.x_scale).clone().insert_axis(ndarray::Axis(0))
    }

    pub fn y_scale(&self) -> Array2<f64> {
        (*self.y_scale).clone().insert_axis(ndarray::Axis(0))
    }

    pub(crate) fn num_obs(&self) -> usize {
        self.num_obs
    }

    pub fn num_dim(&self) -> usize {
        self.num_dim
    }

    pub fn num_metrics(&self) -> usize {
        self.num_metrics
    }

    pub fn has_yvar(&self) -> bool {
        self.num_obs > 0 && self.backend.row_yvar(0).ok().flatten().is_some()
    }
}
