//! Constructors and persisted-backend synchronization for `ENN`.

use std::path::PathBuf;
use std::sync::Arc;

use ndarray::{Array1, Array2};

use crate::backend::{EnnBackend, EnnStorage};
use crate::error::ENNError;
use crate::index::{IndexDriver, disk_driver};

use super::codomain::PureScaleCache;
use super::{ENN, ModelOptions, accumulate_columns, column_sumsq, scale_moments};

type InitStats = (
    Array1<f64>,
    Array1<f64>,
    Array1<f64>,
    Array1<f64>,
    Array1<f64>,
    Array1<f64>,
);

const STATS_CHUNK: usize = 1 << 16;

fn resolve_bounds(
    requested: Option<Array2<f64>>,
    work_dir: Option<&PathBuf>,
    num_metrics: usize,
) -> Result<(Array2<f64>, bool), ENNError> {
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    let persisted = work_dir.and_then(|dir| {
        crate::disk_bpann::load_bounds(dir, num_metrics)
            .ok()
            .flatten()
    });
    #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
    let persisted: Option<Array2<f64>> = {
        let _ = work_dir;
        None
    };
    let y_bounds = match (requested, persisted) {
        (Some(req), Some(stored)) if req != stored => {
            return Err(ENNError::InvalidParameter(
                "requested y_bounds do not match persisted y_bounds".to_string(),
            ));
        }
        (Some(req), _) => req,
        (None, Some(stored)) => stored,
        (None, None) => crate::y_bounds::unbounded_bounds(num_metrics),
    };
    crate::y_bounds::validate_bounds(&y_bounds, num_metrics)?;
    let bounded_outputs = !crate::y_bounds::identity_bounds(&y_bounds);
    Ok((y_bounds, bounded_outputs))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn open_storage(
    storage: EnnStorage,
    driver: IndexDriver,
    work_dir: Option<PathBuf>,
    train_x: Array2<f64>,
    train_y: Array2<f64>,
    train_yvar: Option<Array2<f64>>,
    scale_x: bool,
    x_scale: Array1<f64>,
) -> Result<EnnBackend, ENNError> {
    match storage {
        EnnStorage::InMemory => {
            EnnBackend::new_memory(train_x, train_y, train_yvar, scale_x, x_scale, driver)
        }
        EnnStorage::Disk => {
            if !disk_driver(driver) {
                return Err(ENNError::InvalidParameter(
                    "Disk storage requires IndexDriver::BpAnnDisk".to_string(),
                ));
            }
            let dir = work_dir.ok_or_else(|| {
                ENNError::InvalidParameter("Disk storage requires an explicit work_dir".to_string())
            })?;
            EnnBackend::new_disk(dir, train_x, train_y, train_yvar, scale_x, x_scale, driver)
        }
    }
}

fn warp_training(
    train_y: Array2<f64>,
    train_yvar: Option<Array2<f64>>,
    y_bounds: &Array2<f64>,
    bounded_outputs: bool,
) -> Result<(Array2<f64>, Option<Array2<f64>>), ENNError> {
    let result = if !bounded_outputs {
        (train_y, train_yvar)
    } else {
        let warped_y = crate::y_bounds::warp_y(train_y.view(), y_bounds)?;
        let warped_yvar = match train_yvar {
            Some(yv) => Some(crate::y_bounds::warp_yvar(
                train_y.view(),
                yv.view(),
                y_bounds,
            )?),
            None => None,
        };
        (warped_y, warped_yvar)
    };
    Ok(result)
}

/// Rebuild observation count and scale moments from persisted backend rows
/// (disk reopen).
fn sync_backend(mut model: ENN) -> Result<ENN, ENNError> {
    model.num_dim = model.backend.num_dim();
    model.num_metrics = model.backend.num_metrics();
    let n = model.backend.len();
    model.num_obs = n;
    if n == 0 {
        return Ok(model);
    }
    let mut y_sum = Array1::zeros(model.num_metrics);
    let mut y_sumsq = Array1::zeros(model.num_metrics);
    let mut x_sum = Array1::zeros(model.num_dim);
    let mut x_sumsq = Array1::zeros(model.num_dim);
    let mut start = 0usize;
    while start < n {
        let end = (start + STATS_CHUNK).min(n);
        let indices: Vec<usize> = (start..end).collect();
        let (x, y, _) = model.backend.train_rows(&indices)?;
        accumulate_columns(&mut y_sum, &mut y_sumsq, y.view());
        if model.scale_x {
            accumulate_columns(&mut x_sum, &mut x_sumsq, x.view());
        }
        start = end;
    }
    model.y_sum = Arc::new(y_sum);
    model.y_sumsq = Arc::new(y_sumsq);
    model.y_scale = Arc::new(scale_moments(
        n,
        model.num_metrics,
        &model.y_sum,
        &model.y_sumsq,
        0.0,
    ));
    if model.scale_x {
        model.x_sum = Arc::new(x_sum);
        model.x_sumsq = Arc::new(x_sumsq);
        let shared = Arc::new(model.data_scale(n));
        model.built_scale = model.backend.is_disk().then(|| shared.clone());
        model.x_scale = shared;
    }
    model.backend = model.backend.ensure_sync(model.scale_x, &model.x_scale)?;
    model = model.refresh_scales();
    Ok(model)
}

impl ENN {
    /// Create a new ENN model from a validated [`crate::layout::EnnLayout`].
    pub fn new_layout(
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        layout: crate::layout::EnnLayout,
        y_bounds: Option<Array2<f64>>,
    ) -> Result<Self, ENNError> {
        Self::new_options(
            train_x,
            train_y,
            train_yvar,
            ModelOptions {
                scale_x: layout.scale_x(),
                driver: layout.index_driver(),
                storage: layout.storage(),
                work_dir: layout.work_dir().map(std::path::Path::to_path_buf),
                y_bounds,
            },
        )
    }

    fn validate_shapes(
        train_x: &Array2<f64>,
        train_y: &Array2<f64>,
        train_yvar: Option<&Array2<f64>>,
    ) -> Result<(), ENNError> {
        if train_x.nrows() != train_y.nrows() {
            return Err(ENNError::InvalidShape {
                expected: vec![train_y.nrows(), train_x.ncols()],
                got: vec![train_x.nrows(), train_x.ncols()],
            });
        }
        if let Some(yvar) = train_yvar
            && yvar.shape() != train_y.shape()
        {
            return Err(ENNError::InvalidShape {
                expected: train_y.shape().to_vec(),
                got: yvar.shape().to_vec(),
            });
        }
        Ok(())
    }

    fn init_stats(train_x: &Array2<f64>, train_y: &Array2<f64>, scale_x: bool) -> InitStats {
        let num_obs = train_x.nrows();
        let num_dim = train_x.ncols();
        let num_metrics = train_y.ncols();
        let (y_sum, y_sumsq) = column_sumsq(train_y.view());
        let y_scale = scale_moments(num_obs, num_metrics, &y_sum, &y_sumsq, 0.0);
        if scale_x {
            let (x_sum, x_sumsq) = column_sumsq(train_x.view());
            let x_scale = scale_moments(num_obs, num_dim, &x_sum, &x_sumsq, 1e-12);
            (y_scale, y_sum, y_sumsq, x_scale, x_sum, x_sumsq)
        } else {
            (
                y_scale,
                y_sum,
                y_sumsq,
                Array1::ones(num_dim),
                Array1::zeros(num_dim),
                Array1::zeros(num_dim),
            )
        }
    }

    /// Create a new ENN model (in-memory backend).
    pub fn new(
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        scale_x: bool,
        driver: IndexDriver,
    ) -> Result<Self, ENNError> {
        Self::new_storage(
            train_x,
            train_y,
            train_yvar,
            scale_x,
            driver,
            EnnStorage::InMemory,
            None,
        )
    }

    /// Create a new ENN model with explicit storage backend.
    pub fn new_storage(
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        scale_x: bool,
        driver: IndexDriver,
        storage: EnnStorage,
        work_dir: Option<PathBuf>,
    ) -> Result<Self, ENNError> {
        Self::new_options(
            train_x,
            train_y,
            train_yvar,
            ModelOptions {
                scale_x,
                driver,
                storage,
                work_dir,
                y_bounds: None,
            },
        )
    }

    pub fn new_options(
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        options: ModelOptions,
    ) -> Result<Self, ENNError> {
        let ModelOptions {
            scale_x,
            driver,
            storage,
            work_dir,
            y_bounds,
        } = options;
        Self::validate_shapes(&train_x, &train_y, train_yvar.as_ref())?;
        let (y_bounds, bounded_outputs) =
            resolve_bounds(y_bounds, work_dir.as_ref(), train_y.ncols())?;
        let (train_y, train_yvar) = warp_training(train_y, train_yvar, &y_bounds, bounded_outputs)?;
        let (num_obs, num_dim, num_metrics) = (train_x.nrows(), train_x.ncols(), train_y.ncols());
        let (y_scale, y_sum, y_sumsq, x_scale, x_sum, x_sumsq) =
            Self::init_stats(&train_x, &train_y, scale_x);
        let disk_reopen = matches!(storage, EnnStorage::Disk)
            && num_obs == 0
            && work_dir
                .as_ref()
                .is_some_and(|p| p.join("metadata.json").exists());
        let backend = open_storage(
            storage,
            driver,
            work_dir.clone(),
            train_x,
            train_y,
            train_yvar,
            scale_x,
            x_scale.clone(),
        )?;
        let initial_scale_info = Arc::new((Arc::from([]), 0, 1.0, 1.0));
        let shared_x_scale = Arc::new(x_scale);
        let built_scale = backend.is_disk().then(|| shared_x_scale.clone());
        let mut model = Self {
            metric: None,
            metric_fixed: false,
            built_scale,
            unscaled_dims: Arc::new(Vec::new()),
            tied_groups: Arc::new(Vec::new()),
            backend,
            num_obs,
            num_dim,
            num_metrics,
            scale_x,
            x_scale: shared_x_scale,
            y_scale: Arc::new(y_scale),
            y_bounds: Arc::new(y_bounds),
            bounded_outputs,
            stiefel: None,
            affine: None,
            y_sum: Arc::new(y_sum),
            y_sumsq: Arc::new(y_sumsq),
            x_sum: Arc::new(x_sum),
            x_sumsq: Arc::new(x_sumsq),
            work_dir: work_dir.map(Arc::new),
            dist_metric: baux::semantics::neighbor::DistanceMetric::Euclidean,
            uncertainty_law: baux::semantics::neighbor::UncertaintyLaw::InversePrecision,
            scale_table: None,
            scale_info: initial_scale_info.clone(),
            scale_cache: PureScaleCache(initial_scale_info),
        };
        if disk_reopen || model.num_obs != model.backend.len() {
            model = sync_backend(model)?;
        }
        model.stiefel = model
            .stiefel
            .as_deref()
            .map(|s| Arc::new(s.with_count(model.num_obs)));
        model.y_metadata()?;
        Ok(model.refresh_scales())
    }

    pub fn new_empty(
        num_dim: usize,
        num_metrics: usize,
        driver: IndexDriver,
        storage: EnnStorage,
        work_dir: Option<PathBuf>,
        soft_threshold: Option<usize>,
    ) -> Result<Self, ENNError> {
        if storage == EnnStorage::Disk && work_dir.is_none() {
            return Err(ENNError::InvalidParameter(
                "Disk storage requires an explicit work_dir".to_string(),
            ));
        }
        let stored_work_dir = work_dir.clone();
        let backend = EnnBackend::new_empty(
            num_dim,
            num_metrics,
            driver,
            storage,
            work_dir,
            soft_threshold,
        )?;
        #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
        let y_bounds = stored_work_dir
            .as_ref()
            .map(|dir| crate::disk_bpann::load_bounds(dir, num_metrics))
            .transpose()?
            .flatten()
            .unwrap_or_else(|| crate::y_bounds::unbounded_bounds(num_metrics));
        #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
        let y_bounds = {
            let _ = stored_work_dir;
            crate::y_bounds::unbounded_bounds(num_metrics)
        };
        let initial_scale_info = Arc::new((Arc::from([]), 0, 1.0, 1.0));
        let unit_x_scale = Arc::new(Array1::ones(num_dim));
        let built_scale = backend.is_disk().then(|| unit_x_scale.clone());
        let mut model = Self {
            metric: None,
            metric_fixed: false,
            built_scale,
            unscaled_dims: Arc::new(Vec::new()),
            tied_groups: Arc::new(Vec::new()),
            backend,
            num_obs: 0,
            num_dim,
            num_metrics,
            scale_x: false,
            x_scale: unit_x_scale,
            y_scale: Arc::new(Array1::ones(num_metrics)),
            bounded_outputs: !crate::y_bounds::identity_bounds(&y_bounds),
            y_bounds: Arc::new(y_bounds),
            stiefel: None,
            affine: None,
            y_sum: Arc::new(Array1::zeros(num_metrics)),
            y_sumsq: Arc::new(Array1::zeros(num_metrics)),
            x_sum: Arc::new(Array1::zeros(num_dim)),
            x_sumsq: Arc::new(Array1::zeros(num_dim)),
            work_dir: stored_work_dir.map(Arc::new),
            dist_metric: baux::semantics::neighbor::DistanceMetric::Euclidean,
            uncertainty_law: baux::semantics::neighbor::UncertaintyLaw::InversePrecision,
            scale_table: None,
            scale_info: initial_scale_info.clone(),
            scale_cache: PureScaleCache(initial_scale_info),
        };
        if !model.backend.is_empty() {
            model = sync_backend(model)?;
        }
        Ok(model.refresh_scales())
    }
}
