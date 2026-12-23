//! ENN model Python bindings.

#![allow(clippy::too_many_arguments, clippy::type_complexity)]

mod enn_base;
pub use enn_base::EnnBase;

use crate::py_device::{apply_metric, parse_storage, py_flags, resolve_driver};
use baux::traits::PosteriorComputation;
use enn_base::{parse_dist, parse_tail};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::path::PathBuf;

fn owned2(view: ndarray::ArrayView2<f64>) -> ndarray::Array2<f64> {
    if view.is_empty() {
        ndarray::Array2::zeros((view.shape()[0], view.shape()[1]))
    } else {
        view.to_owned()
    }
}

pub(crate) type PosteriorPyOut<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Option<Bound<'py, PyArrayDyn<i64>>>,
);

/// Python wrapper for ENN
#[pyclass(name = "ENN", extends = EnnBase, frozen)]
pub struct PyENN;

fn wrap_enn(inner: baux::ENN, driver: baux::IndexDriver) -> PyClassInitializer<PyENN> {
    PyClassInitializer::from(EnnBase { inner, driver }).add_subclass(PyENN)
}

#[pymethods]
impl PyENN {
    /// Device FP32 queries in; independent device posterior snapshot out.
    #[pyo3(signature = (
        x, k_neighbors, epistemic_scale, aleatoric_scale,
        exclude_nearest=false, observation_noise=false, tie_mode=1
    ))]
    fn device_posterior(
        slf: PyRef<'_, Self>,
        x: &Bound<'_, PyAny>,
        k_neighbors: i32,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        exclude_nearest: bool,
        observation_noise: bool,
        tie_mode: u8,
    ) -> PyResult<crate::py_posterior::PyDevicePosterior> {
        let base = slf.as_super();
        let (device, index): (i32, i32) = x.call_method0("__dlpack_device__")?.extract()?;
        if index != 0 {
            return Err(PyValueError::new_err(
                "device posterior currently requires device index 0",
            ));
        }
        let input = crate::dlpack::Input::posterior(x, device)?;
        if input.shape.len() != 2 || input.shape[1] != base.inner.num_dim() {
            return Err(PyValueError::new_err(
                "device queries must have shape (queries, dimensions)",
            ));
        }
        let params = baux::ENNParams::new(k_neighbors, epistemic_scale, aleatoric_scale)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let flags = py_flags(tie_mode, exclude_nearest, observation_noise);
        // SAFETY: validated DLPack dtype, shape and device. Input retains the
        // producer allocation until native compute and its copies complete.
        let posterior = unsafe {
            base.inner.device_posterior(
                input.pointer,
                input.offset,
                device,
                input.shape[0],
                &params,
                &flags,
            )
        }
        .map_err(PyValueError::new_err)?;
        Ok(crate::py_posterior::PyDevicePosterior::new(posterior))
    }

    #[new]
    #[pyo3(signature = (
        train_x, train_y, train_yvar=None, scale_x=false, index_driver="Exact",
        work_dir=None, enn_storage=None, y_bounds=None, device=None, index=None,
        *extra, **kwargs
    ))]
    fn new(
        train_x: PyReadonlyArray2<f64>,
        train_y: PyReadonlyArray2<f64>,
        train_yvar: Option<PyReadonlyArray2<f64>>,
        scale_x: bool,
        index_driver: &str,
        work_dir: Option<&str>,
        enn_storage: Option<&str>,
        y_bounds: Option<PyReadonlyArray2<f64>>,
        device: Option<&Bound<'_, PyAny>>,
        index: Option<&str>,
        extra: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let tail = parse_tail(extra, kwargs)?;
        let driver = resolve_driver(index_driver, device, index)?;
        let storage = parse_storage(enn_storage, tail.storage.as_deref(), work_dir, driver)?;
        let work_dir = work_dir.map(PathBuf::from);
        if driver == baux::IndexDriver::BpAnnDisk || tail.config_path.is_some() {
            baux::file_config::load_config(tail.config_path.as_deref().map(std::path::Path::new))
                .map_err(PyValueError::new_err)?;
        }
        let model = baux::ENN::new_options(
            owned2(train_x.as_array()),
            owned2(train_y.as_array()),
            train_yvar.map(|v| owned2(v.as_array())),
            baux::ModelOptions {
                scale_x,
                driver,
                storage,
                work_dir,
                y_bounds: y_bounds.map(|v| owned2(v.as_array())),
            },
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let model = apply_metric(model, tail.metric.as_ref(), scale_x)?;
        Ok(wrap_enn(model, driver))
    }

    #[pyo3(signature = (x, y, yvar=None))]
    fn add(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        x: PyReadonlyArray2<f64>,
        y: PyReadonlyArray2<f64>,
        yvar: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let yvar_arr = yvar.as_ref().map(|v| v.as_array());
        let inner = base
            .inner
            .clone()
            .add(&x.as_array(), &y.as_array(), yvar_arr.as_ref())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_enn(inner, base.driver))
    }

    #[pyo3(signature = (
        x=None, y=None, yvar=None, stiefel=None,
        affine=None, metric=None, local_k=None
    ))]
    fn append_cow(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        x: Option<PyReadonlyArray2<f64>>,
        y: Option<PyReadonlyArray2<f64>>,
        yvar: Option<PyReadonlyArray2<f64>>,
        stiefel: Option<PyReadonlyArray2<f64>>,
        affine: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
        metric: Option<&str>,
        local_k: Option<usize>,
    ) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let mut inner = match (x, y) {
            (Some(xa), Some(ya)) => {
                let yvar_arr = yvar.as_ref().map(|v| v.as_array());
                base.inner
                    .clone()
                    .add(&xa.as_array(), &ya.as_array(), yvar_arr.as_ref())
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
            }
            (None, None) => base.inner.clone(),
            _ => return Err(PyValueError::new_err("x and y must both be provided")),
        };
        if let Some(loadings) = stiefel {
            let arr = loadings.as_array();
            let st = baux::Stiefel::new(arr.iter().copied().collect(), arr.nrows(), arr.ncols())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            inner = inner
                .with_stiefel(st)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        if let Some((a, b, c)) = affine {
            let aff =
                baux::Affine::new(a, b, c).map_err(|e| PyValueError::new_err(e.to_string()))?;
            inner = inner
                .with_affine(aff)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        if let Some(m) = metric {
            inner = inner.with_geometry(parse_dist(m, local_k)?);
        }
        Py::new(py, wrap_enn(inner, base.driver))
    }

    fn ensure_sync(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let inner = base
            .inner
            .clone()
            .ensure_sync()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_enn(inner, base.driver))
    }

    fn schedule_flush(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let inner = base
            .inner
            .clone()
            .schedule_flush()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_enn(inner, base.driver))
    }

    fn persist_index(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let inner = base
            .inner
            .clone()
            .persist_index()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_enn(inner, base.driver))
    }

    fn fork(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        Py::new(py, wrap_enn(base.inner.clone(), base.driver))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        x, k_neighbors, epistemic_scale, aleatoric_scale,
        exclude_nearest=false, observation_noise=false, tie_mode=1
    ))]
    fn posterior<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
        k_neighbors: i32,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        exclude_nearest: bool,
        observation_noise: bool,
        tie_mode: u8,
    ) -> PyResult<PosteriorPyOut<'py>> {
        let params = baux::ENNParams::new(k_neighbors, epistemic_scale, aleatoric_scale)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let flags = py_flags(tie_mode, exclude_nearest, observation_noise);
        let out = slf
            .as_super()
            .inner
            .posterior(&x.as_array(), &params, &flags)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            out.mu.into_pyarray(py),
            out.se.into_pyarray(py),
            out.se_epi.into_pyarray(py),
            out.se_ale.into_pyarray(py),
            out.idx.map(|idx| idx.into_dyn().into_pyarray(py)),
        ))
    }

    /// Batch posterior with multiple parameter sets.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (
        x, k_values, epistemic_scales, aleatoric_scales,
        exclude_nearest=false, observation_noise=false, tie_mode=1
    ))]
    fn batch_posterior<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
        k_values: Vec<i32>,
        epistemic_scales: Vec<f64>,
        aleatoric_scales: Vec<f64>,
        exclude_nearest: bool,
        observation_noise: bool,
        tie_mode: u8,
    ) -> PyResult<(
        Bound<'py, PyArrayDyn<f64>>,
        Bound<'py, PyArrayDyn<f64>>,
        Bound<'py, PyArrayDyn<f64>>,
        Bound<'py, PyArrayDyn<f64>>,
    )> {
        let n_params = k_values.len();
        if epistemic_scales.len() != n_params || aleatoric_scales.len() != n_params {
            return Err(PyValueError::new_err(
                "k_values, epistemic_scales, and aleatoric_scales must have same length",
            ));
        }

        let mut paramss = Vec::with_capacity(n_params);
        for i in 0..n_params {
            let params =
                baux::ENNParams::new(k_values[i], epistemic_scales[i], aleatoric_scales[i])
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            paramss.push(params);
        }

        let flags = py_flags(tie_mode, exclude_nearest, observation_noise);

        let out = slf
            .as_super()
            .inner
            .batch_posterior(&x.as_array(), &paramss, &flags)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            out.mu.into_pyarray(py),
            out.se.into_pyarray(py),
            out.se_epi.into_pyarray(py),
            out.se_ale.into_pyarray(py),
        ))
    }

    /// Posterior function draw - sample from posterior predictive.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (
        x, k_neighbors, epistemic_scale, aleatoric_scale, function_seeds,
        exclude_nearest=false, observation_noise=false, tie_mode=1
    ))]
    fn posterior_draw<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
        k_neighbors: i32,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        function_seeds: Vec<i64>,
        exclude_nearest: bool,
        observation_noise: bool,
        tie_mode: u8,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Vec<Vec<usize>>)> {
        let params = baux::ENNParams::new(k_neighbors, epistemic_scale, aleatoric_scale)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let flags = py_flags(tie_mode, exclude_nearest, observation_noise);
        let (draws, idx) = slf
            .as_super()
            .inner
            .posterior_draw(&x.as_array(), &params, &function_seeds, &flags)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((draws.into_dyn().into_pyarray(py), idx))
    }

    /// Conditional posterior with what-if scenarios.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        x_whatif, y_whatif, x, k_neighbors, epistemic_scale, aleatoric_scale,
        exclude_nearest=false, observation_noise=false, tie_mode=1
    ))]
    fn conditional_posterior<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        x_whatif: PyReadonlyArray2<f64>,
        y_whatif: PyReadonlyArray2<f64>,
        x: PyReadonlyArray2<f64>,
        k_neighbors: i32,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        exclude_nearest: bool,
        observation_noise: bool,
        tie_mode: u8,
    ) -> PyResult<PosteriorPyOut<'py>> {
        let params = baux::ENNParams::new(k_neighbors, epistemic_scale, aleatoric_scale)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let flags = py_flags(tie_mode, exclude_nearest, observation_noise);
        let out = slf
            .as_super()
            .inner
            .conditional_posterior(
                &x_whatif.as_array(),
                &y_whatif.as_array(),
                &x.as_array(),
                &params,
                &flags,
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            out.mu.into_pyarray(py),
            out.se.into_pyarray(py),
            out.se_epi.into_pyarray(py),
            out.se_ale.into_pyarray(py),
            out.idx.map(|idx| idx.into_dyn().into_pyarray(py)),
        ))
    }

    /// Conditional posterior function draw.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (
        x_whatif, y_whatif, x, k_neighbors, epistemic_scale, aleatoric_scale, function_seeds,
        exclude_nearest=false, observation_noise=false, tie_mode=1
    ))]
    fn conditional_draw<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        x_whatif: PyReadonlyArray2<f64>,
        y_whatif: PyReadonlyArray2<f64>,
        x: PyReadonlyArray2<f64>,
        k_neighbors: i32,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        function_seeds: Vec<i64>,
        exclude_nearest: bool,
        observation_noise: bool,
        tie_mode: u8,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Vec<Vec<usize>>)> {
        let params = baux::ENNParams::new(k_neighbors, epistemic_scale, aleatoric_scale)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let flags = py_flags(tie_mode, exclude_nearest, observation_noise);
        let (draws, idx) = slf
            .as_super()
            .inner
            .conditional_draw(
                &x_whatif.as_array(),
                &y_whatif.as_array(),
                &x.as_array(),
                &params,
                &function_seeds,
                &flags,
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((draws.into_dyn().into_pyarray(py), idx))
    }

    /// Get k nearest neighbors for query points.
    #[pyo3(signature = (x, k, exclude_nearest=false))]
    fn neighbors<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
        k: i32,
        exclude_nearest: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<usize>>> {
        let result = slf
            .as_super()
            .inner
            .neighbors(&x.as_array(), k, exclude_nearest)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(result.into_dyn().into_pyarray(py))
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (x, search_k, exclude_nearest=false))]
    fn nearest_neighbors<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<i64>>)> {
        let (dist2s, idx) = slf
            .as_super()
            .inner
            .index_access()
            .nearest_neighbors(&x.as_array(), search_k, exclude_nearest)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            dist2s.into_dyn().into_pyarray(py),
            idx.into_dyn().into_pyarray(py),
        ))
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (x, search_k, exclude_nearest=false, tie_neighbors=true))]
    fn posterior_neighbors<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
        search_k: i32,
        exclude_nearest: bool,
        tie_neighbors: bool,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<i64>>)> {
        let (dist2s, idx) = slf
            .as_super()
            .inner
            .index_access()
            .posterior_neighbors(&x.as_array(), search_k, exclude_nearest, tie_neighbors)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            dist2s.into_dyn().into_pyarray(py),
            idx.into_dyn().into_pyarray(py),
        ))
    }
}
