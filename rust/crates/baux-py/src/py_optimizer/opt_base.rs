//! Read-only optimizer inspection base class and telemetry bindings.

use numpy::{IntoPyArray, PyArrayDyn};
use pyo3::prelude::*;

/// Telemetry data structure for Python
#[pyclass(name = "Telemetry", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct PyTelemetry {
    #[pyo3(get)]
    pub dt_fit: f64,
    #[pyo3(get)]
    pub dt_gen: f64,
    #[pyo3(get)]
    pub dt_sel: f64,
    #[pyo3(get)]
    pub dt_tell: f64,
    #[pyo3(get)]
    pub num_candidates: usize,
}

/// Immutable base holding `UnifiedEngine` state and inspection queries.
#[pyclass(name = "OptBase", subclass, frozen, from_py_object)]
#[derive(Clone)]
pub struct OptBase {
    pub(crate) inner: baux_engine::UnifiedEngine,
    pub(crate) rng: baux::Prng,
}

#[pymethods]
impl OptBase {
    /// Outstanding warm-up or regional evaluation IDs in ask order.
    fn pending_ids(&self) -> Option<Vec<u64>> {
        self.inner
            .pending_ids()
            .map(|ids| ids.into_iter().map(|id| id.0).collect())
    }

    /// Whether this optimizer fits a surrogate.
    fn has_surrogate(&self) -> bool {
        self.inner.has_surrogate()
    }

    #[getter]
    fn ingestion_failure(&self) -> Option<String> {
        self.inner.ingestion_failure().map(str::to_owned)
    }

    /// Get init progress if in initialization phase
    fn init_progress(&self) -> Option<(usize, usize)> {
        self.inner.init_progress()
    }

    /// Get current telemetry
    fn telemetry(&self) -> PyTelemetry {
        let t = self.inner.telemetry();
        PyTelemetry {
            dt_fit: t.dt_fit,
            dt_gen: t.dt_gen,
            dt_sel: t.dt_sel,
            dt_tell: t.dt_tell,
            num_candidates: t.num_candidates,
        }
    }

    /// Number of retained observations across the optimizer.
    fn num_observations(&self) -> usize {
        self.inner.obs_count()
    }

    fn num_regions(&self) -> usize {
        self.inner.num_regions()
    }

    /// Current trust-region length.
    fn tr_length(&self) -> f64 {
        self.inner.tr_length()
    }

    /// Get observations x in natural coordinates (if any).
    fn x_obs<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<f64>>> {
        self.inner.x_obs().map(|x| x.into_dyn().into_pyarray(py))
    }

    /// Get observation values y (if any).
    fn y_obs<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<f64>>> {
        self.inner.y_obs().map(|y| y.into_dyn().into_pyarray(py))
    }

    /// Active execution device kind ("cpu", "metal", or "cuda").
    fn device(&self) -> &'static str {
        match self.inner.device_name() {
            "disk" => "cpu",
            other => other,
        }
    }

    /// Primary incumbent objective value, if any.
    fn best_y(&self) -> Option<f64> {
        self.inner.best_y()
    }

    /// Get incumbent x in unit space (if any).
    fn unit_incumbent<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<f64>>> {
        self.inner
            .unit_incumbent()
            .map(|x| x.into_dyn().into_pyarray(py))
    }

    /// Get incumbent x in natural coordinates (if any).
    fn incumbent_x<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<f64>>> {
        self.inner
            .incumbent_x()
            .map(|x| x.into_dyn().into_pyarray(py))
    }

    /// Get learned surrogate lengthscales (if any).
    fn lengthscales<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<f64>>> {
        self.inner
            .lengthscales()
            .map(|ls| ls.into_dyn().into_pyarray(py))
    }

    /// Get optimizer bounds.
    fn bounds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner
            .bounds()
            .view()
            .to_owned()
            .into_dyn()
            .into_pyarray(py)
    }

    /// Hex-encoded BLAKE3 digest of the optimizer state.
    fn digest_hex(&self) -> String {
        self.inner.digest_hex()
    }

    /// Hex-encoded BLAKE3 digest folding Python cursor state.
    fn digest_host(&self, seed: u64, epoch: u64, identified: bool) -> String {
        self.inner.digest_host(seed, epoch, identified)
    }
}
