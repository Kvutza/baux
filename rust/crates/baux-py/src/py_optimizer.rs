//! Optimizer Python bindings.

#![allow(clippy::too_many_arguments)]

use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod build;
mod config;
mod dense;
mod opt_base;
mod regional;
pub use build::{bind_regions, create_py};
pub use dense::{PyDenseLinear, dense_apply, dense_dist2};
pub use opt_base::{OptBase, PyTelemetry};

/// Python wrapper for UnifiedEngine / BayesOptimizer
#[pyclass(name = "BayesOptimizer", extends = OptBase, frozen)]
pub struct PyBayesOptimizer;

pub(crate) fn wrap_opt(
    inner: baux_engine::UnifiedEngine,
    rng: baux::Prng,
) -> PyClassInitializer<PyBayesOptimizer> {
    PyClassInitializer::from(OptBase { inner, rng }).add_subclass(PyBayesOptimizer)
}

const _: () = {
    const fn assert_sync<T: Send + Sync>() {}
    assert_sync::<OptBase>();
    assert_sync::<PyBayesOptimizer>();
};

#[pymethods]
impl PyBayesOptimizer {
    /// Ask for candidate points
    #[pyo3(signature = (num_arms=1, seed=None))]
    fn ask<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        num_arms: usize,
        seed: Option<u64>,
    ) -> PyResult<(Py<Self>, Bound<'py, PyArrayDyn<f64>>)> {
        let base = slf.as_super();
        let opt = base.inner.clone();
        let rng = base.rng.clone();
        let (next_opt, result, next_rng) = py
            .detach(|| match seed {
                Some(seed) => {
                    let (next_opt, result, _) = opt.ask_natural(num_arms, baux::prng(seed))?;
                    Ok((next_opt, result, rng))
                }
                None => opt.ask_natural(num_arms, rng),
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let next_self = Py::new(py, wrap_opt(next_opt, next_rng))?;
        Ok((next_self, result.into_dyn().into_pyarray(py)))
    }

    /// Complete a subset of the outstanding evaluations by identity.
    #[pyo3(signature = (ids, y, seed=None, y_var=None))]
    fn complete_ids(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        ids: Vec<u64>,
        y: PyReadonlyArray2<f64>,
        seed: Option<u64>,
        y_var: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let opt = base.inner.clone();
        let rng = base.rng.clone();
        let ids = ids
            .into_iter()
            .map(baux::optimizer::EvaluationId)
            .collect::<Vec<_>>();
        let y_view = y.as_array();
        let yvar_view = y_var.as_ref().map(|a| a.as_array());
        let (next_opt, next_rng) = py
            .detach(|| match seed {
                Some(seed) => {
                    let (next_opt, _) =
                        opt.complete_ids(&ids, &y_view, yvar_view.as_ref(), baux::prng(seed))?;
                    Ok((next_opt, rng))
                }
                None => opt.complete_ids(&ids, &y_view, yvar_view.as_ref(), rng),
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_opt(next_opt, next_rng))
    }

    /// Retire objective evaluations that produced no measured result.
    #[pyo3(signature = (ids, seed=None))]
    fn cancel_ids(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        ids: Vec<u64>,
        seed: Option<u64>,
    ) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let opt = base.inner.clone();
        let rng = base.rng.clone();
        let ids = ids
            .into_iter()
            .map(baux::optimizer::EvaluationId)
            .collect::<Vec<_>>();
        let (next_opt, next_rng) = py
            .detach(|| match seed {
                Some(seed) => {
                    let (next_opt, _) = opt.cancel_ids(&ids, baux::prng(seed))?;
                    Ok((next_opt, rng))
                }
                None => opt.cancel_ids(&ids, rng),
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_opt(next_opt, next_rng))
    }

    /// Restart a regional slot using a center in natural parameter coordinates.
    /// Returns IDs abandoned from that slot; late results must be imported.
    #[pyo3(signature = (slot, center, seed=None))]
    fn restart_region(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        slot: usize,
        center: PyReadonlyArray1<f64>,
        seed: Option<u64>,
    ) -> PyResult<(Py<Self>, Vec<u64>)> {
        let base = slf.as_super();
        let opt = base.inner.clone();
        let rng = base.rng.clone();
        let center_view = center.as_array();
        let (next_opt, abandoned, next_rng) = py
            .detach(|| match seed {
                Some(seed) => {
                    let (next_opt, abandoned, _) =
                        opt.restart_natural(slot, &center_view, baux::prng(seed))?;
                    Ok((next_opt, abandoned, rng))
                }
                None => opt.restart_natural(slot, &center_view, rng),
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let next_self = Py::new(py, wrap_opt(next_opt, next_rng))?;
        Ok((
            next_self,
            abandoned.into_iter().map(|identity| identity.0).collect(),
        ))
    }

    /// Tell observations
    #[pyo3(signature = (x, y, seed=None, y_var=None))]
    fn tell(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        x: PyReadonlyArray2<f64>,
        y: PyReadonlyArray2<f64>,
        seed: Option<u64>,
        y_var: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let opt = base.inner.clone();
        let rng = base.rng.clone();
        let x_view = x.as_array();
        let y_view = y.as_array();
        let yvar_view = y_var.as_ref().map(|a| a.as_array());
        let (next_opt, next_rng) = py
            .detach(|| match seed {
                Some(seed) => {
                    let (next_opt, _) =
                        opt.tell_natural(&x_view, &y_view, yvar_view.as_ref(), baux::prng(seed))?;
                    Ok((next_opt, rng))
                }
                None => opt.tell_natural(&x_view, &y_view, yvar_view.as_ref(), rng),
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_opt(next_opt, next_rng))
    }

    /// Externally evaluated observations never complete a pending proposal.
    #[pyo3(signature = (x, y, seed=None, y_var=None))]
    fn import_observations(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        x: PyReadonlyArray2<f64>,
        y: PyReadonlyArray2<f64>,
        seed: Option<u64>,
        y_var: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let opt = base.inner.clone();
        let rng = base.rng.clone();
        let x_view = x.as_array();
        let y_view = y.as_array();
        let yvar_view = y_var.as_ref().map(|a| a.as_array());
        let (next_opt, next_rng) = py
            .detach(|| match seed {
                Some(seed) => {
                    let (next_opt, _) =
                        opt.import_natural(&x_view, &y_view, yvar_view.as_ref(), baux::prng(seed))?;
                    Ok((next_opt, rng))
                }
                None => opt.import_natural(&x_view, &y_view, yvar_view.as_ref(), rng),
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_opt(next_opt, next_rng))
    }

    /// Posterior mean of the fitted surrogate at `x` in natural units.
    fn posterior_mu<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let mu = slf
            .as_super()
            .inner
            .posterior_mu(&x.as_array())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(mu.into_dyn().into_pyarray(py))
    }

    /// Fork an isolated optimizer clone sharing immutable storage.
    fn fork(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let inner = base
            .inner
            .fork()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_opt(inner, base.rng.clone()))
    }

    /// True when `self` and `other` share identical `Arc`-backed storage.
    fn shares_storage(slf: PyRef<'_, Self>, other: PyRef<'_, Self>) -> bool {
        slf.as_super().inner.shares_storage(&other.as_super().inner)
    }

    /// True when `self` and `other` share all sealed `ImLog` observation slabs.
    fn shares_slabs(slf: PyRef<'_, Self>, other: PyRef<'_, Self>) -> bool {
        slf.as_super().inner.shares_slabs(&other.as_super().inner)
    }

    /// Adopt `donor`'s fitted CPU posterior store and incumbent ledger in
    /// $O(1)$.
    fn adopt_posterior(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        donor: PyRef<'_, Self>,
    ) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let inner = base
            .inner
            .adopt_posterior(&donor.as_super().inner)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_opt(inner, base.rng.clone()))
    }

    /// Serialize optimizer state to a portable binary checkpoint.
    fn freeze<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let bytes = slf
            .as_super()
            .inner
            .freeze()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(pyo3::types::PyBytes::new(py, &bytes))
    }

    /// Serialize optimizer state and Python cursor metadata to a portable
    /// binary checkpoint.
    fn freeze_host<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
        seed: u64,
        epoch: u64,
        identified: bool,
        id_map: Vec<(u64, u64)>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let host = baux::optimizer::HostCursor {
            seed,
            epoch,
            identified,
            id_map,
        };
        let bytes = slf
            .as_super()
            .inner
            .freeze_host(&host)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(pyo3::types::PyBytes::new(py, &bytes))
    }

    /// Restore optimizer state from a binary checkpoint.
    fn thaw(slf: PyRef<'_, Self>, py: Python<'_>, data: &[u8]) -> PyResult<Py<Self>> {
        let base = slf.as_super();
        let next = base
            .inner
            .thaw(data)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Py::new(py, wrap_opt(next, base.rng.clone()))
    }

    /// Restore optimizer state and Python cursor metadata from a binary
    /// checkpoint.
    #[pyo3(signature = (data, default_seed=0, default_epoch=0, default_identified=false))]
    fn thaw_host(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        data: &[u8],
        default_seed: u64,
        default_epoch: u64,
        default_identified: bool,
    ) -> PyResult<(Py<Self>, (u64, u64, bool, Vec<(u64, u64)>))> {
        let base = slf.as_super();
        let (next, host) = base
            .inner
            .thaw_host(data)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let meta = match host {
            Some(h) => (h.seed, h.epoch, h.identified, h.id_map),
            None => (default_seed, default_epoch, default_identified, Vec::new()),
        };
        let next_self = Py::new(py, wrap_opt(next, base.rng.clone()))?;
        Ok((next_self, meta))
    }
}
