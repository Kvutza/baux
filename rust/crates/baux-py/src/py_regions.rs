//! Python wrapper for MultiTrustRegion state machine.

use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Python wrapper for MultiTrustRegion state machine
#[pyclass(name = "MultiTrustRegion", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyMultiTrustRegion {
    pub(crate) inner: baux::experimental::MultiTrustRegionState,
}

const _: () = {
    const fn assert_sync<T: Send + Sync>() {}
    assert_sync::<PyMultiTrustRegion>();
};

#[pymethods]
impl PyMultiTrustRegion {
    #[new]
    #[pyo3(signature = (num_dim, num_regions=4, sharing_policy="box_contain", seed=None))]
    pub fn new(
        num_dim: usize,
        num_regions: usize,
        sharing_policy: &str,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        use baux::experimental::{MultiTrustRegionConfig, MultiTrustRegionState, SharingPolicy};

        let rng = baux::prng(baux::resolve_seed(seed));
        let policy = match sharing_policy {
            "box_contain" => SharingPolicy::BoxContain,
            "ellipsoid_ball" => SharingPolicy::EllipsoidBall,
            "nearest_center" => SharingPolicy::NearestCenter,
            "origin_only" => SharingPolicy::OriginOnly,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown sharing policy: {}",
                    sharing_policy
                )));
            }
        };
        let mut config = MultiTrustRegionConfig::new(num_regions, Default::default());
        config.sharing_policy = policy;

        let (state, _rng) = MultiTrustRegionState::new(num_dim, config, None, rng)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        Ok(Self { inner: state })
    }

    pub fn num_regions(&self) -> usize {
        self.inner.num_regions()
    }

    pub fn num_dim(&self) -> usize {
        self.inner.num_dim()
    }

    pub fn active_count(&self) -> usize {
        self.inner.active_count()
    }

    pub fn get_centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner.centers.clone().into_dyn().into_pyarray(py)
    }

    pub fn get_lengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner.lengths.clone().into_dyn().into_pyarray(py)
    }

    pub fn get_incumbents<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner.incumbents().into_dyn().into_pyarray(py)
    }

    #[pyo3(signature = (x_batch, y_batch, y_var=None))]
    pub fn tell(
        &self,
        x_batch: PyReadonlyArray2<'_, f64>,
        y_batch: PyReadonlyArray1<'_, f64>,
        y_var: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if y_var.is_some() {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "MultiTrustRegion.tell does not support y_var",
            ));
        }
        let x_view = x_batch.as_array();
        let y_view = y_batch.as_array();
        let inner = self
            .inner
            .clone()
            .tell_update(&x_view, &y_view)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Allocate a candidate budget across regions with the default region
    /// utility.
    pub fn allocate(&self, budget: usize) -> PyResult<Vec<(usize, usize, usize)>> {
        let batches = self
            .inner
            .allocate(budget)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(batches
            .into_iter()
            .map(|batch| (batch.region, batch.start, batch.len))
            .collect())
    }

    /// Allocate a candidate budget across regions using an explicit utility
    /// vector.
    pub fn allocate_with<'py>(
        &self,
        budget: usize,
        utility: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Vec<(usize, usize, usize)>> {
        let batches = self
            .inner
            .allocate_with(budget, &utility.as_array())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(batches
            .into_iter()
            .map(|batch| (batch.region, batch.start, batch.len))
            .collect())
    }

    /// Select globally best and diverse region candidates.
    pub fn select(
        &self,
        candidates: Vec<(usize, usize, u64, f64)>,
        num_arms: usize,
    ) -> PyResult<Vec<(usize, usize, u64, f64)>> {
        let candidates = candidates
            .into_iter()
            .map(
                |(index, region, seed, score)| baux::experimental::RegionCandidate {
                    index,
                    region,
                    seed,
                    score,
                },
            )
            .collect::<Vec<_>>();
        let selected = self
            .inner
            .select(&candidates, num_arms)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(selected
            .into_iter()
            .map(|candidate| {
                (
                    candidate.index,
                    candidate.region,
                    candidate.seed,
                    candidate.score,
                )
            })
            .collect())
    }

    /// Variance of completed objectives for a region.
    pub fn variance(&self, region: usize) -> Option<f64> {
        self.inner.variance(region)
    }

    /// Restart a region with a new center in unit coordinates.
    pub fn restart_region<'py>(
        &self,
        region: usize,
        new_center: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Self> {
        let inner = self
            .inner
            .clone()
            .restart_region(region, &new_center.as_array())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Fork an isolated clone sharing immutable state.
    pub fn fork(&self) -> PyResult<Self> {
        Ok(self.clone())
    }
}
