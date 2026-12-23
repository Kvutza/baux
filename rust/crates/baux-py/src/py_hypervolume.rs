//! Hypervolume calculation Python bindings.

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Python wrapper for hypervolume2d_max
#[pyfunction(name = "hypervolume2d_max")]
pub fn hypervolume_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray2<f64>,
    ref_point: PyReadonlyArray1<f64>,
) -> PyResult<f64> {
    // Views borrow the caller's arrays, which outlive this call. Avoid
    // to_owned(): ndarray's owned conversion panics on empty arrays with
    // nonstandard strides before the core empty-input check can run.
    let y_view = y.as_array();
    let ref_view = ref_point.as_array();

    // Release GIL for computation
    let result = py.detach(|| baux::hypervolume2d_max(&y_view, &ref_view));

    result.map_err(|e| PyValueError::new_err(e.to_string()))
}
