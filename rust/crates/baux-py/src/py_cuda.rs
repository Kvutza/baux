use std::path::PathBuf;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

fn err(error: String) -> PyErr {
    PyRuntimeError::new_err(error)
}

#[pyfunction]
pub fn target() -> PyResult<&'static str> {
    baux_cuda::device_target().map_err(err)
}

#[pyfunction]
pub fn check(py: Python<'_>) -> PyResult<()> {
    py.detach(|| baux_cuda::tile_exec::run_parity(&[]))
        .map_err(err)
}

#[pyfunction]
pub fn trace(py: Python<'_>, output: PathBuf) -> PyResult<()> {
    let _ = output;
    py.detach(|| baux_cuda::tile_exec::run_parity(&[]))
        .map_err(err)
}
