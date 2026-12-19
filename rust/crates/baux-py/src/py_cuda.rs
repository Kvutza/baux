use std::path::PathBuf;

use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError};
use pyo3::prelude::*;

fn err(error: String) -> PyErr {
    PyRuntimeError::new_err(error)
}

#[pyfunction]
pub fn target() -> PyResult<&'static str> {
    cuda::device_target().map_err(err)
}

#[pyfunction]
pub fn check(py: Python<'_>) -> PyResult<()> {
    py.detach(|| cuda::tile_exec::run_parity(&[])).map_err(err)
}

#[pyfunction]
pub fn trace(output: PathBuf) -> PyResult<()> {
    Err(PyNotImplementedError::new_err(format!(
        "writing a CUDA parity trace is not implemented: {}",
        output.display()
    )))
}
