use pyo3::prelude::*;

/// Production CUDA diagnostics embedded in the Python wheel.
#[pymodule(gil_used = false)]
#[pyo3(name = "cuda")]
pub fn pymodule_cuda(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    {
        m.add_function(wrap_pyfunction!(crate::py_cuda::target, m)?)?;
        m.add_function(wrap_pyfunction!(crate::py_cuda::check, m)?)?;
        m.add_function(wrap_pyfunction!(crate::py_cuda::trace, m)?)?;
    }
    Ok(())
}

/// Hypervolume calculation module
#[pymodule(gil_used = false)]
#[pyo3(name = "hypervolume")]
pub fn pymodule_hypervolume(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crate::py_hypervolume::hypervolume_py, m)?)?;
    Ok(())
}

/// Hash-based RNG module
#[pymodule(gil_used = false)]
#[pyo3(name = "hash")]
pub fn pymodule_hash(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<crate::py_hash::PyKey>()?;
    m.add_function(wrap_pyfunction!(crate::py_hash::normal_py, m)?)?;
    Ok(())
}

/// Utility functions module
#[pymodule(gil_used = false)]
#[pyo3(name = "util")]
pub fn pymodule_util(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crate::py_ops::y_py, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_ops::pareto_py, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_ops::sobol_py, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_ops::bind_sobol, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_ops::arms_py, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_ops::ensure_py, m)?)?;
    Ok(())
}

/// ENN model module
#[pymodule(gil_used = false)]
#[pyo3(name = "model")]
pub fn pymodule_model(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<crate::py_posterior::PyDevicePosterior>()?;
    m.add_class::<crate::py_posterior::PyDeviceArray>()?;
    m.add_class::<crate::py_model::PyENN>()?;
    m.add_class::<crate::py_fitter::PyENNParams>()?;
    Ok(())
}

/// Parameter fitting module
#[pymodule(gil_used = false)]
#[pyo3(name = "fit")]
pub fn pymodule_fit(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crate::py_fitter::fit_model, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_fit::subsample_py, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_fit::rows_py, m)?)?;
    Ok(())
}

/// Experimental resident Metal search API.
#[pymodule(gil_used = false)]
#[pyo3(name = "experimental")]
pub fn pymodule_experimental(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<crate::py_device::PyDevice>()?;
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        m.add_class::<crate::py_metal::PyMetalWeights>()?;
        m.add_class::<crate::py_metal::PyBlock>()?;
        m.add_class::<crate::py_metal::PyRegion>()?;
        m.add_class::<crate::py_metal::PyProposal>()?;
        m.add_class::<crate::py_portfolio::PyPortfolio>()?;
        m.add_class::<crate::py_portfolio::PyTrial>()?;
    }
    Ok(())
}

fn register_train(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crate::py_boep::schedule_eta, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_boep::train_boep, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_boep::checkpoint_steps, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_boep::rollback, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_boep::save_states, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_boep::load_states, m)?)?;
    m.add_class::<crate::py_boep::PyStepGuard>()?;
    m.add_class::<crate::py_boep::PyArena>()?;
    m.add_class::<crate::py_boep::PyPending>()?;
    Ok(())
}

/// Canonical unified-IR neural training module (`autotune::train` -> `bayesop`
/// IR; distinct from legacy Metal-resident `rust/crates/fbt` exposed via
/// `bx.ResidentModel`).
#[pymodule(gil_used = false)]
#[pyo3(name = "train")]
pub fn pymodule_train(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_train(m)
}

/// Legacy compatibility alias for [`pymodule_train`] (`bx.train`).
#[pymodule(gil_used = false)]
#[pyo3(name = "fbt")]
pub fn pymodule_fbt(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_train(m)
}

/// Optimizer module
#[pymodule(gil_used = false)]
#[pyo3(name = "optimizer")]
pub fn pymodule_optimizer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<crate::py_device::PyDevice>()?;
    m.add_class::<crate::py_optimizer::PyBayesOptimizer>()?;
    m.add_class::<crate::py_optimizer::PyDenseLinear>()?;
    m.add_class::<crate::py_regions::PyMultiTrustRegion>()?;
    m.add_class::<crate::py_optimizer::PyTelemetry>()?;
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        m.add_class::<crate::py_metal::PyMetalWeights>()?;
        m.add_class::<crate::py_metal::PyBlock>()?;
        m.add_class::<crate::py_metal::PyRegion>()?;
        m.add_class::<crate::py_metal::PyProposal>()?;
        m.add_class::<crate::py_portfolio::PyPortfolio>()?;
        m.add_class::<crate::py_portfolio::PyTrial>()?;
    }
    m.add_function(wrap_pyfunction!(crate::py_optimizer::create_py, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_optimizer::bind_regions, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_optimizer::dense_apply, m)?)?;
    m.add_function(wrap_pyfunction!(crate::py_optimizer::dense_dist2, m)?)?;
    Ok(())
}
