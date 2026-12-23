//! Python bindings for ENN core algorithms using PyO3.

#![allow(clippy::useless_conversion)]

use pyo3::prelude::*;
use pyo3::wrap_pymodule;

pub mod adapter;
mod dlpack;
pub mod link_rpath;
pub mod py_boep;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
pub mod py_cuda;
pub mod py_device;
pub mod py_dosa;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod py_fbt;
pub mod py_fit;
pub mod py_fitter;
pub mod py_hash;
pub mod py_hypervolume;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod py_metal;
pub mod py_model;
pub mod py_ops;
pub mod py_optimizer;
#[cfg(target_os = "macos")]
mod py_portable;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod py_portfolio;
pub mod py_posterior;
mod py_program;
pub mod py_regions;
#[cfg(target_os = "macos")]
mod py_tvm;

mod py_modules;

pub use py_modules::{
    pymodule_cuda, pymodule_experimental, pymodule_fbt, pymodule_fit, pymodule_hash,
    pymodule_hypervolume, pymodule_model, pymodule_optimizer, pymodule_train, pymodule_util,
};

/// Main module, packaged by Bazel as `baux.bx`.
#[pymodule(gil_used = false)]
#[pyo3(name = "bx")]
pub(crate) fn bx(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<py_program::PyProgram>()?;
    #[cfg(target_os = "macos")]
    {
        m.add_class::<py_portable::PyNativeSession>()?;
        m.add_class::<py_portable::PyNativeBuffer>()?;
        m.add_class::<py_portable::PyNativePending>()?;
        m.add_class::<py_tvm::PyTvmSession>()?;
        m.add_class::<py_tvm::PyTvmBuffer>()?;
        m.add_class::<py_tvm::PyTvmPending>()?;
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    m.add_class::<py_fbt::PyMetalModel>()?;
    m.add_function(wrap_pyfunction!(py_ops::capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(py_dosa::py_dosa, m)?)?;
    m.add_function(wrap_pyfunction!(py_hash::verify_lock, m)?)?;
    m.add_function(wrap_pyfunction!(py_hash::py_blake3hex, m)?)?;
    m.add_function(wrap_pyfunction!(py_hash::py_blake3file, m)?)?;
    m.add_function(wrap_pyfunction!(py_fitter::fit_model, m)?)?;
    m.add_class::<py_hash::PyKey>()?;
    m.add_class::<py_device::PyDevice>()?;
    m.add_class::<py_regions::PyMultiTrustRegion>()?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    m.add_wrapped(wrap_pymodule!(pymodule_cuda))?;
    m.add_wrapped(wrap_pymodule!(pymodule_hypervolume))?;
    m.add_wrapped(wrap_pymodule!(pymodule_hash))?;
    m.add_wrapped(wrap_pymodule!(pymodule_util))?;
    m.add_wrapped(wrap_pymodule!(pymodule_model))?;
    m.add_wrapped(wrap_pymodule!(pymodule_fit))?;
    m.add_wrapped(wrap_pymodule!(pymodule_experimental))?;
    m.add_wrapped(wrap_pymodule!(pymodule_train))?;
    m.add_wrapped(wrap_pymodule!(pymodule_fbt))?;
    m.add_wrapped(wrap_pymodule!(pymodule_optimizer))?;
    Ok(())
}
