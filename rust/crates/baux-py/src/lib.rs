//! Python bindings for ENN core algorithms using PyO3.

#![allow(
    clippy::pedantic,
    clippy::nursery,
    clippy::cargo,
    clippy::useless_conversion
)]

use pyo3::prelude::*;
use pyo3::wrap_pymodule;

pub mod adapter;
#[cfg_attr(
    not(all(target_os = "linux", target_arch = "x86_64", feature = "cuda")),
    allow(dead_code)
)]
mod dlpack;
pub mod link_rpath;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
pub mod py_cuda;
pub mod py_device;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod py_fbt;
pub mod py_fit;
pub mod py_fitter;
pub mod py_hash;
pub mod py_hypervolume;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod py_metal;
pub mod py_model;
#[cfg(target_os = "macos")]
mod py_native;
pub mod py_optimizer;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod py_portfolio;
pub mod py_posterior;
mod py_program;
pub mod py_regions;
#[cfg(target_os = "macos")]
mod py_tvm;
pub mod py_util;

mod pymodule_wrappers;

pub use pymodule_wrappers::{
    pymodule_cuda, pymodule_experimental, pymodule_fit, pymodule_hash, pymodule_hypervolume,
    pymodule_model, pymodule_optimizer, pymodule_util,
};

/// Main module, packaged by Bazel as `baux.baux_rust`.
#[pymodule(gil_used = false)]
#[pyo3(name = "baux_rust")]
pub(crate) fn baux_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<py_program::PyProgram>()?;
    #[cfg(target_os = "macos")]
    {
        m.add_class::<py_native::PyNativeSession>()?;
        m.add_class::<py_native::PyNativeBuffer>()?;
        m.add_class::<py_native::PyNativePending>()?;
        m.add_class::<py_tvm::PyTvmSession>()?;
        m.add_class::<py_tvm::PyTvmBuffer>()?;
        m.add_class::<py_tvm::PyTvmPending>()?;
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    m.add_class::<py_fbt::PyResidentModel>()?;
    m.add_function(wrap_pyfunction!(py_util::capabilities, m)?)?;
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
    m.add_wrapped(wrap_pymodule!(pymodule_optimizer))?;
    Ok(())
}
