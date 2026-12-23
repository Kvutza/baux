//! Parameter fitting Python bindings.
#![allow(clippy::too_many_arguments)]

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::py_model::PyENN;

/// Python wrapper for subsample_loglik
#[pyfunction(name = "subsample_loglik")]
#[pyo3(signature = (
    model, x, y, k_values, epistemic_scales, aleatoric_scales, p,
    seed=None, y_std=None
))]
pub fn subsample_py(
    model: PyRef<'_, PyENN>,
    x: PyReadonlyArray2<f64>,
    y: PyReadonlyArray2<f64>,
    k_values: Vec<i32>,
    epistemic_scales: Vec<f64>,
    aleatoric_scales: Vec<f64>,
    p: usize,
    seed: Option<u64>,
    y_std: Option<PyReadonlyArray1<f64>>,
) -> PyResult<Vec<f64>> {
    let rng = baux::prng(baux::resolve_seed(seed));

    let paramss = fit_params(&k_values, &epistemic_scales, &aleatoric_scales)?;
    let y_std_arr = y_std.as_ref().map(|v| v.as_array());
    baux::subsample_loglik(
        &model.as_super().inner,
        &x.as_array(),
        &y.as_array(),
        &paramss,
        p,
        rng,
        y_std_arr.as_ref(),
    )
    .map(|(scores, _)| scores)
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Identity-based likelihood for subsets or reordered training rows.
#[pyfunction(name = "row_loglik")]
#[pyo3(signature = (
    model, rows, k_values, epistemic_scales, aleatoric_scales, p,
    seed=None, y_std=None
))]
pub fn rows_py(
    model: PyRef<'_, PyENN>,
    rows: Vec<usize>,
    k_values: Vec<i32>,
    epistemic_scales: Vec<f64>,
    aleatoric_scales: Vec<f64>,
    p: usize,
    seed: Option<u64>,
    y_std: Option<PyReadonlyArray1<f64>>,
) -> PyResult<Vec<f64>> {
    let rng = baux::prng(baux::resolve_seed(seed));
    let paramss = fit_params(&k_values, &epistemic_scales, &aleatoric_scales)?;
    let y_std_arr = y_std.as_ref().map(|v| v.as_array());
    baux::row_loglik(
        &model.as_super().inner,
        &rows,
        &paramss,
        p,
        rng,
        y_std_arr.as_ref(),
    )
    .map(|(scores, _)| scores)
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn fit_params(
    k_values: &[i32],
    epistemic_scales: &[f64],
    aleatoric_scales: &[f64],
) -> PyResult<Vec<baux::ENNParams>> {
    let n_params = k_values.len();
    if epistemic_scales.len() != n_params || aleatoric_scales.len() != n_params {
        return Err(PyValueError::new_err(
            "k_values, epistemic_scales, and aleatoric_scales must have same length",
        ));
    }

    let mut paramss = Vec::with_capacity(n_params);
    for i in 0..n_params {
        let params = baux::ENNParams::new(k_values[i], epistemic_scales[i], aleatoric_scales[i])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        paramss.push(params);
    }

    Ok(paramss)
}
