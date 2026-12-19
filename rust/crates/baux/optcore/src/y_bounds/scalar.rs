//! Scalar output-bound warps and validation.

use ndarray::Array2;

use crate::error::ENNError;

pub fn unbounded_bounds(metrics: usize) -> Array2<f64> {
    Array2::from_shape_fn((metrics, 2), |(_, j)| {
        if j == 0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }
    })
}

pub fn identity_bounds(bounds: &Array2<f64>) -> bool {
    bounds
        .rows()
        .into_iter()
        .all(|r| r[0] == f64::NEG_INFINITY && r[1] == f64::INFINITY)
}

pub fn validate_bounds(bounds: &Array2<f64>, metrics: usize) -> Result<(), ENNError> {
    if bounds.dim() != (metrics, 2) {
        return Err(ENNError::InvalidShape {
            expected: vec![metrics, 2],
            got: bounds.shape().to_vec(),
        });
    }
    for i in 0..metrics {
        let (a, b) = (bounds[[i, 0]], bounds[[i, 1]]);
        if a.is_nan() || b.is_nan() || (a.is_finite() && b.is_finite() && a >= b) {
            return Err(ENNError::InvalidParameter(format!(
                "invalid y_bounds row {i}: ({a}, {b})"
            )));
        }
        if (!a.is_finite() && a != f64::NEG_INFINITY) || (!b.is_finite() && b != f64::INFINITY) {
            return Err(ENNError::InvalidParameter(format!(
                "open y_bounds must use -inf/+inf at row {i}"
            )));
        }
    }
    Ok(())
}

#[inline(always)]
pub fn warp_scalar(y: f64, a: f64, b: f64) -> f64 {
    crate::baux::semantics::ybounds::warp_scalar(y, a, b)
}

#[inline(always)]
pub fn inv_scalar(z: f64, a: f64, b: f64) -> f64 {
    crate::baux::semantics::ybounds::inv_scalar(z, a, b)
}

#[inline(always)]
pub fn jac_inv(z: f64, a: f64, b: f64) -> f64 {
    crate::baux::semantics::ybounds::jac_inv(z, a, b)
}

#[inline(always)]
pub fn warp_var(y: f64, yvar: f64, a: f64, b: f64) -> f64 {
    crate::baux::semantics::ybounds::warp_var(y, yvar, a, b).unwrap_or(f64::NAN)
}

#[inline(always)]
pub fn inv_var(z: f64, zvar: f64, a: f64, b: f64) -> f64 {
    crate::baux::semantics::ybounds::natural_var(z, zvar, a, b)
}

#[inline(always)]
pub fn project_mu(mu: f64, a: f64, b: f64) -> f64 {
    crate::baux::semantics::ybounds::project_mu(mu, a, b)
}
