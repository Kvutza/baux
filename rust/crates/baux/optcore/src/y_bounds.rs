//! Optional per-metric output bounds for baux.

use ndarray::{Array2, Array3, ArrayView2};

use crate::error::ENNError;

mod scalar;
pub use scalar::{
    identity_bounds, inv_scalar, inv_var, jac_inv, project_mu, unbounded_bounds, validate_bounds,
    warp_scalar, warp_var,
};

/// Per-metric invertible output-space transformation between natural `y` and
/// unconstrained `z`.
pub trait OutputTransform: Send + Sync {
    fn metrics(&self) -> usize;
    fn is_identity(&self) -> bool;
    fn warp_val(&self, metric: usize, y: f64) -> Result<f64, ENNError>;
    fn inv_val(&self, metric: usize, z: f64) -> f64;
    fn jac_val(&self, metric: usize, z: f64) -> f64;
    fn project_val(&self, metric: usize, y: f64) -> f64;
}

impl OutputTransform for Array2<f64> {
    fn metrics(&self) -> usize {
        self.nrows()
    }

    fn is_identity(&self) -> bool {
        identity_bounds(self)
    }

    fn warp_val(&self, metric: usize, y: f64) -> Result<f64, ENNError> {
        let (a, b) = (self[[metric, 0]], self[[metric, 1]]);
        if !y.is_finite() || (a.is_finite() && y <= a) || (b.is_finite() && y >= b) {
            return Err(ENNError::InvalidParameter(format!(
                "y[:,{metric}] is outside its open bounds"
            )));
        }
        Ok(warp_scalar(y, a, b))
    }

    fn inv_val(&self, metric: usize, z: f64) -> f64 {
        inv_scalar(z, self[[metric, 0]], self[[metric, 1]])
    }

    fn jac_val(&self, metric: usize, z: f64) -> f64 {
        jac_inv(z, self[[metric, 0]], self[[metric, 1]])
    }

    fn project_val(&self, metric: usize, y: f64) -> f64 {
        project_mu(y, self[[metric, 0]], self[[metric, 1]])
    }
}

impl<T: OutputTransform + ?Sized> OutputTransform for std::sync::Arc<T> {
    fn metrics(&self) -> usize {
        (**self).metrics()
    }

    fn is_identity(&self) -> bool {
        (**self).is_identity()
    }

    fn warp_val(&self, metric: usize, y: f64) -> Result<f64, ENNError> {
        (**self).warp_val(metric, y)
    }

    fn inv_val(&self, metric: usize, z: f64) -> f64 {
        (**self).inv_val(metric, z)
    }

    fn jac_val(&self, metric: usize, z: f64) -> f64 {
        (**self).jac_val(metric, z)
    }

    fn project_val(&self, metric: usize, y: f64) -> f64 {
        (**self).project_val(metric, y)
    }
}

pub fn warp_y(y: ArrayView2<f64>, bounds: &Array2<f64>) -> Result<Array2<f64>, ENNError> {
    validate_bounds(bounds, y.ncols())?;
    let mut out = Array2::zeros(y.raw_dim());
    for ((i, j), value) in y.indexed_iter() {
        let (a, b) = (bounds[[j, 0]], bounds[[j, 1]]);
        if !value.is_finite() || (a.is_finite() && *value <= a) || (b.is_finite() && *value >= b) {
            return Err(ENNError::InvalidParameter(format!(
                "y[{i},{j}] is outside its open bounds"
            )));
        }
        out[[i, j]] = warp_scalar(*value, a, b);
    }
    Ok(out)
}

pub fn inv_y(z: ArrayView2<f64>, bounds: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn(z.raw_dim(), |(i, j)| {
        inv_scalar(z[[i, j]], bounds[[j, 0]], bounds[[j, 1]])
    })
}

pub fn warp_yvar(
    y: ArrayView2<f64>,
    yvar: ArrayView2<f64>,
    bounds: &Array2<f64>,
) -> Result<Array2<f64>, ENNError> {
    if y.raw_dim() != yvar.raw_dim() {
        return Err(ENNError::InvalidShape {
            expected: y.shape().to_vec(),
            got: yvar.shape().to_vec(),
        });
    }
    validate_bounds(bounds, y.ncols())?;
    let mut out = Array2::zeros(y.raw_dim());
    for ((i, j), value) in y.indexed_iter() {
        let v = warp_var(*value, yvar[[i, j]], bounds[[j, 0]], bounds[[j, 1]]);
        if !v.is_finite() {
            return Err(ENNError::InvalidParameter(format!(
                "warped yvar[{i},{j}] is not finite"
            )));
        }
        out[[i, j]] = v;
    }
    Ok(out)
}

pub fn naturalize_yvar(
    z: ArrayView2<f64>,
    zvar: ArrayView2<f64>,
    bounds: &Array2<f64>,
) -> Array2<f64> {
    Array2::from_shape_fn(z.raw_dim(), |(i, j)| {
        inv_var(z[[i, j]], zvar[[i, j]], bounds[[j, 0]], bounds[[j, 1]])
    })
}

fn bounds_value(bounds: &Array2<f64>) -> Result<crate::baux::artifact::json::Value, ENNError> {
    let rows: Vec<[Option<f64>; 2]> = bounds
        .rows()
        .into_iter()
        .map(|row| {
            [
                if row[0].is_finite() {
                    Some(row[0])
                } else {
                    None
                },
                if row[1].is_finite() {
                    Some(row[1])
                } else {
                    None
                },
            ]
        })
        .collect();
    crate::baux::artifact::json::to_value(&rows).map_err(|e| invalid(&e.to_string()))
}

fn invalid(message: &str) -> ENNError {
    ENNError::InvalidParameter(message.to_string())
}

pub fn patch_metadata(text: &str, bounds: &Array2<f64>) -> Result<String, ENNError> {
    let mut value: crate::baux::artifact::json::Value = crate::baux::artifact::json::from_str(text)
        .map_err(|_| invalid("malformed metadata.json"))?;
    let Some(map) = value.as_map_mut() else {
        return Err(invalid("malformed metadata.json"));
    };
    map.insert(String::from("y_bounds"), bounds_value(bounds)?);
    let bytes = crate::baux::artifact::json::to_vec(&value).map_err(|e| invalid(&e.to_string()))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub fn parse_metadata(text: &str, metrics: usize) -> Result<Option<Array2<f64>>, ENNError> {
    let value: crate::baux::artifact::json::Value = crate::baux::artifact::json::from_str(text)
        .map_err(|_| invalid("malformed y_bounds metadata"))?;
    let Some(field) = value.get("y_bounds") else {
        return Ok(None);
    };
    let Some(rows) = field.as_seq() else {
        return Err(invalid("malformed y_bounds metadata"));
    };
    if rows.len() != metrics {
        return Err(invalid("persisted y_bounds shape mismatch"));
    }
    fn num(value: &crate::baux::artifact::json::Value, null: f64) -> Result<f64, ENNError> {
        if value.is_null() {
            return Ok(null);
        }
        value
            .as_f64()
            .ok_or_else(|| invalid("invalid y_bounds metadata"))
    }
    let mut bounds = Array2::zeros((metrics, 2));
    for (i, row) in rows.iter().enumerate() {
        let Some(pair) = row.as_seq().filter(|p| p.len() == 2) else {
            return Err(invalid("invalid y_bounds metadata"));
        };
        bounds[[i, 0]] = num(&pair[0], f64::NEG_INFINITY)?;
        bounds[[i, 1]] = num(&pair[1], f64::INFINITY)?;
    }
    validate_bounds(&bounds, metrics)?;
    Ok(Some(bounds))
}

pub fn naturalize(
    mu: &mut Array2<f64>,
    se: &mut Array2<f64>,
    se_epi: &mut Array2<f64>,
    se_ale: &mut Array2<f64>,
    bounds: &Array2<f64>,
) {
    if identity_bounds(bounds) {
        return;
    }
    for ((i, j), value) in mu.indexed_iter_mut() {
        let (m, s, e, a) = crate::baux::semantics::ybounds::natural_point(
            *value,
            se[[i, j]],
            se_epi[[i, j]],
            se_ale[[i, j]],
            bounds[[j, 0]],
            bounds[[j, 1]],
        );
        *value = m;
        se[[i, j]] = s;
        se_epi[[i, j]] = e;
        se_ale[[i, j]] = a;
    }
}

pub fn naturalize_batch(
    mu: &mut Array3<f64>,
    se: &mut Array3<f64>,
    se_epi: &mut Array3<f64>,
    se_ale: &mut Array3<f64>,
    bounds: &Array2<f64>,
) {
    if identity_bounds(bounds) {
        return;
    }
    for ((p, i, j), value) in mu.indexed_iter_mut() {
        let (m, s, e, a) = crate::baux::semantics::ybounds::natural_point(
            *value,
            se[[p, i, j]],
            se_epi[[p, i, j]],
            se_ale[[p, i, j]],
            bounds[[j, 0]],
            bounds[[j, 1]],
        );
        *value = m;
        se[[p, i, j]] = s;
        se_epi[[p, i, j]] = e;
        se_ale[[p, i, j]] = a;
    }
}

pub fn inverse_draws(draws: &mut Array3<f64>, bounds: &Array2<f64>) {
    if identity_bounds(bounds) {
        return;
    }
    let metrics = draws.shape()[2];
    assert_eq!(metrics, bounds.nrows());
    for ((_, _, j), value) in draws.indexed_iter_mut() {
        *value = inv_scalar(*value, bounds[[j, 0]], bounds[[j, 1]]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn bounded_trip2() {
        let bounds = array![[0.0, 1.0], [0.0, f64::INFINITY]];
        let y = array![[0.25, 2.0], [0.75, 5.0]];
        let z = warp_y(y.view(), &bounds).unwrap();
        let restored = inv_y(z.view(), &bounds);
        assert!((restored - y).iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn rejects_interval() {
        let bounds = array![[0.0, 1.0]];
        assert!(warp_y(array![[0.0]].view(), &bounds).is_err());
        assert!(warp_y(array![[1.0]].view(), &bounds).is_err());
    }
}
