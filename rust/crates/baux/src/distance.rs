//! Pure pairwise squared-L2 distance kernels and local-scale descriptors.

use std::sync::Arc;

use baux::semantics::neighbor::simd::{simd_l2, simd_scaled};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

/// Cached per-point local scale factors `(scales, local_k, s_min, s_max)`.
pub type ScaleInfo = (Arc<[f64]>, usize, f64, f64);

pub fn squared_l2(
    x: ArrayView1<f64>,
    y: ArrayView1<f64>,
    scale_x: bool,
    x_scale: ArrayView1<f64>,
) -> f64 {
    if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_slice()) {
        if !scale_x {
            return simd_l2(xs, ys);
        }
        if let Some(ss) = x_scale.as_slice() {
            return simd_scaled(xs, ys, ss);
        }
    }
    let mut acc = 0.0;
    if scale_x {
        for i in 0..x.len() {
            let sc = x_scale[i];
            let d = x[i] / sc - y[i] / sc;
            acc += d * d;
        }
    } else {
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let d = xi - yi;
            acc += d * d;
        }
    }
    acc.max(0.0)
}

pub fn distance_matrix(
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    scale: bool,
    x_scale: &ArrayView1<f64>,
) -> Array2<f64> {
    let (x_s, y_s) = if scale {
        (
            x / &x_scale.view().insert_axis(Axis(0)),
            y / &x_scale.view().insert_axis(Axis(0)),
        )
    } else {
        (x.to_owned(), y.to_owned())
    };
    let xx: Array1<f64> = x_s.map_axis(Axis(1), |r| r.dot(&r));
    let yy: Array1<f64> = y_s.map_axis(Axis(1), |r| r.dot(&r));
    let xy = x_s.dot(&y_s.t());
    let d2 = xx.view().insert_axis(Axis(1)).to_owned() + yy.view().insert_axis(Axis(0)).to_owned()
        - 2.0 * xy;
    d2.mapv(|v| v.max(0.0))
}
