//! Fast RAASP: binomial perturbation count and uniform trust-region draws.

use ndarray::{Array1, Array2, ArrayView1, ArrayViewMut1};

use crate::error::ENNError;
use crate::hash::Prng;
use crate::proposal_distribution::CoordSystem;

fn binomial(mut rng: Prng, n: usize, probability: f64) -> (usize, Prng) {
    let mut count = 0usize;
    for _ in 0..n {
        let (next, u) = rng.next_f64();
        rng = next;
        if u < probability {
            count += 1;
        }
    }
    (count, rng)
}

fn choose(mut rng: Prng, n: usize, count: usize) -> (Vec<usize>, Prng) {
    let mut indices: Vec<usize> = (0..n).collect();
    for index in 0..count {
        let (next, offset) = rng.range_usize(0, n - index);
        rng = next;
        let selected = index + offset;
        indices.swap(index, selected);
    }
    indices.truncate(count);
    (indices, rng)
}

pub fn generate(
    center: &ArrayView1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    candidates: usize,
    mut rng: Prng,
    perturbations: usize,
) -> Result<(Array2<f64>, Prng), ENNError> {
    let dimensions = center.len();
    if dimensions == 0 || candidates == 0 {
        return Ok((Array2::zeros((candidates, dimensions)), rng));
    }
    let probability = (perturbations as f64 / dimensions as f64).min(1.0);
    let mut result = Array2::zeros((candidates, dimensions));
    for row in 0..candidates {
        for column in 0..dimensions {
            result[[row, column]] = center[column];
        }
        let (raw_count, next) = binomial(rng, dimensions, probability);
        let count = raw_count.max(1);
        let (cols, next) = choose(next, dimensions, count);
        rng = next;
        for column in cols {
            let (next, unit) = rng.next_f64();
            rng = next;
            result[[row, column]] = lower[column] + (upper[column] - lower[column]) * unit;
        }
    }
    Ok((result, rng))
}

pub fn build_units(num_dim: usize, tied_dims: &[Vec<usize>]) -> Result<Vec<Vec<usize>>, ENNError> {
    crate::metric_weights::validate_tied(tied_dims, num_dim)?;
    let mut seen = vec![false; num_dim];
    let mut units = Vec::new();
    for group in tied_dims {
        if !group.is_empty() {
            for &d in group {
                seen[d] = true;
            }
            units.push(group.clone());
        }
    }
    for (d, &covered) in seen.iter().enumerate() {
        if !covered {
            units.push(vec![d]);
        }
    }
    Ok(units)
}

pub fn select_units(
    num_units: usize,
    raasp: bool,
    masked_sobol: bool,
    num_pert: usize,
    rng: Prng,
) -> Result<(Vec<usize>, Prng), ENNError> {
    if num_units == 0 {
        return Ok((Vec::new(), rng));
    }
    if raasp {
        let k = num_pert.max(1).min(num_units);
        return Ok(choose(rng, num_units, k));
    }
    if masked_sobol {
        let prob = (num_pert as f64 / num_units as f64).min(1.0);
        let (rng, raw_k) = rng
            .count_bernoulli(num_units, prob)
            .map_err(ENNError::InvalidParameter)?;
        let k = raw_k.max(1);
        return Ok(choose(rng, num_units, k));
    }
    Ok(((0..num_units).collect(), rng))
}

fn draw_normal(sobol_val: Option<f64>, rng: Prng) -> (f64, Prng) {
    if let Some(u) = sobol_val {
        (crate::ndtri::ndtri(u.clamp(1e-12, 1.0 - 1e-12)), rng)
    } else {
        let (rng, val) = rng.standard_normal();
        (val, rng)
    }
}

fn clamp_box(val: f64, lo: f64, hi: f64) -> f64 {
    if hi > lo { val.clamp(lo, hi) } else { lo }
}

fn origin_slice(
    row: &mut [f64],
    x_center: &[f64],
    lower: &[f64],
    upper: &[f64],
    dims: &[usize],
    z: &[f64],
) -> bool {
    let center_shift: Vec<f64> = dims.iter().map(|&d| x_center[d] - 0.5).collect();
    let r0 = center_shift.iter().map(|v| v * v).sum::<f64>().sqrt();
    if r0 <= 1e-12 {
        return false;
    }
    let raw_step: Vec<f64> = dims
        .iter()
        .zip(z.iter())
        .map(|(&d, &u)| 0.5 * (upper[d] - lower[d]) * u)
        .collect();
    let dot: f64 = raw_step
        .iter()
        .zip(center_shift.iter())
        .map(|(a, b)| a * b)
        .sum();
    let proj_scale = dot / (r0 * r0);
    let mut tangent: Vec<f64> = raw_step
        .iter()
        .zip(center_shift.iter())
        .map(|(s, c)| s - proj_scale * c)
        .collect();
    if tangent.iter().map(|v| v * v).sum::<f64>().sqrt() <= 1e-12 {
        tangent = raw_step;
    }
    let displaced: Vec<f64> = center_shift
        .iter()
        .zip(tangent.iter())
        .map(|(c, t)| c + t)
        .collect();
    let d_norm = displaced.iter().map(|v| v * v).sum::<f64>().sqrt();
    let scale = if d_norm > 1e-12 { r0 / d_norm } else { 1.0 };
    for (&d, &disp) in dims.iter().zip(displaced.iter()) {
        row[d] = clamp_box(0.5 + disp * scale, lower[d], upper[d]);
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub fn perturb_slice(
    row: &mut [f64],
    x_center: &[f64],
    lower: &[f64],
    upper: &[f64],
    dims: &[usize],
    coord_system: CoordSystem,
    sobol_val: impl Fn(usize) -> Option<f64>,
    mut rng: Prng,
) -> Prng {
    if dims.is_empty() {
        return rng;
    }
    if coord_system == CoordSystem::Cartesian {
        for &d in dims {
            let u = match sobol_val(d) {
                Some(v) => v,
                None => {
                    let (next, v) = rng.next_f64();
                    rng = next;
                    v
                }
            };
            row[d] = clamp_box(lower[d] + u * (upper[d] - lower[d]), lower[d], upper[d]);
        }
        return rng;
    }
    let mut z = Vec::with_capacity(dims.len());
    for &d in dims {
        let (v, next) = draw_normal(sobol_val(d), rng);
        rng = next;
        z.push(v);
    }
    let norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for v in &mut z {
            *v /= norm;
        }
    } else {
        z[0] = 1.0;
    }
    if coord_system == CoordSystem::OriginSphere
        && origin_slice(row, x_center, lower, upper, dims, &z)
    {
        return rng;
    }
    let radial = if coord_system == CoordSystem::Polar {
        let (next, v) = rng.next_f64();
        rng = next;
        v
    } else {
        1.0
    };
    for (&d, &u) in dims.iter().zip(z.iter()) {
        let half = 0.5 * (upper[d] - lower[d]);
        row[d] = clamp_box(x_center[d] + radial * half * u, lower[d], upper[d]);
    }
    rng
}

#[allow(clippy::too_many_arguments)]
pub fn perturb_group(
    row: &mut ArrayViewMut1<f64>,
    x_center: &ArrayView1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    dims: &[usize],
    coord_system: CoordSystem,
    sobol_row: Option<&[f64]>,
    rng: Prng,
) -> Prng {
    if let (Some(r_s), Some(c_s), Some(lo_s), Some(hi_s)) = (
        row.as_slice_mut(),
        x_center.as_slice(),
        lower.as_slice(),
        upper.as_slice(),
    ) {
        return perturb_slice(
            r_s,
            c_s,
            lo_s,
            hi_s,
            dims,
            coord_system,
            |d| sobol_row.map(|s| s[d]),
            rng,
        );
    }
    let mut tmp = row.to_vec();
    let c_vec = x_center.to_vec();
    let lo_vec = lower.to_vec();
    let hi_vec = upper.to_vec();
    let next = perturb_slice(
        &mut tmp,
        &c_vec,
        &lo_vec,
        &hi_vec,
        dims,
        coord_system,
        |d| sobol_row.map(|s| s[d]),
        rng,
    );
    for (dst, src) in row.iter_mut().zip(tmp) {
        *dst = src;
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn fixed_trace() {
        let rng = Prng::from_seed(11);
        let (values, _) = generate(
            &array![0.5, 0.5, 0.5].view(),
            &array![0.0, 0.0, 0.0],
            &array![1.0, 1.0, 1.0],
            2,
            rng,
            1,
        )
        .unwrap();
        assert_eq!(values.shape(), &[2, 3]);
        assert_eq!(values.iter().filter(|value| **value != 0.5).count(), 2);
    }
}
