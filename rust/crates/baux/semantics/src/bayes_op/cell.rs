//! Conditional quantile-cell Bayesian slope and 2D gate inversion
//! (`BayesOp.cell_id`, `cell_err`, `cell_unblind`, `cell_gen`).

use alloc::vec;
use alloc::vec::Vec;

fn quantile_bins(values: &[f64], cells: usize) -> Vec<usize> {
    let t = values.len();
    if t == 0 {
        return Vec::new();
    }
    let k = cells.max(1).min(t);
    let mut order: Vec<usize> = (0..t).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut bins = vec![0usize; t];
    for (rank, &idx) in order.iter().enumerate() {
        bins[idx] = (rank * k) / t;
    }
    bins
}

/// Conditional quantile-cell Bayesian slope inversion for any 1-D black-box
/// nonlinearity `z_t = phi(a_t)` (`BayesOp.cell_gen`). Zero derivatives, zero
/// finite differences, zero extra forward evaluations.
#[must_use]
pub fn cell_slope1d(a: &[f64], z: &[f64], cells: usize, ridge: f64) -> Vec<f64> {
    let t = a.len().min(z.len());
    if t == 0 {
        return Vec::new();
    }
    let k = cells.max(1).min(t);
    let bins = quantile_bins(&a[..t], k);
    let (mean_a, mean_z) = cell_means1d(&bins, &a[..t], &z[..t], k);
    let mut v_aa = vec![0.0; k];
    let mut v_az = vec![0.0; k];
    for i in 0..t {
        let c = bins[i];
        let da = a[i] - mean_a[c];
        v_aa[c] += da * da;
        v_az[c] += da * (z[i] - mean_z[c]);
    }
    let beta: Vec<f64> = (0..k)
        .map(|c| {
            let den = v_aa[c] + ridge;
            if den > 1.0e-30 { v_az[c] / den } else { 0.0 }
        })
        .collect();
    bins.into_iter().map(|c| beta[c]).collect()
}

fn cell_means1d(bins: &[usize], a: &[f64], z: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut cnt = vec![0usize; k];
    let mut sum_a = vec![0.0; k];
    let mut sum_z = vec![0.0; k];
    for i in 0..bins.len() {
        let c = bins[i];
        cnt[c] += 1;
        sum_a[c] += a[i];
        sum_z[c] += z[i];
    }
    for c in 0..k {
        if cnt[c] > 0 {
            let inv = 1.0 / (cnt[c] as f64);
            sum_a[c] *= inv;
            sum_z[c] *= inv;
        }
    }
    (sum_a, sum_z)
}

struct GateMoments {
    v_aa: Vec<f64>,
    v_ab: Vec<f64>,
    v_bb: Vec<f64>,
    v_az: Vec<f64>,
    v_bz: Vec<f64>,
}

fn gate_moments(cells: &[usize], a: &[f64], b: &[f64], z: &[f64], num: usize) -> GateMoments {
    let mut cnt = vec![0usize; num];
    let mut ma = vec![0.0; num];
    let mut mb = vec![0.0; num];
    let mut mz = vec![0.0; num];
    for i in 0..cells.len() {
        let c = cells[i];
        cnt[c] += 1;
        ma[c] += a[i];
        mb[c] += b[i];
        mz[c] += z[i];
    }
    for c in 0..num {
        if cnt[c] > 0 {
            let inv = 1.0 / (cnt[c] as f64);
            ma[c] *= inv;
            mb[c] *= inv;
            mz[c] *= inv;
        }
    }
    let mut out = GateMoments {
        v_aa: vec![0.0; num],
        v_ab: vec![0.0; num],
        v_bb: vec![0.0; num],
        v_az: vec![0.0; num],
        v_bz: vec![0.0; num],
    };
    for i in 0..cells.len() {
        let c = cells[i];
        let da = a[i] - ma[c];
        let db = b[i] - mb[c];
        let dz = z[i] - mz[c];
        out.v_aa[c] += da * da;
        out.v_ab[c] += da * db;
        out.v_bb[c] += db * db;
        out.v_az[c] += da * dz;
        out.v_bz[c] += db * dz;
    }
    out
}

/// Conditional `K x K` quantile-cell Bayesian inversion for any 2-input
/// black-box gate `z_t = psi(a_t, b_t)` (`BayesOp.cell_id`, `cell_err`,
/// `cell_unblind`). Eliminates `ForwardLimits.gate_blind` on symmetric SwiGLU
/// and bilinear gates with zero derivatives and zero finite differences.
#[must_use]
pub fn cell_gate2d(
    a: &[f64],
    b: &[f64],
    z: &[f64],
    cells: usize,
    ridge: f64,
) -> (Vec<f64>, Vec<f64>) {
    let t = a.len().min(b.len()).min(z.len());
    if t == 0 {
        return (Vec::new(), Vec::new());
    }
    let k = cells.max(1).min(t);
    let bin_a = quantile_bins(&a[..t], k);
    let bin_b = quantile_bins(&b[..t], k);
    let cell_ids: Vec<usize> = (0..t).map(|i| bin_a[i] * k + bin_b[i]).collect();
    let num = k * k;
    let m = gate_moments(&cell_ids, &a[..t], &b[..t], &z[..t], num);
    let mut beta_a = vec![0.0; num];
    let mut beta_b = vec![0.0; num];
    for c in 0..num {
        let a11 = m.v_aa[c] + ridge;
        let a12 = m.v_ab[c];
        let a22 = m.v_bb[c] + ridge;
        let det = a11 * a22 - a12 * a12;
        if det > 1.0e-30 {
            beta_a[c] = (a22 * m.v_az[c] - a12 * m.v_bz[c]) / det;
            beta_b[c] = (-a12 * m.v_az[c] + a11 * m.v_bz[c]) / det;
        }
    }
    let sa = cell_ids.iter().map(|&c| beta_a[c]).collect();
    let sb = cell_ids.iter().map(|&c| beta_b[c]).collect();
    (sa, sb)
}
