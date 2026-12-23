//! Small FP64 parity oracle. Never used to update model weights.
use super::{MEQ_FLOOR, POLAR, Shape, Step};

pub fn half(bits: u16) -> f64 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = (bits >> 10) & 31;
    let mantissa = bits & 1023;
    if exponent == 0 {
        sign * f64::from(mantissa) * 2.0f64.powi(-24)
    } else if exponent == 31 {
        if mantissa == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * f64::from(1024 + mantissa) * 2.0f64.powi(i32::from(exponent) - 25)
    }
}

pub fn fixture(shape: Shape, round: usize) -> Vec<f32> {
    let size = shape.rows as usize * shape.cols as usize;
    (0..shape.elements())
        .map(|i| {
            // An exactly zero bank checks isolation from the other bank's norm.
            if i / size == 0 {
                return 0.0;
            }
            let mut v = (i as u64).wrapping_add((round as u64 + 1) << 32);
            v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((v >> 40) as f32 / 16777216.0 - 0.5) * 0.125
        })
        .collect()
}

/// `fixture` with banks after the first scaled along the longer-axis index, so
/// row/column RMS differ and MeqMuon equilibration is exercised.
pub fn skewed(shape: Shape, round: usize) -> Vec<f32> {
    let mut out = fixture(shape, round);
    let (rows, cols) = (shape.rows as usize, shape.cols as usize);
    for (i, v) in out.iter_mut().enumerate().skip(rows * cols) {
        let (r, c) = (i / cols % rows, i % cols);
        *v *= 1.0 + (if rows >= cols { r } else { c }) as f32 * 0.25;
    }
    out
}

fn product(a: &[f64], b: &[f64], m: usize, n: usize, k: usize, transpose: bool) -> Vec<f64> {
    let mut output = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            for t in 0..k {
                output[i * n + j] +=
                    a[i * k + t] * b[if transpose { j * k + t } else { t * n + j }];
            }
        }
    }
    output
}

fn polar_orth(x: &mut [f64], m: usize, n: usize, eps: f64) {
    let norm = (1.01 * x.iter().map(|v| v * v).sum::<f64>().sqrt()).max(eps);
    for value in x.iter_mut() {
        *value /= norm;
    }
    for c in POLAR {
        let a = product(x, x, m, m, n, true);
        let square = product(&a, &a, m, m, m, false);
        let b = a
            .iter()
            .zip(square)
            .map(|(a, square)| f64::from(c.b) * a + f64::from(c.c) * square)
            .collect::<Vec<_>>();
        let bx = product(&b, x, m, n, m, false);
        for (x, bx) in x.iter_mut().zip(bx) {
            *x = f64::from(c.a) * *x + bx;
        }
    }
}

pub fn muon(shape: Shape, master: &mut [f64], momentum: &mut [f64], gradient: &[f32], step: Step) {
    let size = shape.rows as usize * shape.cols as usize;
    let wide = shape.wide();
    let (m, n) = (wide.rows as usize, wide.cols as usize);
    let beta = f64::from(step.momentum);
    for batch in 0..shape.batch as usize {
        let mut x = vec![0.0; size];
        for (j, value) in x.iter_mut().enumerate() {
            let source = if shape.rows > shape.cols {
                (j % n) * m + j / n
            } else {
                j
            };
            let i = batch * size + source;
            let g = f64::from(gradient[i]);
            momentum[i] = beta * momentum[i] + (1.0 - beta) * g;
            *value = (1.0 - beta) * g + beta * momentum[i];
        }
        polar_orth(&mut x, m, n, f64::from(step.epsilon));
        let rate = f64::from(step.rate);
        let scale = 0.2 * (shape.rows.max(shape.cols) as f64).sqrt() * f64::from(step.scale);
        for j in 0..size {
            let source = if shape.rows > shape.cols {
                (j % m) * n + j / m
            } else {
                j
            };
            let i = batch * size + j;
            master[i] = (1.0 - rate * f64::from(step.decay)) * master[i] - rate * scale * x[source];
        }
    }
}

fn axis_cv(rms: &[f64]) -> f64 {
    let floor = f64::from(MEQ_FLOOR);
    let mut count = 0usize;
    let mut sum = 0.0;
    for &r in rms {
        if r > floor {
            count += 1;
            sum += r;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum / count as f64;
    let mut var = 0.0;
    for &r in rms {
        if r > floor {
            let d = r - mean;
            var += d * d;
        }
    }
    (var / count as f64).max(0.0).sqrt() / mean
}

fn meq_axes(x: &[f64], m: usize, n: usize, tall: bool) -> (Vec<f64>, Vec<f64>, f64, bool) {
    let row_rms: Vec<f64> = (0..m)
        .map(|r| {
            let sum: f64 = (0..n).map(|c| x[r * n + c] * x[r * n + c]).sum();
            (sum / n as f64).sqrt()
        })
        .collect();
    let col_rms: Vec<f64> = (0..n)
        .map(|c| {
            let sum: f64 = (0..m).map(|r| x[r * n + c] * x[r * n + c]).sum();
            (sum / m as f64).sqrt()
        })
        .collect();
    let frob = (n as f64 * row_rms.iter().map(|r| r * r).sum::<f64>()).sqrt();
    let gate = (2.0 * frob).min(1.0);
    let (cv_row, cv_col) = (axis_cv(&row_rms), axis_cv(&col_rms));
    let use_row = if tall {
        cv_row > cv_col
    } else {
        cv_row >= cv_col
    };
    (row_rms, col_rms, gate, use_row)
}

fn vs_precond(
    shape: Shape,
    batch: usize,
    momentum: &mut [f64],
    variance: &mut [f64],
    gradient: &[f32],
    step: Step,
) -> Vec<f64> {
    let size = shape.rows as usize * shape.cols as usize;
    let wide = shape.wide();
    let (m, n) = (wide.rows as usize, wide.cols as usize);
    let beta = f64::from(step.momentum);
    let one_m = 1.0 - beta;
    let inv_bias = 1.0 / f64::from(step.bias1);
    let eps = f64::from(step.epsilon);
    let mut x = vec![0.0; size];
    for (j, value) in x.iter_mut().enumerate() {
        let source = if shape.rows > shape.cols {
            (j % n) * m + j / n
        } else {
            j
        };
        let i = batch * size + source;
        let g = f64::from(gradient[i]);
        let delta = momentum[i] - g;
        momentum[i] = beta * momentum[i] + one_m * g;
        variance[i] = beta * variance[i] + beta * one_m * delta * delta;
        let m_tilde = g + (beta / one_m) * momentum[i] * inv_bias;
        *value = m_tilde / ((variance[i] * inv_bias).max(0.0).sqrt() + eps);
    }
    x
}

/// FP64 oracle for Variance-Adaptive Matrix-Equilibrated Muon (`Muon-VS`,
/// arXiv:2601.14603 Alg. 1 + `MeqMuon` adaptive post-NS equilibration,
/// arXiv:2609.35701 Alg. 1). `step` must already include `variance_step(t)`.
pub fn muon_vs(
    shape: Shape,
    master: &mut [f64],
    momentum: &mut [f64],
    variance: &mut [f64],
    gradient: &[f32],
    step: Step,
) {
    let size = shape.rows as usize * shape.cols as usize;
    let wide = shape.wide();
    let (m, n) = (wide.rows as usize, wide.cols as usize);
    let tall = shape.rows > shape.cols;
    let floor = f64::from(MEQ_FLOOR);
    let rate = f64::from(step.rate);
    let scale = 0.2 * f64::from(step.scale);
    let decay = 1.0 - rate * f64::from(step.decay);
    for batch in 0..shape.batch as usize {
        let mut x = vs_precond(shape, batch, momentum, variance, gradient, step);
        polar_orth(&mut x, m, n, f64::from(step.epsilon));
        let (row_rms, col_rms, gate, use_row) = meq_axes(&x, m, n, tall);
        for j in 0..size {
            let source = if tall { (j % m) * n + j / m } else { j };
            let rms = if use_row {
                row_rms[source / n]
            } else {
                col_rms[source % n]
            };
            let inv = if rms > floor { gate / rms } else { 0.0 };
            let i = batch * size + j;
            master[i] = decay * master[i] - rate * scale * (x[source] * inv);
        }
    }
}

/// FP64 oracle for `MeqMuon` two-sided normalization on non-hidden 2D
/// parameters stored in `[rows, cols]` (`[WIDTH, VOCAB]` for `readout`):
/// normalizes columns (token vectors) first, then rows (hidden features).
pub fn meq_matrix(
    rows: usize,
    cols: usize,
    master: &mut [f64],
    momentum: &mut [f64],
    gradient: &[f32],
    step: Step,
) {
    let beta = f64::from(step.momentum);
    let floor = f64::from(MEQ_FLOOR);
    for i in 0..rows * cols {
        momentum[i] = beta * momentum[i] + f64::from(gradient[i]);
    }
    let mut col_inv = vec![0.0; cols];
    for c in 0..cols {
        let mut sum = 0.0;
        for r in 0..rows {
            let v = momentum[r * cols + c];
            sum += v * v;
        }
        let rms = (sum / rows as f64).sqrt();
        col_inv[c] = if rms > floor { 1.0 / rms } else { 0.0 };
    }
    let mut row_inv = vec![0.0; rows];
    for r in 0..rows {
        let mut sum = 0.0;
        for c in 0..cols {
            let v = momentum[r * cols + c] * col_inv[c];
            sum += v * v;
        }
        let rms = (sum / cols as f64).sqrt();
        row_inv[r] = if rms > floor { 1.0 / rms } else { 0.0 };
    }
    let rate = f64::from(step.rate);
    let scale = 0.2 * f64::from(step.scale);
    let decay = 1.0 - rate * f64::from(step.decay);
    for (r, &ri) in row_inv.iter().enumerate().take(rows) {
        for (c, &ci) in col_inv.iter().enumerate().take(cols) {
            let idx = r * cols + c;
            let u = momentum[idx] * ci * ri;
            master[idx] = decay * master[idx] - rate * scale * u;
        }
    }
}

/// FP64 oracle for `MeqMuon` global-RMS normalization on 1D parameters.
pub fn meq_vector(master: &mut [f64], momentum: &mut [f64], gradient: &[f32], step: Step) {
    let beta = f64::from(step.momentum);
    let floor = f64::from(MEQ_FLOOR);
    let mut sum = 0.0;
    for i in 0..master.len() {
        let b = beta * momentum[i] + f64::from(gradient[i]);
        momentum[i] = b;
        sum += b * b;
    }
    let rms = (sum / master.len() as f64).sqrt();
    let inv = if rms > floor { 1.0 / rms } else { 0.0 };
    let rate = f64::from(step.rate);
    let scale = 0.2 * f64::from(step.scale);
    let decay = 1.0 - rate * f64::from(step.decay);
    for i in 0..master.len() {
        master[i] = decay * master[i] - rate * scale * (momentum[i] * inv);
    }
}

pub fn adam(
    master: &mut [f64],
    first: &mut [f64],
    second: &mut [f64],
    gradient: &[f32],
    step: Step,
) {
    for i in 0..master.len() {
        let g = f64::from(gradient[i]);
        first[i] = f64::from(step.momentum) * first[i] + (1.0 - f64::from(step.momentum)) * g;
        second[i] = f64::from(step.beta2) * second[i] + (1.0 - f64::from(step.beta2)) * g * g;
        let update = (first[i] / f64::from(step.bias1))
            / ((second[i] / f64::from(step.bias2)).sqrt() + f64::from(step.epsilon));
        master[i] = (1.0 - f64::from(step.rate) * f64::from(step.decay)) * master[i]
            - f64::from(step.rate) * update;
    }
}

pub fn error(actual: &[u16], expected: &[f64]) -> Result<f64, String> {
    if actual.len() != expected.len() {
        return Err("optimizer parity extent mismatch".into());
    }
    let mut error = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected) {
        let a = half(a);
        if !a.is_finite() || !e.is_finite() {
            return Err("optimizer parity produced a non-finite weight".into());
        }
        error = error.max((a - e).abs());
    }
    if error > 0.001 {
        return Err(format!("optimizer FP64 parity error {error} exceeds 0.001"));
    }
    Ok(error)
}
