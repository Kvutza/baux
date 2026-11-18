//! Pure `f32` reference dense kernels, shape checks, and acquisition selection.

/// Sentinel neighbor index emitted when fewer than `k` valid entries exist.
pub const WEBGPU_SENTINEL: u32 = u32::MAX;

pub(super) fn checked_pos(name: &str, v: usize) -> Result<usize, String> {
    if v == 0 {
        Err(format!("webgpu: {name} must be > 0"))
    } else {
        Ok(v)
    }
}

pub(super) fn checked_mul2(a: usize, b: usize, label: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("webgpu: dimension overflow in {label}"))
}

pub(super) fn checked_mul3(a: usize, b: usize, c: usize, label: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .and_then(|ab| ab.checked_mul(c))
        .ok_or_else(|| format!("webgpu: dimension overflow in {label}"))
}

pub(super) fn check_len<T>(slice: &[T], expected: usize, name: &str) -> Result<(), String> {
    if slice.len() != expected {
        return Err(format!(
            "webgpu: {name} expected length {expected}, got {}",
            slice.len()
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_exactdist(
    q: usize,
    n: usize,
    d: usize,
    queries: &[f32],
    rows: &[f32],
    inv_scale2: Option<&[f32]>,
    q_label: &str,
    r_label: &str,
) -> Result<usize, String> {
    checked_pos("q", q)?;
    checked_pos("n", n)?;
    checked_pos("d", d)?;
    let qd = checked_mul2(q, d, "exact_dist.queries")?;
    let nd = checked_mul2(n, d, "exact_dist.rows")?;
    let qn = checked_mul2(q, n, "exact_dist.out")?;
    check_len(queries, qd, q_label)?;
    check_len(rows, nd, r_label)?;
    if let Some(scale) = inv_scale2 {
        check_len(scale, d, "inv_scale2")?;
    }
    Ok(qn)
}

/// Exact `f32` CPU squared Euclidean distance matching `WGSL_EXACT_DIST`.
pub fn cpu_exactdist(
    q: usize,
    n: usize,
    d: usize,
    queries: &[f32],
    rows: &[f32],
    inv_scale2: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    let qn = check_exactdist(q, n, d, queries, rows, inv_scale2, "queries", "rows")?;
    let mut out = vec![0.0f32; qn];
    for qi in 0..q {
        let q_row = &queries[qi * d..(qi + 1) * d];
        for ni in 0..n {
            let r_row = &rows[ni * d..(ni + 1) * d];
            let mut acc = 0.0f32;
            match inv_scale2 {
                Some(scale) => {
                    for j in 0..d {
                        let diff = q_row[j] - r_row[j];
                        acc = (diff * diff).mul_add(scale[j], acc);
                    }
                }
                None => {
                    for j in 0..d {
                        let diff = q_row[j] - r_row[j];
                        acc = diff.mul_add(diff, acc);
                    }
                }
            }
            out[qi * n + ni] = acc;
        }
    }
    Ok(out)
}

pub(super) fn check_knntopk(
    q: usize,
    n: usize,
    k: usize,
    skip: usize,
    dist2: &[f32],
) -> Result<usize, String> {
    checked_pos("q", q)?;
    checked_pos("n", n)?;
    checked_pos("k", k)?;
    if skip > n || skip.checked_add(k).is_none_or(|total| total > n) {
        return Err(format!(
            "webgpu: skip ({skip}) + k ({k}) exceeds candidate count n ({n})"
        ));
    }
    let qn = checked_mul2(q, n, "knn_topk.dist2")?;
    let qk = checked_mul2(q, k, "knn_topk.out")?;
    check_len(dist2, qn, "dist2")?;
    Ok(qk)
}

/// Exact `f32` CPU top-k reduction matching `WGSL_KNN_TOPK` tie-breaking.
pub fn cpu_knntopk(
    q: usize,
    n: usize,
    k: usize,
    skip: usize,
    dist2: &[f32],
) -> Result<(Vec<f32>, Vec<u32>), String> {
    let qk = check_knntopk(q, n, k, skip, dist2)?;
    let mut out_dist = vec![0.0f32; qk];
    let mut out_idx = vec![WEBGPU_SENTINEL; qk];
    let mut pairs = Vec::with_capacity(n);

    for qi in 0..q {
        let row = &dist2[qi * n..(qi + 1) * n];
        pairs.clear();
        for (j, &d) in row.iter().enumerate() {
            if !d.is_nan() {
                pairs.push((d, j as u32));
            }
        }
        pairs.sort_unstable_by(|(da, ia), (db, ib)| da.total_cmp(db).then_with(|| ia.cmp(ib)));
        for slot in 0..k {
            if let Some(&(d, idx)) = pairs.get(skip + slot) {
                let pos = qi * k + slot;
                out_dist[pos] = d;
                out_idx[pos] = idx;
            }
        }
    }
    Ok((out_dist, out_idx))
}

pub(super) fn check_denseapply(
    m: usize,
    n: usize,
    k: usize,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
) -> Result<usize, String> {
    checked_pos("m", m)?;
    checked_pos("n", n)?;
    checked_pos("k", k)?;
    let mk = checked_mul2(m, k, "dense_apply.x")?;
    let nk = checked_mul2(n, k, "dense_apply.w")?;
    let mn = checked_mul2(m, n, "dense_apply.y")?;
    check_len(x, mk, "x")?;
    check_len(w, nk, "w")?;
    if let Some(b) = bias {
        check_len(b, n, "bias")?;
    }
    Ok(mn)
}

/// Exact `f32` CPU linear layer `Y[m, n] = X[m, k] @ W[n, k]^T + bias[n]`.
pub fn cpu_denseapply(
    m: usize,
    n: usize,
    k: usize,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    let mn = check_denseapply(m, n, k, x, w, bias)?;
    let mut y = vec![0.0f32; mn];
    for row in 0..m {
        let x_row = &x[row * k..(row + 1) * k];
        for col in 0..n {
            let w_row = &w[col * k..(col + 1) * k];
            let mut acc = 0.0f32;
            for j in 0..k {
                acc = x_row[j].mul_add(w_row[j], acc);
            }
            if let Some(b) = bias {
                acc += b[col];
            }
            y[row * n + col] = acc;
        }
    }
    Ok(y)
}

/// Parameters controlling candidate acquisition scoring and softmax selection.
#[derive(Debug, Clone, Copy)]
pub struct WeightSelectParams {
    pub mode: u32,
    pub emit_softmax: bool,
    pub beta: f32,
    pub temperature: f32,
    pub min_prob: f32,
}

impl Default for WeightSelectParams {
    fn default() -> Self {
        Self {
            mode: 0,
            emit_softmax: false,
            beta: 1.0,
            temperature: 1.0,
            min_prob: 0.0,
        }
    }
}

/// Output buffers produced by `weight_select`.
#[derive(Debug, Clone)]
pub struct WeightSelectOutput {
    pub scores: Vec<f32>,
    pub probs: Vec<f32>,
    pub best_idx: Vec<u32>,
    pub best_score: Vec<f32>,
}

pub(super) fn check_weightselect(
    batch: usize,
    candidates: usize,
    params: WeightSelectParams,
    mu: &[f32],
    se: &[f32],
    z: Option<&[f32]>,
) -> Result<usize, String> {
    checked_pos("batch", batch)?;
    checked_pos("candidates", candidates)?;
    if params.mode > 2 {
        return Err(format!(
            "webgpu: invalid weight_select mode {}",
            params.mode
        ));
    }
    if !(params.temperature.is_finite() && params.temperature > 0.0) {
        return Err("webgpu: temperature must be finite and > 0".into());
    }
    if !params.beta.is_finite() || !params.min_prob.is_finite() {
        return Err("webgpu: beta and min_prob must be finite".into());
    }
    let bc = checked_mul2(batch, candidates, "weight_select.bc")?;
    check_len(mu, bc, "mu")?;
    check_len(se, bc, "se")?;
    if params.mode == 1 {
        let z_slice =
            z.ok_or_else(|| "webgpu: z noise array required for Thompson mode".to_string())?;
        check_len(z_slice, bc, "z")?;
    }
    Ok(bc)
}

/// Exact `f32` CPU acquisition scoring, argmax selection, and softmax matching
/// `WGSL_WEIGHT_SELECT`.
pub fn cpu_weightselect(
    batch: usize,
    candidates: usize,
    params: WeightSelectParams,
    mu: &[f32],
    se: &[f32],
    z: Option<&[f32]>,
) -> Result<WeightSelectOutput, String> {
    let bc = check_weightselect(batch, candidates, params, mu, se, z)?;

    let mut scores = vec![0.0f32; bc];
    let mut probs = vec![0.0f32; bc];
    let mut best_idx = vec![WEBGPU_SENTINEL; batch];
    let mut best_score = vec![f32::MIN; batch];
    let inv_temp = 1.0f32 / params.temperature.max(1e-6);

    for b in 0..batch {
        let base = b * candidates;
        let mut b_best_i = WEBGPU_SENTINEL;
        let mut b_best_s = -f32::MAX;
        for c in 0..candidates {
            let idx = base + c;
            let score = match params.mode {
                0 => params.beta.mul_add(se[idx], mu[idx]),
                1 => z.expect("checked")[idx].mul_add(se[idx], mu[idx]),
                _ => mu[idx],
            };
            scores[idx] = score;
            if !score.is_nan()
                && (b_best_i == WEBGPU_SENTINEL
                    || score > b_best_s
                    || (score == b_best_s && (c as u32) < b_best_i))
            {
                b_best_s = score;
                b_best_i = c as u32;
            }
        }
        best_idx[b] = b_best_i;
        best_score[b] = b_best_s;
        let max_score = if b_best_i == WEBGPU_SENTINEL {
            0.0
        } else {
            b_best_s
        };
        if params.emit_softmax {
            let mut sum = 0.0f32;
            for c in 0..candidates {
                let sc = scores[base + c];
                let w = if sc.is_nan() {
                    0.0
                } else {
                    ((sc - max_score) * inv_temp).clamp(-80.0, 0.0).exp()
                };
                probs[base + c] = w;
                sum += w;
            }
            let norm = 1.0f32 / sum.max(1e-20);
            for c in 0..candidates {
                probs[base + c] = (probs[base + c] * norm).max(params.min_prob);
            }
        } else if (b_best_i as usize) < candidates {
            probs[base + b_best_i as usize] = 1.0;
        }
    }

    Ok(WeightSelectOutput {
        scores,
        probs,
        best_idx,
        best_score,
    })
}
