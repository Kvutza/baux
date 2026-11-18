//! Pure `f32` WebGPU posterior specification, storage, draws, and CPU
//! reference.

use super::dense::{WEBGPU_SENTINEL, check_len, checked_mul2, checked_mul3, checked_pos};
use crate::hash::normal_metric;

/// Parameters controlling weighted WebGPU `f32` ENN posterior evaluation.
#[derive(Debug, Clone, Copy)]
pub struct PosteriorKernelSpec {
    pub queries: usize,
    pub n: usize,
    pub metrics: usize,
    pub input_k: usize,
    pub k: usize,
    pub skip: usize,
    pub epistemic_scale: f32,
    pub aleatoric_scale: f32,
    pub epsilon: f32,
    pub observation_noise: bool,
}

/// Immutable WebGPU posterior storage (`f32` means, standard errors, weights,
/// l2, and selected row IDs).
#[derive(Debug, Clone)]
pub struct WebGpuPosterior {
    pub means: Vec<f32>,
    pub errors: Vec<f32>,
    pub weights: Vec<f32>,
    pub l2: Vec<f32>,
    pub indices: Vec<u32>,
    pub queries: usize,
    pub metrics: usize,
    pub k: usize,
}

impl WebGpuPosterior {
    /// Unpacks packed `[mean, se, se2, l2]` summary rows into
    /// `WebGpuPosterior`.
    pub fn from_packed(
        queries: usize,
        metrics: usize,
        k: usize,
        summary: &[f32],
        selected: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<Self, String> {
        let count = checked_mul2(queries, metrics, "WebGpuPosterior.count")?;
        let summary_len = checked_mul2(count, 4, "WebGpuPosterior.summary")?;
        let qk = checked_mul2(queries, k, "WebGpuPosterior.selected")?;
        let w_len = checked_mul2(qk, metrics, "WebGpuPosterior.weights")?;
        check_len(summary, summary_len, "summary")?;
        check_len(&selected, qk, "selected")?;
        check_len(&weights, w_len, "weights")?;

        let mut means = Vec::with_capacity(count);
        let mut errors = Vec::with_capacity(count);
        let mut l2 = Vec::with_capacity(count);
        for chunk in summary.as_chunks::<4>().0 {
            means.push(chunk[0]);
            errors.push(chunk[1]);
            l2.push(chunk[3]);
        }
        Ok(Self {
            means,
            errors,
            weights,
            l2,
            indices: selected,
            queries,
            metrics,
            k,
        })
    }

    /// Computes shared-seed `f32` posterior function draws matching
    /// `baux::semantics::ir::bo::bo_draw`.
    pub fn draw(&self, seeds: &[u64]) -> Result<Vec<f32>, String> {
        if seeds.is_empty() {
            return Err("draw seeds must be nonempty".into());
        }
        let count = checked_mul2(self.queries, self.metrics, "draw.qm")?;
        let total = checked_mul2(seeds.len(), count, "draw.total")?;
        let mut out = vec![0.0f32; total];
        for (s_idx, &seed) in seeds.iter().enumerate() {
            let s_base = s_idx * count;
            for at in 0..count {
                let q = at / self.metrics;
                let m = at % self.metrics;
                let mut sum = 0.0f32;
                for j in 0..self.k {
                    let row_id = self.indices[q * self.k + j];
                    if row_id == WEBGPU_SENTINEL {
                        continue;
                    }
                    let w = self.weights[(q * self.k + j) * self.metrics + m];
                    let z = normal_metric(seed, i64::from(row_id), m) as f32;
                    sum = w.mul_add(z, sum);
                }
                let scale = self.errors[at] / self.l2[at].max(1e-12);
                out[s_base + at] = scale.mul_add(sum, self.means[at]);
            }
        }
        Ok(out)
    }
}

struct CellInputs<'a> {
    spec: &'a PosteriorKernelSpec,
    distances: &'a [f32],
    ids: &'a [u32],
    outcomes: &'a [f32],
    variances: Option<&'a [f32]>,
    scale: f32,
}

fn eval_cell(
    inp: &CellInputs<'_>,
    q: usize,
    m: usize,
    selected: &mut [u32],
    weights: &mut [f32],
) -> [f32; 4] {
    let spec = inp.spec;
    let scale2 = (inp.scale * inp.scale).max(spec.epsilon);
    let mut sum_w = 0.0f32;
    for j in 0..spec.k {
        let at = q * spec.input_k + spec.skip + j;
        let row = inp.ids[at];
        let w_offset = (q * spec.k + j) * spec.metrics + m;
        if m == 0 {
            selected[q * spec.k + j] = row;
        }
        if row == WEBGPU_SENTINEL {
            weights[w_offset] = 0.0;
        } else {
            let r_idx = row as usize;
            let var_norm = inp
                .variances
                .map_or(0.0, |v| v[r_idx * spec.metrics + m].max(0.0) / scale2);
            let denom = (spec.epsilon
                + spec.epistemic_scale * inp.distances[at]
                + spec.aleatoric_scale
                + var_norm)
                .max(spec.epsilon);
            let w = 1.0f32 / denom;
            weights[w_offset] = w;
            sum_w += w;
        }
    }
    let inv_sum = if sum_w > 0.0 {
        1.0f32 / sum_w.max(spec.epsilon)
    } else {
        0.0
    };
    let (mean, squared, noise_acc) = accumulate_cell(inp, q, m, scale2, sum_w, inv_sum, weights);
    let epi_term = if sum_w > 0.0 {
        inv_sum
    } else {
        1.0f32 / spec.epsilon
    };
    let se = (epi_term + noise_acc).max(spec.epsilon).sqrt() * inp.scale.abs();
    [mean, se, se * se, squared.sqrt()]
}

fn accumulate_cell(
    inp: &CellInputs<'_>,
    q: usize,
    m: usize,
    scale2: f32,
    sum_w: f32,
    inv_sum: f32,
    weights: &mut [f32],
) -> (f32, f32, f32) {
    let spec = inp.spec;
    let mut mean = 0.0f32;
    let mut squared = 0.0f32;
    let mut noise_acc = 0.0f32;
    for j in 0..spec.k {
        let at = q * spec.input_k + spec.skip + j;
        let row = inp.ids[at];
        let w_offset = (q * spec.k + j) * spec.metrics + m;
        if row == WEBGPU_SENTINEL || sum_w <= 0.0 {
            weights[w_offset] = 0.0;
        } else {
            let r_idx = row as usize;
            let wn = weights[w_offset] * inv_sum;
            weights[w_offset] = wn;
            mean = wn.mul_add(inp.outcomes[r_idx * spec.metrics + m], mean);
            squared = wn.mul_add(wn, squared);
            if spec.observation_noise {
                let nv = inp
                    .variances
                    .map_or(0.0, |v| v[r_idx * spec.metrics + m].max(0.0) / scale2);
                noise_acc = wn.mul_add(spec.aleatoric_scale + nv, noise_acc);
            }
        }
    }
    (mean, squared, noise_acc)
}

/// CPU `f32` weighted posterior matching `WGSL_DEVICE_POSTERIOR` and
/// `baux::semantics::ir::bo::{bo_momw, bo_momy, bo_moml2, bo_momse}`.
pub fn cpu_posterior(
    spec: PosteriorKernelSpec,
    distances: &[f32],
    ids: &[u32],
    outcomes: &[f32],
    variances: Option<&[f32]>,
    scales: &[f32],
) -> Result<WebGpuPosterior, String> {
    check_posterior(&spec, distances, ids, outcomes, variances, scales)?;
    let count = spec.queries * spec.metrics;
    let mut summary = vec![0.0f32; count * 4];
    let mut selected = vec![WEBGPU_SENTINEL; spec.queries * spec.k];
    let mut weights = vec![0.0f32; spec.queries * spec.k * spec.metrics];

    for q in 0..spec.queries {
        for (m, &scale) in scales.iter().enumerate().take(spec.metrics) {
            let inp = CellInputs {
                spec: &spec,
                distances,
                ids,
                outcomes,
                variances,
                scale,
            };
            let cell = eval_cell(&inp, q, m, &mut selected, &mut weights);
            let s_base = (q * spec.metrics + m) * 4;
            summary[s_base..s_base + 4].copy_from_slice(&cell);
        }
    }

    WebGpuPosterior::from_packed(
        spec.queries,
        spec.metrics,
        spec.k,
        &summary,
        selected,
        weights,
    )
}

pub(super) fn check_posterior(
    spec: &PosteriorKernelSpec,
    distances: &[f32],
    ids: &[u32],
    outcomes: &[f32],
    variances: Option<&[f32]>,
    scales: &[f32],
) -> Result<(usize, usize, usize), String> {
    checked_pos("queries", spec.queries)?;
    checked_pos("n", spec.n)?;
    checked_pos("metrics", spec.metrics)?;
    checked_pos("input_k", spec.input_k)?;
    checked_pos("k", spec.k)?;
    if !(spec.epsilon.is_finite() && spec.epsilon > 0.0) {
        return Err("webgpu: epsilon must be finite and > 0".into());
    }
    if spec.skip > spec.input_k
        || spec
            .skip
            .checked_add(spec.k)
            .is_none_or(|v| v > spec.input_k)
    {
        return Err("webgpu: posterior skip + k exceeds input_k".into());
    }
    let qi = checked_mul2(spec.queries, spec.input_k, "posterior.distances")?;
    let nm = checked_mul2(spec.n, spec.metrics, "posterior.outcomes")?;
    let qm = checked_mul2(spec.queries, spec.metrics, "posterior.qm")?;
    let summary_len = checked_mul2(qm, 4, "posterior.summary")?;
    let qk = checked_mul2(spec.queries, spec.k, "posterior.selected")?;
    let qkm = checked_mul3(spec.queries, spec.k, spec.metrics, "posterior.weights")?;
    check_len(distances, qi, "distances")?;
    check_len(ids, qi, "ids")?;
    check_len(outcomes, nm, "outcomes")?;
    if let Some(var) = variances {
        check_len(var, nm, "variances")?;
    }
    check_len(scales, spec.metrics, "scales")?;
    for &id in ids {
        if id != WEBGPU_SENTINEL && (id as usize) >= spec.n {
            return Err(format!(
                "webgpu: neighbor id {id} out of range (n={})",
                spec.n
            ));
        }
    }
    Ok((summary_len, qk, qkm))
}
