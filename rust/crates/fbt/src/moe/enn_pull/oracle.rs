//! Stage 1 / 1b CPU + GPU reference oracle for `ENN-LLR`, `ENN-Charts`, and
//! Global Ridge hidden-state transport.

use super::super::*;
use crate::moe::bayes_op::state::tops_src;
use crate::tensor::{Dispatch, F16, F32, Fence, View};
use baux::semantics::abi::GemmArg;
use baux::semantics::bayes_op::charts::{ChartSpec, chart_weights, epi_blend, select_anchors};
use baux::semantics::neighbor::{Dissimilarity, metric_delta};
use rayon::prelude::*;

const WAKE_METAL: &str = include_str!("../../wake.metal");

pub(super) fn to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

pub(super) fn sq_dists(
    runtime: &Runtime,
    x: &[f32],
    rows: usize,
    dim: usize,
) -> Result<(Vec<f32>, f64), String> {
    let h16: Vec<u16> = x.iter().map(|&v| to_half(v)).collect();
    let x_buf = runtime.buffer_with(&h16);
    let g_buf = runtime.buffer::<f32>(rows * rows);
    let pipe = runtime.metal4_pipeline(&tops_src(), "t_gram", "boep_tgram_xx", &[])?;
    let arg = GemmArg {
        rows: rows as u32,
        m_dim: rows as u32,
        n_dim: rows as u32,
        k_dim: dim as u32,
        offset: 0,
        aux: 0,
        accum: 0,
        scale: 1.0,
    };
    let t0 = Instant::now();
    let cmd = runtime.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    Dispatch::new(enc, &pipe, Fence::None)
        .read(View::<F16>::matrix(&x_buf, dim as u32))
        .write(View::<F32>::matrix(&g_buf, rows as u32).out())
        .bytes(&arg)
        .groups_2d(
            [(rows as u32).div_ceil(64), (rows as u32).div_ceil(64)],
            128,
        );
    enc.end_encoding();
    complete(cmd)?;
    let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let gram = crate::apple_gpu::buffer_slice::<f32>(&g_buf, rows * rows)?;
    let norms: Vec<f32> = (0..rows).map(|i| gram[i * rows + i]).collect();
    let mut d2 = vec![0.0f32; rows * rows];
    d2.par_chunks_mut(rows).enumerate().for_each(|(i, out)| {
        let ni = norms[i];
        let g_row = &gram[i * rows..(i + 1) * rows];
        for j in 0..rows {
            out[j] = if i == j {
                0.0
            } else {
                (ni + norms[j] - 2.0 * g_row[j]).max(0.0)
            };
        }
    });
    Ok((d2, gpu_ms))
}

pub(super) fn cholesky_solve(a: &[f64], b: &[f64], n: usize, nrhs: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1.0e-18 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut x = b.to_vec();
    for i in 0..n {
        let diag = l[i * n + i];
        for r in 0..nrhs {
            let mut sum = x[i * nrhs + r];
            for k in 0..i {
                sum -= l[i * n + k] * x[k * nrhs + r];
            }
            x[i * nrhs + r] = sum / diag;
        }
    }
    for i in (0..n).rev() {
        let diag = l[i * n + i];
        for r in 0..nrhs {
            let mut sum = x[i * nrhs + r];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k * nrhs + r];
            }
            x[i * nrhs + r] = sum / diag;
        }
    }
    Some(x)
}

pub(super) fn row_scales(d2: &[f32], rows: usize, local_k: usize) -> Vec<f64> {
    let k = local_k.max(1).min(rows.saturating_sub(1));
    (0..rows)
        .into_par_iter()
        .map(|i| {
            let row = &d2[i * rows..(i + 1) * rows];
            let mut vals: Vec<f32> = Vec::with_capacity(rows - 1);
            for (j, &v) in row.iter().enumerate() {
                if j != i && v.is_finite() && v > 0.0 {
                    vals.push(v);
                }
            }
            if vals.is_empty() {
                1.0e-6
            } else {
                let idx = k.min(vals.len()) - 1;
                vals.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
                f64::from(vals[idx]).max(1.0e-12).sqrt().max(1.0e-6)
            }
        })
        .collect()
}

pub(super) fn median_f64(mut vals: Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    let mid = vals.len() / 2;
    vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    vals[mid].max(1.0e-12)
}

pub(super) fn cross_f32(
    runtime: &Runtime,
    a: &[f32],
    b: &[f32],
    rows: usize,
    m: usize,
    n: usize,
    scale: f32,
) -> Result<Vec<f64>, String> {
    let ah: Vec<u16> = a.par_iter().map(|&v| to_half(v)).collect();
    let bh: Vec<u16> = b.par_iter().map(|&v| to_half(v)).collect();
    let ab = runtime.buffer_with(&ah);
    let bb = runtime.buffer_with(&bh);
    let cb = runtime.buffer::<f32>(m * n);
    let pipe = runtime.metal4_pipeline(&tops_src(), "t_crhh", "boep_tcross_hh", &[])?;
    let arg = GemmArg {
        rows: rows as u32,
        m_dim: m as u32,
        n_dim: n as u32,
        k_dim: rows as u32,
        offset: 0,
        aux: 0,
        accum: 0,
        scale,
    };
    let cmd = runtime.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    Dispatch::new(enc, &pipe, Fence::None)
        .read(View::<F16>::matrix(&ab, m as u32))
        .read(View::<F16>::matrix(&bb, n as u32))
        .write(View::<F32>::matrix(&cb, n as u32).out())
        .bytes(&arg)
        .groups_2d([(n as u32).div_ceil(64), (m as u32).div_ceil(64)], 128);
    enc.end_encoding();
    complete(cmd)?;
    let out = crate::apple_gpu::buffer_slice::<f32>(&cb, m * n)?;
    Ok(out.iter().map(|&v| f64::from(v)).collect())
}

pub(super) fn gemm_f32(
    runtime: &Runtime,
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f32>, String> {
    let ab = runtime.buffer_with(a);
    let bb = runtime.buffer_with(b);
    let cb = runtime.buffer::<f32>(m * n);
    let pipe = runtime.metal4_precise(WAKE_METAL, "gemm_nn", "gemm_nn_f32", &[])?;
    let arg = GemmArg {
        rows: 0,
        m_dim: m as u32,
        n_dim: n as u32,
        k_dim: k as u32,
        offset: 0,
        aux: 0,
        accum: 0,
        scale: 1.0,
    };
    let cmd = runtime.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    Dispatch::new(enc, &pipe, Fence::None)
        .read(View::<F32>::matrix(&ab, k as u32))
        .read(View::<F32>::matrix(&bb, n as u32))
        .write(View::<F32>::matrix(&cb, n as u32).out())
        .bytes(&arg)
        .groups_2d([(n as u32).div_ceil(32), (m as u32).div_ceil(32)], 128);
    enc.end_encoding();
    complete(cmd)?;
    Ok(crate::apple_gpu::buffer_slice::<f32>(&cb, m * n)?.to_vec())
}

pub(super) fn apply_linear(delta: &[f32], b: &[f64], rows: usize, d: usize, m: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * m];
    out.par_chunks_mut(m).enumerate().for_each(|(t, dst)| {
        let dr = &delta[t * d..(t + 1) * d];
        for j in 0..m {
            let mut acc = 0.0f64;
            for i in 0..d {
                acc += f64::from(dr[i]) * b[i * m + j];
            }
            dst[j] = acc as f32;
        }
    });
    out
}

pub(super) fn global_ridge(
    x: &[f32],
    h: &[f32],
    delta: &[f32],
    rows: usize,
    d: usize,
    m: usize,
    ridge: f64,
) -> (Vec<f64>, Vec<f32>) {
    let inv_t = 1.0 / (rows.max(1) as f64);
    let gram: Vec<f64> = (0..d)
        .into_par_iter()
        .flat_map(|i| {
            let mut row = vec![0.0f64; d];
            for t in 0..rows {
                let xi = f64::from(x[t * d + i]);
                let base = t * d;
                for j in 0..d {
                    row[j] += xi * f64::from(x[base + j]);
                }
            }
            for v in &mut row {
                *v *= inv_t;
            }
            row[i] += ridge;
            row
        })
        .collect();
    let rhs: Vec<f64> = (0..d)
        .into_par_iter()
        .flat_map(|i| {
            let mut row = vec![0.0f64; m];
            for t in 0..rows {
                let xi = f64::from(x[t * d + i]);
                let base = t * m;
                for j in 0..m {
                    row[j] += xi * f64::from(h[base + j]);
                }
            }
            for v in &mut row {
                *v *= inv_t;
            }
            row
        })
        .collect();
    let b = cholesky_solve(&gram, &rhs, d, m).expect("SPD ridge solve");
    let pull = apply_linear(delta, &b, rows, d, m);
    (b, pull)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct LlrSpec {
    pub(super) metric: Dissimilarity,
    pub(super) k: usize,
    pub(super) s0_sq: f64,
    pub(super) c_e: f64,
    pub(super) lam_loc: f64,
    pub(super) epi_gamma: f64,
}

pub(super) struct LlrPlan {
    rows: usize,
    k: usize,
    idx: Vec<u32>,
    coeff: Vec<f32>,
    delta_perp: Vec<f32>,
}

fn llr_neighbors(
    d2: &[f32],
    scales: &[f64],
    rows: usize,
    spec: LlrSpec,
    k: usize,
) -> Vec<(Vec<u32>, Vec<f64>, f64)> {
    (0..rows)
        .into_par_iter()
        .map(|i| {
            let row = &d2[i * rows..(i + 1) * rows];
            let si = scales[i];
            let mut pairs: Vec<(f64, u32)> = (0..rows)
                .filter(|&j| j != i)
                .map(|j| {
                    (
                        metric_delta(spec.metric, f64::from(row[j]), si, scales[j]),
                        j as u32,
                    )
                })
                .collect();
            pairs.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            pairs.truncate(k);
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut w_raw = Vec::with_capacity(k);
            let mut w_sum = 0.0f64;
            let mut ids = Vec::with_capacity(k);
            for &(dm, j) in &pairs {
                let w = 1.0 / (spec.s0_sq + spec.c_e * dm.max(0.0)).max(1.0e-12);
                w_raw.push(w);
                w_sum += w;
                ids.push(j);
            }
            let inv_w = 1.0 / w_sum.max(1.0e-30);
            for w in &mut w_raw {
                *w *= inv_w;
            }
            (ids, w_raw, inv_w)
        })
        .collect()
}

fn solve_llr(
    x_ro: &[f32],
    dt: &[f32],
    ids: &[u32],
    w_bar: &[f64],
    rel_e: f64,
    d: usize,
    spec: LlrSpec,
) -> (Vec<f32>, Vec<f32>) {
    let k = ids.len();
    let mut x_bar = vec![0.0f64; d];
    for (j, &nj) in ids.iter().enumerate() {
        let wj = w_bar[j];
        let xj = &x_ro[nj as usize * d..(nj as usize + 1) * d];
        for c in 0..d {
            x_bar[c] += wj * f64::from(xj[c]);
        }
    }
    let mut dx = vec![0.0f64; k * d];
    let (mut v_loc, mut w_l2_sq) = (0.0f64, 0.0f64);
    for (j, &nj) in ids.iter().enumerate() {
        let wj = w_bar[j];
        w_l2_sq += wj * wj;
        let sw = wj.sqrt();
        let xj = &x_ro[nj as usize * d..(nj as usize + 1) * d];
        for c in 0..d {
            let val = sw * (f64::from(xj[c]) - x_bar[c]);
            dx[j * d + c] = val;
            v_loc += val * val;
        }
    }
    let k_eff = (1.0 / w_l2_sq.max(1.0e-12)).clamp(1.0, k as f64);
    let tau_t = (spec.lam_loc * (v_loc / k_eff) * (1.0 + spec.epi_gamma * rel_e)).max(1.0e-8);
    let mut gram = vec![0.0f64; k * k];
    let mut rhs = vec![0.0f64; k];
    for i in 0..k {
        let ri = &dx[i * d..(i + 1) * d];
        rhs[i] = (0..d).map(|c| ri[c] * f64::from(dt[c])).sum();
        for j in 0..=i {
            let rj = &dx[j * d..(j + 1) * d];
            let mut dot: f64 = (0..d).map(|c| ri[c] * rj[c]).sum();
            if i == j {
                dot += tau_t;
            }
            gram[i * k + j] = dot;
            gram[j * k + i] = dot;
        }
    }
    let alpha = cholesky_solve(&gram, &rhs, k, 1).unwrap_or_else(|| vec![0.0f64; k]);
    let sum_as: f64 = (0..k).map(|j| alpha[j] * w_bar[j].sqrt()).sum();
    let coeff_t: Vec<f32> = (0..k)
        .map(|j| (alpha[j] * w_bar[j].sqrt() - w_bar[j] * sum_as) as f32)
        .collect();
    let d_perp: Vec<f32> = (0..d)
        .map(|c| {
            let p_c: f64 = (0..k).map(|j| alpha[j] * dx[j * d + c]).sum();
            (f64::from(dt[c]) - p_c) as f32
        })
        .collect();
    (coeff_t, d_perp)
}

impl LlrPlan {
    pub(super) fn build(
        x_ro: &[f32],
        delta: &[f32],
        d2: &[f32],
        rows: usize,
        d: usize,
        spec: LlrSpec,
    ) -> Self {
        let scales = row_scales(d2, rows, spec.metric.scale_k());
        let k = spec.k.max(1).min(rows.saturating_sub(1));
        let nbrs = llr_neighbors(d2, &scales, rows, spec, k);
        let med_epi = median_f64(nbrs.iter().map(|v| v.2).collect());
        let solved: Vec<(Vec<f32>, Vec<f32>)> = (0..rows)
            .into_par_iter()
            .map(|t| {
                solve_llr(
                    x_ro,
                    &delta[t * d..(t + 1) * d],
                    &nbrs[t].0,
                    &nbrs[t].1,
                    nbrs[t].2 / med_epi,
                    d,
                    spec,
                )
            })
            .collect();
        let mut idx = Vec::with_capacity(rows * k);
        let mut coeff = Vec::with_capacity(rows * k);
        let mut delta_perp = Vec::with_capacity(rows * d);
        for t in 0..rows {
            idx.extend_from_slice(&nbrs[t].0);
            coeff.extend_from_slice(&solved[t].0);
            delta_perp.extend_from_slice(&solved[t].1);
        }
        Self {
            rows,
            k,
            idx,
            coeff,
            delta_perp,
        }
    }

    pub(super) fn pull_pure(&self, h: &[f32], m: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * m];
        out.par_chunks_mut(m).enumerate().for_each(|(t, dst)| {
            let ids = &self.idx[t * self.k..(t + 1) * self.k];
            let cs = &self.coeff[t * self.k..(t + 1) * self.k];
            for j in 0..self.k {
                let cj = cs[j];
                let hj = &h[ids[j] as usize * m..(ids[j] as usize + 1) * m];
                for c in 0..m {
                    dst[c] += cj * hj[c];
                }
            }
        });
        out
    }

    pub(super) fn pull_stein(&self, h: &[f32], b0: &[f64], d: usize, m: usize) -> Vec<f32> {
        let mut out = self.pull_pure(h, m);
        let glob = apply_linear(&self.delta_perp, b0, self.rows, d, m);
        for (o, g) in out.iter_mut().zip(&glob) {
            *o += *g;
        }
        out
    }
}

/// Exact FP64 CPU reference for pure standalone `ENN-Charts` pullback, used by
/// `chart_parity` to verify `ChartSpace` on Metal 4 GPU.
pub(super) fn charts_reference(
    x_ro: &[f32],
    h: &[f32],
    delta: &[f32],
    d2_f32: &[f32],
    rows: usize,
    d: usize,
    m_out: usize,
    spec: ChartSpec,
    ridge: f64,
) -> (Vec<usize>, Vec<f64>, Vec<f32>) {
    let d2: Vec<f64> = d2_f32.iter().map(|&v| f64::from(v)).collect();
    let scales = row_scales(d2_f32, rows, spec.metric().scale_k());
    let anchors = select_anchors(&d2, &scales, rows, spec.charts() as usize, spec.metric());
    let (raw_w, fit_w) = chart_weights(&d2, &scales, &anchors, rows, spec);
    let (_, blend) = epi_blend(&raw_w, anchors.len(), rows, f64::from(spec.gamma()));
    let mut out = vec![0.0f32; rows * m_out];
    let mut inv_avg = vec![0.0f64; d * d];
    for a in 0..anchors.len() {
        let w = &fit_w[a * rows..(a + 1) * rows];
        let mut x_bar = vec![0.0f64; d];
        for s in 0..rows {
            let ws = w[s];
            if ws > 0.0 {
                for c in 0..d {
                    x_bar[c] += ws * f64::from(x_ro[s * d + c]);
                }
            }
        }
        let mut gram = vec![0.0f64; d * d];
        let mut rhs = vec![0.0f64; d * m_out];
        for s in 0..rows {
            let ws = w[s];
            if ws == 0.0 {
                continue;
            }
            let xs = &x_ro[s * d..(s + 1) * d];
            let hs = &h[s * m_out..(s + 1) * m_out];
            for i in 0..d {
                let dxi = ws * (f64::from(xs[i]) - x_bar[i]);
                for j in 0..d {
                    gram[i * d + j] += dxi * (f64::from(xs[j]) - x_bar[j]);
                }
                for j in 0..m_out {
                    rhs[i * m_out + j] += dxi * f64::from(hs[j]);
                }
            }
        }
        let tr: f64 = (0..d).map(|i| gram[i * d + i].max(0.0)).sum();
        let tau = ridge * (tr / d as f64).max(1.0e-6);
        for i in 0..d {
            gram[i * d + i] += tau;
        }
        let mut eye = vec![0.0f64; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        let inv_a = cholesky_solve(&gram, &eye, d, d).expect("chart SPD inverse");
        for i in 0..d * d {
            inv_avg[i] += inv_a[i] / anchors.len() as f64;
        }
        let ba = cholesky_solve(&gram, &rhs, d, m_out).expect("chart B_a");
        for t in 0..rows {
            let pi = blend[a * rows + t];
            for j in 0..m_out {
                let mut acc = 0.0f64;
                for i in 0..d {
                    acc += f64::from(delta[t * d + i]) * ba[i * m_out + j];
                }
                out[t * m_out + j] += (pi * acc) as f32;
            }
        }
    }
    (anchors, inv_avg, out)
}
