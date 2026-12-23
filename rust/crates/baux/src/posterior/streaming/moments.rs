//! Streaming posterior moments and draw-internals evaluation per candidate.

use super::context::{StreamCtx, TileScratch};
use crate::candidates::PullPool;
use crate::error::EPS_VAR;
use crate::posterior::weighted::law_components;
use crate::scratch::ImLog;

pub(super) struct MomentSlices<'a> {
    pub(super) mu: &'a mut [f64],
    pub(super) se: &'a mut [f64],
    pub(super) epi: &'a mut [f64],
    pub(super) ale: &'a mut [f64],
}

pub(super) struct InternalSlices<'a> {
    pub(super) idx: &'a mut [usize],
    pub(super) w: &'a mut [f64],
    pub(super) l2: &'a mut [f64],
    pub(super) mu: &'a mut [f64],
    pub(super) se: &'a mut [f64],
    pub(super) epi: &'a mut [f64],
    pub(super) ale: &'a mut [f64],
}

impl<P: PullPool + ?Sized> StreamCtx<'_, P> {
    fn adaptive_k(&self, top: &[(f64, usize)], yvar_log: Option<&ImLog>, m: usize) -> usize {
        let valid_k = top.len();
        if !self.adapt_neighbors {
            return valid_k;
        }
        let mut prefix = crate::semantics::neighbor::Prefix::default();
        for (j, &(d2, n_idx)) in top.iter().enumerate() {
            let var_y = yvar_log.map_or(0.0, |yv| yv.row_slice(n_idx)[m] / self.y_scale_sq[m]);
            prefix = prefix.push(
                (j + 1) as u32,
                d2,
                self.epistemic_scale,
                self.aleatoric_scale + var_y,
            );
        }
        (prefix.count as usize).clamp(1, valid_k)
    }

    fn fill_weights(
        &self,
        top: &[(f64, usize)],
        k_used: usize,
        yvar_log: Option<&ImLog>,
        m: usize,
        w_buf: &mut [f64],
    ) -> f64 {
        let mut norm = 0.0;
        for (j, &(d2, n_idx)) in top.iter().enumerate() {
            if j < k_used {
                let var_y = yvar_log.map_or(0.0, |yv| yv.row_slice(n_idx)[m] / self.y_scale_sq[m]);
                let var_total = EPS_VAR + self.epistemic_scale * d2 + self.aleatoric_scale + var_y;
                let w = 1.0 / var_total;
                w_buf[j] = w;
                norm += w;
            } else {
                w_buf[j] = 0.0;
            }
        }
        1.0 / norm
    }

    fn moments_yvar(
        &self,
        top: &[(f64, usize)],
        yvar_log: &ImLog,
        w_buf: &mut [f64],
        out: &mut MomentSlices<'_>,
    ) {
        for m in 0..self.num_metrics {
            let k_used = self.adaptive_k(top, Some(yvar_log), m);
            let inv_norm = self.fill_weights(top, k_used, Some(yvar_log), m, w_buf);
            let mut mu_val = 0.0;
            let mut dist_var = 0.0;
            let mut weighted_noise = 0.0;
            let mut sq_noise = 0.0;
            for j in 0..k_used {
                let w_norm = w_buf[j] * inv_norm;
                let (d2, n_idx) = top[j];
                let nz = self.aleatoric_scale + yvar_log.row_slice(n_idx)[m] / self.y_scale_sq[m];
                mu_val += w_norm * self.y_log.row_slice(n_idx)[m];
                dist_var += w_norm * d2;
                weighted_noise += w_norm * nz;
                sq_noise += w_norm * w_norm * nz;
            }
            let (se_v, epi_v, ale_v) = law_components(
                self.uncertainty_law,
                inv_norm,
                dist_var,
                weighted_noise,
                sq_noise,
                self.epistemic_scale,
                false,
                self.y_scale[m],
            );
            out.mu[m] = mu_val;
            out.se[m] = se_v;
            out.epi[m] = epi_v;
            out.ale[m] = ale_v;
        }
    }

    fn moments_plain(&self, top: &[(f64, usize)], w_buf: &mut [f64], out: &mut MomentSlices<'_>) {
        let k_used = self.adaptive_k(top, None, 0);
        let inv_norm = self.fill_weights(top, k_used, None, 0, w_buf);
        let mut dist_var = 0.0;
        let mut sq_noise = 0.0;
        for j in 0..k_used {
            let w_norm = w_buf[j] * inv_norm;
            dist_var += w_norm * top[j].0;
            sq_noise += w_norm * w_norm * self.aleatoric_scale;
        }
        for m in 0..self.num_metrics {
            let mut mu_val = 0.0;
            for j in 0..k_used {
                mu_val += (w_buf[j] * inv_norm) * self.y_log.row_slice(top[j].1)[m];
            }
            let (se_v, epi_v, ale_v) = law_components(
                self.uncertainty_law,
                inv_norm,
                dist_var,
                self.aleatoric_scale,
                sq_noise,
                self.epistemic_scale,
                false,
                self.y_scale[m],
            );
            out.mu[m] = mu_val;
            out.se[m] = se_v;
            out.epi[m] = epi_v;
            out.ale[m] = ale_v;
        }
    }

    pub(super) fn write_moments(
        &self,
        b: usize,
        scratch: &mut TileScratch,
        out: &mut MomentSlices<'_>,
    ) {
        self.refine_cand(b, scratch);
        let top = scratch.topk.as_slice();
        if top.is_empty() {
            out.mu.fill(0.0);
            out.se.fill(1.0);
            out.epi.fill(1.0);
            out.ale.fill(0.0);
            return;
        }
        if let Some(yvar_log) = self.yvar_log {
            self.moments_yvar(top, yvar_log, &mut scratch.w_buf, out);
        } else {
            self.moments_plain(top, &mut scratch.w_buf, out);
        }
    }

    pub(super) fn write_internals(
        &self,
        b: usize,
        scratch: &mut TileScratch,
        out: &mut InternalSlices<'_>,
    ) {
        self.refine_cand(b, scratch);
        let top = scratch.topk.as_slice();
        for (j, &(_, n_idx)) in top.iter().enumerate() {
            out.idx[j] = n_idx;
        }
        if top.is_empty() {
            out.w.fill(0.0);
            out.l2.fill(1.0);
            out.mu.fill(0.0);
            out.se.fill(1.0);
            out.epi.fill(1.0);
            out.ale.fill(0.0);
            return;
        }
        for m in 0..self.num_metrics {
            let k_used = self.adaptive_k(top, self.yvar_log, m);
            let inv_norm = self.fill_weights(top, k_used, self.yvar_log, m, &mut scratch.w_buf);
            let mut l2_sq = 0.0;
            let mut mu_val = 0.0;
            let mut dist_var = 0.0;
            let mut weighted_noise = 0.0;
            let mut sq_noise = 0.0;
            for (j, &(d2, n_idx)) in top.iter().enumerate() {
                let w_norm = scratch.w_buf[j] * inv_norm;
                out.w[j * self.num_metrics + m] = w_norm;
                l2_sq += w_norm * w_norm;
                let nz = self.aleatoric_scale
                    + self
                        .yvar_log
                        .map_or(0.0, |yv| yv.row_slice(n_idx)[m] / self.y_scale_sq[m]);
                mu_val += w_norm * self.y_log.row_slice(n_idx)[m];
                dist_var += w_norm * d2;
                weighted_noise += w_norm * nz;
                sq_noise += w_norm * w_norm * nz;
            }
            out.l2[m] = l2_sq.sqrt();
            out.mu[m] = mu_val;
            let (se_v, epi_v, ale_v) = law_components(
                self.uncertainty_law,
                inv_norm,
                dist_var,
                weighted_noise,
                sq_noise,
                self.epistemic_scale,
                false,
                self.y_scale[m],
            );
            out.se[m] = se_v;
            out.epi[m] = epi_v;
            out.ale[m] = ale_v;
        }
    }
}
