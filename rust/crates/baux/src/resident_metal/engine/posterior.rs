//! Posterior evaluation and read-only state inspection for `MetalEngine`.

use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView2};

use super::super::RegionalSearch;
use super::MetalEngine;
use crate::error::ENNError;
use crate::optimizer::{EvaluationId, Telemetry};
use crate::unified_opt::codec::{HostQuery, host_posterior};

fn gpu_posterior(
    engine: &MetalEngine,
    unit_q: &Array2<f64>,
    train_x: &Array2<f64>,
    train_y: &Array2<f64>,
    params: (usize, f32, f32, f32),
) -> Option<Array2<f64>> {
    use metal::foreign_types::ForeignType;
    let (k_eff, ep, al, ys) = params;
    let d = engine.domain.num_dim();
    let n = engine.x_log.nrows();
    let m = engine.y_log.ncols().max(1);
    let rt = crate::apple_gpu::Runtime::shared().ok()?;
    let idx = crate::knn::metal_index::MetalIndex::new(d, &train_x.view()).ok()?;
    let q_flat: Vec<f32> = unit_q.iter().map(|&v| v as f32).collect();
    let q_buf = rt.buffer_with(&q_flat);
    let y_flat: Vec<f32> = train_y.iter().map(|&v| v as f32).collect();
    let v_flat: Option<Vec<f32>> = (engine.config.noise_aware && engine.yvar_log.nrows() == n)
        .then(|| {
            engine
                .yvar_log
                .to_array()
                .iter()
                .map(|&v| v.max(0.0) as f32)
                .collect()
        });
    let scales = vec![ys.max(1.0e-6); m];
    // SAFETY: `q_buf` is a live `MTLBuffer` on `rt.device` holding
    // `unit_q.nrows() * d` contiguous `f32` coordinates.
    let post_res = unsafe {
        idx.device_posterior(
            q_buf.as_ptr() as u64,
            0,
            unit_q.nrows(),
            &y_flat,
            v_flat.as_deref(),
            &scales,
            k_eff,
            0,
            ep,
            al,
            engine.config.noise_aware,
        )
    };
    drop(q_buf);
    let post = post_res.ok()?;
    let count = unit_q.nrows() * m;
    // SAFETY: `device_posterior` waits until the Metal command buffer
    // completes and populates `count` `f32` posterior means.
    let slice = unsafe { std::slice::from_raw_parts(post.means.contents() as *const f32, count) };
    let vals: Vec<f64> = slice.iter().map(|&v| f64::from(v)).collect();
    Array2::from_shape_vec((unit_q.nrows(), m), vals).ok()
}

impl MetalEngine {
    pub fn best_halves(&self) -> Option<Vec<u16>> {
        self.best_idx.map(|_| (*self.best_row).clone())
    }

    pub fn pending_ids(&self) -> Option<Vec<EvaluationId>> {
        if !self.identified {
            return None;
        }
        self.all_pending()
    }

    pub fn all_pending(&self) -> Option<Vec<EvaluationId>> {
        let mut out = Vec::new();
        for g in self.pending.iter() {
            g.pending_ids(&mut out);
        }
        (!out.is_empty()).then_some(out)
    }

    pub fn posterior_mu(&self, x: &ArrayView2<f64>) -> Result<Array2<f64>, ENNError> {
        let d = self.domain.num_dim();
        if x.ncols() != d {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), d],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        if !self.has_surr {
            return Err(ENNError::InvalidParameter("No surrogate".into()));
        }
        let n = self.x_log.nrows();
        let m = self.y_log.ncols().max(1);
        if n == 0 {
            return Err(ENNError::InvalidParameter("Surrogate not fitted".into()));
        }
        if x.nrows() == 0 {
            return Ok(Array2::zeros((0, m)));
        }
        let unit_q = self.domain.to_unit(x);
        let (k_fit, ep, al, ys) = self
            .search
            .as_ref()
            .and_then(RegionalSearch::fitted_enn)
            .unwrap_or((
                self.enn_res.ask.surrogate.neighbors.min(n).max(1),
                self.enn_res.ask.surrogate.epistemic_scale,
                self.enn_res.ask.surrogate.aleatoric_scale,
                self.enn_res.ask.surrogate.output_scale,
            ));
        let k_eff = k_fit.min(n).max(1);
        let train_x = self.x_log.to_array();
        let train_y = self.y_log.to_array();
        if let Some(arr) = gpu_posterior(self, &unit_q, &train_x, &train_y, (k_eff, ep, al, ys)) {
            return Ok(arr);
        }
        let yvar =
            (self.config.noise_aware && self.yvar_log.nrows() == n).then_some(&self.yvar_log);
        host_posterior(
            &self.x_log,
            &train_y,
            yvar,
            &unit_q,
            d,
            HostQuery {
                k_eff,
                epistemic: ep,
                aleatoric: al,
                scale: ys.max(1.0e-6),
                incumbent: self.best_idx.unwrap_or(0).min(n - 1),
                adaptive: self.enn_res.adapt_neighbors,
            },
        )
    }

    #[inline]
    pub fn has_surrogate(&self) -> bool {
        self.has_surr
    }

    #[inline]
    pub fn ingestion_failure(&self) -> Option<&str> {
        None
    }

    pub fn init_progress(&self) -> Option<(usize, usize)> {
        let done = self.x_log.nrows();
        if self.init_only || (self.search.is_none() && done < self.warmup_goal) {
            Some((done, self.warmup_goal))
        } else {
            None
        }
    }

    #[inline]
    pub fn telemetry(&self) -> &Telemetry {
        &self.telemetry
    }

    #[inline]
    pub fn obs_count(&self) -> usize {
        self.x_log.nrows()
    }

    #[inline]
    pub fn num_regions(&self) -> usize {
        self.reg_spec.count.max(1)
    }

    pub fn tr_length(&self) -> f64 {
        match &self.search {
            Some(s) => s.tr_length(),
            None => self.tr_cfg.length_init,
        }
    }

    pub fn x_obs(&self) -> Option<Array2<f64>> {
        if self.x_log.is_empty() {
            None
        } else {
            let unit = self.x_log.to_array();
            Some(self.domain.from_unit(&unit.view()))
        }
    }

    pub fn y_obs(&self) -> Option<Array2<f64>> {
        if self.y_log.is_empty() {
            None
        } else {
            Some(self.y_log.to_array())
        }
    }

    pub fn unit_incumbent(&self) -> Option<Array1<f64>> {
        self.best_idx.map(|idx| self.x_log.row_vec(idx))
    }

    pub fn incumbent_x(&self) -> Option<Array1<f64>> {
        let unit = self.unit_incumbent()?;
        Some(self.domain.natural_point(&unit))
    }

    pub fn best_y(&self) -> Option<f64> {
        self.best_idx.map(|_| self.best_val)
    }

    pub fn lengthscales(&self) -> Option<Array1<f64>> {
        None
    }

    #[inline]
    pub fn bounds(&self) -> &Array2<f64> {
        self.domain.bounds()
    }

    #[inline]
    pub fn num_dim(&self) -> usize {
        self.domain.num_dim()
    }

    pub fn fork(&self) -> Result<Self, ENNError> {
        Ok(self.clone())
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        let logs_eq =
            self.x_log.shares_storage(&other.x_log) && self.y_log.shares_storage(&other.y_log);
        let metal_eq = match (&self.search, &other.search) {
            (Some(a), Some(b)) => a.shares_buffers(b),
            (None, None) => Arc::ptr_eq(&self.warm_buf, &other.warm_buf),
            _ => false,
        };
        logs_eq && metal_eq
    }
}
