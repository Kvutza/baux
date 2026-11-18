//! Resident NVIDIA CUDA GPU optimizer engine.

use std::sync::Arc;

use ndarray::{Array2, ArrayView1, ArrayView2};

use crate::config::OptimizerConfig;
use crate::coordinate::DomainFrame;
use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::{EvaluationId, Strategy, Telemetry};
use crate::scratch::ImLog;
use crate::sense::BetterScore;

mod build;
mod query;

const CUDA_TAG: u8 = 0x43;

#[derive(Clone)]
enum CudaDriver {
    Single(baux_cuda::knn::turbo::TurboCuda),
    Morbo {
        inner: baux_cuda::knn::turbo::MorboCuda,
        last_reg: Option<usize>,
    },
    Regional(baux_cuda::knn::turbo::RegionalCuda),
}

#[derive(Clone)]
struct CudaPending {
    ids: Vec<EvaluationId>,
    unit: Array2<f64>,
    tickets: Vec<(
        baux_cuda::knn::turbo::RegionTicket,
        Vec<EvaluationId>,
        Vec<Vec<f32>>,
    )>,
}

#[derive(Clone)]
pub struct CudaEngine {
    domain: Arc<DomainFrame>,
    config: Arc<OptimizerConfig>,
    strategy_snap: Strategy,
    driver: CudaDriver,
    identified: bool,
    init_only: bool,
    has_surr: bool,
    warmup_goal: usize,
    num_regions: usize,
    seed: u64,
    step: u64,
    next_id: u64,
    pending: Option<CudaPending>,
    x_log: ImLog,
    y_log: ImLog,
    best_idx: Option<usize>,
    best_val: f64,
    telemetry: Telemetry,
}

impl std::fmt::Debug for CudaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaEngine")
            .field("num_dim", &self.domain.num_dim())
            .field("obs_count", &self.x_log.nrows())
            .field("num_regions", &self.num_regions)
            .finish()
    }
}

impl CudaEngine {
    pub fn ask(
        mut self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Self, Array2<f64>, Prng), ENNError> {
        if num_arms == 0 {
            return Err(ENNError::InvalidParameter(
                "num_arms must be > 0, got 0".into(),
            ));
        }
        self.step = self.step.wrapping_add(1);
        let (rng, raw_seed) = rng.next_u64();
        let step_seed = raw_seed ^ self.step.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let d = self.domain.num_dim();
        let mut ids = Vec::with_capacity(num_arms);
        for _ in 0..num_arms {
            ids.push(EvaluationId(self.next_id));
            self.next_id = self.next_id.saturating_add(1);
        }
        let (unit, tickets) = match &mut self.driver {
            CudaDriver::Single(tc) => {
                let prop = tc
                    .ask_seeded(step_seed, num_arms)
                    .map_err(ENNError::InvalidParameter)?;
                let u = Array2::from_shape_vec(
                    (num_arms, d),
                    prop.rows.into_iter().map(f64::from).collect(),
                )
                .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                (u, Vec::new())
            }
            CudaDriver::Morbo { inner, last_reg } => {
                let (reg, prop) = inner
                    .ask_seeded(step_seed, num_arms)
                    .map_err(ENNError::InvalidParameter)?;
                *last_reg = Some(reg);
                let u = Array2::from_shape_vec(
                    (num_arms, d),
                    prop.rows.into_iter().map(f64::from).collect(),
                )
                .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                (u, Vec::new())
            }
            CudaDriver::Regional(rc) => {
                let batches: Vec<baux_cuda::RegionalBatch> = rc
                    .ask_seeded(step_seed, num_arms)
                    .map_err(ENNError::InvalidParameter)?;
                let mut flat = Vec::with_capacity(num_arms * d);
                let mut tks = Vec::with_capacity(batches.len());
                let mut cursor = 0usize;
                for b in batches {
                    let k = b.proposal.num_arms;
                    let b_ids = ids[cursor..cursor + k].to_vec();
                    let b_rows: Vec<Vec<f32>> = b
                        .proposal
                        .rows
                        .chunks_exact(d)
                        .map(|c| c.to_vec())
                        .collect();
                    flat.extend(b.proposal.rows.into_iter().map(f64::from));
                    tks.push((b.ticket, b_ids, b_rows));
                    cursor += k;
                }
                let u = Array2::from_shape_vec((num_arms, d), flat)
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                (u, tks)
            }
        };
        self.pending = Some(CudaPending {
            ids,
            unit: unit.clone(),
            tickets,
        });
        self.telemetry.dt_gen = 0.0;
        self.telemetry.num_candidates = num_arms;
        Ok((self, unit, rng))
    }

    pub fn ask_natural(
        self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Self, Array2<f64>, Prng), ENNError> {
        super::codec::ask_domain(self, num_arms, rng, Self::ask, |e| &e.domain)
    }

    pub fn tell(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let d = self.domain.num_dim();
        if x.ncols() != d || x.nrows() != y.nrows() || y.ncols() == 0 {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), d],
                got: vec![y.nrows(), x.ncols()],
            });
        }
        let old_n = self.x_log.nrows();
        self.x_log = self.x_log.push_rows(x)?;
        self.y_log = self.y_log.push_rows(y)?;
        for i in 0..y.nrows() {
            let sc = y[[i, 0]];
            if self.best_idx.is_none() || BetterScore(sc) > BetterScore(self.best_val) {
                self.best_idx = Some(old_n + i);
                self.best_val = sc;
            }
        }
        let rows_f: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let y_f: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        let v_f: Option<Vec<f32>> = yvar.map(|yv| yv.iter().map(|&v| v as f32).collect());
        let pend = self.pending.take();
        match &mut self.driver {
            CudaDriver::Single(tc) => {
                tc.tell(&rows_f, &y_f, v_f.as_deref())
                    .map_err(ENNError::InvalidParameter)?;
                if self.has_surr && tc.len() >= 4 {
                    tc.fit_loo();
                }
            }
            CudaDriver::Morbo { inner, last_reg } => {
                let reg = last_reg.take().unwrap_or(0);
                inner
                    .tell(reg, &rows_f, &y_f, v_f.as_deref())
                    .map_err(ENNError::InvalidParameter)?;
            }
            CudaDriver::Regional(rc) => {
                if let Some(p) = pend {
                    let mut cursor = 0usize;
                    for (tk, b_ids, _) in p.tickets {
                        let k = b_ids.len();
                        let r_slice = &rows_f[cursor * d..(cursor + k) * d];
                        let o_slice = &y_f[cursor..cursor + k];
                        let v_slice = v_f.as_ref().map(|vs| &vs[cursor..cursor + k]);
                        rc.tell(tk, r_slice, o_slice, v_slice)
                            .map_err(ENNError::InvalidParameter)?;
                        cursor += k;
                    }
                }
            }
        }
        self.telemetry.dt_tell = 0.0;
        Ok((self, rng))
    }

    pub fn tell_natural(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let unit = self.domain.to_unit(x);
        self.tell(&unit.view(), y, yvar, rng)
    }

    pub fn complete_ids(
        mut self,
        ids: &[EvaluationId],
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let p = self.pending.take().ok_or_else(|| {
            ENNError::InvalidParameter("no pending CUDA evaluations to complete".into())
        })?;
        if ids.len() == p.ids.len() && ids == p.ids.as_slice() {
            self.pending = Some(p.clone());
            return self.tell(&p.unit.view(), y, yvar, rng);
        }
        let CudaDriver::Regional(ref mut rc) = self.driver else {
            return Err(ENNError::InvalidParameter(
                "partial ID completion requires multi-region CUDA optimizer".into(),
            ));
        };
        let mut rem_ids = Vec::new();
        let mut rem_tickets = Vec::new();
        for (tk, b_ids, b_rows) in p.tickets {
            if let Some(pos) = ids.iter().position(|&id| b_ids.contains(&id)) {
                let flat_r: Vec<f32> = b_rows.iter().flatten().copied().collect();
                let out_y = vec![y[[pos, 0]] as f32; b_ids.len()];
                let out_v = yvar.map(|yv| vec![yv[[pos, 0]] as f32; b_ids.len()]);
                rc.tell(tk, &flat_r, &out_y, out_v.as_deref())
                    .map_err(ENNError::InvalidParameter)?;
                let d = self.domain.num_dim();
                let u_arr = Array2::from_shape_vec(
                    (b_rows.len(), d),
                    flat_r.into_iter().map(f64::from).collect(),
                )
                .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                let y_sub = Array2::from_elem((b_rows.len(), 1), y[[pos, 0]]);
                let old_n = self.x_log.nrows();
                self.x_log = self.x_log.push_rows(&u_arr.view())?;
                self.y_log = self.y_log.push_rows(&y_sub.view())?;
                if self.best_idx.is_none() || BetterScore(y[[pos, 0]]) > BetterScore(self.best_val)
                {
                    self.best_idx = Some(old_n);
                    self.best_val = y[[pos, 0]];
                }
            } else {
                rem_ids.extend_from_slice(&b_ids);
                rem_tickets.push((tk, b_ids, b_rows));
            }
        }
        if !rem_ids.is_empty() {
            self.pending = Some(CudaPending {
                ids: rem_ids,
                unit: p.unit,
                tickets: rem_tickets,
            });
        }
        Ok((self, rng))
    }

    pub fn cancel_ids(mut self, ids: &[EvaluationId], rng: Prng) -> Result<(Self, Prng), ENNError> {
        let Some(p) = self.pending.take() else {
            return Err(ENNError::InvalidParameter(
                "no pending CUDA evaluations to cancel".into(),
            ));
        };
        if let CudaDriver::Regional(ref mut rc) = self.driver {
            let mut rem_ids = Vec::new();
            let mut rem_tickets = Vec::new();
            for (tk, b_ids, b_rows) in p.tickets {
                if b_ids.iter().any(|id| ids.contains(id)) {
                    rc.cancel(tk).map_err(ENNError::InvalidParameter)?;
                } else {
                    rem_ids.extend_from_slice(&b_ids);
                    rem_tickets.push((tk, b_ids, b_rows));
                }
            }
            if !rem_ids.is_empty() {
                self.pending = Some(CudaPending {
                    ids: rem_ids,
                    unit: p.unit,
                    tickets: rem_tickets,
                });
            }
        }
        Ok((self, rng))
    }

    pub fn restart_natural(
        self,
        _slot: usize,
        _center: &ArrayView1<f64>,
        rng: Prng,
    ) -> Result<(Self, Vec<EvaluationId>, Prng), ENNError> {
        Ok((self, Vec::new(), rng))
    }

    pub fn import_natural(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        self.tell_natural(x, y, yvar, rng)
    }
}
