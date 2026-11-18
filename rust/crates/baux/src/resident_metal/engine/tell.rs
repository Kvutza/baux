//! Observation ingestion, active-group commitment, and natural/FP16 tell paths
//! for `MetalEngine`.

use std::sync::Arc;
use std::time::Instant;

use ndarray::ArrayView2;

use super::super::{DeviceRow, RegionalProposal, RegionalSearch, regional_restarts};
use super::build::import_row;
use super::spec::obj_obs;
use super::{ArmOutcome, MetalEngine, PendingGroup, half_row, scalar_score, unit_row};
use crate::error::ENNError;
use crate::hash::Prng;
use crate::sense::BetterScore;
use crate::unified_opt::codec::decode_halves;

fn queue_restart(
    engine: &mut MetalEngine,
    s: &RegionalSearch,
    slot: usize,
) -> Result<(), ENNError> {
    if regional_restarts(s, slot).map_err(ENNError::InvalidParameter)? > 0 {
        let sg = Arc::make_mut(&mut engine.slot_gen);
        sg[slot] += 1;
        let gseq = sg[slot];
        Arc::make_mut(&mut engine.restarts).push((slot, gseq));
    }
    Ok(())
}

fn commit_active(
    mut engine: MetalEngine,
    prop: Box<RegionalProposal>,
    dev_rows: Vec<DeviceRow>,
    ids_len: usize,
    resolved: Vec<Option<ArmOutcome>>,
) -> Result<MetalEngine, ENNError> {
    let mut s = engine
        .search
        .take()
        .ok_or_else(|| ENNError::InvalidParameter("Metal search missing on commit".into()))?;
    let slot = prop.ticket().region.slot;
    let mut active_devs = Vec::new();
    let mut active_obs = Vec::new();
    let mut active_sel = Vec::new();
    for (i, slot_res) in resolved.iter().enumerate() {
        if let Some((y_row, yv_row)) = slot_res {
            let obs = obj_obs(y_row, yv_row.as_deref()).map_err(ENNError::InvalidParameter)?;
            active_devs.push(dev_rows[i].clone());
            active_obs.push(obs);
            if let Some(&cand_idx) = prop.proposal().selected_indices.get(i) {
                active_sel.push(cand_idx);
            }
        }
    }
    if active_obs.is_empty() {
        s = s.cancel(&prop).map_err(ENNError::InvalidParameter)?;
    } else if ids_len == 1 && active_obs.len() == 1 {
        let (next_s, _dec) = if active_obs[0].is_vector() {
            s.tell_objectives(&prop, active_obs[0])
                .map_err(ENNError::InvalidParameter)?
        } else {
            let ctrl = active_obs[0].control();
            s.tell(&prop, ctrl.mean, ctrl.variance)
                .map_err(ENNError::InvalidParameter)?
        };
        s = next_s;
        queue_restart(&mut engine, &s, slot)?;
    } else {
        let mut adj_prop = prop;
        if active_sel.len() == active_devs.len() {
            adj_prop.proposal.selected_indices = active_sel;
        }
        let (next_s, _dec) = s
            .tell_arms(&adj_prop, &active_devs, &active_obs)
            .map_err(ENNError::InvalidParameter)?;
        s = next_s;
        queue_restart(&mut engine, &s, slot)?;
    }
    engine.search = Some(s);
    Ok(engine)
}

fn ingest_rows(
    mut engine: MetalEngine,
    unit: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
) -> Result<MetalEngine, ENNError> {
    for i in 0..unit.nrows() {
        let u_row: Vec<f64> = unit.row(i).iter().map(|&v| v.clamp(0.0, 1.0)).collect();
        let h_row = half_row(&u_row);
        let y_row: Vec<f64> = y.row(i).to_vec();
        let yv_row: Option<Vec<f64>> = yvar.map(|yv| yv.row(i).to_vec());
        engine = engine.record_obs(&h_row, Some(&u_row), &y_row, yv_row.as_deref())?;
        if let Some(s) = engine.search.take() {
            let next_s = if engine.has_surr {
                let slot = i % s.len().max(1);
                import_row(s, slot, &h_row, &y_row, yv_row.as_deref())?
            } else {
                s
            };
            engine.search = Some(next_s);
        } else {
            Arc::make_mut(&mut engine.warm_buf).push((h_row, y_row, yv_row));
        }
    }
    if !engine.init_only && engine.search.is_none() && engine.warm_buf.len() >= engine.warmup_goal {
        engine = engine.finish_warmup()?;
    }
    Ok(engine)
}

impl MetalEngine {
    pub(super) fn record_obs(
        mut self,
        half: &[u16],
        unit_override: Option<&[f64]>,
        y_row: &[f64],
        yvar_row: Option<&[f64]>,
    ) -> Result<Self, ENNError> {
        let idx = self.x_log.nrows();
        let u_vec = match unit_override {
            Some(u) => u.to_vec(),
            None => unit_row(half),
        };
        self.x_log = self.x_log.clone().push_slice(&u_vec)?;
        self.y_log = self.y_log.clone().push_slice(y_row)?;
        let v_vec: Vec<f64> = match yvar_row {
            Some(vs) => vs.to_vec(),
            None => vec![0.0; y_row.len()],
        };
        self.yvar_log = self.yvar_log.clone().push_slice(&v_vec)?;
        let sc = if y_row.len() > 1 {
            scalar_score(y_row)
        } else {
            y_row.first().copied().unwrap_or(f64::NEG_INFINITY)
        };
        if self.best_idx.is_none() || BetterScore(sc) > BetterScore(self.best_val) {
            self.best_idx = Some(idx);
            self.best_val = sc;
            self.best_row = Arc::new(half.to_vec());
        }
        Ok(self)
    }

    pub(super) fn flush_groups(mut self) -> Result<Self, ENNError> {
        let old_groups = std::mem::take(Arc::make_mut(&mut self.pending));
        let mut kept = Vec::new();
        for group in old_groups {
            match group {
                PendingGroup::Warmup { .. } | PendingGroup::Replace { .. } => kept.push(group),
                PendingGroup::Active {
                    prop,
                    dev_rows,
                    ids,
                    halves,
                    resolved,
                    cancelled,
                } => {
                    let all_done = (0..ids.len()).all(|i| resolved[i].is_some() || cancelled[i]);
                    if !all_done {
                        kept.push(PendingGroup::Active {
                            prop,
                            dev_rows,
                            ids,
                            halves,
                            resolved,
                            cancelled,
                        });
                    } else {
                        self = commit_active(self, prop, dev_rows, ids.len(), resolved)?;
                    }
                }
            }
        }
        self.pending = Arc::new(kept);
        if !self.init_only && self.search.is_none() && self.warm_buf.len() >= self.warmup_goal {
            self = self.finish_warmup()?;
        }
        Ok(self)
    }

    /// Commit observations directly against issued FP16 `u16` rows without
    /// round-trip loss.
    pub fn tell_halves(
        self,
        rows: &[Vec<u16>],
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let d = self.domain.num_dim();
        if rows.len() != y.nrows() || rows.iter().any(|r| r.len() != d) {
            return Err(ENNError::InvalidShape {
                expected: vec![rows.len(), d],
                got: vec![y.nrows(), d],
            });
        }
        let mut p_ids = Vec::new();
        for g in self.pending.iter() {
            g.pending_ids(&mut p_ids);
        }
        if p_ids.len() == rows.len() && !p_ids.is_empty() {
            return Ok((self.complete_inner(&p_ids, y, yvar, None)?, rng));
        }
        let unit = decode_halves(rows, d);
        self.tell(&unit.view(), y, yvar, rng)
    }

    pub fn tell(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        mut rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let d = self.domain.num_dim();
        if x.ncols() != d || x.nrows() != y.nrows() || y.ncols() == 0 {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), d],
                got: vec![y.nrows(), x.ncols()],
            });
        }
        if x.iter().any(|v| !v.is_finite())
            || y.iter().any(|v| !v.is_finite())
            || yvar.is_some_and(|yv| {
                yv.dim() != y.dim() || yv.iter().any(|v| !v.is_finite() || *v < 0.0)
            })
        {
            return Err(ENNError::InvalidParameter(
                "observations and variances must be finite with matching shapes".into(),
            ));
        }
        let mut p_ids = Vec::new();
        for g in self.pending.iter() {
            g.pending_ids(&mut p_ids);
        }
        if p_ids.len() == x.nrows() && !p_ids.is_empty() {
            return Ok((self.complete_inner(&p_ids, y, yvar, Some(x))?, rng));
        }
        let t0 = Instant::now();
        if !self.pending.is_empty() {
            let (next_self, next_rng) = self.cancel_ids(&p_ids, rng)?;
            self = next_self;
            rng = next_rng;
        }
        self = ingest_rows(self, x, y, yvar)?;
        self.telemetry.dt_tell = t0.elapsed().as_secs_f64();
        Ok((self, rng))
    }

    pub fn tell_natural(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        if x.ncols() != self.domain.num_dim() || x.nrows() != y.nrows() {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), self.domain.num_dim()],
                got: vec![y.nrows(), x.ncols()],
            });
        }
        let unit = self.domain.to_unit(x);
        self.tell(&unit.view(), y, yvar, rng)
    }

    pub fn import_natural(
        self,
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
        let unit = self.domain.to_unit(x);
        let next = ingest_rows(self, &unit.view(), y, yvar)?;
        Ok((next, rng))
    }
}
