//! Evaluation-ID completion, cancellation, and regional restarts for
//! `MetalEngine`.

use std::sync::Arc;
use std::time::Instant;

use ndarray::{ArrayView1, ArrayView2, Axis};

use super::{MetalEngine, PendingGroup, half_row};
use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::EvaluationId;

enum CompleteAction {
    Warmup(Vec<u16>),
    Replace(usize, u64, Vec<u16>),
    Active(Vec<u16>),
}

fn validate_outcomes(
    ids: &[EvaluationId],
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
) -> Result<(), ENNError> {
    if ids.is_empty() || y.nrows() != ids.len() || y.ncols() == 0 {
        return Err(ENNError::InvalidParameter(
            "ID completion requires non-empty matching outcomes".into(),
        ));
    }
    if let Some(yv) = yvar
        && yv.dim() != y.dim()
    {
        return Err(ENNError::InvalidShape {
            expected: vec![y.nrows(), y.ncols()],
            got: vec![yv.nrows(), yv.ncols()],
        });
    }
    if y.iter().any(|v| !v.is_finite())
        || yvar.is_some_and(|yv| yv.iter().any(|v| !v.is_finite() || *v < 0.0))
    {
        return Err(ENNError::InvalidParameter(
            "observations and variances must be finite (and variances >= 0)".into(),
        ));
    }
    Ok(())
}

fn check_pending(groups: &[PendingGroup], ids: &[EvaluationId]) -> Result<(), ENNError> {
    let mut seen = std::collections::HashSet::with_capacity(ids.len());
    for &id in ids {
        if !seen.insert(id) || !groups.iter().any(|g| g.contains_id(id)) {
            return Err(ENNError::InvalidParameter(format!(
                "evaluation ID {} is not pending in this optimizer state",
                id.0
            )));
        }
    }
    Ok(())
}

fn take_pending(
    groups: &mut Vec<PendingGroup>,
    target_id: EvaluationId,
    y_row: &[f64],
    yv_row: Option<&[f64]>,
) -> CompleteAction {
    let pos = groups
        .iter()
        .position(|g| g.contains_id(target_id))
        .expect("verified pending id");
    match &mut groups[pos] {
        PendingGroup::Warmup { .. } => {
            let PendingGroup::Warmup { half, .. } = groups.remove(pos) else {
                unreachable!()
            };
            CompleteAction::Warmup(half)
        }
        PendingGroup::Replace { .. } => {
            let PendingGroup::Replace {
                slot, gseq, half, ..
            } = groups.remove(pos)
            else {
                unreachable!()
            };
            CompleteAction::Replace(slot, gseq, half)
        }
        PendingGroup::Active {
            ids: g_ids,
            halves,
            resolved,
            ..
        } => {
            let arm_pos = g_ids.iter().position(|&id| id == target_id).unwrap();
            let half = halves[arm_pos].clone();
            resolved[arm_pos] = Some((y_row.to_vec(), yv_row.map(<[f64]>::to_vec)));
            CompleteAction::Active(half)
        }
    }
}

fn collect_abandoned(groups: &[PendingGroup], slot: usize) -> Vec<EvaluationId> {
    let mut abandoned = Vec::new();
    for g in groups {
        match g {
            PendingGroup::Replace { slot: s, id, .. } if *s == slot => abandoned.push(*id),
            PendingGroup::Active {
                prop,
                ids,
                resolved,
                cancelled,
                ..
            } if prop.ticket().region.slot == slot => {
                for (i, &id) in ids.iter().enumerate() {
                    if resolved[i].is_none() && !cancelled[i] {
                        abandoned.push(id);
                    }
                }
            }
            _ => {}
        }
    }
    abandoned
}

impl MetalEngine {
    pub(super) fn complete_inner(
        mut self,
        ids: &[EvaluationId],
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        unit_override: Option<&ArrayView2<f64>>,
    ) -> Result<Self, ENNError> {
        validate_outcomes(ids, y, yvar)?;
        let t0 = Instant::now();
        check_pending(&self.pending, ids)?;
        for (row_idx, &target_id) in ids.iter().enumerate() {
            let y_row: Vec<f64> = y.row(row_idx).to_vec();
            let yv_row: Option<Vec<f64>> = yvar.map(|yv| yv.row(row_idx).to_vec());
            let u_opt: Option<Vec<f64>> = unit_override.map(|u| u.row(row_idx).to_vec());
            let action = take_pending(
                Arc::make_mut(&mut self.pending),
                target_id,
                &y_row,
                yv_row.as_deref(),
            );
            match action {
                CompleteAction::Warmup(half) => {
                    self = self.record_obs(&half, u_opt.as_deref(), &y_row, yv_row.as_deref())?;
                    Arc::make_mut(&mut self.warm_buf).push((half, y_row, yv_row));
                }
                CompleteAction::Replace(slot, gseq, half) => {
                    self = self.record_obs(&half, u_opt.as_deref(), &y_row, yv_row.as_deref())?;
                    let st = self.make_region(&half, slot, gseq, &y_row, yv_row.as_deref())?;
                    let s = self.search.take().ok_or_else(|| {
                        ENNError::InvalidParameter("Metal search missing on restart".into())
                    })?;
                    self.search = Some(s.restart(slot, st).map_err(ENNError::InvalidParameter)?);
                }
                CompleteAction::Active(half) => {
                    self = self.record_obs(&half, u_opt.as_deref(), &y_row, yv_row.as_deref())?;
                }
            }
        }
        self = self.flush_groups()?;
        self.telemetry.dt_tell = t0.elapsed().as_secs_f64();
        Ok(self)
    }

    pub fn complete_ids(
        self,
        ids: &[EvaluationId],
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        Ok((self.complete_inner(ids, y, yvar, None)?, rng))
    }

    pub fn cancel_ids(mut self, ids: &[EvaluationId], rng: Prng) -> Result<(Self, Prng), ENNError> {
        if ids.is_empty() {
            return Err(ENNError::InvalidParameter(
                "cancel_ids requires at least one evaluation ID".into(),
            ));
        }
        check_pending(&self.pending, ids)?;
        for &target_id in ids {
            let groups = Arc::make_mut(&mut self.pending);
            let pos = groups
                .iter()
                .position(|g| g.contains_id(target_id))
                .expect("verified pending id");
            match &mut groups[pos] {
                PendingGroup::Warmup { .. } => {
                    groups.remove(pos);
                }
                PendingGroup::Replace { .. } => {
                    let PendingGroup::Replace { slot, gseq, .. } = groups.remove(pos) else {
                        unreachable!()
                    };
                    Arc::make_mut(&mut self.restarts).push((slot, gseq));
                }
                PendingGroup::Active {
                    ids: g_ids,
                    cancelled,
                    ..
                } => {
                    let arm_pos = g_ids.iter().position(|&id| id == target_id).unwrap();
                    cancelled[arm_pos] = true;
                }
            }
        }
        self = self.flush_groups()?;
        Ok((self, rng))
    }

    pub fn restart_natural(
        mut self,
        slot: usize,
        center: &ArrayView1<f64>,
        mut rng: Prng,
    ) -> Result<(Self, Vec<EvaluationId>, Prng), ENNError> {
        let d = self.domain.num_dim();
        if center.len() != d {
            return Err(ENNError::InvalidShape {
                expected: vec![d],
                got: vec![center.len()],
            });
        }
        if slot >= self.reg_spec.count {
            return Err(ENNError::InvalidParameter(format!(
                "region slot {slot} out of range 0..{}",
                self.reg_spec.count
            )));
        }
        if self.search.is_none() {
            return Err(ENNError::InvalidParameter(
                "regional restart requires completed warm-up".into(),
            ));
        }
        let nat_mat = center.to_owned().insert_axis(Axis(0));
        let unit = self.domain.to_unit(&nat_mat.view());
        if unit
            .iter()
            .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        {
            return Err(ENNError::InvalidParameter(
                "regional restart center must lie within domain bounds".into(),
            ));
        }
        let abandoned = collect_abandoned(&self.pending, slot);
        if !abandoned.is_empty() {
            let (next_self, next_rng) = self.cancel_ids(&abandoned, rng)?;
            self = next_self;
            rng = next_rng;
        }
        Arc::make_mut(&mut self.restarts).retain(|&(rs, _)| rs != slot);
        let sg = Arc::make_mut(&mut self.slot_gen);
        sg[slot] += 1;
        let gseq = sg[slot];
        let u_vec: Vec<f64> = unit.row(0).to_vec();
        let h_row = half_row(&u_vec);
        let n_obj = self.y_log.ncols().max(1);
        let init_sc = if self.best_val.is_finite() {
            vec![self.best_val; n_obj]
        } else {
            vec![0.0; n_obj]
        };
        let st = self.make_region(&h_row, slot, gseq, &init_sc, None)?;
        let s = self.search.take().expect("checked search");
        self.search = Some(s.restart(slot, st).map_err(ENNError::InvalidParameter)?);
        Ok((self, abandoned, rng))
    }
}
