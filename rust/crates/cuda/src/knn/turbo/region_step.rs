use std::sync::Arc;

use baux::semantics::key::Key;
use baux::semantics::neighbor::{ard_sides, region_bounds, simd_l2};
use baux::semantics::optimizer::portfolio::{
    RegionController, RegionTicket, RestartCenterSelection, RestartMemoryPolicy, SharingPolicy,
    contains_ball, contains_box, maximin_idx, retain_mask,
};
use baux::semantics::optimizer::trust_region::TurboState;
use baux::semantics::pool::eval_uniform;

use super::region_spec::{RegionalSpec, SlotMemory};
use super::regional::RegionalCuda;
use super::spec::warp_outcome;
use crate::capture::CudaResult;
use crate::knn::CudaIndex;
use crate::knn::pool::eff_weights;

fn slot_box(spec: &RegionalSpec, sm: &SlotMemory) -> (Vec<f64>, Vec<f64>) {
    let d = spec.base.num_dim;
    let mut sides = vec![1.0_f32; d];
    if spec.base.mods.weights.is_some() || spec.base.mods.scale_x.is_some() {
        let w = eff_weights(d, Some(&spec.base.mods));
        ard_sides::<f32>(&w, &mut sides);
    }
    let mut lo = vec![0.0_f32; d];
    let mut hi = vec![1.0_f32; d];
    region_bounds::<f32>(
        &sm.center,
        sm.state.length as f32,
        Some(&sides),
        &mut lo,
        &mut hi,
    );
    (
        lo.into_iter().map(f64::from).collect(),
        hi.into_iter().map(f64::from).collect(),
    )
}

fn restart_center(spec: &RegionalSpec, slots: &[SlotMemory], slot: usize, gen_id: u64) -> Vec<f32> {
    let d = spec.base.num_dim;
    let cands = spec.center_policy.candidates.max(1);
    let r_key = Key::new(spec.base.seed)
        .fold(0x7265_7374)
        .fold(slot as u64)
        .fold(gen_id);
    let lo = vec![0.0_f32; d];
    let hi = vec![1.0_f32; d];
    let mut cand_pts = vec![0.0_f64; cands * d];
    for c in 0..cands {
        for j in 0..d {
            cand_pts[c * d + j] = f64::from(eval_uniform::<f32>(r_key, &lo, &hi, c, j));
        }
    }
    let chosen = match spec.center_policy.selection {
        RestartCenterSelection::First => 0,
        RestartCenterSelection::Maximin => {
            let mut centers = vec![0.0_f64; spec.num_regions * d];
            let mut active = vec![true; spec.num_regions];
            active[slot] = false;
            for r in 0..spec.num_regions {
                for j in 0..d {
                    centers[r * d + j] = f64::from(slots[r].center[j]);
                }
            }
            maximin_idx(&cand_pts, &centers, &active, cands, spec.num_regions, d)
        }
    };
    cand_pts[chosen * d..(chosen + 1) * d]
        .iter()
        .map(|&v| v as f32)
        .collect()
}

fn share_pairs(spec: &RegionalSpec, slots: &[SlotMemory], row64: &[f64]) -> Vec<(f64, f64)> {
    let d = spec.base.num_dim;
    let mut pairs = Vec::with_capacity(spec.num_regions);
    for sm in slots.iter().take(spec.num_regions) {
        let (lb, ub) = slot_box(spec, sm);
        let pair = match spec.sharing {
            SharingPolicy::NearestCenter => {
                let c64: Vec<f64> = sm.center.iter().map(|&v| f64::from(v)).collect();
                (simd_l2(row64, &c64), f64::INFINITY)
            }
            SharingPolicy::BoxContain => (
                if contains_box(d, row64, &lb, &ub) {
                    0.0
                } else {
                    2.0
                },
                1.0,
            ),
            SharingPolicy::EllipsoidBall => (
                if contains_ball(d, row64, &lb, &ub) {
                    0.0
                } else {
                    2.0
                },
                1.0,
            ),
            SharingPolicy::OriginOnly => (2.0, 1.0),
        };
        pairs.push(pair);
    }
    pairs
}

impl RegionalCuda {
    fn retain_slot(&mut self, slot: usize) -> CudaResult<()> {
        let d = self.spec.base.num_dim;
        let (lb, ub) = slot_box(&self.spec, &self.slots[slot]);
        let pts_f64: Vec<f64> = self.all_rows.iter().map(|&v| f64::from(v)).collect();
        let total = self.all_y.len();
        let mut mask = vec![false; total];
        retain_mask(&pts_f64, &lb, &ub, self.spec.sharing, total, d, &mut mask);
        let yb = self.spec.base.mods.ybounds.as_deref();
        let slots_mut = Arc::make_mut(&mut self.slots);
        let sm = &mut slots_mut[slot];
        for (i, &keep) in mask.iter().enumerate() {
            if keep {
                let y = self.all_y[i];
                let v = self.has_var.then_some(self.all_v[i]);
                let (zy, zv) = warp_outcome(y, v, yb)?;
                sm.push_host(&self.all_rows[i * d..(i + 1) * d], y, zy, zv);
            }
        }
        Ok(())
    }

    fn restart_slot(&mut self, slot: usize) -> CudaResult<()> {
        let d = self.spec.base.num_dim;
        let gen_id = self.ledger.generation(slot).unwrap_or(0) + 1;
        let new_center = restart_center(&self.spec, &self.slots, slot, gen_id);
        let base_state = TurboState::for_dims(
            d,
            self.spec.base.num_arms.max(1),
            self.spec.base.initial_len,
            self.spec.base.min_len,
            self.spec.base.max_len,
            self.spec.base.failure_tol,
        );
        Arc::make_mut(&mut self.slots)[slot] = SlotMemory::fresh(new_center, base_state);

        if self.spec.memory == RestartMemoryPolicy::RetainRelevant && !self.all_y.is_empty() {
            self.retain_slot(slot)?;
        }
        if let Some(mode) = self.gpu_mode {
            let idx = CudaIndex::with_mode(d, &self.slots[slot].rows, mode)?;
            let scratch = idx.new_scratch()?;
            Arc::make_mut(&mut self.slots)[slot].gpu = Some((idx, Some(scratch)));
        }

        let inc = if self.slots[slot].raw_y.is_empty() {
            f64::NEG_INFINITY
        } else {
            f64::from(self.slots[slot].raw_y[self.slots[slot].inc_idx])
        };
        let (ledger, _) = self
            .ledger
            .clone()
            .restart(slot, inc)
            .map_err(|e| e.to_string())?;
        self.ledger = ledger;
        Ok(())
    }

    fn share_point(
        &mut self,
        origin: usize,
        row: &[f32],
        y: f32,
        zy: f32,
        zv: f32,
    ) -> CudaResult<()> {
        let row64: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
        let pairs = share_pairs(&self.spec, &self.slots, &row64);
        let mut routed = vec![0usize; self.spec.num_regions];
        let count = self
            .spec
            .sharing
            .route_slots(Some(origin), &pairs, &mut routed);
        for &target in &routed[..count] {
            Arc::make_mut(&mut self.slots)[target].admit(row, y, zy, zv)?;
            if let Ok((ledger, _)) = self.ledger.clone().adopt_shared(target, f64::from(y)) {
                self.ledger = ledger;
            }
        }
        Ok(())
    }

    pub fn tell(
        &mut self,
        ticket: RegionTicket,
        new_rows: &[f32],
        outcomes: &[f32],
        variances: Option<&[f32]>,
    ) -> CudaResult<bool> {
        self.ledger.validate(ticket).map_err(|e| e.to_string())?;
        let slot = ticket.region.slot;
        let d = self.spec.base.num_dim;
        if outcomes.is_empty() || new_rows.len() != outcomes.len() * d {
            return Err("RegionalCuda::tell shape mismatch".to_string());
        }
        if let Some(v) = variances
            && v.len() != outcomes.len()
        {
            return Err("RegionalCuda::tell variances mismatch".to_string());
        }

        let prev_best = if self.slots[slot].raw_y.is_empty() {
            f32::NEG_INFINITY
        } else {
            self.slots[slot].raw_y[self.slots[slot].inc_idx]
        };
        let yb = self.spec.base.mods.ybounds.clone();
        let mut rewards = Vec::with_capacity(outcomes.len());
        let mut improved = false;

        for (i, &y) in outcomes.iter().enumerate() {
            let row = &new_rows[i * d..(i + 1) * d];
            let v_in = variances.map(|v| v[i]);
            let (zy, zv) = warp_outcome(y, v_in, yb.as_deref())?;
            Arc::make_mut(&mut self.all_rows).extend_from_slice(row);
            Arc::make_mut(&mut self.all_y).push(y);
            Arc::make_mut(&mut self.all_v).push(zv);
            if variances.is_some() {
                self.has_var = true;
            }
            rewards.push(f64::from(y));
            if prev_best.is_finite() && y > prev_best {
                improved = true;
            }
            Arc::make_mut(&mut self.slots)[slot].admit(row, y, zy, zv)?;
            if self.spec.sharing != SharingPolicy::OriginOnly {
                self.share_point(slot, row, y, zy, zv)?;
            }
        }

        let inc = f64::from(self.slots[slot].raw_y[self.slots[slot].inc_idx]);
        self.ledger = self
            .ledger
            .clone()
            .complete(ticket, &rewards, inc)
            .map_err(|e| e.to_string())?;

        if self.spec.controller == RegionController::Turbo && prev_best.is_finite() {
            let slots_mut = Arc::make_mut(&mut self.slots);
            let (next_state, _, restarted) = slots_mut[slot].state.next_step(improved);
            slots_mut[slot].state = next_state;
            if restarted {
                self.restart_slot(slot)?;
            }
        }
        Ok(improved)
    }
}
