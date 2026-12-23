use std::sync::Arc;

use baux::semantics::key::Key;
use baux::semantics::neighbor::MetricKind;
use baux::semantics::optimizer::portfolio::{
    Allocation, RegionTicket, RegionalLedger, joint_select,
};
use baux::semantics::optimizer::surrogate::BetterScore;
use baux::semantics::optimizer::trust_region as tr;
use baux::semantics::pool::eval_uniform;

use super::region_spec::{RegionalBatch, RegionalSpec, SlotMemory};
use super::spec::{self, RadiiCache};
use crate::capture::CudaResult;
use crate::knn::pool::{self, ProposalHost};
use crate::knn::{CudaIndex, CudaKnnMode};

#[derive(Clone)]
pub struct RegionalCuda {
    pub spec: RegionalSpec,
    pub(super) ledger: RegionalLedger,
    pub(super) slots: Arc<Vec<SlotMemory>>,
    pub(super) all_rows: Arc<Vec<f32>>,
    pub(super) all_y: Arc<Vec<f32>>,
    pub(super) all_v: Arc<Vec<f32>>,
    pub(super) has_var: bool,
    pub(super) step: u32,
    pub(super) gpu_mode: Option<CudaKnnMode>,
}

unsafe impl Send for RegionalCuda {}
unsafe impl Sync for RegionalCuda {}

impl RegionalCuda {
    pub fn new(reg_spec: RegionalSpec) -> CudaResult<Self> {
        if reg_spec.base.num_dim == 0 || reg_spec.num_regions == 0 {
            return Err("RegionalCuda requires non-zero dims and regions".to_string());
        }
        let init_best = vec![f64::NEG_INFINITY; reg_spec.num_regions];
        let ledger =
            RegionalLedger::new(&init_best, reg_spec.allocation).map_err(|e| e.to_string())?;
        let base_state = tr::TurboState::for_dims(
            reg_spec.base.num_dim,
            reg_spec.base.num_arms.max(1),
            reg_spec.base.initial_len,
            reg_spec.base.min_len,
            reg_spec.base.max_len,
            reg_spec.base.failure_tol,
        );
        let root = Key::new(reg_spec.base.seed).fold(0x7265_6769);
        let lo = vec![0.0_f32; reg_spec.base.num_dim];
        let hi = vec![1.0_f32; reg_spec.base.num_dim];
        let mut slots = Vec::with_capacity(reg_spec.num_regions);
        for s in 0..reg_spec.num_regions {
            let center: Vec<f32> = (0..reg_spec.base.num_dim)
                .map(|j| eval_uniform::<f32>(root, &lo, &hi, s, j))
                .collect();
            slots.push(SlotMemory::fresh(center, base_state));
        }
        Ok(Self {
            spec: reg_spec,
            ledger,
            slots: Arc::new(slots),
            all_rows: Arc::new(Vec::new()),
            all_y: Arc::new(Vec::new()),
            all_v: Arc::new(Vec::new()),
            has_var: false,
            step: 0,
            gpu_mode: None,
        })
    }

    pub fn with_gpu(reg_spec: RegionalSpec, mode: CudaKnnMode) -> CudaResult<Self> {
        let mut reg = Self::new(reg_spec)?;
        reg.gpu_mode = Some(mode);
        for slot in Arc::make_mut(&mut reg.slots) {
            let idx = CudaIndex::with_mode(reg.spec.base.num_dim, &[], mode)?;
            let scratch = idx.new_scratch()?;
            slot.gpu = Some((idx, Some(scratch)));
        }
        Ok(reg)
    }

    pub fn fork(&self) -> Self {
        self.clone()
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.slots, &other.slots)
            && Arc::ptr_eq(&self.all_rows, &other.all_rows)
            && Arc::ptr_eq(&self.all_y, &other.all_y)
    }

    pub fn rows(&self) -> &[f32] {
        &self.all_rows
    }

    pub fn outcomes(&self) -> &[f32] {
        &self.all_y
    }

    pub fn tr_length(&self) -> f64 {
        self.slots.first().map_or(0.8, |s| s.state.length)
    }

    pub fn incumbent(&self) -> Option<(usize, &[f32], f32)> {
        if self.all_y.is_empty() {
            return None;
        }
        let d = self.spec.base.num_dim;
        let mut best_i = 0usize;
        for i in 1..self.all_y.len() {
            if BetterScore(self.all_y[i]) > BetterScore(self.all_y[best_i]) {
                best_i = i;
            }
        }
        Some((
            best_i,
            &self.all_rows[best_i * d..(best_i + 1) * d],
            self.all_y[best_i],
        ))
    }

    pub fn digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(128 + self.all_rows.len() * 4 + self.all_y.len() * 4);
        buf.extend_from_slice(b"RegionalCuda");
        buf.extend_from_slice(&self.spec.base.seed.to_le_bytes());
        buf.extend_from_slice(&self.step.to_le_bytes());
        buf.extend_from_slice(&(self.spec.num_regions as u64).to_le_bytes());
        for s in 0..self.spec.num_regions {
            buf.extend_from_slice(&self.ledger.generation(s).unwrap_or(0).to_le_bytes());
            buf.extend_from_slice(
                &u8::from(self.ledger.is_pending(s).unwrap_or(false)).to_le_bytes(),
            );
            buf.extend_from_slice(&self.slots[s].state.length.to_bits().to_le_bytes());
            spec::push_reals(&mut buf, &self.slots[s].center);
        }
        spec::push_reals(&mut buf, &self.all_rows);
        spec::push_reals(&mut buf, &self.all_y);
        baux::artifact::blake3::hash(&buf)
    }

    pub fn cancel(&mut self, ticket: RegionTicket) -> CudaResult<()> {
        self.ledger = self
            .ledger
            .clone()
            .retire(ticket)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn ask_seeded(&mut self, seed: u64, budget: usize) -> CudaResult<Vec<RegionalBatch>> {
        self.spec.base.seed = seed;
        self.ask(budget)
    }

    pub fn len(&self) -> usize {
        self.all_y.len()
    }

    pub fn is_empty(&self) -> bool {
        self.all_y.is_empty()
    }

    pub fn ledger(&self) -> &RegionalLedger {
        &self.ledger
    }

    pub fn slot_center(&self, slot: usize) -> Option<&[f32]> {
        self.slots.get(slot).map(|s| s.center.as_slice())
    }

    pub fn slot_len(&self, slot: usize) -> Option<usize> {
        self.slots.get(slot).map(|s| s.raw_y.len())
    }

    fn propose_slot(&mut self, slot: usize, arms: usize) -> CudaResult<ProposalHost> {
        let d = self.spec.base.num_dim;
        let n = self.slots[slot].raw_y.len();
        let key = Key::new(self.spec.base.seed)
            .fold(u64::from(self.step))
            .fold(slot as u64);
        let acq = spec::fold_acq(self.spec.base.acquisition, key);
        let cands = self.spec.base.num_candidates.max(arms);
        let plan = if n == 0 {
            tr::RoundPlan::warmup_round(
                key,
                self.step,
                d,
                cands,
                arms,
                spec::step_warmup(self.spec.base.warmup_kind, self.step, cands),
            )
        } else {
            tr::RoundPlan {
                key,
                step: self.step,
                num_dim: d,
                num_candidates: cands,
                num_arms: arms,
                phase: tr::LifecyclePhase::Active {
                    sampler: spec::step_sampler(self.spec.base.sampler, self.step, cands),
                    surrogate: self.spec.base.surrogate_mode(),
                },
                acquisition: acq,
                region: tr::RegionPlan::Single {
                    state: self.slots[slot].state,
                },
                forced_slot: None,
            }
        };
        let mut mods = self.spec.base.mods.clone();
        mods.scale_k = self.spec.base.scale_k();
        if n > 0 {
            mods.inc_mean = self.slots[slot].raw_y[self.slots[slot].inc_idx];
        }
        if MetricKind::from_metric(self.spec.base.metric) != MetricKind::Euclidean
            && mods.local_scales.is_none()
            && n > 0
        {
            let w = pool::eff_weights(d, Some(&mods));
            let sm = &mut Arc::make_mut(&mut self.slots)[slot];
            mods.local_scales = Some(RadiiCache::sync(
                &mut sm.radii_cache,
                &sm.rows,
                n,
                d,
                &w,
                mods.scale_k,
            ));
        }

        let use_noise = self.spec.base.noise_aware && self.has_var;
        if self.slots[slot].gpu.is_some() {
            let slots_mut = Arc::make_mut(&mut self.slots);
            let SlotMemory {
                latent_y,
                latent_v,
                center,
                inc_idx,
                gpu,
                ..
            } = &mut slots_mut[slot];
            let var_opt = use_noise.then_some(latent_v.as_slice());
            let pair = gpu.as_mut().expect("checked gpu");
            let (idx, scratch) = spec::ensure_scratch(pair)?;
            return idx.propose_pool(
                scratch,
                &plan,
                center,
                latent_y,
                var_opt,
                1,
                *inc_idx,
                Some(&mods),
            );
        }
        let sref = &self.slots[slot];
        let var_opt = use_noise.then_some(sref.latent_v.as_slice());
        pool::simulate_round(
            &sref.rows,
            n,
            &plan,
            &sref.center,
            &sref.latent_y,
            var_opt,
            1,
            sref.inc_idx,
            Some(&mods),
        )
    }

    fn joint_batch(
        &mut self,
        slot: usize,
        prop: &ProposalHost,
        local_arms: &[usize],
    ) -> CudaResult<RegionalBatch> {
        let d = self.spec.base.num_dim;
        let mut rows = Vec::with_capacity(local_arms.len() * d);
        let mut decisions = Vec::with_capacity(local_arms.len());
        let mut selected = Vec::with_capacity(local_arms.len());
        for (arm_i, &li) in local_arms.iter().enumerate() {
            rows.extend_from_slice(&prop.rows[li * d..(li + 1) * d]);
            let mut dec = prop.decisions[li];
            dec.arm = arm_i as u32;
            decisions.push(dec);
            selected.push(prop.selected[li]);
        }
        pool::snap_rows(&mut rows, local_arms.len(), d, Some(&self.spec.base.mods));
        let (ledger, ticket) = self.ledger.clone().issue(slot).map_err(|e| e.to_string())?;
        self.ledger = ledger;
        Ok(RegionalBatch {
            slot,
            ticket,
            proposal: ProposalHost {
                rows,
                decisions,
                selected,
                num_arms: local_arms.len(),
                num_dim: d,
                kind: prop.kind,
            },
        })
    }

    fn ask_joint(
        &mut self,
        total_arms: usize,
        eligible: &[bool],
    ) -> CudaResult<Vec<RegionalBatch>> {
        let mut flat_scores = Vec::new();
        let mut flat_regs = Vec::new();
        let mut slot_props: Vec<Option<ProposalHost>> = vec![None; self.spec.num_regions];
        for (slot, &ok) in eligible.iter().enumerate() {
            if !ok {
                continue;
            }
            let prop = self.propose_slot(slot, total_arms)?;
            for dec in &prop.decisions {
                flat_scores.push(dec.score);
                flat_regs.push(slot);
            }
            slot_props[slot] = Some(prop);
        }
        let mut winners = vec![0usize; total_arms];
        let j_key = Key::new(self.spec.base.seed).fold(u64::from(self.step));
        let picked = joint_select::<f32>(&flat_scores, &flat_regs, eligible, j_key, &mut winners);

        let mut per_slot: Vec<Vec<usize>> = vec![Vec::new(); self.spec.num_regions];
        let mut cursor = 0usize;
        for (slot, prop_opt) in slot_props.iter().enumerate() {
            if let Some(prop) = prop_opt {
                let count = prop.num_arms;
                for &w in &winners[..picked] {
                    if w >= cursor && w < cursor + count {
                        per_slot[slot].push(w - cursor);
                    }
                }
                cursor += count;
            }
        }
        let mut out = Vec::new();
        for (slot, local_arms) in per_slot.into_iter().enumerate() {
            if local_arms.is_empty() {
                continue;
            }
            let prop = slot_props[slot].as_ref().expect("present");
            out.push(self.joint_batch(slot, prop, &local_arms)?);
        }
        Ok(out)
    }

    pub fn ask(&mut self, budget: usize) -> CudaResult<Vec<RegionalBatch>> {
        let total_arms = budget.max(1);
        let eligible: Vec<bool> = (0..self.spec.num_regions)
            .map(|s| !self.ledger.is_pending(s).unwrap_or(true))
            .collect();
        if !eligible.iter().any(|&e| e) {
            return Err("no eligible region slots available".to_string());
        }
        if self.spec.allocation == Allocation::JointAcquisition {
            let out = self.ask_joint(total_arms, &eligible)?;
            self.step = self.step.wrapping_add(1);
            return Ok(out);
        }
        let utility: Vec<f64> = (0..self.spec.num_regions)
            .map(|s| {
                let b = self.ledger.best(s).unwrap_or(f64::NEG_INFINITY);
                if b.is_finite() { b } else { 0.0 }
            })
            .collect();
        let batches = self
            .ledger
            .allocate_with(total_arms, &eligible, &utility)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(batches.len());
        for b in batches {
            let prop = self.propose_slot(b.region, b.len)?;
            let (ledger, ticket) = self
                .ledger
                .clone()
                .issue(b.region)
                .map_err(|e| e.to_string())?;
            self.ledger = ledger;
            out.push(RegionalBatch {
                slot: b.region,
                ticket,
                proposal: prop,
            });
        }
        self.step = self.step.wrapping_add(1);
        Ok(out)
    }
}
