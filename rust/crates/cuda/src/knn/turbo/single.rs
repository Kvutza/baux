use std::sync::Arc;

use baux::semantics::key::Key;
use baux::semantics::neighbor::{MetricKind, ard_dist};
use baux::semantics::optimizer::surrogate::{BetterScore, loo_slice};
use baux::semantics::optimizer::trust_region as tr;

use super::spec::{self, RadiiCache, TurboMode, TurboSpec};
use crate::capture::CudaResult;
use crate::knn::pool::{self, FencedProposal, PoolModifiers, ProposalHost};
use crate::knn::{CudaIndex, CudaKnnMode, CudaScratch};

pub struct TurboCuda {
    pub spec: TurboSpec,
    state: tr::TurboState,
    step: u32,
    rows: Arc<Vec<f32>>,
    raw_y: Arc<Vec<f32>>,
    latent_y: Arc<Vec<f32>>,
    latent_v: Arc<Vec<f32>>,
    has_var: bool,
    inc_idx: usize,
    radii_cache: Option<Arc<RadiiCache>>,
    gpu: Option<(CudaIndex, Option<CudaScratch>)>,
}

unsafe impl Send for TurboCuda {}
unsafe impl Sync for TurboCuda {}

impl Clone for TurboCuda {
    fn clone(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            state: self.state,
            step: self.step,
            rows: Arc::clone(&self.rows),
            raw_y: Arc::clone(&self.raw_y),
            latent_y: Arc::clone(&self.latent_y),
            latent_v: Arc::clone(&self.latent_v),
            has_var: self.has_var,
            inc_idx: self.inc_idx,
            radii_cache: self.radii_cache.clone(),
            gpu: spec::clone_gpu(&self.gpu),
        }
    }
}

impl TurboCuda {
    pub fn new(turbo_spec: TurboSpec) -> CudaResult<Self> {
        if turbo_spec.num_dim == 0 || turbo_spec.num_candidates == 0 || turbo_spec.num_arms == 0 {
            return Err("TurboCuda dimensions, candidates, and arms must be non-zero".to_string());
        }
        if turbo_spec.num_arms > turbo_spec.num_candidates {
            return Err("TurboCuda num_arms cannot exceed num_candidates".to_string());
        }
        let state = tr::TurboState::for_dims(
            turbo_spec.num_dim,
            turbo_spec.num_arms,
            turbo_spec.initial_len,
            turbo_spec.min_len,
            turbo_spec.max_len,
            turbo_spec.failure_tol,
        );
        Ok(Self {
            spec: turbo_spec,
            state,
            step: 0,
            rows: Arc::new(Vec::new()),
            raw_y: Arc::new(Vec::new()),
            latent_y: Arc::new(Vec::new()),
            latent_v: Arc::new(Vec::new()),
            has_var: false,
            inc_idx: 0,
            radii_cache: None,
            gpu: None,
        })
    }

    pub fn with_gpu(turbo_spec: TurboSpec, mode: CudaKnnMode) -> CudaResult<Self> {
        let mut opt = Self::new(turbo_spec)?;
        let idx = CudaIndex::with_mode(opt.spec.num_dim, &[], mode)?;
        let scratch = idx.new_scratch()?;
        opt.gpu = Some((idx, Some(scratch)));
        Ok(opt)
    }

    pub(super) fn has_radii(&self) -> bool {
        self.radii_cache.is_some()
    }

    pub fn fork(&self) -> Self {
        self.clone()
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.rows, &other.rows) && Arc::ptr_eq(&self.raw_y, &other.raw_y)
    }

    pub fn rows(&self) -> &[f32] {
        &self.rows
    }

    pub fn outcomes(&self) -> &[f32] {
        &self.raw_y
    }

    pub fn tr_length(&self) -> f64 {
        self.state.length
    }

    pub fn digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(128 + self.rows.len() * 4 + self.raw_y.len() * 4);
        buf.extend_from_slice(b"TurboCuda");
        buf.extend_from_slice(&self.spec.seed.to_le_bytes());
        buf.extend_from_slice(&self.step.to_le_bytes());
        buf.extend_from_slice(&self.state.length.to_bits().to_le_bytes());
        buf.extend_from_slice(&(self.state.successes as u64).to_le_bytes());
        buf.extend_from_slice(&(self.state.failures as u64).to_le_bytes());
        buf.extend_from_slice(&(self.inc_idx as u64).to_le_bytes());
        spec::push_reals(&mut buf, &self.rows);
        spec::push_reals(&mut buf, &self.raw_y);
        baux::artifact::blake3::hash(&buf)
    }

    pub fn len(&self) -> usize {
        self.raw_y.len()
    }

    pub fn is_empty(&self) -> bool {
        self.raw_y.is_empty()
    }

    pub fn step(&self) -> u32 {
        self.step
    }

    pub fn state(&self) -> tr::TurboState {
        self.state
    }

    pub fn incumbent(&self) -> Option<(usize, &[f32], f32)> {
        if self.raw_y.is_empty() {
            None
        } else {
            let d = self.spec.num_dim;
            Some((
                self.inc_idx,
                &self.rows[self.inc_idx * d..(self.inc_idx + 1) * d],
                self.raw_y[self.inc_idx],
            ))
        }
    }

    pub fn plan(&self) -> tr::RoundPlan {
        let key = Key::new(self.spec.seed).fold(u64::from(self.step));
        let acq = spec::fold_acq(self.spec.acquisition, key);
        if self.len() < self.spec.warmup_obs || self.spec.mode == TurboMode::LhdOnly {
            let kind = if self.spec.mode == TurboMode::LhdOnly {
                tr::WarmupKind::Lhd
            } else {
                spec::step_warmup(self.spec.warmup_kind, self.step, self.spec.num_candidates)
            };
            return tr::RoundPlan::warmup_round(
                key,
                self.step,
                self.spec.num_dim,
                self.spec.num_candidates,
                self.spec.num_arms,
                kind,
            );
        }
        let sampler = spec::step_sampler(self.spec.sampler, self.step, self.spec.num_candidates);
        tr::RoundPlan {
            key,
            step: self.step,
            num_dim: self.spec.num_dim,
            num_candidates: self.spec.num_candidates,
            num_arms: self.spec.num_arms,
            phase: tr::LifecyclePhase::Active {
                sampler,
                surrogate: self.spec.surrogate_mode(),
            },
            acquisition: acq,
            region: if self.spec.mode == TurboMode::LhdOnly {
                tr::RegionPlan::Global {
                    state: tr::NoTrustState::new(),
                }
            } else {
                tr::RegionPlan::Single { state: self.state }
            },
            forced_slot: None,
        }
    }

    fn round_mods(&mut self) -> PoolModifiers {
        let mut m = self.spec.mods.clone();
        m.scale_k = self.spec.scale_k();
        if !self.raw_y.is_empty() {
            m.inc_mean = self.raw_y[self.inc_idx];
        }
        if MetricKind::from_metric(self.spec.metric) != MetricKind::Euclidean
            && m.local_scales.is_none()
            && !self.raw_y.is_empty()
        {
            let w = pool::eff_weights(self.spec.num_dim, Some(&m));
            let n = self.len();
            m.local_scales = Some(RadiiCache::sync(
                &mut self.radii_cache,
                &self.rows,
                n,
                self.spec.num_dim,
                &w,
                m.scale_k,
            ));
        }
        m
    }

    pub fn fit_loo(&mut self) {
        let n = self.len();
        if n < 4 {
            return;
        }
        let d = self.spec.num_dim;
        let w = pool::eff_weights(d, Some(&self.spec.mods));
        let mut dist_mat = vec![0.0_f32; n * n];
        for i in 0..n {
            let ri = &self.rows[i * d..(i + 1) * d];
            for j in (i + 1)..n {
                let rj = &self.rows[j * d..(j + 1) * d];
                let d2 = ard_dist::<f32>(ri, rj, &w);
                dist_mat[i * n + j] = d2;
                dist_mat[j * n + i] = d2;
            }
        }
        let held: Vec<usize> = (0..n).collect();
        let k = self.spec.neighbors.min(n - 1).max(1);
        let mut best_ll = f32::NEG_INFINITY;
        let mut best_pair = (self.spec.epistemic, self.spec.aleatoric);
        for &epi in &[0.01_f32, 0.05, 0.2, 1.0] {
            for &ale in &[0.005_f32, 0.05, 0.2] {
                let ll = loo_slice::<f32>(
                    self.spec.metric,
                    self.spec.law,
                    &dist_mat,
                    &self.latent_y,
                    &self.latent_v,
                    &held,
                    k,
                    epi,
                    ale,
                    self.spec.y_scale,
                    self.spec.noise_aware && self.has_var,
                );
                if ll.is_finite() && ll > best_ll {
                    best_ll = ll;
                    best_pair = (epi, ale);
                }
            }
        }
        self.spec.epistemic = best_pair.0;
        self.spec.aleatoric = best_pair.1;
    }

    pub fn propose_fenced(&mut self) -> CudaResult<FencedProposal> {
        let plan = self.plan();
        let d = self.spec.num_dim;
        let center = if self.raw_y.is_empty() {
            vec![0.5_f32; d]
        } else {
            self.rows[self.inc_idx * d..(self.inc_idx + 1) * d].to_vec()
        };
        let mods = self.round_mods();
        let var_opt = (self.spec.noise_aware && self.has_var).then_some(self.latent_v.as_slice());
        let pair = self
            .gpu
            .as_mut()
            .ok_or_else(|| "TurboCuda::propose_fenced requires GPU index (with_gpu)".to_string())?;
        let (idx, scratch) = spec::ensure_scratch(pair)?;
        let out = idx.propose_fenced(
            scratch,
            &plan,
            &center,
            &self.latent_y,
            var_opt,
            1,
            self.inc_idx,
            Some(&mods),
        )?;
        self.step = self.step.wrapping_add(1);
        Ok(out)
    }

    pub fn ask_seeded(&mut self, seed: u64, arms: usize) -> CudaResult<ProposalHost> {
        self.spec.seed = seed;
        self.spec.num_arms = arms.max(1);
        self.spec.num_candidates = self.spec.num_candidates.max(self.spec.num_arms);
        self.ask()
    }

    pub fn ask(&mut self) -> CudaResult<ProposalHost> {
        let mods = self.round_mods();
        if self.gpu.is_some() {
            let fenced = self.propose_fenced()?;
            return fenced.materialize(Some(&mods));
        }
        let plan = self.plan();
        let d = self.spec.num_dim;
        let center = if self.raw_y.is_empty() {
            vec![0.5_f32; d]
        } else {
            self.rows[self.inc_idx * d..(self.inc_idx + 1) * d].to_vec()
        };
        let var_opt = (self.spec.noise_aware && self.has_var).then_some(self.latent_v.as_slice());
        let out = pool::simulate_round(
            &self.rows,
            self.len(),
            &plan,
            &center,
            &self.latent_y,
            var_opt,
            1,
            self.inc_idx,
            Some(&mods),
        )?;
        self.step = self.step.wrapping_add(1);
        Ok(out)
    }

    pub fn tell(
        &mut self,
        new_rows: &[f32],
        outcomes: &[f32],
        variances: Option<&[f32]>,
    ) -> CudaResult<bool> {
        let d = self.spec.num_dim;
        if outcomes.is_empty() || new_rows.len() != outcomes.len() * d {
            return Err("TurboCuda::tell shape mismatch".to_string());
        }
        if let Some(v) = variances
            && v.len() != outcomes.len()
        {
            return Err("TurboCuda::tell variances length mismatch".to_string());
        }
        let prev_best = if self.raw_y.is_empty() {
            f32::NEG_INFINITY
        } else {
            self.raw_y[self.inc_idx]
        };
        let yb = self.spec.mods.ybounds.as_deref();
        let mut improved = false;
        let rows_mut = Arc::make_mut(&mut self.rows);
        let raw_mut = Arc::make_mut(&mut self.raw_y);
        let lat_y_mut = Arc::make_mut(&mut self.latent_y);
        let lat_v_mut = Arc::make_mut(&mut self.latent_v);
        for (i, &y) in outcomes.iter().enumerate() {
            let v_in = variances.map(|v| v[i]);
            let (zy, zv) = spec::warp_outcome(y, v_in, yb)?;
            let idx = raw_mut.len();
            rows_mut.extend_from_slice(&new_rows[i * d..(i + 1) * d]);
            raw_mut.push(y);
            lat_y_mut.push(zy);
            lat_v_mut.push(zv);
            if variances.is_some() {
                self.has_var = true;
            }
            if idx == 0 || BetterScore(y) > BetterScore(raw_mut[self.inc_idx]) {
                self.inc_idx = idx;
            }
            if prev_best.is_finite() && y > prev_best {
                improved = true;
            }
        }
        if let Some((gpu_idx, scratch_opt)) = self.gpu.take() {
            let mut scratch = match scratch_opt {
                Some(s) => s,
                None => gpu_idx.new_scratch()?,
            };
            let next_idx = gpu_idx.add(&mut scratch, new_rows)?;
            self.gpu = Some((next_idx, Some(scratch)));
        }
        if self.len() > self.spec.warmup_obs
            && self.spec.mode != TurboMode::LhdOnly
            && prev_best.is_finite()
        {
            let (next_state, _, _) = self.state.next_step(improved);
            self.state = next_state;
        }
        Ok(improved)
    }
}
