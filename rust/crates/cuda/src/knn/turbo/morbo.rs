use std::sync::Arc;

use baux::semantics::key::Key;
use baux::semantics::morbo::{self, RescalarizeMode};
use baux::semantics::neighbor::MetricKind;
use baux::semantics::optimizer::surrogate::BetterScore;
use baux::semantics::optimizer::trust_region as tr;

use super::spec::{self, RadiiCache, TurboSpec};
use crate::capture::CudaResult;
use crate::knn::pool::{self, FencedProposal, MorboSpec, PoolModifiers, ProposalHost};
use crate::knn::{CudaIndex, CudaKnnMode, CudaScratch};

#[derive(Clone, Debug)]
pub struct MorboRegion {
    pub state: tr::TurboState,
    pub weights: Vec<f32>,
    pub inc_idx: usize,
    pub best_val: f32,
    pub restarts: usize,
}

pub struct MorboCuda {
    pub spec: TurboSpec,
    pub num_metrics: usize,
    pub num_regions: usize,
    pub rescalarize: RescalarizeMode,
    pub alpha: f32,
    regions: Arc<Vec<MorboRegion>>,
    step: u32,
    rows: Arc<Vec<f32>>,
    raw_y: Arc<Vec<f32>>,
    latent_y: Arc<Vec<f32>>,
    latent_v: Arc<Vec<f32>>,
    has_var: bool,
    radii_cache: Option<Arc<RadiiCache>>,
    gpu: Option<(CudaIndex, Option<CudaScratch>)>,
}

unsafe impl Send for MorboCuda {}
unsafe impl Sync for MorboCuda {}

impl Clone for MorboCuda {
    fn clone(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            num_metrics: self.num_metrics,
            num_regions: self.num_regions,
            rescalarize: self.rescalarize,
            alpha: self.alpha,
            regions: Arc::clone(&self.regions),
            step: self.step,
            rows: Arc::clone(&self.rows),
            raw_y: Arc::clone(&self.raw_y),
            latent_y: Arc::clone(&self.latent_y),
            latent_v: Arc::clone(&self.latent_v),
            has_var: self.has_var,
            radii_cache: self.radii_cache.clone(),
            gpu: spec::clone_gpu(&self.gpu),
        }
    }
}

impl MorboCuda {
    pub fn new(
        turbo_spec: TurboSpec,
        num_metrics: usize,
        num_regions: usize,
        rescalarize: RescalarizeMode,
        alpha: f32,
    ) -> CudaResult<Self> {
        if turbo_spec.num_dim == 0 || num_metrics == 0 || num_regions == 0 {
            return Err("MorboCuda requires non-zero dims, metrics, and regions".to_string());
        }
        let base_state = tr::TurboState::for_dims(
            turbo_spec.num_dim,
            turbo_spec.num_arms.max(1),
            turbo_spec.initial_len,
            turbo_spec.min_len,
            turbo_spec.max_len,
            turbo_spec.failure_tol,
        );
        let root = Key::new(turbo_spec.seed).fold(0x6d6f_7262);
        let mut regions = Vec::with_capacity(num_regions);
        for r in 0..num_regions {
            let mut w = vec![0.0_f32; num_metrics];
            morbo::sample_simplex::<f32>(root.fold(r as u64), &mut w);
            regions.push(MorboRegion {
                state: base_state,
                weights: w,
                inc_idx: 0,
                best_val: f32::NEG_INFINITY,
                restarts: 0,
            });
        }
        Ok(Self {
            spec: turbo_spec,
            num_metrics,
            num_regions,
            rescalarize,
            alpha,
            regions: Arc::new(regions),
            step: 0,
            rows: Arc::new(Vec::new()),
            raw_y: Arc::new(Vec::new()),
            latent_y: Arc::new(Vec::new()),
            latent_v: Arc::new(Vec::new()),
            has_var: false,
            radii_cache: None,
            gpu: None,
        })
    }

    pub fn with_gpu(
        turbo_spec: TurboSpec,
        num_metrics: usize,
        num_regions: usize,
        rescalarize: RescalarizeMode,
        alpha: f32,
        mode: CudaKnnMode,
    ) -> CudaResult<Self> {
        let mut m = Self::new(turbo_spec, num_metrics, num_regions, rescalarize, alpha)?;
        let idx = CudaIndex::with_mode(m.spec.num_dim, &[], mode)?;
        let scratch = idx.new_scratch()?;
        m.gpu = Some((idx, Some(scratch)));
        Ok(m)
    }

    pub fn fork(&self) -> Self {
        self.clone()
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.rows, &other.rows)
            && Arc::ptr_eq(&self.raw_y, &other.raw_y)
            && Arc::ptr_eq(&self.regions, &other.regions)
    }

    pub fn rows(&self) -> &[f32] {
        &self.rows
    }

    pub fn outcomes(&self) -> &[f32] {
        &self.raw_y
    }

    pub fn tr_length(&self) -> f64 {
        self.regions.first().map_or(0.8, |r| r.state.length)
    }

    pub fn digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(128 + self.rows.len() * 4 + self.raw_y.len() * 4);
        buf.extend_from_slice(b"MorboCuda");
        buf.extend_from_slice(&self.spec.seed.to_le_bytes());
        buf.extend_from_slice(&self.step.to_le_bytes());
        buf.extend_from_slice(&(self.num_metrics as u64).to_le_bytes());
        buf.extend_from_slice(&(self.num_regions as u64).to_le_bytes());
        for reg in self.regions.iter() {
            buf.extend_from_slice(&reg.state.length.to_bits().to_le_bytes());
            buf.extend_from_slice(&(reg.restarts as u64).to_le_bytes());
            spec::push_reals(&mut buf, &reg.weights);
        }
        spec::push_reals(&mut buf, &self.rows);
        spec::push_reals(&mut buf, &self.raw_y);
        baux::artifact::blake3::hash(&buf)
    }

    pub fn len(&self) -> usize {
        if self.num_metrics == 0 {
            0
        } else {
            self.raw_y.len() / self.num_metrics
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn regions(&self) -> &[MorboRegion] {
        &self.regions
    }

    pub fn pareto_indices(&self) -> Vec<usize> {
        let n = self.len();
        if n == 0 {
            return Vec::new();
        }
        let mut ranks = vec![0_u32; n];
        morbo::nds_ranks::<f32>(&self.raw_y, n, self.num_metrics, &mut ranks);
        (0..n).filter(|&i| ranks[i] == 0).collect()
    }

    fn scalarized(&self, reg: usize) -> Vec<f32> {
        let n = self.len();
        let m = self.num_metrics;
        let mut y_min = vec![0.0_f32; m];
        let mut y_max = vec![1.0_f32; m];
        morbo::metric_ranges::<f32>(&self.raw_y, n, m, &mut y_min, &mut y_max);
        let mut scal = vec![0.0_f32; n];
        morbo::scalarize_slice::<f32>(
            &self.raw_y,
            n,
            m,
            &y_min,
            &y_max,
            &self.regions[reg].weights,
            self.alpha,
            true,
            &mut scal,
        );
        scal
    }

    fn refresh_incumbent(&mut self, reg: usize) {
        let n = self.len();
        if n == 0 {
            return;
        }
        let scal = self.scalarized(reg);
        let mut best_i = 0usize;
        for i in 1..n {
            if BetterScore(scal[i]) > BetterScore(scal[best_i]) {
                best_i = i;
            }
        }
        let regs = Arc::make_mut(&mut self.regions);
        regs[reg].inc_idx = best_i;
        regs[reg].best_val = scal[best_i];
    }

    fn prepare_region(
        &mut self,
        reg: usize,
    ) -> CudaResult<(tr::RoundPlan, Vec<f32>, PoolModifiers)> {
        if reg >= self.num_regions {
            return Err("MorboCuda region out of bounds".to_string());
        }
        let key = Key::new(self.spec.seed)
            .fold(u64::from(self.step))
            .fold(reg as u64);
        if self.rescalarize == RescalarizeMode::OnPropose {
            let regs = Arc::make_mut(&mut self.regions);
            morbo::sample_simplex::<f32>(key.fold(0x7265_7363), &mut regs[reg].weights);
        }
        self.refresh_incumbent(reg);

        let n = self.len();
        let d = self.spec.num_dim;
        let m = self.num_metrics;
        let center = if n == 0 {
            vec![0.5_f32; d]
        } else {
            let inc = self.regions[reg].inc_idx;
            self.rows[inc * d..(inc + 1) * d].to_vec()
        };

        let mut y_min = vec![0.0_f32; m];
        let mut y_max = vec![1.0_f32; m];
        if n > 0 {
            morbo::metric_ranges::<f32>(&self.raw_y, n, m, &mut y_min, &mut y_max);
        }
        let mut mods = self.spec.mods.clone();
        mods.scale_k = self.spec.scale_k();
        mods.inc_mean = self.regions[reg].best_val;
        mods.morbo = Some(MorboSpec {
            mode: self.rescalarize,
            alpha: self.alpha,
            y_min,
            y_max,
            weights: self.regions[reg].weights.clone(),
        });
        if MetricKind::from_metric(self.spec.metric) != MetricKind::Euclidean
            && mods.local_scales.is_none()
            && n > 0
        {
            let w = pool::eff_weights(d, Some(&mods));
            mods.local_scales = Some(RadiiCache::sync(
                &mut self.radii_cache,
                &self.rows,
                n,
                d,
                &w,
                mods.scale_k,
            ));
        }

        let acq = spec::fold_acq(self.spec.acquisition, key);
        let plan = if n < self.spec.warmup_obs {
            tr::RoundPlan::warmup_round(
                key,
                self.step,
                d,
                self.spec.num_candidates,
                self.spec.num_arms,
                spec::step_warmup(self.spec.warmup_kind, self.step, self.spec.num_candidates),
            )
        } else {
            tr::RoundPlan {
                key,
                step: self.step,
                num_dim: d,
                num_candidates: self.spec.num_candidates,
                num_arms: self.spec.num_arms,
                phase: tr::LifecyclePhase::Active {
                    sampler: spec::step_sampler(
                        self.spec.sampler,
                        self.step,
                        self.spec.num_candidates,
                    ),
                    surrogate: self.spec.surrogate_mode(),
                },
                acquisition: acq,
                region: tr::RegionPlan::Morbo {
                    state: self.regions[reg].state,
                    num_metrics: m,
                },
                forced_slot: None,
            }
        };
        Ok((plan, center, mods))
    }

    pub fn propose_fenced(&mut self, reg: usize) -> CudaResult<FencedProposal> {
        let (plan, center, mods) = self.prepare_region(reg)?;
        let inc = self.regions[reg].inc_idx;
        let var_opt = (self.spec.noise_aware && self.has_var).then_some(self.latent_v.as_slice());
        let m = self.num_metrics;
        let pair = self
            .gpu
            .as_mut()
            .ok_or_else(|| "MorboCuda::propose_fenced requires GPU index".to_string())?;
        let (idx, scratch) = spec::ensure_scratch(pair)?;
        let out = idx.propose_fenced(
            scratch,
            &plan,
            &center,
            &self.latent_y,
            var_opt,
            m,
            inc,
            Some(&mods),
        )?;
        self.step = self.step.wrapping_add(1);
        Ok(out)
    }

    pub fn ask_region(&mut self, reg: usize) -> CudaResult<ProposalHost> {
        let (plan, center, mods) = self.prepare_region(reg)?;
        if self.gpu.is_some() {
            let inc = self.regions[reg].inc_idx;
            let var_opt =
                (self.spec.noise_aware && self.has_var).then_some(self.latent_v.as_slice());
            let m = self.num_metrics;
            let pair = self.gpu.as_mut().expect("checked gpu");
            let (idx, scratch) = spec::ensure_scratch(pair)?;
            let fenced = idx.propose_fenced(
                scratch,
                &plan,
                &center,
                &self.latent_y,
                var_opt,
                m,
                inc,
                Some(&mods),
            )?;
            self.step = self.step.wrapping_add(1);
            return fenced.materialize(Some(&mods));
        }
        let var_opt = (self.spec.noise_aware && self.has_var).then_some(self.latent_v.as_slice());
        let out = pool::simulate_round(
            &self.rows,
            self.len(),
            &plan,
            &center,
            &self.latent_y,
            var_opt,
            self.num_metrics,
            self.regions[reg].inc_idx,
            Some(&mods),
        )?;
        self.step = self.step.wrapping_add(1);
        Ok(out)
    }

    pub fn ask_seeded(&mut self, seed: u64, arms: usize) -> CudaResult<(usize, ProposalHost)> {
        self.spec.seed = seed;
        self.spec.num_arms = arms.max(1);
        self.spec.num_candidates = self.spec.num_candidates.max(self.spec.num_arms);
        self.ask()
    }

    pub fn ask(&mut self) -> CudaResult<(usize, ProposalHost)> {
        let reg = (self.step as usize) % self.num_regions;
        let out = self.ask_region(reg)?;
        Ok((reg, out))
    }

    fn append_rows(
        &mut self,
        new_rows: &[f32],
        outcomes: &[f32],
        variances: Option<&[f32]>,
        count: usize,
    ) -> CudaResult<()> {
        let d = self.spec.num_dim;
        let m = self.num_metrics;
        let yb = self.spec.mods.ybounds.as_deref();
        let rows_mut = Arc::make_mut(&mut self.rows);
        let raw_mut = Arc::make_mut(&mut self.raw_y);
        let lat_y_mut = Arc::make_mut(&mut self.latent_y);
        let lat_v_mut = Arc::make_mut(&mut self.latent_v);
        for i in 0..count {
            rows_mut.extend_from_slice(&new_rows[i * d..(i + 1) * d]);
            for col in 0..m {
                let raw = outcomes[i * m + col];
                let raw_v = variances.map(|v| v[i * m + col]);
                let col_yb = yb.and_then(|b| b.get(col..col + 1));
                let (zy, zv) = spec::warp_outcome(raw, raw_v, col_yb)?;
                raw_mut.push(raw);
                lat_y_mut.push(zy);
                lat_v_mut.push(zv);
            }
            if variances.is_some() {
                self.has_var = true;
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
        Ok(())
    }

    pub fn tell(
        &mut self,
        reg: usize,
        new_rows: &[f32],
        outcomes: &[f32],
        variances: Option<&[f32]>,
    ) -> CudaResult<bool> {
        let d = self.spec.num_dim;
        let m = self.num_metrics;
        if reg >= self.num_regions {
            return Err("MorboCuda::tell region out of bounds".to_string());
        }
        if outcomes.is_empty() || outcomes.len() % m != 0 {
            return Err("MorboCuda::tell outcomes must be a multiple of num_metrics".to_string());
        }
        let count = outcomes.len() / m;
        if new_rows.len() != count * d {
            return Err("MorboCuda::tell rows length mismatch".to_string());
        }
        if let Some(v) = variances
            && v.len() != outcomes.len()
        {
            return Err("MorboCuda::tell variances length mismatch".to_string());
        }

        let prev_n = self.len();
        self.append_rows(new_rows, outcomes, variances, count)?;
        let total_n = self.len();
        let scal = self.scalarized(reg);
        let old_best = (0..prev_n)
            .map(|i| scal[i])
            .fold(f32::NEG_INFINITY, f32::max);
        let new_best = (prev_n..total_n)
            .map(|i| scal[i])
            .fold(f32::NEG_INFINITY, f32::max);
        let improved = prev_n > 0 && new_best > old_best;

        if total_n > self.spec.warmup_obs && prev_n > 0 {
            let regs = Arc::make_mut(&mut self.regions);
            let (next_state, _, restarted) = regs[reg].state.next_step(improved);
            regs[reg].state = next_state;
            if restarted {
                regs[reg].restarts += 1;
                if self.rescalarize == RescalarizeMode::OnRestart {
                    let r_key = Key::new(self.spec.seed)
                        .fold(0x7273_7472)
                        .fold(reg as u64)
                        .fold(regs[reg].restarts as u64);
                    morbo::sample_simplex::<f32>(r_key, &mut regs[reg].weights);
                }
            }
        }
        for r in 0..self.num_regions {
            self.refresh_incumbent(r);
        }
        Ok(improved)
    }
}
