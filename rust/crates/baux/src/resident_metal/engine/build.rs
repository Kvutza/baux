//! Construction, resident region initialization, and warmup completion for
//! `MetalEngine`.

use std::sync::Arc;

use super::super as rm;
use super::spec;
use super::{MetalEngine, WarmObservation, lhd_rows, restart_seed, scalar_score};
use crate::candidates::CandidateSampler;
use crate::config;
use crate::coordinate::DomainFrame;
use crate::error::ENNError;
use crate::hash::Key;
use crate::optimizer::{Strategy, Telemetry};
use crate::proposal_distribution::ProposalDistribution;
use crate::scratch::ImLog;
use crate::sense::BetterScore;
use crate::trust_region::TrustRegionConfig;

fn unpack_strategy(
    strategy: Strategy,
    num_dim: usize,
) -> (
    bool,
    bool,
    config::InitStrategy,
    usize,
    config::RegionalSearchSpec,
) {
    match strategy {
        Strategy::Init(s) => (
            true,
            false,
            s.strategy_type,
            s.num_init,
            spec::default_reg(num_dim, 1),
        ),
        Strategy::Turbo(_) => (
            false,
            false,
            config::InitStrategy::LHD,
            0,
            spec::default_reg(num_dim, 1),
        ),
        Strategy::Hybrid { init, in_init, .. } => (
            false,
            false,
            init.strategy_type,
            if in_init { init.num_init } else { 0 },
            spec::default_reg(num_dim, 1),
        ),
        Strategy::Experimental(s) => (
            false,
            true,
            s.init.strategy_type,
            if s.in_init { s.init.num_init } else { 0 },
            spec::convert_multi(&s.multi_tr.config),
        ),
    }
}

fn region_sampler(
    engine: &MetalEngine,
    st: rm::SearchState,
    n_obj: usize,
) -> Result<rm::SearchState, ENNError> {
    if engine.single_state {
        return Ok(st);
    }
    let st = if engine.explicit_dist {
        st.configure_sampler(
            rm::ResidentSampler::from_distribution(engine.kernel),
            None,
            true,
        )
        .map_err(ENNError::InvalidParameter)?
    } else {
        let is_morbo = matches!(engine.config.trust_region, TrustRegionConfig::Morbo(_))
            || matches!(
                engine.resolve_policy(n_obj),
                Some(rm::ObjectivePolicy {
                    acquisition: rm::ObjectiveAcquisition::Morbo { .. },
                    ..
                })
            );
        let sampler = match engine.config.candidates.candidate_rv {
            CandidateSampler::RAASP => rm::ResidentSampler::Raasp,
            CandidateSampler::Uniform => rm::ResidentSampler::Uniform,
            CandidateSampler::Sobol if is_morbo => rm::ResidentSampler::SobolMasked,
            CandidateSampler::Sobol => rm::ResidentSampler::Sobol,
        };
        st.configure_sampler(sampler, Some(engine.config.candidates.num_pert), true)
            .map_err(ENNError::InvalidParameter)?
    };
    st.configure_lhd(engine.base_cands.max(1))
        .map_err(ENNError::InvalidParameter)
}

fn apply_initial(
    st: rm::SearchState,
    scores: &[f64],
    variances: Option<&[f64]>,
) -> Result<rm::SearchState, ENNError> {
    if scores.len() >= 2 {
        let obs = spec::obj_obs(scores, variances).map_err(ENNError::InvalidParameter)?;
        st.observe_objectives(obs)
            .map_err(ENNError::InvalidParameter)
    } else {
        let v = variances.and_then(|vs| vs.first().copied()).unwrap_or(0.0);
        st.observe_initial(scores[0] as f32, v.max(0.0) as f32)
            .map_err(ENNError::InvalidParameter)
    }
}

fn apply_tolerances(
    engine: &MetalEngine,
    st: rm::SearchState,
    num_dim: usize,
) -> Result<rm::SearchState, ENNError> {
    let successes = usize::try_from(engine.reg_spec.success_tolerance)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            ENNError::InvalidParameter("regional success tolerance must be positive".into())
        })?;
    let failures = match usize::try_from(engine.reg_spec.failure_tolerance).ok() {
        Some(f) if f > 0 => f,
        _ => rm::SearchState::failure_tolerance(num_dim, engine.default_arms.max(1)),
    };
    let fixed =
        engine.reg_spec.controller == config::RegionController::FixedRadius || engine.init_only;
    st.set_tolerance(failures)
        .and_then(|s| s.set_successes(successes))
        .and_then(|s| s.fix_radius(fixed))
        .map_err(ENNError::InvalidParameter)
}

pub(super) fn import_row(
    s: rm::RegionalSearch,
    slot: usize,
    row: &[u16],
    scs: &[f64],
    vars: Option<&[f64]>,
) -> Result<rm::RegionalSearch, ENNError> {
    let buf = rm::upload(row).map_err(ENNError::InvalidParameter)?;
    if scs.len() >= 2 {
        let obs = spec::obj_obs(scs, vars).map_err(ENNError::InvalidParameter)?;
        s.import_vec(slot, &buf, obs)
            .map_err(ENNError::InvalidParameter)
    } else {
        let v = vars.and_then(|vs| vs.first().copied()).unwrap_or(0.0);
        s.import_region(slot, &buf, scs[0] as f32, v.max(0.0) as f32)
            .map_err(ENNError::InvalidParameter)
    }
}

fn warmup_single(
    engine: &MetalEngine,
    warm: &[WarmObservation],
) -> Result<rm::RegionalSearch, ENNError> {
    let mut best_idx = 0usize;
    let mut best_sc = BetterScore(f64::NEG_INFINITY);
    for (idx, (_, scs, _)) in warm.iter().enumerate() {
        let sc = BetterScore(scalar_score(scs));
        if idx == 0 || sc > best_sc {
            best_sc = sc;
            best_idx = idx;
        }
    }
    let st0 = engine.make_region(
        &warm[best_idx].0,
        0,
        0,
        &warm[best_idx].1,
        warm[best_idx].2.as_deref(),
    )?;
    let mut s = rm::RegionalSearch::from_spec(vec![st0], &engine.reg_spec)
        .map_err(ENNError::InvalidParameter)?;
    if engine.has_surr {
        let extras: Vec<_> = warm
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != best_idx)
            .collect();
        let skip = extras.len().saturating_sub(127);
        for (_, (row, scs, vars)) in extras.into_iter().skip(skip) {
            s = import_row(s, 0, row, scs, vars.as_deref())?;
        }
    }
    Ok(s)
}

fn warmup_multi(
    engine: &MetalEngine,
    warm: &[WarmObservation],
    n_reg: usize,
) -> Result<rm::RegionalSearch, ENNError> {
    let mut states = Vec::with_capacity(n_reg);
    for (slot, (row, scs, vars)) in warm.iter().enumerate().take(n_reg) {
        states.push(engine.make_region(row, slot, 0, scs, vars.as_deref())?);
    }
    let mut s = rm::RegionalSearch::from_spec(states, &engine.reg_spec)
        .map_err(ENNError::InvalidParameter)?;
    if engine.has_surr && warm.len() > n_reg {
        let rem = &warm[n_reg..];
        let skip = rem.len().saturating_sub(n_reg * 127);
        for (offset, (row, scs, vars)) in rem.iter().skip(skip).enumerate() {
            s = import_row(s, offset % n_reg, row, scs, vars.as_deref())?;
        }
    }
    Ok(s)
}

impl MetalEngine {
    pub fn from_strategy(
        domain: DomainFrame,
        config: config::OptimizerConfig,
        strategy: Strategy,
        key: Key,
    ) -> Result<Self, ENNError> {
        let _runtime = crate::apple_gpu::Runtime::shared().map_err(ENNError::InvalidParameter)?;
        let num_dim = domain.num_dim();
        match config.surrogate {
            config::SurrogateConfig::ENN(ref enn) => enn.validate(num_dim)?,
            config::SurrogateConfig::Krig(_) | config::SurrogateConfig::SignedCoreset(_) => {
                return Err(ENNError::InvalidParameter(
                    "Metal resident engine supports only ENN or None surrogates; use CpuBackend for Krig or SignedCoreset"
                        .into(),
                ));
            }
            config::SurrogateConfig::None => {}
        }
        crate::metric_weights::validate_tied(&config.candidates.tied_dims, num_dim)?;
        if config.candidates.candidate_rv == CandidateSampler::Sobol
            && (num_dim == 0 || num_dim > 21201)
        {
            return Err(ENNError::InvalidParameter(format!(
                "Sobol dimension must be in 1..=21201, got {num_dim}"
            )));
        }
        let (init_only, identified, init_kind, raw_init, reg_spec) =
            unpack_strategy(strategy, num_dim);
        reg_spec.validate().map_err(ENNError::InvalidParameter)?;
        let seed = key.seed();
        let enn_res = spec::make_enn(&config, num_dim, 1, false, seed)?;
        let tr_cfg = match &config.trust_region {
            TrustRegionConfig::Turbo(l) => *l,
            TrustRegionConfig::Morbo(m) => m.length,
        };
        let has_surr = matches!(config.surrogate, config::SurrogateConfig::ENN(_));
        let n_reg = reg_spec.count.max(1);
        let warmup_goal = if init_only {
            raw_init
        } else {
            raw_init.max(n_reg)
        };
        let base_cands = config.candidates.num_candidates(num_dim.max(1), 1).max(1);
        let init_row = lhd_rows(seed ^ 0x517c_c1b7_2722_0a95, 1, num_dim)
            .into_iter()
            .next()
            .unwrap_or_default();
        let policy = spec::morbo_policy(&config, reg_spec.count, seed);
        Ok(Self {
            domain: Arc::new(domain),
            config: Arc::new(config),
            reg_spec: Arc::new(reg_spec),
            enn_res,
            tr_cfg,
            kernel: ProposalDistribution::Gaussian,
            single_state: false,
            explicit_dist: false,
            has_surr,
            init_only,
            identified,
            init_kind,
            warmup_goal,
            base_cands,
            default_arms: 1,
            seed,
            step: 0,
            next_id: 0,
            policy,
            search: None,
            warm_buf: Arc::new(Vec::new()),
            restarts: Arc::new(Vec::new()),
            slot_gen: Arc::new(vec![0; n_reg]),
            pending: Arc::new(Vec::new()),
            x_log: ImLog::with_cols(num_dim),
            y_log: ImLog::empty(),
            yvar_log: ImLog::empty(),
            best_idx: None,
            best_val: f64::NEG_INFINITY,
            best_row: Arc::new(init_row),
            telemetry: Telemetry::default(),
        })
    }

    pub fn from_spec(
        domain: DomainFrame,
        config: config::OptimizerConfig,
        opt_spec: &config::OptimizerSpec,
        policy: Option<rm::ObjectivePolicy>,
        num_init: usize,
        key: Key,
    ) -> Result<Self, ENNError> {
        spec::check_spec(opt_spec)?;
        let _runtime = crate::apple_gpu::Runtime::shared().map_err(ENNError::InvalidParameter)?;
        let num_dim = domain.num_dim();
        let single_state = spec::is_single(opt_spec);
        let explicit = spec::explicit_dist(opt_spec);
        if !single_state
            && !explicit
            && config.candidates.candidate_rv == CandidateSampler::Sobol
            && (num_dim == 0 || num_dim > 21201)
        {
            return Err(ENNError::InvalidParameter(format!(
                "Invalid parameter: Sobol dimension must be in 1..=21201, got {num_dim}"
            )));
        }
        let seed = key.seed();
        let arms_u32 = opt_spec
            .candidate_generation()
            .map_or(1, |cg| cg.arms.max(1));
        let arms = arms_u32 as usize;
        let enn_res = spec::make_enn(&config, num_dim, arms_u32, single_state, seed)?;
        let tr_cfg = match &config.trust_region {
            TrustRegionConfig::Turbo(l) => *l,
            TrustRegionConfig::Morbo(m) => m.length,
        };
        let has_surr = matches!(config.surrogate, config::SurrogateConfig::ENN(_));
        let reg_spec = match opt_spec.regional_search() {
            Some(rs) => rs.clone(),
            None => spec::default_reg(num_dim, arms),
        };
        reg_spec.validate().map_err(ENNError::InvalidParameter)?;
        let n_reg = reg_spec.count.max(1);
        let base_goal = if has_surr && !single_state && !explicit {
            enn_res.ask.surrogate.neighbors.max(n_reg)
        } else {
            n_reg
        };
        let warmup_goal = num_init.max(base_goal);
        let base_cands = if single_state {
            arms
        } else {
            enn_res.pool.count() as usize
        };
        let resolved_policy = policy.or_else(|| spec::morbo_policy(&config, reg_spec.count, seed));
        let init_row = lhd_rows(
            crate::semantics::random::splitmix64(seed ^ 0x9e37_79b9_7f4a_7c15),
            1,
            num_dim,
        )
        .into_iter()
        .next()
        .unwrap_or_default();
        Ok(Self {
            domain: Arc::new(domain),
            config: Arc::new(config),
            reg_spec: Arc::new(reg_spec),
            enn_res,
            tr_cfg,
            kernel: spec::resolve_kernel(opt_spec),
            single_state,
            explicit_dist: explicit,
            has_surr,
            init_only: false,
            identified: opt_spec.regional_search().is_some(),
            init_kind: config::InitStrategy::LHD,
            warmup_goal,
            base_cands,
            default_arms: arms,
            seed,
            step: 0,
            next_id: 0,
            policy: resolved_policy,
            search: None,
            warm_buf: Arc::new(Vec::new()),
            restarts: Arc::new(Vec::new()),
            slot_gen: Arc::new(vec![0; n_reg]),
            pending: Arc::new(Vec::new()),
            x_log: ImLog::with_cols(num_dim),
            y_log: ImLog::empty(),
            yvar_log: ImLog::empty(),
            best_idx: None,
            best_val: f64::NEG_INFINITY,
            best_row: Arc::new(init_row),
            telemetry: Telemetry::default(),
        })
    }

    #[inline]
    pub fn default_arms(&self) -> usize {
        self.default_arms.max(1)
    }

    pub(super) fn resolve_policy(&self, n_obj: usize) -> Option<rm::ObjectivePolicy> {
        if n_obj < 2 {
            return None;
        }
        if let Some(ref p) = self.policy {
            let mut p = p.clone();
            if p.scales.len() != n_obj {
                p.scales = vec![1.0f32; n_obj];
            }
            if let rm::ObjectiveAcquisition::Morbo {
                ref mut weights, ..
            } = p.acquisition
                && weights.len() != n_obj
            {
                *weights = vec![1.0f32; n_obj];
            }
            return Some(p);
        }
        Some(rm::ObjectivePolicy {
            acquisition: rm::ObjectiveAcquisition::Pareto,
            scales: vec![1.0f32; n_obj],
        })
    }

    pub(super) fn make_region(
        &self,
        base: &[u16],
        slot: usize,
        gen_seq: u64,
        scores: &[f64],
        variances: Option<&[f64]>,
    ) -> Result<rm::SearchState, ENNError> {
        let num_dim = self.domain.num_dim();
        let r_seed = restart_seed(self.seed, slot, gen_seq);
        let weight = 1.0f32 / (num_dim.max(1) as f32);
        let block = rm::ParamBlock::new(r_seed, 0, num_dim, 0.5, weight)
            .map_err(ENNError::InvalidParameter)?;
        let res_cap = if num_dim > 262_144 {
            (64 * 1024 * 1024 / (num_dim.max(1) * 2)).clamp(2, 128)
        } else {
            128
        };
        let mut st = if self.has_surr {
            let s =
                rm::SearchState::new_implicit(base, vec![block], res_cap, self.tr_cfg, self.kernel)
                    .map_err(ENNError::InvalidParameter)?;
            s.configure_enn(self.enn_res)
                .map_err(ENNError::InvalidParameter)?
        } else {
            let s = rm::SearchState::new_fp16(base, vec![block], 0, self.tr_cfg, self.kernel)
                .map_err(ENNError::InvalidParameter)?;
            s.configure_pool(self.enn_res.pool)
                .map_err(ENNError::InvalidParameter)?
        };
        let n_obj = scores.len().max(1);
        st = region_sampler(self, st, n_obj)?;
        if let Some(mf) = spec::make_manifold(&self.config, self.init_only) {
            st = st
                .configure_manifold(mf)
                .map_err(ENNError::InvalidParameter)?;
        }
        st = apply_initial(st, scores, variances)?;
        if let Some(pol) = self.resolve_policy(n_obj) {
            st = st
                .configure_objectives(Some(pol))
                .map_err(ENNError::InvalidParameter)?;
        }
        apply_tolerances(self, st, num_dim)
    }

    pub(super) fn finish_warmup(mut self) -> Result<Self, ENNError> {
        let n_reg = self.reg_spec.count.max(1);
        if self.warm_buf.len() < n_reg {
            return Ok(self);
        }
        let warm = (*self.warm_buf).clone();
        let search = if n_reg == 1 {
            warmup_single(&self, &warm)?
        } else {
            warmup_multi(&self, &warm, n_reg)?
        };
        self.warm_buf = Arc::new(Vec::new());
        self.search = Some(search);
        Ok(self)
    }
}
