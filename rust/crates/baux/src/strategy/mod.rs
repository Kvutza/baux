//! Optimization execution strategies for the role-decomposed ask/tell state
//! machine.

use ndarray::{Array2, ArrayView1, ArrayView2, Axis, s};

mod lookahead;
mod multi;
mod selection;
use multi::{ask_init, ask_multi, select_pending, tell_common, tell_multi, validate_multi};
use selection::*;

use crate::candidates::build_pool;
use crate::config::InitStrategy;
use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::multi_tr::EvaluationStatus;
use crate::optimizer::{BayesOptimizer, EvaluationId, TrustRegionState};
pub use crate::optimizer::{InitStrategyState, Strategy, StrategyState, TurboStrategyState};
use crate::optimizer_dispatch::{AskGate, TellGate};

#[derive(Clone, Copy)]
enum Submission<'a> {
    Ordered,
    Imported,
    Identified {
        ids: &'a [EvaluationId],
        origins: Option<&'a [usize]>,
    },
}

impl crate::config::OptimizerSpec {
    pub(crate) fn strategy(
        &self,
        dimensions: usize,
        num_init: usize,
        rng: Prng,
    ) -> Result<(Strategy, Prng), ENNError> {
        let Some(regions) = self.regional_search() else {
            return Ok((
                if num_init > 0 {
                    Strategy::hybrid(InitStrategy::LHD, num_init)
                } else {
                    Strategy::turbo()
                },
                rng,
            ));
        };
        let bounds = match self {
            Self::SingleStateBo { trust_region, .. }
            | Self::BayesianSearch { trust_region, .. } => trust_region,
            Self::Muon | Self::MuonVs | Self::Adamw | Self::Ppo => {
                unreachable!("matrix optimizer handled above")
            }
        };
        let config = regions
            .runtime(bounds)
            .map_err(ENNError::InvalidParameter)?;
        let (state, rng) = StrategyState::configured(dimensions, config, num_init, rng)?;
        Ok((Strategy::Experimental(state), rng))
    }
}

impl BayesOptimizer {
    /// Public-boundary ask in natural coordinates.
    pub fn ask_natural(
        self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Self, Array2<f64>, Prng), ENNError> {
        let (mut this, unit, rng) = self.ask(num_arms, rng)?;
        let natural = this.domain.from_unit(&unit.view());
        if matches!(
            this.regions.as_ref(),
            TrustRegionState::Multi {
                pending: Some(_),
                ..
            }
        ) {
            let rebuilt_unit = this.domain.to_unit(&natural.view());
            if let TrustRegionState::Multi {
                pending: Some(proposal),
                ..
            } = std::sync::Arc::make_mut(&mut this.regions)
            {
                // Compare the exact values that a natural-coordinate tell will
                // reconstruct; floating-point normalization need not
                // round-trip.
                let start = proposal.x.nrows() - natural.nrows();
                proposal.x.slice_mut(s![start.., ..]).assign(&rebuilt_unit);
            }
        }
        Ok((this, natural, rng))
    }

    /// Public-boundary tell in natural coordinates.
    pub fn tell_natural(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        if x.ncols() != self.num_dim() {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), self.num_dim()],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        if y.nrows() != x.nrows() {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), y.ncols()],
                got: vec![y.nrows(), y.ncols()],
            });
        }
        let unit = self.domain.to_unit(x);
        self.tell_variance(&unit.view(), y, yvar, rng)
    }

    /// Add an externally evaluated point without consuming a pending region
    /// proposal. Its relevance is still determined by the sharing policy.
    pub fn import_natural(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        if x.ncols() != self.num_dim() || x.nrows() != y.nrows() {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), self.num_dim()],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        let unit = self.domain.to_unit(x);
        self.import_variance(&unit.view(), y, yvar, rng)
    }

    /// Add externally evaluated observations in unit coordinates without
    /// consuming a pending region proposal.
    pub fn import_observations(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        self.import_variance(x, y, yvar, rng)
    }

    pub fn import_variance(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        self.submit(x, y, yvar, rng, Submission::Imported)
    }

    /// Ask for candidate points in unit coordinates `[0, 1]^d`.
    pub fn ask(
        mut self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Self, Array2<f64>, Prng), ENNError> {
        match crate::optimizer_dispatch::ask_gate(
            num_arms,
            self.regions.is_morbo(),
            self.regions.needs_restart(),
        ) {
            AskGate::ZeroArms => {
                return Err(ENNError::InvalidParameter(
                    "num_arms must be > 0, got 0".to_string(),
                ));
            }
            AskGate::RestartLocal => {
                self = self.restart_local()?;
            }
            AskGate::Dispatch => {}
        }
        let (mut this, candidates, rng) = self.dispatch_ask(num_arms, rng)?;
        this.telemetry.dt_gen = 0.0;
        this.posterior = this.posterior.schedule_flush()?;
        Ok((this, candidates, rng))
    }

    fn dispatch_ask(
        self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Self, Array2<f64>, Prng), ENNError> {
        if self.reinit_left().is_some() {
            return ask_reinit(self, num_arms, rng);
        }
        if self.regions.is_multi() {
            return ask_multi(self, num_arms, rng);
        }
        if self.warmup.in_init() {
            let state = InitStrategyState::new(self.warmup.kind, self.warmup.budget);
            return ask_init(&state, self, num_arms, rng);
        }
        ask_turbo(self, num_arms, rng)
    }

    /// Tell observations with optional known observation variance.
    pub fn tell(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        self.submit(x, y, yvar, rng, Submission::Ordered)
    }

    /// Tell observations with optional known observation variance.
    pub fn tell_variance(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        self.tell(x, y, yvar, rng)
    }

    /// Complete any nonempty subset of a pending host batch by evaluation
    /// identity. IDs and result rows may arrive in any order.
    pub fn complete_ids(
        self,
        ids: &[EvaluationId],
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        if y.ncols() != 1 || y.nrows() != ids.len() {
            return Err(ENNError::InvalidParameter(
                "ID completion requires one scalar result per ID".into(),
            ));
        }
        let (x, origins) = select_pending(&self, ids)?;
        self.submit(
            &x.view(),
            y,
            yvar,
            rng,
            Submission::Identified {
                ids,
                origins: origins.as_deref(),
            },
        )
    }

    /// Retire unevaluated rows without adding observations or controller
    /// credit. A cancelled warm-up row does not consume the initialization
    /// budget.
    pub fn cancel_ids(self, ids: &[EvaluationId], rng: Prng) -> Result<(Self, Prng), ENNError> {
        select_pending(&self, ids)?;
        multi::cancel_pending(self, ids, rng)
    }

    /// Restart one region, abandoning its unresolved evaluations without
    /// controller credit. Already ingested observations remain model evidence.
    /// The returned IDs must not be completed on this optimizer; a late result
    /// can only be submitted as an explicit external import.
    pub fn restart_region(
        mut self,
        slot: usize,
        center: &ArrayView1<f64>,
        mut rng: Prng,
    ) -> Result<(Self, Vec<EvaluationId>, Prng), ENNError> {
        if self.warmup.in_init() {
            return Err(ENNError::InvalidParameter(
                "regional restart requires completed warm-up".into(),
            ));
        }
        if center.len() != self.num_dim()
            || center
                .iter()
                .any(|&value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err(ENNError::InvalidParameter(
                "regional restart center must be finite unit coordinates".into(),
            ));
        }
        self.posterior = self.posterior.wait_flush()?;
        let (mut this, abandoned) = self.fold_regions(|regions| {
            let TrustRegionState::Multi { state, mut pending } = regions else {
                return Err(ENNError::InvalidParameter(
                    "regional restart requires a multi-region optimizer".into(),
                ));
            };
            let state = state
                .restart_region(slot, center)
                .map_err(|error| ENNError::InvalidParameter(error.to_string()))?;
            let mut abandoned = Vec::new();
            if let Some(proposal) = pending.as_mut() {
                if let Some(arms) = proposal.arms.as_ref() {
                    for (row, arm) in arms.iter().enumerate() {
                        if arm.slot == slot
                            && matches!(proposal.outcomes[row], EvaluationStatus::Pending)
                        {
                            abandoned.push(proposal.ids[row]);
                            proposal.outcomes[row] = EvaluationStatus::Cancelled;
                        }
                    }
                }
                if proposal
                    .outcomes
                    .iter()
                    .all(|outcome| !matches!(outcome, EvaluationStatus::Pending))
                {
                    pending = None;
                }
            }
            Ok((TrustRegionState::Multi { state, pending }, abandoned))
        })?;
        if let Some(models) = this.local_models.take() {
            let state = match this.regions.as_ref() {
                TrustRegionState::Multi { state, .. } => state,
                _ => unreachable!(),
            };
            let (synced, next_rng) = models.sync(state, rng)?;
            this.local_models = Some(synced);
            rng = next_rng;
        }
        Ok((this, abandoned, rng))
    }

    /// Natural-coordinate form of [`Self::restart_region`].
    pub fn restart_natural(
        self,
        slot: usize,
        center: &ArrayView1<f64>,
        rng: Prng,
    ) -> Result<(Self, Vec<EvaluationId>, Prng), ENNError> {
        if center.len() != self.num_dim() {
            return Err(ENNError::InvalidShape {
                expected: vec![self.num_dim()],
                got: vec![center.len()],
            });
        }
        let natural = center.to_owned().insert_axis(Axis(0));
        let unit = self.domain.to_unit(&natural.view());
        self.restart_region(slot, &unit.row(0), rng)
    }

    /// Outstanding warm-up or regional evaluation identities in ask order.
    pub fn pending_ids(&self) -> Option<Vec<EvaluationId>> {
        match self.regions.as_ref() {
            TrustRegionState::Multi {
                pending: Some(proposal),
                ..
            } => Some(
                proposal
                    .ids
                    .iter()
                    .zip(&proposal.outcomes)
                    .filter_map(|(&id, outcome)| {
                        matches!(outcome, EvaluationStatus::Pending).then_some(id)
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    fn submit(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
        submission: Submission<'_>,
    ) -> Result<(Self, Prng), ENNError> {
        self.check_submission(x, y, submission)?;
        match crate::optimizer_dispatch::tell_gate(self.num_dim(), x.nrows(), x.ncols(), y.nrows())
        {
            TellGate::InvalidX => {
                return Err(ENNError::InvalidShape {
                    expected: vec![x.nrows(), self.num_dim()],
                    got: vec![x.nrows(), x.ncols()],
                });
            }
            TellGate::InvalidRows => {
                return Err(ENNError::InvalidShape {
                    expected: vec![x.nrows(), y.ncols()],
                    got: vec![y.nrows(), y.ncols()],
                });
            }
            TellGate::Empty => return Ok((self, rng)),
            TellGate::Dispatch => {}
        }
        if y.ncols() == 0 || x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
            return Err(ENNError::InvalidParameter(
                "observations require finite coordinates and at least one finite objective column"
                    .to_string(),
            ));
        }
        if let Some(variance) = yvar
            && (variance.dim() != y.dim() || variance.iter().any(|v| !v.is_finite() || *v < 0.0))
        {
            return Err(ENNError::InvalidParameter(
                "y_var must match y and contain finite nonnegative variances".to_string(),
            ));
        }
        self.posterior = self.posterior.check_variance(yvar.is_some())?;
        self.posterior = self.posterior.wait_flush()?;
        let (mut this, rng) = self.dispatch_tell(x, y, yvar, rng, submission)?;
        if x.nrows() < 64 {
            this.posterior = this.posterior.schedule_flush()?;
        }
        this.telemetry.dt_tell = 0.0;
        Ok((this, rng))
    }

    fn check_submission(
        &self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        submission: Submission<'_>,
    ) -> Result<(), ENNError> {
        if self.regions.is_multi() && matches!(submission, Submission::Ordered) {
            if matches!(
                self.regions.as_ref(),
                TrustRegionState::Multi { pending: None, .. }
            ) {
                return Err(ENNError::InvalidParameter(
                    "no pending region proposal; use explicit import_observations for external data"
                        .into(),
                ));
            }
            validate_multi(self, x, y)?;
        }
        Ok(())
    }

    #[inline(always)]
    pub const fn ingestion_failure(&self) -> Option<&str> {
        None
    }

    fn dispatch_tell(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
        submission: Submission<'_>,
    ) -> Result<(Self, Prng), ENNError> {
        if self.reinit_left().is_some() {
            return tell_reinit(self, x, y, yvar, rng);
        }
        if self.warmup.in_init() && self.regions.is_multi() {
            return multi::tell_warmup(self, x, y, yvar, rng, submission);
        }
        if self.warmup.in_init() {
            self.warmup = self.warmup.advance_init(x.nrows());
            let (mut optimizer, mut rng) = tell_common(self, x, y, yvar, rng)?;
            if let Some(models) = optimizer.local_models.take() {
                let (warmed, next_rng) = models.warmup(x, y, yvar, rng)?;
                optimizer.local_models = Some(warmed);
                rng = next_rng;
            }
            optimizer.warmup = optimizer.warmup.check_transition();
            if let Some(y_inc) = optimizer.y_scalar().map(|y| y[0]) {
                let obs_count = optimizer.obs_count();
                optimizer = optimizer.update_regions(|r| r.seed_baseline(y_inc, obs_count));
            }
            return Ok((optimizer, rng));
        }
        if self.regions.is_multi() {
            return tell_multi(self, x, y, yvar, rng, submission);
        }
        if matches!(submission, Submission::Imported) {
            let (this, rng) = tell_common(self, x, y, yvar, rng)?;
            let obs_count = this.obs_count();
            let this = if let Some(y_inc) = this.y_scalar().map(|y| y[0]) {
                this.update_regions(|r| r.seed_baseline(y_inc, obs_count))
            } else {
                this.update_regions(|r| r.set_obs(obs_count))
            };
            return Ok((this, rng));
        }
        tell_turbo(self, x, y, yvar, rng)
    }
}

fn ask_reinit(
    optimizer: BayesOptimizer,
    num_arms: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Array2<f64>, Prng), ENNError> {
    let count = num_arms.max(1);
    let state = InitStrategyState::new(optimizer.init_kind(), count);
    ask_init(&state, optimizer, count, rng)
}

fn tell_reinit(
    optimizer: BayesOptimizer,
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    let (optimizer, rng) = tell_common(optimizer, x, y, yvar, rng)?;
    let optimizer = optimizer.consume_reinit(x.nrows());
    let optimizer = if let Some(y_inc) = optimizer.y_scalar().map(|y| y[0]) {
        let obs_count = optimizer.obs_count();
        optimizer.update_regions(|r| r.seed_baseline(y_inc, obs_count))
    } else {
        optimizer
    };
    Ok((optimizer, rng))
}

fn observe_morbo(optimizer: BayesOptimizer) -> Result<BayesOptimizer, ENNError> {
    if !optimizer.regions.is_morbo() {
        return Ok(optimizer);
    }
    let Some(y_all) = optimizer.y_obs() else {
        return Ok(optimizer);
    };
    if y_all.nrows() == 0 {
        return Ok(optimizer);
    }
    optimizer.map_regions(|r| r.morbo_only(&y_all.view()))
}

fn maybe_rescale(optimizer: BayesOptimizer, rng: Prng) -> Result<(BayesOptimizer, Prng), ENNError> {
    let needs_rescale = optimizer
        .regions
        .morbo()
        .is_some_and(|m| m.rescalarize() == crate::morbo::Rescalarize::OnPropose);
    if !needs_rescale {
        return Ok((optimizer, rng));
    }
    let (mut optimizer, (should_rescale, mut rng)) = optimizer.fold_regions(|r| {
        let (r, rescale, rng) = r.resample_propose(rng);
        Ok((r, (rescale, rng)))
    })?;
    if should_rescale {
        let (next_opt, next_rng) = optimizer.update_incumbent(rng)?;
        optimizer = next_opt;
        rng = next_rng;
        let y_inc = optimizer.y_scalar().cloned();
        let obs_count = optimizer.obs_count();
        optimizer = optimizer.map_regions(|r| r.rescale_morbo(obs_count, y_inc))?;
    }
    Ok((optimizer, rng))
}

fn turbo_bounds(
    optimizer: &BayesOptimizer,
) -> (
    ndarray::Array1<f64>,
    ndarray::Array1<f64>,
    ndarray::Array1<f64>,
) {
    let x_center = optimizer
        .unit_incumbent()
        .cloned()
        .unwrap_or_else(|| optimizer.domain.unit_center());
    let lengthscales = optimizer.surrogate().and_then(|s| s.lengthscales());
    let ls_ref: Option<ArrayView1<f64>> = lengthscales.as_ref().map(|ls| ls.view());
    let (lower_1d, upper_1d) = optimizer
        .regions
        .compute_bounds(&x_center.view(), ls_ref.as_ref());
    (x_center, lower_1d, upper_1d)
}

/// Generate and select candidates for the active single-region TuRBO/MORBO
/// phase.
fn ask_turbo(
    optimizer: BayesOptimizer,
    num_arms: usize,
    rng: Prng,
) -> Result<(BayesOptimizer, Array2<f64>, Prng), ENNError> {
    let (optimizer, rng) = maybe_rescale(optimizer, rng)?;
    let mut optimizer = optimizer.update_regions(|r| r.set_arms(num_arms));
    let (x_center, lower_1d, upper_1d) = turbo_bounds(&optimizer);

    let config = optimizer.proposals.config().clone();
    let num_candidates = config.num_candidates(optimizer.num_dim(), num_arms);
    optimizer.telemetry.num_candidates = num_candidates;
    let is_morbo = optimizer.regions.is_morbo();
    if is_morbo && config.candidate_rv == crate::candidates::CandidateSampler::Sobol {
        optimizer = optimizer.reseed_sobol(num_arms)?;
    }

    let (rng, pool_seed) = rng.next_u64();
    let (proposals, sobol) = optimizer.proposals.advance_sobol(num_candidates)?;
    optimizer.proposals = proposals;
    let pool = build_pool(
        baux::semantics::key::Key::new(pool_seed),
        x_center.as_slice().expect("center contiguous"),
        lower_1d.as_slice().expect("lower contiguous"),
        upper_1d.as_slice().expect("upper contiguous"),
        num_candidates,
        config.candidate_rv,
        config.coord_system,
        &config.tied_dims,
        is_morbo,
        config.num_pert,
        sobol.as_ref(),
    )?;

    let (selected, rng) = pool_arms(&optimizer, &pool, num_arms, rng)?;
    optimizer.telemetry.dt_sel = 0.0;

    Ok((optimizer, selected, rng))
}

/// Tell for active single-region TuRBO/MORBO phase.
fn tell_turbo(
    optimizer: BayesOptimizer,
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
    rng: Prng,
) -> Result<(BayesOptimizer, Prng), ENNError> {
    let (optimizer, mut rng) = tell_common(optimizer, x, y, yvar, rng)?;

    let num_obs = optimizer.obs_count();
    let y_inc_scalar = optimizer
        .y_scalar()
        .ok_or_else(|| ENNError::InvalidParameter("Missing incumbent y".to_string()))?[0];
    let mut optimizer = optimizer.update_regions(|r| r.set_arms(x.nrows()));
    if !optimizer.regions.is_morbo() {
        if optimizer.regions.turbo_obs() == 0 {
            let prev = num_obs.saturating_sub(y.nrows());
            optimizer = optimizer.update_regions(|r| r.set_obs(prev));
        }
        let y_inc = [y_inc_scalar];
        let y_view = ArrayView1::from(&y_inc);
        optimizer = optimizer.map_regions(|r| r.update_batch(y, &y_view, num_obs))?;
    }
    if optimizer.regions.needs_restart() && optimizer.regions.is_morbo() {
        let (next_opt, next_rng) = optimizer.fold_regions(|r| {
            let (r, rng) = r.restart(Some(rng));
            Ok((r, rng.expect("restart preserves rng")))
        })?;
        optimizer = next_opt.increment_generation();
        optimizer = observe_morbo(optimizer)?;
        let (next_opt, next_rng) = optimizer.update_incumbent(next_rng)?;
        optimizer = next_opt;
        rng = next_rng;
        if let Some(y_inc) = optimizer.incumbent.y_scalar() {
            let slot = std::sync::Arc::make_mut(&mut optimizer.regions);
            let prev = std::mem::replace(slot, TrustRegionState::sentinel());
            *slot = prev.update_morbo(&y_inc.view(), num_obs)?;
        }
    }
    Ok((optimizer, rng))
}

#[cfg(test)]
mod tests_incremental;
#[cfg(test)]
mod tests_init;
#[cfg(test)]
mod tests_morbo;
#[cfg(test)]
mod tests_selection;
