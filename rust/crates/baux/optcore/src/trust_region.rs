//! Trust region implementations for TuRBO optimizer.

use ndarray::{ArrayView1, s};

mod null;
mod wire;
pub use null::{
    MorboTRSettings, NoTrustRegion, Rescalarize, TRLengthConfig, TrustRegionBounds,
    TrustRegionConfig, TrustRegionError, TrustRegionOutcome,
};

/// Trust region for single-objective optimization (TuRBO).
///
/// Implements success/failure-based length adaptation as a pure value state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurboTrustRegion {
    /// Current trust region length.
    pub(super) length: f64,
    /// Consecutive failure count.
    pub(super) failure_counter: i32,
    /// Consecutive success count.
    pub(super) success_counter: i32,
    /// Best observed value.
    pub(super) best_value: f64,
    /// Number of observations at last update.
    pub(super) prev_obs: usize,
    /// Success tolerance (consecutive successes before expansion).
    pub(super) success_tolerance: i32,
    /// Failure tolerance (consecutive failures before contraction).
    pub(super) failure_tolerance: Option<i32>,
    /// Number of dimensions.
    pub(super) num_dim: usize,
    /// Batch size (number of arms).
    pub(super) num_arms: Option<usize>,
    /// Length configuration.
    pub(super) tr_cfg: TRLengthConfig,
    /// Optional effective dimension for failure tolerance (defaults to
    /// num_dim).
    pub(super) failure_tolerance_dim: Option<f64>,
    pub(super) failure_tolerance_override: Option<i32>,
    pub clamp_domain: bool,
}

impl TurboTrustRegion {
    /// Create a new TurboTrustRegion.
    pub const fn new(num_dim: usize, tr_cfg: TRLengthConfig) -> Self {
        Self {
            length: tr_cfg.length_init,
            failure_counter: 0,
            success_counter: 0,
            best_value: f64::NEG_INFINITY,
            prev_obs: 0,
            success_tolerance: 3,
            failure_tolerance: None,
            num_dim,
            num_arms: None,
            tr_cfg,
            failure_tolerance_dim: None,
            failure_tolerance_override: None,
            clamp_domain: true,
        }
    }

    /// Override the ambient dimension used for failure tolerance.
    pub fn set_dim(mut self, dim: f64) -> Self {
        self.failure_tolerance_dim = Some(dim);
        self.with_computed()
    }

    /// Initialize or update batch size.
    pub fn set_arms(mut self, num_arms: usize) -> Self {
        self.num_arms = Some(num_arms);
        self.with_computed()
    }

    /// Use an explicit failure budget, independent of dimension and batch size.
    pub fn set_tolerance(mut self, failures: usize) -> Result<Self, TrustRegionError> {
        let failures = i32::try_from(failures)
            .ok()
            .filter(|&value| value > 0)
            .ok_or_else(|| {
                TrustRegionError::InvalidParameter(
                    "failure tolerance must be in 1..=i32::MAX".into(),
                )
            })?;
        self.failure_tolerance_override = Some(failures);
        Ok(self.with_computed())
    }

    /// Pure recomputation of failure tolerance from num_arms and num_dim.
    fn with_computed(mut self) -> Self {
        if let Some(failures) = self.failure_tolerance_override {
            self.failure_tolerance = Some(failures);
            return self;
        }
        if let Some(num_arms) = self.num_arms {
            let eff_dim = self.failure_tolerance_dim.unwrap_or(self.num_dim as f64);
            self.failure_tolerance = Some(crate::baux::semantics::optimizer::turbo_tolerance(
                eff_dim, num_arms,
            ));
        }
        self
    }

    fn adapted(mut self, improved: Option<bool>) -> Self {
        let failure_tol = self.failure_tolerance();
        let _ = crate::baux::semantics::optimizer::turbo_adapt(
            &mut self.length,
            self.tr_cfg.length_max,
            &mut self.success_counter,
            &mut self.failure_counter,
            self.success_tolerance,
            failure_tol,
            improved,
        );
        self
    }

    /// Get current trust region length.
    #[inline(always)]
    pub const fn length(&self) -> f64 {
        self.length
    }

    /// Consecutive improvements required before the region expands.
    #[inline(always)]
    pub const fn success_tolerance(&self) -> i32 {
        self.success_tolerance
    }

    /// Consecutive non-improvements required before the region contracts.
    #[inline(always)]
    pub fn failure_tolerance(&self) -> i32 {
        self.failure_tolerance.unwrap_or(4)
    }

    /// Current consecutive-improvement count.
    #[inline(always)]
    pub const fn success_counter(&self) -> i32 {
        self.success_counter
    }

    /// Current consecutive-non-improvement count.
    #[inline(always)]
    pub const fn failure_counter(&self) -> i32 {
        self.failure_counter
    }

    /// Observation count at last trust-region update.
    #[inline(always)]
    pub const fn prev_obs(&self) -> usize {
        self.prev_obs
    }

    /// Morbo: set incumbent scalar before an update step.
    #[inline(always)]
    pub const fn set_best(mut self, value: f64) -> Self {
        self.best_value = value;
        self
    }

    /// Morbo: update using zero-padded history and a scalar incumbent value
    /// (Python parity).
    pub fn update_scalar(
        mut self,
        num_obs: usize,
        y_incumbent_value: f64,
        scale: f64,
    ) -> Result<Self, TrustRegionError> {
        if num_obs == 0 || num_obs == self.prev_obs {
            return Ok(self);
        }
        if num_obs < self.prev_obs {
            return Err(TrustRegionError::InvalidState(format!(
                "num_obs went backwards: {} < {}",
                num_obs, self.prev_obs
            )));
        }
        if !self.best_value.is_finite() {
            self.best_value = y_incumbent_value;
            self.prev_obs = num_obs;
            return Ok(self);
        }
        let improved = y_incumbent_value > self.best_value + 1e-3 * scale;
        self = self.adapted(Some(improved));
        self.best_value = self.best_value.max(y_incumbent_value);
        self.prev_obs = num_obs;
        Ok(self)
    }

    /// Check if restart is needed (length below minimum).
    #[inline(always)]
    pub fn needs_restart(&self) -> bool {
        self.length < self.tr_cfg.length_min
    }

    /// Update trust region based on full observation history.
    pub fn update(
        mut self,
        y_all: &ArrayView1<f64>,
        num_obs: usize,
    ) -> Result<Self, TrustRegionError> {
        let n = y_all.len();
        if n == 0 || n == self.prev_obs {
            return Ok(self);
        }
        if n < self.prev_obs {
            return Err(TrustRegionError::InvalidState(format!(
                "num_obs went backwards: {} < {}",
                n, self.prev_obs
            )));
        }
        if num_obs != n {
            return Err(TrustRegionError::InvalidParameter(format!(
                "num_obs {} must equal y_all.len() {}",
                num_obs, n
            )));
        }

        if !self.best_value.is_finite() {
            let new_best = y_all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            self.best_value = new_best;
            self.prev_obs = n;
            return Ok(self);
        }

        let prev_slice = y_all.slice(s![..self.prev_obs]);
        let new_batch = y_all.slice(s![self.prev_obs..]);
        let new_best = new_batch.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let prev_len = prev_slice.len();
        let scale = if prev_len >= 2 {
            let min_val = prev_slice.iter().copied().fold(f64::INFINITY, f64::min);
            let max_val = prev_slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (max_val - min_val).max(1e-6)
        } else {
            0.0
        };

        let improvement_threshold = 1e-3 * scale;
        let improved = new_best > self.best_value + improvement_threshold;
        if improved {
            self.best_value = self.best_value.max(new_best);
        }
        self = self.adapted(Some(improved));
        self.prev_obs = n;
        Ok(self)
    }

    /// Update trust region using observed history and incumbent scalar.
    pub fn update_history(
        self,
        y_all: &ArrayView1<f64>,
        num_obs: usize,
        y_incumbent_value: f64,
    ) -> Result<Self, TrustRegionError> {
        let n = y_all.len();
        if n == 0 || n == self.prev_obs {
            return Ok(self);
        }
        if n < self.prev_obs {
            return Err(TrustRegionError::InvalidState(format!(
                "num_obs went backwards: {} < {}",
                n, self.prev_obs
            )));
        }
        if num_obs != n {
            return Err(TrustRegionError::InvalidParameter(format!(
                "num_obs {} must equal y_all.len() {}",
                num_obs, n
            )));
        }

        let y_new = y_all.slice(s![self.prev_obs..]);
        self.update_batch(&y_new, num_obs, y_incumbent_value)
    }

    /// Same as [`Self::update_history`], but only the newly told batch is
    /// required ($O(\text{batch})$).
    pub fn update_batch(
        self,
        y_new: &ArrayView1<f64>,
        num_obs: usize,
        y_incumbent_value: f64,
    ) -> Result<Self, TrustRegionError> {
        step_sense(
            self,
            y_new,
            num_obs,
            y_incumbent_value,
            crate::sense::Maximize,
        )
    }

    /// Update from an explicit model-agreement outcome.
    pub fn update_outcome(
        mut self,
        y_new: &ArrayView1<f64>,
        num_obs: usize,
        y_incumbent_value: f64,
        outcome: TrustRegionOutcome,
    ) -> Result<Self, TrustRegionError> {
        if y_new.is_empty() {
            return Ok(self);
        }
        let n = self.prev_obs + y_new.len();
        if num_obs != n {
            return Err(TrustRegionError::InvalidParameter(format!(
                "num_obs {} must equal prev_obs {} + y_new.len() {}",
                num_obs,
                self.prev_obs,
                y_new.len()
            )));
        }
        if !y_incumbent_value.is_finite() {
            return Err(TrustRegionError::InvalidParameter(
                "incumbent value must be finite".into(),
            ));
        }

        if !self.best_value.is_finite() {
            self.best_value = y_incumbent_value;
            self.prev_obs = n;
            return Ok(self);
        }

        let improved = match outcome {
            TrustRegionOutcome::Success => Some(true),
            TrustRegionOutcome::Failure => Some(false),
        };
        self = self.adapted(improved);

        if outcome == TrustRegionOutcome::Success {
            self.best_value = self.best_value.max(y_incumbent_value);
        }
        self.prev_obs = n;
        Ok(self)
    }
}

/// Pure consumed-`self` sense-parametric trust-region batch update supporting
/// [`crate::sense::Maximize`], [`crate::sense::Minimize`], and
/// [`crate::sense::Target`].
pub fn step_sense<O: crate::sense::ObjectiveSense>(
    mut tr: TurboTrustRegion,
    y_new: &ArrayView1<f64>,
    num_obs: usize,
    y_incumbent_value: f64,
    sense: O,
) -> Result<TurboTrustRegion, TrustRegionError> {
    let n_new = y_new.len();
    if n_new == 0 {
        return Ok(tr);
    }
    let n = tr.prev_obs + n_new;
    if num_obs != n {
        return Err(TrustRegionError::InvalidParameter(format!(
            "num_obs {} must equal prev_obs {} + y_new.len() {}",
            num_obs, tr.prev_obs, n_new
        )));
    }

    let utility = sense.score(y_incumbent_value).raw();
    if !tr.best_value.is_finite() {
        tr.best_value = utility;
        tr.prev_obs = n;
        return Ok(tr);
    }

    let scale = improvement_scale(tr.best_value);
    let improved = utility > tr.best_value + 1e-3 * scale;
    tr = tr.adapted(Some(improved));
    tr.best_value = tr.best_value.max(utility);
    tr.prev_obs = n;
    Ok(tr)
}

fn improvement_scale(best_value: f64) -> f64 {
    if best_value.is_finite() {
        best_value.abs()
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests;
