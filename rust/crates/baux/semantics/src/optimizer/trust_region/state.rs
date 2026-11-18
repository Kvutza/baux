//! TuRBO and global-domain trust-region states and adaptation rules.

use super::controller::RadiusAction;

pub fn turbo_tolerance(num_dim: f64, num_arms: usize) -> i32 {
    let arms = (num_arms.max(1)) as f64;
    let tolerance = ((4.0 / arms).max(num_dim / arms)).ceil() as i32;
    tolerance.max(1)
}

pub fn turbo_adapt(
    length: &mut f64,
    length_max: f64,
    success_counter: &mut i32,
    failure_counter: &mut i32,
    success_tol: i32,
    failure_tol: i32,
    improved: Option<bool>,
) -> RadiusAction {
    match improved {
        Some(true) => {
            *success_counter += 1;
            *failure_counter = 0;
        }
        Some(false) => {
            *failure_counter += 1;
            *success_counter = 0;
        }
        None => {}
    }
    if *success_counter >= success_tol {
        *length = (*length * 2.0).min(length_max);
        *success_counter = 0;
        RadiusAction::Expand
    } else if *failure_counter >= failure_tol {
        *length *= 0.5;
        *failure_counter = 0;
        RadiusAction::Shrink
    } else {
        RadiusAction::Hold
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurboState {
    pub length: f64,
    pub initial: f64,
    pub minimum: f64,
    pub maximum: f64,
    pub success_limit: usize,
    pub failure_limit: usize,
    pub successes: usize,
    pub failures: usize,
}

impl TurboState {
    pub fn new(initial: f64, minimum: f64, maximum: f64, failure_limit: usize) -> Self {
        Self {
            length: initial,
            initial,
            minimum,
            maximum,
            success_limit: 3,
            failure_limit: failure_limit.max(1),
            successes: 0,
            failures: 0,
        }
    }

    /// Construct a `TurboState` with TuRBO failure tolerance
    /// `ceil(max(4 / num_arms, num_dim / num_arms))` unless overridden.
    pub fn for_dims(
        num_dim: usize,
        num_arms: usize,
        initial: f64,
        minimum: f64,
        maximum: f64,
        failure_override: Option<usize>,
    ) -> Self {
        let tol = match failure_override {
            Some(limit) => limit.max(1),
            None => turbo_tolerance(num_dim as f64, num_arms) as usize,
        };
        Self::new(initial, minimum, maximum, tol)
    }

    #[inline]
    pub const fn with_success(mut self, success_limit: usize) -> Self {
        self.success_limit = if success_limit == 0 { 1 } else { success_limit };
        self
    }

    #[inline]
    pub const fn with_tolerance(mut self, failure_limit: usize) -> Self {
        self.failure_limit = if failure_limit == 0 { 1 } else { failure_limit };
        self
    }

    #[inline]
    pub fn with_arms(
        mut self,
        num_dim: usize,
        num_arms: usize,
        failure_override: Option<usize>,
    ) -> Self {
        self.failure_limit = match failure_override {
            Some(limit) => limit.max(1),
            None => turbo_tolerance(num_dim as f64, num_arms) as usize,
        };
        self
    }

    /// Pure `#![no_std]` value transition returning `(next_state, action,
    /// restarted)`.
    #[inline]
    pub fn next_step(mut self, accepted: bool) -> (Self, RadiusAction, bool) {
        let mut successes = self.successes as i32;
        let mut failures = self.failures as i32;
        let action = turbo_adapt(
            &mut self.length,
            self.maximum,
            &mut successes,
            &mut failures,
            self.success_limit as i32,
            self.failure_limit as i32,
            Some(accepted),
        );
        self.successes = successes as usize;
        self.failures = failures as usize;
        let restarted = action == RadiusAction::Shrink && self.length < self.minimum;
        if restarted {
            // TuRBO restart: collapse below minimum resets to initial.
            self.length = self.initial;
            self.successes = 0;
            self.failures = 0;
        }
        (self, action, restarted)
    }

    /// Write volume-preserving ARD box bounds `[lo, hi]` around `center` in
    /// `[0, 1]^D`.
    #[inline]
    pub fn box_bounds<T: baux::semantics::real::Real>(
        self,
        center: &[T],
        sides: Option<&[T]>,
        lo: &mut [T],
        hi: &mut [T],
    ) {
        baux::semantics::neighbor::region_bounds(center, T::from_val(self.length), sides, lo, hi);
    }
}

/// Stateless `#![no_std]` global-domain (`NoTrustRegion`) state on `[0, 1]^D`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoTrustState {
    pub steps: u64,
    pub successes: u64,
}

impl NoTrustState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            steps: 0,
            successes: 0,
        }
    }

    #[inline]
    pub const fn next_step(self, accepted: bool) -> (Self, RadiusAction) {
        (
            Self {
                steps: self.steps.saturating_add(1),
                successes: self.successes.saturating_add(accepted as u64),
            },
            RadiusAction::Hold,
        )
    }

    #[inline]
    pub fn unit_bounds<T: baux::semantics::real::Real>(lo: &mut [T], hi: &mut [T]) {
        let d = lo.len().min(hi.len());
        for j in 0..d {
            lo[j] = T::ZERO;
            hi[j] = T::ONE;
        }
    }
}
