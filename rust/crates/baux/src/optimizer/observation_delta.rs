//! Warmup lifecycle, append-only observation deltas, and checkpoint
//! entrypoints.

use ndarray::{Array2, ArrayView2};

use crate::config::InitStrategy;
use crate::error::ENNError;

mod freeze;
mod thaw;

pub(crate) use freeze::{freeze_full, freeze_state};
pub(crate) use thaw::{thaw_full, thaw_state};

/// Host-language pure state cursor metadata embedded in portable checkpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostCursor {
    pub seed: u64,
    pub epoch: u64,
    pub identified: bool,
    pub id_map: Vec<(u64, u64)>,
}

/// Closed phase lifecycle of the optimizer state machine (eliminating boolean
/// `in_init` flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lifecycle {
    /// Space-filling design only (e.g. LHD-only).
    DesignOnly,
    /// Initial warm-up phase before entering active trust-region search.
    Warmup,
    /// Active trust-region / surrogate search phase.
    Active,
}

/// Alias preserving source compatibility for callers naming `WarmupMode`.
pub type WarmupMode = Lifecycle;

/// Unified lifecycle state for initial warmup, post-restart local warmup, and
/// generation tracking.
#[derive(Debug, Clone)]
pub struct WarmupSchedule {
    pub kind: InitStrategy,
    pub budget: usize,
    pub completed: usize,
    pub mode: Lifecycle,
    pub reinit_left: Option<usize>,
    pub generation: usize,
}

impl WarmupSchedule {
    pub fn design_only(kind: InitStrategy, budget: usize, completed: usize) -> Self {
        Self {
            kind,
            budget,
            completed,
            mode: Lifecycle::DesignOnly,
            reinit_left: None,
            generation: 0,
        }
    }

    pub fn active(kind: InitStrategy, budget: usize, completed: usize, in_init: bool) -> Self {
        Self {
            kind,
            budget,
            completed,
            mode: if in_init {
                Lifecycle::Warmup
            } else {
                Lifecycle::Active
            },
            reinit_left: None,
            generation: 0,
        }
    }

    pub fn progress(&self) -> Option<(usize, usize)> {
        match self.mode {
            Lifecycle::DesignOnly | Lifecycle::Warmup => Some((self.completed, self.budget)),
            Lifecycle::Active => None,
        }
    }

    pub fn in_init(&self) -> bool {
        matches!(self.mode, Lifecycle::DesignOnly | Lifecycle::Warmup)
    }

    pub fn advance_init(mut self, rows: usize) -> Self {
        self.completed += rows;
        self
    }

    pub fn check_transition(mut self) -> Self {
        if self.mode == Lifecycle::Warmup && self.completed >= self.budget {
            self.mode = Lifecycle::Active;
        }
        self
    }

    pub fn restart_local(mut self) -> Self {
        self.generation += 1;
        self.reinit_left = (self.budget > 0).then_some(self.budget);
        self
    }

    pub fn consume_reinit(mut self, count: usize) -> Self {
        if let Some(left) = self.reinit_left {
            let remaining = left.saturating_sub(count);
            self.reinit_left = (remaining > 0).then_some(remaining);
        }
        self
    }

    pub(crate) fn mode_tag(&self) -> u8 {
        match self.mode {
            Lifecycle::DesignOnly => 0,
            Lifecycle::Active => 1,
            Lifecycle::Warmup => 2,
        }
    }

    pub(crate) fn from_tag(tag: u8) -> Result<Lifecycle, ENNError> {
        match tag {
            0 => Ok(Lifecycle::DesignOnly),
            1 => Ok(Lifecycle::Active),
            2 => Ok(Lifecycle::Warmup),
            _ => Err(ENNError::InvalidParameter(
                "invalid frozen warmup mode".into(),
            )),
        }
    }

    pub(crate) fn hash_state(&self, buf: &mut Vec<u8>) {
        buf.push(match self.kind {
            InitStrategy::LHD => 0,
            InitStrategy::Random => 1,
        });
        buf.extend_from_slice(&self.budget.to_le_bytes());
        buf.extend_from_slice(&self.completed.to_le_bytes());
        buf.extend_from_slice(&self.generation.to_le_bytes());
        buf.push(self.mode_tag());
        buf.extend_from_slice(&self.reinit_left.unwrap_or(usize::MAX).to_le_bytes());
    }
}

/// Result of an append-only observation batch.
#[derive(Debug, Clone)]
pub struct ObservationDelta {
    pub old_n: usize,
    pub new_n: usize,
    pub x_new: Array2<f64>,
    pub y_new: Array2<f64>,
}

impl ObservationDelta {
    pub fn x_view(&self) -> ArrayView2<'_, f64> {
        self.x_new.view()
    }

    pub fn y_view(&self) -> ArrayView2<'_, f64> {
        self.y_new.view()
    }
}

pub(crate) fn observation_batch(
    old_n: usize,
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
) -> Result<ObservationDelta, ENNError> {
    let new_n = old_n.saturating_add(x.nrows());
    if new_n <= old_n {
        return Err(ENNError::InvalidParameter(
            "observation delta requires appended rows".to_string(),
        ));
    }
    Ok(ObservationDelta {
        old_n,
        new_n,
        x_new: x.to_owned(),
        y_new: y.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn observation_appends() {
        let x = array![[1.0, 0.0]];
        let y = array![[2.0]];
        let delta = observation_batch(1, &x.view(), &y.view()).unwrap();
        assert_eq!(delta.old_n, 1);
        assert_eq!(delta.new_n, 2);
        assert_eq!(delta.x_new.nrows(), 1);
        assert_eq!(delta.y_new.nrows(), 1);
        let _ = delta.x_view();
        let _ = delta.y_view();
        assert!(std::mem::size_of::<ObservationDelta>() > 0);
    }
}
