//! Strategy state definitions compiling into `WarmupSchedule` and
//! `TrustRegionState`.

use crate::config::InitStrategy;
use crate::error::ENNError;
use crate::hash::Prng;

use super::multi_tr::{
    MultiTrustRegionConfig, MultiTrustRegionState, PendingProposal, SharingPolicy,
};
use super::observation_delta::WarmupSchedule;

/// Strategy state for initialization phase.
#[derive(Debug, Clone)]
pub struct InitStrategyState {
    pub strategy_type: InitStrategy,
    pub num_init: usize,
    pub completed: usize,
}

impl InitStrategyState {
    pub fn new(strategy_type: InitStrategy, num_init: usize) -> Self {
        Self {
            strategy_type,
            num_init,
            completed: 0,
        }
    }
}

/// Strategy state for TuRBO normal phase.
#[derive(Debug, Clone, Default)]
pub struct TurboStrategyState;

/// Strategy state for the experimental multi-trust-region phase.
#[derive(Debug, Clone)]
pub struct StrategyState {
    pub init: InitStrategyState,
    pub multi_tr: MultiTrustRegionState,
    pub in_init: bool,
    pub pending_proposal: Option<PendingProposal>,
}

impl StrategyState {
    pub fn new(
        num_dim: usize,
        num_regions: usize,
        num_init: usize,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let mut config = MultiTrustRegionConfig::new(num_regions, Default::default());
        config.sharing_policy = SharingPolicy::BoxContain;
        Self::configured(num_dim, config, num_init, rng)
    }

    pub fn configured(
        num_dim: usize,
        config: MultiTrustRegionConfig,
        num_init: usize,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let (multi_tr, rng) = MultiTrustRegionState::new(num_dim, config, None, rng)
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        Ok((
            Self {
                init: InitStrategyState::new(InitStrategy::LHD, num_init),
                multi_tr,
                in_init: num_init > 0,
                pending_proposal: None,
            },
            rng,
        ))
    }
}

/// Strategy specification builder compiling into `WarmupSchedule` and
/// `TrustRegionState`.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Strategy {
    /// Initialization-only strategy.
    Init(InitStrategyState),
    /// TuRBO normal strategy.
    Turbo(TurboStrategyState),
    /// Hybrid: initialization then TuRBO.
    Hybrid {
        init: InitStrategyState,
        turbo: TurboStrategyState,
        in_init: bool,
    },
    /// Experimental multi-trust-region strategy.
    Experimental(StrategyState),
}

impl Strategy {
    /// Create a new initialization-only strategy.
    pub fn init(strategy_type: InitStrategy, num_init: usize) -> Self {
        Strategy::Init(InitStrategyState::new(strategy_type, num_init))
    }

    /// Create a new TuRBO strategy.
    pub fn turbo() -> Self {
        Strategy::Turbo(TurboStrategyState)
    }

    /// Create a new experimental multi-trust-region strategy.
    pub fn experimental(
        num_dim: usize,
        num_regions: usize,
        num_init: usize,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let (state, rng) = StrategyState::new(num_dim, num_regions, num_init, rng)?;
        Ok((Strategy::Experimental(state), rng))
    }

    /// Create a new hybrid strategy.
    pub fn hybrid(init_strategy: InitStrategy, num_init: usize) -> Self {
        Strategy::Hybrid {
            init: InitStrategyState::new(init_strategy, num_init),
            turbo: TurboStrategyState,
            in_init: true,
        }
    }

    /// Get initialization progress if applicable.
    pub fn init_progress(&self) -> Option<(usize, usize)> {
        match self {
            Strategy::Init(state) => Some((state.completed, state.num_init)),
            Strategy::Hybrid {
                init,
                in_init: true,
                ..
            } => Some((init.completed, init.num_init)),
            Strategy::Experimental(state) if state.in_init => {
                Some((state.init.completed, state.init.num_init))
            }
            _ => None,
        }
    }

    pub(crate) fn into_roles(
        self,
    ) -> (
        WarmupSchedule,
        Option<(MultiTrustRegionState, Option<PendingProposal>)>,
    ) {
        match self {
            Strategy::Init(s) => (
                WarmupSchedule::design_only(s.strategy_type, s.num_init, s.completed),
                None,
            ),
            Strategy::Turbo(_) => (WarmupSchedule::active(InitStrategy::LHD, 0, 0, false), None),
            Strategy::Hybrid { init, in_init, .. } => (
                WarmupSchedule::active(init.strategy_type, init.num_init, init.completed, in_init),
                None,
            ),
            Strategy::Experimental(s) => (
                WarmupSchedule::active(
                    s.init.strategy_type,
                    s.init.num_init,
                    s.init.completed,
                    s.in_init,
                ),
                Some((s.multi_tr, s.pending_proposal)),
            ),
        }
    }
}
