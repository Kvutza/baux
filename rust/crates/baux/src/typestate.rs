//! Compile-time typestate surrogate and optimizer protocols.

use core::marker::PhantomData;

use ndarray::{Array1, Array2, ArrayView2};

use crate::error::ENNError;
use crate::hash::AffineKey;
use crate::optimizer::{BayesOptimizer, EvaluationId};
pub use crate::scratch::ImLog;
use crate::sense::{BetterScore, Maximize, ObjectiveSense};
pub use crate::ticket::ProposalTicket;
use crate::unified_opt::{CpuBackend, OptBackend, UnifiedEngine};

mod phases;
mod surrogate;

pub use surrogate::{Fitted, TypedSurrogate, Unfitted};

/// Typestate marker: active optimizer ready to issue a proposal (`ask_step`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Ready;

/// Typestate marker: optimizer awaiting resolution (`tell_step` or
/// `cancel_step`) of an issued `ProposalTicket`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pending;

/// Typestate marker: optimizer requires initial warm-up observations.
#[derive(Clone, Copy, Debug, Default)]
pub struct Warmup;

/// Typestate marker: optimizer has completed warm-up and is ready for active
/// search.
#[derive(Clone, Copy, Debug, Default)]
pub struct Active;

/// Return tuple of [`TypedOptimizer::ask_step`].
pub type AskOutcome<O, B> = (TypedOptimizer<O, Pending, B>, ProposalTicket, AffineKey);

/// Sense- and backend-parametric typestate Bayesian optimizer.
pub struct TypedOptimizer<O: ObjectiveSense = Maximize, Phase = Warmup, B: OptBackend = CpuBackend>
{
    pub(super) engine: UnifiedEngine,
    pub(super) sense: O,
    pub(super) backend: B,
    pub(super) phase: PhantomData<fn() -> Phase>,
}

impl<O: ObjectiveSense, Phase, B: OptBackend> Clone for TypedOptimizer<O, Phase, B> {
    fn clone(&self) -> Self {
        self.fork().expect("TypedOptimizer fork failed")
    }
}

impl<O: ObjectiveSense, Phase> TypedOptimizer<O, Phase, CpuBackend> {
    #[inline(always)]
    pub fn inner(&self) -> &BayesOptimizer {
        self.engine
            .as_cpu()
            .expect("CpuBackend TypedOptimizer holds Cpu UnifiedEngine")
    }
}

impl<O: ObjectiveSense, Phase, B: OptBackend> TypedOptimizer<O, Phase, B> {
    #[inline(always)]
    pub fn engine(&self) -> &UnifiedEngine {
        &self.engine
    }

    #[inline(always)]
    pub fn into_engine(self) -> UnifiedEngine {
        self.engine
    }

    #[inline(always)]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    #[inline(always)]
    pub fn device_name(&self) -> &'static str {
        self.engine.device_name()
    }

    #[inline(always)]
    pub fn sense(&self) -> O {
        self.sense
    }

    /// Fork this typestate optimizer into an independent value branch in $O(1)$
    /// via `Arc` sharing.
    pub fn fork(&self) -> Result<Self, ENNError> {
        Ok(Self {
            engine: self.engine.fork()?,
            sense: self.sense,
            backend: self.backend.clone(),
            phase: PhantomData,
        })
    }

    /// True when `self` and `other` share identical `Arc`-backed storage.
    #[inline(always)]
    pub fn shares_storage(&self, other: &Self) -> bool {
        self.engine.shares_storage(&other.engine)
    }

    #[inline(always)]
    pub fn digest(&self) -> [u8; 32] {
        self.engine.digest()
    }

    #[inline(always)]
    pub fn digest_hex(&self) -> String {
        self.engine.digest_hex()
    }

    pub(super) fn canonicalize_y(&self, y: &ArrayView2<f64>) -> Array2<f64> {
        let sense = self.sense;
        y.mapv(|val| sense.score(val).raw())
    }

    /// Current incumbent point in natural domain coordinates.
    pub fn best_x(&self) -> Option<Array1<f64>> {
        self.engine.best_x()
    }

    /// Current incumbent objective value in natural (untransformed) units.
    pub fn best_y(&self) -> Option<f64> {
        let raw = self.engine.best_y()?;
        Some(self.sense.invert(BetterScore(raw)))
    }

    /// Number of retained observations across the optimizer.
    #[inline(always)]
    pub fn num_obs(&self) -> usize {
        self.engine.num_obs()
    }

    /// Number of configured trust-region slots.
    #[inline(always)]
    pub fn num_regions(&self) -> usize {
        self.engine.num_regions()
    }

    /// Current trust-region length.
    #[inline(always)]
    pub fn tr_length(&self) -> f64 {
        self.engine.tr_length()
    }

    /// Warm-up `(completed, budget)` progress when in the initialization phase.
    #[inline(always)]
    pub fn init_progress(&self) -> Option<(usize, usize)> {
        self.engine.init_progress()
    }

    /// Outstanding multi-region evaluation identities in ask order.
    #[inline(always)]
    pub fn pending_ids(&self) -> Option<Vec<EvaluationId>> {
        self.engine.pending_ids()
    }

    /// Serialize canonical optimizer state with a BLAKE3 integrity tag.
    pub fn freeze(&self) -> Result<Vec<u8>, ENNError> {
        self.engine.freeze()
    }

    /// Restore an equivalent optimizer state from a BLAKE3-verified checkpoint.
    pub fn thaw(&self, bytes: &[u8]) -> Result<Self, ENNError> {
        Ok(Self {
            engine: self.engine.thaw(bytes)?,
            sense: self.sense,
            backend: self.backend.clone(),
            phase: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    use crate::sense::Minimize;
    use crate::surrogate::ENNSurrogateConfig;
    use crate::surrogate_api::ObservationView;
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    use crate::unified_opt::AnyBackend;
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    use ndarray::Axis;
    use ndarray::array;

    #[test]
    fn surrogate_append() {
        let key = AffineKey::new(42);
        let x = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let y = array![[0.0], [1.0], [4.0]];

        let unfitted = TypedSurrogate::new(ENNSurrogateConfig {
            num_candidates: 4,
            num_samples: 2,
            ..Default::default()
        });

        let (fitted, key) = unfitted.fit_key(&x.view(), &y.view(), None, key).unwrap();
        assert_eq!(fitted.obs_len(), 3);

        let pred = fitted.predict(&array![[0.5, 0.5]].view()).unwrap();
        assert_eq!(pred.mu.shape(), &[1, 1]);

        let branch = fitted.clone();
        assert_eq!(branch.obs_len(), 3);

        let x_new = array![[3.0, 3.0]];
        let y_new = array![[9.0]];
        let (appended, key) = fitted
            .append_key(&x_new.view(), &y_new.view(), None, key)
            .unwrap();
        let _ = key.into_key();
        assert_eq!(appended.obs_len(), 4);
        assert_eq!(branch.obs_len(), 3);
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn metal_morbo() {
        use crate::config::{InitStrategy, turbo_enn};
        use crate::morbo::{MorboTRSettings, Rescalarize};
        use crate::optimizer::Strategy;
        use crate::trust_region::{TRLengthConfig, TrustRegionConfig};
        use crate::unified_opt::MetalBackend;

        // 1. Multi-region Metal portfolio with pending_ids + cancel_step + tell_step
        let bounds = array![[-4.0, 4.0], [-4.0, 4.0]];
        let reg_cfg = turbo_enn();
        let (reg_strat, _) =
            Strategy::experimental(2, 3, 4, crate::hash::Key::new(314).prng()).unwrap();
        let reg_eng = UnifiedEngine::new_strategy(
            bounds.clone(),
            reg_cfg,
            reg_strat,
            AnyBackend::Metal,
            crate::hash::Key::new(314),
        )
        .unwrap();
        let reg_warm = TypedOptimizer::from_engine(reg_eng, Minimize, MetalBackend);
        assert_eq!(reg_warm.num_regions(), 3);
        let key = AffineKey::new(314);
        let (x_init, reg_warm, key) = reg_warm.design_step(4, key).unwrap();
        let y_init = x_init
            .map_axis(Axis(1), |r| r[0].powi(2) + r[1].powi(2))
            .insert_axis(Axis(1));
        let (reg_ready, key) = reg_warm
            .activate_ready(&x_init.view(), &y_init.view(), key)
            .unwrap();
        let (reg_pend, ticket, key) = reg_ready.ask_step(2, key).unwrap();
        assert_eq!(reg_pend.pending_ids().unwrap().len(), 2);
        let (reg_ready, key) = reg_pend.cancel_step(ticket, key).unwrap();
        assert!(reg_ready.pending_ids().is_none());
        let (reg_pend, ticket, key) = reg_ready.ask_step(2, key).unwrap();
        let y_step = ticket
            .as_array()
            .map_axis(Axis(1), |r| r[0].powi(2) + r[1].powi(2))
            .insert_axis(Axis(1));
        let (reg_done, key) = reg_pend.tell_step(ticket, &y_step.view(), key).unwrap();
        let _ = key.into_key();
        assert_eq!(reg_done.num_obs(), 6);

        // 2. MORBO multi-objective on Metal
        let mut morbo_cfg = turbo_enn();
        morbo_cfg.trust_region = TrustRegionConfig::Morbo(MorboTRSettings {
            num_metrics: 2,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnRestart,
            noise_aware: false,
        });
        let morbo_eng = UnifiedEngine::new_strategy(
            bounds,
            morbo_cfg,
            Strategy::hybrid(InitStrategy::LHD, 4),
            AnyBackend::Metal,
            crate::hash::Key::new(2718),
        )
        .unwrap();
        let morbo_warm = TypedOptimizer::from_engine(morbo_eng, Maximize, MetalBackend);
        let mkey = AffineKey::new(2718);
        let (mx, morbo_warm, mkey) = morbo_warm.design_step(4, mkey).unwrap();
        let my = Array2::from_shape_fn((4, 2), |(i, j)| {
            if j == 0 {
                -(mx[[i, 0]].powi(2) + mx[[i, 1]].powi(2))
            } else {
                -((mx[[i, 0]] - 1.0).powi(2) + (mx[[i, 1]] - 1.0).powi(2))
            }
        });
        let (morbo_ready, mkey) = morbo_warm
            .activate_ready(&mx.view(), &my.view(), mkey)
            .unwrap();
        let (morbo_pend, mticket, mkey) = morbo_ready.ask_step(2, mkey).unwrap();
        let my_step = Array2::from_shape_fn((2, 2), |(i, j)| {
            let r = mticket.as_array();
            if j == 0 {
                -(r[[i, 0]].powi(2) + r[[i, 1]].powi(2))
            } else {
                -((r[[i, 0]] - 1.0).powi(2) + (r[[i, 1]] - 1.0).powi(2))
            }
        });
        let (morbo_done, mkey) = morbo_pend
            .tell_step(mticket, &my_step.view(), mkey)
            .unwrap();
        let _ = mkey.into_key();
        assert_eq!(morbo_done.num_obs(), 6);
        assert!(morbo_done.engine().best_halves().is_some());

        // 3. Multi-arm regional restart via ask_halves/tell_halves (arms = 4,
        //    fail_tolerance = 1)
        let (mut rst_strat, _) =
            Strategy::experimental(2, 2, 4, crate::hash::Key::new(777).prng()).unwrap();
        if let Strategy::Experimental(ref mut st) = rst_strat {
            st.multi_tr.config.fail_tolerance = 1;
        }
        let mut rst_cfg = turbo_enn();
        rst_cfg.trust_region = TrustRegionConfig::Turbo(TRLengthConfig::new(0.8, 0.75, 1.6));
        let rst_eng = UnifiedEngine::new_strategy(
            array![[-4.0, 4.0], [-4.0, 4.0]],
            rst_cfg,
            rst_strat,
            AnyBackend::Metal,
            crate::hash::Key::new(777),
        )
        .unwrap();
        let rng = crate::hash::Key::new(777).prng();
        let (next_eng, w_rows, rng) = rst_eng.ask_halves(4, rng).unwrap();
        let w_y = array![[10.0], [9.0], [8.0], [7.0]];
        let (mut rst_eng, mut rng) = next_eng
            .tell_halves(&w_rows, &w_y.view(), None, rng)
            .unwrap();
        for round in 0..4 {
            let (next_eng, rows, next_rng) = rst_eng.ask_halves(4, rng).unwrap();
            assert!(!rows.is_empty());
            let bad_y = Array2::from_elem((rows.len(), 1), -100.0 - (round as f64));
            let (next_eng, next_rng) = next_eng
                .tell_halves(&rows, &bad_y.view(), None, next_rng)
                .unwrap();
            rst_eng = next_eng;
            rng = next_rng;
        }
        assert!(rst_eng.obs_count() >= 8);
    }
}
