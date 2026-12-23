use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::error::ENNError;
use crate::hash::Prng;
use crate::morbo::{MorboTrustRegion, Rescalarize};
use crate::optimizer::multi_tr::{MultiTrustRegionState, PendingProposal};
use crate::trust_region::{TrustRegionConfig, TrustRegionError, TurboTrustRegion};

mod wire;

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum TrustRegionState {
    Turbo(TurboTrustRegion),
    Morbo(MorboTrustRegion),
    Multi {
        state: MultiTrustRegionState,
        pending: Option<PendingProposal>,
    },
}

impl TrustRegionState {
    pub(crate) const fn sentinel() -> Self {
        Self::Turbo(TurboTrustRegion::new(
            0,
            crate::trust_region::TRLengthConfig {
                length_init: 0.0,
                length_min: 0.0,
                length_max: 0.0,
            },
        ))
    }

    pub fn from_config(
        num_dim: usize,
        config: &TrustRegionConfig,
        rng: Prng,
    ) -> Result<(Self, Prng), TrustRegionError> {
        match config {
            TrustRegionConfig::Turbo(cfg) => Ok((
                TrustRegionState::Turbo(TurboTrustRegion::new(num_dim, *cfg)),
                rng,
            )),
            TrustRegionConfig::Morbo(settings) => {
                let (morbo, rng) = MorboTrustRegion::new(num_dim, settings.clone(), rng)?;
                Ok((TrustRegionState::Morbo(morbo), rng))
            }
        }
    }

    pub fn multi(state: MultiTrustRegionState, pending: Option<PendingProposal>) -> Self {
        Self::Multi { state, pending }
    }

    pub fn is_morbo(&self) -> bool {
        matches!(self, TrustRegionState::Morbo(_))
    }

    pub fn is_multi(&self) -> bool {
        matches!(self, TrustRegionState::Multi { .. })
    }

    pub fn morbo(&self) -> Option<&MorboTrustRegion> {
        match self {
            TrustRegionState::Morbo(m) => Some(m),
            _ => None,
        }
    }

    pub fn length(&self) -> f64 {
        match self {
            TrustRegionState::Turbo(t) => t.length(),
            TrustRegionState::Morbo(m) => m.length(),
            TrustRegionState::Multi { state, .. } => state.lengths.get(0).copied().unwrap_or(0.0),
        }
    }

    /// Observations accounted for by the TuRBO length-adaptation state (0 for
    /// Morbo/Multi).
    pub fn turbo_obs(&self) -> usize {
        match self {
            TrustRegionState::Turbo(t) => t.prev_obs(),
            TrustRegionState::Morbo(_) | TrustRegionState::Multi { .. } => 0,
        }
    }

    pub fn set_obs(mut self, prev_obs: usize) -> Self {
        if let TrustRegionState::Turbo(t) = &mut self {
            *t = t.set_watermark(prev_obs);
        }
        self
    }

    pub fn seed_baseline(mut self, best_value: f64, prev_obs: usize) -> Self {
        if let TrustRegionState::Turbo(t) = &mut self {
            *t = t.seed_baseline(best_value, prev_obs);
        }
        self
    }

    pub fn set_arms(self, num_arms: usize) -> Self {
        match self {
            TrustRegionState::Turbo(t) => TrustRegionState::Turbo(t.set_arms(num_arms)),
            TrustRegionState::Morbo(m) => TrustRegionState::Morbo(m.set_arms(num_arms)),
            TrustRegionState::Multi { .. } => self,
        }
    }

    pub fn compute_bounds(
        &self,
        x_center: &ArrayView1<f64>,
        lengthscales: Option<&ArrayView1<f64>>,
    ) -> (Array1<f64>, Array1<f64>) {
        match self {
            TrustRegionState::Turbo(t) => t.compute_bounds(x_center, lengthscales),
            TrustRegionState::Morbo(m) => m.compute_bounds(x_center, lengthscales),
            TrustRegionState::Multi { state, .. } => state.compute_bounds(0, lengthscales),
        }
    }

    pub fn needs_restart(&self) -> bool {
        match self {
            TrustRegionState::Turbo(t) => t.needs_restart(),
            TrustRegionState::Morbo(m) => m.needs_restart(),
            TrustRegionState::Multi { .. } => false,
        }
    }

    pub fn restart(self, rng: Option<Prng>) -> (Self, Option<Prng>) {
        match self {
            TrustRegionState::Turbo(t) => (TrustRegionState::Turbo(t.restart()), rng),
            TrustRegionState::Morbo(m) => {
                let (next_m, rng) = m.restart(rng);
                (TrustRegionState::Morbo(next_m), rng)
            }
            TrustRegionState::Multi { .. } => (self, rng),
        }
    }

    pub fn restart_local(self) -> Self {
        match self {
            TrustRegionState::Turbo(t) => TrustRegionState::Turbo(t.restart_local()),
            TrustRegionState::Morbo(m) => TrustRegionState::Morbo(m.restart(None).0),
            TrustRegionState::Multi { .. } => self,
        }
    }

    pub fn resample_propose(self, rng: Prng) -> (Self, bool, Prng) {
        match self {
            TrustRegionState::Morbo(m) => {
                if m.rescalarize() == Rescalarize::OnPropose {
                    let (next_m, rng) = m.resample_weights(rng);
                    (TrustRegionState::Morbo(next_m), true, rng)
                } else {
                    (TrustRegionState::Morbo(m), false, rng)
                }
            }
            other => (other, false, rng),
        }
    }

    pub fn num_metrics(&self) -> usize {
        match self {
            TrustRegionState::Turbo(_) | TrustRegionState::Multi { .. } => 1,
            TrustRegionState::Morbo(m) => m.num_metrics(),
        }
    }

    pub fn morbo_scalarize(
        &self,
        y: &ArrayView2<f64>,
        clip: bool,
    ) -> Result<Array1<f64>, TrustRegionError> {
        match self {
            TrustRegionState::Morbo(m) => m.scalarize(y, clip),
            _ => Err(TrustRegionError::InvalidState(
                "scalarize requires Morbo trust region".to_string(),
            )),
        }
    }

    pub fn morbo_only(self, y_new: &ArrayView2<f64>) -> Result<Self, ENNError> {
        match self {
            TrustRegionState::Morbo(m) => Ok(TrustRegionState::Morbo(m.update_incremental(y_new))),
            _ => Err(ENNError::InvalidParameter(
                "morbo_only requires Morbo".to_string(),
            )),
        }
    }

    pub fn update_morbo(
        self,
        y_incumbent: &ArrayView1<f64>,
        num_obs: usize,
    ) -> Result<Self, ENNError> {
        match self {
            TrustRegionState::Morbo(m) => {
                let next_m = m
                    .update_only(y_incumbent, num_obs)
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                Ok(TrustRegionState::Morbo(next_m))
            }
            _ => Err(ENNError::InvalidParameter(
                "update_morbo requires Morbo".to_string(),
            )),
        }
    }

    pub fn rescale_morbo(
        self,
        num_obs: usize,
        incumbent: Option<ndarray::Array1<f64>>,
    ) -> Result<Self, ENNError> {
        match self {
            TrustRegionState::Morbo(m) => {
                let next_m = m
                    .rescalarize_weights(num_obs, incumbent)
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                Ok(TrustRegionState::Morbo(next_m))
            }
            other => Ok(other),
        }
    }

    pub fn tell_update(
        self,
        y_all: &ArrayView2<f64>,
        y_incumbent: &ArrayView1<f64>,
        num_obs: usize,
    ) -> Result<Self, ENNError> {
        match self {
            TrustRegionState::Turbo(t) => {
                if y_all.ncols() != 1 || y_incumbent.len() != 1 {
                    return Err(ENNError::InvalidParameter(
                        "Turbo TR expects 1 objective column and 1 incumbent scalar".to_string(),
                    ));
                }
                let y_1d = y_all.column(0);
                let next_t = t
                    .update_history(&y_1d, num_obs, y_incumbent[0])
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                Ok(TrustRegionState::Turbo(next_t))
            }
            TrustRegionState::Morbo(m) => {
                let next_m = m
                    .update(&y_all.view(), y_incumbent)
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                Ok(TrustRegionState::Morbo(next_m))
            }
            TrustRegionState::Multi { .. } => Ok(self),
        }
    }

    /// TuRBO trust-region update from the newly told batch only (O(batch), not
    /// O(history)).
    pub fn update_batch(
        self,
        y_new: &ArrayView2<f64>,
        y_incumbent: &ArrayView1<f64>,
        num_obs: usize,
    ) -> Result<Self, ENNError> {
        match self {
            TrustRegionState::Turbo(t) => {
                if y_new.ncols() != 1 || y_incumbent.len() != 1 {
                    return Err(ENNError::InvalidParameter(
                        "Turbo TR expects 1 objective column and 1 incumbent scalar".to_string(),
                    ));
                }
                let y_1d = y_new.column(0);
                let next_t = t
                    .update_batch(&y_1d, num_obs, y_incumbent[0])
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                Ok(TrustRegionState::Turbo(next_t))
            }
            TrustRegionState::Morbo(m) => {
                let next_m = m
                    .update(&y_new.view(), y_incumbent)
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                Ok(TrustRegionState::Morbo(next_m))
            }
            TrustRegionState::Multi { .. } => Ok(self),
        }
    }

    pub fn update_posterior(
        self,
        posterior: &super::obs_access::PosteriorStore,
        y_incumbent: &ArrayView1<f64>,
        num_obs: usize,
    ) -> Result<Self, ENNError> {
        if let Some(y_obs) = posterior.y_obs() {
            self.tell_update(&y_obs.view(), y_incumbent, num_obs)
        } else {
            Ok(self)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    use crate::morbo::{MorboTRSettings, Rescalarize};
    use crate::trust_region::{TRLengthConfig, TrustRegionConfig};

    fn morbo_cfg(rescalarize: Rescalarize) -> TrustRegionConfig {
        TrustRegionConfig::Morbo(MorboTRSettings {
            num_metrics: 2,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize,
            noise_aware: false,
        })
    }

    #[test]
    fn morbo_config() {
        let rng = Prng::from_seed(99);
        let (tr, rng) =
            TrustRegionState::from_config(3, &morbo_cfg(Rescalarize::OnPropose), rng).unwrap();
        assert!(tr.is_morbo());
        assert_eq!(tr.num_metrics(), 2);
        let (next_tr, resampled, _) = tr.resample_propose(rng);
        assert!(resampled);
        let _ = next_tr;
    }

    #[test]
    fn morbo_propose2() {
        let rng = Prng::from_seed(11);
        let (tr, rng) =
            TrustRegionState::from_config(2, &morbo_cfg(Rescalarize::OnPropose), rng).unwrap();
        let w0 = tr.morbo().expect("morbo").weights().to_owned();
        let (tr, resampled1, rng) = tr.resample_propose(rng);
        assert!(resampled1);
        let w1 = tr.morbo().expect("morbo").weights().to_owned();
        let (tr, resampled2, _) = tr.resample_propose(rng);
        assert!(resampled2);
        let w2 = tr.morbo().expect("morbo").weights().to_owned();
        assert_ne!(w0, w1);
        assert_ne!(w1, w2);
    }

    #[test]
    fn turbo_max() {
        let mut tr = TrustRegionState::Turbo(TurboTrustRegion::new(2, TRLengthConfig::default()));
        tr = tr.set_arms(1);
        let y0 = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();
        tr = tr.tell_update(&y0.view(), &array![1.0].view(), 1).unwrap();
        let len_before = tr.length();

        for (i, inc_val) in [2.0_f64, 3.0, 4.0].into_iter().enumerate() {
            let n = i + 2;
            let mut vals = vec![1.0];
            vals.extend(std::iter::repeat_n(0.5, n - 1));
            let y_mat = Array2::from_shape_vec((n, 1), vals).unwrap();
            tr = tr
                .tell_update(&y_mat.view(), &array![inc_val].view(), n)
                .unwrap();
        }
        assert!(tr.length() > len_before);
    }

    #[test]
    fn morbo_restart() {
        let rng = Prng::from_seed(12);
        let (tr, rng) =
            TrustRegionState::from_config(2, &morbo_cfg(Rescalarize::OnRestart), rng).unwrap();
        let w0 = tr.morbo().expect("morbo").weights().to_owned();
        let (tr, resampled, rng) = tr.resample_propose(rng);
        assert!(!resampled);
        let w1 = tr.morbo().expect("morbo").weights().to_owned();
        assert_eq!(w0, w1);
        let (tr, _) = tr.restart(Some(rng));
        let w2 = tr.morbo().expect("morbo").weights().to_owned();
        assert_ne!(w1, w2);
    }
}
