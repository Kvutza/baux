//! Morbo trust region: pure functional Chebyshev scalarization and arbitrary
//! multi-region hypervolume control over an inner TuRBO trust region.

use std::sync::Arc;

use ndarray::Array1;

use crate::hash::{AffineKey, Key, Prng};
pub use crate::trust_region::{MorboTRSettings, Rescalarize};
use crate::trust_region::{TrustRegionError, TurboTrustRegion};

mod control;
mod scalar;

pub use scalar::{max_region, scalarize_ranges, select_region};

/// Pure deterministic Dirichlet(1) (`Exp(1)` simplex) projection from `(0, 1)`
/// uniforms.
pub fn simplex_uniforms(uniforms: &[f64]) -> Array1<f64> {
    let num_metrics = uniforms.len();
    if num_metrics == 0 {
        return Array1::zeros(0);
    }
    let mut out = Array1::zeros(num_metrics);
    let mut sum = 0.0;
    for (m, &raw) in uniforms.iter().enumerate() {
        let u = raw.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        let g = (-u.ln()).max(1e-300);
        out[m] = g;
        sum += g;
    }
    if sum > 0.0 && sum.is_finite() {
        out.mapv_inplace(|v| v / sum);
    } else {
        out.fill(1.0 / num_metrics as f64);
    }
    out
}

/// Pure stateless Dirichlet(1) (`Exp(1)` simplex) draw derived from `Key::fold`
/// via shared `#![no_std]` [`crate::baux::semantics::morbo::sample_simplex`].
pub fn sample_simplex(num_metrics: usize, key: Key) -> Array1<f64> {
    let mut out = Array1::zeros(num_metrics);
    crate::baux::semantics::morbo::sample_simplex(key, out.as_slice_mut().expect("contiguous"));
    out
}

/// Pure stateless preference-weighted exponential simplex draw from
/// `Key::fold`.
pub fn sample_prefs(prefs: &[f64], key: Key) -> Result<Array1<f64>, TrustRegionError> {
    if prefs.is_empty() || prefs.iter().any(|&p| !p.is_finite() || p <= 0.0) {
        return Err(TrustRegionError::InvalidParameter(
            "MORBO preferences must contain positive finite values".into(),
        ));
    }
    let mut out = Array1::zeros(prefs.len());
    let mut sum = 0.0;
    for (m, &pref) in prefs.iter().enumerate() {
        let u = crate::baux::semantics::random::u64_f53(key.fold(m as u64).seed())
            .clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        let g = (-u.ln() * pref).max(1e-300);
        out[m] = g;
        sum += g;
    }
    if sum > 0.0 && sum.is_finite() {
        out.mapv_inplace(|v| v / sum);
    } else {
        let p_sum: f64 = prefs.iter().sum();
        for (m, &pref) in prefs.iter().enumerate() {
            out[m] = pref / p_sum;
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct MorboTrustRegion {
    pub(super) inner: TurboTrustRegion,
    pub(super) num_metrics: usize,
    pub(super) alpha: f64,
    pub(super) rescalarize: Rescalarize,
    pub(super) noise_aware: bool,
    pub(super) weights: Arc<Array1<f64>>,
    pub(super) y_min: Option<Arc<Array1<f64>>>,
    pub(super) y_max: Option<Arc<Array1<f64>>>,
    pub(super) incumbent_y_raw: Option<Arc<Array1<f64>>>,
    pub(super) score_min: Option<f64>,
    pub(super) score_max: Option<f64>,
    pub(super) score_count: usize,
}

impl MorboTrustRegion {
    /// Pure functional constructor driven by an immutable [`Key`].
    pub fn new_key(
        num_dim: usize,
        settings: MorboTRSettings,
        key: Key,
    ) -> Result<Self, TrustRegionError> {
        if settings.num_metrics < 2 {
            return Err(TrustRegionError::InvalidParameter(format!(
                "num_metrics must be >= 2 for MORBO, got {}",
                settings.num_metrics
            )));
        }
        let inner = TurboTrustRegion::new(num_dim, settings.length);
        let weights = Arc::new(sample_simplex(settings.num_metrics, key));
        Ok(Self {
            inner,
            num_metrics: settings.num_metrics,
            alpha: settings.alpha,
            rescalarize: settings.rescalarize,
            noise_aware: settings.noise_aware,
            weights,
            y_min: None,
            y_max: None,
            incumbent_y_raw: None,
            score_min: None,
            score_max: None,
            score_count: 0,
        })
    }

    /// Affine-key constructor advancing the PRNG token in a single linear step.
    pub fn new_affine(
        num_dim: usize,
        settings: MorboTRSettings,
        key: AffineKey,
    ) -> Result<(Self, AffineKey), TrustRegionError> {
        let (draw, next) = key.step();
        Ok((Self::new_key(num_dim, settings, draw)?, next))
    }

    /// Pure [`Prng`] constructor delegating to [`simplex_uniforms`].
    pub fn new(
        num_dim: usize,
        settings: MorboTRSettings,
        rng: Prng,
    ) -> Result<(Self, Prng), TrustRegionError> {
        let base = Self::new_key(num_dim, settings, Key::default())?;
        Ok(base.resample_weights(rng))
    }

    #[inline(always)]
    pub const fn num_metrics(&self) -> usize {
        self.num_metrics
    }

    #[inline(always)]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    #[inline(always)]
    pub const fn noise_aware(&self) -> bool {
        self.noise_aware
    }

    #[inline(always)]
    pub const fn length(&self) -> f64 {
        self.inner.length()
    }

    #[inline(always)]
    pub fn weights(&self) -> &Array1<f64> {
        &self.weights
    }

    pub fn set_weights(mut self, weights: &[f64]) -> Result<Self, TrustRegionError> {
        if weights.len() != self.num_metrics
            || weights
                .iter()
                .any(|weight| !weight.is_finite() || *weight <= 0.0)
        {
            return Err(TrustRegionError::InvalidParameter(
                "MORBO weights must contain one positive finite value per metric".into(),
            ));
        }
        let sum = weights.iter().sum::<f64>();
        let dst = Arc::make_mut(&mut self.weights);
        for (slot, &weight) in dst.iter_mut().zip(weights.iter()) {
            *slot = weight / sum;
        }
        Ok(self)
    }

    pub fn y_min(&self) -> Option<&Array1<f64>> {
        self.y_min.as_deref()
    }

    pub fn y_max(&self) -> Option<&Array1<f64>> {
        self.y_max.as_deref()
    }

    #[inline(always)]
    pub const fn rescalarize(&self) -> Rescalarize {
        self.rescalarize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust_region::TRLengthConfig;
    use ndarray::array;

    #[test]
    fn morbo_range() {
        let y = array![[1.0, 2.0], [1.0, 3.0]];
        let y_min = array![1.0, 2.0];
        let y_max = array![1.0, 5.0];
        let w = array![0.5, 0.5];
        let scores = scalarize_ranges(
            &y.view(),
            &y_min.view(),
            &y_max.view(),
            &w.view(),
            0.1,
            2,
            true,
        )
        .unwrap();
        assert!((scores[0] - 0.025).abs() < 1e-12);
        assert!((scores[1] - 0.208_333_333_333_333_34).abs() < 1e-12);
    }

    #[test]
    fn incumbent_ranges() {
        let settings = MorboTRSettings {
            num_metrics: 2,
            alpha: 0.1,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnRestart,
            noise_aware: false,
        };
        let tr = MorboTrustRegion::new_key(2, settings, Key::new(7))
            .unwrap()
            .set_weights(&[0.5, 0.5])
            .unwrap()
            .update_incremental(&array![[0.0, 0.0], [100.0, 10.0]].view());

        let candidates = array![[10.0, 9.0], [9.0, 10.0]];
        let local = tr.scalarize_local(&candidates.view()).unwrap();
        let global = tr.scalarize(&candidates.view(), true).unwrap();
        let row0 = tr.scalarize_row(&[10.0, 9.0], true).unwrap();

        assert!((local[0] - 0.05).abs() < 1e-12);
        assert!((local[1] - 0.05).abs() < 1e-12);
        assert!((row0 - global[0]).abs() < 1e-12);
        assert_ne!(local, global);
    }

    #[test]
    fn morbo_2026() {
        let settings = MorboTRSettings {
            num_metrics: 3,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnRestart,
            noise_aware: false,
        };
        let rng = Prng::from_seed(2026);
        let (tr, _) = MorboTrustRegion::new(2, settings, rng).unwrap();
        let s: f64 = tr.weights().iter().sum();
        assert!((s - 1.0).abs() < 1e-12);
        assert!(tr.weights().iter().all(|&x| x > 0.0));
    }

    #[test]
    fn morbo_metrics2() {
        let settings = MorboTRSettings {
            num_metrics: 1,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnRestart,
            noise_aware: false,
        };
        let result = MorboTrustRegion::new_key(2, settings, Key::new(7));
        assert!(
            result.is_err(),
            "MORBO requires num_metrics >= 2 (Python MultiObjectiveConfig parity)"
        );
    }

    #[test]
    fn morbo_panic() {
        let settings = MorboTRSettings {
            num_metrics: 0,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnRestart,
            noise_aware: false,
        };
        let result = MorboTrustRegion::new_key(2, settings, Key::new(99));
        assert!(result.is_err());
    }

    #[test]
    fn morbo_initial() {
        let settings = MorboTRSettings {
            num_metrics: 2,
            alpha: 0.1,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnRestart,
            noise_aware: false,
        };
        let mut tr = MorboTrustRegion::new_key(2, settings, Key::new(1))
            .unwrap()
            .set_arms(2);
        let y = array![[1.0, 2.0], [2.0, 3.0]];
        let inc = array![2.0, 3.0];
        tr = tr.update(&y.view(), &inc.view()).unwrap();
        assert!(tr.incumbent_y_raw.is_some());
        assert_eq!(tr.score_count, 1);
        assert_eq!(tr.score_min, tr.score_max);

        tr = tr.restart_key(None);
        assert_eq!(tr.score_count, 0);
        assert_eq!(tr.score_min, None);
        assert_eq!(tr.score_max, None);
    }

    #[test]
    fn batch_update() {
        let settings = MorboTRSettings {
            num_metrics: 2,
            alpha: 0.1,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnRestart,
            noise_aware: false,
        };
        let rng = Prng::from_seed(42);
        let (mut tr, _) = MorboTrustRegion::new(2, settings, rng).unwrap();
        let y = array![[1.0, 2.0], [2.0, 3.0]];
        let inc = array![2.0, 3.0];
        tr = tr.update(&y.view(), &inc.view()).unwrap();
        assert!(tr.incumbent_y_raw.is_some());
        assert_eq!(tr.score_count, 1);
    }

    #[test]
    fn key_arbitraries() {
        let settings = MorboTRSettings {
            num_metrics: 2,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::EveryStep,
            noise_aware: true,
        };
        let (tr, ak) = MorboTrustRegion::new_affine(3, settings, AffineKey::new(123)).unwrap();
        assert!(tr.noise_aware());
        let fork = tr.clone();
        assert!(Arc::ptr_eq(&tr.weights, &fork.weights));

        let y = array![[1.0, 2.0], [3.0, 1.0]];
        let yvar = array![[0.01, 0.25], [0.25, 0.01]];
        let tr = tr.update_incremental(&y.view());
        let noisy = tr
            .scalarize_noisy(&y.view(), Some(&yvar.view()), -1.0, true)
            .unwrap();
        let noiseless = tr.scalarize(&y.view(), true).unwrap();
        assert!(noisy[0] < noiseless[0] && noisy[1] < noiseless[1]);

        let w0 = tr.weights().clone();
        let tr = tr
            .step_propose(ak.into_key(), 2, Some(array![3.0, 1.0]))
            .unwrap();
        assert_ne!(tr.weights(), &w0);
        assert_eq!(fork.weights(), &w0);

        // Arbitrary 16-region MORBO portfolio selection (beyond 2..=8).
        let mut y16 = ndarray::Array2::zeros((16, 2));
        for r in 0..16 {
            y16[[r, 0]] = (r + 1) as f64;
            y16[[r, 1]] = (16 - r) as f64;
        }
        let trials = vec![2u64; 16];
        let ref_pt = array![0.0, 0.0];
        let chosen = select_region(&trials, &y16.view(), &ref_pt.view()).unwrap();
        assert!(chosen < 16);
        let best_src = max_region(&y16.view(), &ref_pt.view(), Some(chosen)).unwrap();
        assert!(best_src < 16 && best_src != chosen);
    }
}
