//! Restart, resampling, tolerance, bounds, and checkpoint methods for
//! `MorboTrustRegion`.

use std::sync::Arc;

use ndarray::{Array1, ArrayView1};

use crate::hash::{AffineKey, Key, Prng};
use crate::trust_region::{Rescalarize, TrustRegionError};

use super::MorboTrustRegion;

impl MorboTrustRegion {
    /// Pure functional weight resampling from an immutable [`Key`].
    pub fn resample_key(mut self, key: Key) -> Self {
        let w = Arc::make_mut(&mut self.weights);
        crate::baux::semantics::morbo::sample_simplex(key, w.as_slice_mut().expect("contiguous"));
        self
    }

    /// Affine-key weight resampling returning `(updated_tr, next_key)`.
    pub fn resample_affine(self, key: AffineKey) -> (Self, AffineKey) {
        let (draw, next) = key.step();
        (self.resample_key(draw), next)
    }

    /// Pure [`Prng`] weight resampling matching [`super::simplex_uniforms`]
    /// while reusing unshared `weights` storage in place.
    pub fn resample_weights(mut self, mut rng: Prng) -> (Self, Prng) {
        let w = Arc::make_mut(&mut self.weights);
        let slice = w.as_slice_mut().expect("contiguous");
        let mut sum = 0.0;
        for slot in slice.iter_mut() {
            let (next, raw) = rng.next_f64();
            rng = next;
            let u = raw.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
            let g = (-u.ln()).max(1e-300);
            *slot = g;
            sum += g;
        }
        if sum > 0.0 && sum.is_finite() {
            for slot in slice.iter_mut() {
                *slot /= sum;
            }
        } else if !slice.is_empty() {
            slice.fill(1.0 / slice.len() as f64);
        }
        (self, rng)
    }

    /// Pure proposal-time rescalarization gate supporting both
    /// [`Rescalarize::OnRestart`] and [`Rescalarize::OnPropose`]
    /// (`Rescalarize::EveryStep`).
    pub fn resample_propose(self, key: Key) -> (Self, bool) {
        if self.rescalarize == Rescalarize::OnPropose {
            (self.resample_key(key), true)
        } else {
            (self, false)
        }
    }

    /// Atomic pure proposal transition applying per-step rescalarization and
    /// incumbent baseline updates when `Rescalarize::OnPropose` (`EveryStep`)
    /// is configured.
    pub fn step_propose(
        self,
        key: Key,
        num_obs: usize,
        incumbent: Option<Array1<f64>>,
    ) -> Result<Self, TrustRegionError> {
        let (next, changed) = self.resample_propose(key);
        if changed {
            next.rescalarize_weights(num_obs, incumbent)
        } else {
            Ok(next)
        }
    }

    pub fn set_arms(mut self, num_arms: usize) -> Self {
        self.inner = self.inner.set_arms(num_arms);
        self
    }

    pub fn set_tolerance(mut self, failures: usize) -> Result<Self, TrustRegionError> {
        self.inner = self.inner.set_tolerance(failures)?;
        Ok(self)
    }

    pub fn success_tolerance(&self) -> i32 {
        self.inner.success_tolerance()
    }

    pub fn failure_tolerance(&self) -> i32 {
        self.inner.failure_tolerance()
    }

    pub fn success_counter(&self) -> i32 {
        self.inner.success_counter()
    }

    pub fn failure_counter(&self) -> i32 {
        self.inner.failure_counter()
    }

    pub fn needs_restart(&self) -> bool {
        self.inner.needs_restart()
    }

    /// Pure functional restart accepting an optional [`Key`] for
    /// [`Rescalarize::OnRestart`].
    pub fn restart_key(mut self, key: Option<Key>) -> Self {
        self.y_min = None;
        self.y_max = None;
        self.incumbent_y_raw = None;
        self.score_min = None;
        self.score_max = None;
        self.score_count = 0;
        self.inner = self.inner.restart_local();
        if let Some(k) = key
            && self.rescalarize == Rescalarize::OnRestart
        {
            self = self.resample_key(k);
        }
        self
    }

    /// Pure [`Prng`] restart delegating to [`Self::restart_key`] +
    /// [`Self::resample_weights`].
    pub fn restart(mut self, rng: Option<Prng>) -> (Self, Option<Prng>) {
        self = self.restart_key(None);
        match rng {
            Some(r) if self.rescalarize == Rescalarize::OnRestart => {
                let (next, r) = self.resample_weights(r);
                (next, Some(r))
            }
            other => (self, other),
        }
    }

    pub fn freeze_morbo(&self, buf: &mut Vec<u8>) {
        use crate::snapshot_io::{write_arr, write_bool, write_len, write_real};
        self.inner.freeze_turbo(buf);
        write_len(buf, self.num_metrics);
        write_arr(buf, &self.weights);
        match &self.y_min {
            Some(v) => {
                write_bool(buf, true);
                write_arr(buf, v);
            }
            None => write_bool(buf, false),
        }
        match &self.y_max {
            Some(v) => {
                write_bool(buf, true);
                write_arr(buf, v);
            }
            None => write_bool(buf, false),
        }
        match &self.incumbent_y_raw {
            Some(v) => {
                write_bool(buf, true);
                write_arr(buf, v);
            }
            None => write_bool(buf, false),
        }
        match self.score_min {
            Some(v) => {
                write_bool(buf, true);
                write_real(buf, v);
            }
            None => write_bool(buf, false),
        }
        match self.score_max {
            Some(v) => {
                write_bool(buf, true);
                write_real(buf, v);
            }
            None => write_bool(buf, false),
        }
        write_len(buf, self.score_count);
    }

    pub fn thaw_morbo(
        mut self,
        reader: &mut crate::snapshot_io::WireReader<'_>,
    ) -> Result<Self, crate::error::ENNError> {
        use crate::snapshot_io::{MAX_METRICS, MAX_OBS, bad_state};
        self.inner = self.inner.thaw_turbo(reader)?;
        let nm = reader.read_len(MAX_METRICS)?;
        if nm != self.num_metrics {
            return Err(bad_state("frozen MORBO metric count mismatch"));
        }
        let weights = reader.read_arr(nm, true)?;
        if weights.iter().any(|&w| w <= 0.0) {
            return Err(bad_state("frozen MORBO weights must be positive"));
        }
        let y_min = if reader.read_bool()? {
            Some(Arc::new(reader.read_arr(nm, true)?))
        } else {
            None
        };
        let y_max = if reader.read_bool()? {
            Some(Arc::new(reader.read_arr(nm, true)?))
        } else {
            None
        };
        if y_min.is_some() != y_max.is_some() {
            return Err(bad_state("frozen MORBO y_min/y_max presence mismatch"));
        }
        let incumbent_y_raw = if reader.read_bool()? {
            Some(Arc::new(reader.read_arr(nm, true)?))
        } else {
            None
        };
        let score_min = if reader.read_bool()? {
            Some(reader.read_finite()?)
        } else {
            None
        };
        let score_max = if reader.read_bool()? {
            Some(reader.read_finite()?)
        } else {
            None
        };
        let score_count = reader.read_len(MAX_OBS)?;
        self.weights = Arc::new(weights);
        self.y_min = y_min;
        self.y_max = y_max;
        self.incumbent_y_raw = incumbent_y_raw;
        self.score_min = score_min;
        self.score_max = score_max;
        self.score_count = score_count;
        Ok(self)
    }

    pub fn hash_morbo(&self, buf: &mut Vec<u8>) {
        self.freeze_morbo(buf);
    }

    /// Zero-allocation scalar `(lower, upper)` bound query for one coordinate.
    #[inline(always)]
    pub fn bound_dim(&self, center: f64, scale: Option<f64>) -> (f64, f64) {
        self.inner.bound_dim(center, scale)
    }

    pub fn compute_bounds(
        &self,
        x_center: &ArrayView1<f64>,
        lengthscales: Option<&ArrayView1<f64>>,
    ) -> (Array1<f64>, Array1<f64>) {
        self.inner.compute_bounds(x_center, lengthscales)
    }
}
