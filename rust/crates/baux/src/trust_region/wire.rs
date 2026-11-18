//! Binary serialization and bounds/restart methods for `TurboTrustRegion`.

use ndarray::{Array1, ArrayView1};

use crate::error::ENNError;
use crate::snapshot_io::{
    MAX_OBS, WireReader, bad_state, write_bool, write_int, write_len, write_real,
};

use super::TurboTrustRegion;

fn opt_int(reader: &mut WireReader<'_>, label: &str) -> Result<Option<i32>, ENNError> {
    if !reader.read_bool()? {
        return Ok(None);
    }
    let val = reader.read_int()?;
    if val <= 0 {
        return Err(bad_state(format!("frozen TuRBO {label} must be > 0")));
    }
    Ok(Some(val))
}

fn opt_len(reader: &mut WireReader<'_>, label: &str) -> Result<Option<usize>, ENNError> {
    if !reader.read_bool()? {
        return Ok(None);
    }
    let val = reader.read_len(MAX_OBS)?;
    if val == 0 {
        return Err(bad_state(format!("frozen TuRBO {label} must be > 0")));
    }
    Ok(Some(val))
}

fn opt_pos(reader: &mut WireReader<'_>, label: &str) -> Result<Option<f64>, ENNError> {
    if !reader.read_bool()? {
        return Ok(None);
    }
    let val = reader.read_finite()?;
    if val <= 0.0 {
        return Err(bad_state(format!("frozen TuRBO {label} must be > 0")));
    }
    Ok(Some(val))
}

impl TurboTrustRegion {
    pub(crate) fn freeze_turbo(&self, buf: &mut Vec<u8>) {
        write_real(buf, self.length);
        write_int(buf, self.failure_counter);
        write_int(buf, self.success_counter);
        write_real(buf, self.best_value);
        write_len(buf, self.prev_obs);
        write_int(buf, self.success_tolerance);
        match self.failure_tolerance {
            Some(ft) => {
                write_bool(buf, true);
                write_int(buf, ft);
            }
            None => write_bool(buf, false),
        }
        match self.num_arms {
            Some(na) => {
                write_bool(buf, true);
                write_len(buf, na);
            }
            None => write_bool(buf, false),
        }
        match self.failure_tolerance_dim {
            Some(fd) => {
                write_bool(buf, true);
                write_real(buf, fd);
            }
            None => write_bool(buf, false),
        }
        match self.failure_tolerance_override {
            Some(fo) => {
                write_bool(buf, true);
                write_int(buf, fo);
            }
            None => write_bool(buf, false),
        }
        write_bool(buf, self.clamp_domain);
    }

    pub(crate) fn thaw_turbo(mut self, reader: &mut WireReader<'_>) -> Result<Self, ENNError> {
        let length = reader.read_finite()?;
        if length <= 0.0 || length > self.config.length_max {
            return Err(bad_state("frozen TuRBO length out of valid range"));
        }
        let failure_counter = reader.read_int()?;
        let success_counter = reader.read_int()?;
        if failure_counter < 0 || success_counter < 0 {
            return Err(bad_state("frozen TuRBO counters must be non-negative"));
        }
        let best_value = reader.read_real()?;
        if best_value.is_nan() || best_value == f64::INFINITY {
            return Err(bad_state("invalid frozen TuRBO best_value"));
        }
        let prev_obs = reader.read_len(MAX_OBS)?;
        let success_tolerance = reader.read_int()?;
        if success_tolerance <= 0 {
            return Err(bad_state("frozen TuRBO success_tolerance must be > 0"));
        }
        self.length = length;
        self.failure_counter = failure_counter;
        self.success_counter = success_counter;
        self.best_value = best_value;
        self.prev_obs = prev_obs;
        self.success_tolerance = success_tolerance;
        self.failure_tolerance = opt_int(reader, "failure_tolerance")?;
        self.num_arms = opt_len(reader, "num_arms")?;
        self.failure_tolerance_dim = opt_pos(reader, "failure_tolerance_dim")?;
        self.failure_tolerance_override = opt_int(reader, "failure_tolerance_override")?;
        self.clamp_domain = reader.read_bool()?;
        Ok(self)
    }

    pub(crate) fn hash_turbo(&self, buf: &mut Vec<u8>) {
        self.freeze_turbo(buf);
    }

    /// Zero-allocation scalar `(lower, upper)` bound query for one coordinate.
    #[inline(always)]
    pub fn bound_dim(&self, center: f64, scale: Option<f64>) -> (f64, f64) {
        let half = 0.5 * self.length * scale.unwrap_or(1.0);
        let lo = center - half;
        let hi = center + half;
        if self.clamp_domain {
            (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0))
        } else {
            (lo, hi)
        }
    }

    /// Compute trust region bounds in 1D.
    ///
    /// Returns (lower_bounds, upper_bounds) for each dimension.
    pub fn compute_bounds(
        &self,
        x_center: &ArrayView1<f64>,
        lengthscales: Option<&ArrayView1<f64>>,
    ) -> (Array1<f64>, Array1<f64>) {
        let num_dim = x_center.len();
        let mut lb = Array1::zeros(num_dim);
        let mut ub = Array1::zeros(num_dim);
        for d in 0..num_dim {
            let scale = lengthscales.map(|ls| ls[d]);
            let (lo, hi) = self.bound_dim(x_center[d], scale);
            lb[d] = lo;
            ub[d] = hi;
        }
        (lb, ub)
    }

    /// Restart the trust region (reset to initial state, preserving
    /// `prev_obs`).
    pub const fn restart(mut self) -> Self {
        self.length = self.config.length_init;
        self.failure_counter = 0;
        self.success_counter = 0;
        self.best_value = f64::NEG_INFINITY;
        self
    }

    /// Reset the complete local-region baseline after discarding its dataset
    /// (`prev_obs = 0`).
    pub const fn restart_local(mut self) -> Self {
        self = self.restart();
        self.prev_obs = 0;
        self
    }

    /// Set observation watermark without scanning history (post-init /
    /// restart).
    pub const fn set_watermark(mut self, prev_obs: usize) -> Self {
        self.prev_obs = prev_obs;
        self
    }

    /// Seed baseline best value and observation watermark (e.g. after warmup).
    pub const fn seed_baseline(mut self, best_value: f64, prev_obs: usize) -> Self {
        if best_value.is_finite() {
            self.best_value = best_value;
        }
        self.prev_obs = prev_obs;
        self
    }
}
