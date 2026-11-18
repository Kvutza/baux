//! Sobol quasi-random sequence engine backed by `Arc`-shared direction numbers.

use std::sync::Arc;

use baux::semantics::key::Key;
use baux::semantics::pool::{joe_kuo, sobol_unit};
use ndarray::Array2;

use crate::error::ENNError;
use crate::hash::Prng;

fn shift_key(shift: Option<&[f64]>) -> Key {
    let mut key = Key::new(0x534f_424f_4c53_4846);
    if let Some(vals) = shift {
        for &v in vals {
            key = key.fold(v.to_bits());
        }
    }
    key
}

/// Stateless $O(1)$-cloned Sobol cursor slice for
/// [`baux::semantics::pool::DelayedPool`].
#[derive(Clone, Debug)]
pub struct SobolStep {
    pub dirs: Arc<[[u32; 32]]>,
    pub base_idx: u32,
    pub key: Key,
    pub scramble: bool,
}

/// Sobol quasi-random sequence generator backed by `Arc`-shared direction
/// numbers ($O(1)$ `Clone` across forks).
#[derive(Clone)]
pub struct SobolEngine {
    dimension: usize,
    dirs: Arc<[[u32; 32]]>,
    consumed: u64,
    shift: Option<Arc<[f64]>>,
    scramble_key: Key,
}

impl SobolEngine {
    /// Create a new Sobol engine.
    pub fn new(dimension: usize) -> Result<Self, ENNError> {
        if dimension == 0 || dimension > 21201 {
            return Err(ENNError::InvalidParameter(format!(
                "Sobol dimension must be in 1..=21201, got {}",
                dimension
            )));
        }
        let dirs: Arc<[[u32; 32]]> = (0..dimension).map(joe_kuo).collect();

        Ok(Self {
            dimension,
            dirs,
            consumed: 0,
            shift: None,
            scramble_key: shift_key(None),
        })
    }

    pub(crate) fn restore(
        dimension: usize,
        consumed: u64,
        shift: Option<Vec<f64>>,
    ) -> Result<Self, ENNError> {
        if dimension == 0 || dimension > 21201 {
            return Err(ENNError::InvalidParameter(format!(
                "Sobol dimension must be in 1..=21201, got {}",
                dimension
            )));
        }
        let work = consumed
            .checked_mul(dimension as u64)
            .ok_or_else(|| crate::snapshot_io::bad_state("Sobol cursor overflow"))?;
        if work > crate::snapshot_io::MAX_SOBOL {
            return Err(crate::snapshot_io::bad_state(
                "Sobol cursor exceeds safety limit",
            ));
        }
        if consumed > u32::MAX as u64 {
            return Err(crate::snapshot_io::bad_state("Sobol sequence exhausted"));
        }
        if let Some(ref s) = shift
            && (s.len() != dimension
                || s.iter()
                    .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v)))
        {
            return Err(crate::snapshot_io::bad_state(
                "invalid Sobol scramble shift in frozen state",
            ));
        }
        let dirs: Arc<[[u32; 32]]> = (0..dimension).map(joe_kuo).collect();
        let scramble_key = shift_key(shift.as_deref());
        Ok(Self {
            dimension,
            dirs,
            consumed,
            shift: shift.map(Arc::from),
            scramble_key,
        })
    }

    /// Advance the Sobol cursor by `count` candidates in $O(1)$ time and return
    /// `(next_engine, step)` with a stateless [`SobolStep`] for
    /// [`baux::semantics::pool::DelayedPool`].
    pub fn advance(mut self, count: usize) -> Result<(Self, SobolStep), ENNError> {
        let base_idx = u32::try_from(self.consumed)
            .map_err(|_| ENNError::InvalidParameter("Sobol sequence exhausted".to_string()))?;
        let next = self
            .consumed
            .checked_add(count as u64)
            .ok_or_else(|| ENNError::InvalidParameter("Sobol sequence exhausted".to_string()))?;
        if next > (u32::MAX as u64) + 1 {
            return Err(ENNError::InvalidParameter(
                "Sobol sequence exhausted".to_string(),
            ));
        }
        self.consumed = next;
        let step = SobolStep {
            dirs: Arc::clone(&self.dirs),
            base_idx,
            key: self.scramble_key,
            scramble: self.shift.is_some(),
        };
        Ok((self, step))
    }

    /// Sample a single point from the Sobol sequence, advancing the cursor by
    /// 1.
    pub fn sample_row(mut self) -> Result<(Self, Vec<f64>), ENNError> {
        let idx = u32::try_from(self.consumed)
            .map_err(|_| ENNError::InvalidParameter("Sobol sequence exhausted".to_string()))?;
        self.consumed = self.consumed.saturating_add(1);
        let mut sample: Vec<f64> = (0..self.dimension)
            .map(|j| sobol_unit(idx, 0, j, Some(&self.dirs[j]), Key::new(0), false))
            .collect();
        if let Some(ref shift) = self.shift {
            baux::semantics::random::apply_shift(&mut sample, shift);
        }
        Ok((self, sample))
    }

    /// Sample `n` consecutive points from the Sobol sequence as an
    /// `(n, dimension)` matrix, returning `(next_engine, points)`.
    pub fn sample(mut self, n: usize) -> Result<(Self, Array2<f64>), ENNError> {
        let mut out = Array2::zeros((n, self.dimension));
        for i in 0..n {
            let (next, row) = self.sample_row()?;
            self = next;
            for (j, value) in row.into_iter().enumerate() {
                out[[i, j]] = value;
            }
        }
        Ok((self, out))
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn consumed(&self) -> u64 {
        self.consumed
    }

    pub fn shift(&self) -> Option<&[f64]> {
        self.shift.as_deref()
    }

    /// Scramble the sequence using random digital shift per dimension.
    pub fn scramble(mut self, rng: Prng) -> (Self, Prng) {
        let (vec, rng) = baux::semantics::random::sobol_shift(self.dimension, rng);
        self.scramble_key = shift_key(Some(&vec));
        self.shift = Some(Arc::from(vec));
        (self, rng)
    }
}
