//! Incumbent ledger and candidate scoring for `BayesOptimizer`.

use std::sync::Arc;

use ndarray::{Array1, Array2};

use super::obs_access::PosteriorStore;
use super::tr_state::TrustRegionState;
use crate::config::{OptimizerConfig, SurrogateConfig};
use crate::enn_math::argmax_tie;
use crate::error::ENNError;
use crate::hash::Prng;
use crate::incumbent_tracker::{IncumbentTracker, enn_k, tracker_surrogate};
use crate::sense::{ObjectiveSense, Sense};

/// Active incumbent snapshot bundling index, unit coordinates, and scalarized
/// objective.
#[derive(Debug, Clone)]
pub struct IncumbentPoint {
    pub index: usize,
    pub unit_x: Array1<f64>,
    pub y_scalar: Array1<f64>,
}

/// Unified incumbent tracker and active incumbent point ledger with $O(1)$
/// structural `Clone`.
#[derive(Debug, Clone)]
pub struct IncumbentLedger {
    pub(crate) tracker: IncumbentTracker,
    current: Option<Arc<IncumbentPoint>>,
}

fn raw_score(posterior: &PosteriorStore, idx: usize, sense: Sense) -> f64 {
    posterior
        .y_slice(idx)
        .ok()
        .and_then(|y| y.first().copied())
        .map(|v| sense.score(v).raw())
        .unwrap_or(f64::NEG_INFINITY)
}

fn predict_noisy(
    candidates: &[usize],
    posterior: &PosteriorStore,
    num_dim: usize,
    sense: Sense,
    rng: Prng,
) -> Result<(Option<IncumbentPoint>, Prng), ENNError> {
    let Some(surrogate) = posterior.surrogate() else {
        return Ok((None, rng));
    };
    let n_cand = candidates.len();
    let mut x_cand = Array2::zeros((n_cand, num_dim));
    for (r, &idx) in candidates.iter().enumerate() {
        let x_row = posterior.x_slice(idx)?;
        for d in 0..num_dim {
            x_cand[[r, d]] = x_row[d];
        }
    }
    let Ok(pred) = surrogate.predict(&x_cand.view()) else {
        return Ok((None, rng));
    };
    let scores: Vec<f64> = (0..n_cand)
        .map(|r| sense.score(pred.mu[[r, 0]]).raw())
        .collect();
    let (best_pos, rng) = argmax_tie(&scores, rng);
    let best_idx = candidates[best_pos];
    Ok((
        Some(IncumbentPoint {
            index: best_idx,
            unit_x: posterior.x_row(best_idx)?,
            y_scalar: pred.mu.row(best_pos).to_owned(),
        }),
        rng,
    ))
}

impl IncumbentLedger {
    pub fn new(config: &OptimizerConfig, num_metrics: usize) -> Self {
        Self::with_sense(config, num_metrics, Sense::Maximize)
    }

    pub fn with_sense(config: &OptimizerConfig, num_metrics: usize, sense: Sense) -> Self {
        let tracker_m = match &config.surrogate {
            SurrogateConfig::ENN(enn_config) => enn_k(enn_config.k),
            SurrogateConfig::Krig(krig_cfg) => krig_cfg.k.max(1),
            SurrogateConfig::SignedCoreset(coreset_cfg) => coreset_cfg.coreset_size.max(1),
            SurrogateConfig::None => tracker_surrogate(),
        };
        let tracker =
            IncumbentTracker::with_sense(tracker_m, config.noise_aware, num_metrics, sense);
        Self {
            tracker,
            current: None,
        }
    }

    #[inline(always)]
    pub fn sense(&self) -> Sense {
        self.tracker.sense()
    }

    pub fn reset(mut self) -> Self {
        self.tracker = self.tracker.reset();
        self.current = None;
        self
    }

    pub fn rebuild(mut self, y_obs: &ndarray::ArrayView2<f64>) -> Self {
        self.tracker = self.tracker.rebuild(y_obs);
        self
    }

    pub fn tell_row(mut self, index: usize, y_row: &Array1<f64>) -> Self {
        self.tracker = self.tracker.tell(index, y_row);
        self
    }

    pub fn tell_view(mut self, index: usize, y_view: ndarray::ArrayView1<'_, f64>) -> Self {
        self.tracker = self.tracker.tell_view(index, y_view);
        self
    }

    pub fn unit_x(&self) -> Option<&Array1<f64>> {
        self.current.as_ref().map(|pt| &pt.unit_x)
    }

    pub fn y_scalar(&self) -> Option<&Array1<f64>> {
        self.current.as_ref().map(|pt| &pt.y_scalar)
    }

    pub fn observation_count(&self) -> usize {
        self.tracker.observation_count()
    }

    pub(crate) fn current_point(&self) -> Option<&IncumbentPoint> {
        self.current.as_deref()
    }

    pub(crate) fn set_current(mut self, current: Option<IncumbentPoint>) -> Self {
        self.current = current.map(Arc::new);
        self
    }

    pub(crate) fn hash_state(&self, buf: &mut Vec<u8>) {
        match &self.current {
            Some(pt) => {
                buf.push(1);
                buf.extend_from_slice(&(pt.index as u64).to_le_bytes());
                for &v in pt.unit_x.iter() {
                    buf.extend_from_slice(&v.to_bits().to_le_bytes());
                }
                for &v in pt.y_scalar.iter() {
                    buf.extend_from_slice(&v.to_bits().to_le_bytes());
                }
            }
            None => buf.push(0),
        }
    }

    fn store_current(
        &mut self,
        best_idx: usize,
        posterior: &PosteriorStore,
    ) -> Result<(), ENNError> {
        let x_slice = posterior.x_slice(best_idx)?;
        let y_slice = posterior.y_slice(best_idx)?;
        if let Some(cur) = self.current.as_mut()
            && cur.unit_x.len() == x_slice.len()
            && cur.y_scalar.len() == y_slice.len()
        {
            let pt = Arc::make_mut(cur);
            pt.index = best_idx;
            pt.unit_x
                .as_slice_mut()
                .expect("contiguous unit_x")
                .copy_from_slice(x_slice.as_ref());
            pt.y_scalar
                .as_slice_mut()
                .expect("contiguous y_scalar")
                .copy_from_slice(y_slice.as_ref());
            return Ok(());
        }
        self.current = Some(Arc::new(IncumbentPoint {
            index: best_idx,
            unit_x: Array1::from_vec(x_slice.into_owned()),
            y_scalar: Array1::from_vec(y_slice.into_owned()),
        }));
        Ok(())
    }

    pub fn update(
        mut self,
        posterior: &PosteriorStore,
        regions: &TrustRegionState,
        num_dim: usize,
        noise_aware: bool,
        mut rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let obs_count = posterior.obs_count();
        if obs_count == 0 {
            self.current = None;
            return Ok((self, rng));
        }
        if self.tracker.observation_count() != obs_count
            && let Some(y_obs) = posterior.y_obs()
        {
            self = self.rebuild(&y_obs.view());
        }
        let sense = self.tracker.sense();
        if !regions.is_morbo() && !noise_aware {
            let Some(best_idx) = self
                .tracker
                .best_candidate(|idx| raw_score(posterior, idx, sense))
            else {
                self.current = None;
                return Ok((self, rng));
            };
            if self.current.as_ref().is_none_or(|c| c.index != best_idx) {
                self.store_current(best_idx, posterior)?;
            }
            return Ok((self, rng));
        }
        let candidates = self.tracker.ask();
        if candidates.is_empty() {
            self.current = None;
            return Ok((self, rng));
        }
        if regions.is_morbo() {
            return self.pick_morbo(&candidates, posterior, regions, num_dim, noise_aware, rng);
        }
        if noise_aware {
            let (predicted, next_rng) = predict_noisy(&candidates, posterior, num_dim, sense, rng)?;
            rng = next_rng;
            if let Some(point) = predicted {
                self.current = Some(Arc::new(point));
                return Ok((self, rng));
            }
        }
        let best_idx = candidates
            .into_iter()
            .max_by(|&a, &b| {
                raw_score(posterior, a, sense).total_cmp(&raw_score(posterior, b, sense))
            })
            .ok_or_else(|| ENNError::InvalidParameter("No incumbent candidates".to_string()))?;
        if self.current.as_ref().is_none_or(|c| c.index != best_idx) {
            self.store_current(best_idx, posterior)?;
        }
        Ok((self, rng))
    }

    fn pick_morbo(
        mut self,
        candidates: &[usize],
        posterior: &PosteriorStore,
        regions: &TrustRegionState,
        num_dim: usize,
        noise_aware: bool,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let n_cand = candidates.len();
        let mut y_rows = Array2::zeros((n_cand, regions.num_metrics()));
        for (r, &idx) in candidates.iter().enumerate() {
            let y_row = posterior.y_slice(idx)?;
            for m in 0..y_rows.ncols() {
                y_rows[[r, m]] = y_row[m];
            }
        }
        if noise_aware && let Some(surrogate) = posterior.surrogate() {
            let mut x_cand = Array2::zeros((n_cand, num_dim));
            for (r, &idx) in candidates.iter().enumerate() {
                let x_row = posterior.x_slice(idx)?;
                for d in 0..num_dim {
                    x_cand[[r, d]] = x_row[d];
                }
            }
            y_rows = surrogate.predict(&x_cand.view())?.mu;
        }
        let scores = regions
            .morbo()
            .ok_or_else(|| ENNError::InvalidParameter("Morbo incumbent without Morbo".to_string()))?
            .scalarize_local(&y_rows.view())
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        let (best_pos, rng) = argmax_tie(scores.as_slice().unwrap_or(&[]), rng);
        let best_idx = candidates[best_pos];
        self.current = Some(Arc::new(IncumbentPoint {
            index: best_idx,
            unit_x: posterior.x_row(best_idx)?,
            y_scalar: y_rows.row(best_pos).to_owned(),
        }));
        Ok((self, rng))
    }
}
