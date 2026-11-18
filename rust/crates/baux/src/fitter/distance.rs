//! Distance-matrix and adaptive-k fitting methods for `ENNFitter`.

use ndarray::ArrayView2;

use crate::error::ENNError;
use crate::hash::{Key, Prng};
use crate::params::ENNParams;

use super::ENNFitter;

fn characteristic_distance(distances: &ArrayView2<f64>) -> f64 {
    baux::semantics::neighbor::characteristic_distance(distances.nrows(), |row, col| {
        distances[[row, col]]
    })
}

impl ENNFitter {
    fn fit_distances(
        mut self,
        distances: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        paramss: &[ENNParams],
        selected: &[usize],
    ) -> Result<(Self, ENNParams), ENNError> {
        let y_std = self.y_std();
        let logliks =
            crate::fit::dist_rows(distances, y, yvar, paramss, selected, Some(&y_std.view()))?;
        let best_idx = logliks
            .iter()
            .enumerate()
            .filter(|(_, score)| score.is_finite())
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index)
            .ok_or_else(|| ENNError::InvalidParameter("no valid likelihood candidates".into()))?;
        let best = paramss[best_idx];
        self.params = Some(best);
        Ok((self, best))
    }

    fn fit_k(
        mut self,
        distances: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        scale_fit: ENNParams,
        max_k: i32,
        selected: &[usize],
    ) -> Result<(Self, ENNParams), ENNError> {
        let largest = usize::try_from(max_k)
            .unwrap_or(usize::MAX)
            .min(y.nrows() - 1);
        let candidates = (1..=largest)
            .map(|k| {
                ENNParams::new(
                    k as i32,
                    scale_fit.epistemic_scale,
                    scale_fit.aleatoric_scale,
                )
                .map_err(|error| ENNError::InvalidParameter(error.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let y_std = self.y_std();
        let scores = crate::fit::dist_rows(
            distances,
            y,
            yvar,
            &candidates,
            selected,
            Some(&y_std.view()),
        )?;
        let best = candidates
            .into_iter()
            .zip(scores)
            .filter(|(_, score)| score.is_finite())
            .max_by(|(left, left_score), (right, right_score)| {
                left_score
                    .total_cmp(right_score)
                    .then_with(|| right.k_neighbors.cmp(&left.k_neighbors))
            })
            .map(|(params, _)| params)
            .ok_or_else(|| ENNError::InvalidParameter("no valid neighbor count".into()))?;
        self.params = Some(best);
        Ok((self, best))
    }

    /// Pure functional fit from outcomes and exact pairwise squared distances.
    #[allow(clippy::too_many_arguments)]
    pub fn distances_key(
        mut self,
        distances: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        num_candidates: usize,
        num_samples: usize,
        params_warm_start: Option<&ENNParams>,
        key: Key,
    ) -> Result<(Self, ENNParams), ENNError> {
        if y.nrows() < 2 {
            let best = ENNParams::new(self.k, 1.0, 0.0).map_err(|error| {
                ENNError::InvalidParameter(format!("Failed to create default params: {error}"))
            })?;
            self.params = Some(best);
            return Ok((self, best));
        }
        if num_samples == 0 {
            return Err(ENNError::InvalidParameter(
                "nonempty parameters and p > 0 required".into(),
            ));
        }
        self = self.y_stats(y);
        let d_scale = characteristic_distance(distances);
        let (cand_key, loo_key) = key.split();
        let paramss = self.candidates_key(num_candidates, d_scale, params_warm_start, cand_key)?;
        let selected = crate::fit::sampled_key(y.nrows(), num_samples, loo_key);
        self.fit_distances(distances, y, yvar, &paramss, &selected)
    }

    /// Fit ENN scales from outcomes and their exact pairwise squared distances.
    #[allow(clippy::too_many_arguments)]
    pub fn ask_distances(
        mut self,
        distances: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        num_candidates: usize,
        num_samples: usize,
        params_warm_start: Option<&ENNParams>,
        rng: Prng,
    ) -> Result<(Self, ENNParams, Prng), ENNError> {
        if y.nrows() < 2 {
            let best = ENNParams::new(self.k, 1.0, 0.0).map_err(|error| {
                ENNError::InvalidParameter(format!("Failed to create default params: {error}"))
            })?;
            self.params = Some(best);
            return Ok((self, best, rng));
        }
        if num_samples == 0 {
            return Err(ENNError::InvalidParameter(
                "nonempty parameters and p > 0 required".into(),
            ));
        }
        self = self.y_stats(y);
        let d_scale = characteristic_distance(distances);
        let eff_scale = if d_scale.is_finite() && d_scale > 0.0 {
            d_scale.max(1.0e-12)
        } else {
            1.0
        };
        let (scales, rng) = if num_candidates == 0 {
            (Vec::new(), rng)
        } else {
            baux::semantics::neighbor::draw_scales(
                num_candidates,
                eff_scale,
                self.infer_aleatoric_variance,
                rng,
            )
        };
        let paramss = self.with_warm(self.scales_params(&scales, eff_scale)?, params_warm_start)?;
        let (selected, rng) = baux::semantics::neighbor::sampled_rows(y.nrows(), num_samples, rng);
        let (this, best) = self.fit_distances(distances, y, yvar, &paramss, &selected)?;
        Ok((this, best, rng))
    }

    /// Pure functional adaptive `(scales, k)` leave-one-out fit driven by
    /// `Key`.
    #[allow(clippy::too_many_arguments)]
    pub fn adaptive_key(
        mut self,
        distances: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        max_k: i32,
        num_candidates: usize,
        num_samples: usize,
        params_warm_start: Option<&ENNParams>,
        key: Key,
    ) -> Result<(Self, ENNParams), ENNError> {
        if max_k <= 0 {
            return Err(ENNError::InvalidParameter(
                "adaptive neighbor fitting requires max_k > 0".into(),
            ));
        }
        let (scale_key, k_key) = key.split();
        let prev_k = self.k;
        self.k = max_k;
        let (mut this, mut scale_fit) = self.distances_key(
            distances,
            y,
            yvar,
            num_candidates,
            num_samples,
            params_warm_start,
            scale_key,
        )?;
        this.k = prev_k;
        if y.nrows() <= 2 {
            scale_fit.k_neighbors = scale_fit
                .k_neighbors
                .min((y.nrows().saturating_sub(1)).max(1) as i32);
            this.params = Some(scale_fit);
            return Ok((this, scale_fit));
        }
        let selected = crate::fit::sampled_key(y.nrows(), num_samples, k_key);
        this.fit_k(distances, y, yvar, scale_fit, max_k, &selected)
    }

    /// Fit variance scales and then select `k` by the same leave-one-out
    /// predictive likelihood. The configured value is an upper bound; every
    /// feasible integer count participates rather than a hand-written grid.
    #[allow(clippy::too_many_arguments)]
    pub fn ask_adaptive(
        mut self,
        distances: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        max_k: i32,
        num_candidates: usize,
        num_samples: usize,
        params_warm_start: Option<&ENNParams>,
        rng: Prng,
    ) -> Result<(Self, ENNParams, Prng), ENNError> {
        if max_k <= 0 {
            return Err(ENNError::InvalidParameter(
                "adaptive neighbor fitting requires max_k > 0".into(),
            ));
        }
        let prev_k = self.k;
        self.k = max_k;
        let (mut this, mut scale_fit, rng) = self.ask_distances(
            distances,
            y,
            yvar,
            num_candidates,
            num_samples,
            params_warm_start,
            rng,
        )?;
        this.k = prev_k;
        if y.nrows() <= 2 {
            scale_fit.k_neighbors = scale_fit
                .k_neighbors
                .min((y.nrows().saturating_sub(1)).max(1) as i32);
            this.params = Some(scale_fit);
            return Ok((this, scale_fit, rng));
        }
        let (selected, rng) = baux::semantics::neighbor::sampled_rows(y.nrows(), num_samples, rng);
        let (this, best) = this.fit_k(distances, y, yvar, scale_fit, max_k, &selected)?;
        Ok((this, best, rng))
    }
}
