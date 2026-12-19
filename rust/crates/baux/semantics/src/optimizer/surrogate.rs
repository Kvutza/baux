//! Bounded neighbor-value surrogate estimation used by the optimizer.

mod acquire;
mod loo_fit;

pub use acquire::{
    AcquisitionRule, BetterScore, PoolSelection, pareto_dom, score_thompson, score_ucb,
    select_pareto, select_random, select_topk,
};
pub use baux::semantics::neighbor::{
    Dissimilarity, DistanceMetric, MAX_HISTORY, MetricKind, Posterior, TopK, UncertaintyLaw,
};
use deser::{Deserialize, Serialize};
pub use loo_fit::{loo_point, loo_slice, scale_prior};

pub const INITIAL_OBSERVATIONS: usize = 32;
pub const DEFAULT_BETA: f32 = 1.0;

/// A scalar value prediction with its standard error.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ValuePrediction {
    pub mean: f32,
    pub standard_error: f32,
}

/// Resolved surrogate settings transported unchanged to accelerator hosts.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[deser(rename_all = "kebab-case", deny_unknown_fields)]
pub struct SurrogateSpec {
    pub neighbors: usize,
    /// Coefficient multiplying squared parameter distance in the variance
    /// proxy.
    pub epistemic: f32,
    /// Additive observation-noise variance proxy before output scaling.
    pub aleatoric: f32,
    /// Output standard-deviation scale, not a variance.
    pub scale: f32,
    pub fit_candidates: usize,
    pub fit_samples: usize,
    pub fit: bool,
    pub adaptive: bool,
    #[deser(default)]
    pub metric: DistanceMetric,
}

impl Default for SurrogateSpec {
    fn default() -> Self {
        Self {
            neighbors: INITIAL_OBSERVATIONS,
            epistemic: 0.05,
            aleatoric: 0.05,
            scale: 1.0,
            fit_candidates: 30,
            fit_samples: 10,
            fit: false,
            adaptive: false,
            metric: DistanceMetric::Euclidean,
        }
    }
}

impl SurrogateSpec {
    pub fn check(self) -> Result<Self, &'static str> {
        let valid_metric = match self.metric {
            DistanceMetric::Euclidean => true,
            DistanceMetric::Conformal { local_k }
            | DistanceMetric::Hyperbolic { local_k }
            | DistanceMetric::Wasserstein { local_k } => (1..=MAX_HISTORY).contains(&local_k),
        };
        if !(1..=MAX_HISTORY).contains(&self.neighbors)
            || !valid_metric
            || self.fit_candidates == 0
            || self.fit_samples == 0
            || [self.epistemic, self.aleatoric, self.scale]
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err("invalid resident surrogate settings");
        }
        Ok(self)
    }

    pub fn validate(self) -> Result<Self, String> {
        self.check().map_err(Into::into)
    }
}

/// Type alias matching `SurrogateSpec`.
pub type Surrogate = NeighborValueEstimator;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct NeighborEstimatorParams {
    pub(super) neighbors: usize,
    pub(super) epistemic: f64,
    pub(super) aleatoric: f64,
    pub(super) law: UncertaintyLaw,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitState {
    pub neighbors: usize,
    pub epistemic: f64,
    pub aleatoric: f64,
    pub scale: f64,
}

/// The bounded implicit-history neighbor estimator used by the Metal
/// pretraining path. Distances arrive from the CUDA implementation of Metal's
/// stratified shadow Gaussian geometry; fitting remains on the host on both
/// backends.
#[derive(Clone)]
pub struct NeighborValueEstimator {
    pub(super) distances: Box<[[f64; MAX_HISTORY]]>,
    pub(super) outcomes: [f32; MAX_HISTORY],
    pub(super) variances: [f32; MAX_HISTORY],
    pub(super) len: usize,
    base: usize,
    identities: [i64; MAX_HISTORY],
    observation: i64,
    fit_candidates: usize,
    fit_samples: usize,
    fit_seed: u64,
    defaults: NeighborEstimatorParams,
    pub(super) params: NeighborEstimatorParams,
    pub(super) y_scale: f64,
    default_scale: f64,
    fit_params: bool,
    adapt_neighbors: bool,
    fitted: bool,
    pub(super) uncertainty_law: UncertaintyLaw,
    pub(super) distance_metric: DistanceMetric,
}

impl NeighborValueEstimator {
    pub fn new(initial_value: f32, initial_variance: f32, fit_seed: u64) -> Result<Self, String> {
        Self::configured(initial_value, initial_variance, fit_seed, false, false)
    }

    pub fn configured(
        initial_value: f32,
        initial_variance: f32,
        fit_seed: u64,
        fit_params: bool,
        adapt_neighbors: bool,
    ) -> Result<Self, String> {
        Self::with_spec(
            initial_value,
            initial_variance,
            fit_seed,
            SurrogateSpec {
                fit: fit_params,
                adaptive: adapt_neighbors,
                ..Default::default()
            },
        )
    }

    pub fn with_spec(
        initial_value: f32,
        initial_variance: f32,
        fit_seed: u64,
        spec: SurrogateSpec,
    ) -> Result<Self, String> {
        let spec = spec.validate()?;
        if !initial_value.is_finite() || !initial_variance.is_finite() || initial_variance < 0.0 {
            return Err("neighbor value estimator initial observation is invalid".into());
        }
        let defaults = NeighborEstimatorParams {
            neighbors: spec.neighbors,
            epistemic: f64::from(spec.epistemic),
            aleatoric: f64::from(spec.aleatoric),
            law: UncertaintyLaw::InversePrecision,
        };
        let mut outcomes = [0.0; MAX_HISTORY];
        let mut variances = [0.0; MAX_HISTORY];
        outcomes[0] = initial_value;
        variances[0] = initial_variance;
        Ok(Self {
            distances: vec![[0.0; MAX_HISTORY]; MAX_HISTORY].into_boxed_slice(),
            outcomes,
            variances,
            len: 1,
            base: 0,
            identities: [1; MAX_HISTORY],
            observation: 1,
            fit_candidates: spec.fit_candidates,
            fit_samples: spec.fit_samples,
            fit_seed,
            defaults,
            params: defaults,
            y_scale: f64::from(spec.scale),
            default_scale: f64::from(spec.scale),
            fit_params: spec.fit,
            adapt_neighbors: spec.adaptive,
            fitted: false,
            uncertainty_law: UncertaintyLaw::InversePrecision,
            distance_metric: spec.metric,
        })
    }

    pub fn with_geometry(mut self, geometry: DistanceMetric) -> Self {
        self.distance_metric = geometry;
        self
    }

    pub fn with_law(mut self, law: UncertaintyLaw) -> Self {
        self.uncertainty_law = law;
        self.defaults.law = law;
        self.params.law = law;
        self
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub const fn is_initializing(&self) -> bool {
        self.len < self.defaults.neighbors
    }

    pub const fn base_slot(&self) -> usize {
        self.base
    }

    pub const fn base_value(&self) -> f32 {
        self.outcomes[self.base]
    }

    pub const fn base_variance(&self) -> f32 {
        self.variances[self.base]
    }

    /// Stable identities used by acquisition draws and bounded retention.
    pub fn identities(&self) -> &[i64] {
        &self.identities[..self.len]
    }

    /// Squared distances in the same slot order as `identities`.
    pub fn distance_row(&self, slot: usize) -> Option<&[f64]> {
        (slot < self.len).then(|| &self.distances[slot][..self.len])
    }

    /// Synchronize the stored pairwise distance matrix after a metric-weight
    /// update (such as learned tensor-family reweighting).
    pub fn sync_distances(mut self, mut dist: impl FnMut(usize, usize) -> f64) -> Self {
        for i in 0..self.len {
            for j in 0..self.len {
                self.distances[i][j] = if i == j { 0.0 } else { dist(i, j).max(0.0) };
            }
        }
        if self.fit_params && self.len >= self.defaults.neighbors {
            self.y_scale = loo_fit::outcome_scale(&self);
            if let Ok(fitted) = loo_fit::fit(&self) {
                self.params = fitted;
                self.fitted = true;
            }
        }
        self
    }

    /// The sampled GPU row and host observation must replace this same slot.
    pub fn next_slot(&self) -> Result<usize, String> {
        if self.len < MAX_HISTORY {
            return Ok(self.len);
        }
        baux::semantics::neighbor::retention(self.identities(), self.identities[self.base])
            .map_err(str::to_string)
    }

    pub const fn fit_state(&self) -> FitState {
        FitState {
            neighbors: self.params.neighbors,
            epistemic: self.params.epistemic,
            aleatoric: self.params.aleatoric,
            scale: self.y_scale,
        }
    }

    pub fn compact(mut self) -> Self {
        let value = self.base_value();
        let variance = self.base_variance();
        let identity = self.identities[self.base];
        self.distances.fill([0.0; MAX_HISTORY]);
        self.outcomes = [0.0; MAX_HISTORY];
        self.variances = [0.0; MAX_HISTORY];
        self.outcomes[0] = value;
        self.variances[0] = variance;
        self.len = 1;
        self.base = 0;
        self.identities[0] = identity;
        self.params = self.defaults;
        self.fitted = false;
        self.y_scale = self.default_scale;
        self
    }

    pub fn incumbent_prediction(&self) -> Result<ValuePrediction, String> {
        let prediction = self.incumbent_baseline()?;
        Ok(ValuePrediction {
            mean: prediction.mean,
            standard_error: prediction.standard_error,
        })
    }

    /// Inclusive incumbent prediction (`excluded = None`) so the incumbent's
    /// own observation at squared distance zero contributes to the
    /// acceptance baseline.
    pub fn incumbent_baseline(
        &self,
    ) -> Result<baux::semantics::neighbor::query::Prediction, String> {
        loo_fit::build_query(
            self,
            &self.distances[self.base][..self.len],
            None,
            0.0,
            None,
            self.distance_metric,
            self.uncertainty_law,
        )
    }

    /// Append a new observation and return `(Self, slot)` for the archive slot
    /// index that was written.
    pub fn append(
        mut self,
        row: &[f64],
        value: f32,
        variance: f32,
        accepted: bool,
    ) -> Result<(Self, usize), String> {
        if row.len() != self.len
            || row
                .iter()
                .any(|distance| !distance.is_finite() || *distance < 0.0)
            || !value.is_finite()
            || !variance.is_finite()
            || variance < 0.0
        {
            return Err(
                "neighbor value estimator observation or sampled distance row is invalid".into(),
            );
        }
        let next = self.next_slot()?;
        let identity = self
            .observation
            .checked_add(1)
            .ok_or("observation identity overflow")?;
        for (previous, &distance) in row.iter().enumerate() {
            self.distances[next][previous] = distance;
            self.distances[previous][next] = distance;
        }
        self.outcomes[next] = value;
        self.variances[next] = variance;
        self.distances[next][next] = 0.0;
        self.identities[next] = identity;
        self.observation = identity;
        self.len = (self.len + 1).min(MAX_HISTORY);
        if accepted {
            self.base = next;
        }
        if self.fit_params && self.len >= self.defaults.neighbors {
            self.y_scale = loo_fit::outcome_scale(&self);
            self.params = loo_fit::fit(&self)?;
            self.fitted = true;
        }
        Ok((self, next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singleton_eval() {
        let estimator = NeighborValueEstimator::new(1.25, 0.04, 73).unwrap();
        let selection = estimator.evaluate_singleton(&[0.0_f64]).unwrap();
        assert_eq!(selection.selected, 0);
        assert!(selection.initializing);
        let pred = estimator.predict(&[0.0_f64]).unwrap();
        assert_eq!(selection.candidate.mean, pred.mean);
        assert_eq!(selection.candidate.standard_error, pred.standard_error);
        assert_eq!(selection.candidate.score, pred.mean);
        assert_eq!(selection.pool_predictions.len(), 1);
        assert_eq!(
            selection.pool_predictions[0],
            (pred.mean, pred.standard_error, pred.mean)
        );
    }
}
