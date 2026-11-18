//! Acquisition scoring, pool selection, and prediction queries for
//! [`NeighborValueEstimator`].

use super::{
    DEFAULT_BETA, DistanceMetric, MAX_HISTORY, NeighborValueEstimator, ValuePrediction, loo_fit,
};
use baux::semantics::abi::{ACQ_PARETO, ACQ_RANDOM, ACQ_THOMPSON, ACQ_UCB};
use baux::semantics::key::Key;
use baux::semantics::neighbor::UncertaintyLaw;
use baux::semantics::real::Real;
use core::cmp::Ordering;

/// NaN-safe maximization score wrapper parameterized over [`Real`]: all `NaN`
/// bit patterns compare equal to each other and strictly below
/// `T::NEG_INFINITY`, while non-`NaN` values follow `T::total_cmp`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BetterScore<T: Real = f64>(pub T);

impl<T: Real> BetterScore<T> {
    #[inline]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    #[inline]
    pub const fn value(self) -> T {
        self.0
    }

    #[inline]
    pub fn is_nan(self) -> bool {
        self.0.is_nan()
    }
}

impl<T: Real> PartialEq for BetterScore<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<T: Real> Eq for BetterScore<T> {}

impl<T: Real> PartialOrd for BetterScore<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: Real> Ord for BetterScore<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.0.is_nan(), other.0.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.0.total_cmp(&other.0),
        }
    }
}

/// Acquisition rule used to score candidate rows in a proposal pool.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AcquisitionRule {
    Ucb { beta: f32 },
    Thompson { seed: u64 },
    Pareto { seed: u64 },
    Random { seed: u64 },
}

impl Default for AcquisitionRule {
    #[inline]
    fn default() -> Self {
        Self::Ucb { beta: DEFAULT_BETA }
    }
}

impl AcquisitionRule {
    #[inline]
    pub const fn code(self) -> u32 {
        match self {
            Self::Ucb { .. } => ACQ_UCB,
            Self::Thompson { .. } => ACQ_THOMPSON,
            Self::Pareto { .. } => ACQ_PARETO,
            Self::Random { .. } => ACQ_RANDOM,
        }
    }

    #[inline]
    pub const fn from_code(code: u32, beta: f32, seed: u64) -> Self {
        match code {
            ACQ_THOMPSON => Self::Thompson { seed },
            ACQ_PARETO => Self::Pareto { seed },
            ACQ_RANDOM => Self::Random { seed },
            _ => Self::Ucb { beta },
        }
    }
}

/// Pure `#![no_std]` UCB acquisition score (`mean + beta * max(se, 0)`).
#[inline]
pub fn score_ucb<T: Real>(mean: T, se: T, beta: T) -> T {
    if !mean.is_finite() || !se.is_finite() || !beta.is_finite() {
        T::NAN
    } else {
        mean + beta * se.max(T::ZERO)
    }
}

/// Pure `#![no_std]` stateless posterior-normal Thompson draw via `Key::fold`.
#[inline]
pub fn score_thompson<T: Real>(key: Key, cand: usize, mean: T, se: T) -> T {
    if !mean.is_finite() || !se.is_finite() {
        T::NAN
    } else {
        mean + se.max(T::ZERO) * key.fold(cand as u64).normal::<T>()
    }
}

/// Strict 2D maximization Pareto dominance on `(mean, se)` with NaN-safety.
#[inline]
pub fn pareto_dom<T: Real>(mean_a: T, se_a: T, mean_b: T, se_b: T) -> bool {
    if mean_a.is_nan() || se_a.is_nan() {
        return false;
    }
    if mean_b.is_nan() || se_b.is_nan() {
        return true;
    }
    mean_a >= mean_b && se_a >= se_b && (mean_a > mean_b || se_a > se_b)
}

fn better_cand<T: Real>(
    score_a: BetterScore<T>,
    tie_a: u64,
    idx_a: usize,
    score_b: BetterScore<T>,
    tie_b: u64,
    idx_b: usize,
) -> bool {
    match score_a.cmp(&score_b) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => match tie_a.cmp(&tie_b) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => idx_a < idx_b,
        },
    }
}

/// Allocation-free `#![no_std]` top-`k` (`k = out.len().min(scores.len())`)
/// maximization selector using NaN-safe [`BetterScore`] and `Key::fold`
/// tie-breaking over [`Real`].
pub fn select_topk<T: Real>(scores: &[T], key: Key, out: &mut [usize]) -> usize {
    let k = out.len().min(scores.len());
    if k == 0 {
        return 0;
    }
    let mut len = 0usize;
    for (idx, &raw) in scores.iter().enumerate() {
        let sc = BetterScore(raw);
        let tie = key.fold(idx as u64).seed();
        if len == k {
            let last = out[len - 1];
            let last_sc = BetterScore(scores[last]);
            let last_tie = key.fold(last as u64).seed();
            if !better_cand(sc, tie, idx, last_sc, last_tie, last) {
                continue;
            }
        } else {
            len += 1;
        }
        let mut pos = len - 1;
        while pos > 0 {
            let prev = out[pos - 1];
            let prev_sc = BetterScore(scores[prev]);
            let prev_tie = key.fold(prev as u64).seed();
            if better_cand(sc, tie, idx, prev_sc, prev_tie, prev) {
                out[pos] = prev;
                pos -= 1;
            } else {
                break;
            }
        }
        out[pos] = idx;
    }
    len
}

/// Allocation-free `#![no_std]` 2D `(mean, se)` Pareto-front selector with
/// peeled fronts and deterministic `Key::fold` priority ordering over [`Real`].
pub fn select_pareto<T: Real>(means: &[T], ses: &[T], key: Key, out: &mut [usize]) -> usize {
    let n = means.len().min(ses.len());
    let k = out.len().min(n);
    if k == 0 {
        return 0;
    }
    let mut chosen = 0usize;
    while chosen < k {
        let rem = k - chosen;
        let mut front_len = 0usize;
        for cand in 0..n {
            if out[..chosen].contains(&cand) {
                continue;
            }
            let dom = (0..n).any(|other| {
                other != cand
                    && !out[..chosen].contains(&other)
                    && pareto_dom(means[other], ses[other], means[cand], ses[cand])
            });
            if dom {
                continue;
            }
            let prio = key.fold(cand as u64).seed();
            if front_len == rem {
                let last = out[chosen + front_len - 1];
                let last_prio = key.fold(last as u64).seed();
                if (prio, core::cmp::Reverse(cand)) <= (last_prio, core::cmp::Reverse(last)) {
                    continue;
                }
            } else {
                front_len += 1;
            }
            let mut pos = front_len - 1;
            while pos > 0 {
                let prev = out[chosen + pos - 1];
                let prev_prio = key.fold(prev as u64).seed();
                if (prio, core::cmp::Reverse(cand)) > (prev_prio, core::cmp::Reverse(prev)) {
                    out[chosen + pos] = prev;
                    pos -= 1;
                } else {
                    break;
                }
            }
            out[chosen + pos] = cand;
        }
        if front_len == 0 {
            break;
        }
        chosen += front_len;
    }
    chosen
}

/// Allocation-free `#![no_std]` `NoSurrogate` random distinct candidate
/// selection via `Key::fold`.
pub fn select_random(num_cands: usize, key: Key, out: &mut [usize]) -> usize {
    let k = out.len().min(num_cands);
    if k == 0 {
        return 0;
    }
    let mut len = 0usize;
    for cand in 0..num_cands {
        let prio = key.fold(cand as u64).seed();
        if len == k {
            let last = out[len - 1];
            let last_prio = key.fold(last as u64).seed();
            if (prio, core::cmp::Reverse(cand)) <= (last_prio, core::cmp::Reverse(last)) {
                continue;
            }
        } else {
            len += 1;
        }
        let mut pos = len - 1;
        while pos > 0 {
            let prev = out[pos - 1];
            let prev_prio = key.fold(prev as u64).seed();
            if (prio, core::cmp::Reverse(cand)) > (prev_prio, core::cmp::Reverse(prev)) {
                out[pos] = prev;
                pos -= 1;
            } else {
                break;
            }
        }
        out[pos] = cand;
    }
    len
}

/// Complete surrogate evaluation and candidate selection for a proposal pool.
#[derive(Clone, Debug, PartialEq)]
pub struct PoolSelection {
    pub selected: usize,
    pub initializing: bool,
    pub candidate: baux::semantics::neighbor::query::Prediction,
    pub incumbent: baux::semantics::neighbor::query::Prediction,
    pub baseline_value: f32,
    pub baseline_variance: f32,
    pub baseline_se: f32,
    pub pool_predictions: Vec<(f32, f32, f32)>,
}

fn pareto_pick(preds: &[baux::semantics::neighbor::query::Prediction], seed: u64) -> usize {
    let mut best_slot = 0usize;
    let mut best_priority = 0_u64;
    let mut found = false;
    for (slot, pred) in preds.iter().enumerate() {
        let dominated = preds.iter().enumerate().any(|(other, o)| {
            other != slot
                && o.mean >= pred.mean
                && o.standard_error >= pred.standard_error
                && (o.mean > pred.mean || o.standard_error > pred.standard_error)
        });
        if !dominated {
            let priority = baux::semantics::random::splitmix64(
                seed ^ (slot as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            );
            if !found || priority > best_priority {
                found = true;
                best_priority = priority;
                best_slot = slot;
            }
        }
    }
    best_slot
}

fn rule_draws(identities: &[i64], rule: AcquisitionRule) -> (f32, Option<[f32; MAX_HISTORY]>) {
    match rule {
        AcquisitionRule::Ucb { beta } => (beta, None),
        AcquisitionRule::Thompson { seed } => {
            let mut buf = [0.0_f32; MAX_HISTORY];
            for (i, &id) in identities.iter().enumerate() {
                buf[i] = baux::semantics::random::normal_metric(seed, id, 0) as f32;
            }
            (0.0, Some(buf))
        }
        AcquisitionRule::Pareto { .. } => (DEFAULT_BETA, None),
        AcquisitionRule::Random { .. } => (0.0, None),
    }
}

impl NeighborValueEstimator {
    /// Score all candidate distance rows in a proposal pool and select the
    /// active slot.
    pub fn select_pool(
        &self,
        geometry: &[Vec<f64>],
        step: u32,
        rule: AcquisitionRule,
        forced_slot: Option<usize>,
    ) -> Result<PoolSelection, String> {
        if geometry.is_empty() {
            return Err("invalid candidate pool geometry length".into());
        }
        let pool_count = geometry.len();
        let initializing = self.is_initializing();
        let incumbent = self.incumbent_baseline()?;
        let (beta, draws) = rule_draws(self.identities(), rule);
        let mut pool_predictions = Vec::with_capacity(pool_count);
        let mut candidate_preds = Vec::with_capacity(pool_count);
        let mut best_slot = 0usize;
        let mut best_score = BetterScore(f32::NEG_INFINITY);
        for (slot, dist_row) in geometry.iter().enumerate() {
            let pred = self.acquire(dist_row, beta, draws.as_ref().map(|d| &d[..self.len]))?;
            pool_predictions.push((pred.mean, pred.standard_error, pred.score));
            candidate_preds.push(pred);
            let sc = BetterScore(pred.score);
            if sc > best_score {
                best_score = sc;
                best_slot = slot;
            }
        }
        best_slot = match rule {
            AcquisitionRule::Random { seed } => {
                let mut pick = [0usize; 1];
                if select_random(pool_count, Key::new(seed).fold(u64::from(step)), &mut pick) > 0 {
                    pick[0]
                } else {
                    best_slot
                }
            }
            AcquisitionRule::Pareto { seed } => pareto_pick(&candidate_preds, seed),
            AcquisitionRule::Ucb { .. } | AcquisitionRule::Thompson { .. } => best_slot,
        };
        let selected = forced_slot.map_or_else(
            || {
                if initializing {
                    (step as usize) % pool_count
                } else {
                    best_slot
                }
            },
            |slot| slot % pool_count,
        );
        let baseline_variance = self.base_variance().max(0.0);
        Ok(PoolSelection {
            selected,
            initializing,
            candidate: candidate_preds[selected],
            incumbent,
            baseline_value: self.base_value(),
            baseline_variance,
            baseline_se: baseline_variance.sqrt(),
            pool_predictions,
        })
    }

    /// Acquisition-free single-candidate (`K = 1`) surrogate evaluation.
    /// Computes candidate and incumbent predictions directly without pool
    /// acquisition rules (`UCB`, `Thompson`, `Pareto`) or acquisition RNG
    /// draws.
    pub fn evaluate_singleton(&self, distances: &[f64]) -> Result<PoolSelection, String> {
        let initializing = self.is_initializing();
        let incumbent = self.incumbent_baseline()?;
        let baseline_value = self.base_value();
        let baseline_variance = self.base_variance().max(0.0);
        let candidate = self.acquire(distances, 0.0, None)?;
        Ok(PoolSelection {
            selected: 0,
            initializing,
            candidate,
            incumbent,
            baseline_value,
            baseline_variance,
            baseline_se: baseline_variance.sqrt(),
            pool_predictions: vec![(candidate.mean, candidate.standard_error, candidate.mean)],
        })
    }

    pub fn predict(&self, distances: &[f64]) -> Result<ValuePrediction, String> {
        self.predict_law(distances, self.uncertainty_law)
    }

    /// Predict using upper-half-space hyperbolic ENN (Poincaré 1882; Beardon
    /// 1983; Cannon et al. 1997), setting each observation's vertical
    /// coordinate `z_i` to its local k-NN Euclidean scale
    /// `sqrt(D_{i,(k)})`.
    pub fn predict_hyperbolic(
        &self,
        distances: &[f64],
        local_k: usize,
    ) -> Result<ValuePrediction, String> {
        if distances.len() != self.len || local_k == 0 {
            return Err("invalid hyperbolic query history length or local k".into());
        }
        let prediction = loo_fit::build_query(
            self,
            distances,
            None,
            0.0,
            None,
            DistanceMetric::Hyperbolic { local_k },
            self.uncertainty_law,
        )?;
        Ok(ValuePrediction {
            mean: prediction.mean,
            standard_error: prediction.standard_error,
        })
    }

    pub fn predict_law(
        &self,
        distances: &[f64],
        law: UncertaintyLaw,
    ) -> Result<ValuePrediction, String> {
        let prediction =
            loo_fit::build_query(self, distances, None, 0.0, None, self.distance_metric, law)?;
        Ok(ValuePrediction {
            mean: prediction.mean,
            standard_error: prediction.standard_error,
        })
    }

    pub fn acquire(
        &self,
        distances: &[f64],
        beta: f32,
        draws: Option<&[f32]>,
    ) -> Result<baux::semantics::neighbor::query::Prediction, String> {
        loo_fit::build_query(
            self,
            distances,
            None,
            beta,
            draws,
            self.distance_metric,
            self.uncertainty_law,
        )
    }
}
