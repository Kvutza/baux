//! Resident MORBO multi-region scalarization and archive management.

use super::hypervolume::{exclusive_volume, improvement, max_exclusive, measured, values};
use super::*;
use crate::Rescalarize;
use crate::hash::domain_prng;
use crate::morbo::{MorboTRSettings, MorboTrustRegion};
use crate::objective_observation::{MAX_OBJECTIVES, ObjectiveObservation, ObjectiveRecord};
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct ArchiveEntry {
    pub(super) identity: i64,
    pub(super) row: Arc<Buffer>,
    pub(super) observation: ObjectiveObservation,
}

#[derive(Clone)]
pub(super) struct MorboRegion {
    pub(super) trust: MorboTrustRegion,
    pub(super) center: Option<Arc<Buffer>>,
    pub(super) record: ObjectiveRecord,
    pub(super) trials: u64,
}

#[derive(Clone)]
pub struct ResidentMorbo {
    pub(super) regions: Arc<Vec<MorboRegion>>,
    pub(super) archive: Arc<Vec<ArchiveEntry>>,
    pub(super) active: usize,
    preferences: Vec<f32>,
    scales: Vec<f32>,
    reference: Vec<f64>,
    seed: u64,
    pub(super) alpha: f64,
    pub(in super::super) rescalarize: Rescalarize,
    pub(super) clip: bool,
    observations: usize,
    pub(super) propose_epoch: usize,
}

pub(super) fn validate_policy(policy: &ObjectivePolicy) -> Result<(), String> {
    if !(2..=MAX_OBJECTIVES).contains(&policy.scales.len())
        || policy
            .scales
            .iter()
            .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        return Err("Vector acquisition requires 2..=8 positive finite objective scales".into());
    }
    if let ObjectiveAcquisition::Morbo {
        weights,
        regions,
        alpha,
        clip,
        ..
    } = &policy.acquisition
        && (weights.len() != policy.scales.len()
            || *regions == 0
            || weights
                .iter()
                .any(|weight| !weight.is_finite() || *weight <= 0.0)
            || !alpha.is_finite()
            || *alpha < 0.0
            || !*clip)
    {
        return Err(
            "MORBO requires regions >= 1, one positive finite preference per objective, \
             finite nonnegative alpha and clip=true"
                .into(),
        );
    }
    Ok(())
}

pub(super) fn chebyshev_utility(
    obs: ObjectiveObservation,
    weights: &ndarray::Array1<f64>,
    y_min: Option<&ndarray::Array1<f64>>,
    y_max: Option<&ndarray::Array1<f64>>,
    alpha: f64,
    clip: bool,
) -> f64 {
    let ests = obs.estimates();
    let mut minimum = f64::INFINITY;
    let mut sum = 0.0f64;
    for (m, est) in ests.iter().enumerate() {
        let (lo, hi) = match (y_min, y_max) {
            (Some(ymin), Some(ymax)) => (ymin[m], ymax[m]),
            _ => (f64::from(est.mean), f64::from(est.mean)),
        };
        let range = hi - lo;
        let mut norm = if range <= 0.0 {
            0.5
        } else {
            (f64::from(est.mean) - lo) / range
        };
        if clip {
            norm = norm.clamp(0.0, 1.0);
        }
        let w = norm * weights[m];
        minimum = minimum.min(w);
        sum += w;
    }
    minimum + alpha * sum
}

impl ResidentMorbo {
    pub(super) fn new(
        state: &SearchState,
        acquisition: &ObjectiveAcquisition,
    ) -> Result<Self, String> {
        let ObjectiveAcquisition::Morbo {
            weights,
            regions,
            alpha,
            seed,
            rescalarize,
            clip,
        } = acquisition
        else {
            return Err("Resident MORBO requires MORBO acquisition".into());
        };
        if *regions == 0 {
            return Err("Resident MORBO requires at least 1 trust region".into());
        }
        let incumbent = *state
            .objective_history
            .incumbent()
            .ok_or("Configure MORBO after the initial vector observation")?;
        let mut region_vec = Vec::with_capacity(*regions);
        for region in 0..*regions {
            let rng = domain_prng(*seed, region as u64);
            let (trust, _) = MorboTrustRegion::new(
                state.dimensions,
                MorboTRSettings {
                    num_metrics: weights.len(),
                    alpha: f64::from(*alpha),
                    length: state.length_config,
                    rescalarize: Rescalarize::OnRestart,
                    noise_aware: state.noise_aware,
                },
                rng,
            )
            .map_err(|error| error.to_string())?;
            let trust = trust.set_arms(state.pool_layout.arms() as usize);
            let trust = trust
                .set_tolerance(state.trust.failure_tolerance() as usize)
                .map_err(|error| error.to_string())?;
            let center = if region == 0 {
                None
            } else {
                let center = state.runtime.buffer::<u16>(state.dimensions);
                state.copy(&state.base, &center)?;
                Some(Arc::new(center))
            };
            region_vec.push(MorboRegion {
                trust,
                center,
                record: incumbent,
                trials: 0,
            });
        }
        let initial_archive = {
            let snap = state.runtime.buffer::<u16>(state.dimensions);
            state.copy(&state.base, &snap)?;
            vec![ArchiveEntry {
                identity: incumbent.identity,
                row: Arc::new(snap),
                observation: incumbent.observation,
            }]
        };
        let mut resident = Self {
            regions: Arc::new(region_vec),
            archive: Arc::new(initial_archive),
            active: 0,
            preferences: weights.clone(),
            scales: Vec::new(),
            reference: incumbent
                .observation
                .estimates()
                .iter()
                .map(|estimate| f64::from(estimate.mean) - 1.0)
                .collect(),
            seed: *seed,
            alpha: f64::from(*alpha),
            rescalarize: *rescalarize,
            clip: *clip,
            observations: 0,
            propose_epoch: 0,
        };
        for region in 0..*regions {
            resident = resident
                .sample_weights(region, 0)?
                .seed(region, incumbent.observation)?;
        }
        Ok(resident)
    }

    pub(super) fn install_scales(mut self, scales: &[f32]) -> Self {
        self.scales = scales.to_vec();
        let observation = self.regions[0].record.observation;
        self.reference = observation
            .estimates()
            .iter()
            .zip(scales)
            .map(|(estimate, scale)| f64::from(estimate.mean - scale))
            .collect();
        self
    }

    pub fn sync_regions(mut self, state: &SearchState) -> Result<Self, String> {
        if Arc::strong_count(&self.regions) > 1 {
            let mut cloned = (*self.regions).clone();
            for region in &mut cloned {
                if let Some(center) = &mut region.center {
                    let new_center = state.runtime.buffer::<u16>(state.dimensions);
                    state.copy(center, &new_center)?;
                    *center = Arc::new(new_center);
                }
            }
            self.regions = Arc::new(cloned);
        }
        Ok(self)
    }

    pub(in super::super) fn record_archive(
        mut self,
        state: &SearchState,
        identity: i64,
        row_source: &Buffer,
        observation: ObjectiveObservation,
    ) -> Result<Self, String> {
        let snap = state.runtime.buffer::<u16>(state.dimensions);
        state.copy(row_source, &snap)?;
        let archive = Arc::make_mut(&mut self.archive);
        if archive.len() >= MAX_HISTORY {
            archive.remove(0);
        }
        archive.push(ArchiveEntry {
            identity,
            row: Arc::new(snap),
            observation,
        });
        Ok(self)
    }

    pub(super) fn sample_weights(mut self, region: usize, epoch: usize) -> Result<Self, String> {
        let stream = ((region as u64) << 32) ^ epoch as u64;
        let mut rng = domain_prng(self.seed, stream);
        let mut samples = Vec::with_capacity(self.preferences.len());
        for preference in &self.preferences {
            let (next, draw) = rng.next_f64();
            rng = next;
            samples.push(-draw.clamp(f64::MIN_POSITIVE, 1.0).ln() * f64::from(*preference));
        }
        let regions = Arc::make_mut(&mut self.regions);
        regions[region].trust = regions[region]
            .trust
            .clone()
            .set_weights(&samples)
            .map_err(|error| error.to_string())?;
        Ok(self)
    }

    fn seed(mut self, region: usize, observation: ObjectiveObservation) -> Result<Self, String> {
        let values = values(observation);
        let row = values.view().insert_axis(ndarray::Axis(0));
        let regions = Arc::make_mut(&mut self.regions);
        regions[region].trust = regions[region].trust.clone().update_incremental(&row);
        self.observations = self.observations.max(1);
        regions[region].trust = regions[region]
            .trust
            .clone()
            .update_only(&values.view(), self.observations)
            .map_err(|error| error.to_string())?;
        Ok(self)
    }

    pub fn candidate_improves(
        &self,
        history: &crate::objective_observation::ObjectiveWindow,
        candidate: ObjectiveObservation,
    ) -> Result<(bool, f64), String> {
        let before = measured(history.rows(), None, &self.reference, &self.scales)?;
        let after = measured(
            history.rows(),
            Some(candidate),
            &self.reference,
            &self.scales,
        )?;
        Ok(improvement(before, after))
    }

    pub fn observe(
        mut self,
        candidate: ObjectiveObservation,
        accepted: bool,
        identity: i64,
    ) -> Result<Self, String> {
        let region = self.active;
        let observation = candidate;
        let candidate = values(observation);
        let regions = Arc::make_mut(&mut self.regions);
        regions[region].trust = regions[region]
            .trust
            .clone()
            .update_incremental(&candidate.view().insert_axis(ndarray::Axis(0)));
        self.observations += 1;
        regions[region].trials += 1;
        if accepted {
            regions[region].record = ObjectiveRecord {
                identity,
                observation,
            };
        }
        let incumbent = values(regions[region].record.observation);
        regions[region].trust = regions[region]
            .trust
            .clone()
            .update_only(&incumbent.view(), self.observations)
            .map_err(|error| error.to_string())?;
        Ok(self)
    }

    pub fn restart(
        mut self,
        region: usize,
        epoch: usize,
        incumbent: ObjectiveObservation,
    ) -> Result<Self, String> {
        {
            let regions = Arc::make_mut(&mut self.regions);
            regions[region].trust = regions[region].trust.clone().restart_key(None);
        }
        self.sample_weights(region, epoch)?.seed(region, incumbent)
    }

    pub fn trust(&self) -> &MorboTrustRegion {
        &self.regions[self.active].trust
    }

    pub fn clip(&self) -> bool {
        self.clip
    }

    pub fn set_tolerance(mut self, failures: usize) -> Result<Self, String> {
        let regions = Arc::make_mut(&mut self.regions);
        for region in regions.iter_mut() {
            region.trust = region
                .trust
                .clone()
                .set_tolerance(failures)
                .map_err(|error| error.to_string())?;
        }
        Ok(self)
    }

    pub(super) fn select_region(&self) -> usize {
        if let Some(region) = self.regions.iter().position(|region| region.trials == 0) {
            return region;
        }
        let total_trials = self.regions.iter().map(|region| region.trials).sum::<u64>() as f64;
        let records = self
            .regions
            .iter()
            .map(|region| region.record)
            .collect::<Vec<_>>();
        let total_volume =
            measured(records.iter(), None, &self.reference, &self.scales).unwrap_or(0.0);
        self.regions
            .iter()
            .enumerate()
            .max_by(|(left_index, left), (right_index, right)| {
                let left_score = exclusive_volume(
                    &records,
                    *left_index,
                    total_volume,
                    &self.reference,
                    &self.scales,
                ) + (2.0 * total_trials.ln() / left.trials as f64).sqrt();
                let right_score = exclusive_volume(
                    &records,
                    *right_index,
                    total_volume,
                    &self.reference,
                    &self.scales,
                ) + (2.0 * total_trials.ln() / right.trials as f64).sqrt();
                left_score
                    .total_cmp(&right_score)
                    .then_with(|| right_index.cmp(left_index))
            })
            .map(|(index, _)| index)
            .unwrap()
    }

    pub(super) fn region_count(&self) -> usize {
        self.regions.len()
    }

    pub(super) fn max_region(&self, excluded: Option<usize>) -> Result<usize, String> {
        let excluded = if self.regions.len() <= 1 {
            None
        } else {
            excluded
        };
        let records = self
            .regions
            .iter()
            .map(|region| region.record)
            .collect::<Vec<_>>();
        max_exclusive(&records, excluded, &self.reference, &self.scales)
    }
}
