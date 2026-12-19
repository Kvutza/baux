//! Independent objective acquisition; scalar control remains caller-supplied.
use super::*;
use baux::Rescalarize;
use baux::objective_observation::MAX_OBJECTIVES;
use std::sync::Arc;

mod hypervolume;
mod morbo;
mod parameters;

use hypervolume::{improvement, measured};
use morbo::{chebyshev_utility, validate_policy};
use parameters::ObjectiveParams;

pub use baux::config::{ObjectiveAcquisition, ObjectivePolicy};
pub use morbo::Morbo;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ObjectiveSelectionReport {
    pub values: [[f32; MAX_OBJECTIVES]; 4],
    pub weights: [f32; MAX_OBJECTIVES],
    pub width: u32,
    pub nondominated_mask: u32,
    pub selected: u32,
    pad: u32,
}

#[derive(Clone)]
pub struct ObjectiveSelector {
    config: ObjectivePolicy,
    reference: Vec<f64>,
    pub morbo: Option<Morbo>,
    pub score_pipeline: ComputePipelineState,
    pub pipeline: ComputePipelineState,
    pub cheb_min: ComputePipelineState,
    pub cheb_sum: ComputePipelineState,
    pub cmin_spec: baux::iruop::KernelSpec,
    pub csum_spec: baux::iruop::KernelSpec,
    pub parameters: Arc<Buffer>,
    pub report: Arc<Buffer>,
    pub vectors: Arc<Buffer>,
    pub cheb_in: Arc<Buffer>,
    pub cheb_ymin: Arc<Buffer>,
    pub cheb_ymax: Arc<Buffer>,
    pub cheb_mw: Arc<Buffer>,
    pub cheb_cmin: Arc<Buffer>,
    pub cheb_csum: Arc<Buffer>,
    pub cheb_out: Arc<Buffer>,
}

impl ObjectiveSelector {
    pub(super) fn scales(&self) -> &[f32] {
        &self.config.scales
    }

    fn new(state: &Region, config: ObjectivePolicy) -> Result<Self, String> {
        validate_policy(&config)?;
        parameters::validate_history(state, config.scales.len())?;
        let size = size_of::<ObjectiveParams>() as u64;
        let report_size = size_of::<ObjectiveSelectionReport>() as u64;
        let vec_count = (state.pool_layout.count().max(4) as usize) * MAX_OBJECTIVES;
        let vec_size = bytes::<f32>(vec_count)?;
        let region_count = match &config.acquisition {
            ObjectiveAcquisition::Morbo { regions, .. } => *regions,
            ObjectiveAcquisition::Pareto => 0,
        };
        let mut sizes = vec![size, report_size, vec_size];
        sizes.extend(std::iter::repeat_n(
            state.row_bytes(),
            region_count.saturating_sub(1),
        ));
        let resident = sizes.iter().try_fold(0u64, |total, bytes| {
            total
                .checked_add(*bytes)
                .ok_or("MORBO memory accounting overflow")
        })?;
        preflight(&state.runtime, &sizes, resident)?;
        let morbo = matches!(config.acquisition, ObjectiveAcquisition::Morbo { .. })
            .then(|| {
                Morbo::new(state, &config.acquisition)
                    .map(|morbo| morbo.install_scales(&config.scales))
            })
            .transpose()?;
        let source = format!(
            "{}\n{}",
            state.procedural_source(state.pool_layout),
            include_str!("objectives.metal")
        );
        let reference = state
            .objective_history
            .rows()
            .next()
            .ok_or("Vector acquisition requires an initial observation")?
            .observation
            .estimates()
            .iter()
            .zip(&config.scales)
            .map(|(estimate, scale)| f64::from(estimate.mean - scale))
            .collect();
        let cmin_spec = bo::bo::bo_chebmin();
        let csum_spec = bo::bo::bo_chebsum();
        let cheb_msl = msl::metal::emit_program(&baux::iruop::Program {
            name: "bo_cheb",
            kernels: vec![cmin_spec.clone(), csum_spec.clone()],
        })?;
        let cheb_min = state
            .runtime
            .precise(&cheb_msl, "bo_cheb", cmin_spec.name)?;
        let cheb_sum = state
            .runtime
            .precise(&cheb_msl, "bo_cheb", csum_spec.name)?;
        let pool_n = state.pool_layout.count().max(4) as usize;
        let width_n = config.scales.len();
        Ok(Self {
            config,
            reference,
            morbo,
            score_pipeline: state.runtime.precise(
                &source,
                "Vector search",
                "dense_score_objectives",
            )?,
            pipeline: state
                .runtime
                .precise(&source, "Vector search", "dense_select_objectives")?,
            cheb_min,
            cheb_sum,
            cmin_spec,
            csum_spec,
            parameters: Arc::new(state.runtime.buffer::<ObjectiveParams>(1)),
            report: Arc::new(
                state
                    .runtime
                    .buffer_with(&[ObjectiveSelectionReport::default()]),
            ),
            vectors: Arc::new(state.runtime.buffer::<f32>(vec_count)),
            cheb_in: Arc::new(state.runtime.buffer::<f32>(pool_n * width_n)),
            cheb_ymin: Arc::new(state.runtime.buffer::<f32>(width_n)),
            cheb_ymax: Arc::new(state.runtime.buffer::<f32>(width_n)),
            cheb_mw: Arc::new(state.runtime.buffer::<f32>(width_n)),
            cheb_cmin: Arc::new(state.runtime.buffer::<f32>(pool_n)),
            cheb_csum: Arc::new(state.runtime.buffer::<f32>(pool_n)),
            cheb_out: Arc::new(state.runtime.buffer::<f32>(pool_n)),
        })
    }

    pub(super) fn ensure_vectors(
        mut self,
        runtime: &Runtime,
        pool_count: usize,
    ) -> Result<Self, String> {
        let pool_n = pool_count.max(4);
        let vec_count = pool_n * MAX_OBJECTIVES;
        let needed = bytes::<f32>(vec_count)?;
        if self.vectors.length() < needed {
            self.vectors = Arc::new(runtime.buffer::<f32>(vec_count));
        }
        let width_n = self.config.scales.len();
        let cheb_need = bytes::<f32>(pool_n * width_n)?;
        let scalar_need = bytes::<f32>(pool_n)?;
        if self.cheb_in.length() < cheb_need {
            self.cheb_in = Arc::new(runtime.buffer::<f32>(pool_n * width_n));
        }
        if self.cheb_cmin.length() < scalar_need {
            self.cheb_cmin = Arc::new(runtime.buffer::<f32>(pool_n));
            self.cheb_csum = Arc::new(runtime.buffer::<f32>(pool_n));
            self.cheb_out = Arc::new(runtime.buffer::<f32>(pool_n));
        }
        Ok(self)
    }

    pub(super) fn set_arms(mut self, arms: usize) -> Self {
        if let Some(morbo) = &mut self.morbo {
            let regions = Arc::make_mut(&mut morbo.regions);
            for region in regions.iter_mut() {
                region.trust = region.trust.clone().set_arms(arms);
            }
        }
        self
    }

    pub fn upload(&self, state: &Region, root: u64, ask: RoundConfig) -> (usize, f32, f32) {
        let parameters = ObjectiveParams::pack(state, &self.config, self.morbo.as_ref(), root, ask);
        let (width, ymin, ymax, mw, alpha, clip) = parameters.cheb_data();
        unsafe {
            std::ptr::copy_nonoverlapping(
                ymin.as_ptr(),
                self.cheb_ymin.contents().cast::<f32>(),
                width,
            );
            std::ptr::copy_nonoverlapping(
                ymax.as_ptr(),
                self.cheb_ymax.contents().cast::<f32>(),
                width,
            );
            std::ptr::copy_nonoverlapping(
                mw.as_ptr(),
                self.cheb_mw.contents().cast::<f32>(),
                width,
            );
            self.parameters
                .contents()
                .cast::<ObjectiveParams>()
                .write(parameters);
        }
        (width, alpha, clip)
    }
}

impl Region {
    pub fn configure_objectives(mut self, config: Option<ObjectivePolicy>) -> Result<Self, String> {
        self.check_idle()?;
        if config.is_some() && self.manifold.is_some() {
            self = self.refresh_manifold()?;
        }
        self.objective_selector = config
            .map(|config| ObjectiveSelector::new(&self, config))
            .transpose()?;
        if let Some(morbo) = self
            .objective_selector
            .as_ref()
            .and_then(|selector| selector.morbo.as_ref())
        {
            self.length = morbo.trust().length();
        }
        Ok(self)
    }

    pub fn validate_selector(&self) -> Result<(), String> {
        if let Some(selector) = &self.objective_selector {
            parameters::validate_history(self, selector.config.scales.len())?;
        }
        Ok(())
    }

    pub fn objective_decision(
        &self,
        candidate: baux::objective_observation::ObjectiveObservation,
    ) -> Result<Option<(bool, f64)>, String> {
        let Some(selector) = self.objective_selector.as_ref() else {
            return Ok(None);
        };
        if let Some(morbo) = selector.morbo.as_ref() {
            return morbo
                .candidate_improves(&self.objective_history, candidate)
                .map(Some);
        }
        let before = measured(
            self.objective_history.rows(),
            None,
            &selector.reference,
            &selector.config.scales,
        )?;
        let after = measured(
            self.objective_history.rows(),
            Some(candidate),
            &selector.reference,
            &selector.config.scales,
        )?;
        Ok(Some(improvement(before, after)))
    }

    pub fn update_morbo(
        mut self,
        candidate: baux::objective_observation::ObjectiveObservation,
    ) -> Result<Self, String> {
        let Some(mut selector) = self.objective_selector.take() else {
            return Ok(self);
        };
        let Some(mut morbo) = selector.morbo.take() else {
            self.objective_selector = Some(selector);
            return Ok(self);
        };
        let region = morbo.active;
        let accepted = self.base_id == self.observation;
        if morbo.rescalarize == Rescalarize::OnPropose {
            let source_buf: &Buffer = if accepted {
                &self.base
            } else if !self.history_rows.is_empty() && self.live_history > 0 {
                let last_slot = self.live_history - 1;
                &self.history_rows[last_slot]
            } else {
                &self.base
            };
            morbo = morbo.record_archive(&self, self.observation, source_buf, candidate)?;
        }
        morbo = morbo.observe(candidate, accepted, self.observation)?;
        if morbo.trust().needs_restart() {
            self.restart_count += 1;
            let source = morbo.max_region(Some(region))?;
            morbo = morbo.sync_regions(&self)?;
            let source_center = if source == region {
                Arc::clone(&self.base)
            } else {
                morbo.regions[source]
                    .center
                    .clone()
                    .ok_or("MORBO inactive region lost its resident center")?
            };
            let source_record = morbo.regions[source].record;
            let regions = Arc::make_mut(&mut morbo.regions);
            regions[region].record = source_record;
            morbo = morbo.restart(region, self.restart_count, source_record.observation)?;
            let fresh_base = self.runtime.buffer::<u16>(self.dimensions);
            self.copy(&source_center, &fresh_base)?;
            self.base = Arc::new(fresh_base);
            self.base_id = source_record.identity;
            self.best = source_record.observation.control().mean;
            self.best_variance = source_record.observation.control().variance;
        }
        self.length = morbo.trust().length();
        selector.morbo = Some(morbo);
        self.objective_selector = Some(selector);
        Ok(self)
    }

    pub fn has_morbo(&self) -> bool {
        self.objective_selector
            .as_ref()
            .is_some_and(|selector| selector.morbo.is_some())
    }

    pub fn activate_morbo(mut self) -> Result<Self, String> {
        let Some(mut selector) = self.objective_selector.take() else {
            return Ok(self);
        };
        let Some(morbo) = selector.morbo.take() else {
            self.objective_selector = Some(selector);
            return Ok(self);
        };
        let region = morbo.select_region();
        let (next, mut morbo) = self.switch_region(morbo, region)?;
        self = next;
        if morbo.rescalarize == Rescalarize::OnPropose {
            morbo.propose_epoch = morbo.propose_epoch.wrapping_add(1);
            let stream_epoch = morbo.propose_epoch.wrapping_add(1_048_576);
            morbo = morbo.sample_weights(region, stream_epoch)?;
            // Re-center on the persistent archived observation maximizing the
            // new scalarization
            let trust = &morbo.regions[region].trust;
            let best_entry = morbo
                .archive
                .iter()
                .filter(|entry| self.identities[..self.history].contains(&entry.identity))
                .max_by(|a, b| {
                    let ua = chebyshev_utility(
                        a.observation,
                        trust.weights(),
                        trust.y_min(),
                        trust.y_max(),
                        morbo.alpha,
                        morbo.clip,
                    );
                    let ub = chebyshev_utility(
                        b.observation,
                        trust.weights(),
                        trust.y_min(),
                        trust.y_max(),
                        morbo.alpha,
                        morbo.clip,
                    );
                    ua.total_cmp(&ub).then_with(|| a.identity.cmp(&b.identity))
                })
                .cloned();
            if let Some(entry) = best_entry {
                let fresh_base = self.runtime.buffer::<u16>(self.dimensions);
                self.copy(&entry.row, &fresh_base)?;
                self.base = Arc::new(fresh_base);
                let regions = Arc::make_mut(&mut morbo.regions);
                regions[region].record = baux::objective_observation::ObjectiveRecord {
                    identity: entry.identity,
                    observation: entry.observation,
                };
            }
        }
        let state = &morbo.regions[region];
        self.base_id = state.record.identity;
        self.best = state.record.observation.control().mean;
        self.best_variance = state.record.observation.control().variance;
        self.length = state.trust.length();
        selector.morbo = Some(morbo);
        self.objective_selector = Some(selector);
        Ok(self)
    }

    pub fn morbo_region(&self) -> Option<usize> {
        self.objective_selector
            .as_ref()
            .and_then(|selector| selector.morbo.as_ref())
            .map(|morbo| morbo.active)
    }

    pub fn morbo_regions(&self) -> usize {
        self.objective_selector
            .as_ref()
            .and_then(|selector| selector.morbo.as_ref())
            .map_or(0, Morbo::region_count)
    }

    fn switch_region(mut self, mut morbo: Morbo, region: usize) -> Result<(Self, Morbo), String> {
        if region == morbo.active {
            return Ok((self, morbo));
        }
        morbo = morbo.sync_regions(&self)?;
        let regions = Arc::make_mut(&mut morbo.regions);
        if regions[morbo.active].center.is_some() {
            return Err("MORBO active region unexpectedly owned a stored center".into());
        }
        let center = regions[region]
            .center
            .take()
            .ok_or("MORBO inactive region lost its resident center")?;
        let previous = std::mem::replace(&mut self.base, center);
        regions[morbo.active].center = Some(previous);
        morbo.active = region;
        if self
            .history_rows
            .iter()
            .any(|row| std::ptr::eq::<metal::BufferRef>(&***row, &**self.base))
        {
            let isolated = self.runtime.buffer::<u16>(self.dimensions);
            self.copy(&self.base, &isolated)?;
            self.base = Arc::new(isolated);
        }
        self = self.cow_base()?;
        Ok((self, morbo))
    }

    pub fn finalize_morbo(mut self) -> Result<(Self, Option<usize>), String> {
        let Some(mut selector) = self.objective_selector.take() else {
            return Ok((self, None));
        };
        let Some(morbo) = selector.morbo.take() else {
            self.objective_selector = Some(selector);
            return Ok((self, None));
        };
        let region = morbo.max_region(None)?;
        let (next, morbo) = self.switch_region(morbo, region)?;
        self = next;
        let record = morbo.regions[region].record;
        let length = morbo.regions[region].trust.length();
        self.base_id = record.identity;
        self.best = record.observation.control().mean;
        self.best_variance = record.observation.control().variance;
        self.length = length;
        selector.morbo = Some(morbo);
        self.objective_selector = Some(selector);
        Ok((self, Some(region)))
    }

    pub fn objective_report(&self) -> Result<Option<ObjectiveSelectionReport>, String> {
        self.check_healthy()?;
        if self.async_command.is_some() {
            return Err(
                "Finish the pending GPU selection before reading its objective report".into(),
            );
        }
        Ok(self.objective_selector.as_ref().and_then(|selector| {
            let report = read::<ObjectiveSelectionReport>(&selector.report, 1)[0];
            (report.width != 0).then_some(report)
        }))
    }

    /// Read all `pool_count` candidate objective acquisition vectors from the
    /// last completed vector selection.
    pub fn objective_vectors(&self) -> Result<Option<Vec<[f32; MAX_OBJECTIVES]>>, String> {
        self.check_healthy()?;
        if self.async_command.is_some() {
            return Err(
                "Finish the pending GPU selection before reading its objective vectors".into(),
            );
        }
        let Some(selector) = &self.objective_selector else {
            return Ok(None);
        };
        let report = read::<ObjectiveSelectionReport>(&selector.report, 1)[0];
        if report.width == 0 {
            return Ok(None);
        }
        let count = self.pool_layout.count() as usize;
        let raw = read::<f32>(&selector.vectors, count * MAX_OBJECTIVES);
        let vecs = raw.as_chunks::<MAX_OBJECTIVES>().0.to_vec();
        Ok(Some(vecs))
    }
}

#[cfg(test)]
mod tests;
