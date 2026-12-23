use std::sync::Arc;

use baux::semantics::optimizer::portfolio::{
    Allocation, RegionController, RegionTicket, RestartCenterPolicy, RestartCenterSelection,
    RestartMemoryPolicy, SharingPolicy,
};
use baux::semantics::optimizer::surrogate::BetterScore;
use baux::semantics::optimizer::trust_region::TurboState;

use super::spec::{RadiiCache, TurboSpec, clone_gpu};
use crate::capture::CudaResult;
use crate::knn::pool::ProposalHost;
use crate::knn::{CudaIndex, CudaScratch};

#[derive(Clone, Debug)]
pub struct RegionalSpec {
    pub base: TurboSpec,
    pub num_regions: usize,
    pub allocation: Allocation,
    pub sharing: SharingPolicy,
    pub memory: RestartMemoryPolicy,
    pub center_policy: RestartCenterPolicy,
    pub controller: RegionController,
}

impl RegionalSpec {
    pub fn for_dims(seed: u64, num_dim: usize, num_regions: usize) -> Self {
        Self {
            base: TurboSpec::for_dims(seed, num_dim),
            num_regions: num_regions.max(1),
            allocation: Allocation::IncumbentUcb1 { exploration: 1.0 },
            sharing: SharingPolicy::BoxContain,
            memory: RestartMemoryPolicy::Fresh,
            center_policy: RestartCenterPolicy {
                candidates: 16,
                selection: RestartCenterSelection::Maximin,
            },
            controller: RegionController::Turbo,
        }
    }
}

pub(super) struct SlotMemory {
    pub(super) rows: Arc<Vec<f32>>,
    pub(super) raw_y: Arc<Vec<f32>>,
    pub(super) latent_y: Arc<Vec<f32>>,
    pub(super) latent_v: Arc<Vec<f32>>,
    pub(super) center: Vec<f32>,
    pub(super) state: TurboState,
    pub(super) inc_idx: usize,
    pub(super) radii_cache: Option<Arc<RadiiCache>>,
    pub(super) gpu: Option<(CudaIndex, Option<CudaScratch>)>,
}

impl Clone for SlotMemory {
    fn clone(&self) -> Self {
        Self {
            rows: Arc::clone(&self.rows),
            raw_y: Arc::clone(&self.raw_y),
            latent_y: Arc::clone(&self.latent_y),
            latent_v: Arc::clone(&self.latent_v),
            center: self.center.clone(),
            state: self.state,
            inc_idx: self.inc_idx,
            radii_cache: self.radii_cache.clone(),
            gpu: clone_gpu(&self.gpu),
        }
    }
}

impl SlotMemory {
    pub(super) fn fresh(center: Vec<f32>, state: TurboState) -> Self {
        Self {
            rows: Arc::new(Vec::new()),
            raw_y: Arc::new(Vec::new()),
            latent_y: Arc::new(Vec::new()),
            latent_v: Arc::new(Vec::new()),
            center,
            state,
            inc_idx: 0,
            radii_cache: None,
            gpu: None,
        }
    }

    pub(super) fn push_host(&mut self, row: &[f32], y: f32, zy: f32, zv: f32) {
        let idx = self.raw_y.len();
        Arc::make_mut(&mut self.rows).extend_from_slice(row);
        Arc::make_mut(&mut self.raw_y).push(y);
        Arc::make_mut(&mut self.latent_y).push(zy);
        Arc::make_mut(&mut self.latent_v).push(zv);
        if idx == 0 || BetterScore(y) > BetterScore(self.raw_y[self.inc_idx]) {
            self.inc_idx = idx;
            self.center.copy_from_slice(row);
        }
    }

    pub(super) fn admit(&mut self, row: &[f32], y: f32, zy: f32, zv: f32) -> CudaResult<()> {
        self.push_host(row, y, zy, zv);
        if let Some((gpu_idx, scratch_opt)) = self.gpu.take() {
            let mut scratch = match scratch_opt {
                Some(s) => s,
                None => gpu_idx.new_scratch()?,
            };
            let next_idx = gpu_idx.add(&mut scratch, row)?;
            self.gpu = Some((next_idx, Some(scratch)));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct RegionalBatch {
    pub slot: usize,
    pub ticket: RegionTicket,
    pub proposal: ProposalHost,
}
