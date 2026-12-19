//! Local surrogate ownership for modeled multi-region search.
//! The global posterior remains the public observation ledger; local models
//! receive only relevant observations and score their own candidate segments.
use std::sync::Arc;

use ndarray::{Array2, ArrayView1, ArrayView2, Axis};

use crate::backend::EnnStorage;
use crate::config::SurrogateConfig;
use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::MultiTrustRegionState;
use crate::optimizer::multi_tr::RestartMemoryPolicy;
use crate::surrogate::{
    BoxedSurrogate, ENNSurrogate, ENNSurrogateConfig, KrigSurrogate, SignedCoresetSurrogate,
    Surrogate,
};

mod slot;
mod wire;

use slot::{DiskLease, RegionalSlot, SlotHistory};

type SlotRoute = (Vec<usize>, u64);

/// Construct an independent model for one region generation.
pub type RegionalModelFactory =
    Box<dyn Fn(usize, u64) -> Result<BoxedSurrogate, ENNError> + Send + Sync>;

type RegionalSlotFactory = Box<dyn Fn(usize, u64) -> Result<RegionalSlot, ENNError> + Send + Sync>;

pub struct RegionalModels {
    models: Arc<Vec<RegionalSlot>>,
    factory: Arc<RegionalSlotFactory>,
    pub(super) generations: Arc<Vec<u64>>,
    pub(super) owned_disk: bool,
    history: Arc<Vec<SlotHistory>>,
    restart_memory: RestartMemoryPolicy,
}

impl RegionalModels {
    pub fn built_in(
        config: &SurrogateConfig,
        state: &MultiTrustRegionState,
    ) -> Result<Option<Self>, ENNError> {
        match config {
            SurrogateConfig::ENN(enn) => {
                let config: ENNSurrogateConfig = enn.clone();
                let owned_disk = config.storage == EnnStorage::Disk;
                #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
                if owned_disk {
                    return Err(crate::backend::disk_unavailable());
                }
                let root = if owned_disk {
                    Some(config.work_dir.clone().ok_or_else(|| {
                        ENNError::InvalidParameter(
                            "regional disk ENN requires explicit work_dir".into(),
                        )
                    })?)
                } else {
                    None
                };
                let slot_factory: RegionalSlotFactory = Box::new(move |slot, generation| {
                    let mut local = config.clone();
                    let lease = root.as_ref().map(|root| {
                        local.work_dir = Some(
                            root.join("regions")
                                .join(format!("slot-{slot}-generation-{generation}")),
                        );
                        DiskLease::new()
                    });
                    Ok(RegionalSlot::enn(ENNSurrogate::new(local), lease))
                });
                let mut models = Self::with_slots(state, slot_factory)?;
                models.owned_disk = owned_disk;
                Ok(Some(models))
            }
            SurrogateConfig::Krig(krig) => {
                let krig_cfg = krig
                    .validate()
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                let slot_factory: RegionalSlotFactory = Box::new(move |_slot, _generation| {
                    let sur: BoxedSurrogate = Box::new(KrigSurrogate::new(krig_cfg));
                    Ok(RegionalSlot::External(Arc::new(sur)))
                });
                Ok(Some(Self::with_slots(state, slot_factory)?))
            }
            SurrogateConfig::SignedCoreset(coreset) => {
                let coreset_cfg = coreset
                    .validate()
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
                let slot_factory: RegionalSlotFactory = Box::new(move |_slot, _generation| {
                    let sur: BoxedSurrogate = Box::new(SignedCoresetSurrogate::new(coreset_cfg));
                    Ok(RegionalSlot::External(Arc::new(sur)))
                });
                Ok(Some(Self::with_slots(state, slot_factory)?))
            }
            SurrogateConfig::None => Ok(None),
        }
    }

    pub fn from_factory(
        state: &MultiTrustRegionState,
        factory: RegionalModelFactory,
    ) -> Result<Self, ENNError> {
        let slot_factory: RegionalSlotFactory = Box::new(move |slot, generation| {
            Ok(RegionalSlot::External(Arc::new(factory(slot, generation)?)))
        });
        Self::with_slots(state, slot_factory)
    }

    fn with_slots(
        state: &MultiTrustRegionState,
        factory: RegionalSlotFactory,
    ) -> Result<Self, ENNError> {
        let generations = (0..state.num_regions())
            .map(|slot| state.generation(slot).unwrap())
            .collect::<Vec<_>>();
        let models = generations
            .iter()
            .enumerate()
            .map(|(slot, &generation)| factory(slot, generation))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            models: Arc::new(models),
            factory: Arc::new(factory),
            generations: Arc::new(generations),
            owned_disk: false,
            history: Arc::new(
                (0..state.num_regions())
                    .map(|_| SlotHistory::default())
                    .collect(),
            ),
            restart_memory: state.restart_memory(),
        })
    }

    pub fn model(&self, slot: usize) -> Option<&(dyn Surrogate + Send + Sync)> {
        self.models.get(slot).and_then(|model| {
            (model.observation_count().unwrap_or(0) > 0).then_some(model.as_surrogate())
        })
    }

    pub fn enn_model(&self, slot: usize) -> Option<&ENNSurrogate> {
        self.models.get(slot).and_then(|model| {
            (model.observation_count().unwrap_or(0) > 0)
                .then(|| model.as_enn())
                .flatten()
        })
    }

    pub fn slot_count(&self) -> usize {
        self.models.len()
    }

    pub fn try_clone(&self) -> Result<Self, ENNError> {
        Ok(Self {
            models: Arc::clone(&self.models),
            factory: Arc::clone(&self.factory),
            generations: Arc::clone(&self.generations),
            owned_disk: self.owned_disk,
            history: Arc::clone(&self.history),
            restart_memory: self.restart_memory,
        })
    }

    pub fn fork(&self) -> Result<Self, ENNError> {
        self.try_clone()
    }

    /// A restarted region starts a new local trajectory. The global model can
    /// score candidates until new observations fit its local model.
    pub fn sync(
        mut self,
        state: &MultiTrustRegionState,
        mut rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let any_changed = (0..self.models.len())
            .any(|slot| state.generation(slot).unwrap() != self.generations[slot]);
        if !any_changed {
            return Ok((self, rng));
        }
        let models_mut = Arc::make_mut(&mut self.models);
        let gens_mut = Arc::make_mut(&mut self.generations);
        let hist_mut = Arc::make_mut(&mut self.history);
        for slot in 0..models_mut.len() {
            let generation = state.generation(slot).unwrap();
            if generation != gens_mut[slot] {
                let mut replacement = (self.factory)(slot, generation)?;
                if self.restart_memory == RestartMemoryPolicy::RetainRelevant {
                    let (replayed, next_rng) = hist_mut[slot].replay(replacement, rng)?;
                    replacement = replayed;
                    rng = next_rng;
                } else {
                    hist_mut[slot] = std::mem::take(&mut hist_mut[slot]).clear();
                }
                let old_model = std::mem::replace(&mut models_mut[slot], replacement);
                if self.owned_disk && old_model.last_lease() {
                    let _ = old_model.cleared()?;
                }
                gens_mut[slot] = generation;
            }
        }
        Ok((self, rng))
    }

    pub fn counts(&self) -> Vec<usize> {
        self.models
            .iter()
            .map(|model| model.observation_count().unwrap_or(0))
            .collect()
    }

    /// Warm-up data has no generating region and seeds every local model in
    /// parallel via [`std::thread::scope`] and counter-folded per-slot PRNGs.
    pub fn warmup(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        mut rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let mut seeds = Vec::with_capacity(self.models.len());
        for slot in 0..self.models.len() {
            let seed = if self.owned_disk {
                let (next, val) = rng.next_u64();
                rng = next;
                val
            } else {
                crate::hash::stream_seed(self.generations[slot], slot as u64)
            };
            seeds.push(seed);
        }
        let models =
            Arc::try_unwrap(std::mem::take(&mut self.models)).unwrap_or_else(|arc| (*arc).clone());
        #[cfg(target_arch = "wasm32")]
        {
            let mut updated_models = Vec::with_capacity(models.len());
            for (model, seed) in models.into_iter().zip(seeds) {
                updated_models.push(fit_slot(model, x, y, yvar, seed)?);
            }
            self.models = Arc::new(updated_models);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let updated_models =
                std::thread::scope(|scope| -> Result<Vec<RegionalSlot>, ENNError> {
                    let mut handles = Vec::with_capacity(models.len());
                    for (model, seed) in models.into_iter().zip(seeds) {
                        handles.push(scope.spawn(move || fit_slot(model, x, y, yvar, seed)));
                    }
                    let mut results = Vec::with_capacity(handles.len());
                    for handle in handles {
                        results.push(handle.join().map_err(|_| {
                            ENNError::InvalidParameter("regional warmup thread panicked".into())
                        })??);
                    }
                    Ok(results)
                })?;
            self.models = Arc::new(updated_models);
        }
        if self.restart_memory == RestartMemoryPolicy::RetainRelevant {
            let hist_mut = Arc::make_mut(&mut self.history);
            for slot_hist in hist_mut.iter_mut() {
                let taken = std::mem::take(slot_hist);
                *slot_hist = taken.append(x, y, yvar)?;
            }
        }
        Ok((self, rng))
    }

    fn plan_routes(
        &self,
        state: &MultiTrustRegionState,
        x: &ArrayView2<f64>,
        origins: Option<&[usize]>,
        lengthscales: Option<&ArrayView1<f64>>,
        mut rng: Prng,
    ) -> (Vec<Option<SlotRoute>>, Prng) {
        let mut slot_plans = Vec::with_capacity(self.models.len());
        for slot in 0..self.models.len() {
            if !state.active_mask[slot] {
                slot_plans.push(None);
                continue;
            }
            let (lower, upper) = state.compute_bounds(slot, lengthscales);
            let rows: Vec<usize> = (0..x.nrows())
                .filter(|&row| state.accepts(slot, row, &x.row(row), &lower, &upper, origins))
                .collect();
            if rows.is_empty() {
                slot_plans.push(None);
                continue;
            }
            let seed = if self.owned_disk {
                let (next, val) = rng.next_u64();
                rng = next;
                val
            } else {
                crate::hash::stream_seed(self.generations[slot], slot as u64)
            };
            slot_plans.push(Some((rows, seed)));
        }
        (slot_plans, rng)
    }

    /// Fit each regional model on the subset selected by the sharing policy in
    /// parallel across disjoint region slots via [`std::thread::scope`].
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        mut self,
        state: &MultiTrustRegionState,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        origins: Option<&[usize]>,
        lengthscales: Option<&ArrayView1<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let (next_self, rng) = self.sync(state, rng)?;
        self = next_self;
        let retain = self.restart_memory == RestartMemoryPolicy::RetainRelevant;
        let (slot_plans, rng) = self.plan_routes(state, x, origins, lengthscales, rng);
        let models =
            Arc::try_unwrap(std::mem::take(&mut self.models)).unwrap_or_else(|arc| (*arc).clone());
        let results = run_routes(models, slot_plans, x, y, yvar)?;
        let (updated_models, history) =
            record_routed(std::mem::take(&mut self.history), results, retain)?;
        self.models = Arc::new(updated_models);
        self.history = history;
        Ok((self, rng))
    }

    pub fn with_flushed(self) -> Result<Self, ENNError> {
        for model in self.models.iter() {
            model.schedule_flush()?;
            model.wait_flush()?;
        }
        Ok(self)
    }

    pub fn with_released(self) -> Result<Self, ENNError> {
        for model in self.models.iter() {
            model.release_pages()?;
        }
        Ok(self)
    }
}

impl Drop for RegionalModels {
    fn drop(&mut self) {
        if self.owned_disk
            && let Ok(models) = Arc::try_unwrap(std::mem::take(&mut self.models))
        {
            for model in models {
                if model.last_lease()
                    && let Err(error) = model.cleared()
                {
                    eprintln!("baux: regional disk ENN cleanup failed: {error}");
                }
            }
        }
    }
}

impl Clone for RegionalModels {
    fn clone(&self) -> Self {
        self.try_clone().expect("RegionalModels clone failed")
    }
}

const _: fn() = || {
    fn assert_sync<T: Send + Sync>() {}
    assert_sync::<RegionalModels>();
};

fn fit_slot(
    model: RegionalSlot,
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
    seed: u64,
) -> Result<RegionalSlot, ENNError> {
    let slot_rng = Prng::from_seed(seed);
    let (updated, _) = model.with_append(x, y, yvar, slot_rng)?;
    Ok(updated)
}

type RoutedBatch = (Array2<f64>, Array2<f64>, Option<Array2<f64>>);

fn route_slot(
    model: RegionalSlot,
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
    rows: &[usize],
    seed: u64,
) -> Result<(RegionalSlot, Option<RoutedBatch>), ENNError> {
    let local_x: Array2<f64> = x.select(Axis(0), rows);
    let local_y: Array2<f64> = y.select(Axis(0), rows);
    let local_var = yvar.map(|values| values.select(Axis(0), rows));
    let variance_view = local_var.as_ref().map(|values| values.view());
    let slot_rng = Prng::from_seed(seed);
    let (updated, _) = model.with_append(
        &local_x.view(),
        &local_y.view(),
        variance_view.as_ref(),
        slot_rng,
    )?;
    Ok((updated, Some((local_x, local_y, local_var))))
}

fn run_routes(
    models: Vec<RegionalSlot>,
    slot_plans: Vec<Option<(Vec<usize>, u64)>>,
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
) -> Result<Vec<(RegionalSlot, Option<RoutedBatch>)>, ENNError> {
    #[cfg(target_arch = "wasm32")]
    {
        models
            .into_iter()
            .zip(slot_plans)
            .map(|(model, plan)| match plan {
                Some((rows, seed)) => route_slot(model, x, y, yvar, &rows, seed),
                None => Ok((model, None)),
            })
            .collect()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(models.len());
            for (model, plan) in models.into_iter().zip(slot_plans) {
                handles.push(scope.spawn(move || match plan {
                    Some((rows, seed)) => route_slot(model, x, y, yvar, &rows, seed),
                    None => Ok((model, None)),
                }));
            }
            let mut res = Vec::with_capacity(handles.len());
            for handle in handles {
                res.push(handle.join().map_err(|_| {
                    ENNError::InvalidParameter("regional route thread panicked".into())
                })??);
            }
            Ok(res)
        })
    }
}

fn record_routed(
    mut history: Arc<Vec<SlotHistory>>,
    results: Vec<(RegionalSlot, Option<RoutedBatch>)>,
    retain: bool,
) -> Result<(Vec<RegionalSlot>, Arc<Vec<SlotHistory>>), ENNError> {
    let mut updated_models = Vec::with_capacity(results.len());
    for (slot, (model, local_batch)) in results.into_iter().enumerate() {
        updated_models.push(model);
        if retain && let Some((lx, ly, lyv)) = local_batch {
            let hist_mut = Arc::make_mut(&mut history);
            let taken = std::mem::take(&mut hist_mut[slot]);
            let yv_view = lyv.as_ref().map(|v| v.view());
            hist_mut[slot] = taken.append(&lx.view(), &ly.view(), yv_view.as_ref())?;
        }
    }
    Ok((updated_models, history))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::IndexDriver;
    use crate::optimizer::multi_tr::RestartMemoryPolicy;
    use crate::optimizer::{MultiTrustRegionConfig, SharingPolicy};
    use crate::trust_region::TRLengthConfig;
    use ndarray::array;

    #[test]
    fn model_routing() {
        let x = array![[0.1], [0.45], [0.9]];
        let y = array![[0.1], [0.5], [0.9]];
        let centers = array![[0.25], [0.75]];
        let origins = [1, 0, 1];
        for (policy, expected) in [
            (SharingPolicy::BoxContain, [2, 2]),
            (SharingPolicy::EllipsoidBall, [2, 2]),
            (SharingPolicy::OriginOnly, [1, 2]),
            (SharingPolicy::NearestCenter, [2, 1]),
        ] {
            let rng = Prng::from_seed(7);
            let mut config = MultiTrustRegionConfig::new(2, TRLengthConfig::default());
            config.sharing_policy = policy;
            let (state, rng) =
                MultiTrustRegionState::new(1, config, Some(&centers.view()), rng).unwrap();
            let models = RegionalModels::built_in(&SurrogateConfig::default(), &state)
                .unwrap()
                .unwrap();
            let (models, rng) = models
                .route(
                    &state,
                    &x.view(),
                    &y.view(),
                    None,
                    Some(&origins),
                    None,
                    rng,
                )
                .unwrap();
            assert_eq!(models.counts(), expected, "{policy:?}");
            let state = state.restart_region(0, &array![0.3].view()).unwrap();
            let (models, _) = models.sync(&state, rng).unwrap();
            assert_eq!(models.counts(), [0, expected[1]], "{policy:?}");
            assert!(models.model(0).is_none());
        }
    }

    #[test]
    fn retainedhistory() {
        let rng = Prng::from_seed(11);
        let centers = array![[0.25], [0.75]];
        let mut config = MultiTrustRegionConfig::new(2, TRLengthConfig::default());
        config.restart_memory_policy = RestartMemoryPolicy::RetainRelevant;
        config.sharing_policy = SharingPolicy::OriginOnly;
        let (state, rng) =
            MultiTrustRegionState::new(1, config, Some(&centers.view()), rng).unwrap();
        let provider_config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 2,
            num_samples: 2,
            ..Default::default()
        };
        let factory: RegionalModelFactory = Box::new(move |_, _| {
            Ok(Box::new(ENNSurrogate::new(provider_config.clone())) as BoxedSurrogate)
        });
        let models = RegionalModels::from_factory(&state, factory).unwrap();
        let x = array![[0.2], [0.8]];
        let y = array![[1.0], [2.0]];
        let (models, rng) = models
            .route(&state, &x.view(), &y.view(), None, Some(&[0, 1]), None, rng)
            .unwrap();
        assert_eq!(models.counts(), [1, 1]);

        let state = state.restart_region(0, &array![0.3].view()).unwrap();
        let (models, _) = models.sync(&state, rng).unwrap();
        assert_eq!(models.counts(), [1, 1]);
        assert!(models.model(0).is_some());
    }

    #[test]
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    fn disk_regions() {
        let directory = tempfile::TempDir::new().unwrap();
        let root = directory.path();
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 2,
            num_samples: 2,
            index_driver: IndexDriver::BpAnnDisk,
            storage: EnnStorage::Disk,
            work_dir: Some(root.to_path_buf()),
            ..Default::default()
        };
        let rng = Prng::from_seed(7);
        let centers = array![[0.25], [0.75]];
        let (state, rng) = MultiTrustRegionState::new(
            1,
            MultiTrustRegionConfig::new(2, TRLengthConfig::default()),
            Some(&centers.view()),
            rng,
        )
        .unwrap();
        let older = root.join("regions/slot-0-generation-0/num_obs.bin");
        let other = root.join("regions/slot-1-generation-0/num_obs.bin");
        {
            let models = RegionalModels::built_in(&SurrogateConfig::ENN(config), &state)
                .unwrap()
                .unwrap();
            let x = array![[0.1], [0.45], [0.9]];
            let y = array![[0.1], [0.5], [0.9]];
            let (models, rng) = models.warmup(&x.view(), &y.view(), None, rng).unwrap();
            assert!(older.exists());
            assert!(other.exists());
            let state = state.restart_region(0, &array![0.3].view()).unwrap();
            let (_models, _) = models.sync(&state, rng).unwrap();
            assert!(!older.exists());
            assert!(other.exists());
        }
        assert!(!other.exists());
    }

    #[test]
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    fn disk_clonedrop() {
        let directory = tempfile::TempDir::new().unwrap();
        let root = directory.path();
        let config = ENNSurrogateConfig {
            k: 2,
            num_candidates: 2,
            num_samples: 2,
            index_driver: IndexDriver::BpAnnDisk,
            storage: EnnStorage::Disk,
            work_dir: Some(root.to_path_buf()),
            ..Default::default()
        };
        let rng = Prng::from_seed(19);
        let centers = array![[0.25], [0.75]];
        let (state, rng) = MultiTrustRegionState::new(
            1,
            MultiTrustRegionConfig::new(2, TRLengthConfig::default()),
            Some(&centers.view()),
            rng,
        )
        .unwrap();
        let slot0 = root.join("regions/slot-0-generation-0/num_obs.bin");
        let slot1 = root.join("regions/slot-1-generation-0/num_obs.bin");
        {
            let m0 = RegionalModels::built_in(&SurrogateConfig::ENN(config), &state)
                .unwrap()
                .unwrap();
            let x = array![[0.1], [0.9]];
            let y = array![[0.1], [0.9]];
            let m0_copy = m0.clone();
            let (m1, _rng) = m0.warmup(&x.view(), &y.view(), None, rng).unwrap();
            drop(m0_copy);
            assert!(slot0.exists());
            assert!(slot1.exists());
            assert_eq!(m1.counts(), [2, 2]);
        }
        assert!(!slot0.exists());
        assert!(!slot1.exists());
    }
}
