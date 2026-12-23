use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use ndarray::{Array2, ArrayView2};

use super::exact::ExactBackend;
use super::metal_index::MetalIndex;
use crate::artifact::autotune::{AutotuneKey, BenchConfig, compare_abba};
use crate::error::IndexError;
use crate::semantics::autotune::{HardwareProfile, OpFamily, ShapeContext};

#[derive(Clone)]
pub(crate) struct AutoIndex {
    pub(super) cpu: ExactBackend,
    pub(super) gpu: Arc<RwLock<Option<MetalIndex>>>,
    pub(super) decisions: Arc<RwLock<HashMap<AutotuneKey, bool>>>,
    pub(super) num_dim: usize,
}

impl AutoIndex {
    pub(super) fn new(num_dim: usize, train: &ArrayView2<f64>) -> Result<Self, IndexError> {
        Ok(Self {
            cpu: ExactBackend::new(num_dim, train)?,
            gpu: Arc::new(RwLock::new(MetalIndex::new(num_dim, train).ok())),
            decisions: Arc::new(RwLock::new(HashMap::new())),
            num_dim,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.cpu.len()
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.cpu.memory_bytes()
            + self
                .gpu
                .read()
                .ok()
                .and_then(|g| g.as_ref().map(MetalIndex::memory_bytes))
                .unwrap_or(0)
    }

    pub(super) fn rebuild(mut self, train: &ArrayView2<f64>) -> Result<Self, IndexError> {
        self.cpu = self.cpu.rebuild(train)?;
        self.gpu = Arc::new(RwLock::new(MetalIndex::new(self.num_dim, train).ok()));
        self.decisions = Arc::new(RwLock::new(HashMap::new()));
        Ok(self)
    }

    pub(super) fn add(
        mut self,
        rows: &ArrayView2<f64>,
        start_key: u64,
    ) -> Result<Self, IndexError> {
        self.cpu = self.cpu.add(rows, start_key)?;
        let old_gpu = self.gpu.read().ok().and_then(|g| g.clone());
        let new_gpu = if let Some(gpu) = old_gpu {
            gpu.add(rows, start_key).ok()
        } else {
            None
        };
        self.gpu = Arc::new(RwLock::new(new_gpu));
        self.decisions = Arc::new(RwLock::new(HashMap::new()));
        Ok(self)
    }

    pub(super) fn key(&self, queries: usize, k_eff: usize) -> AutotuneKey {
        let ctx = ShapeContext::new(
            self.cpu.len() as u64,
            self.num_dim as u64,
            queries as u64,
            k_eff as u64,
        );
        AutotuneKey::new(HardwareProfile::Metal4, OpFamily::Neighbor, ctx)
    }

    pub(super) fn search(
        &self,
        queries: &ArrayView2<f64>,
        k_eff: usize,
        search_k: usize,
    ) -> Result<(Array2<f64>, Array2<i64>), IndexError> {
        let has_gpu = self
            .gpu
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|_| ()))
            .is_some();
        if !has_gpu || !MetalIndex::supports_neighbors(k_eff) {
            return self.cpu.search(queries, k_eff, search_k);
        }
        let key = self.key(queries.nrows(), k_eff);
        let cached = self
            .decisions
            .read()
            .ok()
            .and_then(|guard| guard.get(&key).copied());
        if let Some(use_gpu) = cached {
            if use_gpu && let Some(result) = self.accelerated_search(queries, k_eff, search_k) {
                return Ok(result);
            }
            return self.cpu.search(queries, k_eff, search_k);
        }

        let cpu = self.cpu.search(queries, k_eff, search_k)?;
        let Some(gpu) = self.accelerated_search(queries, k_eff, search_k) else {
            return Ok(cpu);
        };
        let parity_ok = cpu.1 == gpu.1;
        let cfg = BenchConfig {
            warmup: 1,
            pairs: 2,
            iters: 1,
            ..BenchConfig::default()
        };
        let use_gpu = parity_ok
            && compare_abba(
                cfg,
                || {
                    let _ = self.cpu.search(queries, k_eff, search_k);
                },
                || {
                    let _ = self.accelerated_search(queries, k_eff, search_k);
                },
            )
            .promoted;
        if let Ok(mut guard) = self.decisions.write() {
            guard.insert(key, use_gpu);
        }
        Ok(if use_gpu { gpu } else { cpu })
    }

    fn accelerated_search(
        &self,
        queries: &ArrayView2<f64>,
        k_eff: usize,
        search_k: usize,
    ) -> Option<(Array2<f64>, Array2<i64>)> {
        let gpu = self.gpu.read().ok()?.clone()?;
        match gpu.search(queries, k_eff, search_k) {
            Ok(result) => Some(result),
            Err(_) => {
                if let Ok(mut g) = self.gpu.write() {
                    *g = None;
                }
                if let Ok(mut d) = self.decisions.write() {
                    d.clear();
                }
                None
            }
        }
    }
}
