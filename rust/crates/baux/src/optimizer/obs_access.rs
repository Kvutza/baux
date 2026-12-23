use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;

use ndarray::{Array1, Array2};

use super::BayesOptimizer;
use crate::config::SurrogateConfig;
#[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
use crate::disk_bpann::DiskBpannEnnBackend;
use crate::error::ENNError;
use crate::optimizer_dispatch::{VarianceGate, variance_gate};
use crate::scratch::ImLog;
use crate::surrogate::{
    BoxedSurrogate, ENNSurrogate, KrigSurrogate, SignedCoresetSurrogate, Surrogate,
};

mod mutate;

/// Closed storage backend: persistent [`ImLog`] observation chunks, disk mmap,
/// `Arc`-shared built-in surrogates (`ENN`, `Krig`, `SignedCoreset`), or an
/// external `dyn Surrogate` adapter (`PythonSurrogateAdapter` / `baux.gp()`).
#[derive(Clone)]
pub enum PosteriorBackend {
    Empirical {
        x_log: ImLog,
        y_log: ImLog,
    },
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    Disk {
        work_dir: PathBuf,
        store: Arc<DiskBpannEnnBackend>,
    },
    Enn(Arc<ENNSurrogate>),
    Krig(Arc<KrigSurrogate>),
    Coreset(Arc<SignedCoresetSurrogate>),
    External(Arc<BoxedSurrogate>),
}

/// Unified posterior and observation store for the ask/tell optimizer.
#[derive(Clone)]
pub struct PosteriorStore {
    pub(crate) backend: PosteriorBackend,
    pub(crate) yvar_mode: Option<bool>,
}

impl PosteriorStore {
    pub fn new(config: &SurrogateConfig, provided: Option<BoxedSurrogate>) -> Self {
        let backend = match provided {
            Some(surrogate) => PosteriorBackend::External(Arc::new(surrogate)),
            None => match config {
                SurrogateConfig::ENN(enn_config) => {
                    PosteriorBackend::Enn(Arc::new(ENNSurrogate::new(enn_config.clone())))
                }
                SurrogateConfig::Krig(krig_cfg) => {
                    PosteriorBackend::Krig(Arc::new(KrigSurrogate::new(*krig_cfg)))
                }
                SurrogateConfig::SignedCoreset(coreset_cfg) => {
                    PosteriorBackend::Coreset(Arc::new(SignedCoresetSurrogate::new(*coreset_cfg)))
                }
                SurrogateConfig::None => PosteriorBackend::Empirical {
                    x_log: ImLog::empty(),
                    y_log: ImLog::empty(),
                },
            },
        };
        Self {
            backend,
            yvar_mode: None,
        }
    }

    pub fn new_enn(enn: ENNSurrogate) -> Self {
        Self {
            backend: PosteriorBackend::Enn(Arc::new(enn)),
            yvar_mode: None,
        }
    }

    pub fn new_disk(
        work_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
    ) -> Result<Self, ENNError> {
        #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
        {
            let store = DiskBpannEnnBackend::new_thresholds(
                work_dir.clone(),
                num_dim,
                num_metrics,
                usize::MAX,
                usize::MAX,
            )?;
            Ok(Self {
                backend: PosteriorBackend::Disk {
                    work_dir,
                    store: Arc::new(store),
                },
                yvar_mode: None,
            })
        }
        #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
        {
            let _ = (work_dir, num_dim, num_metrics);
            Err(crate::backend::disk_unavailable())
        }
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        match (&self.backend, &other.backend) {
            (
                PosteriorBackend::Empirical {
                    x_log: x1,
                    y_log: y1,
                },
                PosteriorBackend::Empirical {
                    x_log: x2,
                    y_log: y2,
                },
            ) => x1.shares_storage(x2) && y1.shares_storage(y2),
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            (
                PosteriorBackend::Disk { store: s1, .. },
                PosteriorBackend::Disk { store: s2, .. },
            ) => Arc::ptr_eq(s1, s2),
            (PosteriorBackend::Enn(e1), PosteriorBackend::Enn(e2)) => Arc::ptr_eq(e1, e2),
            (PosteriorBackend::Krig(k1), PosteriorBackend::Krig(k2)) => Arc::ptr_eq(k1, k2),
            (PosteriorBackend::Coreset(c1), PosteriorBackend::Coreset(c2)) => Arc::ptr_eq(c1, c2),
            (PosteriorBackend::External(x1), PosteriorBackend::External(x2)) => Arc::ptr_eq(x1, x2),
            _ => false,
        }
    }

    pub fn shares_slabs(&self, other: &Self) -> bool {
        if self.shares_storage(other) {
            return true;
        }
        match (&self.backend, &other.backend) {
            (PosteriorBackend::Enn(e1), PosteriorBackend::Enn(e2)) => {
                if let (Some(m1), Some(m2)) = (e1.model(), e2.model())
                    && let (Some((x1, y1, _)), Some((x2, y2, _))) =
                        (m1.backend.memory_logs(), m2.backend.memory_logs())
                {
                    return x1.shares_slabs(x2) && y1.shares_slabs(y2);
                }
                false
            }
            (
                PosteriorBackend::Empirical {
                    x_log: x1,
                    y_log: y1,
                },
                PosteriorBackend::Empirical {
                    x_log: x2,
                    y_log: y2,
                },
            ) => x1.shares_slabs(x2) && y1.shares_slabs(y2),
            (PosteriorBackend::Coreset(c1), PosteriorBackend::Coreset(c2)) => c1.shares_slabs(c2),
            _ => false,
        }
    }

    pub(crate) fn is_disk(&self) -> bool {
        #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
        {
            matches!(self.backend, PosteriorBackend::Disk { .. })
        }
        #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
        {
            false
        }
    }

    pub fn has_surrogate(&self) -> bool {
        matches!(
            self.backend,
            PosteriorBackend::Enn(_)
                | PosteriorBackend::Krig(_)
                | PosteriorBackend::Coreset(_)
                | PosteriorBackend::External(_)
        )
    }

    pub fn enn(&self) -> Option<&ENNSurrogate> {
        match &self.backend {
            PosteriorBackend::Enn(s) => Some(s.as_ref()),
            _ => None,
        }
    }

    pub fn surrogate(&self) -> Option<&(dyn Surrogate + Send + Sync)> {
        match &self.backend {
            PosteriorBackend::Enn(s) => Some(s.as_ref()),
            PosteriorBackend::Krig(s) => Some(s.as_ref()),
            PosteriorBackend::Coreset(s) => Some(s.as_ref()),
            PosteriorBackend::External(s) => Some(s.as_ref().as_ref()),
            PosteriorBackend::Empirical { .. } => None,
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { .. } => None,
        }
    }

    pub fn check_variance(mut self, has_yvar: bool) -> Result<Self, ENNError> {
        match variance_gate(self.yvar_mode, has_yvar) {
            VarianceGate::Set(value) => self.yvar_mode = Some(value),
            VarianceGate::Reject => {
                return Err(ENNError::InvalidParameter(format!(
                    "y_var must be {} on every tell()",
                    if self.yvar_mode == Some(true) {
                        "provided"
                    } else {
                        "omitted"
                    }
                )));
            }
            VarianceGate::Keep => {}
        }
        Ok(self)
    }

    pub fn obs_count(&self) -> usize {
        match &self.backend {
            PosteriorBackend::Enn(s) => s.observation_count().unwrap_or(0),
            PosteriorBackend::Krig(s) => s.observation_count().unwrap_or(0),
            PosteriorBackend::Coreset(s) => s.observation_count().unwrap_or(0),
            PosteriorBackend::External(s) => s.observation_count().unwrap_or(0),
            PosteriorBackend::Empirical { x_log, .. } => x_log.nrows(),
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { store, .. } => store.len(),
        }
    }

    pub fn x_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        match &self.backend {
            PosteriorBackend::Enn(s) => s.x_row(idx),
            PosteriorBackend::Krig(s) => s.x_row(idx),
            PosteriorBackend::Coreset(s) => s.x_row(idx),
            PosteriorBackend::External(s) => s.x_row(idx),
            PosteriorBackend::Empirical { x_log, .. } => x_log.checked_row(idx),
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { store, .. } => store.row_x(idx),
        }
    }

    pub fn y_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        match &self.backend {
            PosteriorBackend::Enn(s) => s.y_row(idx),
            PosteriorBackend::Krig(s) => s.y_row(idx),
            PosteriorBackend::Coreset(s) => s.y_row(idx),
            PosteriorBackend::External(s) => s.y_row(idx),
            PosteriorBackend::Empirical { y_log, .. } => y_log.checked_row(idx),
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { store, .. } => store.row_y(idx),
        }
    }

    /// Zero-copy borrowed row slice when empirical or in-memory ENN/adapter, or
    /// owned fallback on disk.
    pub fn x_slice(&self, idx: usize) -> Result<Cow<'_, [f64]>, ENNError> {
        match &self.backend {
            PosteriorBackend::Enn(s) => s.x_slice(idx),
            PosteriorBackend::Krig(s) => s.x_slice(idx),
            PosteriorBackend::Coreset(s) => s.x_slice(idx),
            PosteriorBackend::External(s) => s.x_slice(idx),
            PosteriorBackend::Empirical { x_log, .. } => {
                x_log.checked_slice(idx).map(Cow::Borrowed)
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { store, .. } => Ok(Cow::Owned(store.slice_x(idx)?.to_vec())),
        }
    }

    /// Zero-copy borrowed target slice when empirical or in-memory ENN/adapter,
    /// or owned fallback on disk/warped outputs.
    pub fn y_slice(&self, idx: usize) -> Result<Cow<'_, [f64]>, ENNError> {
        match &self.backend {
            PosteriorBackend::Enn(s) => s.y_slice(idx),
            PosteriorBackend::Krig(s) => s.y_slice(idx),
            PosteriorBackend::Coreset(s) => s.y_slice(idx),
            PosteriorBackend::External(s) => s.y_slice(idx),
            PosteriorBackend::Empirical { y_log, .. } => {
                y_log.checked_slice(idx).map(Cow::Borrowed)
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { store, .. } => Ok(Cow::Owned(store.row_y(idx)?.to_vec())),
        }
    }

    pub fn unit_obs(&self) -> Option<Array2<f64>> {
        match &self.backend {
            PosteriorBackend::Enn(s) => s.observations_x().ok().flatten(),
            PosteriorBackend::Krig(s) => s.observations_x().ok().flatten(),
            PosteriorBackend::Coreset(s) => s.observations_x().ok().flatten(),
            PosteriorBackend::External(s) => s.observations_x().ok().flatten(),
            PosteriorBackend::Empirical { x_log, .. } => {
                (!x_log.is_empty()).then(|| x_log.to_array())
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { store, .. } => {
                let n = store.len();
                if n == 0 {
                    return None;
                }
                let rows: Vec<Array1<f64>> = (0..n).filter_map(|i| store.row_x(i).ok()).collect();
                (rows.len() == n).then(|| stack_rows(&rows))
            }
        }
    }

    pub fn y_obs(&self) -> Option<Array2<f64>> {
        match &self.backend {
            PosteriorBackend::Enn(s) => s.observations_y().ok().flatten(),
            PosteriorBackend::Krig(s) => s.observations_y().ok().flatten(),
            PosteriorBackend::Coreset(s) => s.observations_y().ok().flatten(),
            PosteriorBackend::External(s) => s.observations_y().ok().flatten(),
            PosteriorBackend::Empirical { y_log, .. } => {
                (!y_log.is_empty()).then(|| y_log.to_array())
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { store, .. } => {
                let n = store.len();
                if n == 0 {
                    return None;
                }
                let rows: Vec<Array1<f64>> = (0..n).filter_map(|i| store.row_y(i).ok()).collect();
                (rows.len() == n).then(|| stack_rows(&rows))
            }
        }
    }
}

impl Default for PosteriorStore {
    fn default() -> Self {
        Self {
            backend: PosteriorBackend::Empirical {
                x_log: ImLog::empty(),
                y_log: ImLog::empty(),
            },
            yvar_mode: None,
        }
    }
}

const _: fn() = || {
    fn assert_sync<T: Send + Sync>() {}
    assert_sync::<PosteriorStore>();
};

/// Public accessor for optimizer observation row reads.
pub struct ObsAccess<'a> {
    opt: &'a BayesOptimizer,
}

impl<'a> ObsAccess<'a> {
    pub fn x_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        self.opt.posterior.x_row(idx)
    }

    pub fn y_row(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        self.opt.posterior.y_row(idx)
    }
}

impl BayesOptimizer {
    /// Row-level observation access (unified posterior store).
    pub fn obs_access(&self) -> ObsAccess<'_> {
        ObsAccess { opt: self }
    }
}

pub fn stack_rows(vecs: &[Array1<f64>]) -> Array2<f64> {
    let n = vecs.len();
    let d = vecs[0].len();
    let mut result = Array2::zeros((n, d));
    for (i, v) in vecs.iter().enumerate() {
        for j in 0..d {
            result[[i, j]] = v[j];
        }
    }
    result
}
