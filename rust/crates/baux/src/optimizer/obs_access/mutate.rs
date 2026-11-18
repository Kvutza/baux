//! Append, flush, clear, thaw, and hash operations for `PosteriorStore`.

use std::sync::Arc;

use ndarray::ArrayView2;

#[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
use crate::disk_bpann::DiskBpannEnnBackend;
use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::ObservationDelta;
use crate::scratch::ImLog;
use crate::surrogate::{ENNSurrogate, Surrogate};

use super::{PosteriorBackend, PosteriorStore};

impl PosteriorStore {
    pub fn append_empirical(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
    ) -> Result<Self, ENNError> {
        if let PosteriorBackend::Empirical { x_log, y_log } = self.backend {
            self.backend = PosteriorBackend::Empirical {
                x_log: x_log.push_rows(x)?,
                y_log: y_log.push_rows(y)?,
            };
        }
        Ok(self)
    }

    pub fn append_disk(self, x: &ArrayView2<f64>, y: &ArrayView2<f64>) -> Result<Self, ENNError> {
        #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
        {
            let mut this = self;
            if let PosteriorBackend::Disk { work_dir, store } = this.backend {
                let inner = Arc::try_unwrap(store).unwrap_or_else(|arc| (*arc).clone());
                let updated = inner.append_rows(x, y, None)?;
                this.backend = PosteriorBackend::Disk {
                    work_dir,
                    store: Arc::new(updated),
                };
            }
            Ok(this)
        }
        #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
        {
            let _ = (x, y);
            Ok(self)
        }
    }

    pub fn append(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        self = self.check_variance(yvar.is_some())?;
        match self.backend {
            PosteriorBackend::Empirical { x_log, y_log } => {
                self.backend = PosteriorBackend::Empirical {
                    x_log: x_log.push_rows(x)?,
                    y_log: y_log.push_rows(y)?,
                };
                Ok((self, rng))
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { work_dir, store } => {
                let inner = Arc::try_unwrap(store).unwrap_or_else(|arc| (*arc).clone());
                let updated = inner.append_rows(x, y, yvar)?;
                self.backend = PosteriorBackend::Disk {
                    work_dir,
                    store: Arc::new(updated),
                };
                Ok((self, rng))
            }
            PosteriorBackend::Enn(enn) => {
                let inner = Arc::try_unwrap(enn).unwrap_or_else(|arc| (*arc).clone());
                let (updated, rng) = inner.append(x, y, yvar, rng)?;
                self.backend = PosteriorBackend::Enn(Arc::new(updated));
                Ok((self, rng))
            }
            PosteriorBackend::External(ext) => {
                let boxed = match Arc::try_unwrap(ext) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                let (updated, rng) = boxed.with_append(x, y, yvar, rng)?;
                self.backend = PosteriorBackend::External(Arc::new(updated));
                Ok((self, rng))
            }
        }
    }

    pub fn fit_delta(
        mut self,
        delta: &ObservationDelta,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Option<f64>, Prng), ENNError> {
        let ncols = delta.y_new.ncols();
        if let Some(nm) = self.surrogate().and_then(|s| s.fitted_metrics())
            && nm != ncols
        {
            return Err(ENNError::InvalidParameter(format!(
                "y has {ncols} metric columns but the fitted model has {nm}; changing output \
                 width is unsupported"
            )));
        }
        match self.backend {
            PosteriorBackend::Enn(enn) => {
                let inner = Arc::try_unwrap(enn).unwrap_or_else(|arc| (*arc).clone());
                let (updated, rng) = inner.append(&delta.x_view(), &delta.y_view(), yvar, rng)?;
                self.backend = PosteriorBackend::Enn(Arc::new(updated));
                Ok((self, Some(0.0), rng))
            }
            PosteriorBackend::External(ext) => {
                let boxed = match Arc::try_unwrap(ext) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                let (updated, rng) =
                    boxed.with_append(&delta.x_view(), &delta.y_view(), yvar, rng)?;
                self.backend = PosteriorBackend::External(Arc::new(updated));
                Ok((self, Some(0.0), rng))
            }
            _ => Ok((self, None, rng)),
        }
    }

    pub fn clear(mut self) -> Result<Self, ENNError> {
        match self.backend {
            PosteriorBackend::Enn(enn) => {
                let inner = Arc::try_unwrap(enn).unwrap_or_else(|arc| (*arc).clone());
                let cleared = inner.cleared()?;
                self.backend = PosteriorBackend::Enn(Arc::new(cleared));
                Ok(self)
            }
            PosteriorBackend::External(ext) => {
                let boxed = match Arc::try_unwrap(ext) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                let cleared = boxed.cleared()?;
                self.backend = PosteriorBackend::External(Arc::new(cleared));
                Ok(self)
            }
            PosteriorBackend::Empirical { x_log, .. } => {
                let ncols = x_log.ncols();
                self.backend = PosteriorBackend::Empirical {
                    x_log: ImLog::with_cols(ncols),
                    y_log: ImLog::empty(),
                };
                Ok(self)
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { work_dir, store } => {
                let (nd, nm) = (store.num_dim(), store.num_metrics());
                let fresh = DiskBpannEnnBackend::reset_empty(work_dir.clone(), nd, nm)?;
                self.backend = PosteriorBackend::Disk {
                    work_dir,
                    store: Arc::new(fresh),
                };
                Ok(self)
            }
        }
    }

    pub fn thaw(mut self, bytes: &[u8], pos: &mut usize) -> Result<Self, ENNError> {
        match self.backend {
            PosteriorBackend::Enn(enn) => {
                let inner = Arc::try_unwrap(enn).unwrap_or_else(|arc| (*arc).clone());
                let thawed = inner.with_thawed(bytes, pos)?;
                self.backend = PosteriorBackend::Enn(Arc::new(thawed));
                Ok(self)
            }
            PosteriorBackend::External(ext) => {
                let boxed = match Arc::try_unwrap(ext) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                let thawed = boxed.with_thawed(bytes, pos)?;
                self.backend = PosteriorBackend::External(Arc::new(thawed));
                Ok(self)
            }
            PosteriorBackend::Empirical { .. } => self.clear(),
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { .. } => self.clear(),
        }
    }

    pub fn schedule_flush(self) -> Result<Self, ENNError> {
        match self.backend {
            PosteriorBackend::Enn(ref s) => {
                s.schedule_flush()?;
                Ok(self)
            }
            PosteriorBackend::External(ref s) => {
                s.schedule_flush()?;
                Ok(self)
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { work_dir, store } => {
                let mut this = Self {
                    backend: PosteriorBackend::Empirical {
                        x_log: ImLog::empty(),
                        y_log: ImLog::empty(),
                    },
                    ..self
                };
                let inner = Arc::try_unwrap(store).unwrap_or_else(|arc| (*arc).clone());
                let updated = inner.schedule_flush()?;
                this.backend = PosteriorBackend::Disk {
                    work_dir,
                    store: Arc::new(updated),
                };
                Ok(this)
            }
            PosteriorBackend::Empirical { .. } => Ok(self),
        }
    }

    pub fn wait_flush(self) -> Result<Self, ENNError> {
        match self.backend {
            PosteriorBackend::Enn(ref s) => {
                s.wait_flush()?;
                Ok(self)
            }
            PosteriorBackend::External(ref s) => {
                s.wait_flush()?;
                Ok(self)
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { work_dir, store } => {
                let mut this = Self {
                    backend: PosteriorBackend::Empirical {
                        x_log: ImLog::empty(),
                        y_log: ImLog::empty(),
                    },
                    ..self
                };
                let inner = Arc::try_unwrap(store).unwrap_or_else(|arc| (*arc).clone());
                let updated = inner.wait_flush()?;
                this.backend = PosteriorBackend::Disk {
                    work_dir,
                    store: Arc::new(updated),
                };
                Ok(this)
            }
            PosteriorBackend::Empirical { .. } => Ok(self),
        }
    }

    pub fn release_pages(self) -> Result<Self, ENNError> {
        match self.backend {
            PosteriorBackend::Enn(ref s) => {
                s.release_pages()?;
                Ok(self)
            }
            PosteriorBackend::External(ref s) => {
                s.release_pages()?;
                Ok(self)
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { work_dir, store } => {
                let mut this = Self {
                    backend: PosteriorBackend::Empirical {
                        x_log: ImLog::empty(),
                        y_log: ImLog::empty(),
                    },
                    ..self
                };
                let inner = Arc::try_unwrap(store).unwrap_or_else(|arc| (*arc).clone());
                let updated = inner.release_pages()?;
                this.backend = PosteriorBackend::Disk {
                    work_dir,
                    store: Arc::new(updated),
                };
                Ok(this)
            }
            PosteriorBackend::Empirical { .. } => Ok(self),
        }
    }

    pub fn try_clone(&self) -> Result<Self, ENNError> {
        Ok(self.clone())
    }

    pub fn fork(&self) -> Result<Self, ENNError> {
        Ok(self.clone())
    }

    pub(crate) fn hash_state(&self, buf: &mut Vec<u8>) {
        let hash_rows = |buf: &mut Vec<u8>| {
            let n = self.obs_count();
            buf.extend_from_slice(&n.to_le_bytes());
            for i in 0..n {
                if let Ok(x_row) = self.x_slice(i) {
                    for &v in x_row.iter() {
                        buf.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                }
                if let Ok(y_row) = self.y_slice(i) {
                    for &v in y_row.iter() {
                        buf.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                }
            }
        };
        buf.push(match self.yvar_mode {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        });
        match &self.backend {
            PosteriorBackend::Enn(s) => {
                buf.push(2);
                let before = buf.len();
                <ENNSurrogate as Surrogate>::hash_surrogate(s.as_ref(), buf);
                if buf.len() == before {
                    hash_rows(buf);
                }
            }
            PosteriorBackend::External(s) => {
                buf.push(2);
                let before = buf.len();
                s.hash_surrogate(buf);
                if buf.len() == before {
                    hash_rows(buf);
                }
            }
            PosteriorBackend::Empirical { .. } => {
                buf.push(0);
                hash_rows(buf);
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { .. } => {
                buf.push(1);
                hash_rows(buf);
            }
        }
    }
}
