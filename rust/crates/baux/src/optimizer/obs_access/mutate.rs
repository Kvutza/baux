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

    fn append_other(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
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
            PosteriorBackend::External(ext) => {
                let boxed = match Arc::try_unwrap(ext) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                let (updated, rng) = boxed.with_append(x, y, yvar, rng)?;
                self.backend = PosteriorBackend::External(Arc::new(updated));
                Ok((self, rng))
            }
            PosteriorBackend::Enn(_) | PosteriorBackend::Krig(_) | PosteriorBackend::Coreset(_) => {
                unreachable!("handled in place")
            }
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
        match &mut self.backend {
            PosteriorBackend::Enn(enn) => {
                let rng = Arc::make_mut(enn).append_mut(x, y, yvar, rng)?;
                Ok((self, rng))
            }
            PosteriorBackend::Krig(krig) => {
                Arc::make_mut(krig).append_mut(x, y)?;
                Ok((self, rng))
            }
            PosteriorBackend::Coreset(coreset) => {
                Arc::make_mut(coreset).append_mut(x, y)?;
                Ok((self, rng))
            }
            _ => self.append_other(x, y, yvar, rng),
        }
    }

    pub(crate) fn fit_views(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Option<f64>, Prng), ENNError> {
        let ncols = y.ncols();
        if let Some(nm) = self.surrogate().and_then(|s| s.fitted_metrics())
            && nm != ncols
        {
            return Err(ENNError::InvalidParameter(format!(
                "y has {ncols} metric columns but the fitted model has {nm}; changing output \
                 width is unsupported"
            )));
        }
        match &mut self.backend {
            PosteriorBackend::Enn(enn) => {
                let rng = Arc::make_mut(enn).append_mut(x, y, yvar, rng)?;
                Ok((self, Some(0.0), rng))
            }
            PosteriorBackend::Krig(krig) => {
                Arc::make_mut(krig).append_mut(x, y)?;
                Ok((self, Some(0.0), rng))
            }
            PosteriorBackend::Coreset(coreset) => {
                Arc::make_mut(coreset).append_mut(x, y)?;
                Ok((self, Some(0.0), rng))
            }
            PosteriorBackend::External(_) => {
                let PosteriorBackend::External(ext) = self.backend else {
                    unreachable!()
                };
                let boxed = match Arc::try_unwrap(ext) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                let (updated, rng) = boxed.with_append(x, y, yvar, rng)?;
                self.backend = PosteriorBackend::External(Arc::new(updated));
                Ok((self, Some(0.0), rng))
            }
            _ => Ok((self, None, rng)),
        }
    }

    pub fn fit_delta(
        self,
        delta: &ObservationDelta,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Option<f64>, Prng), ENNError> {
        self.fit_views(&delta.x_view(), &delta.y_view(), yvar, rng)
    }

    fn clear_other(mut self) -> Result<Self, ENNError> {
        match self.backend {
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
            PosteriorBackend::Enn(_) | PosteriorBackend::Krig(_) | PosteriorBackend::Coreset(_) => {
                unreachable!("handled in place")
            }
        }
    }

    pub fn clear(mut self) -> Result<Self, ENNError> {
        match &mut self.backend {
            PosteriorBackend::Enn(enn) => {
                Arc::make_mut(enn).clear_mut()?;
                Ok(self)
            }
            PosteriorBackend::Krig(krig) => {
                Arc::make_mut(krig).clear_mut();
                Ok(self)
            }
            PosteriorBackend::Coreset(coreset) => {
                Arc::make_mut(coreset).clear_mut();
                Ok(self)
            }
            _ => self.clear_other(),
        }
    }

    fn thaw_other(mut self, bytes: &[u8], pos: &mut usize) -> Result<Self, ENNError> {
        match self.backend {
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
            PosteriorBackend::Enn(_) | PosteriorBackend::Krig(_) | PosteriorBackend::Coreset(_) => {
                unreachable!("handled in place")
            }
        }
    }

    pub fn thaw(mut self, bytes: &[u8], pos: &mut usize) -> Result<Self, ENNError> {
        match &mut self.backend {
            PosteriorBackend::Enn(enn) => {
                Arc::make_mut(enn).thaw_mut(bytes, pos)?;
                Ok(self)
            }
            PosteriorBackend::Krig(krig) => {
                Arc::make_mut(krig).thaw_mut(bytes, pos)?;
                Ok(self)
            }
            PosteriorBackend::Coreset(coreset) => {
                Arc::make_mut(coreset).thaw_mut(bytes, pos)?;
                Ok(self)
            }
            _ => self.thaw_other(bytes, pos),
        }
    }

    pub fn schedule_flush(self) -> Result<Self, ENNError> {
        match self.backend {
            PosteriorBackend::Enn(ref s) => {
                s.schedule_flush()?;
                Ok(self)
            }
            PosteriorBackend::Krig(_) | PosteriorBackend::Coreset(_) => Ok(self),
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
            PosteriorBackend::Krig(_) | PosteriorBackend::Coreset(_) => Ok(self),
            PosteriorBackend::External(ref s) => {
                s.wait_flush()?;
                Ok(self)
            }
            #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
            PosteriorBackend::Disk { work_dir, store } => {
                if !store.flush_pending() {
                    return Ok(Self {
                        backend: PosteriorBackend::Disk { work_dir, store },
                        ..self
                    });
                }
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
            PosteriorBackend::Krig(_) | PosteriorBackend::Coreset(_) => Ok(self),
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
            PosteriorBackend::Krig(s) => {
                buf.push(2);
                let before = buf.len();
                s.hash_surrogate(buf);
                if buf.len() == before {
                    hash_rows(buf);
                }
            }
            PosteriorBackend::Coreset(s) => {
                buf.push(2);
                let before = buf.len();
                s.hash_surrogate(buf);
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
