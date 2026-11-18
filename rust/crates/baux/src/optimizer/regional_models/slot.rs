//! Per-slot surrogate ownership and local observation history for
//! `RegionalModels`.

use std::sync::Arc;

use ndarray::ArrayView2;

use crate::error::ENNError;
use crate::hash::Prng;
use crate::scratch::ImLog;
use crate::surrogate::{BoxedSurrogate, ENNSurrogate, Surrogate};

/// Shared generation token for one `(slot, generation)` on-disk store.
///
/// Functional transitions (`warmup`, `route`) clone the underlying
/// `ENNSurrogate` into a new `Arc` while reusing the same generation directory;
/// keeping a generation-scoped token ensures dropping an older snapshot never
/// removes a store still referenced by a newer state, while restarting or
/// dropping the final reference cleans up the directory deterministically.
#[derive(Clone)]
pub(super) struct DiskLease(Arc<()>);

impl DiskLease {
    pub(super) fn new() -> Self {
        Self(Arc::new(()))
    }

    pub(super) fn is_unique(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }
}

#[derive(Clone)]
pub(super) enum RegionalSlot {
    Enn {
        surrogate: Arc<ENNSurrogate>,
        lease: Option<DiskLease>,
    },
    External(Arc<BoxedSurrogate>),
}

impl RegionalSlot {
    pub(super) fn enn(surrogate: ENNSurrogate, lease: Option<DiskLease>) -> Self {
        Self::Enn {
            surrogate: Arc::new(surrogate),
            lease,
        }
    }

    pub(super) fn last_lease(&self) -> bool {
        match self {
            Self::Enn { lease: Some(l), .. } => l.is_unique(),
            Self::Enn { lease: None, .. } => false,
            Self::External(s) => Arc::strong_count(s) == 1,
        }
    }

    pub(super) fn observation_count(&self) -> Option<usize> {
        match self {
            Self::Enn { surrogate: s, .. } => s.observation_count(),
            Self::External(s) => s.observation_count(),
        }
    }

    pub(super) fn as_surrogate(&self) -> &(dyn Surrogate + Send + Sync) {
        match self {
            Self::Enn { surrogate: s, .. } => s.as_ref(),
            Self::External(s) => s.as_ref().as_ref(),
        }
    }

    pub(super) fn as_enn(&self) -> Option<&ENNSurrogate> {
        match self {
            Self::Enn { surrogate: s, .. } => Some(s.as_ref()),
            Self::External(_) => None,
        }
    }

    pub(super) fn with_fit(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        match self {
            Self::Enn {
                surrogate: s,
                lease,
            } => {
                let inner = Arc::try_unwrap(s).unwrap_or_else(|arc| (*arc).clone());
                let (fitted, rng) = inner.fit(x, y, yvar, rng)?;
                Ok((
                    Self::Enn {
                        surrogate: Arc::new(fitted),
                        lease,
                    },
                    rng,
                ))
            }
            Self::External(s) => {
                let boxed = match Arc::try_unwrap(s) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                let (fitted, rng) = boxed.with_fit(x, y, yvar, rng)?;
                Ok((Self::External(Arc::new(fitted)), rng))
            }
        }
    }

    pub(super) fn with_append(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        match self {
            Self::Enn {
                surrogate: s,
                lease,
            } => {
                let inner = Arc::try_unwrap(s).unwrap_or_else(|arc| (*arc).clone());
                let (updated, rng) = inner.append(x, y, yvar, rng)?;
                Ok((
                    Self::Enn {
                        surrogate: Arc::new(updated),
                        lease,
                    },
                    rng,
                ))
            }
            Self::External(s) => {
                let boxed = match Arc::try_unwrap(s) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                let (updated, rng) = boxed.with_append(x, y, yvar, rng)?;
                Ok((Self::External(Arc::new(updated)), rng))
            }
        }
    }

    pub(super) fn cleared(self) -> Result<Self, ENNError> {
        match self {
            Self::Enn {
                surrogate: s,
                lease,
            } => {
                let inner = Arc::try_unwrap(s).unwrap_or_else(|arc| (*arc).clone());
                Ok(Self::Enn {
                    surrogate: Arc::new(inner.cleared()?),
                    lease,
                })
            }
            Self::External(s) => {
                let boxed = match Arc::try_unwrap(s) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                Ok(Self::External(Arc::new(boxed.cleared()?)))
            }
        }
    }

    pub(super) fn with_thawed(self, bytes: &[u8], pos: &mut usize) -> Result<Self, ENNError> {
        match self {
            Self::Enn {
                surrogate: s,
                lease,
            } => {
                let inner = Arc::try_unwrap(s).unwrap_or_else(|arc| (*arc).clone());
                Ok(Self::Enn {
                    surrogate: Arc::new(inner.with_thawed(bytes, pos)?),
                    lease,
                })
            }
            Self::External(s) => {
                let boxed = match Arc::try_unwrap(s) {
                    Ok(b) => b,
                    Err(arc) => arc.clone_box()?,
                };
                Ok(Self::External(Arc::new(boxed.with_thawed(bytes, pos)?)))
            }
        }
    }

    pub(super) fn freeze_surrogate(&self, buf: &mut Vec<u8>) -> Result<(), ENNError> {
        match self {
            Self::Enn { surrogate: s, .. } => {
                <ENNSurrogate as Surrogate>::freeze_surrogate(s.as_ref(), buf)
            }
            Self::External(s) => s.freeze_surrogate(buf),
        }
    }

    pub(super) fn schedule_flush(&self) -> Result<(), ENNError> {
        match self {
            Self::Enn { surrogate: s, .. } => s.schedule_flush(),
            Self::External(s) => s.schedule_flush(),
        }
    }

    pub(super) fn wait_flush(&self) -> Result<(), ENNError> {
        match self {
            Self::Enn { surrogate: s, .. } => s.wait_flush(),
            Self::External(s) => s.wait_flush(),
        }
    }

    pub(super) fn release_pages(&self) -> Result<(), ENNError> {
        match self {
            Self::Enn { surrogate: s, .. } => s.release_pages(),
            Self::External(s) => s.release_pages(),
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct SlotHistory {
    pub(super) x: ImLog,
    pub(super) y: ImLog,
    pub(super) yvar: Option<ImLog>,
}

impl SlotHistory {
    pub(super) fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    pub(super) fn clear(self) -> Self {
        Self::default()
    }

    pub(super) fn append(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<Self, ENNError> {
        if x.nrows() == 0 {
            return Ok(self);
        }
        let prev_rows = self.x.nrows();
        let num_metrics = y.ncols();
        self.x = self.x.push_rows(x)?;
        self.y = self.y.push_rows(y)?;
        self.yvar = match (self.yvar, yvar) {
            (Some(log), Some(yv)) => Some(log.push_rows(yv)?),
            (None, Some(yv)) => {
                if prev_rows == 0 {
                    Some(ImLog::with_cols(num_metrics).push_rows(yv)?)
                } else {
                    None
                }
            }
            (Some(_), None) | (None, None) => None,
        };
        Ok(self)
    }

    pub(super) fn replay(
        &self,
        model: RegionalSlot,
        rng: Prng,
    ) -> Result<(RegionalSlot, Prng), ENNError> {
        if self.x.is_empty() {
            return Ok((model, rng));
        }
        let x = self.x.to_array();
        let y = self.y.to_array();
        let variances = self.yvar.as_ref().map(ImLog::to_array);
        let variance_view = variances.as_ref().map(|v| v.view());
        model.with_fit(&x.view(), &y.view(), variance_view.as_ref(), rng)
    }
}
