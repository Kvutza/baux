//! State inspection, sharing, and digest methods for `UnifiedEngine`.

use ndarray::Array1;

use crate::error::ENNError;
use crate::optimizer::{BayesOptimizer, EvaluationId, fold_digest};

use super::UnifiedEngine;
#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
use super::codec::fold_tag;

impl UnifiedEngine {
    /// Name of the active execution device (`"cpu"`, `"disk"`, `"metal"`, or
    /// `"cuda"`).
    pub fn device_name(&self) -> &'static str {
        match self {
            Self::Cpu(opt) => {
                if opt.posterior.is_disk() {
                    "disk"
                } else {
                    "cpu"
                }
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { .. } => "metal",
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { .. } => "cuda",
        }
    }

    /// Borrow the underlying [`BayesOptimizer`] when backed by `Cpu` or `Disk`.
    #[inline]
    pub fn as_cpu(&self) -> Option<&BayesOptimizer> {
        match self {
            Self::Cpu(opt) => Some(opt),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Fork an isolated optimizer branch in $O(1)$ via `Arc` sharing.
    pub fn fork(&self) -> Result<Self, ENNError> {
        match self {
            Self::Cpu(opt) => Ok(Self::Cpu(opt.fork()?)),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, ticket_tag } => Ok(Self::Metal {
                inner: inner.fork()?,
                ticket_tag: *ticket_tag,
            }),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, ticket_tag } => Ok(Self::Cuda {
                inner: inner.clone(),
                ticket_tag: *ticket_tag,
            }),
        }
    }

    /// True when `self` and `other` share identical `Arc`-backed storage.
    pub fn shares_storage(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Cpu(a), Self::Cpu(b)) => a.shares_storage(b),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            (Self::Metal { inner: a, .. }, Self::Metal { inner: b, .. }) => a.shares_storage(b),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            (Self::Cuda { inner: a, .. }, Self::Cuda { inner: b, .. }) => a.shares_storage(b),
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// True when `self` and `other` share all sealed `ImLog` observation slabs.
    pub fn shares_slabs(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Cpu(a), Self::Cpu(b)) => a.shares_slabs(b),
            #[allow(unreachable_patterns)]
            _ => self.shares_storage(other),
        }
    }

    /// Share `donor`'s fitted CPU `PosteriorStore` and `IncumbentLedger` in
    /// $O(1)$.
    pub fn adopt_posterior(&self, donor: &Self) -> Result<Self, ENNError> {
        match (self, donor) {
            (Self::Cpu(a), Self::Cpu(b)) => Ok(Self::Cpu(a.adopt_posterior(b)?)),
            #[allow(unreachable_patterns)]
            _ => Err(ENNError::InvalidParameter(
                "adopt_posterior requires CPU optimizers".into(),
            )),
        }
    }

    /// Content-addressed BLAKE3 digest of canonical optimizer state.
    pub fn digest(&self) -> [u8; 32] {
        match self {
            Self::Cpu(opt) => opt.digest(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, ticket_tag } => fold_tag(inner.digest(), *ticket_tag),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, ticket_tag } => fold_tag(inner.digest(), *ticket_tag),
        }
    }

    /// Lowercase hexadecimal BLAKE3 digest of canonical optimizer state.
    pub fn digest_hex(&self) -> String {
        self.digest().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Lowercase hexadecimal BLAKE3 digest folding host cursor state.
    pub fn digest_host(&self, seed: u64, epoch: u64, identified: bool) -> String {
        fold_digest(&self.digest(), seed, epoch, identified)
    }

    /// Current incumbent point in natural domain coordinates.
    pub fn best_x(&self) -> Option<Array1<f64>> {
        self.incumbent_x()
    }

    /// Current incumbent point in natural domain coordinates.
    pub fn incumbent_x(&self) -> Option<Array1<f64>> {
        match self {
            Self::Cpu(opt) => opt.incumbent_x(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.incumbent_x(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.incumbent_x(),
        }
    }

    /// Current incumbent point in unit `[0, 1]^D` coordinates.
    pub fn unit_incumbent(&self) -> Option<Array1<f64>> {
        match self {
            Self::Cpu(opt) => opt.unit_incumbent().cloned(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.unit_incumbent(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.unit_incumbent(),
        }
    }

    /// Current primary incumbent objective value in canonical maximization
    /// units.
    pub fn best_y(&self) -> Option<f64> {
        match self {
            Self::Cpu(opt) => opt.y_scalar().and_then(|y| y.first().copied()),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.best_y(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.best_y(),
        }
    }

    /// Number of retained observations across the optimizer.
    #[inline]
    pub fn num_obs(&self) -> usize {
        self.obs_count()
    }

    /// Number of retained observations across the optimizer.
    pub fn obs_count(&self) -> usize {
        match self {
            Self::Cpu(opt) => opt.obs_count(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.obs_count(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.obs_count(),
        }
    }

    /// Number of configured trust-region slots.
    pub fn num_regions(&self) -> usize {
        match self {
            Self::Cpu(opt) => opt.num_regions(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.num_regions(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.num_regions(),
        }
    }

    /// Current trust-region length.
    pub fn tr_length(&self) -> f64 {
        match self {
            Self::Cpu(opt) => opt.tr_length(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.tr_length(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.tr_length(),
        }
    }

    /// Warm-up `(completed, budget)` progress when in the initialization phase.
    pub fn init_progress(&self) -> Option<(usize, usize)> {
        match self {
            Self::Cpu(opt) => opt.init_progress(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.init_progress(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.init_progress(),
        }
    }

    /// Outstanding multi-region evaluation identities in ask order.
    pub fn pending_ids(&self) -> Option<Vec<EvaluationId>> {
        match self {
            Self::Cpu(opt) => opt.pending_ids(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.pending_ids(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.pending_ids(),
        }
    }

    /// Whether this optimizer fits a surrogate model.
    pub fn has_surrogate(&self) -> bool {
        match self {
            Self::Cpu(opt) => opt.has_surrogate(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.has_surrogate(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.has_surrogate(),
        }
    }
}
