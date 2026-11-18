//! Unified cross-backend optimizer engine (`Cpu`, `Disk`, `Metal`, `Cuda`) and
//! [`OptBackend`] trait markers for [`crate::typestate::TypedOptimizer`].

use ndarray::{Array1, Array2, ArrayView2};

use crate::config::{ObjectivePolicy, OptimizerConfig, OptimizerSpec};
use crate::coordinate::DomainFrame;
use crate::error::ENNError;
use crate::hash::Key;
use crate::optimizer::{BayesOptimizer, Strategy, Telemetry};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use crate::resident_metal::MetalEngine;

pub(crate) mod codec;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
mod cuda;
mod device;
mod query;
mod step;
mod wire;

pub use codec::encode_half;
pub use device::{AnyBackend, CpuBackend, CudaBackend, MetalBackend, OptBackend};

/// Unified cross-backend optimizer engine with $O(1)$ `Arc` sharing across CPU
/// `ImLog`, Metal `Arc<MTLBuffer>`, and CUDA snapshots.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum UnifiedEngine {
    Cpu(BayesOptimizer),
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    Metal {
        inner: MetalEngine,
        ticket_tag: Option<[u8; 32]>,
    },
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    Cuda {
        inner: cuda::CudaEngine,
        ticket_tag: Option<[u8; 32]>,
    },
}

const _: fn() = || {
    fn assert_sync<T: Send + Sync>() {}
    assert_sync::<UnifiedEngine>();
};

impl UnifiedEngine {
    /// Wrap an existing CPU or Disk [`BayesOptimizer`] in [`UnifiedEngine`].
    #[inline]
    pub fn from_cpu(opt: BayesOptimizer) -> Self {
        Self::Cpu(opt)
    }

    /// Construct a [`UnifiedEngine`] on `backend` from `(bounds, config,
    /// strategy, key)`.
    pub fn new_strategy(
        bounds: Array2<f64>,
        config: OptimizerConfig,
        strategy: Strategy,
        backend: AnyBackend,
        key: Key,
    ) -> Result<Self, ENNError> {
        backend.build_engine(DomainFrame::new(bounds)?, config, strategy, key)
    }

    /// Construct a [`UnifiedEngine`] on `backend` from a model [`DomainFrame`],
    /// customized [`OptimizerConfig`], closed [`OptimizerSpec`], and optional
    /// multi-objective [`ObjectivePolicy`].
    pub fn from_domain(
        domain: DomainFrame,
        config: OptimizerConfig,
        spec: &OptimizerSpec,
        policy: Option<ObjectivePolicy>,
        num_init: usize,
        backend: AnyBackend,
        key: Key,
    ) -> Result<Self, ENNError> {
        backend.from_spec(domain, config, spec, policy, num_init, key)
    }

    /// Construct a [`UnifiedEngine`] directly from `bounds` and a closed
    /// [`OptimizerSpec`].
    pub fn from_spec(
        bounds: Array2<f64>,
        spec: &OptimizerSpec,
        num_init: usize,
        backend: AnyBackend,
        key: Key,
    ) -> Result<Self, ENNError> {
        let config = OptimizerConfig::from_spec(spec)?;
        Self::from_domain(
            DomainFrame::new(bounds)?,
            config,
            spec,
            None,
            num_init,
            backend,
            key,
        )
    }

    /// Validate that `spec` is supported on the resident Apple Silicon Metal
    /// backend.
    pub fn check_metal(spec: &OptimizerSpec) -> Result<(), ENNError> {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            crate::resident_metal::engine::check_spec(spec)
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        {
            let _ = spec;
            Err(ENNError::InvalidParameter(
                "resident-metal backend requires macOS with the metal feature enabled".into(),
            ))
        }
    }

    /// Non-fatal ingestion warning/failure message, if any.
    pub fn ingestion_failure(&self) -> Option<&str> {
        match self {
            Self::Cpu(opt) => opt.ingestion_failure(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.ingestion_failure(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { .. } => None,
        }
    }

    /// Timing telemetry for the latest ask/tell round.
    pub fn telemetry(&self) -> &Telemetry {
        match self {
            Self::Cpu(opt) => opt.telemetry(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.telemetry(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.telemetry(),
        }
    }

    /// Observed parameter matrix in natural domain coordinates.
    pub fn x_obs(&self) -> Option<Array2<f64>> {
        match self {
            Self::Cpu(opt) => opt.x_obs(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.x_obs(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.x_obs(),
        }
    }

    /// Observed objective matrix.
    pub fn y_obs(&self) -> Option<Array2<f64>> {
        match self {
            Self::Cpu(opt) => opt.y_obs(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.y_obs(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.y_obs(),
        }
    }

    /// Learned surrogate lengthscales, if any.
    pub fn lengthscales(&self) -> Option<Array1<f64>> {
        match self {
            Self::Cpu(opt) => opt.lengthscales(),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Domain bounds `(D, 2)`.
    pub fn bounds(&self) -> &Array2<f64> {
        match self {
            Self::Cpu(opt) => opt.bounds(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.bounds(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.bounds(),
        }
    }

    /// Parameter space dimensionality `D`.
    pub fn num_dim(&self) -> usize {
        match self {
            Self::Cpu(opt) => opt.num_dim(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.num_dim(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.num_dim(),
        }
    }

    /// Posterior mean at `x` in natural domain coordinates.
    pub fn posterior_mu(&self, x: &ArrayView2<f64>) -> Result<Array2<f64>, ENNError> {
        match self {
            Self::Cpu(opt) => opt.posterior_mu(x),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.posterior_mu(x),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.posterior_mu(x),
        }
    }
}
