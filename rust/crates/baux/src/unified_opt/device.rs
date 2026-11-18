//! Execution device selection (`AnyBackend`) and compile-time `OptBackend`
//! markers (`CpuBackend`, `MetalBackend`, `CudaBackend`).

use std::path::PathBuf;

use crate::config::{ObjectivePolicy, OptimizerConfig, OptimizerSpec};
use crate::coordinate::DomainFrame;
use crate::error::ENNError;
use crate::hash::Key;
use crate::optimizer::{BayesOptimizer, Strategy};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use crate::resident_metal::MetalEngine;

use super::UnifiedEngine;

/// Runtime-selected execution backend for dynamic Python
/// (`baux.init(device=...)`) and CLI runner dispatch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum AnyBackend {
    #[default]
    Cpu,
    Metal,
    Cuda,
    Disk {
        work_dir: PathBuf,
    },
}

impl AnyBackend {
    /// Resolve `"cpu"`, `"metal"`, `"cuda"`, or `"auto"` into an
    /// [`AnyBackend`].
    pub fn parse(device: &str) -> Result<Self, ENNError> {
        match device.trim().to_ascii_lowercase().as_str() {
            "cpu" | "host" | "ram" => Ok(Self::Cpu),
            "metal" => Ok(Self::Metal),
            "cuda" => Ok(Self::Cuda),
            "auto" => Ok(Self::auto()),
            other => Err(ENNError::InvalidParameter(format!(
                "unknown device {other:?}; expected 'cpu', 'metal', 'cuda', or 'auto'"
            ))),
        }
    }

    /// Select the best available compiled accelerator at runtime (`Metal` on
    /// Apple Silicon, `Cuda` on NVIDIA Linux, falling back to `Cpu` when no GPU
    /// runtime is present).
    pub fn auto() -> Self {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            if crate::apple_gpu::Runtime::shared().is_ok() {
                return Self::Metal;
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
        {
            if baux_cuda::device_target().is_ok() {
                return Self::Cuda;
            }
        }
        Self::Cpu
    }

    /// Construct a disk-backed (`DiskBpann`) host backend rooted at `work_dir`.
    pub fn disk(work_dir: impl Into<PathBuf>) -> Self {
        Self::Disk {
            work_dir: work_dir.into(),
        }
    }

    #[inline]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Disk { .. } => "disk",
        }
    }
}

/// Compile-time or runtime backend policy for
/// [`crate::typestate::TypedOptimizer`].
pub trait OptBackend: Clone + Send + Sync + 'static {
    fn backend_kind(&self) -> AnyBackend;

    fn build_engine(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        strategy: Strategy,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError>;

    #[allow(clippy::wrong_self_convention)]
    fn from_spec(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        spec: &OptimizerSpec,
        policy: Option<ObjectivePolicy>,
        num_init: usize,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError>;
}

/// Host CPU (`BayesOptimizer` + `ImLog`) backend marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuBackend;

/// Resident Apple Silicon Metal GPU (`SearchState` / `RegionalSearch` /
/// `ResidentMorbo`) backend marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalBackend;

/// Resident NVIDIA CUDA GPU (`TurboCuda` / `MorboCuda` / `RegionalCuda`)
/// backend marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaBackend;

impl OptBackend for CpuBackend {
    #[inline]
    fn backend_kind(&self) -> AnyBackend {
        AnyBackend::Cpu
    }

    fn build_engine(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        strategy: Strategy,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError> {
        let bounds = domain.bounds().clone();
        let (opt, _) = BayesOptimizer::new_strategy(bounds, config, strategy, key.prng())?;
        Ok(UnifiedEngine::Cpu(opt))
    }

    fn from_spec(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        spec: &OptimizerSpec,
        _policy: Option<ObjectivePolicy>,
        num_init: usize,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError> {
        let (opt, _) = BayesOptimizer::with_domain(domain, config, spec, num_init, key.prng())?;
        Ok(UnifiedEngine::Cpu(opt))
    }
}

impl OptBackend for MetalBackend {
    #[inline]
    fn backend_kind(&self) -> AnyBackend {
        AnyBackend::Metal
    }

    fn build_engine(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        strategy: Strategy,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError> {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let engine = MetalEngine::from_strategy(domain, config, strategy, key)?;
            Ok(UnifiedEngine::Metal {
                inner: engine,
                ticket_tag: None,
            })
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        {
            let _ = (domain, config, strategy, key);
            Err(ENNError::InvalidParameter(
                "Metal backend is unavailable; build on macOS with the metal feature enabled"
                    .into(),
            ))
        }
    }

    fn from_spec(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        spec: &OptimizerSpec,
        policy: Option<ObjectivePolicy>,
        num_init: usize,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError> {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let engine = MetalEngine::from_spec(domain, config, spec, policy, num_init, key)?;
            Ok(UnifiedEngine::Metal {
                inner: engine,
                ticket_tag: None,
            })
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        {
            let _ = (domain, config, spec, policy, num_init, key);
            Err(ENNError::InvalidParameter(
                "Metal backend is unavailable; build on macOS with the metal feature enabled"
                    .into(),
            ))
        }
    }
}

impl OptBackend for CudaBackend {
    #[inline]
    fn backend_kind(&self) -> AnyBackend {
        AnyBackend::Cuda
    }

    fn build_engine(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        strategy: Strategy,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
        {
            let engine = super::cuda::CudaEngine::from_strategy(domain, config, strategy, key)?;
            Ok(UnifiedEngine::Cuda {
                inner: engine,
                ticket_tag: None,
            })
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64", feature = "cuda")))]
        {
            let _ = (domain, config, strategy, key);
            Err(ENNError::InvalidParameter(
                "CUDA backend is unavailable; build on Linux x86_64 with the cuda feature enabled"
                    .into(),
            ))
        }
    }

    fn from_spec(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        spec: &OptimizerSpec,
        _policy: Option<ObjectivePolicy>,
        num_init: usize,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
        {
            let (strategy, _) = spec.strategy(domain.num_dim(), num_init, key.prng())?;
            let engine = super::cuda::CudaEngine::from_strategy(domain, config, strategy, key)?;
            Ok(UnifiedEngine::Cuda {
                inner: engine,
                ticket_tag: None,
            })
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64", feature = "cuda")))]
        {
            let _ = (domain, config, spec, num_init, key);
            Err(ENNError::InvalidParameter(
                "CUDA backend is unavailable; build on Linux x86_64 with the cuda feature enabled"
                    .into(),
            ))
        }
    }
}

impl OptBackend for AnyBackend {
    #[inline]
    fn backend_kind(&self) -> AnyBackend {
        self.clone()
    }

    fn build_engine(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        strategy: Strategy,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError> {
        match self {
            Self::Cpu => CpuBackend.build_engine(domain, config, strategy, key),
            Self::Metal => MetalBackend.build_engine(domain, config, strategy, key),
            Self::Cuda => CudaBackend.build_engine(domain, config, strategy, key),
            Self::Disk { work_dir } => {
                let mut cfg = config;
                match cfg.surrogate {
                    crate::config::SurrogateConfig::ENN(ref mut enn) => {
                        enn.storage = crate::backend::EnnStorage::Disk;
                        enn.index_driver = crate::index::IndexDriver::BpAnnDisk;
                        enn.work_dir = Some(work_dir.clone());
                    }
                    crate::config::SurrogateConfig::Krig(_)
                    | crate::config::SurrogateConfig::SignedCoreset(_)
                    | crate::config::SurrogateConfig::None => {}
                }
                CpuBackend.build_engine(domain, cfg, strategy, key)
            }
        }
    }

    fn from_spec(
        &self,
        domain: DomainFrame,
        config: OptimizerConfig,
        spec: &OptimizerSpec,
        policy: Option<ObjectivePolicy>,
        num_init: usize,
        key: Key,
    ) -> Result<UnifiedEngine, ENNError> {
        match self {
            Self::Cpu => CpuBackend.from_spec(domain, config, spec, policy, num_init, key),
            Self::Metal => MetalBackend.from_spec(domain, config, spec, policy, num_init, key),
            Self::Cuda => CudaBackend.from_spec(domain, config, spec, policy, num_init, key),
            Self::Disk { work_dir } => {
                let (opt, _) = BayesOptimizer::with_disk(
                    domain,
                    config,
                    spec,
                    num_init,
                    work_dir.clone(),
                    key.prng(),
                )?;
                Ok(UnifiedEngine::Cpu(opt))
            }
        }
    }
}
