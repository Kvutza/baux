//! Index implementations behind [`crate::index::ENNIndex`].

#[cfg(all(target_os = "macos", feature = "metal"))]
mod auto;
pub(crate) mod driver;
pub(crate) mod exact_backend;

#[cfg(any(feature = "usearch", feature = "usearch-native"))]
mod usearch_backend;

#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
pub(crate) mod cuda_index;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
mod cuda_ops;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub(crate) mod metal_index;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod metal_plan;

use ndarray::{Array2, ArrayView2};

use crate::capability::Backend;
use crate::device::Device;
use crate::error::IndexError;

#[cfg(all(target_os = "macos", feature = "metal"))]
pub(crate) use auto::AutoIndex;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
pub(crate) use driver::{CudaParam, KnnBatch, KnnPosterior};
pub use driver::{IndexDriver, IndexKind, KnnPlan, KnnProfile, disk_driver};
pub(crate) use exact_backend::ExactBackend;
#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
    target_arch = "wasm32",
    test
))]
pub(crate) use exact_backend::flatten_f32;

pub type IndexPlan = KnnPlan;
pub type IndexProfile = KnnProfile;

impl Backend {
    /// Exercise the native neighbor implementation. This can initialize a GPU
    /// runtime and compile kernels, so capability inspection does not call it
    /// unless the caller explicitly requests a runtime probe.
    pub fn probe(self) -> Result<(), String> {
        if !self.compiled() {
            return Err(format!(
                "{} backend was not compiled into this library",
                self.name()
            ));
        }
        let driver = match self {
            Self::Cpu => IndexDriver::Exact,
            Self::Cuda => IndexDriver::Cuda,
            Self::Metal => IndexDriver::Metal,
            Self::OpenCl => IndexDriver::OpenCl,
            Self::WebGpu => IndexDriver::WebGpu,
        };
        let rows = ndarray::array![[0.0]];
        let index = KnnIndex::new(&rows.view(), driver).map_err(|error| error.to_string())?;
        let (distance, indices) = index
            .search(&rows.view(), 1)
            .map_err(|error| error.to_string())?;
        if distance[[0, 0]] != 0.0 || indices[[0, 0]] != 0 {
            return Err(format!(
                "{} neighbor probe returned an incorrect result",
                self.name()
            ));
        }
        Ok(())
    }
}

impl Device {
    pub fn probe(self) -> Result<(), String> {
        self.backend().probe()
    }
}

/// Unstable low-level KNN surface for accelerator parity and performance work.
pub struct KnnIndex(KnnBackend);

impl KnnIndex {
    /// Builds an index using the measured execution plan.
    pub fn new(train: &ArrayView2<f64>, driver: IndexDriver) -> Result<Self, IndexError> {
        Ok(Self(KnnBackend::new(train.ncols(), driver, train)?))
    }

    /// Builds an index with a requested execution plan.
    pub fn with_plan(
        train: &ArrayView2<f64>,
        driver: IndexDriver,
        plan: KnnPlan,
    ) -> Result<Self, IndexError> {
        Ok(Self(KnnBackend::new_plan(
            train.ncols(),
            driver,
            train,
            plan,
        )?))
    }

    /// Returns the number of indexed rows.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` when the index holds no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Finds the `k` exact nearest neighbors for each query row.
    pub fn search(
        &self,
        queries: &ArrayView2<f64>,
        k: usize,
    ) -> Result<(Array2<f64>, Array2<i64>), IndexError> {
        self.0.search(queries, k, k)
    }

    /// Returns the execution plan selected by the last search.
    pub fn plan(&self) -> &'static str {
        self.0.plan()
    }

    /// Returns device-stage timings from the latest accelerated search.
    pub fn profile(&self) -> Option<KnnProfile> {
        self.0.profile()
    }

    /// Returns the backend-owned memory footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.0.memory_bytes()
    }
}

#[cfg(any(feature = "usearch", feature = "usearch-native"))]
use usearch_backend::USearchBackend;

#[cfg(target_arch = "wasm32")]
use crate::webgpu::WebGpuIndex;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
use cuda_index::CudaIndex;
#[cfg(all(target_os = "macos", feature = "metal"))]
use metal_index::MetalIndex;
#[cfg(target_arch = "wasm32")]
use std::sync::{Arc, Mutex};

/// In-memory exact and accelerator-backed index implementations.
#[derive(Clone)]
pub(crate) enum KnnBackend {
    Exact(ExactBackend),
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Auto(AutoIndex),
    #[cfg(any(feature = "usearch", feature = "usearch-native"))]
    USearch(USearchBackend),
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Metal(MetalIndex),
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    Cuda(CudaIndex),
    #[cfg(target_arch = "wasm32")]
    WebGpu(Arc<Mutex<WebGpuIndex>>),
}

impl KnnBackend {
    pub(crate) fn exact_log(num_dim: usize, rows: crate::scratch::ImLog) -> Self {
        Self::Exact(ExactBackend::from_log(num_dim, rows))
    }

    pub(crate) fn is_shared(&self) -> bool {
        matches!(self, Self::Exact(inner) if inner.unscaled)
    }

    pub(crate) fn with_log(self, rows: crate::scratch::ImLog) -> Self {
        match self {
            Self::Exact(inner) => Self::Exact(inner.with_log(rows)),
            #[allow(unreachable_patterns)]
            other => other,
        }
    }

    pub(crate) fn search_unscaled(
        &self,
        queries: &ArrayView2<f64>,
        x_scale: Option<&[f64]>,
        k_eff: usize,
        search_k: usize,
    ) -> Result<(Array2<f64>, Array2<i64>), IndexError> {
        match self {
            Self::Exact(inner) => inner.search_scaled(queries, x_scale, k_eff, search_k),
            #[allow(unreachable_patterns)]
            _ => Err(IndexError::InvalidParameter(
                "unscaled search requires ExactBackend".to_string(),
            )),
        }
    }

    pub(crate) fn new(
        num_dim: usize,
        driver: IndexDriver,
        train_scaled: &ArrayView2<f64>,
    ) -> Result<Self, IndexError> {
        Self::new_plan(num_dim, driver, train_scaled, KnnPlan::Measured)
    }

    fn new_plan(
        num_dim: usize,
        driver: IndexDriver,
        train_scaled: &ArrayView2<f64>,
        plan: KnnPlan,
    ) -> Result<Self, IndexError> {
        if plan != KnnPlan::Measured && driver != IndexDriver::Metal {
            return Err(IndexError::InvalidParameter(
                "explicit KNN plans require the Metal driver".to_string(),
            ));
        }
        match driver {
            IndexDriver::Exact => Ok(Self::Exact(ExactBackend::new(num_dim, train_scaled)?)),
            IndexDriver::Auto => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                {
                    Ok(Self::Auto(AutoIndex::new(num_dim, train_scaled)?))
                }
                #[cfg(not(all(target_os = "macos", feature = "metal")))]
                {
                    Ok(Self::Exact(ExactBackend::new(num_dim, train_scaled)?))
                }
            }
            IndexDriver::USearch => {
                #[cfg(any(feature = "usearch", feature = "usearch-native"))]
                {
                    Ok(Self::USearch(USearchBackend::new(num_dim, train_scaled)?))
                }
                #[cfg(not(any(feature = "usearch", feature = "usearch-native")))]
                {
                    Err(IndexError::InvalidParameter(
                        "USearch index is unavailable; build with the usearch or usearch-native \
                         feature"
                            .to_string(),
                    ))
                }
            }
            IndexDriver::Metal => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                {
                    Ok(Self::Metal(MetalIndex::new_plan(
                        num_dim,
                        train_scaled,
                        plan,
                    )?))
                }
                #[cfg(not(all(target_os = "macos", feature = "metal")))]
                {
                    Err(IndexError::InvalidParameter(
                        "Metal index is unavailable; build on macOS with the metal feature"
                            .to_string(),
                    ))
                }
            }
            IndexDriver::OpenCl => Err(IndexError::InvalidParameter(
                "OpenCL index is unsupported".to_string(),
            )),
            IndexDriver::WebGpu => {
                #[cfg(target_arch = "wasm32")]
                {
                    Ok(Self::WebGpu(Arc::new(Mutex::new(WebGpuIndex::new(
                        num_dim,
                        train_scaled,
                    )?))))
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    Err(IndexError::InvalidParameter(
                        "WebGPU index is unavailable; target wasm32 with active webgpu bridge"
                            .to_string(),
                    ))
                }
            }
            IndexDriver::Cuda | IndexDriver::Cuvs | IndexDriver::CuvsCagra => {
                Self::new_cuda(num_dim, driver, train_scaled)
            }
            IndexDriver::BpAnnDisk => Err(IndexError::InvalidParameter(
                "IndexDriver::BpAnnDisk is disk-only; use DiskBpannEnnBackend".to_string(),
            )),
        }
    }

    fn new_cuda(
        num_dim: usize,
        driver: IndexDriver,
        train_scaled: &ArrayView2<f64>,
    ) -> Result<Self, IndexError> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
        {
            let index = match driver {
                IndexDriver::Cuda => CudaIndex::new(num_dim, train_scaled)?,
                IndexDriver::Cuvs => CudaIndex::new_mode(
                    num_dim,
                    train_scaled,
                    baux_cuda::CudaKnnMode::CuvsBruteForce,
                )?,
                IndexDriver::CuvsCagra => {
                    CudaIndex::new_mode(num_dim, train_scaled, baux_cuda::CudaKnnMode::CuvsCagra)?
                }
                _ => unreachable!(),
            };
            Ok(Self::Cuda(index))
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64", feature = "cuda")))]
        {
            let _ = (num_dim, driver, train_scaled);
            Err(IndexError::InvalidParameter(
                "CUDA/cuVS index is unavailable; build on Linux x86_64 with the cuda feature"
                    .to_string(),
            ))
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Exact(inner) => inner.len(),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Auto(inner) => inner.len(),
            #[cfg(any(feature = "usearch", feature = "usearch-native"))]
            Self::USearch(inner) => inner.len(),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(inner) => inner.len(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda(inner) => inner.len(),
            #[cfg(target_arch = "wasm32")]
            Self::WebGpu(inner) => inner.lock().map_or(0, |g| g.len()),
        }
    }

    fn plan(&self) -> &'static str {
        match self {
            Self::Exact(_) => "exact",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Auto(_) => "auto",
            #[cfg(any(feature = "usearch", feature = "usearch-native"))]
            Self::USearch(_) => "usearch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(inner) => inner.plan(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda(inner) => inner.profile().map_or("cuda", |profile| profile.plan),
            #[cfg(target_arch = "wasm32")]
            Self::WebGpu(_) => "webgpu",
        }
    }

    pub(crate) fn profile(&self) -> Option<KnnProfile> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Auto(inner) => inner
                .gpu
                .read()
                .ok()
                .and_then(|g| g.as_ref().and_then(MetalIndex::profile)),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(inner) => inner.profile(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda(inner) => inner.profile(),
            _ => None,
        }
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Exact(inner) => inner.memory_bytes(),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Auto(inner) => inner.memory_bytes(),
            #[cfg(any(feature = "usearch", feature = "usearch-native"))]
            Self::USearch(inner) => inner.memory_bytes(),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(inner) => inner.memory_bytes(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda(inner) => inner.memory_bytes(),
            #[cfg(target_arch = "wasm32")]
            Self::WebGpu(inner) => inner.lock().map_or(0, |g| g.memory_bytes()),
        }
    }

    pub(crate) fn rebuild(self, train_scaled: &ArrayView2<f64>) -> Result<Self, IndexError> {
        match self {
            Self::Exact(inner) => Ok(Self::Exact(inner.rebuild(train_scaled)?)),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Auto(inner) => Ok(Self::Auto(inner.rebuild(train_scaled)?)),
            #[cfg(any(feature = "usearch", feature = "usearch-native"))]
            Self::USearch(inner) => Ok(Self::USearch(inner.rebuild(train_scaled)?)),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(inner) => Ok(Self::Metal(inner.rebuild(train_scaled)?)),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda(inner) => Ok(Self::Cuda(inner.rebuild(train_scaled)?)),
            #[cfg(target_arch = "wasm32")]
            Self::WebGpu(inner) => {
                inner
                    .lock()
                    .map_err(|_| {
                        IndexError::InvalidParameter("WebGPU index lock poisoned".to_string())
                    })?
                    .rebuild(train_scaled)?;
                Ok(Self::WebGpu(inner))
            }
        }
    }

    pub(crate) fn add(
        self,
        rows_scaled: &ArrayView2<f64>,
        start_key: u64,
    ) -> Result<Self, IndexError> {
        match self {
            Self::Exact(inner) => Ok(Self::Exact(inner.add(rows_scaled, start_key)?)),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Auto(inner) => Ok(Self::Auto(inner.add(rows_scaled, start_key)?)),
            #[cfg(any(feature = "usearch", feature = "usearch-native"))]
            Self::USearch(inner) => Ok(Self::USearch(inner.add(rows_scaled, start_key)?)),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(inner) => Ok(Self::Metal(inner.add(rows_scaled, start_key)?)),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda(inner) => Ok(Self::Cuda(inner.add(rows_scaled, start_key)?)),
            #[cfg(target_arch = "wasm32")]
            Self::WebGpu(inner) => {
                inner
                    .lock()
                    .map_err(|_| {
                        IndexError::InvalidParameter("WebGPU index lock poisoned".to_string())
                    })?
                    .add(rows_scaled, start_key)?;
                Ok(Self::WebGpu(inner))
            }
        }
    }

    pub(crate) fn search(
        &self,
        queries_scaled: &ArrayView2<f64>,
        k_eff: usize,
        search_k: usize,
    ) -> Result<(Array2<f64>, Array2<i64>), IndexError> {
        match self {
            Self::Exact(inner) => inner.search(queries_scaled, k_eff, search_k),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Auto(inner) => inner.search(queries_scaled, k_eff, search_k),
            #[cfg(any(feature = "usearch", feature = "usearch-native"))]
            Self::USearch(inner) => inner.search(queries_scaled, k_eff, search_k),
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(inner) => inner.search(queries_scaled, k_eff, search_k),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda(inner) => inner.search(queries_scaled, k_eff, search_k),
            #[cfg(target_arch = "wasm32")]
            Self::WebGpu(inner) => inner
                .lock()
                .map_err(|_| {
                    IndexError::InvalidParameter("WebGPU index lock poisoned".to_string())
                })?
                .search(queries_scaled, k_eff, search_k),
        }
    }
}

#[cfg(test)]
mod tests;
