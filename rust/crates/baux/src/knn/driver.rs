//! Inert neighbor-index driver, kind, plan, and timing descriptors.

use std::time::Duration;

use deser::{Deserialize, Serialize};
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
use ndarray::{Array2, Array3};

use crate::device::Device;

/// Algorithmic structure used for nearest-neighbor lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[deser(rename_all = "snake_case")]
pub enum IndexKind {
    #[default]
    Exact,
    Hnsw,
    Tree,
    Cagra,
    Auto,
}

impl IndexKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Hnsw => "hnsw",
            Self::Tree => "tree",
            Self::Cagra => "cagra",
            Self::Auto => "auto",
        }
    }

    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "exact" | "flat" => Ok(Self::Exact),
            "hnsw" | "usearch" => Ok(Self::Hnsw),
            "tree" | "bpann" | "bpann_disk" | "bp_ann_disk" => Ok(Self::Tree),
            "cagra" | "cuvs_cagra" => Ok(Self::Cagra),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "unknown index kind {other:?}; expected 'exact', 'hnsw', 'tree', 'cagra', or 'auto'"
            )),
        }
    }

    pub const fn resolve(self, device: Device) -> IndexDriver {
        match self {
            Self::Auto => IndexDriver::Auto,
            Self::Hnsw => IndexDriver::USearch,
            Self::Tree => IndexDriver::BpAnnDisk,
            Self::Cagra => IndexDriver::CuvsCagra,
            Self::Exact => match device {
                Device::Metal => IndexDriver::Metal,
                Device::Cuda => IndexDriver::Cuda,
                Device::OpenCl => IndexDriver::OpenCl,
                Device::WebGpu => IndexDriver::WebGpu,
                Device::Cpu => IndexDriver::Exact,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[deser(rename_all = "snake_case")]
pub enum IndexDriver {
    #[default]
    Exact,
    /// Exact CPU/accelerator race calibrated from real query shapes.
    Auto,
    /// USearch HNSW shortlist with deterministic exact-distance reranking.
    #[deser(rename = "usearch")]
    USearch,
    /// B+ANN disk index (`EnnStorage::Disk` + `work_dir`).
    #[deser(rename = "bp_ann_disk")]
    BpAnnDisk,
    /// Apple Metal backend for native quantized-weight paths.
    Metal,
    /// OpenCL backend for native quantized-weight paths.
    #[deser(rename = "opencl")]
    OpenCl,
    /// Browser WebGPU (`wasm32`) exact `f32` backend.
    #[deser(rename = "webgpu")]
    WebGpu,
    /// NVIDIA CUDA exact index implemented with CUDA-Oxide.
    #[deser(rename = "cuda")]
    Cuda,
    /// NVIDIA cuVS exact brute-force index (`libcuvs_c`).
    #[deser(rename = "cuvs")]
    Cuvs,
    /// NVIDIA cuVS CAGRA graph index (`libcuvs_c`).
    #[deser(rename = "cuvs_cagra")]
    CuvsCagra,
}

impl IndexDriver {
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda | Self::Cuvs | Self::CuvsCagra)
    }

    pub const fn kind(self) -> IndexKind {
        match self {
            Self::Exact | Self::Metal | Self::OpenCl | Self::WebGpu | Self::Cuda | Self::Cuvs => {
                IndexKind::Exact
            }
            Self::Auto => IndexKind::Auto,
            Self::USearch => IndexKind::Hnsw,
            Self::BpAnnDisk => IndexKind::Tree,
            Self::CuvsCagra => IndexKind::Cagra,
        }
    }

    pub const fn device(self) -> Device {
        match self {
            Self::Metal => Device::Metal,
            Self::Cuda | Self::Cuvs | Self::CuvsCagra => Device::Cuda,
            Self::OpenCl => Device::OpenCl,
            Self::WebGpu => Device::WebGpu,
            _ => Device::Cpu,
        }
    }
}

pub fn disk_driver(driver: IndexDriver) -> bool {
    matches!(driver, IndexDriver::BpAnnDisk)
}

impl Device {
    pub const fn index_driver(self) -> IndexDriver {
        match self {
            Self::Cpu => IndexDriver::Exact,
            Self::Metal => IndexDriver::Metal,
            Self::Cuda => IndexDriver::Cuda,
            Self::OpenCl => IndexDriver::OpenCl,
            Self::WebGpu => IndexDriver::WebGpu,
        }
    }
}

impl From<Device> for IndexDriver {
    fn from(device: Device) -> Self {
        device.index_driver()
    }
}

/// KNN execution diagram used by the experimental parity surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KnnPlan {
    /// Validate equivalent diagrams and retain the fastest measured plan.
    Measured,
    /// Materialize tile distances before selecting local neighbors.
    Split,
    /// Fuse tile distance and local top-k computation.
    Fused,
    /// Batch fused tile scans and reduce their neighbor lists as a tree.
    Tree,
    /// Use shared query tiles inside the fused tree scan.
    Tiled,
    /// Cooperatively reduce dimensions before tree top-k selection.
    Simd,
    /// Tile the Gram identity across query and row blocks before tree
    /// selection.
    Gram,
    /// Fuse general tile top-k and pairwise-reduce lists through `k=2048`.
    Wide,
}

/// Device-stage timing summary for the latest accelerated KNN search.
#[derive(Clone, Debug)]
pub struct KnnProfile {
    pub rows: usize,
    pub queries: usize,
    pub dims: usize,
    pub k: usize,
    pub plan: &'static str,
    pub gpu: Duration,
    pub scan: Duration,
    pub select: Duration,
    pub reduce: Duration,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
pub(crate) type KnnPosterior = (
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<i64>,
);

#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
pub(crate) type KnnBatch = (Array3<f64>, Array3<f64>, Array3<f64>, Array3<f64>);

#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CudaParam {
    pub used_k: usize,
    pub epistemic_scale: f64,
    pub aleatoric_scale: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_drivers() {
        assert_eq!(IndexDriver::from(Device::WebGpu), IndexDriver::WebGpu);
        assert_eq!(IndexDriver::from(Device::Cpu), IndexDriver::Exact);
        assert_eq!(Device::Metal.index_driver(), IndexDriver::Metal);
    }
}
