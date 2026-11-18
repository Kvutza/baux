use std::sync::Arc;

pub mod cuvs;
mod cuvs_api;
mod cuvs_ffi;
mod dlpack;
mod knn_post;
pub mod pool;
mod resident;
mod scan;
pub mod turbo;
pub use cuvs::{CUVS_MAX_K, CudaKnnMode};
use knn_post::PosteriorScratch;
pub use knn_post::{
    BatchOutput, BatchSpec, DrawOutput, PosteriorOutput, PosteriorSpec, WeightedOutput,
    WeightedSpec,
};
pub use pool::{
    CatSnap, FencedProposal, MorboSpec, PoolFamily, PoolKind, PoolMeta, PoolModifiers, PoolProblem,
    PoolReject, PoolScratch, PoolSelector, ProposalHost, eff_weights, local_radii, pack_mods,
    pool_family, region_box, select_pool, simulate_round, snap_rows,
};
pub use resident::{DeviceDraw, DevicePosterior};
pub use scan::KnnProfile;
use scan::{KnnScratch, ScanProblem, SearchStage, WARP_DIM, next_capacity};
pub use turbo::{
    MorboCuda, MorboRegion, RegionalBatch, RegionalCuda, RegionalSpec, TurboCuda, TurboMode,
    TurboSpec,
};

pub(super) use super::capture::{
    CudaResult, Runtime, copy_prefix, cuda_error, read_prefix, timing_event, to_u32, upload, zeros,
};
pub(super) use baux_cuda_device::{KNN_K, THREADS};
pub(super) use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy, LaunchConfig1D};

pub struct CudaScratch {
    pub(super) knn: KnnScratch,
    pub(super) posterior: PosteriorScratch,
    pub(super) pool: PoolScratch,
    pub(super) cuvs: Option<cuvs::CuvsState>,
    pub(super) profile: Option<KnnProfile>,
}

impl CudaScratch {
    pub(crate) fn new(runtime: &Arc<Runtime>) -> CudaResult<Self> {
        let knn = KnnScratch::new(&runtime.stream)?;
        let posterior = PosteriorScratch::new(&runtime.stream)?;
        let pool = PoolScratch::new(&runtime.stream)?;
        let cuvs = if cuvs::is_available() {
            cuvs::CuvsState::new(&runtime.stream).ok()
        } else {
            None
        };
        Ok(Self {
            knn,
            posterior,
            pool,
            cuvs,
            profile: None,
        })
    }

    pub fn profile(&self) -> Option<KnnProfile> {
        self.profile
    }

    pub(super) fn ensure_cuvs(&mut self, stream: &CudaStream) -> CudaResult<()> {
        if self.cuvs.is_none() {
            self.cuvs = Some(cuvs::CuvsState::new(stream)?);
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct CudaIndex {
    pub(super) cuvs_index: Option<Arc<cuvs::CuvsIndex>>,
    pub(super) rows: Arc<DeviceBuffer<f32>>,
    pub(super) host_rows: Arc<Vec<f32>>,
    pub(super) row_capacity: usize,
    pub(super) row_count: usize,
    pub(super) dims: usize,
    pub(super) mode: CudaKnnMode,
    pub(super) runtime: Arc<Runtime>,
}

impl CudaIndex {
    pub fn new(dims: usize, rows: &[f32]) -> CudaResult<Self> {
        if cuvs::is_available()
            && let Ok(index) = Self::with_mode(dims, rows, CudaKnnMode::CuvsBruteForce)
        {
            return Ok(index);
        }
        Self::with_mode(dims, rows, CudaKnnMode::Kernel)
    }

    pub fn with_mode(dims: usize, rows: &[f32], mode: CudaKnnMode) -> CudaResult<Self> {
        if dims == 0 || rows.len() % dims != 0 {
            return Err("CUDA index rows do not match the dimension".to_string());
        }
        if rows.iter().any(|value| !value.is_finite()) {
            return Err("CUDA index rows must be finite".to_string());
        }
        let runtime = Arc::new(Runtime::new()?);
        let row_capacity = next_capacity(rows.len())?;
        let row_buffer = DeviceBuffer::zeroed(&runtime.stream, row_capacity).map_err(cuda_error)?;
        copy_prefix(&row_buffer, rows, &runtime.stream)?;
        runtime.stream.synchronize().map_err(cuda_error)?;
        let row_count = rows.len() / dims;
        let host_rows = Arc::new(rows.to_vec());
        let rows = Arc::new(row_buffer);
        let cuvs_index = if mode != CudaKnnMode::Kernel && row_count > 0 {
            cuvs::build_index(mode, &runtime.stream, &rows, row_count, dims, None)?.map(Arc::new)
        } else {
            None
        };
        Ok(Self {
            runtime,
            rows,
            host_rows,
            row_capacity,
            row_count,
            dims,
            mode,
            cuvs_index,
        })
    }

    pub fn new_scratch(&self) -> CudaResult<CudaScratch> {
        let mut scratch = CudaScratch::new(&self.runtime)?;
        if self.mode != CudaKnnMode::Kernel && scratch.cuvs.is_none() {
            scratch.cuvs = Some(cuvs::CuvsState::new(&self.runtime.stream)?);
        }
        Ok(scratch)
    }

    pub fn len(&self) -> usize {
        self.row_count
    }

    pub fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    pub fn memory_bytes(&self) -> usize {
        self.row_count
            .saturating_mul(self.dims)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    pub fn row_capacity(&self) -> usize {
        self.row_capacity
    }

    pub fn profile(&self) -> Option<KnnProfile> {
        None
    }

    pub fn rebuild(self, scratch: &mut CudaScratch, rows: &[f32]) -> CudaResult<Self> {
        self.check_rows(rows)?;
        drop(self.cuvs_index);
        let capacity = next_capacity(rows.len())?;
        let row_buffer = match Arc::try_unwrap(self.rows) {
            Ok(buffer) if capacity == self.row_capacity => buffer,
            _ => DeviceBuffer::zeroed(&self.runtime.stream, capacity).map_err(cuda_error)?,
        };
        copy_prefix(&row_buffer, rows, &self.runtime.stream)?;
        self.runtime.stream.synchronize().map_err(cuda_error)?;
        let row_count = rows.len() / self.dims;
        let mut host_rows = self.host_rows;
        let host_vec = Arc::make_mut(&mut host_rows);
        host_vec.clear();
        host_vec.extend_from_slice(rows);
        let rows = Arc::new(row_buffer);
        let cuvs_index = if self.mode != CudaKnnMode::Kernel && row_count > 0 {
            let _ = scratch.ensure_cuvs(&self.runtime.stream);
            cuvs::build_index(
                self.mode,
                &self.runtime.stream,
                &rows,
                row_count,
                self.dims,
                scratch.cuvs.as_ref(),
            )?
            .map(Arc::new)
        } else {
            None
        };
        Ok(Self {
            runtime: self.runtime,
            rows,
            host_rows,
            row_capacity: capacity,
            row_count,
            dims: self.dims,
            mode: self.mode,
            cuvs_index,
        })
    }

    pub fn add(self, scratch: &mut CudaScratch, rows: &[f32]) -> CudaResult<Self> {
        self.check_rows(rows)?;
        if rows.is_empty() {
            return Ok(self);
        }
        drop(self.cuvs_index);
        let used = self
            .row_count
            .checked_mul(self.dims)
            .ok_or("CUDA index row size overflow")?;
        let required = used
            .checked_add(rows.len())
            .ok_or("CUDA index row size overflow")?;
        let (row_buffer, row_capacity) = match Arc::try_unwrap(self.rows) {
            Ok(buffer) if required <= self.row_capacity => (buffer, self.row_capacity),
            other => {
                let capacity = next_capacity(required)?;
                let next =
                    DeviceBuffer::zeroed(&self.runtime.stream, capacity).map_err(cuda_error)?;
                if used > 0 {
                    let old_ptr = match &other {
                        Ok(b) => b.cu_deviceptr(),
                        Err(arc) => arc.cu_deviceptr(),
                    };
                    let used_bytes = used
                        .checked_mul(std::mem::size_of::<f32>())
                        .ok_or("CUDA index copy size overflow")?;
                    unsafe {
                        cuda_core::simt::memory::memcpy_dtod_async(
                            next.cu_deviceptr(),
                            old_ptr,
                            used_bytes,
                            self.runtime.stream.cu_stream(),
                        )
                        .map_err(cuda_error)?;
                    }
                }
                (next, capacity)
            }
        };
        copy_at(&row_buffer, used, rows, &self.runtime.stream)?;
        self.runtime.stream.synchronize().map_err(cuda_error)?;
        let row_count = self
            .row_count
            .checked_add(rows.len() / self.dims)
            .ok_or("CUDA index row count overflow")?;
        let mut host_rows = self.host_rows;
        Arc::make_mut(&mut host_rows).extend_from_slice(rows);
        let rows = Arc::new(row_buffer);
        let cuvs_index = if self.mode != CudaKnnMode::Kernel && row_count > 0 {
            let _ = scratch.ensure_cuvs(&self.runtime.stream);
            cuvs::build_index(
                self.mode,
                &self.runtime.stream,
                &rows,
                row_count,
                self.dims,
                scratch.cuvs.as_ref(),
            )?
            .map(Arc::new)
        } else {
            None
        };
        Ok(Self {
            runtime: self.runtime,
            rows,
            host_rows,
            row_capacity,
            row_count,
            dims: self.dims,
            mode: self.mode,
            cuvs_index,
        })
    }

    fn check_rows(&self, rows: &[f32]) -> CudaResult<()> {
        if rows.len() % self.dims != 0 {
            Err("CUDA index rows do not match the dimension".to_string())
        } else if rows.iter().any(|value| !value.is_finite()) {
            Err("CUDA index rows must be finite".to_string())
        } else {
            Ok(())
        }
    }
}

fn copy_at<T: DeviceCopy>(
    buffer: &DeviceBuffer<T>,
    offset: usize,
    values: &[T],
    stream: &CudaStream,
) -> CudaResult<()> {
    let end = offset
        .checked_add(values.len())
        .ok_or("CUDA copy range overflow")?;
    if end > buffer.len() {
        return Err("CUDA copy exceeds device allocation".to_string());
    }
    if values.is_empty() {
        return Ok(());
    }
    let byte_offset = offset
        .checked_mul(std::mem::size_of::<T>())
        .ok_or("CUDA copy byte offset overflow")?;
    unsafe {
        cuda_core::simt::memory::memcpy_htod_async(
            buffer.cu_deviceptr() + byte_offset as u64,
            values.as_ptr(),
            std::mem::size_of_val(values),
            stream.cu_stream(),
        )
        .map_err(cuda_error)
    }
}
