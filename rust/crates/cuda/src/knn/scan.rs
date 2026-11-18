use std::mem::size_of;
use std::sync::OnceLock;

use baux_cuda_device as dev;
use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_host::kernel_family as kf;

use super::cuvs::CudaKnnMode;
use super::{CudaIndex, CudaScratch};
use crate::capture::{self, CudaResult, zeros};

pub(super) const WARP_DIM: usize = 32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScanKind {
    Rows,
    Warps,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ScanMeta {
    tile_rows: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ScanProblem {
    pub(super) rows: usize,
    pub(super) dims: usize,
    pub(super) queries: usize,
    pub(super) neighbors: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ScanReject(&'static str);

impl std::fmt::Display for ScanReject {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for ScanReject {}

type ScanVariant = kf::KernelVariant<ScanKind, ScanKind, ScanMeta>;
type ScanFamily = kf::KernelFamily<ScanKind, ScanKind, ScanMeta, 2>;

impl kf::KernelProblem<ScanVariant> for ScanProblem {
    type Rejection = ScanReject;

    fn validate(&self, variant: &ScanVariant) -> Result<(), Self::Rejection> {
        if self.rows == 0 || self.dims == 0 || self.queries == 0 {
            return Err(ScanReject("CUDA index shape must be non-zero"));
        }
        if self.neighbors == 0 || self.neighbors > dev::KNN_K || self.neighbors > self.rows {
            return Err(ScanReject("CUDA index neighbor count is unsupported"));
        }
        if variant.metadata().tile_rows == 0 {
            return Err(ScanReject("CUDA index tile cannot be empty"));
        }
        Ok(())
    }
}

struct ScanSelector;

impl kf::KernelSelector<ScanProblem, ScanVariant, ScanKind> for ScanSelector {
    type Error = std::convert::Infallible;

    fn select(
        &mut self,
        _family: kf::KernelFamilyId,
        problem: &ScanProblem,
        _eligible: &[&ScanVariant],
    ) -> Result<ScanKind, Self::Error> {
        Ok(if problem.dims >= WARP_DIM {
            ScanKind::Warps
        } else {
            ScanKind::Rows
        })
    }
}

fn scan_family() -> CudaResult<&'static ScanFamily> {
    static FAMILY: OnceLock<Result<ScanFamily, String>> = OnceLock::new();
    FAMILY
        .get_or_init(|| {
            kf::KernelFamily::try_new(
                "baux/knn-scan",
                1,
                [
                    kf::KernelVariant::new(
                        ScanKind::Rows,
                        ScanKind::Rows,
                        ScanMeta {
                            tile_rows: dev::KNN_THREADS,
                        },
                    ),
                    kf::KernelVariant::new(
                        ScanKind::Warps,
                        ScanKind::Warps,
                        ScanMeta {
                            tile_rows: dev::KNN_WARPS,
                        },
                    ),
                ],
            )
            .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct KnnProfile {
    pub rows: usize,
    pub queries: usize,
    pub dims: usize,
    pub neighbors: usize,
    pub scan_ms: f32,
    pub merge_ms: f32,
    pub posterior_ms: f32,
    pub total_ms: f32,
    pub kind: &'static str,
}

pub(super) struct SearchStage {
    pub(super) plan_name: &'static str,
    pub(super) input_a: bool,
    pub(super) queries: usize,
    pub(super) neighbors: usize,
    pub(super) start: CudaEvent,
    pub(super) scan_end: CudaEvent,
    pub(super) merge_end: CudaEvent,
}

pub(crate) struct KnnScratch {
    pub(super) query_capacity: usize,
    pub(super) partial_capacity: usize,
    pub(super) queries: DeviceBuffer<f32>,
    pub(super) distances_a: DeviceBuffer<f32>,
    pub(super) distances_b: DeviceBuffer<f32>,
    pub(super) indices_a: DeviceBuffer<u32>,
    pub(super) indices_b: DeviceBuffer<u32>,
}

impl KnnScratch {
    pub(super) fn new(stream: &CudaStream) -> CudaResult<Self> {
        Ok(Self {
            query_capacity: 1,
            partial_capacity: 1,
            queries: zeros(stream, 1)?,
            distances_a: zeros(stream, 1)?,
            distances_b: zeros(stream, 1)?,
            indices_a: zeros(stream, 1)?,
            indices_b: zeros(stream, 1)?,
        })
    }

    pub(super) fn ensure(
        &mut self,
        stream: &CudaStream,
        queries: usize,
        partials: usize,
    ) -> CudaResult<()> {
        let query_capacity = next_capacity(queries)?;
        let partial_capacity = next_capacity(partials)?;
        if query_capacity > self.query_capacity {
            self.queries = zeros(stream, query_capacity)?;
            self.query_capacity = query_capacity;
        }
        if partial_capacity > self.partial_capacity {
            self.distances_a = zeros(stream, partial_capacity)?;
            self.distances_b = zeros(stream, partial_capacity)?;
            self.indices_a = zeros(stream, partial_capacity)?;
            self.indices_b = zeros(stream, partial_capacity)?;
            self.partial_capacity = partial_capacity;
        }
        Ok(())
    }
}

pub(super) fn next_capacity(value: usize) -> CudaResult<usize> {
    value
        .max(1)
        .checked_next_power_of_two()
        .ok_or("CUDA index capacity overflow".to_string())
}

impl CudaIndex {
    pub fn search(
        &self,
        scratch: &mut CudaScratch,
        queries: &[f32],
        query_count: usize,
        neighbors: usize,
    ) -> CudaResult<(Vec<f32>, Vec<u32>, KnnProfile)> {
        let stage = self.stage_search(scratch, queries, query_count, neighbors)?;
        let (distances, indices) = self.read_neighbors(scratch, &stage)?;
        let profile = self.make_profile(&stage, &stage.merge_end)?;
        scratch.profile = Some(profile);
        Ok((distances, indices, profile))
    }

    pub(super) fn stage_search(
        &self,
        scratch: &mut CudaScratch,
        queries: &[f32],
        query_count: usize,
        neighbors: usize,
    ) -> CudaResult<SearchStage> {
        let problem = self.check_search(queries, query_count, neighbors)?;
        self.stage_input(scratch, problem, Some(queries), 0)
    }

    pub(super) fn stage_input(
        &self,
        scratch: &mut CudaScratch,
        problem: ScanProblem,
        host: Option<&[f32]>,
        pointer: u64,
    ) -> CudaResult<SearchStage> {
        let query_count = problem.queries;
        let neighbors = problem.neighbors;
        let query_len = query_count
            .checked_mul(self.dims)
            .ok_or("query size overflow")?;
        if self.mode != CudaKnnMode::Kernel {
            if problem.rows == 0 || problem.queries == 0 || problem.neighbors == 0 {
                return Err("CUDA cuVS search shape must be non-zero".into());
            }
            if problem.neighbors > problem.rows || problem.neighbors > self.mode.max_neighbors() {
                return Err("CUDA cuVS neighbor count is out of bounds".into());
            }
            let partials = query_count
                .checked_mul(neighbors)
                .ok_or("CUDA index scratch size overflow")?;
            scratch
                .knn
                .ensure(&self.runtime.stream, query_len, partials)?;
            if let Some(values) = host {
                capture::copy_prefix(&scratch.knn.queries, values, &self.runtime.stream)?;
            } else {
                unsafe {
                    cuda_core::simt::memory::memcpy_dtod_async(
                        scratch.knn.queries.cu_deviceptr(),
                        pointer,
                        query_len
                            .checked_mul(size_of::<f32>())
                            .ok_or("query byte size overflow")?,
                        self.runtime.stream.cu_stream(),
                    )
                    .map_err(capture::cuda_error)?;
                }
            }
            let start = capture::timing_event(&self.runtime.stream)?;
            scratch.ensure_cuvs(&self.runtime.stream)?;
            let cuvs_state = scratch
                .cuvs
                .as_mut()
                .ok_or("cuVS backend was not initialized")?;
            let cuvs_index = self.cuvs_index.as_ref().ok_or("cuVS index was not built")?;
            let plan_name = cuvs_state.search_into(
                cuvs_index,
                &self.runtime.stream,
                &scratch.knn.queries,
                query_count,
                self.dims,
                neighbors,
                &mut scratch.knn.distances_a,
                &mut scratch.knn.indices_a,
            )?;
            let scan_end = capture::timing_event(&self.runtime.stream)?;
            let merge_end = capture::timing_event(&self.runtime.stream)?;
            self.runtime
                .context
                .check_err()
                .map_err(capture::cuda_error)?;
            return Ok(SearchStage {
                plan_name,
                input_a: true,
                queries: query_count,
                neighbors,
                start,
                scan_end,
                merge_end,
            });
        }

        let family = scan_family()?;
        let mut selector = ScanSelector;
        let mut cache = kf::NoKernelSelectionCache;
        let selected = family
            .select(&problem, kf::SelectionMode::Auto, &mut selector, &mut cache)
            .map_err(|error| error.to_string())?;
        let kind = *selected.variant().entry();
        let tile_rows = selected.variant().metadata().tile_rows as usize;
        let lists = self.row_count.div_ceil(tile_rows);
        let partials = query_count
            .checked_mul(lists)
            .and_then(|value| value.checked_mul(neighbors))
            .ok_or("CUDA index scratch size overflow")?;
        scratch
            .knn
            .ensure(&self.runtime.stream, query_len, partials)?;
        if let Some(values) = host {
            capture::copy_prefix(&scratch.knn.queries, values, &self.runtime.stream)?;
        } else {
            // SAFETY: device_posterior validates length and retains the DLPack
            // input until this stream has completed its device-to-device copy.
            unsafe {
                cuda_core::simt::memory::memcpy_dtod_async(
                    scratch.knn.queries.cu_deviceptr(),
                    pointer,
                    query_len
                        .checked_mul(size_of::<f32>())
                        .ok_or("query byte size overflow")?,
                    self.runtime.stream.cu_stream(),
                )
                .map_err(capture::cuda_error)?;
            }
        }

        let params = dev::KnnParams {
            rows: capture::to_u32(self.row_count, "index row count")?,
            dims: capture::to_u32(self.dims, "index dimension")?,
            queries: capture::to_u32(query_count, "index query count")?,
            lists: capture::to_u32(lists, "index list count")?,
            neighbors: capture::to_u32(neighbors, "index neighbor count")?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let total_lists = params
            .queries
            .checked_mul(params.lists)
            .ok_or("CUDA index grid size overflow")?;
        let start = capture::timing_event(&self.runtime.stream)?;
        self.launch_scan(scratch, kind, total_lists, params)?;
        let scan_end = capture::timing_event(&self.runtime.stream)?;
        let input_a = self.launch_merge(scratch, query_count, lists, neighbors)?;
        let merge_end = capture::timing_event(&self.runtime.stream)?;
        self.runtime
            .context
            .check_err()
            .map_err(capture::cuda_error)?;
        Ok(SearchStage {
            plan_name: match kind {
                ScanKind::Rows => "cuda_rows",
                ScanKind::Warps => "cuda_warps",
            },
            input_a,
            queries: query_count,
            neighbors,
            start,
            scan_end,
            merge_end,
        })
    }

    fn read_neighbors(
        &self,
        scratch: &CudaScratch,
        stage: &SearchStage,
    ) -> CudaResult<(Vec<f32>, Vec<u32>)> {
        let output_count = stage
            .queries
            .checked_mul(stage.neighbors)
            .ok_or("CUDA index output size overflow")?;
        if stage.input_a {
            Ok((
                capture::read_prefix(&scratch.knn.distances_a, &self.runtime.stream, output_count)?,
                capture::read_prefix(&scratch.knn.indices_a, &self.runtime.stream, output_count)?,
            ))
        } else {
            Ok((
                capture::read_prefix(&scratch.knn.distances_b, &self.runtime.stream, output_count)?,
                capture::read_prefix(&scratch.knn.indices_b, &self.runtime.stream, output_count)?,
            ))
        }
    }

    pub(super) fn make_profile(
        &self,
        stage: &SearchStage,
        end: &CudaEvent,
    ) -> CudaResult<KnnProfile> {
        Ok(KnnProfile {
            rows: self.row_count,
            queries: stage.queries,
            dims: self.dims,
            neighbors: stage.neighbors,
            scan_ms: stage
                .start
                .elapsed_ms(&stage.scan_end)
                .map_err(capture::cuda_error)?,
            merge_ms: stage
                .scan_end
                .elapsed_ms(&stage.merge_end)
                .map_err(capture::cuda_error)?,
            posterior_ms: stage
                .merge_end
                .elapsed_ms(end)
                .map_err(capture::cuda_error)?,
            total_ms: stage.start.elapsed_ms(end).map_err(capture::cuda_error)?,
            kind: stage.plan_name,
        })
    }

    fn launch_scan(
        &self,
        scratch: &mut CudaScratch,
        kind: ScanKind,
        lists: u32,
        params: dev::KnnParams,
    ) -> CudaResult<()> {
        match kind {
            ScanKind::Rows => {
                let launch = self
                    .runtime
                    .module
                    .prepare_scan_rows(LaunchConfig1D::new(lists, dev::THREADS, 0))
                    .map_err(capture::cuda_error)?;
                self.runtime
                    .module
                    .scan_rows(
                        &self.runtime.stream,
                        &launch,
                        &self.rows,
                        &scratch.knn.queries,
                        &mut scratch.knn.distances_a,
                        &mut scratch.knn.indices_a,
                        params,
                    )
                    .map_err(capture::cuda_error)
            }
            ScanKind::Warps => {
                let launch = self
                    .runtime
                    .module
                    .prepare_scan_warps(LaunchConfig1D::new(lists, dev::THREADS, 0))
                    .map_err(capture::cuda_error)?;
                self.runtime
                    .module
                    .scan_warps(
                        &self.runtime.stream,
                        &launch,
                        &self.rows,
                        &scratch.knn.queries,
                        &mut scratch.knn.distances_a,
                        &mut scratch.knn.indices_a,
                        params,
                    )
                    .map_err(capture::cuda_error)
            }
        }
    }

    pub(super) fn launch_merge(
        &self,
        scratch: &mut CudaScratch,
        queries: usize,
        mut input_lists: usize,
        neighbors: usize,
    ) -> CudaResult<bool> {
        let mut input_a = true;
        while input_lists > 1 {
            let output_lists = input_lists.div_ceil(2);
            let params = dev::MergeParams {
                queries: capture::to_u32(queries, "merge query count")?,
                input_lists: capture::to_u32(input_lists, "merge input list count")?,
                output_lists: capture::to_u32(output_lists, "merge output list count")?,
                neighbors: capture::to_u32(neighbors, "merge neighbor count")?,
            };
            let blocks = params
                .queries
                .checked_mul(params.output_lists)
                .ok_or("CUDA merge grid size overflow")?;
            let launch = self
                .runtime
                .module
                .prepare_merge_topk(LaunchConfig1D::new(blocks, dev::THREADS, 0))
                .map_err(capture::cuda_error)?;
            if input_a {
                self.runtime
                    .module
                    .merge_topk(
                        &self.runtime.stream,
                        &launch,
                        &scratch.knn.distances_a,
                        &scratch.knn.indices_a,
                        &mut scratch.knn.distances_b,
                        &mut scratch.knn.indices_b,
                        params,
                    )
                    .map_err(capture::cuda_error)?;
            } else {
                self.runtime
                    .module
                    .merge_topk(
                        &self.runtime.stream,
                        &launch,
                        &scratch.knn.distances_b,
                        &scratch.knn.indices_b,
                        &mut scratch.knn.distances_a,
                        &mut scratch.knn.indices_a,
                        params,
                    )
                    .map_err(capture::cuda_error)?;
            }
            input_a = !input_a;
            input_lists = output_lists;
        }
        Ok(input_a)
    }

    fn check_search(
        &self,
        queries: &[f32],
        query_count: usize,
        neighbors: usize,
    ) -> CudaResult<ScanProblem> {
        if self.is_empty() || query_count == 0 {
            return Err("CUDA index search requires rows and queries".to_string());
        }
        let expected = query_count
            .checked_mul(self.dims)
            .ok_or("CUDA index query size overflow")?;
        if queries.len() != expected || queries.iter().any(|value| !value.is_finite()) {
            return Err("CUDA index queries do not match the finite input shape".to_string());
        }
        let problem = ScanProblem {
            rows: self.row_count,
            dims: self.dims,
            queries: query_count,
            neighbors,
        };
        if self.mode == CudaKnnMode::Kernel {
            kf::KernelProblem::validate(
                &problem,
                scan_family()?
                    .variants()
                    .first()
                    .expect("CUDA scan family is non-empty"),
            )
            .map_err(|error| error.to_string())?;
        } else if neighbors == 0 || neighbors > self.max_neighbors() || neighbors > self.row_count {
            return Err("CUDA index neighbor count is unsupported".to_string());
        }
        Ok(problem)
    }
}
