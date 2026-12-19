use super::Plan;
use super::pad_k;
use crate::apple_gpu::Runtime;
use crate::error::IndexError;
extern crate metal as mtl;
use mtl::{Buffer, ComputePipelineState, MTLSize};
use ndarray::Array2;
use std::ffi::c_void;
use std::sync::Arc;

pub(super) const THREADS: u64 = 256;
pub(super) const TILE_ROWS: usize = 1024;
pub(super) const GRAM_ROWS: usize = 64;
pub(super) const GRAM_QUERIES: usize = 8;
pub(super) const MAX_K: usize = 2048;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub(super) queries: u32,
    pub(super) metrics: u32,
    pub(super) input_k: u32,
    pub(super) k: u32,
    pub(super) skip: u32,
    pub(super) has_var: u32,
    pub(super) noise: u32,
    pub(super) seeds: u32,
    pub(super) epistemic: f32,
    pub(super) aleatoric: f32,
}

pub struct MetalPosterior {
    pub(super) runtime: Arc<Runtime>,
    pub means: Buffer,
    pub errors: Buffer,
    pub(super) weights: Buffer,
    pub(super) indices: Buffer,
    pub(super) l2: Buffer,
    pub(super) shape: Shape,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Params {
    pub(super) rows: u32,
    pub(super) dim: u32,
    pub(super) queries: u32,
    pub(super) tile_start: u32,
    pub(super) tile_rows: u32,
    pub(super) k: u32,
    pub(super) lanes: u32,
    pub(super) tiles: u32,
    pub(super) lists: u32,
    pub(super) groups: u32,
}

pub(super) struct Scratch {
    pub(super) query: metal::Buffer,
    pub(super) query_norms: metal::Buffer,
    pub(super) qids: metal::Buffer,
    pub(super) tids: metal::Buffer,
    pub(super) id_fill: metal::Buffer,
    pub(super) tile_distances: metal::Buffer,
    pub(super) local_distances: metal::Buffer,
    pub(super) local_indices: metal::Buffer,
    pub(super) result_distances: metal::Buffer,
    pub(super) result_indices: metal::Buffer,
    pub(super) tree_distances: metal::Buffer,
    pub(super) tree_indices: metal::Buffer,
    pub(super) tree_alt_distances: metal::Buffer,
    pub(super) tree_alt_indices: metal::Buffer,
    pub(super) query_capacity: usize,
    pub(super) k_capacity: usize,
    pub(super) tree_query_capacity: usize,
    pub(super) tree_k_capacity: usize,
    pub(super) tile_capacity: usize,
    pub(super) group_capacity: usize,
}

impl Scratch {
    pub(super) fn new(runtime: &Runtime) -> Self {
        let empty = || runtime.buffer::<u32>(1);
        Self {
            query: empty(),
            query_norms: empty(),
            qids: empty(),
            tids: empty(),
            id_fill: runtime.buffer_with(&[u32::MAX]),
            tile_distances: empty(),
            local_distances: empty(),
            local_indices: empty(),
            result_distances: empty(),
            result_indices: empty(),
            tree_distances: empty(),
            tree_indices: empty(),
            tree_alt_distances: empty(),
            tree_alt_indices: empty(),
            query_capacity: 0,
            k_capacity: 0,
            tree_query_capacity: 0,
            tree_k_capacity: 0,
            tile_capacity: 0,
            group_capacity: 0,
        }
    }

    pub(super) fn ensure(&mut self, runtime: &Runtime, dim: usize, queries: usize, k: usize) {
        if queries <= self.query_capacity && k <= self.k_capacity {
            return;
        }
        self.query_capacity = next_capacity(queries);
        self.k_capacity = next_capacity(k);
        self.query = runtime.buffer::<f32>(self.query_capacity * dim);
        self.query_norms = runtime.buffer::<f32>(self.query_capacity);
        let pairs = self.query_capacity * TILE_ROWS;
        let qids: Vec<u32> = (0..pairs).map(|i| (i / TILE_ROWS) as u32).collect();
        let tids: Vec<u32> = (0..pairs).map(|i| (i % TILE_ROWS) as u32).collect();
        self.qids = runtime.buffer_with(&qids);
        self.tids = runtime.buffer_with(&tids);
        self.tile_distances = runtime.buffer::<f32>(pairs);
        self.local_distances = runtime.buffer::<f32>(self.query_capacity * self.k_capacity);
        self.local_indices = runtime.buffer::<u32>(self.query_capacity * self.k_capacity);
        self.result_distances = runtime.buffer::<f32>(self.query_capacity * self.k_capacity);
        self.result_indices = runtime.buffer::<u32>(self.query_capacity * self.k_capacity);
    }

    pub(super) fn ensure_tree(
        &mut self,
        runtime: &Runtime,
        queries: usize,
        k: usize,
        tiles: usize,
        fan: usize,
    ) {
        let groups = tiles.div_ceil(fan);
        if queries <= self.tree_query_capacity
            && k <= self.tree_k_capacity
            && tiles <= self.tile_capacity
            && groups <= self.group_capacity
        {
            return;
        }
        self.tree_query_capacity = next_capacity(queries);
        self.tree_k_capacity = next_capacity(k);
        self.tile_capacity = next_capacity(tiles);
        self.group_capacity = next_capacity(groups);
        let lists = self.tree_query_capacity * self.tile_capacity * self.tree_k_capacity;
        let alt = self.tree_query_capacity * self.group_capacity * self.tree_k_capacity;
        self.tree_distances = runtime.buffer::<f32>(lists);
        self.tree_indices = runtime.buffer::<u32>(lists);
        self.tree_alt_distances = runtime.buffer::<f32>(alt);
        self.tree_alt_indices = runtime.buffer::<u32>(alt);
    }

    pub(super) fn encode_init(
        &self,
        command: &metal::CommandBufferRef,
        init_pipe: &ComputePipelineState,
        init_spec: &::uop::uop::KernelSpec,
        queries: usize,
        k: usize,
    ) -> Result<(), String> {
        let total = to_u32(queries * k, "init count").map_err(|e| e.to_string())?;
        let env = [("total", total)];
        let launch = ::msl::metal::launch(init_spec, &env)?;
        let words = ::msl::metal::arg_words(init_spec, &env, &[f32::INFINITY])?;
        let encoder = command.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(init_pipe);
        encoder.set_buffer(0, Some(&self.result_distances), 0);
        encoder.set_buffer(1, Some(&self.result_indices), 0);
        encoder.set_buffer(2, Some(&self.id_fill), 0);
        encoder.set_bytes(3, (words.len() * 4) as u64, words.as_ptr().cast());
        encoder.dispatch_thread_groups(
            MTLSize::new(
                u64::from(launch.groups[0]),
                u64::from(launch.groups[1]),
                u64::from(launch.groups[2]),
            ),
            MTLSize::new(u64::from(launch.threads), 1, 1),
        );
        encoder.end_encoding();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn reduce_pass(
        &self,
        command: &metal::CommandBufferRef,
        pipeline: &ComputePipelineState,
        params: &Params,
        queries: usize,
        lists: usize,
        groups: usize,
        tree_input: bool,
    ) -> Result<(), String> {
        let (input_distances, input_indices) = if tree_input {
            (&self.tree_distances, &self.tree_indices)
        } else {
            (&self.tree_alt_distances, &self.tree_alt_indices)
        };
        let (output_distances, output_indices) = if groups == 1 {
            (&self.result_distances, &self.result_indices)
        } else if tree_input {
            (&self.tree_alt_distances, &self.tree_alt_indices)
        } else {
            (&self.tree_distances, &self.tree_indices)
        };
        let params = Params {
            lists: to_u32(lists, "list count").map_err(|error| error.to_string())?,
            groups: to_u32(groups, "merge groups").map_err(|error| error.to_string())?,
            ..*params
        };
        let encoder = command.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(input_distances), 0);
        encoder.set_buffer(1, Some(input_indices), 0);
        encoder.set_buffer(2, Some(output_distances), 0);
        encoder.set_buffer(3, Some(output_indices), 0);
        set_params(encoder, 4, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: (queries * groups) as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: THREADS,
                height: 1,
                depth: 1,
            },
        );
        encoder.end_encoding();
        Ok(())
    }
}

pub(super) fn next_capacity(value: usize) -> usize {
    value
        .max(1)
        .checked_next_power_of_two()
        .unwrap_or(value.max(1))
}

pub(super) fn norms(values: &[f32], dim: usize) -> Vec<f32> {
    values
        .chunks_exact(dim)
        .map(|row| {
            row.iter()
                .fold(0.0, |sum, &value| value.mul_add(value, sum))
        })
        .collect()
}

pub(super) fn plan_lists(plan: Plan, rows: usize) -> usize {
    if plan == Plan::Gram {
        rows.div_ceil(GRAM_ROWS)
    } else {
        rows.div_ceil(TILE_ROWS)
    }
}

pub(super) fn plan_fan(k: usize) -> usize {
    if k <= 16 { TILE_ROWS / k } else { 2 }
}

pub(super) fn set_params(encoder: &metal::ComputeCommandEncoderRef, slot: u64, params: &Params) {
    encoder.set_bytes(
        slot,
        std::mem::size_of::<Params>() as u64,
        (params as *const Params).cast::<c_void>(),
    );
}

pub(super) fn write_buffer(buffer: &metal::Buffer, offset: usize, values: &[f32]) {
    if values.is_empty() {
        return;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            buffer.contents().cast::<f32>().add(offset),
            values.len(),
        );
    }
}

pub(super) fn to_u32(value: usize, name: &str) -> Result<u32, IndexError> {
    u32::try_from(value)
        .map_err(|_| IndexError::InvalidParameter(format!("{name} exceeds u32 range")))
}

pub(super) fn unpack_results(
    scratch: &Scratch,
    queries: usize,
    k_eff: usize,
    search_k: usize,
) -> (Array2<f64>, Array2<i64>) {
    let distances = unsafe {
        std::slice::from_raw_parts(
            scratch.result_distances.contents().cast::<f32>(),
            queries * k_eff,
        )
    };
    let indices = unsafe {
        std::slice::from_raw_parts(
            scratch.result_indices.contents().cast::<u32>(),
            queries * k_eff,
        )
    };
    let mut out_dist = Array2::zeros((queries, k_eff));
    let mut out_idx = Array2::zeros((queries, k_eff));
    for q in 0..queries {
        for k in 0..k_eff {
            let raw_idx = indices[q * k_eff + k];
            if raw_idx == u32::MAX {
                out_dist[[q, k]] = f64::INFINITY;
                out_idx[[q, k]] = -1;
            } else {
                out_dist[[q, k]] = f64::from(distances[q * k_eff + k]);
                out_idx[[q, k]] = i64::from(raw_idx);
            }
        }
    }
    pad_k(out_dist, out_idx, search_k)
}

pub(super) fn direct_plan(request: super::KnnPlan, k: usize) -> Result<Option<Plan>, IndexError> {
    let direct = match request {
        super::KnnPlan::Measured => None,
        super::KnnPlan::Split => Some(Plan::Split),
        super::KnnPlan::Fused if k <= 16 => Some(Plan::Fused),
        super::KnnPlan::Tree if k <= 16 => Some(Plan::Tree),
        super::KnnPlan::Tiled if k <= 16 => Some(Plan::Tiled),
        super::KnnPlan::Simd if k <= 16 => Some(Plan::Simd),
        super::KnnPlan::Gram if k <= 16 => Some(Plan::Gram),
        super::KnnPlan::Wide => Some(Plan::Wide),
        super::KnnPlan::Fused
        | super::KnnPlan::Tree
        | super::KnnPlan::Tiled
        | super::KnnPlan::Simd
        | super::KnnPlan::Gram => {
            return Err(IndexError::InvalidParameter(
                "specialized KNN plans support at most 16 neighbors".to_string(),
            ));
        }
    };
    Ok(direct)
}
