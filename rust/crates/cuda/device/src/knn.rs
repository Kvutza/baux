use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use crate::{NeighborShape, THREADS, WARPS};

mod params;
mod pool;
mod sort;

pub use params::{
    BatchParams, BatchValue, CAND_TILE, DrawParams, KNN_K, KNN_THREADS, KNN_WARPS, KnnParams,
    MergeParams, POST_MAX_K, PosteriorParams, WeightedParams,
};
pub use pool::make_pool;
pub(crate) use pool::{run_poolrows, run_poolscan, run_poolwarp};
pub(crate) use sort::block_sum;
use sort::{init_pairs, row_distance, sort_pairs, warp_distance, write_list};

#[inline(always)]
pub(crate) fn run_neighbors(
    pool: &[f32],
    history: &[f32],
    weights: &[f32],
    distances: &mut DisjointSlice<f32>,
    shape: NeighborShape,
) {
    static mut SUMS: SharedArray<f32, WARPS> = SharedArray::UNINIT;
    let pair = thread::blockIdx_x();
    if pair >= shape.history * shape.candidates {
        return;
    }
    let candidate = pair / shape.history;
    let row = pair % shape.history;
    let tid = thread::threadIdx_x();
    let mut index = tid;
    let mut sum = 0.0;
    while index < shape.samples {
        let delta = pool[(candidate * shape.samples + index) as usize]
            - history[(row * shape.samples + index) as usize];
        sum += delta * delta * weights[index as usize];
        index += THREADS;
    }
    let reduced = warp::reduce_sum_f32(sum);
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    if warp::lane_id() == 0 {
        unsafe {
            sums.add((tid / 32) as usize).write(reduced);
        }
    }
    thread::sync_threads();
    if tid == 0 {
        let mut value = 0.0;
        let mut warp_idx = 0;
        while warp_idx < WARPS {
            value += unsafe { sums.add(warp_idx).read() };
            warp_idx += 1;
        }
        unsafe {
            *distances.get_unchecked_mut(pair as usize) = value;
        }
    }
}

#[inline(always)]
pub(crate) fn run_scanrows(
    rows: &[f32],
    queries: &[f32],
    distances: &mut DisjointSlice<f32>,
    indices: &mut DisjointSlice<u32>,
    params: KnnParams,
) {
    static mut VALUES: SharedArray<f32, { KNN_THREADS as usize }> = SharedArray::UNINIT;
    static mut INDICES: SharedArray<u32, { KNN_THREADS as usize }> = SharedArray::UNINIT;

    let list = thread::blockIdx_x();
    if list >= params.queries * params.lists {
        return;
    }
    let thread_index = thread::threadIdx_x();
    let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALUES) };
    let local_indices = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INDICES) };
    unsafe { init_pairs(values, local_indices, KNN_THREADS) };

    let query = list / params.lists;
    let tile = list - query * params.lists;
    let row = tile * KNN_THREADS + thread_index;
    if row < params.rows {
        let distance = row_distance(rows, queries, row, query, params.dims);
        unsafe {
            values.add(thread_index as usize).write(distance);
            local_indices.add(thread_index as usize).write(row);
        }
    }
    thread::sync_threads();

    unsafe {
        sort_pairs(values, local_indices, KNN_THREADS);
        write_list(
            values,
            local_indices,
            distances,
            indices,
            list,
            params.neighbors,
        );
    }
}

#[inline(always)]
pub(crate) fn run_scanwarps(
    rows: &[f32],
    queries: &[f32],
    distances: &mut DisjointSlice<f32>,
    indices: &mut DisjointSlice<u32>,
    params: KnnParams,
) {
    static mut VALUES: SharedArray<f32, { KNN_THREADS as usize }> = SharedArray::UNINIT;
    static mut INDICES: SharedArray<u32, { KNN_THREADS as usize }> = SharedArray::UNINIT;

    let list = thread::blockIdx_x();
    if list >= params.queries * params.lists {
        return;
    }
    let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALUES) };
    let local_indices = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INDICES) };
    unsafe { init_pairs(values, local_indices, KNN_THREADS) };
    thread::sync_threads();

    let thread_index = thread::threadIdx_x();
    let warp_index = thread_index / 32;
    let query = list / params.lists;
    let tile = list - query * params.lists;
    let row = tile * KNN_WARPS + warp_index;
    if row < params.rows {
        let distance = warp_distance(rows, queries, row, query, params.dims);
        if warp::lane_id() == 0 {
            unsafe {
                values.add(warp_index as usize).write(distance);
                local_indices.add(warp_index as usize).write(row);
            }
        }
    }
    thread::sync_threads();

    unsafe {
        sort_pairs(values, local_indices, KNN_WARPS);
        write_list(
            values,
            local_indices,
            distances,
            indices,
            list,
            params.neighbors,
        );
    }
}

#[inline(always)]
pub(crate) fn run_mergetopk(
    input_distances: &[f32],
    input_indices: &[u32],
    output_distances: &mut DisjointSlice<f32>,
    output_indices: &mut DisjointSlice<u32>,
    params: MergeParams,
) {
    static mut VALUES: SharedArray<f32, { KNN_THREADS as usize }> = SharedArray::UNINIT;
    static mut INDICES: SharedArray<u32, { KNN_THREADS as usize }> = SharedArray::UNINIT;

    let output_list = thread::blockIdx_x();
    if output_list >= params.queries * params.output_lists {
        return;
    }
    let thread_index = thread::threadIdx_x();
    let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALUES) };
    let local_indices = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INDICES) };
    unsafe { init_pairs(values, local_indices, KNN_THREADS) };

    let query = output_list / params.output_lists;
    let local_list = output_list - query * params.output_lists;
    let left_list = query * params.input_lists + 2 * local_list;
    let right_local = 2 * local_list + 1;
    if thread_index < params.neighbors {
        let source = left_list as usize * params.neighbors as usize + thread_index as usize;
        unsafe {
            values
                .add(thread_index as usize)
                .write(input_distances[source]);
            local_indices
                .add(thread_index as usize)
                .write(input_indices[source]);
        }
    } else if thread_index < 2 * params.neighbors && right_local < params.input_lists {
        let neighbor = thread_index - params.neighbors;
        let source = (left_list + 1) as usize * params.neighbors as usize + neighbor as usize;
        unsafe {
            values
                .add(thread_index as usize)
                .write(input_distances[source]);
            local_indices
                .add(thread_index as usize)
                .write(input_indices[source]);
        }
    }
    thread::sync_threads();

    let mut width = 2_u32;
    while width < 2 * params.neighbors {
        width *= 2;
    }
    unsafe {
        sort_pairs(values, local_indices, width);
        write_list(
            values,
            local_indices,
            output_distances,
            output_indices,
            output_list,
            params.neighbors,
        );
    }
}
