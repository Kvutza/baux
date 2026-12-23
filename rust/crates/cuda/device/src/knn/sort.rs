use cuda_device::{DisjointSlice, thread, warp};

use crate::THREADS;

#[inline(always)]
pub(super) fn pair_before(
    left_distance: f32,
    left_index: u32,
    right_distance: f32,
    right_index: u32,
) -> bool {
    left_distance < right_distance || (left_distance == right_distance && left_index < right_index)
}

#[inline(always)]
pub(super) unsafe fn order_pair(
    distances: *mut f32,
    indices: *mut u32,
    left: usize,
    right: usize,
    ascending: bool,
) {
    let left_distance = unsafe { distances.add(left).read() };
    let left_index = unsafe { indices.add(left).read() };
    let right_distance = unsafe { distances.add(right).read() };
    let right_index = unsafe { indices.add(right).read() };
    let swap = if ascending {
        pair_before(right_distance, right_index, left_distance, left_index)
    } else {
        pair_before(left_distance, left_index, right_distance, right_index)
    };
    if swap {
        unsafe {
            distances.add(left).write(right_distance);
            indices.add(left).write(right_index);
            distances.add(right).write(left_distance);
            indices.add(right).write(left_index);
        }
    }
}

#[inline(always)]
pub(super) unsafe fn sort_pairs(distances: *mut f32, indices: *mut u32, width: u32) {
    let thread_index = thread::threadIdx_x();
    let mut size = 2_u32;
    while size <= width {
        let mut stride = size / 2;
        while stride > 0 {
            let mut index = thread_index;
            while index < width {
                let partner = index ^ stride;
                if partner > index {
                    unsafe {
                        order_pair(
                            distances,
                            indices,
                            index as usize,
                            partner as usize,
                            index & size == 0,
                        );
                    }
                }
                index += THREADS;
            }
            thread::sync_threads();
            stride /= 2;
        }
        size *= 2;
    }
}

#[inline(always)]
pub(super) fn row_distance(rows: &[f32], queries: &[f32], row: u32, query: u32, dims: u32) -> f32 {
    let row_start = row as usize * dims as usize;
    let query_start = query as usize * dims as usize;
    let mut sum = 0.0_f32;
    let mut dimension = 0_u32;
    while dimension < dims {
        let delta =
            rows[row_start + dimension as usize] - queries[query_start + dimension as usize];
        sum = delta.mul_add(delta, sum);
        dimension += 1;
    }
    sum
}

#[inline(always)]
pub(super) fn warp_distance(rows: &[f32], queries: &[f32], row: u32, query: u32, dims: u32) -> f32 {
    let row_start = row as usize * dims as usize;
    let query_start = query as usize * dims as usize;
    let mut sum = 0.0_f32;
    let mut dimension = warp::lane_id();
    while dimension < dims {
        let delta =
            rows[row_start + dimension as usize] - queries[query_start + dimension as usize];
        sum = delta.mul_add(delta, sum);
        dimension += 32;
    }
    warp::reduce_sum_f32(sum)
}

#[inline(always)]
pub(super) unsafe fn init_pairs(distances: *mut f32, indices: *mut u32, width: u32) {
    let mut index = thread::threadIdx_x();
    while index < width {
        unsafe {
            distances.add(index as usize).write(f32::INFINITY);
            indices.add(index as usize).write(u32::MAX);
        }
        index += THREADS;
    }
}

#[inline(always)]
pub(super) unsafe fn write_list(
    distances: *const f32,
    indices: *const u32,
    output_distances: &mut DisjointSlice<f32>,
    output_indices: &mut DisjointSlice<u32>,
    list: u32,
    neighbors: u32,
) {
    let mut neighbor = thread::threadIdx_x();
    let output_start = list as usize * neighbors as usize;
    while neighbor < neighbors {
        unsafe {
            *output_distances.get_unchecked_mut(output_start + neighbor as usize) =
                distances.add(neighbor as usize).read();
            *output_indices.get_unchecked_mut(output_start + neighbor as usize) =
                indices.add(neighbor as usize).read();
        }
        neighbor += THREADS;
    }
}

#[inline(always)]
pub(crate) unsafe fn block_sum(values: *mut f32) -> f32 {
    let thread_index = thread::threadIdx_x();
    thread::sync_threads();
    let mut stride = THREADS / 2;
    while stride > 0 {
        if thread_index < stride {
            unsafe {
                let value = values.add(thread_index as usize).read()
                    + values.add((thread_index + stride) as usize).read();
                values.add(thread_index as usize).write(value);
            }
        }
        thread::sync_threads();
        stride /= 2;
    }
    let result = unsafe { values.read() };
    thread::sync_threads();
    result
}
