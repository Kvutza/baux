use baux::semantics::{abi, key::Key, neighbor::ard_dist, pool};
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::params::{CAND_TILE, KNN_THREADS, KNN_WARPS};
use super::sort::{init_pairs, sort_pairs, write_list};
use crate::THREADS;

#[inline(always)]
pub fn make_pool<'a>(
    dispatch: &abi::PoolDispatch,
    center: &'a [f32],
    scale: &'a [f32],
    lower: &'a [f32],
    upper: &'a [f32],
    dirs: &'a [[u32; 32]],
) -> pool::DelayedPool<'a, f32> {
    let key = Key(dispatch.key_hi, dispatch.key_lo);
    let num_candidates = dispatch.num_candidates as usize;
    let num_pert = dispatch.num_pert as usize;
    let scramble = dispatch.scramble != 0;
    match dispatch.mode {
        abi::MODE_RAASP => pool::DelayedPool::Raasp {
            key,
            center,
            lower,
            upper,
            num_candidates,
            num_pert,
        },
        abi::MODE_SOBOL => pool::DelayedPool::Sobol {
            key,
            lower,
            upper,
            dirs,
            base_idx: dispatch.base_idx,
            num_candidates,
            scramble,
        },
        abi::MODE_MASKED => pool::DelayedPool::SobolMasked {
            key,
            center,
            lower,
            upper,
            dirs,
            base_idx: dispatch.base_idx,
            num_candidates,
            num_pert,
            scramble,
        },
        abi::MODE_UNIFORM => pool::DelayedPool::Uniform {
            key,
            lower,
            upper,
            num_candidates,
        },
        abi::MODE_GAUSSIAN => pool::DelayedPool::Gaussian {
            key,
            center,
            scale,
            bounds: Some((lower, upper)),
            radius: dispatch.radius,
            num_candidates,
        },
        abi::MODE_RADEMACHER => pool::DelayedPool::Rademacher {
            key,
            center,
            scale,
            bounds: Some((lower, upper)),
            radius: dispatch.radius,
            num_candidates,
        },
        _ => pool::DelayedPool::Lhd {
            key,
            lower,
            upper,
            num_candidates,
        },
    }
}

/// Flat device-side view over `PoolDispatch` avoiding overlapping enum pointer
/// provenance in `rustc_codegen_cuda` PTX lowering.
struct DevicePool<'a> {
    mode: u32,
    key: Key,
    center: &'a [f32],
    scale: &'a [f32],
    lower: &'a [f32],
    upper: &'a [f32],
    dirs: &'a [[u32; 32]],
    base_idx: u32,
    num_candidates: usize,
    num_pert: usize,
    radius: f32,
    scramble: bool,
}

impl<'a> DevicePool<'a> {
    #[inline(always)]
    fn from_dispatch(
        dispatch: &abi::PoolDispatch,
        center: &'a [f32],
        scale: &'a [f32],
        lower: &'a [f32],
        upper: &'a [f32],
        dirs: &'a [[u32; 32]],
    ) -> Self {
        Self {
            mode: dispatch.mode,
            key: Key(dispatch.key_hi, dispatch.key_lo),
            center,
            scale,
            lower,
            upper,
            dirs,
            base_idx: dispatch.base_idx,
            num_candidates: dispatch.num_candidates as usize,
            num_pert: dispatch.num_pert as usize,
            radius: dispatch.radius,
            scramble: dispatch.scramble != 0,
        }
    }

    #[inline(always)]
    fn eval(&self, cand: usize, dim: usize) -> f32 {
        match self.mode {
            abi::MODE_RAASP => pool::eval_raasp(
                self.key,
                self.center,
                self.lower,
                self.upper,
                self.num_pert,
                cand,
                dim,
            ),
            abi::MODE_SOBOL => pool::eval_sobol(
                self.key,
                self.lower,
                self.upper,
                self.dirs,
                self.base_idx,
                self.scramble,
                cand,
                dim,
            ),
            abi::MODE_MASKED => pool::eval_masked(
                self.key,
                self.center,
                self.lower,
                self.upper,
                self.dirs,
                self.base_idx,
                self.num_pert,
                self.scramble,
                cand,
                dim,
            ),
            abi::MODE_UNIFORM => pool::eval_uniform(self.key, self.lower, self.upper, cand, dim),
            abi::MODE_GAUSSIAN => pool::eval_gaussian(
                self.key,
                self.center,
                self.scale,
                Some((self.lower, self.upper)),
                self.radius,
                cand,
                dim,
            ),
            abi::MODE_RADEMACHER => pool::eval_rademacher(
                self.key,
                self.center,
                self.scale,
                Some((self.lower, self.upper)),
                self.radius,
                cand,
                dim,
            ),
            _ => pool::eval_lhd(
                self.key,
                self.lower,
                self.upper,
                self.num_candidates,
                cand,
                dim,
            ),
        }
    }
}

#[inline(always)]
unsafe fn load_tile(
    pool: &DevicePool<'_>,
    weights: &[f32],
    coords: *mut f32,
    w_tile: *mut f32,
    cand: usize,
    base_dim: usize,
    chunk: usize,
) {
    let mut idx = thread::threadIdx_x() as usize;
    while idx < chunk {
        let dim = base_dim + idx;
        let val = pool.eval(cand, dim);
        let weight = if dim < weights.len() {
            weights[dim]
        } else {
            1.0
        };
        unsafe {
            coords.add(idx).write(val);
            w_tile.add(idx).write(weight);
        }
        idx += THREADS as usize;
    }
}

#[inline(always)]
unsafe fn warp_tile(
    rows: &[f32],
    coords: *const f32,
    w_tile: *const f32,
    row_off: usize,
    chunk: usize,
    lane: usize,
) -> f32 {
    let mut sum = 0.0_f32;
    let mut offset = lane;
    while offset < chunk {
        let c = unsafe { coords.add(offset).read() };
        let w = unsafe { w_tile.add(offset).read() };
        let delta = c - rows[row_off + offset];
        sum = delta.mul_add(delta * w, sum);
        offset += 32;
    }
    warp::reduce_sum_f32(sum)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_poolscan(
    rows: &[f32],
    weights: &[f32],
    center: &[f32],
    scale: &[f32],
    lower: &[f32],
    upper: &[f32],
    dirs: &[u32],
    distances: &mut DisjointSlice<f32>,
    indices: &mut DisjointSlice<u32>,
    dispatch: abi::PoolDispatch,
) {
    static mut VALUES: SharedArray<f32, { KNN_THREADS as usize }> = SharedArray::UNINIT;
    static mut INDICES: SharedArray<u32, { KNN_THREADS as usize }> = SharedArray::UNINIT;
    static mut COORDS: SharedArray<f32, CAND_TILE> = SharedArray::UNINIT;
    static mut WTILE: SharedArray<f32, CAND_TILE> = SharedArray::UNINIT;

    let list = thread::blockIdx_x();
    if list >= dispatch.num_candidates * dispatch.tiles {
        return;
    }
    let tid = thread::threadIdx_x();
    let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALUES) };
    let local_indices = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INDICES) };
    let coords = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COORDS) };
    let w_tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WTILE) };

    let cand = (list / dispatch.tiles) as usize;
    let tile = list - (cand as u32) * dispatch.tiles;
    let row = tile * KNN_THREADS + tid;
    let dims = dispatch.num_dim as usize;
    let pool = DevicePool::from_dispatch(
        &dispatch,
        center,
        scale,
        lower,
        upper,
        dirs.as_chunks::<32>().0,
    );

    let mut acc = 0.0_f32;
    let mut base_dim = 0usize;
    while base_dim < dims {
        let chunk = (dims - base_dim).min(CAND_TILE);
        unsafe { load_tile(&pool, weights, coords, w_tile, cand, base_dim, chunk) };
        thread::sync_threads();
        if row < dispatch.history {
            let row_off = row as usize * dims + base_dim;
            let cand_s = unsafe { core::slice::from_raw_parts(coords, chunk) };
            let w_s = unsafe { core::slice::from_raw_parts(w_tile, chunk) };
            acc += ard_dist::<f32>(cand_s, &rows[row_off..row_off + chunk], w_s);
        }
        thread::sync_threads();
        base_dim += CAND_TILE;
    }

    unsafe { init_pairs(values, local_indices, KNN_THREADS) };
    thread::sync_threads();
    if row < dispatch.history {
        unsafe {
            values.add(tid as usize).write(acc);
            local_indices.add(tid as usize).write(row);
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
            dispatch.blocks,
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_poolwarp(
    rows: &[f32],
    weights: &[f32],
    center: &[f32],
    scale: &[f32],
    lower: &[f32],
    upper: &[f32],
    dirs: &[u32],
    distances: &mut DisjointSlice<f32>,
    indices: &mut DisjointSlice<u32>,
    dispatch: abi::PoolDispatch,
) {
    static mut VALUES: SharedArray<f32, { KNN_THREADS as usize }> = SharedArray::UNINIT;
    static mut INDICES: SharedArray<u32, { KNN_THREADS as usize }> = SharedArray::UNINIT;
    static mut COORDS: SharedArray<f32, CAND_TILE> = SharedArray::UNINIT;
    static mut WTILE: SharedArray<f32, CAND_TILE> = SharedArray::UNINIT;

    let list = thread::blockIdx_x();
    if list >= dispatch.num_candidates * dispatch.tiles {
        return;
    }
    let tid = thread::threadIdx_x();
    let warp_idx = tid / 32;
    let lane = warp::lane_id() as usize;
    let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALUES) };
    let local_indices = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INDICES) };
    let coords = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COORDS) };
    let w_tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WTILE) };

    let cand = (list / dispatch.tiles) as usize;
    let tile = list - (cand as u32) * dispatch.tiles;
    let row = tile * KNN_WARPS + warp_idx;
    let dims = dispatch.num_dim as usize;
    let pool = DevicePool::from_dispatch(
        &dispatch,
        center,
        scale,
        lower,
        upper,
        dirs.as_chunks::<32>().0,
    );

    let mut acc = 0.0_f32;
    let mut base_dim = 0usize;
    while base_dim < dims {
        let chunk = (dims - base_dim).min(CAND_TILE);
        unsafe { load_tile(&pool, weights, coords, w_tile, cand, base_dim, chunk) };
        thread::sync_threads();
        if row < dispatch.history {
            let row_off = row as usize * dims + base_dim;
            acc += unsafe { warp_tile(rows, coords, w_tile, row_off, chunk, lane) };
        }
        thread::sync_threads();
        base_dim += CAND_TILE;
    }

    unsafe { init_pairs(values, local_indices, KNN_THREADS) };
    thread::sync_threads();
    if row < dispatch.history && lane == 0 {
        unsafe {
            values.add(warp_idx as usize).write(acc);
            local_indices.add(warp_idx as usize).write(row);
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
            dispatch.blocks,
        );
    }
}

#[inline(always)]
pub(crate) fn run_poolrows(
    selected: &[u32],
    center: &[f32],
    scale: &[f32],
    lower: &[f32],
    upper: &[f32],
    dirs: &[u32],
    rows_out: &mut DisjointSlice<f32>,
    dispatch: abi::PoolDispatch,
) {
    let idx = thread::blockIdx_x() * THREADS + thread::threadIdx_x();
    let total = dispatch.num_arms * dispatch.num_dim;
    if idx >= total || dispatch.num_dim == 0 {
        return;
    }
    let arm = (idx / dispatch.num_dim) as usize;
    let dim = (idx - (arm as u32) * dispatch.num_dim) as usize;
    if arm >= selected.len() {
        return;
    }
    let cand = selected[arm] as usize;
    if cand >= dispatch.num_candidates as usize {
        return;
    }
    let pool = DevicePool::from_dispatch(
        &dispatch,
        center,
        scale,
        lower,
        upper,
        dirs.as_chunks::<32>().0,
    );
    let val = pool.eval(cand, dim);
    unsafe {
        *rows_out.get_unchecked_mut(idx as usize) = val;
    }
}
