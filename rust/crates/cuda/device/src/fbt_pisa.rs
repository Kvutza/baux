use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::fbt_math::sigmoid;
use super::fbt_route;
use super::fbt_types::{
    FBT_THREADS, PISA_GROUP_HEADS, PISA_HEAD_SCORES, PISA_QUERIES, PISA_SCORES, PISA_SELECTED,
    PISA_VALUES, PISA_WIDTH, PisaShape, RouteShape,
};

/// Zero-SMEM, zero-barrier warp-level Top-4 router (8 rows per 256-thread CTA,
/// exact tie-breaking `score > best || (score == best && id < best_id)`).
#[inline(always)]
pub(crate) fn run_routetopk(
    scores_input: &[f32],
    mut experts_output: DisjointSlice<u32>,
    mut weights_output: DisjointSlice<f32>,
    mut margin_output: DisjointSlice<f32>,
    shape: RouteShape,
) {
    let tid = thread::threadIdx_x();
    let (warp_id, lane) = (tid >> 5, tid & 31);
    let row = thread::blockIdx_x() * 8 + warp_id;
    if row >= shape.rows {
        return;
    }
    let base = (row * shape.experts) as usize;
    let mut vals = [f32::NEG_INFINITY; 4];
    for s in 0..4usize {
        let e = lane + (s as u32) * 32;
        if e < shape.experts {
            vals[s] = unsafe { *scores_input.get_unchecked(base + e as usize) };
        }
    }
    let (mut best_s, mut best_id) = ([0.0_f32; 4], [0_u32; 4]);
    for pos in 0..4usize {
        let (mut bs, mut bi) = (vals[0], lane);
        for k in 1..4usize {
            if vals[k] > bs {
                (bs, bi) = (vals[k], lane + (k as u32) * 32);
            }
        }
        let mut mask = 16u32;
        while mask > 0 {
            let (os, oi) = (warp::shuffle_xor_f32(bs, mask), warp::shuffle_xor(bi, mask));
            if os > bs || (os == bs && oi < bi) {
                (bs, bi) = (os, oi);
            }
            mask >>= 1;
        }
        (best_s[pos], best_id[pos]) = (bs, bi);
        if (bi & 31) == lane && ((bi >> 5) as usize) < 4 {
            vals[(bi >> 5) as usize] = f32::NEG_INFINITY;
        }
    }
    if lane == 0 {
        let denom = (sigmoid(best_s[0]) + sigmoid(best_s[1]) + sigmoid(best_s[2])).max(1.0e-20);
        for r in 0..shape.top_k {
            let dst = (row * shape.top_k + r) as usize;
            unsafe {
                *experts_output.get_unchecked_mut(dst) = best_id[r as usize];
                *weights_output.get_unchecked_mut(dst) = sigmoid(best_s[r as usize]) / denom;
            }
        }
        unsafe { *margin_output.get_unchecked_mut(row as usize) = best_s[2] - best_s[3] };
    }
}

#[inline(always)]
pub(crate) fn run_attention(
    qkv: &[f32],
    kv: &[f32],
    blocks: &[u32],
    output: DisjointSlice<f32>,
    shape: PisaShape,
) {
    static mut SCORES: SharedArray<f32, PISA_SCORES> = SharedArray::UNINIT;
    static mut REDUCTION: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut QUERY: SharedArray<f32, PISA_WIDTH> = SharedArray::UNINIT;
    static mut BLOCKS: SharedArray<u32, PISA_SELECTED> = SharedArray::UNINIT;
    let group = thread::blockIdx_x();
    let row = group / shape.heads;
    let head = group % shape.heads;
    let tid = thread::threadIdx_x();
    if row >= shape.rows {
        return;
    }
    let (sequence, position) = unsafe { fbt_route::attention_pos(row, shape) };
    let scores = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCORES) };
    let reduction = unsafe { SharedArray::as_raw_mut_ptr(&raw mut REDUCTION) };
    let query = unsafe { SharedArray::as_raw_mut_ptr(&raw mut QUERY) };
    let selected_blocks = unsafe { SharedArray::as_raw_mut_ptr(&raw mut BLOCKS) };
    let selected_tokens = shape.selected << 6;
    unsafe {
        fbt_route::attention_load(qkv, blocks, query, selected_blocks, row, head, tid, shape)
    };
    thread::sync_threads();
    let lane = tid % 32;
    let mut local = tid / 32;
    while local < selected_tokens {
        let score = unsafe {
            fbt_route::attention_dot(
                query,
                kv,
                selected_blocks,
                lane,
                local,
                sequence,
                position,
                shape,
            )
        };
        if lane == 0 {
            unsafe { scores.add(local as usize).write(score) };
        }
        local += 8;
    }
    thread::sync_threads();
    let total = unsafe { fbt_route::attention_norm(scores, reduction, tid, selected_tokens) };
    let dim = tid & 63;
    let groups = FBT_THREADS >> 6;
    let value = unsafe {
        fbt_route::attention_values(
            scores,
            kv,
            selected_blocks,
            dim,
            tid,
            sequence,
            position,
            groups,
            selected_tokens,
            shape,
        )
    };
    thread::sync_threads();
    unsafe { reduction.add(tid as usize).write(value) };
    thread::sync_threads();
    unsafe { fbt_route::attention_head(reduction, output, tid, row, head, total, groups, shape) };
}

#[inline(always)]
pub(crate) fn run_multihead(
    qkv: &[f32],
    kv: &[f32],
    blocks: &[u32],
    output: DisjointSlice<f32>,
    shape: PisaShape,
) {
    static mut SCORES: SharedArray<f32, PISA_HEAD_SCORES> = SharedArray::UNINIT;
    static mut QUERIES: SharedArray<f32, PISA_QUERIES> = SharedArray::UNINIT;
    static mut VALUES: SharedArray<f32, PISA_VALUES> = SharedArray::UNINIT;
    static mut BLOCKS: SharedArray<u32, PISA_SELECTED> = SharedArray::UNINIT;
    static mut TOTALS: SharedArray<f32, PISA_GROUP_HEADS> = SharedArray::UNINIT;
    let row = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    if row >= shape.rows {
        return;
    }
    let lane = tid & 31;
    let warp_index = tid >> 5;
    let scores = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCORES) };
    let queries = unsafe { SharedArray::as_raw_mut_ptr(&raw mut QUERIES) };
    let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALUES) };
    let selected_blocks = unsafe { SharedArray::as_raw_mut_ptr(&raw mut BLOCKS) };
    let totals = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TOTALS) };
    unsafe {
        fbt_route::multihead_init(qkv, blocks, queries, selected_blocks, row, tid, shape);
    }
    thread::sync_threads();
    let selected_tokens = shape.selected << 6;
    let (sequence, position) = unsafe { fbt_route::attention_pos(row, shape) };
    let mut local = warp_index;
    while local < selected_tokens {
        unsafe {
            fbt_route::multihead_step(
                scores,
                queries,
                kv,
                selected_blocks,
                lane,
                local,
                sequence,
                position,
                shape,
            )
        };
        local += 8;
    }
    thread::sync_threads();
    unsafe { fbt_route::multihead_norm(scores, totals, warp_index, lane, selected_tokens) };
    thread::sync_threads();
    let dim = tid & 63;
    let group = tid >> 6;
    let groups = FBT_THREADS >> 6;
    unsafe {
        fbt_route::multihead_accum(
            scores,
            values,
            kv,
            selected_blocks,
            dim,
            group,
            groups,
            tid,
            sequence,
            position,
            selected_tokens,
            shape,
        )
    };
    thread::sync_threads();
    unsafe { fbt_route::multihead_write(values, totals, output, row, tid) };
}
