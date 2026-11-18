use super::fbt_route::attention_pos;
use super::fbt_types::{
    FBT_THREADS, PISA_CANDIDATES, PISA_ROUTING_QUERIES, PISA_SELECTED, PisaShape,
};
use super::pisa_score::{
    PISA_LEAF_PAIR, PISA_SHARED_KEY_STRIDE, PISA_SHARED_KEYS, select_query, select_score,
    select_top, shared_pair,
};
use cuda_device::{DisjointSlice, SharedArray, thread};

// All callers use one 256-thread block. Shared buffers are sized by the
// PISA constants; every lane participates in both barriers around each tile.
#[inline(always)]
unsafe fn load_keys(
    kv: &[f32],
    keys: *mut f32,
    candidates: *const u32,
    sequence: u32,
    current: u32,
    pair: u32,
    tid: u32,
    shape: PisaShape,
) {
    let previous = current.saturating_sub(1);
    let aligned = ((kv.as_ptr() as usize) & 15) == 0
        && (shape.kv_stride & 3) == 0
        && (shape.key_offset & 3) == 0;
    let mut vec_idx = tid as usize;
    while vec_idx < PISA_LEAF_PAIR * 64 * 16 {
        let key_slot = vec_idx >> 10;
        let local = vec_idx & 1023;
        let token = local >> 4;
        let dim0 = (local & 15) << 2;
        let leaf = unsafe {
            candidates
                .add(pair as usize * PISA_LEAF_PAIR + key_slot)
                .read()
        };
        let scoreable = leaf != u32::MAX && leaf < current && leaf != 0 && leaf != previous;
        let (v0, v1, v2, v3) = if scoreable {
            let source = sequence * shape.context + (leaf << 6) + token as u32;
            let src = (u64::from(source) * u64::from(shape.kv_stride)
                + u64::from(shape.key_offset + dim0 as u32)) as usize;
            if aligned {
                let [a, b, c, d] = unsafe { kv.as_ptr().add(src).cast::<[f32; 4]>().read() };
                (a, b, c, d)
            } else {
                unsafe {
                    (
                        *kv.get_unchecked(src),
                        *kv.get_unchecked(src + 1),
                        *kv.get_unchecked(src + 2),
                        *kv.get_unchecked(src + 3),
                    )
                }
            }
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        let dst = key_slot * 64 * PISA_SHARED_KEY_STRIDE + dim0 * PISA_SHARED_KEY_STRIDE + token;
        unsafe {
            keys.add(dst).write(v0);
            keys.add(dst + PISA_SHARED_KEY_STRIDE).write(v1);
            keys.add(dst + 2 * PISA_SHARED_KEY_STRIDE).write(v2);
            keys.add(dst + 3 * PISA_SHARED_KEY_STRIDE).write(v3);
        }
        vec_idx += FBT_THREADS as usize;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn score_leaves(
    kv: &[f32],
    query: *const f32,
    candidates: *const u32,
    scores: *mut f32,
    keys: *mut f32,
    hscores: *mut f32,
    sequence: u32,
    current: u32,
    tid: u32,
    shape: PisaShape,
) {
    let lane = tid & 31;
    let warp_index = tid >> 5;
    let key_slot = warp_index >> 2;
    let head0 = ((warp_index & 3) << 1) as usize;
    let previous = current.saturating_sub(1);
    let mut pair = 0u32;
    while pair < (PISA_CANDIDATES / PISA_LEAF_PAIR) as u32 {
        unsafe { load_keys(kv, keys, candidates, sequence, current, pair, tid, shape) };
        thread::sync_threads();
        let slot = pair * PISA_LEAF_PAIR as u32 + key_slot;
        let leaf = unsafe { candidates.add(slot as usize).read() };
        if leaf != u32::MAX && leaf < current && leaf != 0 && leaf != previous {
            let (s0, s1) = unsafe { shared_pair(keys, query, key_slot, head0, lane) };
            if lane == 0 {
                let hb = (key_slot as usize) * 8 + head0;
                unsafe {
                    hscores.add(hb).write(s0);
                    hscores.add(hb + 1).write(s1);
                }
            }
        }
        thread::sync_threads();
        if tid < PISA_LEAF_PAIR as u32 {
            let s = pair * PISA_LEAF_PAIR as u32 + tid;
            let lf = unsafe { candidates.add(s as usize).read() };
            let score = if lf == u32::MAX || lf > current {
                f32::NEG_INFINITY
            } else if lf == 0 || lf == previous || lf == current {
                f32::INFINITY
            } else {
                let hb = (tid as usize) * 8;
                let mut sum = 0.0_f32;
                let mut h = 0usize;
                while h < 8 {
                    sum += unsafe { hscores.add(hb + h).read() };
                    h += 1;
                }
                sum
            };
            unsafe { scores.add(s as usize).write(score) };
        }
        thread::sync_threads();
        pair += 1;
    }
}

#[inline(always)]
unsafe fn score_nodes(
    kv: &[f32],
    pyramid: &[f32],
    query: *const f32,
    candidates: *const u32,
    scores: *mut f32,
    sequence: u32,
    current: u32,
    level: u32,
    tid: u32,
    shape: PisaShape,
) {
    let lane = tid & 31;
    let mut slot = tid >> 5;
    while slot < PISA_CANDIDATES as u32 {
        let node = unsafe { candidates.add(slot as usize).read() };
        let score = unsafe {
            select_score(
                kv,
                pyramid,
                query,
                node,
                level,
                sequence,
                current,
                shape.context >> 6,
                lane,
                shape,
            )
        };
        if lane == 0 {
            unsafe { scores.add(slot as usize).write(score) };
        }
        slot += FBT_THREADS >> 5;
    }
}

#[inline(always)]
unsafe fn choose(candidates: *const u32, scores: *const f32, chosen: *mut u32, tid: u32) {
    if tid >= 32 {
        return;
    }
    let node = if tid < PISA_CANDIDATES as u32 {
        unsafe { candidates.add(tid as usize).read() }
    } else {
        u32::MAX
    };
    let score = if tid < PISA_CANDIDATES as u32 {
        unsafe { scores.add(tid as usize).read() }
    } else {
        f32::NEG_INFINITY
    };
    let selected = select_top(score, node, tid);
    if tid < PISA_SELECTED as u32 {
        unsafe { chosen.add(tid as usize).write(selected) };
    }
}

#[inline(always)]
unsafe fn expand(candidates: *mut u32, chosen: *const u32, tid: u32) {
    if tid < PISA_CANDIDATES as u32 {
        let parent = unsafe { chosen.add((tid >> 1) as usize).read() };
        let child = if parent == u32::MAX {
            u32::MAX
        } else {
            (parent << 1) | (tid & 1)
        };
        unsafe { candidates.add(tid as usize).write(child) };
    }
}

#[inline(always)]
pub(crate) fn run_select(
    qkv: &[f32],
    kv: &[f32],
    pyramid: &[f32],
    blocks: &mut DisjointSlice<u32>,
    shape: PisaShape,
) {
    static mut QUERY: SharedArray<f32, PISA_ROUTING_QUERIES> = SharedArray::UNINIT;
    static mut CANDIDATES: SharedArray<u32, PISA_CANDIDATES> = SharedArray::UNINIT;
    static mut SCORES: SharedArray<f32, PISA_CANDIDATES> = SharedArray::UNINIT;
    static mut CHOSEN: SharedArray<u32, PISA_SELECTED> = SharedArray::UNINIT;
    static mut KEYS: SharedArray<f32, PISA_SHARED_KEYS> = SharedArray::UNINIT;
    static mut HSCORES: SharedArray<f32, 16> = SharedArray::UNINIT;
    let (row, tid) = (thread::blockIdx_x(), thread::threadIdx_x());
    if row >= shape.rows {
        return;
    }
    let (query, candidates, scores, chosen, keys, hscores) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut QUERY),
            SharedArray::as_raw_mut_ptr(&raw mut CANDIDATES),
            SharedArray::as_raw_mut_ptr(&raw mut SCORES),
            SharedArray::as_raw_mut_ptr(&raw mut CHOSEN),
            SharedArray::as_raw_mut_ptr(&raw mut KEYS),
            SharedArray::as_raw_mut_ptr(&raw mut HSCORES),
        )
    };
    unsafe { select_query(qkv, query, row, tid, shape) };
    if tid < PISA_CANDIDATES as u32 {
        unsafe { candidates.add(tid as usize).write(tid) };
    }
    thread::sync_threads();
    let (sequence, position) = unsafe { attention_pos(row, shape) };
    let current = position >> 6;
    let leaves = shape.context >> 6;
    let mut level = leaves.trailing_zeros() - 4;
    loop {
        if level == 0 {
            unsafe {
                score_leaves(
                    kv, query, candidates, scores, keys, hscores, sequence, current, tid, shape,
                )
            };
        } else {
            unsafe {
                score_nodes(
                    kv, pyramid, query, candidates, scores, sequence, current, level, tid, shape,
                )
            };
        }
        thread::sync_threads();
        unsafe { choose(candidates, scores, chosen, tid) };
        thread::sync_threads();
        if level == 0 {
            if tid < PISA_SELECTED as u32 {
                unsafe {
                    *blocks.get_unchecked_mut(((row << 3) + tid) as usize) =
                        chosen.add(tid as usize).read()
                };
            }
            break;
        }
        unsafe { expand(candidates, chosen, tid) };
        thread::sync_threads();
        level -= 1;
    }
}
