use super::fbt_math::contains_leaf;
use super::fbt_types::{FBT_THREADS, PISA_ROUTING_QUERIES, PisaShape};
use cuda_device::warp;
pub(crate) const PISA_LEAF_PAIR: usize = 2;
pub(crate) const PISA_SHARED_KEY_STRIDE: usize = 65;
pub(crate) const PISA_SHARED_KEYS: usize = PISA_LEAF_PAIR * 64 * PISA_SHARED_KEY_STRIDE;

#[inline(always)]
pub(crate) unsafe fn select_query(
    qkv: &[f32],
    query: *mut f32,
    row: u32,
    tid: u32,
    shape: PisaShape,
) {
    let base = (u64::from(row) * u64::from(shape.query_stride)) as usize;
    let mut index = tid as usize;
    while index < PISA_ROUTING_QUERIES {
        unsafe { query.add(index).write(*qkv.get_unchecked(base + index)) };
        index += FBT_THREADS as usize;
    }
}

#[inline(always)]
unsafe fn intermediate_score(
    pyramid: &[f32],
    query: *const f32,
    node: u32,
    level: u32,
    sequence: u32,
    leaves: u32,
    lane: u32,
) -> f32 {
    let child_level = level - 1;
    let child_offset = if child_level == 0 {
        0
    } else {
        (leaves << 1) - ((leaves << 1) >> child_level)
    };
    let nodes = (leaves << 1) - 1;
    let tree = u64::from(sequence) * u64::from(nodes);
    let s0 = ((tree + u64::from(child_offset + (node << 1))) << 6) as usize;
    let s1 = s0 + 64;
    let dim = lane as usize;
    let (k0a, k0b, k1a, k1b) = unsafe {
        (
            *pyramid.get_unchecked(s0 + dim),
            *pyramid.get_unchecked(s0 + dim + 32),
            *pyramid.get_unchecked(s1 + dim),
            *pyramid.get_unchecked(s1 + dim + 32),
        )
    };
    let mut grouped = 0.0_f32;
    let mut head = 0usize;
    while head < 8 {
        let qh = head << 6;
        let (qa, qb) = unsafe { (query.add(qh + dim).read(), query.add(qh + dim + 32).read()) };
        let c0 = warp::reduce_sum_f32(qa * k0a + qb * k0b) * 0.125;
        let c1 = warp::reduce_sum_f32(qa * k1a + qb * k1b) * 0.125;
        let maximum = c0.max(c1);
        grouped += maximum + ((c0 - maximum).exp() + (c1 - maximum).exp()).ln();
        head += 1;
    }
    grouped
}

#[inline(always)]
pub(crate) unsafe fn leaf_score(
    kv: &[f32],
    query: *const f32,
    leaf: u32,
    sequence: u32,
    lane: u32,
    shape: PisaShape,
) -> f32 {
    let first = sequence * shape.context + (leaf << 6);
    let mut grouped = 0.0;
    let mut head = 0usize;
    while head < 8 {
        let query_head = head << 6;
        let mut logits = [0.0_f32; 2];
        let mut token_slot = 0usize;
        while token_slot < 2 {
            let token = lane + ((token_slot as u32) << 5);
            let key = (u64::from(first + token) * u64::from(shape.kv_stride)
                + u64::from(shape.key_offset)) as usize;
            let mut score = 0.0;
            let mut dim = 0usize;
            while dim < 64 {
                score +=
                    unsafe { query.add(query_head + dim).read() * *kv.get_unchecked(key + dim) };
                dim += 1;
            }
            logits[token_slot] = score * 0.125;
            token_slot += 1;
        }
        let maximum = warp::reduce_max_f32(logits[0].max(logits[1]));
        let total = warp::reduce_sum_f32((logits[0] - maximum).exp() + (logits[1] - maximum).exp());
        grouped += maximum + total.ln();
        head += 1;
    }
    grouped
}

#[inline(always)]
pub(crate) unsafe fn shared_pair(
    keys: *const f32,
    query: *const f32,
    key_slot: u32,
    head0: usize,
    lane: u32,
) -> (f32, f32) {
    let key_base = key_slot as usize * 64 * PISA_SHARED_KEY_STRIDE;
    let (q0, q1) = (head0 << 6, (head0 + 1) << 6);
    let (mut a0, mut a1, mut b0, mut b1) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let (t0, t1) = (lane as usize, lane as usize + 32);
    let mut dim = 0usize;
    while dim < 64 {
        let (qv0, qv1) = unsafe { (query.add(q0 + dim).read(), query.add(q1 + dim).read()) };
        let row = key_base + dim * PISA_SHARED_KEY_STRIDE;
        let (kv0, kv1) = unsafe { (keys.add(row + t0).read(), keys.add(row + t1).read()) };
        a0 += qv0 * kv0;
        a1 += qv0 * kv1;
        b0 += qv1 * kv0;
        b1 += qv1 * kv1;
        dim += 1;
    }
    (a0, a1, b0, b1) = (a0 * 0.125, a1 * 0.125, b0 * 0.125, b1 * 0.125);
    let m0 = warp::reduce_max_f32(a0.max(a1));
    let s0 = warp::reduce_sum_f32((a0 - m0).exp() + (a1 - m0).exp());
    let m1 = warp::reduce_max_f32(b0.max(b1));
    let s1 = warp::reduce_sum_f32((b0 - m1).exp() + (b1 - m1).exp());
    (m0 + s0.ln(), m1 + s1.ln())
}

#[inline(always)]
pub(crate) unsafe fn select_score(
    kv: &[f32],
    pyramid: &[f32],
    query: *const f32,
    node: u32,
    level: u32,
    sequence: u32,
    current: u32,
    leaves: u32,
    lane: u32,
    shape: PisaShape,
) -> f32 {
    if node == u32::MAX {
        return f32::NEG_INFINITY;
    }
    let previous = current.saturating_sub(1);
    if contains_leaf(node, level, 0)
        || contains_leaf(node, level, previous)
        || contains_leaf(node, level, current)
    {
        return f32::INFINITY;
    }
    if (node + 1) * (1_u32 << level) - 1 >= current {
        return f32::NEG_INFINITY;
    }
    if level == 0 {
        unsafe { leaf_score(kv, query, node, sequence, lane, shape) }
    } else {
        unsafe { intermediate_score(pyramid, query, node, level, sequence, leaves, lane) }
    }
}

#[inline(always)]
pub(crate) fn select_top(mut score: f32, node: u32, tid: u32) -> u32 {
    let mut my_chosen = u32::MAX;
    let mut slot = 0_u32;
    while slot < 8 {
        let mut best_score = score;
        let mut mask = 8u32;
        while mask > 0 {
            best_score = best_score.max(warp::shuffle_xor_f32(best_score, mask));
            mask >>= 1;
        }
        let mut best_node = if score == best_score && best_score > f32::NEG_INFINITY {
            node
        } else {
            u32::MAX
        };
        let mut mask = 8u32;
        while mask > 0 {
            best_node = best_node.min(warp::shuffle_xor(best_node, mask));
            mask >>= 1;
        }
        if tid == slot {
            my_chosen = best_node;
        }
        if best_node != u32::MAX && node == best_node {
            score = f32::NEG_INFINITY;
        }
        slot += 1;
    }
    my_chosen
}
