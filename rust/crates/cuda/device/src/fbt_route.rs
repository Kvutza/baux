use super::fbt::{FBT_THREADS, PisaShape};
use super::fbt_math::{reduce_max, reduce_sum};
use super::fbt_types::PISA_GROUP_HEADS;
use cuda_device::{DisjointSlice, warp};

#[inline(always)]
pub unsafe fn attention_load(
    qkv: &[f32],
    blocks: &[u32],
    query: *mut f32,
    selected_blocks: *mut u32,
    row: u32,
    head: u32,
    tid: u32,
    shape: PisaShape,
) {
    if tid < 64 {
        let q = u64::from(row) * u64::from(shape.query_stride) + u64::from((head << 6) + tid);
        query
            .add(tid as usize)
            .write(*qkv.get_unchecked(q as usize));
    }
    if tid < shape.selected {
        selected_blocks
            .add(tid as usize)
            .write(*blocks.get_unchecked((row * shape.selected + tid) as usize));
    }
}

#[inline(always)]
pub unsafe fn attention_pos(row: u32, shape: PisaShape) -> (u32, u32) {
    let mask = shape.context - 1;
    let sequence = row >> shape.context.trailing_zeros();
    let absolute = shape.query_start + (row & mask);
    let position = (absolute | shape.visibility.saturating_sub(1)).min(mask);
    (sequence, position)
}

#[inline(always)]
pub unsafe fn attention_dot(
    query: *mut f32,
    kv: &[f32],
    selected_blocks: *mut u32,
    lane: u32,
    local: u32,
    sequence: u32,
    position: u32,
    shape: PisaShape,
) -> f32 {
    let slot = local >> 6;
    let within = local & 63;
    let block = selected_blocks.add(slot as usize).read();
    let source_position = block.saturating_mul(64) + within;
    let valid = block != u32::MAX && source_position <= position;
    let dot = if valid {
        let source = sequence * shape.context + source_position;
        let base = (u64::from(source) * u64::from(shape.kv_stride)
            + u64::from(shape.key_offset + lane)) as usize;
        query.add(lane as usize).read() * *kv.get_unchecked(base)
            + query.add((lane + 32) as usize).read() * *kv.get_unchecked(base + 32)
    } else {
        0.0_f32
    };
    let dot = warp::reduce_sum_f32(dot);
    if valid {
        dot * 0.125
    } else {
        f32::NEG_INFINITY
    }
}

#[inline(always)]
pub unsafe fn attention_value(
    scores: *mut f32,
    kv: &[f32],
    selected_blocks: *mut u32,
    dim: u32,
    index: u32,
    sequence: u32,
    position: u32,
    shape: PisaShape,
) -> f32 {
    let slot = index >> 6;
    let within = index & 63;
    let block = selected_blocks.add(slot as usize).read();
    let source_position = block.saturating_mul(64) + within;
    if block != u32::MAX && source_position <= position {
        let source = sequence * shape.context + source_position;
        let v = (u64::from(source) * u64::from(shape.kv_stride)
            + u64::from(shape.key_offset + 64 + dim)) as usize;
        scores.add(index as usize).read() * *kv.get_unchecked(v)
    } else {
        0.0
    }
}

#[inline(always)]
pub unsafe fn attention_values(
    scores: *mut f32,
    kv: &[f32],
    selected_blocks: *mut u32,
    dim: u32,
    tid: u32,
    sequence: u32,
    position: u32,
    groups: u32,
    selected_tokens: u32,
    shape: PisaShape,
) -> f32 {
    let mut value = 0.0;
    let mut index = tid >> 6;
    while index < selected_tokens {
        value += attention_value(
            scores,
            kv,
            selected_blocks,
            dim,
            index,
            sequence,
            position,
            shape,
        );
        index += groups;
    }
    value
}

#[inline(always)]
pub unsafe fn attention_norm(
    scores: *mut f32,
    reduction: *mut f32,
    tid: u32,
    selected_tokens: u32,
) -> f32 {
    let first = if tid < selected_tokens {
        scores.add(tid as usize).read()
    } else {
        f32::NEG_INFINITY
    };
    let second_idx = tid + FBT_THREADS;
    let second = if second_idx < selected_tokens {
        scores.add(second_idx as usize).read()
    } else {
        f32::NEG_INFINITY
    };
    reduction.add(tid as usize).write(first.max(second));
    let maximum = reduce_max(reduction);
    let mut subtotal = 0.0;
    let mut index = tid;
    while index <= second_idx {
        if index < selected_tokens {
            let score = scores.add(index as usize).read();
            let probability = if score.is_finite() {
                (score - maximum).exp()
            } else {
                0.0
            };
            scores.add(index as usize).write(probability);
            subtotal += probability;
        }
        index += FBT_THREADS;
    }
    reduction.add(tid as usize).write(subtotal);
    reduce_sum(reduction).max(f32::MIN_POSITIVE)
}

#[inline(always)]
pub unsafe fn attention_head(
    reduction: *mut f32,
    mut output: DisjointSlice<f32>,
    tid: u32,
    row: u32,
    head: u32,
    total: f32,
    groups: u32,
    shape: PisaShape,
) {
    if tid < 64 {
        let mut sum = 0.0;
        let mut group = 0;
        while group < groups {
            sum += reduction.add(((group << 6) + tid) as usize).read();
            group += 1;
        }
        let destination = (u64::from(row) * u64::from(shape.query_width())
            + u64::from((head << 6) + tid)) as usize;
        *output.get_unchecked_mut(destination) = sum / total;
    }
}

#[inline(always)]
pub unsafe fn multihead_step(
    scores: *mut f32,
    queries: *mut f32,
    kv: &[f32],
    selected_blocks: *mut u32,
    lane: u32,
    local: u32,
    sequence: u32,
    position: u32,
    shape: PisaShape,
) {
    let slot = local >> 6;
    let within = local & 63;
    let block = selected_blocks.add(slot as usize).read();
    let source_pos = block.saturating_mul(64) + within;
    let valid = block != u32::MAX && source_pos <= position;
    let source = sequence * shape.context + source_pos;
    let (key0, key1) = if valid {
        let base =
            u64::from(source) * u64::from(shape.kv_stride) + u64::from(shape.key_offset + lane);
        let i0 = base as usize;
        let i1 = i0 + 32;
        (*kv.get_unchecked(i0), *kv.get_unchecked(i1))
    } else {
        (0.0, 0.0)
    };
    let _selected_tokens = shape.selected << 6;
    let mut head = 0;
    while head < PISA_GROUP_HEADS as u32 {
        let query = head << 6;
        let dot = queries.add((query + lane) as usize).read() * key0
            + queries.add((query + lane + 32) as usize).read() * key1;
        let dot = warp::reduce_sum_f32(dot);
        if lane == 0 {
            let score = if valid {
                dot * 0.125
            } else {
                f32::NEG_INFINITY
            };
            scores.add(((head << 9) + local) as usize).write(score);
        }
        head += 1;
    }
}

#[inline(always)]
pub unsafe fn multihead_norm(
    scores: *mut f32,
    totals: *mut f32,
    head: u32,
    lane: u32,
    selected_tokens: u32,
) {
    let head_base = head << 9;
    let mut maximum = f32::NEG_INFINITY;
    let mut index = lane;
    while index < selected_tokens {
        maximum = maximum.max(scores.add((head_base + index) as usize).read());
        index += 32;
    }
    let mut offset = 16;
    while offset > 0 {
        maximum = maximum.max(warp::shuffle_xor_f32(maximum, offset));
        offset /= 2;
    }
    let mut subtotal = 0.0;
    index = lane;
    while index < selected_tokens {
        let address = (head_base + index) as usize;
        let score = scores.add(address).read();
        let probability = if score.is_finite() {
            (score - maximum).exp()
        } else {
            0.0
        };
        scores.add(address).write(probability);
        subtotal += probability;
        index += 32;
    }
    let total = warp::reduce_sum_f32(subtotal).max(f32::MIN_POSITIVE);
    if lane == 0 {
        totals.add(head as usize).write(total);
    }
}

#[inline(always)]
pub unsafe fn multihead_init(
    qkv: &[f32],
    blocks: &[u32],
    queries: *mut f32,
    selected_blocks: *mut u32,
    row: u32,
    tid: u32,
    shape: PisaShape,
) {
    let q_row = u64::from(row) * u64::from(shape.query_stride);
    let q0 = (q_row + u64::from(tid)) as usize;
    let q1 = q0 + 256;
    queries.add(tid as usize).write(*qkv.get_unchecked(q0));
    queries
        .add(tid as usize + 256)
        .write(*qkv.get_unchecked(q1));
    if tid < 8 {
        selected_blocks
            .add(tid as usize)
            .write(*blocks.get_unchecked(((row << 3) + tid) as usize));
    }
}

#[inline(always)]
pub unsafe fn multihead_accum(
    scores: *mut f32,
    values: *mut f32,
    kv: &[f32],
    selected_blocks: *mut u32,
    dim: u32,
    group: u32,
    groups: u32,
    tid: u32,
    sequence: u32,
    position: u32,
    selected_tokens: u32,
    shape: PisaShape,
) {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let mut index = group;
    while index < selected_tokens {
        let slot = index >> 6;
        let within = index & 63;
        let block = selected_blocks.add(slot as usize).read();
        let source_position = block.saturating_mul(64) + within;
        if block != u32::MAX && source_position <= position {
            let source = sequence * shape.context + source_position;
            let value_index = u64::from(source) * u64::from(shape.kv_stride)
                + u64::from(shape.key_offset + 64 + dim);
            let value = *kv.get_unchecked(value_index as usize);
            let idx = index as usize;
            s0 += scores.add(idx).read() * value;
            s1 += scores.add(idx + 512).read() * value;
            s2 += scores.add(idx + 1024).read() * value;
            s3 += scores.add(idx + 1536).read() * value;
            s4 += scores.add(idx + 2048).read() * value;
            s5 += scores.add(idx + 2560).read() * value;
            s6 += scores.add(idx + 3072).read() * value;
            s7 += scores.add(idx + 3584).read() * value;
        }
        index += groups;
    }
    let t = tid as usize;
    values.add(t).write(s0);
    values.add(t + 256).write(s1);
    values.add(t + 512).write(s2);
    values.add(t + 768).write(s3);
    values.add(t + 1024).write(s4);
    values.add(t + 1280).write(s5);
    values.add(t + 1536).write(s6);
    values.add(t + 1792).write(s7);
}

#[inline(always)]
pub unsafe fn multihead_write(
    values: *mut f32,
    totals: *mut f32,
    mut output: DisjointSlice<f32>,
    row: u32,
    tid: u32,
) {
    let (dim, h0) = (tid & 63, tid >> 6);
    let mut step = 0u32;
    while step < 2 {
        let head = h0 + (step << 2);
        let base = ((head << 8) + dim) as usize;
        let sum = values.add(base).read()
            + values.add(base + 64).read()
            + values.add(base + 128).read()
            + values.add(base + 192).read();
        let destination = ((u64::from(row) << 9) + u64::from((head << 6) + dim)) as usize;
        let total = totals.add(head as usize).read();
        *output.get_unchecked_mut(destination) = sum / total;
        step += 1;
    }
}
