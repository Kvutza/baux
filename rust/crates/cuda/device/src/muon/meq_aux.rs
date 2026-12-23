use baux::semantics::muon::{MEQ_FLOOR, Shape, Step};
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::ptx::{bits, block_sum};

#[inline(always)]
pub(super) fn col_rms(
    gradient: &[f32],
    momentum: &mut DisjointSlice<f32>,
    col_inv: &mut DisjointSlice<f32>,
    shape: Shape,
    step: Step,
) {
    let col = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if col >= shape.cols {
        return;
    }
    let beta = step.momentum;
    let m_ptr = momentum.as_mut_ptr();
    let mut acc = 0.0_f32;
    let mut r = 0u32;
    unsafe {
        while r < shape.rows {
            let idx = (r as usize) * (shape.cols as usize) + (col as usize);
            let b = beta.mul_add(m_ptr.add(idx).read(), gradient[idx]);
            m_ptr.add(idx).write(b);
            acc = b.mul_add(b, acc);
            r += 1;
        }
        let rms = (acc / (shape.rows as f32)).sqrt();
        *col_inv.get_unchecked_mut(col as usize) = if rms > MEQ_FLOOR { 1.0 / rms } else { 0.0 };
    }
}

#[inline(always)]
pub(super) fn row_rms(
    momentum: &[f32],
    col_inv: &[f32],
    row_inv: &mut DisjointSlice<f32>,
    shape: Shape,
) {
    static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    let r = thread::blockIdx_x();
    if r >= shape.rows {
        return;
    }
    let tid = thread::threadIdx_x();
    let row_base = (r as usize) * (shape.cols as usize);
    let mut acc = 0.0_f32;
    let mut c = tid;
    while c < shape.cols {
        let u = momentum[row_base + c as usize] * col_inv[c as usize];
        acc = u.mul_add(u, acc);
        c += 256;
    }
    unsafe {
        let total = block_sum(SharedArray::as_raw_mut_ptr(&raw mut SUMS), tid, acc);
        if tid == 0 {
            let rms = (total / (shape.cols as f32)).sqrt();
            *row_inv.get_unchecked_mut(r as usize) = if rms > MEQ_FLOOR { 1.0 / rms } else { 0.0 };
        }
    }
}

#[inline(always)]
pub(super) fn apply(
    momentum: &[f32],
    col_inv: &[f32],
    row_inv: &[f32],
    master: &mut DisjointSlice<f32>,
    weights: &mut DisjointSlice<u16>,
    shape: Shape,
    step: Step,
) {
    let total = shape.rows * shape.cols;
    let gid = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if gid >= total {
        return;
    }
    let r = gid / shape.cols;
    let c = gid - r * shape.cols;
    let idx = gid as usize;
    let u = momentum[idx] * col_inv[c as usize] * row_inv[r as usize];
    let decay = (-step.rate).mul_add(step.decay, 1.0);
    let step_scale = -step.rate * step.scale;
    unsafe {
        let val = step_scale.mul_add(u, decay * master.as_mut_ptr().add(idx).read());
        *master.get_unchecked_mut(idx) = val;
        *weights.get_unchecked_mut(idx) = bits(val);
    }
}

#[inline(always)]
pub(super) fn vec_mom(
    gradient: &[f32],
    momentum: &mut DisjointSlice<f32>,
    partials: &mut DisjointSlice<f32>,
    count: u32,
    step: Step,
) {
    static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    let group = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let first = group * 8192;
    if first >= count {
        return;
    }
    let end = (first + 8192).min(count);
    let beta = step.momentum;
    let m_ptr = momentum.as_mut_ptr();
    let mut sum = 0.0_f32;
    let mut j = first + tid;
    unsafe {
        while j < end {
            let idx = j as usize;
            let b = beta.mul_add(m_ptr.add(idx).read(), gradient[idx]);
            m_ptr.add(idx).write(b);
            sum = b.mul_add(b, sum);
            j += 256;
        }
        let total = block_sum(SharedArray::as_raw_mut_ptr(&raw mut SUMS), tid, sum);
        if tid == 0 {
            *partials.get_unchecked_mut(group as usize) = total;
        }
    }
}

#[inline(always)]
pub(super) fn vec_norm(partials: &[f32], norm: &mut DisjointSlice<f32>, count: u32) {
    static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let chunks = count.div_ceil(8192);
    let mut sum = 0.0_f32;
    let mut i = tid;
    while i < chunks {
        sum += partials[i as usize];
        i += 256;
    }
    unsafe {
        let total = block_sum(SharedArray::as_raw_mut_ptr(&raw mut SUMS), tid, sum);
        if tid == 0 {
            let rms = (total / (count as f32)).sqrt();
            *norm.get_unchecked_mut(0) = if rms > MEQ_FLOOR { 1.0 / rms } else { 0.0 };
        }
    }
}

#[inline(always)]
pub(super) fn vec_apply(
    momentum: &[f32],
    norm: &[f32],
    master: &mut DisjointSlice<f32>,
    weights: &mut DisjointSlice<u16>,
    count: u32,
    step: Step,
) {
    let gid = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if gid >= count {
        return;
    }
    let idx = gid as usize;
    let decay = (-step.rate).mul_add(step.decay, 1.0);
    let step_scale = -step.rate * step.scale * norm[0];
    unsafe {
        let val = step_scale.mul_add(momentum[idx], decay * master.as_mut_ptr().add(idx).read());
        *master.get_unchecked_mut(idx) = val;
        *weights.get_unchecked_mut(idx) = bits(val);
    }
}
