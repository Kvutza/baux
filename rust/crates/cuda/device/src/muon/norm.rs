use baux::semantics::muon::{Shape, Step};
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::ptx::{bits, block_sum, half, load_h4, load_v4, store_h4, store_v4};

#[inline(always)]
pub(super) fn init(
    weights: &[u16],
    master: &mut DisjointSlice<f32>,
    momentum: &mut DisjointSlice<f32>,
    count: u32,
) {
    let base = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= count {
        return;
    }
    let w_ptr = weights.as_ptr();
    let m_ptr = master.as_mut_ptr();
    let v_ptr = momentum.as_mut_ptr();
    unsafe {
        if base + 4 <= count
            && ((w_ptr as usize) & 7) == 0
            && ((m_ptr as usize) & 15) == 0
            && ((v_ptr as usize) & 15) == 0
        {
            let vals = load_h4(w_ptr.add(base as usize));
            store_v4(m_ptr.add(base as usize), vals);
            store_v4(v_ptr.add(base as usize), [0.0; 4]);
        } else {
            let mut j = base;
            let limit = (base + 4).min(count);
            while j < limit {
                *master.get_unchecked_mut(j as usize) = half(weights[j as usize]);
                *momentum.get_unchecked_mut(j as usize) = 0.0;
                j += 1;
            }
        }
    }
}

#[inline(always)]
pub(super) fn adam_init(
    weights: &[u16],
    master: &mut DisjointSlice<f32>,
    first: &mut DisjointSlice<f32>,
    second: &mut DisjointSlice<f32>,
    count: u32,
) {
    let base = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= count {
        return;
    }
    let w_ptr = weights.as_ptr();
    let m_ptr = master.as_mut_ptr();
    let f_ptr = first.as_mut_ptr();
    let s_ptr = second.as_mut_ptr();
    unsafe {
        if base + 4 <= count
            && ((w_ptr as usize) & 7) == 0
            && ((m_ptr as usize) & 15) == 0
            && ((f_ptr as usize) & 15) == 0
            && ((s_ptr as usize) & 15) == 0
        {
            let vals = load_h4(w_ptr.add(base as usize));
            store_v4(m_ptr.add(base as usize), vals);
            store_v4(f_ptr.add(base as usize), [0.0; 4]);
            store_v4(s_ptr.add(base as usize), [0.0; 4]);
        } else {
            let mut j = base;
            let limit = (base + 4).min(count);
            while j < limit {
                *master.get_unchecked_mut(j as usize) = half(weights[j as usize]);
                *first.get_unchecked_mut(j as usize) = 0.0;
                *second.get_unchecked_mut(j as usize) = 0.0;
                j += 1;
            }
        }
    }
}

#[inline(always)]
unsafe fn mom_vec4(
    g_mat: *mut f32,
    m_mat: *mut f32,
    first: u32,
    vec_end: u32,
    tid: u32,
    beta: f32,
    one_m: f32,
) -> f32 {
    let mut value = 0.0_f32;
    let mut j = first + tid * 4;
    while j < vec_end {
        let g = load_v4(g_mat.add(j as usize));
        let mo = load_v4(m_mat.add(j as usize));
        let mut mn = [0.0_f32; 4];
        let mut vn = [0.0_f32; 4];
        let mut k = 0usize;
        while k < 4 {
            let gs = one_m * g[k];
            let mk = beta.mul_add(mo[k], gs);
            let vk = beta.mul_add(mk, gs);
            mn[k] = mk;
            vn[k] = vk;
            value = vk.mul_add(vk, value);
            k += 1;
        }
        store_v4(m_mat.add(j as usize), mn);
        store_v4(g_mat.add(j as usize), vn);
        j += 1024;
    }
    value
}

#[inline(always)]
unsafe fn mom_scalar(
    g_mat: *mut f32,
    m_mat: *mut f32,
    start: u32,
    end: u32,
    tid: u32,
    beta: f32,
    one_m: f32,
) -> f32 {
    let mut value = 0.0_f32;
    let mut j = start + tid;
    while j < end {
        let idx = j as usize;
        let g = g_mat.add(idx).read();
        let gs = one_m * g;
        let m = beta.mul_add(m_mat.add(idx).read(), gs);
        m_mat.add(idx).write(m);
        let v = beta.mul_add(m, gs);
        g_mat.add(idx).write(v);
        value = v.mul_add(v, value);
        j += 256;
    }
    value
}

#[inline(always)]
pub(super) fn momentum(
    gradient: &mut DisjointSlice<f32>,
    momentum: &mut DisjointSlice<f32>,
    partials: &mut DisjointSlice<f32>,
    shape: Shape,
    step: Step,
) {
    static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    let group = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let size = shape.rows * shape.cols;
    let chunks = size.div_ceil(8192);
    let matrix = group / chunks;
    if matrix >= shape.batch {
        return;
    }
    let first = (group % chunks) * 8192;
    let end = (first + 8192).min(size);
    let mat_off = (matrix as usize) * (size as usize);
    let g_mat = unsafe { gradient.as_mut_ptr().add(mat_off) };
    let m_mat = unsafe { momentum.as_mut_ptr().add(mat_off) };
    let beta = step.momentum;
    let one_m = 1.0 - beta;
    let value = unsafe {
        if (((g_mat.add(first as usize)) as usize) & 15) == 0
            && (((m_mat.add(first as usize)) as usize) & 15) == 0
        {
            let vec_end = first + ((end - first) & !3u32);
            mom_vec4(g_mat, m_mat, first, vec_end, tid, beta, one_m)
                + mom_scalar(g_mat, m_mat, vec_end, end, tid, beta, one_m)
        } else {
            mom_scalar(g_mat, m_mat, first, end, tid, beta, one_m)
        }
    };
    let result = unsafe { block_sum(SharedArray::as_raw_mut_ptr(&raw mut SUMS), tid, value) };
    if tid == 0 {
        unsafe {
            *partials.get_unchecked_mut(group as usize) = result;
        }
    }
}

#[inline(always)]
pub(super) fn norm(partials: &[f32], norms: &mut DisjointSlice<f32>, shape: Shape, step: Step) {
    static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    let matrix = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    if matrix >= shape.batch {
        return;
    }
    let chunks = (shape.rows * shape.cols).div_ceil(8192);
    let mut value = 0.0_f32;
    let mut i = tid;
    while i < chunks {
        value += partials[(matrix * chunks + i) as usize];
        i += 256;
    }
    let result = unsafe { block_sum(SharedArray::as_raw_mut_ptr(&raw mut SUMS), tid, value) };
    if tid == 0 {
        unsafe {
            *norms.get_unchecked_mut(matrix as usize) =
                1.0 / (1.01 * result.sqrt()).max(step.epsilon);
        }
    }
}

#[inline(always)]
pub(super) fn norm_wide(gradient: &[f32], norms: &[f32], x: &mut DisjointSlice<u16>, shape: Shape) {
    let size = shape.rows * shape.cols;
    let groups = size.div_ceil(1024);
    let group = thread::blockIdx_x();
    let batch = group / groups;
    if batch >= shape.batch {
        return;
    }
    let base = ((group % groups) * 256 + thread::threadIdx_x()) * 4;
    if base >= size {
        return;
    }
    let scale = norms[batch as usize];
    let mat_off = (batch as usize) * (size as usize);
    let g_mat = unsafe { gradient.as_ptr().add(mat_off) };
    let x_mat = unsafe { x.as_mut_ptr().add(mat_off) };
    unsafe {
        if base + 4 <= size && ((g_mat as usize) & 15) == 0 && ((x_mat as usize) & 7) == 0 {
            let g = load_v4(g_mat.add(base as usize));
            store_h4(
                x_mat.add(base as usize),
                [g[0] * scale, g[1] * scale, g[2] * scale, g[3] * scale],
            );
        } else {
            let mut j = base;
            let limit = (base + 4).min(size);
            while j < limit {
                x_mat
                    .add(j as usize)
                    .write(bits(g_mat.add(j as usize).read() * scale));
                j += 1;
            }
        }
    }
}

#[inline(always)]
pub(super) fn norm_tall(gradient: &[f32], norms: &[f32], x: &mut DisjointSlice<u16>, shape: Shape) {
    static mut TILE: SharedArray<f32, { 16 * 17 }> = SharedArray::UNINIT;
    let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILE) };
    let tid = thread::threadIdx_x();
    let cols_t = shape.cols.div_ceil(16);
    let tiles = shape.rows.div_ceil(16) * cols_t;
    let group = thread::blockIdx_x();
    let batch = group / tiles;
    if batch >= shape.batch {
        return;
    }
    let local = group % tiles;
    let r0 = (local / cols_t) * 16;
    let c0 = (local % cols_t) * 16;
    let ly = tid >> 4;
    let lx = tid & 15;
    let row = r0 + ly;
    let col = c0 + lx;
    let base = (batch as usize) * (shape.rows as usize) * (shape.cols as usize);
    let scale = norms[batch as usize];
    let val = if row < shape.rows && col < shape.cols {
        gradient[base + (row * shape.cols + col) as usize] * scale
    } else {
        0.0
    };
    unsafe {
        tile.add((ly * 17 + lx) as usize).write(val);
    }
    thread::sync_threads();
    let out_row = c0 + ly;
    let out_col = r0 + lx;
    if out_row < shape.cols && out_col < shape.rows {
        unsafe {
            *x.get_unchecked_mut(base + (out_row * shape.rows + out_col) as usize) =
                bits(tile.add((lx * 17 + ly) as usize).read());
        }
    }
}
