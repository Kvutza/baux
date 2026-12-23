use baux::semantics::muon::{Shape, Step};
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::ptx::{bits, block_sum, half, load_v4, store_v4};

#[derive(Clone, Copy)]
struct VsCoef {
    beta: f32,
    one_m: f32,
    beta_one_m: f32,
    inv_bias: f32,
    nesterov: f32,
    eps: f32,
}

impl VsCoef {
    #[inline(always)]
    fn from_step(step: Step) -> Self {
        let beta = step.momentum;
        let one_m = 1.0 - beta;
        Self {
            beta,
            one_m,
            beta_one_m: beta * one_m,
            inv_bias: 1.0 / step.bias1,
            nesterov: beta / one_m,
            eps: step.epsilon,
        }
    }

    #[inline(always)]
    fn elem(self, g: f32, m_prev: f32, v_prev: f32) -> (f32, f32, f32) {
        let delta = m_prev - g;
        let m = self.beta.mul_add(m_prev, self.one_m * g);
        let v = self.beta.mul_add(v_prev, self.beta_one_m * (delta * delta));
        let m_hat = m * self.inv_bias;
        let v_hat = (v * self.inv_bias).max(0.0);
        let m_tilde = self.nesterov.mul_add(m_hat, g);
        let out = m_tilde / (v_hat.sqrt() + self.eps);
        (m, v, out)
    }
}

#[inline(always)]
unsafe fn vs_vec4(
    g_mat: *mut f32,
    m_mat: *mut f32,
    v_mat: *mut f32,
    first: u32,
    vec_end: u32,
    tid: u32,
    c: VsCoef,
) -> f32 {
    let mut value = 0.0_f32;
    let mut j = first + tid * 4;
    while j < vec_end {
        let g = load_v4(g_mat.add(j as usize));
        let mp = load_v4(m_mat.add(j as usize));
        let vp = load_v4(v_mat.add(j as usize));
        let mut mn = [0.0_f32; 4];
        let mut vn = [0.0_f32; 4];
        let mut out = [0.0_f32; 4];
        let mut k = 0usize;
        while k < 4 {
            let (mk, vk, ov) = c.elem(g[k], mp[k], vp[k]);
            mn[k] = mk;
            vn[k] = vk;
            out[k] = ov;
            value = ov.mul_add(ov, value);
            k += 1;
        }
        store_v4(m_mat.add(j as usize), mn);
        store_v4(v_mat.add(j as usize), vn);
        store_v4(g_mat.add(j as usize), out);
        j += 1024;
    }
    value
}

#[inline(always)]
unsafe fn vs_scalar(
    g_mat: *mut f32,
    m_mat: *mut f32,
    v_mat: *mut f32,
    start: u32,
    end: u32,
    tid: u32,
    c: VsCoef,
) -> f32 {
    let mut value = 0.0_f32;
    let mut j = start + tid;
    while j < end {
        let idx = j as usize;
        let (m, v, ov) = c.elem(
            g_mat.add(idx).read(),
            m_mat.add(idx).read(),
            v_mat.add(idx).read(),
        );
        m_mat.add(idx).write(m);
        v_mat.add(idx).write(v);
        g_mat.add(idx).write(ov);
        value = ov.mul_add(ov, value);
        j += 256;
    }
    value
}

#[inline(always)]
pub(super) fn vs_mom(
    gradient: &mut DisjointSlice<f32>,
    momentum: &mut DisjointSlice<f32>,
    variance: &mut DisjointSlice<f32>,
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
    let v_mat = unsafe { variance.as_mut_ptr().add(mat_off) };
    let c = VsCoef::from_step(step);
    unsafe {
        let value = if (((g_mat.add(first as usize)) as usize) & 15) == 0
            && (((m_mat.add(first as usize)) as usize) & 15) == 0
            && (((v_mat.add(first as usize)) as usize) & 15) == 0
        {
            let vec_end = first + ((end - first) & !3u32);
            vs_vec4(g_mat, m_mat, v_mat, first, vec_end, tid, c)
                + vs_scalar(g_mat, m_mat, v_mat, vec_end, end, tid, c)
        } else {
            vs_scalar(g_mat, m_mat, v_mat, first, end, tid, c)
        };
        let total = block_sum(SharedArray::as_raw_mut_ptr(&raw mut SUMS), tid, value);
        if tid == 0 {
            *partials.get_unchecked_mut(group as usize) = total;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn vs_wide(
    direction: &[u16],
    row_inv: &[f32],
    col_inv: &[f32],
    axis_flags: &[u32],
    master: &mut DisjointSlice<f32>,
    weights: &mut DisjointSlice<u16>,
    shape: Shape,
    step: Step,
) {
    let size = shape.rows * shape.cols;
    let blocks_per_mat = size.div_ceil(256);
    let group = thread::blockIdx_x();
    let batch = group / blocks_per_mat;
    if batch >= shape.batch {
        return;
    }
    let j = (group % blocks_per_mat) * 256 + thread::threadIdx_x();
    if j >= size {
        return;
    }
    let row = j / shape.cols;
    let col = j - row * shape.cols;
    let inv = if axis_flags[batch as usize] != 0 {
        row_inv[(batch as usize) * (shape.rows as usize) + (row as usize)]
    } else {
        col_inv[(batch as usize) * (shape.cols as usize) + (col as usize)]
    };
    let idx = (batch as usize) * (size as usize) + (j as usize);
    let decay = (-step.rate).mul_add(step.decay, 1.0);
    let step_scale = -step.rate * step.scale;
    unsafe {
        let v = step_scale.mul_add(
            half(direction[idx]) * inv,
            decay * master.as_mut_ptr().add(idx).read(),
        );
        *master.get_unchecked_mut(idx) = v;
        *weights.get_unchecked_mut(idx) = bits(v);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn vs_tall(
    direction: &[u16],
    row_inv: &[f32],
    col_inv: &[f32],
    axis_flags: &[u32],
    master: &mut DisjointSlice<f32>,
    weights: &mut DisjointSlice<u16>,
    shape: Shape,
    step: Step,
) {
    static mut TILE: SharedArray<u16, { 16 * 17 }> = SharedArray::UNINIT;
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
    let base = (batch as usize) * (shape.rows as usize) * (shape.cols as usize);
    let dir_row = c0 + ly;
    let dir_col = r0 + lx;
    let val = if dir_row < shape.cols && dir_col < shape.rows {
        direction[base + (dir_row * shape.rows + dir_col) as usize]
    } else {
        0
    };
    unsafe {
        tile.add((ly * 17 + lx) as usize).write(val);
    }
    thread::sync_threads();
    let row = r0 + ly;
    let col = c0 + lx;
    if row < shape.rows && col < shape.cols {
        let inv = if axis_flags[batch as usize] != 0 {
            row_inv[(batch as usize) * (shape.cols as usize) + (col as usize)]
        } else {
            col_inv[(batch as usize) * (shape.rows as usize) + (row as usize)]
        };
        let decay = (-step.rate).mul_add(step.decay, 1.0);
        let step_scale = -step.rate * step.scale;
        let idx = base + (row * shape.cols + col) as usize;
        unsafe {
            let d = half(tile.add((lx * 17 + ly) as usize).read()) * inv;
            let v = step_scale.mul_add(d, decay * master.as_mut_ptr().add(idx).read());
            *master.get_unchecked_mut(idx) = v;
            *weights.get_unchecked_mut(idx) = bits(v);
        }
    }
}
