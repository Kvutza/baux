use baux::semantics::muon::{Shape, Step};
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::ptx::{bits, half, load_h4, load_v4, store_h4, store_v4};

#[derive(Clone, Copy)]
struct AdamCoef {
    beta1: f32,
    one_m1: f32,
    beta2: f32,
    one_m2: f32,
    decay: f32,
    step_scale: f32,
    inv_sqrt_b2: f32,
    eps: f32,
}

impl AdamCoef {
    #[inline(always)]
    fn from_step(step: Step) -> Self {
        Self {
            beta1: step.momentum,
            one_m1: 1.0 - step.momentum,
            beta2: step.beta2,
            one_m2: 1.0 - step.beta2,
            decay: (-step.rate).mul_add(step.decay, 1.0),
            step_scale: -step.rate / step.bias1,
            inv_sqrt_b2: 1.0 / step.bias2.sqrt(),
            eps: step.epsilon,
        }
    }

    #[inline(always)]
    fn elem(self, g: f32, f0: f32, s0: f32, m0: f32) -> (f32, f32, f32) {
        let mk = self.beta1.mul_add(f0, self.one_m1 * g);
        let vk = self.beta2.mul_add(s0, self.one_m2 * (g * g));
        let denom = vk.sqrt().mul_add(self.inv_sqrt_b2, self.eps);
        let out = self.step_scale.mul_add(mk / denom, self.decay * m0);
        (mk, vk, out)
    }
}

#[inline(always)]
unsafe fn adam_vec4(
    g_ptr: *const f32,
    f_ptr: *mut f32,
    s_ptr: *mut f32,
    m_ptr: *mut f32,
    w_ptr: *mut u16,
    base: usize,
    c: AdamCoef,
) {
    let g = load_v4(g_ptr.add(base));
    let f0 = load_v4(f_ptr.add(base));
    let s0 = load_v4(s_ptr.add(base));
    let m0 = load_v4(m_ptr.add(base));
    let mut f1 = [0.0_f32; 4];
    let mut s1 = [0.0_f32; 4];
    let mut out = [0.0_f32; 4];
    let mut k = 0usize;
    while k < 4 {
        let (mk, vk, val) = c.elem(g[k], f0[k], s0[k], m0[k]);
        f1[k] = mk;
        s1[k] = vk;
        out[k] = val;
        k += 1;
    }
    store_v4(f_ptr.add(base), f1);
    store_v4(s_ptr.add(base), s1);
    store_v4(m_ptr.add(base), out);
    store_h4(w_ptr.add(base), out);
}

#[inline(always)]
pub(super) fn upd_wide(
    direction: &[u16],
    master: &mut DisjointSlice<f32>,
    weights: &mut DisjointSlice<u16>,
    count: u32,
    step: Step,
) {
    let base = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= count {
        return;
    }
    let decay = (-step.rate).mul_add(step.decay, 1.0);
    let step_scale = -step.rate * step.scale;
    let d_ptr = direction.as_ptr();
    let m_ptr = master.as_mut_ptr();
    let w_ptr = weights.as_mut_ptr();
    unsafe {
        if base + 4 <= count
            && ((d_ptr as usize) & 7) == 0
            && ((m_ptr as usize) & 15) == 0
            && ((w_ptr as usize) & 7) == 0
        {
            let d = load_h4(d_ptr.add(base as usize));
            let m = load_v4(m_ptr.add(base as usize));
            let v = [
                step_scale.mul_add(d[0], decay * m[0]),
                step_scale.mul_add(d[1], decay * m[1]),
                step_scale.mul_add(d[2], decay * m[2]),
                step_scale.mul_add(d[3], decay * m[3]),
            ];
            store_v4(m_ptr.add(base as usize), v);
            store_h4(w_ptr.add(base as usize), v);
        } else {
            let mut j = base;
            let limit = (base + 4).min(count);
            while j < limit {
                let v = step_scale.mul_add(
                    half(direction[j as usize]),
                    decay * m_ptr.add(j as usize).read(),
                );
                *master.get_unchecked_mut(j as usize) = v;
                *weights.get_unchecked_mut(j as usize) = bits(v);
                j += 1;
            }
        }
    }
}

#[inline(always)]
pub(super) fn upd_tall(
    direction: &[u16],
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
        let decay = (-step.rate).mul_add(step.decay, 1.0);
        let step_scale = -step.rate * step.scale;
        let idx = base + (row * shape.cols + col) as usize;
        unsafe {
            let d = half(tile.add((lx * 17 + ly) as usize).read());
            let v = step_scale.mul_add(d, decay * master.as_mut_ptr().add(idx).read());
            *master.get_unchecked_mut(idx) = v;
            *weights.get_unchecked_mut(idx) = bits(v);
        }
    }
}

#[inline(always)]
pub(super) fn adam(
    gradient: &[f32],
    first: &mut DisjointSlice<f32>,
    second: &mut DisjointSlice<f32>,
    master: &mut DisjointSlice<f32>,
    weights: &mut DisjointSlice<u16>,
    count: u32,
    step: Step,
) {
    let base = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= count {
        return;
    }
    let c = AdamCoef::from_step(step);
    let g_ptr = gradient.as_ptr();
    let f_ptr = first.as_mut_ptr();
    let s_ptr = second.as_mut_ptr();
    let m_ptr = master.as_mut_ptr();
    let w_ptr = weights.as_mut_ptr();
    unsafe {
        if base + 4 <= count
            && ((g_ptr as usize) & 15) == 0
            && ((f_ptr as usize) & 15) == 0
            && ((s_ptr as usize) & 15) == 0
            && ((m_ptr as usize) & 15) == 0
            && ((w_ptr as usize) & 7) == 0
        {
            adam_vec4(g_ptr, f_ptr, s_ptr, m_ptr, w_ptr, base as usize, c);
        } else {
            let mut j = base;
            let limit = (base + 4).min(count);
            while j < limit {
                let i = j as usize;
                let (m, v, value) = c.elem(
                    gradient[i],
                    f_ptr.add(i).read(),
                    s_ptr.add(i).read(),
                    m_ptr.add(i).read(),
                );
                *first.get_unchecked_mut(i) = m;
                *second.get_unchecked_mut(i) = v;
                *master.get_unchecked_mut(i) = value;
                *weights.get_unchecked_mut(i) = bits(value);
                j += 1;
            }
        }
    }
}
