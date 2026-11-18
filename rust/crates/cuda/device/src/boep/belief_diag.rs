//! Pure BO-EP CUDA `sm_80` diagonal precision accumulation, inverse/sqrt
//! diagonal conditioning, and Gram EMA kernels (`0 B` stack/spills, `0` FP
//! atomics).

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::belief::reduce_sm256;
use crate::fbt_math::half;

#[inline(always)]
unsafe fn finish_col4(
    sm: *mut f32,
    tid: u32,
    acc: f32,
    out_d: &mut DisjointSlice<f32>,
    dst: usize,
    arg: BeliefArg,
    ok: bool,
) {
    sm.add(tid as usize).write(acc);
    thread::sync_threads();
    let (tx, ty) = (tid & 63, tid >> 6);
    if ty == 0 && ok {
        let sum = sm.add(tx as usize).read()
            + sm.add((64 + tx) as usize).read()
            + sm.add((128 + tx) as usize).read()
            + sm.add((192 + tx) as usize).read();
        let val = arg.scale * sum;
        let ptr = out_d.as_mut_ptr().add(dst);
        ptr.write(if arg.accum != 0 {
            ptr.read() + val
        } else {
            val
        });
    }
}

/// Coalesced column mean-square diagonal precision: `out[c] (+)= scale * sum_r
/// src[r, c]^2`.
#[inline(always)]
pub(crate) fn run_col_sq(src: &[f32], out_d: &mut DisjointSlice<f32>, arg: BeliefArg) {
    static mut SM: SharedArray<f32, 256> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let (tx, ty) = (tid & 63, tid >> 6);
    let col = thread::blockIdx_x() * 64 + tx;
    let mut acc = 0.0f32;
    if col < arg.n_dim {
        let stride = u64::from(arg.n_dim);
        let mut r = ty;
        while r < arg.m_dim {
            let v = src[(u64::from(r) * stride + u64::from(col)) as usize];
            acc = v.mul_add(v, acc);
            r += 4;
        }
    }
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    unsafe { finish_col4(sm, tid, acc, out_d, col as usize, arg, col < arg.n_dim) };
}

/// Per-expert diagonal precision for FP16 `r_act` (`1D` grid = `batch *
/// n_dim.div_ceil(64)`).
#[inline(always)]
pub(crate) fn run_routed_sq_h16(
    src: &[u16],
    r_off: &[u32],
    r_load: &[u32],
    out_d: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM: SharedArray<f32, 256> = SharedArray::UNINIT;
    let c_blks = arg.n_dim.div_ceil(64);
    let gid = thread::blockIdx_x();
    let (exp_id, cx) = (gid / c_blks, gid % c_blks);
    if exp_id >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let (tx, ty) = (tid & 63, tid >> 6);
    let col = cx * 64 + tx;
    let (off, load) = unsafe {
        (
            *r_off.get_unchecked(exp_id as usize),
            *r_load.get_unchecked(exp_id as usize),
        )
    };
    let dst = (u64::from(exp_id) * u64::from(arg.n_dim) + u64::from(col)) as usize;
    if load == 0 {
        if arg.accum == 0 && ty == 0 && col < arg.n_dim {
            unsafe { out_d.as_mut_ptr().add(dst).write(0.0) };
        }
        return;
    }
    let mut acc = 0.0f32;
    if col < arg.n_dim {
        let stride = u64::from(arg.n_dim);
        let mut p = ty;
        while p < load {
            let v = unsafe {
                half(*src.get_unchecked((u64::from(off + p) * stride + u64::from(col)) as usize))
            };
            acc = v.mul_add(v, acc);
            p += 4;
        }
    }
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    unsafe { finish_col4(sm, tid, acc, out_d, dst, arg, col < arg.n_dim) };
}

/// Per-expert diagonal precision for FP32 `r_gu_tgt` (`1D` grid = `batch *
/// n_dim.div_ceil(64)`).
#[inline(always)]
pub(crate) fn run_routed_sq_f32(
    src: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    out_d: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM: SharedArray<f32, 256> = SharedArray::UNINIT;
    let c_blks = arg.n_dim.div_ceil(64);
    let gid = thread::blockIdx_x();
    let (exp_id, cx) = (gid / c_blks, gid % c_blks);
    if exp_id >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let (tx, ty) = (tid & 63, tid >> 6);
    let col = cx * 64 + tx;
    let (off, load) = unsafe {
        (
            *r_off.get_unchecked(exp_id as usize),
            *r_load.get_unchecked(exp_id as usize),
        )
    };
    let dst = (u64::from(exp_id) * u64::from(arg.n_dim) + u64::from(col)) as usize;
    if load == 0 {
        if arg.accum == 0 && ty == 0 && col < arg.n_dim {
            unsafe { out_d.as_mut_ptr().add(dst).write(0.0) };
        }
        return;
    }
    let mut acc = 0.0f32;
    if col < arg.n_dim {
        let stride = u64::from(arg.n_dim);
        let mut p = ty;
        while p < load {
            let v = unsafe {
                *src.get_unchecked((u64::from(off + p) * stride + u64::from(col)) as usize)
            };
            acc = v.mul_add(v, acc);
            p += 4;
        }
    }
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    unsafe { finish_col4(sm, tid, acc, out_d, dst, arg, col < arg.n_dim) };
}

/// Per-slice EMA + trace-normalized inverse (or inverse-sqrt) diagonal
/// precision (`batch` CTAs x 256).
#[inline(always)]
pub(crate) fn run_diag_inv(
    batch_d: &[f32],
    ema_d: &mut DisjointSlice<f32>,
    inv_d: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM: SharedArray<f32, 256> = SharedArray::UNINIT;
    let b = thread::blockIdx_x();
    if b >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let base = u64::from(b) * u64::from(arg.n_dim);
    let (mut sum, mut c) = (0.0f32, tid);
    while c < arg.n_dim {
        let idx = (base + u64::from(c)) as usize;
        let bd = batch_d[idx];
        let v = unsafe {
            let ep = ema_d.as_mut_ptr().add(idx);
            let val = if arg.accum == 0 {
                bd
            } else {
                arg.beta.mul_add(ep.read(), (1.0 - arg.beta) * bd)
            };
            ep.write(val);
            val
        };
        sum += v.max(0.0);
        c += 256;
    }
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    let total_d = unsafe { reduce_sm256(sm, tid, sum) };
    let mean_d = total_d / (arg.n_dim.max(1) as f32);
    let inv_m = if mean_d > 1.0e-12 { 1.0 / mean_d } else { 0.0 };
    let mut c2 = tid;
    while c2 < arg.n_dim {
        let idx = (base + u64::from(c2)) as usize;
        let ev = unsafe { ema_d.as_mut_ptr().add(idx).read() }.max(0.0);
        let nv = if mean_d > 1.0e-12 { ev * inv_m } else { 1.0 };
        let denom = (nv + arg.ridge).max(1.0e-12);
        let v_inv = if arg.aux != 0 {
            denom.sqrt().recip()
        } else {
            1.0 / denom
        };
        unsafe { *inv_d.get_unchecked_mut(idx) = v_inv };
        c2 += 256;
    }
}

/// Gram EMA copy into scratch `a_work` prior to Newton-Schulz inversion.
#[inline(always)]
pub(crate) fn run_gram_ema(
    batch_g: &[f32],
    ema_g: &mut DisjointSlice<f32>,
    a_work: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    let total = u64::from(arg.m_dim) * u64::from(arg.m_dim);
    let tid = u64::from(thread::blockIdx_x() * 256 + thread::threadIdx_x());
    if tid >= total {
        return;
    }
    let bg = batch_g[tid as usize];
    unsafe {
        let ep = ema_g.as_mut_ptr().add(tid as usize);
        let v = if arg.accum == 0 {
            bg
        } else {
            arg.beta.mul_add(ep.read(), (1.0 - arg.beta) * bg)
        };
        ep.write(v);
        *a_work.get_unchecked_mut(tid as usize) = v;
    }
}
