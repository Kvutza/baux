//! Chained Single-Hop SLR mHC-4 stream, RMSNorm pullback, inverse-RoPE,
//! and zero-atomic routed gather-sum kernels (`0 B` spills, `0` FP atomics).

use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::cast::clamp_f16;
use crate::fbt_math::half;

/// Captures per-token inverse RMS of mixed 4-stream state (`inv_rms[r]`).
/// Launch: `rows` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_stream_rms(
    streams: &[f32],
    coefs: &[f32],
    inv_rms: &mut DisjointSlice<f32>,
    rows: u32,
    mean: u32,
) {
    static mut WSUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    let row = thread::blockIdx_x();
    if row >= rows {
        return;
    }
    let tid = thread::threadIdx_x();
    let hpre = if mean != 0 {
        [0.25f32; 4]
    } else {
        let cb = (row as usize) * 24;
        unsafe {
            [
                *coefs.get_unchecked(cb),
                *coefs.get_unchecked(cb + 1),
                *coefs.get_unchecked(cb + 2),
                *coefs.get_unchecked(cb + 3),
            ]
        }
    };
    let row_base = (row as usize) << 11;
    let mut sq = 0.0f32;
    let mut item = 0u32;
    while item < 2 {
        let col = tid + (item << 8);
        let sb = row_base + col as usize;
        let mut v = 0.0f32;
        let mut s = 0usize;
        while s < 4 {
            v = hpre[s].mul_add(unsafe { *streams.get_unchecked(sb + (s << 9)) }, v);
            s += 1;
        }
        sq = v.mul_add(v, sq);
        item += 1;
    }
    let wsum = warp::reduce_sum_f32(sq);
    let wsums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUMS) };
    if (tid & 31) == 0 {
        unsafe { wsums.add((tid >> 5) as usize).write(wsum) };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut total = 0.0f32;
        let mut w = 0usize;
        while w < 8 {
            total += unsafe { wsums.add(w).read() };
            w += 1;
        }
        unsafe {
            *inv_rms.get_unchecked_mut(row as usize) =
                (total * (1.0 / 512.0) + 1.0e-5).sqrt().recip()
        };
    }
}

/// Exact RMSNorm linear pullback `dm = inv_rms * (gamma * dx - mean(gamma * dx
/// * u) * u)`. Launch: `rows` blocks of 256 threads (arbitrary width `dim`).
#[inline(always)]
pub(crate) fn run_rms_pull(
    dx: &[f32],
    x_h16: &[u16],
    gamma: &[f32],
    inv_rms: &[f32],
    dm: &mut DisjointSlice<f32>,
    rows: u32,
    dim: u32,
) {
    static mut WSUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    let row = thread::blockIdx_x();
    if row >= rows {
        return;
    }
    let tid = thread::threadIdx_x();
    let d = dim as usize;
    let base = (row as usize) * d;
    let mut loc = 0.0f32;
    let mut c = tid as usize;
    while c < d {
        let g = unsafe { *gamma.get_unchecked(c) };
        let u = if g.abs() > 1.0e-6 {
            half(unsafe { *x_h16.get_unchecked(base + c) }) / g
        } else {
            0.0
        };
        let gd = g * unsafe { *dx.get_unchecked(base + c) };
        loc = gd.mul_add(u, loc);
        c += 256;
    }
    let wsum = warp::reduce_sum_f32(loc);
    let wsums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUMS) };
    if (tid & 31) == 0 {
        unsafe { wsums.add((tid >> 5) as usize).write(wsum) };
    }
    thread::sync_threads();
    let mut dot = 0.0f32;
    let mut w = 0usize;
    while w < 8 {
        dot += unsafe { wsums.add(w).read() };
        w += 1;
    }
    let ir = unsafe { *inv_rms.get_unchecked(row as usize) };
    let corr = dot / (dim as f32);
    c = tid as usize;
    while c < d {
        let g = unsafe { *gamma.get_unchecked(c) };
        let u = if g.abs() > 1.0e-6 {
            half(unsafe { *x_h16.get_unchecked(base + c) }) / g
        } else {
            0.0
        };
        let gd = g * unsafe { *dx.get_unchecked(base + c) };
        unsafe { *dm.get_unchecked_mut(base + c) = ir * (-corr).mul_add(u, gd) };
        c += 256;
    }
}

/// Initializes 4-stream credit state from terminal RMSNorm pullback:
/// `streams[r, s, c] = 0.25 * dm[r, c]`. Launch: `(rows * 512).div_ceil(256)`
/// blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_mhc_init(dm: &[f32], streams: &mut DisjointSlice<f32>, rows: u32) {
    let idx = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if idx >= (rows << 9) {
        return;
    }
    let (row, col) = ((idx >> 9) as usize, (idx & 511) as usize);
    let v = 0.25 * unsafe { *dm.get_unchecked(idx as usize) };
    let base = row * 2048 + col;
    let mut s = 0usize;
    while s < 4 {
        unsafe { *streams.get_unchecked_mut(base + s * 512) = v };
        s += 1;
    }
}

/// Extracts mHC-4 branch message `branch[r, c] = sum_s H_post[s] * streams[r,
/// s, c]`. Launch: `(rows * 512).div_ceil(256)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_mhc_branch(
    streams: &[f32],
    coefs: &[f32],
    branch: &mut DisjointSlice<f32>,
    rows: u32,
) {
    let idx = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if idx >= (rows << 9) {
        return;
    }
    let (row, col) = ((idx >> 9) as usize, (idx & 511) as usize);
    let sb = row * 2048 + col;
    let cb = row * 24 + 20;
    let mut acc = 0.0f32;
    let mut s = 0usize;
    while s < 4 {
        acc = unsafe {
            coefs
                .get_unchecked(cb + s)
                .mul_add(*streams.get_unchecked(sb + s * 512), acc)
        };
        s += 1;
    }
    unsafe { *branch.get_unchecked_mut(idx as usize) = acc };
}

/// Reverse mHC-4 4-stream linear step: `out[sp] = H_pre[sp] * dm + sum_s
/// H_res[s, sp] * streams[s]`. Launch: `(rows * 512).div_ceil(256)` blocks of
/// 256 threads.
#[inline(always)]
pub(crate) fn run_mhc_step(
    streams: &[f32],
    dm: &[f32],
    coefs: &[f32],
    out_streams: &mut DisjointSlice<f32>,
    rows: u32,
) {
    let idx = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if idx >= (rows << 9) {
        return;
    }
    let (row, col) = ((idx >> 9) as usize, (idx & 511) as usize);
    let sb = row * 2048 + col;
    let cb = row * 24;
    let dmv = unsafe { *dm.get_unchecked(idx as usize) };
    let src = unsafe {
        [
            *streams.get_unchecked(sb),
            *streams.get_unchecked(sb + 512),
            *streams.get_unchecked(sb + 1024),
            *streams.get_unchecked(sb + 1536),
        ]
    };
    let mut sp = 0usize;
    while sp < 4 {
        let mut acc = unsafe { *coefs.get_unchecked(cb + sp) } * dmv;
        let mut s = 0usize;
        while s < 4 {
            acc = unsafe {
                coefs
                    .get_unchecked(cb + 4 + s * 4 + sp)
                    .mul_add(src[s], acc)
            };
            s += 1;
        }
        unsafe { *out_streams.get_unchecked_mut(sb + sp * 512) = acc };
        sp += 1;
    }
}

/// Collapses 4-stream credit into input embedding descent target `out[r, c] =
/// sum_s streams[r, s, c]`. Launch: `(rows * 512).div_ceil(256)` blocks of 256
/// threads.
#[inline(always)]
pub(crate) fn run_mhc_sum4(streams: &[f32], out_x0: &mut DisjointSlice<f32>, rows: u32) {
    let idx = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if idx >= (rows << 9) {
        return;
    }
    let sb = ((idx >> 9) as usize) * 2048 + (idx & 511) as usize;
    unsafe {
        *out_x0.get_unchecked_mut(idx as usize) = *streams.get_unchecked(sb)
            + *streams.get_unchecked(sb + 512)
            + *streams.get_unchecked(sb + 1024)
            + *streams.get_unchecked(sb + 1536);
    }
}

/// Computes pre-RoPE FP16 QKV `out_h16[rows, 640]` from post-RoPE `y_qkv[rows,
/// 640]`. Launch: `rows` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_unrope_qkv(
    y_qkv: &[u16],
    phases: &[f32],
    out_h16: &mut DisjointSlice<u16>,
    rows: u32,
    row_start: u32,
) {
    let t = thread::blockIdx_x();
    if t >= rows {
        return;
    }
    let tid = thread::threadIdx_x();
    let row_off = (t as usize) * 640;
    let ph_row = ((row_start + t) as usize) * 32;
    let mut idx = tid;
    while idx < 288 {
        let (h, p) = ((idx >> 5) as usize, (idx & 31) as usize);
        let base = row_off + h * 64;
        let ph = (ph_row + p) * 2;
        let (xr, yr) = (
            half(unsafe { *y_qkv.get_unchecked(base + p) }),
            half(unsafe { *y_qkv.get_unchecked(base + p + 32) }),
        );
        let (c, s) = unsafe { (*phases.get_unchecked(ph), *phases.get_unchecked(ph + 1)) };
        unsafe {
            *out_h16.get_unchecked_mut(base + p) = clamp_f16(xr.mul_add(c, yr * s));
            *out_h16.get_unchecked_mut(base + p + 32) = clamp_f16((-xr).mul_add(s, yr * c));
        }
        idx += 256;
    }
    if tid < 64 {
        let idx_v = row_off + 576 + tid as usize;
        unsafe { *out_h16.get_unchecked_mut(idx_v) = *y_qkv.get_unchecked(idx_v) };
    }
}

/// Elementwise in-place FP32 accumulation `dst[i] += src[i]`.
/// Launch: `n.div_ceil(256)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_add_f32(dst: &mut DisjointSlice<f32>, src: &[f32], n: u32) {
    let idx = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if idx < n {
        unsafe {
            let p = dst.as_mut_ptr().add(idx as usize);
            p.write(p.read() + *src.get_unchecked(idx as usize));
        }
    }
}

/// Deterministic zero-atomic gather-sum of packed routed pullbacks into
/// `dx_moe[rows, 512]`. Launch: `rows` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rscatter_add(
    r_dx: &[f32],
    r_rows: &[u32],
    dx_moe: &mut DisjointSlice<f32>,
    rows: u32,
) {
    let t = thread::blockIdx_x();
    if t >= rows {
        return;
    }
    let tid = thread::threadIdx_x();
    let rb = (t as usize) * 3;
    let (p0, p1, p2) = unsafe {
        (
            *r_rows.get_unchecked(rb) as usize * 512,
            *r_rows.get_unchecked(rb + 1) as usize * 512,
            *r_rows.get_unchecked(rb + 2) as usize * 512,
        )
    };
    let (c0, c1) = (tid as usize, (tid + 256) as usize);
    let dst_base = (t as usize) * 512;
    unsafe {
        let d0 = dx_moe.as_mut_ptr().add(dst_base + c0);
        let d1 = dx_moe.as_mut_ptr().add(dst_base + c1);
        d0.write(
            d0.read()
                + *r_dx.get_unchecked(p0 + c0)
                + *r_dx.get_unchecked(p1 + c0)
                + *r_dx.get_unchecked(p2 + c0),
        );
        d1.write(
            d1.read()
                + *r_dx.get_unchecked(p0 + c1)
                + *r_dx.get_unchecked(p1 + c1)
                + *r_dx.get_unchecked(p2 + c1),
        );
    }
}
