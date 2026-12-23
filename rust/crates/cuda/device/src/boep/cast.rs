//! Lightweight elementwise cast, zero, routing-metadata pack, and fused
//! readout-weight synchronization kernels for BO-EP.

use cuda_device::{DisjointSlice, SharedArray, thread};

use crate::fbt_math::{half, half_bits};
use crate::ptx;

/// Saturates finite `f32` to IEEE-754 FP16 max (`±65504.0`) while preserving
/// `NaN`.
#[inline(always)]
pub(crate) fn clamp_f16(v: f32) -> u16 {
    let clamped = if v > 65504.0 {
        65504.0
    } else if v < -65504.0 {
        -65504.0
    } else {
        v
    };
    half_bits(clamped)
}

/// Casts `n` `f32` values to IEEE-754 FP16 `u16` (4 elements/thread, 128b->64b
/// coalesced). Launch: `n.div_ceil(1024)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_f32_to_f16(src: &[f32], dst: &mut DisjointSlice<u16>, n: u32) {
    let base = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= n {
        return;
    }
    if base + 4 <= n
        && ((src.as_ptr() as usize) & 15) == 0
        && ((dst.as_mut_ptr() as usize) & 7) == 0
    {
        let v = unsafe { src.as_ptr().add(base as usize).cast::<[f32; 4]>().read() };
        let pack = u64::from(clamp_f16(v[0]))
            | (u64::from(clamp_f16(v[1])) << 16)
            | (u64::from(clamp_f16(v[2])) << 32)
            | (u64::from(clamp_f16(v[3])) << 48);
        unsafe {
            dst.as_mut_ptr()
                .add(base as usize)
                .cast::<u64>()
                .write(pack)
        };
        return;
    }
    let lim = (n - base).min(4);
    let mut k = 0u32;
    while k < lim {
        let idx = (base + k) as usize;
        let v = unsafe { *src.get_unchecked(idx) };
        unsafe { *dst.get_unchecked_mut(idx) = clamp_f16(v) };
        k += 1;
    }
}

/// Casts `count` `f32` KV elements from `src[offset..]` into FP16
/// `dst[offset..]` (`4` elements/thread, `u64` addressing for `T = 1M` streamed
/// KV caches).
#[inline(always)]
pub(crate) fn run_kv16(src: &[f32], dst: &mut DisjointSlice<u16>, offset: u32, count: u32) {
    let base = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= count {
        return;
    }
    let idx0 = u64::from(offset) + u64::from(base);
    if base + 4 <= count
        && (idx0 & 3) == 0
        && ((src.as_ptr() as usize) & 15) == 0
        && ((dst.as_mut_ptr() as usize) & 7) == 0
    {
        let v = unsafe { src.as_ptr().add(idx0 as usize).cast::<[f32; 4]>().read() };
        let pack = u64::from(clamp_f16(v[0]))
            | (u64::from(clamp_f16(v[1])) << 16)
            | (u64::from(clamp_f16(v[2])) << 32)
            | (u64::from(clamp_f16(v[3])) << 48);
        unsafe {
            dst.as_mut_ptr()
                .add(idx0 as usize)
                .cast::<u64>()
                .write(pack)
        };
        return;
    }
    let lim = (count - base).min(4);
    let mut k = 0u32;
    while k < lim {
        let idx = (idx0 + u64::from(k)) as usize;
        let v = unsafe { *src.get_unchecked(idx) };
        unsafe { *dst.get_unchecked_mut(idx) = clamp_f16(v) };
        k += 1;
    }
}

/// Casts `n` `f32` values to IEEE-754 RNE BF16 `u16` (4 elements/thread,
/// 128b->64b coalesced). Launch: `n.div_ceil(1024)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_f32_to_bf16(src: &[f32], dst: &mut DisjointSlice<u16>, n: u32) {
    let base = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= n {
        return;
    }
    if base + 4 <= n
        && ((src.as_ptr() as usize) & 15) == 0
        && ((dst.as_mut_ptr() as usize) & 7) == 0
    {
        let v = unsafe { src.as_ptr().add(base as usize).cast::<[f32; 4]>().read() };
        let pack = u64::from(ptx::cvt_bf16(v[0]))
            | (u64::from(ptx::cvt_bf16(v[1])) << 16)
            | (u64::from(ptx::cvt_bf16(v[2])) << 32)
            | (u64::from(ptx::cvt_bf16(v[3])) << 48);
        unsafe {
            dst.as_mut_ptr()
                .add(base as usize)
                .cast::<u64>()
                .write(pack)
        };
        return;
    }
    let lim = (n - base).min(4);
    let mut k = 0u32;
    while k < lim {
        let idx = (base + k) as usize;
        let v = unsafe { *src.get_unchecked(idx) };
        unsafe { *dst.get_unchecked_mut(idx) = ptx::cvt_bf16(v) };
        k += 1;
    }
}

/// Casts `n` FP16 `u16` values from `src[src_off..]` into `dst[dst_off..]`
/// (`f32`), processing 4 elements per thread (`ceil(n / 1024)` blocks of 256
/// threads).
#[inline(always)]
pub(crate) fn run_f16_to_f32(
    src: &[u16],
    dst: &mut DisjointSlice<f32>,
    src_off: u32,
    dst_off: u32,
    n: u32,
) {
    let base = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= n {
        return;
    }
    if base + 4 <= n
        && (src_off & 3) == 0
        && (dst_off & 3) == 0
        && ((src.as_ptr() as usize) & 7) == 0
        && ((dst.as_mut_ptr() as usize) & 15) == 0
    {
        let pack = unsafe {
            src.as_ptr()
                .add((src_off + base) as usize)
                .cast::<u64>()
                .read()
        };
        let v = [
            half(pack as u16),
            half((pack >> 16) as u16),
            half((pack >> 32) as u16),
            half((pack >> 48) as u16),
        ];
        unsafe {
            dst.as_mut_ptr()
                .add((dst_off + base) as usize)
                .cast::<[f32; 4]>()
                .write(v)
        };
        return;
    }
    let lim = (n - base).min(4);
    let mut k = 0u32;
    while k < lim {
        let i = base + k;
        let v = half(unsafe { *src.get_unchecked((src_off + i) as usize) });
        unsafe { *dst.get_unchecked_mut((dst_off + i) as usize) = v };
        k += 1;
    }
}

/// Casts `n` FP16 `u16` values into BF16 `u16`.
#[inline(always)]
pub(crate) fn run_f16_to_bf16(src: &[u16], dst: &mut DisjointSlice<u16>, n: u32) {
    let i = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if i < n {
        let v = half(unsafe { *src.get_unchecked(i as usize) });
        unsafe { *dst.get_unchecked_mut(i as usize) = ptx::cvt_bf16(v) };
    }
}

/// Synchronizes updated FP16 `ro_h16[dim, v_stride]` into:
/// - `ro_bf16[dim, v_stride]` (BF16 for readout `delta`/`grad` TC MMA, 0-padded
///   `vocab..v_stride`)
/// - `embed_f32[vocab, dim]` (transposed dense tied embedding for `FbtModel`
///   forward)
/// Launch: `(dim / 16) * ceil(v_stride / 16)` blocks of 256 threads (`16x16`
/// tile).
#[inline(always)]
pub(crate) fn run_sync_readout(
    ro_h16: &[u16],
    ro_bf16: &mut DisjointSlice<u16>,
    embed_f32: &mut DisjointSlice<f32>,
    dim: u32,
    vocab: u32,
    v_stride: u32,
) {
    static mut TILE: SharedArray<f32, 272> = SharedArray::UNINIT; // 16 x 17 padded

    let bid = thread::blockIdx_x();
    let stride = if v_stride != 0 { v_stride } else { vocab };
    let v_tiles = stride.div_ceil(16);
    let tr = (bid / v_tiles) * 16;
    let tc = (bid % v_tiles) * 16;
    let tid = thread::threadIdx_x();
    let (lr, lc) = (tid >> 4, tid & 15);
    let (r, c) = (tr + lr, tc + lc);

    let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILE) };
    if r < dim && c < stride {
        let idx = (r as usize) * (stride as usize) + (c as usize);
        let fv = if c < vocab {
            half(unsafe { *ro_h16.get_unchecked(idx) })
        } else {
            0.0
        };
        unsafe {
            *ro_bf16.get_unchecked_mut(idx) = if c < vocab { ptx::cvt_bf16(fv) } else { 0 };
            tile.add((lr as usize) * 17 + lc as usize).write(fv);
        }
    }
    thread::sync_threads();

    // Transposed coalesced write to embed_f32[vocab, dim]: row = tc + lr, col =
    // tr + lc.
    let (er, ec) = (tc + lr, tr + lc);
    if er < vocab && ec < dim {
        let fv = unsafe { tile.add((lc as usize) * 17 + lr as usize).read() };
        unsafe { *embed_f32.get_unchecked_mut((er as usize) * (dim as usize) + ec as usize) = fv };
    }
}

/// Packs routed MoE metadata from `FbtModel` forward pass buffers:
/// - `mapping[assignment] = packed_row p` -> `r_tok[p] = assignment / 3`,
///   `r_wt[p] = half(route_weights[assignment])`
/// - `route_weights[assignment]` (`f32`) -> `r_rwt[assignment]` (FP16)
/// Launch: `ceil((rows * 3) / 256)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_pack_route(
    mapping: &[u32],
    route_weights: &[f32],
    r_tok: &mut DisjointSlice<u32>,
    r_wt: &mut DisjointSlice<u16>,
    r_rwt: &mut DisjointSlice<u16>,
    total: u32,
) {
    let a = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if a < total {
        let p = unsafe { *mapping.get_unchecked(a as usize) } as usize;
        let w = half_bits(unsafe { *route_weights.get_unchecked(a as usize) });
        unsafe {
            *r_tok.get_unchecked_mut(p) = a / 3;
            *r_wt.get_unchecked_mut(p) = w;
            *r_rwt.get_unchecked_mut(a as usize) = w;
        }
    }
}

/// Zeroes `n` `u32` elements on device.
#[inline(always)]
pub(crate) fn run_zero_u32(dst: &mut DisjointSlice<u32>, n: u32) {
    let i = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if i < n {
        unsafe { *dst.get_unchecked_mut(i as usize) = 0 };
    }
}

/// Zeroes `n` `f32` elements starting at `off` on device.
#[inline(always)]
pub(crate) fn run_zero_f32(dst: &mut DisjointSlice<f32>, off: u32, n: u32) {
    let i = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if i < n {
        unsafe { *dst.get_unchecked_mut((off + i) as usize) = 0.0 };
    }
}
