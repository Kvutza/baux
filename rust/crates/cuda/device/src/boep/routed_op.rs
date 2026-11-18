//! Routed MoE Direct Multi-Hop operator identification kernels (`boep_rxz`,
//! `boep_rxz_ema`, `boep_rb_solve`) upgraded to `64x64x32` FP16/BF16 Tensor
//! Cores (256 threads, coalesced row loads, `0 B` spills).

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::gemm::{S_COL, S_ROW, mma_nn_k32, mma_nt_k32, store_quad};
use crate::ptx::{self, MmaTile};

#[inline(always)]
pub(super) unsafe fn zero_64x64(
    out: &mut DisjointSlice<f32>,
    base: u64,
    row0: u32,
    col0: u32,
    ld: u32,
    tid: u32,
) {
    let mut e = tid;
    while e < 4096 {
        let (r, c) = (e >> 6, e & 63);
        let idx = (base + u64::from(row0 + r) * u64::from(ld) + u64::from(col0 + c)) as usize;
        *out.get_unchecked_mut(idx) = 0.0;
        e += 256;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_rxz(
    x_ro: &[u16],
    r_act: &[u16],
    r_tok: &[u32],
    sa: *mut u16,
    sb: *mut u16,
    first: u32,
    load: u32,
    pb: u32,
    row0: u32,
    col0: u32,
    tid: u32,
) {
    let mut e = tid;
    while e < 2048 {
        let (k, rc) = (e >> 6, e & 63);
        let valid = pb + k < load;
        let p = (first + pb + k) as usize;
        let xv = if valid {
            let tok = *r_tok.get_unchecked(p) as usize;
            *x_ro.get_unchecked(tok * 512 + (row0 + rc) as usize)
        } else {
            0
        };
        sa.add((rc * S_ROW + k) as usize).write(xv);
        let av = if valid {
            *r_act.get_unchecked(p * 256 + (col0 + rc) as usize)
        } else {
            0
        };
        sb.add((rc * S_ROW + k) as usize).write(av);
        e += 256;
    }
}

/// Direct Multi-Hop routed cross-covariance across 64 experts (`64x64x32`
/// FP16): `out_xz[e, 512, 256] (+)= sum_{p in e} X_ro[r_tok[p]]^T @ r_act[p]`.
/// Launch: `64 * 8 * 4 = 2048` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rxz(
    x_ro: &[u16],
    r_act: &[u16],
    r_off: &[u32],
    r_load: &[u32],
    r_tok: &[u32],
    out_xz: &mut DisjointSlice<f32>,
    load_sum: &mut DisjointSlice<u32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;

    let bid = thread::blockIdx_x();
    let (exp_id, row0, col0) = ((bid >> 5) as usize, ((bid >> 2) & 7) * 64, (bid & 3) * 64);
    let tid = thread::threadIdx_x();
    let (load, first) = unsafe { (*r_load.get_unchecked(exp_id), *r_off.get_unchecked(exp_id)) };
    if (bid & 31) == 0 && tid == 0 {
        let prev = if arg.accum != 0 {
            unsafe { *load_sum.get_unchecked_mut(exp_id) }
        } else {
            0
        };
        unsafe { *load_sum.get_unchecked_mut(exp_id) = prev + load };
    }
    let dst_base = (exp_id as u64) * 512 * 256;
    if load == 0 {
        if arg.accum == 0 {
            unsafe { zero_64x64(out_xz, dst_base, row0, col0, 256, tid) };
        }
        return;
    }
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    let (sa_base, sb_base) = unsafe {
        (
            ptx::shared_addr(sa as *const u8),
            ptx::shared_addr(sb as *const u8),
        )
    };
    let (warp, lane) = (tid >> 5, tid & 31);
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    let mut pb = 0u32;
    while pb < load {
        unsafe { load_rxz(x_ro, r_act, r_tok, sa, sb, first, load, pb, row0, col0, tid) };
        thread::sync_threads();
        acc = unsafe { mma_nt_k32::<false>(acc, sa_base, sb_base, warp, lane) };
        thread::sync_threads();
        pb += 32;
    }
    let r0 = row0 + (warp >> 1) * 16 + (lane >> 2);
    let c0 = col0 + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            out_xz.as_mut_ptr(),
            dst_base,
            256,
            512,
            256,
            r0,
            c0,
            acc,
            1.0,
            arg.accum != 0,
        )
    };
}

/// Streaming Bayesian cross-covariance EMA per routed expert.
/// Launch: `64` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rxz_ema(
    batch_xz: &[f32],
    load_sum: &[u32],
    ema_xz: &mut DisjointSlice<f32>,
    seen_flag: &mut DisjointSlice<u32>,
    arg: GemmArg,
) {
    let (exp_id, ltid) = (
        thread::blockIdx_x() as usize,
        thread::threadIdx_x() as usize,
    );
    let load = unsafe { *load_sum.get_unchecked(exp_id) };
    if load == 0 {
        return;
    }
    let rho = if unsafe { *seen_flag.get_unchecked_mut(exp_id) } != 0 {
        arg.scale
    } else {
        0.0
    };
    let omr = (1.0 - rho) / (load as f32);
    let base = exp_id * 512 * 256;
    let mut i = ltid;
    while i < 512 * 256 {
        let idx = base + i;
        let cur = unsafe { *ema_xz.get_unchecked_mut(idx) };
        let bat = unsafe { *batch_xz.get_unchecked(idx) };
        unsafe { *ema_xz.get_unchecked_mut(idx) = rho.mul_add(cur, omr * bat) };
        i += 256;
    }
    thread::sync_threads();
    if ltid == 0 {
        unsafe { *seen_flag.get_unchecked_mut(exp_id) = 1 };
    }
}

/// Batched Direct Multi-Hop operator solve: `b_out[e] = inv_ro @ ema_xz[e]`
/// (`64x64x32` BF16). Launch: `64 * 8 * 4 = 2048` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rb_solve(inv_ro: &[f32], ema_xz: &[f32], b_out: &mut DisjointSlice<f32>) {
    static mut SA: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 2304, 16> = SharedArray::UNINIT;

    let bid = thread::blockIdx_x();
    let (e_base, row0, col0) = (
        ((bid >> 5) as u64) * 512 * 256,
        ((bid >> 2) & 7) * 64,
        (bid & 3) * 64,
    );
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    let (sa_base, sb_base) = unsafe {
        (
            ptx::shared_addr(sa as *const u8),
            ptx::shared_addr(sb as *const u8),
        )
    };
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    let mut kb = 0u32;
    while kb < 512 {
        let mut e = tid;
        while e < 2048 {
            let (r, k) = (e >> 5, e & 31);
            let av = unsafe { *inv_ro.get_unchecked(((row0 + r) * 512 + kb + k) as usize) };
            unsafe { sa.add((r * S_ROW + k) as usize).write(ptx::cvt_bf16(av)) };
            let (ka, c) = (e >> 6, e & 63);
            let bv = unsafe {
                *ema_xz.get_unchecked((e_base + u64::from((kb + ka) * 256 + col0 + c)) as usize)
            };
            unsafe { sb.add((ka * S_COL + c) as usize).write(ptx::cvt_bf16(bv)) };
            e += 256;
        }
        thread::sync_threads();
        acc = unsafe { mma_nn_k32::<true>(acc, sa_base, sb_base, warp, lane) };
        thread::sync_threads();
        kb += 32;
    }
    let r0 = row0 + (warp >> 1) * 16 + (lane >> 2);
    let c0 = col0 + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            b_out.as_mut_ptr(),
            e_base,
            256,
            512,
            256,
            r0,
            c0,
            acc,
            1.0,
            false,
        )
    };
}
