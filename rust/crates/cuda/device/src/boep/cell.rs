//! Coalesced 16-bin 1D bilinear SwiGLU operator inversion (`run_cell`),
//! shared with 64-expert routed `rcell.rs` (`0` derivatives, `0` FP atomics).

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use crate::fbt_math::half;

/// Branchless equivalent of `clamp(floor(x), 0, hi)` without calling libm
/// `floorf`.
#[inline(always)]
pub(crate) fn clamp_bin(x: f32, hi: u32) -> u32 {
    if x <= 0.0 {
        0
    } else if x >= hi as f32 {
        hi
    } else {
        x as u32
    }
}

#[inline(always)]
fn row_col(r_start: u32, idx: u32, width: u32) -> (u64, u64) {
    let (r, c) = if width.is_power_of_two() {
        (idx >> width.trailing_zeros(), idx & width.wrapping_sub(1))
    } else {
        (idx / width, idx % width)
    };
    (u64::from(r_start) + u64::from(r), u64::from(c))
}

#[inline(always)]
unsafe fn inv_rms_a(
    pre_gu: &[f32],
    red: *mut f32,
    r_start: u32,
    n_elems: u32,
    width: u32,
    tid: u32,
) -> f32 {
    let w = u64::from(width);
    let (mut sq, mut idx) = (0.0f32, tid);
    while idx < n_elems {
        let (rl, c) = row_col(r_start, idx, width);
        let av = *pre_gu.get_unchecked((rl * 2 * w + c) as usize);
        sq = av.mul_add(av, sq);
        idx += 256;
    }
    let wsum = warp::reduce_sum_f32(sq);
    if (tid & 31) == 0 {
        red.add((tid >> 5) as usize).write(wsum);
    }
    thread::sync_threads();
    if tid == 0 {
        let (mut tot, mut k) = (0.0f32, 0usize);
        while k < 8 {
            tot += red.add(k).read();
            k += 1;
        }
        red.write(1.0 / (tot / (n_elems.max(1) as f32)).sqrt().max(1.0e-4));
    }
    thread::sync_threads();
    red.read()
}

#[inline(always)]
unsafe fn accum_tile_bin(
    ta: *const f32,
    tb: *const f32,
    tz: *const f32,
    tbin: *const u32,
    acc: &mut [f32; 5],
    ctr_bin: f32,
    tid: u32,
    valid_n: usize,
) {
    let (stripe, bin) = ((tid >> 4) as usize, tid & 15);
    let k_hi = (stripe * 16 + 16).min(valid_n);
    let mut k = stripe * 16;
    while k < k_hi {
        if tbin.add(k).read() == bin {
            let (av, bv, zv) = (ta.add(k).read(), tb.add(k).read(), tz.add(k).read());
            let (da, bb) = (av - ctr_bin, bv * bv);
            acc[0] += bb;
            acc[1] = da.mul_add(bb, acc[1]);
            acc[2] = (da * da).mul_add(bb, acc[2]);
            acc[3] = bv.mul_add(zv, acc[3]);
            acc[4] = (da * bv).mul_add(zv, acc[4]);
        }
        k += 1;
    }
}

#[inline(always)]
unsafe fn accum_bin_stats(
    pre_gu: &[f32],
    z_out: &[u16],
    sm: (*mut f32, *mut f32, *mut f32, *mut f32, *mut u32),
    span: (u32, u32, u32),
    inv_a: f32,
    tid: u32,
) {
    let (ta, tb, tz, stats, tbin) = sm;
    let (r_start, n_elems, width) = span;
    let ctr_bin = (((tid & 15) as f32 + 0.5) * 0.5 - 4.0) / inv_a;
    let mut acc = [0.0f32; 5];
    let mut base = 0u32;
    while base < n_elems {
        let idx = base + tid;
        if idx < n_elems {
            let (rl, c) = row_col(r_start, idx, width);
            let gu = (rl * 2 * u64::from(width) + c) as usize;
            let av = *pre_gu.get_unchecked(gu);
            ta.add(tid as usize).write(av);
            tb.add(tid as usize)
                .write(*pre_gu.get_unchecked(gu + width as usize));
            tz.add(tid as usize).write(half(
                *z_out.get_unchecked((rl * u64::from(width) + c) as usize),
            ));
            tbin.add(tid as usize)
                .write(clamp_bin((av * inv_a + 4.0) * 2.0, 15));
        }
        thread::sync_threads();
        accum_tile_bin(
            ta,
            tb,
            tz,
            tbin,
            &mut acc,
            ctr_bin,
            tid,
            (n_elems - base).min(256) as usize,
        );
        thread::sync_threads();
        base += 256;
    }
    let off = (tid as usize) * 5;
    stats.add(off).write(acc[0]);
    stats.add(off + 1).write(acc[1]);
    stats.add(off + 2).write(acc[2]);
    stats.add(off + 3).write(acc[3]);
    stats.add(off + 4).write(acc[4]);
    thread::sync_threads();
}

#[inline(always)]
unsafe fn solve_bins(
    stats: *const f32,
    coef: (*mut f32, *mut f32, *mut f32),
    valid: *mut u32,
    inv_a: f32,
    k: usize,
) {
    let (alpha, beta, ctr) = coef;
    let (mut t0, mut t1, mut t2, mut q0, mut q1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut st = 0usize;
    while st < 16 {
        let off = (st * 16 + k) * 5;
        t0 += stats.add(off).read();
        t1 += stats.add(off + 1).read();
        t2 += stats.add(off + 2).read();
        q0 += stats.add(off + 3).read();
        q1 += stats.add(off + 4).read();
        st += 1;
    }
    let ctr_k = ((k as f32 + 0.5) * 0.5 - 4.0) / inv_a;
    let (a00, a22) = (
        t0 + (1.0e-5 * t0).max(1.0e-12),
        t2 + (1.0e-5 * t2).max(1.0e-12),
    );
    let det = a00 * a22 - t1 * t1;
    let ok = t0 > 1.0e-8 && det > 1.0e-20;
    alpha.add(k).write(if ok {
        ((a22 * q0 - t1 * q1) / det).clamp(-64.0, 64.0)
    } else {
        0.0
    });
    beta.add(k).write(if ok {
        ((a00 * q1 - t1 * q0) / det).clamp(-16.0, 16.0)
    } else {
        0.0
    });
    ctr.add(k).write(ctr_k);
    valid.add(k).write(u32::from(ok));
}

#[inline(always)]
unsafe fn inherit_bins(
    coef: (*mut f32, *mut f32, *mut f32),
    valid: *const u32,
    tmp: *mut f32,
    tid: u32,
) {
    let (alpha, beta, ctr) = coef;
    if tid < 16 {
        let k = tid as usize;
        let (mut src, mut dist) = (k, 1usize);
        if valid.add(k).read() == 0 {
            while dist < 16 {
                if k >= dist && valid.add(k - dist).read() != 0 {
                    src = k - dist;
                    break;
                }
                if k + dist < 16 && valid.add(k + dist).read() != 0 {
                    src = k + dist;
                    break;
                }
                dist += 1;
            }
        }
        tmp.add(k * 3).write(alpha.add(src).read());
        tmp.add(k * 3 + 1).write(beta.add(src).read());
        tmp.add(k * 3 + 2).write(ctr.add(src).read());
    }
    thread::sync_threads();
    if tid < 16 {
        let k = tid as usize;
        alpha.add(k).write(tmp.add(k * 3).read());
        beta.add(k).write(tmp.add(k * 3 + 1).read());
        ctr.add(k).write(tmp.add(k * 3 + 2).read());
    }
    thread::sync_threads();
}

#[inline(always)]
unsafe fn apply_bilinear(
    pre_gu: &[f32],
    act_tgt: &[f32],
    gu_tgt: &mut DisjointSlice<f32>,
    coef: (*const f32, *const f32, *const f32),
    span: (u32, u32, u32),
    inv_a: f32,
    tid: u32,
) {
    let (alpha, beta, ctr) = coef;
    let (r_start, n_elems, width) = span;
    let w = u64::from(width);
    let mut idx = tid;
    while idx < n_elems {
        let (rl, c) = row_col(r_start, idx, width);
        let gu = (rl * 2 * w + c) as usize;
        let av = *pre_gu.get_unchecked(gu);
        let bv = *pre_gu.get_unchecked(gu + width as usize);
        let k = clamp_bin((av * inv_a + 4.0) * 2.0, 15) as usize;
        let rz = *act_tgt.get_unchecked((rl * w + c) as usize);
        let (al, be, ct) = (alpha.add(k).read(), beta.add(k).read(), ctr.add(k).read());
        *gu_tgt.get_unchecked_mut(gu) = rz * be * bv;
        *gu_tgt.get_unchecked_mut(gu + width as usize) = rz * be.mul_add(av - ct, al);
        idx += 256;
    }
}

/// Shared 16-bin 1D bilinear SwiGLU operator inversion across `[r_start ..
/// r_start + n_rows) x width`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bilinear_swiglu_slr(
    pre_gu: &[f32],
    z_out: &[u16],
    act_tgt: &[f32],
    gu_tgt: &mut DisjointSlice<f32>,
    r_start: u32,
    n_rows: u32,
    width: u32,
) {
    static mut TA: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut TB: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut TZ: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut TBIN: SharedArray<u32, 256> = SharedArray::UNINIT;
    static mut STATS: SharedArray<f32, 1280> = SharedArray::UNINIT;
    static mut ALPHA: SharedArray<f32, 16> = SharedArray::UNINIT;
    static mut BETA: SharedArray<f32, 16> = SharedArray::UNINIT;
    static mut CTR: SharedArray<f32, 16> = SharedArray::UNINIT;
    static mut VALID: SharedArray<u32, 16> = SharedArray::UNINIT;
    static mut RED: SharedArray<f32, 8> = SharedArray::UNINIT;

    let (tid, n_elems) = (thread::threadIdx_x(), n_rows * width);
    let ta = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TA) };
    let tb = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TB) };
    let tz = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TZ) };
    let tbin = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TBIN) };
    let stats = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STATS) };
    let alpha = unsafe { SharedArray::as_raw_mut_ptr(&raw mut ALPHA) };
    let beta = unsafe { SharedArray::as_raw_mut_ptr(&raw mut BETA) };
    let ctr = unsafe { SharedArray::as_raw_mut_ptr(&raw mut CTR) };
    let valid = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALID) };
    let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };

    let inv_a = unsafe { inv_rms_a(pre_gu, red, r_start, n_elems, width, tid) };
    unsafe {
        accum_bin_stats(
            pre_gu,
            z_out,
            (ta, tb, tz, stats, tbin),
            (r_start, n_elems, width),
            inv_a,
            tid,
        )
    };
    if tid < 16 {
        unsafe { solve_bins(stats, (alpha, beta, ctr), valid, inv_a, tid as usize) };
    }
    thread::sync_threads();
    unsafe { inherit_bins((alpha, beta, ctr), valid, stats, tid) };
    unsafe {
        apply_bilinear(
            pre_gu,
            act_tgt,
            gu_tgt,
            (alpha, beta, ctr),
            (r_start, n_elems, width),
            inv_a,
            tid,
        )
    };
}

/// Coalesced 16-bin 1D bilinear SwiGLU inversion for shared FFN
/// (`rows.div_ceil(32)` CTAs x 256 threads).
#[inline(always)]
pub(crate) fn run_cell(
    pre_gu: &[f32],
    z_out: &[u16],
    act_tgt: &[f32],
    gu_tgt: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    let r0 = thread::blockIdx_x() * 32;
    if r0 >= arg.rows || arg.m_dim == 0 {
        return;
    }
    bilinear_swiglu_slr(
        pre_gu,
        z_out,
        act_tgt,
        gu_tgt,
        r0,
        (arg.rows - r0).min(32),
        arg.m_dim,
    );
}
