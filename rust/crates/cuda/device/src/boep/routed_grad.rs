//! Routed MoE BO-EP pullback, forward pre-activation, and descent gradient
//! kernels (`boep_rdown_grad`, `boep_rpull_dir`, `boep_rgu_fwd`,
//! `boep_rgu_grad`) upgraded to `64x64x32` FP16/BF16 Tensor Cores (256 threads,
//! coalesced loads, dynamic `row_blks`, `0 B` spills).

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::gemm::{S_COL, S_ROW, mma_nn_k32, mma_nt_k32, stage_32x64, store_quad};
use super::routed_op::zero_64x64;
use crate::fbt_math::half;
use crate::ptx::{self, MmaTile};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_rdown(
    r_act: &[u16],
    r_tok: &[u32],
    r_wt: &[u16],
    delta: &[f32],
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
        let a = if pb + k < load {
            let p = (first + pb + k) as usize;
            half(*r_wt.get_unchecked(p))
                * half(*r_act.get_unchecked(p * 256 + (row0 + rc) as usize))
        } else {
            0.0
        };
        sa.add((rc * S_ROW + k) as usize).write(ptx::cvt_bf16(a));
        e += 256;
    }
    let mut e2 = tid;
    while e2 < 2048 {
        let (k, rc) = (e2 >> 6, e2 & 63);
        let b = if pb + k < load {
            let tok = *r_tok.get_unchecked((first + pb + k) as usize) as usize;
            *delta.get_unchecked(tok * 512 + (col0 + rc) as usize)
        } else {
            0.0
        };
        sb.add((rc * S_ROW + k) as usize).write(ptx::cvt_bf16(b));
        e2 += 256;
    }
}

/// Routed `expert_down` descent gradient across 64 experts (`64x64x32` BF16).
/// Launch: `64 * 4 * 8 = 2048` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rdown_grad(
    r_act: &[u16],
    r_off: &[u32],
    r_load: &[u32],
    r_tok: &[u32],
    r_wt: &[u16],
    delta: &[f32],
    out_grad: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;

    let bid = thread::blockIdx_x();
    let (exp_id, row0, col0) = ((bid >> 5) as usize, ((bid >> 3) & 3) * 64, (bid & 7) * 64);
    let tid = thread::threadIdx_x();
    let (load, first) = unsafe { (*r_load.get_unchecked(exp_id), *r_off.get_unchecked(exp_id)) };
    let dst_base = u64::from(arg.offset) + (exp_id as u64) * 256 * 512;
    if load == 0 {
        if arg.accum == 0 {
            unsafe { zero_64x64(out_grad, dst_base, row0, col0, 512, tid) };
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
        unsafe {
            load_rdown(
                r_act, r_tok, r_wt, delta, sa, sb, first, load, pb, row0, col0, tid,
            )
        };
        thread::sync_threads();
        acc = unsafe { mma_nt_k32::<true>(acc, sa_base, sb_base, warp, lane) };
        thread::sync_threads();
        pb += 32;
    }
    let r0 = row0 + (warp >> 1) * 16 + (lane >> 2);
    let c0 = col0 + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            out_grad.as_mut_ptr(),
            dst_base,
            512,
            256,
            512,
            r0,
            c0,
            acc,
            arg.scale,
            arg.accum != 0,
        )
    };
}

struct RpullTile {
    first: u32,
    load: u32,
    p0: u32,
    b_base: u64,
    kb: u32,
    col0: u32,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_rpull(
    delta: &[f32],
    b_op: &[f32],
    r_tok: &[u32],
    r_wt: &[u16],
    sa: *mut u16,
    sb: *mut u16,
    t: RpullTile,
    tid: u32,
) {
    let mut e = tid;
    while e < 2048 {
        let (r, k) = (e >> 5, e & 31);
        let a = if t.p0 + r < t.load {
            let p = (t.first + t.p0 + r) as usize;
            let tok = *r_tok.get_unchecked(p) as usize;
            half(*r_wt.get_unchecked(p)) * *delta.get_unchecked(tok * 512 + (t.kb + k) as usize)
        } else {
            0.0
        };
        sa.add((r * S_ROW + k) as usize).write(ptx::cvt_bf16(a));
        let (ka, col) = (e >> 6, e & 63);
        let b =
            *b_op.get_unchecked((t.b_base + u64::from((t.kb + ka) * 256 + t.col0 + col)) as usize);
        sb.add((ka * S_COL + col) as usize).write(ptx::cvt_bf16(b));
        e += 256;
    }
}

/// Direct Multi-Hop pullback for 64 routed experts (`64x64x32` BF16, dynamic
/// `row_blks = arg.aux`). Launch: `64 * row_blks * 4` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rpull_dir(
    delta: &[f32],
    b_op: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    r_tok: &[u32],
    r_wt: &[u16],
    r_act_tgt: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 2304, 16> = SharedArray::UNINIT;

    let row_blks = arg.aux.max(1);
    let per_exp = row_blks * 4;
    let bid = thread::blockIdx_x();
    let exp_id = (bid / per_exp) as usize;
    let rem = bid % per_exp;
    let (gy, col0) = (rem >> 2, (rem & 3) * 64);
    let (load, first) = unsafe { (*r_load.get_unchecked(exp_id), *r_off.get_unchecked(exp_id)) };
    let mut p0 = gy * 64;
    if p0 >= load {
        return;
    }
    let b_base = u64::from(arg.offset) + (exp_id as u64) * 512 * 256;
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
    let out_base = u64::from(first) * 256;
    let wr = (warp >> 1) * 16 + (lane >> 2);
    let wc = col0 + (warp & 1) * 32 + ((lane & 3) << 1);

    while p0 < load {
        let mut acc = [
            MmaTile::zero(),
            MmaTile::zero(),
            MmaTile::zero(),
            MmaTile::zero(),
        ];
        let mut kb = 0u32;
        while kb < 512 {
            let tile = RpullTile {
                first,
                load,
                p0,
                b_base,
                kb,
                col0,
            };
            unsafe { load_rpull(delta, b_op, r_tok, r_wt, sa, sb, tile, tid) };
            thread::sync_threads();
            acc = unsafe { mma_nn_k32::<true>(acc, sa_base, sb_base, warp, lane) };
            thread::sync_threads();
            kb += 32;
        }
        unsafe {
            store_quad(
                r_act_tgt.as_mut_ptr(),
                out_base,
                256,
                load,
                256,
                p0 + wr,
                wc,
                acc,
                1.0,
                false,
            )
        };
        p0 += row_blks * 64;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn rgu_kloop(
    x_moe: &[u16],
    weights: &[u16],
    r_tok: &[u32],
    smem: (*mut u16, *mut u16, u32, u32),
    span: (u32, u32, u32, u32),
    w_base: u64,
    w_aln: bool,
    tid: u32,
) -> [MmaTile; 4] {
    let (sa, sb, sa_base, sb_base) = smem;
    let (first, load, p0, col0) = span;
    let (warp, lane) = (tid >> 5, tid & 31);
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    let mut kb = 0u32;
    while kb < 512 {
        stage_32x64(
            weights, sb, sb_base, w_base, 512, kb, 512, col0, 512, 0, w_aln,
        );
        let inflight = ptx::cp_async_commit();
        let mut e = tid;
        while e < 2048 {
            let (r, k) = (e >> 5, e & 31);
            let a = if p0 + r < load {
                let tok = *r_tok.get_unchecked((first + p0 + r) as usize) as usize;
                *x_moe.get_unchecked(tok * 512 + (kb + k) as usize)
            } else {
                0
            };
            sa.add((r * S_ROW + k) as usize).write(a);
            e += 256;
        }
        inflight.wait_all();
        thread::sync_threads();
        acc = mma_nn_k32::<false>(acc, sa_base, sb_base, warp, lane);
        thread::sync_threads();
        kb += 32;
    }
    acc
}

/// Forward-only pre-activation projection for 64 routed `expert_gate_up`
/// (`64x64x32` FP16, `cp.async` weights). Launch: `64 * row_blks * 8` blocks of
/// 256 threads (`row_blks = arg.aux.max(1)`).
#[inline(always)]
pub(crate) fn run_rgu_fwd(
    x_moe: &[u16],
    weights: &[u16],
    r_off: &[u32],
    r_load: &[u32],
    r_tok: &[u32],
    r_pre_gu: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 2304, 16> = SharedArray::UNINIT;
    let (row_blks, bid, tid) = (arg.aux.max(1), thread::blockIdx_x(), thread::threadIdx_x());
    let per_exp = row_blks * 8;
    let (exp_id, rem) = ((bid / per_exp) as usize, bid % per_exp);
    let (gy, col0) = (rem >> 3, (rem & 7) * 64);
    let (load, first) = unsafe { (*r_load.get_unchecked(exp_id), *r_off.get_unchecked(exp_id)) };
    let mut p0 = gy * 64;
    if p0 >= load {
        return;
    }
    let w_base = u64::from(arg.offset) + (exp_id as u64) * 512 * 512;
    let w_aln = ((weights.as_ptr() as usize) & 15) == 0 && (w_base & 7) == 0;
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    let smem = unsafe {
        (
            sa,
            sb,
            ptx::shared_addr(sa as *const u8),
            ptx::shared_addr(sb as *const u8),
        )
    };
    let (warp, lane) = (tid >> 5, tid & 31);
    let (wr, wc) = (
        (warp >> 1) * 16 + (lane >> 2),
        col0 + (warp & 1) * 32 + ((lane & 3) << 1),
    );
    while p0 < load {
        let acc = unsafe {
            rgu_kloop(
                x_moe,
                weights,
                r_tok,
                smem,
                (first, load, p0, col0),
                w_base,
                w_aln,
                tid,
            )
        };
        unsafe {
            store_quad(
                r_pre_gu.as_mut_ptr(),
                u64::from(first) * 512,
                512,
                load,
                512,
                p0 + wr,
                wc,
                acc,
                1.0,
                false,
            )
        };
        p0 += row_blks * 64;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_rgug(
    x_moe: &[u16],
    r_gu_tgt: &[f32],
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
        let a = if valid {
            let tok = *r_tok.get_unchecked(p) as usize;
            half(*x_moe.get_unchecked(tok * 512 + (row0 + rc) as usize))
        } else {
            0.0
        };
        sa.add((rc * S_ROW + k) as usize).write(ptx::cvt_bf16(a));
        let b = if valid {
            *r_gu_tgt.get_unchecked(p * 512 + (col0 + rc) as usize)
        } else {
            0.0
        };
        sb.add((rc * S_ROW + k) as usize).write(ptx::cvt_bf16(b));
        e += 256;
    }
}

/// Routed `expert_gate_up` descent gradient across 64 experts (`64x64x32`
/// BF16). Launch: `64 * 8 * 8 = 4096` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rgu_grad(
    x_moe: &[u16],
    r_gu_tgt: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    r_tok: &[u32],
    out_grad: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;

    let bid = thread::blockIdx_x();
    let (exp_id, row0, col0) = ((bid >> 6) as usize, ((bid >> 3) & 7) * 64, (bid & 7) * 64);
    let tid = thread::threadIdx_x();
    let (load, first) = unsafe { (*r_load.get_unchecked(exp_id), *r_off.get_unchecked(exp_id)) };
    let dst_base = u64::from(arg.offset) + (exp_id as u64) * 512 * 512;
    if load == 0 {
        if arg.accum == 0 {
            unsafe { zero_64x64(out_grad, dst_base, row0, col0, 512, tid) };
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
        unsafe {
            load_rgug(
                x_moe, r_gu_tgt, r_tok, sa, sb, first, load, pb, row0, col0, tid,
            )
        };
        thread::sync_threads();
        acc = unsafe { mma_nt_k32::<true>(acc, sa_base, sb_base, warp, lane) };
        thread::sync_threads();
        pb += 32;
    }
    let r0 = row0 + (warp >> 1) * 16 + (lane >> 2);
    let c0 = col0 + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            out_grad.as_mut_ptr(),
            dst_base,
            512,
            512,
            512,
            r0,
            c0,
            acc,
            arg.scale,
            arg.accum != 0,
        )
    };
}
