//! Variable-load routed MoE `[HS52]`/`[Nec19]` matrix-free PCGLS row
//! normalization, initial residual, and residual step kernels (`0 B` spills,
//! `0` FP atomics).

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::cgls::{YRead, col_sum4, sum8_inv};
use super::cgls_step::{StepCtx, exec_step};
use crate::fbt_math::half;

#[derive(Clone, Copy)]
struct RoutePos {
    exp_id: u32,
    p_init: u32,
    load: u32,
    off: u32,
    slots: u32,
    tid: u32,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn norm_routed<const GATHER: bool>(
    x_in: &[u16],
    r_tok: &[u32],
    x_hat: &mut DisjointSlice<f32>,
    slot: u32,
    m_dim: u32,
    aux: u32,
    tid: u32,
    sm: *mut f32,
) -> f32 {
    let xb_out = u64::from(slot) * u64::from(m_dim);
    let xb_in = if GATHER {
        u64::from(unsafe { *r_tok.get_unchecked(slot as usize) }) * u64::from(m_dim)
    } else {
        xb_out
    };
    let mut scale = 1.0f32;
    if aux == 0 {
        let mut x_sq = 0.0f32;
        let mut col = tid;
        while col < m_dim {
            let val = half(unsafe { *x_in.get_unchecked((xb_in + u64::from(col)) as usize) });
            x_sq = val.mul_add(val, x_sq);
            col += 256;
        }
        scale = unsafe { sum8_inv(sm, tid, x_sq) };
    }
    let mut col = tid;
    while col < m_dim {
        let val = half(unsafe { *x_in.get_unchecked((xb_in + u64::from(col)) as usize) }) * scale;
        unsafe { *x_hat.get_unchecked_mut((xb_out + u64::from(col)) as usize) = val };
        col += 256;
    }
    scale
}

#[inline(always)]
fn zero_dual(
    x_hat: &mut DisjointSlice<f32>,
    r_buf: &mut DisjointSlice<f32>,
    xb_out: u64,
    yb_out: u64,
    tid: u32,
    arg: BeliefArg,
) {
    let mut col = tid;
    while col < arg.m_dim {
        unsafe { *x_hat.get_unchecked_mut((xb_out + u64::from(col)) as usize) = 0.0 };
        col += 256;
    }
    let mut col = tid;
    while col < arg.n_dim {
        unsafe { *r_buf.get_unchecked_mut((yb_out + u64::from(col)) as usize) = 0.0 };
        col += 256;
    }
}

#[inline(always)]
fn dual_rnorm<const GATHER: bool, Y: YRead>(
    x_in: &[u16],
    y_in: Y,
    r_tok: &[u32],
    x_hat: &mut DisjointSlice<f32>,
    r_buf: &mut DisjointSlice<f32>,
    pos: RoutePos,
    arg: BeliefArg,
) {
    let out_row = u64::from(pos.exp_id) * u64::from(pos.slots) + u64::from(pos.p_init);
    let xb_out = out_row * u64::from(arg.m_dim);
    let yb_out = out_row * u64::from(arg.n_dim);
    if pos.p_init >= pos.load {
        zero_dual(x_hat, r_buf, xb_out, yb_out, pos.tid, arg);
        return;
    }
    let stride = (pos.load / pos.slots).max(1);
    let slot = pos.off + ((arg.offset + pos.p_init * stride) % pos.load);
    let x_row = if GATHER {
        u64::from(unsafe { *r_tok.get_unchecked(slot as usize) })
    } else {
        u64::from(slot)
    };
    let xb_in = x_row * u64::from(arg.m_dim);
    let yb_in = u64::from(slot) * u64::from(arg.n_dim);
    let mut col = pos.tid;
    while col < arg.m_dim {
        let val = half(unsafe { *x_in.get_unchecked((xb_in + u64::from(col)) as usize) });
        unsafe { *x_hat.get_unchecked_mut((xb_out + u64::from(col)) as usize) = val };
        col += 256;
    }
    let mut col = pos.tid;
    while col < arg.n_dim {
        let val = unsafe { y_in.read_at((yb_in + u64::from(col)) as usize) };
        unsafe { *r_buf.get_unchecked_mut((yb_out + u64::from(col)) as usize) = val };
        col += 256;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn exec_rnorm<const GATHER: bool, Y: YRead>(
    x_in: &[u16],
    y_in: Y,
    r_off: &[u32],
    r_load: &[u32],
    r_tok: &[u32],
    x_hat: &mut DisjointSlice<f32>,
    r_buf: &mut DisjointSlice<f32>,
    sm: *mut f32,
    arg: BeliefArg,
) {
    let slots = arg.k_dim.max(1);
    let gid = thread::blockIdx_x();
    let exp_id = gid / slots;
    let p_init = gid - exp_id * slots;
    if exp_id >= arg.batch {
        return;
    }
    let pos = RoutePos {
        exp_id,
        p_init,
        load: unsafe { *r_load.get_unchecked(exp_id as usize) },
        off: unsafe { *r_off.get_unchecked(exp_id as usize) },
        slots,
        tid: thread::threadIdx_x(),
    };
    if arg.aux == 2 {
        dual_rnorm::<GATHER, _>(x_in, y_in, r_tok, x_hat, r_buf, pos, arg);
        return;
    }
    let mut p = pos.p_init;
    while p < pos.load {
        let slot = pos.off + p;
        let scale =
            norm_routed::<GATHER>(x_in, r_tok, x_hat, slot, arg.m_dim, arg.aux, pos.tid, sm);
        let yb = u64::from(slot) * u64::from(arg.n_dim);
        let mut col = pos.tid;
        while col < arg.n_dim {
            let idx = (yb + u64::from(col)) as usize;
            let val = unsafe { y_in.read_at(idx) } * scale;
            unsafe { *r_buf.get_unchecked_mut(idx) = val };
            col += 256;
        }
        p += pos.slots;
    }
}

/// Routed row normalization (`GatherX = false`, FP16 `X` and FP16 `Y`).
/// `BeliefArg`: `m_dim = m`, `n_dim = n`, `k_dim = row_slots`, `batch =
/// experts`, `aux = skip_norm`. Launch: `experts * row_slots` blocks of 256
/// threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rcgls_norm(
    x_in: &[u16],
    y_in: &[u16],
    r_off: &[u32],
    r_load: &[u32],
    r_tok: &[u32],
    x_hat: &mut DisjointSlice<f32>,
    r_buf: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM: SharedArray<f32, 8> = SharedArray::UNINIT;
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    exec_rnorm::<false, _>(x_in, y_in, r_off, r_load, r_tok, x_hat, r_buf, sm, arg);
}

/// Routed row normalization (`GatherX = true`, FP16 `X[r_tok]` and FP32 `Y`).
/// Launch: `experts * row_slots` blocks of 256 threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rcgls_normf(
    x_in: &[u16],
    y_in: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    r_tok: &[u32],
    x_hat: &mut DisjointSlice<f32>,
    r_buf: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM: SharedArray<f32, 8> = SharedArray::UNINIT;
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    exec_rnorm::<true, _>(x_in, y_in, r_off, r_load, r_tok, x_hat, r_buf, sm, arg);
}

/// Variable-load routed coalesced initial residual in-place.
/// Launch: `experts * ceil(n / 64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rcgls_res(
    r_buf: &mut DisjointSlice<f32>,
    u_buf: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    r_sq: &mut DisjointSlice<f32>,
    y_sq: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM_R: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut SM_Y: SharedArray<f32, 256> = SharedArray::UNINIT;
    let n_blks = arg.n_dim.div_ceil(64);
    let gid = thread::blockIdx_x();
    let exp_id = gid / n_blks;
    let gx = gid - exp_id * n_blks;
    if exp_id >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let (tx, ty) = (tid & 63, tid >> 6);
    let col = gx * 64 + tx;
    let off = unsafe { *r_off.get_unchecked(exp_id as usize) };
    let load = unsafe { *r_load.get_unchecked(exp_id as usize) };
    let (mut acc_r, mut acc_y) = (0.0f32, 0.0f32);
    if col < arg.n_dim {
        let n_str = u64::from(arg.n_dim);
        let base = u64::from(off) * n_str + u64::from(col);
        let mut p = ty;
        while p < load {
            let idx = (base + u64::from(p) * n_str) as usize;
            let yv = unsafe { r_buf.as_mut_ptr().add(idx).read() };
            let rv = yv - unsafe { *u_buf.get_unchecked(idx) };
            unsafe { *r_buf.get_unchecked_mut(idx) = rv };
            acc_r = rv.mul_add(rv, acc_r);
            acc_y = yv.mul_add(yv, acc_y);
            p += 4;
        }
    }
    let sm_r = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_R) };
    let sm_y = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_Y) };
    unsafe {
        sm_r.add(tid as usize).write(acc_r);
        sm_y.add(tid as usize).write(acc_y);
    }
    thread::sync_threads();
    if ty == 0 && col < arg.n_dim {
        let sb = (u64::from(exp_id) * u64::from(arg.n_dim) + u64::from(col)) as usize;
        let txi = tx as usize;
        unsafe {
            *r_sq.get_unchecked_mut(sb) = col_sum4(sm_r, txi);
            *y_sq.get_unchecked_mut(sb) = col_sum4(sm_y, txi);
        }
    }
}

/// Variable-load routed coalesced `[HS52]` CGLS residual step.
/// Launch: `experts * ceil(n / 64)` blocks of 256 threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rcgls_step(
    r_buf: &mut DisjointSlice<f32>,
    u_buf: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    r_sq: &mut DisjointSlice<f32>,
    y_sq: &[f32],
    alpha: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM_U: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut SM_RU: SharedArray<f32, 256> = SharedArray::UNINIT;
    let n_blks = arg.n_dim.div_ceil(64);
    let gid = thread::blockIdx_x();
    let exp_id = gid / n_blks;
    let gx = gid - exp_id * n_blks;
    if exp_id >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let col = gx * 64 + (tid & 63);
    let off = unsafe { *r_off.get_unchecked(exp_id as usize) };
    let load = unsafe { *r_load.get_unchecked(exp_id as usize) };
    let n_str = u64::from(arg.n_dim);
    let ctx = StepCtx {
        base: u64::from(off) * n_str + u64::from(col),
        n_str,
        col,
        limit: load,
        n_dim: arg.n_dim,
        sb: (u64::from(exp_id) * n_str + u64::from(col)) as usize,
        scale: arg.scale,
        tid,
    };
    let sm_u = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_U) };
    let sm_ru = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_RU) };
    exec_step(r_buf, u_buf, r_sq, y_sq, alpha, sm_u, sm_ru, ctx);
}
