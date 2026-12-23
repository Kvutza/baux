//! Variable-load routed MoE 2x-TF32 Tensor Core forward, adjoint gradient, and
//! pullback GEMMs (`64x64x16`, fixed CUDA-Graph-safe grid loops, `0 B` spills,
//! `0` FP atomics).

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::bgemm::{SA_STRIDE, SB_STRIDE, mma_dual, zero_acc};
use super::gemm::store_quad;
use crate::ptx::MmaTile;

#[derive(Clone, Copy)]
struct RouteSpan {
    exp_id: u32,
    rb: u32,
    col_blk: u32,
    load: u32,
    off: u32,
    row_blks: u32,
}

#[inline(always)]
fn decode_span(r_off: &[u32], r_load: &[u32], col_tiles: u32, arg: BeliefArg) -> Option<RouteSpan> {
    let row_blks = arg.k_dim.max(1);
    let per_exp = row_blks * col_tiles;
    let gid = thread::blockIdx_x();
    let exp_id = gid / per_exp;
    if exp_id >= arg.batch {
        return None;
    }
    let rem = gid - exp_id * per_exp;
    Some(RouteSpan {
        exp_id,
        rb: rem / col_tiles,
        col_blk: (rem % col_tiles) * 64,
        load: unsafe { *r_load.get_unchecked(exp_id as usize) },
        off: unsafe { *r_off.get_unchecked(exp_id as usize) },
        row_blks,
    })
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_rtile(
    dst: &mut DisjointSlice<f32>,
    base: u64,
    row_lim: u32,
    col_dim: u32,
    row_blk: u32,
    col_blk: u32,
    warp: u32,
    lane: u32,
    acc: [MmaTile; 4],
) {
    let row_out = row_blk + (warp >> 1) * 16 + (lane >> 2);
    let col_out = col_blk + (warp & 1) * 32 + ((lane & 3) << 1);
    store_quad(
        dst.as_mut_ptr(),
        base,
        col_dim,
        row_lim,
        col_dim,
        row_out,
        col_out,
        acc,
        1.0,
        false,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_fwd(
    x_hat: &[f32],
    p_mat: &[f32],
    sa: *mut f32,
    sb: *mut f32,
    bases: (u64, u64),
    p_rows: u32,
    col_blk: u32,
    kb: u32,
    tid: u32,
    arg: BeliefArg,
) {
    let m_str = u64::from(arg.m_dim);
    let mut idx = tid;
    while idx < 1024 {
        let (rc, lk) = (idx >> 4, idx & 15);
        let gk = kb + lk;
        let av = if rc < p_rows && gk < arg.m_dim {
            *x_hat.get_unchecked((bases.0 + u64::from(rc) * m_str + u64::from(gk)) as usize)
        } else {
            0.0
        };
        sa.add((rc * SA_STRIDE + lk) as usize).write(av);
        let gn = col_blk + rc;
        let bv = if gn < arg.n_dim && gk < arg.m_dim {
            *p_mat.get_unchecked((bases.1 + u64::from(gn) * m_str + u64::from(gk)) as usize)
        } else {
            0.0
        };
        sb.add((lk * SB_STRIDE + rc) as usize).write(bv);
        idx += 256;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_pull(
    dy: &[f32],
    b_mat: &[f32],
    sa: *mut f32,
    sb: *mut f32,
    bases: (u64, u64),
    p_rows: u32,
    col_blk: u32,
    kb: u32,
    tid: u32,
    arg: BeliefArg,
) {
    let (m_str, n_str) = (u64::from(arg.m_dim), u64::from(arg.n_dim));
    let mut idx = tid;
    while idx < 1024 {
        let (ar, ak) = (idx >> 4, idx & 15);
        let gka = kb + ak;
        let av = if ar < p_rows && gka < arg.n_dim {
            *dy.get_unchecked((bases.0 + u64::from(ar) * n_str + u64::from(gka)) as usize)
        } else {
            0.0
        };
        sa.add((ar * SA_STRIDE + ak) as usize).write(av);
        let (bk, bc) = (idx >> 6, idx & 63);
        let (gkb, gm) = (kb + bk, col_blk + bc);
        let bv = if gkb < arg.n_dim && gm < arg.m_dim {
            *b_mat.get_unchecked((bases.1 + u64::from(gkb) * m_str + u64::from(gm)) as usize)
        } else {
            0.0
        };
        sb.add((bk * SB_STRIDE + bc) as usize).write(bv);
        idx += 256;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_grad(
    r_buf: &[f32],
    x_hat: &[f32],
    sa: *mut f32,
    sb: *mut f32,
    bases: (u64, u64),
    tile: (u32, u32),
    load: u32,
    pb: u32,
    tid: u32,
    arg: BeliefArg,
) {
    let (n_str, m_str) = (u64::from(arg.m_dim), u64::from(arg.n_dim));
    let mut idx = tid;
    while idx < 1024 {
        let (lk, rc) = (idx >> 6, idx & 63);
        let gp = pb + lk;
        let (gn, gm) = (tile.0 + rc, tile.1 + rc);
        let av = if gp < load && gn < arg.m_dim {
            *r_buf.get_unchecked((bases.0 + u64::from(gp) * n_str + u64::from(gn)) as usize)
        } else {
            0.0
        };
        let bv = if gp < load && gm < arg.n_dim {
            *x_hat.get_unchecked((bases.1 + u64::from(gp) * m_str + u64::from(gm)) as usize)
        } else {
            0.0
        };
        sa.add((rc * SA_STRIDE + lk) as usize).write(av);
        sb.add((lk * SB_STRIDE + rc) as usize).write(bv);
        idx += 256;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn exec_routed<const PULL: bool>(
    a_mat: &[f32],
    b_mat: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    out: &mut DisjointSlice<f32>,
    sa: *mut f32,
    sb: *mut f32,
    arg: BeliefArg,
) {
    let col_dim = if PULL { arg.m_dim } else { arg.n_dim };
    let k_lim = if PULL { arg.n_dim } else { arg.m_dim };
    let Some(span) = decode_span(r_off, r_load, col_dim.div_ceil(64), arg) else {
        return;
    };
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let b_base = u64::from(span.exp_id) * u64::from(arg.n_dim) * u64::from(arg.m_dim);
    let mut row_p = span.rb * 64;
    while row_p < span.load {
        let p_rows = (span.load - row_p).min(64);
        let a_base = u64::from(span.off + row_p) * u64::from(k_lim);
        let out_base = u64::from(span.off + row_p) * u64::from(col_dim);
        let mut acc = zero_acc();
        let mut kb = 0u32;
        while kb < k_lim {
            unsafe {
                if PULL {
                    load_pull(
                        a_mat,
                        b_mat,
                        sa,
                        sb,
                        (a_base, b_base),
                        p_rows,
                        span.col_blk,
                        kb,
                        tid,
                        arg,
                    );
                } else {
                    load_fwd(
                        a_mat,
                        b_mat,
                        sa,
                        sb,
                        (a_base, b_base),
                        p_rows,
                        span.col_blk,
                        kb,
                        tid,
                        arg,
                    );
                }
            }
            thread::sync_threads();
            acc = unsafe { mma_dual(acc, sa, sb, warp, lane) };
            thread::sync_threads();
            kb += 16;
        }
        unsafe {
            store_rtile(
                out,
                out_base,
                p_rows,
                col_dim,
                0,
                span.col_blk,
                warp,
                lane,
                acc,
            )
        };
        row_p += span.row_blks * 64;
    }
}

/// Variable-load routed 2x-TF32 forward map (NT):
/// `U[off+p, n] = X_hat[off+p, m] @ P[e, n, m]^T`.
/// `BeliefArg`: `m_dim = m`, `n_dim = n`, `k_dim = row_blks`, `batch =
/// experts`. Launch: `experts * row_blks * ceil(n / 64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rcgls_fwd(
    x_hat: &[f32],
    p_mat: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    u_out: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SA: SharedArray<f32, 1280, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 1152, 16> = SharedArray::UNINIT;
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    exec_routed::<false>(x_hat, p_mat, r_off, r_load, u_out, sa, sb, arg);
}

/// Variable-load routed 2x-TF32 adjoint gradient (TN):
/// `G[e, n, m] = R[off..+load, n]^T @ X_hat[off..+load, m]` (zeros `G[e]` when
/// `load == 0`). `BeliefArg`: `m_dim = n`, `n_dim = m`, `batch = experts`.
/// Launch: `experts * ceil(n / 64) * ceil(m / 64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rcgls_grad(
    r_buf: &[f32],
    x_hat: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    g_out: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SA: SharedArray<f32, 1280, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 1152, 16> = SharedArray::UNINIT;
    let m_tiles = arg.n_dim.div_ceil(64);
    let nm_tiles = arg.m_dim.div_ceil(64) * m_tiles;
    let gid = thread::blockIdx_x();
    let exp_id = gid / nm_tiles;
    if exp_id >= arg.batch {
        return;
    }
    let tile = gid - exp_id * nm_tiles;
    let (row_blk, col_blk) = ((tile / m_tiles) * 64, (tile % m_tiles) * 64);
    let load = unsafe { *r_load.get_unchecked(exp_id as usize) };
    let off = unsafe { *r_off.get_unchecked(exp_id as usize) };
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    let (n_str, m_str) = (u64::from(arg.m_dim), u64::from(arg.n_dim));
    let bases = (u64::from(off) * n_str, u64::from(off) * m_str);
    let g_base = u64::from(exp_id) * n_str * m_str;
    let mut acc = zero_acc();
    let mut pb = 0u32;
    while pb < load {
        unsafe {
            load_grad(
                r_buf,
                x_hat,
                sa,
                sb,
                bases,
                (row_blk, col_blk),
                load,
                pb,
                tid,
                arg,
            )
        };
        thread::sync_threads();
        acc = unsafe { mma_dual(acc, sa, sb, warp, lane) };
        thread::sync_threads();
        pb += 16;
    }
    unsafe {
        store_rtile(
            g_out, g_base, arg.m_dim, arg.n_dim, row_blk, col_blk, warp, lane, acc,
        )
    };
}

/// Variable-load routed 2x-TF32 pullback (NN):
/// `dx_out[off+p, m] = dy[off+p, n] @ B[e, n, m]`.
/// `BeliefArg`: `m_dim = m`, `n_dim = n`, `k_dim = row_blks`, `batch =
/// experts`. Launch: `experts * row_blks * ceil(m / 64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_rcgls_pull(
    dy: &[f32],
    b_mat: &[f32],
    r_off: &[u32],
    r_load: &[u32],
    dx_out: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SA: SharedArray<f32, 1280, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 1152, 16> = SharedArray::UNINIT;
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    exec_routed::<true>(dy, b_mat, r_off, r_load, dx_out, sa, sb, arg);
}
