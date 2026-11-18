//! Variable-load routed MoE `[HS52]`/`[Nec19]` matrix-free PCGLS & pullback
//! kernels (`64x64x16` 2x-TF32 Tensor Cores, fixed CUDA-Graph-safe grid loops,
//! `0 B` spills, `0` FP atomics).

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::bgemm::{SA_STRIDE, SB_STRIDE, mma_dual};
use super::gemm::store_quad;
use crate::fbt_math::half;
use crate::ptx::MmaTile;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn norm_routed_row<const GATHER: bool>(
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
        let wsum = warp::reduce_sum_f32(x_sq);
        if (tid & 31) == 0 {
            unsafe { sm.add((tid >> 5) as usize).write(wsum) };
        }
        thread::sync_threads();
        if tid == 0 {
            let mut tot = 0.0f32;
            let mut k = 0usize;
            while k < 8 {
                tot += unsafe { sm.add(k).read() };
                k += 1;
            }
            let inv = if tot > 1.0e-12 {
                tot.sqrt().recip()
            } else {
                0.0
            };
            unsafe { sm.write(inv) };
        }
        thread::sync_threads();
        scale = unsafe { sm.read() };
    }
    let mut col = tid;
    while col < m_dim {
        let val = half(unsafe { *x_in.get_unchecked((xb_in + u64::from(col)) as usize) }) * scale;
        unsafe { *x_hat.get_unchecked_mut((xb_out + u64::from(col)) as usize) = val };
        col += 256;
    }
    scale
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
    let slots = arg.k_dim.max(1);
    let gid = thread::blockIdx_x();
    let exp_id = gid / slots;
    let p_init = gid - exp_id * slots;
    if exp_id >= arg.batch {
        return;
    }
    let load = unsafe { *r_load.get_unchecked(exp_id as usize) };
    let off = unsafe { *r_off.get_unchecked(exp_id as usize) };
    let tid = thread::threadIdx_x();
    if arg.aux == 2 {
        let xb_out =
            (u64::from(exp_id) * u64::from(slots) + u64::from(p_init)) * u64::from(arg.m_dim);
        let yb_out =
            (u64::from(exp_id) * u64::from(slots) + u64::from(p_init)) * u64::from(arg.n_dim);
        if p_init >= load {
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
            return;
        }
        let stride = (load / slots).max(1);
        let slot = off + ((arg.offset + p_init * stride) % load);
        let xb_in = u64::from(slot) * u64::from(arg.m_dim);
        let yb_in = u64::from(slot) * u64::from(arg.n_dim);
        let mut col = tid;
        while col < arg.m_dim {
            let val = half(unsafe { *x_in.get_unchecked((xb_in + u64::from(col)) as usize) });
            unsafe { *x_hat.get_unchecked_mut((xb_out + u64::from(col)) as usize) = val };
            col += 256;
        }
        let mut col = tid;
        while col < arg.n_dim {
            let val = half(unsafe { *y_in.get_unchecked((yb_in + u64::from(col)) as usize) });
            unsafe { *r_buf.get_unchecked_mut((yb_out + u64::from(col)) as usize) = val };
            col += 256;
        }
        return;
    }
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    let mut p = p_init;
    while p < load {
        let slot = off + p;
        let scale = norm_routed_row::<false>(x_in, r_tok, x_hat, slot, arg.m_dim, arg.aux, tid, sm);
        let yb = u64::from(slot) * u64::from(arg.n_dim);
        let mut col = tid;
        while col < arg.n_dim {
            let idx = (yb + u64::from(col)) as usize;
            let val = half(unsafe { *y_in.get_unchecked(idx) }) * scale;
            unsafe { *r_buf.get_unchecked_mut(idx) = val };
            col += 256;
        }
        p += slots;
    }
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
    let slots = arg.k_dim.max(1);
    let gid = thread::blockIdx_x();
    let exp_id = gid / slots;
    let p_init = gid - exp_id * slots;
    if exp_id >= arg.batch {
        return;
    }
    let load = unsafe { *r_load.get_unchecked(exp_id as usize) };
    let off = unsafe { *r_off.get_unchecked(exp_id as usize) };
    let tid = thread::threadIdx_x();
    if arg.aux == 2 {
        let xb_out =
            (u64::from(exp_id) * u64::from(slots) + u64::from(p_init)) * u64::from(arg.m_dim);
        let yb_out =
            (u64::from(exp_id) * u64::from(slots) + u64::from(p_init)) * u64::from(arg.n_dim);
        if p_init >= load {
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
            return;
        }
        let stride = (load / slots).max(1);
        let slot = off + ((arg.offset + p_init * stride) % load);
        let tok = unsafe { *r_tok.get_unchecked(slot as usize) };
        let xb_in = u64::from(tok) * u64::from(arg.m_dim);
        let yb_in = u64::from(slot) * u64::from(arg.n_dim);
        let mut col = tid;
        while col < arg.m_dim {
            let val = half(unsafe { *x_in.get_unchecked((xb_in + u64::from(col)) as usize) });
            unsafe { *x_hat.get_unchecked_mut((xb_out + u64::from(col)) as usize) = val };
            col += 256;
        }
        let mut col = tid;
        while col < arg.n_dim {
            let val = unsafe { *y_in.get_unchecked((yb_in + u64::from(col)) as usize) };
            unsafe { *r_buf.get_unchecked_mut((yb_out + u64::from(col)) as usize) = val };
            col += 256;
        }
        return;
    }
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    let mut p = p_init;
    while p < load {
        let slot = off + p;
        let scale = norm_routed_row::<true>(x_in, r_tok, x_hat, slot, arg.m_dim, arg.aux, tid, sm);
        let yb = u64::from(slot) * u64::from(arg.n_dim);
        let mut col = tid;
        while col < arg.n_dim {
            let idx = (yb + u64::from(col)) as usize;
            let val = unsafe { *y_in.get_unchecked(idx) } * scale;
            unsafe { *r_buf.get_unchecked_mut(idx) = val };
            col += 256;
        }
        p += slots;
    }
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
            *r_sq.get_unchecked_mut(sb) = sm_r.add(txi).read()
                + sm_r.add(64 + txi).read()
                + sm_r.add(128 + txi).read()
                + sm_r.add(192 + txi).read();
            *y_sq.get_unchecked_mut(sb) = sm_y.add(txi).read()
                + sm_y.add(64 + txi).read()
                + sm_y.add(128 + txi).read()
                + sm_y.add(192 + txi).read();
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
    let (tx, ty) = (tid & 63, tid >> 6);
    let col = gx * 64 + tx;
    let off = unsafe { *r_off.get_unchecked(exp_id as usize) };
    let load = unsafe { *r_load.get_unchecked(exp_id as usize) };
    let n_str = u64::from(arg.n_dim);
    let base = u64::from(off) * n_str + u64::from(col);
    let (mut acc_u, mut acc_ru) = (0.0f32, 0.0f32);
    if col < arg.n_dim {
        let mut p = ty;
        while p < load {
            let idx = (base + u64::from(p) * n_str) as usize;
            let rv = unsafe { r_buf.as_mut_ptr().add(idx).read() };
            let uv = unsafe { *u_buf.get_unchecked(idx) };
            acc_u = uv.mul_add(uv, acc_u);
            acc_ru = rv.mul_add(uv, acc_ru);
            p += 4;
        }
    }
    let sm_u = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_U) };
    let sm_ru = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_RU) };
    unsafe {
        sm_u.add(tid as usize).write(acc_u);
        sm_ru.add(tid as usize).write(acc_ru);
    }
    thread::sync_threads();
    let txi = tx as usize;
    if ty == 0 && col < arg.n_dim {
        let u_norm = unsafe {
            sm_u.add(txi).read()
                + sm_u.add(64 + txi).read()
                + sm_u.add(128 + txi).read()
                + sm_u.add(192 + txi).read()
        };
        let ru_dot = unsafe {
            sm_ru.add(txi).read()
                + sm_ru.add(64 + txi).read()
                + sm_ru.add(128 + txi).read()
                + sm_ru.add(192 + txi).read()
        };
        let sb = (u64::from(exp_id) * n_str + u64::from(col)) as usize;
        let rv_sq = unsafe { r_sq.as_mut_ptr().add(sb).read() };
        let yv_sq = unsafe { *y_sq.get_unchecked(sb) };
        let active =
            load > 0 && rv_sq > arg.scale * yv_sq.max(1.0e-24) && ru_dot > 0.0 && u_norm > 1.0e-24;
        let step = if active { ru_dot / u_norm } else { 0.0 };
        unsafe {
            sm_u.add(txi).write(step);
            *alpha.get_unchecked_mut(sb) = step;
        }
    }
    thread::sync_threads();
    let step = unsafe { sm_u.add(txi).read() };
    let mut acc_rn = 0.0f32;
    if col < arg.n_dim && step != 0.0 {
        let mut p = ty;
        while p < load {
            let idx = (base + u64::from(p) * n_str) as usize;
            let rv = unsafe { r_buf.as_mut_ptr().add(idx).read() };
            let uv = unsafe { *u_buf.get_unchecked(idx) };
            let rn = (-step).mul_add(uv, rv);
            unsafe { *r_buf.get_unchecked_mut(idx) = rn };
            acc_rn = rn.mul_add(rn, acc_rn);
            p += 4;
        }
    }
    unsafe { sm_ru.add(tid as usize).write(acc_rn) };
    thread::sync_threads();
    if ty == 0 && col < arg.n_dim && step != 0.0 {
        let sb = (u64::from(exp_id) * n_str + u64::from(col)) as usize;
        unsafe {
            *r_sq.get_unchecked_mut(sb) = sm_ru.add(txi).read()
                + sm_ru.add(64 + txi).read()
                + sm_ru.add(128 + txi).read()
                + sm_ru.add(192 + txi).read();
        }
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
    let n_tiles = arg.n_dim.div_ceil(64);
    let row_blks = arg.k_dim.max(1);
    let per_exp = row_blks * n_tiles;
    let gid = thread::blockIdx_x();
    let exp_id = gid / per_exp;
    if exp_id >= arg.batch {
        return;
    }
    let rem = gid - exp_id * per_exp;
    let (rb, col_blk) = (rem / n_tiles, (rem % n_tiles) * 64);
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
    let m_str = u64::from(arg.m_dim);
    let n_str = u64::from(arg.n_dim);
    let p_base = u64::from(exp_id) * n_str * m_str;
    let mut row_p = rb * 64;
    while row_p < load {
        let p_rows = (load - row_p).min(64);
        let x_base = u64::from(off + row_p) * m_str;
        let mut acc = [
            MmaTile::zero(),
            MmaTile::zero(),
            MmaTile::zero(),
            MmaTile::zero(),
        ];
        let mut kb = 0u32;
        while kb < arg.m_dim {
            let mut idx = tid;
            while idx < 1024 {
                let (rc, lk) = (idx >> 4, idx & 15);
                let gk = kb + lk;
                let av = if rc < p_rows && gk < arg.m_dim {
                    unsafe {
                        *x_hat.get_unchecked(
                            (x_base + u64::from(rc) * m_str + u64::from(gk)) as usize,
                        )
                    }
                } else {
                    0.0
                };
                unsafe { sa.add((rc * SA_STRIDE + lk) as usize).write(av) };
                let gn = col_blk + rc;
                let bv = if gn < arg.n_dim && gk < arg.m_dim {
                    unsafe {
                        *p_mat.get_unchecked(
                            (p_base + u64::from(gn) * m_str + u64::from(gk)) as usize,
                        )
                    }
                } else {
                    0.0
                };
                unsafe { sb.add((lk * SB_STRIDE + rc) as usize).write(bv) };
                idx += 256;
            }
            thread::sync_threads();
            acc = unsafe { mma_dual(acc, sa, sb, warp, lane) };
            thread::sync_threads();
            kb += 16;
        }
        let u_base = u64::from(off + row_p) * n_str;
        let row_out = (warp >> 1) * 16 + (lane >> 2);
        let col_out = col_blk + (warp & 1) * 32 + ((lane & 3) << 1);
        unsafe {
            store_quad(
                u_out.as_mut_ptr(),
                u_base,
                arg.n_dim,
                p_rows,
                arg.n_dim,
                row_out,
                col_out,
                acc,
                1.0,
                false,
            )
        };
        row_p += row_blks * 64;
    }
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
    let (col_blk, row_blk) = ((tile % m_tiles) * 64, (tile / m_tiles) * 64);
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
    let n_str = u64::from(arg.m_dim);
    let m_str = u64::from(arg.n_dim);
    let r_base = u64::from(off) * n_str;
    let x_base = u64::from(off) * m_str;
    let g_base = u64::from(exp_id) * n_str * m_str;
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    let mut pb = 0u32;
    while pb < load {
        let mut idx = tid;
        while idx < 1024 {
            let (lk, rc) = (idx >> 6, idx & 63);
            let gp = pb + lk;
            let (gn, gm) = (row_blk + rc, col_blk + rc);
            let av = if gp < load && gn < arg.m_dim {
                unsafe {
                    *r_buf.get_unchecked((r_base + u64::from(gp) * n_str + u64::from(gn)) as usize)
                }
            } else {
                0.0
            };
            let bv = if gp < load && gm < arg.n_dim {
                unsafe {
                    *x_hat.get_unchecked((x_base + u64::from(gp) * m_str + u64::from(gm)) as usize)
                }
            } else {
                0.0
            };
            unsafe {
                sa.add((rc * SA_STRIDE + lk) as usize).write(av);
                sb.add((lk * SB_STRIDE + rc) as usize).write(bv);
            }
            idx += 256;
        }
        thread::sync_threads();
        acc = unsafe { mma_dual(acc, sa, sb, warp, lane) };
        thread::sync_threads();
        pb += 16;
    }
    let row_out = row_blk + (warp >> 1) * 16 + (lane >> 2);
    let col_out = col_blk + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            g_out.as_mut_ptr(),
            g_base,
            arg.n_dim,
            arg.m_dim,
            arg.n_dim,
            row_out,
            col_out,
            acc,
            1.0,
            false,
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
    let m_tiles = arg.m_dim.div_ceil(64);
    let row_blks = arg.k_dim.max(1);
    let per_exp = row_blks * m_tiles;
    let gid = thread::blockIdx_x();
    let exp_id = gid / per_exp;
    if exp_id >= arg.batch {
        return;
    }
    let rem = gid - exp_id * per_exp;
    let (rb, col_blk) = (rem / m_tiles, (rem % m_tiles) * 64);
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
    let m_str = u64::from(arg.m_dim);
    let n_str = u64::from(arg.n_dim);
    let b_base = u64::from(exp_id) * n_str * m_str;
    let mut row_p = rb * 64;
    while row_p < load {
        let p_rows = (load - row_p).min(64);
        let dy_base = u64::from(off + row_p) * n_str;
        let dx_base = u64::from(off + row_p) * m_str;
        let mut acc = [
            MmaTile::zero(),
            MmaTile::zero(),
            MmaTile::zero(),
            MmaTile::zero(),
        ];
        let mut kb = 0u32;
        while kb < arg.n_dim {
            let mut idx = tid;
            while idx < 1024 {
                let (ar, ak) = (idx >> 4, idx & 15);
                let gka = kb + ak;
                let av = if ar < p_rows && gka < arg.n_dim {
                    unsafe {
                        *dy.get_unchecked(
                            (dy_base + u64::from(ar) * n_str + u64::from(gka)) as usize,
                        )
                    }
                } else {
                    0.0
                };
                unsafe { sa.add((ar * SA_STRIDE + ak) as usize).write(av) };
                let (bk, bc) = (idx >> 6, idx & 63);
                let (gkb, gm) = (kb + bk, col_blk + bc);
                let bv = if gkb < arg.n_dim && gm < arg.m_dim {
                    unsafe {
                        *b_mat.get_unchecked(
                            (b_base + u64::from(gkb) * m_str + u64::from(gm)) as usize,
                        )
                    }
                } else {
                    0.0
                };
                unsafe { sb.add((bk * SB_STRIDE + bc) as usize).write(bv) };
                idx += 256;
            }
            thread::sync_threads();
            acc = unsafe { mma_dual(acc, sa, sb, warp, lane) };
            thread::sync_threads();
            kb += 16;
        }
        let row_out = (warp >> 1) * 16 + (lane >> 2);
        let col_out = col_blk + (warp & 1) * 32 + ((lane & 3) << 1);
        unsafe {
            store_quad(
                dx_out.as_mut_ptr(),
                dx_base,
                arg.m_dim,
                p_rows,
                arg.m_dim,
                row_out,
                col_out,
                acc,
                1.0,
                false,
            )
        };
        row_p += row_blks * 64;
    }
}
