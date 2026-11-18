//! `[HS52]` / `[Nec19]` Matrix-Free Row-Normalized PCGLS dense kernels
//! (`0 B` spills, `0` FP atomics, arbitrary `(T, m, n, batch)`).

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use crate::fbt_math::half;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cgls_norm_row(
    x_in: &[u16],
    x_hat: &mut DisjointSlice<f32>,
    xb_in: u64,
    xb_out: u64,
    m_dim: u32,
    aux: u32,
    tid: u32,
    sm: *mut f32,
) -> f32 {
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

#[inline(always)]
fn dual_row(batch: u32, row: u32, rows: u32, arg: BeliefArg) -> u64 {
    if arg.aux == 2 {
        let tot = arg.accum.max(rows);
        let stride = (tot / rows.max(1)).max(1);
        let src_row = (arg.offset + row * stride) % tot;
        u64::from(batch) * u64::from(tot) + u64::from(src_row)
    } else {
        u64::from(batch) * u64::from(rows) + u64::from(row)
    }
}

/// Single-pass row normalization with FP16 `X` and FP16 `Y` (or strided `r`-row
/// Dual Block Kaczmarz extractor when `aux == 2`).
/// `BeliefArg`: `m_dim = m`, `n_dim = n`, `k_dim = rows`, `batch = batch`, `aux
/// = mode` (`0` norm, `1` unnorm, `2` strided dual block with `accum = tot`).
/// Launch: `batch * rows` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_cgls_norm(
    x_in: &[u16],
    y_in: &[u16],
    x_hat: &mut DisjointSlice<f32>,
    r_buf: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM: SharedArray<f32, 8> = SharedArray::UNINIT;
    let rows = arg.k_dim;
    let gid = thread::blockIdx_x();
    let batch = gid / rows;
    let row = gid - batch * rows;
    if batch >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let row_out = u64::from(batch) * u64::from(rows) + u64::from(row);
    let row_in = dual_row(batch, row, rows, arg);
    let xb_in = row_in * u64::from(arg.m_dim);
    let xb_out = row_out * u64::from(arg.m_dim);
    let yb_in = row_in * u64::from(arg.n_dim);
    let yb_out = row_out * u64::from(arg.n_dim);
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    let scale = cgls_norm_row(x_in, x_hat, xb_in, xb_out, arg.m_dim, arg.aux, tid, sm);
    let mut col = tid;
    while col < arg.n_dim {
        let val = half(unsafe { *y_in.get_unchecked((yb_in + u64::from(col)) as usize) }) * scale;
        unsafe { *r_buf.get_unchecked_mut((yb_out + u64::from(col)) as usize) = val };
        col += 256;
    }
}

/// Single-pass row normalization with FP16 `X` and FP32 `Y` (or strided `r`-row
/// Dual Block Kaczmarz extractor when `aux == 2`).
/// Launch: `batch * rows` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_cgls_normf(
    x_in: &[u16],
    y_in: &[f32],
    x_hat: &mut DisjointSlice<f32>,
    r_buf: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM: SharedArray<f32, 8> = SharedArray::UNINIT;
    let rows = arg.k_dim;
    let gid = thread::blockIdx_x();
    let batch = gid / rows;
    let row = gid - batch * rows;
    if batch >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let row_out = u64::from(batch) * u64::from(rows) + u64::from(row);
    let row_in = dual_row(batch, row, rows, arg);
    let xb_in = row_in * u64::from(arg.m_dim);
    let xb_out = row_out * u64::from(arg.m_dim);
    let yb_in = row_in * u64::from(arg.n_dim);
    let yb_out = row_out * u64::from(arg.n_dim);
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    let scale = cgls_norm_row(x_in, x_hat, xb_in, xb_out, arg.m_dim, arg.aux, tid, sm);
    let mut col = tid;
    while col < arg.n_dim {
        let val = unsafe { *y_in.get_unchecked((yb_in + u64::from(col)) as usize) } * scale;
        unsafe { *r_buf.get_unchecked_mut((yb_out + u64::from(col)) as usize) = val };
        col += 256;
    }
}

/// Coalesced 64-col initial residual in-place:
/// `r_buf = y_hat - u_buf`, `r2_out[b, c] = ||r[:, c]||^2`, `y2_out[b, c] =
/// ||y_hat[:, c]||^2`. `BeliefArg`: `m_dim = rows`, `n_dim = n`, `batch =
/// batch`. Launch: `batch * ceil(n / 64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_cgls_res(
    r_buf: &mut DisjointSlice<f32>,
    u_buf: &[f32],
    r_sq: &mut DisjointSlice<f32>,
    y_sq: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM_R: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut SM_Y: SharedArray<f32, 256> = SharedArray::UNINIT;
    let n_blks = arg.n_dim.div_ceil(64);
    let gid = thread::blockIdx_x();
    let batch = gid / n_blks;
    let gx = gid - batch * n_blks;
    if batch >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let (tx, ty) = (tid & 63, tid >> 6);
    let col = gx * 64 + tx;
    let (mut acc_r, mut acc_y) = (0.0f32, 0.0f32);
    if col < arg.n_dim {
        let n_str = u64::from(arg.n_dim);
        let base = u64::from(batch) * u64::from(arg.m_dim) * n_str + u64::from(col);
        let mut row = ty;
        while row < arg.m_dim {
            let idx = (base + u64::from(row) * n_str) as usize;
            let yv = unsafe { r_buf.as_mut_ptr().add(idx).read() };
            let rv = yv - unsafe { *u_buf.get_unchecked(idx) };
            unsafe { *r_buf.get_unchecked_mut(idx) = rv };
            acc_r = rv.mul_add(rv, acc_r);
            acc_y = yv.mul_add(yv, acc_y);
            row += 4;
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
        let sb = (u64::from(batch) * u64::from(arg.n_dim) + u64::from(col)) as usize;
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

/// Coalesced 64-col exact `[HS52]` CGLS residual step:
/// `alpha[b, c] = (r . u) / ||u||^2`, `r -= alpha * u`, `r_sq[b, c] =
/// ||r_new||^2`. `BeliefArg`: `m_dim = rows`, `n_dim = n`, `batch = batch`,
/// `scale = tol`. Launch: `batch * ceil(n / 64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_cgls_step(
    r_buf: &mut DisjointSlice<f32>,
    u_buf: &[f32],
    r_sq: &mut DisjointSlice<f32>,
    y_sq: &[f32],
    alpha: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM_U: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut SM_RU: SharedArray<f32, 256> = SharedArray::UNINIT;
    let n_blks = arg.n_dim.div_ceil(64);
    let gid = thread::blockIdx_x();
    let batch = gid / n_blks;
    let gx = gid - batch * n_blks;
    if batch >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let (tx, ty) = (tid & 63, tid >> 6);
    let col = gx * 64 + tx;
    let n_str = u64::from(arg.n_dim);
    let base = u64::from(batch) * u64::from(arg.m_dim) * n_str + u64::from(col);
    let (mut acc_u, mut acc_ru) = (0.0f32, 0.0f32);
    if col < arg.n_dim {
        let mut row = ty;
        while row < arg.m_dim {
            let idx = (base + u64::from(row) * n_str) as usize;
            let rv = unsafe { r_buf.as_mut_ptr().add(idx).read() };
            let uv = unsafe { *u_buf.get_unchecked(idx) };
            acc_u = uv.mul_add(uv, acc_u);
            acc_ru = rv.mul_add(uv, acc_ru);
            row += 4;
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
        let sb = (u64::from(batch) * n_str + u64::from(col)) as usize;
        let rv_sq = unsafe { r_sq.as_mut_ptr().add(sb).read() };
        let yv_sq = unsafe { *y_sq.get_unchecked(sb) };
        let active = rv_sq > arg.scale * yv_sq.max(1.0e-24) && ru_dot > 0.0 && u_norm > 1.0e-24;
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
        let mut row = ty;
        while row < arg.m_dim {
            let idx = (base + u64::from(row) * n_str) as usize;
            let rv = unsafe { r_buf.as_mut_ptr().add(idx).read() };
            let uv = unsafe { *u_buf.get_unchecked(idx) };
            let rn = (-step).mul_add(uv, rv);
            unsafe { *r_buf.get_unchecked_mut(idx) = rn };
            acc_rn = rn.mul_add(rn, acc_rn);
            row += 4;
        }
    }
    unsafe { sm_ru.add(tid as usize).write(acc_rn) };
    thread::sync_threads();
    if ty == 0 && col < arg.n_dim && step != 0.0 {
        let sb = (u64::from(batch) * n_str + u64::from(col)) as usize;
        unsafe {
            *r_sq.get_unchecked_mut(sb) = sm_ru.add(txi).read()
                + sm_ru.add(64 + txi).read()
                + sm_ru.add(128 + txi).read()
                + sm_ru.add(192 + txi).read();
        }
    }
}

/// Coalesced per-row search direction init/update (`[HS52]` PCGLS & `[Nec19]`
/// adaptive 1-step):
/// - `aux == 0`: `P = Z` (or `0` if converged), `g_sq = <G, Z>`
/// - `aux == 1`: `P = Z + (<G, Z> / g_old) * P` (or `0` if converged), `g_sq =
///   <G, Z>`
/// - `aux == 2`: `[Nec19]` adaptive `alpha = r_sq / <G, Z>`, zero touch to `P`.
/// `BeliefArg`: `m_dim = m`, `n_dim = n`, `batch = batch`, `aux = mode`, `scale
/// = tol`. Launch: `batch * n` blocks of 256 threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cgls_dir(
    g_buf: &[f32],
    p_buf: &mut DisjointSlice<f32>,
    r_sq: &[f32],
    y_sq: &[f32],
    g_sq: &mut DisjointSlice<f32>,
    alpha: &mut DisjointSlice<f32>,
    z_buf: &[f32],
    arg: BeliefArg,
) {
    static mut SM: SharedArray<f32, 8> = SharedArray::UNINIT;
    let n_dim = arg.n_dim;
    let gid = thread::blockIdx_x();
    let batch = gid / n_dim;
    let col = gid - batch * n_dim;
    if batch >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let m_dim = arg.m_dim;
    let row_base = (u64::from(batch) * u64::from(n_dim) + u64::from(col)) * u64::from(m_dim);
    let mut gz = 0.0f32;
    let mut j = tid;
    while j < m_dim {
        let idx = (row_base + u64::from(j)) as usize;
        gz = unsafe {
            g_buf
                .get_unchecked(idx)
                .mul_add(*z_buf.get_unchecked(idx), gz)
        };
        j += 256;
    }
    let wsum = warp::reduce_sum_f32(gz);
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    if (tid & 31) == 0 {
        unsafe { sm.add((tid >> 5) as usize).write(wsum) };
    }
    thread::sync_threads();
    if tid == 0 {
        let mut gzn = 0.0f32;
        let mut k = 0usize;
        while k < 8 {
            gzn += unsafe { sm.add(k).read() };
            k += 1;
        }
        let sb = (u64::from(batch) * u64::from(n_dim) + u64::from(col)) as usize;
        let rv_sq = unsafe { *r_sq.get_unchecked(sb) };
        let yv_sq = unsafe { *y_sq.get_unchecked(sb) };
        let active = rv_sq > arg.scale * yv_sq.max(1.0e-24) && gzn > 1.0e-24;
        if arg.aux == 2 {
            unsafe {
                *alpha.get_unchecked_mut(sb) = if active { rv_sq / gzn } else { 0.0 };
                sm.write(0.0);
            }
        } else if arg.aux == 0 {
            unsafe {
                *g_sq.get_unchecked_mut(sb) = if active { gzn } else { 0.0 };
                sm.write(if active { 1.0 } else { 0.0 });
            }
        } else {
            let gzo = unsafe { g_sq.as_mut_ptr().add(sb).read() };
            let beta = if active && gzo > 1.0e-24 {
                gzn / gzo
            } else {
                0.0
            };
            unsafe {
                *g_sq.get_unchecked_mut(sb) = if active { gzn } else { 0.0 };
                sm.write(if active { beta } else { -1.0 });
            }
        }
    }
    thread::sync_threads();
    if arg.aux == 2 {
        return;
    }
    let ctrl = unsafe { sm.read() };
    let mut j = tid;
    if arg.aux == 0 {
        while j < m_dim {
            let idx = (row_base + u64::from(j)) as usize;
            let val = if ctrl > 0.0 {
                unsafe { *z_buf.get_unchecked(idx) }
            } else {
                0.0
            };
            unsafe { *p_buf.get_unchecked_mut(idx) = val };
            j += 256;
        }
    } else if ctrl < 0.0 {
        while j < m_dim {
            unsafe { *p_buf.get_unchecked_mut((row_base + u64::from(j)) as usize) = 0.0 };
            j += 256;
        }
    } else {
        while j < m_dim {
            let idx = (row_base + u64::from(j)) as usize;
            let prev = unsafe { p_buf.as_mut_ptr().add(idx).read() };
            let zv = unsafe { *z_buf.get_unchecked(idx) };
            unsafe { *p_buf.get_unchecked_mut(idx) = ctrl.mul_add(prev, zv) };
            j += 256;
        }
    }
}

/// Coalesced operator update: `B[b, c, j] += alpha[b, c] * P[b, c, j]`.
/// Launch: `(batch * n * m).div_ceil(256)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_cgls_upd(
    b_mat: &mut DisjointSlice<f32>,
    p_buf: &[f32],
    alpha: &[f32],
    arg: BeliefArg,
) {
    let m_u64 = u64::from(arg.m_dim);
    let total = u64::from(arg.batch) * u64::from(arg.n_dim) * m_u64;
    let idx = u64::from(thread::blockIdx_x() * 256 + thread::threadIdx_x());
    if idx >= total {
        return;
    }
    let row_id = (idx / m_u64) as usize;
    let step = unsafe { *alpha.get_unchecked(row_id) };
    if step != 0.0 {
        unsafe {
            let ptr = b_mat.as_mut_ptr().add(idx as usize);
            ptr.write(step.mul_add(*p_buf.get_unchecked(idx as usize), ptr.read()));
        }
    }
}
