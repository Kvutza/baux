//! `[HS52]` / `[Nec19]` Matrix-Free Row-Normalized PCGLS dense kernels
//! (`0 B` spills, `0` FP atomics, arbitrary `(T, m, n, batch)`).

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use crate::fbt_math::half;

pub(super) trait YRead: Copy {
    unsafe fn read_at(self, idx: usize) -> f32;
}

impl YRead for &[u16] {
    #[inline(always)]
    unsafe fn read_at(self, idx: usize) -> f32 {
        half(*self.get_unchecked(idx))
    }
}

impl YRead for &[f32] {
    #[inline(always)]
    unsafe fn read_at(self, idx: usize) -> f32 {
        *self.get_unchecked(idx)
    }
}

#[inline(always)]
pub(super) unsafe fn col_sum4(sm: *const f32, txi: usize) -> f32 {
    sm.add(txi).read()
        + sm.add(64 + txi).read()
        + sm.add(128 + txi).read()
        + sm.add(192 + txi).read()
}

#[inline(always)]
pub(super) unsafe fn sum8_inv(sm: *mut f32, tid: u32, x_sq: f32) -> f32 {
    let wsum = warp::reduce_sum_f32(x_sq);
    if (tid & 31) == 0 {
        sm.add((tid >> 5) as usize).write(wsum);
    }
    thread::sync_threads();
    if tid == 0 {
        let mut tot = 0.0f32;
        let mut k = 0usize;
        while k < 8 {
            tot += sm.add(k).read();
            k += 1;
        }
        let inv = if tot > 1.0e-12 {
            tot.sqrt().recip()
        } else {
            0.0
        };
        sm.write(inv);
    }
    thread::sync_threads();
    sm.read()
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn norm_row(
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

#[inline(always)]
fn exec_norm<Y: YRead>(
    x_in: &[u16],
    y_in: Y,
    x_hat: &mut DisjointSlice<f32>,
    r_buf: &mut DisjointSlice<f32>,
    sm: *mut f32,
    arg: BeliefArg,
) {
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
    let scale = norm_row(x_in, x_hat, xb_in, xb_out, arg.m_dim, arg.aux, tid, sm);
    let mut col = tid;
    while col < arg.n_dim {
        let val = unsafe { y_in.read_at((yb_in + u64::from(col)) as usize) } * scale;
        unsafe { *r_buf.get_unchecked_mut((yb_out + u64::from(col)) as usize) = val };
        col += 256;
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
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    exec_norm(x_in, y_in, x_hat, r_buf, sm, arg);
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
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    exec_norm(x_in, y_in, x_hat, r_buf, sm, arg);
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
            *r_sq.get_unchecked_mut(sb) = col_sum4(sm_r, txi);
            *y_sq.get_unchecked_mut(sb) = col_sum4(sm_y, txi);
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
