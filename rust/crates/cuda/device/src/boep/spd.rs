//! `[Li24]` SPD Congruence Whitening device kernels (`0 B` spills, `0` FP
//! atomics).
//!
//! Maintains a persistent left-Lie congruence factor `Q ≈ S^{-1/2}` so
//! `S^{-1} = Q^T Q` with monotonic convergence (`M = I - eta (A - I)`,
//! `eta = 0.5 / max(1, min(||A||_inf, ||A||_F, 1 + ||A - I||_F))`) and zero
//! Cholesky or Newton-Schulz iterations.

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

#[inline(always)]
unsafe fn read_sum8(sm: *const f32) -> f32 {
    let mut tot = 0.0f32;
    let mut k = 0usize;
    while k < 8 {
        tot += sm.add(k).read();
        k += 1;
    }
    tot
}

#[inline(always)]
unsafe fn read_max8(sm: *const f32) -> f32 {
    let mut best = 0.0f32;
    let mut k = 0usize;
    while k < 8 {
        best = best.max(sm.add(k).read());
        k += 1;
    }
    best
}

#[inline(always)]
unsafe fn warp_tri(vals: [f32; 3], sm: [*mut f32; 3], tid: u32) {
    let (wa, wq, we) = (
        warp::reduce_sum_f32(vals[0]),
        warp::reduce_sum_f32(vals[1]),
        warp::reduce_sum_f32(vals[2]),
    );
    if (tid & 31) == 0 {
        let w = (tid >> 5) as usize;
        sm[0].add(w).write(wa);
        sm[1].add(w).write(wq);
        sm[2].add(w).write(we);
    }
    thread::sync_threads();
}

#[inline(always)]
unsafe fn warp_quad(vals: [f32; 4], sm: [*mut f32; 4], tid: u32) {
    let (wt, wi, wq, we) = (
        warp::reduce_sum_f32(vals[0]),
        warp::reduce_max_f32(vals[1]),
        warp::reduce_sum_f32(vals[2]),
        warp::reduce_sum_f32(vals[3]),
    );
    if (tid & 31) == 0 {
        let w = (tid >> 5) as usize;
        sm[0].add(w).write(wt);
        sm[1].add(w).write(wi);
        sm[2].add(w).write(wq);
        sm[3].add(w).write(we);
    }
    thread::sync_threads();
}

#[inline(always)]
fn write_stats(
    mats: &mut DisjointSlice<f32>,
    dst: usize,
    tots: [f32; 4],
    dim: u32,
    arg: BeliefArg,
) {
    let [tot_tr, tot_inf, tot_sq, tot_err] = tots;
    let df = dim.max(1) as f32;
    let out = if arg.aux == 0 {
        let mean_d = tot_tr / df;
        let tau = (arg.ridge * mean_d).max(1.0e-9);
        let u_inf_s = tot_inf + tau;
        let u_frob_s = (tot_sq + 2.0 * tau * tot_tr + df * tau * tau)
            .max(0.0)
            .sqrt();
        let u_max = u_inf_s.min(u_frob_s).max(1.0e-12);
        [tau, u_max, u_max.sqrt().recip(), mean_d]
    } else if arg.aux == 2 {
        // Exact `[FTU23]` tail-floor bound (`LogCov.ftu_floor_bound`).
        let inv_lam = arg.ridge.max(1.0e-12).recip();
        let u_inv = tot_inf.min(tot_sq.max(0.0).sqrt()).max(1.0e-12);
        let tau_inv = inv_lam.min(u_inv);
        [tau_inv, u_inv, tau_inv.max(1.0e-12).recip(), tot_tr / df]
    } else {
        let u_frob = tot_sq.max(0.0).sqrt();
        let err_frob = tot_err.max(0.0).sqrt();
        let u_bound = tot_inf.min(u_frob.min(1.0 + err_frob));
        let eta = 0.5 / u_bound.max(1.0);
        [u_bound, eta, err_frob / df.sqrt(), err_frob]
    };
    unsafe {
        *mats.get_unchecked_mut(dst) = out[0];
        *mats.get_unchecked_mut(dst + 1) = out[1];
        *mats.get_unchecked_mut(dst + 2) = out[2];
        *mats.get_unchecked_mut(dst + 3) = out[3];
    }
}

/// Per-row symmetric statistics for `[batch, d, d]` matrix:
/// `row_stats[b, i, 0..4] = (max(diag_i, 0), sum_j |a_ij|, sum_j a_ij^2, sum_j
/// (a_ij - delta_ij)^2)`. Launch: `batch * d` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_spd_rows(mat: &[f32], stats: &mut DisjointSlice<f32>, arg: BeliefArg) {
    static mut SM_ABS: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut SM_SQ: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut SM_ERR: SharedArray<f32, 8> = SharedArray::UNINIT;
    let dim = arg.m_dim;
    let gid = thread::blockIdx_x();
    let batch = gid / dim;
    let row = gid - batch * dim;
    if batch >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let d_u64 = u64::from(dim);
    let base = u64::from(batch) * d_u64 * d_u64;
    let (mut abs_s, mut sq_s, mut err_s) = (0.0f32, 0.0f32, 0.0f32);
    let mut col = tid;
    while col < dim {
        let ij = base + u64::from(row) * d_u64 + u64::from(col);
        let ji = base + u64::from(col) * d_u64 + u64::from(row);
        let sym =
            0.5 * unsafe { *mat.get_unchecked(ij as usize) + *mat.get_unchecked(ji as usize) };
        abs_s += sym.abs();
        sq_s = sym.mul_add(sym, sq_s);
        if arg.aux != 0 {
            let diff = sym - if row == col { 1.0 } else { 0.0 };
            err_s = diff.mul_add(diff, err_s);
        }
        col += 256;
    }
    let sm = unsafe {
        [
            SharedArray::as_raw_mut_ptr(&raw mut SM_ABS),
            SharedArray::as_raw_mut_ptr(&raw mut SM_SQ),
            SharedArray::as_raw_mut_ptr(&raw mut SM_ERR),
        ]
    };
    unsafe { warp_tri([abs_s, sq_s, err_s], sm, tid) };
    if tid == 0 {
        let diag = unsafe {
            *mat.get_unchecked((base + u64::from(row) * d_u64 + u64::from(row)) as usize)
        }
        .max(0.0);
        let dst = ((u64::from(batch) * d_u64 + u64::from(row)) * 4) as usize;
        unsafe {
            *stats.get_unchecked_mut(dst) = diag;
            *stats.get_unchecked_mut(dst + 1) = read_sum8(sm[0]);
            *stats.get_unchecked_mut(dst + 2) = read_sum8(sm[1]);
            *stats.get_unchecked_mut(dst + 3) = read_sum8(sm[2]);
        }
    }
}

/// Per-matrix reduction of `row_stats[batch, d, 4]` into `mat_stats[batch, 4]`:
/// - `aux == 0` (ridge prep): `(tau, u0, rsqrt(u0), mean_diag)`
/// - `aux != 0` (`[Li24]` step): `(u_bound, eta, rms_err, err_frob)`.
/// Launch: `batch` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_spd_reduce(rows: &[f32], mats: &mut DisjointSlice<f32>, arg: BeliefArg) {
    static mut SM_TR: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut SM_INF: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut SM_SQ: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut SM_ERR: SharedArray<f32, 8> = SharedArray::UNINIT;
    let batch = thread::blockIdx_x();
    if batch >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let dim = arg.m_dim;
    let base = u64::from(batch) * u64::from(dim);
    let (mut tr, mut u_inf, mut sq, mut err) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut row = tid;
    while row < dim {
        let idx = ((base + u64::from(row)) * 4) as usize;
        unsafe {
            tr += *rows.get_unchecked(idx);
            u_inf = u_inf.max(*rows.get_unchecked(idx + 1));
            sq += *rows.get_unchecked(idx + 2);
            err += *rows.get_unchecked(idx + 3);
        }
        row += 256;
    }
    let sm = unsafe {
        [
            SharedArray::as_raw_mut_ptr(&raw mut SM_TR),
            SharedArray::as_raw_mut_ptr(&raw mut SM_INF),
            SharedArray::as_raw_mut_ptr(&raw mut SM_SQ),
            SharedArray::as_raw_mut_ptr(&raw mut SM_ERR),
        ]
    };
    unsafe { warp_quad([tr, u_inf, sq, err], sm, tid) };
    if tid == 0 {
        let tots = unsafe {
            [
                read_sum8(sm[0]),
                read_max8(sm[1]),
                read_sum8(sm[2]),
                read_sum8(sm[3]),
            ]
        };
        write_stats(mats, (batch as usize) * 4, tots, dim, arg);
    }
}

#[inline(always)]
fn apply_tail(
    src: &[f32],
    mats: &[f32],
    dst: &mut DisjointSlice<f32>,
    q_buf: &mut DisjointSlice<f32>,
    idx: u64,
    arg: BeliefArg,
) {
    // `[FTU23]` tail-floored apply: `dst = tau_inv * src - q_buf` over
    // `[dim, batch]`.
    let total = u64::from(arg.m_dim) * u64::from(arg.batch);
    if idx >= total {
        return;
    }
    let tau_inv = unsafe { *mats.get_unchecked(0) };
    let xv = unsafe { *src.get_unchecked(idx as usize) };
    let sub = unsafe { *q_buf.get_unchecked_mut(idx as usize) };
    unsafe { *dst.get_unchecked_mut(idx as usize) = tau_inv.mul_add(xv, -sub) };
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_cell(
    sym: f32,
    diag: bool,
    mats: &[f32],
    dst: &mut DisjointSlice<f32>,
    q_buf: &mut DisjointSlice<f32>,
    st: usize,
    idx: usize,
    arg: BeliefArg,
) {
    if arg.aux == 0 {
        let tau = unsafe { *mats.get_unchecked(st) };
        unsafe { *dst.get_unchecked_mut(idx) = sym + if diag { tau } else { 0.0 } };
        if arg.accum == 0 {
            let rsqrt_u = unsafe { *mats.get_unchecked(st + 2) };
            unsafe { *q_buf.get_unchecked_mut(idx) = if diag { rsqrt_u } else { 0.0 } };
        }
    } else if arg.aux == 3 {
        // `[FTU23]` tail-floored core: `dst = tau_inv * I - sym(src)`.
        let tau_inv = unsafe { *mats.get_unchecked(st) };
        unsafe { *dst.get_unchecked_mut(idx) = if diag { tau_inv } else { 0.0 } - sym };
    } else {
        let eta = unsafe { *mats.get_unchecked(st + 1) };
        let eye = if diag { 1.0 } else { 0.0 };
        unsafe { *dst.get_unchecked_mut(idx) = eye - eta * (sym - eye) };
    }
}

/// Elementwise symmetric ridge (`aux == 0`) or `[Li24]` update `M = I - eta (A
/// - I)` (`aux == 1`):
/// - `aux == 0`: `dst = sym(src) + tau * I`; if `accum == 0`, `q_buf =
///   rsqrt(u0) * I`.
/// - `aux == 1`: `dst = I - eta * (sym(src) - I)`.
/// Launch: `(batch * d * d).div_ceil(256)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_spd_apply(
    src: &[f32],
    mats: &[f32],
    dst: &mut DisjointSlice<f32>,
    q_buf: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    let idx = u64::from(thread::blockIdx_x() * 256 + thread::threadIdx_x());
    if arg.aux == 4 {
        apply_tail(src, mats, dst, q_buf, idx, arg);
        return;
    }
    let d_u64 = u64::from(arg.m_dim);
    let dd = d_u64 * d_u64;
    if idx >= dd * u64::from(arg.batch) {
        return;
    }
    let batch = idx / dd;
    let rem = idx - batch * dd;
    let row = rem / d_u64;
    let col = rem - row * d_u64;
    let base = batch * dd;
    let sym = 0.5
        * unsafe {
            *src.get_unchecked((base + row * d_u64 + col) as usize)
                + *src.get_unchecked((base + col * d_u64 + row) as usize)
        };
    write_cell(
        sym,
        row == col,
        mats,
        dst,
        q_buf,
        (batch as usize) * 4,
        idx as usize,
        arg,
    );
}

/// Elementwise affine combine `dst = scale * x + beta * y` (`aux == 0`) or
/// diagonal-identity combine `dst = scale * I + beta * y` (`aux == 1`, `m_dim
/// == n_dim`). Launch: `(m_dim * n_dim).div_ceil(256)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_axpby_f32(x: &[f32], y: &[f32], dst: &mut DisjointSlice<f32>, arg: BeliefArg) {
    let total = u64::from(arg.m_dim) * u64::from(arg.n_dim);
    let idx = u64::from(thread::blockIdx_x() * 256 + thread::threadIdx_x());
    if idx >= total {
        return;
    }
    let xv = if arg.aux == 1 {
        let n = u64::from(arg.n_dim);
        let r = idx / n;
        let c = idx - r * n;
        if r == c { 1.0f32 } else { 0.0f32 }
    } else {
        unsafe { *x.get_unchecked(idx as usize) }
    };
    let yv = unsafe { *y.get_unchecked(idx as usize) };
    unsafe {
        *dst.get_unchecked_mut(idx as usize) = arg.scale.mul_add(xv, arg.beta * yv);
    }
}
