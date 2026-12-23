//! `[HS52]` / `[Nec19]` Matrix-Free PCGLS residual step and search-direction
//! update kernels (`0 B` spills, `0` FP atomics).

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::cgls::col_sum4;

#[derive(Clone, Copy)]
pub(super) struct StepCtx {
    pub(super) base: u64,
    pub(super) n_str: u64,
    pub(super) col: u32,
    pub(super) limit: u32,
    pub(super) n_dim: u32,
    pub(super) sb: usize,
    pub(super) scale: f32,
    pub(super) tid: u32,
}

#[inline(always)]
fn scan_dots(r_buf: &mut DisjointSlice<f32>, u_buf: &[f32], ctx: StepCtx, ty: u32) -> (f32, f32) {
    let (mut acc_u, mut acc_ru) = (0.0f32, 0.0f32);
    let mut row = ty;
    while row < ctx.limit {
        let idx = (ctx.base + u64::from(row) * ctx.n_str) as usize;
        let rv = unsafe { r_buf.as_mut_ptr().add(idx).read() };
        let uv = unsafe { *u_buf.get_unchecked(idx) };
        acc_u = uv.mul_add(uv, acc_u);
        acc_ru = rv.mul_add(uv, acc_ru);
        row += 4;
    }
    (acc_u, acc_ru)
}

#[inline(always)]
fn apply_step(
    r_buf: &mut DisjointSlice<f32>,
    u_buf: &[f32],
    ctx: StepCtx,
    ty: u32,
    step: f32,
) -> f32 {
    let mut acc_rn = 0.0f32;
    let mut row = ty;
    while row < ctx.limit {
        let idx = (ctx.base + u64::from(row) * ctx.n_str) as usize;
        let rv = unsafe { r_buf.as_mut_ptr().add(idx).read() };
        let uv = unsafe { *u_buf.get_unchecked(idx) };
        let rn = (-step).mul_add(uv, rv);
        unsafe { *r_buf.get_unchecked_mut(idx) = rn };
        acc_rn = rn.mul_add(rn, acc_rn);
        row += 4;
    }
    acc_rn
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_step(
    r_buf: &mut DisjointSlice<f32>,
    u_buf: &[f32],
    r_sq: &mut DisjointSlice<f32>,
    y_sq: &[f32],
    alpha: &mut DisjointSlice<f32>,
    sm_u: *mut f32,
    sm_ru: *mut f32,
    ctx: StepCtx,
) {
    let (tx, ty) = (ctx.tid & 63, ctx.tid >> 6);
    let (acc_u, acc_ru) = if ctx.col < ctx.n_dim {
        scan_dots(r_buf, u_buf, ctx, ty)
    } else {
        (0.0f32, 0.0f32)
    };
    unsafe {
        sm_u.add(ctx.tid as usize).write(acc_u);
        sm_ru.add(ctx.tid as usize).write(acc_ru);
    }
    thread::sync_threads();
    let txi = tx as usize;
    if ty == 0 && ctx.col < ctx.n_dim {
        let u_norm = unsafe { col_sum4(sm_u, txi) };
        let ru_dot = unsafe { col_sum4(sm_ru, txi) };
        let rv_sq = unsafe { r_sq.as_mut_ptr().add(ctx.sb).read() };
        let yv_sq = unsafe { *y_sq.get_unchecked(ctx.sb) };
        let active = ctx.limit > 0
            && rv_sq > ctx.scale * yv_sq.max(1.0e-24)
            && ru_dot > 0.0
            && u_norm > 1.0e-24;
        let step = if active { ru_dot / u_norm } else { 0.0 };
        unsafe {
            sm_u.add(txi).write(step);
            *alpha.get_unchecked_mut(ctx.sb) = step;
        }
    }
    thread::sync_threads();
    let step = unsafe { sm_u.add(txi).read() };
    let acc_rn = if ctx.col < ctx.n_dim && step != 0.0 {
        apply_step(r_buf, u_buf, ctx, ty, step)
    } else {
        0.0f32
    };
    unsafe { sm_ru.add(ctx.tid as usize).write(acc_rn) };
    thread::sync_threads();
    if ty == 0 && ctx.col < ctx.n_dim && step != 0.0 {
        unsafe { *r_sq.get_unchecked_mut(ctx.sb) = col_sum4(sm_ru, txi) };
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
    let col = gx * 64 + (tid & 63);
    let n_str = u64::from(arg.n_dim);
    let ctx = StepCtx {
        base: u64::from(batch) * u64::from(arg.m_dim) * n_str + u64::from(col),
        n_str,
        col,
        limit: arg.m_dim,
        n_dim: arg.n_dim,
        sb: (u64::from(batch) * n_str + u64::from(col)) as usize,
        scale: arg.scale,
        tid,
    };
    let sm_u = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_U) };
    let sm_ru = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_RU) };
    exec_step(r_buf, u_buf, r_sq, y_sq, alpha, sm_u, sm_ru, ctx);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dir_ctrl(
    sm: *mut f32,
    r_sq: &[f32],
    y_sq: &[f32],
    g_sq: &mut DisjointSlice<f32>,
    alpha: &mut DisjointSlice<f32>,
    sb: usize,
    arg: BeliefArg,
) {
    let mut gzn = 0.0f32;
    let mut k = 0usize;
    while k < 8 {
        gzn += unsafe { sm.add(k).read() };
        k += 1;
    }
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

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dir_apply(
    p_buf: &mut DisjointSlice<f32>,
    z_buf: &[f32],
    row_base: u64,
    m_dim: u32,
    tid: u32,
    aux: u32,
    ctrl: f32,
) {
    let mut j = tid;
    if aux == 0 {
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
    let sb = (u64::from(batch) * u64::from(n_dim) + u64::from(col)) as usize;
    let row_base = (sb as u64) * u64::from(m_dim);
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
        dir_ctrl(sm, r_sq, y_sq, g_sq, alpha, sb, arg);
    }
    thread::sync_threads();
    if arg.aux == 2 {
        return;
    }
    let ctrl = unsafe { sm.read() };
    dir_apply(p_buf, z_buf, row_base, m_dim, tid, arg.aux, ctrl);
}
