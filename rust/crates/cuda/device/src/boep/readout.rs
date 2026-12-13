//! BO-EP readout non-GEMM kernels: exact log1p-tail LSE reduction, BF16/FP16
//! softmax probabilities, and RMSNorm tangent projection.

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::cast::clamp_f16;
use crate::fbt_math::half;
use crate::ptx;

#[inline(always)]
pub(super) fn cvt_prob<const BF16: bool>(p: f32, sc: f32) -> u16 {
    if BF16 {
        ptx::cvt_bf16(p)
    } else {
        clamp_f16(sc * p)
    }
}

#[inline(always)]
fn merge_lse(ma: f32, ta: f32, mb: f32, tb: f32) -> (f32, f32) {
    if mb == f32::NEG_INFINITY {
        (ma, ta)
    } else if ma == f32::NEG_INFINITY {
        (mb, tb)
    } else if mb > ma {
        let sc = (ma - mb).exp();
        (mb, (1.0 + ta).mul_add(sc, tb))
    } else {
        let sc = (mb - ma).exp();
        (ma, (1.0 + tb).mul_add(sc, ta))
    }
}

/// Exact log1p-tail reduction of `partials[T, V/512, 4]` into `lse_out[T]` and
/// `loss_out[T]`. Launch: `m_dim` blocks of 128 threads.
#[inline(always)]
pub(crate) fn run_exact_lse(
    partials: &[f32],
    lse_out: &mut DisjointSlice<f32>,
    loss_out: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SM_M: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut SM_T: SharedArray<f32, 128> = SharedArray::UNINIT;
    static mut SM_Y: SharedArray<f32, 128> = SharedArray::UNINIT;
    let row = thread::blockIdx_x();
    if row >= arg.m_dim {
        return;
    }
    let tid = thread::threadIdx_x();
    let tiles = arg.n_dim;
    let base = u64::from(row) * u64::from(tiles);
    let (mut m_loc, mut tail_loc, mut tgt_loc) = (f32::NEG_INFINITY, 0.0f32, 0.0f32);
    let mut i = tid;
    while i < tiles {
        let p = ((base + u64::from(i)) * 4) as usize;
        let (pm, pt, py) = (partials[p], partials[p + 1], partials[p + 2]);
        tgt_loc += py;
        (m_loc, tail_loc) = merge_lse(m_loc, tail_loc, pm, pt);
        i += 128;
    }
    let sm_m = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_M) };
    let sm_t = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_T) };
    let sm_y = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_Y) };
    unsafe {
        sm_m.add(tid as usize).write(m_loc);
        sm_t.add(tid as usize).write(tail_loc);
        sm_y.add(tid as usize).write(tgt_loc);
    }
    thread::sync_threads();
    let mut off = 64u32;
    while off > 0 {
        if tid < off {
            let (l, r) = (tid as usize, (tid + off) as usize);
            unsafe {
                let (m, t) = merge_lse(
                    sm_m.add(l).read(),
                    sm_t.add(l).read(),
                    sm_m.add(r).read(),
                    sm_t.add(r).read(),
                );
                sm_m.add(l).write(m);
                sm_t.add(l).write(t);
                sm_y.add(l).write(sm_y.add(l).read() + sm_y.add(r).read());
            }
        }
        thread::sync_threads();
        off >>= 1;
    }
    if tid == 0 {
        unsafe {
            let lse = sm_m.read() + (1.0 + sm_t.read()).ln();
            let y = sm_y.read();
            let loss = if lse.is_finite() && y.is_finite() {
                (lse - y).max(0.0)
            } else {
                f32::NAN
            };
            *lse_out.get_unchecked_mut(row as usize) = lse;
            *loss_out.get_unchecked_mut((arg.offset + row) as usize) = loss;
        }
    }
}

#[inline(always)]
fn exec_roexp<const BF16: bool>(
    logits: &[u16],
    lse: &[f32],
    p_out: &mut DisjointSlice<u16>,
    arg: GemmArg,
) {
    let dst_stride = if arg.k_dim != 0 { arg.k_dim } else { arg.n_dim };
    let x_blocks = dst_stride.div_ceil(1024);
    let gid = thread::blockIdx_x();
    let (gx, row) = (gid % x_blocks, gid / x_blocks);
    if row >= arg.m_dim {
        return;
    }
    let col0 = (gx * 256 + thread::threadIdx_x()) * 4;
    if col0 >= dst_stride {
        return;
    }
    let lse_r = lse[row as usize];
    let sc = if arg.scale == 0.0 { 1.0 } else { arg.scale };
    let src_base = u64::from(row) * u64::from(arg.aux) + u64::from(arg.offset) + u64::from(col0);
    let dst_base = u64::from(row) * u64::from(dst_stride) + u64::from(col0);
    let fast = col0 + 4 <= arg.n_dim
        && ((logits.as_ptr() as usize) & 7) == 0
        && ((p_out.as_mut_ptr() as usize) & 7) == 0
        && (src_base & 3) == 0
        && (dst_base & 3) == 0;
    if fast {
        let pack = unsafe { logits.as_ptr().add(src_base as usize).cast::<u64>().read() };
        let b0 = u64::from(cvt_prob::<BF16>(
            ptx::exp_approx(half(pack as u16) - lse_r),
            sc,
        ));
        let b1 = u64::from(cvt_prob::<BF16>(
            ptx::exp_approx(half((pack >> 16) as u16) - lse_r),
            sc,
        ));
        let b2 = u64::from(cvt_prob::<BF16>(
            ptx::exp_approx(half((pack >> 32) as u16) - lse_r),
            sc,
        ));
        let b3 = u64::from(cvt_prob::<BF16>(
            ptx::exp_approx(half((pack >> 48) as u16) - lse_r),
            sc,
        ));
        let out_pack = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
        unsafe {
            p_out
                .as_mut_ptr()
                .add(dst_base as usize)
                .cast::<u64>()
                .write(out_pack)
        };
        return;
    }
    let lim = (dst_stride - col0).min(4);
    let mut k = 0u32;
    while k < lim {
        let p = if col0 + k < arg.n_dim {
            let z = half(logits[(src_base + u64::from(k)) as usize]);
            cvt_prob::<BF16>(ptx::exp_approx(z - lse_r), sc)
        } else {
            0
        };
        unsafe { *p_out.get_unchecked_mut((dst_base + u64::from(k)) as usize) = p };
        k += 1;
    }
}

/// Convert FP16 logits + FP32 LSE to BF16 softmax probabilities with optional
/// padded output stride `dst_stride = arg.k_dim != 0 ? arg.k_dim : arg.n_dim`.
/// Launch: `dst_stride.div_ceil(1024) * m_dim` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_ro_exp_bf16(
    logits: &[u16],
    lse: &[f32],
    p_out: &mut DisjointSlice<u16>,
    arg: GemmArg,
) {
    exec_roexp::<true>(logits, lse, p_out, arg);
}

/// Convert FP16 logits + FP32 LSE to prescaled FP16 softmax probabilities
/// (`clamp_f16(scale * exp(z - lse))`, `scale = 2^14 = 16384.0`) with optional
/// padded output stride `dst_stride = arg.k_dim != 0 ? arg.k_dim : arg.n_dim`.
/// Launch: `dst_stride.div_ceil(1024) * m_dim` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_ro_exp_half(
    logits: &[u16],
    lse: &[f32],
    p_out: &mut DisjointSlice<u16>,
    arg: GemmArg,
) {
    exec_roexp::<false>(logits, lse, p_out, arg);
}

#[inline(always)]
unsafe fn reduce_pair(a: f32, b: f32, sm_a: *mut f32, sm_b: *mut f32, tid: u32) -> (f32, f32) {
    let (wa, wb) = (warp::reduce_sum_f32(a), warp::reduce_sum_f32(b));
    if (tid & 31) == 0 {
        let w = (tid >> 5) as usize;
        sm_a.add(w).write(wa);
        sm_b.add(w).write(wb);
    }
    thread::sync_threads();
    let (mut sa, mut sb) = (0.0f32, 0.0f32);
    let mut w = 0usize;
    while w < 8 {
        sa += sm_a.add(w).read();
        sb += sm_b.add(w).read();
        w += 1;
    }
    (sa, sb)
}

#[inline(always)]
fn proj_sub(
    delta_buf: &mut DisjointSlice<f32>,
    x_ro: &[u16],
    base: u64,
    d: u32,
    tid: u32,
    dh: f32,
    hh: f32,
) {
    let proj = if hh > 1.0e-7 { dh / hh } else { 0.0 };
    let mut c = tid;
    while c < d {
        let idx = (base + u64::from(c)) as usize;
        let dv = unsafe { delta_buf.as_mut_ptr().add(idx).read() };
        let hv = half(x_ro[idx]);
        unsafe { *delta_buf.get_unchecked_mut(idx) = (-proj).mul_add(hv, dv) };
        c += 256;
    }
}

/// Add `+E_ro[:, labels[t]]` to `delta_buf` and project tangent to RMSNorm
/// sphere `x_ro[T, D]`. Launch: `rows` blocks of 256 threads (`n_dim = D`).
#[inline(always)]
pub(crate) fn run_proj_perp(
    delta_buf: &mut DisjointSlice<f32>,
    x_ro: &[u16],
    ro_w: &[u16],
    labels: &[u32],
    arg: GemmArg,
) {
    static mut RED_DH: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut RED_HH: SharedArray<f32, 8> = SharedArray::UNINIT;
    let row = thread::blockIdx_x();
    if row >= arg.rows {
        return;
    }
    let tid = thread::threadIdx_x();
    let d = arg.n_dim;
    let base = u64::from(row) * u64::from(d);
    let y = u64::from(labels[(arg.k_dim + row) as usize]);
    let (v_stride, w_off) = (u64::from(arg.aux), u64::from(arg.offset));
    let sc = if arg.scale == 0.0 { 1.0 } else { arg.scale };
    let (mut dh_loc, mut hh_loc) = (0.0f32, 0.0f32);
    let mut c = tid;
    while c < d {
        let idx = (base + u64::from(c)) as usize;
        let dv = unsafe { delta_buf.as_mut_ptr().add(idx).read() } * sc
            + half(ro_w[(w_off + u64::from(c) * v_stride + y) as usize]);
        unsafe { *delta_buf.get_unchecked_mut(idx) = dv };
        let hv = half(x_ro[idx]);
        dh_loc = dv.mul_add(hv, dh_loc);
        hh_loc = hv.mul_add(hv, hh_loc);
        c += 256;
    }
    let (dh, hh) = unsafe {
        reduce_pair(
            dh_loc,
            hh_loc,
            SharedArray::as_raw_mut_ptr(&raw mut RED_DH),
            SharedArray::as_raw_mut_ptr(&raw mut RED_HH),
            tid,
        )
    };
    proj_sub(delta_buf, x_ro, base, d, tid, dh, hh);
}

/// Coalesced RMSNorm tangent projection reading contiguous `embed_f32[VOCAB,
/// D]`. Launch: `rows` blocks of 256 threads (`n_dim = D`).
#[inline(always)]
pub(crate) fn run_proj_emb(
    delta_buf: &mut DisjointSlice<f32>,
    x_ro: &[u16],
    embed: &[f32],
    labels: &[u32],
    arg: GemmArg,
) {
    static mut RED_DH: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut RED_HH: SharedArray<f32, 8> = SharedArray::UNINIT;
    let row = thread::blockIdx_x();
    if row >= arg.rows {
        return;
    }
    let tid = thread::threadIdx_x();
    let d = arg.n_dim;
    let (base, y_base) = (
        u64::from(row) * u64::from(d),
        u64::from(labels[(arg.k_dim + row) as usize]) * u64::from(d),
    );
    let sc = if arg.scale == 0.0 { 1.0 } else { arg.scale };
    let (mut dh_loc, mut hh_loc) = (0.0f32, 0.0f32);
    let mut c = tid;
    while c < d {
        let idx = (base + u64::from(c)) as usize;
        let dv = unsafe { delta_buf.as_mut_ptr().add(idx).read() } * sc
            + embed[(y_base + u64::from(c)) as usize];
        unsafe { *delta_buf.get_unchecked_mut(idx) = dv };
        if arg.accum == 0 {
            let hv = half(x_ro[idx]);
            dh_loc = dv.mul_add(hv, dh_loc);
            hh_loc = hv.mul_add(hv, hh_loc);
        }
        c += 256;
    }
    if arg.accum != 0 {
        return;
    }
    let (dh, hh) = unsafe {
        reduce_pair(
            dh_loc,
            hh_loc,
            SharedArray::as_raw_mut_ptr(&raw mut RED_DH),
            SharedArray::as_raw_mut_ptr(&raw mut RED_HH),
            tid,
        )
    };
    proj_sub(delta_buf, x_ro, base, d, tid, dh, hh);
}
