//! BO-EP readout non-GEMM kernels: exact log1p-tail LSE reduction, BF16 softmax
//! probabilities, RMSNorm tangent projection, CSR label/input credit
//! accumulation, token gather, and diagonal `final_norm` gradient.

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::cast::clamp_f16;
use crate::fbt_math::half;
use crate::ptx;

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
    let dst_stride = if arg.k_dim != 0 { arg.k_dim } else { arg.n_dim };
    let x_blocks = dst_stride.div_ceil(1024);
    let gid = thread::blockIdx_x();
    let gx = gid % x_blocks;
    let row = gid / x_blocks;
    if row >= arg.m_dim {
        return;
    }
    let col0 = (gx * 256 + thread::threadIdx_x()) * 4;
    if col0 >= dst_stride {
        return;
    }
    let lse_r = lse[row as usize];
    let src_base = u64::from(row) * u64::from(arg.aux) + u64::from(arg.offset) + u64::from(col0);
    let dst_base = u64::from(row) * u64::from(dst_stride) + u64::from(col0);
    let fast = col0 + 4 <= arg.n_dim
        && ((logits.as_ptr() as usize) & 7) == 0
        && ((p_out.as_mut_ptr() as usize) & 7) == 0
        && (src_base & 3) == 0
        && (dst_base & 3) == 0;
    if fast {
        let pack = unsafe { logits.as_ptr().add(src_base as usize).cast::<u64>().read() };
        let b0 = ptx::cvt_bf16(ptx::exp_approx(half(pack as u16) - lse_r)) as u64;
        let b1 = ptx::cvt_bf16(ptx::exp_approx(half((pack >> 16) as u16) - lse_r)) as u64;
        let b2 = ptx::cvt_bf16(ptx::exp_approx(half((pack >> 32) as u16) - lse_r)) as u64;
        let b3 = ptx::cvt_bf16(ptx::exp_approx(half((pack >> 48) as u16) - lse_r)) as u64;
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
            ptx::cvt_bf16(ptx::exp_approx(z - lse_r))
        } else {
            0
        };
        unsafe { *p_out.get_unchecked_mut((dst_base + u64::from(k)) as usize) = p };
        k += 1;
    }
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
    let dst_stride = if arg.k_dim != 0 { arg.k_dim } else { arg.n_dim };
    let x_blocks = dst_stride.div_ceil(1024);
    let gid = thread::blockIdx_x();
    let gx = gid % x_blocks;
    let row = gid / x_blocks;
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
        let h_a = u64::from(clamp_f16(sc * ptx::exp_approx(half(pack as u16) - lse_r)));
        let h_b = u64::from(clamp_f16(
            sc * ptx::exp_approx(half((pack >> 16) as u16) - lse_r),
        ));
        let h_c = u64::from(clamp_f16(
            sc * ptx::exp_approx(half((pack >> 32) as u16) - lse_r),
        ));
        let h_d = u64::from(clamp_f16(
            sc * ptx::exp_approx(half((pack >> 48) as u16) - lse_r),
        ));
        let out_pack = h_a | (h_b << 16) | (h_c << 32) | (h_d << 48);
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
            clamp_f16(sc * ptx::exp_approx(z - lse_r))
        } else {
            0
        };
        unsafe { *p_out.get_unchecked_mut((dst_base + u64::from(k)) as usize) = p };
        k += 1;
    }
}

/// Fused vectorized softmax probability tile + Polya-Gamma readout precision
/// (matching Metal 4 `boep_ro_exp_pg`): writes `p_out[mb, dst_stride]` AND
/// accumulates `prec_ro[v0 + col] (+)= sum_r p*(1-p) / total_tokens` in one
/// pass. Launch: `dst_stride.div_ceil(128)` blocks of 256 threads (8 row lanes
/// x 32 col4 lanes). `arg.m_dim = mb_rows`, `arg.n_dim = vlen`, `arg.k_dim =
/// dst_stride`, `arg.offset = v0`, `arg.aux = v_pad`, `arg.accum = acc_prec`,
/// `arg.rows = total_tokens`, `arg.scale = p_scale`.
#[inline(always)]
pub(crate) fn run_ro_exp_pg<const BF16: bool>(
    logits: &[u16],
    lse: &[f32],
    p_out: &mut DisjointSlice<u16>,
    prec_ro: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SM_PG: SharedArray<f32, 1024> = SharedArray::UNINIT;
    let dst_stride = if arg.k_dim != 0 { arg.k_dim } else { arg.n_dim };
    let tid = thread::threadIdx_x();
    let c4_local = tid & 31;
    let row_lane = tid >> 5;
    let col0 = (thread::blockIdx_x() * 32 + c4_local) * 4;
    let mb = arg.m_dim;
    let vt = arg.n_dim;
    let v_tot = u64::from(arg.aux);
    let sc = if arg.scale == 0.0 { 1.0 } else { arg.scale };
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let fast = col0 + 4 <= vt
        && ((logits.as_ptr() as usize) & 7) == 0
        && ((p_out.as_mut_ptr() as usize) & 7) == 0
        && ((arg.aux | arg.offset | dst_stride) & 3) == 0;
    if fast {
        let v_glob = u64::from(arg.offset) + u64::from(col0);
        let mut r = row_lane;
        while r < mb {
            let lse_r = unsafe { *lse.get_unchecked(r as usize) };
            let src_idx = (u64::from(r) * v_tot + v_glob) as usize;
            let dst_idx = (u64::from(r) * u64::from(dst_stride) + u64::from(col0)) as usize;
            let pack = unsafe { logits.as_ptr().add(src_idx).cast::<u64>().read() };
            let p0 = ptx::exp_approx(half(pack as u16) - lse_r);
            let p1 = ptx::exp_approx(half((pack >> 16) as u16) - lse_r);
            let p2 = ptx::exp_approx(half((pack >> 32) as u16) - lse_r);
            let p3 = ptx::exp_approx(half((pack >> 48) as u16) - lse_r);
            let (q0, q1, q2, q3) = if BF16 {
                (
                    u64::from(ptx::cvt_bf16(p0)),
                    u64::from(ptx::cvt_bf16(p1)),
                    u64::from(ptx::cvt_bf16(p2)),
                    u64::from(ptx::cvt_bf16(p3)),
                )
            } else {
                (
                    u64::from(clamp_f16(sc * p0)),
                    u64::from(clamp_f16(sc * p1)),
                    u64::from(clamp_f16(sc * p2)),
                    u64::from(clamp_f16(sc * p3)),
                )
            };
            let out_pack = q0 | (q1 << 16) | (q2 << 32) | (q3 << 48);
            unsafe {
                p_out
                    .as_mut_ptr()
                    .add(dst_idx)
                    .cast::<u64>()
                    .write(out_pack)
            };
            a0 = p0.mul_add(1.0 - p0, a0);
            a1 = p1.mul_add(1.0 - p1, a1);
            a2 = p2.mul_add(1.0 - p2, a2);
            a3 = p3.mul_add(1.0 - p3, a3);
            r += 8;
        }
    } else if col0 < dst_stride {
        let lim = (dst_stride - col0).min(4);
        let mut r = row_lane;
        while r < mb {
            let lse_r = unsafe { *lse.get_unchecked(r as usize) };
            let src_row = u64::from(r) * v_tot + u64::from(arg.offset) + u64::from(col0);
            let dst_row = u64::from(r) * u64::from(dst_stride) + u64::from(col0);
            let mut k = 0u32;
            while k < lim {
                let valid = col0 + k < vt;
                let (p, q) = if valid {
                    let z =
                        half(unsafe { *logits.get_unchecked((src_row + u64::from(k)) as usize) });
                    let p = ptx::exp_approx(z - lse_r);
                    let q = if BF16 {
                        ptx::cvt_bf16(p)
                    } else {
                        clamp_f16(sc * p)
                    };
                    (p, q)
                } else {
                    (0.0f32, 0u16)
                };
                unsafe { *p_out.get_unchecked_mut((dst_row + u64::from(k)) as usize) = q };
                if valid {
                    let v = p * (1.0 - p);
                    match k {
                        0 => a0 += v,
                        1 => a1 += v,
                        2 => a2 += v,
                        _ => a3 += v,
                    }
                }
                k += 1;
            }
            r += 8;
        }
    }
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_PG) };
    let sm_off = (tid as usize) * 4;
    unsafe {
        sm.add(sm_off).write(a0);
        sm.add(sm_off + 1).write(a1);
        sm.add(sm_off + 2).write(a2);
        sm.add(sm_off + 3).write(a3);
    }
    thread::sync_threads();
    if row_lane == 0 && col0 < vt {
        let (mut s0, mut s1, mut s2, mut s3) = (a0, a1, a2, a3);
        let mut lane = 1usize;
        while lane < 8 {
            let idx = (lane * 32 + c4_local as usize) * 4;
            unsafe {
                s0 += sm.add(idx).read();
                s1 += sm.add(idx + 1).read();
                s2 += sm.add(idx + 2).read();
                s3 += sm.add(idx + 3).read();
            }
            lane += 1;
        }
        let inv_t = 1.0f32 / (arg.rows.max(1) as f32);
        let base = (arg.offset + col0) as usize;
        let lim = (vt - col0).min(4);
        let acc_mode = arg.accum != 0;
        if lim > 0 {
            let v = s0 * inv_t;
            unsafe {
                let dst = prec_ro.get_unchecked_mut(base);
                *dst = if acc_mode { *dst + v } else { v };
            }
        }
        if lim > 1 {
            let v = s1 * inv_t;
            unsafe {
                let dst = prec_ro.get_unchecked_mut(base + 1);
                *dst = if acc_mode { *dst + v } else { v };
            }
        }
        if lim > 2 {
            let v = s2 * inv_t;
            unsafe {
                let dst = prec_ro.get_unchecked_mut(base + 2);
                *dst = if acc_mode { *dst + v } else { v };
            }
        }
        if lim > 3 {
            let v = s3 * inv_t;
            unsafe {
                let dst = prec_ro.get_unchecked_mut(base + 3);
                *dst = if acc_mode { *dst + v } else { v };
            }
        }
    }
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
    let proj = if hh > 1.0e-7 { dh / hh } else { 0.0 };
    c = tid;
    while c < d {
        let idx = (base + u64::from(c)) as usize;
        let dv = unsafe { delta_buf.as_mut_ptr().add(idx).read() };
        let hv = half(x_ro[idx]);
        unsafe { *delta_buf.get_unchecked_mut(idx) = (-proj).mul_add(hv, dv) };
        c += 256;
    }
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
    let proj = if hh > 1.0e-7 { dh / hh } else { 0.0 };
    c = tid;
    while c < d {
        let idx = (base + u64::from(c)) as usize;
        let dv = unsafe { delta_buf.as_mut_ptr().add(idx).read() };
        let hv = half(x_ro[idx]);
        unsafe { *delta_buf.get_unchecked_mut(idx) = (-proj).mul_add(hv, dv) };
        c += 256;
    }
}

#[inline(always)]
fn gumbel_noise(seed: u32, row: u32, col: u32, k: u32) -> f32 {
    let mut x = seed
        ^ row.wrapping_mul(0x9e37_79b9)
        ^ col.wrapping_mul(0x85eb_ca6b)
        ^ k.wrapping_mul(0xc2b2_ae35);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    let u = ((x >> 9) as f32 + 0.5) * (1.0 / 8_388_608.0);
    -(-u.ln()).ln()
}

#[inline(always)]
unsafe fn reduce_slot(
    mut bv: f32,
    mut bi: u32,
    sm_v: *mut f32,
    sm_i: *mut u32,
    lane: u32,
    sg: u32,
    idx: u32,
) {
    let mut off = 16u32;
    while off > 0 {
        let ov = warp::shuffle_xor_f32(bv, off);
        let oi = warp::shuffle_xor(bi, off);
        if ov > bv || (ov == bv && oi < bi) {
            bv = ov;
            bi = oi;
        }
        off >>= 1;
    }
    if lane == 0 {
        let pos = (sg * 8 + idx) as usize;
        sm_v.add(pos).write(bv);
        sm_i.add(pos).write(bi);
    }
}

/// Single-pass in-register K-draw (`K <= 8`) Gumbel-max argmax sampler directly
/// from FP16 logits (1 CTA/row, 256 threads = 8 warps, 512 B SMEM, 0 B spills,
/// 0 FP atomics).
/// `arg.m_dim = mb_rows`, `arg.n_dim = vocab`, `arg.k_dim = K (1..=8)`,
/// `arg.offset = rng_seed`, `arg.aux = v_stride (0 -> n_dim)`, `arg.rows =
/// dst_row_off`.
#[inline(always)]
pub(crate) fn gumbel_sample(logits: &[u16], samples_out: &mut DisjointSlice<u32>, arg: GemmArg) {
    static mut SM_V: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut SM_I: SharedArray<u32, 64> = SharedArray::UNINIT;
    let row = thread::blockIdx_x();
    if row >= arg.m_dim {
        return;
    }
    let tid = thread::threadIdx_x();
    let (lane, sg) = (tid & 31, tid >> 5);
    let n = arg.n_dim;
    let v_stride = if arg.aux != 0 { arg.aux } else { n };
    let ks = arg.k_dim.clamp(1, 8);
    let seed = arg.offset;
    let z_base = u64::from(row) * u64::from(v_stride);

    let (mut bv0, mut bv1, mut bv2, mut bv3) = (
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    let (mut bv4, mut bv5, mut bv6, mut bv7) = (
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    let (mut bi0, mut bi1, mut bi2, mut bi3) = (0u32, 0u32, 0u32, 0u32);
    let (mut bi4, mut bi5, mut bi6, mut bi7) = (0u32, 0u32, 0u32, 0u32);

    let mut c = tid;
    while c < n {
        let z = half(logits[(z_base + u64::from(c)) as usize]);
        let g0 = z + gumbel_noise(seed, row, c, 0);
        if g0 > bv0 {
            bv0 = g0;
            bi0 = c;
        }
        if ks > 1 {
            let g1 = z + gumbel_noise(seed, row, c, 1);
            if g1 > bv1 {
                bv1 = g1;
                bi1 = c;
            }
        }
        if ks > 2 {
            let g2 = z + gumbel_noise(seed, row, c, 2);
            if g2 > bv2 {
                bv2 = g2;
                bi2 = c;
            }
        }
        if ks > 3 {
            let g3 = z + gumbel_noise(seed, row, c, 3);
            if g3 > bv3 {
                bv3 = g3;
                bi3 = c;
            }
        }
        if ks > 4 {
            let g4 = z + gumbel_noise(seed, row, c, 4);
            if g4 > bv4 {
                bv4 = g4;
                bi4 = c;
            }
        }
        if ks > 5 {
            let g5 = z + gumbel_noise(seed, row, c, 5);
            if g5 > bv5 {
                bv5 = g5;
                bi5 = c;
            }
        }
        if ks > 6 {
            let g6 = z + gumbel_noise(seed, row, c, 6);
            if g6 > bv6 {
                bv6 = g6;
                bi6 = c;
            }
        }
        if ks > 7 {
            let g7 = z + gumbel_noise(seed, row, c, 7);
            if g7 > bv7 {
                bv7 = g7;
                bi7 = c;
            }
        }
        c += 256;
    }

    let sm_v = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_V) };
    let sm_i = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_I) };
    unsafe {
        reduce_slot(bv0, bi0, sm_v, sm_i, lane, sg, 0);
        if ks > 1 {
            reduce_slot(bv1, bi1, sm_v, sm_i, lane, sg, 1);
        }
        if ks > 2 {
            reduce_slot(bv2, bi2, sm_v, sm_i, lane, sg, 2);
        }
        if ks > 3 {
            reduce_slot(bv3, bi3, sm_v, sm_i, lane, sg, 3);
        }
        if ks > 4 {
            reduce_slot(bv4, bi4, sm_v, sm_i, lane, sg, 4);
        }
        if ks > 5 {
            reduce_slot(bv5, bi5, sm_v, sm_i, lane, sg, 5);
        }
        if ks > 6 {
            reduce_slot(bv6, bi6, sm_v, sm_i, lane, sg, 6);
        }
        if ks > 7 {
            reduce_slot(bv7, bi7, sm_v, sm_i, lane, sg, 7);
        }
    }
    thread::sync_threads();
    if tid < ks {
        let mut mv = unsafe { sm_v.add(tid as usize).read() };
        let mut mi = unsafe { sm_i.add(tid as usize).read() };
        let mut s = 1u32;
        while s < 8 {
            let pos = (s * 8 + tid) as usize;
            let sv = unsafe { sm_v.add(pos).read() };
            let si = unsafe { sm_i.add(pos).read() };
            if sv > mv || (sv == mv && si < mi) {
                mv = sv;
                mi = si;
            }
            s += 1;
        }
        let out_idx = (u64::from(arg.rows + row) * u64::from(ks) + u64::from(tid)) as usize;
        unsafe { *samples_out.get_unchecked_mut(out_idx) = mi };
    }
}

/// Single-pass K-draw Gumbel-max embedding gather bypassing full-vocab
/// delta/grad GEMMs: `delta[row, r] = (scale / K) * sum_{k=0}^{K-1} W[r,
/// samples[row, k]]` (1 CTA/row, 256 threads, 32 B SMEM, 0 B spills, 0 FP
/// atomics). `arg.m_dim = mb_rows`, `arg.n_dim = WIDTH`, `arg.k_dim = K`,
/// `arg.offset = ro_start`, `arg.aux = v_stride`, `arg.rows = row_off`,
/// `arg.scale = -p_scale`.
#[inline(always)]
pub(crate) fn gumbel_delta(
    samples: &[u32],
    weights: &[u16],
    delta: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut S_TOKS: SharedArray<u32, 8> = SharedArray::UNINIT;
    let row = thread::blockIdx_x();
    if row >= arg.m_dim {
        return;
    }
    let tid = thread::threadIdx_x();
    let ks = arg.k_dim.clamp(1, 8);
    let abs_row = arg.rows + row;
    let s_toks = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S_TOKS) };
    if tid < ks {
        let idx = (u64::from(abs_row) * u64::from(ks) + u64::from(tid)) as usize;
        unsafe { s_toks.add(tid as usize).write(samples[idx]) };
    }
    thread::sync_threads();
    let sc = arg.scale / (ks as f32);
    let dst_row = u64::from(abs_row) * u64::from(arg.n_dim);
    let w_off = u64::from(arg.offset);
    let v_stride = u64::from(arg.aux);
    let mut r = tid;
    while r < arg.n_dim {
        let base_r = w_off + u64::from(r) * v_stride;
        let mut acc = 0.0f32;
        let mut k = 0u32;
        while k < ks {
            let tok = u64::from(unsafe { s_toks.add(k as usize).read() });
            acc += half(weights[(base_r + tok) as usize]);
            k += 1;
        }
        unsafe { *delta.get_unchecked_mut((dst_row + u64::from(r)) as usize) = sc * acc };
        r += 256;
    }
}
