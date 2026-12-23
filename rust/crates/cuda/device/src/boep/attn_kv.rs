//! Pass 2a & 2b of PISA-aligned causal EM attention (`boep_em_kv_part`,
//! `boep_em_kv_reduce`), accelerated with `sm_80` Tensor Core MMA
//! (`mma.m16n8k16` FP16 for `K @ Q^T`, `mma.m16n8k8` TF32 for `V @ dO^T`, `Wk @
//! Q`, `Wv @ dO`, `0` warp-shuffle dot loops, `0 B` spills).

use baux::semantics::abi::EmArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use crate::fbt_math::half;
use crate::ptx::{self, MmaTile};

const F16_LD: usize = 72; // 64 + 8 u16 = 144 B (16 B aligned for ldmatrix)
const TF_LD: usize = 68; // 64 + 4 u32
const W_LD: usize = 36; // 32 + 4 u32

struct KvSmem {
    k: *mut u16,
    k_base: u32,
    v_tf: *mut u32,
    q: *mut u16,
    q_base: u32,
    do_tf: *mut u32,
    t: *mut u32,
    lse: *mut f32,
    rbar: *mut f32,
    wk: *mut u32,
    wv: *mut u32,
}

#[inline(always)]
unsafe fn load_keys(kv_buf: &[u16], sm: &KvSmem, k_row0: u32, arg: EmArg, ltid: u32) {
    let (kv_stride, kv_off) = (arg.kv_stride as usize, arg.kv_col_offset as usize);
    let mut e = ltid;
    while e < 1024 {
        let (k, d) = ((e >> 6) as usize, (e & 63) as usize);
        let base = ((k_row0 as usize) + k) * kv_stride + kv_off;
        sm.k.add(k * F16_LD + d)
            .write(*kv_buf.get_unchecked(base + d));
        sm.v_tf
            .add(k * TF_LD + d)
            .write(ptx::cvt_tf32(half(*kv_buf.get_unchecked(base + 64 + d))));
        e += 256;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_qtile(
    y_qkv: &[u16],
    delta_o: &[f32],
    q_stats: &[f32],
    blk_qs: &[u32],
    sm: &KvSmem,
    q_list_base: usize,
    qb: u32,
    batch_n: u32,
    h: u32,
    ltid: u32,
) {
    if ltid < 32 {
        if ltid < batch_n {
            let t = *blk_qs.get_unchecked(q_list_base + (qb + ltid) as usize);
            let st = ((t as usize) * 8 + h as usize) * 2;
            sm.t.add(ltid as usize).write(t);
            sm.lse.add(ltid as usize).write(*q_stats.get_unchecked(st));
            sm.rbar
                .add(ltid as usize)
                .write(*q_stats.get_unchecked(st + 1));
        } else {
            sm.t.add(ltid as usize).write(0);
            sm.lse.add(ltid as usize).write(0.0);
            sm.rbar.add(ltid as usize).write(0.0);
        }
    }
    thread::sync_threads();
    let mut e = ltid;
    while e < 2048 {
        let (qi, d) = (e >> 6, (e & 63) as usize);
        let (q_dst, o_dst) = ((qi as usize) * F16_LD + d, (qi as usize) * TF_LD + d);
        if qi < batch_n {
            let t = sm.t.add(qi as usize).read() as usize;
            let h_off = (h as usize) * 64 + d;
            sm.q.add(q_dst).write(*y_qkv.get_unchecked(t * 640 + h_off));
            sm.do_tf
                .add(o_dst)
                .write(ptx::cvt_tf32(*delta_o.get_unchecked(t * 512 + h_off)));
        } else {
            sm.q.add(q_dst).write(0);
            sm.do_tf.add(o_dst).write(0);
        }
        e += 256;
    }
}

#[inline(always)]
unsafe fn score_kv(sm: &KvSmem, warp: u32, lane: u32) {
    let (group, t4) = ((lane >> 2) as usize, (lane & 3) as usize);
    if warp < 4 {
        let q_blk = (warp * 8) as usize;
        let (a_r, a_c) = ((lane & 15) as usize, ((lane >> 4) << 3) as usize);
        let (b_r, b_c) = (
            q_blk + (lane & 7) as usize,
            (((lane >> 3) & 1) << 3) as usize,
        );
        let (mut st, mut kk) = (MmaTile::zero(), 0usize);
        while kk < 64 {
            let a = ptx::ldmatrix_x4(sm.k_base + ((a_r * F16_LD + kk + a_c) * 2) as u32);
            let b = ptx::ldmatrix_x2(sm.q_base + ((b_r * F16_LD + kk + b_c) * 2) as u32);
            st = st.mma_f16(a, b);
            kk += 16;
        }
        let [s00, s01, s10, s11] = st.into_regs();
        let c0 = q_blk + (t4 << 1);
        sm.wk.add(group * W_LD + c0).write(s00.to_bits());
        sm.wk.add(group * W_LD + c0 + 1).write(s01.to_bits());
        sm.wk.add((group + 8) * W_LD + c0).write(s10.to_bits());
        sm.wk.add((group + 8) * W_LD + c0 + 1).write(s11.to_bits());
    } else {
        let q_blk = ((warp - 4) * 8) as usize;
        let (mut rt, mut kk) = (MmaTile::zero(), 0usize);
        while kk < 64 {
            let k0 = kk + t4;
            let a = [
                sm.v_tf.add(group * TF_LD + k0).read(),
                sm.v_tf.add((group + 8) * TF_LD + k0).read(),
                sm.v_tf.add(group * TF_LD + k0 + 4).read(),
                sm.v_tf.add((group + 8) * TF_LD + k0 + 4).read(),
            ];
            let b = [
                sm.do_tf.add((q_blk + group) * TF_LD + k0).read(),
                sm.do_tf.add((q_blk + group) * TF_LD + k0 + 4).read(),
            ];
            rt = rt.mma_tf32(a, b);
            kk += 8;
        }
        let [r00, r01, r10, r11] = rt.into_regs();
        let c0 = q_blk + (t4 << 1);
        sm.wv.add(group * W_LD + c0).write(r00.to_bits());
        sm.wv.add(group * W_LD + c0 + 1).write(r01.to_bits());
        sm.wv.add((group + 8) * W_LD + c0).write(r10.to_bits());
        sm.wv.add((group + 8) * W_LD + c0 + 1).write(r11.to_bits());
    }
}

#[inline(always)]
unsafe fn mask_weights(sm: &KvSmem, batch_n: u32, s_base: u32, ltid: u32) {
    let mut idx = ltid;
    while idx < 512 {
        let (k, q) = (idx >> 5, idx & 31);
        let off = (k as usize) * W_LD + q as usize;
        let (mut wk, mut wv) = (0.0f32, 0.0f32);
        if q < batch_n && sm.t.add(q as usize).read() >= s_base + k {
            let s = f32::from_bits(sm.wk.add(off).read());
            let alpha = ptx::exp_approx(0.125 * s - sm.lse.add(q as usize).read());
            if alpha >= 1.0e-5 {
                let r = f32::from_bits(sm.wv.add(off).read());
                wk = 0.125 * alpha * (r - sm.rbar.add(q as usize).read());
                wv = alpha;
            }
        }
        sm.wk.add(off).write(ptx::cvt_tf32(wk));
        sm.wv.add(off).write(ptx::cvt_tf32(wv));
        idx += 256;
    }
}

#[inline(always)]
unsafe fn accum_dkv(
    sm: &KvSmem,
    mut dk: MmaTile,
    mut dv: MmaTile,
    warp: u32,
    lane: u32,
) -> (MmaTile, MmaTile) {
    let (r0, t4, col_d) = (
        (lane >> 2) as usize,
        (lane & 3) as usize,
        (warp * 8) as usize + (lane >> 2) as usize,
    );
    let r1 = r0 + 8;
    let mut kk = 0usize;
    while kk < 32 {
        let (k0, k1) = (kk + t4, kk + t4 + 4);
        let a_wk = [
            sm.wk.add(r0 * W_LD + k0).read(),
            sm.wk.add(r1 * W_LD + k0).read(),
            sm.wk.add(r0 * W_LD + k1).read(),
            sm.wk.add(r1 * W_LD + k1).read(),
        ];
        let b_q = [
            ptx::cvt_tf32(half(sm.q.add(k0 * F16_LD + col_d).read())),
            ptx::cvt_tf32(half(sm.q.add(k1 * F16_LD + col_d).read())),
        ];
        dk = dk.mma_tf32(a_wk, b_q);
        let a_wv = [
            sm.wv.add(r0 * W_LD + k0).read(),
            sm.wv.add(r1 * W_LD + k0).read(),
            sm.wv.add(r0 * W_LD + k1).read(),
            sm.wv.add(r1 * W_LD + k1).read(),
        ];
        let b_do = [
            sm.do_tf.add(k0 * TF_LD + col_d).read(),
            sm.do_tf.add(k1 * TF_LD + col_d).read(),
        ];
        dv = dv.mma_tf32(a_wv, b_do);
        kk += 8;
    }
    (dk, dv)
}

#[inline(always)]
unsafe fn kv_loop(
    y_qkv: &[u16],
    delta_o: &[f32],
    q_stats: &[f32],
    blk_qs: &[u32],
    sm: &KvSmem,
    meta: [u32; 5],
    q_list_base: usize,
) -> (MmaTile, MmaTile) {
    let [q_lo, q_hi, s_base, h, ltid] = meta;
    let (warp, lane) = (ltid >> 5, ltid & 31);
    let (mut dk_t, mut dv_t, mut qb) = (MmaTile::zero(), MmaTile::zero(), q_lo);
    while qb < q_hi {
        let batch_n = (q_hi - qb).min(32);
        load_qtile(
            y_qkv,
            delta_o,
            q_stats,
            blk_qs,
            sm,
            q_list_base,
            qb,
            batch_n,
            h,
            ltid,
        );
        thread::sync_threads();
        score_kv(sm, warp, lane);
        thread::sync_threads();
        mask_weights(sm, batch_n, s_base, ltid);
        thread::sync_threads();
        (dk_t, dv_t) = accum_dkv(sm, dk_t, dv_t, warp, lane);
        thread::sync_threads();
        qb += 32;
    }
    (dk_t, dv_t)
}

#[inline(always)]
unsafe fn flush_kv(
    kv_part: &mut DisjointSlice<f32>,
    dk_t: MmaTile,
    dv_t: MmaTile,
    slot_base: usize,
    s_base: u32,
    ltid: u32,
) {
    let (warp, lane) = (ltid >> 5, ltid & 31);
    let (r0, c0) = (
        (lane >> 2) as usize,
        (warp as usize) * 8 + (((lane & 3) << 1) as usize),
    );
    let dst0 = (slot_base + s_base as usize + r0) * 128 + c0;
    let dst1 = (slot_base + s_base as usize + r0 + 8) * 128 + c0;
    let ([k00, k01, k10, k11], [v00, v01, v10, v11]) = (dk_t.into_regs(), dv_t.into_regs());
    *kv_part.get_unchecked_mut(dst0) = k00;
    *kv_part.get_unchecked_mut(dst0 + 1) = k01;
    *kv_part.get_unchecked_mut(dst1) = k10;
    *kv_part.get_unchecked_mut(dst1 + 1) = k11;
    *kv_part.get_unchecked_mut(dst0 + 64) = v00;
    *kv_part.get_unchecked_mut(dst0 + 65) = v01;
    *kv_part.get_unchecked_mut(dst1 + 64) = v10;
    *kv_part.get_unchecked_mut(dst1 + 65) = v11;
}

/// Pass 2a of PISA-aligned causal EM attention (zero atomics).
/// Grid: `(chunk_rows / 64) * 8 * stripes * 4` blocks of 256 threads
/// where `stripes = if arg.reserved == 0 { 4 } else { arg.reserved }`.
#[inline(always)]
pub(crate) fn run_em_kv_part(
    y_qkv: &[u16],
    kv_buf: &[u16],
    delta_o: &[f32],
    q_stats: &[f32],
    blk_cnt: &[u32],
    blk_qs: &[u32],
    kv_part: &mut DisjointSlice<f32>,
    arg: EmArg,
) {
    static mut SM_K: SharedArray<u16, 1152, 16> = SharedArray::UNINIT;
    static mut SM_V: SharedArray<u32, 1088, 16> = SharedArray::UNINIT;
    static mut SM_Q: SharedArray<u16, 2304, 16> = SharedArray::UNINIT;
    static mut SM_DO: SharedArray<u32, 2176, 16> = SharedArray::UNINIT;
    static mut SM_T: SharedArray<u32, 32> = SharedArray::UNINIT;
    static mut SM_LSE: SharedArray<f32, 32> = SharedArray::UNINIT;
    static mut SM_RBAR: SharedArray<f32, 32> = SharedArray::UNINIT;
    static mut SM_WK: SharedArray<u32, 576> = SharedArray::UNINIT;
    static mut SM_WV: SharedArray<u32, 576> = SharedArray::UNINIT;

    let stripes = if arg.reserved == 0 {
        4u32
    } else {
        arg.reserved
    };
    let (per_h, bid) = (stripes * 4, thread::blockIdx_x());
    let (lb, rem) = (bid / (8 * per_h), bid % (8 * per_h));
    let (h, rem2) = (rem / per_h, rem % per_h);
    let (stripe, k_sub) = (rem2 >> 2, rem2 & 3);
    let n_q = unsafe { *blk_cnt.get_unchecked(lb as usize) };
    let q_step = n_q
        .div_ceil(stripes)
        .max(if stripes <= 4 { 128 } else { 64 });
    let q_lo = stripe * q_step;
    if q_lo >= n_q {
        return;
    }
    let (ltid, s_base) = (thread::threadIdx_x(), lb * 64 + k_sub * 16);
    let (k_ptr, q_ptr) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SM_K),
            SharedArray::as_raw_mut_ptr(&raw mut SM_Q),
        )
    };
    let sm = KvSmem {
        k: k_ptr,
        k_base: unsafe { ptx::shared_addr(k_ptr as *const u8) },
        v_tf: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_V) },
        q: q_ptr,
        q_base: unsafe { ptx::shared_addr(q_ptr as *const u8) },
        do_tf: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_DO) },
        t: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_T) },
        lse: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_LSE) },
        rbar: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_RBAR) },
        wk: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_WK) },
        wv: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_WV) },
    };
    unsafe { load_keys(kv_buf, &sm, arg.row_start + s_base, arg, ltid) };
    thread::sync_threads();

    let (dk_t, dv_t) = unsafe {
        kv_loop(
            y_qkv,
            delta_o,
            q_stats,
            blk_qs,
            &sm,
            [q_lo, (q_lo + q_step).min(n_q), s_base, h, ltid],
            (lb as usize) * (arg.chunk_rows as usize),
        )
    };
    let slot_base = ((h * stripes + stripe) as usize) * (arg.chunk_rows as usize);
    unsafe { flush_kv(kv_part, dk_t, dv_t, slot_base, s_base, ltid) };
}

/// Pass 2b: sums active `(head, stripe)` K/V partials, applies inverse RoPE,
/// writes `tp_tgt`. Launch: `ceil(chunk_rows / 8)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_em_kv_reduce(
    kv_part: &[f32],
    phases: &[f32],
    blk_cnt: &[u32],
    tp_tgt: &mut DisjointSlice<f32>,
    arg: EmArg,
) {
    let ltid = thread::threadIdx_x();
    let (sg, pair) = (ltid >> 5, (ltid & 31) as usize);
    let s = thread::blockIdx_x() * 8 + sg;
    if s >= arg.chunk_rows {
        return;
    }
    let stripes = if arg.reserved == 0 {
        4u32
    } else {
        arg.reserved
    };
    let n_q = unsafe { *blk_cnt.get_unchecked((s >> 6) as usize) };
    let min_step = if stripes <= 4 { 128u32 } else { 64u32 };
    let q_step = n_q.div_ceil(stripes).max(min_step);
    let n_str = if n_q == 0 {
        0
    } else {
        n_q.div_ceil(q_step).min(stripes)
    };

    let (mut dkr0, mut dkr1, mut dv0, mut dv1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut h = 0u32;
    while h < 8 {
        let mut st = 0u32;
        while st < n_str {
            let src = (((h * stripes + st) as usize) * (arg.chunk_rows as usize) + s as usize)
                * 128
                + pair;
            unsafe {
                dkr0 += *kv_part.get_unchecked(src);
                dkr1 += *kv_part.get_unchecked(src + 32);
                dv0 += *kv_part.get_unchecked(src + 64);
                dv1 += *kv_part.get_unchecked(src + 96);
            }
            st += 1;
        }
        h += 1;
    }

    let ph_off = (((arg.row_start + s) as usize) * 32 + pair) * 2;
    let (ph_cos, ph_sin) = unsafe {
        (
            *phases.get_unchecked(ph_off),
            *phases.get_unchecked(ph_off + 1),
        )
    };
    let dst = (s as usize) * 640 + pair;
    unsafe {
        *tp_tgt.get_unchecked_mut(dst + 512) = dkr1.mul_add(ph_sin, dkr0 * ph_cos);
        *tp_tgt.get_unchecked_mut(dst + 544) = (-dkr0).mul_add(ph_sin, dkr1 * ph_cos);
        *tp_tgt.get_unchecked_mut(dst + 576) = dv0;
        *tp_tgt.get_unchecked_mut(dst + 608) = dv1;
    }
}
