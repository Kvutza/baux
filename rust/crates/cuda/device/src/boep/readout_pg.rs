//! Fused vectorized softmax probability tile + Polya-Gamma readout precision
//! kernel (matching Metal 4 `boep_ro_exp_pg`).

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::readout::cvt_prob;
use crate::fbt_math::half;
use crate::ptx;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pg_fast<const BF16: bool>(
    logits: &[u16],
    lse: &[f32],
    p_out: &mut DisjointSlice<u16>,
    col0: u32,
    dst_stride: u32,
    row_lane: u32,
    sc: f32,
    arg: GemmArg,
) -> [f32; 4] {
    let v_tot = u64::from(arg.aux);
    let v_glob = u64::from(arg.offset) + u64::from(col0);
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut r = row_lane;
    while r < arg.m_dim {
        let lse_r = unsafe { *lse.get_unchecked(r as usize) };
        let src_idx = (u64::from(r) * v_tot + v_glob) as usize;
        let dst_idx = (u64::from(r) * u64::from(dst_stride) + u64::from(col0)) as usize;
        let pack = unsafe { logits.as_ptr().add(src_idx).cast::<u64>().read() };
        let p0 = ptx::exp_approx(half(pack as u16) - lse_r);
        let p1 = ptx::exp_approx(half((pack >> 16) as u16) - lse_r);
        let p2 = ptx::exp_approx(half((pack >> 32) as u16) - lse_r);
        let p3 = ptx::exp_approx(half((pack >> 48) as u16) - lse_r);
        let out_pack = u64::from(cvt_prob::<BF16>(p0, sc))
            | (u64::from(cvt_prob::<BF16>(p1, sc)) << 16)
            | (u64::from(cvt_prob::<BF16>(p2, sc)) << 32)
            | (u64::from(cvt_prob::<BF16>(p3, sc)) << 48);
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
    [a0, a1, a2, a3]
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pg_tail<const BF16: bool>(
    logits: &[u16],
    lse: &[f32],
    p_out: &mut DisjointSlice<u16>,
    col0: u32,
    dst_stride: u32,
    row_lane: u32,
    sc: f32,
    arg: GemmArg,
) -> [f32; 4] {
    let v_tot = u64::from(arg.aux);
    let lim = (dst_stride - col0).min(4);
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut r = row_lane;
    while r < arg.m_dim {
        let lse_r = unsafe { *lse.get_unchecked(r as usize) };
        let src_row = u64::from(r) * v_tot + u64::from(arg.offset) + u64::from(col0);
        let dst_row = u64::from(r) * u64::from(dst_stride) + u64::from(col0);
        let mut k = 0u32;
        while k < lim {
            if col0 + k < arg.n_dim {
                let z = half(unsafe { *logits.get_unchecked((src_row + u64::from(k)) as usize) });
                let p = ptx::exp_approx(z - lse_r);
                let q = cvt_prob::<BF16>(p, sc);
                unsafe { *p_out.get_unchecked_mut((dst_row + u64::from(k)) as usize) = q };
                let v = p * (1.0 - p);
                match k {
                    0 => a0 += v,
                    1 => a1 += v,
                    2 => a2 += v,
                    _ => a3 += v,
                }
            } else {
                unsafe { *p_out.get_unchecked_mut((dst_row + u64::from(k)) as usize) = 0u16 };
            }
            k += 1;
        }
        r += 8;
    }
    [a0, a1, a2, a3]
}

#[inline(always)]
unsafe fn put_prec(prec_ro: &mut DisjointSlice<f32>, idx: usize, val: f32, acc_mode: bool) {
    let dst = prec_ro.get_unchecked_mut(idx);
    *dst = if acc_mode { *dst + val } else { val };
}

#[inline(always)]
unsafe fn pg_store(
    sm: *const f32,
    prec_ro: &mut DisjointSlice<f32>,
    acc: [f32; 4],
    c4_local: u32,
    col0: u32,
    arg: GemmArg,
) {
    let [mut s0, mut s1, mut s2, mut s3] = acc;
    let mut lane = 1usize;
    while lane < 8 {
        let idx = (lane * 32 + c4_local as usize) * 4;
        s0 += sm.add(idx).read();
        s1 += sm.add(idx + 1).read();
        s2 += sm.add(idx + 2).read();
        s3 += sm.add(idx + 3).read();
        lane += 1;
    }
    let inv_t = 1.0f32 / (arg.rows.max(1) as f32);
    let base = (arg.offset + col0) as usize;
    let lim = (arg.n_dim - col0).min(4);
    let acc_mode = arg.accum != 0;
    if lim > 0 {
        put_prec(prec_ro, base, s0 * inv_t, acc_mode);
    }
    if lim > 1 {
        put_prec(prec_ro, base + 1, s1 * inv_t, acc_mode);
    }
    if lim > 2 {
        put_prec(prec_ro, base + 2, s2 * inv_t, acc_mode);
    }
    if lim > 3 {
        put_prec(prec_ro, base + 3, s3 * inv_t, acc_mode);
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
    let (c4_local, row_lane) = (tid & 31, tid >> 5);
    let col0 = (thread::blockIdx_x() * 32 + c4_local) * 4;
    let sc = if arg.scale == 0.0 { 1.0 } else { arg.scale };
    let fast = col0 + 4 <= arg.n_dim
        && ((logits.as_ptr() as usize) & 7) == 0
        && ((p_out.as_mut_ptr() as usize) & 7) == 0
        && ((arg.aux | arg.offset | dst_stride) & 3) == 0;
    let acc = if fast {
        pg_fast::<BF16>(logits, lse, p_out, col0, dst_stride, row_lane, sc, arg)
    } else if col0 < dst_stride {
        pg_tail::<BF16>(logits, lse, p_out, col0, dst_stride, row_lane, sc, arg)
    } else {
        [0.0f32; 4]
    };
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_PG) };
    let sm_off = (tid as usize) * 4;
    unsafe {
        sm.add(sm_off).write(acc[0]);
        sm.add(sm_off + 1).write(acc[1]);
        sm.add(sm_off + 2).write(acc[2]);
        sm.add(sm_off + 3).write(acc[3]);
    }
    thread::sync_threads();
    if row_lane == 0 && col0 < arg.n_dim {
        unsafe { pg_store(sm, prec_ro, acc, c4_local, col0, arg) };
    }
}
