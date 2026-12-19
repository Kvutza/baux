//! Pure BO-EP CUDA `sm_80` Pólya-Gamma readout and `final_norm` belief kernels.
//! Zero `Muon`, zero `AdamW`, `0 B` stack/spills, `0` FP atomics.

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

#[inline(always)]
pub(super) fn pack4_f16(v: [f32; 4]) -> u64 {
    u64::from(half_bits(v[0]))
        | (u64::from(half_bits(v[1])) << 16)
        | (u64::from(half_bits(v[2])) << 32)
        | (u64::from(half_bits(v[3])) << 48)
}
use crate::fbt_math::{half, half_bits};

#[inline(always)]
fn pg_prec(psi: f32) -> f32 {
    let ap = psi.abs();
    if ap < 1.0e-4 {
        return 0.25 - (psi * psi) * (1.0 / 48.0);
    }
    let s = if psi >= 0.0 {
        1.0 / (1.0 + (-psi).exp())
    } else {
        let e = psi.exp();
        e / (1.0 + e)
    };
    (s - 0.5) / psi
}

#[inline(always)]
pub(super) unsafe fn reduce_sm256(sm: *mut f32, tid: u32, val: f32) -> f32 {
    sm.add(tid as usize).write(val);
    thread::sync_threads();
    let mut off = 128u32;
    while off > 0 {
        if tid < off {
            let (l, r) = (tid as usize, (tid + off) as usize);
            sm.add(l).write(sm.add(l).read() + sm.add(r).read());
        }
        thread::sync_threads();
        off >>= 1;
    }
    sm.read()
}

/// Initialize FP32 Gaussian posterior mean `master` from FP16 `weights` and
/// zero `msg`.
#[inline(always)]
pub(crate) fn run_init_master(
    weights: &[u16],
    master: &mut DisjointSlice<f32>,
    msg: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    let total = u64::from(arg.m_dim) * u64::from(arg.n_dim) * u64::from(arg.batch);
    let tid = u64::from(thread::blockIdx_x() * 256 + thread::threadIdx_x());
    if tid >= total {
        return;
    }
    let w = half(weights[(u64::from(arg.offset) + tid) as usize]);
    unsafe {
        *master.get_unchecked_mut(tid as usize) = w;
        *msg.get_unchecked_mut(tid as usize) = 0.0;
    }
}

/// Coalesced BF16 (`aux == 0`) or `2^14`-prescaled FP16 (`aux != 0`)
/// multinomial Fisher readout precision: `prec_ro[offset + c] (+)= scale *
/// sum_r p * (1 - p)`. Launch: `n_dim.div_ceil(64)` x 256.
#[inline(always)]
pub(crate) fn run_pg_prec_tile(p_bf16: &[u16], prec_ro: &mut DisjointSlice<f32>, arg: BeliefArg) {
    static mut SM: SharedArray<f32, 256> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let (tx, ty) = (tid & 63, tid >> 6);
    let col = thread::blockIdx_x() * 64 + tx;
    let mut acc = 0.0f32;
    if col < arg.n_dim {
        let stride = u64::from(arg.n_dim);
        let mut r = ty;
        while r < arg.m_dim {
            let bits = p_bf16[(u64::from(r) * stride + u64::from(col)) as usize];
            let p = if arg.aux != 0 {
                half(bits).abs() * (1.0 / 16384.0)
            } else {
                f32::from_bits(u32::from(bits) << 16).abs()
            };
            acc = p.mul_add(1.0 - p, acc);
            r += 4;
        }
    }
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    unsafe { sm.add(tid as usize).write(acc) };
    thread::sync_threads();
    if ty == 0 && col < arg.n_dim {
        let sum = unsafe {
            sm.add(tx as usize).read()
                + sm.add((64 + tx) as usize).read()
                + sm.add((128 + tx) as usize).read()
                + sm.add((192 + tx) as usize).read()
        };
        let val = arg.scale * sum;
        let dst = (u64::from(arg.offset) + u64::from(col)) as usize;
        unsafe {
            let ptr = prec_ro.as_mut_ptr().add(dst);
            ptr.write(if arg.accum != 0 {
                ptr.read() + val
            } else {
                val
            });
        }
    }
}

/// Exact CSR Pólya-Gamma positive-label (`aux != 0`) or tied-input (`aux == 0`)
/// precision.
#[inline(always)]
pub(crate) fn run_pg_csr_prec(
    prec_ro: &mut DisjointSlice<f32>,
    uniq_toks: &[u32],
    tok_off: &[u32],
    tok_cnt: &[u32],
    tok_rows: &[u32],
    losses: &[f32],
    arg: BeliefArg,
) {
    let slot = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if slot >= arg.m_dim {
        return;
    }
    let cnt = tok_cnt[slot as usize];
    if cnt == 0 {
        return;
    }
    let acc = if arg.aux != 0 {
        let first = tok_off[slot as usize];
        let (mut s, mut p) = (0.0f32, 0u32);
        while p < cnt {
            let row = tok_rows[(first + p) as usize] as usize;
            s += pg_prec(-losses[row]);
            p += 1;
        }
        s
    } else {
        0.25 * (cnt as f32)
    };
    let tok = uniq_toks[slot as usize] as usize;
    unsafe {
        let ptr = prec_ro.as_mut_ptr().add(tok);
        ptr.write(arg.scale.mul_add(acc, ptr.read()));
    }
}

#[inline(always)]
unsafe fn reduce_fn8(wg: *mut f32, wp: *mut f32, mut ga: f32, mut pa: f32, tid: u32) -> (f32, f32) {
    ga += warp::shuffle_down_f32(ga, 16);
    pa += warp::shuffle_down_f32(pa, 16);
    ga += warp::shuffle_down_f32(ga, 8);
    pa += warp::shuffle_down_f32(pa, 8);
    if (tid & 31) < 8 {
        let idx = (((tid >> 5) << 3) + (tid & 7)) as usize;
        wg.add(idx).write(ga);
        wp.add(idx).write(pa);
    }
    thread::sync_threads();
    let (mut gs, mut ps, mut w) = (0.0f32, 0.0f32, 0usize);
    if tid < 8 {
        while w < 8 {
            let idx = (w << 3) + (tid as usize);
            gs += wg.add(idx).read();
            ps += wp.add(idx).read();
            w += 1;
        }
    }
    (gs, ps)
}

/// Coalesced diagonal gradient and Gauss-Newton precision for `final_norm` (`8`
/// cols/CTA).
#[inline(always)]
pub(crate) fn run_fn_prec(
    fn_w: &[u16],
    x_ro: &[u16],
    delta: &[f32],
    g_fn: &mut DisjointSlice<f32>,
    prec_fn: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut WG: SharedArray<f32, 64> = SharedArray::UNINIT;
    static mut WP: SharedArray<f32, 64> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let (col_loc, r_grp) = (tid & 7, tid >> 3);
    let d = thread::blockIdx_x() * 8 + col_loc;
    let (mut ga, mut pa) = (0.0f32, 0.0f32);
    if d < arg.m_dim {
        let gamma = half(fn_w[(arg.offset + d) as usize]);
        let inv_g = if gamma.abs() > 1.0e-6 {
            1.0 / gamma
        } else {
            0.0
        };
        let stride = u64::from(arg.m_dim);
        let mut t = r_grp;
        while t < arg.k_dim {
            let idx = (u64::from(t) * stride + u64::from(d)) as usize;
            let xh = half(x_ro[idx]) * inv_g;
            ga = xh.mul_add(delta[idx], ga);
            pa = xh.mul_add(xh, pa);
            t += 32;
        }
    }
    let wg = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WG) };
    let wp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WP) };
    let (gs, ps) = unsafe { reduce_fn8(wg, wp, ga, pa, tid) };
    if tid < 8 && d < arg.m_dim {
        let (gv, pv) = (arg.rate * gs, arg.scale * ps);
        unsafe {
            let gp = g_fn.as_mut_ptr().add(d as usize);
            let pp = prec_fn.as_mut_ptr().add(d as usize);
            gp.write(if arg.accum != 0 { gp.read() + gv } else { gv });
            pp.write(if arg.accum != 0 { pp.read() + pv } else { pv });
        }
    }
}

/// Online Bayesian precision EMA: `ema = beta * ema + (1 - beta) * batch`.
#[inline(always)]
pub(crate) fn run_prec_ema(batch_p: &[f32], ema_p: &mut DisjointSlice<f32>, arg: BeliefArg) {
    let tid = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if tid >= arg.m_dim {
        return;
    }
    let bp = batch_p[tid as usize];
    unsafe {
        let ptr = ema_p.as_mut_ptr().add(tid as usize);
        let val = if arg.accum == 0 {
            bp
        } else {
            arg.beta.mul_add(ptr.read(), (1.0 - arg.beta) * bp)
        };
        ptr.write(val);
    }
}

#[inline(always)]
fn polya_step(g_raw: f32, m_prev: f32, prec: f32, arg: BeliefArg) -> (f32, f32) {
    let g = arg.scale * g_raw;
    let m = if arg.accum == 0 {
        g
    } else {
        arg.beta.mul_add(m_prev, (1.0 - arg.beta) * g)
    };
    let s0 = m / (arg.ridge + prec);
    let s = s0 / s0.mul_add(s0 * (1.0 / 16.0), 1.0).sqrt();
    (m, s)
}

#[inline(always)]
unsafe fn polya_vec4(
    weights: &mut DisjointSlice<u16>,
    master: &mut DisjointSlice<f32>,
    msg: &mut DisjointSlice<f32>,
    grad: &[f32],
    prec_ema: &[f32],
    offs: (usize, usize, usize),
    arg: BeliefArg,
) -> bool {
    let (idx, col, w_off) = offs;
    let g = grad.as_ptr().add(idx).cast::<[f32; 4]>().read();
    let p = prec_ema.as_ptr().add(col).cast::<[f32; 4]>().read();
    let mp = msg.as_mut_ptr().add(idx).cast::<[f32; 4]>();
    let prev = if arg.accum == 0 {
        [0.0f32; 4]
    } else {
        mp.read()
    };
    let (m0, s0) = polya_step(g[0], prev[0], p[0], arg);
    let (m1, s1) = polya_step(g[1], prev[1], p[1], arg);
    let (m2, s2) = polya_step(g[2], prev[2], p[2], arg);
    let (m3, s3) = polya_step(g[3], prev[3], p[3], arg);
    if !(s0.is_finite() && s1.is_finite() && s2.is_finite() && s3.is_finite()) {
        return false;
    }
    mp.write([m0, m1, m2, m3]);
    let wp = master.as_mut_ptr().add(idx).cast::<[f32; 4]>();
    let cur = wp.read();
    let keep = 1.0 - arg.rate * arg.decay;
    let w = [
        cur[0].mul_add(keep, -arg.rate * s0),
        cur[1].mul_add(keep, -arg.rate * s1),
        cur[2].mul_add(keep, -arg.rate * s2),
        cur[3].mul_add(keep, -arg.rate * s3),
    ];
    wp.write(w);
    weights
        .as_mut_ptr()
        .add(w_off)
        .cast::<u64>()
        .write(pack4_f16(w));
    true
}

/// Pure BO-EP Pólya-Gamma natural-precision belief step for `E_ro` and
/// `RMSNorm` (`4` elements/thread). Launch: `m_dim * n_dim.div_ceil(1024)`
/// blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_polya_apply(
    weights: &mut DisjointSlice<u16>,
    master: &mut DisjointSlice<f32>,
    msg: &mut DisjointSlice<f32>,
    grad: &[f32],
    prec_ema: &[f32],
    arg: BeliefArg,
) {
    let (c_blks, bid) = (arg.n_dim.div_ceil(1024), thread::blockIdx_x());
    let r = bid / c_blks;
    if r >= arg.m_dim {
        return;
    }
    let col = ((bid - r * c_blks) * 256 + thread::threadIdx_x()) * 4;
    if col >= arg.n_dim {
        return;
    }
    let idx0 = u64::from(r) * u64::from(arg.n_dim) + u64::from(col);
    let aligned = col + 4 <= arg.n_dim
        && (arg.n_dim & 3) == 0
        && (arg.offset & 3) == 0
        && ((grad.as_ptr() as usize) & 15) == 0
        && ((msg.as_mut_ptr() as usize) & 15) == 0
        && ((master.as_mut_ptr() as usize) & 15) == 0
        && ((prec_ema.as_ptr() as usize) & 15) == 0
        && ((weights.as_mut_ptr() as usize) & 7) == 0;
    if aligned {
        let w_off = (u64::from(arg.offset) + idx0) as usize;
        if unsafe {
            polya_vec4(
                weights,
                master,
                msg,
                grad,
                prec_ema,
                (idx0 as usize, col as usize, w_off),
                arg,
            )
        } {
            return;
        }
    }
    let (lim, keep, mut k) = ((arg.n_dim - col).min(4), 1.0 - arg.rate * arg.decay, 0u32);
    while k < lim {
        let (idx, c) = ((idx0 + u64::from(k)) as usize, (col + k) as usize);
        unsafe {
            let mp = msg.as_mut_ptr().add(idx);
            let m_prev = if arg.accum == 0 { 0.0 } else { mp.read() };
            let (m, s) = polya_step(grad[idx], m_prev, prec_ema[c], arg);
            mp.write(m);
            if s.is_finite() {
                let wp = master.as_mut_ptr().add(idx);
                let w = wp.read().mul_add(keep, -arg.rate * s);
                wp.write(w);
                *weights
                    .get_unchecked_mut((u64::from(arg.offset) + idx0 + u64::from(k)) as usize) =
                    half_bits(w);
            }
        }
        k += 1;
    }
}
