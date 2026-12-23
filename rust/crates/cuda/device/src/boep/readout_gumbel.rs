//! Single-pass in-register K-draw (`K <= 8`) Gumbel-max readout sampler and
//! embedding gather kernels (`0 B` spills, `0` FP atomics).

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use crate::fbt_math::half;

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
fn pick_slot(bv: &mut f32, bi: &mut u32, z: f32, seed: u32, row: u32, col: u32, k: u32) {
    let g = z + gumbel_noise(seed, row, col, k);
    if g > *bv {
        *bv = g;
        *bi = col;
    }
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

struct QuadBest {
    v: [f32; 4],
    i: [u32; 4],
}

impl QuadBest {
    #[inline(always)]
    fn new() -> Self {
        Self {
            v: [f32::NEG_INFINITY; 4],
            i: [0u32; 4],
        }
    }

    #[inline(always)]
    fn step(&mut self, z: f32, seed: u32, row: u32, col: u32, base: u32, ks: u32) {
        if ks > base {
            pick_slot(&mut self.v[0], &mut self.i[0], z, seed, row, col, base);
        }
        if ks > base + 1 {
            pick_slot(&mut self.v[1], &mut self.i[1], z, seed, row, col, base + 1);
        }
        if ks > base + 2 {
            pick_slot(&mut self.v[2], &mut self.i[2], z, seed, row, col, base + 2);
        }
        if ks > base + 3 {
            pick_slot(&mut self.v[3], &mut self.i[3], z, seed, row, col, base + 3);
        }
    }

    #[inline(always)]
    unsafe fn flush(self, sm_v: *mut f32, sm_i: *mut u32, lane: u32, sg: u32, base: u32, ks: u32) {
        if ks > base {
            reduce_slot(self.v[0], self.i[0], sm_v, sm_i, lane, sg, base);
        }
        if ks > base + 1 {
            reduce_slot(self.v[1], self.i[1], sm_v, sm_i, lane, sg, base + 1);
        }
        if ks > base + 2 {
            reduce_slot(self.v[2], self.i[2], sm_v, sm_i, lane, sg, base + 2);
        }
        if ks > base + 3 {
            reduce_slot(self.v[3], self.i[3], sm_v, sm_i, lane, sg, base + 3);
        }
    }
}

#[inline(always)]
unsafe fn finish_gumbel(
    sm_v: *const f32,
    sm_i: *const u32,
    samples_out: &mut DisjointSlice<u32>,
    row: u32,
    tid: u32,
    ks: u32,
    row_off: u32,
) {
    let mut mv = sm_v.add(tid as usize).read();
    let mut mi = sm_i.add(tid as usize).read();
    let mut s = 1u32;
    while s < 8 {
        let pos = (s * 8 + tid) as usize;
        let sv = sm_v.add(pos).read();
        let si = sm_i.add(pos).read();
        if sv > mv || (sv == mv && si < mi) {
            mv = sv;
            mi = si;
        }
        s += 1;
    }
    let out_idx = (u64::from(row_off + row) * u64::from(ks) + u64::from(tid)) as usize;
    *samples_out.get_unchecked_mut(out_idx) = mi;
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
    let (mut lo, mut hi) = (QuadBest::new(), QuadBest::new());
    let mut c = tid;
    while c < n {
        let z = half(logits[(z_base + u64::from(c)) as usize]);
        lo.step(z, seed, row, c, 0, ks);
        if ks > 4 {
            hi.step(z, seed, row, c, 4, ks);
        }
        c += 256;
    }
    let sm_v = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_V) };
    let sm_i = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_I) };
    unsafe {
        lo.flush(sm_v, sm_i, lane, sg, 0, ks);
        if ks > 4 {
            hi.flush(sm_v, sm_i, lane, sg, 4, ks);
        }
    }
    thread::sync_threads();
    if tid < ks {
        unsafe { finish_gumbel(sm_v, sm_i, samples_out, row, tid, ks, arg.rows) };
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
