//! Pure BO-EP CUDA `sm_80` Kronecker precision accumulation, EMA, diagonal
//! conditioning, and per-matrix RMS trust-region weight updates. Zero `Muon`,
//! zero `AdamW`, `0 B` stack/spills, `0` FP atomics.

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::belief::reduce_sm256;
use crate::fbt_math::half_bits;

#[inline(always)]
pub(super) fn pack4_f16(v: [f32; 4]) -> u64 {
    u64::from(half_bits(v[0]))
        | (u64::from(half_bits(v[1])) << 16)
        | (u64::from(half_bits(v[2])) << 32)
        | (u64::from(half_bits(v[3])) << 48)
}

#[inline(always)]
fn divmod_u32(idx: u32, dim: u32, pow2: bool, shift: u32, mask: u32) -> (u32, u32) {
    if pow2 {
        (idx >> shift, idx & mask)
    } else {
        (idx / dim, idx % dim)
    }
}

/// Exponential-family message filter: `msg = beta * msg + (1 - beta) *
/// raw[offset..]`. Launch: `total.div_ceil(1024)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_msg_ema(raw_g: &[f32], msg: &mut DisjointSlice<f32>, arg: BeliefArg) {
    let total = u64::from(arg.m_dim) * u64::from(arg.n_dim) * u64::from(arg.batch);
    let base = u64::from(thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= total {
        return;
    }
    let off0 = (u64::from(arg.offset) + base) as usize;
    if base + 4 <= total
        && (arg.offset & 3) == 0
        && ((raw_g.as_ptr() as usize) & 15) == 0
        && ((msg.as_mut_ptr() as usize) & 15) == 0
    {
        let rg = unsafe { raw_g.as_ptr().add(off0).cast::<[f32; 4]>().read() };
        let mp = unsafe { msg.as_mut_ptr().add(base as usize).cast::<[f32; 4]>() };
        let val = if arg.accum == 0 {
            rg
        } else {
            let m = unsafe { mp.read() };
            let omb = 1.0 - arg.beta;
            [
                arg.beta.mul_add(m[0], omb * rg[0]),
                arg.beta.mul_add(m[1], omb * rg[1]),
                arg.beta.mul_add(m[2], omb * rg[2]),
                arg.beta.mul_add(m[3], omb * rg[3]),
            ]
        };
        unsafe { mp.write(val) };
        return;
    }
    let (lim, mut k) = ((total - base).min(4) as usize, 0usize);
    while k < lim {
        let rg = raw_g[off0 + k];
        unsafe {
            let mp = msg.as_mut_ptr().add(base as usize + k);
            let v = if arg.accum == 0 {
                rg
            } else {
                arg.beta.mul_add(mp.read(), (1.0 - arg.beta) * rg)
            };
            mp.write(v);
        }
        k += 1;
    }
}

/// Nesterov lookahead message filter (`4` elements/thread):
/// `msg = beta * msg + (1 - beta) * raw_g`, `eff = beta * msg + (1 - beta) *
/// raw_g`. Launch: `total.div_ceil(1024)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_msg_nest(
    raw_g: &[f32],
    msg: &mut DisjointSlice<f32>,
    eff: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    let total = u64::from(arg.m_dim) * u64::from(arg.n_dim) * u64::from(arg.batch);
    let base = u64::from(thread::blockIdx_x() * 256 + thread::threadIdx_x()) * 4;
    if base >= total {
        return;
    }
    let off0 = (u64::from(arg.offset) + base) as usize;
    if base + 4 <= total
        && (arg.offset & 3) == 0
        && ((raw_g.as_ptr() as usize) & 15) == 0
        && ((msg.as_mut_ptr() as usize) & 15) == 0
        && ((eff.as_mut_ptr() as usize) & 15) == 0
    {
        let rg = unsafe { raw_g.as_ptr().add(off0).cast::<[f32; 4]>().read() };
        let mp = unsafe { msg.as_mut_ptr().add(base as usize).cast::<[f32; 4]>() };
        let ep = unsafe { eff.as_mut_ptr().add(base as usize).cast::<[f32; 4]>() };
        let (m, e) = if arg.accum == 0 {
            (rg, rg)
        } else {
            let cur = unsafe { mp.read() };
            let omb = 1.0 - arg.beta;
            let m = [
                arg.beta.mul_add(cur[0], omb * rg[0]),
                arg.beta.mul_add(cur[1], omb * rg[1]),
                arg.beta.mul_add(cur[2], omb * rg[2]),
                arg.beta.mul_add(cur[3], omb * rg[3]),
            ];
            let e = [
                arg.beta.mul_add(m[0], omb * rg[0]),
                arg.beta.mul_add(m[1], omb * rg[1]),
                arg.beta.mul_add(m[2], omb * rg[2]),
                arg.beta.mul_add(m[3], omb * rg[3]),
            ];
            (m, e)
        };
        unsafe {
            mp.write(m);
            ep.write(e);
        }
        return;
    }
    let (lim, mut k) = ((total - base).min(4) as usize, 0usize);
    while k < lim {
        let rg = raw_g[off0 + k];
        let idx = base as usize + k;
        unsafe {
            let mp = msg.as_mut_ptr().add(idx);
            let m = if arg.accum == 0 {
                rg
            } else {
                arg.beta.mul_add(mp.read(), (1.0 - arg.beta) * rg)
            };
            let e = if arg.accum == 0 {
                m
            } else {
                arg.beta.mul_add(m, (1.0 - arg.beta) * rg)
            };
            mp.write(m);
            *eff.get_unchecked_mut(idx) = e;
        }
        k += 1;
    }
}

/// Left diagonal precision scaling (`4` elements/thread): `out[b, r, c] =
/// msg[b, r, c] * inv_left[b, r]`. Launch: `batch * (m_dim *
/// n_dim).div_ceil(1024)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_diag_rows(
    msg: &[f32],
    inv_left: &[f32],
    out_m: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    let mn = arg.m_dim * arg.n_dim;
    let blks_per_b = mn.div_ceil(1024);
    let bid = thread::blockIdx_x();
    let b = bid / blks_per_b;
    if b >= arg.batch {
        return;
    }
    let elem = ((bid - b * blks_per_b) * 256 + thread::threadIdx_x()) * 4;
    if elem >= mn {
        return;
    }
    let (base, l_base) = (
        u64::from(b) * u64::from(mn),
        u64::from(b) * u64::from(arg.m_dim),
    );
    let (pow2, shift, mask) = (
        arg.n_dim.is_power_of_two(),
        arg.n_dim.trailing_zeros(),
        arg.n_dim.wrapping_sub(1),
    );
    if elem + 4 <= mn
        && (arg.n_dim & 3) == 0
        && ((msg.as_ptr() as usize) & 15) == 0
        && ((out_m.as_mut_ptr() as usize) & 15) == 0
    {
        let (r, _) = divmod_u32(elem, arg.n_dim, pow2, shift, mask);
        let s = unsafe { *inv_left.get_unchecked((l_base + u64::from(r)) as usize) };
        let off = (base + u64::from(elem)) as usize;
        let v = unsafe { msg.as_ptr().add(off).cast::<[f32; 4]>().read() };
        unsafe {
            out_m.as_mut_ptr().add(off).cast::<[f32; 4]>().write([
                v[0] * s,
                v[1] * s,
                v[2] * s,
                v[3] * s,
            ])
        };
        return;
    }
    let (lim, mut k) = ((mn - elem).min(4), 0u32);
    while k < lim {
        let e = elem + k;
        let (r, _) = divmod_u32(e, arg.n_dim, pow2, shift, mask);
        let s = unsafe { *inv_left.get_unchecked((l_base + u64::from(r)) as usize) };
        let off = (base + u64::from(e)) as usize;
        unsafe { *out_m.get_unchecked_mut(off) = msg[off] * s };
        k += 1;
    }
}

#[inline(always)]
unsafe fn kron_rms_vec512(
    dir: &[f32],
    inv_right: &[f32],
    base: u64,
    r_base: u64,
    arg: BeliefArg,
    tid: u32,
) -> f32 {
    let c4 = (tid & 127) * 4;
    let ir = if arg.aux != 0 {
        inv_right
            .as_ptr()
            .add((r_base + u64::from(c4)) as usize)
            .cast::<[f32; 4]>()
            .read()
    } else {
        [1.0f32; 4]
    };
    let (mut acc, mut r) = (0.0f32, tid >> 7);
    while r < arg.m_dim {
        let dv = dir
            .as_ptr()
            .add((base + u64::from(r) * 512 + u64::from(c4)) as usize)
            .cast::<[f32; 4]>()
            .read();
        let (v0, v1, v2, v3) = (dv[0] * ir[0], dv[1] * ir[1], dv[2] * ir[2], dv[3] * ir[3]);
        acc = v0.mul_add(v0, v1.mul_add(v1, v2.mul_add(v2, v3.mul_add(v3, acc))));
        r += 2;
    }
    acc
}

/// Per-matrix RMS reduction of Kronecker direction `dir` (optional right diag
/// when `aux != 0`).
#[inline(always)]
pub(crate) fn run_kron_rms(
    dir: &[f32],
    inv_right: &[f32],
    rms_out: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SM: SharedArray<f32, 256> = SharedArray::UNINIT;
    let b = thread::blockIdx_x();
    if b >= arg.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let mn = u64::from(arg.m_dim) * u64::from(arg.n_dim);
    let base = u64::from(b) * mn;
    let r_base = if arg.aux == 1 {
        u64::from(b) * u64::from(arg.n_dim)
    } else {
        0
    };
    let mut acc = 0.0f32;
    if arg.n_dim == 512
        && ((dir.as_ptr() as usize) & 15) == 0
        && (arg.aux == 0 || ((inv_right.as_ptr() as usize) & 15) == 0)
    {
        acc = unsafe { kron_rms_vec512(dir, inv_right, base, r_base, arg, tid) };
    } else {
        let mut r = 0u32;
        while r < arg.m_dim {
            let rb = base + u64::from(r) * u64::from(arg.n_dim);
            let mut c = tid;
            while c < arg.n_dim {
                let mut v = dir[(rb + u64::from(c)) as usize];
                if arg.aux != 0 {
                    v *= inv_right[(r_base + u64::from(c)) as usize];
                }
                acc = v.mul_add(v, acc);
                c += 256;
            }
            r += 1;
        }
    }
    let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM) };
    let sum = unsafe { reduce_sm256(sm, tid, acc) };
    if tid == 0 {
        unsafe { *rms_out.get_unchecked_mut(b as usize) = (sum / (mn.max(1) as f32)).sqrt() };
    }
}

#[inline(always)]
unsafe fn kron_apply_vec4(
    weights: &mut DisjointSlice<u16>,
    master: &mut DisjointSlice<f32>,
    dir: &[f32],
    inv_right: &[f32],
    offs: (usize, u64, usize),
    scales: (f32, f32),
    col: u32,
    use_right: bool,
) -> bool {
    let (off, r_base, w_off) = offs;
    let (inv_rms, keep) = scales;
    let dv = dir.as_ptr().add(off).cast::<[f32; 4]>().read();
    let ir = if use_right {
        inv_right
            .as_ptr()
            .add((r_base + u64::from(col)) as usize)
            .cast::<[f32; 4]>()
            .read()
    } else {
        [1.0f32; 4]
    };
    let s = [
        inv_rms * (dv[0] * ir[0]),
        inv_rms * (dv[1] * ir[1]),
        inv_rms * (dv[2] * ir[2]),
        inv_rms * (dv[3] * ir[3]),
    ];
    if !(s[0].is_finite() && s[1].is_finite() && s[2].is_finite() && s[3].is_finite()) {
        return false;
    }
    let mp = master.as_mut_ptr().add(off).cast::<[f32; 4]>();
    let m = mp.read();
    let w = [
        m[0].mul_add(keep, -s[0]),
        m[1].mul_add(keep, -s[1]),
        m[2].mul_add(keep, -s[2]),
        m[3].mul_add(keep, -s[3]),
    ];
    mp.write(w);
    weights
        .as_mut_ptr()
        .add(w_off)
        .cast::<u64>()
        .write(pack4_f16(w));
    true
}

#[inline(always)]
unsafe fn kron_apply_tail(
    weights: &mut DisjointSlice<u16>,
    master: &mut DisjointSlice<f32>,
    dir: &[f32],
    inv_right: &[f32],
    offs: (u64, u64, u32, u32),
    scales: (f32, f32),
    arg: BeliefArg,
) {
    let (base, r_base, elem, lim) = offs;
    let (inv_rms, keep) = scales;
    let (pow2, mask) = (arg.n_dim.is_power_of_two(), arg.n_dim.wrapping_sub(1));
    let mut k = 0u32;
    while k < lim {
        let e = elem + k;
        let off = (base + u64::from(e)) as usize;
        let col = if pow2 { e & mask } else { e % arg.n_dim };
        let v = if arg.aux != 0 {
            dir[off] * inv_right[(r_base + u64::from(col)) as usize]
        } else {
            dir[off]
        };
        let step = inv_rms * v;
        if step.is_finite() {
            let mp = master.as_mut_ptr().add(off);
            let w = mp.read().mul_add(keep, -step);
            mp.write(w);
            *weights.get_unchecked_mut((u64::from(arg.offset) + base + u64::from(e)) as usize) =
                half_bits(w);
        }
        k += 1;
    }
}

/// Pure BO-EP Kronecker natural-precision trust-region update (`4`
/// elements/thread). Launch: `batch * (m_dim * n_dim).div_ceil(1024)` blocks of
/// 256 threads.
#[inline(always)]
pub(crate) fn run_kron_apply(
    weights: &mut DisjointSlice<u16>,
    master: &mut DisjointSlice<f32>,
    dir: &[f32],
    inv_right: &[f32],
    rms_buf: &[f32],
    arg: BeliefArg,
) {
    let (mn, bid) = (arg.m_dim * arg.n_dim, thread::blockIdx_x());
    let blks_per_b = mn.div_ceil(1024);
    let b = bid / blks_per_b;
    if b >= arg.batch {
        return;
    }
    let rms = rms_buf[b as usize];
    if !(rms > 1.0e-12 && rms.is_finite()) {
        return;
    }
    let elem = ((bid - b * blks_per_b) * 256 + thread::threadIdx_x()) * 4;
    if elem >= mn {
        return;
    }
    let (base, r_base) = (
        u64::from(b) * u64::from(mn),
        if arg.aux == 1 {
            u64::from(b) * u64::from(arg.n_dim)
        } else {
            0
        },
    );
    let (inv_rms, keep) = (arg.rate * arg.scale / rms, 1.0 - arg.rate * arg.decay);
    let aligned = elem + 4 <= mn
        && (arg.n_dim & 3) == 0
        && (arg.offset & 3) == 0
        && ((dir.as_ptr() as usize) & 15) == 0
        && ((master.as_mut_ptr() as usize) & 15) == 0
        && ((weights.as_mut_ptr() as usize) & 7) == 0
        && (arg.aux == 0 || ((inv_right.as_ptr() as usize) & 15) == 0);
    if aligned {
        let col = if arg.n_dim.is_power_of_two() {
            elem & arg.n_dim.wrapping_sub(1)
        } else {
            elem % arg.n_dim
        };
        let w_off = (u64::from(arg.offset) + base + u64::from(elem)) as usize;
        if unsafe {
            kron_apply_vec4(
                weights,
                master,
                dir,
                inv_right,
                ((base + u64::from(elem)) as usize, r_base, w_off),
                (inv_rms, keep),
                col,
                arg.aux != 0,
            )
        } {
            return;
        }
    }
    unsafe {
        kron_apply_tail(
            weights,
            master,
            dir,
            inv_right,
            (base, r_base, elem, (mn - elem).min(4)),
            (inv_rms, keep),
            arg,
        )
    };
}
