//! BO-EP readout tail kernels: zero-atomic CSR label/input accumulation,
//! coalesced embedding gather, and coalesced diagonal `final_norm` gradient.

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use crate::fbt_math::{half, half_bits};

/// Zero-atomic CSR accumulation of positive label readout gradient into
/// `g_ro[D, VOCAB]`. Launch: `m_dim` (`n_uniq_lbl`) blocks of 256 threads
/// (`n_dim = D`).
#[inline(always)]
pub(crate) fn run_lbl_accum(
    g_ro: &mut DisjointSlice<f32>,
    uniq_toks: &[u32],
    x_ro: &[u16],
    lbl_off: &[u32],
    lbl_cnt: &[u32],
    lbl_rows: &[u32],
    arg: GemmArg,
) {
    let slot = thread::blockIdx_x();
    if slot >= arg.m_dim {
        return;
    }
    let cnt = lbl_cnt[slot as usize];
    if cnt == 0 {
        return;
    }
    let first = lbl_off[slot as usize];
    let tid = thread::threadIdx_x();
    let d = arg.n_dim;
    let tok = u64::from(uniq_toks[slot as usize]);
    let v_stride = u64::from(arg.aux);
    let mut c = tid;
    while c < d {
        let mut g = 0.0f32;
        let mut p = 0u32;
        while p < cnt {
            let row_base = u64::from(lbl_rows[(first + p) as usize]) * u64::from(d);
            g += half(x_ro[(row_base + u64::from(c)) as usize]);
            p += 1;
        }
        let idx = (u64::from(c) * v_stride + tok) as usize;
        unsafe {
            let ptr = g_ro.as_mut_ptr().add(idx);
            ptr.write(arg.scale.mul_add(g, ptr.read()));
        }
        c += 256;
    }
}

/// Gather input token embeddings `X_0[T, D]` FP16 from `E_ro[D, VOCAB]`.
/// Launch: `m_dim` blocks of 256 threads (`n_dim = D`).
#[inline(always)]
pub(crate) fn run_tok_gather(
    ro_w: &[u16],
    tokens: &[u32],
    x0: &mut DisjointSlice<u16>,
    arg: GemmArg,
) {
    let row = thread::blockIdx_x();
    if row >= arg.m_dim {
        return;
    }
    let tid = thread::threadIdx_x();
    let d = arg.n_dim;
    let tok = u64::from(tokens[(arg.k_dim + row) as usize]);
    let dst = u64::from(row) * u64::from(d);
    let w_off = u64::from(arg.offset);
    let v_stride = u64::from(arg.aux);
    let mut c = tid;
    while c < d {
        unsafe {
            *x0.get_unchecked_mut((dst + u64::from(c)) as usize) =
                ro_w[(w_off + u64::from(c) * v_stride + tok) as usize];
        }
        c += 256;
    }
}

/// Coalesced gather of FP16 `X_0[T, D]` from contiguous `embed_f32[VOCAB, D]`.
/// Launch: `m_dim` blocks of 256 threads (`n_dim = D`).
#[inline(always)]
pub(crate) fn run_gather_emb(
    embed: &[f32],
    tokens: &[u32],
    x0: &mut DisjointSlice<u16>,
    arg: GemmArg,
) {
    let row = thread::blockIdx_x();
    if row >= arg.m_dim {
        return;
    }
    let tid = thread::threadIdx_x();
    let d = arg.n_dim;
    let tok_base = u64::from(tokens[(arg.k_dim + row) as usize]) * u64::from(d);
    let dst = u64::from(row) * u64::from(d);
    let mut c = tid;
    while c < d {
        unsafe {
            *x0.get_unchecked_mut((dst + u64::from(c)) as usize) =
                half_bits(embed[(tok_base + u64::from(c)) as usize]);
        }
        c += 256;
    }
}

/// Zero-atomic CSR accumulation of input-embedding descent gradient into
/// `g_ro[D, VOCAB]`. Launch: `m_dim` (`n_uniq_in`) blocks of 256 threads
/// (`n_dim = D`).
#[inline(always)]
pub(crate) fn run_in_accum(
    g_ro: &mut DisjointSlice<f32>,
    uniq_toks: &[u32],
    dx_in: &[f32],
    in_off: &[u32],
    in_cnt: &[u32],
    in_rows: &[u32],
    arg: GemmArg,
) {
    let slot = thread::blockIdx_x();
    if slot >= arg.m_dim {
        return;
    }
    let cnt = in_cnt[slot as usize];
    if cnt == 0 {
        return;
    }
    let first = in_off[slot as usize];
    let tid = thread::threadIdx_x();
    let d = arg.n_dim;
    let tok = u64::from(uniq_toks[slot as usize]);
    let v_stride = u64::from(arg.aux);
    let mut c = tid;
    while c < d {
        let mut g = 0.0f32;
        let mut p = 0u32;
        while p < cnt {
            let row_base = u64::from(in_rows[(first + p) as usize]) * u64::from(d);
            g += dx_in[(row_base + u64::from(c)) as usize];
            p += 1;
        }
        let idx = (u64::from(c) * v_stride + tok) as usize;
        unsafe {
            let ptr = g_ro.as_mut_ptr().add(idx);
            ptr.write(arg.scale.mul_add(g, ptr.read()));
        }
        c += 256;
    }
}

/// Exact diagonal gradient for `final_norm` gain `gamma[512]` (coalesced 8-col
/// CTAs). Launch: `m_dim.div_ceil(8)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_fn_grad(
    fn_w: &[u16],
    x_ro: &[u16],
    delta: &[f32],
    g_fn: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut WACC: SharedArray<f32, 64> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let (col_loc, r_grp) = (tid & 7, tid >> 3);
    let d = thread::blockIdx_x() * 8 + col_loc;
    let mut acc = 0.0f32;
    if d < arg.m_dim {
        let mut t = r_grp;
        while t < arg.rows {
            let idx = (u64::from(t) * u64::from(arg.m_dim) + u64::from(d)) as usize;
            acc = half(x_ro[idx]).mul_add(delta[idx], acc);
            t += 32;
        }
    }
    acc += warp::shuffle_xor_f32(acc, 8);
    acc += warp::shuffle_xor_f32(acc, 16);
    let wacc = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WACC) };
    if (tid & 31) < 8 {
        unsafe { wacc.add(((tid >> 5) * 8 + col_loc) as usize).write(acc) };
    }
    thread::sync_threads();
    if tid < 8 && d < arg.m_dim {
        let mut total = 0.0f32;
        let mut w = 0usize;
        while w < 8 {
            total += unsafe { wacc.add(w * 8 + tid as usize).read() };
            w += 1;
        }
        let gamma = half(fn_w[(u64::from(arg.offset) + u64::from(d)) as usize]);
        let inv_g = if gamma.abs() > 1.0e-6 {
            1.0 / gamma
        } else {
            0.0
        };
        let val = arg.scale * inv_g * total;
        unsafe {
            let dst = g_fn.as_mut_ptr().add(d as usize);
            dst.write(if arg.accum != 0 {
                dst.read() + val
            } else {
                val
            });
        }
    }
}
