//! BF16 Tensor Core mixed-precision cross-product kernels (`64x64x32`
//! `mma.nt`): `C_f32[M, N] (+)= scale * A_f16^T[M, T] @ B_f32[T, N]`,
//! plus deterministic Split-K (`cross_splitk` + `reduce_splitk`).

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::gemm::{S_ROW, mma_nt_k32, store_quad};
use crate::fbt_math::half;
use crate::ptx::{self, MmaTile};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_cross_tile(
    a: &[u16],
    b: &[f32],
    sa: *mut u16,
    sb: *mut u16,
    tb: u32,
    k_end: u32,
    block_row: u32,
    block_col: u32,
    arg: GemmArg,
    tid: u32,
) {
    let mut e = tid;
    while e < 2048 {
        let (k, rc) = (e >> 6, e & 63);
        let gk = tb + k;
        let (gm, gn) = (block_row + rc, block_col + rc);
        let av = if gk < k_end && gm < arg.m_dim {
            half(*a.get_unchecked((u64::from(gk) * u64::from(arg.m_dim) + u64::from(gm)) as usize))
        } else {
            0.0
        };
        let bv = if gk < k_end && gn < arg.n_dim {
            *b.get_unchecked((u64::from(gk) * u64::from(arg.n_dim) + u64::from(gn)) as usize)
        } else {
            0.0
        };
        sa.add((rc * S_ROW + k) as usize).write(ptx::cvt_bf16(av));
        sb.add((rc * S_ROW + k) as usize).write(ptx::cvt_bf16(bv));
        e += 256;
    }
}

/// BF16 Tensor Core `C_f32[offset + M*N] (+)= scale * A_f16^T[M, T] @ B_f32[T,
/// N]` (`64x64x32` CTA tile).
#[inline(always)]
pub(crate) fn run_cross_hf(a: &[u16], b: &[f32], c: &mut DisjointSlice<f32>, arg: GemmArg) {
    static mut SA: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    let n_tiles = arg.n_dim.div_ceil(64);
    let gid = thread::blockIdx_x();
    let (block_col, block_row) = ((gid % n_tiles) * 64, (gid / n_tiles) * 64);
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    let (sa_base, sb_base) = unsafe {
        (
            ptx::shared_addr(sa as *const u8),
            ptx::shared_addr(sb as *const u8),
        )
    };
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    let mut tb = 0u32;
    while tb < arg.rows {
        unsafe { load_cross_tile(a, b, sa, sb, tb, arg.rows, block_row, block_col, arg, tid) };
        thread::sync_threads();
        acc = unsafe { mma_nt_k32::<true>(acc, sa_base, sb_base, warp, lane) };
        thread::sync_threads();
        tb += 32;
    }
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            c.as_mut_ptr(),
            u64::from(arg.offset),
            arg.n_dim,
            arg.m_dim,
            arg.n_dim,
            row0,
            col0,
            acc,
            arg.scale,
            arg.accum != 0,
        )
    };
}

/// Deterministic Split-K BF16 cross-product writing unscaled partials
/// `[split_k, M, N]`. Launch: `ceil(M/64) * ceil(N/64) * split_k` blocks of 256
/// threads (`split_k = arg.k_dim`).
#[inline(always)]
pub(crate) fn cross_splitk(a: &[u16], b: &[f32], partials: &mut DisjointSlice<f32>, arg: GemmArg) {
    static mut SA: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    let split_k = arg.k_dim.max(1);
    let n_tiles = arg.n_dim.div_ceil(64);
    let mn_tiles = arg.m_dim.div_ceil(64) * n_tiles;
    let gid = thread::blockIdx_x();
    let slice = gid / mn_tiles;
    if slice >= split_k {
        return;
    }
    let tile = gid % mn_tiles;
    let (block_col, block_row) = ((tile % n_tiles) * 64, (tile / n_tiles) * 64);
    let per = arg.rows.div_ceil(32).div_ceil(split_k) * 32;
    let k_start = (slice * per).min(arg.rows);
    let k_end = ((slice + 1) * per).min(arg.rows);
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    let (sa_base, sb_base) = unsafe {
        (
            ptx::shared_addr(sa as *const u8),
            ptx::shared_addr(sb as *const u8),
        )
    };
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    let mut tb = k_start;
    while tb < k_end {
        unsafe { load_cross_tile(a, b, sa, sb, tb, k_end, block_row, block_col, arg, tid) };
        thread::sync_threads();
        acc = unsafe { mma_nt_k32::<true>(acc, sa_base, sb_base, warp, lane) };
        thread::sync_threads();
        tb += 32;
    }
    let slice_base = u64::from(slice) * u64::from(arg.m_dim) * u64::from(arg.n_dim);
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            partials.as_mut_ptr(),
            slice_base,
            arg.n_dim,
            arg.m_dim,
            arg.n_dim,
            row0,
            col0,
            acc,
            1.0,
            false,
        )
    };
}

/// Deterministic Split-K reduction: `out[offset + i] (+)= scale *
/// sum_{s=0..split_k} partials[s, i]`. Launch: `ceil((M * N) / 256)` blocks of
/// 256 threads (`split_k = arg.k_dim`).
#[inline(always)]
pub(crate) fn reduce_splitk(partials: &[f32], out: &mut DisjointSlice<f32>, arg: GemmArg) {
    let total = u64::from(arg.m_dim) * u64::from(arg.n_dim);
    let idx = u64::from(thread::blockIdx_x() * 256 + thread::threadIdx_x());
    if idx >= total {
        return;
    }
    let split_k = arg.k_dim.max(1);
    let mut sum = 0.0f32;
    let mut s = 0u32;
    while s < split_k {
        sum += unsafe { *partials.get_unchecked((u64::from(s) * total + idx) as usize) };
        s += 1;
    }
    unsafe {
        let dst = out.as_mut_ptr().add((u64::from(arg.offset) + idx) as usize);
        let val = if arg.accum != 0 {
            arg.scale.mul_add(sum, dst.read())
        } else {
            arg.scale * sum
        };
        dst.write(val);
    }
}
