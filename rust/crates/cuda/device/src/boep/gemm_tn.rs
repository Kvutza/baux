//! BO-EP transposed-A Tensor Core GEMMs (`sm_80` `cp.async` + `ldmatrix` +
//! `mma.sync`): `C_f32[M, N] (+)= scale * A^T[M, T] @ B[T, N]` in FP16/BF16
//! plus Split-K FP16.

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::gemm::{STAGE_COL, mma_tn_k32, stage_32x64, store_quad, tn_pair};
use crate::ptx::{self, MmaTile};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tn_loop<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    smem: (*mut u16, *mut u16, u32, u32),
    tile: (u32, u32),
    k_span: (u32, u32),
    arg: GemmArg,
    warp: u32,
    lane: u32,
) -> [MmaTile; 4] {
    let (sa, sb, sa_base, sb_base) = smem;
    let (block_row, block_col) = tile;
    let (k_start, k_end) = k_span;
    let a_aln = ((a.as_ptr() as usize) & 15) == 0 && (arg.m_dim & 7) == 0;
    let b_aln = ((b.as_ptr() as usize) & 15) == 0 && (arg.n_dim & 7) == 0;
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    if k_start >= k_end {
        return acc;
    }
    stage_32x64(
        a, sa, sa_base, 0, arg.m_dim, k_start, k_end, block_row, arg.m_dim, 0, a_aln,
    );
    stage_32x64(
        b, sb, sb_base, 0, arg.n_dim, k_start, k_end, block_col, arg.n_dim, 0, b_aln,
    );
    let mut f0 = ptx::cp_async_commit();
    if k_start + 32 >= k_end {
        f0.wait_all();
        thread::sync_threads();
        return mma_tn_k32::<BF16>(acc, sa_base, sb_base, warp, lane);
    }
    stage_32x64(
        a,
        sa,
        sa_base,
        0,
        arg.m_dim,
        k_start + 32,
        k_end,
        block_row,
        arg.m_dim,
        1,
        a_aln,
    );
    stage_32x64(
        b,
        sb,
        sb_base,
        0,
        arg.n_dim,
        k_start + 32,
        k_end,
        block_col,
        arg.n_dim,
        1,
        b_aln,
    );
    let mut f1 = ptx::cp_async_commit();
    let (mut k0, mut s0, mut s1, mut s2) = (k_start, 0u32, 1u32, 2u32);
    while k0 + 64 < k_end {
        f0.wait_group::<1>();
        thread::sync_threads();
        stage_32x64(
            a,
            sa,
            sa_base,
            0,
            arg.m_dim,
            k0 + 64,
            k_end,
            block_row,
            arg.m_dim,
            s2,
            a_aln,
        );
        stage_32x64(
            b,
            sb,
            sb_base,
            0,
            arg.n_dim,
            k0 + 64,
            k_end,
            block_col,
            arg.n_dim,
            s2,
            b_aln,
        );
        let f2 = ptx::cp_async_commit();
        acc = mma_tn_k32::<BF16>(
            acc,
            sa_base + s0 * STAGE_COL * 2,
            sb_base + s0 * STAGE_COL * 2,
            warp,
            lane,
        );
        (f0, f1) = (f1, f2);
        (s0, s1, s2) = (s1, s2, s0);
        k0 += 32;
    }
    f0.wait_group::<1>();
    thread::sync_threads();
    acc = mma_tn_k32::<BF16>(
        acc,
        sa_base + s0 * STAGE_COL * 2,
        sb_base + s0 * STAGE_COL * 2,
        warp,
        lane,
    );
    f1.wait_all();
    thread::sync_threads();
    mma_tn_k32::<BF16>(
        acc,
        sa_base + s1 * STAGE_COL * 2,
        sb_base + s1 * STAGE_COL * 2,
        warp,
        lane,
    )
}

/// `C_f32[M, N] (+)= scale * A^T[M, T] @ B[T, N]` where `A` is `[T, M]` and `B`
/// is `[T, N]`. Writes into `C` at column offset `arg.offset` with row stride
/// `out_stride = aux ? aux : N`. 3-stage single-barrier `64x64x32` (`27 KB`
/// SMEM, `0 B` spill).
#[inline(always)]
pub(crate) fn gemm_tn<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    c: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 6912, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 6912, 16> = SharedArray::UNINIT;
    let (m_tiles, n_tiles, gid, tid) = (
        arg.m_dim.div_ceil(64),
        arg.n_dim.div_ceil(64),
        thread::blockIdx_x(),
        thread::threadIdx_x(),
    );
    let (block_row, block_col) = if BF16 {
        ((gid % m_tiles) * 64, (gid / m_tiles) * 64)
    } else {
        ((gid / n_tiles) * 64, (gid % n_tiles) * 64)
    };
    let (warp, lane) = (tid >> 5, tid & 31);
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    let smem = unsafe {
        (
            sa,
            sb,
            ptx::shared_addr(sa as *const u8),
            ptx::shared_addr(sb as *const u8),
        )
    };
    let acc = unsafe {
        tn_loop::<BF16>(
            a,
            b,
            smem,
            (block_row, block_col),
            (0, arg.rows),
            arg,
            warp,
            lane,
        )
    };
    let out_stride = if arg.aux != 0 { arg.aux } else { arg.n_dim };
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            c.as_mut_ptr(),
            u64::from(arg.offset),
            out_stride,
            arg.m_dim,
            arg.n_dim,
            row0,
            col0,
            acc,
            arg.scale,
            arg.accum != 0,
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tn128_loop<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    smem: (*mut u16, *mut u16, u32, u32),
    tile: (u32, u32),
    arg: GemmArg,
    warp: u32,
    lane: u32,
) -> ([MmaTile; 4], [MmaTile; 4]) {
    let (sa, sb, sa_base, sb_base) = smem;
    let (block_row, block_col) = tile;
    let a_aln = ((a.as_ptr() as usize) & 15) == 0 && (arg.m_dim & 7) == 0;
    let b_aln = ((b.as_ptr() as usize) & 15) == 0 && (arg.n_dim & 7) == 0;
    let mut lo = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    let mut hi = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    if arg.rows == 0 {
        return (lo, hi);
    }
    stage_32x64(
        a, sa, sa_base, 0, arg.m_dim, 0, arg.rows, block_row, arg.m_dim, 0, a_aln,
    );
    stage_32x64(
        a,
        sa,
        sa_base,
        0,
        arg.m_dim,
        0,
        arg.rows,
        block_row + 64,
        arg.m_dim,
        1,
        a_aln,
    );
    stage_32x64(
        b, sb, sb_base, 0, arg.n_dim, 0, arg.rows, block_col, arg.n_dim, 0, b_aln,
    );
    let mut f0 = ptx::cp_async_commit();
    if arg.rows <= 32 {
        f0.wait_all();
        thread::sync_threads();
        return tn_pair::<BF16>(
            lo,
            hi,
            sa_base,
            sa_base + STAGE_COL * 2,
            sb_base,
            warp,
            lane,
        );
    }
    stage_32x64(
        a, sa, sa_base, 0, arg.m_dim, 32, arg.rows, block_row, arg.m_dim, 2, a_aln,
    );
    stage_32x64(
        a,
        sa,
        sa_base,
        0,
        arg.m_dim,
        32,
        arg.rows,
        block_row + 64,
        arg.m_dim,
        3,
        a_aln,
    );
    stage_32x64(
        b, sb, sb_base, 0, arg.n_dim, 32, arg.rows, block_col, arg.n_dim, 1, b_aln,
    );
    let mut f1 = ptx::cp_async_commit();
    let (mut k0, mut s0, mut s1, mut s2) = (0u32, 0u32, 1u32, 2u32);
    while k0 + 64 < arg.rows {
        f0.wait_group::<1>();
        thread::sync_threads();
        stage_32x64(
            a,
            sa,
            sa_base,
            0,
            arg.m_dim,
            k0 + 64,
            arg.rows,
            block_row,
            arg.m_dim,
            s2 * 2,
            a_aln,
        );
        stage_32x64(
            a,
            sa,
            sa_base,
            0,
            arg.m_dim,
            k0 + 64,
            arg.rows,
            block_row + 64,
            arg.m_dim,
            s2 * 2 + 1,
            a_aln,
        );
        stage_32x64(
            b,
            sb,
            sb_base,
            0,
            arg.n_dim,
            k0 + 64,
            arg.rows,
            block_col,
            arg.n_dim,
            s2,
            b_aln,
        );
        let f2 = ptx::cp_async_commit();
        (lo, hi) = tn_pair::<BF16>(
            lo,
            hi,
            sa_base + (s0 * 2) * STAGE_COL * 2,
            sa_base + (s0 * 2 + 1) * STAGE_COL * 2,
            sb_base + s0 * STAGE_COL * 2,
            warp,
            lane,
        );
        (f0, f1) = (f1, f2);
        (s0, s1, s2) = (s1, s2, s0);
        k0 += 32;
    }
    f0.wait_group::<1>();
    thread::sync_threads();
    (lo, hi) = tn_pair::<BF16>(
        lo,
        hi,
        sa_base + (s0 * 2) * STAGE_COL * 2,
        sa_base + (s0 * 2 + 1) * STAGE_COL * 2,
        sb_base + s0 * STAGE_COL * 2,
        warp,
        lane,
    );
    f1.wait_all();
    thread::sync_threads();
    tn_pair::<BF16>(
        lo,
        hi,
        sa_base + (s1 * 2) * STAGE_COL * 2,
        sa_base + (s1 * 2 + 1) * STAGE_COL * 2,
        sb_base + s1 * STAGE_COL * 2,
        warp,
        lane,
    )
}

/// 3-stage single-barrier `128x64x32` shared-B BF16 TN GEMM (`40.5 KB` SMEM, `0
/// B` spill). Launch: `ceil(M/128) * ceil(N/64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn tn_128x64<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    c: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 13824, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 6912, 16> = SharedArray::UNINIT;
    let (m_tiles, gid, tid) = (
        arg.m_dim.div_ceil(128),
        thread::blockIdx_x(),
        thread::threadIdx_x(),
    );
    let (block_row, block_col) = ((gid % m_tiles) * 128, (gid / m_tiles) * 64);
    let (warp, lane) = (tid >> 5, tid & 31);
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    let smem = unsafe {
        (
            sa,
            sb,
            ptx::shared_addr(sa as *const u8),
            ptx::shared_addr(sb as *const u8),
        )
    };
    let (lo, hi) =
        unsafe { tn128_loop::<BF16>(a, b, smem, (block_row, block_col), arg, warp, lane) };
    let out_stride = if arg.aux != 0 { arg.aux } else { arg.n_dim };
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            c.as_mut_ptr(),
            u64::from(arg.offset),
            out_stride,
            arg.m_dim,
            arg.n_dim,
            row0,
            col0,
            lo,
            arg.scale,
            arg.accum != 0,
        );
        store_quad(
            c.as_mut_ptr(),
            u64::from(arg.offset),
            out_stride,
            arg.m_dim,
            arg.n_dim,
            row0 + 64,
            col0,
            hi,
            arg.scale,
            arg.accum != 0,
        );
    }
}

/// Deterministic Split-K FP16 `A^T[M, T] @ B[T, N]` writing unscaled partials
/// `[split_k, M, N]`. Launch: `ceil(M/64) * ceil(N/64) * split_k` blocks of 256
/// threads (`split_k = arg.k_dim`).
#[inline(always)]
pub(crate) fn tn_splitk(a: &[u16], b: &[u16], partials: &mut DisjointSlice<f32>, arg: GemmArg) {
    static mut SA: SharedArray<u16, 6912, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 6912, 16> = SharedArray::UNINIT;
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
    let k_span = (
        (slice * per).min(arg.rows),
        ((slice + 1) * per).min(arg.rows),
    );
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    let smem = unsafe {
        (
            sa,
            sb,
            ptx::shared_addr(sa as *const u8),
            ptx::shared_addr(sb as *const u8),
        )
    };
    let acc =
        unsafe { tn_loop::<false>(a, b, smem, (block_row, block_col), k_span, arg, warp, lane) };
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
        );
    }
}
