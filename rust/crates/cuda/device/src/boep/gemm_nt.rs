//! BO-EP NT (`A @ B^T`) Tensor Core GEMMs (`64x64x32`, `128x64x32`, and
//! deterministic Split-K `64x64` / `128x64`, `0 B` spills).

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::gemm::{STAGE_ROW, mma_nt_k32, nt_pair, stage_64x32, store_quad};
use crate::ptx::{self, MmaTile};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn nt_loop<const BF16: bool>(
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
    let b_stride = if arg.aux != 0 { arg.aux } else { arg.k_dim };
    let a_aln = ((a.as_ptr() as usize) & 15) == 0 && (arg.k_dim & 7) == 0;
    let b_aln = ((b.as_ptr() as usize) & 15) == 0 && (arg.offset & 7) == 0 && (b_stride & 7) == 0;
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    if k_start >= k_end {
        return acc;
    }
    stage_64x32(
        a, sa, sa_base, 0, arg.k_dim, block_row, arg.m_dim, k_start, k_end, 0, a_aln,
    );
    stage_64x32(
        b,
        sb,
        sb_base,
        u64::from(arg.offset),
        b_stride,
        block_col,
        arg.n_dim,
        k_start,
        k_end,
        0,
        b_aln,
    );
    let mut f0 = ptx::cp_async_commit();
    if k_start + 32 >= k_end {
        f0.wait_all();
        thread::sync_threads();
        return mma_nt_k32::<BF16>(acc, sa_base, sb_base, warp, lane);
    }
    stage_64x32(
        a,
        sa,
        sa_base,
        0,
        arg.k_dim,
        block_row,
        arg.m_dim,
        k_start + 32,
        k_end,
        1,
        a_aln,
    );
    stage_64x32(
        b,
        sb,
        sb_base,
        u64::from(arg.offset),
        b_stride,
        block_col,
        arg.n_dim,
        k_start + 32,
        k_end,
        1,
        b_aln,
    );
    let mut f1 = ptx::cp_async_commit();
    let (mut k0, mut s0, mut s1, mut s2) = (k_start, 0u32, 1u32, 2u32);
    while k0 + 64 < k_end {
        f0.wait_group::<1>();
        thread::sync_threads();
        stage_64x32(
            a,
            sa,
            sa_base,
            0,
            arg.k_dim,
            block_row,
            arg.m_dim,
            k0 + 64,
            k_end,
            s2,
            a_aln,
        );
        stage_64x32(
            b,
            sb,
            sb_base,
            u64::from(arg.offset),
            b_stride,
            block_col,
            arg.n_dim,
            k0 + 64,
            k_end,
            s2,
            b_aln,
        );
        let f2 = ptx::cp_async_commit();
        acc = mma_nt_k32::<BF16>(
            acc,
            sa_base + s0 * STAGE_ROW * 2,
            sb_base + s0 * STAGE_ROW * 2,
            warp,
            lane,
        );
        (f0, f1) = (f1, f2);
        (s0, s1, s2) = (s1, s2, s0);
        k0 += 32;
    }
    f0.wait_group::<1>();
    thread::sync_threads();
    acc = mma_nt_k32::<BF16>(
        acc,
        sa_base + s0 * STAGE_ROW * 2,
        sb_base + s0 * STAGE_ROW * 2,
        warp,
        lane,
    );
    f1.wait_all();
    thread::sync_threads();
    mma_nt_k32::<BF16>(
        acc,
        sa_base + s1 * STAGE_ROW * 2,
        sb_base + s1 * STAGE_ROW * 2,
        warp,
        lane,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn nt128_loop<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    smem: (*mut u16, *mut u16, u32, u32),
    tile: (u32, u32),
    k_span: (u32, u32),
    arg: GemmArg,
    warp: u32,
    lane: u32,
) -> ([MmaTile; 4], [MmaTile; 4]) {
    let (sa, sb, sa_base, sb_base) = smem;
    let (block_row, block_col) = tile;
    let (k_start, k_end) = k_span;
    let b_stride = if arg.aux != 0 { arg.aux } else { arg.k_dim };
    let a_aln = ((a.as_ptr() as usize) & 15) == 0 && (arg.k_dim & 7) == 0;
    let b_aln = ((b.as_ptr() as usize) & 15) == 0 && (arg.offset & 7) == 0 && (b_stride & 7) == 0;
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
    if k_start >= k_end {
        return (lo, hi);
    }
    stage_64x32(
        a, sa, sa_base, 0, arg.k_dim, block_row, arg.m_dim, k_start, k_end, 0, a_aln,
    );
    stage_64x32(
        a,
        sa,
        sa_base,
        0,
        arg.k_dim,
        block_row + 64,
        arg.m_dim,
        k_start,
        k_end,
        1,
        a_aln,
    );
    stage_64x32(
        b,
        sb,
        sb_base,
        u64::from(arg.offset),
        b_stride,
        block_col,
        arg.n_dim,
        k_start,
        k_end,
        0,
        b_aln,
    );
    let mut f0 = ptx::cp_async_commit();
    if k_start + 32 >= k_end {
        f0.wait_all();
        thread::sync_threads();
        return nt_pair::<BF16>(
            lo,
            hi,
            sa_base,
            sa_base + STAGE_ROW * 2,
            sb_base,
            warp,
            lane,
        );
    }
    stage_64x32(
        a,
        sa,
        sa_base,
        0,
        arg.k_dim,
        block_row,
        arg.m_dim,
        k_start + 32,
        k_end,
        2,
        a_aln,
    );
    stage_64x32(
        a,
        sa,
        sa_base,
        0,
        arg.k_dim,
        block_row + 64,
        arg.m_dim,
        k_start + 32,
        k_end,
        3,
        a_aln,
    );
    stage_64x32(
        b,
        sb,
        sb_base,
        u64::from(arg.offset),
        b_stride,
        block_col,
        arg.n_dim,
        k_start + 32,
        k_end,
        1,
        b_aln,
    );
    let mut f1 = ptx::cp_async_commit();
    let (mut k0, mut s0, mut s1, mut s2) = (k_start, 0u32, 1u32, 2u32);
    while k0 + 64 < k_end {
        f0.wait_group::<1>();
        thread::sync_threads();
        stage_64x32(
            a,
            sa,
            sa_base,
            0,
            arg.k_dim,
            block_row,
            arg.m_dim,
            k0 + 64,
            k_end,
            s2 * 2,
            a_aln,
        );
        stage_64x32(
            a,
            sa,
            sa_base,
            0,
            arg.k_dim,
            block_row + 64,
            arg.m_dim,
            k0 + 64,
            k_end,
            s2 * 2 + 1,
            a_aln,
        );
        stage_64x32(
            b,
            sb,
            sb_base,
            u64::from(arg.offset),
            b_stride,
            block_col,
            arg.n_dim,
            k0 + 64,
            k_end,
            s2,
            b_aln,
        );
        let f2 = ptx::cp_async_commit();
        (lo, hi) = nt_pair::<BF16>(
            lo,
            hi,
            sa_base + (s0 * 2) * STAGE_ROW * 2,
            sa_base + (s0 * 2 + 1) * STAGE_ROW * 2,
            sb_base + s0 * STAGE_ROW * 2,
            warp,
            lane,
        );
        (f0, f1) = (f1, f2);
        (s0, s1, s2) = (s1, s2, s0);
        k0 += 32;
    }
    f0.wait_group::<1>();
    thread::sync_threads();
    (lo, hi) = nt_pair::<BF16>(
        lo,
        hi,
        sa_base + (s0 * 2) * STAGE_ROW * 2,
        sa_base + (s0 * 2 + 1) * STAGE_ROW * 2,
        sb_base + s0 * STAGE_ROW * 2,
        warp,
        lane,
    );
    f1.wait_all();
    thread::sync_threads();
    nt_pair::<BF16>(
        lo,
        hi,
        sa_base + (s1 * 2) * STAGE_ROW * 2,
        sa_base + (s1 * 2 + 1) * STAGE_ROW * 2,
        sb_base + s1 * STAGE_ROW * 2,
        warp,
        lane,
    )
}

/// 3-stage single-barrier `64x64x32` NT GEMM (`30 KB` SMEM, `0 B` spill).
#[inline(always)]
pub(crate) fn run_gemm_nt<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    c: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 7680, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 7680, 16> = SharedArray::UNINIT;
    let (n_tiles, gid, tid) = (
        arg.n_dim.div_ceil(64),
        thread::blockIdx_x(),
        thread::threadIdx_x(),
    );
    let (block_col, block_row, warp, lane) = (
        (gid % n_tiles) * 64,
        (gid / n_tiles) * 64,
        tid >> 5,
        tid & 31,
    );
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
        nt_loop::<BF16>(
            a,
            b,
            smem,
            (block_row, block_col),
            (0, arg.k_dim),
            arg,
            warp,
            lane,
        )
    };
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            c.as_mut_ptr(),
            0,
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

/// 3-stage single-barrier `128x64x32` shared-B NT GEMM (`45 KB` SMEM, `0 B`
/// spill).
#[inline(always)]
pub(crate) fn nt_128x64<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    c: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 15360, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 7680, 16> = SharedArray::UNINIT;
    let (n_tiles, gid, tid) = (
        arg.n_dim.div_ceil(64),
        thread::blockIdx_x(),
        thread::threadIdx_x(),
    );
    let (block_col, block_row, warp, lane) = (
        (gid % n_tiles) * 64,
        (gid / n_tiles) * 128,
        tid >> 5,
        tid & 31,
    );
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
    let (lo, hi) = unsafe {
        nt128_loop::<BF16>(
            a,
            b,
            smem,
            (block_row, block_col),
            (0, arg.k_dim),
            arg,
            warp,
            lane,
        )
    };
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            c.as_mut_ptr(),
            0,
            arg.n_dim,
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
            0,
            arg.n_dim,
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

/// Deterministic Split-K `64x64x32` NT GEMM (`split_k = arg.rows`).
#[inline(always)]
pub(crate) fn nt_splitk<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    partials: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 7680, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 7680, 16> = SharedArray::UNINIT;
    let split_k = arg.rows.max(1);
    let n_tiles = arg.n_dim.div_ceil(64);
    let mn_tiles = arg.m_dim.div_ceil(64) * n_tiles;
    let gid = thread::blockIdx_x();
    let slice = gid / mn_tiles;
    if slice >= split_k {
        return;
    }
    let tile = gid % mn_tiles;
    let (block_col, block_row) = ((tile % n_tiles) * 64, (tile / n_tiles) * 64);
    let per = arg.k_dim.div_ceil(32).div_ceil(split_k) * 32;
    let k_span = (
        (slice * per).min(arg.k_dim),
        ((slice + 1) * per).min(arg.k_dim),
    );
    let (warp, lane) = (thread::threadIdx_x() >> 5, thread::threadIdx_x() & 31);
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
        unsafe { nt_loop::<BF16>(a, b, smem, (block_row, block_col), k_span, arg, warp, lane) };
    let slice_base = u64::from(slice) * u64::from(arg.m_dim) * u64::from(arg.n_dim);
    let (row0, col0) = (
        block_row + (warp >> 1) * 16 + (lane >> 2),
        block_col + (warp & 1) * 32 + ((lane & 3) << 1),
    );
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

/// Deterministic Split-K `128x64x32` shared-B NT GEMM (`split_k = arg.rows`,
/// `2x` B reuse).
#[inline(always)]
pub(crate) fn nt_splitk128<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    partials: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 15360, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 7680, 16> = SharedArray::UNINIT;
    let split_k = arg.rows.max(1);
    let n_tiles = arg.n_dim.div_ceil(64);
    let mn_tiles = arg.m_dim.div_ceil(128) * n_tiles;
    let gid = thread::blockIdx_x();
    let slice = gid / mn_tiles;
    if slice >= split_k {
        return;
    }
    let tile = gid % mn_tiles;
    let (block_col, block_row) = ((tile % n_tiles) * 64, (tile / n_tiles) * 128);
    let per = arg.k_dim.div_ceil(32).div_ceil(split_k) * 32;
    let k_span = (
        (slice * per).min(arg.k_dim),
        ((slice + 1) * per).min(arg.k_dim),
    );
    let (warp, lane) = (thread::threadIdx_x() >> 5, thread::threadIdx_x() & 31);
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
        unsafe { nt128_loop::<BF16>(a, b, smem, (block_row, block_col), k_span, arg, warp, lane) };
    let slice_base = u64::from(slice) * u64::from(arg.m_dim) * u64::from(arg.n_dim);
    let (row0, col0) = (
        block_row + (warp >> 1) * 16 + (lane >> 2),
        block_col + (warp & 1) * 32 + ((lane & 3) << 1),
    );
    unsafe {
        store_quad(
            partials.as_mut_ptr(),
            slice_base,
            arg.n_dim,
            arg.m_dim,
            arg.n_dim,
            row0,
            col0,
            lo,
            1.0,
            false,
        );
        store_quad(
            partials.as_mut_ptr(),
            slice_base,
            arg.n_dim,
            arg.m_dim,
            arg.n_dim,
            row0 + 64,
            col0,
            hi,
            1.0,
            false,
        );
    }
}
