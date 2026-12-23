//! Wide `128x64x32` fused Flash-Readout logits + exact FP32 log1p-tail LSE
//! (`sm_80`, 3-stage single-barrier, shared-B pair MMA, dual-tile `SA`-staged
//! coalesced `128-bit` logit stores, branchless max-first LSE, `0 B` spills).

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::gemm::{nn_pair, stage_32x64, stage_64x32};
use super::readout_gemm::{
    E_TILE, RowStat, STAGE_COL, STAGE_ROW, flush_tile, stage_tile, swizzle_bm, write_partial,
};
use crate::ptx::{self, MmaTile};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn mma_pair(
    x_ro: &[u16],
    ro_w: &[u16],
    sa: *mut u16,
    sb: *mut u16,
    sa_base: u32,
    sb_base: u32,
    block_row: u32,
    block_col: u32,
    arg: GemmArg,
    aligned: (bool, bool),
    warp: u32,
    lane: u32,
) -> ([MmaTile; 4], [MmaTile; 4]) {
    let stride = if arg.aux != 0 { arg.aux } else { arg.n_dim };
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
    stage_64x32(
        x_ro, sa, sa_base, 0, arg.k_dim, block_row, arg.m_dim, 0, arg.k_dim, 0, aligned.0,
    );
    stage_64x32(
        x_ro,
        sa,
        sa_base,
        0,
        arg.k_dim,
        block_row + 64,
        arg.m_dim,
        0,
        arg.k_dim,
        1,
        aligned.0,
    );
    stage_32x64(
        ro_w,
        sb,
        sb_base,
        u64::from(arg.offset),
        stride,
        0,
        arg.k_dim,
        block_col,
        arg.n_dim,
        0,
        aligned.1,
    );
    let mut f0 = ptx::cp_async_commit();
    if arg.k_dim <= 32 {
        f0.wait_all();
        thread::sync_threads();
        (lo, hi) = nn_pair::<false>(
            lo,
            hi,
            sa_base,
            sa_base + STAGE_ROW * 2,
            sb_base,
            warp,
            lane,
        );
        thread::sync_threads();
        return (lo, hi);
    }
    stage_64x32(
        x_ro, sa, sa_base, 0, arg.k_dim, block_row, arg.m_dim, 32, arg.k_dim, 2, aligned.0,
    );
    stage_64x32(
        x_ro,
        sa,
        sa_base,
        0,
        arg.k_dim,
        block_row + 64,
        arg.m_dim,
        32,
        arg.k_dim,
        3,
        aligned.0,
    );
    stage_32x64(
        ro_w,
        sb,
        sb_base,
        u64::from(arg.offset),
        stride,
        32,
        arg.k_dim,
        block_col,
        arg.n_dim,
        1,
        aligned.1,
    );
    let mut f1 = ptx::cp_async_commit();
    let (mut k0, mut s0, mut s1, mut s2) = (0u32, 0u32, 1u32, 2u32);
    while k0 + 64 < arg.k_dim {
        f0.wait_group::<1>();
        thread::sync_threads();
        stage_64x32(
            x_ro,
            sa,
            sa_base,
            0,
            arg.k_dim,
            block_row,
            arg.m_dim,
            k0 + 64,
            arg.k_dim,
            s2 * 2,
            aligned.0,
        );
        stage_64x32(
            x_ro,
            sa,
            sa_base,
            0,
            arg.k_dim,
            block_row + 64,
            arg.m_dim,
            k0 + 64,
            arg.k_dim,
            s2 * 2 + 1,
            aligned.0,
        );
        stage_32x64(
            ro_w,
            sb,
            sb_base,
            u64::from(arg.offset),
            stride,
            k0 + 64,
            arg.k_dim,
            block_col,
            arg.n_dim,
            s2,
            aligned.1,
        );
        let f2 = ptx::cp_async_commit();
        (lo, hi) = nn_pair::<false>(
            lo,
            hi,
            sa_base + (s0 * 2) * STAGE_ROW * 2,
            sa_base + (s0 * 2 + 1) * STAGE_ROW * 2,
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
    (lo, hi) = nn_pair::<false>(
        lo,
        hi,
        sa_base + (s0 * 2) * STAGE_ROW * 2,
        sa_base + (s0 * 2 + 1) * STAGE_ROW * 2,
        sb_base + s0 * STAGE_COL * 2,
        warp,
        lane,
    );
    f1.wait_all();
    thread::sync_threads();
    (lo, hi) = nn_pair::<false>(
        lo,
        hi,
        sa_base + (s1 * 2) * STAGE_ROW * 2,
        sa_base + (s1 * 2 + 1) * STAGE_ROW * 2,
        sb_base + s1 * STAGE_COL * 2,
        warp,
        lane,
    );
    thread::sync_threads();
    (lo, hi)
}

/// 3-stage single-barrier `128x64x32` fused logits + exact LSE (`45 KB` SMEM,
/// dual-tile `SA` epilogue: 2 barriers/blk, coalesced `128-bit` stores, `0 B`
/// spill).
#[inline(always)]
pub(crate) fn ro_logits128(
    x_ro: &[u16],
    ro_w: &[u16],
    labels: &[u32],
    partials: &mut DisjointSlice<f32>,
    logits_out: &mut DisjointSlice<u16>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 15360, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 6912, 16> = SharedArray::UNINIT;
    let (n_blocks, tile_x, block_row) =
        swizzle_bm(thread::blockIdx_x(), arg.m_dim, arg.n_dim, arg.rows, 128);
    let stride = if arg.aux != 0 { arg.aux } else { arg.n_dim };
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
    let aligned = (
        ((x_ro.as_ptr() as usize) & 15) == 0 && (arg.k_dim & 7) == 0,
        ((ro_w.as_ptr() as usize) & 15) == 0 && (arg.offset & 7) == 0 && (stride & 7) == 0,
    );
    let (mut s_lo, mut s_hi) = (RowStat::empty(), RowStat::empty());
    let mut blk = 0u32;
    while blk < 8 {
        let block_col = tile_x * 512 + blk * 64;
        if block_col >= arg.n_dim {
            break;
        }
        let (lo, hi) = unsafe {
            mma_pair(
                x_ro, ro_w, sa, sb, sa_base, sb_base, block_row, block_col, arg, aligned, warp,
                lane,
            )
        };
        unsafe {
            let sa_hi = sa.add(E_TILE);
            stage_tile(lo, sa, warp, lane);
            stage_tile(hi, sa_hi, warp, lane);
            thread::sync_threads();
            s_lo = flush_tile(
                sa,
                logits_out.as_mut_ptr(),
                labels,
                block_row,
                block_col,
                arg.m_dim,
                (arg.n_dim, stride),
                tid,
                s_lo,
            );
            s_hi = flush_tile(
                sa_hi,
                logits_out.as_mut_ptr(),
                labels,
                block_row + 64,
                block_col,
                arg.m_dim,
                (arg.n_dim, stride),
                tid,
                s_hi,
            );
            thread::sync_threads();
        }
        blk += 1;
    }
    if (tid & 3) == 0 {
        let r_loc = tid >> 2;
        unsafe {
            write_partial(
                partials,
                s_lo,
                block_row + r_loc,
                arg.m_dim,
                tile_x,
                n_blocks,
            );
            write_partial(
                partials,
                s_hi,
                block_row + 64 + r_loc,
                arg.m_dim,
                tile_x,
                n_blocks,
            );
        }
    }
}
