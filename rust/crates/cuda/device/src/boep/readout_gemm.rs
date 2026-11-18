//! Fused Flash-Readout logits + exact FP32 log1p-tail LSE tile pass (`sm_80`).
//!
//! Computes `X_ro_f16[M, 512] @ E_ro_f16[512, V]` ONCE via `64x64x32` FP16
//! Tensor Cores across 8 consecutive 64-col blocks (512 vocab cols/CTA), stages
//! FP16 logits into `SA` for coalesced `128-bit` stores, and fuses branchless
//! max-first `(max, tail, target)` LSE reduction (`28.5 KB` SMEM, `0 B`
//! spills).

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::cast::clamp_f16;
use super::gemm::{mma_nn_k32, stage_32x64, stage_64x32};
use crate::fbt_math::half;
use crate::ptx::{self, MmaTile};

pub(super) const STAGE_ROW: u32 = 64 * 40;
pub(super) const STAGE_COL: u32 = 32 * 72;
pub(super) const E_STRIDE: u32 = 72; // 64 + 8 u16 -> 144 B (16 B aligned, 0 bank conflicts)
pub(super) const E_TILE: usize = 64 * (E_STRIDE as usize);

#[derive(Clone, Copy)]
pub(super) struct RowStat {
    pub(super) max: f32,
    pub(super) tail: f32,
    pub(super) tgt: f32,
}

impl RowStat {
    #[inline(always)]
    pub(super) const fn empty() -> Self {
        Self {
            max: f32::NEG_INFINITY,
            tail: 0.0,
            tgt: 0.0,
        }
    }

    #[inline(always)]
    pub(super) fn merge(a: Self, b: Self) -> Self {
        let tgt = a.tgt + b.tgt;
        if b.max == f32::NEG_INFINITY {
            return Self { tgt, ..a };
        }
        if a.max == f32::NEG_INFINITY {
            return Self { tgt, ..b };
        }
        if b.max > a.max {
            let sc = ptx::exp_approx(a.max - b.max);
            Self {
                max: b.max,
                tail: (1.0 + a.tail).mul_add(sc, b.tail),
                tgt,
            }
        } else {
            let sc = ptx::exp_approx(b.max - a.max);
            Self {
                max: a.max,
                tail: (1.0 + b.tail).mul_add(sc, a.tail),
                tgt,
            }
        }
    }
}

#[inline(always)]
unsafe fn stage_one(tile: MmaTile, buf: *mut u16, lr0: u32, c: u32) {
    let [v00, v01, v10, v11] = tile.into_regs();
    let p0 = u32::from(clamp_f16(v00)) | (u32::from(clamp_f16(v01)) << 16);
    let p1 = u32::from(clamp_f16(v10)) | (u32::from(clamp_f16(v11)) << 16);
    buf.add((lr0 * E_STRIDE + c) as usize)
        .cast::<u32>()
        .write(p0);
    buf.add(((lr0 + 8) * E_STRIDE + c) as usize)
        .cast::<u32>()
        .write(p1);
}

#[inline(always)]
pub(super) unsafe fn stage_tile(acc: [MmaTile; 4], buf: *mut u16, warp: u32, lane: u32) {
    let lr0 = (warp >> 1) * 16 + (lane >> 2);
    let lc0 = (warp & 1) * 32 + ((lane & 3) << 1);
    let [t0, t1, t2, t3] = acc;
    stage_one(t0, buf, lr0, lc0);
    stage_one(t1, buf, lr0, lc0 + 8);
    stage_one(t2, buf, lr0, lc0 + 16);
    stage_one(t3, buf, lr0, lc0 + 24);
}

#[inline(always)]
unsafe fn store_scan(
    buf: *const u16,
    logits_out: *mut u16,
    sm_off: usize,
    dst_off: usize,
    col0: u32,
    cols: u32,
    lbl: u32,
) -> (f32, f32) {
    let (mut loc_max, mut loc_tgt) = (f32::NEG_INFINITY, 0.0f32);
    if col0 + 16 <= cols {
        if ((logits_out as usize) & 15) == 0 && (dst_off & 7) == 0 {
            let w0 = buf.add(sm_off).cast::<u128>().read();
            let w1 = buf.add(sm_off + 8).cast::<u128>().read();
            logits_out.add(dst_off).cast::<u128>().write(w0);
            logits_out.add(dst_off + 8).cast::<u128>().write(w1);
        } else {
            let mut j = 0usize;
            while j < 16 {
                logits_out
                    .add(dst_off + j)
                    .write(buf.add(sm_off + j).read());
                j += 1;
            }
        }
        let mut j = 0u32;
        while j < 16 {
            let p = buf.add(sm_off + j as usize).cast::<u32>().read();
            let (z0, z1) = (half(p as u16), half((p >> 16) as u16));
            loc_max = loc_max.max(z0).max(z1);
            if col0 + j == lbl {
                loc_tgt = z0;
            }
            if col0 + j + 1 == lbl {
                loc_tgt = z1;
            }
            j += 2;
        }
    } else {
        let mut j = 0u32;
        while j < 16 && col0 + j < cols {
            let h = buf.add(sm_off + j as usize).read();
            logits_out.add(dst_off + j as usize).write(h);
            let z = half(h);
            loc_max = loc_max.max(z);
            if col0 + j == lbl {
                loc_tgt = z;
            }
            j += 1;
        }
    }
    (loc_max, loc_tgt)
}

#[inline(always)]
unsafe fn scan_exp(buf: *const u16, sm_off: usize, col0: u32, cols: u32, bmax: f32) -> f32 {
    let mut loc_sum = 0.0f32;
    if col0 + 16 <= cols {
        let mut j = 0usize;
        while j < 16 {
            let p = buf.add(sm_off + j).cast::<u32>().read();
            loc_sum += ptx::exp_approx(half(p as u16) - bmax)
                + ptx::exp_approx(half((p >> 16) as u16) - bmax);
            j += 2;
        }
    } else {
        let mut j = 0u32;
        while j < 16 && col0 + j < cols {
            loc_sum += ptx::exp_approx(half(buf.add(sm_off + j as usize).read()) - bmax);
            j += 1;
        }
    }
    loc_sum
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn flush_tile(
    buf: *const u16,
    logits_out: *mut u16,
    labels: &[u32],
    row_base: u32,
    block_col: u32,
    rows: u32,
    cols_stride: (u32, u32),
    tid: u32,
    stat: RowStat,
) -> RowStat {
    let (cols, stride) = cols_stride;
    let (r_loc, c_loc) = (tid >> 2, (tid & 3) << 4);
    let (row, col0) = (row_base + r_loc, block_col + c_loc);
    let sm_off = (r_loc * E_STRIDE + c_loc) as usize;
    let valid_row = row < rows;
    let (loc_max, loc_tgt) = if valid_row {
        let dst_off = (u64::from(row) * u64::from(stride) + u64::from(col0)) as usize;
        store_scan(
            buf,
            logits_out,
            sm_off,
            dst_off,
            col0,
            cols,
            labels[row as usize],
        )
    } else {
        (f32::NEG_INFINITY, 0.0f32)
    };
    let mut bmax = loc_max.max(warp::shuffle_xor_f32(loc_max, 1));
    bmax = bmax.max(warp::shuffle_xor_f32(bmax, 2));
    let loc_sum = if valid_row && bmax > f32::NEG_INFINITY {
        scan_exp(buf, sm_off, col0, cols, bmax)
    } else {
        0.0f32
    };
    let mut bsum = loc_sum + warp::shuffle_xor_f32(loc_sum, 1);
    bsum += warp::shuffle_xor_f32(bsum, 2);
    let mut btgt = loc_tgt + warp::shuffle_xor_f32(loc_tgt, 1);
    btgt += warp::shuffle_xor_f32(btgt, 2);
    if (tid & 3) == 0 && valid_row && bmax > f32::NEG_INFINITY {
        RowStat::merge(
            stat,
            RowStat {
                max: bmax,
                tail: (bsum - 1.0).max(0.0),
                tgt: btgt,
            },
        )
    } else {
        stat
    }
}

#[inline(always)]
pub(super) unsafe fn write_partial(
    partials: &mut DisjointSlice<f32>,
    stat: RowStat,
    row: u32,
    m_dim: u32,
    tile_x: u32,
    n_blocks: u32,
) {
    if row < m_dim {
        let dst = ((u64::from(row) * u64::from(n_blocks) + u64::from(tile_x)) * 4) as usize;
        let ptr = partials.as_mut_ptr().add(dst);
        ptr.write(stat.max);
        ptr.add(1).write(stat.tail);
        ptr.add(2).write(stat.tgt);
        ptr.add(3).write(0.0);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn block_mma(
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
) -> [MmaTile; 4] {
    let stride = if arg.aux != 0 { arg.aux } else { arg.n_dim };
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    stage_64x32(
        x_ro, sa, sa_base, 0, arg.k_dim, block_row, arg.m_dim, 0, arg.k_dim, 0, aligned.0,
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
        acc = mma_nn_k32::<false>(acc, sa_base, sb_base, warp, lane);
        thread::sync_threads();
        return acc;
    }
    stage_64x32(
        x_ro, sa, sa_base, 0, arg.k_dim, block_row, arg.m_dim, 32, arg.k_dim, 1, aligned.0,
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
            s2,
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
        acc = mma_nn_k32::<false>(
            acc,
            sa_base + s0 * STAGE_ROW * 2,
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
    acc = mma_nn_k32::<false>(
        acc,
        sa_base + s0 * STAGE_ROW * 2,
        sb_base + s0 * STAGE_COL * 2,
        warp,
        lane,
    );
    f1.wait_all();
    thread::sync_threads();
    acc = mma_nn_k32::<false>(
        acc,
        sa_base + s1 * STAGE_ROW * 2,
        sb_base + s1 * STAGE_COL * 2,
        warp,
        lane,
    );
    thread::sync_threads();
    acc
}

#[inline(always)]
pub(super) fn swizzle_bm(
    gid: u32,
    m_dim: u32,
    n_dim: u32,
    group_m: u32,
    bm: u32,
) -> (u32, u32, u32) {
    let m_tiles = m_dim.div_ceil(bm);
    let n_blocks = n_dim.div_ceil(512);
    let grp = if group_m <= 1 {
        1
    } else {
        group_m.min(m_tiles)
    };
    let band_tiles = grp * n_blocks;
    let (band, rem) = (gid / band_tiles, gid % band_tiles);
    let band_m0 = band * grp;
    let band_h = grp.min(m_tiles - band_m0);
    (n_blocks, rem / band_h, (band_m0 + (rem % band_h)) * bm)
}

/// Fused `X_ro[M, 512] @ E_ro[512, V]` -> FP16 `logits_out[M, stride]` + FP32
/// LSE `partials[M, V/512, 4]`. 3-stage single-barrier `64x64x32` with
/// `SA`-staged coalesced `128-bit` stores (`28.5 KB` SMEM, `0 B` spill).
#[inline(always)]
pub(crate) fn run_ro_logits_lse(
    x_ro: &[u16],
    ro_w: &[u16],
    labels: &[u32],
    partials: &mut DisjointSlice<f32>,
    logits_out: &mut DisjointSlice<u16>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 7680, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 6912, 16> = SharedArray::UNINIT;
    let (n_blocks, tile_x, block_row) =
        swizzle_bm(thread::blockIdx_x(), arg.m_dim, arg.n_dim, arg.rows, 64);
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
    let mut s_row = RowStat::empty();
    let mut blk = 0u32;
    while blk < 8 {
        let block_col = tile_x * 512 + blk * 64;
        if block_col >= arg.n_dim {
            break;
        }
        let acc = unsafe {
            block_mma(
                x_ro, ro_w, sa, sb, sa_base, sb_base, block_row, block_col, arg, aligned, warp,
                lane,
            )
        };
        unsafe {
            stage_tile(acc, sa, warp, lane);
            thread::sync_threads();
            s_row = flush_tile(
                sa,
                logits_out.as_mut_ptr(),
                labels,
                block_row,
                block_col,
                arg.m_dim,
                (arg.n_dim, stride),
                tid,
                s_row,
            );
            thread::sync_threads();
        }
        blk += 1;
    }
    if (tid & 3) == 0 {
        unsafe {
            write_partial(
                partials,
                s_row,
                block_row + (tid >> 2),
                arg.m_dim,
                tile_x,
                n_blocks,
            )
        };
    }
}
