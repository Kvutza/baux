//! BO-EP Tensor Core GEMMs (`sm_80` `cp.async` + `ldmatrix` + `mma.sync`).
//!
//! Covers `NN` (`A @ B`), `NT` (`A @ B^T`), and `TN` (`A^T @ B`) in native
//! FP16/BF16 (`64x64x32`, 8 warps = 256 threads) plus TF32 `cross_hf`
//! (`A_f16^T @ B_f32`) with strict linear-modal `InFlight` / `MmaTile`
//! ownership and zero register spills.

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use crate::ptx::{self, MmaTile};

pub(super) const S_ROW: u32 = 40; // 32 + 8 u16 -> 80 B (16 B aligned, 0 bank conflicts)
pub(super) const S_COL: u32 = 72; // 64 + 8 u16 -> 144 B (16 B aligned, 0 bank conflicts)
pub(super) const STAGE_ROW: u32 = 64 * S_ROW; // 2560 u16
pub(super) const STAGE_COL: u32 = 32 * S_COL; // 2304 u16

#[inline(always)]
unsafe fn mma16<const BF16: bool>(acc: MmaTile, a: [u32; 4], b: [u32; 2]) -> MmaTile {
    if BF16 {
        acc.mma_bf16(a, b)
    } else {
        acc.mma_f16(a, b)
    }
}

#[inline(always)]
unsafe fn load8_u16(
    src: &[u16],
    dst: *mut u16,
    base: u64,
    stride: u32,
    row: u32,
    max_rows: u32,
    col0: u32,
    max_cols: u32,
) {
    let mut j = 0u32;
    while j < 8 {
        let c = col0 + j;
        let val = if row < max_rows && c < max_cols {
            src[(base + u64::from(row) * u64::from(stride) + u64::from(c)) as usize]
        } else {
            0
        };
        dst.add(j as usize).write(val);
        j += 1;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn stage_64x32(
    src: &[u16],
    smem: *mut u16,
    smem_base: u32,
    base: u64,
    stride: u32,
    row0: u32,
    max_rows: u32,
    col0: u32,
    max_cols: u32,
    stage: u32,
    aligned: bool,
) {
    let tid = thread::threadIdx_x();
    let lr = tid >> 2;
    let lc = (tid & 3) << 3;
    let r = row0 + lr;
    let c = col0 + lc;
    let idx = stage * STAGE_ROW + lr * S_ROW + lc;
    if aligned && r < max_rows && c < max_cols && max_cols - c >= 8 {
        let off = base + u64::from(r) * u64::from(stride) + u64::from(c);
        ptx::cp_async_cg_16(
            smem_base + idx * 2,
            src.as_ptr().add(off as usize) as *const u8,
        );
    } else {
        load8_u16(
            src,
            smem.add(idx as usize),
            base,
            stride,
            r,
            max_rows,
            c,
            max_cols,
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn stage_32x64(
    src: &[u16],
    smem: *mut u16,
    smem_base: u32,
    base: u64,
    stride: u32,
    row0: u32,
    max_rows: u32,
    col0: u32,
    max_cols: u32,
    stage: u32,
    aligned: bool,
) {
    let tid = thread::threadIdx_x();
    let lr = tid >> 3;
    let lc = (tid & 7) << 3;
    let r = row0 + lr;
    let c = col0 + lc;
    let idx = stage * STAGE_COL + lr * S_COL + lc;
    if aligned && r < max_rows && c < max_cols && max_cols - c >= 8 {
        let off = base + u64::from(r) * u64::from(stride) + u64::from(c);
        ptx::cp_async_cg_16(
            smem_base + idx * 2,
            src.as_ptr().add(off as usize) as *const u8,
        );
    } else {
        load8_u16(
            src,
            smem.add(idx as usize),
            base,
            stride,
            r,
            max_rows,
            c,
            max_cols,
        );
    }
}

#[inline(always)]
pub(super) unsafe fn mma_nn_k32<const BF16: bool>(
    mut acc: [MmaTile; 4],
    sa_stage: u32,
    sb_stage: u32,
    warp: u32,
    lane: u32,
) -> [MmaTile; 4] {
    let (wm, wn) = (warp >> 1, warp & 1);
    let (a_row, bn0) = (wm * 16 + (lane & 15), wn * 32 + ((lane >> 4) << 3));
    let mut kk = 0u32;
    while kk < 32 {
        let a = ptx::ldmatrix_x4(sa_stage + (a_row * S_ROW + kk + ((lane >> 4) << 3)) * 2);
        let bk = kk + (lane & 15);
        let b01 = ptx::ldmatrix_x4_trans(sb_stage + (bk * S_COL + bn0) * 2);
        let b23 = ptx::ldmatrix_x4_trans(sb_stage + (bk * S_COL + bn0 + 16) * 2);
        let [c0, c1, c2, c3] = acc;
        acc = [
            mma16::<BF16>(c0, a, [b01[0], b01[1]]),
            mma16::<BF16>(c1, a, [b01[2], b01[3]]),
            mma16::<BF16>(c2, a, [b23[0], b23[1]]),
            mma16::<BF16>(c3, a, [b23[2], b23[3]]),
        ];
        kk += 16;
    }
    acc
}

#[inline(always)]
pub(super) unsafe fn mma_nt_k32<const BF16: bool>(
    mut acc: [MmaTile; 4],
    sa_stage: u32,
    sb_stage: u32,
    warp: u32,
    lane: u32,
) -> [MmaTile; 4] {
    let (wm, wn) = (warp >> 1, warp & 1);
    let (a_row, bn0) = (
        wm * 16 + (lane & 15),
        wn * 32 + ((lane >> 4) << 3) + (lane & 7),
    );
    let mut kk = 0u32;
    while kk < 32 {
        let a = ptx::ldmatrix_x4(sa_stage + (a_row * S_ROW + kk + ((lane >> 4) << 3)) * 2);
        let bk = kk + (((lane >> 3) & 1) << 3);
        let b01 = ptx::ldmatrix_x4(sb_stage + (bn0 * S_ROW + bk) * 2);
        let b23 = ptx::ldmatrix_x4(sb_stage + ((bn0 + 16) * S_ROW + bk) * 2);
        let [c0, c1, c2, c3] = acc;
        acc = [
            mma16::<BF16>(c0, a, [b01[0], b01[1]]),
            mma16::<BF16>(c1, a, [b01[2], b01[3]]),
            mma16::<BF16>(c2, a, [b23[0], b23[1]]),
            mma16::<BF16>(c3, a, [b23[2], b23[3]]),
        ];
        kk += 16;
    }
    acc
}

#[inline(always)]
pub(super) unsafe fn mma_tn_k32<const BF16: bool>(
    mut acc: [MmaTile; 4],
    sa_stage: u32,
    sb_stage: u32,
    warp: u32,
    lane: u32,
) -> [MmaTile; 4] {
    let (wm, wn) = (warp >> 1, warp & 1);
    let (am, bn0) = (
        wm * 16 + (((lane >> 3) & 1) << 3),
        wn * 32 + ((lane >> 4) << 3),
    );
    let mut kk = 0u32;
    while kk < 32 {
        let a = ptx::ldmatrix_x4_trans(
            sa_stage + ((kk + ((lane >> 4) << 3) + (lane & 7)) * S_COL + am) * 2,
        );
        let bk = kk + (lane & 15);
        let b01 = ptx::ldmatrix_x4_trans(sb_stage + (bk * S_COL + bn0) * 2);
        let b23 = ptx::ldmatrix_x4_trans(sb_stage + (bk * S_COL + bn0 + 16) * 2);
        let [c0, c1, c2, c3] = acc;
        acc = [
            mma16::<BF16>(c0, a, [b01[0], b01[1]]),
            mma16::<BF16>(c1, a, [b01[2], b01[3]]),
            mma16::<BF16>(c2, a, [b23[0], b23[1]]),
            mma16::<BF16>(c3, a, [b23[2], b23[3]]),
        ];
        kk += 16;
    }
    acc
}

#[inline(always)]
pub(super) unsafe fn nn_pair<const BF16: bool>(
    mut lo: [MmaTile; 4],
    mut hi: [MmaTile; 4],
    sa_lo: u32,
    sa_hi: u32,
    sb_stage: u32,
    warp: u32,
    lane: u32,
) -> ([MmaTile; 4], [MmaTile; 4]) {
    let (wm, wn) = (warp >> 1, warp & 1);
    let (a_row, bn0) = (wm * 16 + (lane & 15), wn * 32 + ((lane >> 4) << 3));
    let mut kk = 0u32;
    while kk < 32 {
        let bk = kk + (lane & 15);
        let b01 = ptx::ldmatrix_x4_trans(sb_stage + (bk * S_COL + bn0) * 2);
        let b23 = ptx::ldmatrix_x4_trans(sb_stage + (bk * S_COL + bn0 + 16) * 2);
        let a_off = (a_row * S_ROW + kk + ((lane >> 4) << 3)) * 2;
        let a0 = ptx::ldmatrix_x4(sa_lo + a_off);
        let [c0, c1, c2, c3] = lo;
        lo = [
            mma16::<BF16>(c0, a0, [b01[0], b01[1]]),
            mma16::<BF16>(c1, a0, [b01[2], b01[3]]),
            mma16::<BF16>(c2, a0, [b23[0], b23[1]]),
            mma16::<BF16>(c3, a0, [b23[2], b23[3]]),
        ];
        let a1 = ptx::ldmatrix_x4(sa_hi + a_off);
        let [d0, d1, d2, d3] = hi;
        hi = [
            mma16::<BF16>(d0, a1, [b01[0], b01[1]]),
            mma16::<BF16>(d1, a1, [b01[2], b01[3]]),
            mma16::<BF16>(d2, a1, [b23[0], b23[1]]),
            mma16::<BF16>(d3, a1, [b23[2], b23[3]]),
        ];
        kk += 16;
    }
    (lo, hi)
}

#[inline(always)]
pub(super) unsafe fn nt_pair<const BF16: bool>(
    mut lo: [MmaTile; 4],
    mut hi: [MmaTile; 4],
    sa_lo: u32,
    sa_hi: u32,
    sb_stage: u32,
    warp: u32,
    lane: u32,
) -> ([MmaTile; 4], [MmaTile; 4]) {
    let (wm, wn) = (warp >> 1, warp & 1);
    let (a_row, bn0) = (
        wm * 16 + (lane & 15),
        wn * 32 + ((lane >> 4) << 3) + (lane & 7),
    );
    let mut kk = 0u32;
    while kk < 32 {
        let bk = kk + (((lane >> 3) & 1) << 3);
        let b01 = ptx::ldmatrix_x4(sb_stage + (bn0 * S_ROW + bk) * 2);
        let b23 = ptx::ldmatrix_x4(sb_stage + ((bn0 + 16) * S_ROW + bk) * 2);
        let a_off = (a_row * S_ROW + kk + ((lane >> 4) << 3)) * 2;
        let a0 = ptx::ldmatrix_x4(sa_lo + a_off);
        let [c0, c1, c2, c3] = lo;
        lo = [
            mma16::<BF16>(c0, a0, [b01[0], b01[1]]),
            mma16::<BF16>(c1, a0, [b01[2], b01[3]]),
            mma16::<BF16>(c2, a0, [b23[0], b23[1]]),
            mma16::<BF16>(c3, a0, [b23[2], b23[3]]),
        ];
        let a1 = ptx::ldmatrix_x4(sa_hi + a_off);
        let [d0, d1, d2, d3] = hi;
        hi = [
            mma16::<BF16>(d0, a1, [b01[0], b01[1]]),
            mma16::<BF16>(d1, a1, [b01[2], b01[3]]),
            mma16::<BF16>(d2, a1, [b23[0], b23[1]]),
            mma16::<BF16>(d3, a1, [b23[2], b23[3]]),
        ];
        kk += 16;
    }
    (lo, hi)
}

#[inline(always)]
pub(super) unsafe fn tn_pair<const BF16: bool>(
    mut lo: [MmaTile; 4],
    mut hi: [MmaTile; 4],
    sa_lo: u32,
    sa_hi: u32,
    sb_stage: u32,
    warp: u32,
    lane: u32,
) -> ([MmaTile; 4], [MmaTile; 4]) {
    let (wm, wn) = (warp >> 1, warp & 1);
    let (am, bn0) = (
        wm * 16 + (((lane >> 3) & 1) << 3),
        wn * 32 + ((lane >> 4) << 3),
    );
    let mut kk = 0u32;
    while kk < 32 {
        let bk = kk + (lane & 15);
        let b01 = ptx::ldmatrix_x4_trans(sb_stage + (bk * S_COL + bn0) * 2);
        let b23 = ptx::ldmatrix_x4_trans(sb_stage + (bk * S_COL + bn0 + 16) * 2);
        let a_off = ((kk + ((lane >> 4) << 3) + (lane & 7)) * S_COL + am) * 2;
        let a0 = ptx::ldmatrix_x4_trans(sa_lo + a_off);
        let [c0, c1, c2, c3] = lo;
        lo = [
            mma16::<BF16>(c0, a0, [b01[0], b01[1]]),
            mma16::<BF16>(c1, a0, [b01[2], b01[3]]),
            mma16::<BF16>(c2, a0, [b23[0], b23[1]]),
            mma16::<BF16>(c3, a0, [b23[2], b23[3]]),
        ];
        let a1 = ptx::ldmatrix_x4_trans(sa_hi + a_off);
        let [d0, d1, d2, d3] = hi;
        hi = [
            mma16::<BF16>(d0, a1, [b01[0], b01[1]]),
            mma16::<BF16>(d1, a1, [b01[2], b01[3]]),
            mma16::<BF16>(d2, a1, [b23[0], b23[1]]),
            mma16::<BF16>(d3, a1, [b23[2], b23[3]]),
        ];
        kk += 16;
    }
    (lo, hi)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn write_pair(
    out: *mut f32,
    out_off: u64,
    out_stride: u32,
    rows: u32,
    cols: u32,
    r: u32,
    c: u32,
    v0: f32,
    v1: f32,
    scale: f32,
    accum: bool,
) {
    if r >= rows {
        return;
    }
    let dst = out.add((out_off + u64::from(r) * u64::from(out_stride) + u64::from(c)) as usize);
    if c + 1 < cols && ((dst as usize) & 7) == 0 {
        let (o0, o1) = if accum {
            let cur = dst.cast::<u64>().read();
            let c0 = f32::from_bits(cur as u32);
            let c1 = f32::from_bits((cur >> 32) as u32);
            (scale.mul_add(v0, c0), scale.mul_add(v1, c1))
        } else {
            (scale * v0, scale * v1)
        };
        dst.cast::<u64>()
            .write(u64::from(o0.to_bits()) | (u64::from(o1.to_bits()) << 32));
        return;
    }
    if c < cols {
        dst.write(if accum {
            scale.mul_add(v0, dst.read())
        } else {
            scale * v0
        });
    }
    if c + 1 < cols {
        let p1 = dst.add(1);
        p1.write(if accum {
            scale.mul_add(v1, p1.read())
        } else {
            scale * v1
        });
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_one_tile(
    out: *mut f32,
    out_off: u64,
    out_stride: u32,
    rows: u32,
    cols: u32,
    row0: u32,
    c_base: u32,
    tile: MmaTile,
    scale: f32,
    accum: bool,
) {
    let [v00, v01, v10, v11] = tile.into_regs();
    write_pair(
        out, out_off, out_stride, rows, cols, row0, c_base, v00, v01, scale, accum,
    );
    write_pair(
        out,
        out_off,
        out_stride,
        rows,
        cols,
        row0 + 8,
        c_base,
        v10,
        v11,
        scale,
        accum,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn store_quad(
    out: *mut f32,
    out_off: u64,
    out_stride: u32,
    rows: u32,
    cols: u32,
    row0: u32,
    col0: u32,
    acc: [MmaTile; 4],
    scale: f32,
    accum: bool,
) {
    let [t0, t1, t2, t3] = acc;
    store_one_tile(
        out, out_off, out_stride, rows, cols, row0, col0, t0, scale, accum,
    );
    store_one_tile(
        out,
        out_off,
        out_stride,
        rows,
        cols,
        row0,
        col0 + 8,
        t1,
        scale,
        accum,
    );
    store_one_tile(
        out,
        out_off,
        out_stride,
        rows,
        cols,
        row0,
        col0 + 16,
        t2,
        scale,
        accum,
    );
    store_one_tile(
        out,
        out_off,
        out_stride,
        rows,
        cols,
        row0,
        col0 + 24,
        t3,
        scale,
        accum,
    );
}

/// `C_f32[M, N] (+)= scale * A[M, K] @ B[K, N]` (`B` starts at `arg.offset`,
/// stride `arg.n_dim`). 3-stage single-barrier `64x64x32` `cp.async` pipeline
/// (`28.5 KB` SMEM, `0 B` spill).
#[inline(always)]
pub(crate) fn run_gemm_nn<const BF16: bool>(
    a: &[u16],
    b: &[u16],
    c: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut SA: SharedArray<u16, 7680, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 6912, 16> = SharedArray::UNINIT;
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
    let (sa_base, sb_base) = unsafe {
        (
            ptx::shared_addr(sa as *const u8),
            ptx::shared_addr(sb as *const u8),
        )
    };
    let b_stride = if arg.aux != 0 { arg.aux } else { arg.n_dim };
    let (a_aln, b_aln) = (
        ((a.as_ptr() as usize) & 15) == 0 && (arg.k_dim & 7) == 0,
        ((b.as_ptr() as usize) & 15) == 0 && (arg.offset & 7) == 0 && (b_stride & 7) == 0,
    );
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    if arg.k_dim > 0 {
        unsafe {
            stage_64x32(
                a, sa, sa_base, 0, arg.k_dim, block_row, arg.m_dim, 0, arg.k_dim, 0, a_aln,
            );
            stage_32x64(
                b,
                sb,
                sb_base,
                u64::from(arg.offset),
                b_stride,
                0,
                arg.k_dim,
                block_col,
                arg.n_dim,
                0,
                b_aln,
            );
            let mut f0 = ptx::cp_async_commit();
            if arg.k_dim <= 32 {
                f0.wait_all();
                thread::sync_threads();
                acc = mma_nn_k32::<BF16>(acc, sa_base, sb_base, warp, lane);
            } else {
                stage_64x32(
                    a, sa, sa_base, 0, arg.k_dim, block_row, arg.m_dim, 32, arg.k_dim, 1, a_aln,
                );
                stage_32x64(
                    b,
                    sb,
                    sb_base,
                    u64::from(arg.offset),
                    b_stride,
                    32,
                    arg.k_dim,
                    block_col,
                    arg.n_dim,
                    1,
                    b_aln,
                );
                let mut f1 = ptx::cp_async_commit();
                let (mut k0, mut s0, mut s1, mut s2) = (0u32, 0u32, 1u32, 2u32);
                while k0 + 64 < arg.k_dim {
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
                        arg.k_dim,
                        s2,
                        a_aln,
                    );
                    stage_32x64(
                        b,
                        sb,
                        sb_base,
                        u64::from(arg.offset),
                        b_stride,
                        k0 + 64,
                        arg.k_dim,
                        block_col,
                        arg.n_dim,
                        s2,
                        b_aln,
                    );
                    let f2 = ptx::cp_async_commit();
                    acc = mma_nn_k32::<BF16>(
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
                acc = mma_nn_k32::<BF16>(
                    acc,
                    sa_base + s0 * STAGE_ROW * 2,
                    sb_base + s0 * STAGE_COL * 2,
                    warp,
                    lane,
                );
                f1.wait_all();
                thread::sync_threads();
                acc = mma_nn_k32::<BF16>(
                    acc,
                    sa_base + s1 * STAGE_ROW * 2,
                    sb_base + s1 * STAGE_COL * 2,
                    warp,
                    lane,
                );
            }
        }
    }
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
        );
    }
}
