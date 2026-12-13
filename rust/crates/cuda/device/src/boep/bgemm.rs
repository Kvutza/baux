//! Batched `sm_80` 2x-TF32 Tensor Core FP32 GEMMs (`64x64x16`, 8 warps = 256
//! threads).
//!
//! Splits each `f32` operand into exact top-10-bit and next-10-bit TF32 halves
//! (`hi = cvt.rna.tf32.f32(v)`, `lo = cvt.rna.tf32.f32(v - hi)`) and executes
//! three `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` instructions per
//! tile (`hi*hi + hi*lo + lo*hi`), achieving ~22-bit FP32 accuracy (`~2.4e-7`)
//! with `9.5 KB` SMEM, zero bank conflicts, `0 B` spills, and `0` FP atomics.

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::gemm::store_quad;
use crate::ptx::{self, MmaTile};

pub(super) const SA_STRIDE: u32 = 20; // 16 + 4 f32 -> 0 bank conflicts on m16n8k8 read
pub(super) const SB_STRIDE: u32 = 72; // 64 + 8 f32 -> 0 bank conflicts on m16n8k8 read

#[derive(Clone, Copy)]
struct BgemmTile {
    row_blk: u32,
    col_blk: u32,
    a_base: u64,
    b_base: u64,
    c_base: u64,
}

#[inline(always)]
fn decode_tile(arg: BeliefArg) -> Option<BgemmTile> {
    let n_tiles = arg.n_dim.div_ceil(64);
    let mn_tiles = arg.m_dim.div_ceil(64) * n_tiles;
    let gid = thread::blockIdx_x();
    let batch = gid / mn_tiles;
    if batch >= arg.batch {
        return None;
    }
    let tile = gid % mn_tiles;
    let (col_blk, row_blk) = ((tile % n_tiles) * 64, (tile / n_tiles) * 64);
    let b64 = u64::from(batch);
    let (m64, n64, k64) = (
        u64::from(arg.m_dim),
        u64::from(arg.n_dim),
        u64::from(arg.k_dim),
    );
    Some(BgemmTile {
        row_blk,
        col_blk,
        a_base: b64 * m64 * k64,
        b_base: u64::from(arg.offset) + b64 * k64 * n64,
        c_base: b64 * m64 * n64,
    })
}

#[inline(always)]
pub(super) fn zero_acc() -> [MmaTile; 4] {
    [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ]
}

#[inline(always)]
fn split_tf32(val: f32) -> (u32, u32) {
    let hi = ptx::cvt_tf32(val);
    let lo = ptx::cvt_tf32(val - f32::from_bits(hi));
    (hi, lo)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn mma_col(
    acc: MmaTile,
    sb: *const f32,
    k_lo: u32,
    k_hi: u32,
    col: u32,
    a_hi: [u32; 4],
    a_lo: [u32; 4],
) -> MmaTile {
    let (bh_a, bl_a) = split_tf32(sb.add((k_lo * SB_STRIDE + col) as usize).read());
    let (bh_b, bl_b) = split_tf32(sb.add((k_hi * SB_STRIDE + col) as usize).read());
    let b_hi = [bh_a, bh_b];
    let b_lo = [bl_a, bl_b];
    acc.mma_tf32(a_hi, b_hi)
        .mma_tf32(a_hi, b_lo)
        .mma_tf32(a_lo, b_hi)
}

/// Accumulates one `64x64x16` SMEM tile (`SA[64, 16]` @ `SB[16, 64]`) into
/// `acc`.
#[inline(always)]
pub(super) unsafe fn mma_dual(
    mut acc: [MmaTile; 4],
    sa: *const f32,
    sb: *const f32,
    warp: u32,
    lane: u32,
) -> [MmaTile; 4] {
    let (wm, wn) = (warp >> 1, warp & 1);
    let (grp, tid_g) = (lane >> 2, lane & 3);
    let (r_lo, r_hi) = (wm * 16 + grp, wm * 16 + grp + 8);
    let n_base = wn * 32 + grp;
    let mut kk = 0u32;
    while kk < 16 {
        let (k_lo, k_hi) = (kk + tid_g, kk + tid_g + 4);
        let (ah_a, al_a) = split_tf32(sa.add((r_lo * SA_STRIDE + k_lo) as usize).read());
        let (ah_b, al_b) = split_tf32(sa.add((r_hi * SA_STRIDE + k_lo) as usize).read());
        let (ah_c, al_c) = split_tf32(sa.add((r_lo * SA_STRIDE + k_hi) as usize).read());
        let (ah_d, al_d) = split_tf32(sa.add((r_hi * SA_STRIDE + k_hi) as usize).read());
        let a_hi = [ah_a, ah_b, ah_c, ah_d];
        let a_lo = [al_a, al_b, al_c, al_d];
        let [c_a, c_b, c_c, c_d] = acc;
        acc = [
            mma_col(c_a, sb, k_lo, k_hi, n_base, a_hi, a_lo),
            mma_col(c_b, sb, k_lo, k_hi, n_base + 8, a_hi, a_lo),
            mma_col(c_c, sb, k_lo, k_hi, n_base + 16, a_hi, a_lo),
            mma_col(c_d, sb, k_lo, k_hi, n_base + 24, a_hi, a_lo),
        ];
        kk += 8;
    }
    acc
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_nn(
    a: &[f32],
    b: &[f32],
    sa: *mut f32,
    sb: *mut f32,
    tile: BgemmTile,
    kb: u32,
    tid: u32,
    arg: BeliefArg,
) {
    let (k_str, n_str) = (u64::from(arg.k_dim), u64::from(arg.n_dim));
    let mut idx = tid;
    while idx < 1024 {
        let (ar, ak) = (idx >> 4, idx & 15);
        let (gm, gka) = (tile.row_blk + ar, kb + ak);
        let av = if gm < arg.m_dim && gka < arg.k_dim {
            *a.get_unchecked((tile.a_base + u64::from(gm) * k_str + u64::from(gka)) as usize)
        } else {
            0.0
        };
        sa.add((ar * SA_STRIDE + ak) as usize).write(av);
        let (bk, bc) = (idx >> 6, idx & 63);
        let (gkb, gn) = (kb + bk, tile.col_blk + bc);
        let bv = if gkb < arg.k_dim && gn < arg.n_dim {
            *b.get_unchecked((tile.b_base + u64::from(gkb) * n_str + u64::from(gn)) as usize)
        } else {
            0.0
        };
        sb.add((bk * SB_STRIDE + bc) as usize).write(bv);
        idx += 256;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_nt(
    a: &[f32],
    b: &[f32],
    sa: *mut f32,
    sb: *mut f32,
    tile: BgemmTile,
    kb: u32,
    tid: u32,
    arg: BeliefArg,
) {
    let k_str = u64::from(arg.k_dim);
    let mut idx = tid;
    while idx < 1024 {
        let (rc, lk) = (idx >> 4, idx & 15);
        let gk = kb + lk;
        let (gm, gn) = (tile.row_blk + rc, tile.col_blk + rc);
        let av = if gm < arg.m_dim && gk < arg.k_dim {
            *a.get_unchecked((tile.a_base + u64::from(gm) * k_str + u64::from(gk)) as usize)
        } else {
            0.0
        };
        let bv = if gn < arg.n_dim && gk < arg.k_dim {
            *b.get_unchecked((tile.b_base + u64::from(gn) * k_str + u64::from(gk)) as usize)
        } else {
            0.0
        };
        sa.add((rc * SA_STRIDE + lk) as usize).write(av);
        sb.add((lk * SB_STRIDE + rc) as usize).write(bv);
        idx += 256;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_tn(
    a: &[f32],
    b: &[f32],
    sa: *mut f32,
    sb: *mut f32,
    tile: BgemmTile,
    kb: u32,
    tid: u32,
    arg: BeliefArg,
) {
    let (m_str, n_str) = (u64::from(arg.m_dim), u64::from(arg.n_dim));
    let mut idx = tid;
    while idx < 1024 {
        let (lk, rc) = (idx >> 6, idx & 63);
        let gk = kb + lk;
        let (gm, gn) = (tile.row_blk + rc, tile.col_blk + rc);
        let av = if gk < arg.k_dim && gm < arg.m_dim {
            *a.get_unchecked((tile.a_base + u64::from(gk) * m_str + u64::from(gm)) as usize)
        } else {
            0.0
        };
        let bv = if gk < arg.k_dim && gn < arg.n_dim {
            *b.get_unchecked((tile.b_base + u64::from(gk) * n_str + u64::from(gn)) as usize)
        } else {
            0.0
        };
        sa.add((rc * SA_STRIDE + lk) as usize).write(av);
        sb.add((lk * SB_STRIDE + rc) as usize).write(bv);
        idx += 256;
    }
}

#[inline(always)]
unsafe fn store_bgemm(
    c: &mut DisjointSlice<f32>,
    tile: BgemmTile,
    warp: u32,
    lane: u32,
    acc: [MmaTile; 4],
    arg: BeliefArg,
) {
    let scale = if arg.scale == 0.0 { 1.0 } else { arg.scale };
    let row_out = tile.row_blk + (warp >> 1) * 16 + (lane >> 2);
    let col_out = tile.col_blk + (warp & 1) * 32 + ((lane & 3) << 1);
    store_quad(
        c.as_mut_ptr(),
        tile.c_base,
        arg.n_dim,
        arg.m_dim,
        arg.n_dim,
        row_out,
        col_out,
        acc,
        scale,
        arg.accum != 0,
    );
}

#[inline(always)]
fn run_bgemm<const MODE: u8>(
    a: &[f32],
    b: &[f32],
    c: &mut DisjointSlice<f32>,
    sa: *mut f32,
    sb: *mut f32,
    arg: BeliefArg,
) {
    let Some(tile) = decode_tile(arg) else {
        return;
    };
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let mut acc = zero_acc();
    let mut kb = 0u32;
    while kb < arg.k_dim {
        unsafe {
            match MODE {
                0 => load_nn(a, b, sa, sb, tile, kb, tid, arg),
                1 => load_nt(a, b, sa, sb, tile, kb, tid, arg),
                _ => load_tn(a, b, sa, sb, tile, kb, tid, arg),
            }
        }
        thread::sync_threads();
        acc = unsafe { mma_dual(acc, sa, sb, warp, lane) };
        thread::sync_threads();
        kb += 16;
    }
    unsafe { store_bgemm(c, tile, warp, lane, acc, arg) };
}

/// Batched FP32 GEMM NN: `C[b, M, N] = A[b, M, K] @ B[offset + b*K*N]`.
/// Launch: `batch * ceil(M/64) * ceil(N/64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_bgemm_nn(a: &[f32], b: &[f32], c: &mut DisjointSlice<f32>, arg: BeliefArg) {
    static mut SA: SharedArray<f32, 1280, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 1152, 16> = SharedArray::UNINIT;
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    run_bgemm::<0>(a, b, c, sa, sb, arg);
}

/// Batched FP32 GEMM NT: `C[b, M, N] = A[b, M, K] @ B[offset + b*N*K]^T`.
/// Launch: `batch * ceil(M/64) * ceil(N/64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_bgemm_nt(a: &[f32], b: &[f32], c: &mut DisjointSlice<f32>, arg: BeliefArg) {
    static mut SA: SharedArray<f32, 1280, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 1152, 16> = SharedArray::UNINIT;
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    run_bgemm::<1>(a, b, c, sa, sb, arg);
}

/// Batched FP32 GEMM TN: `C[b, M, N] = A[b, K, M]^T @ B[offset + b*K*N]`.
/// Launch: `batch * ceil(M/64) * ceil(N/64)` blocks of 256 threads.
#[inline(always)]
pub(crate) fn run_bgemm_tn(a: &[f32], b: &[f32], c: &mut DisjointSlice<f32>, arg: BeliefArg) {
    static mut SA: SharedArray<f32, 1280, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 1152, 16> = SharedArray::UNINIT;
    let (sa, sb) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SA),
            SharedArray::as_raw_mut_ptr(&raw mut SB),
        )
    };
    run_bgemm::<2>(a, b, c, sa, sb, arg);
}
