//! Batched `sm_80` BF16 Tensor Core left Kronecker product (`64x64x32`
//! `mma.nn`): `out[b, M, N] = inv_x[M, M] @ msg[b, M, N]` (`0 B` spills, `0` FP
//! atomics).

use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::gemm::{S_COL, S_ROW, mma_nn_k32, store_quad};
use crate::ptx::{self, MmaTile};

#[inline(always)]
fn pack4_bf16(v: [f32; 4]) -> u64 {
    u64::from(ptx::cvt_bf16(v[0]))
        | (u64::from(ptx::cvt_bf16(v[1])) << 16)
        | (u64::from(ptx::cvt_bf16(v[2])) << 32)
        | (u64::from(ptx::cvt_bf16(v[3])) << 48)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_kron_tile_vec4(
    inv_x: &[f32],
    msg: &[f32],
    sa: *mut u16,
    sb: *mut u16,
    b_base: u64,
    kb: u32,
    block_row: u32,
    block_col: u32,
    arg: BeliefArg,
    tid: u32,
) {
    let (m_str, n_str) = (u64::from(arg.m_dim), u64::from(arg.n_dim));
    let mut e4 = tid;
    while e4 < 512 {
        let (r, k4) = (e4 >> 3, (e4 & 7) << 2);
        let av = inv_x
            .as_ptr()
            .add((u64::from(block_row + r) * m_str + u64::from(kb + k4)) as usize)
            .cast::<[f32; 4]>()
            .read();
        sa.add((r * S_ROW + k4) as usize)
            .cast::<u64>()
            .write(pack4_bf16(av));
        let (ka, col4) = (e4 >> 4, (e4 & 15) << 2);
        let bv = msg
            .as_ptr()
            .add((b_base + u64::from(kb + ka) * n_str + u64::from(block_col + col4)) as usize)
            .cast::<[f32; 4]>()
            .read();
        sb.add((ka * S_COL + col4) as usize)
            .cast::<u64>()
            .write(pack4_bf16(bv));
        e4 += 256;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_kron_tile(
    inv_x: &[f32],
    msg: &[f32],
    sa: *mut u16,
    sb: *mut u16,
    b_base: u64,
    kb: u32,
    block_row: u32,
    block_col: u32,
    arg: BeliefArg,
    tid: u32,
) {
    if block_row + 64 <= arg.m_dim
        && kb + 32 <= arg.m_dim
        && block_col + 64 <= arg.n_dim
        && (arg.m_dim & 3) == 0
        && (arg.n_dim & 3) == 0
        && ((inv_x.as_ptr() as usize) & 15) == 0
        && ((msg.as_ptr() as usize) & 15) == 0
    {
        load_kron_tile_vec4(
            inv_x, msg, sa, sb, b_base, kb, block_row, block_col, arg, tid,
        );
        return;
    }
    let mut e = tid;
    while e < 2048 {
        let (r, k) = (e >> 5, e & 31);
        let (gm, gk) = (block_row + r, kb + k);
        let av = if gm < arg.m_dim && gk < arg.m_dim {
            *inv_x.get_unchecked((u64::from(gm) * u64::from(arg.m_dim) + u64::from(gk)) as usize)
        } else {
            0.0
        };
        sa.add((r * S_ROW + k) as usize).write(ptx::cvt_bf16(av));
        let (ka, col) = (e >> 6, e & 63);
        let (gk_b, gn) = (kb + ka, block_col + col);
        let bv = if gk_b < arg.m_dim && gn < arg.n_dim {
            *msg.get_unchecked(
                (b_base + u64::from(gk_b) * u64::from(arg.n_dim) + u64::from(gn)) as usize,
            )
        } else {
            0.0
        };
        sb.add((ka * S_COL + col) as usize).write(ptx::cvt_bf16(bv));
        e += 256;
    }
}

/// Launch: `batch * m_dim.div_ceil(64) * n_dim.div_ceil(64)` blocks of 256
/// threads.
#[inline(always)]
pub(crate) fn run_kron_left(
    inv_x: &[f32],
    msg: &[f32],
    out_m: &mut DisjointSlice<f32>,
    arg: BeliefArg,
) {
    static mut SA: SharedArray<u16, 2560, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 2304, 16> = SharedArray::UNINIT;
    let n_tiles = arg.n_dim.div_ceil(64);
    let mn_tiles = arg.m_dim.div_ceil(64) * n_tiles;
    let gid = thread::blockIdx_x();
    let b = gid / mn_tiles;
    if b >= arg.batch {
        return;
    }
    let tile = gid % mn_tiles;
    let (block_col, block_row) = ((tile % n_tiles) * 64, (tile / n_tiles) * 64);
    let b_base = u64::from(b) * u64::from(arg.m_dim) * u64::from(arg.n_dim);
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
    let mut kb = 0u32;
    while kb < arg.m_dim {
        unsafe {
            load_kron_tile(
                inv_x, msg, sa, sb, b_base, kb, block_row, block_col, arg, tid,
            )
        };
        thread::sync_threads();
        acc = unsafe { mma_nn_k32::<true>(acc, sa_base, sb_base, warp, lane) };
        thread::sync_threads();
        kb += 32;
    }
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(
            out_m.as_mut_ptr(),
            b_base,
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
