//! FP16 Tensor Core GEMM (`D = scale * A * B^T`) via `cp.async` + `ldmatrix` +
//! `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`sm_80+`).

use cuda_device::{SharedArray, thread};

use super::fbt_types::MatmulShape;
use super::ptx::{self, MmaTile};

const F16_SA_STRIDE: u32 = 24;
const F16_SB_STRIDE: u32 = 24;
const F16_SA_STAGE: u32 = 64 * F16_SA_STRIDE;
const F16_SB_STAGE: u32 = 32 * F16_SB_STRIDE;

#[inline(always)]
unsafe fn load_f16_tail(
    src: &[u16],
    dst: *mut u16,
    base: u64,
    stride: u32,
    row: u32,
    max_rows: u32,
    k0: u32,
    max_k: u32,
) {
    let mut j = 0u32;
    while j < 8 {
        let k = k0 + j;
        let val = if row < max_rows && k < max_k {
            let off = base + u64::from(row) * u64::from(stride) + u64::from(k);
            src[off as usize]
        } else {
            0
        };
        dst.add(j as usize).write(val);
        j += 1;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn stage_f16_load(
    input: &[u16],
    weight: &[u16],
    sa: *mut u16,
    sb: *mut u16,
    sa_base: u32,
    sb_base: u32,
    shape: MatmulShape,
    block_row: u32,
    block_col: u32,
    start: u32,
    stage: u32,
    aligned: (bool, bool),
) {
    let tid = thread::threadIdx_x();
    if tid < 128 {
        let lr = tid >> 1;
        let lc = (tid & 1) << 3;
        let row = block_row + lr;
        let k = start + lc;
        let idx = stage * F16_SA_STAGE + lr * F16_SA_STRIDE + lc;
        if aligned.0 && row < shape.rows && k < shape.inner && shape.inner - k >= 8 {
            let off =
                shape.input_offset + u64::from(row) * u64::from(shape.input_stride) + u64::from(k);
            ptx::cp_async_cg_16(
                sa_base + idx * 2,
                input.as_ptr().add(off as usize) as *const u8,
            );
        } else {
            load_f16_tail(
                input,
                sa.add(idx as usize),
                shape.input_offset,
                shape.input_stride,
                row,
                shape.rows,
                k,
                shape.inner,
            );
        }
    } else if tid < 192 {
        let local = tid - 128;
        let ln = local >> 1;
        let lc = (local & 1) << 3;
        let col = block_col + ln;
        let k = start + lc;
        let idx = stage * F16_SB_STAGE + ln * F16_SB_STRIDE + lc;
        if aligned.1 && col < shape.columns && k < shape.inner && shape.inner - k >= 8 {
            let off = shape.weight_offset
                + u64::from(col) * u64::from(shape.weight_stride)
                + u64::from(k);
            ptx::cp_async_cg_16(
                sb_base + idx * 2,
                weight.as_ptr().add(off as usize) as *const u8,
            );
        } else {
            load_f16_tail(
                weight,
                sb.add(idx as usize),
                shape.weight_offset,
                shape.weight_stride,
                col,
                shape.columns,
                k,
                shape.inner,
            );
        }
    }
}

#[inline(always)]
unsafe fn step_f16_mma(
    c0: MmaTile,
    c1: MmaTile,
    sa_stage: u32,
    sb_stage: u32,
    warp: u32,
    lane: u32,
) -> (MmaTile, MmaTile) {
    let warp_m = warp >> 1;
    let warp_n = warp & 1;
    let a_row = warp_m * 16 + (lane & 15);
    let a_col = (lane >> 4) * 8;
    let a_frag = ptx::ldmatrix_x4(sa_stage + (a_row * F16_SA_STRIDE + a_col) * 2);
    let b_k = ((lane >> 3) & 1) * 8;
    let b0_n = warp_n * 16 + (lane & 7);
    let b1_n = b0_n + 8;
    let b0 = ptx::ldmatrix_x2(sb_stage + (b0_n * F16_SB_STRIDE + b_k) * 2);
    let b1 = ptx::ldmatrix_x2(sb_stage + (b1_n * F16_SB_STRIDE + b_k) * 2);
    (c0.mma_f16(a_frag, b0), c1.mma_f16(a_frag, b1))
}

#[inline(always)]
unsafe fn store_tile(output: *mut f32, shape: MatmulShape, row0: u32, col0: u32, regs: [f32; 4]) {
    for (idx, &val) in regs.iter().enumerate() {
        let r = row0 + (idx as u32 / 2) * 8;
        let c = col0 + (idx as u32 % 2);
        if r < shape.rows && c < shape.columns {
            let off =
                shape.output_offset + u64::from(r) * u64::from(shape.output_stride) + u64::from(c);
            output.add(off as usize).write(val);
        }
    }
}

#[inline(always)]
pub(crate) fn tensor_f16(
    input: &[u16],
    weight: &[u16],
    output: *mut f32,
    shape: MatmulShape,
    scale: f32,
) {
    static mut SA: SharedArray<u16, 3072, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, 1536, 16> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let block_row = thread::blockIdx_y() * 64;
    let block_col = thread::blockIdx_x() * 32;
    let sa = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SA) };
    let sb = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SB) };
    let sa_base = unsafe { ptx::shared_addr(sa as *const u8) };
    let sb_base = unsafe { ptx::shared_addr(sb as *const u8) };
    let aligned = (
        ((input.as_ptr() as usize) & 15) == 0
            && (shape.input_offset & 7) == 0
            && (shape.input_stride & 7) == 0,
        ((weight.as_ptr() as usize) & 15) == 0
            && (shape.weight_offset & 7) == 0
            && (shape.weight_stride & 7) == 0,
    );
    let mut c0 = MmaTile::zero();
    let mut c1 = MmaTile::zero();
    if shape.inner > 0 {
        unsafe {
            stage_f16_load(
                input, weight, sa, sb, sa_base, sb_base, shape, block_row, block_col, 0, 0, aligned,
            );
            let mut inflight = ptx::cp_async_commit();
            let mut start = 0u32;
            let mut stage = 0u32;
            while start + 16 < shape.inner {
                let nxt = stage ^ 1;
                stage_f16_load(
                    input,
                    weight,
                    sa,
                    sb,
                    sa_base,
                    sb_base,
                    shape,
                    block_row,
                    block_col,
                    start + 16,
                    nxt,
                    aligned,
                );
                let next_flight = ptx::cp_async_commit();
                inflight.wait_group::<1>();
                thread::sync_threads();
                (c0, c1) = step_f16_mma(
                    c0,
                    c1,
                    sa_base + stage * F16_SA_STAGE * 2,
                    sb_base + stage * F16_SB_STAGE * 2,
                    warp,
                    lane,
                );
                thread::sync_threads();
                inflight = next_flight;
                stage = nxt;
                start += 16;
            }
            inflight.wait_all();
            thread::sync_threads();
            (c0, c1) = step_f16_mma(
                c0,
                c1,
                sa_base + stage * F16_SA_STAGE * 2,
                sb_base + stage * F16_SB_STAGE * 2,
                warp,
                lane,
            );
        }
    }
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 16 + ((lane & 3) << 1);
    let r0 = c0.epilogue(|v| v * scale).into_regs();
    let r1 = c1.epilogue(|v| v * scale).into_regs();
    unsafe {
        store_tile(output, shape, row0, col0, r0);
        store_tile(output, shape, row0, col0 + 8, r1);
    }
}
