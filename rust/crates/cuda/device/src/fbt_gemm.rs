use cuda_device::{DisjointSlice, SharedArray, thread};

use super::fbt_types::{MatmulShape, TILE};
use super::ptx::{self, MmaTile};

const SA_STRIDE: u32 = 20;
const SB_STRIDE: u32 = 24;
const SA_STAGE: u32 = 64 * SA_STRIDE;
const SB_STAGE: u32 = 16 * SB_STRIDE;

#[inline(always)]
pub(crate) fn run_matmul(
    input: &[f32],
    weight: &[f32],
    output: &mut DisjointSlice<f32, thread::Runtime2DIndex>,
    shape: MatmulShape,
) {
    static mut LEFT: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut RIGHT: SharedArray<f32, 256> = SharedArray::UNINIT;
    let x = thread::threadIdx_x();
    let y = thread::threadIdx_y();
    let row = thread::blockIdx_y() * TILE + y;
    let column = thread::blockIdx_x() * TILE + x;
    let index = y * TILE + x;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LEFT) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RIGHT) };
    let mut value = 0.0;
    let mut start = 0;
    while start < shape.inner {
        let inner_x = start + x;
        let inner_y = start + y;
        let a = if row < shape.rows && inner_x < shape.inner {
            let offset = shape.input_offset
                + u64::from(row) * u64::from(shape.input_stride)
                + u64::from(inner_x);
            input[offset as usize]
        } else {
            0.0
        };
        let b = if inner_y < shape.inner && column < shape.columns {
            let offset = shape.weight_offset
                + u64::from(inner_y) * u64::from(shape.weight_stride)
                + u64::from(column);
            weight[offset as usize]
        } else {
            0.0
        };
        unsafe {
            left.add(index as usize).write(a);
            right.add(index as usize).write(b);
        }
        thread::sync_threads();
        let mut k = 0;
        while k < TILE && start + k < shape.inner {
            unsafe {
                value += left.add((y * TILE + k) as usize).read()
                    * right.add((k * TILE + x) as usize).read();
            }
            k += 1;
        }
        thread::sync_threads();
        start += TILE;
    }
    if row < shape.rows && column < shape.columns {
        let offset = shape.output_offset
            + u64::from(row) * u64::from(shape.output_stride)
            + u64::from(column);
        unsafe { *output.get_unchecked_mut(offset as usize) = value };
    }
}

#[inline(always)]
pub(super) unsafe fn load_f32_tail(
    src: &[f32],
    dst: *mut f32,
    base: u64,
    stride: u32,
    row: u32,
    max_rows: u32,
    col0: u32,
    max_cols: u32,
) {
    let mut j = 0u32;
    while j < 4 {
        let col = col0 + j;
        let val = if row < max_rows && col < max_cols {
            let off = base + u64::from(row) * u64::from(stride) + u64::from(col);
            src[off as usize]
        } else {
            0.0
        };
        dst.add(j as usize).write(val);
        j += 1;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn stage_load<const THREADS: u32>(
    input: &[f32],
    weight: &[f32],
    left: *mut f32,
    right: *mut f32,
    sa_base: u32,
    sb_base: u32,
    shape: MatmulShape,
    block_row: u32,
    block_column: u32,
    start: u32,
    stage: u32,
    aligned: (bool, bool),
) {
    let tid = thread::threadIdx_x();
    if tid < THREADS {
        let lr = tid >> 2;
        let lc = (tid & 3) << 2;
        let row = block_row + lr;
        let inner = start + lc;
        let sa_idx = stage * SA_STAGE + lr * SA_STRIDE + lc;
        if aligned.0 && row < shape.rows && inner < shape.inner && shape.inner - inner >= 4 {
            let off = shape.input_offset
                + u64::from(row) * u64::from(shape.input_stride)
                + u64::from(inner);
            ptx::cp_async_cg_16(
                sa_base + sa_idx * 4,
                input.as_ptr().add(off as usize) as *const u8,
            );
        } else {
            load_f32_tail(
                input,
                left.add(sa_idx as usize),
                shape.input_offset,
                shape.input_stride,
                row,
                shape.rows,
                inner,
                shape.inner,
            );
        }
    }
    if tid < 64 {
        let lr = tid >> 2;
        let lc = (tid & 3) << 2;
        let inner = start + lr;
        let col = block_column + lc;
        let sb_idx = stage * SB_STAGE + lr * SB_STRIDE + lc;
        if aligned.1 && inner < shape.inner && col < shape.columns && shape.columns - col >= 4 {
            let off = shape.weight_offset
                + u64::from(inner) * u64::from(shape.weight_stride)
                + u64::from(col);
            ptx::cp_async_cg_16(
                sb_base + sb_idx * 4,
                weight.as_ptr().add(off as usize) as *const u8,
            );
        } else {
            load_f32_tail(
                weight,
                right.add(sb_idx as usize),
                shape.weight_offset,
                shape.weight_stride,
                inner,
                shape.inner,
                col,
                shape.columns,
            );
        }
    }
}

#[inline(always)]
unsafe fn step_tf32(
    acc: MmaTile,
    left: *const f32,
    right: *const f32,
    warp: u32,
    lane: u32,
    k0: u32,
) -> MmaTile {
    let group = lane >> 2;
    let tig = lane & 3;
    let r0 = (warp >> 1) * 16 + group;
    let r1 = r0 + 8;
    let a_col = k0 + tig;
    let a = [
        ptx::cvt_tf32(left.add((r0 * SA_STRIDE + a_col) as usize).read()),
        ptx::cvt_tf32(left.add((r1 * SA_STRIDE + a_col) as usize).read()),
        ptx::cvt_tf32(left.add((r0 * SA_STRIDE + a_col + 4) as usize).read()),
        ptx::cvt_tf32(left.add((r1 * SA_STRIDE + a_col + 4) as usize).read()),
    ];
    let b_col = (warp & 1) * 8 + group;
    let b_row = k0 + tig;
    let b = [
        ptx::cvt_tf32(right.add((b_row * SB_STRIDE + b_col) as usize).read()),
        ptx::cvt_tf32(right.add(((b_row + 4) * SB_STRIDE + b_col) as usize).read()),
    ];
    acc.mma_tf32(a, b)
}

#[inline(always)]
unsafe fn mma_k16(
    acc: MmaTile,
    left: *const f32,
    right: *const f32,
    warp: u32,
    lane: u32,
) -> MmaTile {
    let acc = step_tf32(acc, left, right, warp, lane, 0);
    step_tf32(acc, left, right, warp, lane, 8)
}

#[inline(always)]
pub(crate) fn turing<const THREADS: u32>(
    input: &[f32],
    weight: &[f32],
    output: *mut f32,
    shape: MatmulShape,
    block_row: u32,
) {
    static mut LEFT_TILE: SharedArray<f32, 2560, 16> = SharedArray::UNINIT;
    static mut RIGHT_TILE: SharedArray<f32, 768, 16> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let block_column = thread::blockIdx_x() * 16;
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let column0 = block_column + (warp & 1) * 8 + ((lane & 3) << 1);
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LEFT_TILE) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RIGHT_TILE) };
    let sa_base = unsafe { ptx::shared_addr(left as *const u8) };
    let sb_base = unsafe { ptx::shared_addr(right as *const u8) };
    let aligned = (
        ((input.as_ptr() as usize) & 15) == 0
            && (shape.input_offset & 3) == 0
            && (shape.input_stride & 3) == 0,
        ((weight.as_ptr() as usize) & 15) == 0
            && (shape.weight_offset & 3) == 0
            && (shape.weight_stride & 3) == 0,
    );
    let mut acc = MmaTile::zero();
    if shape.inner > 0 {
        unsafe {
            stage_load::<THREADS>(
                input,
                weight,
                left,
                right,
                sa_base,
                sb_base,
                shape,
                block_row,
                block_column,
                0,
                0,
                aligned,
            );
            let mut inflight = ptx::cp_async_commit();
            let mut start = 0u32;
            let mut stage = 0u32;
            while start + 16 < shape.inner {
                let nxt = stage ^ 1;
                stage_load::<THREADS>(
                    input,
                    weight,
                    left,
                    right,
                    sa_base,
                    sb_base,
                    shape,
                    block_row,
                    block_column,
                    start + 16,
                    nxt,
                    aligned,
                );
                let next_flight = ptx::cp_async_commit();
                inflight.wait_group::<1>();
                thread::sync_threads();
                acc = mma_k16(
                    acc,
                    left.add((stage * SA_STAGE) as usize),
                    right.add((stage * SB_STAGE) as usize),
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
            acc = mma_k16(
                acc,
                left.add((stage * SA_STAGE) as usize),
                right.add((stage * SB_STAGE) as usize),
                warp,
                lane,
            );
        }
    }
    for (idx, &val) in acc.into_regs().iter().enumerate() {
        let r = row0 + (idx as u32 / 2) * 8;
        let c = column0 + (idx as u32 % 2);
        if r < shape.rows && c < shape.columns {
            let offset =
                shape.output_offset + u64::from(r) * u64::from(shape.output_stride) + u64::from(c);
            unsafe { output.add(offset as usize).write(val) };
        }
    }
}
