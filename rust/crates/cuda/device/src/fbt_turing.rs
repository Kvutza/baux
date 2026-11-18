//! 3-stage single-barrier TF32 Tensor Core GEMMs (`64x64x16` and `128x64x16`)
//! for `FbtModel` forward projections and routed expert matmuls (`0 B` spills).

use cuda_device::{SharedArray, thread};

use super::fbt_gemm::load_f32_tail;
use super::fbt_types::MatmulShape;
use super::ptx::{self, MmaTile};

const SA_STRIDE: u32 = 20;
const SB64_STRIDE: u32 = 68;
const SA_STAGE: u32 = 64 * SA_STRIDE;
const SB64_STAGE: u32 = 16 * SB64_STRIDE;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn stage_a(
    input: &[f32],
    left: *mut f32,
    sa_base: u32,
    shape: MatmulShape,
    block_row: u32,
    start: u32,
    sa_off: u32,
    aligned: bool,
) {
    let tid = thread::threadIdx_x();
    let lr = tid >> 2;
    let lc = (tid & 3) << 2;
    let row = block_row + lr;
    let inner = start + lc;
    let idx = sa_off + lr * SA_STRIDE + lc;
    if aligned && row < shape.rows && inner < shape.inner && shape.inner - inner >= 4 {
        let off =
            shape.input_offset + u64::from(row) * u64::from(shape.input_stride) + u64::from(inner);
        ptx::cp_async_cg_16(
            sa_base + idx * 4,
            input.as_ptr().add(off as usize) as *const u8,
        );
    } else {
        load_f32_tail(
            input,
            left.add(idx as usize),
            shape.input_offset,
            shape.input_stride,
            row,
            shape.rows,
            inner,
            shape.inner,
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn stage_b(
    weight: &[f32],
    right: *mut f32,
    sb_base: u32,
    shape: MatmulShape,
    block_col: u32,
    start: u32,
    stage: u32,
    aligned: bool,
) {
    let tid = thread::threadIdx_x();
    let lr = tid >> 4;
    let lc = (tid & 15) << 2;
    let inner = start + lr;
    let col = block_col + lc;
    let idx = stage * SB64_STAGE + lr * SB64_STRIDE + lc;
    if aligned && inner < shape.inner && col < shape.columns && shape.columns - col >= 4 {
        let off = shape.weight_offset
            + u64::from(inner) * u64::from(shape.weight_stride)
            + u64::from(col);
        ptx::cp_async_cg_16(
            sb_base + idx * 4,
            weight.as_ptr().add(off as usize) as *const u8,
        );
    } else {
        load_f32_tail(
            weight,
            right.add(idx as usize),
            shape.weight_offset,
            shape.weight_stride,
            inner,
            shape.inner,
            col,
            shape.columns,
        );
    }
}

#[inline(always)]
unsafe fn load_b_frag(right: *const f32, bc: u32, br: u32) -> [[u32; 2]; 4] {
    [
        [
            ptx::cvt_tf32(right.add((br * SB64_STRIDE + bc) as usize).read()),
            ptx::cvt_tf32(right.add(((br + 4) * SB64_STRIDE + bc) as usize).read()),
        ],
        [
            ptx::cvt_tf32(right.add((br * SB64_STRIDE + bc + 8) as usize).read()),
            ptx::cvt_tf32(right.add(((br + 4) * SB64_STRIDE + bc + 8) as usize).read()),
        ],
        [
            ptx::cvt_tf32(right.add((br * SB64_STRIDE + bc + 16) as usize).read()),
            ptx::cvt_tf32(
                right
                    .add(((br + 4) * SB64_STRIDE + bc + 16) as usize)
                    .read(),
            ),
        ],
        [
            ptx::cvt_tf32(right.add((br * SB64_STRIDE + bc + 24) as usize).read()),
            ptx::cvt_tf32(
                right
                    .add(((br + 4) * SB64_STRIDE + bc + 24) as usize)
                    .read(),
            ),
        ],
    ]
}

#[inline(always)]
unsafe fn load_a_frag(left: *const f32, r0: u32, ac: u32) -> [u32; 4] {
    let r1 = r0 + 8;
    [
        ptx::cvt_tf32(left.add((r0 * SA_STRIDE + ac) as usize).read()),
        ptx::cvt_tf32(left.add((r1 * SA_STRIDE + ac) as usize).read()),
        ptx::cvt_tf32(left.add((r0 * SA_STRIDE + ac + 4) as usize).read()),
        ptx::cvt_tf32(left.add((r1 * SA_STRIDE + ac + 4) as usize).read()),
    ]
}

#[inline(always)]
unsafe fn quad_mma(acc: [MmaTile; 4], a: [u32; 4], b: [[u32; 2]; 4]) -> [MmaTile; 4] {
    let [c0, c1, c2, c3] = acc;
    [
        c0.mma_tf32(a, b[0]),
        c1.mma_tf32(a, b[1]),
        c2.mma_tf32(a, b[2]),
        c3.mma_tf32(a, b[3]),
    ]
}

#[inline(always)]
unsafe fn step_quad(
    mut acc: [MmaTile; 4],
    left: *const f32,
    right: *const f32,
    warp: u32,
    lane: u32,
) -> [MmaTile; 4] {
    let (group, tig) = (lane >> 2, lane & 3);
    let (r0, bc) = ((warp >> 1) * 16 + group, (warp & 1) * 32 + group);
    let mut k0 = 0u32;
    while k0 < 16 {
        let a = load_a_frag(left, r0, k0 + tig);
        let b = load_b_frag(right, bc, k0 + tig);
        acc = quad_mma(acc, a, b);
        k0 += 8;
    }
    acc
}

#[inline(always)]
unsafe fn step_pair(
    mut lo: [MmaTile; 4],
    mut hi: [MmaTile; 4],
    left_lo: *const f32,
    left_hi: *const f32,
    right: *const f32,
    warp: u32,
    lane: u32,
) -> ([MmaTile; 4], [MmaTile; 4]) {
    let (group, tig) = (lane >> 2, lane & 3);
    let (r0, bc) = ((warp >> 1) * 16 + group, (warp & 1) * 32 + group);
    let mut k0 = 0u32;
    while k0 < 16 {
        let b = load_b_frag(right, bc, k0 + tig);
        lo = quad_mma(lo, load_a_frag(left_lo, r0, k0 + tig), b);
        hi = quad_mma(hi, load_a_frag(left_hi, r0, k0 + tig), b);
        k0 += 8;
    }
    (lo, hi)
}

#[inline(always)]
unsafe fn write_pair(output: *mut f32, shape: MatmulShape, r: u32, c: u32, v0: f32, v1: f32) {
    if r >= shape.rows {
        return;
    }
    let off = shape.output_offset + u64::from(r) * u64::from(shape.output_stride) + u64::from(c);
    let ptr = output.add(off as usize);
    if c + 1 < shape.columns && ((ptr as usize) & 7) == 0 {
        let pack = u64::from(v0.to_bits()) | (u64::from(v1.to_bits()) << 32);
        ptr.cast::<u64>().write(pack);
    } else {
        if c < shape.columns {
            ptr.write(v0);
        }
        if c + 1 < shape.columns {
            ptr.add(1).write(v1);
        }
    }
}

#[inline(always)]
unsafe fn store_one(output: *mut f32, shape: MatmulShape, row0: u32, cb: u32, tile: MmaTile) {
    let [v00, v01, v10, v11] = tile.into_regs();
    write_pair(output, shape, row0, cb, v00, v01);
    write_pair(output, shape, row0 + 8, cb, v10, v11);
}

#[inline(always)]
unsafe fn store_quad(
    output: *mut f32,
    shape: MatmulShape,
    row0: u32,
    col0: u32,
    acc: [MmaTile; 4],
) {
    let [t0, t1, t2, t3] = acc;
    store_one(output, shape, row0, col0, t0);
    store_one(output, shape, row0, col0 + 8, t1);
    store_one(output, shape, row0, col0 + 16, t2);
    store_one(output, shape, row0, col0 + 24, t3);
}

/// 3-stage single-barrier `64x64x16` TF32 Tensor Core GEMM (`28 KB` SMEM, `0 B`
/// spill).
#[inline(always)]
pub(crate) fn turing64(
    input: &[f32],
    weight: &[f32],
    output: *mut f32,
    shape: MatmulShape,
    block_row: u32,
) {
    static mut SA: SharedArray<f32, 3840, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 3264, 16> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let block_col = thread::blockIdx_x() * 64;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SA) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SB) };
    let (sa_base, sb_base) = unsafe {
        (
            ptx::shared_addr(left as *const u8),
            ptx::shared_addr(right as *const u8),
        )
    };
    let aln = (
        ((input.as_ptr() as usize) & 15) == 0
            && (shape.input_offset & 3) == 0
            && (shape.input_stride & 3) == 0,
        ((weight.as_ptr() as usize) & 15) == 0
            && (shape.weight_offset & 3) == 0
            && (shape.weight_stride & 3) == 0,
    );
    let mut acc = [
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
        MmaTile::zero(),
    ];
    if shape.inner > 0 {
        unsafe {
            stage_a(input, left, sa_base, shape, block_row, 0, 0, aln.0);
            stage_b(weight, right, sb_base, shape, block_col, 0, 0, aln.1);
            let mut f0 = ptx::cp_async_commit();
            if shape.inner <= 16 {
                f0.wait_all();
                thread::sync_threads();
                acc = step_quad(acc, left, right, warp, lane);
            } else {
                stage_a(input, left, sa_base, shape, block_row, 16, SA_STAGE, aln.0);
                stage_b(weight, right, sb_base, shape, block_col, 16, 1, aln.1);
                let mut f1 = ptx::cp_async_commit();
                let (mut start, mut s0, mut s1, mut s2) = (0u32, 0u32, 1u32, 2u32);
                while start + 32 < shape.inner {
                    f0.wait_group::<1>();
                    thread::sync_threads();
                    stage_a(
                        input,
                        left,
                        sa_base,
                        shape,
                        block_row,
                        start + 32,
                        s2 * SA_STAGE,
                        aln.0,
                    );
                    stage_b(
                        weight,
                        right,
                        sb_base,
                        shape,
                        block_col,
                        start + 32,
                        s2,
                        aln.1,
                    );
                    let f2 = ptx::cp_async_commit();
                    acc = step_quad(
                        acc,
                        left.add((s0 * SA_STAGE) as usize),
                        right.add((s0 * SB64_STAGE) as usize),
                        warp,
                        lane,
                    );
                    (f0, f1) = (f1, f2);
                    (s0, s1, s2) = (s1, s2, s0);
                    start += 16;
                }
                f0.wait_group::<1>();
                thread::sync_threads();
                acc = step_quad(
                    acc,
                    left.add((s0 * SA_STAGE) as usize),
                    right.add((s0 * SB64_STAGE) as usize),
                    warp,
                    lane,
                );
                f1.wait_all();
                thread::sync_threads();
                acc = step_quad(
                    acc,
                    left.add((s1 * SA_STAGE) as usize),
                    right.add((s1 * SB64_STAGE) as usize),
                    warp,
                    lane,
                );
            }
        }
    }
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe { store_quad(output, shape, row0, col0, acc) };
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn wide_loop(
    input: &[f32],
    weight: &[f32],
    smem: (*mut f32, *mut f32, u32, u32),
    shape: MatmulShape,
    tile: (u32, u32),
    aln: (bool, bool),
    warp: u32,
    lane: u32,
) -> ([MmaTile; 4], [MmaTile; 4]) {
    let (left, right, sa_base, sb_base) = smem;
    let (block_row, block_col) = tile;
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
    if shape.inner == 0 {
        return (lo, hi);
    }
    stage_a(input, left, sa_base, shape, block_row, 0, 0, aln.0);
    stage_a(
        input,
        left,
        sa_base,
        shape,
        block_row + 64,
        0,
        SA_STAGE,
        aln.0,
    );
    stage_b(weight, right, sb_base, shape, block_col, 0, 0, aln.1);
    let mut f0 = ptx::cp_async_commit();
    if shape.inner <= 16 {
        f0.wait_all();
        thread::sync_threads();
        return step_pair(lo, hi, left, left.add(SA_STAGE as usize), right, warp, lane);
    }
    stage_a(
        input,
        left,
        sa_base,
        shape,
        block_row,
        16,
        2 * SA_STAGE,
        aln.0,
    );
    stage_a(
        input,
        left,
        sa_base,
        shape,
        block_row + 64,
        16,
        3 * SA_STAGE,
        aln.0,
    );
    stage_b(weight, right, sb_base, shape, block_col, 16, 1, aln.1);
    let mut f1 = ptx::cp_async_commit();
    let (mut start, mut s0, mut s1, mut s2) = (0u32, 0u32, 1u32, 2u32);
    while start + 32 < shape.inner {
        f0.wait_group::<1>();
        thread::sync_threads();
        stage_a(
            input,
            left,
            sa_base,
            shape,
            block_row,
            start + 32,
            (s2 * 2) * SA_STAGE,
            aln.0,
        );
        stage_a(
            input,
            left,
            sa_base,
            shape,
            block_row + 64,
            start + 32,
            (s2 * 2 + 1) * SA_STAGE,
            aln.0,
        );
        stage_b(
            weight,
            right,
            sb_base,
            shape,
            block_col,
            start + 32,
            s2,
            aln.1,
        );
        let f2 = ptx::cp_async_commit();
        let rb = right.add((s0 * SB64_STAGE) as usize);
        (lo, hi) = step_pair(
            lo,
            hi,
            left.add(((s0 * 2) * SA_STAGE) as usize),
            left.add(((s0 * 2 + 1) * SA_STAGE) as usize),
            rb,
            warp,
            lane,
        );
        (f0, f1) = (f1, f2);
        (s0, s1, s2) = (s1, s2, s0);
        start += 16;
    }
    f0.wait_group::<1>();
    thread::sync_threads();
    let rb0 = right.add((s0 * SB64_STAGE) as usize);
    (lo, hi) = step_pair(
        lo,
        hi,
        left.add(((s0 * 2) * SA_STAGE) as usize),
        left.add(((s0 * 2 + 1) * SA_STAGE) as usize),
        rb0,
        warp,
        lane,
    );
    f1.wait_all();
    thread::sync_threads();
    let rb1 = right.add((s1 * SB64_STAGE) as usize);
    step_pair(
        lo,
        hi,
        left.add(((s1 * 2) * SA_STAGE) as usize),
        left.add(((s1 * 2 + 1) * SA_STAGE) as usize),
        rb1,
        warp,
        lane,
    )
}

/// 3-stage single-barrier `128x64x16` TF32 Tensor Core GEMM (`43 KB` SMEM,
/// shared-B, `0 B` spill).
#[inline(always)]
pub(crate) fn turing128(
    input: &[f32],
    weight: &[f32],
    output: *mut f32,
    shape: MatmulShape,
    block_row: u32,
) {
    static mut SA: SharedArray<f32, 7680, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<f32, 3264, 16> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let block_col = thread::blockIdx_x() * 64;
    let left = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SA) };
    let right = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SB) };
    let smem = unsafe {
        (
            left,
            right,
            ptx::shared_addr(left as *const u8),
            ptx::shared_addr(right as *const u8),
        )
    };
    let aln = (
        ((input.as_ptr() as usize) & 15) == 0
            && (shape.input_offset & 3) == 0
            && (shape.input_stride & 3) == 0,
        ((weight.as_ptr() as usize) & 15) == 0
            && (shape.weight_offset & 3) == 0
            && (shape.weight_stride & 3) == 0,
    );
    let (lo, hi) = unsafe {
        wide_loop(
            input,
            weight,
            smem,
            shape,
            (block_row, block_col),
            aln,
            warp,
            lane,
        )
    };
    let row0 = block_row + (warp >> 1) * 16 + (lane >> 2);
    let col0 = block_col + (warp & 1) * 32 + ((lane & 3) << 1);
    unsafe {
        store_quad(output, shape, row0, col0, lo);
        store_quad(output, shape, row0 + 64, col0, hi);
    }
}
