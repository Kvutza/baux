use baux::semantics::muon::{Polynomial, Shape};
use cuda_device::{DisjointSlice, SharedArray, shared, thread};

use super::mma::{TilePos, ab_tile, gram_tile, mma_ab, mma_gram};
use super::ptx::{bits, flush_rect, flush_sym, half, stage_acc, tri_decode};

#[inline(always)]
fn poly_elem(gram: &[u16], a_base: usize, m: u32, c: Polynomial, gr: u32, gc: u32, sq: f32) -> u16 {
    if gr < m && gc < m {
        bits(c.c.mul_add(sq, c.b * half(gram[a_base + (gr * m + gc) as usize])))
    } else {
        0
    }
}

#[inline(always)]
fn poly_pack(
    gram: &[u16],
    a_base: usize,
    pos: TilePos,
    c: Polynomial,
    c0: [f32; 4],
    c1: [f32; 4],
) -> ([u16; 4], [u16; 4]) {
    let gr0 = pos.row0 + pos.warp_m * 16 + (pos.lane >> 2);
    let gr1 = gr0 + 8;
    let gc0 = pos.col0 + pos.warp_n * 16 + ((pos.lane & 3) << 1);
    let gc1 = gc0 + 8;
    let out0 = [
        poly_elem(gram, a_base, pos.m, c, gr0, gc0, c0[0]),
        poly_elem(gram, a_base, pos.m, c, gr0, gc0 + 1, c0[1]),
        poly_elem(gram, a_base, pos.m, c, gr1, gc0, c0[2]),
        poly_elem(gram, a_base, pos.m, c, gr1, gc0 + 1, c0[3]),
    ];
    let out1 = [
        poly_elem(gram, a_base, pos.m, c, gr0, gc1, c1[0]),
        poly_elem(gram, a_base, pos.m, c, gr0, gc1 + 1, c1[1]),
        poly_elem(gram, a_base, pos.m, c, gr1, gc1, c1[2]),
        poly_elem(gram, a_base, pos.m, c, gr1, gc1 + 1, c1[3]),
    ];
    (out0, out1)
}

#[inline(always)]
fn stepx_elem(
    x: &[u16],
    x_base: usize,
    pos: TilePos,
    c: Polynomial,
    gr: u32,
    gc: u32,
    bx: f32,
) -> u16 {
    if gr < pos.m && gc < pos.n {
        bits(c.a.mul_add(half(x[x_base + (gr * pos.n + gc) as usize]), bx))
    } else {
        0
    }
}

#[inline(always)]
fn stepx_pack(
    x: &[u16],
    x_base: usize,
    pos: TilePos,
    c: Polynomial,
    c0: [f32; 4],
    c1: [f32; 4],
) -> ([u16; 4], [u16; 4]) {
    let gr0 = pos.row0 + pos.warp_m * 16 + (pos.lane >> 2);
    let gr1 = gr0 + 8;
    let gc0 = pos.col0 + pos.warp_n * 16 + ((pos.lane & 3) << 1);
    let gc1 = gc0 + 8;
    let out0 = [
        stepx_elem(x, x_base, pos, c, gr0, gc0, c0[0]),
        stepx_elem(x, x_base, pos, c, gr0, gc0 + 1, c0[1]),
        stepx_elem(x, x_base, pos, c, gr1, gc0, c0[2]),
        stepx_elem(x, x_base, pos, c, gr1, gc0 + 1, c0[3]),
    ];
    let out1 = [
        stepx_elem(x, x_base, pos, c, gr0, gc1, c1[0]),
        stepx_elem(x, x_base, pos, c, gr0, gc1 + 1, c1[1]),
        stepx_elem(x, x_base, pos, c, gr1, gc1, c1[2]),
        stepx_elem(x, x_base, pos, c, gr1, gc1 + 1, c1[3]),
    ];
    (out0, out1)
}

#[inline(always)]
pub(super) fn gram(x: &[u16], out: &mut DisjointSlice<u16>, shape: Shape) {
    static mut SA: SharedArray<u16, { 32 * 24 }, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, { 32 * 24 }, 16> = SharedArray::UNINIT;
    static mut MIRROR: SharedArray<u16, { 32 * 33 }> = SharedArray::UNINIT;
    let tri = {
        let count = (shape.rows + 31) / 32;
        count * (count + 1) / 2
    };
    let group = thread::blockIdx_x();
    let batch = group / tri;
    if batch >= shape.batch {
        return;
    }
    let (tr, tc) = tri_decode(group % tri);
    let pos = TilePos::new(shape.rows, shape.cols, tr * 32, tc * 32);
    let sa = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SA) };
    let sb = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SB) };
    let sa_base = unsafe { shared::cvta_generic_to_shared_u32(sa as *const u8) };
    let sb_base = unsafe { shared::cvta_generic_to_shared_u32(sb as *const u8) };
    let x_base = (batch as usize) * (pos.m as usize) * (pos.n as usize);

    let mut c0 = [0.0_f32; 4];
    let mut c1 = [0.0_f32; 4];
    let mut k0 = 0u32;
    while k0 < pos.n {
        unsafe { gram_tile(x, x_base, sa, sb, pos, k0) };
        thread::sync_threads();
        (c0, c1) = unsafe { mma_gram(sa_base, sb_base, pos, c0, c1) };
        thread::sync_threads();
        k0 += 16;
    }
    let mirror = unsafe { SharedArray::as_raw_mut_ptr(&raw mut MIRROR) };
    unsafe {
        stage_acc(
            mirror,
            pos.warp_m,
            pos.warp_n,
            pos.lane,
            [bits(c0[0]), bits(c0[1]), bits(c0[2]), bits(c0[3])],
            [bits(c1[0]), bits(c1[1]), bits(c1[2]), bits(c1[3])],
        );
        thread::sync_threads();
        let dst = out
            .as_mut_ptr()
            .add((batch as usize) * (pos.m as usize) * (pos.m as usize));
        flush_sym(mirror, dst, pos.tid, pos.m, tr, tc);
    }
}

#[inline(always)]
pub(super) fn poly(gram: &[u16], out: &mut DisjointSlice<u16>, shape: Shape, c: Polynomial) {
    static mut SA: SharedArray<u16, { 32 * 24 }, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, { 16 * 40 }, 16> = SharedArray::UNINIT;
    static mut MIRROR: SharedArray<u16, { 32 * 33 }> = SharedArray::UNINIT;
    let tri = {
        let count = (shape.rows + 31) / 32;
        count * (count + 1) / 2
    };
    let group = thread::blockIdx_x();
    let batch = group / tri;
    if batch >= shape.batch {
        return;
    }
    let (tr, tc) = tri_decode(group % tri);
    let pos = TilePos::new(shape.rows, shape.rows, tr * 32, tc * 32);
    let sa = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SA) };
    let sb = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SB) };
    let sa_base = unsafe { shared::cvta_generic_to_shared_u32(sa as *const u8) };
    let sb_base = unsafe { shared::cvta_generic_to_shared_u32(sb as *const u8) };
    let a_base = (batch as usize) * (pos.m as usize) * (pos.m as usize);

    let mut c0 = [0.0_f32; 4];
    let mut c1 = [0.0_f32; 4];
    let mut k0 = 0u32;
    while k0 < pos.m {
        unsafe { ab_tile(gram, a_base, gram, a_base, sa, sb, pos, k0) };
        thread::sync_threads();
        (c0, c1) = unsafe { mma_ab(sa_base, sb_base, pos, c0, c1) };
        thread::sync_threads();
        k0 += 16;
    }
    let (out0, out1) = poly_pack(gram, a_base, pos, c, c0, c1);
    let mirror = unsafe { SharedArray::as_raw_mut_ptr(&raw mut MIRROR) };
    unsafe {
        stage_acc(mirror, pos.warp_m, pos.warp_n, pos.lane, out0, out1);
        thread::sync_threads();
        flush_sym(mirror, out.as_mut_ptr().add(a_base), pos.tid, pos.m, tr, tc);
    }
}

#[inline(always)]
pub(super) fn stepx(
    poly_in: &[u16],
    x: &[u16],
    next: &mut DisjointSlice<u16>,
    shape: Shape,
    c: Polynomial,
) {
    static mut SA: SharedArray<u16, { 32 * 24 }, 16> = SharedArray::UNINIT;
    static mut SB: SharedArray<u16, { 16 * 40 }, 16> = SharedArray::UNINIT;
    static mut MIRROR: SharedArray<u16, { 32 * 33 }> = SharedArray::UNINIT;
    let cols_t = shape.cols.div_ceil(32);
    let tiles = shape.rows.div_ceil(32) * cols_t;
    let group = thread::blockIdx_x();
    let batch = group / tiles;
    if batch >= shape.batch {
        return;
    }
    let local = group % tiles;
    let pos = TilePos::new(
        shape.rows,
        shape.cols,
        (local / cols_t) * 32,
        (local % cols_t) * 32,
    );
    let sa = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SA) };
    let sb = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SB) };
    let sa_base = unsafe { shared::cvta_generic_to_shared_u32(sa as *const u8) };
    let sb_base = unsafe { shared::cvta_generic_to_shared_u32(sb as *const u8) };
    let b_base = (batch as usize) * (pos.m as usize) * (pos.m as usize);
    let x_base = (batch as usize) * (pos.m as usize) * (pos.n as usize);

    let mut c0 = [0.0_f32; 4];
    let mut c1 = [0.0_f32; 4];
    let mut k0 = 0u32;
    while k0 < pos.m {
        unsafe { ab_tile(poly_in, b_base, x, x_base, sa, sb, pos, k0) };
        thread::sync_threads();
        (c0, c1) = unsafe { mma_ab(sa_base, sb_base, pos, c0, c1) };
        thread::sync_threads();
        k0 += 16;
    }
    let (out0, out1) = stepx_pack(x, x_base, pos, c, c0, c1);
    let mirror = unsafe { SharedArray::as_raw_mut_ptr(&raw mut MIRROR) };
    unsafe {
        stage_acc(mirror, pos.warp_m, pos.warp_n, pos.lane, out0, out1);
        thread::sync_threads();
        flush_rect(
            mirror,
            next.as_mut_ptr().add(x_base),
            pos.tid,
            pos.m,
            pos.n,
            pos.row0,
            pos.col0,
        );
    }
}
