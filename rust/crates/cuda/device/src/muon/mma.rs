use cuda_device::{thread, wmma};

use super::ptx::mma_f16;

#[derive(Clone, Copy)]
pub(super) struct TilePos {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) row0: u32,
    pub(super) col0: u32,
    pub(super) tid: u32,
    pub(super) warp_m: u32,
    pub(super) warp_n: u32,
    pub(super) lane: u32,
}

impl TilePos {
    #[inline(always)]
    pub(super) fn new(m: u32, n: u32, row0: u32, col0: u32) -> Self {
        let tid = thread::threadIdx_x();
        let warp = tid >> 5;
        Self {
            m,
            n,
            row0,
            col0,
            tid,
            warp_m: warp >> 1,
            warp_n: warp & 1,
            lane: tid & 31,
        }
    }
}

#[inline(always)]
pub(super) unsafe fn gram_tile(
    x: &[u16],
    x_base: usize,
    sa: *mut u16,
    sb: *mut u16,
    pos: TilePos,
    k0: u32,
) {
    let mut step = 0u32;
    while step < 4 {
        let idx = pos.tid + step * 128;
        let lr = idx >> 4;
        let lc = idx & 15;
        let gk = k0 + lc;
        let gr_a = pos.row0 + lr;
        let av = if gr_a < pos.m && gk < pos.n {
            x[x_base + (gr_a * pos.n + gk) as usize]
        } else {
            0
        };
        let gr_b = pos.col0 + lr;
        let bv = if gr_b < pos.m && gk < pos.n {
            x[x_base + (gr_b * pos.n + gk) as usize]
        } else {
            0
        };
        sa.add((lr * 24 + lc) as usize).write(av);
        sb.add((lr * 24 + lc) as usize).write(bv);
        step += 1;
    }
}

#[inline(always)]
pub(super) unsafe fn mma_gram(
    sa_base: u32,
    sb_base: u32,
    pos: TilePos,
    mut c0: [f32; 4],
    mut c1: [f32; 4],
) -> ([f32; 4], [f32; 4]) {
    let a_row = pos.warp_m * 16 + (pos.lane & 15);
    let b_row = pos.warp_n * 16 + (pos.lane & 15);
    let mut ks = 0u32;
    while ks < 2 {
        let k_off = ks * 8;
        let a_frag = wmma::ldmatrix_x2_shared_u32(sa_base + (a_row * 24 + k_off) * 2);
        let [b0, b1] = wmma::ldmatrix_x2_shared_u32(sb_base + (b_row * 24 + k_off) * 2);
        c0 = mma_f16(c0, a_frag, b0);
        c1 = mma_f16(c1, a_frag, b1);
        ks += 1;
    }
    (c0, c1)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn ab_tile(
    a: &[u16],
    a_base: usize,
    b: &[u16],
    b_base: usize,
    sa: *mut u16,
    sb: *mut u16,
    pos: TilePos,
    k0: u32,
) {
    let mut step = 0u32;
    while step < 4 {
        let idx = pos.tid + step * 128;
        let lr_a = idx >> 4;
        let lc_a = idx & 15;
        let gr_a = pos.row0 + lr_a;
        let gk_a = k0 + lc_a;
        let av = if gr_a < pos.m && gk_a < pos.m {
            a[a_base + (gr_a * pos.m + gk_a) as usize]
        } else {
            0
        };
        let lr_b = idx >> 5;
        let lc_b = idx & 31;
        let gk_b = k0 + lr_b;
        let gc_b = pos.col0 + lc_b;
        let bv = if gk_b < pos.m && gc_b < pos.n {
            b[b_base + (gk_b * pos.n + gc_b) as usize]
        } else {
            0
        };
        sa.add((lr_a * 24 + lc_a) as usize).write(av);
        sb.add((lr_b * 40 + lc_b) as usize).write(bv);
        step += 1;
    }
}

#[inline(always)]
pub(super) unsafe fn mma_ab(
    sa_base: u32,
    sb_base: u32,
    pos: TilePos,
    mut c0: [f32; 4],
    mut c1: [f32; 4],
) -> ([f32; 4], [f32; 4]) {
    let a_row = pos.warp_m * 16 + (pos.lane & 15);
    let sub = pos.lane & 15;
    let b_sub_r = sub & 7;
    let b_sub_c = pos.warp_n * 16 + ((sub >> 3) << 3);
    let mut ks = 0u32;
    while ks < 2 {
        let k_off = ks * 8;
        let a_frag = wmma::ldmatrix_x2_shared_u32(sa_base + (a_row * 24 + k_off) * 2);
        let [b0, b1] =
            wmma::ldmatrix_x2_trans_shared_u32(sb_base + ((k_off + b_sub_r) * 40 + b_sub_c) * 2);
        c0 = mma_f16(c0, a_frag, b0);
        c1 = mma_f16(c1, a_frag, b1);
        ks += 1;
    }
    (c0, c1)
}
