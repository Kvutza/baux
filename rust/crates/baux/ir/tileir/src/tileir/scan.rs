//! Binary Tile IR emitter for `Pattern::Scan` (linear recurrence scan).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, KernelSpec, Pattern};
use super::arith::dim_val;
use super::grid::red_blk;
use super::pool::WireType;
use super::rowview::row_colmask;
use super::wire::{DTHREE, DTWO, PAD_ZERO, ROUND_POSINF, STHREE, STWO, TypeTag, dtype_tag};
use super::writer::BodyWriter;

struct ScanCtx {
    a_dt: DType,
    b_dt: DType,
    h_dt: DType,
    o_dt: DType,
    pv_h: u64,
    pv_a: u64,
    pv_b: u64,
    pv_o: u64,
    blk_v: u64,
    blk_l: i64,
    row: u64,
    steps_v: u64,
    c0: u64,
    c1: u64,
    iota_blk: u64,
    lane_blk: u64,
    one_f: u64,
    zero_f: u64,
}

fn scan_step(
    w: &mut BodyWriter<'_>,
    sc: &ScanCtx,
    idxs: (u64, u64),
    inb_2d: u64,
    acc_cur: u64,
    tok_cur: u64,
) -> Vec<u64> {
    let (j, t) = idxs;
    let a_tag = dtype_tag(sc.a_dt);
    let b_tag = dtype_tag(sc.b_dt);
    let o_tag = dtype_tag(sc.o_dt);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![1, sc.blk_l]);
    let (raw_a, tok_a) = w.load_view(
        sc.pv_a,
        &[sc.row, t, j],
        tok_cur,
        &WireType::Tile(a_tag, vec![1, 1, sc.blk_l]),
        false,
        0,
    );
    let a_tile = w.emit_reshape(raw_a, &WireType::Tile(a_tag, vec![1, sc.blk_l]));
    let a_f = w.cast_f32(a_tile, sc.a_dt, &[1, sc.blk_l]);
    let (raw_b, tok_b) = w.load_view(
        sc.pv_b,
        &[sc.row, t, j],
        tok_a,
        &WireType::Tile(b_tag, vec![1, 1, sc.blk_l]),
        false,
        0,
    );
    let b_tile = w.emit_reshape(raw_b, &WireType::Tile(b_tag, vec![1, sc.blk_l]));
    let b_f = w.cast_f32(b_tile, sc.b_dt, &[1, sc.blk_l]);
    let ause = w.emit_select(inb_2d, a_f, sc.one_f, &acc_ty);
    let buse = w.emit_select(inb_2d, b_f, sc.zero_f, &acc_ty);
    let acc_next = w.emit_fma(ause, acc_cur, buse, &acc_ty);
    let out_f = w.cast_from(acc_next, sc.o_dt, &[1, sc.blk_l]);
    let out_3d = w.emit_reshape(out_f, &WireType::Tile(o_tag, vec![1, 1, sc.blk_l]));
    let tok_next = w.store_view(out_3d, sc.pv_o, &[sc.row, t, j], tok_b);
    vec![acc_next, tok_next]
}

fn scan_tile(w: &mut BodyWriter<'_>, sc: &ScanCtx, j: u64, tok_cur: u64) -> Vec<u64> {
    let h_tag = dtype_tag(sc.h_dt);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![1, sc.blk_l]);
    let (_, inb_1d) = row_colmask(w, j, sc.blk_v, sc.blk_l, sc.iota_blk, sc.lane_blk);
    let inb_2d = w.emit_reshape(inb_1d, &WireType::Tile(TypeTag::I1, vec![1, sc.blk_l]));
    let (raw_h, tok1) = w.load_view(
        sc.pv_h,
        &[sc.row, j],
        tok_cur,
        &WireType::Tile(h_tag, vec![1, sc.blk_l]),
        false,
        0,
    );
    let h_f = w.cast_f32(raw_h, sc.h_dt, &[1, sc.blk_l]);
    let acc0 = w.emit_select(inb_2d, h_f, sc.zero_f, &acc_ty);
    let inner = w.emit_for(
        sc.c0,
        sc.steps_v,
        sc.c1,
        &[(acc0, acc_ty), (tok1, WireType::Token)],
        |w, t, iter| scan_step(w, sc, (j, t), inb_2d, iter[0], iter[1]),
    );
    vec![inner[1]]
}

fn scan_views(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    bufs: [usize; 4],
    dims: [u64; 3],
    blk_i: i32,
) -> [u64; 4] {
    let [a_buf, b_buf, h_buf, out_buf] = bufs;
    let [rows_v, steps_v, lane_v] = dims;
    let (a_tag, b_tag) = (
        dtype_tag(spec.bufs[a_buf].dtype),
        dtype_tag(spec.bufs[b_buf].dtype),
    );
    let (h_tag, o_tag) = (
        dtype_tag(spec.bufs[h_buf].dtype),
        dtype_tag(spec.bufs[out_buf].dtype),
    );
    let tv_h = w.view_2d(h_buf as u64, h_tag, rows_v, lane_v);
    let pv_h = w.part_view(tv_h, &[1, blk_i], h_tag, &DTWO, &STWO, Some(PAD_ZERO));
    let tv_a = w.view_3d(a_buf as u64, a_tag, rows_v, steps_v, lane_v);
    let pv_a = w.part_view(
        tv_a,
        &[1, 1, blk_i],
        a_tag,
        &DTHREE,
        &STHREE,
        Some(PAD_ZERO),
    );
    let tv_b = w.view_3d(b_buf as u64, b_tag, rows_v, steps_v, lane_v);
    let pv_b = w.part_view(
        tv_b,
        &[1, 1, blk_i],
        b_tag,
        &DTHREE,
        &STHREE,
        Some(PAD_ZERO),
    );
    let tv_o = w.view_3d(out_buf as u64, o_tag, rows_v, steps_v, lane_v);
    let pv_o = w.part_view(tv_o, &[1, 1, blk_i], o_tag, &DTHREE, &STHREE, None);
    [pv_h, pv_a, pv_b, pv_o]
}

/// Linear recurrence scan: `pid_x` is the row `r`. The outer loop walks
/// `blk`-wide lane tiles; per tile the inner loop over `t` carries the
/// accumulator tile `h_t = a_t * h_{t-1} + b_t`, seeded from `h_buf[r, :]`
/// and storing every step to `out_buf[r, t, :]`. Masked lanes pass the
/// accumulator through (`a = 1`, `b = 0`); partition views suppress their
/// out-of-range loads (zero pad) and stores.
pub(super) fn emit_scan(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::Scan {
        rows,
        steps,
        lane,
        a_buf,
        b_buf,
        h_buf,
        out_buf,
    } = &spec.pattern
    else {
        return;
    };
    let blk = red_blk(spec.schedule);
    let (blk_i, blk_l) = (blk as i32, blk as i64);
    let (rows_v, steps_v, lane_v) = (
        dim_val(w, spec, *rows),
        dim_val(w, spec, *steps),
        dim_val(w, spec, *lane),
    );
    let (c0, c1, blk_v) = (w.const_i32(0), w.const_i32(1), w.const_i32(blk_i));
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let num_tiles = w.emit_divi(lane_v, blk_v, ROUND_POSINF, &i32_0d);
    let [pv_h, pv_a, pv_b, pv_o] = scan_views(
        w,
        spec,
        [*a_buf, *b_buf, *h_buf, *out_buf],
        [rows_v, steps_v, lane_v],
        blk_i,
    );
    let sc = ScanCtx {
        a_dt: spec.bufs[*a_buf].dtype,
        b_dt: spec.bufs[*b_buf].dtype,
        h_dt: spec.bufs[*h_buf].dtype,
        o_dt: spec.bufs[*out_buf].dtype,
        pv_h,
        pv_a,
        pv_b,
        pv_o,
        blk_v,
        blk_l,
        row: pid_x,
        steps_v,
        c0,
        c1,
        iota_blk: w.emit_iota(blk_l),
        lane_blk: w.bcast_scalar(lane_v, TypeTag::I32, &[blk_l]),
        one_f: w.splat_f32(1.0, &[1, blk_l]),
        zero_f: w.splat_f32(0.0, &[1, blk_l]),
    };
    let _ = w.emit_for(
        c0,
        num_tiles,
        c1,
        &[(tok0, WireType::Token)],
        |w, j, iter| scan_tile(w, &sc, j, iter[0]),
    );
}
