//! Binary Tile IR emitter for `Pattern::SegmentReduce`.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, Dim, Expr, KernelSpec, Pattern, ReduceOp};
use super::arith::{dim_val, red_comb};
use super::expr::{ExprCtx, ExprMode};
use super::grid::red_blk;
use super::lower::lower_expr;
use super::mem::read_i32;
use super::pool::WireType;
use super::rowview::store_rowval;
use super::wire::{self, TypeTag};
use super::writer::BodyWriter;

struct SegCtx<'a> {
    segments: Dim,
    lane: Dim,
    op: ReduceOp,
    map_in: &'a Expr,
    blk_v: u64,
    blk_l: i64,
    row: u64,
    seg_v: u64,
    lane_v: u64,
    iota_blk: u64,
    span_blk: u64,
    lo_blk: u64,
    row_2d: u64,
    id_tile: u64,
}

fn seg_step(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    sc: &SegCtx<'_>,
    j: u64,
    acc_cur: u64,
    tok_cur: u64,
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let i32_1d = WireType::Tile(TypeTag::I32, vec![sc.blk_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![1, sc.blk_l]);
    let k_base = w.emit_muli(j, sc.blk_v, &i32_0d);
    let k_bcast = w.bcast_scalar(k_base, TypeTag::I32, &[sc.blk_l]);
    let k_1d = w.emit_addi(k_bcast, sc.iota_blk, &i32_1d);
    let inb_1d = w.emit_cmpi(wire::PRED_LT, k_1d, sc.span_blk, &[sc.blk_l]);
    let flat_1d = w.emit_addi(sc.lo_blk, k_1d, &i32_1d);
    let col_2d = w.emit_reshape(k_1d, &WireType::Tile(TypeTag::I32, vec![1, sc.blk_l]));
    let idx_2d = w.emit_reshape(flat_1d, &WireType::Tile(TypeTag::I32, vec![1, sc.blk_l]));
    let inb_2d = w.emit_reshape(inb_1d, &WireType::Tile(TypeTag::I1, vec![1, sc.blk_l]));
    let mut ctx = ExprCtx::new(
        vec![1, sc.blk_l],
        ExprMode::Tile2d {
            tm: 1,
            tn: sc.blk_l,
            rows: sc.segments,
            cols: sc.lane,
            m_v: sc.seg_v,
            n_v: sc.lane_v,
            batch: None,
            tile_m: sc.row,
            tile_n: j,
            lat: 0,
        },
        tok_cur,
        None,
        None,
    );
    ctx.row_i32 = Some(sc.row_2d);
    ctx.col_i32 = Some(col_2d);
    ctx.idx_i32 = Some(idx_2d);
    ctx.in_bounds = Some(inb_2d);
    let mapped = lower_expr(w, spec, &mut ctx, sc.map_in);
    let masked = w.emit_select(inb_2d, mapped, sc.id_tile, &acc_ty);
    let acc_next = red_comb(w, sc.op, acc_cur, masked, &acc_ty);
    vec![acc_next, ctx.tok]
}

fn seg_span(
    w: &mut BodyWriter<'_>,
    off_buf: usize,
    row: u64,
    c1: u64,
    blk_v: u64,
    tok0: u64,
) -> (u64, u64, u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let (lo, tok1) = read_i32(w, off_buf as u64, row, tok0);
    let hi_idx = w.emit_addi(row, c1, &i32_0d);
    let (hi, tok2) = read_i32(w, off_buf as u64, hi_idx, tok1);
    let span = w.emit_subi(hi, lo, &i32_0d);
    let num_tiles = w.emit_divi(span, blk_v, wire::ROUND_POSINF, &i32_0d);
    (lo, span, num_tiles, tok2)
}

pub(super) fn emit_segment(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::SegmentReduce {
        segments,
        lane,
        op,
        map_in,
        off_buf,
        out_buf,
    } = &spec.pattern
    else {
        return;
    };
    let blk = red_blk(spec.schedule);
    let blk_l = blk as i64;
    let (seg_v, lane_v) = (dim_val(w, spec, *segments), dim_val(w, spec, *lane));
    let (c0, c1, blk_v) = (w.const_i32(0), w.const_i32(1), w.const_i32(blk as i32));
    let (lo, span, num_tiles, tok2) = seg_span(w, *off_buf, pid_x, c1, blk_v, tok0);

    let sc = SegCtx {
        segments: *segments,
        lane: *lane,
        op: *op,
        map_in,
        blk_v,
        blk_l,
        row: pid_x,
        seg_v,
        lane_v,
        iota_blk: w.emit_iota(blk_l),
        span_blk: w.bcast_scalar(span, TypeTag::I32, &[blk_l]),
        lo_blk: w.bcast_scalar(lo, TypeTag::I32, &[blk_l]),
        row_2d: w.bcast_scalar(pid_x, TypeTag::I32, &[1, blk_l]),
        id_tile: w.splat_f32(wire::red_id(*op), &[1, blk_l]),
    };
    let acc_ty = WireType::Tile(TypeTag::F32, vec![1, blk_l]);
    let loop1 = w.emit_for(
        c0,
        num_tiles,
        c1,
        &[(sc.id_tile, acc_ty), (tok2, WireType::Token)],
        |w, j, iter| seg_step(w, spec, &sc, j, iter[0], iter[1]),
    );
    let red = w.emit_reduce(loop1[0], 1, &[1], *op, DType::F32);
    let _ = store_rowval(w, spec, *out_buf, red, pid_x, c0, loop1[1]);
}
