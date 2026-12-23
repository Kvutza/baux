//! Binary Tile IR emitter for `Pattern::TopK` (masked two-pass row selection).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, Expr, KernelSpec, Pattern, ReduceOp};
use super::arith::{buf_elems, dim_val, red_comb};
use super::expr::{ExprCtx, ExprMode, ViewEntry};
use super::grid::red_blk;
use super::lower::lower_expr;
use super::pool::WireType;
use super::rowview::{hoist_rowviews, row_colmask};
use super::wire::{self, TypeTag};
use super::writer::BodyWriter;

struct TopkCtx<'a> {
    val_buf: usize,
    idx_buf: usize,
    in_expr: Expr,
    op: ReduceOp,
    blk_v: u64,
    blk_l: i64,
    row: u64,
    rows_v: u64,
    cols_v: u64,
    k_v: u64,
    c0: u64,
    c1: u64,
    num_tiles: u64,
    iota_blk: u64,
    cols_blk: u64,
    id_tile: u64,
    in_views: &'a BTreeMap<usize, ViewEntry>,
}

fn load_scalar(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
    idx: u64,
    tok: u64,
) -> (u64, u64) {
    let dt = spec.bufs[buf].dtype;
    let tag = wire::dtype_tag(dt);
    let len_i32 = buf_elems(w, spec, buf);
    let z = w.splat_i32(0, &[]);
    let len_t = w.bcast_scalar(len_i32, TypeTag::I32, &[]);
    let ge0 = w.emit_cmpi(wire::PRED_GE, idx, z, &[]);
    let lt = w.emit_cmpi(wire::PRED_LT, idx, len_t, &[]);
    let i1_ty = WireType::Tile(TypeTag::I1, Vec::new());
    let mask = w.emit_andi(ge0, lt, &i1_ty);
    let ptr_b = w.bcast_ptr(buf as u64, tag, &[]);
    let ptr = w.emit_offset(ptr_b, idx, &WireType::PtrTile(tag, Vec::new()));
    let pad = w.zero_tile(dt, &[]);
    let (raw, tok1) = w.load_masked(ptr, mask, pad, tok, &WireType::Tile(tag, Vec::new()));
    (w.cast_f32(raw, dt, &[]), tok1)
}

/// Keep-mask for the current block tile: in-bounds lanes whose column index
/// was not picked in any earlier rank (picked indices live in `idx_buf`).
fn keep_mask(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    tc: &TopkCtx<'_>,
    rank: u64,
    cols: (u64, u64),
    tok: u64,
) -> (u64, u64) {
    let (col_i32, in_bounds) = cols;
    let i1_blk = WireType::Tile(TypeTag::I1, vec![tc.blk_l]);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let false0 = w.emit_cmpi(wire::PRED_LT, tc.c0, tc.c0, &[]);
    let zero_blk = w.bcast_scalar(false0, TypeTag::I1, &[tc.blk_l]);
    let out = w.emit_for(
        tc.c0,
        rank,
        tc.c1,
        &[(in_bounds, i1_blk.clone()), (tok, WireType::Token)],
        |w, prev, iter| {
            let base = w.emit_muli(tc.row, tc.k_v, &i32_0d);
            let off = w.emit_addi(base, prev, &i32_0d);
            let (raw, tok1) = load_scalar(w, spec, tc.idx_buf, off, iter[1]);
            let picked = w.emit_ftoi(raw, true, &i32_0d);
            let picked_blk = w.bcast_scalar(picked, TypeTag::I32, &[tc.blk_l]);
            let eq = w.emit_cmpi(wire::PRED_EQ, col_i32, picked_blk, &[tc.blk_l]);
            let next = w.emit_select(eq, zero_blk, iter[0], &i1_blk);
            vec![next, tok1]
        },
    );
    (out[0], out[1])
}

fn topk_load(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    tc: &TopkCtx<'_>,
    rank: u64,
    j: u64,
    tok_cur: u64,
) -> (u64, u64, u64, u64) {
    let (col_i32, in_bounds) = row_colmask(w, j, tc.blk_v, tc.blk_l, tc.iota_blk, tc.cols_blk);
    let mut ctx = ExprCtx::new(
        vec![tc.blk_l],
        ExprMode::Row1d {
            blk: tc.blk_l,
            cols_v: tc.cols_v,
            row: tc.row,
            col_tile: j,
            c0: tc.c0,
            views: tc.in_views,
        },
        tok_cur,
        None,
        None,
    );
    ctx.col_i32 = Some(col_i32);
    ctx.in_bounds = Some(in_bounds);
    let x = lower_expr(w, spec, &mut ctx, &tc.in_expr);
    let (keep, tok1) = keep_mask(w, spec, tc, rank, (col_i32, in_bounds), ctx.tok);
    (col_i32, x, keep, tok1)
}

fn topk_store(
    w: &mut BodyWriter<'_>,
    tc: &TopkCtx<'_>,
    rank: u64,
    best_val: u64,
    argidx: u64,
    tok: u64,
) -> u64 {
    let val_1 = w.emit_reshape(best_val, &WireType::Tile(TypeTag::F32, vec![1]));
    let val_11 = w.emit_reshape(val_1, &WireType::Tile(TypeTag::F32, vec![1, 1]));
    let tv_v = w.view_2d(tc.val_buf as u64, TypeTag::F32, tc.rows_v, tc.k_v);
    let pv_v = w.part_view(tv_v, &[1, 1], TypeTag::F32, &wire::DTWO, &wire::STWO, None);
    let tok1 = w.store_view(val_11, pv_v, &[tc.row, rank], tok);

    let argidx_1 = w.emit_reshape(argidx, &WireType::Tile(TypeTag::I32, vec![1]));
    let idx_1 = w.emit_itof(argidx_1, false, &WireType::Tile(TypeTag::F32, vec![1]));
    let idx_11 = w.emit_reshape(idx_1, &WireType::Tile(TypeTag::F32, vec![1, 1]));
    let tv_i = w.view_2d(tc.idx_buf as u64, TypeTag::F32, tc.rows_v, tc.k_v);
    let pv_i = w.part_view(tv_i, &[1, 1], TypeTag::F32, &wire::DTWO, &wire::STWO, None);
    w.store_view(idx_11, pv_i, &[tc.row, rank], tok1)
}

fn topk_rank(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    tc: &TopkCtx<'_>,
    rank: u64,
    tok_rank: u64,
) -> Vec<u64> {
    let acc_ty = WireType::Tile(TypeTag::F32, vec![tc.blk_l]);
    let i32_blk = WireType::Tile(TypeTag::I32, vec![tc.blk_l]);
    let i1_blk = WireType::Tile(TypeTag::I1, vec![tc.blk_l]);

    // Pass 1: masked block scan + warp reduce -> best value this rank.
    let scan1 = w.emit_for(
        tc.c0,
        tc.num_tiles,
        tc.c1,
        &[(tc.id_tile, acc_ty.clone()), (tok_rank, WireType::Token)],
        |w, j, iter| {
            let (_, x, keep, tok1) = topk_load(w, spec, tc, rank, j, iter[1]);
            let masked = w.emit_select(keep, x, tc.id_tile, &acc_ty);
            vec![red_comb(w, tc.op, iter[0], masked, &acc_ty), tok1]
        },
    );
    let best_val = w.emit_reduce(scan1[0], 0, &[], tc.op, DType::F32);
    let best_blk = w.bcast_scalar(best_val, TypeTag::F32, &[tc.blk_l]);

    // Pass 2: masked argmin scan -> smallest index attaining best_val.
    let scan2 = w.emit_for(
        tc.c0,
        tc.num_tiles,
        tc.c1,
        &[(tc.cols_blk, i32_blk.clone()), (scan1[1], WireType::Token)],
        |w, j, iter| {
            let (col_i32, x, keep, tok1) = topk_load(w, spec, tc, rank, j, iter[1]);
            let eq = w.emit_cmpf(wire::PRED_EQ, x, best_blk, &[tc.blk_l]);
            let hit = w.emit_andi(keep, eq, &i1_blk);
            let cand = w.emit_select(hit, col_i32, tc.cols_blk, &i32_blk);
            vec![w.emit_mini(iter[0], cand, &i32_blk), tok1]
        },
    );
    let argidx = w.emit_reduce(scan2[0], 0, &[], ReduceOp::Min, DType::I32);
    vec![topk_store(w, tc, rank, best_val, argidx, scan2[1])]
}

pub(super) fn emit_topk(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::TopK {
        rows,
        cols,
        k,
        largest,
        in_buf,
        val_buf,
        idx_buf,
    } = &spec.pattern
    else {
        return;
    };
    let blk = red_blk(spec.schedule);
    let (blk_i, blk_l) = (blk as i32, blk as i64);
    let (rows_v, cols_v, k_v) = (
        dim_val(w, spec, *rows),
        dim_val(w, spec, *cols),
        dim_val(w, spec, *k),
    );
    let (c0, c1, blk_v) = (w.const_i32(0), w.const_i32(1), w.const_i32(blk_i));
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let num_tiles = w.emit_divi(cols_v, blk_v, wire::ROUND_POSINF, &i32_0d);
    let in_views = hoist_rowviews(w, spec, &[*in_buf], *cols, blk_i, false);
    let op = if *largest {
        ReduceOp::Max
    } else {
        ReduceOp::Min
    };
    let tc = TopkCtx {
        val_buf: *val_buf,
        idx_buf: *idx_buf,
        in_expr: Expr::BufRowCol(*in_buf),
        op,
        blk_v,
        blk_l,
        row: pid_x,
        rows_v,
        cols_v,
        k_v,
        c0,
        c1,
        num_tiles,
        iota_blk: w.emit_iota(blk_l),
        cols_blk: w.bcast_scalar(cols_v, TypeTag::I32, &[blk_l]),
        id_tile: w.splat_f32(wire::red_id(op), &[blk_l]),
        in_views: &in_views,
    };
    let _ = w.emit_for(c0, k_v, c1, &[(tok0, WireType::Token)], |w, rank, iter| {
        topk_rank(w, spec, &tc, rank, iter[0])
    });
}
