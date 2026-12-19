//! Binary Tile IR emitter for `Pattern::RowReduce`.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape};
use super::arith::{dim_val, red_comb};
use super::expr::{ExprCtx, ExprMode, collect_bufs, collect_rloads};
use super::grid::red_blk;
use super::lower::lower_expr;
use super::pool::WireType;
use super::rowview::{hoist_rowviews, row_colmask, store_rowval};
use super::wire::{self, TypeTag};
use super::writer::BodyWriter;

struct RowMeta {
    cols: Dim,
    blk_i: i32,
    blk_l: i64,
    row: u64,
    m_v: u64,
    cols_v: u64,
    c0: u64,
    c1: u64,
    blk_v: u64,
    num_tiles: u64,
}

fn emit_scalarpost(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    rm: &RowMeta,
    posts: &[(usize, &Expr)],
    red_1: u64,
    mut tok: u64,
) -> u64 {
    let mut s_bufs = Vec::new();
    for &(_, expr) in posts {
        collect_bufs(expr, &mut s_bufs);
    }
    let s_views = hoist_rowviews(w, spec, &s_bufs, rm.cols, 1, true);
    let mut ctx = ExprCtx::new(
        vec![1],
        ExprMode::Row1d {
            blk: 1,
            cols_v: rm.cols_v,
            row: rm.row,
            col_tile: rm.c0,
            c0: rm.c0,
            views: &s_views,
        },
        tok,
        Some(red_1),
        None,
    );
    let mut pend = Vec::with_capacity(posts.len());
    for &(dst, expr) in posts {
        pend.push((dst, lower_expr(w, spec, &mut ctx, expr)));
    }
    tok = ctx.tok;
    for (dst, val_f32) in pend {
        let dt = spec.bufs[dst].dtype;
        let tag = wire::dtype_tag(dt);
        let out = w.cast_from(val_f32, dt, &[1]);
        match spec.bufs[dst].shape {
            Shape::Scalar => {
                let tv = w.tensor_view(dst as u64, tag, &[1], &[1], &[], &[]);
                let pv = w.part_view(tv, &[1], tag, &[1], &[1], None);
                tok = w.store_view(out, pv, &[rm.c0], tok);
            }
            Shape::Vec(d) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(dst as u64, tag, dv);
                let pv = w.part_view(tv, &[1], tag, &wire::DONE, &wire::SONE, None);
                tok = w.store_view(out, pv, &[rm.row], tok);
            }
            _ => {
                let tv = w.view_1d(dst as u64, tag, rm.m_v);
                let pv = w.part_view(tv, &[1], tag, &wire::DONE, &wire::SONE, None);
                tok = w.store_view(out, pv, &[rm.row], tok);
            }
        }
    }
    tok
}

fn elem_dstviews(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    posts: &[(usize, &Expr)],
    blk_i: i32,
) -> Vec<(usize, u64)> {
    let mut dst_views = Vec::with_capacity(posts.len());
    for &(dst, _) in posts {
        let tag = wire::dtype_tag(spec.bufs[dst].dtype);
        let pv = match spec.bufs[dst].shape {
            Shape::Mat(rm, rn) => {
                let (rm_v, rn_v) = (dim_val(w, spec, rm), dim_val(w, spec, rn));
                let tv = w.view_2d(dst as u64, tag, rm_v, rn_v);
                w.part_view(tv, &[1, blk_i], tag, &wire::DTWO, &wire::STWO, None)
            }
            Shape::Vec(d) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(dst as u64, tag, dv);
                w.part_view(tv, &[blk_i], tag, &wire::DONE, &wire::SONE, None)
            }
            Shape::BatchedMat(bd, rm, rn) => {
                let (bv, rm_v, rn_v) = (
                    dim_val(w, spec, bd),
                    dim_val(w, spec, rm),
                    dim_val(w, spec, rn),
                );
                let tv = w.view_3d(dst as u64, tag, bv, rm_v, rn_v);
                w.part_view(tv, &[1, 1, blk_i], tag, &wire::DTHREE, &wire::STHREE, None)
            }
            Shape::Scalar => {
                let tv = w.tensor_view(dst as u64, tag, &[1], &[1], &[], &[]);
                w.part_view(tv, &[1], tag, &[1], &[1], None)
            }
        };
        dst_views.push((dst, pv));
    }
    dst_views
}

fn emit_elempost(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    rm: &RowMeta,
    posts: &[(usize, &Expr)],
    red_1: u64,
    tok: u64,
) {
    let mut p_bufs = Vec::new();
    for &(_, expr) in posts {
        collect_bufs(expr, &mut p_bufs);
    }
    let p_views = hoist_rowviews(w, spec, &p_bufs, rm.cols, rm.blk_i, false);
    let dst_views = elem_dstviews(w, spec, posts, rm.blk_i);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![rm.blk_l]);
    let red_blk = w.emit_bcast(red_1, &acc_ty);
    let _ = w.emit_for(
        rm.c0,
        rm.num_tiles,
        rm.c1,
        &[(tok, WireType::Token)],
        |w, j, iter| {
            let mut ctx = ExprCtx::new(
                vec![rm.blk_l],
                ExprMode::Row1d {
                    blk: rm.blk_l,
                    cols_v: rm.cols_v,
                    row: rm.row,
                    col_tile: j,
                    c0: rm.c0,
                    views: &p_views,
                },
                iter[0],
                Some(red_blk),
                None,
            );
            let mut pend = Vec::with_capacity(posts.len());
            for &(dst, expr) in posts {
                pend.push((dst, lower_expr(w, spec, &mut ctx, expr)));
            }
            let mut tok_i = ctx.tok;
            for ((dst, val_f32), &(_, pv)) in pend.into_iter().zip(&dst_views) {
                let dt = spec.bufs[dst].dtype;
                let tag = wire::dtype_tag(dt);
                let out = w.cast_from(val_f32, dt, &[rm.blk_l]);
                match spec.bufs[dst].shape {
                    Shape::Mat(..) => {
                        let out_2d = w.emit_reshape(out, &WireType::Tile(tag, vec![1, rm.blk_l]));
                        tok_i = w.store_view(out_2d, pv, &[rm.row, j], tok_i);
                    }
                    Shape::Vec(_) => tok_i = w.store_view(out, pv, &[j], tok_i),
                    Shape::BatchedMat(..) => {
                        let out_3d =
                            w.emit_reshape(out, &WireType::Tile(tag, vec![1, 1, rm.blk_l]));
                        tok_i = w.store_view(out_3d, pv, &[rm.c0, rm.row, j], tok_i);
                    }
                    Shape::Scalar => {}
                }
            }
            vec![tok_i]
        },
    );
}

type PostPair<'a> = (Vec<(usize, &'a Expr)>, Vec<(usize, &'a Expr)>);

fn split_posts<'a>(
    spec: &KernelSpec,
    rows: Dim,
    cols: Dim,
    post: &'a [(usize, Expr)],
) -> PostPair<'a> {
    let mut scalar_posts = Vec::new();
    let mut elem_posts = Vec::new();
    for (dst, expr) in post {
        let is_elem = match spec.bufs[*dst].shape {
            Shape::Mat(..) | Shape::BatchedMat(..) => true,
            Shape::Vec(d) => d.same_in(cols, &spec.dims) && !d.same_in(rows, &spec.dims),
            Shape::Scalar => false,
        };
        if is_elem {
            elem_posts.push((*dst, expr));
        } else {
            scalar_posts.push((*dst, expr));
        }
    }
    (scalar_posts, elem_posts)
}

fn rowred_scan(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    rm: &RowMeta,
    rows: Dim,
    op: ReduceOp,
    map_in: &Expr,
    tok0: u64,
) -> (u64, u64) {
    let mut in_bufs = Vec::new();
    collect_bufs(map_in, &mut in_bufs);
    collect_rloads(map_in, spec, rows, rm.cols, &mut in_bufs);
    let in_views = hoist_rowviews(w, spec, &in_bufs, rm.cols, rm.blk_i, false);
    let iota_blk = w.emit_iota(rm.blk_l);
    let cols_blk = w.bcast_scalar(rm.cols_v, TypeTag::I32, &[rm.blk_l]);
    let id_tile = w.splat_f32(wire::red_id(op), &[rm.blk_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![rm.blk_l]);

    let loop1 = w.emit_for(
        rm.c0,
        rm.num_tiles,
        rm.c1,
        &[(id_tile, acc_ty.clone()), (tok0, WireType::Token)],
        |w, j, iter| {
            let (col_i32, in_bounds) = row_colmask(w, j, rm.blk_v, rm.blk_l, iota_blk, cols_blk);
            let mut ctx = ExprCtx::new(
                vec![rm.blk_l],
                ExprMode::Row1d {
                    blk: rm.blk_l,
                    cols_v: rm.cols_v,
                    row: rm.row,
                    col_tile: j,
                    c0: rm.c0,
                    views: &in_views,
                },
                iter[1],
                None,
                None,
            );
            ctx.col_i32 = Some(col_i32);
            ctx.in_bounds = Some(in_bounds);
            let mapped = lower_expr(w, spec, &mut ctx, map_in);
            let masked = w.emit_select(in_bounds, mapped, id_tile, &acc_ty);
            vec![red_comb(w, op, iter[0], masked, &acc_ty), ctx.tok]
        },
    );
    let red = w.emit_reduce(loop1[0], 0, &[], op, DType::F32);
    let red_1 = w.emit_reshape(red, &WireType::Tile(TypeTag::F32, vec![1]));
    (red_1, loop1[1])
}

pub(super) fn emit_rowred(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::RowReduce {
        rows,
        cols,
        op,
        map_in,
        out_buf,
        post,
    } = &spec.pattern
    else {
        return;
    };
    let blk = red_blk(spec.schedule);
    let (blk_i, blk_l) = (blk as i32, blk as i64);
    let (m_v, cols_v) = (dim_val(w, spec, *rows), dim_val(w, spec, *cols));
    let (c0, c1, blk_v) = (w.const_i32(0), w.const_i32(1), w.const_i32(blk_i));
    let num_tiles = w.emit_divi(
        cols_v,
        blk_v,
        wire::ROUND_POSINF,
        &WireType::Tile(TypeTag::I32, Vec::new()),
    );
    let rm = RowMeta {
        cols: *cols,
        blk_i,
        blk_l,
        row: pid_x,
        m_v,
        cols_v,
        c0,
        c1,
        blk_v,
        num_tiles,
    };
    let (red_1, tok1) = rowred_scan(w, spec, &rm, *rows, *op, map_in, tok0);
    let mut tok = store_rowval(w, spec, *out_buf, red_1, pid_x, c0, tok1);
    let (scalar_posts, elem_posts) = split_posts(spec, *rows, *cols, post);
    if !scalar_posts.is_empty() {
        tok = emit_scalarpost(w, spec, &rm, &scalar_posts, red_1, tok);
    }
    if !elem_posts.is_empty() {
        emit_elempost(w, spec, &rm, &elem_posts, red_1, tok);
    }
}
