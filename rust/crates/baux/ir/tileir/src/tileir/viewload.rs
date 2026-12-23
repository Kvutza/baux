//! Partition-view buffer loaders for Tile2d, Row1d, Axis1d, and Axis2d modes.

use alloc::vec;

use super::super::uop::{DType, Dim, KernelSpec, Shape};
use super::arith::dim_val;
use super::expr::{ExprCtx, ExprMode, ViewEntry, ViewKind};
use super::pool::WireType;
use super::wire::{DONE, DTHREE, DTWO, PAD_ZERO, SONE, STHREE, STWO, TypeTag, dtype_tag};
use super::writer::BodyWriter;

fn load_bcast1(
    w: &mut BodyWriter<'_>,
    pv: u64,
    idx: u64,
    dt: DType,
    tok: u64,
    dst: &[i64],
) -> (u64, u64) {
    let tag = dtype_tag(dt);
    let (raw, t1) = w.load_view(pv, &[idx], tok, &WireType::Tile(tag, vec![1]), false, 0);
    let f = w.cast_f32(raw, dt, &[1]);
    let out = if dst.len() == 2 {
        let f2 = w.emit_reshape(f, &WireType::Tile(TypeTag::F32, vec![1, 1]));
        w.maybe_bcast(f2, TypeTag::F32, &[1, 1], dst)
    } else {
        w.maybe_bcast(f, TypeTag::F32, &[1], dst)
    };
    (out, t1)
}

fn load_flat1d(
    w: &mut BodyWriter<'_>,
    pv: u64,
    idxs: &[u64],
    dt: DType,
    raw_sh: &[i64],
    blk: i64,
    tok: u64,
) -> (u64, u64) {
    let tag = dtype_tag(dt);
    let (raw, t1) = w.load_view(pv, idxs, tok, &WireType::Tile(tag, raw_sh.into()), false, 0);
    let r = if raw_sh.len() == 1 {
        raw
    } else {
        w.emit_reshape(raw, &WireType::Tile(tag, vec![blk]))
    };
    (w.cast_f32(r, dt, &[blk]), t1)
}

fn load_2dvec(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
    d: Dim,
    tile: (i64, u64, [i64; 2], [i64; 2]),
    lat: u32,
    tok: u64,
) -> (u64, u64) {
    let (len, idx, mid, dst) = tile;
    let dt = spec.bufs[buf].dtype;
    let tag = dtype_tag(dt);
    let dv = dim_val(w, spec, d);
    let tv = w.view_1d(buf as u64, tag, dv);
    let pv = w.part_view(tv, &[len as i32], tag, &DONE, &SONE, Some(PAD_ZERO));
    let (raw, t1) = w.load_view(pv, &[idx], tok, &WireType::Tile(tag, vec![len]), false, lat);
    let f = w.cast_f32(raw, dt, &[len]);
    let r = w.emit_reshape(f, &WireType::Tile(TypeTag::F32, mid.into()));
    (w.maybe_bcast(r, TypeTag::F32, &mid, &dst), t1)
}

fn load_2dmat(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
    dims: (Dim, Dim),
    tile: (i64, i64, u64, u64, u32),
    tok: u64,
) -> (u64, u64) {
    let (rm, rn) = dims;
    let (tm, tn, tile_m, tile_n, lat) = tile;
    let dt = spec.bufs[buf].dtype;
    let tag = dtype_tag(dt);
    let rm_v = dim_val(w, spec, rm);
    let rn_v = dim_val(w, spec, rn);
    let tv = w.view_2d(buf as u64, tag, rm_v, rn_v);
    let pv = w.part_view(
        tv,
        &[tm as i32, tn as i32],
        tag,
        &DTWO,
        &STWO,
        Some(PAD_ZERO),
    );
    let (raw, t1) = w.load_view(
        pv,
        &[tile_m, tile_n],
        tok,
        &WireType::Tile(tag, vec![tm, tn]),
        false,
        lat,
    );
    (w.cast_f32(raw, dt, &[tm, tn]), t1)
}

fn load_2dbatch(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
    dims: (Dim, Dim, Dim),
    tile: (Option<u64>, i64, i64, u64, u64, u32),
    tok: u64,
) -> (u64, u64) {
    let (b, rm, rn) = dims;
    let (batch, tm, tn, tile_m, tile_n, lat) = tile;
    let dt = spec.bufs[buf].dtype;
    let tag = dtype_tag(dt);
    let bv = dim_val(w, spec, b);
    let rm_v = dim_val(w, spec, rm);
    let rn_v = dim_val(w, spec, rn);
    let bi = batch.unwrap_or_else(|| w.const_i32(0));
    let tv = w.view_3d(buf as u64, tag, bv, rm_v, rn_v);
    let pv = w.part_view(
        tv,
        &[1, tm as i32, tn as i32],
        tag,
        &DTHREE,
        &STHREE,
        Some(PAD_ZERO),
    );
    let (raw, t1) = w.load_view(
        pv,
        &[bi, tile_m, tile_n],
        tok,
        &WireType::Tile(tag, vec![1, tm, tn]),
        false,
        lat,
    );
    let r = w.emit_reshape(raw, &WireType::Tile(tag, vec![tm, tn]));
    (w.cast_f32(r, dt, &[tm, tn]), t1)
}

fn load_tile2d(
    ctx: &mut ExprCtx<'_>,
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
) -> u64 {
    let ExprMode::Tile2d {
        tm,
        tn,
        cols,
        batch,
        tile_m,
        tile_n,
        lat,
        ..
    } = ctx.mode
    else {
        unreachable!("expected Tile2d");
    };
    let dt = spec.bufs[buf].dtype;
    let tag = dtype_tag(dt);
    let (val, t1) = match spec.bufs[buf].shape {
        Shape::Scalar => {
            let c0 = w.const_i32(0);
            let tv = w.tensor_view(buf as u64, tag, &[1], &[1], &[], &[]);
            let pv = w.part_view(tv, &[1], tag, &[1], &[1], Some(PAD_ZERO));
            let (raw, t1) = w.load_view(
                pv,
                &[c0],
                ctx.tok,
                &WireType::Tile(tag, vec![1]),
                false,
                lat,
            );
            let f = w.cast_f32(raw, dt, &[1]);
            let r = w.emit_reshape(f, &WireType::Tile(TypeTag::F32, vec![1, 1]));
            (w.maybe_bcast(r, TypeTag::F32, &[1, 1], &[tm, tn]), t1)
        }
        Shape::Vec(d) if d.same_in(cols, &spec.dims) => load_2dvec(
            w,
            spec,
            buf,
            d,
            (tn, tile_n, [1, tn], [tm, tn]),
            lat,
            ctx.tok,
        ),
        Shape::Vec(d) => load_2dvec(
            w,
            spec,
            buf,
            d,
            (tm, tile_m, [tm, 1], [tm, tn]),
            lat,
            ctx.tok,
        ),
        Shape::Mat(rm, rn) => load_2dmat(
            w,
            spec,
            buf,
            (rm, rn),
            (tm, tn, tile_m, tile_n, lat),
            ctx.tok,
        ),
        Shape::BatchedMat(b, rm, rn) => load_2dbatch(
            w,
            spec,
            buf,
            (b, rm, rn),
            (batch, tm, tn, tile_m, tile_n, lat),
            ctx.tok,
        ),
    };
    ctx.tok = t1;
    val
}

fn load_row1d(ctx: &mut ExprCtx<'_>, w: &mut BodyWriter<'_>, dt: DType, entry: ViewEntry) -> u64 {
    let ExprMode::Row1d {
        blk,
        row,
        col_tile,
        c0,
        ..
    } = ctx.mode
    else {
        unreachable!("expected Row1d");
    };
    let (val, t1) = match entry.kind {
        ViewKind::Scalar => load_bcast1(w, entry.pv, c0, dt, ctx.tok, &[blk]),
        ViewKind::RowVec => load_bcast1(w, entry.pv, row, dt, ctx.tok, &[blk]),
        ViewKind::ColVec => load_flat1d(w, entry.pv, &[col_tile], dt, &[blk], blk, ctx.tok),
        ViewKind::Mat2d => load_flat1d(w, entry.pv, &[row, col_tile], dt, &[1, blk], blk, ctx.tok),
        ViewKind::Batch3d => load_flat1d(
            w,
            entry.pv,
            &[c0, row, col_tile],
            dt,
            &[1, 1, blk],
            blk,
            ctx.tok,
        ),
        _ => unreachable!("unused Row1d view kind"),
    };
    ctx.tok = t1;
    val
}

fn load_axis1d(ctx: &mut ExprCtx<'_>, w: &mut BodyWriter<'_>, dt: DType, entry: ViewEntry) -> u64 {
    let ExprMode::Axis1d {
        blk,
        o,
        r,
        inner_tile,
        c0,
        ..
    } = ctx.mode
    else {
        unreachable!("expected Axis1d");
    };
    let tag = dtype_tag(dt);
    let (val, t1) = match entry.kind {
        ViewKind::Scalar => load_bcast1(w, entry.pv, c0, dt, ctx.tok, &[blk]),
        ViewKind::OuterVec => load_bcast1(w, entry.pv, o, dt, ctx.tok, &[blk]),
        ViewKind::RedVec => load_bcast1(w, entry.pv, r, dt, ctx.tok, &[blk]),
        ViewKind::InnerVec => load_flat1d(w, entry.pv, &[inner_tile], dt, &[blk], blk, ctx.tok),
        ViewKind::OuterInner => {
            load_flat1d(w, entry.pv, &[o, inner_tile], dt, &[1, blk], blk, ctx.tok)
        }
        ViewKind::OuterRed => {
            let (raw, t1) = w.load_view(
                entry.pv,
                &[o, r],
                ctx.tok,
                &WireType::Tile(tag, vec![1, 1]),
                false,
                0,
            );
            let f = w.cast_f32(raw, dt, &[1, 1]);
            let f1 = w.emit_reshape(f, &WireType::Tile(TypeTag::F32, vec![1]));
            (w.maybe_bcast(f1, TypeTag::F32, &[1], &[blk]), t1)
        }
        ViewKind::Mat2d => load_flat1d(w, entry.pv, &[r, inner_tile], dt, &[1, blk], blk, ctx.tok),
        ViewKind::Batch3d => load_flat1d(
            w,
            entry.pv,
            &[o, r, inner_tile],
            dt,
            &[1, 1, blk],
            blk,
            ctx.tok,
        ),
        _ => unreachable!("unused Axis1d view kind"),
    };
    ctx.tok = t1;
    val
}

fn load_ax2bcast(
    w: &mut BodyWriter<'_>,
    pv: u64,
    idxs: &[u64],
    dt: DType,
    shapes: (&[i64], [i64; 2], [i64; 2]),
    tok: u64,
) -> (u64, u64) {
    let (raw_sh, mid, dst) = shapes;
    let tag = dtype_tag(dt);
    let (raw, t1) = w.load_view(pv, idxs, tok, &WireType::Tile(tag, raw_sh.into()), false, 0);
    let f = w.cast_f32(raw, dt, raw_sh);
    let f2 = if raw_sh == mid {
        f
    } else {
        w.emit_reshape(f, &WireType::Tile(TypeTag::F32, mid.into()))
    };
    (w.maybe_bcast(f2, TypeTag::F32, &mid, &dst), t1)
}

fn load_axis2d(ctx: &mut ExprCtx<'_>, w: &mut BodyWriter<'_>, dt: DType, entry: ViewEntry) -> u64 {
    let ExprMode::Axis2d {
        rt,
        blk,
        o,
        r_tile,
        inner_tile,
        c0,
        ..
    } = ctx.mode
    else {
        unreachable!("expected Axis2d");
    };
    let tag = dtype_tag(dt);
    let dst = [rt, blk];
    let (val, t1) = match entry.kind {
        ViewKind::Scalar => load_bcast1(w, entry.pv, c0, dt, ctx.tok, &dst),
        ViewKind::OuterVec => load_bcast1(w, entry.pv, o, dt, ctx.tok, &dst),
        ViewKind::RedVec => {
            load_ax2bcast(w, entry.pv, &[r_tile], dt, (&[rt], [rt, 1], dst), ctx.tok)
        }
        ViewKind::InnerVec => load_ax2bcast(
            w,
            entry.pv,
            &[inner_tile],
            dt,
            (&[blk], [1, blk], dst),
            ctx.tok,
        ),
        ViewKind::OuterInner => load_ax2bcast(
            w,
            entry.pv,
            &[o, inner_tile],
            dt,
            (&[1, blk], [1, blk], dst),
            ctx.tok,
        ),
        ViewKind::OuterRed => load_ax2bcast(
            w,
            entry.pv,
            &[o, r_tile],
            dt,
            (&[1, rt], [rt, 1], dst),
            ctx.tok,
        ),
        ViewKind::Mat2d => {
            let (raw, t1) = w.load_view(
                entry.pv,
                &[r_tile, inner_tile],
                ctx.tok,
                &WireType::Tile(tag, vec![rt, blk]),
                false,
                0,
            );
            (w.cast_f32(raw, dt, &dst), t1)
        }
        ViewKind::Batch3d => {
            let (raw, t1) = w.load_view(
                entry.pv,
                &[o, r_tile, inner_tile],
                ctx.tok,
                &WireType::Tile(tag, vec![1, rt, blk]),
                false,
                0,
            );
            let r0 = w.emit_reshape(raw, &WireType::Tile(tag, vec![rt, blk]));
            (w.cast_f32(r0, dt, &dst), t1)
        }
        _ => unreachable!("unused Axis2d view kind"),
    };
    ctx.tok = t1;
    val
}

pub(super) fn load_mode(
    ctx: &mut ExprCtx<'_>,
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
) -> u64 {
    let dt = spec.bufs[buf].dtype;
    match ctx.mode {
        ExprMode::Tile2d { .. } => load_tile2d(ctx, w, spec, buf),
        ExprMode::Row1d { views, .. } => load_row1d(ctx, w, dt, views[&buf]),
        ExprMode::Axis1d { views, .. } => load_axis1d(ctx, w, dt, views[&buf]),
        ExprMode::Axis2d { views, .. } => load_axis2d(ctx, w, dt, views[&buf]),
    }
}

fn ibuf_2dvec(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
    d: Dim,
    tile: (i64, u64, [i64; 2], [i64; 2]),
    lat: u32,
    tok: u64,
) -> u64 {
    let (len, idx, mid, dst) = tile;
    let tag = dtype_tag(spec.bufs[buf].dtype);
    let dv = dim_val(w, spec, d);
    let tv = w.view_1d(buf as u64, tag, dv);
    let pv = w.part_view(tv, &[len as i32], tag, &DONE, &SONE, Some(PAD_ZERO));
    let (raw, _) = w.load_view(pv, &[idx], tok, &WireType::Tile(tag, vec![len]), false, lat);
    let r = w.emit_reshape(raw, &WireType::Tile(tag, mid.into()));
    w.maybe_bcast(r, tag, &mid, &dst)
}

pub(super) fn load_ibuf(
    ctx: &mut ExprCtx<'_>,
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
) -> Option<u64> {
    if let Some(&cached) = ctx.ibufs.get(&buf) {
        return Some(cached);
    }
    let tag = dtype_tag(spec.bufs[buf].dtype);
    let bshape = spec.bufs[buf].shape;
    let val = match ctx.mode {
        ExprMode::Row1d {
            blk,
            row,
            col_tile,
            views,
            ..
        } => {
            let entry = views.get(&buf)?;
            match entry.kind {
                ViewKind::RowVec => {
                    let (raw, _) = w.load_view(
                        entry.pv,
                        &[row],
                        ctx.read_tok,
                        &WireType::Tile(tag, vec![1]),
                        false,
                        0,
                    );
                    w.maybe_bcast(raw, tag, &[1], &[blk])
                }
                ViewKind::ColVec => {
                    let (raw, _) = w.load_view(
                        entry.pv,
                        &[col_tile],
                        ctx.read_tok,
                        &WireType::Tile(tag, vec![blk]),
                        false,
                        0,
                    );
                    raw
                }
                _ => return None,
            }
        }
        ExprMode::Tile2d {
            tm,
            tn,
            rows,
            cols,
            tile_m,
            tile_n,
            lat,
            ..
        } => match bshape {
            Shape::Vec(d) if d.same_in(cols, &spec.dims) => ibuf_2dvec(
                w,
                spec,
                buf,
                d,
                (tn, tile_n, [1, tn], [tm, tn]),
                lat,
                ctx.read_tok,
            ),
            Shape::Vec(d) if d.same_in(rows, &spec.dims) => ibuf_2dvec(
                w,
                spec,
                buf,
                d,
                (tm, tile_m, [tm, 1], [tm, tn]),
                lat,
                ctx.read_tok,
            ),
            _ => return None,
        },
        ExprMode::Axis1d { .. } | ExprMode::Axis2d { .. } => return None,
    };
    ctx.ibufs.insert(buf, val);
    Some(val)
}
