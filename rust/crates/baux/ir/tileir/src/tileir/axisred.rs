//! Binary Tile IR emitter for `Pattern::AxisReduce`.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape};
use super::arith::{dim_val, red_comb};
use super::expr::{ExprCtx, ExprMode, ViewEntry, ViewKind, collect_bufs};
use super::grid::axis_blk;
use super::lower::lower_expr;
use super::pool::WireType;
use super::wire::{self, TypeTag};
use super::writer::BodyWriter;

struct AxisCtx {
    rt_l: i64,
    blk_i: i32,
    blk_l: i64,
    nr: u64,
    ni: u64,
    o: u64,
    inner_tile: u64,
    c0: u64,
    c1: u64,
}

fn axis_viewone(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    b: usize,
    dims: (Dim, Dim, Dim),
    tiles: (i32, i32),
) -> ViewEntry {
    let (outer, reduce, inner) = dims;
    let tag = wire::dtype_tag(spec.bufs[b].dtype);
    let pad = Some(wire::PAD_ZERO);
    match spec.bufs[b].shape {
        Shape::Scalar => {
            let tv = w.tensor_view(b as u64, tag, &[1], &[1], &[], &[]);
            ViewEntry {
                pv: w.part_view(tv, &[1], tag, &[1], &[1], pad),
                kind: ViewKind::Scalar,
            }
        }
        Shape::Vec(d) => {
            let n_v = dim_val(w, spec, d);
            let tv = w.view_1d(b as u64, tag, n_v);
            let (tw, kind) = if d.same_in(inner, &spec.dims) {
                (tiles.1, ViewKind::InnerVec)
            } else if d.same_in(reduce, &spec.dims) {
                (tiles.0, ViewKind::RedVec)
            } else {
                (1, ViewKind::OuterVec)
            };
            ViewEntry {
                pv: w.part_view(tv, &[tw], tag, &wire::DONE, &wire::SONE, pad),
                kind,
            }
        }
        Shape::Mat(a, d) if a == outer && d == inner => {
            let (av, dv) = (dim_val(w, spec, a), dim_val(w, spec, d));
            let tv = w.view_2d(b as u64, tag, av, dv);
            ViewEntry {
                pv: w.part_view(tv, &[1, tiles.1], tag, &wire::DTWO, &wire::STWO, pad),
                kind: ViewKind::OuterInner,
            }
        }
        Shape::Mat(a, d) if a.same_in(outer, &spec.dims) && d.same_in(reduce, &spec.dims) => {
            let (av, dv) = (dim_val(w, spec, a), dim_val(w, spec, d));
            let tv = w.tensor_view(b as u64, tag, &wire::DTWO, &wire::STWO, &[av, dv], &[dv]);
            ViewEntry {
                pv: w.part_view(tv, &[1, tiles.0], tag, &wire::DTWO, &wire::STWO, pad),
                kind: ViewKind::OuterRed,
            }
        }
        Shape::Mat(a, d) => {
            let (av, dv) = (dim_val(w, spec, a), dim_val(w, spec, d));
            let tv = w.view_2d(b as u64, tag, av, dv);
            ViewEntry {
                pv: w.part_view(tv, &[tiles.0, tiles.1], tag, &wire::DTWO, &wire::STWO, pad),
                kind: ViewKind::Mat2d,
            }
        }
        Shape::BatchedMat(bd, rm, rn) => {
            let (bv, rm_v, rn_v) = (
                dim_val(w, spec, bd),
                dim_val(w, spec, rm),
                dim_val(w, spec, rn),
            );
            let tv = w.view_3d(b as u64, tag, bv, rm_v, rn_v);
            ViewEntry {
                pv: w.part_view(
                    tv,
                    &[1, tiles.0, tiles.1],
                    tag,
                    &wire::DTHREE,
                    &wire::STHREE,
                    pad,
                ),
                kind: ViewKind::Batch3d,
            }
        }
    }
}

fn hoist_axisviews(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    in_bufs: &[usize],
    dims: (Dim, Dim, Dim),
    tiles: (i32, i32),
) -> BTreeMap<usize, ViewEntry> {
    let mut views = BTreeMap::new();
    for &b in in_bufs {
        views.insert(b, axis_viewone(w, spec, b, dims, tiles));
    }
    views
}

fn axis_loop2d(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    ax: &AxisCtx,
    ops: &[ReduceOp],
    map_in: &[Expr],
    views: &BTreeMap<usize, ViewEntry>,
    tok0: u64,
) -> (Vec<u64>, u64) {
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ax.rt_l, ax.blk_l]);
    let mut inits = Vec::with_capacity(ops.len() + 1);
    for &rop in ops {
        inits.push((
            w.splat_f32(wire::red_id(rop), &[ax.rt_l, ax.blk_l]),
            acc_ty.clone(),
        ));
    }
    inits.push((tok0, WireType::Token));
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let rt_c = w.const_i32(ax.rt_l as i32);
    let n_rt = w.emit_divi(ax.nr, rt_c, wire::ROUND_POSINF, &i32_0d);
    let nr_b = w.bcast_scalar(ax.nr, TypeTag::I32, &[ax.rt_l]);
    let r_iota = w.emit_iota(ax.rt_l);
    let fin = w.emit_for(ax.c0, n_rt, ax.c1, &inits, |w, r_tile, iter| {
        let r_base = w.emit_muli(r_tile, rt_c, &i32_0d);
        let r_base_b = w.bcast_scalar(r_base, TypeTag::I32, &[ax.rt_l]);
        let r_idx = w.emit_addi(
            r_base_b,
            r_iota,
            &WireType::Tile(TypeTag::I32, vec![ax.rt_l]),
        );
        let r_ok1 = w.emit_cmpi(wire::PRED_LT, r_idx, nr_b, &[ax.rt_l]);
        let r_ok2 = w.emit_reshape(r_ok1, &WireType::Tile(TypeTag::I1, vec![ax.rt_l, 1]));
        let r_ok = w.maybe_bcast(r_ok2, TypeTag::I1, &[ax.rt_l, 1], &[ax.rt_l, ax.blk_l]);
        let mut ctx = ExprCtx::new(
            vec![ax.rt_l, ax.blk_l],
            ExprMode::Axis2d {
                rt: ax.rt_l,
                blk: ax.blk_l,
                nr: ax.nr,
                ni: ax.ni,
                o: ax.o,
                r_tile,
                inner_tile: ax.inner_tile,
                c0: ax.c0,
                views,
            },
            iter[ops.len()],
            None,
            None,
        );
        let mut next = Vec::with_capacity(ops.len() + 1);
        for (i, (&rop, expr)) in ops.iter().zip(map_in).enumerate() {
            let v = lower_expr(w, spec, &mut ctx, expr);
            let id_t = w.splat_f32(wire::red_id(rop), &[ax.rt_l, ax.blk_l]);
            let v_ok = w.emit_select(r_ok, v, id_t, &acc_ty);
            next.push(red_comb(w, rop, iter[i], v_ok, &acc_ty));
        }
        next.push(ctx.tok);
        next
    });
    let mut flat = Vec::with_capacity(ops.len());
    for (i, &rop) in ops.iter().enumerate() {
        flat.push(w.emit_reduce(fin[i], 0, &[ax.blk_l], rop, DType::F32));
    }
    (flat, fin[ops.len()])
}

fn axis_loop1d(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    ax: &AxisCtx,
    ops: &[ReduceOp],
    map_in: &[Expr],
    views: &BTreeMap<usize, ViewEntry>,
    tok0: u64,
) -> (Vec<u64>, u64) {
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ax.blk_l]);
    let mut inits = Vec::with_capacity(ops.len() + 1);
    for &rop in ops {
        inits.push((w.splat_f32(wire::red_id(rop), &[ax.blk_l]), acc_ty.clone()));
    }
    inits.push((tok0, WireType::Token));
    let fin = w.emit_for(ax.c0, ax.nr, ax.c1, &inits, |w, r, iter| {
        let mut ctx = ExprCtx::new(
            vec![ax.blk_l],
            ExprMode::Axis1d {
                blk: ax.blk_l,
                nr: ax.nr,
                ni: ax.ni,
                o: ax.o,
                r,
                inner_tile: ax.inner_tile,
                c0: ax.c0,
                views,
            },
            iter[ops.len()],
            None,
            None,
        );
        let mut next = Vec::with_capacity(ops.len() + 1);
        for (i, (&rop, expr)) in ops.iter().zip(map_in).enumerate() {
            let v = lower_expr(w, spec, &mut ctx, expr);
            next.push(red_comb(w, rop, iter[i], v, &acc_ty));
        }
        next.push(ctx.tok);
        next
    });
    let tk = fin[ops.len()];
    (fin[..ops.len()].to_vec(), tk)
}

fn store_axisout(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    ax: &AxisCtx,
    obuf: usize,
    rop: ReduceOp,
    val: u64,
    tok: u64,
) -> u64 {
    let dst_dt = spec.bufs[obuf].dtype;
    let dst_tag = wire::dtype_tag(dst_dt);
    let out_v = w.cast_from(val, dst_dt, &[ax.blk_l]);
    match spec.bufs[obuf].shape {
        Shape::Mat(a, b) => {
            let (av, bv) = (dim_val(w, spec, a), dim_val(w, spec, b));
            let out_2d = w.emit_reshape(out_v, &WireType::Tile(dst_tag, vec![1, ax.blk_l]));
            let tv = w.view_2d(obuf as u64, dst_tag, av, bv);
            let pv = w.part_view(tv, &[1, ax.blk_i], dst_tag, &wire::DTWO, &wire::STWO, None);
            w.store_view(out_2d, pv, &[ax.o, ax.inner_tile], tok)
        }
        Shape::Vec(d) => {
            let dv = dim_val(w, spec, d);
            let tv = w.view_1d(obuf as u64, dst_tag, dv);
            let pv = w.part_view(tv, &[ax.blk_i], dst_tag, &wire::DONE, &wire::SONE, None);
            w.store_view(out_v, pv, &[ax.inner_tile], tok)
        }
        Shape::BatchedMat(bd, rm, rn) => {
            let (bv, rm_v, rn_v) = (
                dim_val(w, spec, bd),
                dim_val(w, spec, rm),
                dim_val(w, spec, rn),
            );
            let out_3d = w.emit_reshape(out_v, &WireType::Tile(dst_tag, vec![1, 1, ax.blk_l]));
            let tv = w.view_3d(obuf as u64, dst_tag, bv, rm_v, rn_v);
            let pv = w.part_view(
                tv,
                &[1, 1, ax.blk_i],
                dst_tag,
                &wire::DTHREE,
                &wire::STHREE,
                None,
            );
            w.store_view(out_3d, pv, &[ax.c0, ax.o, ax.inner_tile], tok)
        }
        Shape::Scalar => {
            let r0 = w.emit_reduce(val, 0, &[], rop, DType::F32);
            let r1 = w.emit_reshape(r0, &WireType::Tile(TypeTag::F32, vec![1]));
            let s_out = w.cast_from(r1, dst_dt, &[1]);
            let tv = w.tensor_view(obuf as u64, dst_tag, &[1], &[1], &[], &[]);
            let pv = w.part_view(tv, &[1], dst_tag, &[1], &[1], None);
            w.store_view(s_out, pv, &[ax.c0], tok)
        }
    }
}

fn axis_ctx(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    reduce: Dim,
    inner: Dim,
    pid_x: u64,
    rt_i: i32,
) -> AxisCtx {
    let blk = axis_blk(spec.schedule);
    let blk_i = blk as i32;
    let nr = dim_val(w, spec, reduce);
    let ni = dim_val(w, spec, inner);
    let (c0, c1) = (w.const_i32(0), w.const_i32(1));
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let blk_c = w.const_i32(blk_i);
    let n_it_raw = w.emit_divi(ni, blk_c, wire::ROUND_POSINF, &i32_0d);
    let n_it_gt0 = w.emit_cmpi(wire::PRED_GT, n_it_raw, c0, &[]);
    let n_it = w.emit_select(n_it_gt0, n_it_raw, c1, &i32_0d);
    let o = w.emit_divi(pid_x, n_it, wire::ROUND_ZERO, &i32_0d);
    let inner_tile = w.emit_remi(pid_x, n_it, &i32_0d);
    AxisCtx {
        rt_l: i64::from(rt_i),
        blk_i,
        blk_l: blk as i64,
        nr,
        ni,
        o,
        inner_tile,
        c0,
        c1,
    }
}

pub(super) fn emit_axisred(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    _pid_y: u64,
    tok0: u64,
) {
    let Pattern::AxisReduce {
        outer,
        reduce,
        inner,
        ops,
        map_in,
        out_bufs,
    } = &spec.pattern
    else {
        return;
    };
    let blk = axis_blk(spec.schedule);
    let tile_r = blk <= 128 && ops.len() == 1 && !matches!(reduce, Dim::Lit(k) if *k < 8);
    let rt_i: i32 = if tile_r { 8 } else { 1 };
    let ax = axis_ctx(w, spec, *reduce, *inner, pid_x, rt_i);

    let mut in_bufs = Vec::new();
    for expr in map_in {
        collect_bufs(expr, &mut in_bufs);
    }
    let views = hoist_axisviews(
        w,
        spec,
        &in_bufs,
        (*outer, *reduce, *inner),
        (rt_i, ax.blk_i),
    );
    let (res, mut tok) = if rt_i > 1 {
        axis_loop2d(w, spec, &ax, ops, map_in, &views, tok0)
    } else {
        axis_loop1d(w, spec, &ax, ops, map_in, &views, tok0)
    };
    for (i, &obuf) in out_bufs.iter().enumerate() {
        tok = store_axisout(w, spec, &ax, obuf, ops[i], res[i], tok);
    }
}
