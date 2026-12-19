//! Binary Tile IR emitter for `Pattern::Map`.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, Dim, KernelSpec, Pattern, ReduceOp, Shape};
use super::arith::dim_val;
use super::expr::{ExprCtx, ExprMode};
use super::grid::map_dims;
use super::lower::lower_expr;
use super::pool::WireType;
use super::wire::{self, TypeTag};
use super::writer::BodyWriter;

struct MapStore {
    tm: i64,
    tn: i64,
    cols: Dim,
    m_v: u64,
    tile_m: u64,
    tile_n: u64,
}

fn store_mapvec(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    st: &MapStore,
    dst: usize,
    d: Dim,
    out: u64,
    tok: u64,
) -> u64 {
    let dst_tag = wire::dtype_tag(spec.bufs[dst].dtype);
    let dv = dim_val(w, spec, d);
    if d.same_in(st.cols, &spec.dims) && st.tm == 1 {
        let out1 = w.emit_reshape(out, &WireType::Tile(dst_tag, vec![st.tn]));
        let tv = w.view_1d(dst as u64, dst_tag, dv);
        let pv = w.part_view(tv, &[st.tn as i32], dst_tag, &wire::DONE, &wire::SONE, None);
        w.store_view(out1, pv, &[st.tile_n], tok)
    } else if st.tn == 1 {
        let out1 = w.emit_reshape(out, &WireType::Tile(dst_tag, vec![st.tm]));
        let tv = w.view_1d(dst as u64, dst_tag, dv);
        let pv = w.part_view(tv, &[st.tm as i32], dst_tag, &wire::DONE, &wire::SONE, None);
        w.store_view(out1, pv, &[st.tile_m], tok)
    } else {
        let tv = w.view_2d(dst as u64, dst_tag, st.m_v, dv);
        let pv = w.part_view(
            tv,
            &[st.tm as i32, st.tn as i32],
            dst_tag,
            &wire::DTWO,
            &wire::STWO,
            None,
        );
        w.store_view(out, pv, &[st.tile_m, st.tile_n], tok)
    }
}

fn store_mapone(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    st: &MapStore,
    dst: usize,
    val_f32: u64,
    tok: u64,
) -> u64 {
    let dst_dt = spec.bufs[dst].dtype;
    let dst_tag = wire::dtype_tag(dst_dt);
    let out = w.cast_from(val_f32, dst_dt, &[st.tm, st.tn]);
    match spec.bufs[dst].shape {
        Shape::Mat(rm, rn) => {
            let rm_v = dim_val(w, spec, rm);
            let rn_v = dim_val(w, spec, rn);
            let tv = w.view_2d(dst as u64, dst_tag, rm_v, rn_v);
            let pv = w.part_view(
                tv,
                &[st.tm as i32, st.tn as i32],
                dst_tag,
                &wire::DTWO,
                &wire::STWO,
                None,
            );
            w.store_view(out, pv, &[st.tile_m, st.tile_n], tok)
        }
        Shape::BatchedMat(b, rm, rn) => {
            let bv = dim_val(w, spec, b);
            let rm_v = dim_val(w, spec, rm);
            let rn_v = dim_val(w, spec, rn);
            let c0 = w.const_i32(0);
            let out3 = w.emit_reshape(out, &WireType::Tile(dst_tag, vec![1, st.tm, st.tn]));
            let tv = w.view_3d(dst as u64, dst_tag, bv, rm_v, rn_v);
            let pv = w.part_view(
                tv,
                &[1, st.tm as i32, st.tn as i32],
                dst_tag,
                &wire::DTHREE,
                &wire::STHREE,
                None,
            );
            w.store_view(out3, pv, &[c0, st.tile_m, st.tile_n], tok)
        }
        Shape::Vec(d) => store_mapvec(w, spec, st, dst, d, out, tok),
        Shape::Scalar => {
            let c0 = w.const_i32(0);
            let s_val = if st.tm == 1 && st.tn == 1 {
                w.emit_reshape(out, &WireType::Tile(dst_tag, vec![1]))
            } else {
                let r0 = w.emit_reduce(val_f32, 1, &[st.tm], ReduceOp::Sum, DType::F32);
                let r1 = w.emit_reduce(r0, 0, &[], ReduceOp::Sum, DType::F32);
                let r2 = w.emit_reshape(r1, &WireType::Tile(TypeTag::F32, vec![1]));
                w.cast_from(r2, dst_dt, &[1])
            };
            let tv = w.tensor_view(dst as u64, dst_tag, &[1], &[1], &[], &[]);
            let pv = w.part_view(tv, &[1], dst_tag, &[1], &[1], None);
            w.store_view(s_val, pv, &[c0], tok)
        }
    }
}

pub(super) fn emit_map(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    _pid_y: u64,
    tok0: u64,
) {
    let Pattern::Map { rows, cols, stores } = &spec.pattern else {
        return;
    };
    let (map_tm, map_tn) = map_dims(*rows, *cols, spec.schedule);
    let (tm, tn) = (map_tm as i64, map_tn as i64);
    let m_v = dim_val(w, spec, *rows);
    let n_v = dim_val(w, spec, *cols);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let tn_c = w.const_i32(map_tn as i32);
    let num_n_raw = w.emit_divi(n_v, tn_c, wire::ROUND_POSINF, &i32_0d);
    let num_n_gt0 = w.emit_cmpi(wire::PRED_GT, num_n_raw, c0, &[]);
    let num_n = w.emit_select(num_n_gt0, num_n_raw, c1, &i32_0d);
    let tile_m = w.emit_divi(pid_x, num_n, wire::ROUND_ZERO, &i32_0d);
    let tile_n = w.emit_remi(pid_x, num_n, &i32_0d);
    let mut ctx = ExprCtx::new(
        vec![tm, tn],
        ExprMode::Tile2d {
            tm,
            tn,
            rows: *rows,
            cols: *cols,
            m_v,
            n_v,
            batch: None,
            tile_m,
            tile_n,
            lat: spec.schedule.load_latency,
        },
        tok0,
        None,
        None,
    );

    // Evaluate every store before writing so read-write buffers observe
    // pre-store values.
    let mut pending = Vec::with_capacity(stores.len());
    for (dst, expr) in stores {
        pending.push((*dst, lower_expr(w, spec, &mut ctx, expr)));
    }

    let st = MapStore {
        tm,
        tn,
        cols: *cols,
        m_v,
        tile_m,
        tile_n,
    };
    let mut tok = ctx.tok;
    for (dst, val_f32) in pending {
        tok = store_mapone(w, spec, &st, dst, val_f32, tok);
    }
}
