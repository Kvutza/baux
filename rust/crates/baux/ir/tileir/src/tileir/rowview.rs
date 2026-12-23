//! Shared row-view hoisting, row-tile masking, and 1-element row stores.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{Dim, KernelSpec, Shape};
use super::arith::dim_val;
use super::expr::{ViewEntry, ViewKind};
use super::pool::WireType;
use super::wire::{DONE, DTHREE, DTWO, PAD_ZERO, PRED_LT, SONE, STHREE, STWO, TypeTag, dtype_tag};
use super::writer::BodyWriter;

pub(super) fn hoist_rowviews(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    bufs: &[usize],
    cols: Dim,
    w_tile: i32,
    row_only: bool,
) -> BTreeMap<usize, ViewEntry> {
    let mut map = BTreeMap::new();
    for &b in bufs {
        let tag = dtype_tag(spec.bufs[b].dtype);
        let entry = match spec.bufs[b].shape {
            Shape::Scalar => {
                let tv = w.tensor_view(b as u64, tag, &[1], &[1], &[], &[]);
                let pv = w.part_view(tv, &[1], tag, &[1], &[1], Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::Scalar,
                }
            }
            Shape::Vec(d) if !row_only && d.same_in(cols, &spec.dims) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(b as u64, tag, dv);
                let pv = w.part_view(tv, &[w_tile], tag, &DONE, &SONE, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::ColVec,
                }
            }
            Shape::Vec(d) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(b as u64, tag, dv);
                let pv = w.part_view(tv, &[1], tag, &DONE, &SONE, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::RowVec,
                }
            }
            Shape::Mat(rm, rn) => {
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let tv = w.view_2d(b as u64, tag, rm_v, rn_v);
                let pv = w.part_view(tv, &[1, w_tile], tag, &DTWO, &STWO, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::Mat2d,
                }
            }
            Shape::BatchedMat(bd, rm, rn) => {
                let bv = dim_val(w, spec, bd);
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let tv = w.view_3d(b as u64, tag, bv, rm_v, rn_v);
                let pv = w.part_view(tv, &[1, 1, w_tile], tag, &DTHREE, &STHREE, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::Batch3d,
                }
            }
        };
        map.insert(b, entry);
    }
    map
}

pub(super) fn row_colmask(
    w: &mut BodyWriter<'_>,
    j: u64,
    blk_v: u64,
    blk_l: i64,
    iota_blk: u64,
    cols_blk: u64,
) -> (u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let i32_blk = WireType::Tile(TypeTag::I32, vec![blk_l]);
    let col_base = w.emit_muli(j, blk_v, &i32_0d);
    let col_bcast = w.bcast_scalar(col_base, TypeTag::I32, &[blk_l]);
    let col_i32 = w.emit_addi(col_bcast, iota_blk, &i32_blk);
    let in_bounds = w.emit_cmpi(PRED_LT, col_i32, cols_blk, &[blk_l]);
    (col_i32, in_bounds)
}

pub(super) fn store_rowval(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    dst: usize,
    val_1: u64,
    row: u64,
    c0: u64,
    tok: u64,
) -> u64 {
    let out_dt = spec.bufs[dst].dtype;
    let out_tag = dtype_tag(out_dt);
    let out_val = w.cast_from(val_1, out_dt, &[1]);
    match spec.bufs[dst].shape {
        Shape::Scalar => {
            let tv = w.tensor_view(dst as u64, out_tag, &[1], &[1], &[], &[]);
            let pv = w.part_view(tv, &[1], out_tag, &[1], &[1], None);
            w.store_view(out_val, pv, &[c0], tok)
        }
        Shape::Vec(d) => {
            let dv = dim_val(w, spec, d);
            let tv = w.view_1d(dst as u64, out_tag, dv);
            let pv = w.part_view(tv, &[1], out_tag, &DONE, &SONE, None);
            w.store_view(out_val, pv, &[row], tok)
        }
        Shape::Mat(rm, rn) => {
            let rm_v = dim_val(w, spec, rm);
            let rn_v = dim_val(w, spec, rn);
            let out_11 = w.emit_reshape(out_val, &WireType::Tile(out_tag, vec![1, 1]));
            let tv = w.view_2d(dst as u64, out_tag, rm_v, rn_v);
            let pv = w.part_view(tv, &[1, 1], out_tag, &DTWO, &STWO, None);
            w.store_view(out_11, pv, &[row, c0], tok)
        }
        Shape::BatchedMat(bd, rm, rn) => {
            let bv = dim_val(w, spec, bd);
            let rm_v = dim_val(w, spec, rm);
            let rn_v = dim_val(w, spec, rn);
            let out_111 = w.emit_reshape(out_val, &WireType::Tile(out_tag, vec![1, 1, 1]));
            let tv = w.view_3d(dst as u64, out_tag, bv, rm_v, rn_v);
            let pv = w.part_view(tv, &[1, 1, 1], out_tag, &DTHREE, &STHREE, None);
            w.store_view(out_111, pv, &[c0, row, c0], tok)
        }
    }
}
