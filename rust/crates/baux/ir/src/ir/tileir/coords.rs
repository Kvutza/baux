//! Tile coordinate generation, bounds masks, and flat masked buffer loads.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{Access, KernelSpec, Shape};
use super::arith::buf_elems;
use super::expr::{ExprCtx, ExprMode, ViewKind};
use super::pool::WireType;
use super::wire::{PRED_GE, PRED_LT, TypeTag, dtype_tag};
use super::writer::BodyWriter;

pub(super) fn tile_iota(w: &mut BodyWriter<'_>, tile: u64, blk: i64) -> u64 {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let blk_c = w.const_i32(blk as i32);
    let base = w.emit_muli(tile, blk_c, &i32_0d);
    let base_b = w.bcast_scalar(base, TypeTag::I32, &[blk]);
    let iota = w.emit_iota(blk);
    w.emit_addi(base_b, iota, &WireType::Tile(TypeTag::I32, vec![blk]))
}

fn axis_row1d(w: &mut BodyWriter<'_>, blk: i64, ni: u64, o: u64, inner_tile: u64) -> u64 {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let j = tile_iota(w, inner_tile, blk);
    let o_ni = w.emit_muli(o, ni, &i32_0d);
    let o_ni_b = w.bcast_scalar(o_ni, TypeTag::I32, &[blk]);
    w.emit_addi(o_ni_b, j, &WireType::Tile(TypeTag::I32, vec![blk]))
}

fn idx_axis1d(
    w: &mut BodyWriter<'_>,
    blk: i64,
    nr: u64,
    ni: u64,
    o: u64,
    r: u64,
    inner_tile: u64,
) -> u64 {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let o_nr = w.emit_muli(o, nr, &i32_0d);
    let o_r = w.emit_addi(o_nr, r, &i32_0d);
    let base = w.emit_muli(o_r, ni, &i32_0d);
    let j = tile_iota(w, inner_tile, blk);
    let ty = WireType::Tile(TypeTag::I32, vec![blk]);
    let base_b = w.bcast_scalar(base, TypeTag::I32, &[blk]);
    w.emit_addi(base_b, j, &ty)
}

fn idx_axis2d(
    w: &mut BodyWriter<'_>,
    shape: [i64; 2],
    dims: [u64; 3],
    r_col: u64,
    inner_tile: u64,
) -> u64 {
    let [rt, blk] = shape;
    let [nr, ni, o] = dims;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let ty = WireType::Tile(TypeTag::I32, vec![rt, blk]);
    let o_nr = w.emit_muli(o, nr, &i32_0d);
    let o_nr_b = w.bcast_scalar(o_nr, TypeTag::I32, &[rt, blk]);
    let o_r = w.emit_addi(o_nr_b, r_col, &ty);
    let ni_b = w.bcast_scalar(ni, TypeTag::I32, &[rt, blk]);
    let base = w.emit_muli(o_r, ni_b, &ty);
    let j1 = tile_iota(w, inner_tile, blk);
    let j2 = w.emit_reshape(j1, &WireType::Tile(TypeTag::I32, vec![1, blk]));
    let j_b = w.maybe_bcast(j2, TypeTag::I32, &[1, blk], &[rt, blk]);
    w.emit_addi(base, j_b, &ty)
}

fn bounds_axis2d(
    w: &mut BodyWriter<'_>,
    shape: [i64; 2],
    nr: u64,
    ni: u64,
    r_col: u64,
    inner_tile: u64,
) -> u64 {
    let [rt, blk] = shape;
    let nr_b = w.bcast_scalar(nr, TypeTag::I32, &[rt, blk]);
    let r_ok = w.emit_cmpi(PRED_LT, r_col, nr_b, &[rt, blk]);
    let j1 = tile_iota(w, inner_tile, blk);
    let j2 = w.emit_reshape(j1, &WireType::Tile(TypeTag::I32, vec![1, blk]));
    let j_b = w.maybe_bcast(j2, TypeTag::I32, &[1, blk], &[rt, blk]);
    let ni_b = w.bcast_scalar(ni, TypeTag::I32, &[rt, blk]);
    let j_ok = w.emit_cmpi(PRED_LT, j_b, ni_b, &[rt, blk]);
    w.emit_andi(r_ok, j_ok, &WireType::Tile(TypeTag::I1, vec![rt, blk]))
}

impl<'a> ExprCtx<'a> {
    pub(super) fn ensure_row(&mut self, w: &mut BodyWriter<'_>) -> u64 {
        if let Some(v) = self.row_i32 {
            return v;
        }
        let v = match self.mode {
            ExprMode::Tile2d { tm, tn, tile_m, .. } => {
                let r1 = tile_iota(w, tile_m, tm);
                let r2 = w.emit_reshape(r1, &WireType::Tile(TypeTag::I32, vec![tm, 1]));
                w.maybe_bcast(r2, TypeTag::I32, &[tm, 1], &[tm, tn])
            }
            ExprMode::Row1d { blk, row, .. } => w.bcast_scalar(row, TypeTag::I32, &[blk]),
            ExprMode::Axis1d {
                blk,
                ni,
                o,
                inner_tile,
                ..
            } => axis_row1d(w, blk, ni, o, inner_tile),
            ExprMode::Axis2d {
                rt,
                blk,
                ni,
                o,
                inner_tile,
                ..
            } => {
                let r1 = axis_row1d(w, blk, ni, o, inner_tile);
                let r2 = w.emit_reshape(r1, &WireType::Tile(TypeTag::I32, vec![1, blk]));
                w.maybe_bcast(r2, TypeTag::I32, &[1, blk], &[rt, blk])
            }
        };
        self.row_i32 = Some(v);
        v
    }

    pub(super) fn ensure_col(&mut self, w: &mut BodyWriter<'_>) -> u64 {
        if let Some(v) = self.col_i32 {
            return v;
        }
        let v = match self.mode {
            ExprMode::Tile2d { tm, tn, tile_n, .. } => {
                let c1 = tile_iota(w, tile_n, tn);
                let c2 = w.emit_reshape(c1, &WireType::Tile(TypeTag::I32, vec![1, tn]));
                w.maybe_bcast(c2, TypeTag::I32, &[1, tn], &[tm, tn])
            }
            ExprMode::Row1d { blk, col_tile, .. } => {
                if blk == 1 {
                    w.splat_i32(0, &[1])
                } else {
                    tile_iota(w, col_tile, blk)
                }
            }
            ExprMode::Axis1d { blk, r, .. } => w.bcast_scalar(r, TypeTag::I32, &[blk]),
            ExprMode::Axis2d {
                rt, blk, r_tile, ..
            } => {
                let c1 = tile_iota(w, r_tile, rt);
                let c2 = w.emit_reshape(c1, &WireType::Tile(TypeTag::I32, vec![rt, 1]));
                w.maybe_bcast(c2, TypeTag::I32, &[rt, 1], &[rt, blk])
            }
        };
        self.col_i32 = Some(v);
        v
    }

    pub(super) fn ensure_idx(&mut self, w: &mut BodyWriter<'_>) -> u64 {
        if let Some(v) = self.idx_i32 {
            return v;
        }
        let v = match self.mode {
            ExprMode::Tile2d { n_v: stride, .. } | ExprMode::Row1d { cols_v: stride, .. } => {
                let r = self.ensure_row(w);
                let c = self.ensure_col(w);
                let ty = WireType::Tile(TypeTag::I32, self.shape.clone());
                let nv = w.bcast_scalar(stride, TypeTag::I32, &self.shape);
                let rn = w.emit_muli(r, nv, &ty);
                w.emit_addi(rn, c, &ty)
            }
            ExprMode::Axis1d {
                blk,
                nr,
                ni,
                o,
                r,
                inner_tile,
                ..
            } => idx_axis1d(w, blk, nr, ni, o, r, inner_tile),
            ExprMode::Axis2d {
                rt,
                blk,
                nr,
                ni,
                o,
                inner_tile,
                ..
            } => {
                let r_col = self.ensure_col(w);
                idx_axis2d(w, [rt, blk], [nr, ni, o], r_col, inner_tile)
            }
        };
        self.idx_i32 = Some(v);
        v
    }

    pub(super) fn ensure_bounds(&mut self, w: &mut BodyWriter<'_>) -> Option<u64> {
        if self.in_bounds.is_some() {
            return self.in_bounds;
        }
        let v = match self.mode {
            ExprMode::Tile2d { m_v, n_v, .. } => {
                let r = self.ensure_row(w);
                let c = self.ensure_col(w);
                let mv = w.bcast_scalar(m_v, TypeTag::I32, &self.shape);
                let nv = w.bcast_scalar(n_v, TypeTag::I32, &self.shape);
                let r_ok = w.emit_cmpi(PRED_LT, r, mv, &self.shape);
                let c_ok = w.emit_cmpi(PRED_LT, c, nv, &self.shape);
                let i1_ty = WireType::Tile(TypeTag::I1, self.shape.clone());
                Some(w.emit_andi(r_ok, c_ok, &i1_ty))
            }
            ExprMode::Row1d { blk, cols_v, .. } => {
                if blk == 1 {
                    None
                } else {
                    let c = self.ensure_col(w);
                    let nv = w.bcast_scalar(cols_v, TypeTag::I32, &[blk]);
                    Some(w.emit_cmpi(PRED_LT, c, nv, &[blk]))
                }
            }
            ExprMode::Axis1d {
                blk,
                ni,
                inner_tile,
                ..
            } => {
                let j = tile_iota(w, inner_tile, blk);
                let nv = w.bcast_scalar(ni, TypeTag::I32, &[blk]);
                Some(w.emit_cmpi(PRED_LT, j, nv, &[blk]))
            }
            ExprMode::Axis2d {
                rt,
                blk,
                nr,
                ni,
                inner_tile,
                ..
            } => {
                let r_col = self.ensure_col(w);
                Some(bounds_axis2d(w, [rt, blk], nr, ni, r_col, inner_tile))
            }
        };
        self.in_bounds = v;
        v
    }

    pub(super) fn load_int(
        &mut self,
        w: &mut BodyWriter<'_>,
        spec: &KernelSpec,
        buf: usize,
        idx: u64,
    ) -> u64 {
        if let Some(&hit) = self.flat_cse.get(&(buf, idx)) {
            return hit;
        }
        let len_i32 = buf_elems(w, spec, buf);
        let z_i32 = w.splat_i32(0, &self.shape);
        let len_tile = w.bcast_scalar(len_i32, TypeTag::I32, &self.shape);
        let ge0 = w.emit_cmpi(PRED_GE, idx, z_i32, &self.shape);
        let lt_len = w.emit_cmpi(PRED_LT, idx, len_tile, &self.shape);
        let i1_ty = WireType::Tile(TypeTag::I1, self.shape.clone());
        let mut mask = w.emit_andi(ge0, lt_len, &i1_ty);
        if let Some(ib) = self.ensure_bounds(w) {
            mask = w.emit_andi(mask, ib, &i1_ty);
        }
        let dt = spec.bufs[buf].dtype;
        let tag = dtype_tag(dt);
        let ptr_tile = w.bcast_ptr(buf as u64, tag, &self.shape);
        let ptr_ty = WireType::PtrTile(tag, self.shape.clone());
        let off_ptr = w.emit_offset(ptr_tile, idx, &ptr_ty);
        let pad = w.zero_tile(dt, &self.shape);
        let val_ty = WireType::Tile(tag, self.shape.clone());
        let is_ro = spec.bufs[buf].access == Access::Read;
        let in_tok = if is_ro { self.read_tok } else { self.tok };
        let (raw, tok1) = w.load_masked(off_ptr, mask, pad, in_tok, &val_ty);
        if !is_ro {
            self.tok = tok1;
        }
        self.flat_cse.insert((buf, idx), raw);
        raw
    }

    pub(super) fn load_flat(
        &mut self,
        w: &mut BodyWriter<'_>,
        spec: &KernelSpec,
        buf: usize,
        idx: u64,
    ) -> u64 {
        let dt = spec.bufs[buf].dtype;
        let raw = self.load_int(w, spec, buf, idx);
        w.cast_f32(raw, dt, &self.shape)
    }

    pub(super) fn slot_int(
        &mut self,
        w: &mut BodyWriter<'_>,
        spec: &KernelSpec,
        buf: usize,
    ) -> Option<u64> {
        let bshape = spec.bufs[buf].shape;
        if matches!(bshape, Shape::Scalar) {
            return Some(w.splat_i32(0, &self.shape));
        }
        match self.mode {
            ExprMode::Tile2d { rows, cols, .. } => match bshape {
                Shape::Vec(d) if d.same_in(cols, &spec.dims) => Some(self.ensure_col(w)),
                Shape::Vec(d) if d.same_in(rows, &spec.dims) => Some(self.ensure_row(w)),
                Shape::Mat(..) => Some(self.ensure_idx(w)),
                _ => None,
            },
            ExprMode::Row1d { views, .. } => self.slot_row1d(w, views.get(&buf).map(|v| v.kind)),
            ExprMode::Axis1d { .. } | ExprMode::Axis2d { .. } => None,
        }
    }

    fn slot_row1d(&mut self, w: &mut BodyWriter<'_>, kind: Option<ViewKind>) -> Option<u64> {
        match kind {
            Some(ViewKind::Scalar) => Some(w.splat_i32(0, &self.shape)),
            Some(ViewKind::RowVec) => Some(self.ensure_row(w)),
            Some(ViewKind::ColVec) => Some(self.ensure_col(w)),
            Some(ViewKind::Mat2d) => Some(self.ensure_idx(w)),
            _ => None,
        }
    }
}
