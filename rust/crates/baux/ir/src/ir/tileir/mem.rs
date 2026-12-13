//! Tensor view, partition view, and memory load/store op emitters.

use alloc::vec;
use alloc::vec::Vec;

use super::pool::WireType;
use super::section::write_loadhints;
use super::version::TileIrVersion;
use super::wire::{DYNAMIC_DIM, Opcode, TypeTag, write_varint};
use super::writer::BodyWriter;

impl<'a> BodyWriter<'a> {
    pub(super) fn tensor_view(
        &mut self,
        ptr: u64,
        elem: TypeTag,
        shape: &[i64],
        strides: &[i64],
        dyn_shape: &[u64],
        dyn_strides: &[u64],
    ) -> u64 {
        debug_assert_eq!(
            dyn_shape.len(),
            shape.iter().filter(|&&d| d == DYNAMIC_DIM).count()
        );
        debug_assert_eq!(
            dyn_strides.len(),
            strides.iter().filter(|&&d| d == DYNAMIC_DIM).count()
        );
        self.mark_op();
        let tv = WireType::TensorView {
            elem,
            shape: shape.into(),
            strides: strides.into(),
        };
        let tv_ty = self.state.types.intern(&tv);
        write_varint(&mut self.buf, Opcode::MakeTensorView.code());
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, tv_ty);
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, dyn_shape.len() as u64);
        for &v in dyn_shape {
            write_varint(&mut self.buf, v);
        }
        write_varint(&mut self.buf, dyn_strides.len() as u64);
        for &v in dyn_strides {
            write_varint(&mut self.buf, v);
        }
        self.alloc_val()
    }

    pub(super) fn view_1d(&mut self, ptr: u64, elem: TypeTag, len: u64) -> u64 {
        self.tensor_view(ptr, elem, &[DYNAMIC_DIM], &[1], &[len], &[])
    }

    pub(super) fn view_2d(&mut self, ptr: u64, elem: TypeTag, rows: u64, cols: u64) -> u64 {
        let p = if self.dim_div >= 2 && ptr < self.arg_cnt {
            self.assume_div(ptr, elem, 16)
        } else {
            ptr
        };
        let cols_a = self.assume_i32(cols, self.dim_div);
        self.tensor_view(
            p,
            elem,
            &[DYNAMIC_DIM, DYNAMIC_DIM],
            &[DYNAMIC_DIM, 1],
            &[rows, cols_a],
            &[cols_a],
        )
    }

    pub(super) fn view_3d(
        &mut self,
        ptr: u64,
        elem: TypeTag,
        batch: u64,
        rows: u64,
        cols: u64,
    ) -> u64 {
        let p = if self.dim_div >= 2 && ptr < self.arg_cnt {
            self.assume_div(ptr, elem, 16)
        } else {
            ptr
        };
        let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
        let cols_a = self.assume_i32(cols, self.dim_div);
        let stride0_raw = self.emit_muli(rows, cols_a, &i32_0d);
        let stride0 = self.assume_i32(stride0_raw, self.dim_div);
        self.tensor_view(
            p,
            elem,
            &[DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM],
            &[DYNAMIC_DIM, DYNAMIC_DIM, 1],
            &[batch, rows, cols_a],
            &[stride0, cols_a],
        )
    }

    pub(super) fn part_view(
        &mut self,
        tv: u64,
        tile: &[i32],
        elem: TypeTag,
        shape: &[i64],
        strides: &[i64],
        pad: Option<u8>,
    ) -> u64 {
        self.mark_op();
        let map: Vec<i32> = (0..tile.len() as i32).collect();
        let pv = WireType::PartView {
            tile: tile.into(),
            elem,
            shape: shape.into(),
            strides: strides.into(),
            map,
            pad,
        };
        let pv_ty = self.state.types.intern(&pv);
        write_varint(&mut self.buf, Opcode::MakePartitionView.code());
        write_varint(&mut self.buf, pv_ty);
        write_varint(&mut self.buf, tv);
        self.alloc_val()
    }

    pub(super) fn load_view(
        &mut self,
        view: u64,
        idxs: &[u64],
        tok: u64,
        tile_ty: &WireType,
        tma: bool,
        lat: u32,
    ) -> (u64, u64) {
        self.mark_op();
        let res_ty = self.state.types.intern(tile_ty);
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::LoadViewTko.code());
        write_varint(&mut self.buf, 2);
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, tok_ty);
        // Bit 1 = optimization_hints, bit 2 = token operand present.
        write_varint(&mut self.buf, 0x06);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        write_loadhints(&mut self.buf, self.state, self.sm, tma, lat);
        if self.state.ver >= TileIrVersion::V13_4 {
            write_varint(&mut self.buf, idxs.len() as u64);
            for _ in idxs {
                self.buf.push(0);
            }
        }
        write_varint(&mut self.buf, view);
        write_varint(&mut self.buf, idxs.len() as u64);
        for &idx in idxs {
            write_varint(&mut self.buf, idx);
        }
        write_varint(&mut self.buf, tok);
        (self.alloc_val(), self.alloc_val())
    }

    pub(super) fn store_view(&mut self, val: u64, view: u64, idxs: &[u64], tok: u64) -> u64 {
        self.mark_op();
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::StoreViewTko.code());
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, tok_ty);
        // Bit 2 = token operand present.
        write_varint(&mut self.buf, 0x04);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        if self.state.ver >= TileIrVersion::V13_4 {
            write_varint(&mut self.buf, idxs.len() as u64);
            for _ in idxs {
                self.buf.push(0);
            }
        }
        write_varint(&mut self.buf, val);
        write_varint(&mut self.buf, view);
        write_varint(&mut self.buf, idxs.len() as u64);
        for &idx in idxs {
            write_varint(&mut self.buf, idx);
        }
        write_varint(&mut self.buf, tok);
        self.alloc_val()
    }

    pub(super) fn load_ptr(&mut self, ptr: u64, tok: u64, tile_ty: &WireType) -> (u64, u64) {
        self.mark_op();
        let res_ty = self.state.types.intern(tile_ty);
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::LoadPtrTko.code());
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, tok_ty);
        // Bit 4 = token operand group 3 present.
        write_varint(&mut self.buf, 1u64 << 4);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, tok);
        (self.alloc_val(), self.alloc_val())
    }

    pub(super) fn load_masked(
        &mut self,
        ptr: u64,
        mask: u64,
        pad: u64,
        tok: u64,
        tile_ty: &WireType,
    ) -> (u64, u64) {
        self.mark_op();
        let res_ty = self.state.types.intern(tile_ty);
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::LoadPtrTko.code());
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, tok_ty);
        // Bits 2, 3, 4 = mask, paddingValue, and token operand groups present.
        write_varint(&mut self.buf, 0x1C);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, mask);
        write_varint(&mut self.buf, pad);
        write_varint(&mut self.buf, tok);
        (self.alloc_val(), self.alloc_val())
    }

    pub(super) fn store_masked(&mut self, ptr: u64, val: u64, mask: u64, tok: u64) -> u64 {
        self.mark_op();
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::StorePtrTko.code());
        write_varint(&mut self.buf, tok_ty);
        // Bits 2 and 3 = mask and token operand groups present.
        write_varint(&mut self.buf, 0x0C);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, val);
        write_varint(&mut self.buf, mask);
        write_varint(&mut self.buf, tok);
        self.alloc_val()
    }

    pub(super) fn emit_offset(&mut self, ptr: u64, off: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Offset.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, off);
        self.alloc_val()
    }
}

pub(super) fn read_i32(w: &mut BodyWriter<'_>, buf: u64, idx: u64, tok: u64) -> (u64, u64) {
    let ptr_ty = WireType::PtrTile(TypeTag::I32, Vec::new());
    let ptr = w.emit_offset(buf, idx, &ptr_ty);
    w.load_ptr(ptr, tok, &WireType::Tile(TypeTag::I32, Vec::new()))
}

pub(super) fn read_f32(w: &mut BodyWriter<'_>, buf: u64, idx: u64, tok: u64) -> (u64, u64) {
    let ptr_ty = WireType::PtrTile(TypeTag::F32, Vec::new());
    let ptr = w.emit_offset(buf, idx, &ptr_ty);
    w.load_ptr(ptr, tok, &WireType::Tile(TypeTag::F32, Vec::new()))
}

pub(super) fn iota_2d(w: &mut BodyWriter<'_>, rows: i64, cols: i64) -> (u64, u64) {
    let i32_2d = WireType::Tile(TypeTag::I32, vec![rows, cols]);
    let ir = w.emit_iota(rows);
    let r_col = w.emit_reshape(ir, &WireType::Tile(TypeTag::I32, vec![rows, 1]));
    let r_2d = w.emit_bcast(r_col, &i32_2d);
    let ic = w.emit_iota(cols);
    let c_row = w.emit_reshape(ic, &WireType::Tile(TypeTag::I32, vec![1, cols]));
    let c_2d = w.emit_bcast(c_row, &i32_2d);
    (r_2d, c_2d)
}
