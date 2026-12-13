//! SSA body stream writer and core constant/shape/token op emitters.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::DType;
use super::pool::{ModuleState, WireType};
use super::wire::{AttrTag, Opcode, TypeTag, dtype_tag, put_i32, write_varint};

pub(super) struct BodyWriter<'a> {
    pub(super) state: &'a mut ModuleState,
    pub(super) buf: Vec<u8>,
    pub(super) arg_cnt: u64,
    pub(super) next_val: u64,
    pub(super) block_ops: u64,
    pub(super) sm: u32,
    pub(super) dim_div: u64,
}

impl<'a> BodyWriter<'a> {
    pub(super) fn new(state: &'a mut ModuleState, args: u64, sm: u32, dim_div: u64) -> Self {
        Self {
            state,
            buf: Vec::new(),
            arg_cnt: args,
            next_val: args,
            block_ops: 0,
            sm,
            dim_div,
        }
    }

    pub(super) fn alloc_val(&mut self) -> u64 {
        let v = self.next_val;
        self.next_val += 1;
        v
    }

    pub(super) fn mark_op(&mut self) {
        self.block_ops += 1;
        self.state.record_op();
    }

    pub(super) fn block_id(&mut self) -> (u64, u64, u64) {
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, Vec::new()));
        write_varint(&mut self.buf, Opcode::GetTileBlockId.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, ty);
        (self.alloc_val(), self.alloc_val(), self.alloc_val())
    }

    pub(super) fn make_token(&mut self) -> u64 {
        self.mark_op();
        let ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::MakeToken.code());
        write_varint(&mut self.buf, ty);
        self.alloc_val()
    }

    pub(super) fn assume_div(&mut self, ptr: u64, elem: TypeTag, div: u64) -> u64 {
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::PtrTile(elem, Vec::new()));
        write_varint(&mut self.buf, Opcode::Assume.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, AttrTag::DivBy.code());
        write_varint(&mut self.buf, div);
        self.buf.push(0);
        write_varint(&mut self.buf, ptr);
        self.alloc_val()
    }

    pub(super) fn assume_i32(&mut self, val: u64, div: u64) -> u64 {
        if div <= 1 || !div.is_power_of_two() {
            return val;
        }
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, Vec::new()));
        write_varint(&mut self.buf, Opcode::Assume.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, AttrTag::DivBy.code());
        write_varint(&mut self.buf, div);
        self.buf.push(0);
        write_varint(&mut self.buf, val);
        self.alloc_val()
    }

    pub(super) fn const_i32(&mut self, val: i32) -> u64 {
        let const_idx = self.state.consts.add(&val.to_le_bytes());
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, Vec::new()));
        write_varint(&mut self.buf, Opcode::Constant.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, const_idx);
        self.alloc_val()
    }

    pub(super) fn const_f32(&mut self, val: f32) -> u64 {
        let const_idx = self.state.consts.add(&val.to_le_bytes());
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::F32, Vec::new()));
        write_varint(&mut self.buf, Opcode::Constant.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, const_idx);
        self.alloc_val()
    }

    pub(super) fn bcast_scalar(&mut self, val: u64, elem: TypeTag, shape: &[i64]) -> u64 {
        if shape.is_empty() {
            return val;
        }
        let unit = vec![1i64; shape.len()];
        let reshaped = self.emit_reshape(val, &WireType::Tile(elem, unit));
        if shape.iter().all(|&d| d == 1) {
            return reshaped;
        }
        self.emit_bcast(reshaped, &WireType::Tile(elem, shape.into()))
    }

    pub(super) fn bcast_ptr(&mut self, ptr: u64, elem: TypeTag, shape: &[i64]) -> u64 {
        if shape.is_empty() {
            return ptr;
        }
        let unit = vec![1i64; shape.len()];
        let reshaped = self.emit_reshape(ptr, &WireType::PtrTile(elem, unit));
        if shape.iter().all(|&d| d == 1) {
            return reshaped;
        }
        self.emit_bcast(reshaped, &WireType::PtrTile(elem, shape.into()))
    }

    pub(super) fn maybe_bcast(&mut self, val: u64, elem: TypeTag, src: &[i64], dst: &[i64]) -> u64 {
        if src == dst {
            val
        } else {
            self.emit_bcast(val, &WireType::Tile(elem, dst.into()))
        }
    }

    pub(super) fn splat_f32(&mut self, val: f32, shape: &[i64]) -> u64 {
        let s = self.const_f32(val);
        self.bcast_scalar(s, TypeTag::F32, shape)
    }

    pub(super) fn splat_i32(&mut self, val: i32, shape: &[i64]) -> u64 {
        let s = self.const_i32(val);
        self.bcast_scalar(s, TypeTag::I32, shape)
    }

    pub(super) fn zero_tile(&mut self, dt: DType, shape: &[i64]) -> u64 {
        let elem = dtype_tag(dt);
        let raw_len = dt.bytes() as usize;
        let zeros = vec![0u8; raw_len];
        let const_idx = self.state.consts.add(&zeros);
        self.mark_op();
        let scalar_ty = self.state.types.intern(&WireType::Tile(elem, Vec::new()));
        write_varint(&mut self.buf, Opcode::Constant.code());
        write_varint(&mut self.buf, scalar_ty);
        write_varint(&mut self.buf, const_idx);
        let cur = self.alloc_val();
        self.bcast_scalar(cur, elem, shape)
    }

    pub(super) fn emit_muli(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::MulI.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 0); // IntegerOverflow::None
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    pub(super) fn emit_bcast(&mut self, x: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Broadcast.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    pub(super) fn emit_reshape(&mut self, x: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Reshape.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    pub(super) fn emit_permute(&mut self, x: u64, perm: &[i32], ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Permute.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, perm.len() as u64);
        for &p in perm {
            put_i32(&mut self.buf, p);
        }
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    pub(super) fn emit_iota(&mut self, len: i64) -> u64 {
        self.mark_op();
        let ty_idx = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, vec![len]));
        write_varint(&mut self.buf, Opcode::Iota.code());
        write_varint(&mut self.buf, ty_idx);
        self.alloc_val()
    }

    pub(super) fn emit_return(&mut self) {
        self.mark_op();
        write_varint(&mut self.buf, Opcode::Return.code());
        write_varint(&mut self.buf, 0);
        write_varint(&mut self.buf, 0);
    }
}
