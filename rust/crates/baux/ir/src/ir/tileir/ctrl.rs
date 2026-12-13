//! Structured control-flow (`For`, `Continue`) and tile `Reduce` emitters.

use alloc::vec::Vec;
use core::mem;

use super::super::uop::{DType, ReduceOp};
use super::pool::WireType;
use super::wire::{AttrTag, Opcode, TypeTag, dtype_tag, is_float, write_svarint, write_varint};
use super::writer::BodyWriter;

fn float_idbits(dt: DType, op: ReduceOp) -> u64 {
    match (dt, op) {
        (DType::F16, ReduceOp::Sum) => 0x0000,
        (DType::F16, ReduceOp::Max) => 0xFC00,
        (DType::F16, ReduceOp::Min) => 0x7C00,
        (DType::Bf16, ReduceOp::Sum) => 0x0000,
        (DType::Bf16, ReduceOp::Max) => 0xFF80,
        (DType::Bf16, ReduceOp::Min) => 0x7F80,
        (_, ReduceOp::Sum) => 0.0f32.to_bits() as u64,
        (_, ReduceOp::Max) => f32::NEG_INFINITY.to_bits() as u64,
        (_, ReduceOp::Min) => f32::INFINITY.to_bits() as u64,
    }
}

fn write_redid(buf: &mut Vec<u8>, dt: DType, op: ReduceOp, scalar_ty: u64) {
    if is_float(dt) {
        write_varint(buf, AttrTag::Float.code());
        write_varint(buf, scalar_ty);
        write_svarint(buf, float_idbits(dt, op) as i64);
    } else {
        write_varint(buf, AttrTag::Integer.code());
        write_varint(buf, scalar_ty);
        let id: i32 = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Max => i32::MIN,
            ReduceOp::Min => i32::MAX,
        };
        write_varint(buf, id as i64 as u64);
    }
}

fn write_redcomb(buf: &mut Vec<u8>, dt: DType, op: ReduceOp, tile0_ty: u64) {
    if is_float(dt) {
        match op {
            ReduceOp::Sum => {
                write_varint(buf, Opcode::AddF.code());
                write_varint(buf, tile0_ty);
                write_varint(buf, 0); // flush_to_zero
                write_varint(buf, 0); // RoundingMode::NearestEven
            }
            ReduceOp::Max => {
                write_varint(buf, Opcode::MaxF.code());
                write_varint(buf, tile0_ty);
                write_varint(buf, 0);
            }
            ReduceOp::Min => {
                write_varint(buf, Opcode::MinF.code());
                write_varint(buf, tile0_ty);
                write_varint(buf, 0);
            }
        }
    } else {
        let (comb, attr_val) = match op {
            ReduceOp::Sum => (Opcode::AddI, 0u64), // IntegerOverflow::None
            ReduceOp::Max => (Opcode::MaxI, 1u64), // Signedness::Signed
            ReduceOp::Min => (Opcode::MinI, 1u64), // Signedness::Signed
        };
        write_varint(buf, comb.code());
        write_varint(buf, tile0_ty);
        write_varint(buf, attr_val);
    }
}

impl<'a> BodyWriter<'a> {
    pub(super) fn emit_reduce(
        &mut self,
        x: u64,
        dim: u64,
        out_shape: &[i64],
        op: ReduceOp,
        dt: DType,
    ) -> u64 {
        self.mark_op();
        let elem = dtype_tag(dt);
        let scalar_ty = self.state.types.intern(&WireType::Scalar(elem));
        let tile0_ty = self.state.types.intern(&WireType::Tile(elem, Vec::new()));
        let res_ty = self
            .state
            .types
            .intern(&WireType::Tile(elem, out_shape.into()));

        write_varint(&mut self.buf, Opcode::Reduce.code());
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, dim);
        // Inline Array of 1 identity attribute.
        write_varint(&mut self.buf, 1);
        write_redid(&mut self.buf, dt, op, scalar_ty);
        // Operands (sized).
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, x);

        // Combiner region (1 region, 1 block, 2 0D scalar tile args, 2 ops).
        let saved = self.next_val;
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, 2);
        write_varint(&mut self.buf, tile0_ty);
        write_varint(&mut self.buf, tile0_ty);
        let lhs = saved;
        let rhs = saved + 1;
        let combined = saved + 2;
        write_varint(&mut self.buf, 2);

        // Combiner op (inside Reduce's block, not parent block_ops).
        self.state.record_op();
        write_redcomb(&mut self.buf, dt, op, tile0_ty);
        write_varint(&mut self.buf, lhs);
        write_varint(&mut self.buf, rhs);

        // Yield combiner result (inside Reduce's block).
        self.state.record_op();
        write_varint(&mut self.buf, Opcode::Yield.code());
        write_varint(&mut self.buf, 0);
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, combined);

        // Roll back block-scoped values, then allocate Reduce result.
        self.next_val = saved;
        self.alloc_val()
    }

    pub(super) fn emit_continue(&mut self, operands: &[u64]) {
        self.mark_op();
        write_varint(&mut self.buf, Opcode::Continue.code());
        write_varint(&mut self.buf, 0);
        write_varint(&mut self.buf, operands.len() as u64);
        for &v in operands {
            write_varint(&mut self.buf, v);
        }
    }

    pub(super) fn emit_for<F>(
        &mut self,
        lb: u64,
        ub: u64,
        step: u64,
        inits: &[(u64, WireType)],
        body: F,
    ) -> Vec<u64>
    where
        F: FnOnce(&mut Self, u64, &[u64]) -> Vec<u64>,
    {
        self.mark_op();
        let i32_0d = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, Vec::new()));
        let res_tys: Vec<u64> = inits
            .iter()
            .map(|(_, ty)| self.state.types.intern(ty))
            .collect();

        write_varint(&mut self.buf, Opcode::For.code());
        write_varint(&mut self.buf, res_tys.len() as u64);
        for &ty in &res_tys {
            write_varint(&mut self.buf, ty);
        }
        write_varint(&mut self.buf, 0); // unsigned_cmp = false (signed)
        write_varint(&mut self.buf, (3 + inits.len()) as u64);
        write_varint(&mut self.buf, lb);
        write_varint(&mut self.buf, ub);
        write_varint(&mut self.buf, step);
        for &(val, _) in inits {
            write_varint(&mut self.buf, val);
        }
        write_varint(&mut self.buf, 1); // 1 region
        write_varint(&mut self.buf, 1); // 1 block
        write_varint(&mut self.buf, (1 + res_tys.len()) as u64);
        write_varint(&mut self.buf, i32_0d);
        for &ty in &res_tys {
            write_varint(&mut self.buf, ty);
        }

        // Capture body op bytes and top-level block op count cleanly.
        let saved_buf = mem::take(&mut self.buf);
        let saved_ops = self.block_ops;
        let saved_val = self.next_val;
        self.block_ops = 0;

        let iv = saved_val;
        let iter_vals: Vec<u64> = (0..inits.len()).map(|i| saved_val + 1 + i as u64).collect();
        self.next_val = saved_val + 1 + inits.len() as u64;

        let next_vals = body(self, iv, &iter_vals);
        debug_assert_eq!(next_vals.len(), inits.len());
        self.emit_continue(&next_vals);

        let body_ops = self.block_ops;
        let body_bytes = mem::replace(&mut self.buf, saved_buf);
        self.block_ops = saved_ops;
        self.next_val = saved_val;

        write_varint(&mut self.buf, body_ops);
        self.buf.extend_from_slice(&body_bytes);

        (0..inits.len()).map(|_| self.alloc_val()).collect()
    }
}
