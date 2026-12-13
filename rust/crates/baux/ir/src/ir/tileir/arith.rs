//! Floating-point, integer, comparison, select, and cast emitters for
//! `BodyWriter`.

use alloc::vec::Vec;

use super::super::uop::{DType, Dim, KernelSpec, ReduceOp, Shape};
use super::pool::WireType;
use super::version::TileIrVersion;
use super::wire::{Opcode, TypeTag, dtype_tag, write_varint};
use super::writer::BodyWriter;

fn bin_int(
    w: &mut BodyWriter<'_>,
    op: Opcode,
    flag: Option<u64>,
    a: u64,
    b: u64,
    ty: &WireType,
) -> u64 {
    w.mark_op();
    let ty_idx = w.state.types.intern(ty);
    write_varint(&mut w.buf, op.code());
    write_varint(&mut w.buf, ty_idx);
    if let Some(f) = flag {
        write_varint(&mut w.buf, f);
    }
    write_varint(&mut w.buf, a);
    write_varint(&mut w.buf, b);
    w.alloc_val()
}

fn cmp_op(w: &mut BodyWriter<'_>, op: Opcode, pred: u64, a: u64, b: u64, shape: &[i64]) -> u64 {
    w.mark_op();
    let res_ty = w
        .state
        .types
        .intern(&WireType::Tile(TypeTag::I1, shape.into()));
    write_varint(&mut w.buf, op.code());
    write_varint(&mut w.buf, res_ty);
    write_varint(&mut w.buf, pred);
    write_varint(&mut w.buf, 1); // Ordered (CmpF) / Signed (CmpI)
    write_varint(&mut w.buf, a);
    write_varint(&mut w.buf, b);
    w.alloc_val()
}

impl<'a> BodyWriter<'a> {
    pub(super) fn emit_mmaf(&mut self, a: u64, b: u64, c: u64, acc_ty: &WireType) -> u64 {
        self.mark_op();
        let ty = self.state.types.intern(acc_ty);
        write_varint(&mut self.buf, Opcode::MmaF.code());
        write_varint(&mut self.buf, ty);
        if self.state.ver >= TileIrVersion::V13_3 {
            write_varint(&mut self.buf, 0); // fast_acc = false
        }
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        write_varint(&mut self.buf, c);
        self.alloc_val()
    }

    pub(super) fn emit_fma(&mut self, a: u64, b: u64, c: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Fma.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 0); // flush_to_zero = false
        write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        write_varint(&mut self.buf, c);
        self.alloc_val()
    }

    pub(super) fn emit_binf(&mut self, op: Opcode, a: u64, b: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, op.code());
        write_varint(&mut self.buf, ty_idx);
        match op {
            Opcode::AddF | Opcode::SubF | Opcode::MulF | Opcode::DivF => {
                write_varint(&mut self.buf, 0); // flush_to_zero = false
                write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
            }
            Opcode::MaxF | Opcode::MinF => {
                write_varint(&mut self.buf, 0); // flags = 0
            }
            _ => unreachable!("non-float binary opcode"),
        }
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    pub(super) fn emit_unaryf(&mut self, op: Opcode, x: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, op.code());
        write_varint(&mut self.buf, ty_idx);
        match op {
            Opcode::AbsF | Opcode::NegF | Opcode::Log => {}
            Opcode::Sqrt => {
                write_varint(&mut self.buf, 0); // flush_to_zero = false
                write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
            }
            Opcode::Rsqrt | Opcode::Exp2 => {
                write_varint(&mut self.buf, 0); // flush_to_zero = false
            }
            Opcode::Exp => {
                if self.state.ver >= TileIrVersion::V13_3 {
                    write_varint(&mut self.buf, 5); // RoundingMode::Full
                }
            }
            Opcode::TanH => {
                write_varint(&mut self.buf, 5); // RoundingMode::Full
            }
            _ => unreachable!("non-float unary opcode"),
        }
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    pub(super) fn emit_addi(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        bin_int(self, Opcode::AddI, Some(0), a, b, ty)
    }

    pub(super) fn emit_subi(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        bin_int(self, Opcode::SubI, Some(0), a, b, ty)
    }

    pub(super) fn emit_andi(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        bin_int(self, Opcode::AndI, None, a, b, ty)
    }

    pub(super) fn emit_divi(&mut self, a: u64, b: u64, round: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::DivI.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 1); // Signedness::Signed
        write_varint(&mut self.buf, round);
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    pub(super) fn emit_remi(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        bin_int(self, Opcode::RemI, Some(1), a, b, ty)
    }

    pub(super) fn emit_mini(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        bin_int(self, Opcode::MinI, Some(1), a, b, ty)
    }

    pub(super) fn emit_cmpf(&mut self, pred: u64, a: u64, b: u64, shape: &[i64]) -> u64 {
        cmp_op(self, Opcode::CmpF, pred, a, b, shape)
    }

    pub(super) fn emit_cmpi(&mut self, pred: u64, a: u64, b: u64, shape: &[i64]) -> u64 {
        cmp_op(self, Opcode::CmpI, pred, a, b, shape)
    }

    pub(super) fn emit_select(&mut self, cond: u64, t: u64, f: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Select.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, cond);
        write_varint(&mut self.buf, t);
        write_varint(&mut self.buf, f);
        self.alloc_val()
    }

    pub(super) fn emit_ftof(&mut self, x: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::FToF.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    pub(super) fn emit_itof(&mut self, x: u64, signed: bool, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::IToF.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, u64::from(signed));
        write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    pub(super) fn emit_ftoi(&mut self, x: u64, signed: bool, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::FToI.code());
        write_varint(&mut self.buf, ty_idx);
        if self.state.ver >= TileIrVersion::V13_4 {
            write_varint(&mut self.buf, 0); // saturating = false
        }
        write_varint(&mut self.buf, u64::from(signed));
        write_varint(&mut self.buf, 6); // RoundingMode::NearestIntToZero
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    pub(super) fn cast_f32(&mut self, val: u64, dt: DType, shape: &[i64]) -> u64 {
        match dt {
            DType::F32 => val,
            DType::U32 => self.emit_itof(val, false, &WireType::Tile(TypeTag::F32, shape.into())),
            DType::I32 => self.emit_itof(val, true, &WireType::Tile(TypeTag::F32, shape.into())),
            _ => self.emit_ftof(val, &WireType::Tile(TypeTag::F32, shape.into())),
        }
    }

    pub(super) fn cast_from(&mut self, val: u64, dt: DType, shape: &[i64]) -> u64 {
        match dt {
            DType::F32 => val,
            DType::U32 => self.emit_ftoi(val, false, &WireType::Tile(TypeTag::I32, shape.into())),
            DType::I32 => self.emit_ftoi(val, true, &WireType::Tile(TypeTag::I32, shape.into())),
            _ => self.emit_ftof(val, &WireType::Tile(dtype_tag(dt), shape.into())),
        }
    }
}

pub(super) fn dim_val(w: &mut BodyWriter<'_>, spec: &KernelSpec, dim: Dim) -> u64 {
    match dim {
        Dim::Lit(n) => w.const_i32(n as i32),
        Dim::Sym(name) => spec
            .dims
            .iter()
            .position(|&d| d == name)
            .map_or_else(|| w.const_i32(1), |k| (spec.bufs.len() + k) as u64),
        Dim::Var(i) => (spec.bufs.len() + i as usize) as u64,
    }
}

pub(super) fn param_val(w: &mut BodyWriter<'_>, spec: &KernelSpec, idx: usize) -> u64 {
    let raw = (spec.bufs.len() + spec.dims.len() + idx) as u64;
    let dt = spec.scalars[idx].dtype;
    w.cast_f32(raw, dt, &[])
}

pub(super) fn buf_elems(w: &mut BodyWriter<'_>, spec: &KernelSpec, idx: usize) -> u64 {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    match spec.bufs[idx].shape {
        Shape::Scalar => w.const_i32(1),
        Shape::Vec(n) => dim_val(w, spec, n),
        Shape::Mat(m, n) => {
            let mv = dim_val(w, spec, m);
            let nv = dim_val(w, spec, n);
            w.emit_muli(mv, nv, &i32_0d)
        }
        Shape::BatchedMat(b, m, n) => {
            let bv = dim_val(w, spec, b);
            let mv = dim_val(w, spec, m);
            let nv = dim_val(w, spec, n);
            let mn = w.emit_muli(mv, nv, &i32_0d);
            w.emit_muli(bv, mn, &i32_0d)
        }
    }
}

pub(super) fn red_comb(w: &mut BodyWriter<'_>, op: ReduceOp, a: u64, b: u64, ty: &WireType) -> u64 {
    let code = match op {
        ReduceOp::Sum => Opcode::AddF,
        ReduceOp::Max => Opcode::MaxF,
        ReduceOp::Min => Opcode::MinF,
    };
    w.emit_binf(code, a, b, ty)
}

pub(super) fn to_mma(w: &mut BodyWriter<'_>, val_f32: u64, tag: TypeTag, shape: &[i64]) -> u64 {
    let mma_tag = match tag {
        TypeTag::F16 | TypeTag::BF16 => tag,
        _ => TypeTag::TF32,
    };
    w.emit_ftof(val_f32, &WireType::Tile(mma_tag, shape.into()))
}

pub(super) fn attn_scale(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    scale: Option<usize>,
    d_v: u64,
) -> u64 {
    if let Some(p) = scale {
        param_val(w, spec, p)
    } else {
        let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());
        let df = w.emit_itof(d_v, false, &f32_0d);
        w.emit_unaryf(Opcode::Rsqrt, df, &f32_0d)
    }
}
