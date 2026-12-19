//! Scalar/tile expression and integer index lowering into `BodyWriter` SSA.

use alloc::vec::Vec;

use super::super::uop::{BinOp, DType, Dim, Expr, KernelSpec, Shape, UnOp};
use super::arith::{dim_val, param_val};
use super::expr::{ExprCtx, ExprMode, direct_vec, expr_key};
use super::pool::WireType;
use super::viewload::{load_ibuf, load_mode};
use super::wire::{Opcode, PRED_EQ, PRED_GT, TypeTag};
use super::writer::BodyWriter;

fn load_buf(
    ctx: &mut ExprCtx<'_>,
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
    flat: bool,
) -> u64 {
    let key = (buf, flat);
    if let Some(&cached) = ctx.loads.get(&key) {
        return cached;
    }
    let bshape = spec.bufs[buf].shape;
    let flat_vec = matches!(ctx.mode, ExprMode::Tile2d { rows, .. } if flat && matches!(bshape, Shape::Vec(_)) && !matches!(rows, Dim::Lit(1)));
    let val = if flat_vec {
        let idx = ctx.ensure_idx(w);
        ctx.load_flat(w, spec, buf, idx)
    } else {
        load_mode(ctx, w, spec, buf)
    };
    ctx.loads.insert(key, val);
    val
}

fn idx_intbuf(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    ctx: &mut ExprCtx<'_>,
    e: &Expr,
    i32_ty: &WireType,
) -> Option<u64> {
    match e {
        Expr::BufElem(i) if matches!(spec.bufs[*i].dtype, DType::U32 | DType::I32) => {
            let idx = ctx.ensure_idx(w);
            Some(ctx.load_int(w, spec, *i, idx))
        }
        Expr::BufRowCol(i) if matches!(spec.bufs[*i].dtype, DType::U32 | DType::I32) => {
            if let Some(v) = load_ibuf(ctx, w, spec, *i) {
                Some(v)
            } else if let Some(idx) = ctx.slot_int(w, spec, *i) {
                Some(ctx.load_int(w, spec, *i, idx))
            } else {
                let idx_f = lower_expr(w, spec, ctx, e);
                Some(w.emit_ftoi(idx_f, true, i32_ty))
            }
        }
        Expr::Load(i, idx_e) if matches!(spec.bufs[*i].dtype, DType::U32 | DType::I32) => {
            if direct_vec(spec, ctx, *i, idx_e)
                && let Some(v) = load_ibuf(ctx, w, spec, *i)
            {
                Some(v)
            } else {
                let idx = lower_idx(w, spec, ctx, idx_e);
                Some(ctx.load_int(w, spec, *i, idx))
            }
        }
        _ => None,
    }
}

fn idx_arith(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    ctx: &mut ExprCtx<'_>,
    e: &Expr,
    i32_ty: &WireType,
) -> Option<u64> {
    match e {
        Expr::Fma(a, b, c) => {
            let av = lower_idx(w, spec, ctx, a);
            let bv = lower_idx(w, spec, ctx, b);
            let cv = lower_idx(w, spec, ctx, c);
            let prod = w.emit_muli(av, bv, i32_ty);
            Some(w.emit_addi(prod, cv, i32_ty))
        }
        Expr::Bin(BinOp::Add, a, b) => {
            let av = lower_idx(w, spec, ctx, a);
            let bv = lower_idx(w, spec, ctx, b);
            Some(w.emit_addi(av, bv, i32_ty))
        }
        Expr::Bin(BinOp::Sub, a, b) => {
            let av = lower_idx(w, spec, ctx, a);
            let bv = lower_idx(w, spec, ctx, b);
            Some(w.emit_subi(av, bv, i32_ty))
        }
        Expr::Bin(BinOp::Mul, a, b) => {
            let av = lower_idx(w, spec, ctx, a);
            let bv = lower_idx(w, spec, ctx, b);
            Some(w.emit_muli(av, bv, i32_ty))
        }
        Expr::Let(id, rhs, body) => {
            let rv = lower_expr(w, spec, ctx, rhs);
            ctx.lets.push((*id, rv));
            let res = lower_idx(w, spec, ctx, body);
            ctx.lets.pop();
            Some(res)
        }
        _ => None,
    }
}

fn lower_idx(w: &mut BodyWriter<'_>, spec: &KernelSpec, ctx: &mut ExprCtx<'_>, e: &Expr) -> u64 {
    let mut key = Vec::new();
    let mut bound = Vec::new();
    expr_key(e, &ctx.lets, &mut bound, &mut key);
    if let Some(&hit) = ctx.idx_cse.get(&key) {
        return hit;
    }
    let i32_ty = WireType::Tile(TypeTag::I32, ctx.shape.clone());
    let out = match e {
        Expr::Row => ctx.ensure_row(w),
        Expr::Col => ctx.ensure_col(w),
        Expr::Idx => ctx.ensure_idx(w),
        Expr::Dim(d) => {
            let dv = dim_val(w, spec, *d);
            w.bcast_scalar(dv, TypeTag::I32, &ctx.shape)
        }
        Expr::ConstU32(v) => w.splat_i32(*v as i32, &ctx.shape),
        _ => idx_intbuf(w, spec, ctx, e, &i32_ty)
            .or_else(|| idx_arith(w, spec, ctx, e, &i32_ty))
            .unwrap_or_else(|| {
                let idx_f = lower_expr(w, spec, ctx, e);
                w.emit_ftoi(idx_f, true, &i32_ty)
            }),
    };
    ctx.idx_cse.insert(key, out);
    out
}

fn lower_un(w: &mut BodyWriter<'_>, op: UnOp, v: u64, shape: &[i64], f32_ty: &WireType) -> u64 {
    match op {
        UnOp::Neg => w.emit_unaryf(Opcode::NegF, v, f32_ty),
        UnOp::Abs => w.emit_unaryf(Opcode::AbsF, v, f32_ty),
        UnOp::Sqrt => w.emit_unaryf(Opcode::Sqrt, v, f32_ty),
        UnOp::Rsqrt => w.emit_unaryf(Opcode::Rsqrt, v, f32_ty),
        UnOp::Exp => w.emit_unaryf(Opcode::Exp, v, f32_ty),
        UnOp::Log => w.emit_unaryf(Opcode::Log, v, f32_ty),
        UnOp::Tanh => w.emit_unaryf(Opcode::TanH, v, f32_ty),
        UnOp::ToF32 => v,
        UnOp::ToF16 => {
            let h = w.emit_ftof(v, &WireType::Tile(TypeTag::F16, shape.into()));
            w.emit_ftof(h, f32_ty)
        }
    }
}

fn lower_bin(w: &mut BodyWriter<'_>, op: BinOp, lhs: u64, rhs: u64, f32_ty: &WireType) -> u64 {
    let code = match op {
        BinOp::Add => Opcode::AddF,
        BinOp::Sub => Opcode::SubF,
        BinOp::Mul => Opcode::MulF,
        BinOp::Div => Opcode::DivF,
        BinOp::Max => Opcode::MaxF,
        BinOp::Min => Opcode::MinF,
    };
    w.emit_binf(code, lhs, rhs, f32_ty)
}

fn lower_coord(
    w: &mut BodyWriter<'_>,
    ctx: &mut ExprCtx<'_>,
    e: &Expr,
    f32_ty: &WireType,
) -> Option<u64> {
    match e {
        Expr::RedVal => Some(
            ctx.red
                .unwrap_or_else(|| w.zero_tile(DType::F32, &ctx.shape)),
        ),
        Expr::Acc => Some(
            ctx.acc
                .unwrap_or_else(|| w.zero_tile(DType::F32, &ctx.shape)),
        ),
        Expr::ConstF32(v) => Some(w.splat_f32(*v, &ctx.shape)),
        Expr::ConstU32(v) => Some(w.splat_f32(*v as f32, &ctx.shape)),
        Expr::Idx => {
            let v = ctx.ensure_idx(w);
            Some(w.emit_itof(v, true, f32_ty))
        }
        Expr::Row => {
            let v = ctx.ensure_row(w);
            Some(w.emit_itof(v, true, f32_ty))
        }
        Expr::Col => {
            let v = ctx.ensure_col(w);
            Some(w.emit_itof(v, true, f32_ty))
        }
        Expr::IsDiag => {
            let r = ctx.ensure_row(w);
            let c = ctx.ensure_col(w);
            let eq = w.emit_cmpi(PRED_EQ, r, c, &ctx.shape);
            let one = w.splat_f32(1.0, &ctx.shape);
            let zero = w.splat_f32(0.0, &ctx.shape);
            Some(w.emit_select(eq, one, zero, f32_ty))
        }
        _ => None,
    }
}

fn lower_op(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    ctx: &mut ExprCtx<'_>,
    e: &Expr,
    f32_ty: &WireType,
) -> u64 {
    match e {
        Expr::BufElem(i) => load_buf(ctx, w, spec, *i, true),
        Expr::BufRowCol(i) => load_buf(ctx, w, spec, *i, false),
        Expr::Load(i, idx_e) => {
            if direct_vec(spec, ctx, *i, idx_e) {
                load_buf(ctx, w, spec, *i, false)
            } else {
                let idx_i = lower_idx(w, spec, ctx, idx_e);
                ctx.load_flat(w, spec, *i, idx_i)
            }
        }
        Expr::Param(i) => {
            let p = param_val(w, spec, *i);
            w.bcast_scalar(p, TypeTag::F32, &ctx.shape)
        }
        Expr::Dim(d) => {
            let dv = dim_val(w, spec, *d);
            let f0 = w.emit_itof(dv, false, &WireType::Tile(TypeTag::F32, Vec::new()));
            w.bcast_scalar(f0, TypeTag::F32, &ctx.shape)
        }
        Expr::Un(op, x) => {
            let v = lower_expr(w, spec, ctx, x);
            lower_un(w, *op, v, &ctx.shape, f32_ty)
        }
        Expr::Bin(op, a, b) => {
            let lhs = lower_expr(w, spec, ctx, a);
            let rhs = lower_expr(w, spec, ctx, b);
            lower_bin(w, *op, lhs, rhs, f32_ty)
        }
        Expr::Fma(a, b, c) => {
            let va = lower_expr(w, spec, ctx, a);
            let vb = lower_expr(w, spec, ctx, b);
            let vc = lower_expr(w, spec, ctx, c);
            w.emit_fma(va, vb, vc, f32_ty)
        }
        Expr::Select(cond, t, f) => {
            let vc = lower_expr(w, spec, ctx, cond);
            let vt = lower_expr(w, spec, ctx, t);
            let vf = lower_expr(w, spec, ctx, f);
            let z = w.splat_f32(0.0, &ctx.shape);
            let gt = w.emit_cmpf(PRED_GT, vc, z, &ctx.shape);
            w.emit_select(gt, vt, vf, f32_ty)
        }
        Expr::Let(id, rhs, body) => {
            let rv = lower_expr(w, spec, ctx, rhs);
            ctx.lets.push((*id, rv));
            let res = lower_expr(w, spec, ctx, body);
            ctx.lets.pop();
            res
        }
        _ => w.zero_tile(DType::F32, &ctx.shape),
    }
}

pub(super) fn lower_expr(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    ctx: &mut ExprCtx<'_>,
    e: &Expr,
) -> u64 {
    if let Expr::Var(id) = e
        && let Some(&(_, ssa)) = ctx.lets.iter().rev().find(|(k, _)| k == id)
    {
        return ssa;
    }
    let mut key = Vec::new();
    let mut bound = Vec::new();
    expr_key(e, &ctx.lets, &mut bound, &mut key);
    if let Some(&hit) = ctx.expr_cse.get(&key) {
        return hit;
    }
    let f32_ty = WireType::Tile(TypeTag::F32, ctx.shape.clone());
    let out = lower_coord(w, ctx, e, &f32_ty).unwrap_or_else(|| lower_op(w, spec, ctx, e, &f32_ty));
    ctx.expr_cse.insert(key, out);
    out
}
