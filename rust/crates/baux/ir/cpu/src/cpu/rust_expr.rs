//! Expression, dimension, and signature rendering for the `#![no_std]` Rust
//! emitter.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{Access, BinOp, BufParam, DType, Dim, Expr, KernelSpec, Shape, UnOp};

pub(super) const R: &str = "<f32 as Real>::";

pub(super) fn dim_rs(d: Dim, dims: &[&str]) -> String {
    match d {
        Dim::Lit(n) => format!("{n}usize"),
        Dim::Sym(s) => String::from(s),
        Dim::Var(i) => String::from(dims.get(i as usize).copied().unwrap_or("var")),
    }
}

pub(super) fn slot_rs(
    shape: Shape,
    rows: Dim,
    cols: Dim,
    dims: &[&str],
    r: &str,
    c: &str,
) -> String {
    match shape {
        Shape::Scalar => "0".into(),
        Shape::Vec(d) if d.same_in(cols, dims) => c.into(),
        Shape::Vec(d) if d.same_in(rows, dims) => r.into(),
        Shape::Vec(_) => "0".into(),
        Shape::Mat(_, n) => format!("{r} * {} + {c}", dim_rs(n, dims)),
        Shape::BatchedMat(..) => "0".into(),
    }
}

fn buf_rs(b: &BufParam, at: &str) -> String {
    if b.dtype == DType::F32 {
        format!("{}[{at}]", b.name)
    } else {
        format!("({}[{at}] as f32)", b.name)
    }
}

fn unop_rs(op: UnOp, v: &str) -> String {
    match op {
        UnOp::Neg => format!("(-{v})"),
        UnOp::Abs => format!("{R}abs({v})"),
        UnOp::Sqrt => format!("{R}sqrt({v})"),
        UnOp::Rsqrt => format!("(1.0f32 / {R}sqrt({v}))"),
        UnOp::Exp => format!("{R}exp({v})"),
        UnOp::Log => format!("{R}ln({v})"),
        UnOp::Tanh => format!(
            "{{ let x = {v}; let t = {R}exp(-2.0f32 * {R}abs(x)); \
             let y = (1.0f32 - t) / (1.0f32 + t); if x < 0.0f32 {{ -y }} else {{ y }} }}"
        ),
        UnOp::ToF32 | UnOp::ToF16 => String::from(v),
    }
}

fn binop_rs(op: BinOp, x: &str, y: &str) -> String {
    match op {
        BinOp::Add => format!("({x} + {y})"),
        BinOp::Sub => format!("({x} - {y})"),
        BinOp::Mul => format!("({x} * {y})"),
        BinOp::Div => format!("({x} / {y})"),
        BinOp::Max => format!("{R}max({x}, {y})"),
        BinOp::Min => format!("{R}min({x}, {y})"),
    }
}

fn atom_rs(e: &Expr, spec: &KernelSpec, rows: Dim, cols: Dim) -> Option<String> {
    Some(match e {
        Expr::BufElem(i) => buf_rs(&spec.bufs[*i], "idx"),
        Expr::BufRowCol(i) => {
            let b = &spec.bufs[*i];
            let at = slot_rs(b.shape, rows, cols, &spec.dims, "r", "c");
            buf_rs(b, &at)
        }
        Expr::Param(i) => String::from(spec.scalars[*i].name),
        Expr::Dim(d) => format!("({} as f32)", dim_rs(*d, &spec.dims)),
        Expr::RedVal => "red".into(),
        Expr::Acc => "acc_v".into(),
        Expr::ConstF32(v) => format!("{v:?}f32"),
        Expr::ConstU32(v) => format!("({v}u32 as f32)"),
        _ => return None,
    })
}

fn coord_rs(e: &Expr) -> Option<String> {
    Some(match e {
        Expr::Idx => "(idx as f32)".into(),
        Expr::Row => "(r as f32)".into(),
        Expr::Col => "(c as f32)".into(),
        Expr::IsDiag => "(if r == c { 1.0f32 } else { 0.0f32 })".into(),
        _ => return None,
    })
}

pub(super) fn expr_rs(e: &Expr, spec: &KernelSpec, rows: Dim, cols: Dim) -> String {
    if let Some(s) = atom_rs(e, spec, rows, cols) {
        return s;
    }
    if let Some(s) = coord_rs(e) {
        return s;
    }
    let go = |x: &Expr| expr_rs(x, spec, rows, cols);
    match e {
        Expr::Load(i, idx) => buf_rs(&spec.bufs[*i], &format!("({}) as usize", go(idx))),
        Expr::Un(op, x) => unop_rs(*op, &go(x)),
        Expr::Bin(op, a, b) => binop_rs(*op, &go(a), &go(b)),
        Expr::Fma(a, b, d) => format!("{R}mul_add({}, {}, {})", go(a), go(b), go(d)),
        Expr::Select(k, t, f) => format!(
            "(if {} > 0.0f32 {{ {} }} else {{ {} }})",
            go(k),
            go(t),
            go(f)
        ),
        Expr::Let(id, rhs, body) => format!("{{ let lv_{id}: f32 = {}; {} }}", go(rhs), go(body)),
        Expr::Var(id) => format!("lv_{id}"),
        _ => unreachable!(),
    }
}

pub(super) fn line(s: &mut String, depth: usize, text: &str) {
    for _ in 0..depth {
        s.push_str("    ");
    }
    s.push_str(text);
    s.push('\n');
}

fn rust_ty(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 | DType::Bf16 => "u16",
        DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => "u8",
        DType::U32 => "u32",
        DType::I32 => "i32",
    }
}

pub(super) fn signature(spec: &KernelSpec) -> String {
    let mut parts: Vec<String> = Vec::new();
    for d in &spec.dims {
        parts.push(format!("{d}: usize"));
    }
    for sc in &spec.scalars {
        parts.push(format!("{}: {}", sc.name, rust_ty(sc.dtype)));
    }
    for b in &spec.bufs {
        let ty = rust_ty(b.dtype);
        match (b.access, b.dtype) {
            (Access::Read, _) => parts.push(format!("{}: &[{ty}]", b.name)),
            _ => parts.push(format!("{}: &mut [{ty}]", b.name)),
        }
    }
    format!("pub fn {}({}) {{", spec.name, parts.join(", "))
}
