//! Metal 4 MSL expression, index, and let-hoisting renderer.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::super::uop::{BinOp, DType, Dim, Expr, KernelSpec, Shape, UnOp};
use super::emit::{NEG, POS, buf, load, store};

/// Index bindings for `Expr` rendering.
pub(crate) struct Cx {
    pub idx: &'static str,
    pub row: &'static str,
    pub col: &'static str,
    pub rc: &'static str,
    pub brc: &'static str,
    pub red: &'static str,
    pub acc: &'static str,
    pub rows: Dim,
    pub cols: Dim,
    pub inner: Option<Dim>,
    pub row_only: bool,
}

fn slot_inner(shape: Shape, dims: &[&str], cx: &Cx, inn: Dim) -> &'static str {
    match shape {
        Shape::Scalar => "0u",
        Shape::Vec(d) if d.same_in(cx.cols, dims) => cx.col,
        Shape::Vec(d) if d.same_in(inn, dims) => "j",
        Shape::Vec(d) if d.same_in(cx.rows, dims) => "o",
        Shape::Vec(_) => cx.row,
        Shape::Mat(a, b) if a.same_in(cx.rows, dims) && b.same_in(inn, dims) => cx.row,
        Shape::Mat(a, b) if a.same_in(cx.rows, dims) && b.same_in(cx.cols, dims) => "or_idx",
        Shape::Mat(..) | Shape::BatchedMat(..) => cx.rc,
    }
}

fn slot_row(shape: Shape, cx: &Cx) -> &'static str {
    match shape {
        Shape::Scalar => "0u",
        Shape::Vec(_) => cx.row,
        Shape::Mat(..) => cx.rc,
        Shape::BatchedMat(..) => cx.brc,
    }
}

pub(crate) fn slot(shape: Shape, dims: &[&str], cx: &Cx) -> &'static str {
    if let Some(inn) = cx.inner {
        return slot_inner(shape, dims, cx, inn);
    }
    if cx.row_only {
        return slot_row(shape, cx);
    }
    match shape {
        Shape::Scalar => "0u",
        Shape::Vec(d) if d.same_in(cx.cols, dims) => cx.col,
        Shape::Vec(d) if d.same_in(cx.rows, dims) => cx.row,
        Shape::Vec(_) => cx.row,
        Shape::Mat(..) => cx.rc,
        Shape::BatchedMat(..) => cx.brc,
    }
}

fn lit(v: f32) -> String {
    if v.is_infinite() {
        return if v > 0.0 { POS } else { NEG }.to_string();
    }
    format!("{v:?}f")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BindTy {
    Float,
    Uint,
    Ulong,
}

pub(crate) struct LetHoist<'a> {
    indent: &'a str,
    sep: &'a str,
    seq: u32,
    stmts: String,
    env: Vec<(u32, String, BindTy)>,
}

impl<'a> LetHoist<'a> {
    pub(crate) fn block(indent: &'a str) -> Self {
        Self {
            indent,
            sep: "\n",
            seq: 0,
            stmts: String::new(),
            env: Vec::new(),
        }
    }

    pub(crate) fn inline() -> Self {
        Self {
            indent: "",
            sep: " ",
            seq: 0,
            stmts: String::new(),
            env: Vec::new(),
        }
    }

    pub(crate) fn take(&mut self) -> String {
        core::mem::take(&mut self.stmts)
    }

    fn bind(&mut self, id: u32, val: String) {
        self.bind_ty(id, BindTy::Float, val);
    }

    fn bind_ty(&mut self, id: u32, ty: BindTy, val: String) {
        let name = format!("_v{}", self.seq);
        self.seq += 1;
        let msl = match ty {
            BindTy::Float => "float",
            BindTy::Uint => "uint",
            BindTy::Ulong => "ulong",
        };
        self.stmts.push_str(&format!(
            "{}const {msl} {name} = {val};{}",
            self.indent, self.sep
        ));
        self.env.push((id, name, ty));
    }

    fn lookup(&self, id: u32) -> Option<(&str, BindTy)> {
        self.env
            .iter()
            .rev()
            .find(|(k, _, _)| *k == id)
            .map(|(_, s, t)| (s.as_str(), *t))
    }
}

fn is_int(spec: &KernelSpec, e: &Expr, h: &LetHoist<'_>, extra: &mut Vec<(u32, bool)>) -> bool {
    match e {
        Expr::ConstU32(_) | Expr::Idx | Expr::Row | Expr::Col | Expr::Dim(_) | Expr::IsDiag => true,
        Expr::Param(i) => spec.scalars[*i].dtype == DType::U32,
        Expr::BufElem(i) | Expr::BufRowCol(i) | Expr::Load(i, _) => {
            spec.bufs[*i].dtype == DType::U32
        }
        Expr::Var(id) => {
            if let Some((_, is_i)) = extra.iter().rev().find(|(k, _)| *k == *id) {
                return *is_i;
            }
            matches!(h.lookup(*id), Some((_, BindTy::Uint | BindTy::Ulong)))
        }
        Expr::Select(_, t, f) => is_int(spec, t, h, extra) && is_int(spec, f, h, extra),
        Expr::Bin(_, a, b) => is_int(spec, a, h, extra) && is_int(spec, b, h, extra),
        Expr::Fma(a, b, c) => {
            is_int(spec, a, h, extra) && is_int(spec, b, h, extra) && is_int(spec, c, h, extra)
        }
        Expr::Let(id, rhs, body) => {
            let rhs_int = is_int(spec, rhs, h, extra);
            extra.push((*id, rhs_int));
            let res = is_int(spec, body, h, extra);
            extra.pop();
            res
        }
        _ => false,
    }
}

fn int_bin(op: BinOp, x: &str, y: &str) -> String {
    match op {
        BinOp::Add => format!("({x} + {y})"),
        BinOp::Sub => format!("({x} - {y})"),
        BinOp::Mul => format!("({x} * {y})"),
        BinOp::Div => format!("({x} / {y})"),
        BinOp::Max => format!("max({x}, {y})"),
        BinOp::Min => format!("min({x}, {y})"),
    }
}

fn idx_leaf(spec: &KernelSpec, e: &Expr, cx: &Cx) -> Option<String> {
    Some(match e {
        Expr::Row => format!("ulong({})", cx.row),
        Expr::Col => format!("ulong({})", cx.col),
        Expr::Idx => format!("ulong({})", cx.idx),
        Expr::Dim(d) => format!("ulong({})", d.expr_in(&spec.dims)),
        Expr::ConstU32(v) => format!("{v}ul"),
        Expr::IsDiag => format!("({} == {} ? 1ul : 0ul)", cx.row, cx.col),
        Expr::Param(i) if spec.scalars[*i].dtype == DType::U32 => {
            format!("ulong(arg.{})", spec.scalars[*i].name)
        }
        Expr::BufElem(i) if spec.bufs[*i].dtype == DType::U32 => {
            format!("ulong({}[{}])", buf(spec, *i), cx.idx)
        }
        Expr::BufRowCol(i) if spec.bufs[*i].dtype == DType::U32 => format!(
            "ulong({}[{}])",
            buf(spec, *i),
            slot(spec.bufs[*i].shape, &spec.dims, cx)
        ),
        _ => return None,
    })
}

fn expr_idx(spec: &KernelSpec, e: &Expr, cx: &Cx, h: &mut LetHoist<'_>) -> String {
    if let Some(s) = idx_leaf(spec, e, cx) {
        return s;
    }
    let mut extra = Vec::new();
    match e {
        Expr::Load(i, idx) if spec.bufs[*i].dtype == DType::U32 => {
            format!("ulong({}[{}])", buf(spec, *i), expr_idx(spec, idx, cx, h))
        }
        Expr::Fma(a, b, c)
            if is_int(spec, a, h, &mut extra)
                && is_int(spec, b, h, &mut extra)
                && is_int(spec, c, h, &mut extra) =>
        {
            format!(
                "({} * {} + {})",
                expr_idx(spec, a, cx, h),
                expr_idx(spec, b, cx, h),
                expr_idx(spec, c, cx, h)
            )
        }
        Expr::Bin(op, a, b) if is_int(spec, a, h, &mut extra) && is_int(spec, b, h, &mut extra) => {
            let va = expr_idx(spec, a, cx, h);
            let vb = expr_idx(spec, b, cx, h);
            int_bin(*op, &va, &vb)
        }
        Expr::Select(c, t, f) => {
            let vc = expr(spec, c, cx, h);
            let vt = expr_idx(spec, t, cx, h);
            let vf = expr_idx(spec, f, cx, h);
            format!("(({vc}) > 0.0f ? ({vt}) : ({vf}))")
        }
        Expr::Let(id, rhs, body) => {
            if is_int(spec, rhs, h, &mut extra) {
                let val = expr_idx(spec, rhs, cx, h);
                h.bind_ty(*id, BindTy::Ulong, val);
            } else {
                let val = expr(spec, rhs, cx, h);
                h.bind(*id, val);
            }
            let out = expr_idx(spec, body, cx, h);
            h.env.pop();
            out
        }
        Expr::Var(id) => match h.lookup(*id) {
            Some((name, BindTy::Ulong)) => name.to_string(),
            Some((name, BindTy::Uint)) => format!("ulong({name})"),
            Some((name, BindTy::Float)) => format!("ulong(uint({name}))"),
            None => format!("ulong(uint(_v{id}))"),
        },
        _ => format!("ulong(uint({}))", expr(spec, e, cx, h)),
    }
}

fn uint_leaf(spec: &KernelSpec, e: &Expr, cx: &Cx) -> Option<String> {
    Some(match e {
        Expr::Row => format!("uint({})", cx.row),
        Expr::Col => format!("uint({})", cx.col),
        Expr::Idx => format!("uint({})", cx.idx),
        Expr::Dim(d) => format!("uint({})", d.expr_in(&spec.dims)),
        Expr::ConstU32(v) => format!("{v}u"),
        Expr::IsDiag => format!("({} == {} ? 1u : 0u)", cx.row, cx.col),
        Expr::Param(i) if spec.scalars[*i].dtype == DType::U32 => {
            format!("uint(arg.{})", spec.scalars[*i].name)
        }
        Expr::BufElem(i) if spec.bufs[*i].dtype == DType::U32 => {
            format!("{}[{}]", buf(spec, *i), cx.idx)
        }
        Expr::BufRowCol(i) if spec.bufs[*i].dtype == DType::U32 => format!(
            "{}[{}]",
            buf(spec, *i),
            slot(spec.bufs[*i].shape, &spec.dims, cx)
        ),
        _ => return None,
    })
}

fn expr_uint(spec: &KernelSpec, e: &Expr, cx: &Cx, h: &mut LetHoist<'_>) -> String {
    if let Some(s) = uint_leaf(spec, e, cx) {
        return s;
    }
    let mut extra = Vec::new();
    match e {
        Expr::Load(i, idx) if spec.bufs[*i].dtype == DType::U32 => {
            format!("{}[{}]", buf(spec, *i), expr_idx(spec, idx, cx, h))
        }
        Expr::Fma(a, b, c)
            if is_int(spec, a, h, &mut extra)
                && is_int(spec, b, h, &mut extra)
                && is_int(spec, c, h, &mut extra) =>
        {
            format!(
                "({} * {} + {})",
                expr_uint(spec, a, cx, h),
                expr_uint(spec, b, cx, h),
                expr_uint(spec, c, cx, h)
            )
        }
        Expr::Bin(op, a, b) if is_int(spec, a, h, &mut extra) && is_int(spec, b, h, &mut extra) => {
            let va = expr_uint(spec, a, cx, h);
            let vb = expr_uint(spec, b, cx, h);
            int_bin(*op, &va, &vb)
        }
        Expr::Select(c, t, f) => {
            let vc = expr(spec, c, cx, h);
            let vt = expr_uint(spec, t, cx, h);
            let vf = expr_uint(spec, f, cx, h);
            format!("(({vc}) > 0.0f ? ({vt}) : ({vf}))")
        }
        Expr::Let(id, rhs, body) => {
            if is_int(spec, rhs, h, &mut extra) {
                let val = expr_uint(spec, rhs, cx, h);
                h.bind_ty(*id, BindTy::Uint, val);
            } else {
                let val = expr(spec, rhs, cx, h);
                h.bind(*id, val);
            }
            let out = expr_uint(spec, body, cx, h);
            h.env.pop();
            out
        }
        Expr::Var(id) => match h.lookup(*id) {
            Some((name, BindTy::Uint)) => name.to_string(),
            Some((name, BindTy::Ulong | BindTy::Float)) => format!("uint({name})"),
            None => format!("uint(_v{id})"),
        },
        _ => format!("uint({})", expr(spec, e, cx, h)),
    }
}

fn expr_un(op: UnOp, v: String) -> String {
    match op {
        UnOp::Neg => format!("(-{v})"),
        UnOp::Abs => format!("fabs({v})"),
        UnOp::Sqrt => format!("sqrt({v})"),
        UnOp::Rsqrt => format!("metal::precise::rsqrt({v})"),
        UnOp::Exp => format!("exp({v})"),
        UnOp::Log => format!("log({v})"),
        UnOp::Tanh => format!("tanh({v})"),
        UnOp::ToF32 => v,
        UnOp::ToF16 => format!("float(half({v}))"),
    }
}

fn expr_bin(op: BinOp, x: &str, y: &str) -> String {
    match op {
        BinOp::Add => format!("({x} + {y})"),
        BinOp::Sub => format!("({x} - {y})"),
        BinOp::Mul => format!("({x} * {y})"),
        BinOp::Div => format!("({x} / {y})"),
        BinOp::Max => format!("max({x}, {y})"),
        BinOp::Min => format!("min({x}, {y})"),
    }
}

fn expr_leaf(spec: &KernelSpec, e: &Expr, cx: &Cx) -> Option<String> {
    Some(match e {
        Expr::BufElem(i) => load(spec, *i, cx.idx),
        Expr::BufRowCol(i) => load(spec, *i, slot(spec.bufs[*i].shape, &spec.dims, cx)),
        Expr::Param(i) => format!("float(arg.{})", spec.scalars[*i].name),
        Expr::Dim(d) => format!("float({})", d.expr_in(&spec.dims)),
        Expr::RedVal => cx.red.to_string(),
        Expr::Acc => cx.acc.to_string(),
        Expr::ConstF32(v) => lit(*v),
        Expr::ConstU32(v) => format!("{v}.0f"),
        _ => return None,
    })
}

fn expr_coord(e: &Expr, cx: &Cx) -> Option<String> {
    Some(match e {
        Expr::Idx => format!("float({})", cx.idx),
        Expr::Row => format!("float({})", cx.row),
        Expr::Col => format!("float({})", cx.col),
        Expr::IsDiag => format!("({} == {} ? 1.0f : 0.0f)", cx.row, cx.col),
        _ => return None,
    })
}

pub(crate) fn expr(spec: &KernelSpec, e: &Expr, cx: &Cx, h: &mut LetHoist<'_>) -> String {
    if let Some(s) = expr_leaf(spec, e, cx) {
        return s;
    }
    if let Some(s) = expr_coord(e, cx) {
        return s;
    }
    match e {
        Expr::Load(i, idx) => format!("(float({}[{}]))", buf(spec, *i), expr_idx(spec, idx, cx, h)),
        Expr::Un(op, x) => expr_un(*op, expr(spec, x, cx, h)),
        Expr::Bin(op, a, b) => expr_bin(*op, &expr(spec, a, cx, h), &expr(spec, b, cx, h)),
        Expr::Fma(a, b, c) => format!(
            "fma({}, {}, {})",
            expr(spec, a, cx, h),
            expr(spec, b, cx, h),
            expr(spec, c, cx, h)
        ),
        Expr::Select(c, t, f) => {
            let vc = expr(spec, c, cx, h);
            let vt = expr(spec, t, cx, h);
            let vf = expr(spec, f, cx, h);
            format!("select({vf}, {vt}, ({vc}) > 0.0f)")
        }
        Expr::Let(id, rhs, body) => {
            let val = expr(spec, rhs, cx, h);
            h.bind(*id, val);
            let out = expr(spec, body, cx, h);
            h.env.pop();
            out
        }
        Expr::Var(id) => match h.lookup(*id) {
            Some((name, BindTy::Float)) => name.to_string(),
            Some((name, BindTy::Uint | BindTy::Ulong)) => format!("float({name})"),
            None => format!("_v{id}"),
        },
        _ => unreachable!(),
    }
}

/// Evaluate every store expression into `st_k` temporaries first (so
/// read-write buffers observe pre-store values), then emit the stores.
pub(crate) fn store_block(
    spec: &KernelSpec,
    cx: &Cx,
    stores: &[(usize, Expr)],
    indent: &str,
) -> String {
    let mut hoist = LetHoist::block(indent);
    let mut out = String::new();
    for (k, (dst, e)) in stores.iter().enumerate() {
        if spec.bufs[*dst].dtype == DType::U32 {
            let val = expr_uint(spec, e, cx, &mut hoist);
            out.push_str(&hoist.take());
            out.push_str(&format!("{indent}const uint st_{k} = {val};\n"));
            continue;
        }
        let val = expr(spec, e, cx, &mut hoist);
        out.push_str(&hoist.take());
        out.push_str(&format!("{indent}const float st_{k} = {val};\n"));
    }
    for (k, (dst, _)) in stores.iter().enumerate() {
        let at = slot(spec.bufs[*dst].shape, &spec.dims, cx);
        out.push_str(&format!(
            "{indent}{}\n",
            store(spec, *dst, at, &format!("st_{k}"))
        ));
    }
    out
}
