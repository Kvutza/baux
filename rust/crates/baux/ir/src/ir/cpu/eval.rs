//! Core `#![no_std]` CPU reference expression evaluator and buffer helpers.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{BinOp, DType, Dim, Expr, KernelSpec, ReduceOp, Shape, UnOp};
use baux_semantics::real::Real;

pub(super) type Env<'a> = &'a [(&'a str, u32)];

pub(super) struct Cx<'a> {
    pub env: Env<'a>,
    pub scalars: &'a [f32],
    pub rows: Dim,
    pub cols: Dim,
    pub inner: Option<Dim>,
    pub nc: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Pos {
    pub idx: usize,
    pub b: usize,
    pub r: usize,
    pub c: usize,
    pub o: usize,
    pub j: usize,
}

pub(super) struct Run<'a> {
    pub spec: &'a KernelSpec,
    pub env: Env<'a>,
    pub scalars: &'a [f32],
    pub bufs: &'a mut [Vec<f32>],
    pub u32_bufs: &'a [Vec<u32>],
}

pub(super) struct State<'a> {
    pub spec: &'a KernelSpec,
    pub cx: &'a Cx<'a>,
    pub bufs: &'a [Vec<f32>],
    pub u32_bufs: &'a [Vec<u32>],
    pub pos: Pos,
    pub red: f32,
    pub acc: f32,
}

pub(super) fn dim(d: Dim, dims: &[&str], env: Env<'_>) -> Result<usize, String> {
    d.resolve_in(dims, env).map(|v| v as usize)
}

pub(super) fn red_init(op: ReduceOp) -> f32 {
    match op {
        ReduceOp::Sum => 0.0,
        ReduceOp::Max => f32::NEG_INFINITY,
        ReduceOp::Min => f32::INFINITY,
    }
}

pub(super) fn red_step(op: ReduceOp, acc: f32, v: f32) -> f32 {
    match op {
        ReduceOp::Sum => acc + v,
        ReduceOp::Max => Real::max(acc, v),
        ReduceOp::Min => Real::min(acc, v),
    }
}

fn slot_inner(
    shape: Shape,
    dims: &[&str],
    cx: &Cx<'_>,
    pos: Pos,
    inn: Dim,
) -> Result<usize, String> {
    match shape {
        Shape::Scalar => Ok(0),
        Shape::Vec(d) if d.same_in(cx.cols, dims) => Ok(pos.c),
        Shape::Vec(d) if d.same_in(inn, dims) => Ok(pos.j),
        Shape::Vec(d) if d.same_in(cx.rows, dims) => Ok(pos.o),
        Shape::Vec(_) => Err("vector dim matches none of outer/reduce/inner".into()),
        Shape::Mat(a, b) if a.same_in(cx.rows, dims) && b.same_in(inn, dims) => Ok(pos.r),
        Shape::Mat(a, b) if a.same_in(cx.rows, dims) && b.same_in(cx.cols, dims) => {
            Ok(pos.o * cx.nc + pos.c)
        }
        Shape::Mat(..) | Shape::BatchedMat(..) => Ok(pos.idx),
    }
}

/// Shape-directed element index for broadcast loads and stores.
pub(super) fn slot(shape: Shape, dims: &[&str], cx: &Cx<'_>, pos: Pos) -> Result<usize, String> {
    if let Some(inn) = cx.inner {
        return slot_inner(shape, dims, cx, pos, inn);
    }
    match shape {
        Shape::Scalar => Ok(0),
        Shape::Vec(d) if d.same_in(cx.cols, dims) => Ok(pos.c),
        Shape::Vec(d) if d.same_in(cx.rows, dims) => Ok(pos.r),
        Shape::Vec(_) => Err("vector dim matches neither rows nor cols".into()),
        Shape::Mat(_, n) => Ok(pos.r * dim(n, dims, cx.env)? + pos.c),
        Shape::BatchedMat(_, m, n) => Ok(pos.b * dim(m, dims, cx.env)? * dim(n, dims, cx.env)?
            + pos.r * dim(n, dims, cx.env)?
            + pos.c),
    }
}

fn load(bufs: &[Vec<f32>], i: usize, at: usize) -> Result<f32, String> {
    bufs[i]
        .get(at)
        .copied()
        .ok_or_else(|| format!("buf {i} index {at} out of bounds"))
}

fn load_any(st: &State<'_>, i: usize, at: usize) -> Result<f32, String> {
    match st.spec.bufs[i].dtype {
        DType::U32 => st.u32_bufs[i]
            .get(at)
            .map(|&v| <f32 as Real>::from_word(v))
            .ok_or_else(|| format!("u32 buf {i} index {at} out of bounds")),
        DType::I32 => st.u32_bufs[i]
            .get(at)
            .map(|&v| (v as i32) as f32)
            .ok_or_else(|| format!("i32 buf {i} index {at} out of bounds")),
        _ => load(st.bufs, i, at),
    }
}

fn idx_leaf(e: &Expr, st: &State<'_>) -> Option<Result<usize, String>> {
    match e {
        Expr::Row => Some(Ok(st.pos.r)),
        Expr::Col => Some(Ok(st.pos.c)),
        Expr::Idx => Some(Ok(st.pos.idx)),
        Expr::Dim(d) => Some(d.resolve_in(&st.spec.dims, st.cx.env).map(|v| v as usize)),
        Expr::ConstU32(v) => Some(Ok(*v as usize)),
        Expr::BufElem(i) if st.spec.bufs[*i].dtype == DType::U32 => {
            Some(u32_at(st.u32_bufs, *i, st.pos.idx))
        }
        Expr::BufRowCol(i) if st.spec.bufs[*i].dtype == DType::U32 => Some(
            slot(st.spec.bufs[*i].shape, &st.spec.dims, st.cx, st.pos)
                .and_then(|at| u32_at(st.u32_bufs, *i, at)),
        ),
        _ => None,
    }
}

fn eval_idx(e: &Expr, st: &State<'_>, lets: &mut Vec<(u32, f32)>) -> Result<usize, String> {
    if let Some(res) = idx_leaf(e, st) {
        return res;
    }
    match e {
        Expr::Load(i, idx) if st.spec.bufs[*i].dtype == DType::U32 => {
            let at = eval_idx(idx, st, lets)?;
            u32_at(st.u32_bufs, *i, at)
        }
        Expr::Fma(a, b, c) => {
            let av = eval_idx(a, st, lets)?;
            let bv = eval_idx(b, st, lets)?;
            let cv = eval_idx(c, st, lets)?;
            av.checked_mul(bv)
                .and_then(|p| p.checked_add(cv))
                .ok_or_else(|| String::from("load index integer overflow"))
        }
        Expr::Bin(BinOp::Add, a, b) => eval_idx(a, st, lets)?
            .checked_add(eval_idx(b, st, lets)?)
            .ok_or_else(|| String::from("load index add overflow")),
        Expr::Bin(BinOp::Sub, a, b) => eval_idx(a, st, lets)?
            .checked_sub(eval_idx(b, st, lets)?)
            .ok_or_else(|| String::from("load index sub underflow")),
        Expr::Bin(BinOp::Mul, a, b) => eval_idx(a, st, lets)?
            .checked_mul(eval_idx(b, st, lets)?)
            .ok_or_else(|| String::from("load index mul overflow")),
        Expr::Let(id, rhs, body) => {
            let v = eval_scoped(rhs, st, lets)?;
            lets.push((*id, v));
            let res = eval_idx(body, st, lets);
            lets.pop();
            res
        }
        _ => {
            let raw = eval_scoped(e, st, lets)?;
            if !raw.is_finite() || raw < 0.0 {
                return Err(format!("invalid load index {raw}"));
            }
            Ok(raw as u32 as usize)
        }
    }
}

fn eval_un(op: UnOp, v: f32) -> f32 {
    match op {
        UnOp::Neg => -v,
        UnOp::Abs => Real::abs(v),
        UnOp::Sqrt => Real::sqrt(v),
        UnOp::Rsqrt => 1.0 / Real::sqrt(v),
        UnOp::Exp => Real::exp(v),
        UnOp::Log => Real::ln(v),
        UnOp::Tanh => {
            let t = Real::exp(-2.0 * Real::abs(v));
            let y = (1.0 - t) / (1.0 + t);
            if v < 0.0 { -y } else { y }
        }
        UnOp::ToF32 => v,
        UnOp::ToF16 => crate::target::decode_half(crate::target::encode_half(v)),
    }
}

fn eval_bin(op: BinOp, x: f32, y: f32) -> f32 {
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => x / y,
        BinOp::Max => Real::max(x, y),
        BinOp::Min => Real::min(x, y),
    }
}

fn eval_leaf(e: &Expr, st: &State<'_>) -> Option<Result<f32, String>> {
    match e {
        Expr::BufElem(i) => Some(load_any(st, *i, st.pos.idx)),
        Expr::BufRowCol(i) => Some(
            slot(st.spec.bufs[*i].shape, &st.spec.dims, st.cx, st.pos)
                .and_then(|at| load_any(st, *i, at)),
        ),
        Expr::Param(i) => Some(Ok(st.cx.scalars[*i])),
        Expr::Dim(d) => Some(
            d.resolve_in(&st.spec.dims, st.cx.env)
                .map(<f32 as Real>::from_word),
        ),
        Expr::RedVal => Some(Ok(st.red)),
        Expr::Acc => Some(Ok(st.acc)),
        Expr::ConstF32(v) => Some(Ok(*v)),
        Expr::ConstU32(v) => Some(Ok(<f32 as Real>::from_word(*v))),
        _ => None,
    }
}

fn eval_coord(e: &Expr, pos: Pos) -> Option<f32> {
    match e {
        Expr::Idx => Some(<f32 as Real>::from_idx(pos.idx)),
        Expr::Row => Some(<f32 as Real>::from_idx(pos.r)),
        Expr::Col => Some(<f32 as Real>::from_idx(pos.c)),
        Expr::IsDiag => Some(if pos.r == pos.c { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn eval_scoped(e: &Expr, st: &State<'_>, lets: &mut Vec<(u32, f32)>) -> Result<f32, String> {
    if let Some(res) = eval_leaf(e, st) {
        return res;
    }
    if let Some(val) = eval_coord(e, st.pos) {
        return Ok(val);
    }
    Ok(match e {
        Expr::Load(i, idx) => {
            let at = eval_idx(idx, st, lets)?;
            load_any(st, *i, at)?
        }
        Expr::Un(op, x) => eval_un(*op, eval_scoped(x, st, lets)?),
        Expr::Bin(op, a, b) => {
            let x = eval_scoped(a, st, lets)?;
            let y = eval_scoped(b, st, lets)?;
            eval_bin(*op, x, y)
        }
        Expr::Fma(a, b, d) => {
            let va = eval_scoped(a, st, lets)?;
            let vb = eval_scoped(b, st, lets)?;
            let vd = eval_scoped(d, st, lets)?;
            Real::mul_add(va, vb, vd)
        }
        Expr::Select(k, t, f) => {
            let branch = if eval_scoped(k, st, lets)? > 0.0 {
                t
            } else {
                f
            };
            eval_scoped(branch, st, lets)?
        }
        Expr::Let(id, rhs, body) => {
            let v = eval_scoped(rhs, st, lets)?;
            lets.push((*id, v));
            let res = eval_scoped(body, st, lets);
            lets.pop();
            res?
        }
        Expr::Var(id) => lets
            .iter()
            .rev()
            .find(|(k, _)| *k == *id)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("unbound Expr::Var({id})"))?,
        _ => unreachable!(),
    })
}

pub(super) fn eval_expr(e: &Expr, st: &State<'_>) -> Result<f32, String> {
    let mut lets = Vec::new();
    eval_scoped(e, st, &mut lets)
}

pub(super) fn store(bufs: &mut [Vec<f32>], i: usize, at: usize, v: f32) -> Result<(), String> {
    match bufs[i].get_mut(at) {
        Some(cell) => {
            *cell = v;
            Ok(())
        }
        None => Err(format!("buf {i} store index {at} out of bounds")),
    }
}

pub(super) fn u32_at(bufs: &[Vec<u32>], i: usize, at: usize) -> Result<usize, String> {
    bufs[i]
        .get(at)
        .map(|v| *v as usize)
        .ok_or_else(|| format!("u32 buf {i} index {at} out of bounds"))
}

pub(super) fn check_bufs(
    spec: &KernelSpec,
    env: Env<'_>,
    scalars: &[f32],
    bufs: &[Vec<f32>],
    u32_bufs: &[Vec<u32>],
) -> Result<(), String> {
    if bufs.len() != spec.bufs.len() || u32_bufs.len() != spec.bufs.len() {
        return Err(format!(
            "{}: expected {} buffer slots",
            spec.name,
            spec.bufs.len()
        ));
    }
    if scalars.len() < spec.scalars.len() {
        return Err(format!(
            "{}: expected {} scalars",
            spec.name,
            spec.scalars.len()
        ));
    }
    for (i, b) in spec.bufs.iter().enumerate() {
        let want = b.shape.elems_in(&spec.dims, env)?;
        let have = match b.dtype {
            DType::U32 | DType::I32 => u32_bufs[i].len(),
            _ => bufs[i].len(),
        };
        if have < want {
            return Err(format!(
                "{}: buf '{}' has {have} < {want} elems",
                spec.name, b.name
            ));
        }
    }
    Ok(())
}
