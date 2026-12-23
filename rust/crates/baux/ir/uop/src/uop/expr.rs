//! Pure functional scalar expression DAG (`Expr`) and operator enums for
//! fused map, reduce, and epilogue bodies.

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::scalar::{Dim, Shape};

/// Unary scalar operations in `Expr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnOp {
    Neg,
    Abs,
    Sqrt,
    Rsqrt,
    Exp,
    Log,
    Tanh,
    ToF32,
    ToF16,
}

/// Binary scalar operations in `Expr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

/// Deterministic tree-reduction operations (`0` FP atomics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

/// Pure functional scalar expression DAG for fused map/reduce/epilogue bodies.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// Element `buf[idx]` loaded as `f32` (auto-widening FP16/BF16).
    BufElem(usize),
    /// Element `buf[row * stride + col]` loaded as `f32`.
    BufRowCol(usize),
    /// Indexed load `buf[u32(idx)]` cast to `f32` (gather, RoPE pairs, mHC
    /// streams, SwiGLU split).
    Load(usize, Box<Expr>),
    /// Scalar uniform parameter index into `KernelSpec::scalars`.
    Param(usize),
    /// Symbolic or literal dimension value cast to `f32`.
    Dim(Dim),
    /// Reduced scalar value produced by `RowReduce` (available in `post`
    /// stores).
    RedVal,
    /// Current register tile accumulator value inside a `Gemm` epilogue.
    Acc,
    /// Constant `f32` literal.
    ConstF32(f32),
    /// Constant `u32` literal.
    ConstU32(u32),
    /// Flat element index (as `f32`).
    Idx,
    /// Row index (as `f32`).
    Row,
    /// Column index (as `f32`).
    Col,
    /// Diagonal predicate `row == col ? 1.0 : 0.0`.
    IsDiag,
    /// Unary op.
    Un(UnOp, Box<Expr>),
    /// Binary op.
    Bin(BinOp, Box<Expr>, Box<Expr>),
    /// Fused multiply-add `a * b + c`.
    Fma(Box<Expr>, Box<Expr>, Box<Expr>),
    /// Branchless select `cond > 0 ? t : f`.
    Select(Box<Expr>, Box<Expr>, Box<Expr>),
    /// Scoped shared subexpression binding `let v{id} = rhs in body`.
    Let(u32, Box<Expr>, Box<Expr>),
    /// Reference to an enclosing `Expr::Let(id, ..)` binding.
    Var(u32),
}

impl Expr {
    pub fn buf(i: usize) -> Self {
        Self::BufElem(i)
    }

    pub fn mat(i: usize) -> Self {
        Self::BufRowCol(i)
    }

    pub fn load(buf: usize, idx: Self) -> Self {
        Self::Load(buf, Box::new(idx))
    }

    pub fn param(i: usize) -> Self {
        Self::Param(i)
    }

    pub fn dim(d: Dim) -> Self {
        Self::Dim(d)
    }

    pub fn acc() -> Self {
        Self::Acc
    }

    pub fn c(v: f32) -> Self {
        Self::ConstF32(v)
    }

    pub fn un(op: UnOp, x: Self) -> Self {
        Self::Un(op, Box::new(x))
    }

    pub fn bin(op: BinOp, a: Self, b: Self) -> Self {
        Self::Bin(op, Box::new(a), Box::new(b))
    }

    #[allow(clippy::should_implement_trait)]
    pub fn add(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Add, a, b)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn sub(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Sub, a, b)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn mul(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Mul, a, b)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn div(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Div, a, b)
    }

    pub fn max(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Max, a, b)
    }

    pub fn fma(a: Self, b: Self, c: Self) -> Self {
        Self::Fma(Box::new(a), Box::new(b), Box::new(c))
    }

    pub fn sel(cond: Self, t: Self, f: Self) -> Self {
        Self::Select(Box::new(cond), Box::new(t), Box::new(f))
    }

    pub fn let_in(id: u32, rhs: Self, body: Self) -> Self {
        Self::Let(id, Box::new(rhs), Box::new(body))
    }

    pub fn var(id: u32) -> Self {
        Self::Var(id)
    }

    /// Returns true if `self` references element coordinates or buffer loads
    /// that cannot be evaluated purely inside a `matmul2d` register tile.
    pub fn needs_coords(&self) -> bool {
        match self {
            Self::BufElem(_)
            | Self::BufRowCol(_)
            | Self::Load(_, _)
            | Self::RedVal
            | Self::Idx
            | Self::Row
            | Self::Col
            | Self::IsDiag => true,
            Self::Param(_)
            | Self::Dim(_)
            | Self::Acc
            | Self::ConstF32(_)
            | Self::ConstU32(_)
            | Self::Var(_) => false,
            Self::Un(_, x) => x.needs_coords(),
            Self::Bin(_, a, b) | Self::Let(_, a, b) => a.needs_coords() || b.needs_coords(),
            Self::Fma(a, b, c) | Self::Select(a, b, c) => {
                a.needs_coords() || b.needs_coords() || c.needs_coords()
            }
        }
    }
}

pub fn expr_bufs(e: &Expr, out: &mut Vec<usize>) {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => out.push(*i),
        Expr::Load(i, idx) => {
            out.push(*i);
            expr_bufs(idx, out);
        }
        Expr::Un(_, x) => expr_bufs(x, out),
        Expr::Bin(_, a, b) | Expr::Let(_, a, b) => {
            expr_bufs(a, out);
            expr_bufs(b, out);
        }
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            expr_bufs(a, out);
            expr_bufs(b, out);
            expr_bufs(c, out);
        }
        Expr::Param(_)
        | Expr::Dim(_)
        | Expr::RedVal
        | Expr::Acc
        | Expr::ConstF32(_)
        | Expr::ConstU32(_)
        | Expr::Idx
        | Expr::Row
        | Expr::Col
        | Expr::IsDiag
        | Expr::Var(_) => {}
    }
}

pub fn is_colpost(shape: Shape, dims: &[&str], rows: Dim, cols: Dim) -> bool {
    match shape {
        Shape::Mat(..) | Shape::BatchedMat(..) => true,
        Shape::Vec(d) => d.same_in(cols, dims) && !d.same_in(rows, dims),
        Shape::Scalar => false,
    }
}
