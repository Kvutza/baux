//! Compact buffer and scalar expression constructors shared across canonical
//! kernel specifications in `baux::ir::ops`.

use super::super::uop::{Access, BufParam, DType, Expr, Shape, buf};

pub(super) fn rd(name: &'static str, shape: Shape) -> BufParam {
    buf(name, DType::F32, shape, Access::Read)
}

pub(super) fn wr(name: &'static str, shape: Shape) -> BufParam {
    buf(name, DType::F32, shape, Access::Write)
}

pub(super) fn rw(name: &'static str, shape: Shape) -> BufParam {
    buf(name, DType::F32, shape, Access::ReadWrite)
}

pub(super) fn ru(name: &'static str, shape: Shape) -> BufParam {
    buf(name, DType::U32, shape, Access::Read)
}

pub(super) fn p(i: usize) -> Expr {
    Expr::param(i)
}

pub(super) fn c(v: f32) -> Expr {
    Expr::c(v)
}
