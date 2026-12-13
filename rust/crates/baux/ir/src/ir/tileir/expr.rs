//! Expression lowering context, hoisted view descriptors, and CSE key hashing.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use super::super::uop::{Dim, Expr, KernelSpec, Shape};

#[derive(Clone, Copy)]
pub(super) enum ViewKind {
    Scalar,
    RowVec,
    ColVec,
    Mat2d,
    Batch3d,
    OuterInner,
    OuterRed,
    OuterVec,
    RedVec,
    InnerVec,
}

#[derive(Clone, Copy)]
pub(super) struct ViewEntry {
    pub(super) pv: u64,
    pub(super) kind: ViewKind,
}

pub(super) enum ExprMode<'a> {
    Tile2d {
        tm: i64,
        tn: i64,
        rows: Dim,
        cols: Dim,
        m_v: u64,
        n_v: u64,
        batch: Option<u64>,
        tile_m: u64,
        tile_n: u64,
        lat: u32,
    },
    Row1d {
        blk: i64,
        cols_v: u64,
        row: u64,
        col_tile: u64,
        c0: u64,
        views: &'a BTreeMap<usize, ViewEntry>,
    },
    Axis1d {
        blk: i64,
        nr: u64,
        ni: u64,
        o: u64,
        r: u64,
        inner_tile: u64,
        c0: u64,
        views: &'a BTreeMap<usize, ViewEntry>,
    },
    Axis2d {
        rt: i64,
        blk: i64,
        nr: u64,
        ni: u64,
        o: u64,
        r_tile: u64,
        inner_tile: u64,
        c0: u64,
        views: &'a BTreeMap<usize, ViewEntry>,
    },
}

pub(super) struct ExprCtx<'a> {
    pub(super) shape: Vec<i64>,
    pub(super) mode: ExprMode<'a>,
    pub(super) tok: u64,
    pub(super) read_tok: u64,
    pub(super) red: Option<u64>,
    pub(super) acc: Option<u64>,
    pub(super) row_i32: Option<u64>,
    pub(super) col_i32: Option<u64>,
    pub(super) idx_i32: Option<u64>,
    pub(super) in_bounds: Option<u64>,
    pub(super) loads: BTreeMap<(usize, bool), u64>,
    pub(super) ibufs: BTreeMap<usize, u64>,
    pub(super) flat_cse: BTreeMap<(usize, u64), u64>,
    pub(super) expr_cse: BTreeMap<Vec<u8>, u64>,
    pub(super) idx_cse: BTreeMap<Vec<u8>, u64>,
    pub(super) lets: Vec<(u32, u64)>,
}

impl<'a> ExprCtx<'a> {
    pub(super) fn new(
        shape: Vec<i64>,
        mode: ExprMode<'a>,
        tok: u64,
        red: Option<u64>,
        acc: Option<u64>,
    ) -> Self {
        Self {
            shape,
            mode,
            tok,
            read_tok: tok,
            red,
            acc,
            row_i32: None,
            col_i32: None,
            idx_i32: None,
            in_bounds: None,
            loads: BTreeMap::new(),
            ibufs: BTreeMap::new(),
            flat_cse: BTreeMap::new(),
            expr_cse: BTreeMap::new(),
            idx_cse: BTreeMap::new(),
            lets: Vec::new(),
        }
    }
}

pub(super) fn collect_bufs(e: &Expr, out: &mut Vec<usize>) {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => {
            if !out.contains(i) {
                out.push(*i);
            }
        }
        Expr::Load(_, idx) | Expr::Un(_, idx) => collect_bufs(idx, out),
        Expr::Bin(_, a, b) | Expr::Let(_, a, b) => {
            collect_bufs(a, out);
            collect_bufs(b, out);
        }
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            collect_bufs(a, out);
            collect_bufs(b, out);
            collect_bufs(c, out);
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

pub(super) fn collect_rloads(
    e: &Expr,
    spec: &KernelSpec,
    rows: Dim,
    cols: Dim,
    out: &mut Vec<usize>,
) {
    match e {
        Expr::Load(i, idx) => {
            if matches!(idx.as_ref(), Expr::Row | Expr::Col)
                && matches!(
                    spec.bufs[*i].shape,
                    Shape::Vec(d) if d.same_in(rows, &spec.dims) || d.same_in(cols, &spec.dims)
                )
                && !out.contains(i)
            {
                out.push(*i);
            }
            collect_rloads(idx, spec, rows, cols, out);
        }
        Expr::Un(_, x) => collect_rloads(x, spec, rows, cols, out),
        Expr::Bin(_, a, b) | Expr::Let(_, a, b) => {
            collect_rloads(a, spec, rows, cols, out);
            collect_rloads(b, spec, rows, cols, out);
        }
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            collect_rloads(a, spec, rows, cols, out);
            collect_rloads(b, spec, rows, cols, out);
            collect_rloads(c, spec, rows, cols, out);
        }
        _ => {}
    }
}

pub(super) fn direct_vec(spec: &KernelSpec, ctx: &ExprCtx<'_>, buf: usize, idx_e: &Expr) -> bool {
    match ctx.mode {
        ExprMode::Tile2d { rows, cols, .. } => match (idx_e, spec.bufs[buf].shape) {
            (Expr::Col, Shape::Vec(d)) => d.same_in(cols, &spec.dims),
            (Expr::Row, Shape::Vec(d)) => {
                d.same_in(rows, &spec.dims) && !d.same_in(cols, &spec.dims)
            }
            _ => false,
        },
        ExprMode::Row1d { views, .. } => matches!(
            (idx_e, views.get(&buf).map(|v| v.kind)),
            (Expr::Col, Some(ViewKind::ColVec)) | (Expr::Row, Some(ViewKind::RowVec))
        ),
        ExprMode::Axis1d { .. } | ExprMode::Axis2d { .. } => false,
    }
}

fn key_dim(d: Dim, out: &mut Vec<u8>) {
    out.push(4);
    match d {
        Dim::Lit(v) => {
            out.push(0);
            out.extend_from_slice(&v.to_le_bytes());
        }
        Dim::Sym(s) => {
            out.push(1);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        Dim::Var(i) => {
            out.push(2);
            out.extend_from_slice(&i.to_le_bytes());
        }
    }
}

fn key_var(id: u32, lets: &[(u32, u64)], bound: &[u32], out: &mut Vec<u8>) {
    out.push(18);
    if let Some(depth) = bound.iter().rev().position(|&k| k == id) {
        out.push(0);
        out.extend_from_slice(&(depth as u32).to_le_bytes());
    } else if let Some(&(_, ssa)) = lets.iter().rev().find(|&&(k, _)| k == id) {
        out.push(1);
        out.extend_from_slice(&ssa.to_le_bytes());
    } else {
        out.push(2);
        out.extend_from_slice(&id.to_le_bytes());
    }
}

fn key_scalar(e: &Expr, out: &mut Vec<u8>) -> bool {
    match e {
        Expr::BufElem(i) => {
            out.push(0);
            out.extend_from_slice(&(*i as u32).to_le_bytes());
        }
        Expr::BufRowCol(i) => {
            out.push(1);
            out.extend_from_slice(&(*i as u32).to_le_bytes());
        }
        Expr::Param(i) => {
            out.push(3);
            out.extend_from_slice(&(*i as u32).to_le_bytes());
        }
        Expr::Dim(d) => key_dim(*d, out),
        Expr::ConstF32(v) => {
            out.push(7);
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        Expr::ConstU32(v) => {
            out.push(8);
            out.extend_from_slice(&v.to_le_bytes());
        }
        _ => return false,
    }
    true
}

fn key_unit(e: &Expr, out: &mut Vec<u8>) -> bool {
    let tag = match e {
        Expr::RedVal => 5,
        Expr::Acc => 6,
        Expr::Idx => 9,
        Expr::Row => 10,
        Expr::Col => 11,
        Expr::IsDiag => 12,
        _ => return false,
    };
    out.push(tag);
    true
}

pub(super) fn expr_key(e: &Expr, lets: &[(u32, u64)], bound: &mut Vec<u32>, out: &mut Vec<u8>) {
    if key_scalar(e, out) || key_unit(e, out) {
        return;
    }
    match e {
        Expr::Load(i, idx) => {
            out.push(2);
            out.extend_from_slice(&(*i as u32).to_le_bytes());
            expr_key(idx, lets, bound, out);
        }
        Expr::Un(op, x) => {
            out.push(13);
            out.push(*op as u8);
            expr_key(x, lets, bound, out);
        }
        Expr::Bin(op, a, b) => {
            out.push(14);
            out.push(*op as u8);
            expr_key(a, lets, bound, out);
            expr_key(b, lets, bound, out);
        }
        Expr::Fma(a, b, c) => {
            out.push(15);
            expr_key(a, lets, bound, out);
            expr_key(b, lets, bound, out);
            expr_key(c, lets, bound, out);
        }
        Expr::Select(cond, t, f) => {
            out.push(16);
            expr_key(cond, lets, bound, out);
            expr_key(t, lets, bound, out);
            expr_key(f, lets, bound, out);
        }
        Expr::Let(id, rhs, body) => {
            out.push(17);
            out.extend_from_slice(&id.to_le_bytes());
            expr_key(rhs, lets, bound, out);
            bound.push(*id);
            expr_key(body, lets, bound, out);
            bound.pop();
        }
        Expr::Var(id) => key_var(*id, lets, bound, out),
        Expr::BufElem(_)
        | Expr::BufRowCol(_)
        | Expr::Param(_)
        | Expr::Dim(_)
        | Expr::RedVal
        | Expr::Acc
        | Expr::ConstF32(_)
        | Expr::ConstU32(_)
        | Expr::Idx
        | Expr::Row
        | Expr::Col
        | Expr::IsDiag => unreachable!("handled above"),
    }
}
