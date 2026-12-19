//! Pure functional `Expr` analysis, structural rewriting, and symbolic
//! dimension/scalar merging for kernel fusion passes.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{Access, BinOp, Dim, Expr, ScalarParam};

pub(super) fn merge_access(a: Access, b: Access) -> Access {
    match (a, b) {
        (Access::Read, Access::Read) => Access::Read,
        (Access::Write, Access::Write) => Access::Write,
        _ => Access::ReadWrite,
    }
}

pub(super) fn uses_buf(e: &Expr, target_buf: usize) -> bool {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => *i == target_buf,
        Expr::Load(i, idx) => *i == target_buf || uses_buf(idx, target_buf),
        Expr::Un(_, x) => uses_buf(x, target_buf),
        Expr::Bin(_, a, b) => uses_buf(a, target_buf) || uses_buf(b, target_buf),
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            uses_buf(a, target_buf) || uses_buf(b, target_buf) || uses_buf(c, target_buf)
        }
        Expr::Let(_, rhs, body) => uses_buf(rhs, target_buf) || uses_buf(body, target_buf),
        _ => false,
    }
}

pub(super) fn uses_load(e: &Expr, target_buf: usize) -> bool {
    match e {
        Expr::Load(i, idx) => *i == target_buf || uses_load(idx, target_buf),
        Expr::Un(_, x) => uses_load(x, target_buf),
        Expr::Bin(_, a, b) => uses_load(a, target_buf) || uses_load(b, target_buf),
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            uses_load(a, target_buf) || uses_load(b, target_buf) || uses_load(c, target_buf)
        }
        Expr::Let(_, rhs, body) => uses_load(rhs, target_buf) || uses_load(body, target_buf),
        _ => false,
    }
}

pub(super) fn count_buf(e: &Expr, target: usize) -> usize {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => usize::from(*i == target),
        Expr::Load(i, idx) => usize::from(*i == target) + count_buf(idx, target),
        Expr::Un(_, x) => count_buf(x, target),
        Expr::Bin(_, a, b) | Expr::Let(_, a, b) => count_buf(a, target) + count_buf(b, target),
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            count_buf(a, target) + count_buf(b, target) + count_buf(c, target)
        }
        _ => 0,
    }
}

pub(super) fn max_let(e: &Expr) -> Option<u32> {
    match e {
        Expr::Let(id, rhs, body) => {
            let a = max_let(rhs);
            let b = max_let(body);
            Some(a.into_iter().chain(b).fold(*id, u32::max))
        }
        Expr::Load(_, x) | Expr::Un(_, x) => max_let(x),
        Expr::Bin(_, a, b) => max_let(a).into_iter().chain(max_let(b)).max(),
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => max_let(a)
            .into_iter()
            .chain(max_let(b))
            .chain(max_let(c))
            .max(),
        _ => None,
    }
}

pub(super) fn is_leaf(e: &Expr) -> bool {
    matches!(
        e,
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
            | Expr::Var(_)
    )
}

fn map_kids(e: &Expr, f: &impl Fn(&Expr) -> Expr) -> Expr {
    match e {
        Expr::Un(op, x) => Expr::un(*op, f(x)),
        Expr::Bin(op, x, y) => Expr::bin(*op, f(x), f(y)),
        Expr::Fma(a, b, c) => Expr::fma(f(a), f(b), f(c)),
        Expr::Select(c, t, fl) => Expr::sel(f(c), f(t), f(fl)),
        Expr::Let(id, rhs, body) => Expr::let_in(*id, f(rhs), f(body)),
        leaf => leaf.clone(),
    }
}

pub(super) fn remap_expr(e: &Expr, buf_map: &[usize], scalar_off: usize) -> Expr {
    match e {
        Expr::BufElem(i) => Expr::BufElem(buf_map[*i]),
        Expr::BufRowCol(i) => Expr::BufRowCol(buf_map[*i]),
        Expr::Load(i, idx) => Expr::load(buf_map[*i], remap_expr(idx, buf_map, scalar_off)),
        Expr::Param(i) => Expr::Param(i + scalar_off),
        _ => map_kids(e, &|x| remap_expr(x, buf_map, scalar_off)),
    }
}

/// Replace reads of `target_buf` inside `e` with `replacement`.
pub(super) fn subst_buf(e: &Expr, target_buf: usize, replacement: &Expr) -> Expr {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) if *i == target_buf => replacement.clone(),
        Expr::Load(i, idx) => Expr::load(*i, subst_buf(idx, target_buf, replacement)),
        _ => map_kids(e, &|x| subst_buf(x, target_buf, replacement)),
    }
}

pub(super) const fn shift_idx(i: usize, dropped: usize) -> usize {
    if i > dropped { i - 1 } else { i }
}

fn any_node(e: &Expr, pred: &impl Fn(&Expr) -> bool) -> bool {
    if pred(e) {
        return true;
    }
    match e {
        Expr::Load(_, x) | Expr::Un(_, x) => any_node(x, pred),
        Expr::Bin(_, a, b) | Expr::Let(_, a, b) => any_node(a, pred) || any_node(b, pred),
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            any_node(a, pred) || any_node(b, pred) || any_node(c, pred)
        }
        _ => false,
    }
}

/// Reads per-element coordinates or dimension values, which are only valid
/// at the pattern position that produced them.
pub(super) fn uses_coord(e: &Expr) -> bool {
    any_node(e, &|x| {
        matches!(
            x,
            Expr::Idx | Expr::Row | Expr::Col | Expr::IsDiag | Expr::Dim(_)
        )
    })
}

pub(super) fn has_load(e: &Expr) -> bool {
    any_node(e, &|x| matches!(x, Expr::Load(..)))
}

/// True when `e` contains an indexed load whose index is not a compile-time
/// constant scalar offset (`Expr::Load(_, Expr::ConstU32(_))`).
pub(super) fn has_dynload(e: &Expr) -> bool {
    any_node(
        e,
        &|x| matches!(x, Expr::Load(_, idx) if !matches!(idx.as_ref(), Expr::ConstU32(_))),
    )
}

pub(super) fn resolve_dim(d: Dim, names: &[&str], env: &[(&'static str, u32)]) -> Option<u32> {
    d.resolve_in(names, env).ok()
}

/// Bit-exact IEEE-754 fold of `+0.0 * IsDiag` terms (since `IsDiag` is strictly
/// `{0.0, 1.0}`) so `axpby` with `diag = 0.0` exposes pure linear epilogues.
pub(super) fn drop_zdiag(e: &Expr, sc: &[f32]) -> Expr {
    let is_zero = |x: &Expr| {
        *x == Expr::c(0.0)
            || matches!(x, Expr::Param(i) if sc.get(*i).is_some_and(|v| v.to_bits() == 0))
    };
    match e {
        Expr::Bin(BinOp::Mul, a, b)
            if (matches!(a.as_ref(), Expr::IsDiag) && is_zero(b))
                || (matches!(b.as_ref(), Expr::IsDiag) && is_zero(a)) =>
        {
            Expr::c(0.0)
        }
        Expr::Fma(a, b, c) => {
            let (ca, cb, cc) = (drop_zdiag(a, sc), drop_zdiag(b, sc), drop_zdiag(c, sc));
            if cc == Expr::c(0.0) {
                Expr::mul(ca, cb)
            } else {
                Expr::fma(ca, cb, cc)
            }
        }
        _ => map_kids(e, &|x| drop_zdiag(x, sc)),
    }
}

pub(super) fn shift_dropped(e: &Expr, dropped: usize) -> Expr {
    match e {
        Expr::BufElem(i) => Expr::BufElem(shift_idx(*i, dropped)),
        Expr::BufRowCol(i) => Expr::BufRowCol(shift_idx(*i, dropped)),
        Expr::Load(i, idx) => Expr::load(shift_idx(*i, dropped), shift_dropped(idx, dropped)),
        _ => map_kids(e, &|x| shift_dropped(x, dropped)),
    }
}

pub(super) fn check_scalars(
    a: &[ScalarParam],
    b: &[ScalarParam],
    name: &str,
) -> Result<(), String> {
    for sb in b {
        if a.iter().any(|sa| sa.name == sb.name) {
            return Err(format!("{name}: duplicate scalar parameter '{}'", sb.name));
        }
    }
    Ok(())
}

pub(super) fn merge_dims(a: &[&'static str], b: &[&'static str]) -> Vec<&'static str> {
    let mut out = a.to_vec();
    for &d in b {
        if !out.contains(&d) {
            out.push(d);
        }
    }
    out
}

/// Cross-spec dim identity by declared name: `Sym` and `Var` (via each
/// spec's own `dims` list) compare by name; literals compare by value.
pub(super) fn samedim(a: Dim, b: Dim, na: &[&str], nb: &[&str]) -> bool {
    match (a, b) {
        (Dim::Lit(x), Dim::Lit(y)) => x == y,
        _ => match (a.name_in(na), b.name_in(nb)) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dims_match(
    r1: Dim,
    c1: Dim,
    n1: &[&str],
    d1: &[(&'static str, u32)],
    r2: Dim,
    c2: Dim,
    n2: &[&str],
    d2: &[(&'static str, u32)],
) -> Option<(u32, u32)> {
    if !samedim(r1, r2, n1, n2) || !samedim(c1, c2, n1, n2) {
        return None;
    }
    for &(k, v1) in d1 {
        if let Some(&(_, v2)) = d2.iter().find(|(k2, _)| *k2 == k)
            && v1 != v2
        {
            return None;
        }
    }
    let mr1 = r1.resolve_in(n1, d1).ok()?;
    let nc1 = c1.resolve_in(n1, d1).ok()?;
    let mr2 = r2.resolve_in(n2, d2).ok()?;
    let nc2 = c2.resolve_in(n2, d2).ok()?;
    (mr1 == mr2 && nc1 == nc2).then_some((mr1, nc1))
}

pub(super) fn merge_env(
    d1: &[(&'static str, u32)],
    d2: &[(&'static str, u32)],
) -> Vec<(&'static str, u32)> {
    let mut out = d1.to_vec();
    for &(k, v) in d2 {
        if !out.iter().any(|(ek, _)| *ek == k) {
            out.push((k, v));
        }
    }
    out
}
