//! `Transpose -> Gemm` folding (`mat_flip` / `mat_bflip` into `Gemm.{trans_a,
//! trans_b}`) and shared `Gemm`-side layout helpers.

use alloc::vec::Vec;

use super::super::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, expr_bufs};
use super::bind::{self, SlotPair};
use super::expr;
use super::rules::sole_slots;
use crate::plan::{ValDesc, ValId};

type Env = [(&'static str, u32)];

pub(super) fn flow_ok(k1: &KernelSpec, k2: &KernelSpec, prod_out: usize, cons_in: usize) -> bool {
    k1.bufs[prod_out].access == Access::Write
        && k1.bufs[prod_out].dtype == DType::F32
        && k2.bufs[cons_in].access == Access::Read
        && k2.bufs[cons_in].dtype == DType::F32
}

pub(super) fn sorted_uses(e: &Expr, skip: usize) -> Vec<usize> {
    let mut used = Vec::new();
    expr_bufs(e, &mut used);
    used.retain(|&i| i != skip);
    used.sort_unstable();
    used.dedup();
    used
}

/// Re-expresses a `Map`-side `(rows, cols)` buffer shape `shape` over a `Gemm`
/// `(batch, m, n)` target, valid only when the flat layout lines up.
pub(super) fn gemm_side(
    shape: Shape,
    src: (&[&str], Dim, Dim, &Env),
    tgt: (Dim, Dim, Dim),
    vals: (u32, u32, u32),
    batched: bool,
) -> Option<Shape> {
    let (names, r2, c2, env) = src;
    let (b, m, n) = tgt;
    let (bv, mv, nv) = vals;
    match shape {
        Shape::Scalar => Some(Shape::Scalar),
        Shape::Vec(Dim::Lit(k)) => Some(Shape::Vec(Dim::Lit(k))),
        Shape::Vec(d) if d.same_in(c2, names) && !d.same_in(r2, names) => Some(Shape::Vec(n)),
        Shape::Vec(d) if bv == 1 && d.same_in(r2, names) && !d.same_in(c2, names) => {
            Some(Shape::Vec(m))
        }
        Shape::Mat(rm, rn) if rm.same_in(r2, names) && rn.same_in(c2, names) => Some(if batched {
            Shape::BatchedMat(b, m, n)
        } else {
            Shape::Mat(m, n)
        }),
        Shape::BatchedMat(bb, rm, rn)
            if [
                expr::resolve_dim(bb, names, env),
                expr::resolve_dim(rm, names, env),
                expr::resolve_dim(rn, names, env),
            ] == [Some(bv), Some(mv), Some(nv)] =>
        {
            Some(Shape::BatchedMat(b, m, n))
        }
        _ => None,
    }
}

fn is_flip(k1: &KernelSpec, d1: &Env, r1: Dim, c1: Dim, store: &(usize, Expr), bv: u32) -> bool {
    if k1.name != "mat_flip" || k1.bufs.len() != 2 || store.0 != 1 || bv != 1 {
        return false;
    }
    let (b0, b1) = (&k1.bufs[0], &k1.bufs[1]);
    let (Shape::Mat(sm, sn), Shape::Mat(dm, dn)) = (b0.shape, b1.shape) else {
        return false;
    };
    if b0.access != Access::Read
        || b0.dtype != DType::F32
        || b1.access != Access::Write
        || !dm.same_in(r1, &k1.dims)
        || !dn.same_in(c1, &k1.dims)
    {
        return false;
    }
    let want_idx = Expr::fma(Expr::Col, Expr::dim(sn), Expr::Row);
    if !sn.same_in(r1, &k1.dims) || store.1 != Expr::load(0, want_idx) {
        return false;
    }
    let rv = expr::resolve_dim(r1, &k1.dims, d1);
    let cv = expr::resolve_dim(c1, &k1.dims, d1);
    let mv = expr::resolve_dim(sm, &k1.dims, d1);
    let nv = expr::resolve_dim(sn, &k1.dims, d1);
    matches!((rv, cv, mv, nv), (Some(r), Some(c), Some(m), Some(n)) if m == c && n == r)
}

fn is_bflip(k1: &KernelSpec, d1: &Env, r1: Dim, c1: Dim, store: &(usize, Expr), bv: u32) -> bool {
    if k1.name != "mat_bflip" || k1.bufs.len() != 3 || store.0 != 2 {
        return false;
    }
    let (b0, b1, b2) = (&k1.bufs[0], &k1.bufs[1], &k1.bufs[2]);
    let (Shape::Mat(bm, n_d), Shape::Vec(v_bn), Shape::Mat(bn, m_d)) =
        (b0.shape, b1.shape, b2.shape)
    else {
        return false;
    };
    if b0.access != Access::Read
        || b0.dtype != DType::F32
        || b1.access != Access::Read
        || b1.dtype != DType::U32
        || b2.access != Access::Write
        || !bn.same_in(r1, &k1.dims)
        || !m_d.same_in(c1, &k1.dims)
        || !v_bn.same_in(r1, &k1.dims)
    {
        return false;
    }
    let want_b = Expr::load(1, Expr::Row);
    let want_r = Expr::sub(Expr::Row, Expr::mul(want_b.clone(), Expr::dim(n_d)));
    let want_idx = Expr::fma(
        Expr::fma(want_b, Expr::dim(m_d), Expr::Col),
        Expr::dim(n_d),
        want_r,
    );
    if store.1 != Expr::load(0, want_idx) {
        return false;
    }
    let bn_v = expr::resolve_dim(bn, &k1.dims, d1);
    let bm_v = expr::resolve_dim(bm, &k1.dims, d1);
    let mv = expr::resolve_dim(m_d, &k1.dims, d1);
    let nv = expr::resolve_dim(n_d, &k1.dims, d1);
    matches!((bn_v, bm_v, mv, nv), (Some(bn_v), Some(bm_v), Some(m), Some(n))
        if Some(bn_v) == bv.checked_mul(n) && Some(bm_v) == bv.checked_mul(m))
}

fn flipped_shape(cur: Shape, is_a: bool, new_t: bool, m: Dim, n: Dim, k: Dim) -> Option<Shape> {
    let (r, c) = if is_a {
        if new_t { (k, m) } else { (m, k) }
    } else if new_t {
        (n, k)
    } else {
        (k, n)
    };
    match cur {
        Shape::BatchedMat(b, _, _) => Some(Shape::BatchedMat(b, r, c)),
        Shape::Mat(_, _) => Some(Shape::Mat(r, c)),
        _ => None,
    }
}

fn gemm_dims(k2: &KernelSpec, d2: &Env, is_a: bool) -> Option<(u32, u32, u32, bool)> {
    let Pattern::Gemm {
        m,
        n,
        k,
        batch,
        trans_a,
        trans_b,
        ..
    } = &k2.pattern
    else {
        return None;
    };
    let bv = expr::resolve_dim(*batch, &k2.dims, d2)?;
    let mv = expr::resolve_dim(*m, &k2.dims, d2)?;
    let nv = expr::resolve_dim(*n, &k2.dims, d2)?;
    let kv = expr::resolve_dim(*k, &k2.dims, d2)?;
    let (er, ec, new_t) = if is_a {
        if *trans_a {
            (kv, mv, false)
        } else {
            (mv, kv, true)
        }
    } else if *trans_b {
        (nv, kv, false)
    } else {
        (kv, nv, true)
    };
    Some((bv, bv.checked_mul(er)?, ec)).map(|(b, r, c)| (b, r, c, new_t))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn flip_fuse(
    k1: &KernelSpec,
    b1: &[SlotPair],
    d1: &Env,
    k2: &KernelSpec,
    b2: &[SlotPair],
    d2: &Env,
    v_mid: ValId,
    values: &[ValDesc],
    name: &'static str,
) -> Option<(KernelSpec, Vec<SlotPair>)> {
    let (
        Pattern::Map {
            rows: r1,
            cols: c1,
            stores,
        },
        Pattern::Gemm {
            m,
            n,
            k,
            a_buf,
            b_buf,
            c_buf,
            epilogue,
            ..
        },
    ) = (&k1.pattern, &k2.pattern)
    else {
        return None;
    };
    let [store] = stores.as_slice() else {
        return None;
    };
    let (prod_out, cons_in) = sole_slots(b1, b2, v_mid)?;
    if store.0 != prod_out
        || !flow_ok(k1, k2, prod_out, cons_in)
        || *a_buf == *b_buf
        || cons_in == *c_buf
        || (cons_in != *a_buf && cons_in != *b_buf)
        || epilogue
            .as_ref()
            .is_some_and(|e| expr::uses_buf(e, cons_in))
    {
        return None;
    }
    let is_a = cons_in == *a_buf;
    let (bv, want_r, want_c, new_t) = gemm_dims(k2, d2, is_a)?;
    if !is_flip(k1, d1, *r1, *c1, store, bv) && !is_bflip(k1, d1, *r1, *c1, store, bv) {
        return None;
    }
    if expr::resolve_dim(*r1, &k1.dims, d1)? != want_r
        || expr::resolve_dim(*c1, &k1.dims, d1)? != want_c
        || k1.bufs[0].dtype != k2.bufs[cons_in].dtype
        || b1[0].0.is_none()
        || b1[0].1.is_some()
        || bind::same_root(values, bind::slot_val(b1[0]), bind::slot_val(b2[*c_buf]))
    {
        return None;
    }
    let mut bufs = k2.bufs.clone();
    let mut pairs = b2.to_vec();
    bufs[cons_in].shape = flipped_shape(bufs[cons_in].shape, is_a, new_t, *m, *n, *k)?;
    pairs[cons_in] = b1[0];
    let mut pattern = k2.pattern.clone();
    if let Pattern::Gemm {
        trans_a: ta,
        trans_b: tb,
        ..
    } = &mut pattern
    {
        if is_a { *ta = new_t } else { *tb = new_t }
    }
    let fused = KernelSpec {
        name,
        dims: k2.dims.clone(),
        bufs,
        scalars: k2.scalars.clone(),
        schedule: k2.schedule,
        pattern,
    };
    fused.validate().ok()?;
    Some((fused, pairs))
}
