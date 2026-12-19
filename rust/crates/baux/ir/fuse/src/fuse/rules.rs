//! Pattern-specific plan fusion rules (`Gemm + Map`, `Map + Map`, and
//! `RowReduce + Map`) operating on SSA-bound [`KernelSpec`] pairs.

use alloc::vec::Vec;

use super::super::egraph::opt_expr;
use super::super::uop::{
    Access, BufParam, DType, Dim, Expr, KernelSpec, Pattern, Shape, is_colpost,
};
use super::bind::{self, SlotPair};
use super::expr;
use super::flip::{flow_ok, gemm_side, sorted_uses};
use crate::plan::{ValDesc, ValId};

type Env = [(&'static str, u32)];

pub(super) fn sole_slots(b1: &[SlotPair], b2: &[SlotPair], v_mid: ValId) -> Option<(usize, usize)> {
    let prod: Vec<usize> = (0..b1.len()).filter(|&i| b1[i].1 == Some(v_mid)).collect();
    let cons: Vec<usize> = (0..b2.len()).filter(|&i| b2[i].0 == Some(v_mid)).collect();
    match (prod.as_slice(), cons.as_slice()) {
        ([p], [c]) => Some((*p, *c)),
        _ => None,
    }
}

/// Re-expresses a `Map`-side `(rows, cols)` buffer shape over an `AxisReduce`
/// `(outer, reduce, inner)` target. A `Map` element at flat index `i` is the
/// same element as the `AxisReduce` element at `pos.idx`, so only `Mat`,
/// `BatchedMat`, column-`Vec`, row-`Vec`, and `Scalar` layouts map cleanly.
fn axis_shape(
    shape: Shape,
    src: (&[&str], Dim, Dim, &Env),
    tgt: (Dim, Dim, Dim),
    vals: (u32, u32, u32),
) -> Option<Shape> {
    let (names, r1, c1, env) = src;
    let (o, r, i) = tgt;
    let flat = Shape::BatchedMat(o, r, i);
    match shape {
        Shape::Scalar => Some(Shape::Scalar),
        Shape::Vec(d) if d.same_in(c1, names) && !d.same_in(r1, names) => Some(Shape::Vec(i)),
        Shape::Vec(d) if d.same_in(r1, names) && !d.same_in(c1, names) => Some(Shape::Mat(o, r)),
        Shape::Mat(rm, rn) if rm.same_in(r1, names) && rn.same_in(c1, names) => Some(flat),
        Shape::BatchedMat(bb, rm, rn)
            if [
                expr::resolve_dim(bb, names, env),
                expr::resolve_dim(rm, names, env),
                expr::resolve_dim(rn, names, env),
            ] == [Some(vals.0), Some(vals.1), Some(vals.2)] =>
        {
            Some(flat)
        }
        _ => None,
    }
}

pub(super) fn mapred_fuse(
    k1: &KernelSpec,
    b1: &[SlotPair],
    k2: &KernelSpec,
    b2: &[SlotPair],
    v_mid: ValId,
    values: &[ValDesc],
    name: &'static str,
) -> Option<(KernelSpec, Vec<SlotPair>)> {
    let (
        Pattern::Map {
            rows: r1,
            cols: c1,
            stores: s1,
        },
        Pattern::RowReduce {
            op,
            map_in,
            out_buf,
            post,
            ..
        },
    ) = (&k1.pattern, &k2.pattern)
    else {
        return None;
    };
    let (prod_out, cons_in) = sole_slots(b1, b2, v_mid)?;
    let [(dst, prod_expr)] = s1.as_slice() else {
        return None;
    };
    if *dst != prod_out
        || !flow_ok(k1, k2, prod_out, cons_in)
        || k1.bufs[prod_out].shape != k2.bufs[cons_in].shape
    {
        return None;
    }
    if expr::uses_buf(prod_expr, prod_out) {
        return None;
    }

    let (mut bufs, mut pairs, map2) =
        bind::merge_bufs(k1, b1, k2, b2, prod_out, cons_in, true, values)?;
    let scalars = bind::merge_scalars(k1, k2)?;
    let scalar_off = k1.scalars.len();
    let mapped_out = map2[*out_buf];
    let post_dsts: Vec<usize> = post.iter().map(|(d, _)| map2[*d]).collect();
    if mapped_out == prod_out
        || post_dsts.contains(&prod_out)
        || expr::uses_buf(prod_expr, mapped_out)
        || post_dsts.iter().any(|&w| expr::uses_buf(prod_expr, w))
    {
        return None;
    }
    let remapped_in = expr::remap_expr(map_in, &map2, scalar_off);
    if expr::uses_load(&remapped_in, prod_out) {
        return None;
    }
    let new_in = inline_map(prod_expr, &remapped_in, prod_out);

    let dims = expr::merge_dims(&k1.dims, &k2.dims);
    let mut new_post = Vec::with_capacity(post.len());
    for (d, e) in post {
        let mdst = map2[*d];
        let rem = expr::remap_expr(e, &map2, scalar_off);
        if expr::uses_load(&rem, prod_out)
            || (!is_colpost(bufs[mdst].shape, &dims, *r1, *c1) && expr::uses_buf(&rem, prod_out))
        {
            return None;
        }
        new_post.push((mdst, inline_map(prod_expr, &rem, prod_out)));
    }

    bufs.remove(prod_out);
    pairs.remove(prod_out);
    let fused = KernelSpec {
        name,
        dims,
        bufs,
        scalars,
        schedule: k2.schedule,
        pattern: Pattern::RowReduce {
            rows: *r1,
            cols: *c1,
            op: *op,
            map_in: expr::shift_dropped(&new_in, prod_out),
            out_buf: expr::shift_idx(mapped_out, prod_out),
            post: new_post
                .into_iter()
                .map(|(d, e)| {
                    (
                        expr::shift_idx(d, prod_out),
                        expr::shift_dropped(&e, prod_out),
                    )
                })
                .collect(),
        },
    };
    fused.validate().ok()?;
    Some((fused, pairs))
}

/// Substitutes the producer into each `AxisReduce` `map_in` expression, with
/// the producer's buffers remapped by `map1` and the `cons_in` read dropped.
fn axis_inline(
    prod_expr: &Expr,
    map1: &[usize],
    map_in: &[Expr],
    cons_in: usize,
    scalar_off: usize,
    nb: usize,
) -> Option<Vec<Expr>> {
    let p_expr = expr::remap_expr(prod_expr, map1, 0);
    let identity: Vec<usize> = (0..nb).collect();
    let mut out = Vec::with_capacity(map_in.len());
    for e in map_in {
        if expr::uses_load(e, cons_in) {
            return None;
        }
        let rem = expr::remap_expr(e, &identity, scalar_off);
        out.push(expr::shift_dropped(
            &inline_map(&p_expr, &rem, cons_in),
            cons_in,
        ));
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn mapax_fuse(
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
            stores: s1,
        },
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops,
            map_in,
            out_bufs,
        },
    ) = (&k1.pattern, &k2.pattern)
    else {
        return None;
    };
    let (prod_out, cons_in) = sole_slots(b1, b2, v_mid)?;
    let [(dst, prod_expr)] = s1.as_slice() else {
        return None;
    };
    // Coordinates and loads are relative to the producer's `(row, col)`, which
    // differs from the `AxisReduce` position `(outer, reduce, inner)`.
    if *dst != prod_out
        || !flow_ok(k1, k2, prod_out, cons_in)
        || expr::uses_buf(prod_expr, prod_out)
        || expr::uses_coord(prod_expr)
        || expr::has_load(prod_expr)
    {
        return None;
    }
    let tgt = (*outer, *reduce, *inner);
    let vals = (
        expr::resolve_dim(*outer, &k2.dims, d2)?,
        expr::resolve_dim(*reduce, &k2.dims, d2)?,
        expr::resolve_dim(*inner, &k2.dims, d2)?,
    );
    let rc = (
        expr::resolve_dim(*r1, &k1.dims, d1)?,
        expr::resolve_dim(*c1, &k1.dims, d1)?,
    );
    if rc.0 != vals.0.checked_mul(vals.1)? || rc.1 != vals.2 || !flat_in(k2, cons_in, tgt) {
        return None;
    }

    let mut bufs = k2.bufs.clone();
    let mut pairs = b2.to_vec();
    let shape_of = |s| axis_shape(s, (k1.dims.as_slice(), *r1, *c1, d1), tgt, vals);
    let used = sorted_uses(prod_expr, prod_out);
    let map1 = bind::fold_reads(&mut bufs, &mut pairs, k1, b1, &used, shape_of, values)?;
    let new_in = axis_inline(
        prod_expr,
        &map1,
        map_in,
        cons_in,
        k1.scalars.len(),
        k2.bufs.len(),
    )?;
    let new_outs = out_bufs
        .iter()
        .map(|&o| expr::shift_idx(o, cons_in))
        .collect();

    bufs.remove(cons_in);
    pairs.remove(cons_in);
    let fused = KernelSpec {
        name,
        dims: k2.dims.clone(),
        bufs,
        scalars: bind::merge_scalars(k1, k2)?,
        schedule: k2.schedule,
        pattern: Pattern::AxisReduce {
            outer: *outer,
            reduce: *reduce,
            inner: *inner,
            ops: ops.clone(),
            map_in: new_in,
            out_bufs: new_outs,
        },
    };
    fused.validate().ok()?;
    Some((fused, pairs))
}

/// Whether the consumer reads `cons_in` as a flat `(outer, reduce, inner)`
/// element, so `pos.idx` addresses the same element as the producer's flat
/// index.
fn flat_in(k2: &KernelSpec, cons_in: usize, tgt: (Dim, Dim, Dim)) -> bool {
    match k2.bufs[cons_in].shape {
        Shape::BatchedMat(a, b, c) => {
            a.same_in(tgt.0, &k2.dims) && b.same_in(tgt.1, &k2.dims) && c.same_in(tgt.2, &k2.dims)
        }
        _ => false,
    }
}

/// Whether a `Gemm` consumer's `Map` store may be folded into the accumulator.
#[allow(clippy::too_many_arguments)]
fn gemm_ok(
    k1: &KernelSpec,
    k2: &KernelSpec,
    dst: usize,
    cons_in: usize,
    map_expr: &Expr,
    ab: [usize; 2],
    cdt: DType,
    rw_dst: bool,
) -> bool {
    let dst_dt = k2.bufs[dst].dtype;
    let dt_ok = dst_dt == cdt
        || (!rw_dst
            && cdt == DType::F32
            && matches!(dst_dt, DType::Bf16 | DType::F16)
            && matches!(k1.bufs[ab[0]].dtype, DType::Bf16 | DType::F16)
            && matches!(k1.bufs[ab[1]].dtype, DType::Bf16 | DType::F16)
            && k1.schedule.hint != super::super::uop::OpHint::SplitK);
    dst != cons_in
        && (rw_dst || !expr::uses_buf(map_expr, dst))
        && !expr::has_dynload(map_expr)
        && !expr::uses_coord(map_expr)
        && k2.bufs[cons_in].access == Access::Read
        && dt_ok
        && k2.bufs[cons_in].dtype == cdt
        && k2
            .bufs
            .iter()
            .enumerate()
            .all(|(i, b)| i == dst || i == cons_in || b.access == Access::Read)
}

/// Epilogue of the fused `Gemm`: the `Map` expression with its `cons_in` read
/// replaced by the original accumulator epilogue.
fn gemm_epi(
    epilogue: Option<&Expr>,
    map_expr: &Expr,
    map2: &[usize],
    acc_slot: usize,
    scalar_off: usize,
) -> Expr {
    let remapped = expr::remap_expr(map_expr, map2, scalar_off);
    let inner = epilogue.cloned().unwrap_or(Expr::Acc);
    opt_expr(&inline_map(&inner, &remapped, acc_slot))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_fuse(
    k1: &KernelSpec,
    b1: &[SlotPair],
    d1: &Env,
    k2: &KernelSpec,
    b2: &[SlotPair],
    d2: &Env,
    sc2: &[f32],
    v_mid: ValId,
    values: &[ValDesc],
    name: &'static str,
) -> Option<(KernelSpec, Vec<SlotPair>)> {
    let (
        Pattern::Gemm {
            accum,
            batch,
            m,
            n,
            k: k_dim,
            a_buf,
            b_buf,
            c_buf,
            epilogue,
            ..
        },
        Pattern::Map {
            rows: r2,
            cols: c2,
            stores,
        },
    ) = (&k1.pattern, &k2.pattern)
    else {
        return None;
    };
    if *accum || stores.len() != 1 {
        return None;
    }
    let dst_b2 = &stores[0].0;
    let map_expr = &expr::drop_zdiag(&stores[0].1, sc2);
    let rw_dst = match b2[*dst_b2] {
        (None, Some(_)) => false,
        (Some(rd), Some(wr)) => {
            k2.bufs[*dst_b2].access == Access::ReadWrite && bind::same_root(values, rd, wr)
        }
        _ => return None,
    };
    if b1[*c_buf].1 != Some(v_mid)
        || b1[*c_buf].0.is_some()
        || b1.iter().enumerate().any(|(i, p)| {
            i != *c_buf && bind::same_root(values, bind::slot_val(*p), bind::slot_val(b2[*dst_b2]))
        })
    {
        return None;
    }
    let cons_in = b2
        .iter()
        .position(|p| p.0 == Some(v_mid) && p.1.is_none())?;
    let cdt = k1.bufs[*c_buf].dtype;
    if !gemm_ok(
        k1,
        k2,
        *dst_b2,
        cons_in,
        map_expr,
        [*a_buf, *b_buf],
        cdt,
        rw_dst,
    ) {
        return None;
    }
    let dst_dt = k2.bufs[*dst_b2].dtype;
    let vals = (
        expr::resolve_dim(*batch, &k1.dims, d1)?,
        expr::resolve_dim(*m, &k1.dims, d1)?,
        expr::resolve_dim(*n, &k1.dims, d1)?,
    );
    let kv = expr::resolve_dim(*k_dim, &k1.dims, d1)?;
    let batched = vals.0 > 1 || matches!(k1.bufs[*c_buf].shape, Shape::BatchedMat(..));
    let side = |s| {
        gemm_side(
            s,
            (k2.dims.as_slice(), *r2, *c2, d2),
            (*batch, *m, *n),
            vals,
            batched,
        )
    };
    if !matches!(
        side(k2.bufs[*dst_b2].shape),
        Some(Shape::Mat(..) | Shape::BatchedMat(..))
    ) {
        return None;
    }

    let mut bufs = k1.bufs.clone();
    let mut pairs = b1.to_vec();
    bufs[*c_buf] = BufParam {
        name: bufs[*c_buf].name,
        dtype: dst_dt,
        shape: k1.bufs[*c_buf].shape,
        access: if rw_dst {
            Access::ReadWrite
        } else {
            Access::Write
        },
    };
    pairs[*c_buf] = b2[*dst_b2];
    let mut used = sorted_uses(map_expr, cons_in);
    if rw_dst {
        used.retain(|&i| i != *dst_b2);
    }
    let mut map2 = bind::fold_reads(&mut bufs, &mut pairs, k2, b2, &used, side, values)?;
    let acc_slot = bufs.len();
    map2[cons_in] = acc_slot;
    if rw_dst {
        map2[*dst_b2] = *c_buf;
    }

    let ep = gemm_epi(
        epilogue.as_ref(),
        map_expr,
        &map2,
        acc_slot,
        k1.scalars.len(),
    );
    let ep_opt = if ep == Expr::Acc { None } else { Some(ep) };
    let mut schedule = k1.schedule;
    if dst_dt != DType::F32
        && schedule.bk != 0
        && schedule.bm.saturating_mul(schedule.bn) > schedule.threads.saturating_mul(16)
    {
        schedule.bk = 0;
    }
    if ep_opt.is_some() && schedule.hint == super::super::uop::OpHint::Symmetric {
        schedule.hint = super::super::uop::OpHint::None;
    }
    if ep_opt.as_ref().is_some_and(Expr::needs_coords) && schedule.use_tensorops {
        if kv <= 64 && schedule.bk == 0 && (schedule.bm > 64 || schedule.bn > 64) {
            schedule.bm = schedule.bm.min(64);
            schedule.bn = schedule.bn.min(64);
        }
        // Coordinate-dependent epilogues force scalar row/col addressing, so a
        // large compute-bound Apple Metal 4 GEMM (`64x128`, `bk = 32`) must
        // keep its tile and K-tiling instead of collapsing to `64x64`.
        if schedule.bm > 64 || schedule.bn > 64 || schedule.bk != 0 {
            return None;
        }
        if schedule.bm * schedule.bn > schedule.threads * 16 {
            schedule.sg = schedule.sg.max(8);
            schedule.threads = schedule.sg * 32;
        }
    }
    let mut pattern = k1.pattern.clone();
    if let Pattern::Gemm { epilogue: e, .. } = &mut pattern {
        *e = ep_opt;
    }
    let spec = KernelSpec {
        name,
        dims: k1.dims.clone(),
        bufs,
        scalars: bind::merge_scalars(k1, k2)?,
        pattern,
        schedule,
    };
    spec.validate().ok()?;
    Some((spec, pairs))
}

fn inline_map(prod_expr: &Expr, remapped: &Expr, prod_out: usize) -> Expr {
    if expr::count_buf(remapped, prod_out) > 1 && !expr::is_leaf(prod_expr) {
        let fresh = expr::max_let(prod_expr)
            .into_iter()
            .chain(expr::max_let(remapped))
            .max()
            .map_or(0, |m| m.saturating_add(1));
        Expr::let_in(
            fresh,
            prod_expr.clone(),
            expr::subst_buf(remapped, prod_out, &Expr::var(fresh)),
        )
    } else {
        expr::subst_buf(remapped, prod_out, prod_expr)
    }
}

pub(super) fn map_fuse(
    k1: &KernelSpec,
    b1: &[SlotPair],
    k2: &KernelSpec,
    b2: &[SlotPair],
    v_mid: ValId,
    values: &[ValDesc],
    name: &'static str,
) -> Option<(KernelSpec, Vec<SlotPair>)> {
    let (
        Pattern::Map {
            rows: r1,
            cols: c1,
            stores: s1,
        },
        Pattern::Map { stores: s2, .. },
    ) = (&k1.pattern, &k2.pattern)
    else {
        return None;
    };
    let prod_slots: Vec<usize> = b1
        .iter()
        .enumerate()
        .filter(|(_, p)| p.1 == Some(v_mid))
        .map(|(i, _)| i)
        .collect();
    let cons_slots: Vec<usize> = b2
        .iter()
        .enumerate()
        .filter(|(_, p)| p.0 == Some(v_mid))
        .map(|(i, _)| i)
        .collect();
    if prod_slots.len() != 1 || cons_slots.len() != 1 {
        return None;
    }
    let (prod_out, cons_in) = (prod_slots[0], cons_slots[0]);
    if k1.bufs[prod_out].access != Access::Write
        || k2.bufs[cons_in].access != Access::Read
        || k1.bufs[prod_out].dtype != DType::F32
        || k2.bufs[cons_in].dtype != DType::F32
        || k1.bufs[prod_out].shape != k2.bufs[cons_in].shape
    {
        return None;
    }
    let (_, prod_expr) = s1.iter().find(|(dst, _)| *dst == prod_out)?;
    if expr::uses_buf(prod_expr, prod_out) {
        return None;
    }

    let (mut bufs, mut pairs, map2) =
        bind::merge_bufs(k1, b1, k2, b2, prod_out, cons_in, true, values)?;
    let scalars = bind::merge_scalars(k1, k2)?;
    let scalar_off = k1.scalars.len();

    let s2_writes: Vec<usize> = s2.iter().map(|(dst, _)| map2[*dst]).collect();
    for (_, e) in s1 {
        if s2_writes.iter().any(|&w| expr::uses_load(e, w)) {
            return None;
        }
    }
    let first_other: Vec<usize> = s1
        .iter()
        .map(|(dst, _)| *dst)
        .filter(|d| *d != prod_out)
        .collect();

    let mut stores: Vec<(usize, Expr)> = s1
        .iter()
        .filter(|(dst, _)| *dst != prod_out)
        .map(|(dst, e)| (*dst, e.clone()))
        .collect();
    for (dst, e) in s2 {
        let mapped_dst = map2[*dst];
        if mapped_dst == prod_out || stores.iter().any(|(d, _)| *d == mapped_dst) {
            return None;
        }
        let remapped = expr::remap_expr(e, &map2, scalar_off);
        if expr::uses_load(&remapped, prod_out)
            || first_other.iter().any(|&w| expr::uses_buf(&remapped, w))
        {
            return None;
        }
        stores.push((mapped_dst, inline_map(prod_expr, &remapped, prod_out)));
    }

    bufs.remove(prod_out);
    pairs.remove(prod_out);
    let stores: Vec<(usize, Expr)> = stores
        .into_iter()
        .map(|(dst, e)| {
            let nd = if dst > prod_out { dst - 1 } else { dst };
            (nd, expr::shift_dropped(&e, prod_out))
        })
        .collect();

    let fused = KernelSpec {
        name,
        dims: expr::merge_dims(&k1.dims, &k2.dims),
        bufs,
        scalars,
        schedule: k1.schedule,
        pattern: Pattern::Map {
            rows: *r1,
            cols: *c1,
            stores,
        },
    };
    fused.validate().ok()?;
    Some((fused, pairs))
}

fn red_shapes(
    k2: &KernelSpec,
    cons_in: usize,
    r2: Dim,
    c2: Dim,
    stores: &[(usize, Expr)],
    mr: u32,
    nc: u32,
) -> bool {
    let row_indexed = match k2.bufs[cons_in].shape {
        Shape::Scalar => true,
        Shape::Vec(d) if d.same_in(r2, &k2.dims) && (!d.same_in(c2, &k2.dims) || nc == 1) => true,
        Shape::Vec(Dim::Lit(1)) if mr == 1 => true,
        _ => false,
    };
    if !row_indexed {
        return false;
    }
    stores.iter().all(|(dst, _)| match k2.bufs[*dst].shape {
        Shape::Mat(..) | Shape::BatchedMat(..) => true,
        Shape::Vec(d) if d.same_in(c2, &k2.dims) && !d.same_in(r2, &k2.dims) => true,
        _ => mr == 1 && nc == 1,
    })
}

fn red_posts(
    map_in: &Expr,
    stores: &[(usize, Expr)],
    post: &[(usize, Expr)],
    map2: &[usize],
    out_buf: usize,
    scalar_off: usize,
) -> Option<Vec<(usize, Expr)>> {
    if stores
        .iter()
        .any(|(dst, _)| expr::uses_load(map_in, map2[*dst]))
    {
        return None;
    }
    let prior_post: Vec<usize> = post.iter().map(|(dst, _)| *dst).collect();
    let mut merged_post = post.to_vec();
    for (dst, e) in stores {
        let mapped_dst = map2[*dst];
        if mapped_dst == out_buf || merged_post.iter().any(|(d, _)| *d == mapped_dst) {
            return None;
        }
        let remapped = expr::remap_expr(e, map2, scalar_off);
        if expr::uses_load(&remapped, out_buf)
            || prior_post.iter().any(|&w| expr::uses_buf(&remapped, w))
        {
            return None;
        }
        merged_post.push((
            mapped_dst,
            expr::subst_buf(&remapped, out_buf, &Expr::RedVal),
        ));
    }
    Some(merged_post)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn red_fuse(
    k1: &KernelSpec,
    b1: &[SlotPair],
    k2: &KernelSpec,
    b2: &[SlotPair],
    v_mid: ValId,
    mr: u32,
    nc: u32,
    values: &[ValDesc],
    name: &'static str,
) -> Option<(KernelSpec, Vec<SlotPair>)> {
    let (
        Pattern::RowReduce {
            rows: r1,
            cols: c1,
            op,
            map_in,
            out_buf,
            post,
        },
        Pattern::Map {
            rows: r2,
            cols: c2,
            stores,
        },
    ) = (&k1.pattern, &k2.pattern)
    else {
        return None;
    };
    let cons_slots: Vec<usize> = b2
        .iter()
        .enumerate()
        .filter(|(_, p)| p.0 == Some(v_mid))
        .map(|(i, _)| i)
        .collect();
    if b1[*out_buf].1 != Some(v_mid) || cons_slots.len() != 1 {
        return None;
    }
    let cons_in = cons_slots[0];
    if k1.bufs[*out_buf].dtype != DType::F32
        || k2.bufs[cons_in].dtype != DType::F32
        || k2.bufs[cons_in].access != Access::Read
        || !red_shapes(k2, cons_in, *r2, *c2, stores, mr, nc)
    {
        return None;
    }

    let (bufs, pairs, map2) = bind::merge_bufs(k1, b1, k2, b2, *out_buf, cons_in, false, values)?;
    let scalars = bind::merge_scalars(k1, k2)?;
    let merged_post = red_posts(map_in, stores, post, &map2, *out_buf, k1.scalars.len())?;

    let fused = KernelSpec {
        name,
        dims: expr::merge_dims(&k1.dims, &k2.dims),
        bufs,
        scalars,
        schedule: k1.schedule,
        pattern: Pattern::RowReduce {
            rows: *r1,
            cols: *c1,
            op: *op,
            map_in: map_in.clone(),
            out_buf: *out_buf,
            post: merged_post,
        },
    };
    fused.validate().ok()?;
    Some((fused, pairs))
}
