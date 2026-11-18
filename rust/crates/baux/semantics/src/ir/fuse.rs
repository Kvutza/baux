//! Pure functional FBIP kernel fusion passes (`KernelSpec -> KernelSpec`).
//!
//! Eliminates intermediate global-memory round trips across producer-consumer
//! `Map + Map` and `RowReduce + Map` chains by substituting producer `Expr`
//! DAGs directly into consumer stores (Tinygrad `PatternMatcher` / MLX
//! `compile/fuse.cpp` fusion discipline, zero mutable state).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::uop::{Access, BufParam, DType, Dim, Expr, KernelSpec, Pattern, ScalarParam, Shape};
use crate::semantics::plan::{Ownership, PlanOp, PlanStep, ValDesc, ValId};

fn merge_access(a: Access, b: Access) -> Access {
    match (a, b) {
        (Access::Read, Access::Read) => Access::Read,
        (Access::Write, Access::Write) => Access::Write,
        _ => Access::ReadWrite,
    }
}

fn uses_buf(e: &Expr, target_buf: usize) -> bool {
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

fn check_scalars(a: &[ScalarParam], b: &[ScalarParam], name: &str) -> Result<(), String> {
    for sb in b {
        if a.iter().any(|sa| sa.name == sb.name) {
            return Err(format!("{name}: duplicate scalar parameter '{}'", sb.name));
        }
    }
    Ok(())
}

fn merge_dims(a: &[&'static str], b: &[&'static str]) -> Vec<&'static str> {
    let mut out = a.to_vec();
    for &d in b {
        if !out.contains(&d) {
            out.push(d);
        }
    }
    out
}

fn remap_expr(e: &Expr, buf_map: &[usize], scalar_off: usize) -> Expr {
    match e {
        Expr::BufElem(i) => Expr::BufElem(buf_map[*i]),
        Expr::BufRowCol(i) => Expr::BufRowCol(buf_map[*i]),
        Expr::Load(i, idx) => Expr::load(buf_map[*i], remap_expr(idx, buf_map, scalar_off)),
        Expr::Param(i) => Expr::Param(i + scalar_off),
        Expr::Dim(d) => Expr::Dim(*d),
        Expr::RedVal => Expr::RedVal,
        Expr::Acc => Expr::Acc,
        Expr::ConstF32(v) => Expr::ConstF32(*v),
        Expr::ConstU32(v) => Expr::ConstU32(*v),
        Expr::Idx => Expr::Idx,
        Expr::Row => Expr::Row,
        Expr::Col => Expr::Col,
        Expr::IsDiag => Expr::IsDiag,
        Expr::Un(op, x) => Expr::un(*op, remap_expr(x, buf_map, scalar_off)),
        Expr::Bin(op, x, y) => Expr::bin(
            *op,
            remap_expr(x, buf_map, scalar_off),
            remap_expr(y, buf_map, scalar_off),
        ),
        Expr::Fma(a, b, c) => Expr::fma(
            remap_expr(a, buf_map, scalar_off),
            remap_expr(b, buf_map, scalar_off),
            remap_expr(c, buf_map, scalar_off),
        ),
        Expr::Select(c, t, f) => Expr::sel(
            remap_expr(c, buf_map, scalar_off),
            remap_expr(t, buf_map, scalar_off),
            remap_expr(f, buf_map, scalar_off),
        ),
        Expr::Let(id, rhs, body) => Expr::let_in(
            *id,
            remap_expr(rhs, buf_map, scalar_off),
            remap_expr(body, buf_map, scalar_off),
        ),
        Expr::Var(id) => Expr::Var(*id),
    }
}

/// Replace reads of `target_buf` inside `e` with `replacement`.
fn subst_buf(e: &Expr, target_buf: usize, replacement: &Expr) -> Expr {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) if *i == target_buf => replacement.clone(),
        Expr::BufElem(i) => Expr::BufElem(*i),
        Expr::BufRowCol(i) => Expr::BufRowCol(*i),
        Expr::Load(i, idx) => Expr::load(*i, subst_buf(idx, target_buf, replacement)),
        Expr::Param(i) => Expr::Param(*i),
        Expr::Dim(d) => Expr::Dim(*d),
        Expr::RedVal => Expr::RedVal,
        Expr::Acc => Expr::Acc,
        Expr::ConstF32(v) => Expr::ConstF32(*v),
        Expr::ConstU32(v) => Expr::ConstU32(*v),
        Expr::Idx => Expr::Idx,
        Expr::Row => Expr::Row,
        Expr::Col => Expr::Col,
        Expr::IsDiag => Expr::IsDiag,
        Expr::Un(op, x) => Expr::un(*op, subst_buf(x, target_buf, replacement)),
        Expr::Bin(op, x, y) => Expr::bin(
            *op,
            subst_buf(x, target_buf, replacement),
            subst_buf(y, target_buf, replacement),
        ),
        Expr::Fma(a, b, c) => Expr::fma(
            subst_buf(a, target_buf, replacement),
            subst_buf(b, target_buf, replacement),
            subst_buf(c, target_buf, replacement),
        ),
        Expr::Select(c, t, f) => Expr::sel(
            subst_buf(c, target_buf, replacement),
            subst_buf(t, target_buf, replacement),
            subst_buf(f, target_buf, replacement),
        ),
        Expr::Let(id, rhs, body) => Expr::let_in(
            *id,
            subst_buf(rhs, target_buf, replacement),
            subst_buf(body, target_buf, replacement),
        ),
        Expr::Var(id) => Expr::Var(*id),
    }
}

fn uses_load(e: &Expr, target_buf: usize) -> bool {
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

fn shift_dropped(e: &Expr, dropped: usize) -> Expr {
    let shift = |i: usize| if i > dropped { i - 1 } else { i };
    match e {
        Expr::BufElem(i) => Expr::BufElem(shift(*i)),
        Expr::BufRowCol(i) => Expr::BufRowCol(shift(*i)),
        Expr::Load(i, idx) => Expr::load(shift(*i), shift_dropped(idx, dropped)),
        Expr::Param(i) => Expr::Param(*i),
        Expr::Dim(d) => Expr::Dim(*d),
        Expr::RedVal => Expr::RedVal,
        Expr::Acc => Expr::Acc,
        Expr::ConstF32(v) => Expr::ConstF32(*v),
        Expr::ConstU32(v) => Expr::ConstU32(*v),
        Expr::Idx => Expr::Idx,
        Expr::Row => Expr::Row,
        Expr::Col => Expr::Col,
        Expr::IsDiag => Expr::IsDiag,
        Expr::Un(op, x) => Expr::un(*op, shift_dropped(x, dropped)),
        Expr::Bin(op, x, y) => Expr::bin(*op, shift_dropped(x, dropped), shift_dropped(y, dropped)),
        Expr::Fma(a, b, c) => Expr::fma(
            shift_dropped(a, dropped),
            shift_dropped(b, dropped),
            shift_dropped(c, dropped),
        ),
        Expr::Select(c, t, f) => Expr::sel(
            shift_dropped(c, dropped),
            shift_dropped(t, dropped),
            shift_dropped(f, dropped),
        ),
        Expr::Let(id, rhs, body) => Expr::let_in(
            *id,
            shift_dropped(rhs, dropped),
            shift_dropped(body, dropped),
        ),
        Expr::Var(id) => Expr::Var(*id),
    }
}

/// Fuse two same-shape `Map` kernels connected via `prod_out` (in `first`) and
/// `cons_in` (in `second`), eliminating the dead intermediate buffer from the
/// fused kernel's signature unless `keep_intermediate` is true.
pub fn fuse_maps(
    first: &KernelSpec,
    second: &KernelSpec,
    prod_out: usize,
    cons_in: usize,
    keep_intermediate: bool,
    name: &'static str,
) -> Result<KernelSpec, String> {
    first.validate()?;
    second.validate()?;
    let (
        Pattern::Map {
            rows: r1,
            cols: c1,
            stores: s1,
        },
        Pattern::Map {
            rows: r2,
            cols: c2,
            stores: s2,
        },
    ) = (&first.pattern, &second.pattern)
    else {
        return Err(format!("{name}: fuse_maps requires two Map kernels"));
    };
    if r1 != r2 || c1 != c2 {
        return Err(format!("{name}: Map shape mismatch"));
    }
    let (_, prod_expr) = s1
        .iter()
        .find(|(dst, _)| *dst == prod_out)
        .ok_or_else(|| format!("{name}: prod_out {prod_out} not written by first"))?;

    if cons_in >= second.bufs.len() {
        return Err(format!(
            "{name}: cons_in {cons_in} >= second.bufs.len() ({})",
            second.bufs.len()
        ));
    }
    check_scalars(&first.scalars, &second.scalars, name)?;
    if !keep_intermediate && uses_buf(prod_expr, prod_out) {
        return Err(format!(
            "{name}: cannot drop intermediate buf {prod_out} read by producer"
        ));
    }

    let mut bufs: Vec<BufParam> = first.bufs.clone();
    let mut map2: Vec<usize> = Vec::with_capacity(second.bufs.len());
    for (i, b) in second.bufs.iter().enumerate() {
        if i == cons_in {
            bufs[prod_out].access = merge_access(bufs[prod_out].access, b.access);
            map2.push(prod_out);
        } else if let Some(pos) = bufs.iter().enumerate().find_map(|(idx, x)| {
            (idx != prod_out && x.name == b.name && x.dtype == b.dtype && x.shape == b.shape)
                .then_some(idx)
        }) {
            bufs[pos].access = merge_access(bufs[pos].access, b.access);
            map2.push(pos);
        } else {
            map2.push(bufs.len());
            bufs.push(*b);
        }
    }

    let scalar_off = first.scalars.len();
    let mut scalars: Vec<ScalarParam> = first.scalars.clone();
    scalars.extend_from_slice(&second.scalars);

    let first_other_writes: Vec<usize> = s1
        .iter()
        .map(|(dst, _)| *dst)
        .filter(|dst| *dst != prod_out)
        .collect();
    let mut stores: Vec<(usize, Expr)> = Vec::new();
    for (dst, e) in s1 {
        if *dst != prod_out || keep_intermediate {
            stores.push((*dst, e.clone()));
        }
    }
    for (dst, e) in s2 {
        let mapped_dst = map2[*dst];
        if !keep_intermediate && mapped_dst == prod_out {
            return Err(format!(
                "{name}: cannot drop intermediate buf {prod_out} written by consumer"
            ));
        }
        if stores.iter().any(|(d, _)| *d == mapped_dst) {
            return Err(format!(
                "{name}: duplicate store to buf {mapped_dst} across fused Map kernels"
            ));
        }
        let remapped = remap_expr(e, &map2, scalar_off);
        for &w in &first_other_writes {
            if uses_buf(&remapped, w) {
                return Err(format!(
                    "{name}: consumer reads non-intermediate producer output buf {w}"
                ));
            }
        }
        if !keep_intermediate && uses_load(&remapped, prod_out) {
            return Err(format!(
                "{name}: cannot drop intermediate buf read via indexed Load"
            ));
        }
        let inlined = subst_buf(&remapped, prod_out, prod_expr);
        stores.push((mapped_dst, inlined));
    }

    if !keep_intermediate {
        bufs.remove(prod_out);
        stores = stores
            .into_iter()
            .map(|(dst, e)| {
                let nd = if dst > prod_out { dst - 1 } else { dst };
                (nd, shift_dropped(&e, prod_out))
            })
            .collect();
    }

    let fused = KernelSpec {
        name,
        dims: merge_dims(&first.dims, &second.dims),
        bufs,
        scalars,
        schedule: first.schedule,
        pattern: Pattern::Map {
            rows: *r1,
            cols: *c1,
            stores,
        },
    };
    fused.validate()?;
    Ok(fused)
}

/// Fold a downstream `Map` kernel reading `reduce`'s `out_buf` directly into
/// `RowReduce::post` (replacing reads of `cons_in` with `Expr::RedVal`).
pub fn fuse_reduce(
    reduce: &KernelSpec,
    map: &KernelSpec,
    cons_in: usize,
    name: &'static str,
) -> Result<KernelSpec, String> {
    reduce.validate()?;
    map.validate()?;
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
    ) = (&reduce.pattern, &map.pattern)
    else {
        return Err(format!("{name}: fuse_reduce requires RowReduce + Map"));
    };
    if r1 != r2 || c1 != c2 {
        return Err(format!("{name}: RowReduce/Map shape mismatch"));
    }

    if cons_in >= map.bufs.len() {
        return Err(format!(
            "{name}: cons_in {cons_in} >= map.bufs.len() ({})",
            map.bufs.len()
        ));
    }
    check_scalars(&reduce.scalars, &map.scalars, name)?;

    let mut bufs: Vec<BufParam> = reduce.bufs.clone();
    let mut map2: Vec<usize> = Vec::with_capacity(map.bufs.len());
    for (i, b) in map.bufs.iter().enumerate() {
        if i == cons_in {
            map2.push(*out_buf);
        } else if let Some(pos) = bufs.iter().enumerate().find_map(|(idx, x)| {
            (idx != *out_buf && x.name == b.name && x.dtype == b.dtype && x.shape == b.shape)
                .then_some(idx)
        }) {
            bufs[pos].access = merge_access(bufs[pos].access, b.access);
            map2.push(pos);
        } else {
            map2.push(bufs.len());
            bufs.push(*b);
        }
    }

    let scalar_off = reduce.scalars.len();
    let mut scalars = reduce.scalars.clone();
    scalars.extend_from_slice(&map.scalars);

    let prior_post_writes: Vec<usize> = post.iter().map(|(dst, _)| *dst).collect();
    let mut merged_post = post.clone();
    for (dst, e) in stores {
        let mapped_dst = map2[*dst];
        if mapped_dst == *out_buf || merged_post.iter().any(|(d, _)| *d == mapped_dst) {
            return Err(format!(
                "{name}: duplicate store to buf {mapped_dst} in fused RowReduce"
            ));
        }
        let remapped = remap_expr(e, &map2, scalar_off);
        if uses_load(&remapped, *out_buf) {
            return Err(format!(
                "{name}: cannot fuse RowReduce output read via indexed Load"
            ));
        }
        for &w in &prior_post_writes {
            if uses_buf(&remapped, w) {
                return Err(format!(
                    "{name}: consumer reads RowReduce post output buf {w}"
                ));
            }
        }
        let inlined = subst_buf(&remapped, *out_buf, &Expr::RedVal);
        merged_post.push((mapped_dst, inlined));
    }

    let fused = KernelSpec {
        name,
        dims: merge_dims(&reduce.dims, &map.dims),
        bufs,
        scalars,
        schedule: reduce.schedule,
        pattern: Pattern::RowReduce {
            rows: *r1,
            cols: *c1,
            op: *op,
            map_in: map_in.clone(),
            out_buf: *out_buf,
            post: merged_post,
        },
    };
    fused.validate()?;
    Ok(fused)
}

const FUSED_NAMES: [&str; 64] = [
    "fused_0", "fused_1", "fused_2", "fused_3", "fused_4", "fused_5", "fused_6", "fused_7",
    "fused_8", "fused_9", "fused_10", "fused_11", "fused_12", "fused_13", "fused_14", "fused_15",
    "fused_16", "fused_17", "fused_18", "fused_19", "fused_20", "fused_21", "fused_22", "fused_23",
    "fused_24", "fused_25", "fused_26", "fused_27", "fused_28", "fused_29", "fused_30", "fused_31",
    "fused_32", "fused_33", "fused_34", "fused_35", "fused_36", "fused_37", "fused_38", "fused_39",
    "fused_40", "fused_41", "fused_42", "fused_43", "fused_44", "fused_45", "fused_46", "fused_47",
    "fused_48", "fused_49", "fused_50", "fused_51", "fused_52", "fused_53", "fused_54", "fused_55",
    "fused_56", "fused_57", "fused_58", "fused_59", "fused_60", "fused_61", "fused_62", "fused_63",
];

const BUF_NAMES: [&str; 32] = [
    "fb0", "fb1", "fb2", "fb3", "fb4", "fb5", "fb6", "fb7", "fb8", "fb9", "fb10", "fb11", "fb12",
    "fb13", "fb14", "fb15", "fb16", "fb17", "fb18", "fb19", "fb20", "fb21", "fb22", "fb23", "fb24",
    "fb25", "fb26", "fb27", "fb28", "fb29", "fb30", "fb31",
];

const SCALAR_NAMES: [&str; 32] = [
    "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9", "fs10", "fs11", "fs12",
    "fs13", "fs14", "fs15", "fs16", "fs17", "fs18", "fs19", "fs20", "fs21", "fs22", "fs23", "fs24",
    "fs25", "fs26", "fs27", "fs28", "fs29", "fs30", "fs31",
];

fn root_of(values: &[ValDesc], mut id: ValId) -> Option<ValId> {
    for _ in 0..=values.len() {
        let desc = values.get(id.0 as usize)?;
        match desc.ownership {
            Ownership::Persistent => return Some(id),
            Ownership::Linear(parent) => id = parent,
            Ownership::Scratch => return None,
        }
    }
    None
}

fn same_root(values: &[ValDesc], a: ValId, b: ValId) -> bool {
    a == b || matches!((root_of(values, a), root_of(values, b)), (Some(ra), Some(rb)) if ra == rb)
}

fn val_key(values: &[ValDesc], id: ValId) -> ValId {
    root_of(values, id).unwrap_or(id)
}

fn slot_val(pair: (Option<ValId>, Option<ValId>)) -> ValId {
    pair.0.or(pair.1).unwrap_or(ValId(0))
}

fn bind_vals(
    spec: &KernelSpec,
    step: &PlanStep,
    values: &[ValDesc],
) -> Option<Vec<(Option<ValId>, Option<ValId>)>> {
    let need_rw = spec
        .bufs
        .iter()
        .filter(|b| matches!(b.access, Access::ReadWrite))
        .count();
    let mut rw_pairs: Vec<(ValId, ValId)> = Vec::with_capacity(need_rw);
    let mut paired_w = vec![false; step.writes.len()];
    let mut read_only = Vec::new();
    for &r in &step.reads {
        if rw_pairs.len() < need_rw
            && let Some(wi) = step
                .writes
                .iter()
                .enumerate()
                .position(|(idx, &w)| !paired_w[idx] && same_root(values, r, w))
        {
            paired_w[wi] = true;
            rw_pairs.push((r, step.writes[wi]));
        } else {
            read_only.push(r);
        }
    }
    let mut write_only = Vec::new();
    for (idx, &w) in step.writes.iter().enumerate() {
        if !paired_w[idx] {
            write_only.push(w);
        }
    }
    let (mut ri, mut wi, mut rwi) = (0usize, 0usize, 0usize);
    let mut bound = Vec::with_capacity(spec.bufs.len());
    for b in &spec.bufs {
        match b.access {
            Access::Read => {
                let v = *read_only.get(ri)?;
                ri += 1;
                bound.push((Some(v), None));
            }
            Access::Write => {
                let v = *write_only.get(wi)?;
                wi += 1;
                bound.push((None, Some(v)));
            }
            Access::ReadWrite => {
                let (r, w) = *rw_pairs.get(rwi)?;
                rwi += 1;
                bound.push((Some(r), Some(w)));
            }
        }
    }
    if ri != read_only.len() || wi != write_only.len() || rwi != rw_pairs.len() {
        return None;
    }
    Some(bound)
}

fn count_uses(steps: &[PlanStep], reads: &mut [u32], writes: &mut [u32]) {
    for step in steps {
        for &r in &step.reads {
            if let Some(c) = reads.get_mut(r.0 as usize) {
                *c = c.saturating_add(1);
            }
        }
        if let PlanOp::Indirect { grid_val, .. } = step.op
            && !step.reads.contains(&grid_val)
            && let Some(c) = reads.get_mut(grid_val.0 as usize)
        {
            *c = c.saturating_add(1);
        }
        for &w in &step.writes {
            if let Some(c) = writes.get_mut(w.0 as usize) {
                *c = c.saturating_add(1);
            }
        }
        if let PlanOp::Repeat { body, .. } = &step.op {
            count_uses(body, reads, writes);
        }
    }
}

fn max_let(e: &Expr) -> Option<u32> {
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

fn count_buf(e: &Expr, target: usize) -> usize {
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

fn is_leaf(e: &Expr) -> bool {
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

/// Cross-spec dim identity by declared name: `Sym` and `Var` (via each
/// spec's own `dims` list) compare by name; literals compare by value.
fn samedim(a: Dim, b: Dim, na: &[&str], nb: &[&str]) -> bool {
    match (a, b) {
        (Dim::Lit(x), Dim::Lit(y)) => x == y,
        _ => match (a.name_in(na), b.name_in(nb)) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
    }
}

fn dims_match(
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

fn merge_env(d1: &[(&'static str, u32)], d2: &[(&'static str, u32)]) -> Vec<(&'static str, u32)> {
    let mut out = d1.to_vec();
    for &(k, v) in d2 {
        if !out.iter().any(|(ek, _)| *ek == k) {
            out.push((k, v));
        }
    }
    out
}

fn unique_buf(used: &[BufParam], want: &'static str) -> Option<&'static str> {
    if !used.iter().any(|b| b.name == want) {
        return Some(want);
    }
    BUF_NAMES
        .iter()
        .copied()
        .find(|cand| !used.iter().any(|b| b.name == *cand))
}

fn unique_scalar(used: &[ScalarParam], want: &'static str) -> Option<&'static str> {
    if !used.iter().any(|s| s.name == want) {
        return Some(want);
    }
    SCALAR_NAMES
        .iter()
        .copied()
        .find(|cand| !used.iter().any(|s| s.name == *cand))
}

fn same_spec(a: &KernelSpec, b: &KernelSpec) -> bool {
    a.dims == b.dims
        && a.bufs == b.bufs
        && a.scalars == b.scalars
        && a.schedule == b.schedule
        && a.pattern == b.pattern
}

fn pick_name<M>(specs: &[(KernelSpec, M)]) -> Option<&'static str> {
    FUSED_NAMES
        .iter()
        .copied()
        .find(|cand| !specs.iter().any(|(s, _)| s.name == *cand))
}

fn build_step(
    spec: &KernelSpec,
    pairs: &[(Option<ValId>, Option<ValId>)],
    values: &[ValDesc],
    spec_idx: usize,
    dims: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
    lane: crate::semantics::arena::ArenaLane,
    barrier: bool,
) -> Option<PlanStep> {
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for (b, &(rv, wv)) in spec.bufs.iter().zip(pairs.iter()) {
        match b.access {
            Access::Read => reads.push(rv?),
            Access::Write => writes.push(wv?),
            Access::ReadWrite => {
                let r = rv?;
                let w = wv?;
                if !same_root(values, r, w) {
                    return None;
                }
                reads.push(r);
                writes.push(w);
            }
        }
    }
    let step = PlanStep {
        op: PlanOp::Kernel {
            name: spec.name,
            spec_idx,
            dims,
            scalars,
        },
        reads,
        writes,
        lane,
        barrier,
    };
    let check = bind_vals(spec, &step, values)?;
    if check != pairs {
        return None;
    }
    Some(step)
}

fn merge_bufs(
    k1: &KernelSpec,
    b1: &[(Option<ValId>, Option<ValId>)],
    k2: &KernelSpec,
    b2: &[(Option<ValId>, Option<ValId>)],
    prod_out: usize,
    cons_in: usize,
    merge_mid: bool,
    values: &[ValDesc],
) -> Option<(
    Vec<BufParam>,
    Vec<(Option<ValId>, Option<ValId>)>,
    Vec<usize>,
)> {
    let mut bufs = k1.bufs.clone();
    let mut pairs = b1.to_vec();
    let mut map2 = Vec::with_capacity(k2.bufs.len());
    for (i, b) in k2.bufs.iter().enumerate() {
        if i == cons_in {
            if merge_mid {
                bufs[prod_out].access = merge_access(bufs[prod_out].access, b.access);
            }
            map2.push(prod_out);
            continue;
        }
        let v2 = slot_val(b2[i]);
        let hit = pairs
            .iter()
            .enumerate()
            .find(|(idx, p)| *idx != prod_out && same_root(values, slot_val(**p), v2));
        if let Some((pos, _)) = hit {
            if bufs[pos].dtype != b.dtype || bufs[pos].shape != b.shape {
                return None;
            }
            bufs[pos].access = merge_access(bufs[pos].access, b.access);
            let cur = pairs[pos];
            let next_r = cur.0.or(b2[i].0);
            let next_w = match (cur.1, b2[i].1) {
                (Some(_), Some(_)) => return None,
                (a, b) => a.or(b),
            };
            pairs[pos] = (next_r, next_w);
            map2.push(pos);
        } else {
            let name = unique_buf(&bufs, b.name)?;
            map2.push(bufs.len());
            bufs.push(BufParam { name, ..*b });
            pairs.push(b2[i]);
        }
    }
    Some((bufs, pairs, map2))
}

fn merge_scalars(k1: &KernelSpec, k2: &KernelSpec) -> Option<Vec<ScalarParam>> {
    let mut scalars = k1.scalars.clone();
    for sb in &k2.scalars {
        let name = unique_scalar(&scalars, sb.name)?;
        scalars.push(ScalarParam {
            name,
            dtype: sb.dtype,
        });
    }
    Some(scalars)
}

fn gemm_fuse(
    k1: &KernelSpec,
    b1: &[(Option<ValId>, Option<ValId>)],
    k2: &KernelSpec,
    b2: &[(Option<ValId>, Option<ValId>)],
    v_mid: ValId,
    values: &[ValDesc],
    name: &'static str,
) -> Option<(KernelSpec, Vec<(Option<ValId>, Option<ValId>)>)> {
    let (
        Pattern::Gemm {
            m,
            n,
            k,
            batch,
            trans_a,
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            alpha_param,
            epilogue,
        },
        Pattern::Map { stores, .. },
    ) = (&k1.pattern, &k2.pattern)
    else {
        return None;
    };
    if *accum || stores.len() != 1 {
        return None;
    }
    let (dst_b2, map_expr) = &stores[0];
    if b1[*c_buf].1 != Some(v_mid) || b1[*c_buf].0.is_some() {
        return None;
    }
    let cons_in = b2
        .iter()
        .position(|p| p.0 == Some(v_mid) && p.1.is_none())?;
    // Consumer must only read `v_mid` and write `dst_b2` (no extra buffer
    // loads, so Metal 4 `cooperative_tensor` registers execute the epilogue in
    // place).
    if k2.bufs.len() != 2 || *dst_b2 == cons_in {
        return None;
    }
    if k1.bufs[*c_buf].dtype != k2.bufs[*dst_b2].dtype {
        return None;
    }
    let inner = epilogue.clone().unwrap_or(Expr::Acc);
    let subbed = subst_buf(map_expr, cons_in, &inner);
    let scalar_off = k1.scalars.len();
    let remapped = remap_expr(&subbed, &[0, 0], scalar_off);
    if remapped.needs_coords() {
        return None;
    }
    let opt_ep = super::egraph::opt_expr(&remapped);
    let mut bufs = k1.bufs.clone();
    let mut pairs = b1.to_vec();
    bufs[*c_buf] = BufParam {
        name: bufs[*c_buf].name,
        dtype: k2.bufs[*dst_b2].dtype,
        shape: k1.bufs[*c_buf].shape,
        access: Access::Write,
    };
    pairs[*c_buf] = b2[*dst_b2];
    let scalars = merge_scalars(k1, k2)?;
    let dims = merge_dims(&k1.dims, &k2.dims);
    let spec = KernelSpec {
        name,
        dims,
        bufs,
        scalars,
        pattern: Pattern::Gemm {
            m: *m,
            n: *n,
            k: *k,
            batch: *batch,
            trans_a: *trans_a,
            trans_b: *trans_b,
            accum: false,
            a_buf: *a_buf,
            b_buf: *b_buf,
            c_buf: *c_buf,
            alpha_param: *alpha_param,
            epilogue: Some(opt_ep),
        },
        schedule: k1.schedule,
    };
    let _ = values;
    spec.validate().ok()?;
    Some((spec, pairs))
}

fn map_fuse(
    k1: &KernelSpec,
    b1: &[(Option<ValId>, Option<ValId>)],
    k2: &KernelSpec,
    b2: &[(Option<ValId>, Option<ValId>)],
    v_mid: ValId,
    values: &[ValDesc],
    name: &'static str,
) -> Option<(KernelSpec, Vec<(Option<ValId>, Option<ValId>)>)> {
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
    if uses_buf(prod_expr, prod_out) {
        return None;
    }

    let (mut bufs, mut pairs, map2) = merge_bufs(k1, b1, k2, b2, prod_out, cons_in, true, values)?;
    let scalars = merge_scalars(k1, k2)?;
    let scalar_off = k1.scalars.len();

    // Ensure no indexed Load crosses any write target between producer and
    // consumer.
    let s2_writes: Vec<usize> = s2.iter().map(|(dst, _)| map2[*dst]).collect();
    for (_, e) in s1 {
        for &w in &s2_writes {
            if uses_load(e, w) {
                return None;
            }
        }
    }
    let first_other: Vec<usize> = s1
        .iter()
        .map(|(dst, _)| *dst)
        .filter(|d| *d != prod_out)
        .collect();

    let mut stores: Vec<(usize, Expr)> = Vec::new();
    for (dst, e) in s1 {
        if *dst != prod_out {
            stores.push((*dst, e.clone()));
        }
    }
    for (dst, e) in s2 {
        let mapped_dst = map2[*dst];
        if mapped_dst == prod_out || stores.iter().any(|(d, _)| *d == mapped_dst) {
            return None;
        }
        let remapped = remap_expr(e, &map2, scalar_off);
        if uses_load(&remapped, prod_out) {
            return None;
        }
        for &w in &first_other {
            if uses_buf(&remapped, w) {
                return None;
            }
        }
        let inlined = if count_buf(&remapped, prod_out) > 1 && !is_leaf(prod_expr) {
            let fresh = max_let(prod_expr)
                .into_iter()
                .chain(max_let(&remapped))
                .max()
                .map_or(0, |m| m.saturating_add(1));
            Expr::let_in(
                fresh,
                prod_expr.clone(),
                subst_buf(&remapped, prod_out, &Expr::var(fresh)),
            )
        } else {
            subst_buf(&remapped, prod_out, prod_expr)
        };
        stores.push((mapped_dst, inlined));
    }

    bufs.remove(prod_out);
    pairs.remove(prod_out);
    let stores: Vec<(usize, Expr)> = stores
        .into_iter()
        .map(|(dst, e)| {
            let nd = if dst > prod_out { dst - 1 } else { dst };
            (nd, shift_dropped(&e, prod_out))
        })
        .collect();

    let fused = KernelSpec {
        name,
        dims: merge_dims(&k1.dims, &k2.dims),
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

fn red_fuse(
    k1: &KernelSpec,
    b1: &[(Option<ValId>, Option<ValId>)],
    k2: &KernelSpec,
    b2: &[(Option<ValId>, Option<ValId>)],
    v_mid: ValId,
    mr: u32,
    nc: u32,
    values: &[ValDesc],
    name: &'static str,
) -> Option<(KernelSpec, Vec<(Option<ValId>, Option<ValId>)>)> {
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
    if b1[*out_buf].1 != Some(v_mid) {
        return None;
    }
    let cons_slots: Vec<usize> = b2
        .iter()
        .enumerate()
        .filter(|(_, p)| p.0 == Some(v_mid))
        .map(|(i, _)| i)
        .collect();
    if cons_slots.len() != 1 {
        return None;
    }
    let cons_in = cons_slots[0];
    if k1.bufs[*out_buf].dtype != DType::F32
        || k2.bufs[cons_in].dtype != DType::F32
        || k2.bufs[cons_in].access != Access::Read
    {
        return None;
    }
    // Consumer must read the reduced buffer as a per-row scalar (not by col).
    let row_indexed = match k2.bufs[cons_in].shape {
        Shape::Scalar => true,
        Shape::Vec(d) if d.same_in(*r2, &k2.dims) && (!d.same_in(*c2, &k2.dims) || nc == 1) => true,
        Shape::Vec(Dim::Lit(1)) if mr == 1 => true,
        _ => false,
    };
    if !row_indexed {
        return None;
    }
    // Every consumer store must run in the per-column post loop (or 1x1).
    for (dst, _) in stores {
        let col_store = match k2.bufs[*dst].shape {
            Shape::Mat(..) | Shape::BatchedMat(..) => true,
            Shape::Vec(d) if d.same_in(*c2, &k2.dims) && !d.same_in(*r2, &k2.dims) => true,
            _ => mr == 1 && nc == 1,
        };
        if !col_store {
            return None;
        }
    }

    let (bufs, pairs, map2) = merge_bufs(k1, b1, k2, b2, *out_buf, cons_in, false, values)?;
    let scalars = merge_scalars(k1, k2)?;
    let scalar_off = k1.scalars.len();

    // Consumer must not overwrite any buffer read via indexed Load in map_in.
    for (dst, _) in stores {
        let md = map2[*dst];
        if uses_load(map_in, md) {
            return None;
        }
    }

    let prior_post: Vec<usize> = post.iter().map(|(dst, _)| *dst).collect();
    let mut merged_post = post.clone();
    for (dst, e) in stores {
        let mapped_dst = map2[*dst];
        if mapped_dst == *out_buf || merged_post.iter().any(|(d, _)| *d == mapped_dst) {
            return None;
        }
        let remapped = remap_expr(e, &map2, scalar_off);
        if uses_load(&remapped, *out_buf) {
            return None;
        }
        for &w in &prior_post {
            if uses_buf(&remapped, w) {
                return None;
            }
        }
        merged_post.push((mapped_dst, subst_buf(&remapped, *out_buf, &Expr::RedVal)));
    }

    let fused = KernelSpec {
        name,
        dims: merge_dims(&k1.dims, &k2.dims),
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

fn fuse_core<M: Clone + PartialEq>(
    mut steps: Vec<PlanStep>,
    values: &[ValDesc],
    mut specs: Vec<(KernelSpec, M)>,
    mut split: Option<usize>,
) -> Result<(Vec<PlanStep>, Vec<(KernelSpec, M)>, usize, usize), String> {
    let mut fused_count = 0usize;
    let mut i = 0usize;

    while i + 1 < steps.len() {
        if split.is_some_and(|sp| i + 1 == sp) {
            i += 1;
            continue;
        }
        let mut read_cnt = vec![0u32; values.len()];
        let mut write_cnt = vec![0u32; values.len()];
        count_uses(&steps, &mut read_cnt, &mut write_cnt);

        let fused_opt = (|| -> Option<(PlanStep, KernelSpec, M)> {
            let s1 = &steps[i];
            let s2 = &steps[i + 1];
            if s1.lane != s2.lane {
                return None;
            }
            let (
                PlanOp::Kernel {
                    spec_idx: si1,
                    dims: d1,
                    scalars: sc1,
                    ..
                },
                PlanOp::Kernel {
                    spec_idx: si2,
                    dims: d2,
                    scalars: sc2,
                    ..
                },
            ) = (&s1.op, &s2.op)
            else {
                return None;
            };
            let (k1, m1) = specs.get(*si1)?;
            let (k2, _) = specs.get(*si2)?;

            // Disjoint write roots across producer and consumer (no WAW or
            // chained Linear).
            for &w1 in &s1.writes {
                for &w2 in &s2.writes {
                    if same_root(values, w1, w2) {
                        return None;
                    }
                }
            }

            // Exactly one connecting Scratch intermediate, dead after s2.
            let mut raw_hits: Vec<ValId> = Vec::new();
            for &w1 in &s1.writes {
                for &r2 in &s2.reads {
                    if same_root(values, w1, r2) && !raw_hits.contains(&w1) {
                        raw_hits.push(w1);
                    }
                }
            }
            if raw_hits.len() != 1 {
                return None;
            }
            let v_mid = raw_hits[0];
            let desc = values.get(v_mid.0 as usize)?;
            if !matches!(desc.ownership, Ownership::Scratch) {
                return None;
            }
            if write_cnt[v_mid.0 as usize] != 1
                || read_cnt[v_mid.0 as usize] != 1
                || s1.reads.contains(&v_mid)
                || s2.writes.contains(&v_mid)
            {
                return None;
            }
            // No cross-step WAR on a Linear value whose source is read by s1.
            for &r1 in &s1.reads {
                if s2.writes.iter().any(|&w2| {
                    matches!(values[w2.0 as usize].ownership, Ownership::Linear(_))
                        && val_key(values, r1) == val_key(values, w2)
                        && !s2.reads.contains(&r1)
                }) {
                    return None;
                }
            }

            let b1 = bind_vals(k1, s1, values)?;
            let b2 = bind_vals(k2, s2, values)?;
            let tmp_name = "fused_tmp";

            let (fused_spec, pairs) = match (&k1.pattern, &k2.pattern) {
                (
                    Pattern::Map {
                        rows: r1, cols: c1, ..
                    },
                    Pattern::Map {
                        rows: r2, cols: c2, ..
                    },
                ) => {
                    dims_match(*r1, *c1, &k1.dims, d1, *r2, *c2, &k2.dims, d2)?;
                    map_fuse(k1, &b1, k2, &b2, v_mid, values, tmp_name)?
                }
                (
                    Pattern::RowReduce {
                        rows: r1, cols: c1, ..
                    },
                    Pattern::Map {
                        rows: r2, cols: c2, ..
                    },
                ) => {
                    let (mr, nc) = dims_match(*r1, *c1, &k1.dims, d1, *r2, *c2, &k2.dims, d2)?;
                    red_fuse(k1, &b1, k2, &b2, v_mid, mr, nc, values, tmp_name)?
                }
                (
                    Pattern::Gemm {
                        m: m1,
                        n: n1,
                        batch: Dim::Lit(1),
                        ..
                    },
                    Pattern::Map {
                        rows: r2, cols: c2, ..
                    },
                ) => {
                    dims_match(*m1, *n1, &k1.dims, d1, *r2, *c2, &k2.dims, d2)?;
                    gemm_fuse(k1, &b1, k2, &b2, v_mid, values, tmp_name)?
                }
                _ => return None,
            };
            let fused_spec = super::egraph::opt_kernel(&fused_spec);

            let meta = m1.clone();
            let (spec_idx, final_name, push_spec) = if let Some(pos) = specs
                .iter()
                .position(|(s, m)| *m == meta && same_spec(s, &fused_spec))
            {
                (pos, specs[pos].0.name, None)
            } else {
                let fname = pick_name(&specs)?;
                let mut named = fused_spec;
                named.name = fname;
                (specs.len(), fname, Some(named))
            };

            let mut fdims = merge_env(d1, d2);
            let mut fscalars = sc1.clone();
            fscalars.extend_from_slice(sc2);
            let check_spec = push_spec.as_ref().unwrap_or_else(|| &specs[spec_idx].0);
            fdims.retain(|(k, _)| check_spec.dims.contains(k));
            let fstep = build_step(
                check_spec, &pairs, values, spec_idx, fdims, fscalars, s1.lane, s1.barrier,
            )?;
            let _ = final_name;
            let pushed = push_spec.unwrap_or_else(|| specs[spec_idx].0.clone());
            Some((fstep, pushed, meta))
        })();

        if let Some((fstep, fspec, meta)) = fused_opt {
            if let PlanOp::Kernel { spec_idx, .. } = fstep.op
                && spec_idx == specs.len()
            {
                specs.push((fspec, meta));
            }
            steps[i] = fstep;
            steps.remove(i + 1);
            if let Some(sp) = split.as_mut()
                && i + 1 < *sp
            {
                *sp -= 1;
            }
            fused_count += 1;
        } else {
            i += 1;
        }
    }

    Ok((steps, specs, fused_count, split.unwrap_or(0)))
}

/// Automatic graph-level kernel fusion over a linearized `PlanStep` sequence.
///
/// Fuses adjacent same-lane `Map + Map` and `RowReduce + Map` steps connected
/// by a single-use dead `Ownership::Scratch` intermediate, eliminating global
/// memory round trips and deduplicating structurally identical fused specs.
pub fn fuse_plan<M: Clone + PartialEq>(
    steps: Vec<PlanStep>,
    values: &[ValDesc],
    specs: Vec<(KernelSpec, M)>,
) -> Result<(Vec<PlanStep>, Vec<(KernelSpec, M)>, usize), String> {
    let (steps, specs, count, _) = fuse_core(steps, values, specs, None)?;
    Ok((steps, specs, count))
}

/// Like [`fuse_plan`], while keeping `steps[..split]` and `steps[split..]`
/// separated so prefix execution (e.g. forward-only evaluation) stays exact.
///
/// Returns `(steps, specs, fused_pairs, new_split)`.
pub fn fuse_split<M: Clone + PartialEq>(
    steps: Vec<PlanStep>,
    values: &[ValDesc],
    specs: Vec<(KernelSpec, M)>,
    split: usize,
) -> Result<(Vec<PlanStep>, Vec<(KernelSpec, M)>, usize, usize), String> {
    fuse_core(steps, values, specs, Some(split))
}

/// Enumerate distinct fusion candidates by splitting at every prefix
/// boundary (symbolic-decoupling style: generate the candidate family,
/// selection happens downstream by cost). Deduped by resulting shape.
pub fn fuse_variants<M: Clone + PartialEq>(
    steps: &[PlanStep],
    values: &[ValDesc],
    specs: &[(KernelSpec, M)],
) -> Result<Vec<(Vec<PlanStep>, Vec<(KernelSpec, M)>, usize, usize)>, String> {
    let mut out: Vec<(Vec<PlanStep>, Vec<(KernelSpec, M)>, usize, usize)> = Vec::new();
    let mut seen: Vec<(usize, usize, usize, String)> = Vec::new();
    for split in 0..=steps.len() {
        let cand = fuse_core(steps.to_vec(), values, specs.to_vec(), Some(split))?;
        let key = (
            cand.0.len(),
            cand.1.len(),
            cand.2,
            cand.1
                .iter()
                .map(|(s, _)| s.name)
                .collect::<Vec<_>>()
                .join(","),
        );
        if !seen.contains(&key) {
            seen.push(key);
            out.push(cand);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::semantics::ir::cpu::eval_kernel;
    use crate::semantics::ir::uop::{Access, DType, Dim, ReduceOp, Shape, TileSchedule, UnOp, buf};

    #[test]
    fn map_parity() {
        let m = Dim::Sym("m");
        let n = Dim::Sym("n");
        let mat = Shape::Mat(m, n);
        let k1 = KernelSpec {
            name: "scale",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "tmp",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![ScalarParam {
                name: "a",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::mul(Expr::mat(0), Expr::param(0)))],
            },
        };
        let k2 = KernelSpec {
            name: "bias_sq",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "tmp",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "b",
                    dtype: DType::F32,
                    shape: Shape::Vec(n),
                    access: Access::Read,
                },
                BufParam {
                    name: "y",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(
                    2,
                    Expr::mul(
                        Expr::add(Expr::mat(0), Expr::mat(1)),
                        Expr::add(Expr::mat(0), Expr::mat(1)),
                    ),
                )],
            },
        };
        let fused = fuse_maps(&k1, &k2, 1, 0, false, "scale_bias_sq").unwrap();
        assert_eq!(fused.bufs.len(), 3); // x, b, y — tmp eliminated!

        let env = [("m", 4u32), ("n", 6u32)];
        let x: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let b: Vec<f32> = (0..6).map(|i| (i as f32) * 0.1).collect();
        let mut b1 = vec![x.clone(), vec![0.0; 24]];
        eval_kernel(&k1, &env, &[1.5], &mut b1, &vec![Vec::new(); 2]).unwrap();
        let mut b2 = vec![b1[1].clone(), b.clone(), vec![0.0; 24]];
        eval_kernel(&k2, &env, &[], &mut b2, &vec![Vec::new(); 3]).unwrap();

        let mut bf = vec![x, b, vec![0.0; 24]];
        eval_kernel(&fused, &env, &[1.5], &mut bf, &vec![Vec::new(); 3]).unwrap();
        for (got, want) in bf[2].iter().zip(&b2[2]) {
            assert!((got - want).abs() < 1e-6);
        }
    }

    #[test]
    fn reduce_parity() {
        let m = Dim::Sym("m");
        let n = Dim::Sym("n");
        let mat = Shape::Mat(m, n);
        let red = KernelSpec {
            name: "row_ss",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "ss",
                    dtype: DType::F32,
                    shape: Shape::Vec(m),
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: m,
                cols: n,
                op: ReduceOp::Sum,
                map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
                out_buf: 1,
                post: vec![],
            },
        };
        let norm = KernelSpec {
            name: "norm",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "ss",
                    dtype: DType::F32,
                    shape: Shape::Vec(m),
                    access: Access::Read,
                },
                BufParam {
                    name: "y",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![ScalarParam {
                name: "eps",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(
                    2,
                    Expr::mul(
                        Expr::mat(0),
                        Expr::un(UnOp::Rsqrt, Expr::add(Expr::mat(1), Expr::param(0))),
                    ),
                )],
            },
        };
        let fused = fuse_reduce(&red, &norm, 1, "rms_fused").unwrap();
        let env = [("m", 3u32), ("n", 8u32)];
        let x: Vec<f32> = (0..24).map(|i| (i as f32) * 0.3 - 1.0).collect();

        let mut br = vec![x.clone(), vec![0.0; 3]];
        eval_kernel(&red, &env, &[], &mut br, &vec![Vec::new(); 2]).unwrap();
        let mut bn = vec![x.clone(), br[1].clone(), vec![0.0; 24]];
        eval_kernel(&norm, &env, &[1e-5], &mut bn, &vec![Vec::new(); 3]).unwrap();

        let mut bf = vec![x, vec![0.0; 3], vec![0.0; 24]];
        eval_kernel(&fused, &env, &[1e-5], &mut bf, &vec![Vec::new(); 3]).unwrap();
        for (got, want) in bf[2].iter().zip(&bn[2]) {
            assert!((got - want).abs() < 1e-6);
        }
    }

    #[test]
    fn plan_fusion() {
        use crate::semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
        use crate::semantics::plan::{PlanBuilder, Sharding};
        use crate::semantics::target::{Cpu, State};

        let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
        let mat = Shape::Mat(m, n);
        // Step 0: tmp1 = x * alpha + beta (Map)
        let k_affine = KernelSpec {
            name: "affine",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "out",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![
                ScalarParam {
                    name: "a",
                    dtype: DType::F32,
                },
                ScalarParam {
                    name: "b",
                    dtype: DType::F32,
                },
            ],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::fma(Expr::mat(0), Expr::param(0), Expr::param(1)))],
            },
        };
        // Step 1: tmp2 = (tmp1 + bias) * (tmp1 + bias) * a (Map with colliding
        // scalar name `a`!)
        let k_sq = KernelSpec {
            name: "bias_sq",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "bias",
                    dtype: DType::F32,
                    shape: Shape::Vec(n),
                    access: Access::Read,
                },
                BufParam {
                    name: "out",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![ScalarParam {
                name: "a",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(
                    2,
                    Expr::mul(
                        Expr::mul(
                            Expr::add(Expr::mat(0), Expr::mat(1)),
                            Expr::add(Expr::mat(0), Expr::mat(1)),
                        ),
                        Expr::param(0),
                    ),
                )],
            },
        };
        // Step 2: row_ss = sum_j tmp2[i, j]^2 (RowReduce)
        let k_red = KernelSpec {
            name: "row_ss",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "ss",
                    dtype: DType::F32,
                    shape: Shape::Vec(m),
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: m,
                cols: n,
                op: ReduceOp::Sum,
                map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
                out_buf: 1,
                post: vec![],
            },
        };
        // Step 3: y = tmp2 * rsqrt(row_ss + eps) (Map consuming RowReduce)
        let k_norm = KernelSpec {
            name: "row_norm",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "ss",
                    dtype: DType::F32,
                    shape: Shape::Vec(m),
                    access: Access::Read,
                },
                BufParam {
                    name: "y",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![ScalarParam {
                name: "eps",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(
                    2,
                    Expr::mul(
                        Expr::mat(0),
                        Expr::un(UnOp::Rsqrt, Expr::add(Expr::mat(1), Expr::param(0))),
                    ),
                )],
            },
        };

        let (rows, cols) = (32u32, 32u32);
        let vm = ViewSpec::contiguous(&[u64::from(rows), u64::from(cols)], 4).unwrap();
        let vn = ViewSpec::contiguous(&[u64::from(cols)], 4).unwrap();
        let vr = ViewSpec::contiguous(&[u64::from(rows)], 4).unwrap();

        let build = || {
            let (b, x) = PlanBuilder::new("fuse_pipe").persistent(
                BlockLayout::f32(),
                vm,
                Sharding::Replicated,
            );
            let (b, bias) = b.persistent(BlockLayout::f32(), vn, Sharding::Replicated);
            let (b, y) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
            let (b, t1) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
            let (b, t2) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
            let (b, ss) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
            let b = b
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "affine",
                        spec_idx: 0,
                        dims: vec![("m", rows), ("n", cols)],
                        scalars: vec![1.25, -0.5],
                    },
                    reads: vec![x],
                    writes: vec![t1],
                    lane: ArenaLane::Compute,
                    barrier: false,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "bias_sq",
                        spec_idx: 1,
                        dims: vec![("m", rows), ("n", cols)],
                        scalars: vec![0.5],
                    },
                    reads: vec![t1, bias],
                    writes: vec![t2],
                    lane: ArenaLane::Compute,
                    barrier: true,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "row_ss",
                        spec_idx: 2,
                        dims: vec![("m", rows), ("n", cols)],
                        scalars: vec![],
                    },
                    reads: vec![t2],
                    writes: vec![ss],
                    lane: ArenaLane::Compute,
                    barrier: true,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "row_norm",
                        spec_idx: 3,
                        dims: vec![("m", rows), ("n", cols)],
                        scalars: vec![1e-5],
                    },
                    reads: vec![t2, ss],
                    writes: vec![y],
                    lane: ArenaLane::Compute,
                    barrier: true,
                });
            (b, x, bias, y, t1)
        };

        let base_specs = vec![
            (k_affine, TileSchedule::default()),
            (k_sq, TileSchedule::default()),
            (k_red, TileSchedule::default()),
            (k_norm, TileSchedule::default()),
        ];

        // Unfused reference execution (4 steps).
        let (b_ref, xr, br, yr, t1_ref) = build();
        let plan_ref = b_ref.compile().unwrap();
        assert_eq!(plan_ref.steps.len(), 4);
        assert!(plan_ref.slot_of(t1_ref).is_some());

        // Automatic fusion: (affine + bias_sq) and (row_ss + row_norm) -> 2
        // steps!
        let (b_fus, xf, bf_id, yf, t1_fus) = build();
        let (fsteps, fspecs, fused_pairs) =
            fuse_plan(b_fus.steps().to_vec(), b_fus.values(), base_specs.clone()).unwrap();
        assert_eq!(fused_pairs, 2);
        assert_eq!(fsteps.len(), 2);
        let plan_fus = b_fus.with_steps(fsteps).compile().unwrap();
        assert!(plan_fus.slot_of(t1_fus).is_none());
        assert!(plan_fus.scratch_bytes() < plan_ref.scratch_bytes());

        let x_in: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| (i as f32) * 0.15 - 1.5)
            .collect();
        let b_in: Vec<f32> = (0..cols as usize).map(|i| (i as f32) * 0.05).collect();

        let mut st_ref = State::new(Cpu, plan_ref, &base_specs, Vec::new()).unwrap();
        st_ref.write_f32(xr, &x_in).unwrap();
        st_ref.write_f32(br, &b_in).unwrap();
        let st_ref = st_ref.run().unwrap();
        let want = st_ref.read_f32(yr, (rows * cols) as usize).unwrap();

        let mut st_fus = State::new(Cpu, plan_fus, &fspecs, Vec::new()).unwrap();
        st_fus.write_f32(xf, &x_in).unwrap();
        st_fus.write_f32(bf_id, &b_in).unwrap();
        let st_fus = st_fus.run().unwrap();
        let got = st_fus.read_f32(yf, (rows * cols) as usize).unwrap();

        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "got={g} want={w}");
        }
    }

    #[test]
    fn variant_fusion() {
        use crate::semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
        use crate::semantics::plan::{PlanBuilder, PlanOp, Sharding};

        let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
        let mat = Shape::Mat(m, n);
        let affine = KernelSpec {
            name: "affine",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("out", DType::F32, mat, Access::Write),
            ],
            scalars: vec![ScalarParam {
                name: "a",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::mul(Expr::mat(0), Expr::param(0)))],
            },
        };
        let square = KernelSpec {
            name: "square",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("y", DType::F32, mat, Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::mul(Expr::mat(0), Expr::mat(0)))],
            },
        };
        let vm = ViewSpec::contiguous(&[4, 4], 4).unwrap();
        let (b, x) =
            PlanBuilder::new("var_pipe").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, t1) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
        let (b, y) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let b = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "affine",
                    spec_idx: 0,
                    dims: vec![("m", 4), ("n", 4)],
                    scalars: vec![2.0],
                },
                reads: vec![x],
                writes: vec![t1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "square",
                    spec_idx: 1,
                    dims: vec![("m", 4), ("n", 4)],
                    scalars: vec![],
                },
                reads: vec![t1],
                writes: vec![y],
                lane: ArenaLane::Compute,
                barrier: false,
            });
        let specs = vec![
            (affine, TileSchedule::default()),
            (square, TileSchedule::default()),
        ];
        let variants = fuse_variants(b.steps(), b.values(), &specs).unwrap();
        assert!(
            variants.len() >= 2,
            "expected unfused+fused, got {variants:?}"
        );
        assert!(
            variants.iter().any(|v| v.0.len() == 1 && v.2 >= 1),
            "expected a fully fused candidate: {variants:?}"
        );
        assert!(
            variants.iter().any(|v| v.0.len() == 2),
            "expected an unfused candidate: {variants:?}"
        );
    }
}
