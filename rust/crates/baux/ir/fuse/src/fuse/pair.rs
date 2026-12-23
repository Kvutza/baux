//! Direct two-kernel `Map + Map` and `RowReduce + Map` fusion combinators.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{BufParam, Expr, KernelSpec, Pattern, ScalarParam, is_colpost};
use super::expr::{
    check_scalars, merge_access, merge_dims, remap_expr, shift_dropped, shift_idx, subst_buf,
    uses_buf, uses_load,
};

fn merge_pair(
    base: &[BufParam],
    extra: &[BufParam],
    prod_out: usize,
    cons_in: usize,
    merge_mid: bool,
) -> (Vec<BufParam>, Vec<usize>) {
    let mut bufs: Vec<BufParam> = base.to_vec();
    let mut map2: Vec<usize> = Vec::with_capacity(extra.len());
    for (i, b) in extra.iter().enumerate() {
        if i == cons_in {
            if merge_mid {
                bufs[prod_out].access = merge_access(bufs[prod_out].access, b.access);
            }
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
    (bufs, map2)
}

#[allow(clippy::too_many_arguments)]
fn map_stores(
    s1: &[(usize, Expr)],
    s2: &[(usize, Expr)],
    prod_out: usize,
    prod_expr: &Expr,
    map2: &[usize],
    scalar_off: usize,
    keep_intermediate: bool,
    name: &str,
) -> Result<Vec<(usize, Expr)>, String> {
    let first_other: Vec<usize> = s1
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
        let remapped = remap_expr(e, map2, scalar_off);
        for &w in &first_other {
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
        stores.push((mapped_dst, subst_buf(&remapped, prod_out, prod_expr)));
    }
    Ok(stores)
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

    let (mut bufs, map2) = merge_pair(&first.bufs, &second.bufs, prod_out, cons_in, true);
    let scalar_off = first.scalars.len();
    let mut scalars: Vec<ScalarParam> = first.scalars.clone();
    scalars.extend_from_slice(&second.scalars);
    let mut stores = map_stores(
        s1,
        s2,
        prod_out,
        prod_expr,
        &map2,
        scalar_off,
        keep_intermediate,
        name,
    )?;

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

fn reject(bad: bool, msg: String) -> Result<(), String> {
    if bad { Err(msg) } else { Ok(()) }
}

/// Fold an upstream `Map` kernel into a downstream `RowReduce` consumer that
/// reads its output as `cons_in`, inlining the producer into `map_in` and into
/// column-level `post` stores, and dropping the intermediate buffer.
pub fn fuse_mapred(
    prod: &KernelSpec,
    cons: &KernelSpec,
    prod_out: usize,
    cons_in: usize,
    name: &'static str,
) -> Result<KernelSpec, String> {
    prod.validate()?;
    cons.validate()?;
    let (
        Pattern::Map {
            rows: r1,
            cols: c1,
            stores: s1,
        },
        Pattern::RowReduce {
            rows: r2,
            cols: c2,
            op,
            map_in,
            out_buf,
            post,
        },
    ) = (&prod.pattern, &cons.pattern)
    else {
        return Err(format!("{name}: fuse_mapred requires Map + RowReduce"));
    };
    let [(dst, prod_expr)] = s1.as_slice() else {
        return Err(format!(
            "{name}: Map producer must store exactly one buffer"
        ));
    };
    reject(
        r1 != r2 || c1 != c2,
        format!("{name}: Map/RowReduce shape mismatch"),
    )?;
    reject(
        *dst != prod_out,
        format!("{name}: prod_out {prod_out} not written by Map"),
    )?;
    reject(
        cons_in >= cons.bufs.len(),
        format!(
            "{name}: cons_in {cons_in} >= cons.bufs.len() ({})",
            cons.bufs.len()
        ),
    )?;
    check_scalars(&prod.scalars, &cons.scalars, name)?;
    reject(
        uses_buf(prod_expr, prod_out),
        format!("{name}: cannot drop intermediate buf {prod_out} read by producer"),
    )?;

    let (mut bufs, map2) = merge_pair(&prod.bufs, &cons.bufs, prod_out, cons_in, true);
    let dims = merge_dims(&prod.dims, &cons.dims);
    let mapped_out = map2[*out_buf];
    let post_dsts: Vec<usize> = post.iter().map(|(d, _)| map2[*d]).collect();
    reject(
        mapped_out == prod_out || post_dsts.contains(&prod_out),
        format!("{name}: RowReduce writes the intermediate buf"),
    )?;
    reject(
        uses_buf(prod_expr, mapped_out) || post_dsts.iter().any(|&w| uses_buf(prod_expr, w)),
        format!("{name}: producer reads a RowReduce output buf"),
    )?;
    let scalar_off = prod.scalars.len();
    let remapped_in = remap_expr(map_in, &map2, scalar_off);
    reject(
        uses_load(&remapped_in, prod_out),
        format!("{name}: cannot fuse intermediate read via indexed Load"),
    )?;
    let new_in = subst_buf(&remapped_in, prod_out, prod_expr);

    let mut new_post = Vec::with_capacity(post.len());
    for (d, e) in post {
        let mdst = map2[*d];
        let rem = remap_expr(e, &map2, scalar_off);
        reject(
            uses_load(&rem, prod_out),
            format!("{name}: cannot fuse intermediate read via indexed Load"),
        )?;
        let row_only = !is_colpost(bufs[mdst].shape, &dims, *r1, *c1);
        reject(
            row_only && uses_buf(&rem, prod_out),
            format!("{name}: row-only post store reads the intermediate"),
        )?;
        let inlined = subst_buf(&rem, prod_out, prod_expr);
        new_post.push((shift_idx(mdst, prod_out), shift_dropped(&inlined, prod_out)));
    }

    bufs.remove(prod_out);
    let mut scalars: Vec<ScalarParam> = prod.scalars.clone();
    scalars.extend_from_slice(&cons.scalars);
    let fused = KernelSpec {
        name,
        dims,
        bufs,
        scalars,
        schedule: cons.schedule,
        pattern: Pattern::RowReduce {
            rows: *r1,
            cols: *c1,
            op: *op,
            map_in: shift_dropped(&new_in, prod_out),
            out_buf: shift_idx(mapped_out, prod_out),
            post: new_post,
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

    let (bufs, map2) = merge_pair(&reduce.bufs, &map.bufs, *out_buf, cons_in, false);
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
