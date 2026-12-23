//! CPU reference evaluators for elementwise, reduction, segment, scan, and
//! top-k patterns.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{Dim, Expr, ReduceOp, Shape, is_colpost};
use super::eval::{Cx, Pos, Run, State, dim, eval_expr, red_init, red_step, slot, store};

pub(super) fn eval_map(
    run: &mut Run<'_>,
    rows: Dim,
    cols: Dim,
    stores: &[(usize, Expr)],
) -> Result<(), String> {
    let spec = run.spec;
    let cx = Cx {
        env: run.env,
        scalars: run.scalars,
        rows,
        cols,
        inner: None,
        nc: dim(cols, &spec.dims, run.env)?,
    };
    let nr = dim(rows, &spec.dims, run.env)?;
    let mut pend: Vec<(usize, usize, f32)> = Vec::with_capacity(stores.len());
    for r in 0..nr {
        for c in 0..cx.nc {
            let pos = Pos {
                idx: r * cx.nc + c,
                b: 0,
                r,
                c,
                o: r,
                j: c,
            };
            pend.clear();
            let st = State {
                spec,
                cx: &cx,
                bufs: run.bufs,
                u32_bufs: run.u32_bufs,
                pos,
                red: 0.0,
                acc: 0.0,
            };
            for (dst, e) in stores {
                let v = eval_expr(e, &st)?;
                pend.push((*dst, slot(spec.bufs[*dst].shape, &spec.dims, &cx, pos)?, v));
            }
            for &(dst, at, v) in &pend {
                store(run.bufs, dst, at, v)?;
            }
        }
    }
    Ok(())
}

fn rowred_post(
    run: &mut Run<'_>,
    cx: &Cx<'_>,
    r: usize,
    red: f32,
    post: &[(usize, Expr)],
) -> Result<(), String> {
    let spec = run.spec;
    let row_pos = Pos {
        idx: r,
        b: 0,
        r,
        c: r,
        o: r,
        j: 0,
    };
    let mut row_pend: Vec<(usize, usize, f32)> = Vec::new();
    let row_st = State {
        spec,
        cx,
        bufs: run.bufs,
        u32_bufs: run.u32_bufs,
        pos: row_pos,
        red,
        acc: 0.0,
    };
    for &(dst, ref e) in post {
        if !is_colpost(spec.bufs[dst].shape, &spec.dims, cx.rows, cx.cols) {
            let v = eval_expr(e, &row_st)?;
            let at = match spec.bufs[dst].shape {
                Shape::Scalar => 0,
                _ => r,
            };
            row_pend.push((dst, at, v));
        }
    }
    for (dst, at, v) in row_pend {
        store(run.bufs, dst, at, v)?;
    }
    let mut col_pend: Vec<(usize, usize, f32)> = Vec::with_capacity(post.len());
    for c in 0..cx.nc {
        let pos = Pos {
            idx: r * cx.nc + c,
            b: 0,
            r,
            c,
            o: r,
            j: c,
        };
        col_pend.clear();
        let col_st = State {
            spec,
            cx,
            bufs: run.bufs,
            u32_bufs: run.u32_bufs,
            pos,
            red,
            acc: 0.0,
        };
        for &(dst, ref e) in post {
            if is_colpost(spec.bufs[dst].shape, &spec.dims, cx.rows, cx.cols) {
                let v = eval_expr(e, &col_st)?;
                col_pend.push((dst, slot(spec.bufs[dst].shape, &spec.dims, cx, pos)?, v));
            }
        }
        for &(dst, at, v) in &col_pend {
            store(run.bufs, dst, at, v)?;
        }
    }
    Ok(())
}

pub(super) fn eval_rowred(
    run: &mut Run<'_>,
    rc: (Dim, Dim),
    op: ReduceOp,
    map_in: &Expr,
    out_buf: usize,
    post: &[(usize, Expr)],
) -> Result<(), String> {
    let (rows, cols) = rc;
    let spec = run.spec;
    let cx = Cx {
        env: run.env,
        scalars: run.scalars,
        rows,
        cols,
        inner: None,
        nc: dim(cols, &spec.dims, run.env)?,
    };
    let nr = dim(rows, &spec.dims, run.env)?;
    for r in 0..nr {
        let mut red = red_init(op);
        for c in 0..cx.nc {
            let pos = Pos {
                idx: r * cx.nc + c,
                b: 0,
                r,
                c,
                o: r,
                j: c,
            };
            let st = State {
                spec,
                cx: &cx,
                bufs: run.bufs,
                u32_bufs: run.u32_bufs,
                pos,
                red: 0.0,
                acc: 0.0,
            };
            let v = eval_expr(map_in, &st)?;
            red = red_step(op, red, v);
        }
        let at = match spec.bufs[out_buf].shape {
            Shape::Scalar => 0,
            _ => r,
        };
        store(run.bufs, out_buf, at, red)?;
        rowred_post(run, &cx, r, red, post)?;
    }
    Ok(())
}

pub(super) fn eval_axisred(
    run: &mut Run<'_>,
    sizes: [Dim; 3],
    ops: &[ReduceOp],
    map_in: &[Expr],
    out_bufs: &[usize],
) -> Result<(), String> {
    let [outer, reduce, inner] = sizes;
    let spec = run.spec;
    let (no, nr, ni) = (
        dim(outer, &spec.dims, run.env)?,
        dim(reduce, &spec.dims, run.env)?,
        dim(inner, &spec.dims, run.env)?,
    );
    let cx = Cx {
        env: run.env,
        scalars: run.scalars,
        rows: outer,
        cols: reduce,
        inner: Some(inner),
        nc: nr,
    };
    let mut pend = alloc::vec![0.0f32; ops.len()];
    for o in 0..no {
        for j in 0..ni {
            let oi = o * ni + j;
            for (k, op) in ops.iter().enumerate() {
                pend[k] = red_init(*op);
            }
            for r in 0..nr {
                let pos = Pos {
                    idx: (o * nr + r) * ni + j,
                    b: 0,
                    r: oi,
                    c: r,
                    o,
                    j,
                };
                let st = State {
                    spec,
                    cx: &cx,
                    bufs: run.bufs,
                    u32_bufs: run.u32_bufs,
                    pos,
                    red: 0.0,
                    acc: 0.0,
                };
                for k in 0..ops.len() {
                    let v = eval_expr(&map_in[k], &st)?;
                    pend[k] = red_step(ops[k], pend[k], v);
                }
            }
            for (k, &dst) in out_bufs.iter().enumerate() {
                let at = match spec.bufs[dst].shape {
                    Shape::Scalar => 0,
                    _ => oi,
                };
                store(run.bufs, dst, at, pend[k])?;
            }
        }
    }
    Ok(())
}

pub(super) fn eval_segred(
    run: &mut Run<'_>,
    rc: (Dim, Dim),
    op: ReduceOp,
    map_in: &Expr,
    idx: [usize; 2],
) -> Result<(), String> {
    let (segments, lane) = rc;
    let [off_buf, out_buf] = idx;
    let spec = run.spec;
    let ns = dim(segments, &spec.dims, run.env)?;
    let nl = dim(lane, &spec.dims, run.env)?;
    let off = &run.u32_bufs[off_buf];
    if off.len() < ns + 1 {
        return Err(format!(
            "{}: off_buf len {} < segments + 1 ({})",
            spec.name,
            off.len(),
            ns + 1
        ));
    }
    let cx = Cx {
        env: run.env,
        scalars: run.scalars,
        rows: segments,
        cols: lane,
        inner: None,
        nc: nl,
    };
    let mut results = alloc::vec![0.0f32; ns];
    for s in 0..ns {
        let lo = off[s] as usize;
        let hi = off[s + 1] as usize;
        if hi < lo {
            return Err(format!("{}: segment {s} bounds {lo} > {hi}", spec.name));
        }
        let mut acc = red_init(op);
        for k in 0..(hi - lo) {
            let pos = Pos {
                idx: lo + k,
                b: 0,
                r: s,
                c: k,
                o: s,
                j: k,
            };
            let st = State {
                spec,
                cx: &cx,
                bufs: run.bufs,
                u32_bufs: run.u32_bufs,
                pos,
                red: 0.0,
                acc: 0.0,
            };
            acc = red_step(op, acc, eval_expr(map_in, &st)?);
        }
        results[s] = acc;
    }
    for (s, &val) in results.iter().enumerate() {
        store(run.bufs, out_buf, s, val)?;
    }
    Ok(())
}

pub(super) fn eval_scan(run: &mut Run<'_>, sizes: [Dim; 3], idx: [usize; 4]) -> Result<(), String> {
    let [rows, steps, lane] = sizes;
    let [a_buf, b_buf, h_buf, out_buf] = idx;
    let (nr, nt, nl) = (
        dim(rows, &run.spec.dims, run.env)?,
        dim(steps, &run.spec.dims, run.env)?,
        dim(lane, &run.spec.dims, run.env)?,
    );
    let mut results = run.bufs[out_buf].clone();
    for r in 0..nr {
        let mut h = alloc::vec![0.0f32; nl];
        for l in 0..nl {
            h[l] = run.bufs[h_buf][r * nl + l];
        }
        for t in 0..nt {
            let base = (r * nt + t) * nl;
            for l in 0..nl {
                h[l] = run.bufs[a_buf][base + l] * h[l] + run.bufs[b_buf][base + l];
                results[base + l] = h[l];
            }
        }
    }
    run.bufs[out_buf].copy_from_slice(&results);
    Ok(())
}

fn topk_pick(row: &[f32], used: &[bool], largest: bool) -> (usize, f32) {
    let mut best_idx = usize::MAX;
    let mut best_val = 0.0f32;
    for (c, &v) in row.iter().enumerate() {
        if used[c] {
            continue;
        }
        let better = best_idx == usize::MAX
            || if largest {
                v > best_val || (v == best_val && c < best_idx)
            } else {
                v < best_val || (v == best_val && c < best_idx)
            };
        if better {
            best_val = v;
            best_idx = c;
        }
    }
    (best_idx, best_val)
}

pub(super) fn eval_topk(
    run: &mut Run<'_>,
    sizes: [Dim; 3],
    largest: bool,
    idx: [usize; 3],
) -> Result<(), String> {
    let [rows, cols, k] = sizes;
    let [in_buf, val_buf, idx_buf] = idx;
    let nr = dim(rows, &run.spec.dims, run.env)?;
    let nc = dim(cols, &run.spec.dims, run.env)?;
    let kk = dim(k, &run.spec.dims, run.env)?;
    if kk > nc {
        return Err(format!("topk: k ({kk}) > cols ({nc})"));
    }
    if run.bufs[in_buf].len() < nr * nc
        || run.bufs[val_buf].len() < nr * kk
        || run.bufs[idx_buf].len() < nr * kk
    {
        return Err(format!("{}: topk buffer too small", run.spec.name));
    }
    let mut used = alloc::vec![false; nc];
    for r in 0..nr {
        used.fill(false);
        let row: Vec<f32> = run.bufs[in_buf][r * nc..(r + 1) * nc].to_vec();
        for rank in 0..kk {
            let (best_idx, best_val) = topk_pick(&row, &used, largest);
            used[best_idx] = true;
            run.bufs[val_buf][r * kk + rank] = best_val;
            run.bufs[idx_buf][r * kk + rank] = best_idx as f32;
        }
    }
    Ok(())
}
