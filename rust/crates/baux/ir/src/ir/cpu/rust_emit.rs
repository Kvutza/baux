//! Runtime-shaped `#![no_std]` Rust emitter over slices (`emit_rust`).

use alloc::format;
use alloc::string::String;

use super::super::uop::{Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, is_colpost};
use super::rust_expr::{R, dim_rs, expr_rs, line, signature, slot_rs};

fn emit_map(s: &mut String, spec: &KernelSpec, rows: Dim, cols: Dim, stores: &[(usize, Expr)]) {
    line(
        s,
        1,
        &format!("for r in 0..{} {{", dim_rs(rows, &spec.dims)),
    );
    line(
        s,
        2,
        &format!("for c in 0..{} {{", dim_rs(cols, &spec.dims)),
    );
    line(
        s,
        3,
        &format!("let idx = r * {} + c;", dim_rs(cols, &spec.dims)),
    );
    for (n, (_, e)) in stores.iter().enumerate() {
        line(
            s,
            3,
            &format!("let v{n} = {};", expr_rs(e, spec, rows, cols)),
        );
    }
    for (n, (dst, _)) in stores.iter().enumerate() {
        let b = &spec.bufs[*dst];
        let at = slot_rs(b.shape, rows, cols, &spec.dims, "r", "c");
        line(s, 3, &format!("{}[{at}] = v{n};", b.name));
    }
    line(s, 2, "}");
    line(s, 1, "}");
}

fn emit_post(s: &mut String, spec: &KernelSpec, rows: Dim, cols: Dim, post: &[(usize, Expr)]) {
    for (n, &(dst, ref e)) in post.iter().enumerate() {
        if !is_colpost(spec.bufs[dst].shape, &spec.dims, rows, cols) {
            let ex = expr_rs(e, spec, rows, rows);
            line(s, 2, &format!("let c = r; let rv{n} = {ex};"));
        }
    }
    for (n, &(dst, _)) in post.iter().enumerate() {
        if !is_colpost(spec.bufs[dst].shape, &spec.dims, rows, cols) {
            let b = &spec.bufs[dst];
            let at = match b.shape {
                Shape::Scalar => "0",
                _ => "r",
            };
            line(s, 2, &format!("{}[{at}] = rv{n};", b.name));
        }
    }
    if post
        .iter()
        .any(|&(dst, _)| is_colpost(spec.bufs[dst].shape, &spec.dims, rows, cols))
    {
        line(
            s,
            2,
            &format!("for c in 0..{} {{", dim_rs(cols, &spec.dims)),
        );
        line(
            s,
            3,
            &format!("let idx = r * {} + c;", dim_rs(cols, &spec.dims)),
        );
        for (n, &(dst, ref e)) in post.iter().enumerate() {
            if is_colpost(spec.bufs[dst].shape, &spec.dims, rows, cols) {
                let ex = expr_rs(e, spec, rows, cols);
                line(s, 3, &format!("let cv{n} = {ex};"));
            }
        }
        for (n, &(dst, _)) in post.iter().enumerate() {
            if is_colpost(spec.bufs[dst].shape, &spec.dims, rows, cols) {
                let b = &spec.bufs[dst];
                let at = slot_rs(b.shape, rows, cols, &spec.dims, "r", "c");
                line(s, 3, &format!("{}[{at}] = cv{n};", b.name));
            }
        }
        line(s, 2, "}");
    }
}

fn emit_rowred(
    s: &mut String,
    spec: &KernelSpec,
    rc: (Dim, Dim),
    op: ReduceOp,
    map_in: &Expr,
    out_buf: usize,
    post: &[(usize, Expr)],
) {
    let (rows, cols) = rc;
    let (init, comb) = match op {
        ReduceOp::Sum => ("0.0f32", "red + v".into()),
        ReduceOp::Max => ("f32::NEG_INFINITY", format!("{R}max(red, v)")),
        ReduceOp::Min => ("f32::INFINITY", format!("{R}min(red, v)")),
    };
    line(
        s,
        1,
        &format!("for r in 0..{} {{", dim_rs(rows, &spec.dims)),
    );
    line(s, 2, &format!("let mut red = {init};"));
    line(
        s,
        2,
        &format!("for c in 0..{} {{", dim_rs(cols, &spec.dims)),
    );
    line(
        s,
        3,
        &format!("let idx = r * {} + c;", dim_rs(cols, &spec.dims)),
    );
    line(
        s,
        3,
        &format!("let v = {};", expr_rs(map_in, spec, rows, cols)),
    );
    line(s, 3, &format!("red = {comb};"));
    line(s, 2, "}");
    let ob = &spec.bufs[out_buf];
    let at = match ob.shape {
        Shape::Scalar => "0",
        _ => "r",
    };
    line(s, 2, &format!("{}[{at}] = red;", ob.name));
    if !post.is_empty() {
        emit_post(s, spec, rows, cols, post);
    }
    line(s, 1, "}");
}

fn emit_gemm(
    s: &mut String,
    spec: &KernelSpec,
    sizes: [Dim; 4],
    flags: [bool; 3],
    idx: [usize; 3],
    alpha_param: Option<usize>,
    epilogue: Option<&Expr>,
) {
    let [m, n, k, batch] = sizes;
    let [trans_a, trans_b, accum] = flags;
    let [a_buf, b_buf, c_buf] = idx;
    let (ms, ns, ks) = (
        dim_rs(m, &spec.dims),
        dim_rs(n, &spec.dims),
        dim_rs(k, &spec.dims),
    );
    let (a, b, o) = (
        spec.bufs[a_buf].name,
        spec.bufs[b_buf].name,
        spec.bufs[c_buf].name,
    );
    let a_batched = matches!(spec.bufs[a_buf].shape, Shape::BatchedMat(..));
    let b_batched = matches!(spec.bufs[b_buf].shape, Shape::BatchedMat(..));
    let ai = match (trans_a, a_batched) {
        (true, true) => format!("bi * {ks} * {ms} + l * {ms} + r"),
        (true, false) => format!("l * {ms} + r"),
        (false, true) => format!("bi * {ms} * {ks} + r * {ks} + l"),
        (false, false) => format!("r * {ks} + l"),
    };
    let bj = match (trans_b, b_batched) {
        (true, true) => format!("bi * {ns} * {ks} + c * {ks} + l"),
        (true, false) => format!("c * {ks} + l"),
        (false, true) => format!("bi * {ks} * {ns} + l * {ns} + c"),
        (false, false) => format!("l * {ns} + c"),
    };
    let alpha = alpha_param.map_or(String::from("1.0f32"), |i| {
        String::from(spec.scalars[i].name)
    });
    let base = if accum {
        format!("{o}[idx]")
    } else {
        "0.0f32".into()
    };
    line(
        s,
        1,
        &format!("for bi in 0..{} {{", dim_rs(batch, &spec.dims)),
    );
    line(s, 2, &format!("for r in 0..{ms} {{"));
    line(s, 3, &format!("for c in 0..{ns} {{"));
    line(s, 4, "let mut acc = 0.0f32;");
    line(s, 4, &format!("for l in 0..{ks} {{"));
    line(s, 5, &format!("acc += {a}[{ai}] * {b}[{bj}];"));
    line(s, 4, "}");
    line(s, 4, &format!("let idx = bi * {ms} * {ns} + r * {ns} + c;"));
    line(s, 4, &format!("let acc_v = {base} + {alpha} * acc;"));
    if let Some(ep) = epilogue {
        let ex = expr_rs(ep, spec, m, n);
        line(s, 4, &format!("{o}[idx] = {ex};"));
    } else {
        line(s, 4, &format!("{o}[idx] = acc_v;"));
    }
    line(s, 3, "}");
    line(s, 2, "}");
    line(s, 1, "}");
}

fn emit_csr(
    s: &mut String,
    spec: &KernelSpec,
    sizes: [Dim; 3],
    idx: [usize; 6],
    scale_param: usize,
) {
    let [slots, width, vocab] = sizes;
    let [dst_buf, uniq_buf, src_buf, off_buf, cnt_buf, rows_buf] = idx;
    let nm = |i: usize| spec.bufs[i].name;
    let (w, v) = (dim_rs(width, &spec.dims), dim_rs(vocab, &spec.dims));
    line(
        s,
        1,
        &format!("for s in 0..{} {{", dim_rs(slots, &spec.dims)),
    );
    line(s, 2, &format!("let tok = {}[s] as usize;", nm(uniq_buf)));
    line(s, 2, &format!("let lo = {}[s] as usize;", nm(off_buf)));
    line(s, 2, &format!("let hi = lo + {}[s] as usize;", nm(cnt_buf)));
    line(s, 2, &format!("for r in 0..{w} {{"));
    line(s, 3, "let mut sum = 0.0f32;");
    line(s, 3, "for q in lo..hi {");
    line(
        s,
        4,
        &format!(
            "sum += {}[{}[q] as usize * {w} + r];",
            nm(src_buf),
            nm(rows_buf)
        ),
    );
    line(s, 3, "}");
    let (d, sc) = (nm(dst_buf), spec.scalars[scale_param].name);
    let at = if matches!(spec.bufs[dst_buf].shape, Shape::Mat(r0, _) if r0.same_in(vocab, &spec.dims))
    {
        format!("tok * {w} + r")
    } else {
        format!("r * {v} + tok")
    };
    line(s, 3, &format!("{d}[{at}] += {sc} * sum;"));
    line(s, 2, "}");
    line(s, 1, "}");
}

fn emit_flash(
    s: &mut String,
    spec: &KernelSpec,
    sizes: [Dim; 5],
    mask: super::super::uop::AttnMask,
    idx: [usize; 4],
) {
    let [seq_q, seq_kv, heads, head_dim, canvas0] = sizes;
    let [q_buf, k_buf, v_buf, out_buf] = idx;
    let (sq, sk, d) = (
        dim_rs(seq_q, &spec.dims),
        dim_rs(seq_kv, &spec.dims),
        dim_rs(head_dim, &spec.dims),
    );
    let nm = |i: usize| spec.bufs[i].name;
    let (q, k, v, o) = (nm(q_buf), nm(k_buf), nm(v_buf), nm(out_buf));
    let sc = spec.scalars.first().map_or_else(
        || format!("(1.0f32 / {R}sqrt({d} as f32))"),
        |p| String::from(p.name),
    );
    line(s, 1, &format!("let mut acc = alloc::vec![0.0f32; {d}];"));
    line(
        s,
        1,
        &format!("for h in 0..{} {{", dim_rs(heads, &spec.dims)),
    );
    line(s, 2, &format!("for qi in 0..{sq} {{"));
    line(s, 3, "let mut mx = f32::NEG_INFINITY;");
    line(s, 3, "let mut den = 0.0f32;");
    line(s, 3, "acc.iter_mut().for_each(|a| *a = 0.0);");
    line(s, 3, &format!("for kj in 0..{sk} {{"));
    match mask {
        super::super::uop::AttnMask::None => {}
        super::super::uop::AttnMask::Causal => {
            line(s, 4, &format!("if kj + {sq} > qi + {sk} {{ continue; }}"));
        }
        super::super::uop::AttnMask::Canvas => {
            let c0 = dim_rs(canvas0, &spec.dims);
            line(
                s,
                4,
                &format!(
                    "let qa = qi as isize + {sk} as isize - {sq} as isize; \
                     if qa < 0 || (qa < {c0} as isize && (kj as isize) > qa) \
                     || (qa >= {c0} as isize && kj >= {c0} && (kj as isize) != qa) {{ continue; }}"
                ),
            );
        }
    }
    line(s, 4, "let mut dot = 0.0f32;");
    line(s, 4, &format!("for dd in 0..{d} {{"));
    line(
        s,
        5,
        &format!("dot += {q}[(h * {sq} + qi) * {d} + dd] * {k}[(h * {sk} + kj) * {d} + dd];"),
    );
    line(s, 4, "}");
    line(s, 4, &format!("let s = {sc} * dot;"));
    line(s, 4, &format!("let next = {R}max(mx, s);"));
    line(s, 4, &format!("let corr = {R}exp(mx - next);"));
    line(s, 4, &format!("let w = {R}exp(s - next);"));
    line(s, 4, "den = den * corr + w;");
    line(s, 4, &format!("for dd in 0..{d} {{"));
    line(
        s,
        5,
        &format!("acc[dd] = acc[dd] * corr + w * {v}[(h * {sk} + kj) * {d} + dd];"),
    );
    line(s, 4, "}");
    line(s, 4, "mx = next;");
    line(s, 3, "}");
    line(s, 3, "let inv = if den > 0.0 { 1.0 / den } else { 0.0 };");
    line(s, 3, &format!("for dd in 0..{d} {{"));
    line(
        s,
        4,
        &format!("{o}[(h * {sq} + qi) * {d} + dd] = acc[dd] * inv;"),
    );
    line(s, 3, "}");
    line(s, 2, "}");
    line(s, 1, "}");
}

fn emit_axisred(
    s: &mut String,
    spec: &KernelSpec,
    sizes: [Dim; 3],
    ops: &[ReduceOp],
    map_in: &[Expr],
    out_bufs: &[usize],
) {
    let [outer, reduce, inner] = sizes;
    let (os, rs, is) = (
        dim_rs(outer, &spec.dims),
        dim_rs(reduce, &spec.dims),
        dim_rs(inner, &spec.dims),
    );
    line(s, 1, &format!("for o in 0..{os} {{"));
    line(s, 2, &format!("for j in 0..{is} {{"));
    line(s, 3, &format!("let r = o * {is} + j;"));
    for (k, op) in ops.iter().enumerate() {
        let init = match op {
            ReduceOp::Sum => "0.0f32",
            ReduceOp::Max => "f32::NEG_INFINITY",
            ReduceOp::Min => "f32::INFINITY",
        };
        line(s, 3, &format!("let mut acc_{k} = {init};"));
    }
    line(s, 3, &format!("for c in 0..{rs} {{"));
    line(s, 4, &format!("let idx = (o * {rs} + c) * {is} + j;"));
    for (k, (op, e)) in ops.iter().zip(map_in).enumerate() {
        let ex = expr_rs(e, spec, outer, reduce);
        line(s, 4, &format!("let v_{k} = {ex};"));
        let comb = match op {
            ReduceOp::Sum => format!("acc_{k} + v_{k}"),
            ReduceOp::Max => format!("{R}max(acc_{k}, v_{k})"),
            ReduceOp::Min => format!("{R}min(acc_{k}, v_{k})"),
        };
        line(s, 4, &format!("acc_{k} = {comb};"));
    }
    line(s, 3, "}");
    for (k, dst) in out_bufs.iter().enumerate() {
        let ob = &spec.bufs[*dst];
        let at = match ob.shape {
            Shape::Scalar => "0",
            _ => "r",
        };
        line(s, 3, &format!("{}[{at}] = acc_{k};", ob.name));
    }
    line(s, 2, "}");
    line(s, 1, "}");
}

/// Emits a runtime-shaped `#![no_std]` Rust function over slices.
/// Unsupported patterns return `Err` (execute via `eval_kernel` instead).
pub fn emit_rust(spec: &KernelSpec) -> Result<String, String> {
    spec.validate()?;
    let mut s = String::new();
    line(
        &mut s,
        0,
        "// Generated by `baux::ir::cpu::emit_rust`; needs `use baux_semantics::real::Real;`.",
    );
    line(&mut s, 0, "#[allow(unused_variables, clippy::all)]");
    line(&mut s, 0, &signature(spec));
    match &spec.pattern {
        Pattern::Map { rows, cols, stores } => emit_map(&mut s, spec, *rows, *cols, stores),
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } => emit_rowred(&mut s, spec, (*rows, *cols), *op, map_in, *out_buf, post),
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
        } => emit_gemm(
            &mut s,
            spec,
            [*m, *n, *k, *batch],
            [*trans_a, *trans_b, *accum],
            [*a_buf, *b_buf, *c_buf],
            *alpha_param,
            epilogue.as_ref(),
        ),
        Pattern::CsrAccum {
            slots,
            width,
            vocab,
            dst_buf,
            uniq_buf,
            src_buf,
            off_buf,
            cnt_buf,
            rows_buf,
            scale_param,
        } => emit_csr(
            &mut s,
            spec,
            [*slots, *width, *vocab],
            [*dst_buf, *uniq_buf, *src_buf, *off_buf, *cnt_buf, *rows_buf],
            *scale_param,
        ),
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            mask,
            canvas0,
            q_buf,
            k_buf,
            v_buf,
            out_buf,
        } => emit_flash(
            &mut s,
            spec,
            [*seq_q, *seq_kv, *heads, *head_dim, *canvas0],
            *mask,
            [*q_buf, *k_buf, *v_buf, *out_buf],
        ),
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops,
            map_in,
            out_bufs,
        } => emit_axisred(
            &mut s,
            spec,
            [*outer, *reduce, *inner],
            ops,
            map_in,
            out_bufs,
        ),
        Pattern::RaggedGemm { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::SparseAttnPull { .. }
        | Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::SmallSpd { .. }
        | Pattern::Sink4 { .. }
        | Pattern::MhcUpd { .. } => {
            return Err(format!(
                "{}: emit_rust unsupported for this pattern; execute via eval_kernel oracle",
                spec.name
            ));
        }
    }
    line(&mut s, 0, "}");
    Ok(s)
}
