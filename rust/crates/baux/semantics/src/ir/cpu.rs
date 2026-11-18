//! Exact `#![no_std]` CPU reference evaluator, Rust emitter, and Lean 4
//! `TensorIr` exporter for `KernelSpec`.
//!
//! The evaluator is the semantic oracle for the other backends: sequential
//! `f32` accumulation in a fixed order, math through `Real` (no `std`).
//! `ToF16` is the identity here. Buffers are indexed by spec buffer position:
//! `bufs[i]` holds `F32` buffers, `u32_bufs[i]` holds `U32`/`I32` buffers; the
//! unused entry of each pair is empty.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::real::Real;
use super::uop::{Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, UnOp};

type Env<'a> = &'a [(&'a str, u32)];

struct Cx<'a> {
    env: Env<'a>,
    scalars: &'a [f32],
    rows: Dim,
    cols: Dim,
    inner: Option<Dim>,
    nc: usize,
}

#[derive(Clone, Copy)]
struct Pos {
    idx: usize,
    b: usize,
    r: usize,
    c: usize,
    o: usize,
    j: usize,
}

fn dim(d: Dim, dims: &[&str], env: Env<'_>) -> Result<usize, String> {
    d.resolve_in(dims, env).map(|v| v as usize)
}

/// Shape-directed element index for broadcast loads and stores.
fn slot(shape: Shape, dims: &[&str], cx: &Cx<'_>, pos: Pos) -> Result<usize, String> {
    if let Some(inn) = cx.inner {
        return match shape {
            Shape::Scalar => Ok(0),
            Shape::Vec(d) if d.same_in(cx.cols, dims) => Ok(pos.c),
            Shape::Vec(d) if d.same_in(inn, dims) => Ok(pos.j),
            Shape::Vec(d) if d.same_in(cx.rows, dims) => Ok(pos.o),
            Shape::Vec(_) => Err("vector dim matches none of outer/reduce/inner".into()),
            Shape::Mat(a, b) if a.same_in(cx.rows, dims) && b.same_in(inn, dims) => Ok(pos.r),
            Shape::Mat(..) | Shape::BatchedMat(..) => Ok(pos.idx),
        };
    }
    match shape {
        Shape::Scalar => Ok(0),
        Shape::Vec(d) if d.same_in(cx.cols, dims) => Ok(pos.c),
        Shape::Vec(d) if d.same_in(cx.rows, dims) => Ok(pos.r),
        Shape::Vec(_) => Err("vector dim matches neither rows nor cols".into()),
        Shape::Mat(_, n) => Ok(pos.r * dim(n, dims, cx.env)? + pos.c),
        Shape::BatchedMat(_, m, n) => Ok(pos.b * dim(m, dims, cx.env)? * dim(n, dims, cx.env)?
            + pos.r * dim(n, dims, cx.env)?
            + pos.c),
    }
}

fn load(bufs: &[Vec<f32>], i: usize, at: usize) -> Result<f32, String> {
    bufs[i]
        .get(at)
        .copied()
        .ok_or_else(|| format!("buf {i} index {at} out of bounds"))
}

fn load_any(
    spec: &KernelSpec,
    bufs: &[Vec<f32>],
    u32_bufs: &[Vec<u32>],
    i: usize,
    at: usize,
) -> Result<f32, String> {
    match spec.bufs[i].dtype {
        DType::U32 => u32_bufs[i]
            .get(at)
            .map(|&v| <f32 as Real>::from_word(v))
            .ok_or_else(|| format!("u32 buf {i} index {at} out of bounds")),
        DType::I32 => u32_bufs[i]
            .get(at)
            .map(|&v| (v as i32) as f32)
            .ok_or_else(|| format!("i32 buf {i} index {at} out of bounds")),
        _ => load(bufs, i, at),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_idx(
    e: &Expr,
    spec: &KernelSpec,
    cx: &Cx<'_>,
    bufs: &[Vec<f32>],
    u32_bufs: &[Vec<u32>],
    pos: Pos,
    red: f32,
    acc: f32,
    lets: &mut Vec<(u32, f32)>,
) -> Result<usize, String> {
    match e {
        Expr::Row => Ok(pos.r),
        Expr::Col => Ok(pos.c),
        Expr::Idx => Ok(pos.idx),
        Expr::Dim(d) => Ok(d.resolve_in(&spec.dims, cx.env)? as usize),
        Expr::ConstU32(v) => Ok(*v as usize),
        Expr::BufElem(i) if spec.bufs[*i].dtype == DType::U32 => u32_at(u32_bufs, *i, pos.idx),
        Expr::BufRowCol(i) if spec.bufs[*i].dtype == DType::U32 => u32_at(
            u32_bufs,
            *i,
            slot(spec.bufs[*i].shape, &spec.dims, cx, pos)?,
        ),
        Expr::Load(i, idx) if spec.bufs[*i].dtype == DType::U32 => {
            let at = eval_idx(idx, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            u32_at(u32_bufs, *i, at)
        }
        Expr::Fma(a, b, c) => {
            let av = eval_idx(a, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            let bv = eval_idx(b, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            let cv = eval_idx(c, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            av.checked_mul(bv)
                .and_then(|p| p.checked_add(cv))
                .ok_or_else(|| String::from("load index integer overflow"))
        }
        Expr::Bin(BinOp::Add, a, b) => {
            let av = eval_idx(a, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            let bv = eval_idx(b, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            av.checked_add(bv)
                .ok_or_else(|| String::from("load index add overflow"))
        }
        Expr::Bin(BinOp::Sub, a, b) => {
            let av = eval_idx(a, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            let bv = eval_idx(b, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            av.checked_sub(bv)
                .ok_or_else(|| String::from("load index sub underflow"))
        }
        Expr::Bin(BinOp::Mul, a, b) => {
            let av = eval_idx(a, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            let bv = eval_idx(b, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            av.checked_mul(bv)
                .ok_or_else(|| String::from("load index mul overflow"))
        }
        Expr::Let(id, rhs, body) => {
            let v = eval_scoped(rhs, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            lets.push((*id, v));
            let res = eval_idx(body, spec, cx, bufs, u32_bufs, pos, red, acc, lets);
            lets.pop();
            res
        }
        _ => {
            let raw = eval_scoped(e, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            if !raw.is_finite() || raw < 0.0 {
                return Err(format!("invalid load index {raw}"));
            }
            Ok(raw as u32 as usize)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_expr(
    e: &Expr,
    spec: &KernelSpec,
    cx: &Cx<'_>,
    bufs: &[Vec<f32>],
    u32_bufs: &[Vec<u32>],
    pos: Pos,
    red: f32,
    acc: f32,
) -> Result<f32, String> {
    let mut lets = Vec::new();
    eval_scoped(e, spec, cx, bufs, u32_bufs, pos, red, acc, &mut lets)
}

#[allow(clippy::too_many_arguments)]
fn eval_scoped(
    e: &Expr,
    spec: &KernelSpec,
    cx: &Cx<'_>,
    bufs: &[Vec<f32>],
    u32_bufs: &[Vec<u32>],
    pos: Pos,
    red: f32,
    acc: f32,
    lets: &mut Vec<(u32, f32)>,
) -> Result<f32, String> {
    Ok(match e {
        Expr::BufElem(i) => load_any(spec, bufs, u32_bufs, *i, pos.idx)?,
        Expr::BufRowCol(i) => load_any(
            spec,
            bufs,
            u32_bufs,
            *i,
            slot(spec.bufs[*i].shape, &spec.dims, cx, pos)?,
        )?,
        Expr::Load(i, idx) => {
            let at = eval_idx(idx, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            load_any(spec, bufs, u32_bufs, *i, at)?
        }
        Expr::Param(i) => cx.scalars[*i],
        Expr::Dim(d) => <f32 as Real>::from_word(d.resolve_in(&spec.dims, cx.env)?),
        Expr::RedVal => red,
        Expr::Acc => acc,
        Expr::ConstF32(v) => *v,
        Expr::ConstU32(v) => <f32 as Real>::from_word(*v),
        Expr::Idx => <f32 as Real>::from_idx(pos.idx),
        Expr::Row => <f32 as Real>::from_idx(pos.r),
        Expr::Col => <f32 as Real>::from_idx(pos.c),
        Expr::IsDiag => {
            if pos.r == pos.c {
                1.0
            } else {
                0.0
            }
        }
        Expr::Un(op, x) => {
            let v = eval_scoped(x, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            match op {
                UnOp::Neg => -v,
                UnOp::Abs => Real::abs(v),
                UnOp::Sqrt => Real::sqrt(v),
                UnOp::Rsqrt => 1.0 / Real::sqrt(v),
                UnOp::Exp => Real::exp(v),
                UnOp::Log => Real::ln(v),
                UnOp::Tanh => {
                    let t = Real::exp(-2.0 * Real::abs(v));
                    let y = (1.0 - t) / (1.0 + t);
                    if v < 0.0 { -y } else { y }
                }
                UnOp::ToF32 => v,
                UnOp::ToF16 => {
                    super::super::target::decode_half(super::super::target::encode_half(v))
                }
            }
        }
        Expr::Bin(op, a, b) => {
            let x = eval_scoped(a, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            let y = eval_scoped(b, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => x / y,
                BinOp::Max => Real::max(x, y),
                BinOp::Min => Real::min(x, y),
            }
        }
        Expr::Fma(a, b, d) => {
            let va = eval_scoped(a, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            let vb = eval_scoped(b, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            let vd = eval_scoped(d, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            Real::mul_add(va, vb, vd)
        }
        Expr::Select(k, t, f) => {
            if eval_scoped(k, spec, cx, bufs, u32_bufs, pos, red, acc, lets)? > 0.0 {
                eval_scoped(t, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?
            } else {
                eval_scoped(f, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?
            }
        }
        Expr::Let(id, rhs, body) => {
            let v = eval_scoped(rhs, spec, cx, bufs, u32_bufs, pos, red, acc, lets)?;
            lets.push((*id, v));
            let res = eval_scoped(body, spec, cx, bufs, u32_bufs, pos, red, acc, lets);
            lets.pop();
            res?
        }
        Expr::Var(id) => lets
            .iter()
            .rev()
            .find(|(k, _)| *k == *id)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("unbound Expr::Var({id})"))?,
    })
}

fn store(bufs: &mut [Vec<f32>], i: usize, at: usize, v: f32) -> Result<(), String> {
    match bufs[i].get_mut(at) {
        Some(slot) => {
            *slot = v;
            Ok(())
        }
        None => Err(format!("buf {i} store index {at} out of bounds")),
    }
}

fn u32_at(bufs: &[Vec<u32>], i: usize, at: usize) -> Result<usize, String> {
    bufs[i]
        .get(at)
        .map(|v| *v as usize)
        .ok_or_else(|| format!("u32 buf {i} index {at} out of bounds"))
}

fn check_bufs(
    spec: &KernelSpec,
    env: Env<'_>,
    scalars: &[f32],
    bufs: &[Vec<f32>],
    u32_bufs: &[Vec<u32>],
) -> Result<(), String> {
    if bufs.len() != spec.bufs.len() || u32_bufs.len() != spec.bufs.len() {
        return Err(format!(
            "{}: expected {} buffer slots",
            spec.name,
            spec.bufs.len()
        ));
    }
    if scalars.len() < spec.scalars.len() {
        return Err(format!(
            "{}: expected {} scalars",
            spec.name,
            spec.scalars.len()
        ));
    }
    for (i, b) in spec.bufs.iter().enumerate() {
        let want = b.shape.elems_in(&spec.dims, env)?;
        let have = match b.dtype {
            DType::U32 | DType::I32 => u32_bufs[i].len(),
            _ => bufs[i].len(),
        };
        if have < want {
            return Err(format!(
                "{}: buf '{}' has {have} < {want} elems",
                spec.name, b.name
            ));
        }
    }
    Ok(())
}

/// Evaluates `spec` on concrete dims, scalars, and buffers.
pub fn eval_kernel(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    scalars: &[f32],
    bufs: &mut [Vec<f32>],
    u32_bufs: &[Vec<u32>],
) -> Result<(), String> {
    spec.validate()?;
    check_bufs(spec, env, scalars, bufs, u32_bufs)?;
    match &spec.pattern {
        Pattern::Map { rows, cols, stores } => {
            let cx = Cx {
                env,
                scalars,
                rows: *rows,
                cols: *cols,
                inner: None,
                nc: dim(*cols, &spec.dims, env)?,
            };
            let nr = dim(*rows, &spec.dims, env)?;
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
                    for (dst, e) in stores {
                        let v = eval_expr(e, spec, &cx, bufs, u32_bufs, pos, 0.0, 0.0)?;
                        pend.push((*dst, slot(spec.bufs[*dst].shape, &spec.dims, &cx, pos)?, v));
                    }
                    for &(dst, at, v) in &pend {
                        store(bufs, dst, at, v)?;
                    }
                }
            }
            Ok(())
        }
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } => {
            let cx = Cx {
                env,
                scalars,
                rows: *rows,
                cols: *cols,
                inner: None,
                nc: dim(*cols, &spec.dims, env)?,
            };
            let nr = dim(*rows, &spec.dims, env)?;
            for r in 0..nr {
                let mut red = match op {
                    ReduceOp::Sum => 0.0,
                    ReduceOp::Max => f32::NEG_INFINITY,
                    ReduceOp::Min => f32::INFINITY,
                };
                for c in 0..cx.nc {
                    let pos = Pos {
                        idx: r * cx.nc + c,
                        b: 0,
                        r,
                        c,
                        o: r,
                        j: c,
                    };
                    let v = eval_expr(map_in, spec, &cx, bufs, u32_bufs, pos, 0.0, 0.0)?;
                    red = match op {
                        ReduceOp::Sum => red + v,
                        ReduceOp::Max => Real::max(red, v),
                        ReduceOp::Min => Real::min(red, v),
                    };
                }
                let at = match spec.bufs[*out_buf].shape {
                    Shape::Scalar => 0,
                    _ => r,
                };
                store(bufs, *out_buf, at, red)?;
                let is_col = |shape: Shape| match shape {
                    Shape::Mat(..) | Shape::BatchedMat(..) => true,
                    Shape::Vec(d) => d.same_in(*cols, &spec.dims) && !d.same_in(*rows, &spec.dims),
                    Shape::Scalar => false,
                };
                let row_pos = Pos {
                    idx: r,
                    b: 0,
                    r,
                    c: r,
                    o: r,
                    j: 0,
                };
                let mut row_pend: Vec<(usize, usize, f32)> = Vec::new();
                for &(dst, ref e) in post {
                    if !is_col(spec.bufs[dst].shape) {
                        let v = eval_expr(e, spec, &cx, bufs, u32_bufs, row_pos, red, 0.0)?;
                        let at = match spec.bufs[dst].shape {
                            Shape::Scalar => 0,
                            _ => r,
                        };
                        row_pend.push((dst, at, v));
                    }
                }
                for (dst, at, v) in row_pend {
                    store(bufs, dst, at, v)?;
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
                    for &(dst, ref e) in post {
                        if is_col(spec.bufs[dst].shape) {
                            let v = eval_expr(e, spec, &cx, bufs, u32_bufs, pos, red, 0.0)?;
                            col_pend.push((
                                dst,
                                slot(spec.bufs[dst].shape, &spec.dims, &cx, pos)?,
                                v,
                            ));
                        }
                    }
                    for &(dst, at, v) in &col_pend {
                        store(bufs, dst, at, v)?;
                    }
                }
            }
            Ok(())
        }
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
        } => {
            let (mv, nv, kv, nb) = (
                dim(*m, &spec.dims, env)?,
                dim(*n, &spec.dims, env)?,
                dim(*k, &spec.dims, env)?,
                dim(*batch, &spec.dims, env)?,
            );
            let alpha = alpha_param.map_or(1.0, |i| scalars[i]);
            let cx = Cx {
                env,
                scalars,
                rows: *m,
                cols: *n,
                inner: None,
                nc: nv,
            };
            let mut out = bufs[*c_buf].clone();
            let (a, b) = (&bufs[*a_buf], &bufs[*b_buf]);
            if spec.name.starts_with("bgemm_sk_") {
                let n_blk = kv.div_ceil(64);
                for bi in 0..nb {
                    let k0 = (((bi * n_blk) / nb) << 6).min(kv);
                    let k1 = ((((bi + 1) * n_blk) / nb) << 6).min(kv);
                    for i in 0..mv {
                        for j in 0..nv {
                            let mut acc = 0.0f32;
                            for l in k0..k1 {
                                acc += a[i * kv + l] * b[j * kv + l];
                            }
                            out[bi * mv * nv + i * nv + j] = acc;
                        }
                    }
                }
                bufs[*c_buf] = out;
                return Ok(());
            }
            let a_batched = matches!(spec.bufs[*a_buf].shape, Shape::BatchedMat(..));
            let b_batched = matches!(spec.bufs[*b_buf].shape, Shape::BatchedMat(..));
            for bi in 0..nb {
                let abi = if a_batched { bi } else { 0 };
                let bbi = if b_batched { bi } else { 0 };
                for i in 0..mv {
                    for j in 0..nv {
                        let mut acc = 0.0f32;
                        for l in 0..kv {
                            let ai = if *trans_a {
                                abi * kv * mv + l * mv + i
                            } else {
                                abi * mv * kv + i * kv + l
                            };
                            let bj = if *trans_b {
                                bbi * nv * kv + j * kv + l
                            } else {
                                bbi * kv * nv + l * nv + j
                            };
                            acc += a[ai] * b[bj];
                        }
                        let ci = bi * mv * nv + i * nv + j;
                        let base = if *accum { out[ci] } else { 0.0 };
                        let acc_v = base + alpha * acc;
                        out[ci] = if let Some(ep) = epilogue {
                            let pos = Pos {
                                idx: ci,
                                b: bi,
                                r: i,
                                c: j,
                                o: i,
                                j,
                            };
                            eval_expr(ep, spec, &cx, bufs, u32_bufs, pos, 0.0, acc_v)?
                        } else {
                            acc_v
                        };
                    }
                }
            }
            bufs[*c_buf] = out;
            Ok(())
        }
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
        } => {
            let (ns, w, v) = (
                dim(*slots, &spec.dims, env)?,
                dim(*width, &spec.dims, env)?,
                dim(*vocab, &spec.dims, env)?,
            );
            let scale = scalars[*scale_param];
            let mut dst = core::mem::take(&mut bufs[*dst_buf]);
            let src = &bufs[*src_buf];
            let res = (|| {
                for s in 0..ns {
                    let tok = u32_at(u32_bufs, *uniq_buf, s)?;
                    if tok >= v {
                        return Err(format!("token {tok} >= vocab {v}"));
                    }
                    let off = u32_at(u32_bufs, *off_buf, s)?;
                    let cnt = u32_at(u32_bufs, *cnt_buf, s)?;
                    for r in 0..w {
                        let mut sum = 0.0f32;
                        for q in off..off + cnt {
                            let row = u32_at(u32_bufs, *rows_buf, q)?;
                            sum += src
                                .get(row * w + r)
                                .copied()
                                .ok_or_else(|| format!("src row {row} out of bounds"))?;
                        }
                        dst[r * v + tok] += scale * sum;
                    }
                }
                Ok(())
            })();
            bufs[*dst_buf] = dst;
            res
        }
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            causal,
            q_buf,
            k_buf,
            v_buf,
            out_buf,
        } => {
            let (sq, sk) = (
                dim(*seq_q, &spec.dims, env)?,
                dim(*seq_kv, &spec.dims, env)?,
            );
            let (nh, d) = (
                dim(*heads, &spec.dims, env)?,
                dim(*head_dim, &spec.dims, env)?,
            );
            let scale = scalars
                .first()
                .copied()
                .unwrap_or_else(|| 1.0 / <f32 as Real>::sqrt(<f32 as Real>::from_idx(d)));
            let mut out = core::mem::take(&mut bufs[*out_buf]);
            let mut lse = if bufs.len() > 4 {
                core::mem::take(&mut bufs[4])
            } else {
                Vec::new()
            };
            let (q, k, v) = (&bufs[*q_buf], &bufs[*k_buf], &bufs[*v_buf]);
            let mut acc = alloc::vec![0.0f32; d];
            for h in 0..nh {
                for qi in 0..sq {
                    let qrow = &q[(h * sq + qi) * d..][..d];
                    let mut mx = f32::NEG_INFINITY;
                    let mut den = 0.0f32;
                    acc.iter_mut().for_each(|a| *a = 0.0);
                    for kj in 0..sk {
                        if *causal && kj + sq > qi + sk {
                            continue;
                        }
                        let krow = &k[(h * sk + kj) * d..][..d];
                        let mut dot = 0.0f32;
                        for dd in 0..d {
                            dot += qrow[dd] * krow[dd];
                        }
                        let s = scale * dot;
                        let next = Real::max(mx, s);
                        let corr = Real::exp(mx - next);
                        let w = Real::exp(s - next);
                        den = den * corr + w;
                        let vrow = &v[(h * sk + kj) * d..][..d];
                        for dd in 0..d {
                            acc[dd] = acc[dd] * corr + w * vrow[dd];
                        }
                        mx = next;
                    }
                    let inv = if den > 0.0 { 1.0 / den } else { 0.0 };
                    for dd in 0..d {
                        out[(h * sq + qi) * d + dd] = acc[dd] * inv;
                    }
                    if !lse.is_empty() {
                        lse[h * sq + qi] = if den > 0.0 {
                            (mx + Real::ln(den)) * core::f32::consts::LOG2_E
                        } else {
                            1.0e30
                        };
                    }
                }
            }
            bufs[*out_buf] = out;
            if !lse.is_empty() {
                bufs[4] = lse;
            }
            Ok(())
        }
        Pattern::RaggedGemm {
            experts,
            n,
            k,
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            off_buf,
            tok_buf,
            alpha_param,
            ..
        } => {
            let (ne, nv, kv) = (
                dim(*experts, &spec.dims, env)?,
                dim(*n, &spec.dims, env)?,
                dim(*k, &spec.dims, env)?,
            );
            let alpha = alpha_param.map_or(1.0, |i| scalars[i]);
            let mut out = core::mem::take(&mut bufs[*c_buf]);
            let (a, b) = (&bufs[*a_buf], &bufs[*b_buf]);
            for e in 0..ne {
                let start = u32_at(u32_bufs, *off_buf, e)?;
                let end = u32_at(u32_bufs, *off_buf, e + 1)?;
                for p in start..end {
                    let row = u32_at(u32_bufs, *tok_buf, p)?;
                    for j in 0..nv {
                        let mut acc = 0.0f32;
                        for l in 0..kv {
                            let av = a[row * kv + l];
                            let bi = if *trans_b {
                                (e * nv + j) * kv + l
                            } else {
                                (e * kv + l) * nv + j
                            };
                            acc += av * b[bi];
                        }
                        let ci = p * nv + j;
                        let base = if *accum { out[ci] } else { 0.0 };
                        out[ci] = base + alpha * acc;
                    }
                }
            }
            bufs[*c_buf] = out;
            Ok(())
        }
        Pattern::BlockSparseAttn {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            causal,
            q_buf,
            k_buf,
            v_buf,
            sel_buf,
            cnt_buf,
            out_buf,
            scale_param,
        } => {
            let (sq, sk) = (
                dim(*seq_q, &spec.dims, env)?,
                dim(*seq_kv, &spec.dims, env)?,
            );
            let (nh, nkvh, d) = (
                dim(*heads, &spec.dims, env)?,
                dim(*kv_heads, &spec.dims, env)?.max(1),
                dim(*head_dim, &spec.dims, env)?,
            );
            let bs = dim(*block_size, &spec.dims, env)?.max(1);
            let sk_sel = dim(*sel_k, &spec.dims, env)?;
            let scale = scale_param.map_or_else(
                || 1.0 / <f32 as Real>::sqrt(<f32 as Real>::from_idx(d)),
                |i| scalars[i],
            );
            let mut out = core::mem::take(&mut bufs[*out_buf]);
            let mut lse = if bufs.len() > 6 {
                core::mem::take(&mut bufs[6])
            } else {
                Vec::new()
            };
            let (q, k, v) = (&bufs[*q_buf], &bufs[*k_buf], &bufs[*v_buf]);
            let mut acc = alloc::vec![0.0f32; d];
            for h in 0..nh {
                let kvh = (h * nkvh) / nh.max(1);
                for qi in 0..sq {
                    let q_blk = qi / bs;
                    let cnt = u32_at(u32_bufs, *cnt_buf, q_blk)?.min(sk_sel);
                    let qrow = &q[(h * sq + qi) * d..][..d];
                    let mut mx = f32::NEG_INFINITY;
                    let mut den = 0.0f32;
                    acc.iter_mut().for_each(|a| *a = 0.0);
                    for s_idx in 0..cnt {
                        let blk = u32_at(u32_bufs, *sel_buf, q_blk * sk_sel + s_idx)?;
                        let j_start = blk * bs;
                        let j_end = (j_start + bs).min(sk);
                        if *causal && j_start + sq > qi + sk {
                            continue;
                        }
                        for kj in j_start..j_end {
                            if *causal && kj + sq > qi + sk {
                                break;
                            }
                            let krow = &k[(kvh * sk + kj) * d..][..d];
                            let mut dot = 0.0f32;
                            for dd in 0..d {
                                dot += qrow[dd] * krow[dd];
                            }
                            let score = scale * dot;
                            let next = Real::max(mx, score);
                            let corr = Real::exp(mx - next);
                            let w = Real::exp(score - next);
                            den = den * corr + w;
                            let vrow = &v[(kvh * sk + kj) * d..][..d];
                            for dd in 0..d {
                                acc[dd] = acc[dd] * corr + w * vrow[dd];
                            }
                            mx = next;
                        }
                    }
                    let inv = if den > 0.0 { 1.0 / den } else { 0.0 };
                    for dd in 0..d {
                        out[(h * sq + qi) * d + dd] = acc[dd] * inv;
                    }
                    if !lse.is_empty() {
                        lse[h * sq + qi] = if den > 0.0 {
                            (mx + Real::ln(den)) * core::f32::consts::LOG2_E
                        } else {
                            1.0e30
                        };
                    }
                }
            }
            bufs[*out_buf] = out;
            if !lse.is_empty() {
                bufs[6] = lse;
            }
            Ok(())
        }
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops,
            map_in,
            out_bufs,
        } => {
            let (no, nr, ni) = (
                dim(*outer, &spec.dims, env)?,
                dim(*reduce, &spec.dims, env)?,
                dim(*inner, &spec.dims, env)?,
            );
            let cx = Cx {
                env,
                scalars,
                rows: *outer,
                cols: *reduce,
                inner: Some(*inner),
                nc: nr,
            };
            let k_cnt = ops.len();
            let mut pend = alloc::vec![0.0f32; k_cnt];
            for o in 0..no {
                for j in 0..ni {
                    let oi = o * ni + j;
                    for (k, op) in ops.iter().enumerate() {
                        pend[k] = match op {
                            ReduceOp::Sum => 0.0,
                            ReduceOp::Max => f32::NEG_INFINITY,
                            ReduceOp::Min => f32::INFINITY,
                        };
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
                        for k in 0..k_cnt {
                            let v =
                                eval_expr(&map_in[k], spec, &cx, bufs, u32_bufs, pos, 0.0, 0.0)?;
                            pend[k] = match ops[k] {
                                ReduceOp::Sum => pend[k] + v,
                                ReduceOp::Max => Real::max(pend[k], v),
                                ReduceOp::Min => Real::min(pend[k], v),
                            };
                        }
                    }
                    for k in 0..k_cnt {
                        let dst = out_bufs[k];
                        let at = match spec.bufs[dst].shape {
                            Shape::Scalar => 0,
                            _ => oi,
                        };
                        store(bufs, dst, at, pend[k])?;
                    }
                }
            }
            Ok(())
        }
        Pattern::SegmentReduce {
            segments,
            lane,
            op,
            map_in,
            off_buf,
            out_buf,
        } => {
            let ns = dim(*segments, &spec.dims, env)?;
            let nl = dim(*lane, &spec.dims, env)?;
            let off = &u32_bufs[*off_buf];
            if off.len() < ns + 1 {
                return Err(format!(
                    "{}: off_buf len {} < segments + 1 ({})",
                    spec.name,
                    off.len(),
                    ns + 1
                ));
            }
            let cx = Cx {
                env,
                scalars,
                rows: *segments,
                cols: *lane,
                inner: None,
                nc: nl,
            };
            // Snapshot: fold every segment against pre-state buffers, then
            // store all outputs (out_buf may alias an input flat buffer).
            let mut results = alloc::vec![0.0f32; ns];
            for s in 0..ns {
                let lo = off[s] as usize;
                let hi = off[s + 1] as usize;
                if hi < lo {
                    return Err(format!("{}: segment {s} bounds {lo} > {hi}", spec.name));
                }
                let mut acc = match op {
                    ReduceOp::Sum => 0.0,
                    ReduceOp::Max => f32::NEG_INFINITY,
                    ReduceOp::Min => f32::INFINITY,
                };
                for k in 0..(hi - lo) {
                    let pos = Pos {
                        idx: lo + k,
                        b: 0,
                        r: s,
                        c: k,
                        o: s,
                        j: k,
                    };
                    let v = eval_expr(map_in, spec, &cx, bufs, u32_bufs, pos, 0.0, 0.0)?;
                    acc = match op {
                        ReduceOp::Sum => acc + v,
                        ReduceOp::Max => Real::max(acc, v),
                        ReduceOp::Min => Real::min(acc, v),
                    };
                }
                results[s] = acc;
            }
            for s in 0..ns {
                store(bufs, *out_buf, s, results[s])?;
            }
            Ok(())
        }
        Pattern::Scan {
            rows,
            steps,
            lane,
            a_buf,
            b_buf,
            h_buf,
            out_buf,
        } => {
            let (nr, nt, nl) = (
                dim(*rows, &spec.dims, env)?,
                dim(*steps, &spec.dims, env)?,
                dim(*lane, &spec.dims, env)?,
            );
            // Snapshot: fold every sequence against pre-state inputs into
            // a scratch copy, then store (validate() also forbids out
            // aliasing a/b/h; the copy keeps eval total regardless).
            let mut results = bufs[*out_buf].clone();
            for r in 0..nr {
                let mut h = alloc::vec![0.0f32; nl];
                for l in 0..nl {
                    h[l] = bufs[*h_buf][r * nl + l];
                }
                for t in 0..nt {
                    let base = (r * nt + t) * nl;
                    for l in 0..nl {
                        h[l] = bufs[*a_buf][base + l] * h[l] + bufs[*b_buf][base + l];
                        results[base + l] = h[l];
                    }
                }
            }
            bufs[*out_buf].copy_from_slice(&results);
            Ok(())
        }
        Pattern::SparseAttnPull {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            causal,
            q_buf,
            k_buf,
            v_buf,
            do_buf,
            sel_buf,
            cnt_buf,
            dq_buf,
            dk_buf,
            dv_buf,
            scale_param,
        } => {
            let (sq, sk) = (
                dim(*seq_q, &spec.dims, env)?,
                dim(*seq_kv, &spec.dims, env)?,
            );
            let (nh, nkvh, d) = (
                dim(*heads, &spec.dims, env)?,
                dim(*kv_heads, &spec.dims, env)?.max(1),
                dim(*head_dim, &spec.dims, env)?,
            );
            let bs = dim(*block_size, &spec.dims, env)?.max(1);
            let sk_sel = dim(*sel_k, &spec.dims, env)?;
            let scale = scale_param.map_or_else(
                || 1.0 / <f32 as Real>::sqrt(<f32 as Real>::from_idx(d)),
                |i| scalars[i],
            );
            let mut dq = alloc::vec![0.0f32; bufs[*dq_buf].len()];
            let mut dk = alloc::vec![0.0f32; bufs[*dk_buf].len()];
            let mut dv = alloc::vec![0.0f32; bufs[*dv_buf].len()];
            let (q, k, v, d_out) = (&bufs[*q_buf], &bufs[*k_buf], &bufs[*v_buf], &bufs[*do_buf]);
            if *sel_buf == *cnt_buf && bufs.len() >= 10 {
                let (lse, d_dot) = (&bufs[8], &bufs[9]);
                for h in 0..nh {
                    let kvh = (h * nkvh) / nh.max(1);
                    for qi in 0..sq {
                        let lse_nat = lse[h * sq + qi] * core::f32::consts::LN_2;
                        let d_i = d_dot[h * sq + qi];
                        let qrow = &q[(h * sq + qi) * d..][..d];
                        let dorow = &d_out[(h * sq + qi) * d..][..d];
                        let dq_off = (h * sq + qi) * d;
                        for kj in 0..sk {
                            if *causal && kj + sq > qi + sk {
                                break;
                            }
                            let kv_off = (kvh * sk + kj) * d;
                            let (krow, vrow) = (&k[kv_off..][..d], &v[kv_off..][..d]);
                            let (mut dot, mut dp) = (0.0f32, 0.0f32);
                            for dd in 0..d {
                                dot += qrow[dd] * krow[dd];
                                dp += dorow[dd] * vrow[dd];
                            }
                            let p = Real::exp(scale * dot - lse_nat);
                            let ds = scale * p * (dp - d_i);
                            for dd in 0..d {
                                dq[dq_off + dd] += ds * krow[dd];
                                dk[kv_off + dd] += ds * qrow[dd];
                                dv[kv_off + dd] += p * dorow[dd];
                            }
                        }
                    }
                }
                bufs[*dq_buf] = dq;
                bufs[*dk_buf] = dk;
                bufs[*dv_buf] = dv;
                return Ok(());
            }
            if *sel_buf != *cnt_buf && bufs.len() >= 11 {
                let (lse, d_dot) = (&bufs[9], &bufs[10]);
                let split_h = match spec.bufs[*dk_buf].shape {
                    Shape::BatchedMat(d0, _, _) => {
                        d0.same_in(*heads, &spec.dims) && !heads.same_in(*kv_heads, &spec.dims)
                    }
                    _ => false,
                };
                for h in 0..nh {
                    let kvh = (h * nkvh) / nh.max(1);
                    for qi in 0..sq {
                        let q_blk = qi / bs;
                        let cnt = u32_at(u32_bufs, *cnt_buf, q_blk)?.min(sk_sel);
                        let lse_nat = lse[h * sq + qi] * core::f32::consts::LN_2;
                        let d_i = d_dot[h * sq + qi];
                        let qrow = &q[(h * sq + qi) * d..][..d];
                        let dorow = &d_out[(h * sq + qi) * d..][..d];
                        let dq_off = (h * sq + qi) * d;
                        for s_idx in 0..cnt {
                            let blk = u32_at(u32_bufs, *sel_buf, q_blk * sk_sel + s_idx)?;
                            let j_start = blk * bs;
                            let j_end = (j_start + bs).min(sk);
                            if *causal && j_start + sq > qi + sk {
                                continue;
                            }
                            for kj in j_start..j_end {
                                if *causal && kj + sq > qi + sk {
                                    break;
                                }
                                let kv_off = (kvh * sk + kj) * d;
                                let dst_off = if split_h { (h * sk + kj) * d } else { kv_off };
                                let (krow, vrow) = (&k[kv_off..][..d], &v[kv_off..][..d]);
                                let (mut dot, mut dp) = (0.0f32, 0.0f32);
                                for dd in 0..d {
                                    dot += qrow[dd] * krow[dd];
                                    dp += dorow[dd] * vrow[dd];
                                }
                                let p = Real::exp(scale * dot - lse_nat);
                                let ds = scale * p * (dp - d_i);
                                for dd in 0..d {
                                    dq[dq_off + dd] += ds * krow[dd];
                                    dk[dst_off + dd] += ds * qrow[dd];
                                    dv[dst_off + dd] += p * dorow[dd];
                                }
                            }
                        }
                    }
                }
                bufs[*dq_buf] = dq;
                bufs[*dk_buf] = dk;
                bufs[*dv_buf] = dv;
                return Ok(());
            }
            let mut entries: Vec<(usize, f32, f32)> = Vec::new();
            for h in 0..nh {
                let kvh = (h * nkvh) / nh.max(1);
                for qi in 0..sq {
                    let q_blk = qi / bs;
                    let cnt = u32_at(u32_bufs, *cnt_buf, q_blk)?.min(sk_sel);
                    let qrow = &q[(h * sq + qi) * d..][..d];
                    let dorow = &d_out[(h * sq + qi) * d..][..d];
                    entries.clear();
                    let mut mx = f32::NEG_INFINITY;
                    for s_idx in 0..cnt {
                        let blk = u32_at(u32_bufs, *sel_buf, q_blk * sk_sel + s_idx)?;
                        let j_start = blk * bs;
                        let j_end = (j_start + bs).min(sk);
                        if *causal && j_start + sq > qi + sk {
                            continue;
                        }
                        for kj in j_start..j_end {
                            if *causal && kj + sq > qi + sk {
                                break;
                            }
                            let krow = &k[(kvh * sk + kj) * d..][..d];
                            let vrow = &v[(kvh * sk + kj) * d..][..d];
                            let mut dot = 0.0f32;
                            let mut dp = 0.0f32;
                            for dd in 0..d {
                                dot += qrow[dd] * krow[dd];
                                dp += dorow[dd] * vrow[dd];
                            }
                            let score = scale * dot;
                            mx = Real::max(mx, score);
                            entries.push((kj, score, dp));
                        }
                    }
                    let mut den = 0.0f32;
                    let mut d_num = 0.0f32;
                    for &(_, score, dp) in &entries {
                        let w = Real::exp(score - mx);
                        den += w;
                        d_num += w * dp;
                    }
                    if den > 0.0 {
                        let inv = 1.0 / den;
                        let d_i = d_num * inv;
                        let dq_off = (h * sq + qi) * d;
                        for &(kj, score, dp) in &entries {
                            let p = Real::exp(score - mx) * inv;
                            let ds = scale * p * (dp - d_i);
                            let krow = &k[(kvh * sk + kj) * d..][..d];
                            let kv_off = (kvh * sk + kj) * d;
                            for dd in 0..d {
                                dq[dq_off + dd] += ds * krow[dd];
                                dk[kv_off + dd] += ds * qrow[dd];
                                dv[kv_off + dd] += p * dorow[dd];
                            }
                        }
                    }
                }
            }
            bufs[*dq_buf] = dq;
            bufs[*dk_buf] = dk;
            bufs[*dv_buf] = dv;
            Ok(())
        }
        Pattern::SmallSpd {
            batch,
            dim: dim_sym,
            steps: steps_sym,
            g_buf,
            q_buf,
            inv_buf,
            ridge_param,
            tol_param,
        } => {
            let nb = dim(*batch, &spec.dims, env)?;
            let d = dim(*dim_sym, &spec.dims, env)?;
            let steps = dim(*steps_sym, &spec.dims, env)?;
            let ridge = scalars[*ridge_param];
            let tol = scalars[*tol_param];
            let dd = d * d;
            let mut q_all = alloc::vec![0.0f32; nb * dd];
            let mut inv_all = alloc::vec![0.0f32; nb * dd];
            let g_src = &bufs[*g_buf];
            for b in 0..nb {
                let off = b * dd;
                let mut s = alloc::vec![0.0f32; dd];
                let (mut tr, mut inf_g, mut sq_g) = (0.0f32, 0.0f32, 0.0f32);
                for i in 0..d {
                    let mut rl1 = 0.0f32;
                    for j in 0..d {
                        let v = 0.5 * (g_src[off + i * d + j] + g_src[off + j * d + i]);
                        let v = if v.is_finite() {
                            v
                        } else if i == j {
                            1.0
                        } else {
                            0.0
                        };
                        s[i * d + j] = v;
                        rl1 += <f32 as Real>::abs(v);
                        sq_g += v * v;
                        if i == j && v > 0.0 {
                            tr += v;
                        }
                    }
                    if rl1 > inf_g {
                        inf_g = rl1;
                    }
                }
                let df = <f32 as Real>::from_idx(d.max(1));
                let scale = if inf_g > 1.0e-24 { inf_g } else { 1.0 };
                let inv_s = 1.0 / scale;
                let rsqrt_s = 1.0 / <f32 as Real>::sqrt(scale);
                let tr_s = tr * inv_s;
                let inf_s = inf_g * inv_s;
                let sq_s = sq_g * inv_s * inv_s;
                let tau = (ridge * (tr_s / df)).max(1.0e-9);
                let u_inf = inf_s + tau;
                let u_frob =
                    <f32 as Real>::sqrt((sq_s + 2.0 * tau * tr_s + df * tau * tau).max(0.0));
                let u0 = u_inf.min(u_frob).max(1.0e-12);
                let q0 = 1.0 / <f32 as Real>::sqrt(u0);
                for v in &mut s {
                    *v *= inv_s;
                }
                let mut q = alloc::vec![0.0f32; dd];
                for i in 0..d {
                    s[i * d + i] += tau;
                    q[i * d + i] = q0;
                }
                let mut t = alloc::vec![0.0f32; dd];
                let mut a = alloc::vec![0.0f32; dd];
                let mut m = alloc::vec![0.0f32; dd];
                for _ in 0..steps {
                    for i in 0..d {
                        for j in 0..d {
                            let mut acc = 0.0f32;
                            for k in 0..d {
                                acc += q[i * d + k] * s[k * d + j];
                            }
                            t[i * d + j] = acc;
                        }
                    }
                    for i in 0..d {
                        for j in 0..d {
                            let mut acc = 0.0f32;
                            for k in 0..d {
                                acc += t[i * d + k] * q[j * d + k];
                            }
                            a[i * d + j] = acc;
                        }
                    }
                    let (mut a_inf, mut a_sq, mut e_sq) = (0.0f32, 0.0f32, 0.0f32);
                    for i in 0..d {
                        let mut rl1 = 0.0f32;
                        for j in 0..d {
                            let sv = 0.5 * (a[i * d + j] + a[j * d + i]);
                            t[i * d + j] = sv;
                            rl1 += <f32 as Real>::abs(sv);
                            a_sq += sv * sv;
                            let ev = sv - if i == j { 1.0 } else { 0.0 };
                            e_sq += ev * ev;
                        }
                        if rl1 > a_inf {
                            a_inf = rl1;
                        }
                    }
                    let ef = <f32 as Real>::sqrt(e_sq.max(0.0));
                    let rms = ef / <f32 as Real>::sqrt(df);
                    if tol > 0.0 && rms <= tol {
                        break;
                    }
                    let ub = a_inf.min(<f32 as Real>::sqrt(a_sq.max(0.0)).min(1.0 + ef));
                    let eta = if a_inf.is_finite() && a_sq.is_finite() && e_sq.is_finite() {
                        0.5 / ub.max(1.0)
                    } else {
                        0.0
                    };
                    for i in 0..d {
                        for j in 0..d {
                            let eye = if i == j { 1.0 } else { 0.0 };
                            m[i * d + j] = eye - eta * (t[i * d + j] - eye);
                        }
                    }
                    for i in 0..d {
                        for j in 0..d {
                            let mut acc = 0.0f32;
                            for k in 0..d {
                                acc += m[i * d + k] * q[k * d + j];
                            }
                            t[i * d + j] = acc;
                        }
                    }
                    q.copy_from_slice(&t);
                }
                for i in 0..d {
                    for j in 0..d {
                        let mut acc = 0.0f32;
                        for k in 0..d {
                            acc += q[k * d + i] * q[k * d + j];
                        }
                        q_all[off + i * d + j] = q[i * d + j] * rsqrt_s;
                        inv_all[off + i * d + j] = acc * inv_s;
                    }
                }
            }
            bufs[*q_buf] = q_all;
            bufs[*inv_buf] = inv_all;
            Ok(())
        }
        Pattern::TopK {
            rows,
            cols,
            k,
            largest,
            in_buf,
            val_buf,
            idx_buf,
        } => {
            let nr = dim(*rows, &spec.dims, env)?;
            let nc = dim(*cols, &spec.dims, env)?;
            let kk = dim(*k, &spec.dims, env)?;
            if kk > nc {
                return Err(format!("topk: k ({kk}) > cols ({nc})"));
            }
            if bufs[*in_buf].len() < nr * nc
                || bufs[*val_buf].len() < nr * kk
                || bufs[*idx_buf].len() < nr * kk
            {
                return Err(format!("{}: topk buffer too small", spec.name));
            }
            // Stable selection (JAX `lax.top_k` semantics): ties prefer the
            // smaller column index. NaN only wins as the first unused
            // candidate.
            let mut used = alloc::vec![false; nc];
            for r in 0..nr {
                used.fill(false);
                let row: Vec<f32> = bufs[*in_buf][r * nc..(r + 1) * nc].to_vec();
                for rank in 0..kk {
                    let mut best_idx = usize::MAX;
                    let mut best_val = 0.0f32;
                    for c in 0..nc {
                        if used[c] {
                            continue;
                        }
                        let v = row[c];
                        let better = best_idx == usize::MAX
                            || if *largest {
                                v > best_val || (v == best_val && c < best_idx)
                            } else {
                                v < best_val || (v == best_val && c < best_idx)
                            };
                        if better {
                            best_val = v;
                            best_idx = c;
                        }
                    }
                    used[best_idx] = true;
                    bufs[*val_buf][r * kk + rank] = best_val;
                    // Indices ride in an F32 buffer (exact for cols < 2^24);
                    // `eval_kernel` takes `u32_bufs` by shared reference.
                    bufs[*idx_buf][r * kk + rank] = best_idx as f32;
                }
            }
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Rust emitter
// ---------------------------------------------------------------------------

const R: &str = "<f32 as Real>::";

fn dim_rs(d: Dim, dims: &[&str]) -> String {
    match d {
        Dim::Lit(n) => format!("{n}usize"),
        Dim::Sym(s) => String::from(s),
        Dim::Var(i) => String::from(dims.get(i as usize).copied().unwrap_or("var")),
    }
}

fn slot_rs(shape: Shape, rows: Dim, cols: Dim, dims: &[&str], r: &str, c: &str) -> String {
    match shape {
        Shape::Scalar => "0".into(),
        Shape::Vec(d) if d.same_in(cols, dims) => c.into(),
        Shape::Vec(d) if d.same_in(rows, dims) => r.into(),
        Shape::Vec(_) => "0".into(),
        Shape::Mat(_, n) => format!("{r} * {} + {c}", dim_rs(n, dims)),
        Shape::BatchedMat(..) => "0".into(),
    }
}

fn expr_rs(e: &Expr, spec: &KernelSpec, rows: Dim, cols: Dim) -> String {
    let go = |x: &Expr| expr_rs(x, spec, rows, cols);
    match e {
        Expr::BufElem(i) => {
            let b = &spec.bufs[*i];
            if b.dtype == DType::F32 {
                format!("{}[idx]", b.name)
            } else {
                format!("({}[idx] as f32)", b.name)
            }
        }
        Expr::BufRowCol(i) => {
            let b = &spec.bufs[*i];
            let at = slot_rs(b.shape, rows, cols, &spec.dims, "r", "c");
            if b.dtype == DType::F32 {
                format!("{}[{at}]", b.name)
            } else {
                format!("({}[{at}] as f32)", b.name)
            }
        }
        Expr::Load(i, idx) => {
            let b = &spec.bufs[*i];
            let at = go(idx);
            if b.dtype == DType::F32 {
                format!("{}[({at}) as usize]", b.name)
            } else {
                format!("({}[({at}) as usize] as f32)", b.name)
            }
        }
        Expr::Param(i) => String::from(spec.scalars[*i].name),
        Expr::Dim(d) => format!("({} as f32)", dim_rs(*d, &spec.dims)),
        Expr::RedVal => "red".into(),
        Expr::Acc => "acc_v".into(),
        Expr::ConstF32(v) => format!("{v:?}f32"),
        Expr::ConstU32(v) => format!("({v}u32 as f32)"),
        Expr::Idx => "(idx as f32)".into(),
        Expr::Row => "(r as f32)".into(),
        Expr::Col => "(c as f32)".into(),
        Expr::IsDiag => "(if r == c { 1.0f32 } else { 0.0f32 })".into(),
        Expr::Un(op, x) => {
            let v = go(x);
            match op {
                UnOp::Neg => format!("(-{v})"),
                UnOp::Abs => format!("{R}abs({v})"),
                UnOp::Sqrt => format!("{R}sqrt({v})"),
                UnOp::Rsqrt => format!("(1.0f32 / {R}sqrt({v}))"),
                UnOp::Exp => format!("{R}exp({v})"),
                UnOp::Log => format!("{R}ln({v})"),
                UnOp::Tanh => format!(
                    "{{ let x = {v}; let t = {R}exp(-2.0f32 * {R}abs(x)); \
                     let y = (1.0f32 - t) / (1.0f32 + t); if x < 0.0f32 {{ -y }} else {{ y }} }}"
                ),
                UnOp::ToF32 | UnOp::ToF16 => v,
            }
        }
        Expr::Bin(op, a, b) => {
            let (x, y) = (go(a), go(b));
            match op {
                BinOp::Add => format!("({x} + {y})"),
                BinOp::Sub => format!("({x} - {y})"),
                BinOp::Mul => format!("({x} * {y})"),
                BinOp::Div => format!("({x} / {y})"),
                BinOp::Max => format!("{R}max({x}, {y})"),
                BinOp::Min => format!("{R}min({x}, {y})"),
            }
        }
        Expr::Fma(a, b, d) => format!("{R}mul_add({}, {}, {})", go(a), go(b), go(d)),
        Expr::Select(k, t, f) => {
            format!(
                "(if {} > 0.0f32 {{ {} }} else {{ {} }})",
                go(k),
                go(t),
                go(f)
            )
        }
        Expr::Let(id, rhs, body) => format!("{{ let lv_{id}: f32 = {}; {} }}", go(rhs), go(body)),
        Expr::Var(id) => format!("lv_{id}"),
    }
}

fn line(s: &mut String, depth: usize, text: &str) {
    for _ in 0..depth {
        s.push_str("    ");
    }
    s.push_str(text);
    s.push('\n');
}

fn signature(spec: &KernelSpec) -> String {
    let mut parts: Vec<String> = Vec::new();
    for d in &spec.dims {
        parts.push(format!("{d}: usize"));
    }
    for sc in &spec.scalars {
        parts.push(format!("{}: {}", sc.name, sc.dtype.rust()));
    }
    for b in &spec.bufs {
        let ty = b.dtype.rust();
        match (b.access, b.dtype) {
            (Access::Read, _) => parts.push(format!("{}: &[{ty}]", b.name)),
            _ => parts.push(format!("{}: &mut [{ty}]", b.name)),
        }
    }
    format!("pub fn {}({}) {{", spec.name, parts.join(", "))
}

/// Emits a runtime-shaped `#![no_std]` Rust function over slices.
/// Unsupported patterns return `Err` (execute via [`eval_kernel`] instead).
pub fn emit_rust(spec: &KernelSpec) -> Result<String, String> {
    spec.validate()?;
    let mut s = String::new();
    line(
        &mut s,
        0,
        "// Generated by `baux::ir::cpu::emit_rust`; needs `use baux::semantics::real::Real;`.",
    );
    line(&mut s, 0, "#[allow(unused_variables, clippy::all)]");
    line(&mut s, 0, &signature(spec));
    match &spec.pattern {
        Pattern::Map { rows, cols, stores } => {
            line(
                &mut s,
                1,
                &format!("for r in 0..{} {{", dim_rs(*rows, &spec.dims)),
            );
            line(
                &mut s,
                2,
                &format!("for c in 0..{} {{", dim_rs(*cols, &spec.dims)),
            );
            line(
                &mut s,
                3,
                &format!("let idx = r * {} + c;", dim_rs(*cols, &spec.dims)),
            );
            for (n, (_, e)) in stores.iter().enumerate() {
                line(
                    &mut s,
                    3,
                    &format!("let v{n} = {};", expr_rs(e, spec, *rows, *cols)),
                );
            }
            for (n, (dst, _)) in stores.iter().enumerate() {
                let b = &spec.bufs[*dst];
                let at = slot_rs(b.shape, *rows, *cols, &spec.dims, "r", "c");
                line(&mut s, 3, &format!("{}[{at}] = v{n};", b.name));
            }
            line(&mut s, 2, "}");
            line(&mut s, 1, "}");
        }
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } => {
            let (init, comb) = match op {
                ReduceOp::Sum => ("0.0f32", "red + v".into()),
                ReduceOp::Max => ("f32::NEG_INFINITY", format!("{R}max(red, v)")),
                ReduceOp::Min => ("f32::INFINITY", format!("{R}min(red, v)")),
            };
            line(
                &mut s,
                1,
                &format!("for r in 0..{} {{", dim_rs(*rows, &spec.dims)),
            );
            line(&mut s, 2, &format!("let mut red = {init};"));
            line(
                &mut s,
                2,
                &format!("for c in 0..{} {{", dim_rs(*cols, &spec.dims)),
            );
            line(
                &mut s,
                3,
                &format!("let idx = r * {} + c;", dim_rs(*cols, &spec.dims)),
            );
            line(
                &mut s,
                3,
                &format!("let v = {};", expr_rs(map_in, spec, *rows, *cols)),
            );
            line(&mut s, 3, &format!("red = {comb};"));
            line(&mut s, 2, "}");
            let ob = &spec.bufs[*out_buf];
            let at = match ob.shape {
                Shape::Scalar => "0",
                _ => "r",
            };
            line(&mut s, 2, &format!("{}[{at}] = red;", ob.name));
            if !post.is_empty() {
                let is_col = |shape: Shape| match shape {
                    Shape::Mat(..) | Shape::BatchedMat(..) => true,
                    Shape::Vec(d) => d.same_in(*cols, &spec.dims) && !d.same_in(*rows, &spec.dims),
                    Shape::Scalar => false,
                };
                for (n, &(dst, ref e)) in post.iter().enumerate() {
                    if !is_col(spec.bufs[dst].shape) {
                        let ex = expr_rs(e, spec, *rows, *rows);
                        line(&mut s, 2, &format!("let c = r; let rv{n} = {ex};"));
                    }
                }
                for (n, &(dst, _)) in post.iter().enumerate() {
                    if !is_col(spec.bufs[dst].shape) {
                        let b = &spec.bufs[dst];
                        let at = match b.shape {
                            Shape::Scalar => "0",
                            _ => "r",
                        };
                        line(&mut s, 2, &format!("{}[{at}] = rv{n};", b.name));
                    }
                }
                if post.iter().any(|&(dst, _)| is_col(spec.bufs[dst].shape)) {
                    line(
                        &mut s,
                        2,
                        &format!("for c in 0..{} {{", dim_rs(*cols, &spec.dims)),
                    );
                    line(
                        &mut s,
                        3,
                        &format!("let idx = r * {} + c;", dim_rs(*cols, &spec.dims)),
                    );
                    for (n, &(dst, ref e)) in post.iter().enumerate() {
                        if is_col(spec.bufs[dst].shape) {
                            let ex = expr_rs(e, spec, *rows, *cols);
                            line(&mut s, 3, &format!("let cv{n} = {ex};"));
                        }
                    }
                    for (n, &(dst, _)) in post.iter().enumerate() {
                        if is_col(spec.bufs[dst].shape) {
                            let b = &spec.bufs[dst];
                            let at = slot_rs(b.shape, *rows, *cols, &spec.dims, "r", "c");
                            line(&mut s, 3, &format!("{}[{at}] = cv{n};", b.name));
                        }
                    }
                    line(&mut s, 2, "}");
                }
            }
            line(&mut s, 1, "}");
        }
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
        } => {
            let (ms, ns, ks) = (
                dim_rs(*m, &spec.dims),
                dim_rs(*n, &spec.dims),
                dim_rs(*k, &spec.dims),
            );
            let (a, b, o) = (
                spec.bufs[*a_buf].name,
                spec.bufs[*b_buf].name,
                spec.bufs[*c_buf].name,
            );
            let a_batched = matches!(spec.bufs[*a_buf].shape, Shape::BatchedMat(..));
            let b_batched = matches!(spec.bufs[*b_buf].shape, Shape::BatchedMat(..));
            let ai = match (*trans_a, a_batched) {
                (true, true) => format!("bi * {ks} * {ms} + l * {ms} + r"),
                (true, false) => format!("l * {ms} + r"),
                (false, true) => format!("bi * {ms} * {ks} + r * {ks} + l"),
                (false, false) => format!("r * {ks} + l"),
            };
            let bj = match (*trans_b, b_batched) {
                (true, true) => format!("bi * {ns} * {ks} + c * {ks} + l"),
                (true, false) => format!("c * {ks} + l"),
                (false, true) => format!("bi * {ks} * {ns} + l * {ns} + c"),
                (false, false) => format!("l * {ns} + c"),
            };
            let alpha = alpha_param.map_or(String::from("1.0f32"), |i| {
                String::from(spec.scalars[i].name)
            });
            let base = if *accum {
                format!("{o}[idx]")
            } else {
                "0.0f32".into()
            };
            line(
                &mut s,
                1,
                &format!("for bi in 0..{} {{", dim_rs(*batch, &spec.dims)),
            );
            line(&mut s, 2, &format!("for r in 0..{ms} {{"));
            line(&mut s, 3, &format!("for c in 0..{ns} {{"));
            line(&mut s, 4, "let mut acc = 0.0f32;");
            line(&mut s, 4, &format!("for l in 0..{ks} {{"));
            line(&mut s, 5, &format!("acc += {a}[{ai}] * {b}[{bj}];"));
            line(&mut s, 4, "}");
            line(
                &mut s,
                4,
                &format!("let idx = bi * {ms} * {ns} + r * {ns} + c;"),
            );
            line(&mut s, 4, &format!("let acc_v = {base} + {alpha} * acc;"));
            if let Some(ep) = epilogue {
                let ex = expr_rs(ep, spec, *m, *n);
                line(&mut s, 4, &format!("{o}[idx] = {ex};"));
            } else {
                line(&mut s, 4, &format!("{o}[idx] = acc_v;"));
            }
            line(&mut s, 3, "}");
            line(&mut s, 2, "}");
            line(&mut s, 1, "}");
        }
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
        } => {
            let nm = |i: &usize| spec.bufs[*i].name;
            let (w, v) = (dim_rs(*width, &spec.dims), dim_rs(*vocab, &spec.dims));
            line(
                &mut s,
                1,
                &format!("for s in 0..{} {{", dim_rs(*slots, &spec.dims)),
            );
            line(
                &mut s,
                2,
                &format!("let tok = {}[s] as usize;", nm(uniq_buf)),
            );
            line(&mut s, 2, &format!("let lo = {}[s] as usize;", nm(off_buf)));
            line(
                &mut s,
                2,
                &format!("let hi = lo + {}[s] as usize;", nm(cnt_buf)),
            );
            line(&mut s, 2, &format!("for r in 0..{w} {{"));
            line(&mut s, 3, "let mut sum = 0.0f32;");
            line(&mut s, 3, "for q in lo..hi {");
            line(
                &mut s,
                4,
                &format!(
                    "sum += {}[{}[q] as usize * {w} + r];",
                    nm(src_buf),
                    nm(rows_buf)
                ),
            );
            line(&mut s, 3, "}");
            let (d, sc) = (nm(dst_buf), spec.scalars[*scale_param].name);
            line(&mut s, 3, &format!("{d}[r * {v} + tok] += {sc} * sum;"));
            line(&mut s, 2, "}");
            line(&mut s, 1, "}");
        }
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            causal,
            q_buf,
            k_buf,
            v_buf,
            out_buf,
        } => {
            let (sq, sk, d) = (
                dim_rs(*seq_q, &spec.dims),
                dim_rs(*seq_kv, &spec.dims),
                dim_rs(*head_dim, &spec.dims),
            );
            let nm = |i: &usize| spec.bufs[*i].name;
            let (q, k, v, o) = (nm(q_buf), nm(k_buf), nm(v_buf), nm(out_buf));
            let sc = spec.scalars.first().map_or_else(
                || format!("(1.0f32 / {R}sqrt({d} as f32))"),
                |p| String::from(p.name),
            );
            line(
                &mut s,
                1,
                &format!("let mut acc = alloc::vec![0.0f32; {d}];"),
            );
            line(
                &mut s,
                1,
                &format!("for h in 0..{} {{", dim_rs(*heads, &spec.dims)),
            );
            line(&mut s, 2, &format!("for qi in 0..{sq} {{"));
            line(&mut s, 3, "let mut mx = f32::NEG_INFINITY;");
            line(&mut s, 3, "let mut den = 0.0f32;");
            line(&mut s, 3, "acc.iter_mut().for_each(|a| *a = 0.0);");
            line(&mut s, 3, &format!("for kj in 0..{sk} {{"));
            if *causal {
                line(
                    &mut s,
                    4,
                    &format!("if kj + {sq} > qi + {sk} {{ continue; }}"),
                );
            }
            line(&mut s, 4, "let mut dot = 0.0f32;");
            line(&mut s, 4, &format!("for dd in 0..{d} {{"));
            line(
                &mut s,
                5,
                &format!(
                    "dot += {q}[(h * {sq} + qi) * {d} + dd] * {k}[(h * {sk} + kj) * {d} + dd];"
                ),
            );
            line(&mut s, 4, "}");
            line(&mut s, 4, &format!("let s = {sc} * dot;"));
            line(&mut s, 4, &format!("let next = {R}max(mx, s);"));
            line(&mut s, 4, &format!("let corr = {R}exp(mx - next);"));
            line(&mut s, 4, &format!("let w = {R}exp(s - next);"));
            line(&mut s, 4, "den = den * corr + w;");
            line(&mut s, 4, &format!("for dd in 0..{d} {{"));
            line(
                &mut s,
                5,
                &format!("acc[dd] = acc[dd] * corr + w * {v}[(h * {sk} + kj) * {d} + dd];"),
            );
            line(&mut s, 4, "}");
            line(&mut s, 4, "mx = next;");
            line(&mut s, 3, "}");
            line(
                &mut s,
                3,
                "let inv = if den > 0.0 { 1.0 / den } else { 0.0 };",
            );
            line(&mut s, 3, &format!("for dd in 0..{d} {{"));
            line(
                &mut s,
                4,
                &format!("{o}[(h * {sq} + qi) * {d} + dd] = acc[dd] * inv;"),
            );
            line(&mut s, 3, "}");
            line(&mut s, 2, "}");
            line(&mut s, 1, "}");
        }
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops,
            map_in,
            out_bufs,
        } => {
            let (os, rs, is) = (
                dim_rs(*outer, &spec.dims),
                dim_rs(*reduce, &spec.dims),
                dim_rs(*inner, &spec.dims),
            );
            line(&mut s, 1, &format!("for o in 0..{os} {{"));
            line(&mut s, 2, &format!("for j in 0..{is} {{"));
            line(&mut s, 3, &format!("let r = o * {is} + j;"));
            for (k, op) in ops.iter().enumerate() {
                let init = match op {
                    ReduceOp::Sum => "0.0f32",
                    ReduceOp::Max => "f32::NEG_INFINITY",
                    ReduceOp::Min => "f32::INFINITY",
                };
                line(&mut s, 3, &format!("let mut acc_{k} = {init};"));
            }
            line(&mut s, 3, &format!("for c in 0..{rs} {{"));
            line(&mut s, 4, &format!("let idx = (o * {rs} + c) * {is} + j;"));
            for (k, (op, e)) in ops.iter().zip(map_in).enumerate() {
                let ex = expr_rs(e, spec, *outer, *reduce);
                line(&mut s, 4, &format!("let v_{k} = {ex};"));
                let comb = match op {
                    ReduceOp::Sum => format!("acc_{k} + v_{k}"),
                    ReduceOp::Max => format!("{R}max(acc_{k}, v_{k})"),
                    ReduceOp::Min => format!("{R}min(acc_{k}, v_{k})"),
                };
                line(&mut s, 4, &format!("acc_{k} = {comb};"));
            }
            line(&mut s, 3, "}");
            for (k, dst) in out_bufs.iter().enumerate() {
                let ob = &spec.bufs[*dst];
                let at = match ob.shape {
                    Shape::Scalar => "0",
                    _ => "r",
                };
                line(&mut s, 3, &format!("{}[{at}] = acc_{k};", ob.name));
            }
            line(&mut s, 2, "}");
            line(&mut s, 1, "}");
        }
        Pattern::RaggedGemm { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::SparseAttnPull { .. }
        | Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::SmallSpd { .. } => {
            return Err(format!(
                "{}: emit_rust unsupported for this pattern; execute via eval_kernel oracle",
                spec.name
            ));
        }
    }
    line(&mut s, 0, "}");
    Ok(s)
}

// ---------------------------------------------------------------------------
// Lean 4 `TensorIr` exporter
// ---------------------------------------------------------------------------

fn dim_lean(d: Dim, dims: &[&str]) -> String {
    match d {
        Dim::Lit(n) => format!("(Dim.lit {n})"),
        Dim::Sym(s) => format!("d{s}"),
        Dim::Var(i) => format!("d{}", dims.get(i as usize).copied().unwrap_or("var")),
    }
}

fn shape_lean(sh: Shape, dims: &[&str]) -> Result<String, String> {
    match sh {
        Shape::Scalar => Ok("Shape.scl".into()),
        Shape::Vec(n) => Ok(format!("(Shape.vec {})", dim_lean(n, dims))),
        Shape::Mat(m, n) => Ok(format!(
            "(Shape.mat {} {})",
            dim_lean(m, dims),
            dim_lean(n, dims)
        )),
        Shape::BatchedMat(..) => Err("batched shape has no TensorIr form".into()),
    }
}

struct Graph {
    nodes: Vec<String>,
    inputs: Vec<(String, String)>,
    names: Vec<(String, usize)>,
}

impl Graph {
    fn push(&mut self, node: String) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn arg(&mut self, name: &str, shape: &str) -> usize {
        if let Some((_, id)) = self.names.iter().find(|(n, _)| n == name) {
            return *id;
        }
        let id = self.push(format!("Node.arg {} {shape}", self.inputs.len()));
        self.inputs.push((String::from(name), String::from(shape)));
        self.names.push((String::from(name), id));
        id
    }
}

fn expr_lean(
    e: &Expr,
    spec: &KernelSpec,
    rows: Dim,
    cols: Dim,
    red: Option<usize>,
    row_vec: bool,
    g: &mut Graph,
) -> Result<usize, String> {
    let mut lets = Vec::new();
    lean_scoped(e, spec, rows, cols, red, row_vec, g, &mut lets)
}

#[allow(clippy::too_many_arguments)]
fn lean_scoped(
    e: &Expr,
    spec: &KernelSpec,
    rows: Dim,
    cols: Dim,
    red: Option<usize>,
    row_vec: bool,
    g: &mut Graph,
    lets: &mut Vec<(u32, usize)>,
) -> Result<usize, String> {
    let target = if row_vec {
        format!("(Shape.vec {})", dim_lean(rows, &spec.dims))
    } else {
        format!(
            "(Shape.mat {} {})",
            dim_lean(rows, &spec.dims),
            dim_lean(cols, &spec.dims)
        )
    };
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => {
            let b = &spec.bufs[*i];
            let sh = shape_lean(b.shape, &spec.dims)?;
            let id = g.arg(b.name, &sh);
            if row_vec {
                match b.shape {
                    Shape::Vec(d) if d.same_in(rows, &spec.dims) => Ok(id),
                    Shape::Scalar => Ok(g.push(format!("Node.bcastScl {id} {target}"))),
                    _ => Err("unbroadcastable buffer in row vector".into()),
                }
            } else {
                match b.shape {
                    Shape::Mat(..) => Ok(id),
                    Shape::Scalar => Ok(g.push(format!("Node.bcastScl {id} {target}"))),
                    Shape::Vec(d) if d.same_in(cols, &spec.dims) => Ok(g.push(format!(
                        "Node.bcastCol {id} {} {}",
                        dim_lean(rows, &spec.dims),
                        dim_lean(cols, &spec.dims)
                    ))),
                    Shape::Vec(d) if d.same_in(rows, &spec.dims) => Ok(g.push(format!(
                        "Node.bcastRow {id} {} {}",
                        dim_lean(rows, &spec.dims),
                        dim_lean(cols, &spec.dims)
                    ))),
                    _ => Err("unbroadcastable buffer".into()),
                }
            }
        }
        Expr::Param(i) => {
            let id = g.arg(spec.scalars[*i].name, "Shape.scl");
            Ok(g.push(format!("Node.bcastScl {id} {target}")))
        }
        Expr::RedVal => {
            let id = red.ok_or_else(|| String::from("RedVal outside RowReduce"))?;
            if row_vec {
                Ok(id)
            } else {
                Ok(g.push(format!(
                    "Node.bcastRow {id} {} {}",
                    dim_lean(rows, &spec.dims),
                    dim_lean(cols, &spec.dims)
                )))
            }
        }
        Expr::ConstF32(v) => {
            let num = (f64::from(*v) * 1_000_000.0) as i64;
            Ok(g.push(format!("Node.lit ({num}) 1000000 {target}")))
        }
        Expr::IsDiag if !row_vec => Ok(g.push(format!(
            "Node.isDiag {} {}",
            dim_lean(rows, &spec.dims),
            dim_lean(cols, &spec.dims)
        ))),
        Expr::Un(UnOp::ToF32 | UnOp::ToF16, x) => {
            lean_scoped(x, spec, rows, cols, red, row_vec, g, lets)
        }
        Expr::Un(op, x) => {
            let v = lean_scoped(x, spec, rows, cols, red, row_vec, g, lets)?;
            let lean = match op {
                UnOp::Neg => "neg",
                UnOp::Abs => "abs",
                UnOp::Sqrt => "sqrt",
                UnOp::Rsqrt => "rsqrt",
                UnOp::Exp => "exp",
                UnOp::Log => "log",
                UnOp::Tanh => "tanh",
                UnOp::ToF32 | UnOp::ToF16 => unreachable!(),
            };
            Ok(g.push(format!("Node.un UnOp.{lean} {v} {target}")))
        }
        Expr::Bin(op, a, b) => {
            let (x, y) = (
                lean_scoped(a, spec, rows, cols, red, row_vec, g, lets)?,
                lean_scoped(b, spec, rows, cols, red, row_vec, g, lets)?,
            );
            let lean = match op {
                BinOp::Add => "add",
                BinOp::Sub => "sub",
                BinOp::Mul => "mul",
                BinOp::Div => "div",
                BinOp::Max => "max",
                BinOp::Min => "min",
            };
            Ok(g.push(format!("Node.bin BinOp.{lean} {x} {y} {target}")))
        }
        Expr::Fma(a, b, d) => {
            let (x, y, z) = (
                lean_scoped(a, spec, rows, cols, red, row_vec, g, lets)?,
                lean_scoped(b, spec, rows, cols, red, row_vec, g, lets)?,
                lean_scoped(d, spec, rows, cols, red, row_vec, g, lets)?,
            );
            let prod = g.push(format!("Node.bin BinOp.mul {x} {y} {target}"));
            Ok(g.push(format!("Node.bin BinOp.add {prod} {z} {target}")))
        }
        Expr::Select(k, t, f) => {
            let (kc, tc, fc) = (
                lean_scoped(k, spec, rows, cols, red, row_vec, g, lets)?,
                lean_scoped(t, spec, rows, cols, red, row_vec, g, lets)?,
                lean_scoped(f, spec, rows, cols, red, row_vec, g, lets)?,
            );
            Ok(g.push(format!("Node.select {kc} {tc} {fc} {target}")))
        }
        Expr::Let(id, rhs, body) => {
            let rv = lean_scoped(rhs, spec, rows, cols, red, row_vec, g, lets)?;
            lets.push((*id, rv));
            let out = lean_scoped(body, spec, rows, cols, red, row_vec, g, lets);
            lets.pop();
            out
        }
        Expr::Var(id) => lets
            .iter()
            .rev()
            .find(|(k, _)| *k == *id)
            .map(|(_, node)| *node)
            .ok_or_else(|| format!("unbound Expr::Var({id})")),
        other => Err(format!("{other:?} has no TensorIr form")),
    }
}

fn graph_lean(spec: &KernelSpec, g: &mut Graph) -> Result<Vec<(String, usize)>, String> {
    match &spec.pattern {
        Pattern::Map { rows, cols, stores } => {
            let mut outs = Vec::new();
            for (dst, e) in stores {
                let id = expr_lean(e, spec, *rows, *cols, None, false, g)?;
                outs.push((String::from(spec.bufs[*dst].name), id));
            }
            Ok(outs)
        }
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } => {
            let x = expr_lean(map_in, spec, *rows, *cols, None, false, g)?;
            let lean = match op {
                ReduceOp::Sum => "sum",
                ReduceOp::Max => "max",
                ReduceOp::Min => "min",
            };
            let red = g.push(format!(
                "Node.redRow RedOp.{lean} {x} {} {}",
                dim_lean(*rows, &spec.dims),
                dim_lean(*cols, &spec.dims)
            ));
            let mut outs = alloc::vec![(String::from(spec.bufs[*out_buf].name), red)];
            for (dst, e) in post {
                let row_vec = spec.bufs[*dst].shape == Shape::Vec(*rows) && *rows != *cols;
                let id = expr_lean(e, spec, *rows, *cols, Some(red), row_vec, g)?;
                outs.push((String::from(spec.bufs[*dst].name), id));
            }
            Ok(outs)
        }
        Pattern::Gemm {
            m,
            n,
            k,
            trans_a,
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            alpha_param,
            epilogue,
            ..
        } if !(*trans_a && *trans_b) && epilogue.is_none() => {
            // One batch slice: `nn` (`[m, k] @ [k, n]`), `nt` (`[m, k] @ [n,
            // k]^T`), or `tn` (`[k, m]^T @ [k, n]`).
            let (m, n, k) = (
                dim_lean(*m, &spec.dims),
                dim_lean(*n, &spec.dims),
                dim_lean(*k, &spec.dims),
            );
            let id = match (*trans_a, *trans_b) {
                (false, false) => {
                    let lhs = g.arg(spec.bufs[*a_buf].name, &format!("(Shape.mat {m} {k})"));
                    let rhs = g.arg(spec.bufs[*b_buf].name, &format!("(Shape.mat {k} {n})"));
                    g.push(format!("Node.matmul {lhs} {rhs} {m} {k} {n}"))
                }
                (false, true) => {
                    let lhs = g.arg(spec.bufs[*a_buf].name, &format!("(Shape.mat {m} {k})"));
                    let rhs = g.arg(spec.bufs[*b_buf].name, &format!("(Shape.mat {n} {k})"));
                    g.push(format!("Node.matmulT {lhs} {rhs} {m} {n} {k}"))
                }
                (true, false) => {
                    let lhs = g.arg(spec.bufs[*a_buf].name, &format!("(Shape.mat {k} {m})"));
                    let rhs = g.arg(spec.bufs[*b_buf].name, &format!("(Shape.mat {k} {n})"));
                    g.push(format!("Node.matmulTN {lhs} {rhs} {m} {n} {k}"))
                }
                (true, true) => unreachable!(),
            };
            let mat = format!("(Shape.mat {m} {n})");
            let id = match alpha_param {
                Some(i) => {
                    let a = g.arg(spec.scalars[*i].name, "Shape.scl");
                    let a = g.push(format!("Node.bcastScl {a} {mat}"));
                    g.push(format!("Node.bin BinOp.mul {a} {id} {mat}"))
                }
                None => id,
            };
            let id = if *accum {
                let prev = g.arg(&format!("{}_in", spec.bufs[*c_buf].name), &mat);
                g.push(format!("Node.bin BinOp.add {prev} {id} {mat}"))
            } else {
                id
            };
            Ok(alloc::vec![(String::from(spec.bufs[*c_buf].name), id)])
        }
        _ => Err(format!("{} pattern has no TensorIr form", spec.name)),
    }
}

/// Emits a `BauxResearch.Codegen.TensorIr.Kernel` constructor taking the
/// symbolic dims as `Nat` arguments. Patterns without a `TensorIr` node form
/// (`CsrAccum`, `FlashAttn`, `bgemm_tt`, index expressions) emit an
/// `-- unsupported:` comment instead of a declaration.
pub fn emit_lean(spec: &KernelSpec) -> Result<String, String> {
    spec.validate()?;
    let mut g = Graph {
        nodes: Vec::new(),
        inputs: Vec::new(),
        names: Vec::new(),
    };
    let outs = graph_lean(spec, &mut g)?;
    let mut s = String::new();
    let args = spec.dims.join(" ");
    line(&mut s, 0, "open BauxResearch.Codegen.TensorIr in");
    line(
        &mut s,
        0,
        &format!("def {}Kernel ({args} : Nat) : Kernel :=", spec.name),
    );
    for d in &spec.dims {
        line(&mut s, 1, &format!("let d{d} := Dim.sym \"{d}\" {d}"));
    }
    line(
        &mut s,
        1,
        "{ name := \"__NAME__\""
            .replace("__NAME__", spec.name)
            .as_str(),
    );
    let dims: Vec<String> = spec
        .dims
        .iter()
        .map(|d| format!("(\"{d}\", {d})"))
        .collect();
    line(&mut s, 2, &format!("dims := [{}]", dims.join(", ")));
    let ins: Vec<String> = g
        .inputs
        .iter()
        .map(|(n, sh)| format!("(\"{n}\", {sh})"))
        .collect();
    line(&mut s, 2, &format!("inputs := [{}]", ins.join(", ")));
    line(&mut s, 2, "nodes := [");
    for (i, n) in g.nodes.iter().enumerate() {
        let sep = if i + 1 == g.nodes.len() { "" } else { "," };
        line(&mut s, 3, &format!("{n}{sep}"));
    }
    line(&mut s, 2, "]");
    let os: Vec<String> = outs
        .iter()
        .map(|(n, id)| format!("(\"{n}\", {id})"))
        .collect();
    line(&mut s, 2, &format!("outputs := [{}] }}", os.join(", ")));
    Ok(s)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::super::ops;
    use super::super::uop::TileSchedule;
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-4 * (1.0 + b.abs())
    }

    fn run(
        spec: &KernelSpec,
        env: &[(&str, u32)],
        sc: &[f32],
        f: Vec<Vec<f32>>,
        u: Vec<Vec<u32>>,
    ) -> Vec<Vec<f32>> {
        let mut f = f;
        eval_kernel(spec, env, sc, &mut f, &u).unwrap();
        f
    }

    fn ramp(n: usize, a: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + 3) % 11) as f32 * a - 0.4)
            .collect()
    }

    fn none(n: usize) -> Vec<Vec<u32>> {
        vec![Vec::new(); n]
    }

    #[test]
    fn canonical_valid() {
        let ops = ops::canonical_ops();
        assert!(ops.len() >= 17);
        for k in &ops {
            k.validate().unwrap();
            let c = k.contract();
            assert_eq!(c.name, k.name);
            assert_eq!(c.slots.len(), k.bufs.len());
        }
    }

    #[test]
    fn axpby_matches() {
        let (m, n) = (3usize, 5usize);
        let (x, y) = (ramp(m * n, 0.3), ramp(m * n, 0.1));
        let out = run(
            &ops::axpby(),
            &[("m", 3), ("n", 5)],
            &[2.0, -0.5, 0.25],
            vec![x.clone(), y.clone(), vec![0.0; m * n]],
            none(3),
        );
        for r in 0..m {
            for c in 0..n {
                let i = r * n + c;
                let d = if r == c { 0.25 } else { 0.0 };
                assert!(close(out[2][i], 2.0 * x[i] - 0.5 * y[i] + d));
            }
        }
    }

    #[test]
    fn mixed_repr() {
        // Dim identity and resolution are by declared name: a spec whose
        // buffer shapes use Sym encoding against Var pattern dims (and a
        // reversed env) must evaluate identically to the canonical spec.
        let (m, n) = (3usize, 5usize);
        let (x, y) = (ramp(m * n, 0.3), ramp(m * n, 0.1));
        let env = [("n", n as u32), ("m", m as u32)];
        let want = run(
            &ops::axpby(),
            &env,
            &[2.0, -0.5, 0.25],
            vec![x.clone(), y.clone(), vec![0.0; m * n]],
            none(3),
        );
        let mut spec = ops::axpby();
        spec.bufs[0].shape = Shape::Mat(Dim::Sym("m"), Dim::Sym("n"));
        spec.bufs[2].shape = Shape::Mat(Dim::Sym("m"), Dim::Sym("n"));
        spec.validate().expect("mixed spec valid");
        let got = run(
            &spec,
            &env,
            &[2.0, -0.5, 0.25],
            vec![x, y, vec![0.0; m * n]],
            none(3),
        );
        for i in 0..m * n {
            assert!(close(got[2][i], want[2][i]), "mixed repr mismatch at {i}");
        }

        // RowReduce store path: Vec(Sym) output shape vs Var pattern dims
        // exercises slot()/is_col identity through the canonical name.
        let (ht, hd) = (3usize, 4usize);
        let (o, d) = (ramp(ht * hd, 0.2), ramp(ht * hd, 0.15));
        let env2 = [("hd", hd as u32), ("ht", ht as u32)];
        let base = run(
            &ops::flash_dot(),
            &env2,
            &[],
            vec![o.clone(), d.clone(), vec![0.0; ht]],
            none(3),
        );
        let mut spec = ops::flash_dot();
        spec.bufs[2].shape = Shape::Vec(Dim::Sym("ht"));
        spec.validate().expect("mixed flash_dot valid");
        let mixed = run(&spec, &env2, &[], vec![o, d, vec![0.0; ht]], none(3));
        for r in 0..ht {
            assert!(close(mixed[2][r], base[2][r]), "mixed dot mismatch at {r}");
        }
    }

    #[test]
    fn segment_ref() {
        let x = ramp(11, 0.3);
        let off = vec![0u32, 3, 3, 7, 11];
        let env = [
            ("segments", 4u32),
            ("segments_p1", 5u32),
            ("lane", 4u32),
            ("total", 11u32),
        ];
        let run_seg = |op: ReduceOp| {
            run(
                &ops::segment_reduce(op),
                &env,
                &[],
                vec![x.clone(), vec![], vec![0.0; 4]],
                vec![vec![], off.clone(), vec![]],
            )
        };
        let sums = run_seg(ReduceOp::Sum);
        let maxs = run_seg(ReduceOp::Max);
        for s in 0..4 {
            let (lo, hi) = (off[s] as usize, off[s + 1] as usize);
            let (mut want_sum, mut want_max) = (0.0f32, f32::NEG_INFINITY);
            for i in lo..hi {
                want_sum += x[i];
                want_max = want_max.max(x[i]);
            }
            assert!(close(sums[2][s], want_sum), "segment_sum {s}");
            if hi > lo {
                assert!(close(maxs[2][s], want_max), "segment_max {s}");
            } else {
                assert_eq!(maxs[2][s], f32::NEG_INFINITY, "empty segment_max {s}");
            }
        }
    }

    #[test]
    fn scan_ref() {
        let (nr, nt, nl) = (2usize, 5usize, 3usize);
        let env = [
            ("rows", nr as u32),
            ("steps", nt as u32),
            ("lane", nl as u32),
        ];
        let a = ramp(nr * nt * nl, 0.05);
        let b = ramp(nr * nt * nl, 0.11);
        let h0 = ramp(nr * nl, 0.07);
        let out = run(
            &ops::scan_lin(),
            &env,
            &[],
            vec![a.clone(), b.clone(), h0.clone(), vec![0.0; nr * nt * nl]],
            none(4),
        );
        for r in 0..nr {
            let mut h: Vec<f32> = (0..nl).map(|l| h0[r * nl + l]).collect();
            for t in 0..nt {
                let base = (r * nt + t) * nl;
                for l in 0..nl {
                    h[l] = a[base + l] * h[l] + b[base + l];
                    assert!(
                        close(out[3][base + l], h[l]),
                        "scan mismatch r={r} t={t} l={l}"
                    );
                }
            }
        }
        // a = 1 degenerates to cumulative sum from h0.
        let ones = vec![1.0f32; nr * nt * nl];
        let cum = run(
            &ops::scan_lin(),
            &env,
            &[],
            vec![ones, b.clone(), h0.clone(), vec![0.0; nr * nt * nl]],
            none(4),
        );
        for r in 0..nr {
            let mut h: Vec<f32> = (0..nl).map(|l| h0[r * nl + l]).collect();
            for t in 0..nt {
                let base = (r * nt + t) * nl;
                for l in 0..nl {
                    h[l] += b[base + l];
                    assert!(close(cum[3][base + l], h[l]), "cumsum mismatch");
                }
            }
        }
    }

    #[test]
    fn diffembed_ref() {
        let (rows, width, vocab) = (3usize, 8usize, 11usize);
        let env = [
            ("rows", rows as u32),
            ("width", width as u32),
            ("vocab", vocab as u32),
        ];
        let toks = vec![5u32, u32::MAX, 9];
        let alpha = vec![0.7f32, 0.0, 1.0];
        let wemb = ramp(vocab * width, 0.2);
        let mask = ramp(width, 0.13);
        let tmp = run(
            &ops::diff_blend(),
            &env,
            &[],
            vec![
                vec![],
                alpha.clone(),
                wemb.clone(),
                mask.clone(),
                vec![0.0; rows * width],
            ],
            vec![toks.clone(), vec![], vec![], vec![], vec![]],
        );
        let mut want_tmp = vec![0.0f32; rows * width];
        for r in 0..rows {
            for l in 0..width {
                let wv = if toks[r] == u32::MAX {
                    0.0
                } else {
                    wemb[(toks[r] as usize) * width + l]
                };
                want_tmp[r * width + l] = alpha[r] * wv + (1.0 - alpha[r]) * mask[l];
            }
        }
        for i in 0..rows * width {
            assert!(close(tmp[4][i], want_tmp[i]), "blend {i}");
        }
        let env2 = [("rows", rows as u32), ("width", width as u32)];
        let scaled = run(
            &ops::diff_scale(),
            &env2,
            &[],
            vec![want_tmp.clone(), alpha.clone(), vec![0.0; rows]],
            none(3),
        );
        let mut want_scale = vec![1.0f32; rows];
        for r in 0..rows {
            let ss: f32 = (0..width).map(|l| want_tmp[r * width + l].powi(2)).sum();
            if alpha[r] > 0.0 && alpha[r] < 1.0 {
                want_scale[r] = 0.02 / (ss / width as f32 + 1.0e-6).sqrt();
            }
        }
        for r in 0..rows {
            assert!(close(scaled[2][r], want_scale[r]), "scale {r}");
        }
        let fin = run(
            &ops::diff_apply(),
            &env2,
            &[],
            vec![
                want_tmp.clone(),
                want_scale.clone(),
                vec![0.0; rows * width],
            ],
            none(3),
        );
        for i in 0..rows * width {
            let r = i / width;
            assert!(close(fin[2][i], want_tmp[i] * want_scale[r]), "apply {i}");
        }
    }

    #[test]
    fn diffsample_ref() {
        use super::super::bo;
        let (rows, vocab) = (2usize, 16usize);
        let env = [("rows", rows as u32), ("vocab", vocab as u32)];
        let logits = ramp(rows * vocab, 0.19);
        let uniform = |row: usize, tok: usize, seed: u64| -> f32 {
            let mut hash = seed ^ ((3u64 + row as u64) << 32) ^ tok as u64;
            hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            hash ^= hash >> 31;
            ((hash >> 41) as f32 + 0.5) / 8388608.0
        };
        let noise: Vec<f32> = (0..rows * vocab)
            .map(|i| uniform(i / vocab, i % vocab, 4242))
            .collect();
        let gumbel = |u: f32| -(-u.ln()).ln();
        let maxb = run(
            &ops::diff_max(),
            &env,
            &[],
            vec![logits.clone(), vec![0.0; rows]],
            none(2),
        );
        for r in 0..rows {
            let want = (0..vocab)
                .map(|v| logits[r * vocab + v])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(close(maxb[1][r], want), "max {r}");
        }
        let temp = 0.7f32;
        let score = run(
            &ops::diff_score(),
            &env,
            &[temp],
            vec![
                logits.clone(),
                maxb[1].clone(),
                noise.clone(),
                vec![0.0; rows * vocab],
            ],
            none(4),
        );
        let mut picks = vec![0.0f32; rows];
        for r in 0..rows {
            let mut best = f32::NEG_INFINITY;
            let mut bi = 0usize;
            for v in 0..vocab {
                let s = (logits[r * vocab + v] - maxb[1][r]) / temp + gumbel(noise[r * vocab + v]);
                assert!(close(score[3][r * vocab + v], s), "score {r} {v}");
                if s > best || (s == best && v < bi) {
                    best = s;
                    bi = v;
                }
            }
            picks[r] = bi as f32;
        }
        let envk = [("rows", rows as u32), ("cols", vocab as u32), ("k", 1u32)];
        let picked = run(
            &bo::bo_topk(true),
            &envk,
            &[],
            vec![score[3].clone(), vec![0.0; rows], vec![0.0; rows]],
            none(3),
        );
        for r in 0..rows {
            assert_eq!(picked[2][r], picks[r], "pick {r}");
        }
        let total = run(
            &ops::diff_sum(),
            &env,
            &[temp],
            vec![logits.clone(), maxb[1].clone(), vec![0.0; rows]],
            none(3),
        );
        let prob = run(
            &ops::diff_prob(),
            &env,
            &[temp],
            vec![
                logits.clone(),
                maxb[1].clone(),
                total[2].clone(),
                picked[2].clone(),
                vec![0.0; rows],
            ],
            none(5),
        );
        for r in 0..rows {
            let mx = maxb[1][r];
            let want_total: f32 = (0..vocab)
                .map(|v| ((logits[r * vocab + v] - mx) / temp).exp())
                .sum();
            assert!(close(total[2][r], want_total), "total {r}");
            let ch = picks[r] as usize;
            let want_p = ((logits[r * vocab + ch] - mx) / temp).exp() / want_total;
            assert!(close(prob[4][r], want_p), "prob {r}");
        }
        let score0 = run(
            &ops::diff_score(),
            &env,
            &[0.0],
            vec![
                logits.clone(),
                maxb[1].clone(),
                noise.clone(),
                vec![0.0; rows * vocab],
            ],
            none(4),
        );
        for i in 0..rows * vocab {
            assert!(close(score0[3][i], logits[i]), "greedy score {i}");
        }
        let prob0 = run(
            &ops::diff_prob(),
            &env,
            &[0.0],
            vec![
                logits.clone(),
                maxb[1].clone(),
                total[2].clone(),
                picks.clone(),
                vec![0.0; rows],
            ],
            none(5),
        );
        for r in 0..rows {
            assert!(close(prob0[4][r], 1.0), "greedy prob {r}");
        }
    }

    #[test]
    fn diffproj_ref() {
        let (rows, hd, d) = (2usize, 16usize, 8usize);
        let env = [("rows", rows as u32), ("hd", hd as u32), ("d", d as u32)];
        let qkv = ramp(rows * hd, 0.17);
        let mut sel = vec![0.0f32; hd * d];
        for l in 0..d {
            for h in 0..hd / d {
                sel[(h * d + l) * d + l] = 1.0;
            }
        }
        let pooled = run(
            &ops::diff_pool(),
            &env,
            &[],
            vec![qkv.clone(), sel, vec![0.0; rows * d]],
            none(3),
        );
        let mut want_pool = vec![0.0f32; rows * d];
        for r in 0..rows {
            for l in 0..d {
                want_pool[r * d + l] = qkv[r * hd + l] + qkv[r * hd + d + l];
            }
        }
        for i in 0..rows * d {
            assert!(close(pooled[2][i], want_pool[i]), "pool {i}");
        }
        let env2 = [("rows", rows as u32), ("d", d as u32)];
        let w = ramp(d * d, 0.09);
        let val = run(
            &ops::diff_proj(),
            &env2,
            &[],
            vec![want_pool.clone(), w.clone(), vec![0.0; rows * d]],
            none(3),
        );
        let mut want_val = vec![0.0f32; rows * d];
        for r in 0..rows {
            for j in 0..d {
                let mut acc = 0.0f32;
                for i in 0..d {
                    acc += want_pool[r * d + i] * w[i * d + j];
                }
                want_val[r * d + j] = acc;
            }
        }
        for i in 0..rows * d {
            assert!(close(val[2][i], want_val[i]), "proj {i}");
        }
        let scat = run(
            &ops::diff_scatter(),
            &env,
            &[],
            vec![want_val.clone(), vec![0.0; rows * hd]],
            none(2),
        );
        for r in 0..rows {
            for c in 0..hd {
                let want = if c < d { want_val[r * d + c] } else { 0.0 };
                assert!(close(scat[1][r * hd + c], want), "scatter {r} {c}");
            }
        }
    }

    #[test]
    fn knn_ref() {
        use super::super::bo;
        let (q, n, d, k) = (2usize, 5usize, 4usize, 3usize);
        let qs = ramp(q * d, 0.21);
        let db = ramp(n * d, 0.3);
        let mut xs = vec![0.0f32; q * n * d];
        let mut qidx = vec![0u32; q * n];
        for qi in 0..q {
            for i in 0..n {
                qidx[qi * n + i] = qi as u32;
                for c in 0..d {
                    xs[(qi * n + i) * d + c] = db[i * d + c];
                }
            }
        }
        let env = [
            ("qk", (q * n) as u32),
            ("q", q as u32),
            ("n", n as u32),
            ("d", d as u32),
        ];
        let dist = run(
            &ops::knn_dist(),
            &env,
            &[],
            vec![xs, qs.clone(), vec![], vec![0.0; q * n]],
            vec![vec![], vec![], qidx, vec![]],
        );
        let mut want = vec![0.0f32; q * n];
        for qi in 0..q {
            for i in 0..n {
                let mut acc = 0.0f32;
                for c in 0..d {
                    let df = db[i * d + c] - qs[qi * d + c];
                    acc += df * df;
                }
                want[qi * n + i] = acc;
            }
        }
        for i in 0..q * n {
            assert!(close(dist[3][i], want[i]), "knn dist {i}");
        }
        let envk = [("rows", q as u32), ("cols", n as u32), ("k", k as u32)];
        let top = run(
            &bo::bo_topk(false),
            &envk,
            &[],
            vec![dist[3].clone(), vec![0.0; q * k], vec![0.0; q * k]],
            none(3),
        );
        for qi in 0..q {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                want[qi * n + a]
                    .partial_cmp(&want[qi * n + b])
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            for j in 0..k {
                assert_eq!(top[2][qi * k + j], order[j] as f32, "knn pick {qi} {j}");
            }
        }
    }

    #[test]
    fn muon_mom() {
        let g = ramp(6, 0.2);
        let mom = ramp(6, 0.05);
        let out = run(
            &ops::muon_mom(),
            &[("m", 2), ("n", 3)],
            &[0.9],
            vec![g.clone(), mom.clone(), vec![0.0; 6]],
            none(3),
        );
        for i in 0..6 {
            let next = 0.9 * mom[i] + g[i];
            assert!(close(out[1][i], next));
            assert!(close(out[2][i], g[i] + 0.9 * next));
        }
    }

    #[test]
    fn polya_matches() {
        let (m, n) = (2usize, 3usize);
        let (w, msg, g) = (ramp(6, 0.2), ramp(6, 0.1), ramp(6, 0.3));
        let prec = vec![0.5f32, 1.0, 2.0];
        let (scale, beta, ridge, rate, decay) = (0.7f32, 0.8f32, 0.1f32, 0.05f32, 0.01f32);
        let out = run(
            &ops::polya_step(),
            &[("m", 2), ("n", 3)],
            &[scale, beta, ridge, rate, decay],
            vec![
                w.clone(),
                msg.clone(),
                g.clone(),
                prec.clone(),
                vec![0.0; 6],
                vec![0.0; 6],
            ],
            none(6),
        );
        for r in 0..m {
            for c in 0..n {
                let i = r * n + c;
                let mo = beta * msg[i] + (1.0 - beta) * scale * g[i];
                let s0 = mo / (ridge + prec[c]);
                let s = s0 / (s0 * s0 / 16.0 + 1.0).sqrt();
                assert!(close(out[5][i], mo));
                assert!(close(out[4][i], w[i] * (1.0 - rate * decay) - rate * s));
            }
        }
    }

    #[test]
    fn lse_stable() {
        let (m, n) = (3usize, 4usize);
        let mut x = ramp(m * n, 0.5);
        x[0] = 1000.0;
        x[1] = 999.0;
        let env = [("m", 3), ("n", 4)];
        let mx = run(
            &ops::lse_max(),
            &env,
            &[],
            vec![x.clone(), vec![0.0; m]],
            none(2),
        );
        let out = run(
            &ops::lse_row(),
            &env,
            &[],
            vec![x.clone(), mx[1].clone(), vec![0.0; m], vec![0.0; m]],
            none(4),
        );
        for r in 0..m {
            let row = &x[r * n..(r + 1) * n];
            let hi = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let want = hi + row.iter().map(|v| (v - hi).exp()).sum::<f32>().ln();
            assert!(out[3][r].is_finite());
            assert!(close(out[3][r], want));
        }
    }

    #[test]
    fn rms_fro() {
        let (m, n) = (2usize, 5usize);
        let (x, w) = (ramp(m * n, 0.3), ramp(n, 0.2));
        let out = run(
            &ops::rms_norm(),
            &[("m", 2), ("n", 5)],
            &[0.2, 1e-6],
            vec![x.clone(), w.clone(), vec![0.0; m], vec![0.0; m * n]],
            none(4),
        );
        for r in 0..m {
            let ss: f32 = x[r * n..(r + 1) * n].iter().map(|v| v * v).sum();
            assert!(close(out[2][r], ss));
            let inv = 1.0 / (ss * 0.2 + 1e-6).sqrt();
            for c in 0..n {
                assert!(close(out[3][r * n + c], x[r * n + c] * inv * w[c]));
            }
        }
        let z = ramp(7, 0.4);
        let o = run(
            &ops::muon_norm(),
            &[("n", 7)],
            &[0.0],
            vec![z.clone(), vec![0.0], vec![0.0; 7]],
            none(3),
        );
        let ssq: f32 = z.iter().map(|v| v * v).sum();
        assert!(close(o[1][0], ssq));
        let norm: f32 = o[2].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(close(norm, 1.0));
    }

    fn gemm_ref(
        a: &[f32],
        b: &[f32],
        ta: bool,
        tb: bool,
        dims: (usize, usize, usize, usize),
    ) -> Vec<f32> {
        let (nb, m, n, k) = dims;
        let mut c = vec![0.0; nb * m * n];
        for bi in 0..nb {
            for i in 0..m {
                for j in 0..n {
                    for l in 0..k {
                        let x = if ta {
                            a[bi * k * m + l * m + i]
                        } else {
                            a[bi * m * k + i * k + l]
                        };
                        let y = if tb {
                            b[bi * n * k + j * k + l]
                        } else {
                            b[bi * k * n + l * n + j]
                        };
                        c[bi * m * n + i * n + j] += x * y;
                    }
                }
            }
        }
        c
    }

    #[test]
    fn bgemm_all() {
        let (nb, m, n, k) = (2usize, 3usize, 5usize, 4usize);
        let env = [("batch", 2), ("m", 3), ("n", 5), ("k", 4)];
        let (a, b) = (ramp(nb * m * k, 0.3), ramp(nb * k * n, 0.2));
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let want = gemm_ref(&a, &b, ta, tb, (nb, m, n, k));
            let spec = ops::bgemm(ta, tb, false, TileSchedule::default());
            let out = run(
                &spec,
                &env,
                &[1.0],
                vec![a.clone(), b.clone(), vec![9.0; nb * m * n]],
                none(3),
            );
            for (g, w) in out[2].iter().zip(&want) {
                assert!(close(*g, *w), "{ta} {tb}");
            }
            let acc = ops::bgemm(ta, tb, true, TileSchedule::default());
            let out = run(
                &acc,
                &env,
                &[2.0],
                vec![a.clone(), b.clone(), vec![1.0; nb * m * n]],
                none(3),
            );
            for (g, w) in out[2].iter().zip(&want) {
                assert!(close(*g, 1.0 + 2.0 * *w));
            }
        }
    }

    #[test]
    fn csr_scatter() {
        let env = [
            ("width", 3),
            ("vocab", 4),
            ("slots", 2),
            ("tokens", 3),
            ("pairs", 3),
        ];
        let src = ramp(9, 0.5);
        let uniq = vec![3u32, 1];
        let off = vec![0u32, 2];
        let cnt = vec![2u32, 1];
        let rows = vec![2u32, 0, 1];
        let u = vec![Vec::new(), uniq, Vec::new(), off, cnt, rows];
        let out = run(
            &ops::lbl_accum(),
            &env,
            &[0.5],
            vec![
                vec![1.0; 12],
                Vec::new(),
                src.clone(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ],
            u,
        );
        for r in 0..3 {
            let t3 = 1.0 + 0.5 * (src[2 * 3 + r] + src[r]);
            let t1 = 1.0 + 0.5 * src[3 + r];
            assert!(close(out[0][r * 4 + 3], t3));
            assert!(close(out[0][r * 4 + 1], t1));
            assert!(close(out[0][r * 4], 1.0));
            assert!(close(out[0][r * 4 + 2], 1.0));
        }
        let mut bad = vec![
            vec![1.0; 12],
            Vec::new(),
            src,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];
        let u = vec![
            Vec::new(),
            vec![9u32, 1],
            Vec::new(),
            vec![0u32, 2],
            vec![2u32, 1],
            vec![2u32, 0, 1],
        ];
        assert!(eval_kernel(&ops::lbl_accum(), &env, &[0.5], &mut bad, &u).is_err());
    }

    fn attn_ref(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        dims: (usize, usize, usize, usize),
        causal: bool,
        scale: f32,
    ) -> Vec<f32> {
        let (h, sq, sk, d) = dims;
        let mut out = vec![0.0; h * sq * d];
        for hh in 0..h {
            for i in 0..sq {
                let ok: Vec<usize> = (0..sk).filter(|j| !causal || j + sq <= i + sk).collect();
                let sc: Vec<f32> = ok
                    .iter()
                    .map(|&j| {
                        scale
                            * (0..d)
                                .map(|x| q[(hh * sq + i) * d + x] * k[(hh * sk + j) * d + x])
                                .sum::<f32>()
                    })
                    .collect();
                let hi = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let den: f32 = sc.iter().map(|s| (s - hi).exp()).sum();
                for (idx, &j) in ok.iter().enumerate() {
                    let w = (sc[idx] - hi).exp() / den;
                    for x in 0..d {
                        out[(hh * sq + i) * d + x] += w * v[(hh * sk + j) * d + x];
                    }
                }
            }
        }
        out
    }

    #[test]
    fn flash_ref() {
        let (h, sq, sk, d) = (2usize, 3usize, 5usize, 4usize);
        let env = [("heads", 2), ("seq_q", 3), ("seq_kv", 5), ("head_dim", 4)];
        let (q, k, v) = (
            ramp(h * sq * d, 0.4),
            ramp(h * sk * d, 0.3),
            ramp(h * sk * d, 0.2),
        );
        for causal in [false, true] {
            let spec = ops::flash_attn(causal, TileSchedule::default());
            let out = run(
                &spec,
                &env,
                &[0.5],
                vec![q.clone(), k.clone(), v.clone(), vec![0.0; h * sq * d]],
                none(4),
            );
            let want = attn_ref(&q, &k, &v, (h, sq, sk, d), causal, 0.5);
            for (g, w) in out[3].iter().zip(&want) {
                assert!(close(*g, *w), "causal={causal}");
            }
        }
    }

    #[test]
    fn eval_bad() {
        let spec = ops::axpby();
        let mut bufs = vec![vec![0.0; 2], vec![0.0; 2], vec![0.0; 2]];
        assert!(
            eval_kernel(
                &spec,
                &[("m", 3), ("n", 5)],
                &[1.0, 1.0, 0.0],
                &mut bufs,
                &none(3)
            )
            .is_err()
        );
        assert!(eval_kernel(&spec, &[("m", 1)], &[1.0, 1.0, 0.0], &mut bufs, &none(3)).is_err());
    }

    #[test]
    fn emitters_shape() {
        for k in ops::canonical_ops() {
            match emit_rust(&k) {
                Ok(rs) => {
                    assert!(rs.contains(&format!("pub fn {}(", k.name)), "{}", k.name);
                    assert_eq!(
                        rs.matches('{').count(),
                        rs.matches('}').count(),
                        "{}",
                        k.name
                    );
                    assert!(!rs.contains("std::"));
                }
                Err(_) => assert!(
                    matches!(
                        k.pattern,
                        Pattern::RaggedGemm { .. }
                            | Pattern::BlockSparseAttn { .. }
                            | Pattern::SparseAttnPull { .. }
                            | Pattern::TopK { .. }
                            | Pattern::SegmentReduce { .. }
                            | Pattern::Scan { .. }
                            | Pattern::SmallSpd { .. }
                    ),
                    "{}: emit_rust unexpectedly unsupported",
                    k.name
                ),
            }
        }
        let sched = TileSchedule::default();
        for (spec, needle) in [
            (ops::axpby(), "Node.isDiag"),
            (ops::lse_max(), "Node.redRow RedOp.max"),
            (ops::lse_row(), "Node.un UnOp.exp"),
            (ops::rms_norm(), "Node.un UnOp.rsqrt"),
            (ops::muon_norm(), "Node.un UnOp.rsqrt"),
            (ops::muon_mom(), "def muon_momKernel"),
            (
                ops::polya_step(),
                "def polya_stepKernel (m n : Nat) : Kernel :=",
            ),
            (ops::bgemm(false, false, false, sched), "Node.matmul "),
            (ops::bgemm(false, true, false, sched), "Node.matmulT "),
            (ops::bgemm(true, false, false, sched), "Node.matmulTN "),
            (ops::bgemm(true, false, true, sched), "Node.matmulTN "),
        ] {
            let lean = emit_lean(&spec).expect(&spec.name);
            assert!(
                lean.contains(needle),
                "{}: missing {needle} in:\n{lean}",
                spec.name
            );
        }
        assert!(
            emit_lean(&ops::lse_row())
                .unwrap()
                .contains("Node.un UnOp.log")
        );
        assert!(emit_lean(&ops::lbl_accum()).is_err());
        assert!(emit_lean(&ops::bgemm(true, true, false, sched)).is_err());
    }

    #[test]
    fn sparse_ref() {
        let (h, kvh, sq, sk, d, bs, sel_k, qb) = (
            4usize, 2usize, 8usize, 12usize, 4usize, 4usize, 3usize, 2usize,
        );
        let env = [
            ("heads", h as u32),
            ("kv_heads", kvh as u32),
            ("seq_q", sq as u32),
            ("seq_kv", sk as u32),
            ("head_dim", d as u32),
            ("block_size", bs as u32),
            ("sel_k", sel_k as u32),
            ("q_blocks", qb as u32),
        ];
        let q = ramp(h * sq * d, 0.3);
        let k = ramp(kvh * sk * d, 0.25);
        let v = ramp(kvh * sk * d, 0.2);
        let do_in = ramp(h * sq * d, 0.35);
        let sel = vec![0u32, 1, 1, 0, 1, 2];
        let cnt = vec![3u32, 3];
        let sched = TileSchedule::default();
        for causal in [false, true] {
            let mut u_attn = none(6);
            u_attn[3] = sel.clone();
            u_attn[4] = cnt.clone();
            let o_ref = run(
                &ops::sparse_attn(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                ],
                u_attn,
            );
            let mut u_lse = none(7);
            u_lse[3] = sel.clone();
            u_lse[4] = cnt.clone();
            let o_lse = run(
                &ops::sparse_lse(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                    vec![0.0; h * sq],
                ],
                u_lse,
            );
            for (g, w) in o_lse[5].iter().zip(&o_ref[5]) {
                assert!(close(*g, *w), "sparse_lse out mismatch causal={causal}");
            }
            let dot = run(
                &ops::flash_dot(),
                &[("ht", (h * sq) as u32), ("hd", d as u32)],
                &[],
                vec![o_lse[5].clone(), do_in.clone(), vec![0.0; h * sq]],
                none(3),
            );
            let mut u_pull = none(9);
            u_pull[4] = sel.clone();
            u_pull[5] = cnt.clone();
            let p_ref = run(
                &ops::sparse_pull(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    do_in.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                    vec![0.0; kvh * sk * d],
                    vec![0.0; kvh * sk * d],
                ],
                u_pull,
            );
            let mut u_bwd = none(11);
            u_bwd[4] = sel.clone();
            u_bwd[5] = cnt.clone();
            let p_bwd = run(
                &ops::sparse_bwd(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    do_in.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                    vec![0.0; kvh * sk * d],
                    vec![0.0; kvh * sk * d],
                    o_lse[6].clone(),
                    dot[2].clone(),
                ],
                u_bwd,
            );
            for idx in [6usize, 7, 8] {
                for (g, w) in p_bwd[idx].iter().zip(&p_ref[idx]) {
                    assert!(
                        close(*g, *w),
                        "sparse_bwd buf {idx} causal={causal}: {g} vs {w}"
                    );
                }
            }
            let mut u_hbwd = none(11);
            u_hbwd[4] = sel.clone();
            u_hbwd[5] = cnt.clone();
            let p_hbwd = run(
                &ops::sparse_hbwd(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    do_in.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                    vec![0.0; h * sk * d],
                    vec![0.0; h * sk * d],
                    o_lse[6].clone(),
                    dot[2].clone(),
                ],
                u_hbwd,
            );
            let p_sum = run(
                &ops::gqa_sum(),
                &[
                    ("outer", kvh as u32),
                    ("reduce", (h / kvh) as u32),
                    ("inner", (sk * d) as u32),
                ],
                &[],
                vec![
                    p_hbwd[7].clone(),
                    p_hbwd[8].clone(),
                    vec![0.0; kvh * sk * d],
                    vec![0.0; kvh * sk * d],
                ],
                none(4),
            );
            for (g, w) in p_hbwd[6].iter().zip(&p_ref[6]) {
                assert!(close(*g, *w), "sparse_hbwd dq causal={causal}: {g} vs {w}");
            }
            for (g, w) in p_sum[2].iter().zip(&p_ref[7]) {
                assert!(close(*g, *w), "sparse_hbwd dk causal={causal}: {g} vs {w}");
            }
            for (g, w) in p_sum[3].iter().zip(&p_ref[8]) {
                assert!(close(*g, *w), "sparse_hbwd dv causal={causal}: {g} vs {w}");
            }
        }
    }
}
