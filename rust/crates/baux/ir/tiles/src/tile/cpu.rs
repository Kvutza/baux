//! Direct `#![no_std]` CPU reference executor for [`TileGraph`].
//!
//! Evaluates the exact 6 composable tile primitives (`AsyncCopy`, `Mma`,
//! `Reduce`, `Map`, `Cast`, `Relayout`) and `StageLoop` directly on host
//! buffers so every `TileGraph` algorithm and rewrite pass is verified
//! numerically before Metal 4 or CUDA TileIR compilation.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{BinOp, DType, Dim, Expr, ReduceOp, UnOp};
use super::graph::{TileGraph, TileOp, TileType, TileVal};
use semantics::real::Real;

fn round_dtype(v: f32, dt: DType) -> f32 {
    match dt {
        DType::Bf16 => {
            let bits = v.to_bits();
            let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
            f32::from_bits(round & 0xffff_0000)
        }
        DType::F16 => {
            let h = half_f16(v);
            f16_f32(h)
        }
        _ => v,
    }
}

fn half_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn f16_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        let e = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | e | (mant << 13))
    }
}

/// Degree-3 Sollya minimax Horner polynomial emulation of `2^x` (`[ZHS+26]`,
/// Table `tab:ex2_accuracy`: max rel err `8.77e-5` FP32, `<= 1` BF16 ULP).
pub fn exp2_cubic(x: f32) -> f32 {
    let xc = x.clamp(-126.0, 126.0);
    let fi = xc as i32;
    let fl = if (fi as f32) > xc {
        (fi - 1) as f32
    } else {
        fi as f32
    };
    let f = xc - fl;
    // Exact Remez minimax coefficients on [0, 1] with p0 = 1.0 ([ZHS+26] deg-3:
    // max_rel = 8.56e-5).
    let poly = 1.0f32 + f * (0.695_116_8f32 + f * (0.227_645f32 + f * 0.077_067_04f32));
    let scale = f32::from_bits(((fl as i32 + 127) as u32) << 23);
    poly * scale
}

fn eval_un(op: UnOp, x: f32) -> f32 {
    match op {
        UnOp::Neg => -x,
        UnOp::Abs => x.abs(),
        UnOp::Sqrt => Real::sqrt(x),
        UnOp::Rsqrt => 1.0 / Real::sqrt(x),
        UnOp::Exp => Real::exp(x),
        UnOp::Log => Real::ln(x),
        UnOp::Tanh => {
            let e = Real::exp(2.0 * x.clamp(-20.0, 20.0));
            (e - 1.0) / (e + 1.0)
        }
        UnOp::ToF32 => x,
        UnOp::ToF16 => round_dtype(x, DType::F16),
    }
}

fn eval_bin(op: BinOp, x: f32, y: f32) -> f32 {
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => x / y,
        BinOp::Max => x.max(y),
        BinOp::Min => x.min(y),
    }
}

fn eval_let(
    slot: u32,
    rhs: &Expr,
    body: &Expr,
    inputs: &[f32],
    params: &[f32],
    env: &[f32],
) -> f32 {
    let val = eval_expr(rhs, inputs, params, env);
    let idx = slot as usize;
    let mut next = env.to_vec();
    if idx >= next.len() {
        next.resize(idx + 1, 0.0);
    }
    next[idx] = val;
    eval_expr(body, inputs, params, &next)
}

fn eval_expr(e: &Expr, inputs: &[f32], params: &[f32], env: &[f32]) -> f32 {
    match e {
        Expr::ConstF32(v) => *v,
        Expr::ConstU32(v) => *v as f32,
        Expr::BufElem(i) | Expr::BufRowCol(i) => inputs.get(*i).copied().unwrap_or(0.0),
        Expr::Param(i) => params.get(*i).copied().unwrap_or(0.0),
        Expr::Var(i) => env.get(*i as usize).copied().unwrap_or(0.0),
        Expr::Un(op, a) => eval_un(*op, eval_expr(a, inputs, params, env)),
        Expr::Bin(op, a, b) => eval_bin(
            *op,
            eval_expr(a, inputs, params, env),
            eval_expr(b, inputs, params, env),
        ),
        Expr::Fma(a, b, c) => {
            eval_expr(a, inputs, params, env) * eval_expr(b, inputs, params, env)
                + eval_expr(c, inputs, params, env)
        }
        Expr::Select(c, t, f) => {
            if eval_expr(c, inputs, params, env) > 0.0 {
                eval_expr(t, inputs, params, env)
            } else {
                eval_expr(f, inputs, params, env)
            }
        }
        Expr::Let(slot, rhs, body) => eval_let(*slot, rhs, body, inputs, params, env),
        _ => 0.0,
    }
}

fn shape_elems(ty: &TileType) -> usize {
    ty.shape
        .iter()
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1)
}

fn shape_2d(ty: &TileType) -> (usize, usize) {
    match ty.shape.as_slice() {
        [r, c] => (*r as usize, *c as usize),
        [r] => (*r as usize, 1),
        _ => (1, 1),
    }
}

fn run_mma(
    g: &TileGraph,
    vals: &mut [Vec<f32>],
    dst: TileVal,
    lhs: TileVal,
    rhs: TileVal,
    acc: Option<TileVal>,
    trans: (bool, bool),
) {
    let (m, n) = shape_2d(g.ty(dst));
    let (lr, lc) = shape_2d(g.ty(lhs));
    let (_, rc) = shape_2d(g.ty(rhs));
    let k = if trans.0 { lr } else { lc };
    let a = vals[lhs.0 as usize].clone();
    let b = vals[rhs.0 as usize].clone();
    let mut out = match acc {
        Some(av) => vals[av.0 as usize].clone(),
        None => vec![0.0f32; m * n],
    };
    out.resize(m * n, 0.0);
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                let av = if trans.0 {
                    a[p * lc + i]
                } else {
                    a[i * lc + p]
                };
                let bv = if trans.1 {
                    b[j * rc + p]
                } else {
                    b[p * rc + j]
                };
                sum += av * bv;
            }
            out[i * n + j] += sum;
        }
    }
    vals[dst.0 as usize] = out;
}

fn run_reduce(
    g: &TileGraph,
    vals: &mut [Vec<f32>],
    dst: TileVal,
    src: TileVal,
    axis: usize,
    op: ReduceOp,
) {
    let (r, c) = shape_2d(g.ty(src));
    let s = &vals[src.0 as usize];
    let init = match op {
        ReduceOp::Sum => 0.0f32,
        ReduceOp::Max => f32::NEG_INFINITY,
        ReduceOp::Min => f32::INFINITY,
    };
    let fold = |a: f32, b: f32| match op {
        ReduceOp::Sum => a + b,
        ReduceOp::Max => a.max(b),
        ReduceOp::Min => a.min(b),
    };
    let out = if axis == 1 {
        (0..r)
            .map(|i| (0..c).fold(init, |acc, j| fold(acc, s[i * c + j])))
            .collect()
    } else {
        (0..c)
            .map(|j| (0..r).fold(init, |acc, i| fold(acc, s[i * c + j])))
            .collect()
    };
    vals[dst.0 as usize] = out;
}

fn run_map(
    g: &TileGraph,
    vals: &mut [Vec<f32>],
    dst: TileVal,
    inputs: &[TileVal],
    expr: &Expr,
    params: &[f32],
) {
    let (dr, dc) = shape_2d(g.ty(dst));
    let snap: Vec<(usize, usize, Vec<f32>)> = inputs
        .iter()
        .map(|&v| {
            let (r, c) = shape_2d(g.ty(v));
            (r, c, vals[v.0 as usize].clone())
        })
        .collect();
    let mut out = vec![0.0f32; dr * dc];
    let mut args = vec![0.0f32; inputs.len()];
    for i in 0..dr {
        for j in 0..dc {
            for (k, (r, c, data)) in snap.iter().enumerate() {
                let ri = if *r == 1 { 0 } else { i % *r };
                let ci = if *c == 1 { 0 } else { j % *c };
                args[k] = data[ri * *c + ci];
            }
            out[i * dc + j] = eval_expr(expr, &args, params, &[]);
        }
    }
    vals[dst.0 as usize] = out;
}

fn resolve_trip(dim: Dim, env: &[(&str, u32)]) -> Result<u32, String> {
    match dim {
        Dim::Lit(n) => Ok(n),
        Dim::Sym(s) => env
            .iter()
            .find(|(k, _)| *k == s)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("missing symbolic trip_dim '{s}'")),
        Dim::Var(i) => env
            .get(i as usize)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("missing var trip_dim {i}")),
    }
}

fn run_ops(
    g: &TileGraph,
    ops: &[TileOp],
    vals: &mut [Vec<f32>],
    params: &[f32],
    env: &[(&str, u32)],
) -> Result<(), String> {
    for op in ops {
        match op {
            TileOp::AsyncCopy { src, dst, .. } | TileOp::Relayout { src, dst } => {
                vals[dst.0 as usize] = vals[src.0 as usize].clone();
            }
            TileOp::Mma {
                dst,
                lhs,
                rhs,
                acc,
                trans_a,
                trans_b,
                ..
            } => run_mma(g, vals, *dst, *lhs, *rhs, *acc, (*trans_a, *trans_b)),
            TileOp::Reduce { dst, src, axis, op } => run_reduce(g, vals, *dst, *src, *axis, *op),
            TileOp::Map { dst, inputs, expr } => run_map(g, vals, *dst, inputs, expr, params),
            TileOp::Cast { dst, src, to } => {
                vals[dst.0 as usize] = vals[src.0 as usize]
                    .iter()
                    .map(|&v| round_dtype(v, *to))
                    .collect();
            }
            TileOp::ProfileRegion { body, .. } => run_ops(g, body, vals, params, env)?,
            TileOp::WarpMap(roles) => {
                for (_, body) in roles {
                    run_ops(g, body, vals, params, env)?;
                }
            }
            TileOp::Gather { .. } => {
                return Err(format!("{}: CPU TileGraph Gather not yet lowered", g.name));
            }
            TileOp::Select { .. } => {
                return Err(format!("{}: CPU TileGraph Select not yet lowered", g.name));
            }
            TileOp::RangeLoop { .. } => {
                return Err(format!(
                    "{}: CPU TileGraph RangeLoop not yet lowered",
                    g.name
                ));
            }
            TileOp::StageLoop {
                trip_dim,
                step,
                roles,
                ..
            } => {
                let trip = resolve_trip(*trip_dim, env)?;
                let mut iv = 0u32;
                while iv < trip {
                    for (_, body) in roles {
                        run_ops(g, body, vals, params, env)?;
                    }
                    iv += (*step).max(1);
                }
            }
            TileOp::RemoteSend { src, dst, .. } => {
                vals[dst.0 as usize] = vals[src.0 as usize].clone();
            }
        }
    }
    Ok(())
}

/// Execute `g` directly on CPU over initial tile buffers `init` (one `Vec<f32>`
/// per `TileVal`, empty entries auto-zeroed to `shape_elems`), returning all
/// final `TileVal` buffers.
pub fn eval_cpu(
    g: &TileGraph,
    init: &[Vec<f32>],
    params: &[f32],
    env: &[(&str, u32)],
) -> Result<Vec<Vec<f32>>, String> {
    let mut vals = Vec::with_capacity(g.values.len());
    for (idx, ty) in g.values.iter().enumerate() {
        let n = shape_elems(ty);
        if let Some(buf) = init.get(idx)
            && !buf.is_empty()
        {
            vals.push(buf.clone());
        } else if ty.name == "m_i" {
            vals.push(vec![-1.0e30f32; n]);
        } else {
            vals.push(vec![0.0f32; n]);
        }
    }
    run_ops(g, &g.ops, &mut vals, params, env)?;
    Ok(vals)
}
