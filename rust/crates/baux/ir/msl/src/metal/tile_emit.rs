//! Direct executable Metal 4 MSL lowering from a solved [`TileGraph`].
//!
//! Dispatches direct-global tiled GEMMs through [`metal_gemm`] (`matmul2d` +
//! `planar_snake` + `0 B` SMEM) and lowers multi-op graphs (`flash_graph`,
//! `polar_graph`) through hardware `matmul2d` over `tensor_inline` threadgroup
//! views plus `[ZHS+26]` Horner FMA `exp2`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::super::layout::MemorySpace;
use super::super::uop::{BinOp, DType, Dim, Expr, ReduceOp, UnOp};
use super::tile_gemm::{HEAD, HEAD_TOPS, emit_gemm, match_gemm};
use ::tiles::tile::{TileGraph, TileOp, TileTarget, TileType, TileVal, check_regs, solve_layouts};

/// Compiled Metal 4 kernel artifact generated directly from a [`TileGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalTile {
    pub name: String,
    pub msl: String,
    pub groups: [u32; 3],
    pub threads: u32,
    pub smem_bytes: u32,
    pub peak_regs: u32,
}

pub(super) fn shape_2d(ty: &TileType) -> (u32, u32) {
    match ty.shape.as_slice() {
        [r, c] => (*r, *c),
        [r] => (*r, 1),
        _ => (1, 1),
    }
}

pub(super) fn msl_dtype(dt: DType) -> &'static str {
    match dt {
        DType::Bf16 => "bfloat",
        DType::F16 => "half",
        _ => "float",
    }
}

pub(super) fn env_dim(env: &[(&str, u32)], key: &str) -> Option<u32> {
    env.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

fn msl_un(op: UnOp, x: &str, poly: bool) -> String {
    match op {
        UnOp::Neg => format!("(-({x}))"),
        UnOp::Abs => format!("fabs({x})"),
        UnOp::Sqrt => format!("sqrt({x})"),
        UnOp::Rsqrt => format!("rsqrt({x})"),
        UnOp::Exp if poly => format!("baux_exp2_fma(({x}) * 1.44269504f)"),
        UnOp::Exp => format!("exp({x})"),
        UnOp::Log => format!("log({x})"),
        UnOp::Tanh => format!("tanh({x})"),
        UnOp::ToF32 => format!("float({x})"),
        UnOp::ToF16 => format!("float(half({x}))"),
    }
}

fn msl_bin(op: BinOp, x: &str, y: &str) -> String {
    match op {
        BinOp::Add => format!("(({x}) + ({y}))"),
        BinOp::Sub => format!("(({x}) - ({y}))"),
        BinOp::Mul => format!("(({x}) * ({y}))"),
        BinOp::Div => format!("(({x}) / ({y}))"),
        BinOp::Max => format!("fmax({x}, {y})"),
        BinOp::Min => format!("fmin({x}, {y})"),
    }
}

fn msl_expr(e: &Expr, in_names: &[String], use_poly_exp2: bool) -> String {
    match e {
        Expr::ConstF32(v) => format!("({v:.8e}f)"),
        Expr::ConstU32(v) => format!("({v}.0f)"),
        Expr::BufElem(i) | Expr::BufRowCol(i) => in_names[*i].clone(),
        Expr::Param(i) => format!("p_args[{i}]"),
        Expr::Un(op, a) => msl_un(*op, &msl_expr(a, in_names, use_poly_exp2), use_poly_exp2),
        Expr::Bin(op, a, b) => msl_bin(
            *op,
            &msl_expr(a, in_names, use_poly_exp2),
            &msl_expr(b, in_names, use_poly_exp2),
        ),
        Expr::Fma(a, b, c) => format!(
            "fma({}, {}, {})",
            msl_expr(a, in_names, use_poly_exp2),
            msl_expr(b, in_names, use_poly_exp2),
            msl_expr(c, in_names, use_poly_exp2)
        ),
        Expr::Select(c, t, f) => format!(
            "(({}) > 0.0f ? ({}) : ({}))",
            msl_expr(c, in_names, use_poly_exp2),
            msl_expr(t, in_names, use_poly_exp2),
            msl_expr(f, in_names, use_poly_exp2)
        ),
        _ => String::from("0.0f"),
    }
}

fn mma_hwok(m: u32, n: u32, k: u32) -> bool {
    m >= 8
        && n >= 8
        && k >= 8
        && m <= 64
        && n <= 64
        && m.is_multiple_of(8)
        && n.is_multiple_of(8)
        && k.is_multiple_of(8)
}

fn has_hwmma(g: &TileGraph, ops: &[TileOp]) -> bool {
    for op in ops {
        match op {
            TileOp::Mma {
                dst, lhs, trans_a, ..
            } => {
                let (m, n) = shape_2d(g.ty(*dst));
                let (lr, lc) = shape_2d(g.ty(*lhs));
                if mma_hwok(m, n, if *trans_a { lr } else { lc }) {
                    return true;
                }
            }
            TileOp::ProfileRegion { body, .. } => {
                if has_hwmma(g, body) {
                    return true;
                }
            }
            TileOp::WarpMap(roles) if roles.iter().any(|(_, b)| has_hwmma(g, b)) => {
                return true;
            }
            TileOp::RangeLoop { roles, .. } | TileOp::StageLoop { roles, .. }
                if roles.iter().any(|(_, b)| has_hwmma(g, b)) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn emit_copy(g: &TileGraph, src: TileVal, dst: TileVal, indent: &str, out: &mut String) {
    let (r, c) = shape_2d(g.ty(dst));
    let n = r * c;
    let s_name = g.ty(src).name;
    let d_name = g.ty(dst).name;
    out.push_str(&format!(
        "{indent}for (uint idx = tid; idx < {n}u; idx += tpg) {{ {d_name}[idx] = float({s_name}[idx]); }}\n\
         {indent}threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    ));
}

fn addr_space(sp: MemorySpace) -> &'static str {
    if sp == MemorySpace::Global {
        "device"
    } else {
        "threadgroup"
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_mma(
    g: &TileGraph,
    dst: TileVal,
    lhs: TileVal,
    rhs: TileVal,
    acc: Option<TileVal>,
    flags: [bool; 3],
    nsg: u32,
    indent: &str,
    out: &mut String,
) {
    let [ta, tb, relax] = flags;
    let (m, n) = shape_2d(g.ty(dst));
    let (lr, lc) = shape_2d(g.ty(lhs));
    let (rr, rc) = shape_2d(g.ty(rhs));
    let k = if ta { lr } else { lc };
    let (dn, ln, rn) = (g.ty(dst).name, g.ty(lhs).name, g.ty(rhs).name);
    if mma_hwok(m, n, k) {
        if let Some(av) = acc
            && av != dst
        {
            emit_copy(g, av, dst, indent, out);
        }
        let mode = if acc.is_some() {
            "matmul2d_descriptor::mode::multiply_accumulate"
        } else {
            "matmul2d_descriptor::mode::multiply"
        };
        out.push_str(&format!(
            "{indent}{{\n\
             {indent}    constexpr auto d_m = matmul2d_descriptor({m}, {n}, {k}, {ta}, {tb}, {relax}, {mode});\n\
             {indent}    matmul2d<d_m, execution_simdgroups<{nsg}>> op_m;\n\
             {indent}    auto a_t = tensor<{} float, dextents<int32_t, 2>, tensor_inline>({ln}, dextents<int32_t, 2>{{{lc}, {lr}}});\n\
             {indent}    auto b_t = tensor<{} float, dextents<int32_t, 2>, tensor_inline>({rn}, dextents<int32_t, 2>{{{rc}, {rr}}});\n\
             {indent}    auto c_t = tensor<{} float, dextents<int32_t, 2>, tensor_inline>({dn}, dextents<int32_t, 2>{{{n}, {m}}});\n\
             {indent}    op_m.run(a_t, b_t, c_t);\n\
             {indent}}}\n\
             {indent}threadgroup_barrier(mem_flags::mem_threadgroup);\n",
            addr_space(g.ty(lhs).space),
            addr_space(g.ty(rhs).space),
            addr_space(g.ty(dst).space),
        ));
        return;
    }
    let init = acc.map_or_else(
        || String::from("0.0f"),
        |a| format!("float({}[idx])", g.ty(a).name),
    );
    let a_idx = if ta {
        format!("p * {lc}u + r")
    } else {
        format!("r * {lc}u + p")
    };
    let b_idx = if tb {
        format!("c * {rc}u + p")
    } else {
        format!("p * {rc}u + c")
    };
    out.push_str(&format!(
        "{indent}for (uint idx = tid; idx < {}u; idx += tpg) {{\n\
         {indent}    uint r = idx / {n}u; uint c = idx % {n}u;\n\
         {indent}    float acc_v = {init};\n\
         {indent}    for (uint p = 0u; p < {k}u; ++p) {{\n\
         {indent}        acc_v = fma(float({ln}[{a_idx}]), float({rn}[{b_idx}]), acc_v);\n\
         {indent}    }}\n\
         {indent}    {dn}[idx] = acc_v;\n\
         {indent}}}\n\
         {indent}threadgroup_barrier(mem_flags::mem_threadgroup);\n",
        m * n
    ));
}

fn emit_reduce(
    g: &TileGraph,
    dst: TileVal,
    src: TileVal,
    axis: usize,
    op: ReduceOp,
    indent: &str,
    out: &mut String,
) {
    let (r, c) = shape_2d(g.ty(src));
    let (dn, sn) = (g.ty(dst).name, g.ty(src).name);
    let (init, step) = match op {
        ReduceOp::Sum => ("0.0f", "acc_v + float(val)"),
        ReduceOp::Max => ("-INFINITY", "fmax(acc_v, float(val))"),
        ReduceOp::Min => ("INFINITY", "fmin(acc_v, float(val))"),
    };
    let (outer, inner, idx_expr) = if axis == 1 {
        (r, c, format!("o * {c}u + i"))
    } else {
        (c, r, format!("i * {c}u + o"))
    };
    out.push_str(&format!(
        "{indent}for (uint o = tid; o < {outer}u; o += tpg) {{\n\
         {indent}    float acc_v = {init};\n\
         {indent}    for (uint i = 0u; i < {inner}u; ++i) {{\n\
         {indent}        float val = float({sn}[{idx_expr}]);\n\
         {indent}        acc_v = {step};\n\
         {indent}    }}\n\
         {indent}    {dn}[o] = acc_v;\n\
         {indent}}}\n\
         {indent}threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    ));
}

fn emit_map(
    g: &TileGraph,
    dst: TileVal,
    inputs: &[TileVal],
    expr: &Expr,
    indent: &str,
    out: &mut String,
) {
    let (dr, dc) = shape_2d(g.ty(dst));
    let dn = g.ty(dst).name;
    let use_poly = g.hints.exp2_fma_frac > 0.0;
    let mut in_exprs = Vec::with_capacity(inputs.len());
    for &v in inputs {
        let (r, c) = shape_2d(g.ty(v));
        let vn = g.ty(v).name;
        let ri = if r == 1 {
            String::from("0u")
        } else {
            format!("(r % {r}u)")
        };
        let ci = if c == 1 {
            String::from("0u")
        } else {
            format!("(c % {c}u)")
        };
        in_exprs.push(format!("float({vn}[{ri} * {c}u + {ci}])"));
    }
    let body = msl_expr(expr, &in_exprs, use_poly);
    out.push_str(&format!(
        "{indent}for (uint idx = tid; idx < {}u; idx += tpg) {{\n\
         {indent}    uint r = idx / {dc}u; uint c = idx % {dc}u;\n\
         {indent}    {dn}[idx] = {body};\n\
         {indent}}}\n\
         {indent}threadgroup_barrier(mem_flags::mem_threadgroup);\n",
        dr * dc
    ));
}

fn emit_cast(g: &TileGraph, dst: TileVal, src: TileVal, to: DType, indent: &str, out: &mut String) {
    let (r, c) = shape_2d(g.ty(dst));
    let (dn, sn, cast) = (g.ty(dst).name, g.ty(src).name, msl_dtype(to));
    out.push_str(&format!(
        "{indent}for (uint idx = tid; idx < {}u; idx += tpg) {{ {dn}[idx] = float({cast}({sn}[idx])); }}\n\
         {indent}threadgroup_barrier(mem_flags::mem_threadgroup);\n",
        r * c
    ));
}

fn emit_ops(
    g: &TileGraph,
    ops: &[TileOp],
    env: &[(&str, u32)],
    nsg: u32,
    indent: &str,
    out: &mut String,
) {
    for op in ops {
        match op {
            TileOp::AsyncCopy { src, dst, .. }
            | TileOp::Relayout { src, dst }
            | TileOp::RemoteSend { src, dst, .. } => emit_copy(g, *src, *dst, indent, out),
            TileOp::Mma {
                dst,
                lhs,
                rhs,
                acc,
                trans_a,
                trans_b,
                relax_fp,
            } => emit_mma(
                g,
                *dst,
                *lhs,
                *rhs,
                *acc,
                [*trans_a, *trans_b, *relax_fp],
                nsg,
                indent,
                out,
            ),
            TileOp::Reduce { dst, src, axis, op } => {
                emit_reduce(g, *dst, *src, *axis, *op, indent, out);
            }
            TileOp::Map { dst, inputs, expr } => emit_map(g, *dst, inputs, expr, indent, out),
            TileOp::Cast { dst, src, to } => emit_cast(g, *dst, *src, *to, indent, out),
            TileOp::ProfileRegion { body, .. } => emit_ops(g, body, env, nsg, indent, out),
            TileOp::WarpMap(roles) => {
                for (_, body) in roles {
                    emit_ops(g, body, env, nsg, indent, out);
                }
            }
            TileOp::Gather { .. } | TileOp::Select { .. } | TileOp::RangeLoop { .. } => {
                // Emitted once indirect/select TileGraph lowering migrates off
                // legacy templates.
            }
            TileOp::StageLoop {
                label,
                trip_dim,
                step,
                roles,
                ..
            } => {
                let trip = match trip_dim {
                    Dim::Lit(n) => format!("{n}u"),
                    Dim::Sym(s) => {
                        env_dim(env, s).map_or_else(|| format!("{s}_dim"), |v| format!("{v}u"))
                    }
                    Dim::Var(i) => env
                        .get(*i as usize)
                        .map_or_else(|| format!("dim_{i}"), |(_, v)| format!("{v}u")),
                };
                out.push_str(&format!(
                    "{indent}for (uint iv_{label} = 0u; iv_{label} < {trip}; iv_{label} += {}u) {{\n",
                    (*step).max(1)
                ));
                let inner = format!("{indent}    ");
                for (_, body) in roles {
                    emit_ops(g, body, env, nsg, &inner, out);
                }
                out.push_str(&format!("{indent}}}\n"));
            }
        }
    }
}

/// Lower a [`TileGraph`] through [`solve_layouts`] and [`check_regs`] directly
/// to runnable Apple Metal 4 MSL (`mpp::tensor_ops::matmul2d`).
pub fn emit_metal(
    g: &TileGraph,
    target: TileTarget,
    env: &[(&str, u32)],
) -> Result<MetalTile, String> {
    let sol = solve_layouts(g, target)?;
    let regs = check_regs(g, target)?;
    let threads = target.threads();
    if let Some(gd) = match_gemm(g) {
        return Ok(emit_gemm(g, &gd, env, threads, regs.peak_regs));
    }

    let nsg = (threads / 32).max(1);
    let head = if has_hwmma(g, &g.ops) {
        HEAD_TOPS
    } else {
        HEAD
    };
    let mut msl = format!(
        "{head}\n\
         static inline float baux_exp2_fma(float x) {{\n\
         \x20   float xc = clamp(x, -126.0f, 126.0f);\n\
         \x20   float fl = floor(xc);\n\
         \x20   float f = xc - fl;\n\
         \x20   float poly = fma(f, fma(f, fma(f, 0.07706704f, 0.22764499f), 0.6951168f), 1.0f);\n\
         \x20   return poly * as_type<float>((uint(int(fl) + 127)) << 23);\n\
         }}\n\n"
    );

    msl.push_str(&format!("kernel void {}(\n", g.name));
    let mut slot = 0u32;
    for ty in &g.values {
        if ty.space == MemorySpace::Global {
            msl.push_str(&format!(
                "    device float* {} [[buffer({slot})]],\n",
                ty.name
            ));
            slot += 1;
        }
    }
    msl.push_str(&format!(
        "    constant float* p_args [[buffer({slot})]],\n\
         \x20   uint tid [[thread_index_in_threadgroup]],\n\
         \x20   uint tpg [[threads_per_threadgroup]]) {{\n\
         \x20   (void)p_args;\n"
    ));

    let mut tg_bytes = sol.shared_plan.total_bytes;
    for ty in &g.values {
        if ty.space != MemorySpace::Global {
            let (r, c) = shape_2d(ty);
            let n = (r * c).max(1);
            let init_v = if ty.name == "m_i" { "-1.0e30f" } else { "0.0f" };
            msl.push_str(&format!(
                "    threadgroup float {}[{n}];\n\
                 \x20   for (uint idx = tid; idx < {n}u; idx += tpg) {{ {}[idx] = {init_v}; }}\n",
                ty.name, ty.name
            ));
            tg_bytes += n * 4;
        }
    }
    msl.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    emit_ops(g, &g.ops, env, nsg, "    ", &mut msl);
    msl.push_str("}\n");

    Ok(MetalTile {
        name: g.name.to_string(),
        msl,
        groups: [1, 1, 1],
        threads,
        smem_bytes: tg_bytes,
        peak_regs: regs.peak_regs,
    })
}
