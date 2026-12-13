//! Multi-tile Apple Metal 4 `mpp::tensor_ops::matmul2d` lowering for
//! direct-global tiled GEMM [`TileGraph`]s (`0 B` SMEM, `planar_snake` L2
//! swizzling).

use alloc::format;
use alloc::string::{String, ToString};

use super::super::layout::MemorySpace;
use super::super::uop::{DType, Dim, Expr, KernelSpec, Pattern};
use super::graph::{TileGraph, TileOp, TileVal};
use super::metal::{MetalTile, env_dim, msl_dtype, shape_2d};

pub(super) const HEAD_TOPS: &str = include_str!("../prelude_tops.metal");
pub(crate) const HEAD: &str = include_str!("../prelude.metal");
const SNAKE: &str = include_str!("../snake.metal");

fn resolve_dim(d: Dim, env: &[(&str, u32)]) -> Option<u32> {
    match d {
        Dim::Lit(n) => Some(n),
        Dim::Sym(s) => env_dim(env, s),
        Dim::Var(i) => env.get(i as usize).map(|(_, v)| *v),
    }
}

fn tops_dt(dt: DType) -> bool {
    matches!(dt, DType::F16 | DType::Bf16 | DType::F32)
}

pub(crate) struct GemmDesc {
    pub(super) lhs: TileVal,
    pub(super) rhs: TileVal,
    pub(super) dst: TileVal,
    pub(super) bm: u32,
    pub(super) bn: u32,
    pub(super) bk: u32,
    pub(super) trip: Dim,
    pub(super) op: super::super::uop::GemmOp,
    pub(super) fp: super::super::uop::FpMode,
}

pub(crate) fn match_gemm(g: &TileGraph) -> Option<GemmDesc> {
    let [
        TileOp::StageLoop {
            trip_dim,
            step,
            roles,
            ..
        },
        TileOp::AsyncCopy { src, dst, .. },
    ] = g.ops.as_slice()
    else {
        return None;
    };
    let [(_, body)] = roles.as_slice() else {
        return None;
    };
    let [
        TileOp::Mma {
            dst: m_dst,
            lhs,
            rhs,
            acc: Some(m_acc),
            trans_a,
            trans_b,
            relax_fp,
        },
    ] = body.as_slice()
    else {
        return None;
    };
    if m_dst != src || m_acc != src {
        return None;
    }
    let (lt, rt, ct) = (g.ty(*lhs), g.ty(*rhs), g.ty(*dst));
    if lt.space != MemorySpace::Global
        || rt.space != MemorySpace::Global
        || ct.space != MemorySpace::Global
    {
        return None;
    }
    if !tops_dt(lt.dtype) || !tops_dt(rt.dtype) || !tops_dt(ct.dtype) {
        return None;
    }
    if (lt.dtype == DType::F32 || rt.dtype == DType::F32) && ct.dtype != DType::F32 {
        return None;
    }
    let (bm, bn) = shape_2d(ct);
    let bk = *step;
    if bm < 8 || bn < 8 || bk < 8 || !bm.is_multiple_of(8) || !bn.is_multiple_of(8) {
        return None;
    }
    Some(GemmDesc {
        lhs: *lhs,
        rhs: *rhs,
        dst: *dst,
        bm,
        bn,
        bk,
        trip: *trip_dim,
        op: super::super::uop::GemmOp::from_trans(*trans_a, *trans_b),
        fp: super::super::uop::FpMode::from_relax(*relax_fp),
    })
}

struct Exts {
    a_ext: &'static str,
    a_fast: String,
    a_slow: &'static str,
    b_ext: &'static str,
    b_fast: String,
    b_slow: &'static str,
}

fn gemm_exts(ta: bool, tb: bool, bm: u32, bn: u32) -> Exts {
    let (a_ext, a_fast, a_slow) = if ta {
        (
            "dextents<int32_t, 2>{int32_t(M), int32_t(K)}",
            format!("a.slice<{bm}, dynamic_extent>(int32_t(m0), 0)"),
            "a.slice(int32_t(m0), 0)",
        )
    } else {
        (
            "dextents<int32_t, 2>{int32_t(K), int32_t(M)}",
            format!("a.slice<dynamic_extent, {bm}>(0, int32_t(m0))"),
            "a.slice(0, int32_t(m0))",
        )
    };
    let (b_ext, b_fast, b_slow) = if tb {
        (
            "dextents<int32_t, 2>{int32_t(K), int32_t(N)}",
            format!("b.slice<dynamic_extent, {bn}>(0, int32_t(n0))"),
            "b.slice(0, int32_t(n0))",
        )
    } else {
        (
            "dextents<int32_t, 2>{int32_t(N), int32_t(K)}",
            format!("b.slice<{bn}, dynamic_extent>(int32_t(n0), 0)"),
            "b.slice(int32_t(n0), 0)",
        )
    };
    Exts {
        a_ext,
        a_fast,
        a_slow,
        b_ext,
        b_fast,
        b_slow,
    }
}

fn sl_k(name: &str, dim: u32, bk: u32, trans: bool, k_off: &str, coord: &str) -> String {
    if trans {
        format!("{name}.slice<{dim}, {bk}>(int32_t({coord}), int32_t({k_off}))")
    } else {
        format!("{name}.slice<{bk}, {dim}>(int32_t({k_off}), int32_t({coord}))")
    }
}

fn sl_tail(name: &str, dim: u32, trans: bool, k_off: &str, coord: &str) -> String {
    if trans {
        format!("{name}.slice<{dim}, dynamic_extent>(int32_t({coord}), int32_t({k_off}))")
    } else {
        format!("{name}.slice<dynamic_extent, {dim}>(int32_t({k_off}), int32_t({coord}))")
    }
}

fn tops_coord(spec: &KernelSpec, bm: u32, bn: u32) -> String {
    let sc = spec.schedule;
    if sc.swizzle_log == 0 && !sc.minor_m {
        return format!("    uint n0 = tg.x * {bn}u; uint m0 = tg.y * {bm}u;\n");
    }
    let sw_lim = if sc.swizzle_log == 0 {
        4u32
    } else {
        1u32 << sc.swizzle_log.min(3)
    };
    let minor_m = if sc.minor_m { "true" } else { "false" };
    format!(
        "    uint nx = (N + {bn}u - 1u) / {bn}u; uint ny = (M + {bm}u - 1u) / {bm}u;\n\
         \x20   uint2 rc = planar_snake(tg.y * nx + tg.x, ny, nx, {minor_m}, {sw_lim}u);\n\
         \x20   uint m0 = rc.x * {bm}u; uint n0 = rc.y * {bn}u;\n"
    )
}

fn k_body(gd: &GemmDesc, ex: &Exts, nsg: u32, relax: &str) -> (String, String, String) {
    let (bm, bn, bk) = (gd.bm, gd.bn, gd.bk);
    let (ta, tb) = gd.op.trans();
    let decls = format!(
        "    constexpr auto desc = matmul2d_descriptor({bm}, {bn}, {bk}, {ta}, {tb}, {relax}, matmul2d_descriptor::mode::multiply);\n\
         \x20   constexpr auto desc_acc = matmul2d_descriptor({bm}, {bn}, {bk}, {ta}, {tb}, {relax}, matmul2d_descriptor::mode::multiply_accumulate);\n\
         \x20   constexpr auto desc_tail = matmul2d_descriptor({bm}, {bn}, static_cast<int>(dynamic_extent), {ta}, {tb}, {relax}, matmul2d_descriptor::mode::multiply_accumulate);\n\
         \x20   constexpr auto desc_slow = matmul2d_descriptor({bm}, {bn}, static_cast<int>(dynamic_extent), {ta}, {tb}, {relax}, matmul2d_descriptor::mode::multiply);\n\
         \x20   matmul2d<desc, execution_simdgroups<{nsg}>> op;\n\
         \x20   matmul2d<desc_acc, execution_simdgroups<{nsg}>> op_acc;\n\
         \x20   matmul2d<desc_tail, execution_simdgroups<{nsg}>> op_tail;\n\
         \x20   matmul2d<desc_slow, execution_simdgroups<{nsg}>> op_slow;\n"
    );
    let fast = format!(
        "        auto c_tile = c.slice<{bn}, {bm}>(int32_t(n0), int32_t(m0));\n\
         \x20       if (K >= {bk}u) {{\n\
         \x20           auto a0 = {};\n\
         \x20           auto b0 = {};\n\
         \x20           auto res = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();\n\
         \x20           op.run(a0, b0, res);\n\
         \x20           uint k0 = {bk}u;\n\
         \x20           for (; k0 + {bk}u <= K; k0 += {bk}u) {{\n\
         \x20               auto ak = {};\n\
         \x20               auto bk_t = {};\n\
         \x20               op_acc.run(ak, bk_t, res);\n\
         \x20           }}\n\
         \x20           if (k0 < K) {{\n\
         \x20               auto at = {};\n\
         \x20               auto bt = {};\n\
         \x20               op_tail.run(at, bt, res);\n\
         \x20           }}\n\
         \x20           res.store(c_tile);\n\
         \x20       }} else {{\n\
         \x20           auto a_tile = {};\n\
         \x20           auto b_tile = {};\n\
         \x20           op_slow.run(a_tile, b_tile, c_tile);\n\
         \x20       }}\n",
        sl_k("a", bm, bk, ta, "0u", "m0"),
        sl_k("b", bn, bk, !tb, "0u", "n0"),
        sl_k("a", bm, bk, ta, "k0", "m0"),
        sl_k("b", bn, bk, !tb, "k0", "n0"),
        sl_tail("a", bm, ta, "k0", "m0"),
        sl_tail("b", bn, !tb, "k0", "n0"),
        ex.a_fast,
        ex.b_fast,
    );
    let slow = format!(
        "        auto a_tile = {};\n\
         \x20       auto b_tile = {};\n\
         \x20       auto c_tile = c.slice(int32_t(n0), int32_t(m0));\n\
         \x20       op_slow.run(a_tile, b_tile, c_tile);\n",
        ex.a_slow, ex.b_slow
    );
    (decls, fast, slow)
}

fn dyn_body(
    gd: &GemmDesc,
    ex: &Exts,
    nsg: u32,
    relax: &str,
    accum: bool,
    run_body: &str,
    need_c: bool,
) -> (String, String, String) {
    let (ta, tb) = gd.op.trans();
    let mode = if accum {
        "matmul2d_descriptor::mode::multiply_accumulate"
    } else {
        "matmul2d_descriptor::mode::multiply"
    };
    let decls = format!(
        "    constexpr auto desc = matmul2d_descriptor({}, {}, static_cast<int>(dynamic_extent), {}, {}, {relax}, {mode});\n\
         \x20   matmul2d<desc, execution_simdgroups<{nsg}>> op;\n",
        gd.bm, gd.bn, ta, tb
    );
    let c_fast = if need_c {
        format!(
            "        auto c_tile = c.slice<{}, {}>(int32_t(n0), int32_t(m0));\n",
            gd.bn, gd.bm
        )
    } else {
        String::new()
    };
    let c_slow = if need_c {
        String::from("        auto c_tile = c.slice(int32_t(n0), int32_t(m0));\n")
    } else {
        String::new()
    };
    let fast = format!(
        "        auto a_tile = {};\n\
         \x20       auto b_tile = {};\n\
         {c_fast}{run_body}",
        ex.a_fast, ex.b_fast
    );
    let slow = format!(
        "        auto a_tile = {};\n\
         \x20       auto b_tile = {};\n\
         {c_slow}{run_body}",
        ex.a_slow, ex.b_slow
    );
    (decls, fast, slow)
}

fn spec_tgepi(
    spec: &KernelSpec,
    gd: &GemmDesc,
    mn: (Dim, Dim),
    c_buf: usize,
    alpha_param: Option<usize>,
    ep: &Expr,
    nsg: u32,
) -> String {
    use super::super::metal::emit::store;
    use super::super::metal::expr::{Cx, LetHoist, expr};
    let alpha_decl = alpha_param.map_or_else(String::new, |ap| {
        format!(
            "    const float alpha = float(arg.{});\n",
            spec.scalars[ap].name
        )
    });
    let acc_init = if alpha_param.is_some() {
        "c_tg[ti] * alpha"
    } else {
        "c_tg[ti]"
    };
    let ep_cx = Cx {
        idx: "at",
        row: "gm",
        col: "gn",
        rc: "rc_at",
        brc: "at",
        red: "0.0f",
        acc: "acc_v",
        rows: mn.0,
        cols: mn.1,
        inner: None,
        row_only: false,
    };
    let mut h = LetHoist::inline();
    let ep_val = expr(spec, ep, &ep_cx, &mut h);
    let ep_stmts = h.take();
    let rc_decl = if ep_val.contains("rc_at") || ep_stmts.contains("rc_at") {
        "ulong rc_at = ulong(gm) * N + gn; "
    } else {
        ""
    };
    let cstore = store(spec, c_buf, "at", "ep_v");
    let elems = gd.bm * gd.bn;
    let threads = nsg * 32;
    format!(
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         {alpha_decl}\
         \x20   for (uint ti = tid; ti < {elems}u; ti += {threads}u) {{\n\
         \x20       uint lr = ti / {}u; uint lc = ti - lr * {}u;\n\
         \x20       uint gm = m0 + lr; uint gn = n0 + lc;\n\
         \x20       if (gm < M && gn < N) {{\n\
         \x20           ulong at = c_off + ulong(gm) * N + gn;\n\
         \x20           {rc_decl}float acc_v = {acc_init}; {ep_stmts}float ep_v = {ep_val}; {cstore}\n\
         \x20       }}\n\
         \x20   }}\n",
        gd.bn, gd.bn
    )
}

fn spec_epilogue(
    spec: &KernelSpec,
    mn: (Dim, Dim),
    c_ty: &str,
    alpha_param: Option<usize>,
    epilogue: Option<&Expr>,
) -> String {
    use super::super::metal::expr::{Cx, LetHoist, expr};
    if epilogue.is_some_and(Expr::needs_coords) {
        return String::from(
            "        auto res = op.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();\n\
             \x20       op.run(a_tile, b_tile, res);\n\
             \x20       res.store(c_t);\n",
        );
    }
    if alpha_param.is_none() && epilogue.is_none() {
        return String::from("        op.run(a_tile, b_tile, c_tile);\n");
    }
    let alpha_decl = alpha_param.map_or_else(String::new, |ap| {
        format!(
            "        const float alpha = float(arg.{});\n",
            spec.scalars[ap].name
        )
    });
    let acc_init = if alpha_param.is_some() {
        "float(res[i]) * alpha"
    } else {
        "float(res[i])"
    };
    let (ep_stmts, ep_val) = if let Some(ep) = epilogue {
        let ep_cx = Cx {
            idx: "0u",
            row: "0u",
            col: "0u",
            rc: "0u",
            brc: "0u",
            red: "0.0f",
            acc: "acc_v",
            rows: mn.0,
            cols: mn.1,
            inner: None,
            row_only: false,
        };
        let mut h = LetHoist::inline();
        let v = expr(spec, ep, &ep_cx, &mut h);
        (h.take(), v)
    } else {
        (String::new(), String::from("acc_v"))
    };
    format!(
        "        auto res = op.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), {c_ty}>();\n\
         \x20       op.run(a_tile, b_tile, res);\n\
         {alpha_decl}\
         \x20       for (uint i = 0u; i < res.get_capacity(); ++i) {{ if (res.is_valid_element(i)) {{ float acc_v = {acc_init}; {ep_stmts}res[i] = {c_ty}({ep_val}); }} }}\n\
         \x20       res.store(c_tile);\n"
    )
}

pub(super) fn emit_gemm(
    g: &TileGraph,
    gd: &GemmDesc,
    env: &[(&str, u32)],
    threads: u32,
    peak_regs: u32,
) -> MetalTile {
    let m = env_dim(env, "m").unwrap_or(gd.bm);
    let n = env_dim(env, "n").unwrap_or(gd.bn);
    let k = resolve_dim(gd.trip, env).unwrap_or(gd.bk);
    let nsg = (threads / 32).max(1);
    let (lt, rt, ct) = (g.ty(gd.lhs), g.ty(gd.rhs), g.ty(gd.dst));
    let (ta, tb) = gd.op.trans();
    let relax = if gd.fp.is_relaxed() { "true" } else { "false" };
    let ex = gemm_exts(ta, tb, gd.bm, gd.bn);
    let (decls, fast, slow) = if ct.dtype == DType::F32 && gd.bk >= 16 && gd.bk.is_multiple_of(16) {
        k_body(gd, &ex, nsg, relax)
    } else {
        dyn_body(
            gd,
            &ex,
            nsg,
            relax,
            false,
            "        op.run(a_tile, b_tile, c_tile);\n",
            true,
        )
    };
    let coord = if m > gd.bm || n > gd.bn {
        format!(
            "    uint nx = (N + {}u - 1u) / {}u; uint ny = (M + {}u - 1u) / {}u;\n\
             \x20   uint2 rc = planar_snake(tg.y * nx + tg.x, ny, nx, false, 4u);\n\
             \x20   uint m0 = rc.x * {}u; uint n0 = rc.y * {}u;\n",
            gd.bn, gd.bn, gd.bm, gd.bm, gd.bm, gd.bn
        )
    } else {
        String::from("    uint m0 = tg.y * 0u; uint n0 = tg.x * 0u;\n")
    };
    let msl = format!(
        "{HEAD_TOPS}\n{SNAKE}\n\n\
         kernel void {}(\n\
         \x20   device {}* {} [[buffer(0)]],\n\
         \x20   device {}* {} [[buffer(1)]],\n\
         \x20   device {}* {} [[buffer(2)]],\n\
         \x20   constant float* p_args [[buffer(3)]],\n\
         \x20   uint3 tg [[threadgroup_position_in_grid]]) {{\n\
         \x20   (void)p_args;\n\
         {decls}\
         \x20   const uint M = {m}u; const uint N = {n}u; const uint K = {k}u;\n\
         {coord}\
         \x20   if (m0 >= M || n0 >= N) return;\n\
         \x20   auto a = tensor({}, {});\n\
         \x20   auto b = tensor({}, {});\n\
         \x20   auto c = tensor({}, dextents<int32_t, 2>{{int32_t(N), int32_t(M)}});\n\
         \x20   if (m0 + {}u <= M && n0 + {}u <= N) {{\n\
         {fast}\
         \x20   }} else {{\n\
         {slow}\
         \x20   }}\n\
         }}\n",
        g.name,
        msl_dtype(lt.dtype),
        lt.name,
        msl_dtype(rt.dtype),
        rt.name,
        msl_dtype(ct.dtype),
        ct.name,
        lt.name,
        ex.a_ext,
        rt.name,
        ex.b_ext,
        ct.name,
        gd.bm,
        gd.bn
    );
    MetalTile {
        name: g.name.to_string(),
        msl,
        groups: [n.div_ceil(gd.bn).max(1), m.div_ceil(gd.bm).max(1), 1],
        threads,
        smem_bytes: 0,
        peak_regs,
    }
}

pub(crate) fn emit_spec(
    gd: &GemmDesc,
    spec: &KernelSpec,
    dims: [Dim; 3],
    bufs: [usize; 3],
) -> String {
    use super::super::metal::emit::{buf, fill, signature_ex, stride};
    let [m, n, k] = dims;
    let [a_buf, b_buf, c_buf] = bufs;
    let (accum, alpha_param, epilogue) = match &spec.pattern {
        Pattern::Gemm {
            accum,
            alpha_param,
            epilogue,
            ..
        } => (*accum, *alpha_param, epilogue.as_ref()),
        _ => (false, None, None),
    };
    let c_dt = spec.bufs[c_buf].dtype;
    let nsg = (spec.schedule.threads / 32).max(1);
    let (ta, tb) = gd.op.trans();
    let relax = if spec.schedule.relax_fp {
        "true"
    } else {
        "false"
    };
    let ex = gemm_exts(ta, tb, gd.bm, gd.bn);
    let simple = c_dt == DType::F32 && !accum && alpha_param.is_none() && epilogue.is_none();
    let mirror = spec.schedule.hint == super::super::uop::OpHint::Symmetric
        && gd.bm == gd.bn
        && c_dt == DType::Bf16
        && !accum
        && alpha_param.is_none()
        && epilogue.is_none();
    let (decls, fast, slow) = if simple && gd.bk >= 16 && gd.bk.is_multiple_of(16) {
        k_body(gd, &ex, nsg, relax)
    } else {
        let run_body = if mirror {
            fill(
                include_str!("../gemm_mirror.metal"),
                &[
                    ("MIRROR_OUT", &buf(spec, c_buf)),
                    ("MIRROR_THREADS", &spec.schedule.threads.to_string()),
                    ("MIRROR_SIDE", &gd.bm.to_string()),
                ],
            )
        } else {
            spec_epilogue(spec, (m, n), c_dt.metal(), alpha_param, epilogue)
        };
        let need_c = !epilogue.is_some_and(Expr::needs_coords);
        dyn_body(gd, &ex, nsg, relax, accum, &run_body, need_c)
    };
    let (ms, ns, ks) = (
        m.expr_in(&spec.dims),
        n.expr_in(&spec.dims),
        k.expr_in(&spec.dims),
    );
    let group = &[
        "uint3 tg [[threadgroup_position_in_grid]]",
        "uint tid [[thread_index_in_threadgroup]]",
    ];
    let (params, c_decl, post) = if let Some(ep) = epilogue.filter(|e| e.needs_coords()) {
        (
            &group[..],
            format!(
                "    threadgroup float c_tg[{}u];\n\
                 \x20   auto c_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(c_tg, dextents<int32_t, 2>{{{}, {}}});\n",
                gd.bm * gd.bn,
                gd.bn,
                gd.bm,
            ),
            spec_tgepi(spec, gd, (m, n), c_buf, alpha_param, ep, nsg),
        )
    } else {
        (
            if mirror { &group[..] } else { &group[..1] },
            format!(
                "    auto c = tensor({} + c_off, dextents<int32_t, 2>{{int32_t(N), int32_t(M)}});\n",
                buf(spec, c_buf),
            ),
            String::new(),
        )
    };
    let mut s = signature_ex(spec, params, &[a_buf, b_buf]);
    s.push_str(&format!(
        "{decls}\
         \x20   uint M = {ms}; uint N = {ns}; uint K = {ks};\n\
         {}\
         \x20   if (m0 >= M || n0 >= N) return;\n\
         \x20   ulong a_off = ulong(tg.z) * {};\n\
         \x20   ulong b_off = ulong(tg.z) * {};\n\
         \x20   ulong c_off = ulong(tg.z) * {};\n\
         \x20   auto a = tensor({} + a_off, {});\n\
         \x20   auto b = tensor({} + b_off, {});\n\
         {c_decl}\
         \x20   if (m0 + {}u <= M && n0 + {}u <= N) {{\n\
         {fast}\
         \x20   }} else {{\n\
         {slow}\
         \x20   }}\n\
         {post}\
         }}\n",
        tops_coord(spec, gd.bm, gd.bn),
        stride(spec, a_buf, &format!("{ms} * {ks}")),
        stride(spec, b_buf, &format!("{ks} * {ns}")),
        stride(spec, c_buf, &format!("{ms} * {ns}")),
        buf(spec, a_buf),
        ex.a_ext,
        buf(spec, b_buf),
        ex.b_ext,
        gd.bm,
        gd.bn,
    ));
    s
}
