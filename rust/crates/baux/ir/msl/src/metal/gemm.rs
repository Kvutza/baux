//! Metal 4 simdgroup-matrix GEMM kernel emitter (`simdgroup_float8x8`).

use alloc::format;
use alloc::string::String;

use super::super::uop::{DType, Dim, Expr, KernelSpec, Pattern};
use super::emit::{buf, signature, store, stride};
use super::expr::{Cx, LetHoist, expr};
use super::tile::{GemmTile, acc_decls, gemm_tile, mac_loop};

struct TileLoad<'a> {
    dst: &'a str,
    src: &'a str,
    off: &'a str,
    r0: &'a str,
    c0: &'a str,
    rmax: &'a str,
    cmax: &'a str,
    rows: u32,
    cols: u32,
    ld: u32,
    t: u32,
    f32_buf: bool,
    a4: &'a str,
    fast: bool,
}

fn tile_load(cfg: &TileLoad<'_>) -> String {
    let (dst, src, off) = (cfg.dst, cfg.src, cfg.off);
    let (r0, c0, rmax, cmax) = (cfg.r0, cfg.c0, cfg.rmax, cfg.cmax);
    let (rows, cols, ld, t) = (cfg.rows, cfg.cols, cfg.ld, cfg.t);
    let total = rows * cols;
    let total4 = rows * (cols / 4);
    if cfg.fast && total4 >= t {
        let c4 = cols / 4;
        if cfg.f32_buf {
            format!(
                "            if ({}) {{\n\
                 \x20               for (uint e = tid; e < {total4}u; e += {t}u) {{\n\
                 \x20                   uint r = e / {c4}u; uint cc = (e - r * {c4}u) * 4u;\n\
                 \x20                   *(threadgroup float4*)({dst} + r * {ld}u + cc) = *(device const float4*)({src} + {off} + ulong({r0} + r) * {cmax} + ({c0} + cc));\n\
                 \x20               }}\n\
                 \x20           }} else {{\n\
                 \x20               for (uint e = tid; e < {total4}u; e += {t}u) {{\n\
                 \x20                   uint r = e / {c4}u; uint cc = (e - r * {c4}u) * 4u;\n\
                 \x20                   ulong g = {off} + ulong({r0} + r) * {cmax} + ({c0} + cc);\n\
                 \x20                   uint d = r * {ld}u + cc;\n\
                 \x20                   {dst}[d] = float({src}[g]); {dst}[d + 1u] = float({src}[g + 1ul]);\n\
                 \x20                   {dst}[d + 2u] = float({src}[g + 2ul]); {dst}[d + 3u] = float({src}[g + 3ul]);\n\
                 \x20               }}\n\
                 \x20           }}\n",
                cfg.a4
            )
        } else {
            format!(
                "            for (uint e = tid; e < {total4}u; e += {t}u) {{\n\
                 \x20               uint r = e / {c4}u; uint cc = (e - r * {c4}u) * 4u;\n\
                 \x20               ulong g = {off} + ulong({r0} + r) * {cmax} + ({c0} + cc);\n\
                 \x20               uint d = r * {ld}u + cc;\n\
                 \x20               {dst}[d] = float({src}[g]); {dst}[d + 1u] = float({src}[g + 1ul]);\n\
                 \x20               {dst}[d + 2u] = float({src}[g + 2ul]); {dst}[d + 3u] = float({src}[g + 3ul]);\n\
                 \x20           }}\n"
            )
        }
    } else if cfg.fast {
        format!(
            "            for (uint e = tid; e < {total}u; e += {t}u) {{\n\
             \x20               uint r = e / {cols}u; uint cc = e - r * {cols}u;\n\
             \x20               {dst}[r * {ld}u + cc] = float({src}[{off} + ulong({r0} + r) * {cmax} + ({c0} + cc)]);\n\
             \x20           }}\n"
        )
    } else {
        format!(
            "            for (uint e = tid; e < {total}u; e += {t}u) {{\n\
             \x20               uint r = e / {cols}u; uint cc = e - r * {cols}u;\n\
             \x20               uint gr = {r0} + r; uint gc = {c0} + cc;\n\
             \x20               {dst}[r * {ld}u + cc] = (gr < {rmax} && gc < {cmax}) ? float({src}[{off} + ulong(gr) * {cmax} + gc]) : 0.0f;\n\
             \x20           }}\n"
        )
    }
}

fn gemm_direct(gt: &GemmTile, cb: &str) -> String {
    let mut ep = String::from("    if (full_mn) {\n");
    if !gt.exact {
        ep.push_str(&format!("        if (sg_r < {}u) {{\n", gt.sg_m));
    }
    for i in 0..gt.tm {
        let fm_e = format!("(sg_r * {}u + {i}u)", gt.tm);
        for j in 0..gt.tn {
            let fn_e = format!("(sg_c * {}u + {j}u)", gt.tn);
            let st = format!(
                "simdgroup_store(acc_{i}_{j}, {cb} + c_off + ulong(m0 + {fm_e} * 8u) * N + (n0 + {fn_e} * 8u), N);"
            );
            if gt.exact {
                ep.push_str(&format!("        {st}\n"));
            } else {
                ep.push_str(&format!(
                    "        if ({fm_e} < {}u && {fn_e} < {}u) {st}\n",
                    gt.fm_tot, gt.fn_tot
                ));
            }
        }
    }
    if !gt.exact {
        ep.push_str("        }\n");
    }
    ep.push_str("        return;\n    }\n");
    ep
}

fn gemm_epexpr(
    spec: &KernelSpec,
    m: Dim,
    n: Dim,
    epilogue: Option<&Expr>,
) -> (&'static str, String) {
    let Some(ep) = epilogue else {
        return ("", String::new());
    };
    let ep_cx = Cx {
        idx: "at",
        row: "gm",
        col: "gn",
        rc: "rc_at",
        brc: "at",
        red: "0.0f",
        acc: "acc_v",
        rows: m,
        cols: n,
        inner: None,
        row_only: false,
    };
    let mut h = LetHoist::inline();
    let ep_val = expr(spec, ep, &ep_cx, &mut h);
    let ep_stmts = h.take();
    let rc = if ep_val.contains("rc_at") || ep_stmts.contains("rc_at") {
        "ulong rc_at = ulong(gm) * N + gn; "
    } else {
        ""
    };
    (rc, format!("float acc_v = v; {ep_stmts}v = {ep_val}; "))
}

fn gemm_epilogue(
    spec: &KernelSpec,
    gt: &GemmTile,
    mn: (Dim, Dim),
    c_buf: usize,
    flags: [bool; 2],
    epilogue: Option<&Expr>,
) -> String {
    let [accum, has_alpha] = flags;
    let cb = buf(spec, c_buf);
    let c_f32 = spec.bufs[c_buf].dtype == DType::F32;
    let add = if accum {
        format!("v += float({cb}[at]); ")
    } else {
        String::new()
    };
    let cstore = store(spec, c_buf, "at", "v");
    let (rc_decl, ep_apply) = gemm_epexpr(spec, mn.0, mn.1, epilogue);
    let mut ep = if c_f32 && !accum && !has_alpha && epilogue.is_none() {
        gemm_direct(gt, &cb)
    } else {
        String::new()
    };
    ep.push_str("    threadgroup float* cs = sh + sg * 64u;\n");
    if !gt.exact {
        ep.push_str(&format!("    if (sg_r < {}u) {{\n", gt.sg_m));
    }
    let v_expr = if has_alpha { "alpha * cs[e]" } else { "cs[e]" };
    for i in 0..gt.tm {
        let fm_e = format!("(sg_r * {}u + {i}u)", gt.tm);
        for j in 0..gt.tn {
            let fn_e = format!("(sg_c * {}u + {j}u)", gt.tn);
            let guard = if gt.exact {
                String::new()
            } else {
                format!("if ({fm_e} < {}u && {fn_e} < {}u) ", gt.fm_tot, gt.fn_tot)
            };
            ep.push_str(&format!(
                "    {guard}{{\n\
                 \x20       simdgroup_store(acc_{i}_{j}, cs, 8u);\n\
                 \x20       simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 \x20       uint rm0 = m0 + {fm_e} * 8u; uint cn0 = n0 + {fn_e} * 8u;\n\
                 \x20       for (uint e = lane; e < 64u; e += 32u) {{\n\
                 \x20           uint gm = rm0 + (e >> 3u); uint gn = cn0 + (e & 7u);\n\
                 \x20           if (gm < M && gn < N) {{\n\
                 \x20               ulong at = c_off + ulong(gm) * N + gn;\n\
                 \x20               {rc_decl}float v = {v_expr}; {add}{ep_apply}{cstore}\n\
                 \x20           }}\n\
                 \x20       }}\n\
                 \x20       simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 \x20   }}\n"
            ));
        }
    }
    if !gt.exact {
        ep.push_str("    }\n");
    }
    ep
}

fn load_pair(
    spec: &KernelSpec,
    gt: &GemmTile,
    ab_buf: [usize; 2],
    trans: [bool; 2],
    fast: bool,
) -> String {
    let [a_buf, b_buf] = ab_buf;
    let [trans_a, trans_b] = trans;
    let (ar0, ac0, armax, acmax) = if trans_a {
        ("k0", "m0", "K", "M")
    } else {
        ("m0", "k0", "M", "K")
    };
    let (br0, bc0, brmax, bcmax) = if trans_b {
        ("n0", "k0", "N", "K")
    } else {
        ("k0", "n0", "K", "N")
    };
    let ab = buf(spec, a_buf);
    let bb = buf(spec, b_buf);
    let ld_a = tile_load(&TileLoad {
        dst: "As",
        src: &ab,
        off: "a_off",
        r0: ar0,
        c0: ac0,
        rmax: armax,
        cmax: acmax,
        rows: gt.a_rows,
        cols: gt.a_cols,
        ld: gt.lda,
        t: gt.t,
        f32_buf: spec.bufs[a_buf].dtype == DType::F32,
        a4: "a4",
        fast,
    });
    let ld_b = tile_load(&TileLoad {
        dst: "Bs",
        src: &bb,
        off: "b_off",
        r0: br0,
        c0: bc0,
        rmax: brmax,
        cmax: bcmax,
        rows: gt.b_rows,
        cols: gt.b_cols,
        ld: gt.ldb,
        t: gt.t,
        f32_buf: spec.bufs[b_buf].dtype == DType::F32,
        a4: "b4",
        fast,
    });
    format!("{ld_a}{ld_b}")
}

fn align_init(
    f32_buf: bool,
    rows: u32,
    cols: u32,
    t: u32,
    flag: &str,
    cmax: &str,
    off: &str,
) -> String {
    if f32_buf && rows * (cols / 4) >= t {
        format!("    bool {flag} = (({cmax} & 3u) == 0u) && (({off} & 3ul) == 0ul);\n")
    } else {
        String::new()
    }
}

fn gemm_header(
    spec: &KernelSpec,
    gt: &GemmTile,
    mnk: [Dim; 3],
    bufs: [usize; 3],
    trans: [bool; 2],
) -> String {
    let sc = spec.schedule;
    let [m, n, k] = mnk;
    let [a_buf, b_buf, c_buf] = bufs;
    let [trans_a, trans_b] = trans;
    let sw_lim = if sc.swizzle_log == 0 {
        4u32
    } else {
        1u32 << sc.swizzle_log.min(3)
    };
    let (ms, ns, ks) = (
        m.expr_in(&spec.dims),
        n.expr_in(&spec.dims),
        k.expr_in(&spec.dims),
    );
    let a4_init = align_init(
        spec.bufs[a_buf].dtype == DType::F32,
        gt.a_rows,
        gt.a_cols,
        gt.t,
        "a4",
        if trans_a { "M" } else { "K" },
        "a_off",
    );
    let b4_init = align_init(
        spec.bufs[b_buf].dtype == DType::F32,
        gt.b_rows,
        gt.b_cols,
        gt.t,
        "b4",
        if trans_b { "K" } else { "N" },
        "b_off",
    );
    let minor_m = if sc.minor_m { "true" } else { "false" };
    format!(
        "    uint tid = tv.x;\n\
         \x20   threadgroup float sh[{}];\n\
         \x20   threadgroup float* As = sh;\n\
         \x20   threadgroup float* Bs = sh + {}u;\n\
         \x20   uint M = {ms}; uint N = {ns}; uint K = {ks};\n\
         \x20   uint nx = (N + {}u - 1u) / {}u; uint ny = (M + {}u - 1u) / {}u;\n\
         \x20   uint2 rc = planar_snake(tg.y * nx + tg.x, ny, nx, {minor_m}, {sw_lim}u);\n\
         \x20   uint m0 = rc.x * {}u; uint n0 = rc.y * {}u;\n\
         \x20   ulong a_off = ulong(tg.z) * {};\n\
         \x20   ulong b_off = ulong(tg.z) * {};\n\
         \x20   ulong c_off = ulong(tg.z) * {};\n\
         \x20   uint sg_r = sg / {}u; uint sg_c = sg - sg_r * {}u;\n\
         \x20   bool full_mn = (m0 + {}u <= M) && (n0 + {}u <= N);\n\
         {a4_init}{b4_init}",
        gt.sh_sz,
        gt.a_sz,
        gt.bn,
        gt.bn,
        gt.bm,
        gt.bm,
        gt.bm,
        gt.bn,
        stride(spec, a_buf, &format!("{ms} * {ks}")),
        stride(spec, b_buf, &format!("{ks} * {ns}")),
        stride(spec, c_buf, &format!("{ms} * {ns}")),
        gt.sg_n,
        gt.sg_n,
        gt.bm,
        gt.bn,
    )
}

pub(super) fn gemm_simd(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::Gemm {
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
    } = p
    else {
        return String::new();
    };
    let gt = gemm_tile(spec.schedule, *trans_a, *trans_b);
    let mut s = signature(
        spec,
        &[
            "uint3 tg [[threadgroup_position_in_grid]]",
            "uint3 tv [[thread_position_in_threadgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
        ],
    );
    s.push_str(&gemm_header(
        spec,
        &gt,
        [*m, *n, *k],
        [*a_buf, *b_buf, *c_buf],
        [*trans_a, *trans_b],
    ));
    if let Some(i) = *alpha_param {
        s.push_str(&format!(
            "    float alpha = float(arg.{});\n",
            spec.scalars[i].name
        ));
    }
    s.push_str(&acc_decls(gt.tm, gt.tn));
    let ld_fast = load_pair(spec, &gt, [*a_buf, *b_buf], [*trans_a, *trans_b], true);
    let ld_slow = load_pair(spec, &gt, [*a_buf, *b_buf], [*trans_a, *trans_b], false);
    let mac_tg = mac_loop(&gt, *trans_a, *trans_b);
    let ep = gemm_epilogue(
        spec,
        &gt,
        (*m, *n),
        *c_buf,
        [*accum, alpha_param.is_some()],
        epilogue.as_ref(),
    );
    s.push_str(&format!(
        "    for (uint k0 = 0u; k0 < K; k0 += {}u) {{\n\
         \x20       if (full_mn && k0 + {}u <= K) {{\n\
         {ld_fast}\
         \x20       }} else {{\n\
         {ld_slow}\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         {mac_tg}\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   }}\n\
         {ep}}}\n",
        gt.bk, gt.bk,
    ));
    s
}
