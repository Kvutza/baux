//! Zero-atomic grouped/ragged MoE GEMM emitter (`RaggedGemm`).

use alloc::format;
use alloc::string::{String, ToString};

use super::super::uop::{KernelSpec, Pattern};
use super::emit::{buf, signature, store};
use super::tile::{GemmTile, acc_decls, gemm_tile, mac_loop};

fn ragged_bload(gt: &GemmTile, bb: &str, trans_b: bool) -> String {
    let (b_rows, b_cols, ldb, t) = (gt.b_rows, gt.b_cols, gt.ldb, gt.t);
    if trans_b {
        format!(
            "        for (uint e = tid; e < {b_rows}u * {b_cols}u; e += {t}u) {{\n\
             \x20           uint r = e / {b_cols}u; uint cc = e - r * {b_cols}u;\n\
             \x20           uint gn = n0 + r; uint gk = k0 + cc;\n\
             \x20           Bs[r * {ldb}u + cc] = (gn < N && gk < K) ? float({bb}[rhs_off + ulong(gn) * K + gk]) : 0.0f;\n\
             \x20       }}\n"
        )
    } else {
        format!(
            "        for (uint e = tid; e < {b_rows}u * {b_cols}u; e += {t}u) {{\n\
             \x20           uint r = e / {b_cols}u; uint cc = e - r * {b_cols}u;\n\
             \x20           uint gk = k0 + r; uint gn = n0 + cc;\n\
             \x20           Bs[r * {ldb}u + cc] = (gk < K && gn < N) ? float({bb}[rhs_off + ulong(gk) * N + gn]) : 0.0f;\n\
             \x20       }}\n"
        )
    }
}

fn ragged_epilogue(
    spec: &KernelSpec,
    gt: &GemmTile,
    c_buf: usize,
    accum: bool,
    has_alpha: bool,
) -> String {
    let cb = buf(spec, c_buf);
    let add = if accum {
        format!("v += float({cb}[at]); ")
    } else {
        String::new()
    };
    let cstore = store(spec, c_buf, "at", "v");
    let v_expr = if has_alpha { "alpha * cs[e]" } else { "cs[e]" };
    let mut ep = String::from("    threadgroup float* cs = sh + sg * 64u;\n");
    if !gt.exact {
        ep.push_str(&format!("    if (sg_r < {}u) {{\n", gt.sg_m));
    }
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
                 \x20       uint rm0 = {fm_e} * 8u; uint cn0 = n0 + {fn_e} * 8u;\n\
                 \x20       for (uint e = lane; e < 64u; e += 32u) {{\n\
                 \x20           uint lr = rm0 + (e >> 3u); uint gn = cn0 + (e & 7u);\n\
                 \x20           if (lr < tgp_bm && gn < N) {{\n\
                 \x20               ulong at = ulong(c_row + lr) * N + gn;\n\
                 \x20               float v = {v_expr}; {add}{cstore}\n\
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

/// Zero-atomic grouped/ragged MoE GEMM using MLX's warp-parallel
/// `schedule_row_tile<BM>` (`simd_prefix_inclusive_sum` + `simd_sum` +
/// `simd_shuffle`) over the upper-bound grid `min(tokens,
/// ceil(tokens/BM)+E-1)`.
pub(super) fn ragged_gemm(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::RaggedGemm {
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
    } = p
    else {
        return String::new();
    };
    let gt = gemm_tile(spec.schedule, false, *trans_b);
    let alpha = alpha_param.map_or_else(
        || "1.0f".to_string(),
        |i| format!("float(arg.{})", spec.scalars[i].name),
    );
    let acc = acc_decls(gt.tm, gt.tn);
    let mac_tg = mac_loop(&gt, false, *trans_b);
    let b_load = ragged_bload(&gt, &buf(spec, *b_buf), *trans_b);
    let ep = ragged_epilogue(spec, &gt, *c_buf, *accum, alpha_param.is_some());
    let mut s = signature(
        spec,
        &[
            "uint2 tg [[threadgroup_position_in_grid]]",
            "uint2 tv [[thread_position_in_threadgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
        ],
    );
    s.push_str(&format!(
        "    uint tid = tv.x;\n\
         \x20   threadgroup uint meta[4];\n\
         \x20   uint E = {}; uint N = {}; uint K = {};\n\
         \x20   if (sg == 0u) {{\n\
         \x20       uint tile = tg.y;\n\
         \x20       uint tiles_before = 0u;\n\
         \x20       uint found = 0u; uint ge = 0u; uint cr = 0u; uint bm_cur = 0u;\n\
         \x20       for (uint e0 = 0u; e0 < E; e0 += 32u) {{\n\
         \x20           uint e = e0 + lane;\n\
         \x20           uint st = (e < E) ? {ob}[e] : 0u;\n\
         \x20           uint en = (e < E) ? {ob}[e + 1u] : 0u;\n\
         \x20           uint cnt = (en > st) ? (en - st) : 0u;\n\
         \x20           uint nt = (cnt + {bm}u - 1u) / {bm}u;\n\
         \x20           uint through = tiles_before + simd_prefix_inclusive_sum(nt);\n\
         \x20           ushort owner = ushort(simd_sum(int(through <= tile)));\n\
         \x20           if (owner < 32u) {{\n\
         \x20               uint ost = simd_shuffle(st, owner);\n\
         \x20               uint oen = simd_shuffle(en, owner);\n\
         \x20               uint obef = simd_shuffle(through - nt, owner);\n\
         \x20               ge = e0 + uint(owner);\n\
         \x20               uint local_t = tile - obef;\n\
         \x20               cr = ost + local_t * {bm}u;\n\
         \x20               bm_cur = min({bm}u, oen - cr);\n\
         \x20               found = 1u;\n\
         \x20               break;\n\
         \x20           }}\n\
         \x20           tiles_before = simd_shuffle(through, 31u);\n\
         \x20       }}\n\
         \x20       if (lane == 0u) {{ meta[0] = found; meta[1] = ge; meta[2] = cr; meta[3] = bm_cur; }}\n\
         \x20   }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (meta[0] == 0u) return;\n\
         \x20   uint expert = meta[1]; uint c_row = meta[2]; uint tgp_bm = meta[3];\n\
         \x20   uint n0 = tg.x * {bn}u;\n\
         \x20   if (n0 >= N) return;\n\
         \x20   ulong rhs_off = ulong(expert) * K * N;\n\
         \x20   threadgroup float sh[{sh_sz}];\n\
         \x20   threadgroup float* As = sh;\n\
         \x20   threadgroup float* Bs = sh + {a_sz}u;\n\
         \x20   uint sg_r = sg / {sg_n}u; uint sg_c = sg - sg_r * {sg_n}u;\n\
         \x20   float alpha = {alpha};\n\
         {acc}\
         \x20   for (uint k0 = 0u; k0 < K; k0 += {bk}u) {{\n\
         \x20       for (uint e = tid; e < {a_rows}u * {a_cols}u; e += {t}u) {{\n\
         \x20           uint r = e / {a_cols}u; uint cc = e - r * {a_cols}u;\n\
         \x20           uint gk = k0 + cc;\n\
         \x20           As[r * {lda}u + cc] = (r < tgp_bm && gk < K) ? float({ab}[ulong({tb}[c_row + r]) * K + gk]) : 0.0f;\n\
         \x20       }}\n\
         {b_load}\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         {mac_tg}\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   }}\n\
         {ep}}}\n",
        experts.expr_in(&spec.dims),
        n.expr_in(&spec.dims),
        k.expr_in(&spec.dims),
        ob = buf(spec, *off_buf),
        ab = buf(spec, *a_buf),
        tb = buf(spec, *tok_buf),
        bm = gt.bm,
        bn = gt.bn,
        bk = gt.bk,
        t = gt.t,
        sg_n = gt.sg_n,
        a_rows = gt.a_rows,
        a_cols = gt.a_cols,
        lda = gt.lda,
        a_sz = gt.a_sz,
        sh_sz = gt.sh_sz,
    ));
    s
}
