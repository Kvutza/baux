//! Apple Metal 4 MSL lowering for `Pattern::Map`, `Pattern::RowReduce`, and
//! `Pattern::FlashAttn` [`TileGraph`]s.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::super::uop::{AttnMask, DType, Dim, Expr, KernelSpec, Pattern, Shape, is_colpost};
use super::{emit, expr};
use ::tiles::tile::{GridPolicy, TileGraph, TileOp};

use crate::shaders::{FLASH, MAP_SCALAR, MAP_VECTOR, REDUCE, SCAN, SEGMENT};

pub(crate) fn map_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let GridPolicy::Tiled {
        x: rows, y: cols, ..
    } = g.grid
    else {
        return None;
    };
    let stores: Vec<(usize, Expr)> = g
        .ops
        .iter()
        .filter_map(|op| match op {
            TileOp::Map { dst, expr, .. } => Some((dst.0 as usize, expr.clone())),
            _ => None,
        })
        .collect();
    if stores.is_empty() {
        return None;
    }
    let vw = emit::vec_w(spec.schedule.vec_width);
    let cx = expr::Cx {
        idx: "idx",
        row: "row",
        col: "col",
        rc: "idx",
        brc: "idx",
        red: "0.0f",
        acc: "0.0f",
        rows,
        cols,
        inner: None,
        row_only: false,
    };
    let body = expr::store_block(spec, &cx, &stores, "        ");
    let need_rc = body.contains("row") || body.contains("col");
    let rc_code = |indent: &str| -> String {
        if need_rc {
            format!(
                "{indent}uint row = ((cols & (cols - 1u)) == 0u) ? (idx >> ctz(cols)) : (idx / cols);\n{indent}uint col = idx - row * cols;\n"
            )
        } else {
            String::new()
        }
    };
    if vw == 1 {
        let mut s = emit::signature(spec, &["uint idx [[thread_position_in_grid]]"]);
        s.push_str(&emit::fill(
            MAP_SCALAR,
            &[
                ("@COLS@", &cols.expr_in(&g.dims)),
                ("@ROWS@", &rows.expr_in(&g.dims)),
                ("@RC@", &rc_code("    ")),
                ("@BODY@", &expr::store_block(spec, &cx, &stores, "    ")),
            ],
        ));
        return Some(s);
    }
    let mut s = emit::signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    let vw_text = vw.to_string();
    s.push_str(&emit::fill(
        MAP_VECTOR,
        &[
            ("@COLS@", &cols.expr_in(&g.dims)),
            ("@ROWS@", &rows.expr_in(&g.dims)),
            ("@VW@", &vw_text),
            ("@RC@", &rc_code("        ")),
            ("@BODY@", &body),
        ],
    ));
    Some(s)
}

fn reduce_posts(
    spec: &KernelSpec,
    rows: Dim,
    cols: Dim,
    post: &[(usize, Expr)],
) -> (String, String) {
    let row_cx = expr::Cx {
        idx: "row",
        row: "row",
        col: "0u",
        rc: "row",
        brc: "row",
        red: "red",
        acc: "0.0f",
        rows,
        cols,
        inner: None,
        row_only: true,
    };
    let col_cx = expr::Cx {
        idx: "idx",
        row: "row",
        col: "col",
        rc: "idx",
        brc: "idx",
        red: "red",
        acc: "0.0f",
        rows,
        cols,
        inner: None,
        row_only: false,
    };
    let (mut row_eval, mut row_wr) = (String::new(), String::new());
    let (mut col_eval, mut col_wr) = (String::new(), String::new());
    let mut row_h = expr::LetHoist::block("        ");
    let mut col_h = expr::LetHoist::block("        ");
    for (k, (dst, e)) in post.iter().enumerate() {
        if is_colpost(spec.bufs[*dst].shape, &spec.dims, rows, cols) {
            let at = expr::slot(spec.bufs[*dst].shape, &spec.dims, &col_cx);
            let val = expr::expr(spec, e, &col_cx, &mut col_h);
            col_eval.push_str(&col_h.take());
            col_eval.push_str(&format!("        const float pt_{k} = {val};\n"));
            col_wr.push_str(&format!(
                "        {}\n",
                emit::store(spec, *dst, at, &format!("pt_{k}"))
            ));
        } else {
            let at = expr::slot(spec.bufs[*dst].shape, &spec.dims, &row_cx);
            let val = expr::expr(spec, e, &row_cx, &mut row_h);
            row_eval.push_str(&row_h.take());
            row_eval.push_str(&format!("        const float pt_{k} = {val};\n"));
            row_wr.push_str(&format!(
                "        {}\n",
                emit::store(spec, *dst, at, &format!("pt_{k}"))
            ));
        }
    }
    (format!("{row_eval}{row_wr}"), format!("{col_eval}{col_wr}"))
}

pub(crate) fn red_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let GridPolicy::Tiled {
        x: rows, y: cols, ..
    } = g.grid
    else {
        return None;
    };
    let mut map_in = None;
    let mut red = None;
    let mut post = Vec::new();
    for op in &g.ops {
        match op {
            TileOp::Map { expr, .. } if red.is_none() => map_in = Some(expr),
            TileOp::Reduce { dst, op, .. } => red = Some((dst.0 as usize, *op)),
            TileOp::Map { dst, expr, .. } => post.push((dst.0 as usize, expr.clone())),
            _ => {}
        }
    }
    let (map_in, (out_buf, op)) = (map_in?, red?);
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let (id, comb) = emit::red_op(op);
    let join = |a: &str, b: &str| comb.replace("{a}", a).replace("{b}", b);
    let map_cx = expr::Cx {
        idx: "idx",
        row: "row",
        col: "col",
        rc: "idx",
        brc: "idx",
        red: "0.0f",
        acc: "0.0f",
        rows,
        cols,
        inner: None,
        row_only: false,
    };
    let (row_post, col_post) = reduce_posts(spec, rows, cols, &post);
    let out_at = match spec.bufs[out_buf].shape {
        Shape::Scalar => "0u",
        _ => "row",
    };
    let mut s = emit::signature(
        spec,
        &[
            "uint row [[threadgroup_position_in_grid]]",
            "uint tid [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    let mut map_h = expr::LetHoist::block("        ");
    let map_val = expr::expr(spec, map_in, &map_cx, &mut map_h);
    let map_stmts = map_h.take();
    let (col_pre, col_block) = if col_post.is_empty() {
        (String::new(), String::new())
    } else {
        (
            String::from("        sm[0] = red;\n"),
            format!(
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    float red = sm[0];\n    for (uint col = tid; col < cols; col += {t}u) {{\n        uint idx = row * cols + col;\n{col_post}    }}\n"
            ),
        )
    };
    s.push_str(&emit::fill(
        REDUCE,
        &[
            ("@NSG@", &nsg.to_string()),
            ("@COLS@", &cols.expr_in(&g.dims)),
            ("@ID@", id),
            ("@T@", &t.to_string()),
            ("@MAP_STMTS@", &map_stmts),
            ("@JOIN_ACC@", &join("acc", &map_val)),
            ("@JOIN_SHUFFLE@", &join("acc", "simd_shuffle_down(acc, o)")),
            ("@JOIN_RED@", &join("red", "sm[s]")),
            (
                "@OUT_STORE@",
                &format!("        {}\n", emit::store(spec, out_buf, out_at, "red")),
            ),
            ("@ROW_POST@", &row_post),
            ("@COL_PRE@", &col_pre),
            ("@COL_BLOCK@", &col_block),
        ],
    ));
    Some(s)
}

pub(crate) fn flash_spec(g: &TileGraph, spec: &KernelSpec) -> String {
    let Pattern::FlashAttn {
        seq_q,
        seq_kv,
        head_dim,
        mask,
        canvas0,
        q_buf,
        k_buf,
        v_buf,
        out_buf,
        ..
    } = &spec.pattern
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let per = match head_dim {
        Dim::Lit(d) => d.div_ceil(t).clamp(1, 4),
        Dim::Sym(_) | Dim::Var(_) => 2,
    };
    let scale_expr = if !g.scalars.is_empty() {
        format!("float(arg.{})", g.scalars[0].name)
    } else {
        String::from("metal::precise::rsqrt(float(D))")
    };
    let jmax = if mask.masked() {
        "((int(i) + int(SK) - int(SQ) + 1) <= 0 ? 0u : min(SK, uint(int(i) + int(SK) - int(SQ) + 1)))"
    } else {
        "SK"
    };
    let mut s = emit::signature(
        spec,
        &[
            "uint2 tg [[threadgroup_position_in_grid]]",
            "uint2 tv [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    s.push_str("    uint tid = tv.x;\n");
    let has_lse = u8::from(spec.bufs.len() > 4);
    let lse_def = if spec.bufs.len() > 4 {
        format!("#define LSE_BUF {}\n", emit::buf(spec, 4))
    } else {
        String::new()
    };
    let fwd_mode = if emit::flash_tops(spec) {
        "#define FLASH_FWD_TOPS 1\n"
    } else {
        "#define FLASH_FWD 1\n"
    };
    let causal_u8 = u8::from(mask.masked());
    let canvas_u8 = u8::from(*mask == AttnMask::Canvas);
    let bm = emit::flash_bm(spec);
    let bn = emit::flash_bn(spec);
    let q_dt = spec.bufs[*q_buf].dtype;
    let p_dt = if matches!(
        spec.schedule.stage_dtype,
        DType::F16 | DType::Bf16 | DType::F32
    ) {
        spec.schedule.stage_dtype
    } else {
        q_dt
    };
    let relax = if spec.schedule.relax_fp {
        "true"
    } else {
        "false"
    };
    let rem_sram = 32768u32
        .saturating_sub(bm * bn * (4 + p_dt.bytes()))
        .saturating_sub(bm * 8);
    let d_tile = if q_dt == DType::F32 {
        32u32
    } else {
        let cap = match head_dim {
            Dim::Lit(d) if *d <= 64 => 64u32,
            _ => 128u32,
        };
        if cap >= 128 && bm * 128 * 4 <= rem_sram {
            128
        } else if bm * 64 * 4 <= rem_sram {
            64
        } else {
            32
        }
    };
    s.push_str(&format!(
        "{fwd_mode}\
         #define BM {bm}u\n\
         #define BN {bn}u\n\
         #define D_TILE {d_tile}u\n\
         #define NSG {nsg}\n\
         #define T_THREADS {t}u\n\
         #define PER {per}\n\
         #define CH {}u\n\
         #define D_DIM {}\n\
         #define SQ_DIM {}\n\
         #define SK_DIM {}\n\
         #define CAUSAL {causal_u8}\n\
         #define CANVAS {canvas_u8}\n\
         #define C0_DIM {}\n\
         #define JMAX ({jmax})\n\
         #define SCALE_EXPR ({scale_expr})\n\
         #define NEG_VAL ({})\n\
         #define HAS_LSE {has_lse}\n\
         #define RELAX_FP {relax}\n\
         #define Q_BUF {}\n\
         #define K_BUF {}\n\
         #define V_BUF {}\n\
         #define OUT_BUF {}\n\
         #define Q_TY {}\n\
         #define P_TY {}\n\
         #define OUT_TY {}\n\
         {lse_def}{}",
        t * per,
        head_dim.expr_in(&g.dims),
        seq_q.expr_in(&g.dims),
        seq_kv.expr_in(&g.dims),
        canvas0.expr_in(&g.dims),
        emit::NEG,
        emit::buf(spec, *q_buf),
        emit::buf(spec, *k_buf),
        emit::buf(spec, *v_buf),
        emit::buf(spec, *out_buf),
        super::emit::metal_ty(q_dt),
        super::emit::metal_ty(p_dt),
        super::emit::metal_ty(spec.bufs[*out_buf].dtype),
        FLASH,
    ));
    s
}

/// Lower a `TileGraph` containing a `TileOp::RangeLoop` (CSR segment bounds)
/// into Metal 4 source.
pub(crate) fn seg_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let GridPolicy::Tiled {
        x: segments,
        y: lane,
        ..
    } = g.grid
    else {
        return None;
    };
    let (off_buf, map_in, out_buf, op) = g.ops.iter().find_map(|o| {
        let TileOp::RangeLoop {
            bounds,
            hi_off: true,
            roles,
            ..
        } = o
        else {
            return None;
        };
        let body = &roles.first()?.1;
        let map_in = body.iter().find_map(|s| match s {
            TileOp::Map { expr, .. } => Some(expr),
            _ => None,
        })?;
        let (out_buf, op) = body.iter().find_map(|s| match s {
            TileOp::Reduce { dst, op, .. } => Some((dst.0 as usize, *op)),
            _ => None,
        })?;
        Some((bounds.0 as usize, map_in, out_buf, op))
    })?;
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let (id, comb) = emit::red_op(op);
    let join = |a: &str, b: &str| comb.replace("{a}", a).replace("{b}", b);
    let cx = expr::Cx {
        idx: "idx",
        row: "seg",
        col: "col",
        rc: "idx",
        brc: "idx",
        red: "0.0f",
        acc: "0.0f",
        rows: segments,
        cols: lane,
        inner: None,
        row_only: false,
    };
    let mut s = emit::signature(
        spec,
        &[
            "uint seg [[threadgroup_position_in_grid]]",
            "uint tid [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    let mut map_h = expr::LetHoist::block("        ");
    let map_val = expr::expr(spec, map_in, &cx, &mut map_h);
    let map_stmts = map_h.take();
    let out_at = match spec.bufs[out_buf].shape {
        Shape::Scalar => "0u",
        _ => "seg",
    };
    s.push_str(&emit::fill(
        SEGMENT,
        &[
            ("@NSG@", &nsg.to_string()),
            ("@OFF@", &emit::buf(spec, off_buf)),
            ("@ID@", id),
            ("@T@", &t.to_string()),
            ("@MAP_STMTS@", &map_stmts),
            ("@JOIN_ACC@", &join("acc", &map_val)),
            ("@JOIN_SHUFFLE@", &join("acc", "simd_shuffle_down(acc, o)")),
            ("@JOIN_RED@", &join("red", "sm[s]")),
            (
                "@OUT_STORE@",
                &format!("        {}\n", emit::store(spec, out_buf, out_at, "red")),
            ),
        ],
    ));
    Some(s)
}

/// Lower a `TileGraph` containing a `TileOp::StageLoop` with explicit
/// loop-carried state (`carried`) into Metal 4 scan source.
pub(crate) fn scan_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let GridPolicy::Tiled { y: lane, .. } = g.grid else {
        return None;
    };
    let (steps, a_buf, b_buf, h_buf, out_buf) = g.ops.iter().find_map(|o| {
        let TileOp::StageLoop {
            trip_dim,
            carried,
            roles,
            ..
        } = o
        else {
            return None;
        };
        let (h_init, out_dst) = *carried.first()?;
        let body = &roles.first()?.1;
        let inputs = body.iter().find_map(|s| match s {
            TileOp::Map { inputs, .. } if inputs.len() == 3 => Some(inputs),
            _ => None,
        })?;
        Some((
            *trip_dim,
            inputs[0].0 as usize,
            inputs[1].0 as usize,
            h_init.0 as usize,
            out_dst.0 as usize,
        ))
    })?;
    let t = spec.schedule.threads;
    let dimexpr = |d: Dim| -> String {
        match d {
            Dim::Lit(n) => format!("{n}u"),
            Dim::Sym(s) => format!("arg.{s}"),
            Dim::Var(i) => match spec.dims.get(usize::from(i)) {
                Some(name) => format!("arg.{name}"),
                None => d.expr_in(&spec.dims),
            },
        }
    };
    let mut s = emit::signature(
        spec,
        &[
            "uint row [[threadgroup_position_in_grid]]",
            "uint tid [[thread_position_in_threadgroup]]",
        ],
    );
    s.push_str(&emit::fill(
        SCAN,
        &[
            ("@STEPS@", &dimexpr(steps)),
            ("@LANE@", &dimexpr(lane)),
            ("@T@", &t.to_string()),
            ("@ABUF@", &emit::buf(spec, a_buf)),
            ("@BBUF@", &emit::buf(spec, b_buf)),
            ("@HBUF@", &emit::buf(spec, h_buf)),
            ("@OBUF@", &emit::buf(spec, out_buf)),
            ("@OTY@", emit::metal_ty(spec.bufs[out_buf].dtype)),
        ],
    ));
    Some(s)
}

/// Lower a `TileGraph` containing a `TileOp::Select` into cooperative
/// threadgroup-parallel Metal 4 stable top-k source (`T = schedule.threads`
/// per row, single-pass register merge for `k <= 8`, bit-exact tie-breaking
/// and `NaN` ordering across all `T`).
pub(crate) fn topk_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let (in_buf, val_buf, idx_buf, largest) = g.ops.iter().find_map(|o| match o {
        TileOp::Select {
            src,
            val_dst,
            idx_dst,
            largest,
            ..
        } => Some((
            src.0 as usize,
            val_dst.0 as usize,
            idx_dst.0 as usize,
            *largest,
        )),
        _ => None,
    })?;
    Some(super::dense::topk_emit(
        spec, in_buf, val_buf, idx_buf, largest,
    ))
}

/// Lower a `TileGraph` containing `TileOp::RangeLoop` + `TileOp::Gather` +
/// `TileOp::Reduce` into Metal 4 zero-atomic CSR accumulation source.
pub(crate) fn csr_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let Pattern::CsrAccum {
        slots,
        width,
        vocab,
        uniq_buf,
        off_buf,
        scale_param,
        ..
    } = spec.pattern
    else {
        return None;
    };
    let (cnt_buf, src_buf, rows_buf, dst_buf) = g.ops.iter().find_map(|o| {
        let TileOp::RangeLoop {
            bounds,
            hi_off: false,
            roles,
            ..
        } = o
        else {
            return None;
        };
        let body = &roles.first()?.1;
        let (src_buf, rows_buf) = body.iter().find_map(|s| match s {
            TileOp::Gather { src, index, .. } => Some((src.0 as usize, index.0 as usize)),
            _ => None,
        })?;
        let dst_buf = body.iter().find_map(|s| match s {
            TileOp::Reduce { dst, .. } => Some(dst.0 as usize),
            _ => None,
        })?;
        Some((bounds.0 as usize, src_buf, rows_buf, dst_buf))
    })?;
    let t = spec.schedule.threads;
    let mut s = emit::signature(
        spec,
        &[
            "uint tid [[thread_position_in_threadgroup]]",
            "uint slot [[threadgroup_position_in_grid]]",
        ],
    );
    let dst = emit::buf(spec, dst_buf);
    let (wx, vx) = (width.expr_in(&g.dims), vocab.expr_in(&g.dims));
    let at = if matches!(spec.bufs[dst_buf].shape, Shape::Mat(r0, _) if r0.same_in(vocab, &g.dims))
    {
        format!("ulong(tok) * {wx} + r")
    } else {
        format!("ulong(r) * {vx} + tok")
    };
    s.push_str(&format!(
        "    if (slot >= {}) return;
    uint cnt = {}[slot];
    if (cnt == 0u) return;
    uint first = {}[slot];
    uint tok = {}[slot];
    float scale = float(arg.{});
    for (uint r = tid; r < {w}; r += {t}u) {{
        float g = 0.0f;
        for (uint p = 0u; p < cnt; ++p) {{
            g += float({src}[ulong({rows}[first + p]) * {w} + r]);
        }}
        ulong at = {at};
        {dst}[at] = {dty}(float({dst}[at]) + scale * g);
    }}
}}
",
        slots.expr_in(&g.dims),
        emit::buf(spec, cnt_buf),
        emit::buf(spec, off_buf),
        emit::buf(spec, uniq_buf),
        g.scalars[scale_param].name,
        w = wx,
        src = emit::buf(spec, src_buf),
        rows = emit::buf(spec, rows_buf),
        dty = emit::metal_ty(spec.bufs[dst_buf].dtype),
    ));
    Some(s)
}

/// Lower a `TileGraph` with `GridPolicy::Tiled { x: outer, y: inner, z: reduce
/// }` and paired `Map` + `Reduce` ops into Metal 4 multi-accumulator reduction
/// source.
pub(crate) fn axis_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let GridPolicy::Tiled {
        x: outer,
        y: inner,
        z: reduce,
    } = g.grid
    else {
        return None;
    };
    let mut pairs = Vec::new();
    let mut pending_expr = None;
    for op in &g.ops {
        match op {
            TileOp::Map { expr, .. } => pending_expr = Some(expr),
            TileOp::Reduce { dst, op, .. } => {
                pairs.push((*op, pending_expr.take()?, dst.0 as usize));
            }
            _ => {}
        }
    }
    if pairs.is_empty() {
        return None;
    }
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let k_cnt = pairs.len();
    let cx = expr::Cx {
        idx: "idx",
        row: "oi",
        col: "col",
        rc: "idx",
        brc: "idx",
        red: "0.0f",
        acc: "0.0f",
        rows: outer,
        cols: reduce,
        inner: Some(inner),
        row_only: false,
    };
    let mut s = emit::signature(
        spec,
        &[
            "uint oi [[threadgroup_position_in_grid]]",
            "uint tid [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    s.push_str(&format!(
        "    threadgroup float sm[{}];\n\
         \x20   uint inner = max(1u, {});\n\
         \x20   uint red_n = {};\n\
         \x20   uint o = oi / inner;\n\
         \x20   uint j = oi - o * inner;\n",
        k_cnt * nsg as usize,
        inner.expr_in(&g.dims),
        reduce.expr_in(&g.dims),
    ));
    for (k, (op, _, _)) in pairs.iter().enumerate() {
        let (id, _) = emit::red_op(*op);
        s.push_str(&format!("    float acc_{k} = {id};\n"));
    }
    s.push_str(&format!(
        "    for (uint col = tid; col < red_n; col += {t}u) {{\n\
         \x20       ulong or_idx = ulong(o) * red_n + col;\n\
         \x20       ulong idx = or_idx * inner + j;\n"
    ));
    let mut ax_h = expr::LetHoist::block("        ");
    for (k, (op, e, _)) in pairs.iter().enumerate() {
        let (_, comb) = emit::red_op(*op);
        let rhs = expr::expr(spec, e, &cx, &mut ax_h);
        s.push_str(&ax_h.take());
        let joined = comb
            .replace("{a}", &format!("acc_{k}"))
            .replace("{b}", &rhs);
        s.push_str(&format!("        acc_{k} = {joined};\n"));
    }
    s.push_str("    }\n    for (ushort off = 16; off > 0; off >>= 1) {\n");
    for (k, (op, _, _)) in pairs.iter().enumerate() {
        let (_, comb) = emit::red_op(*op);
        let joined = comb
            .replace("{a}", &format!("acc_{k}"))
            .replace("{b}", &format!("simd_shuffle_down(acc_{k}, off)"));
        s.push_str(&format!("        acc_{k} = {joined};\n"));
    }
    s.push_str("    }\n    if (lane == 0u) {\n");
    for k in 0..k_cnt {
        s.push_str(&format!("        sm[{k}u * {nsg}u + sg] = acc_{k};\n"));
    }
    s.push_str(
        "    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (tid == 0u) {\n",
    );
    for (k, (op, _, dst)) in pairs.iter().enumerate() {
        let (_, comb) = emit::red_op(*op);
        let joined = comb
            .replace("{a}", "red")
            .replace("{b}", &format!("sm[{k}u * {nsg}u + s]"));
        let out_at = match spec.bufs[*dst].shape {
            Shape::Scalar => "0u",
            _ => "oi",
        };
        s.push_str(&format!(
            "        {{\n\
             \x20           float red = sm[{k}u * {nsg}u];\n\
             \x20           for (uint s = 1u; s < {nsg}u; ++s) {{ red = {joined}; }}\n\
             \x20           {}\n\
             \x20       }}\n",
            emit::store(spec, *dst, out_at, "red"),
        ));
    }
    s.push_str("    }\n}\n");
    Some(s)
}

/// Emit a validated `TileGraph` containing `RangeLoop` + `Gather` + `Mma` as
/// Metal 4 grouped/ragged MoE GEMM source.
pub(crate) fn ragged_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let ok = g.ops.iter().any(|o| {
        matches!(
            o,
            TileOp::RangeLoop { hi_off: true, roles, .. }
                if roles.first().is_some_and(|(_, body)| {
                    body.iter().any(|s| matches!(s, TileOp::Gather { .. }))
                        && body.iter().any(|s| matches!(s, TileOp::Mma { .. }))
                })
        )
    });
    if !ok {
        return None;
    }
    Some(super::ragged::ragged_gemm(spec, &spec.pattern))
}

/// Emit a validated `TileGraph` with `RangeLoop` + `Gather` + `Mma` as Metal 4
/// block-sparse attention forward source.
pub(crate) fn sparse_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let ok = g.ops.iter().any(|o| {
        matches!(
            o,
            TileOp::RangeLoop { hi_off: false, roles, .. }
                if roles.first().is_some_and(|(_, b)| {
                    b.iter().any(|s| matches!(s, TileOp::Gather { .. }))
                        && b.iter().any(|s| matches!(s, TileOp::Mma { .. }))
                })
        )
    });
    if !ok {
        return None;
    }
    Some(super::attn::sparse_attn(spec, &spec.pattern))
}

/// Emit a validated `TileGraph` with `RangeLoop` + `Gather` + pullback `Mma`
/// ops as Metal 4 sparse attention pullback source.
pub(crate) fn spull_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let ok = g.ops.iter().any(|o| {
        matches!(
            o,
            TileOp::RangeLoop { hi_off: false, roles, .. }
                if roles.first().is_some_and(|(_, b)| {
                    b.iter().filter(|s| matches!(s, TileOp::Mma { .. })).count() >= 3
                })
        )
    });
    if !ok {
        return None;
    }
    Some(super::attn::sparse_pull(spec, &spec.pattern))
}

/// Emit a validated `TileGraph` with iterative `StageLoop` + final `Mma` as
/// Metal 4 small-SPD whitener source.
pub(crate) fn spd_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let ok = g.ops.iter().any(|o| {
        matches!(
            o,
            TileOp::StageLoop { carried, roles, .. }
                if !carried.is_empty() && roles.first().is_some_and(|(_, b)| b.len() >= 3)
        )
    });
    if !ok {
        return None;
    }
    Some(super::special::small_spd(spec, &spec.pattern))
}

/// Emit a validated `TileGraph` with normalization `StageLoop` as Metal 4
/// Sinkhorn-Knopp source.
pub(crate) fn sink_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let ok = g.ops.iter().any(|o| {
        matches!(
            o,
            TileOp::StageLoop { roles, .. }
                if roles.first().is_some_and(|(_, b)| {
                    b.iter().any(|s| matches!(s, TileOp::Reduce { .. }))
                        && b.iter().any(|s| matches!(s, TileOp::Map { .. }))
                })
        )
    });
    if !ok {
        return None;
    }
    Some(super::special::sink4(spec, &spec.pattern))
}

/// Emit a validated `TileGraph` with fused `Map` + `Reduce` as Metal 4 mHC-4
/// update source.
pub(crate) fn mhc_spec(g: &TileGraph, spec: &KernelSpec) -> Option<String> {
    let ok = g.ops.iter().any(|o| matches!(o, TileOp::Map { .. }))
        && g.ops.iter().any(|o| matches!(o, TileOp::Reduce { .. }));
    if !ok {
        return None;
    }
    Some(super::special::mhcupd(spec, &spec.pattern))
}
