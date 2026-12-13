//! Apple Metal 4 MSL lowering for `Pattern::Map`, `Pattern::RowReduce`, and
//! `Pattern::FlashAttn` [`TileGraph`]s.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::super::metal::{emit, expr};
use super::super::uop::{AttnMask, Dim, Expr, KernelSpec, Pattern, Shape, is_colpost};
use super::graph::{TileGraph, TileOp};
use super::target::GridPolicy;

const MAP_SCALAR: &str = include_str!("../map_scalar.metal");
const MAP_VECTOR: &str = include_str!("../map_vector.metal");
const REDUCE: &str = include_str!("../reduce.metal");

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
    s.push_str(&format!(
        "{fwd_mode}\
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
         #define Q_BUF {}\n\
         #define K_BUF {}\n\
         #define V_BUF {}\n\
         #define OUT_BUF {}\n\
         #define Q_TY {}\n\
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
        spec.bufs[*q_buf].dtype.metal(),
        spec.bufs[*out_buf].dtype.metal(),
        include_str!("../flash.metal"),
    ));
    s
}
