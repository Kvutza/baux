//! Apple Metal 4 MSL renderer (`simdgroup_float8x8`, `simd_shuffle_down`,
//! 0 FP atomics, register-only accumulators).
//!
//! Binding convention shared with the host: `spec.bufs[i]` is `[[buffer(i)]]`,
//! the uniform `struct <name>Arg` is `[[buffer(bufs.len())]]` holding every
//! `spec.dims` entry (`uint`) followed by every `spec.scalars` entry in order
//! (see [`arg_words`]); [`launch`] gives the threadgroup grid.
//!
//! Layouts (row-major, element `[b, r, c]` at `(b * R + r) * C + c`):
//! - `Map`: flat grid over `rows * cols`; `idx = row * cols + col`; `BufRowCol`
//!   and stores use shape-directed broadcast indexing (`Scalar` -> `0`,
//!   `Vec(cols)` -> `col`, `Vec(rows)` -> `row`, `Mat`/`BatchedMat` -> `idx`).
//! - `RowReduce`: one threadgroup per row. `out_buf` and per-row `post` stores
//!   (`Scalar` / `Vec(rows)`) are written by `tid == 0`; per-column `post`
//!   stores (`Mat` / `Vec(cols)`) broadcast `red` via `sm[0]` and run for every
//!   `col` with `idx = row * cols + col` and `Expr::RedVal` bound to `red`.
//! - `SegmentReduce`: one threadgroup per segment (`seg` is the grid x).
//!   Threads stride `[off[seg], off[seg + 1])` folding `map_in` at `idx =
//!   off[seg] + col`, `row = seg`, `col = col`; simdgroup shuffles and a
//!   threadgroup combine reduce the partials, then `tid == 0` stores
//!   `out[seg]`. An empty segment yields the op identity.
//! - `Scan`: one threadgroup per row (`row` is the grid x). Threads stride
//!   lanes (`l = tid; l < lane; l += threads`); per owned lane the carry `h` is
//!   a scalar register seeded from `h_buf[row, l]` and stepped `h = a_t * h +
//!   b_t` over `t`, storing every step to `out[row, t, l]`. Lanes are
//!   independent, so no scratch or barriers.
//! - `Gemm`: `A` is `[b][m][k]` (`[b][k][m]` if `trans_a`), `B` is `[b][k][n]`
//!   (`[b][n][k]` if `trans_b`), `C` is `[b][m][n]`. A buffer whose shape is
//!   not `BatchedMat` is shared by every batch (stride 0). `split_k` is
//!   ignored.
//! - `CsrAccum`: `src[row, r]` at `row * width + r`, `dst[r, tok]` at `r *
//!   vocab + tok`.
//! - `FlashAttn`: `q`/`out` are `[heads][seq_q][head_dim]`, `k`/`v` are
//!   `[heads][seq_kv][head_dim]`; scores are scaled by `rsqrt(head_dim)`;
//!   causal keeps `j <= i`. One threadgroup per `(query, head)`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, Program, ReduceOp, Shape, UnOp,
};

const HEAD: &str = include_str!("prelude.metal");
const HEAD_SIMD: &str = include_str!("prelude_simd.metal");
const HEAD_TOPS: &str = include_str!("prelude_tops.metal");
const SNAKE: &str = include_str!("snake.metal");
const CAST_TRANS: &str = include_str!("cast_trans.metal");
const MAP_SCALAR: &str = include_str!("map_scalar.metal");
const MAP_VECTOR: &str = include_str!("map_vector.metal");
const REDUCE: &str = include_str!("reduce.metal");
const SEGMENT: &str = include_str!("segment.metal");
const SCAN: &str = include_str!("scan.metal");
const CAST_VEC: &str = include_str!("cast_vec.metal");
const GEMM_SPLITK: &str = include_str!("gemm_splitk.metal");
const SPLITK_SUM: &str = include_str!("splitk_sum.metal");

fn uses_simd(spec: &KernelSpec) -> bool {
    matches!(spec.pattern, Pattern::SmallSpd { .. })
}
const NEG: &str = "-3.4028235e38f";
const POS: &str = "3.4028235e38f";

fn vec_w(v: u32) -> u32 {
    if v >= 4 {
        4
    } else if v >= 2 {
        2
    } else {
        1
    }
}

fn flash_tops(spec: &KernelSpec) -> bool {
    if spec.schedule.threads < 32 {
        return false;
    }
    let ok = |dt: DType| matches!(dt, DType::F16 | DType::Bf16 | DType::F32);
    match &spec.pattern {
        Pattern::FlashAttn {
            q_buf,
            k_buf,
            v_buf,
            ..
        } => {
            let dt = spec.bufs[*q_buf].dtype;
            ok(dt) && spec.bufs[*k_buf].dtype == dt && spec.bufs[*v_buf].dtype == dt
        }
        Pattern::SparseAttnPull {
            q_buf,
            k_buf,
            v_buf,
            do_buf,
            sel_buf,
            cnt_buf,
            ..
        } => {
            if *sel_buf != *cnt_buf || spec.bufs.len() < 10 {
                return false;
            }
            let dt = spec.bufs[*q_buf].dtype;
            ok(dt)
                && spec.bufs[*k_buf].dtype == dt
                && spec.bufs[*v_buf].dtype == dt
                && spec.bufs[*do_buf].dtype == dt
        }
        _ => false,
    }
}

fn uses_tops(spec: &KernelSpec) -> bool {
    if flash_tops(spec) {
        return true;
    }
    if !spec.schedule.use_tensorops {
        return false;
    }
    let Pattern::Gemm {
        accum,
        a_buf,
        b_buf,
        c_buf,
        alpha_param,
        epilogue,
        ..
    } = &spec.pattern
    else {
        return false;
    };
    if *accum && (alpha_param.is_some() || epilogue.is_some()) {
        return false;
    }
    if let Some(ep) = epilogue
        && ep.needs_coords()
    {
        return false;
    }
    let ok = |i: usize| matches!(spec.bufs[i].dtype, DType::F16 | DType::Bf16 | DType::F32);
    let a_dt = spec.bufs[*a_buf].dtype;
    let b_dt = spec.bufs[*b_buf].dtype;
    let c_dt = spec.bufs[*c_buf].dtype;
    if (a_dt == DType::F32 || b_dt == DType::F32) && c_dt != DType::F32 {
        return false;
    }
    ok(*a_buf) && ok(*b_buf) && ok(*c_buf)
}

/// Threadgroup grid for one dispatch (`threads` per group).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub groups: [u32; 3],
    pub threads: u32,
}

fn fill(tpl: &str, kv: &[(&str, &str)]) -> String {
    let mut s = tpl.to_string();
    for (k, v) in kv {
        s = s.replace(k, v);
    }
    s
}

fn tiles(n: u32) -> u32 {
    n.max(1).div_ceil(8) * 8
}

fn buf(spec: &KernelSpec, i: usize) -> String {
    format!("b_{}", spec.bufs[i].name)
}

fn load(spec: &KernelSpec, i: usize, at: &str) -> String {
    format!("float({}[{at}])", buf(spec, i))
}

fn store(spec: &KernelSpec, i: usize, at: &str, val: &str) -> String {
    format!(
        "{}[{at}] = {}({val});",
        buf(spec, i),
        spec.bufs[i].dtype.metal()
    )
}

/// Index bindings for `Expr` rendering.
struct Cx {
    idx: &'static str,
    row: &'static str,
    col: &'static str,
    rc: &'static str,
    brc: &'static str,
    red: &'static str,
    acc: &'static str,
    rows: Dim,
    cols: Dim,
    inner: Option<Dim>,
    row_only: bool,
}

fn slot(shape: Shape, dims: &[&str], cx: &Cx) -> &'static str {
    if let Some(inn) = cx.inner {
        return match shape {
            Shape::Scalar => "0u",
            Shape::Vec(d) if d.same_in(cx.cols, dims) => cx.col,
            Shape::Vec(d) if d.same_in(inn, dims) => "j",
            Shape::Vec(d) if d.same_in(cx.rows, dims) => "o",
            Shape::Vec(_) => cx.row,
            Shape::Mat(a, b) if a.same_in(cx.rows, dims) && b.same_in(inn, dims) => cx.row,
            Shape::Mat(..) | Shape::BatchedMat(..) => cx.rc,
        };
    }
    if cx.row_only {
        return match shape {
            Shape::Scalar => "0u",
            Shape::Vec(_) => cx.row,
            Shape::Mat(..) => cx.rc,
            Shape::BatchedMat(..) => cx.brc,
        };
    }
    match shape {
        Shape::Scalar => "0u",
        Shape::Vec(d) if d.same_in(cx.cols, dims) => cx.col,
        Shape::Vec(d) if d.same_in(cx.rows, dims) => cx.row,
        Shape::Vec(_) => cx.row,
        Shape::Mat(..) => cx.rc,
        Shape::BatchedMat(..) => cx.brc,
    }
}

fn lit(v: f32) -> String {
    if v.is_infinite() {
        return if v > 0.0 { POS } else { NEG }.to_string();
    }
    format!("{v:?}f")
}

struct LetHoist<'a> {
    indent: &'a str,
    sep: &'a str,
    seq: u32,
    stmts: String,
    env: Vec<(u32, String)>,
}

impl<'a> LetHoist<'a> {
    fn block(indent: &'a str) -> Self {
        Self {
            indent,
            sep: "\n",
            seq: 0,
            stmts: String::new(),
            env: Vec::new(),
        }
    }

    fn inline() -> Self {
        Self {
            indent: "",
            sep: " ",
            seq: 0,
            stmts: String::new(),
            env: Vec::new(),
        }
    }

    fn take(&mut self) -> String {
        core::mem::take(&mut self.stmts)
    }
}

fn expr_idx(spec: &KernelSpec, e: &Expr, cx: &Cx, h: &mut LetHoist<'_>) -> String {
    match e {
        Expr::Row => format!("ulong({})", cx.row),
        Expr::Col => format!("ulong({})", cx.col),
        Expr::Idx => format!("ulong({})", cx.idx),
        Expr::Dim(d) => format!("ulong({})", d.expr_in(&spec.dims)),
        Expr::ConstU32(v) => format!("{v}ul"),
        Expr::BufElem(i) if spec.bufs[*i].dtype == DType::U32 => {
            format!("ulong({}[{}])", buf(spec, *i), cx.idx)
        }
        Expr::BufRowCol(i) if spec.bufs[*i].dtype == DType::U32 => {
            format!(
                "ulong({}[{}])",
                buf(spec, *i),
                slot(spec.bufs[*i].shape, &spec.dims, cx)
            )
        }
        Expr::Load(i, idx) if spec.bufs[*i].dtype == DType::U32 => {
            format!("ulong({}[{}])", buf(spec, *i), expr_idx(spec, idx, cx, h))
        }
        Expr::Fma(a, b, c) => format!(
            "({} * {} + {})",
            expr_idx(spec, a, cx, h),
            expr_idx(spec, b, cx, h),
            expr_idx(spec, c, cx, h)
        ),
        Expr::Bin(BinOp::Add, a, b) => format!(
            "({} + {})",
            expr_idx(spec, a, cx, h),
            expr_idx(spec, b, cx, h)
        ),
        Expr::Bin(BinOp::Sub, a, b) => format!(
            "({} - {})",
            expr_idx(spec, a, cx, h),
            expr_idx(spec, b, cx, h)
        ),
        Expr::Bin(BinOp::Mul, a, b) => format!(
            "({} * {})",
            expr_idx(spec, a, cx, h),
            expr_idx(spec, b, cx, h)
        ),
        Expr::Let(id, rhs, body) => {
            let val = expr(spec, rhs, cx, h);
            let name = format!("_v{}", h.seq);
            h.seq += 1;
            h.stmts
                .push_str(&format!("{}const float {name} = {val};{}", h.indent, h.sep));
            h.env.push((*id, name));
            let out = expr_idx(spec, body, cx, h);
            h.env.pop();
            out
        }
        _ => format!("ulong(uint({}))", expr(spec, e, cx, h)),
    }
}

fn expr(spec: &KernelSpec, e: &Expr, cx: &Cx, h: &mut LetHoist<'_>) -> String {
    match e {
        Expr::BufElem(i) => load(spec, *i, cx.idx),
        Expr::BufRowCol(i) => load(spec, *i, slot(spec.bufs[*i].shape, &spec.dims, cx)),
        Expr::Load(i, idx) => format!("(float({}[{}]))", buf(spec, *i), expr_idx(spec, idx, cx, h)),
        Expr::Param(i) => {
            let p = spec.scalars[*i];
            format!("float(arg.{})", p.name)
        }
        Expr::Dim(d) => format!("float({})", d.expr_in(&spec.dims)),
        Expr::RedVal => cx.red.to_string(),
        Expr::Acc => cx.acc.to_string(),
        Expr::ConstF32(v) => lit(*v),
        Expr::ConstU32(v) => format!("{v}.0f"),
        Expr::Idx => format!("float({})", cx.idx),
        Expr::Row => format!("float({})", cx.row),
        Expr::Col => format!("float({})", cx.col),
        Expr::IsDiag => format!("({} == {} ? 1.0f : 0.0f)", cx.row, cx.col),
        Expr::Un(op, x) => {
            let v = expr(spec, x, cx, h);
            match op {
                UnOp::Neg => format!("(-{v})"),
                UnOp::Abs => format!("fabs({v})"),
                UnOp::Sqrt => format!("sqrt({v})"),
                UnOp::Rsqrt => format!("metal::precise::rsqrt({v})"),
                UnOp::Exp => format!("exp({v})"),
                UnOp::Log => format!("log({v})"),
                UnOp::Tanh => format!("tanh({v})"),
                UnOp::ToF32 => v,
                UnOp::ToF16 => format!("float(half({v}))"),
            }
        }
        Expr::Bin(op, a, b) => {
            let x = expr(spec, a, cx, h);
            let y = expr(spec, b, cx, h);
            match op {
                BinOp::Add => format!("({x} + {y})"),
                BinOp::Sub => format!("({x} - {y})"),
                BinOp::Mul => format!("({x} * {y})"),
                BinOp::Div => format!("({x} / {y})"),
                BinOp::Max => format!("max({x}, {y})"),
                BinOp::Min => format!("min({x}, {y})"),
            }
        }
        Expr::Fma(a, b, c) => {
            let va = expr(spec, a, cx, h);
            let vb = expr(spec, b, cx, h);
            let vc = expr(spec, c, cx, h);
            format!("fma({va}, {vb}, {vc})")
        }
        Expr::Select(c, t, f) => {
            let vc = expr(spec, c, cx, h);
            let vt = expr(spec, t, cx, h);
            let vf = expr(spec, f, cx, h);
            format!("select({vf}, {vt}, ({vc}) > 0.0f)")
        }
        Expr::Let(id, rhs, body) => {
            let val = expr(spec, rhs, cx, h);
            let name = format!("_v{}", h.seq);
            h.seq += 1;
            h.stmts
                .push_str(&format!("{}const float {name} = {val};{}", h.indent, h.sep));
            h.env.push((*id, name));
            let out = expr(spec, body, cx, h);
            h.env.pop();
            out
        }
        Expr::Var(id) => h
            .env
            .iter()
            .rev()
            .find(|(k, _)| *k == *id)
            .map(|(_, s)| s.clone())
            .unwrap_or_else(|| format!("_v{id}")),
    }
}

fn arg_struct(spec: &KernelSpec) -> String {
    let mut fields: Vec<String> = spec.dims.iter().map(|d| format!("    uint {d};")).collect();
    fields.extend(
        spec.scalars
            .iter()
            .map(|p| format!("    {} {};", p.dtype.metal(), p.name)),
    );
    if fields.is_empty() {
        fields.push(String::from("    uint pad;"));
    }
    format!("struct {}Arg {{\n{}\n}};\n\n", spec.name, fields.join("\n"))
}

fn signature_ex(spec: &KernelSpec, extra: &[&str], non_const: &[usize]) -> String {
    let mut params: Vec<String> = spec
        .bufs
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let cv = if b.access == Access::Read && !non_const.contains(&i) {
                "const "
            } else {
                ""
            };
            format!(
                "    device {cv}{}* b_{} [[buffer({i})]]",
                b.dtype.metal(),
                b.name
            )
        })
        .collect();
    params.push(format!(
        "    constant {}Arg& arg [[buffer({})]]",
        spec.name,
        spec.bufs.len()
    ));
    params.extend(extra.iter().map(|e| format!("    {e}")));
    format!("kernel void {}(\n{}\n) {{\n", spec.name, params.join(",\n"))
}

fn signature(spec: &KernelSpec, extra: &[&str]) -> String {
    signature_ex(spec, extra, &[])
}

fn stride(spec: &KernelSpec, i: usize, elems: &str) -> String {
    match spec.bufs[i].shape {
        Shape::BatchedMat(..) => elems.to_string(),
        _ => "0u".to_string(),
    }
}

/// Evaluate every store expression into `st_k` temporaries first (so
/// read-write buffers observe pre-store values), then emit the stores.
fn store_block(spec: &KernelSpec, cx: &Cx, stores: &[(usize, Expr)], indent: &str) -> String {
    let mut hoist = LetHoist::block(indent);
    let mut out = String::new();
    for (k, (_, e)) in stores.iter().enumerate() {
        let val = expr(spec, e, cx, &mut hoist);
        out.push_str(&hoist.take());
        out.push_str(&format!("{indent}const float st_{k} = {val};\n"));
    }
    for (k, (dst, _)) in stores.iter().enumerate() {
        let at = slot(spec.bufs[*dst].shape, &spec.dims, cx);
        out.push_str(&format!(
            "{indent}{}\n",
            store(spec, *dst, at, &format!("st_{k}"))
        ));
    }
    out
}

fn map(spec: &KernelSpec, rows: Dim, cols: Dim, stores: &[(usize, Expr)]) -> String {
    let vw = vec_w(spec.schedule.vec_width);
    let cx = Cx {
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
    // Evaluate every store expression before writing so read-write buffers
    // (e.g. `muon_mom`, linear in-place `polya_gamma`) observe pre-store
    // values.
    let body = store_block(spec, &cx, stores, "        ");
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
        let mut s = signature(spec, &["uint idx [[thread_position_in_grid]]"]);
        s.push_str(&fill(
            MAP_SCALAR,
            &[
                ("@COLS@", &cols.expr_in(&spec.dims)),
                ("@ROWS@", &rows.expr_in(&spec.dims)),
                ("@RC@", &rc_code("    ")),
                ("@BODY@", &store_block(spec, &cx, stores, "    ")),
            ],
        ));
        return s;
    }
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    let vw_text = vw.to_string();
    s.push_str(&fill(
        MAP_VECTOR,
        &[
            ("@COLS@", &cols.expr_in(&spec.dims)),
            ("@ROWS@", &rows.expr_in(&spec.dims)),
            ("@VW@", &vw_text),
            ("@RC@", &rc_code("        ")),
            ("@BODY@", &body),
        ],
    ));
    s
}

fn is_colpost(shape: Shape, dims: &[&str], rows: Dim, cols: Dim) -> bool {
    match shape {
        Shape::Mat(..) | Shape::BatchedMat(..) => true,
        Shape::Vec(d) => d.same_in(cols, dims) && !d.same_in(rows, dims),
        Shape::Scalar => false,
    }
}

fn reduce(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::RowReduce {
        rows,
        cols,
        op,
        map_in,
        out_buf,
        post,
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let (id, comb) = match op {
        ReduceOp::Sum => ("0.0f", "{a} + {b}"),
        ReduceOp::Max => (NEG, "max({a}, {b})"),
        ReduceOp::Min => (POS, "min({a}, {b})"),
    };
    let join = |a: &str, b: &str| comb.replace("{a}", a).replace("{b}", b);
    let map_cx = Cx {
        idx: "idx",
        row: "row",
        col: "col",
        rc: "idx",
        brc: "idx",
        red: "0.0f",
        acc: "0.0f",
        rows: *rows,
        cols: *cols,
        inner: None,
        row_only: false,
    };
    let row_cx = Cx {
        idx: "row",
        row: "row",
        col: "0u",
        rc: "row",
        brc: "row",
        red: "red",
        acc: "0.0f",
        rows: *rows,
        cols: *cols,
        inner: None,
        row_only: true,
    };
    let col_cx = Cx {
        idx: "idx",
        row: "row",
        col: "col",
        rc: "idx",
        brc: "idx",
        red: "red",
        acc: "0.0f",
        rows: *rows,
        cols: *cols,
        inner: None,
        row_only: false,
    };
    let mut row_eval = String::new();
    let mut row_wr = String::new();
    let mut col_eval = String::new();
    let mut col_wr = String::new();
    let mut row_h = LetHoist::block("        ");
    let mut col_h = LetHoist::block("        ");
    for (k, (dst, e)) in post.iter().enumerate() {
        if is_colpost(spec.bufs[*dst].shape, &spec.dims, *rows, *cols) {
            let at = slot(spec.bufs[*dst].shape, &spec.dims, &col_cx);
            let val = expr(spec, e, &col_cx, &mut col_h);
            col_eval.push_str(&col_h.take());
            col_eval.push_str(&format!("        const float pt_{k} = {val};\n"));
            col_wr.push_str(&format!(
                "        {}\n",
                store(spec, *dst, at, &format!("pt_{k}"))
            ));
        } else {
            let at = slot(spec.bufs[*dst].shape, &spec.dims, &row_cx);
            let val = expr(spec, e, &row_cx, &mut row_h);
            row_eval.push_str(&row_h.take());
            row_eval.push_str(&format!("        const float pt_{k} = {val};\n"));
            row_wr.push_str(&format!(
                "        {}\n",
                store(spec, *dst, at, &format!("pt_{k}"))
            ));
        }
    }
    let row_post = format!("{row_eval}{row_wr}");
    let col_post = format!("{col_eval}{col_wr}");
    let out_at = match spec.bufs[*out_buf].shape {
        Shape::Scalar => "0u",
        _ => "row",
    };
    let mut s = signature(
        spec,
        &[
            "uint row [[threadgroup_position_in_grid]]",
            "uint tid [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    let mut map_h = LetHoist::block("        ");
    let map_val = expr(spec, map_in, &map_cx, &mut map_h);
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
    s.push_str(&fill(
        REDUCE,
        &[
            ("@NSG@", &nsg.to_string()),
            ("@COLS@", &cols.expr_in(&spec.dims)),
            ("@ID@", id),
            ("@T@", &t.to_string()),
            ("@MAP_STMTS@", &map_stmts),
            ("@JOIN_ACC@", &join("acc", &map_val)),
            ("@JOIN_SHUFFLE@", &join("acc", "simd_shuffle_down(acc, o)")),
            ("@JOIN_RED@", &join("red", "sm[s]")),
            (
                "@OUT_STORE@",
                &format!("        {}\n", store(spec, *out_buf, out_at, "red")),
            ),
            ("@ROW_POST@", &row_post),
            ("@COL_PRE@", &col_pre),
            ("@COL_BLOCK@", &col_block),
        ],
    ));
    s
}

fn sg_grid(fm: u32, fn_: u32, nsg: u32) -> (u32, u32) {
    let mut best = None;
    for sm in 1..=nsg {
        if nsg % sm != 0 {
            continue;
        }
        let sn = nsg / sm;
        if sm <= fm && sn <= fn_ {
            let (tm, tn) = (fm.div_ceil(sm), fn_.div_ceil(sn));
            let score = (tm * tn, tm + tn);
            if best.map_or(true, |(bs, _, _)| score < bs) {
                best = Some((score, sm, sn));
            }
        }
    }
    if let Some((_, sm, sn)) = best {
        return (sm, sn);
    }
    let sm = fm.min(nsg).max(1);
    let sn = fn_.min(nsg / sm).max(1);
    (sm, sn)
}

fn tile_load(
    dst: &str,
    src: &str,
    off: &str,
    r0: &str,
    c0: &str,
    rmax: &str,
    cmax: &str,
    rows: u32,
    cols: u32,
    ld: u32,
    t: u32,
    f32_buf: bool,
    a4: &str,
    fast: bool,
) -> String {
    let total = rows * cols;
    let total4 = rows * (cols / 4);
    if fast && total4 >= t {
        let c4 = cols / 4;
        if f32_buf {
            format!(
                "            if ({a4}) {{\n\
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
                 \x20           }}\n"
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
    } else if fast {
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

fn mac_loop(
    bk: u32,
    sg_m: u32,
    tm: u32,
    tn: u32,
    fm_tot: u32,
    fn_tot: u32,
    exact: bool,
    trans_a: bool,
    trans_b: bool,
    lda: u32,
    ldb: u32,
) -> String {
    let mut s = String::new();
    s.push_str("        #pragma unroll\n");
    s.push_str(&format!(
        "        for (uint kk = 0u; kk < {bk}u; kk += 8u) {{\n"
    ));
    if !exact {
        s.push_str(&format!("            if (sg_r < {sg_m}u) {{\n"));
    }
    for j in 0..tn {
        s.push_str(&format!("            simdgroup_float8x8 fb_{j};\n"));
        let fn_e = format!("(sg_c * {tn}u + {j}u)");
        let lb = if trans_b {
            format!(
                "simdgroup_load(fb_{j}, Bs + {fn_e} * 8u * {ldb}u + kk, {ldb}u, ulong2(0), true);"
            )
        } else {
            format!("simdgroup_load(fb_{j}, Bs + kk * {ldb}u + {fn_e} * 8u, {ldb}u);")
        };
        if exact {
            s.push_str(&format!("            {lb}\n"));
        } else {
            s.push_str(&format!("            if ({fn_e} < {fn_tot}u) {{ {lb} }}\n"));
        }
    }
    for i in 0..tm {
        let fm_e = format!("(sg_r * {tm}u + {i}u)");
        let la = if trans_a {
            format!("simdgroup_load(fa, As + kk * {lda}u + {fm_e} * 8u, {lda}u, ulong2(0), true);")
        } else {
            format!("simdgroup_load(fa, As + {fm_e} * 8u * {lda}u + kk, {lda}u);")
        };
        if exact {
            s.push_str("            {\n");
        } else {
            s.push_str(&format!("            if ({fm_e} < {fm_tot}u) {{\n"));
        }
        s.push_str(&format!("                simdgroup_float8x8 fa; {la}\n"));
        for jj in 0..tn {
            // MLX steel serpentine traversal preserves B-fragment register
            // locality.
            let j = if i % 2 == 1 { tn - 1 - jj } else { jj };
            if exact {
                s.push_str(&format!(
                    "                simdgroup_multiply_accumulate(acc_{i}_{j}, fa, fb_{j}, acc_{i}_{j});\n"
                ));
            } else {
                let fn_e = format!("(sg_c * {tn}u + {j}u)");
                s.push_str(&format!(
                    "                if ({fn_e} < {fn_tot}u) simdgroup_multiply_accumulate(acc_{i}_{j}, fa, fb_{j}, acc_{i}_{j});\n"
                ));
            }
        }
        s.push_str("            }\n");
    }
    if !exact {
        s.push_str("            }\n");
    }
    s.push_str("        }\n");
    s
}

fn gemm_tensorops(spec: &KernelSpec, p: &Pattern) -> String {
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
    let sc = spec.schedule;
    let (bm, bn) = (tiles(sc.bm), tiles(sc.bn));
    let nsg = (sc.threads / 32).max(1);
    let relax = if sc.relax_fp { "true" } else { "false" };
    let sw_lim = if sc.swizzle_log == 0 {
        4u32
    } else {
        1u32 << sc.swizzle_log.min(3)
    };
    if use_splitk(spec) {
        let minor_m = if sc.minor_m { "true" } else { "false" };
        let mut s = signature_ex(
            spec,
            &[
                "uint3 tg [[threadgroup_position_in_grid]]",
                "uint tid [[thread_index_in_threadgroup]]",
            ],
            &[*a_buf, *b_buf],
        );
        s.push_str(&fill(
            GEMM_SPLITK,
            &[
                ("@BM@", &bm.to_string()),
                ("@BN@", &bn.to_string()),
                ("@NSG@", &nsg.to_string()),
                ("@T@", &sc.threads.to_string()),
                ("@RELAX@", relax),
                ("@MINOR_M@", minor_m),
                ("@SW_LIM@", &sw_lim.to_string()),
                ("@ATY@", spec.bufs[*a_buf].dtype.metal()),
                ("@BTY@", spec.bufs[*b_buf].dtype.metal()),
                ("@AB@", &buf(spec, *a_buf)),
                ("@BB@", &buf(spec, *b_buf)),
                ("@CB@", &buf(spec, *c_buf)),
            ],
        ));
        return s;
    }
    let mode = if *accum {
        "matmul2d_descriptor::mode::multiply_accumulate"
    } else {
        "matmul2d_descriptor::mode::multiply"
    };
    let (sa, sb, sc_) = (
        stride(
            spec,
            *a_buf,
            &format!("{} * {}", m.expr_in(&spec.dims), k.expr_in(&spec.dims)),
        ),
        stride(
            spec,
            *b_buf,
            &format!("{} * {}", k.expr_in(&spec.dims), n.expr_in(&spec.dims)),
        ),
        stride(
            spec,
            *c_buf,
            &format!("{} * {}", m.expr_in(&spec.dims), n.expr_in(&spec.dims)),
        ),
    );
    let (ab, bb, cb) = (buf(spec, *a_buf), buf(spec, *b_buf), buf(spec, *c_buf));
    let c_dt = spec.bufs[*c_buf].dtype;
    let c_ty = c_dt.metal();
    // Explicit K-tile accumulation uses a `cooperative_tensor<float>`; Metal 4
    // requires `cooperative_tensor::store(c_tile)` to match `c_tile`'s element
    // type, so non-F32 outputs run through `op.run(a_tile, b_tile, c_tile)`
    // with `dynamic_extent` (single hardware FP32 accumulation + final cast
    // store).
    let bk = if c_dt == DType::F32
        && alpha_param.is_none()
        && epilogue.is_none()
        && !*accum
        && sc.bk >= 16
    {
        (sc.bk / 16).max(1) * 16
    } else {
        0
    };
    let (a_ext, a_sl_fast, a_sl_slow) = if *trans_a {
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
    let (b_ext, b_sl_fast, b_sl_slow) = if *trans_b {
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
    let a_sl_k = |k_off: &str| {
        if *trans_a {
            format!("a.slice<{bm}, {bk}>(int32_t(m0), int32_t({k_off}))")
        } else {
            format!("a.slice<{bk}, {bm}>(int32_t({k_off}), int32_t(m0))")
        }
    };
    let b_sl_k = |k_off: &str| {
        if *trans_b {
            format!("b.slice<{bk}, {bn}>(int32_t({k_off}), int32_t(n0))")
        } else {
            format!("b.slice<{bn}, {bk}>(int32_t(n0), int32_t({k_off}))")
        }
    };
    let a_sl_tail = |k_off: &str| {
        if *trans_a {
            format!("a.slice<{bm}, dynamic_extent>(int32_t(m0), int32_t({k_off}))")
        } else {
            format!("a.slice<dynamic_extent, {bm}>(int32_t({k_off}), int32_t(m0))")
        }
    };
    let b_sl_tail = |k_off: &str| {
        if *trans_b {
            format!("b.slice<dynamic_extent, {bn}>(int32_t({k_off}), int32_t(n0))")
        } else {
            format!("b.slice<{bn}, dynamic_extent>(int32_t(n0), int32_t({k_off}))")
        }
    };
    let (desc_decls, fast_body, slow_body) = if bk >= 16 {
        let decls = format!(
            "    constexpr auto desc = matmul2d_descriptor(\n\
             \x20       {bm}, {bn}, {bk}, {trans_a}, {trans_b}, {relax}, matmul2d_descriptor::mode::multiply);\n\
             \x20   constexpr auto desc_acc = matmul2d_descriptor(\n\
             \x20       {bm}, {bn}, {bk}, {trans_a}, {trans_b}, {relax}, matmul2d_descriptor::mode::multiply_accumulate);\n\
             \x20   constexpr auto desc_tail = matmul2d_descriptor(\n\
             \x20       {bm}, {bn}, static_cast<int>(dynamic_extent), {trans_a}, {trans_b}, {relax}, matmul2d_descriptor::mode::multiply_accumulate);\n\
             \x20   constexpr auto desc_slow = matmul2d_descriptor(\n\
             \x20       {bm}, {bn}, static_cast<int>(dynamic_extent), {trans_a}, {trans_b}, {relax}, matmul2d_descriptor::mode::multiply);\n\
             \x20   matmul2d<desc, execution_simdgroups<{nsg}>> op;\n\
             \x20   matmul2d<desc_acc, execution_simdgroups<{nsg}>> op_acc;\n\
             \x20   matmul2d<desc_tail, execution_simdgroups<{nsg}>> op_tail;\n\
             \x20   matmul2d<desc_slow, execution_simdgroups<{nsg}>> op_slow;\n"
        );
        let a0 = a_sl_k("0u");
        let b0 = b_sl_k("0u");
        let ak = a_sl_k("k0");
        let bk_s = b_sl_k("k0");
        let at = a_sl_tail("k0");
        let bt = b_sl_tail("k0");
        let fast = format!(
            "        auto c_tile = c.slice<{bn}, {bm}>(int32_t(n0), int32_t(m0));\n\
             \x20       if (K >= {bk}u) {{\n\
             \x20           auto a0 = {a0};\n\
             \x20           auto b0 = {b0};\n\
             \x20           auto res = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();\n\
             \x20           op.run(a0, b0, res);\n\
             \x20           uint k0 = {bk}u;\n\
             \x20           for (; k0 + {bk}u <= K; k0 += {bk}u) {{\n\
             \x20               auto ak = {ak};\n\
             \x20               auto bk_t = {bk_s};\n\
             \x20               op_acc.run(ak, bk_t, res);\n\
             \x20           }}\n\
             \x20           if (k0 < K) {{\n\
             \x20               auto at = {at};\n\
             \x20               auto bt = {bt};\n\
             \x20               op_tail.run(at, bt, res);\n\
             \x20           }}\n\
             \x20           res.store(c_tile);\n\
             \x20       }} else {{\n\
             \x20           auto a_tile = {a_sl_fast};\n\
             \x20           auto b_tile = {b_sl_fast};\n\
             \x20           op_slow.run(a_tile, b_tile, c_tile);\n\
             \x20       }}\n"
        );
        let slow = format!(
            "        auto a_tile = {a_sl_slow};\n\
             \x20       auto b_tile = {b_sl_slow};\n\
             \x20       auto c_tile = c.slice(int32_t(n0), int32_t(m0));\n\
             \x20       op_slow.run(a_tile, b_tile, c_tile);\n"
        );
        (decls, fast, slow)
    } else {
        let decls = format!(
            "    constexpr auto desc = matmul2d_descriptor(\n\
             \x20       {bm}, {bn}, static_cast<int>(dynamic_extent), {trans_a}, {trans_b}, {relax}, {mode});\n\
             \x20   matmul2d<desc, execution_simdgroups<{nsg}>> op;\n"
        );
        let run_body = if alpha_param.is_some() || epilogue.is_some() {
            let alpha_decl = alpha_param.map_or_else(String::new, |ap| {
                let aname = spec.scalars[ap].name;
                format!("        const float alpha = float(arg.{aname});\n")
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
                    rows: *m,
                    cols: *n,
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
        } else {
            String::from("        op.run(a_tile, b_tile, c_tile);\n")
        };
        let fast = format!(
            "        auto a_tile = {a_sl_fast};\n\
             \x20       auto b_tile = {b_sl_fast};\n\
             \x20       auto c_tile = c.slice<{bn}, {bm}>(int32_t(n0), int32_t(m0));\n\
             {run_body}"
        );
        let slow = format!(
            "        auto a_tile = {a_sl_slow};\n\
             \x20       auto b_tile = {b_sl_slow};\n\
             \x20       auto c_tile = c.slice(int32_t(n0), int32_t(m0));\n\
             {run_body}"
        );
        (decls, fast, slow)
    };
    let minor_m = if sc.minor_m { "true" } else { "false" };
    let coord_code = if sc.swizzle_log == 0 && !sc.minor_m {
        format!("    uint n0 = tg.x * {bn}u; uint m0 = tg.y * {bm}u;\n")
    } else {
        format!(
            "    uint nx = (N + {bn}u - 1u) / {bn}u; uint ny = (M + {bm}u - 1u) / {bm}u;\n\
             \x20   uint2 rc = planar_snake(tg.y * nx + tg.x, ny, nx, {minor_m}, {sw_lim}u);\n\
             \x20   uint m0 = rc.x * {bm}u; uint n0 = rc.y * {bn}u;\n"
        )
    };
    let mut s = signature_ex(
        spec,
        &["uint3 tg [[threadgroup_position_in_grid]]"],
        &[*a_buf, *b_buf],
    );
    s.push_str(&format!(
        "{desc_decls}\
         \x20   uint M = {}; uint N = {}; uint K = {};\n\
         {coord_code}\
         \x20   if (m0 >= M || n0 >= N) return;\n\
         \x20   ulong a_off = ulong(tg.z) * {sa};\n\
         \x20   ulong b_off = ulong(tg.z) * {sb};\n\
         \x20   ulong c_off = ulong(tg.z) * {sc_};\n\
         \x20   auto a = tensor({ab} + a_off, {a_ext});\n\
         \x20   auto b = tensor({bb} + b_off, {b_ext});\n\
         \x20   auto c = tensor({cb} + c_off, dextents<int32_t, 2>{{int32_t(N), int32_t(M)}});\n\
         \x20   if (m0 + {bm}u <= M && n0 + {bn}u <= N) {{\n\
         {fast_body}\
         \x20   }} else {{\n\
         {slow_body}\
         \x20   }}\n\
         }}\n",
        m.expr_in(&spec.dims),
        n.expr_in(&spec.dims),
        k.expr_in(&spec.dims),
    ));
    s
}

fn gemm(spec: &KernelSpec, p: &Pattern) -> String {
    if uses_tops(spec) {
        return gemm_tensorops(spec, p);
    }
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
    let sc = spec.schedule;
    let (bm, bn, bk) = (tiles(sc.bm), tiles(sc.bn), tiles(sc.bk));
    let t = sc.threads;
    let nsg = (t / 32).max(1);
    let (fm_tot, fn_tot) = (bm / 8, bn / 8);
    let (sg_m, sg_n) = sg_grid(fm_tot, fn_tot, nsg);
    let (tm, tn) = (fm_tot.div_ceil(sg_m), fn_tot.div_ceil(sg_n));
    let exact = sg_m * tm == fm_tot && sg_n * tn == fn_tot && sg_m * sg_n == nsg;
    let pad = sc.smem_pad.max(4).next_multiple_of(4);
    let sw_lim = if sc.swizzle_log == 0 {
        4u32
    } else {
        1u32 << sc.swizzle_log.min(3)
    };
    let (a_rows, a_cols) = if *trans_a { (bk, bm) } else { (bm, bk) };
    let (b_rows, b_cols) = if *trans_b { (bn, bk) } else { (bk, bn) };
    let (lda, ldb) = (a_cols + pad, b_cols + pad);
    let (a_sz, b_sz) = (a_rows * lda, b_rows * ldb);
    let sh_sz = (a_sz + b_sz).max(nsg * 64);

    let ab = buf(spec, *a_buf);
    let bb = buf(spec, *b_buf);
    let cb = buf(spec, *c_buf);
    let a_f32 = spec.bufs[*a_buf].dtype == DType::F32;
    let b_f32 = spec.bufs[*b_buf].dtype == DType::F32;
    let c_f32 = spec.bufs[*c_buf].dtype == DType::F32;

    let mut acc = String::new();
    for i in 0..tm {
        for j in 0..tn {
            acc.push_str(&format!(
                "    simdgroup_float8x8 acc_{i}_{j} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            ));
        }
    }

    let mac_tg = mac_loop(
        bk, sg_m, tm, tn, fm_tot, fn_tot, exact, *trans_a, *trans_b, lda, ldb,
    );

    let (ar0, ac0, armax, acmax) = if *trans_a {
        ("k0", "m0", "K", "M")
    } else {
        ("m0", "k0", "M", "K")
    };
    let (br0, bc0, brmax, bcmax) = if *trans_b {
        ("n0", "k0", "N", "K")
    } else {
        ("k0", "n0", "K", "N")
    };
    let ld_a_fast = tile_load(
        "As", &ab, "a_off", ar0, ac0, armax, acmax, a_rows, a_cols, lda, t, a_f32, "a4", true,
    );
    let ld_b_fast = tile_load(
        "Bs", &bb, "b_off", br0, bc0, brmax, bcmax, b_rows, b_cols, ldb, t, b_f32, "b4", true,
    );
    let ld_a_slow = tile_load(
        "As", &ab, "a_off", ar0, ac0, armax, acmax, a_rows, a_cols, lda, t, a_f32, "a4", false,
    );
    let ld_b_slow = tile_load(
        "Bs", &bb, "b_off", br0, bc0, brmax, bcmax, b_rows, b_cols, ldb, t, b_f32, "b4", false,
    );

    let alpha = alpha_param.map_or_else(
        || "1.0f".to_string(),
        |i| format!("float(arg.{})", spec.scalars[i].name),
    );
    let add = if *accum {
        format!("v += float({cb}[at]); ")
    } else {
        String::new()
    };
    let cstore = store(spec, *c_buf, "at", "v");
    let direct_ok = c_f32 && !*accum && alpha_param.is_none() && epilogue.is_none();
    let (rc_decl, ep_apply) = if let Some(ep) = epilogue {
        let ep_cx = Cx {
            idx: "at",
            row: "gm",
            col: "gn",
            rc: "rc_at",
            brc: "at",
            red: "0.0f",
            acc: "acc_v",
            rows: *m,
            cols: *n,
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
    } else {
        ("", String::new())
    };

    let mut ep = String::new();
    if direct_ok {
        ep.push_str("    if (full_mn) {\n");
        if !exact {
            ep.push_str(&format!("        if (sg_r < {sg_m}u) {{\n"));
        }
        for i in 0..tm {
            let fm_e = format!("(sg_r * {tm}u + {i}u)");
            for j in 0..tn {
                let fn_e = format!("(sg_c * {tn}u + {j}u)");
                let st = format!(
                    "simdgroup_store(acc_{i}_{j}, {cb} + c_off + ulong(m0 + {fm_e} * 8u) * N + (n0 + {fn_e} * 8u), N);"
                );
                if exact {
                    ep.push_str(&format!("        {st}\n"));
                } else {
                    ep.push_str(&format!(
                        "        if ({fm_e} < {fm_tot}u && {fn_e} < {fn_tot}u) {st}\n"
                    ));
                }
            }
        }
        if !exact {
            ep.push_str("        }\n");
        }
        ep.push_str("        return;\n    }\n");
    }
    ep.push_str("    threadgroup float* cs = sh + sg * 64u;\n");
    if !exact {
        ep.push_str(&format!("    if (sg_r < {sg_m}u) {{\n"));
    }
    for i in 0..tm {
        let fm_e = format!("(sg_r * {tm}u + {i}u)");
        for j in 0..tn {
            let fn_e = format!("(sg_c * {tn}u + {j}u)");
            let guard = if exact {
                String::new()
            } else {
                format!("if ({fm_e} < {fm_tot}u && {fn_e} < {fn_tot}u) ")
            };
            let v_expr = if alpha_param.is_some() {
                "alpha * cs[e]"
            } else {
                "cs[e]"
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
    if !exact {
        ep.push_str("    }\n");
    }

    let mut s = signature(
        spec,
        &[
            "uint3 tg [[threadgroup_position_in_grid]]",
            "uint3 tv [[thread_position_in_threadgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
        ],
    );
    let (sa, sb, sc_) = (
        stride(
            spec,
            *a_buf,
            &format!("{} * {}", m.expr_in(&spec.dims), k.expr_in(&spec.dims)),
        ),
        stride(
            spec,
            *b_buf,
            &format!("{} * {}", k.expr_in(&spec.dims), n.expr_in(&spec.dims)),
        ),
        stride(
            spec,
            *c_buf,
            &format!("{} * {}", m.expr_in(&spec.dims), n.expr_in(&spec.dims)),
        ),
    );
    let a4_init = if a_f32 && a_rows * (a_cols / 4) >= t {
        format!("    bool a4 = (({acmax} & 3u) == 0u) && ((a_off & 3ul) == 0ul);\n")
    } else {
        String::new()
    };
    let b4_init = if b_f32 && b_rows * (b_cols / 4) >= t {
        format!("    bool b4 = (({bcmax} & 3u) == 0u) && ((b_off & 3ul) == 0ul);\n")
    } else {
        String::new()
    };
    let minor_m = if sc.minor_m { "true" } else { "false" };
    s.push_str(&format!(
        "    uint tid = tv.x;\n\
         \x20   threadgroup float sh[{sh_sz}];\n\
         \x20   threadgroup float* As = sh;\n\
         \x20   threadgroup float* Bs = sh + {a_sz}u;\n\
         \x20   uint M = {}; uint N = {}; uint K = {};\n\
         \x20   uint nx = (N + {bn}u - 1u) / {bn}u; uint ny = (M + {bm}u - 1u) / {bm}u;\n\
         \x20   uint2 rc = planar_snake(tg.y * nx + tg.x, ny, nx, {minor_m}, {sw_lim}u);\n\
         \x20   uint m0 = rc.x * {bm}u; uint n0 = rc.y * {bn}u;\n\
         \x20   ulong a_off = ulong(tg.z) * {sa};\n\
         \x20   ulong b_off = ulong(tg.z) * {sb};\n\
         \x20   ulong c_off = ulong(tg.z) * {sc_};\n\
         \x20   uint sg_r = sg / {sg_n}u; uint sg_c = sg - sg_r * {sg_n}u;\n\
         \x20   bool full_mn = (m0 + {bm}u <= M) && (n0 + {bn}u <= N);\n\
         {a4_init}{b4_init}",
        m.expr_in(&spec.dims),
        n.expr_in(&spec.dims),
        k.expr_in(&spec.dims)
    ));
    if alpha_param.is_some() {
        s.push_str(&format!("    float alpha = {alpha};\n"));
    }
    s.push_str(&acc);
    s.push_str(&format!(
        "    for (uint k0 = 0u; k0 < K; k0 += {bk}u) {{\n\
         \x20       if (full_mn && k0 + {bk}u <= K) {{\n\
         {ld_a_fast}{ld_b_fast}\
         \x20       }} else {{\n\
         {ld_a_slow}{ld_b_slow}\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         {mac_tg}\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   }}\n\
         {ep}}}\n"
    ));
    s
}

fn csr(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::CsrAccum {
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
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let mut s = signature(
        spec,
        &[
            "uint tid [[thread_position_in_threadgroup]]",
            "uint slot [[threadgroup_position_in_grid]]",
        ],
    );
    let dst = buf(spec, *dst_buf);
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
        ulong at = ulong(r) * {v} + tok;
        {dst}[at] = {dty}(float({dst}[at]) + scale * g);
    }}
}}
",
        slots.expr_in(&spec.dims),
        buf(spec, *cnt_buf),
        buf(spec, *off_buf),
        buf(spec, *uniq_buf),
        spec.scalars[*scale_param].name,
        w = width.expr_in(&spec.dims),
        v = vocab.expr_in(&spec.dims),
        src = buf(spec, *src_buf),
        rows = buf(spec, *rows_buf),
        dty = spec.bufs[*dst_buf].dtype.metal(),
    ));
    s
}

fn topk(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::TopK {
        largest,
        in_buf,
        val_buf,
        idx_buf,
        ..
    } = p
    else {
        return String::new();
    };
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    let (src, dst, idx) = (buf(spec, *in_buf), buf(spec, *val_buf), buf(spec, *idx_buf));
    let better = if *largest {
        "(v > bestv || (v == bestv && c < besti))"
    } else {
        "(v < bestv || (v == bestv && c < besti))"
    };
    s.push_str(&format!(
        "    if (gid >= arg.rows) return;
    for (uint rank = 0u; rank < arg.k; ++rank) {{
        float bestv = 0.0f;
        uint besti = 0xffffffffu;
        for (uint c = 0u; c < arg.cols; ++c) {{
            bool used = false;
            for (uint j = 0u; j < rank; ++j) {{
                if ({idx}[ulong(gid) * arg.k + j] == c) {{ used = true; break; }}
            }}
            if (used) continue;
            float v = float({src}[ulong(gid) * arg.cols + c]);
            if (besti == 0xffffffffu || {better}) {{ bestv = v; besti = c; }}
        }}
        {dst}[ulong(gid) * arg.k + rank] = {dty}(bestv);
        {idx}[ulong(gid) * arg.k + rank] = {idy}(besti);
    }}
}}
",
        dty = spec.bufs[*val_buf].dtype.metal(),
        idy = spec.bufs[*idx_buf].dtype.metal(),
    ));
    s
}

fn flash(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::FlashAttn {
        seq_q,
        seq_kv,
        head_dim,
        causal,
        q_buf,
        k_buf,
        v_buf,
        out_buf,
        ..
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let per = match head_dim {
        Dim::Lit(d) => d.div_ceil(t).clamp(1, 4),
        Dim::Sym(_) | Dim::Var(_) => 2,
    };
    let scale_expr = if !spec.scalars.is_empty() {
        format!("float(arg.{})", spec.scalars[0].name)
    } else {
        String::from("metal::precise::rsqrt(float(D))")
    };
    let jmax = if *causal {
        "((int(i) + int(SK) - int(SQ) + 1) <= 0 ? 0u : min(SK, uint(int(i) + int(SK) - int(SQ) + 1)))"
    } else {
        "SK"
    };
    let mut s = signature(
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
        format!("#define LSE_BUF {}\n", buf(spec, 4))
    } else {
        String::new()
    };
    let fwd_mode = if flash_tops(spec) {
        "#define FLASH_FWD_TOPS 1\n"
    } else {
        "#define FLASH_FWD 1\n"
    };
    let causal_u8 = u8::from(*causal);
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
         #define JMAX ({jmax})\n\
         #define SCALE_EXPR ({scale_expr})\n\
         #define NEG_VAL ({NEG})\n\
         #define HAS_LSE {has_lse}\n\
         #define Q_BUF {}\n\
         #define K_BUF {}\n\
         #define V_BUF {}\n\
         #define OUT_BUF {}\n\
         #define Q_TY {}\n\
         #define OUT_TY {}\n\
         {lse_def}{}",
        t * per,
        head_dim.expr_in(&spec.dims),
        seq_q.expr_in(&spec.dims),
        seq_kv.expr_in(&spec.dims),
        buf(spec, *q_buf),
        buf(spec, *k_buf),
        buf(spec, *v_buf),
        buf(spec, *out_buf),
        spec.bufs[*q_buf].dtype.metal(),
        spec.bufs[*out_buf].dtype.metal(),
        include_str!("flash.metal"),
    ));
    s
}

/// Zero-atomic grouped/ragged MoE GEMM using MLX's warp-parallel
/// `schedule_row_tile<BM>` (`simd_prefix_inclusive_sum` + `simd_sum` +
/// `simd_shuffle`) over the upper-bound grid `min(tokens,
/// ceil(tokens/BM)+E-1)`.
fn ragged_gemm(spec: &KernelSpec, p: &Pattern) -> String {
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
    let sc = spec.schedule;
    let (bm, bn, bk) = (tiles(sc.bm), tiles(sc.bn), tiles(sc.bk));
    let t = sc.threads;
    let nsg = (t / 32).max(1);
    let (fm_tot, fn_tot) = (bm / 8, bn / 8);
    let (sg_m, sg_n) = sg_grid(fm_tot, fn_tot, nsg);
    let (tm, tn) = (fm_tot.div_ceil(sg_m), fn_tot.div_ceil(sg_n));
    let exact = sg_m * tm == fm_tot && sg_n * tn == fn_tot && sg_m * sg_n == nsg;
    let pad = sc.smem_pad.max(4).next_multiple_of(4);
    let (a_rows, a_cols) = (bm, bk);
    let (b_rows, b_cols) = if *trans_b { (bn, bk) } else { (bk, bn) };
    let (lda, ldb) = (a_cols + pad, b_cols + pad);
    let (a_sz, b_sz) = (a_rows * lda, b_rows * ldb);
    let sh_sz = (a_sz + b_sz).max(nsg * 64);

    let ab = buf(spec, *a_buf);
    let bb = buf(spec, *b_buf);
    let cb = buf(spec, *c_buf);
    let ob = buf(spec, *off_buf);
    let tb = buf(spec, *tok_buf);
    let alpha = alpha_param.map_or_else(
        || "1.0f".to_string(),
        |i| format!("float(arg.{})", spec.scalars[i].name),
    );
    let add = if *accum {
        format!("v += float({cb}[at]); ")
    } else {
        String::new()
    };
    let cstore = store(spec, *c_buf, "at", "v");

    let mut acc = String::new();
    for i in 0..tm {
        for j in 0..tn {
            acc.push_str(&format!(
                "    simdgroup_float8x8 acc_{i}_{j} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            ));
        }
    }
    let mac_tg = mac_loop(
        bk, sg_m, tm, tn, fm_tot, fn_tot, exact, false, *trans_b, lda, ldb,
    );
    let b_load = if *trans_b {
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
    };
    let mut ep = String::from("    threadgroup float* cs = sh + sg * 64u;\n");
    if !exact {
        ep.push_str(&format!("    if (sg_r < {sg_m}u) {{\n"));
    }
    for i in 0..tm {
        let fm_e = format!("(sg_r * {tm}u + {i}u)");
        for j in 0..tn {
            let fn_e = format!("(sg_c * {tn}u + {j}u)");
            let guard = if exact {
                String::new()
            } else {
                format!("if ({fm_e} < {fm_tot}u && {fn_e} < {fn_tot}u) ")
            };
            let v_expr = if alpha_param.is_some() {
                "alpha * cs[e]"
            } else {
                "cs[e]"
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
    if !exact {
        ep.push_str("    }\n");
    }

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
    ));
    s
}

/// GQA + block-sparse online-softmax attention (`4K` -> `1M` hierarchical PISA)
/// using MLX/`cutile-rs` `log2`-domain `fast::exp2` and causal block skipping.
fn sparse_attn(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::BlockSparseAttn {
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
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let per = match head_dim {
        Dim::Lit(d) => d.div_ceil(t).clamp(1, 4),
        Dim::Sym(_) | Dim::Var(_) => 2,
    };
    let scale_expr = scale_param.map_or_else(
        || String::from("metal::precise::rsqrt(float(D))"),
        |i| format!("float(arg.{})", spec.scalars[i].name),
    );
    let j_lim = if *causal {
        "((int(i) + int(SK) - int(SQ) + 1) <= 0 ? 0u : min(SK, uint(int(i) + int(SK) - int(SQ) + 1)))"
    } else {
        "SK"
    };
    let mut s = signature(
        spec,
        &[
            "uint2 tg [[threadgroup_position_in_grid]]",
            "uint2 tv [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    s.push_str("    uint tid = tv.x;\n");
    if spec.bufs.len() > 6 {
        s.push_str(&format!("#define SPARSE_LSE_BUF {}\n", buf(spec, 6)));
    }
    s.push_str(&fill(
        include_str!("flash_sparse.metal"),
        &[
            ("@NSG@", &nsg.to_string()),
            ("@T@", &t.to_string()),
            ("@PER@", &per.to_string()),
            ("@CH@", &(t * per).to_string()),
            ("@D@", &head_dim.expr_in(&spec.dims)),
            ("@SQ@", &seq_q.expr_in(&spec.dims)),
            ("@SK@", &seq_kv.expr_in(&spec.dims)),
            ("@H@", &heads.expr_in(&spec.dims)),
            ("@KVH@", &kv_heads.expr_in(&spec.dims)),
            ("@BS@", &block_size.expr_in(&spec.dims)),
            ("@SELK@", &sel_k.expr_in(&spec.dims)),
            ("@JLIM@", j_lim),
            ("@SCALE@", &scale_expr),
            ("@NEG@", NEG),
            ("@Q@", &buf(spec, *q_buf)),
            ("@K@", &buf(spec, *k_buf)),
            ("@V@", &buf(spec, *v_buf)),
            ("@SEL@", &buf(spec, *sel_buf)),
            ("@CNT@", &buf(spec, *cnt_buf)),
            ("@OUT@", &buf(spec, *out_buf)),
            ("@OTY@", spec.bufs[*out_buf].dtype.metal()),
        ],
    ));
    s
}

fn red_op(op: ReduceOp) -> (&'static str, &'static str) {
    match op {
        ReduceOp::Sum => ("0.0f", "{a} + {b}"),
        ReduceOp::Max => (NEG, "max({a}, {b})"),
        ReduceOp::Min => (POS, "min({a}, {b})"),
    }
}

/// Multi-accumulator deterministic tree reduction over `(outer, reduce, inner)`
/// (`0` FP atomics, `0 B` spills).
fn axis_reduce(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::AxisReduce {
        outer,
        reduce,
        inner,
        ops,
        map_in,
        out_bufs,
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let k_cnt = ops.len();
    let cx = Cx {
        idx: "idx",
        row: "oi",
        col: "col",
        rc: "idx",
        brc: "idx",
        red: "0.0f",
        acc: "0.0f",
        rows: *outer,
        cols: *reduce,
        inner: Some(*inner),
        row_only: false,
    };
    let mut s = signature(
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
        inner.expr_in(&spec.dims),
        reduce.expr_in(&spec.dims),
    ));
    for (k, op) in ops.iter().enumerate() {
        let (id, _) = red_op(*op);
        s.push_str(&format!("    float acc_{k} = {id};\n"));
    }
    s.push_str(&format!(
        "    for (uint col = tid; col < red_n; col += {t}u) {{\n\
         \x20       ulong idx = (ulong(o) * red_n + col) * inner + j;\n"
    ));
    let mut ax_h = LetHoist::block("        ");
    for (k, (op, e)) in ops.iter().zip(map_in).enumerate() {
        let (_, comb) = red_op(*op);
        let rhs = expr(spec, e, &cx, &mut ax_h);
        s.push_str(&ax_h.take());
        let joined = comb
            .replace("{a}", &format!("acc_{k}"))
            .replace("{b}", &rhs);
        s.push_str(&format!("        acc_{k} = {joined};\n"));
    }
    s.push_str("    }\n    for (ushort off = 16; off > 0; off >>= 1) {\n");
    for (k, op) in ops.iter().enumerate() {
        let (_, comb) = red_op(*op);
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
    for (k, (op, dst)) in ops.iter().zip(out_bufs).enumerate() {
        let (_, comb) = red_op(*op);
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
            store(spec, *dst, out_at, "red"),
        ));
    }
    s.push_str("    }\n}\n");
    s
}

/// One threadgroup per segment: threads stride the segment range folding
/// `map_in` at `idx = off[seg] + col`, `row = seg`, `col = col`, then a
/// simdgroup shuffle and threadgroup combine reduce the partials (all
/// identities for an empty segment) and `tid == 0` stores `out[seg]`.
fn segment_reduce(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::SegmentReduce {
        segments,
        lane,
        op,
        map_in,
        off_buf,
        out_buf,
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let (id, comb) = red_op(*op);
    let join = |a: &str, b: &str| comb.replace("{a}", a).replace("{b}", b);
    let cx = Cx {
        idx: "idx",
        row: "seg",
        col: "col",
        rc: "idx",
        brc: "idx",
        red: "0.0f",
        acc: "0.0f",
        rows: *segments,
        cols: *lane,
        inner: None,
        row_only: false,
    };
    let mut s = signature(
        spec,
        &[
            "uint seg [[threadgroup_position_in_grid]]",
            "uint tid [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    let mut map_h = LetHoist::block("        ");
    let map_val = expr(spec, map_in, &cx, &mut map_h);
    let map_stmts = map_h.take();
    let out_at = match spec.bufs[*out_buf].shape {
        Shape::Scalar => "0u",
        _ => "seg",
    };
    s.push_str(&fill(
        SEGMENT,
        &[
            ("@NSG@", &nsg.to_string()),
            ("@OFF@", &buf(spec, *off_buf)),
            ("@ID@", id),
            ("@T@", &t.to_string()),
            ("@MAP_STMTS@", &map_stmts),
            ("@JOIN_ACC@", &join("acc", &map_val)),
            ("@JOIN_SHUFFLE@", &join("acc", "simd_shuffle_down(acc, o)")),
            ("@JOIN_RED@", &join("red", "sm[s]")),
            (
                "@OUT_STORE@",
                &format!("        {}\n", store(spec, *out_buf, out_at, "red")),
            ),
        ],
    ));
    s
}

/// One threadgroup per row: threads stride lanes and, per owned lane,
/// carry `h` in a scalar register over the step loop (`h = a_t * h + b_t`,
/// seeded from `h_buf[row, l]`), storing every step. Lanes are
/// independent, so the per-lane step loop needs no scratch or barriers
/// and stays correct for `lane > threads` (a thread finishes one owned
/// lane before taking the next).
fn scan(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::Scan {
        steps,
        lane,
        a_buf,
        b_buf,
        h_buf,
        out_buf,
        ..
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    // `Dim::Var` indexes `spec.dims` (the `arg` fields are named after
    // `spec.dims`), unlike `Dim::expr` which spells it `arg_var<i>`.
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
    let mut s = signature(
        spec,
        &[
            "uint row [[threadgroup_position_in_grid]]",
            "uint tid [[thread_position_in_threadgroup]]",
        ],
    );
    s.push_str(&fill(
        SCAN,
        &[
            ("@STEPS@", &dimexpr(*steps)),
            ("@LANE@", &dimexpr(*lane)),
            ("@T@", &t.to_string()),
            ("@ABUF@", &buf(spec, *a_buf)),
            ("@BBUF@", &buf(spec, *b_buf)),
            ("@HBUF@", &buf(spec, *h_buf)),
            ("@OBUF@", &buf(spec, *out_buf)),
            ("@OTY@", spec.bufs[*out_buf].dtype.metal()),
        ],
    ));
    s
}

/// Zero-atomic GQA block-sparse EM attention pullback (`tg.y == 0` -> `dQ`,
/// `tg.y == 1` -> `dK`/`dV`, `0` FP atomics, `0 B` spills).
fn sparse_pull(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::SparseAttnPull {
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
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let per = match head_dim {
        Dim::Lit(d) => d.div_ceil(t).clamp(1, 2),
        Dim::Sym(_) | Dim::Var(_) => 2,
    };
    let scale_expr = scale_param.map_or_else(
        || String::from("metal::precise::rsqrt(float(D))"),
        |i| format!("float(arg.{})", spec.scalars[i].name),
    );
    let j_lim = if *causal {
        "((int(qi) + int(SK) - int(SQ) + 1) <= 0 ? 0u : min(SK, uint(int(qi) + int(SK) - int(SQ) + 1)))"
    } else {
        "SK"
    };
    let qi_start = if *causal {
        "((int(kj) + int(SQ) - int(SK)) > 0 ? uint(int(kj) + int(SQ) - int(SK)) : 0u)"
    } else {
        "0u"
    };
    let mut s = signature(
        spec,
        &[
            "uint2 tg [[threadgroup_position_in_grid]]",
            "uint2 tv [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    s.push_str("    uint tid = tv.x;\n");
    if *sel_buf == *cnt_buf && spec.bufs.len() >= 10 {
        let pull_mode = if flash_tops(spec) {
            "#define FLASH_PULL_DENSE_TOPS 1\n"
        } else {
            "#define FLASH_PULL_DENSE 1\n"
        };
        let causal_u8 = u8::from(*causal);
        s.push_str(&format!(
            "{pull_mode}\
             #define NSG {nsg}\n\
             #define T_THREADS {t}u\n\
             #define PER {per}\n\
             #define CH {}u\n\
             #define D_DIM {}\n\
             #define SQ_DIM {}\n\
             #define SK_DIM {}\n\
             #define H_DIM {}\n\
             #define KVH_DIM {}\n\
             #define CAUSAL {causal_u8}\n\
             #define JLIM ({j_lim})\n\
             #define QISTART ({qi_start})\n\
             #define SCALE_EXPR ({scale_expr})\n\
             #define Q_BUF {}\n\
             #define K_BUF {}\n\
             #define V_BUF {}\n\
             #define DO_BUF {}\n\
             #define LSE_BUF {}\n\
             #define DDOT_BUF {}\n\
             #define DQ_BUF {}\n\
             #define DK_BUF {}\n\
             #define DV_BUF {}\n\
             #define Q_TY {}\n\
             #define DQ_TY {}\n\
             #define DK_TY {}\n\
             #define DV_TY {}\n\
             {}",
            t * per,
            head_dim.expr_in(&spec.dims),
            seq_q.expr_in(&spec.dims),
            seq_kv.expr_in(&spec.dims),
            heads.expr_in(&spec.dims),
            kv_heads.expr_in(&spec.dims),
            buf(spec, *q_buf),
            buf(spec, *k_buf),
            buf(spec, *v_buf),
            buf(spec, *do_buf),
            buf(spec, 8),
            buf(spec, 9),
            buf(spec, *dq_buf),
            buf(spec, *dk_buf),
            buf(spec, *dv_buf),
            spec.bufs[*q_buf].dtype.metal(),
            spec.bufs[*dq_buf].dtype.metal(),
            spec.bufs[*dk_buf].dtype.metal(),
            spec.bufs[*dv_buf].dtype.metal(),
            include_str!("flash.metal"),
        ));
        return s;
    }
    if *sel_buf != *cnt_buf && spec.bufs.len() >= 11 {
        let split_h = match spec.bufs[*dk_buf].shape {
            Shape::BatchedMat(d0, _, _) => {
                d0.same_in(*heads, &spec.dims) && !heads.same_in(*kv_heads, &spec.dims)
            }
            _ => false,
        };
        s.push_str(&format!(
            "#define SPLIT_H {}\n\
             #define NSG {nsg}\n\
             #define T_THREADS {t}u\n\
             #define PER {per}\n\
             #define CH {}u\n\
             #define D_DIM {}\n\
             #define SQ_DIM {}\n\
             #define SK_DIM {}\n\
             #define H_DIM {}\n\
             #define KVH_DIM {}\n\
             #define BS_DIM {}\n\
             #define SELK_DIM {}\n\
             #define JLIM ({j_lim})\n\
             #define QISTART ({qi_start})\n\
             #define SCALE_EXPR ({scale_expr})\n\
             #define Q_BUF {}\n\
             #define K_BUF {}\n\
             #define V_BUF {}\n\
             #define DO_BUF {}\n\
             #define SEL_BUF {}\n\
             #define CNT_BUF {}\n\
             #define LSE_BUF {}\n\
             #define DDOT_BUF {}\n\
             #define DQ_BUF {}\n\
             #define DK_BUF {}\n\
             #define DV_BUF {}\n\
             #define DQ_TY {}\n\
             #define DK_TY {}\n\
             #define DV_TY {}\n\
             {}",
            u8::from(split_h),
            t * per,
            head_dim.expr_in(&spec.dims),
            seq_q.expr_in(&spec.dims),
            seq_kv.expr_in(&spec.dims),
            heads.expr_in(&spec.dims),
            kv_heads.expr_in(&spec.dims),
            block_size.expr_in(&spec.dims),
            sel_k.expr_in(&spec.dims),
            buf(spec, *q_buf),
            buf(spec, *k_buf),
            buf(spec, *v_buf),
            buf(spec, *do_buf),
            buf(spec, *sel_buf),
            buf(spec, *cnt_buf),
            buf(spec, 9),
            buf(spec, 10),
            buf(spec, *dq_buf),
            buf(spec, *dk_buf),
            buf(spec, *dv_buf),
            spec.bufs[*dq_buf].dtype.metal(),
            spec.bufs[*dk_buf].dtype.metal(),
            spec.bufs[*dv_buf].dtype.metal(),
            include_str!("flash_spull.metal"),
        ));
        return s;
    }
    s.push_str(&fill(
        "    threadgroup float sm[@NSG@];
    threadgroup float ps[@T@];
    uint D = @D@; uint SQ = @SQ@; uint SK = @SK@;
    uint H = @H@; uint KVH = max(1u, @KVH@);
    uint BS = max(1u, @BS@); uint SELK = @SELK@;
    float scale = @SCALE@;
    float scale_log2 = scale * 1.44269504f;
    if (tg.y == 0u) {
        uint idx_q = tg.x;
        if (idx_q >= H * SQ) return;
        uint h = idx_q / SQ;
        uint qi = idx_q - h * SQ;
        uint kvh = (h * KVH) / max(1u, H);
        uint q_blk = qi / BS;
        uint cnt_b = min(@CNT@[q_blk], SELK);
        uint j_lim = @JLIM@;
        ulong qb = (ulong(h) * SQ + qi) * D;
        ulong kv = ulong(kvh) * SK * D;
        float m_i = @NEG@; float l_i = 0.0f; float d_num = 0.0f;
        for (uint sb = 0u; sb < cnt_b; ++sb) {
            uint blk = @SEL@[ulong(q_blk) * SELK + sb];
            uint b_start = blk * BS;
            if (b_start >= j_lim) continue;
            uint b_end = min(b_start + BS, j_lim);
            for (uint j0 = b_start; j0 < b_end; j0 += @T@u) {
                uint j = j0 + tid;
                bool ok = j < b_end;
                float s = @NEG@; float dp = 0.0f;
                if (ok) {
                    float dot = 0.0f;
                    ulong kb = kv + ulong(j) * D;
                    for (uint d = 0u; d < D; ++d) {
                        dot = fma(float(@Q@[qb + d]), float(@K@[kb + d]), dot);
                        dp = fma(float(@DO@[qb + d]), float(@V@[kb + d]), dp);
                    }
                    s = dot * scale_log2;
                }
                float tm = simd_max(s);
                if (lane == 0u) sm[sg] = tm;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tm = sm[0];
                for (uint x = 1u; x < @NSG@u; ++x) tm = max(tm, sm[x]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float m_new = max(m_i, tm);
                float p = ok ? exp2(s - m_new) : 0.0f;
                float ts = simd_sum(p);
                if (lane == 0u) sm[sg] = ts;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ts = sm[0];
                for (uint x = 1u; x < @NSG@u; ++x) ts += sm[x];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float td = simd_sum(p * dp);
                if (lane == 0u) sm[sg] = td;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                td = sm[0];
                for (uint x = 1u; x < @NSG@u; ++x) td += sm[x];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float alpha = (m_i == @NEG@) ? 0.0f : exp2(m_i - m_new);
                l_i = l_i * alpha + ts;
                d_num = d_num * alpha + td;
                m_i = m_new;
            }
        }
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float d_i = d_num * inv_l;
        for (uint d0 = 0u; d0 < D; d0 += @CH@u) {
            float acc[@PER@];
            #pragma unroll
            for (uint x = 0u; x < @PER@u; ++x) acc[x] = 0.0f;
            if (l_i > 0.0f) {
                for (uint sb = 0u; sb < cnt_b; ++sb) {
                    uint blk = @SEL@[ulong(q_blk) * SELK + sb];
                    uint b_start = blk * BS;
                    if (b_start >= j_lim) continue;
                    uint b_end = min(b_start + BS, j_lim);
                    for (uint j0 = b_start; j0 < b_end; j0 += @T@u) {
                        uint j = j0 + tid;
                        bool ok = j < b_end;
                        float ds = 0.0f;
                        if (ok) {
                            float dot = 0.0f; float dp = 0.0f;
                            ulong kb = kv + ulong(j) * D;
                            for (uint d = 0u; d < D; ++d) {
                                dot = fma(float(@Q@[qb + d]), float(@K@[kb + d]), dot);
                                dp = fma(float(@DO@[qb + d]), float(@V@[kb + d]), dp);
                            }
                            float p = exp2(dot * scale_log2 - m_i) * inv_l;
                            ds = p * (dp - d_i);
                        }
                        ps[tid] = ds;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint cnt_t = min(@T@u, b_end - j0);
                        #pragma unroll
                        for (uint x = 0u; x < @PER@u; ++x) {
                            uint d = d0 + tid + x * @T@u;
                            if (d < D) {
                                float a = acc[x];
                                for (uint jj = 0u; jj < cnt_t; ++jj)
                                    a = fma(ps[jj], float(@K@[kv + ulong(j0 + jj) * D + d]), a);
                                acc[x] = a;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            #pragma unroll
            for (uint x = 0u; x < @PER@u; ++x) {
                uint d = d0 + tid + x * @T@u;
                if (d < D) @DQ@[qb + d] = @DQTY@(acc[x] * scale);
            }
        }
    } else {
        uint idx_kv = tg.x;
        if (idx_kv >= KVH * SK) return;
        uint kvh = idx_kv / SK;
        uint kj = idx_kv - kvh * SK;
        uint kv_blk = kj / BS;
        ulong kv = ulong(kvh) * SK * D;
        ulong kv_off = kv + ulong(kj) * D;
        uint h_lo = (kvh * H + KVH - 1u) / KVH;
        uint h_hi = min(H, ((kvh + 1u) * H + KVH - 1u) / KVH);
        uint qi_start = @QISTART@;
        uint n_qblk = (SQ + BS - 1u) / BS;
        for (uint d0 = 0u; d0 < D; d0 += @CH@u) {
            float dk[@PER@];
            float dv[@PER@];
            #pragma unroll
            for (uint x = 0u; x < @PER@u; ++x) { dk[x] = 0.0f; dv[x] = 0.0f; }
            for (uint q_blk = qi_start / BS; q_blk < n_qblk; ++q_blk) {
                uint cnt_b = min(@CNT@[q_blk], SELK);
                uint mult = 0u;
                for (uint sb = 0u; sb < cnt_b; ++sb) {
                    if (@SEL@[ulong(q_blk) * SELK + sb] == kv_blk) mult += 1u;
                }
                if (mult == 0u) continue;
                uint qi0 = max(q_blk * BS, qi_start);
                uint qi1 = min((q_blk + 1u) * BS, SQ);
                for (uint h = h_lo; h < h_hi; ++h) {
                    for (uint qi = qi0; qi < qi1; ++qi) {
                        ulong qb = (ulong(h) * SQ + qi) * D;
                        uint j_lim = @JLIM@;
                        float p_qk = 0.0f; float p_ov = 0.0f;
                        for (uint d = tid; d < D; d += @T@u) {
                            p_qk = fma(float(@Q@[qb + d]), float(@K@[kv_off + d]), p_qk);
                            p_ov = fma(float(@DO@[qb + d]), float(@V@[kv_off + d]), p_ov);
                        }
                        p_qk = simd_sum(p_qk);
                        if (lane == 0u) sm[sg] = p_qk;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float s_tgt = sm[0];
                        for (uint x = 1u; x < @NSG@u; ++x) s_tgt += sm[x];
                        s_tgt *= scale_log2;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        p_ov = simd_sum(p_ov);
                        if (lane == 0u) sm[sg] = p_ov;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float dp_tgt = sm[0];
                        for (uint x = 1u; x < @NSG@u; ++x) dp_tgt += sm[x];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float m_i = @NEG@; float l_i = 0.0f; float d_num = 0.0f;
                        for (uint sb = 0u; sb < cnt_b; ++sb) {
                            uint blk = @SEL@[ulong(q_blk) * SELK + sb];
                            uint b_start = blk * BS;
                            if (b_start >= j_lim) continue;
                            uint b_end = min(b_start + BS, j_lim);
                            for (uint j0 = b_start; j0 < b_end; j0 += @T@u) {
                                uint j = j0 + tid;
                                bool ok = j < b_end;
                                float s = @NEG@; float dp = 0.0f;
                                if (ok) {
                                    float dot = 0.0f;
                                    ulong kb = kv + ulong(j) * D;
                                    for (uint d = 0u; d < D; ++d) {
                                        dot = fma(float(@Q@[qb + d]), float(@K@[kb + d]), dot);
                                        dp = fma(float(@DO@[qb + d]), float(@V@[kb + d]), dp);
                                    }
                                    s = dot * scale_log2;
                                }
                                float tm = simd_max(s);
                                if (lane == 0u) sm[sg] = tm;
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                tm = sm[0];
                                for (uint x = 1u; x < @NSG@u; ++x) tm = max(tm, sm[x]);
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                float m_new = max(m_i, tm);
                                float p = ok ? exp2(s - m_new) : 0.0f;
                                float ts = simd_sum(p);
                                if (lane == 0u) sm[sg] = ts;
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                ts = sm[0];
                                for (uint x = 1u; x < @NSG@u; ++x) ts += sm[x];
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                float td = simd_sum(p * dp);
                                if (lane == 0u) sm[sg] = td;
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                td = sm[0];
                                for (uint x = 1u; x < @NSG@u; ++x) td += sm[x];
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                float alpha = (m_i == @NEG@) ? 0.0f : exp2(m_i - m_new);
                                l_i = l_i * alpha + ts;
                                d_num = d_num * alpha + td;
                                m_i = m_new;
                            }
                        }
                        if (l_i > 0.0f) {
                            float inv_l = 1.0f / l_i;
                            float d_i = d_num * inv_l;
                            float p_t = exp2(s_tgt - m_i) * inv_l;
                            float w_v = float(mult) * p_t;
                            float w_k = w_v * (dp_tgt - d_i);
                            #pragma unroll
                            for (uint x = 0u; x < @PER@u; ++x) {
                                uint d = d0 + tid + x * @T@u;
                                if (d < D) {
                                    dk[x] = fma(w_k, float(@Q@[qb + d]), dk[x]);
                                    dv[x] = fma(w_v, float(@DO@[qb + d]), dv[x]);
                                }
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (uint x = 0u; x < @PER@u; ++x) {
                uint d = d0 + tid + x * @T@u;
                if (d < D) {
                    @DK@[kv_off + d] = @DKTY@(dk[x] * scale);
                    @DV@[kv_off + d] = @DVTY@(dv[x]);
                }
            }
        }
    }
}
",
        &[
            ("@NSG@", &nsg.to_string()),
            ("@T@", &t.to_string()),
            ("@PER@", &per.to_string()),
            ("@CH@", &(t * per).to_string()),
            ("@D@", &head_dim.expr_in(&spec.dims)),
            ("@SQ@", &seq_q.expr_in(&spec.dims)),
            ("@SK@", &seq_kv.expr_in(&spec.dims)),
            ("@H@", &heads.expr_in(&spec.dims)),
            ("@KVH@", &kv_heads.expr_in(&spec.dims)),
            ("@BS@", &block_size.expr_in(&spec.dims)),
            ("@SELK@", &sel_k.expr_in(&spec.dims)),
            ("@JLIM@", j_lim),
            ("@QISTART@", qi_start),
            ("@SCALE@", &scale_expr),
            ("@NEG@", NEG),
            ("@Q@", &buf(spec, *q_buf)),
            ("@K@", &buf(spec, *k_buf)),
            ("@V@", &buf(spec, *v_buf)),
            ("@DO@", &buf(spec, *do_buf)),
            ("@SEL@", &buf(spec, *sel_buf)),
            ("@CNT@", &buf(spec, *cnt_buf)),
            ("@DQ@", &buf(spec, *dq_buf)),
            ("@DK@", &buf(spec, *dk_buf)),
            ("@DV@", &buf(spec, *dv_buf)),
            ("@DQTY@", spec.bufs[*dq_buf].dtype.metal()),
            ("@DKTY@", spec.bufs[*dk_buf].dtype.metal()),
            ("@DVTY@", spec.bufs[*dv_buf].dtype.metal()),
        ],
    ));
    s
}

/// Single-threadgroup (`128` threads, `16 KB` SRAM, `simdgroup_float8x8`)
/// `[Li24]` left-Lie SPD whitener + inverse for `dim <= 32` (`0 B` spills, `0`
/// FP atomics, early exit on `rms <= tol`).
fn small_spd(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::SmallSpd {
        batch,
        dim,
        steps,
        g_buf,
        q_buf,
        inv_buf,
        ridge_param,
        tol_param,
    } = p
    else {
        return String::new();
    };
    let mut s = signature(
        spec,
        &[
            "uint tid [[thread_index_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
            "uint b [[threadgroup_position_in_grid]]",
        ],
    );
    s.push_str(&fill(
        include_str!("spd.metal"),
        &[
            ("@B@", &batch.expr_in(&spec.dims)),
            ("@D@", &dim.expr_in(&spec.dims)),
            ("@STEPS@", &steps.expr_in(&spec.dims)),
            ("@G@", &buf(spec, *g_buf)),
            ("@Q@", &buf(spec, *q_buf)),
            ("@INV@", &buf(spec, *inv_buf)),
            (
                "@RIDGE@",
                &format!("arg.{}", spec.scalars[*ridge_param].name),
            ),
            ("@TOL@", &format!("arg.{}", spec.scalars[*tol_param].name)),
        ],
    ));
    s
}

fn cast_trans(spec: &KernelSpec) -> String {
    let mut s = signature(
        spec,
        &[
            "uint3 tg [[threadgroup_position_in_grid]]",
            "uint tid [[thread_index_in_threadgroup]]",
        ],
    );
    s.push_str(&fill(
        CAST_TRANS,
        &[
            ("@OUTTY@", spec.bufs[1].dtype.metal()),
            ("@SRC@", &buf(spec, 0)),
            ("@DST@", &buf(spec, 1)),
        ],
    ));
    s
}

fn use_trans(spec: &KernelSpec) -> bool {
    matches!(spec.name, "cast_bf16_t" | "cast_f16_t") && spec.bufs.len() == 2
}

fn use_vec(spec: &KernelSpec) -> bool {
    matches!(spec.name, "cast_bf16" | "cast_f16")
        && spec.bufs.len() == 2
        && vec_w(spec.schedule.vec_width) == 4
}

fn use_splitk(spec: &KernelSpec) -> bool {
    spec.name.starts_with("bgemm_sk_") && spec.bufs.len() == 3
}

fn use_sksum(spec: &KernelSpec) -> bool {
    spec.name == "splitk_sum" && spec.bufs.len() == 2
}

fn use_gqasum(spec: &KernelSpec) -> bool {
    spec.name.starts_with("gqa_sum") && spec.bufs.len() == 4
}

fn cast_vec(spec: &KernelSpec) -> String {
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    s.push_str(&fill(
        CAST_VEC,
        &[
            ("@OUTTY@", spec.bufs[1].dtype.metal()),
            ("@SRC@", &buf(spec, 0)),
            ("@DST@", &buf(spec, 1)),
        ],
    ));
    s
}

fn splitk_sum(spec: &KernelSpec) -> String {
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    s.push_str(&fill(
        SPLITK_SUM,
        &[("@PART@", &buf(spec, 0)), ("@OUT@", &buf(spec, 1))],
    ));
    s
}

fn gqa_sum(spec: &KernelSpec) -> String {
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    s.push_str(&fill(
        include_str!("gqa_sum.metal"),
        &[
            ("@DK_IN@", &buf(spec, 0)),
            ("@DV_IN@", &buf(spec, 1)),
            ("@DK_OUT@", &buf(spec, 2)),
            ("@DV_OUT@", &buf(spec, 3)),
            ("@DK_TY@", spec.bufs[2].dtype.metal()),
            ("@DV_TY@", spec.bufs[3].dtype.metal()),
        ],
    ));
    s
}

fn body(spec: &KernelSpec) -> String {
    let mut s = arg_struct(spec);
    if use_trans(spec) {
        s.push_str(&cast_trans(spec));
        return s;
    }
    if use_vec(spec) {
        s.push_str(&cast_vec(spec));
        return s;
    }
    if use_sksum(spec) {
        s.push_str(&splitk_sum(spec));
        return s;
    }
    if use_gqasum(spec) {
        s.push_str(&gqa_sum(spec));
        return s;
    }
    s.push_str(&match &spec.pattern {
        Pattern::Map { rows, cols, stores } => map(spec, *rows, *cols, stores),
        Pattern::RowReduce { .. } => reduce(spec, &spec.pattern),
        Pattern::Gemm { .. } => gemm(spec, &spec.pattern),
        Pattern::CsrAccum { .. } => csr(spec, &spec.pattern),
        Pattern::FlashAttn { .. } => flash(spec, &spec.pattern),
        Pattern::RaggedGemm { .. } => ragged_gemm(spec, &spec.pattern),
        Pattern::BlockSparseAttn { .. } => sparse_attn(spec, &spec.pattern),
        Pattern::AxisReduce { .. } => axis_reduce(spec, &spec.pattern),
        Pattern::SparseAttnPull { .. } => sparse_pull(spec, &spec.pattern),
        Pattern::TopK { .. } => topk(spec, &spec.pattern),
        Pattern::SegmentReduce { .. } => segment_reduce(spec, &spec.pattern),
        Pattern::Scan { .. } => scan(spec, &spec.pattern),
        Pattern::SmallSpd { .. } => small_spd(spec, &spec.pattern),
    });
    s
}

/// Renders one kernel as a complete Metal 4 source (entry point `spec.name`).
pub fn emit_metal(spec: &KernelSpec) -> Result<String, String> {
    spec.validate()?;
    let head = if uses_tops(spec) {
        HEAD_TOPS
    } else if uses_simd(spec) {
        HEAD_SIMD
    } else {
        HEAD
    };
    let mut s = format!("{head}\n");
    if matches!(spec.pattern, Pattern::Gemm { .. }) {
        s.push_str(SNAKE);
        s.push('\n');
    }
    s.push_str(&body(spec));
    Ok(s)
}

/// Renders every kernel of a program into one translation unit.
pub fn emit_program(prog: &Program) -> Result<String, String> {
    for k in &prog.kernels {
        k.validate()?;
    }
    let head = if prog.kernels.iter().any(uses_tops) {
        HEAD_TOPS
    } else if prog.kernels.iter().any(uses_simd) {
        HEAD_SIMD
    } else {
        HEAD
    };
    let mut s = format!("{head}\n");
    if prog
        .kernels
        .iter()
        .any(|k| matches!(k.pattern, Pattern::Gemm { .. }))
    {
        s.push_str(SNAKE);
        s.push('\n');
    }
    for k in &prog.kernels {
        s.push_str(&body(k));
        s.push('\n');
    }
    Ok(s)
}

/// Threadgroup grid for `spec` at concrete dimensions `env`.
pub fn launch(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<Launch, String> {
    let threads = spec.schedule.threads;
    let groups = match &spec.pattern {
        Pattern::Map { rows, cols, .. } => {
            if use_trans(spec) {
                let m = Dim::Sym("m").resolve_in(&spec.dims, env)?;
                let n = Dim::Sym("n").resolve_in(&spec.dims, env)?;
                [n.div_ceil(32).max(1), m.div_ceil(32).max(1), 1]
            } else {
                let vw = u64::from(vec_w(spec.schedule.vec_width));
                let total = u64::from(rows.resolve_in(&spec.dims, env)?)
                    * u64::from(cols.resolve_in(&spec.dims, env)?);
                let g = total.div_ceil(u64::from(threads) * vw);
                [u32::try_from(g).map_err(|e| e.to_string())?, 1, 1]
            }
        }
        Pattern::RowReduce { rows, .. } => [rows.resolve_in(&spec.dims, env)?, 1, 1],
        Pattern::TopK { rows, cols, k, .. } => {
            if k.resolve_in(&spec.dims, env)? > cols.resolve_in(&spec.dims, env)? {
                return Err(format!("{}: topk k > cols", spec.name));
            }
            [rows.resolve_in(&spec.dims, env)?, 1, 1]
        }
        Pattern::SegmentReduce { segments, .. } => [segments.resolve_in(&spec.dims, env)?, 1, 1],
        Pattern::Scan { rows, .. } => [rows.resolve_in(&spec.dims, env)?, 1, 1],
        Pattern::Gemm { m, n, batch, .. } => {
            let (bm, bn) = (tiles(spec.schedule.bm), tiles(spec.schedule.bn));
            [
                n.resolve_in(&spec.dims, env)?.div_ceil(bn),
                m.resolve_in(&spec.dims, env)?.div_ceil(bm),
                batch.resolve_in(&spec.dims, env)?,
            ]
        }
        Pattern::CsrAccum { slots, .. } => [slots.resolve_in(&spec.dims, env)?, 1, 1],
        Pattern::FlashAttn { seq_q, heads, .. } => {
            let sq = seq_q.resolve_in(&spec.dims, env)?;
            let gx = if flash_tops(spec) {
                sq.div_ceil(32).max(1)
            } else {
                sq
            };
            [gx, heads.resolve_in(&spec.dims, env)?, 1]
        }
        Pattern::BlockSparseAttn { seq_q, heads, .. } => [
            seq_q.resolve_in(&spec.dims, env)?,
            heads.resolve_in(&spec.dims, env)?,
            1,
        ],
        Pattern::RaggedGemm {
            experts, tokens, n, ..
        } => {
            let (bm, bn) = (tiles(spec.schedule.bm), tiles(spec.schedule.bn));
            let tv = tokens.resolve_in(&spec.dims, env)?;
            let ev = experts.resolve_in(&spec.dims, env)?;
            let gy = tv
                .min(tv.div_ceil(bm).saturating_add(ev.saturating_sub(1)))
                .max(1);
            [n.resolve_in(&spec.dims, env)?.div_ceil(bn).max(1), gy, 1]
        }
        Pattern::AxisReduce { outer, inner, .. } => {
            if use_sksum(spec) {
                let n = inner.resolve_in(&spec.dims, env)?;
                let g = u64::from(n).div_ceil(u64::from(threads) * 4).max(1);
                [u32::try_from(g).map_err(|e| e.to_string())?, 1, 1]
            } else if use_gqasum(spec) {
                let n = u64::from(outer.resolve_in(&spec.dims, env)?)
                    .saturating_mul(u64::from(inner.resolve_in(&spec.dims, env)?));
                let g = n.div_ceil(u64::from(threads)).max(1);
                [u32::try_from(g).map_err(|e| e.to_string())?, 1, 1]
            } else {
                let total = outer
                    .resolve_in(&spec.dims, env)?
                    .saturating_mul(inner.resolve_in(&spec.dims, env)?);
                [total, 1, 1]
            }
        }
        Pattern::SparseAttnPull {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            dk_buf,
            ..
        } => {
            let sq = seq_q.resolve_in(&spec.dims, env)?;
            let sk = seq_kv.resolve_in(&spec.dims, env)?;
            let h = heads.resolve_in(&spec.dims, env)?;
            let kvh = kv_heads.resolve_in(&spec.dims, env)?;
            let split_h = match spec.bufs[*dk_buf].shape {
                Shape::BatchedMat(d0, _, _) => {
                    d0.same_in(*heads, &spec.dims) && !heads.same_in(*kv_heads, &spec.dims)
                }
                _ => false,
            };
            let (q_n, kv_n) = if flash_tops(spec) {
                (
                    sq.div_ceil(32).saturating_mul(h),
                    sk.div_ceil(32)
                        .saturating_mul(if split_h { h } else { kvh }),
                )
            } else {
                (
                    sq.saturating_mul(h),
                    sk.saturating_mul(if split_h { h } else { kvh }),
                )
            };
            [q_n.max(kv_n).max(1), 2, 1]
        }
        Pattern::SmallSpd { batch, .. } => [batch.resolve_in(&spec.dims, env)?, 1, 1],
    };
    Ok(Launch { groups, threads })
}

/// Words of `struct <name>Arg`: dims from `env` in `spec.dims` order, then
/// scalars (`F32` as bit patterns, integers by value).
pub fn arg_words(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    scalars: &[f32],
) -> Result<Vec<u32>, String> {
    if scalars.len() != spec.scalars.len() {
        return Err(format!(
            "{}: {} scalars given, {} expected",
            spec.name,
            scalars.len(),
            spec.scalars.len()
        ));
    }
    let mut w = Vec::new();
    for d in &spec.dims {
        w.push(Dim::Sym(d).resolve_in(&spec.dims, env)?);
    }
    for (p, v) in spec.scalars.iter().zip(scalars) {
        w.push(match p.dtype {
            DType::U32 => *v as u32,
            DType::I32 => (*v as i32) as u32,
            _ => v.to_bits(),
        });
    }
    if w.is_empty() {
        w.push(0);
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::ir::uop::{BufParam, ScalarParam, TileSchedule};

    fn testspec() -> KernelSpec {
        KernelSpec {
            name: "k",
            dims: vec!["m"],
            bufs: vec![BufParam {
                name: "a",
                dtype: DType::F32,
                shape: Shape::Vec(Dim::Sym("m")),
                access: Access::Read,
            }],
            scalars: vec![ScalarParam {
                name: "s",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: Dim::Sym("m"),
                cols: Dim::Sym("m"),
                stores: vec![],
            },
        }
    }

    #[test]
    fn argstruct_golden() {
        assert_eq!(
            arg_struct(&testspec()),
            "struct kArg {\n    uint m;\n    float s;\n};\n\n"
        );
    }

    #[test]
    fn signature_golden() {
        assert_eq!(
            signature_ex(&testspec(), &[], &[]),
            "kernel void k(\n    device const float* b_a [[buffer(0)]],\n    constant kArg& arg [[buffer(1)]]\n) {\n"
        );
    }

    fn fnv(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in bytes {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn mapspec(vec_width: u32) -> KernelSpec {
        KernelSpec {
            name: "k",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "a",
                    dtype: DType::F32,
                    shape: Shape::Mat(Dim::Sym("m"), Dim::Sym("n")),
                    access: Access::Read,
                },
                BufParam {
                    name: "b",
                    dtype: DType::F32,
                    shape: Shape::Mat(Dim::Sym("m"), Dim::Sym("n")),
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule {
                vec_width,
                ..TileSchedule::default()
            },
            pattern: Pattern::Map {
                rows: Dim::Sym("m"),
                cols: Dim::Sym("n"),
                stores: vec![(
                    1,
                    Expr::Bin(
                        BinOp::Add,
                        alloc::boxed::Box::new(Expr::Load(0, alloc::boxed::Box::new(Expr::Idx))),
                        alloc::boxed::Box::new(Expr::Row),
                    ),
                )],
            },
        }
    }

    #[test]
    fn scalar_golden() {
        assert_eq!(
            fnv(emit_metal(&mapspec(1)).unwrap().as_bytes()),
            394_125_437_764_342_611
        );
    }

    #[test]
    fn vector_golden() {
        assert_eq!(
            fnv(emit_metal(&mapspec(4)).unwrap().as_bytes()),
            2_640_395_605_500_896_679
        );
    }

    fn reducespec(op: ReduceOp) -> KernelSpec {
        KernelSpec {
            name: "k",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "a",
                    dtype: DType::F32,
                    shape: Shape::Mat(Dim::Sym("m"), Dim::Sym("n")),
                    access: Access::Read,
                },
                BufParam {
                    name: "colout",
                    dtype: DType::F32,
                    shape: Shape::Vec(Dim::Sym("n")),
                    access: Access::Write,
                },
                BufParam {
                    name: "rowout",
                    dtype: DType::F32,
                    shape: Shape::Vec(Dim::Sym("m")),
                    access: Access::Write,
                },
                BufParam {
                    name: "main",
                    dtype: DType::F32,
                    shape: Shape::Vec(Dim::Sym("m")),
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: Dim::Sym("m"),
                cols: Dim::Sym("n"),
                op,
                map_in: Expr::Load(0, alloc::boxed::Box::new(Expr::Idx)),
                out_buf: 3,
                post: vec![(1, Expr::RedVal), (2, Expr::RedVal)],
            },
        }
    }

    #[test]
    fn sum_golden() {
        assert_eq!(
            fnv(emit_metal(&reducespec(ReduceOp::Sum)).unwrap().as_bytes()),
            16_005_434_108_975_832_998
        );
    }

    #[test]
    fn max_golden() {
        assert_eq!(
            fnv(emit_metal(&reducespec(ReduceOp::Max)).unwrap().as_bytes()),
            6_469_260_839_596_627_582
        );
    }

    #[test]
    fn segment_emit() {
        use crate::semantics::ir::ops;
        let src = emit_metal(&ops::segment_reduce(ReduceOp::Sum)).unwrap();
        assert!(src.contains("kernel void segment_sum"));
        assert!(src.contains("b_off[seg]"));
        assert!(src.contains("b_off[seg + 1u]"));
        assert!(src.contains("b_out[seg] ="));
    }

    #[test]
    fn var_emit() {
        use crate::semantics::ir::ops;
        // Var-encoded canonical specs must render dims as arg.<name>
        // fields (arg_struct names fields after spec.dims), never the
        // bare arg_var<i> spelling Dim::expr() produces without dims.
        let src = emit_metal(&ops::axpby()).expect("axpby emit");
        assert!(
            !src.contains("arg_var"),
            "Var dims leaked arg_var spellings"
        );
        assert!(src.contains("arg.m"), "axpby arg.m missing");
    }

    #[test]
    fn scan_emit() {
        use crate::semantics::ir::ops;
        let src = emit_metal(&ops::scan_lin()).unwrap();
        assert!(src.contains("kernel void scan_lin"));
        assert!(src.contains("uint steps = arg.steps;"));
        assert!(src.contains("uint lane = arg.lane;"));
        assert!(src.contains("b_a[at]"));
        assert!(src.contains("b_b[at]"));
        assert!(src.contains("b_h0[ulong(row) * lane + l]"));
        assert!(src.contains("b_out[at] ="));
    }
}
