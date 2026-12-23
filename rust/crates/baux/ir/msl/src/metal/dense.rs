//! Metal 4 MSL emitters for elementwise, reduction, segment, scan, top-k, and
//! CSR kernels.

use alloc::format;
use alloc::string::{String, ToString};

use super::super::uop::{Dim, KernelSpec, Pattern, Shape};
use super::emit::{buf, fill, red_op, signature, store};
use super::expr::{Cx, LetHoist, expr};

use crate::shaders::{SCAN, SEGMENT, TOPK};

/// Multi-accumulator deterministic tree reduction over `(outer, reduce, inner)`
/// (`0` FP atomics, `0 B` spills).
pub(super) fn axis_reduce(spec: &KernelSpec, p: &Pattern) -> String {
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
         \x20       ulong or_idx = ulong(o) * red_n + col;\n\
         \x20       ulong idx = or_idx * inner + j;\n"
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
/// simdgroup shuffle and threadgroup combine reduce the partials.
pub(super) fn segment_reduce(spec: &KernelSpec, p: &Pattern) -> String {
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

/// One threadgroup per row: threads stride lanes and carry `h` in a scalar
/// register over the step loop (`h = a_t * h + b_t`, seeded from `h_buf`).
pub(super) fn scan(spec: &KernelSpec, p: &Pattern) -> String {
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
            ("@OTY@", super::emit::metal_ty(spec.bufs[*out_buf].dtype)),
        ],
    ));
    s
}

pub(super) fn csr(spec: &KernelSpec, p: &Pattern) -> String {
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
    let (wx, vx) = (width.expr_in(&spec.dims), vocab.expr_in(&spec.dims));
    let at = if matches!(spec.bufs[*dst_buf].shape, Shape::Mat(r0, _) if r0.same_in(*vocab, &spec.dims))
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
        slots.expr_in(&spec.dims),
        buf(spec, *cnt_buf),
        buf(spec, *off_buf),
        buf(spec, *uniq_buf),
        spec.scalars[*scale_param].name,
        w = width.expr_in(&spec.dims),
        src = buf(spec, *src_buf),
        rows = buf(spec, *rows_buf),
        dty = super::emit::metal_ty(spec.bufs[*dst_buf].dtype),
    ));
    s
}

pub(super) fn topk_emit(
    spec: &KernelSpec,
    in_buf: usize,
    val_buf: usize,
    idx_buf: usize,
    largest: bool,
) -> String {
    let t = spec.schedule.threads.max(32);
    let nsg = (t / 32).max(1);
    let mut s = signature(
        spec,
        &[
            "uint row [[threadgroup_position_in_grid]]",
            "uint tid [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    let (src, dst, idx) = (buf(spec, in_buf), buf(spec, val_buf), buf(spec, idx_buf));
    let cmp = if largest { ">" } else { "<" };
    let dty = super::emit::metal_ty(spec.bufs[val_buf].dtype);
    let idy = super::emit::metal_ty(spec.bufs[idx_buf].dtype);
    s.push_str(&fill(
        TOPK,
        &[
            ("@NSG@", &nsg.to_string()),
            ("@T@", &t.to_string()),
            ("@CMP@", cmp),
            ("@SRC@", &src),
            ("@DST@", &dst),
            ("@IDX@", &idx),
            ("@DTY@", dty),
            ("@IDY@", idy),
        ],
    ));
    s
}

pub(super) fn topk(spec: &KernelSpec, p: &Pattern) -> String {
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
    topk_emit(spec, *in_buf, *val_buf, *idx_buf, *largest)
}
