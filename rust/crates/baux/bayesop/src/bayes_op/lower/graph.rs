//! Declarative [`GraphSpec`] lowering (`lower_graph`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::low_model::{RMS_EPS, make_view};
use baux_ir::plan::{CompiledPlan, PlanBuilder, PlanStep, Sharding, ValId};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
use baux_semantics::bayes_op::model::{BlockOp, GraphSpec, LinearSpec};
use baux_semantics::real::Real;

struct GraphState {
    b: PlanBuilder,
    kv_cur: ValId,
    cur: ValId,
    weights: ValId,
    v_ss: ViewSpec,
    v_hid: ViewSpec,
    width: u32,
    chunk_rows: u32,
    inv_w: f32,
    spec_idx: usize,
}

fn graph_heads(graph: &GraphSpec) -> (u64, u32, u32) {
    let mut attn_layers = 0u64;
    let mut first: Option<(u32, u32)> = None;
    for blk in &graph.blocks {
        if let BlockOp::Attn {
            q_heads, kv_heads, ..
        } = blk
        {
            attn_layers += 1;
            if first.is_none() {
                first = Some((*q_heads, *kv_heads));
            }
        }
    }
    let (qh, kvh) = first.unwrap_or(((graph.width / 64).max(1), 1));
    (attn_layers, qh, kvh)
}

fn init_graph(
    graph: &GraphSpec,
    chunk_rows: u32,
    kv_layout: BlockLayout,
) -> Result<GraphState, String> {
    let width = graph.width;
    let vocab = graph.vocab.max(1);
    let (attn_layers, q_heads, kv_heads) = graph_heads(graph);
    let head_dim = (width / q_heads.max(1)).max(1);
    let kv_view = make_view(
        &[
            attn_layers.max(1).saturating_mul(2),
            u64::from(chunk_rows),
            u64::from(kv_heads.max(1)),
            u64::from(head_dim),
        ],
        kv_layout,
        "graph_kv",
    )?;
    let w_view = make_view(
        &[u64::from(graph.total_params.max(1))],
        BlockLayout::f16(),
        "graph_weights",
    )?;
    let (b, kv_cur) =
        PlanBuilder::new("graph_chunk").persistent(kv_layout, kv_view, Sharding::Replicated);
    let (b, weights) = b.persistent(BlockLayout::f16(), w_view, Sharding::Replicated);
    let v_ss = make_view(&[u64::from(chunk_rows)], BlockLayout::f32(), "graph_ss")?;
    let v_hid = make_view(
        &[u64::from(chunk_rows), u64::from(width)],
        BlockLayout::f32(),
        "graph_hid",
    )?;
    let (b, cur) = b.scratch(BlockLayout::f32(), v_hid, ArenaLane::Compute);
    let b = b.step(PlanStep::kernel(
        "embed_gather",
        0,
        vec![("rows", chunk_rows), ("dim", width), ("vocab", vocab)],
        Vec::new(),
        vec![weights],
        vec![cur],
        false,
    ));
    Ok(GraphState {
        b,
        kv_cur,
        cur,
        weights,
        v_ss,
        v_hid,
        width,
        chunk_rows,
        inv_w: 1.0f32 / (width as f32),
        spec_idx: 1,
    })
}

fn lower_attn(
    st: GraphState,
    qkv: LinearSpec,
    out: LinearSpec,
    qh: u32,
    kvh: u32,
) -> Result<GraphState, String> {
    if qkv.out_dim == 0 || out.in_dim == 0 || out.out_dim == 0 {
        return Err(String::from("GraphSpec Attn block has zero projection dim"));
    }
    let rows = st.chunk_rows;
    let hd = (st.width / qh.max(1)).max(1);
    let v_qkv = make_view(
        &[u64::from(rows), u64::from(qkv.out_dim)],
        BlockLayout::f16(),
        "graph_qkv",
    )?;
    let v_attn = make_view(
        &[u64::from(rows), u64::from(out.in_dim)],
        BlockLayout::f16(),
        "graph_attn",
    )?;
    let v_out = make_view(
        &[u64::from(rows), u64::from(out.out_dim)],
        BlockLayout::f32(),
        "graph_res",
    )?;
    let (b, ss) =
        st.b.scratch(BlockLayout::f32(), st.v_ss, ArenaLane::Compute);
    let (b, xn) = b.scratch(BlockLayout::f32(), st.v_hid, ArenaLane::Compute);
    let (b, qkv_v) = b.scratch(BlockLayout::f16(), v_qkv, ArenaLane::Compute);
    let (b, kv_next) = b.linear(st.kv_cur)?;
    let (b, attn_v) = b.scratch(BlockLayout::f16(), v_attn, ArenaLane::Compute);
    let (b, next_cur) = b.scratch(BlockLayout::f32(), v_out, ArenaLane::Compute);
    let scale = (1.0 / Real::sqrt(f64::from(hd))) as f32;
    let idx = st.spec_idx;
    let b = b
        .step(PlanStep::kernel(
            "rms_norm",
            idx,
            vec![("m", rows), ("n", st.width)],
            vec![st.inv_w, RMS_EPS],
            vec![st.cur, st.weights],
            vec![ss, xn],
            true,
        ))
        .step(PlanStep::kernel(
            "gemm_epilogue",
            idx + 1,
            vec![
                ("batch", 1),
                ("m", rows),
                ("n", qkv.out_dim),
                ("k", qkv.in_dim),
            ],
            vec![1.0],
            vec![xn, st.weights, st.kv_cur],
            vec![qkv_v, kv_next],
            true,
        ))
        .step(PlanStep::kernel(
            "sparse_attn",
            idx + 2,
            vec![
                ("heads", qh.max(1)),
                ("kv_heads", kvh.max(1)),
                ("seq_q", rows),
                ("seq_kv", rows),
                ("head_dim", hd),
                ("block_size", 64),
                ("sel_k", 8),
                ("q_blocks", rows.div_ceil(64)),
            ],
            vec![scale],
            vec![qkv_v, kv_next],
            vec![attn_v],
            true,
        ))
        .step(PlanStep::kernel(
            "bgemm_nn",
            idx + 3,
            vec![
                ("batch", 1),
                ("m", rows),
                ("n", out.out_dim),
                ("k", out.in_dim),
            ],
            vec![1.0],
            vec![attn_v, st.cur, st.weights],
            vec![next_cur],
            true,
        ));
    Ok(GraphState {
        b,
        kv_cur: kv_next,
        cur: next_cur,
        spec_idx: idx + 4,
        ..st
    })
}

fn lower_mlp(st: GraphState, gate_up: LinearSpec, down: LinearSpec) -> Result<GraphState, String> {
    if gate_up.out_dim == 0 || down.in_dim == 0 || down.out_dim == 0 {
        return Err(String::from("GraphSpec SwiGluMlp block has zero dim"));
    }
    let rows = st.chunk_rows;
    let v_gu = make_view(
        &[u64::from(rows), u64::from(gate_up.out_dim)],
        BlockLayout::f16(),
        "graph_gu",
    )?;
    let v_out = make_view(
        &[u64::from(rows), u64::from(down.out_dim)],
        BlockLayout::f32(),
        "graph_mlp",
    )?;
    let (b, ss) =
        st.b.scratch(BlockLayout::f32(), st.v_ss, ArenaLane::Compute);
    let (b, xn) = b.scratch(BlockLayout::f32(), st.v_hid, ArenaLane::Compute);
    let (b, gu) = b.scratch(BlockLayout::f16(), v_gu, ArenaLane::Compute);
    let (b, next_cur) = b.scratch(BlockLayout::f32(), v_out, ArenaLane::Compute);
    let idx = st.spec_idx;
    let b = b
        .step(PlanStep::kernel(
            "rms_norm",
            idx,
            vec![("m", rows), ("n", st.width)],
            vec![st.inv_w, RMS_EPS],
            vec![st.cur, st.weights],
            vec![ss, xn],
            true,
        ))
        .step(PlanStep::kernel(
            "gemm_epilogue",
            idx + 1,
            vec![
                ("batch", 1),
                ("m", rows),
                ("n", gate_up.out_dim),
                ("k", gate_up.in_dim),
            ],
            vec![1.0],
            vec![xn, st.weights],
            vec![gu],
            true,
        ))
        .step(PlanStep::kernel(
            "bgemm_nn",
            idx + 2,
            vec![
                ("batch", 1),
                ("m", rows),
                ("n", down.out_dim),
                ("k", down.in_dim),
            ],
            vec![1.0],
            vec![gu, st.cur, st.weights],
            vec![next_cur],
            true,
        ));
    Ok(GraphState {
        b,
        cur: next_cur,
        spec_idx: idx + 3,
        ..st
    })
}

fn finish_graph(st: GraphState, graph: &GraphSpec) -> Result<CompiledPlan, String> {
    let rows = st.chunk_rows;
    let logit_cols = graph.vocab.max(1).min(8192);
    let v_logits = make_view(
        &[u64::from(rows), u64::from(logit_cols)],
        BlockLayout::f16(),
        "graph_logits",
    )?;
    let (b, f_ss) =
        st.b.scratch(BlockLayout::f32(), st.v_ss, ArenaLane::Compute);
    let (b, f_x) = b.scratch(BlockLayout::f32(), st.v_hid, ArenaLane::Compute);
    let (b, logits) = b.scratch(BlockLayout::f16(), v_logits, ArenaLane::Compute);
    let (b, loss) = b.scratch(BlockLayout::f32(), st.v_ss, ArenaLane::Compute);
    let idx = st.spec_idx;
    b.step(PlanStep::kernel(
        "rms_norm",
        idx,
        vec![("m", rows), ("n", graph.final_norm.dim.max(1))],
        vec![st.inv_w, RMS_EPS],
        vec![st.cur, st.weights],
        vec![f_ss, f_x],
        true,
    ))
    .step(PlanStep::kernel(
        "bgemm_nn",
        idx + 1,
        vec![
            ("batch", 1),
            ("m", rows),
            ("n", logit_cols),
            ("k", st.width),
        ],
        vec![1.0],
        vec![f_x, st.weights],
        vec![logits],
        true,
    ))
    .step(PlanStep::kernel(
        "lse_row",
        idx + 2,
        vec![("m", rows), ("n", logit_cols)],
        Vec::new(),
        vec![logits],
        vec![loss],
        true,
    ))
    .compile()
}

/// Lower any declarative [`GraphSpec`] into a verified pure-functional
/// [`CompiledPlan`] threading linear KV updates and TLSF scratch reuse across
/// all transformer blocks.
pub fn lower_graph(
    graph: &GraphSpec,
    chunk_rows: u32,
    kv_layout: BlockLayout,
) -> Result<CompiledPlan, String> {
    if graph.width == 0 || chunk_rows == 0 {
        return Err(format!(
            "lower_graph requires width > 0 and chunk_rows > 0; got width={} chunk_rows={chunk_rows}",
            graph.width
        ));
    }
    let mut st = init_graph(graph, chunk_rows, kv_layout)?;
    for blk in &graph.blocks {
        st = match blk {
            BlockOp::Attn {
                qkv,
                out,
                q_heads,
                kv_heads,
                ..
            } => lower_attn(st, qkv.clone(), out.clone(), *q_heads, *kv_heads)?,
            BlockOp::SwiGluMlp { gate_up, down, .. } => {
                lower_mlp(st, gate_up.clone(), down.clone())?
            }
        };
    }
    finish_graph(st, graph)
}
