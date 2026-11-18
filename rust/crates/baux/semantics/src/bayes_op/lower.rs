//! Pure-functional (`#![no_std]`) lowering of declarative [`ModelConfig`] and
//! [`GraphSpec`] architectures into verified SSA [`CompiledPlan`] schedules.
//!
//! Lifts lowering out of Metal-only `fbt` so Apple Metal 4, NVIDIA CUDA TileIR,
//! and the `#![no_std]` CPU oracle compile and execute the exact same
//! [`CompiledPlan`], with single-use `Ownership::Linear` in-place updates and
//! constant per-chunk 3-lane TLSF scratch memory (`ArenaPlan::solve_tlsf`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
use crate::semantics::bayes_op::model::{BlockOp, GraphSpec, HeadKind, ModelConfig};
use crate::semantics::ir::ops;
use crate::semantics::ir::uop::{KernelSpec, TileSchedule};
use crate::semantics::muon::{MEQ_FLOOR, POLAR};
use crate::semantics::plan::{CompiledPlan, PlanBuilder, PlanOp, PlanStep, Sharding, ValId};
use crate::semantics::real::Real;

#[path = "lower_ir.rs"]
pub mod lower_ir;
#[path = "lower_mhc.rs"]
pub mod lower_mhc;
#[path = "lower_stream.rs"]
pub mod lower_stream;

pub use lower_ir::{
    AttnTables, EvalPlan, LinSlots, NormSlots, OptMode, ProxCfg, ProxPlan, ProxShape, ProxSlots,
    PullMode, TrainCfg, TrainPlan, TrainSlots, canonical_train, lower_eval, lower_prox,
    lower_train,
};
pub use lower_mhc::{MhcCfg, MhcPlan, ReadoutPlan, lower_mhc, lower_readout};
pub use lower_stream::{StreamPlan, lower_stream};

const RMS_EPS: f32 = 1.0e-5;

/// Scratch slot handles exposed by [`lower_model`] for terminal-head
/// inspection and single-arena execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadSlots {
    pub ss: ValId,
    pub x: ValId,
    pub pred: ValId,
    pub aux: Option<ValId>,
    pub out: ValId,
}

/// Verified [`CompiledPlan`] paired with its resolved terminal-head slots.
#[derive(Clone, Debug, PartialEq)]
pub struct Lowered {
    pub plan: CompiledPlan,
    pub slots: HeadSlots,
}

/// Per-step scalar observables returned by resident execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metrics {
    pub loss: f64,
    pub bpb: f64,
    pub tokens: usize,
    pub elapsed_ms: f64,
    pub step: u64,
}

/// Finite/NaN/Inf numerical health summary across resident parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightStats {
    pub finite: bool,
    pub nans: usize,
    pub infs: usize,
    pub max_abs: Vec<(String, f32)>,
}

/// Static descriptor of one named tensor inside a persistent parameter buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub offset: usize,
    pub shape: Vec<usize>,
}

const fn elem_bytes(layout: BlockLayout) -> u64 {
    let bytes = layout.elem_bits.div_ceil(8);
    if bytes == 0 { 1 } else { bytes as u64 }
}

fn make_view(dims: &[u64], layout: BlockLayout, label: &str) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(dims, elem_bytes(layout))
        .ok_or_else(|| format!("invalid contiguous view for {label}: dims={dims:?}"))
}

pub fn head_cols(head: HeadKind) -> Result<(u32, bool), String> {
    match head {
        HeadKind::GaussianNll { targets, var_floor } => {
            if targets == 0 || !var_floor.is_finite() || var_floor <= 0.0 {
                return Err(format!(
                    "invalid GaussianNll head: targets={targets} var_floor={var_floor}"
                ));
            }
            Ok((targets, true))
        }
        HeadKind::PinballQuantile { targets, quantiles } => {
            if targets == 0 || quantiles == 0 {
                return Err(format!(
                    "invalid PinballQuantile head: targets={targets} quantiles={quantiles}"
                ));
            }
            let cols = targets
                .checked_mul(quantiles)
                .ok_or_else(|| String::from("PinballQuantile output columns overflow"))?;
            Ok((cols, true))
        }
        HeadKind::Huber { targets, delta } => {
            if targets == 0 || !delta.is_finite() || delta <= 0.0 {
                return Err(format!(
                    "invalid Huber head: targets={targets} delta={delta}"
                ));
            }
            Ok((targets, true))
        }
        HeadKind::CrpsGauss {
            targets,
            sigma_floor,
        } => {
            if targets == 0 || !sigma_floor.is_finite() || sigma_floor <= 0.0 {
                return Err(format!(
                    "invalid CrpsGauss head: targets={targets} sigma_floor={sigma_floor}"
                ));
            }
            Ok((targets, true))
        }
        HeadKind::SampledSoftmax { vocab, shortlist } => {
            if vocab == 0 || shortlist == 0 {
                return Err(format!(
                    "invalid SampledSoftmax head: vocab={vocab} shortlist={shortlist}"
                ));
            }
            Ok((shortlist.min(8192), false))
        }
        HeadKind::ExactSoftmax { vocab } => {
            if vocab == 0 {
                return Err(String::from("invalid ExactSoftmax head: vocab=0"));
            }
            Ok((vocab.min(8192), false))
        }
        HeadKind::GumbelSoftmax { vocab, k } => {
            if vocab == 0 || k == 0 {
                return Err(format!("invalid GumbelSoftmax head: vocab={vocab} k={k}"));
            }
            Ok((vocab.min(8192), false))
        }
    }
}

fn head_op(head: HeadKind) -> (&'static str, Vec<f32>) {
    match head {
        HeadKind::GaussianNll { var_floor, .. } => ("gaussian_nll", vec![var_floor]),
        HeadKind::PinballQuantile { .. } => ("pinball_loss", Vec::new()),
        HeadKind::Huber { delta, .. } => ("huber_loss", vec![delta]),
        HeadKind::CrpsGauss { sigma_floor, .. } => ("crps_gauss", vec![sigma_floor]),
        HeadKind::SampledSoftmax { .. }
        | HeadKind::ExactSoftmax { .. }
        | HeadKind::GumbelSoftmax { .. } => ("lse_row", Vec::new()),
    }
}

fn check_cfg(cfg: &ModelConfig) -> Result<(), String> {
    if cfg.d_model == 0
        || cfg.layers == 0
        || cfg.kv_anchors == 0
        || cfg.q_heads == 0
        || cfg.kv_heads == 0
        || cfg.head_dim == 0
        || cfg.ffn_width == 0
        || cfg.context == 0
        || cfg.chunk_rows == 0
    {
        return Err(format!("ModelConfig contains zero dimension: {cfg:?}"));
    }
    let _ = head_cols(cfg.head)?;
    Ok(())
}

fn weight_count(cfg: &ModelConfig) -> u64 {
    let dense = GraphSpec::dense_transformer(
        cfg.d_model,
        cfg.layers,
        cfg.q_heads,
        cfg.kv_heads,
        cfg.ffn_width,
        cfg.head.out_dim().max(1),
    );
    let routed_experts = u64::from(cfg.experts.saturating_sub(1));
    let routed_params = u64::from(cfg.layers)
        .saturating_mul(routed_experts)
        .saturating_mul(u64::from(cfg.d_model))
        .saturating_mul(u64::from(cfg.ffn_width).saturating_mul(3));
    u64::from(dense.total_params)
        .saturating_add(routed_params)
        .max(1)
}

fn kernel_step(
    name: &'static str,
    spec_idx: usize,
    dims: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
    reads: Vec<ValId>,
    writes: Vec<ValId>,
    barrier: bool,
) -> PlanStep {
    PlanStep {
        op: PlanOp::Kernel {
            name,
            spec_idx,
            dims,
            scalars,
        },
        reads,
        writes,
        lane: ArenaLane::Compute,
        barrier,
    }
}

/// Lower any shape-polymorphic [`ModelConfig`] (`4K` to `1M` context, arbitrary
/// width/depth/GQA/MoE/head) into a verified pure-functional [`Lowered`] plan
/// with linear KV/PISA/dKV updates and a single static TLSF scratch arena.
pub fn lower_model(cfg: &ModelConfig, kv_layout: BlockLayout) -> Result<Lowered, String> {
    check_cfg(cfg)?;
    let (pred_cols, is_cont) = head_cols(cfg.head)?;
    let two_param = matches!(
        cfg.head,
        HeadKind::GaussianNll { .. } | HeadKind::CrpsGauss { .. }
    );

    let t = cfg.chunk_rows;
    let d = cfg.d_model;
    let qkv_heads = cfg
        .kv_heads
        .checked_mul(2)
        .and_then(|v| cfg.q_heads.checked_add(v))
        .ok_or_else(|| String::from("qkv head count overflow"))?;
    let qkv_cols = qkv_heads
        .checked_mul(cfg.head_dim)
        .ok_or_else(|| String::from("qkv_cols overflow"))?;
    let routed_rows = t
        .checked_mul(cfg.top_k.max(1))
        .ok_or_else(|| String::from("routed_rows overflow"))?;
    let ffn_gu = cfg
        .ffn_width
        .checked_mul(2)
        .ok_or_else(|| String::from("ffn gate-up width overflow"))?;

    let tree = cfg.pisa_tree();
    let pisa_nodes = u64::from(tree.leaf_blocks())
        .checked_add(u64::from(tree.super_blocks()))
        .ok_or_else(|| String::from("PISA tree node count overflow"))?;
    let kv_slots = u64::from(cfg.kv_anchors)
        .checked_mul(2)
        .ok_or_else(|| String::from("KV anchor pair count overflow"))?;

    let kv_view = make_view(
        &[
            kv_slots,
            u64::from(cfg.context),
            u64::from(cfg.kv_heads),
            u64::from(cfg.head_dim),
        ],
        kv_layout,
        "kv_cache",
    )?;
    let pisa_view = make_view(
        &[
            u64::from(cfg.kv_anchors),
            pisa_nodes,
            u64::from(cfg.kv_heads),
            u64::from(cfg.head_dim),
        ],
        BlockLayout::f16(),
        "pisa_tree",
    )?;
    let w_view = make_view(&[weight_count(cfg)], BlockLayout::f16(), "weights")?;

    let (b, kv0) =
        PlanBuilder::new("model_chunk").persistent(kv_layout, kv_view, Sharding::Replicated);
    let (b, pisa0) = b.persistent(BlockLayout::f16(), pisa_view, Sharding::Replicated);
    let (b, weights) = b.persistent(BlockLayout::f16(), w_view, Sharding::Replicated);
    let (b, kv1) = b.linear(kv0)?;
    let (b, pisa1) = b.linear(pisa0)?;

    let (b, dkv_pair) = if cfg.num_chunks() > 1 {
        let dkv_view = make_view(
            &[
                kv_slots,
                u64::from(cfg.context),
                u64::from(cfg.kv_heads),
                u64::from(cfg.head_dim),
            ],
            BlockLayout::f16(),
            "dkv_accum",
        )?;
        let (b, dkv0) = b.persistent(BlockLayout::f16(), dkv_view, Sharding::Replicated);
        let (b, dkv1) = b.linear(dkv0)?;
        (b, Some((dkv0, dkv1)))
    } else {
        (b, None)
    };

    let v_ss = make_view(&[u64::from(t)], BlockLayout::f32(), "rms_ss")?;
    let v_x = make_view(&[u64::from(t), u64::from(d)], BlockLayout::f32(), "x_norm")?;
    let v_qkv = make_view(
        &[u64::from(t), u64::from(qkv_cols)],
        BlockLayout::f16(),
        "qkv",
    )?;
    let v_attn = make_view(
        &[u64::from(t), u64::from(d)],
        BlockLayout::f16(),
        "attn_out",
    )?;
    let v_gu = make_view(
        &[u64::from(routed_rows), u64::from(ffn_gu)],
        BlockLayout::f16(),
        "routed_gu",
    )?;
    let v_pull = make_view(
        &[u64::from(routed_rows), u64::from(cfg.ffn_width)],
        BlockLayout::f32(),
        "routed_pull",
    )?;
    let pred_layout = if is_cont {
        BlockLayout::f32()
    } else {
        BlockLayout::f16()
    };
    let v_pred = make_view(
        &[u64::from(t), u64::from(pred_cols)],
        pred_layout,
        "head_pred",
    )?;
    let v_out = if is_cont {
        make_view(
            &[u64::from(t), u64::from(pred_cols)],
            BlockLayout::f32(),
            "head_out",
        )?
    } else {
        make_view(&[u64::from(t)], BlockLayout::f32(), "head_out")?
    };

    let (b, rms_ss) = b.scratch(BlockLayout::f32(), v_ss, ArenaLane::Compute);
    let (b, x_norm) = b.scratch(BlockLayout::f32(), v_x, ArenaLane::Compute);
    let (b, qkv) = b.scratch(BlockLayout::f16(), v_qkv, ArenaLane::Compute);
    let (b, attn_out) = b.scratch(BlockLayout::f16(), v_attn, ArenaLane::Compute);
    let (b, routed_gu) = b.scratch(BlockLayout::f16(), v_gu, ArenaLane::Compute);
    let (b, routed_pull) = b.scratch(BlockLayout::f32(), v_pull, ArenaLane::Compute);
    let (b, head_ss) = b.scratch(BlockLayout::f32(), v_ss, ArenaLane::Compute);
    let (b, head_x) = b.scratch(BlockLayout::f32(), v_x, ArenaLane::Compute);
    let (b, head_pred) = b.scratch(pred_layout, v_pred, ArenaLane::Compute);
    let (b, head_aux) = if two_param {
        let (b, aux) = b.scratch(BlockLayout::f32(), v_pred, ArenaLane::Compute);
        (b, Some(aux))
    } else {
        (b, None)
    };
    let (b, head_out) = b.scratch(BlockLayout::f32(), v_out, ArenaLane::Compute);

    let inv_d = 1.0f32 / (d as f32);
    let attn_scale = cfg.yarn.logit_scale(cfg.head_dim) as f32;
    let q_blocks = t.div_ceil(tree.block_size.max(1));
    let experts = cfg.experts.max(1);

    let mut pull_reads = vec![routed_gu, kv1, pisa1];
    let mut pull_writes = vec![routed_pull];
    if let Some((dkv0, dkv1)) = dkv_pair {
        pull_reads.push(dkv0);
        pull_writes.push(dkv1);
    }

    let mut proj_writes = vec![head_pred];
    let mut head_reads = vec![head_pred];
    if let Some(aux) = head_aux {
        proj_writes.push(aux);
        head_reads.push(aux);
    }
    let (head_name, head_scalars) = head_op(cfg.head);
    let proj_cols = if two_param {
        pred_cols.saturating_mul(2)
    } else {
        pred_cols
    };

    let b = b
        .step(kernel_step(
            "rms_norm",
            0,
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![weights],
            vec![rms_ss, x_norm],
            false,
        ))
        .step(kernel_step(
            "gemm_epilogue",
            1,
            vec![("batch", 1), ("m", t), ("n", qkv_cols), ("k", d)],
            vec![1.0],
            vec![x_norm, weights, kv0, pisa0],
            vec![qkv, kv1, pisa1],
            true,
        ))
        .step(kernel_step(
            "sparse_attn",
            2,
            vec![
                ("heads", cfg.q_heads),
                ("kv_heads", cfg.kv_heads),
                ("seq_q", t),
                ("seq_kv", cfg.context),
                ("head_dim", cfg.head_dim),
                ("block_size", tree.block_size),
                ("sel_k", tree.sel_leaf),
                ("q_blocks", q_blocks),
            ],
            vec![attn_scale],
            vec![qkv, kv1, pisa1],
            vec![attn_out],
            true,
        ))
        .step(kernel_step(
            "ragged_gemm",
            3,
            vec![
                ("experts", experts),
                ("experts_p1", experts.saturating_add(1)),
                ("rows", t),
                ("tokens", routed_rows),
                ("n", ffn_gu),
                ("k", d),
            ],
            vec![1.0],
            vec![attn_out, weights],
            vec![routed_gu],
            true,
        ))
        .step(kernel_step(
            "sparse_pull",
            4,
            vec![
                ("heads", cfg.q_heads),
                ("kv_heads", cfg.kv_heads),
                ("seq_q", t),
                ("seq_kv", cfg.context),
                ("head_dim", cfg.head_dim),
                ("block_size", tree.block_size),
                ("sel_k", tree.sel_leaf),
                ("q_blocks", q_blocks),
            ],
            vec![attn_scale],
            pull_reads,
            pull_writes,
            true,
        ))
        .step(kernel_step(
            "rms_norm",
            5,
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![routed_pull, weights],
            vec![head_ss, head_x],
            true,
        ))
        .step(kernel_step(
            "bgemm_nn",
            6,
            vec![("batch", 1), ("m", t), ("n", proj_cols), ("k", d)],
            vec![1.0],
            vec![head_x, weights],
            proj_writes,
            true,
        ))
        .step(kernel_step(
            head_name,
            7,
            vec![("m", t), ("n", pred_cols)],
            head_scalars,
            head_reads,
            vec![head_out],
            true,
        ));

    let plan = b.compile()?;
    Ok(Lowered {
        plan,
        slots: HeadSlots {
            ss: head_ss,
            x: head_x,
            pred: head_pred,
            aux: head_aux,
            out: head_out,
        },
    })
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
    let width = graph.width;
    let vocab = graph.vocab.max(1);
    let mut attn_layers = 0u64;
    let mut first_heads: Option<(u32, u32)> = None;
    for blk in &graph.blocks {
        if let BlockOp::Attn {
            q_heads, kv_heads, ..
        } = blk
        {
            attn_layers += 1;
            if first_heads.is_none() {
                first_heads = Some((*q_heads, *kv_heads));
            }
        }
    }
    let (q_heads, kv_heads) = first_heads.unwrap_or(((width / 64).max(1), 1));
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

    let (mut b, mut kv_cur) =
        PlanBuilder::new("graph_chunk").persistent(kv_layout, kv_view, Sharding::Replicated);
    let (next_b, weights) = b.persistent(BlockLayout::f16(), w_view, Sharding::Replicated);
    b = next_b;

    let v_ss = make_view(&[u64::from(chunk_rows)], BlockLayout::f32(), "graph_ss")?;
    let v_hid = make_view(
        &[u64::from(chunk_rows), u64::from(width)],
        BlockLayout::f32(),
        "graph_hid",
    )?;
    let (next_b, mut cur) = b.scratch(BlockLayout::f32(), v_hid, ArenaLane::Compute);
    b = next_b.step(kernel_step(
        "embed_gather",
        0,
        vec![("rows", chunk_rows), ("dim", width), ("vocab", vocab)],
        Vec::new(),
        vec![weights],
        vec![cur],
        false,
    ));

    let inv_w = 1.0f32 / (width as f32);
    let mut spec_idx = 1usize;
    for blk in &graph.blocks {
        match blk {
            BlockOp::Attn {
                qkv,
                out,
                q_heads: qh,
                kv_heads: kvh,
                ..
            } => {
                if qkv.out_dim == 0 || out.in_dim == 0 || out.out_dim == 0 {
                    return Err(String::from("GraphSpec Attn block has zero projection dim"));
                }
                let hd = (width / (*qh).max(1)).max(1);
                let v_qkv = make_view(
                    &[u64::from(chunk_rows), u64::from(qkv.out_dim)],
                    BlockLayout::f16(),
                    "graph_qkv",
                )?;
                let v_attn = make_view(
                    &[u64::from(chunk_rows), u64::from(out.in_dim)],
                    BlockLayout::f16(),
                    "graph_attn",
                )?;
                let v_out = make_view(
                    &[u64::from(chunk_rows), u64::from(out.out_dim)],
                    BlockLayout::f32(),
                    "graph_res",
                )?;
                let (nb, ss) = b.scratch(BlockLayout::f32(), v_ss, ArenaLane::Compute);
                let (nb, xn) = nb.scratch(BlockLayout::f32(), v_hid, ArenaLane::Compute);
                let (nb, qkv_v) = nb.scratch(BlockLayout::f16(), v_qkv, ArenaLane::Compute);
                let (nb, kv_next) = nb.linear(kv_cur)?;
                let (nb, attn_v) = nb.scratch(BlockLayout::f16(), v_attn, ArenaLane::Compute);
                let (nb, next_cur) = nb.scratch(BlockLayout::f32(), v_out, ArenaLane::Compute);
                let inv_sqrt_hd = (1.0 / Real::sqrt(f64::from(hd))) as f32;
                b = nb
                    .step(kernel_step(
                        "rms_norm",
                        spec_idx,
                        vec![("m", chunk_rows), ("n", width)],
                        vec![inv_w, RMS_EPS],
                        vec![cur, weights],
                        vec![ss, xn],
                        true,
                    ))
                    .step(kernel_step(
                        "gemm_epilogue",
                        spec_idx + 1,
                        vec![
                            ("batch", 1),
                            ("m", chunk_rows),
                            ("n", qkv.out_dim),
                            ("k", qkv.in_dim),
                        ],
                        vec![1.0],
                        vec![xn, weights, kv_cur],
                        vec![qkv_v, kv_next],
                        true,
                    ))
                    .step(kernel_step(
                        "sparse_attn",
                        spec_idx + 2,
                        vec![
                            ("heads", (*qh).max(1)),
                            ("kv_heads", (*kvh).max(1)),
                            ("seq_q", chunk_rows),
                            ("seq_kv", chunk_rows),
                            ("head_dim", hd),
                            ("block_size", 64),
                            ("sel_k", 8),
                            ("q_blocks", chunk_rows.div_ceil(64)),
                        ],
                        vec![inv_sqrt_hd],
                        vec![qkv_v, kv_next],
                        vec![attn_v],
                        true,
                    ))
                    .step(kernel_step(
                        "bgemm_nn",
                        spec_idx + 3,
                        vec![
                            ("batch", 1),
                            ("m", chunk_rows),
                            ("n", out.out_dim),
                            ("k", out.in_dim),
                        ],
                        vec![1.0],
                        vec![attn_v, cur, weights],
                        vec![next_cur],
                        true,
                    ));
                kv_cur = kv_next;
                cur = next_cur;
                spec_idx += 4;
            }
            BlockOp::SwiGluMlp { gate_up, down, .. } => {
                if gate_up.out_dim == 0 || down.in_dim == 0 || down.out_dim == 0 {
                    return Err(String::from("GraphSpec SwiGluMlp block has zero dim"));
                }
                let v_gu = make_view(
                    &[u64::from(chunk_rows), u64::from(gate_up.out_dim)],
                    BlockLayout::f16(),
                    "graph_gu",
                )?;
                let v_out = make_view(
                    &[u64::from(chunk_rows), u64::from(down.out_dim)],
                    BlockLayout::f32(),
                    "graph_mlp",
                )?;
                let (nb, ss) = b.scratch(BlockLayout::f32(), v_ss, ArenaLane::Compute);
                let (nb, xn) = nb.scratch(BlockLayout::f32(), v_hid, ArenaLane::Compute);
                let (nb, gu) = nb.scratch(BlockLayout::f16(), v_gu, ArenaLane::Compute);
                let (nb, next_cur) = nb.scratch(BlockLayout::f32(), v_out, ArenaLane::Compute);
                b = nb
                    .step(kernel_step(
                        "rms_norm",
                        spec_idx,
                        vec![("m", chunk_rows), ("n", width)],
                        vec![inv_w, RMS_EPS],
                        vec![cur, weights],
                        vec![ss, xn],
                        true,
                    ))
                    .step(kernel_step(
                        "gemm_epilogue",
                        spec_idx + 1,
                        vec![
                            ("batch", 1),
                            ("m", chunk_rows),
                            ("n", gate_up.out_dim),
                            ("k", gate_up.in_dim),
                        ],
                        vec![1.0],
                        vec![xn, weights],
                        vec![gu],
                        true,
                    ))
                    .step(kernel_step(
                        "bgemm_nn",
                        spec_idx + 2,
                        vec![
                            ("batch", 1),
                            ("m", chunk_rows),
                            ("n", down.out_dim),
                            ("k", down.in_dim),
                        ],
                        vec![1.0],
                        vec![gu, cur, weights],
                        vec![next_cur],
                        true,
                    ));
                cur = next_cur;
                spec_idx += 3;
            }
        }
    }

    let logit_cols = vocab.min(8192);
    let v_logits = make_view(
        &[u64::from(chunk_rows), u64::from(logit_cols)],
        BlockLayout::f16(),
        "graph_logits",
    )?;
    let (b, f_ss) = b.scratch(BlockLayout::f32(), v_ss, ArenaLane::Compute);
    let (b, f_x) = b.scratch(BlockLayout::f32(), v_hid, ArenaLane::Compute);
    let (b, logits) = b.scratch(BlockLayout::f16(), v_logits, ArenaLane::Compute);
    let (b, loss) = b.scratch(BlockLayout::f32(), v_ss, ArenaLane::Compute);
    let b = b
        .step(kernel_step(
            "rms_norm",
            spec_idx,
            vec![("m", chunk_rows), ("n", graph.final_norm.dim.max(1))],
            vec![inv_w, RMS_EPS],
            vec![cur, weights],
            vec![f_ss, f_x],
            true,
        ))
        .step(kernel_step(
            "bgemm_nn",
            spec_idx + 1,
            vec![
                ("batch", 1),
                ("m", chunk_rows),
                ("n", logit_cols),
                ("k", width),
            ],
            vec![1.0],
            vec![f_x, weights],
            vec![logits],
            true,
        ))
        .step(kernel_step(
            "lse_row",
            spec_idx + 2,
            vec![("m", chunk_rows), ("n", logit_cols)],
            Vec::new(),
            vec![logits],
            vec![loss],
            true,
        ));
    b.compile()
}

/// Dimensions of a two-layer residual/readout training step lowered into one
/// pure SSA [`CompiledPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepShape {
    pub seq: u32,
    pub dim: u32,
    pub hidden: u32,
    pub vocab: u32,
}

/// Resolved persistent SSA handles for reading/writing inputs, parameters,
/// optimizer beliefs, and per-token NLL loss across [`State::run`] steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepSlots {
    pub x: ValId,
    pub labels: ValId,
    pub norm_w: ValId,
    pub w_in: ValId,
    pub w_out: ValId,
    pub msg_in: ValId,
    pub msg_out: ValId,
    pub prec_in: Option<ValId>,
    pub prec_out: Option<ValId>,
    pub whitener: Option<ValId>,
    pub nll: ValId,
}

/// Verified training step [`CompiledPlan`] paired with its canonical
/// [`KernelSpec`] list and persistent [`StepSlots`].
#[derive(Clone, Debug)]
pub struct StepPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: StepSlots,
}

/// Lower a full derivative-free, transpose-free BO-EP training step
/// (`BayesOp.lean` §2 operator identification + `[Li24]` left-Lie SPD whitener
/// + `BayesOp.lean` §5 Pólya–Gamma belief updates) into ONE pure SSA
/// [`CompiledPlan`] executable on `Cpu`, `Metal`, and `Cuda`.
#[allow(clippy::too_many_arguments)]
pub fn lower_boep(
    shape: StepShape,
    lr: f32,
    ridge: f32,
    beta: f32,
    decay: f32,
    spd_alpha: f32,
    gemm_sched: TileSchedule,
) -> Result<StepPlan, String> {
    if shape.seq == 0 || shape.dim == 0 || shape.hidden == 0 || shape.vocab == 0 {
        return Err(format!("lower_boep requires positive dims, got {shape:?}"));
    }
    let (s, d, h, v) = (shape.seq, shape.dim, shape.hidden, shape.vocab);
    let vx = make_view(&[u64::from(s), u64::from(d)], BlockLayout::f32(), "x")?;
    let vs = make_view(&[u64::from(s)], BlockLayout::f32(), "seq")?;
    let vd = make_view(&[u64::from(d)], BlockLayout::f32(), "dim")?;
    let vh = make_view(&[u64::from(h)], BlockLayout::f32(), "hidden")?;
    let vv = make_view(&[u64::from(v)], BlockLayout::f32(), "vocab")?;
    let vw1 = make_view(&[u64::from(d), u64::from(h)], BlockLayout::f32(), "w_in")?;
    let vw2 = make_view(&[u64::from(h), u64::from(v)], BlockLayout::f32(), "w_out")?;
    let vsh = make_view(&[u64::from(s), u64::from(h)], BlockLayout::f32(), "h_act")?;
    let vsv = make_view(&[u64::from(s), u64::from(v)], BlockLayout::f32(), "logits")?;
    let vvh = make_view(&[u64::from(v), u64::from(h)], BlockLayout::f32(), "dual")?;
    let vvv = make_view(&[u64::from(v), u64::from(v)], BlockLayout::f32(), "gram")?;

    let (b, x_id) =
        PlanBuilder::new("boep_step").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
    let (b, lbl_id) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, nw_id) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
    let (b, w1_0) = b.persistent(BlockLayout::f32(), vw1, Sharding::Replicated);
    let (b, w1_1) = b.linear(w1_0)?;
    let (b, m1_0) = b.persistent(BlockLayout::f32(), vw1, Sharding::Replicated);
    let (b, m1_1) = b.linear(m1_0)?;
    let (b, p1_id) = b.persistent(BlockLayout::f32(), vh, Sharding::Replicated);
    let (b, w2_0) = b.persistent(BlockLayout::f32(), vw2, Sharding::Replicated);
    let (b, w2_1) = b.linear(w2_0)?;
    let (b, m2_0) = b.persistent(BlockLayout::f32(), vw2, Sharding::Replicated);
    let (b, m2_1) = b.linear(m2_0)?;
    let (b, p2_id) = b.persistent(BlockLayout::f32(), vv, Sharding::Replicated);
    let (b, wh_0) = b.persistent(BlockLayout::f32(), vvv, Sharding::Replicated);
    let (b, wh_1) = b.linear(wh_0)?;
    let (b, nll_0) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, nll_1) = b.linear(nll_0)?;

    let (b, ss_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
    let (b, xn_id) = b.scratch(BlockLayout::f32(), vx, ArenaLane::Compute);
    let (b, h1_id) = b.scratch(BlockLayout::f32(), vsh, ArenaLane::Compute);
    let (b, log_id) = b.scratch(BlockLayout::f32(), vsv, ArenaLane::Compute);
    let (b, rmax_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
    let (b, lsum_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
    let (b, lse_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
    let (b, del_id) = b.scratch(BlockLayout::f32(), vsv, ArenaLane::Compute);
    let (b, cyh_id) = b.scratch(BlockLayout::f32(), vvh, ArenaLane::Compute);
    let (b, gyy_id) = b.scratch(BlockLayout::f32(), vvv, ArenaLane::Compute);
    let (b, greg_id) = b.scratch(BlockLayout::f32(), vvv, ArenaLane::Compute);
    let (b, pg_id) = b.scratch(BlockLayout::f32(), vvv, ArenaLane::Compute);
    let (b, lie_id) = b.scratch(BlockLayout::f32(), vvv, ArenaLane::Compute);
    let (b, wtmp_id) = b.scratch(BlockLayout::f32(), vvv, ArenaLane::Compute);
    let (b, what_id) = b.scratch(BlockLayout::f32(), vvh, ArenaLane::Compute);
    let (b, dh_id) = b.scratch(BlockLayout::f32(), vsh, ArenaLane::Compute);
    let (b, g2_id) = b.scratch(BlockLayout::f32(), vw2, ArenaLane::Compute);
    let (b, g1_id) = b.scratch(BlockLayout::f32(), vw1, ArenaLane::Compute);

    let inv_d = 1.0f32 / (d as f32);
    let inv_s = 1.0f32 / (s as f32);
    let plan = b
        .step(kernel_step(
            "rms_norm",
            0,
            vec![("m", s), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![x_id, nw_id],
            vec![ss_id, xn_id],
            false,
        ))
        .step(kernel_step(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", s), ("n", h), ("k", d)],
            vec![1.0],
            vec![xn_id, w1_0],
            vec![h1_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", s), ("n", v), ("k", h)],
            vec![1.0],
            vec![h1_id, w2_0],
            vec![log_id],
            true,
        ))
        .step(kernel_step(
            "lse_max",
            3,
            vec![("m", s), ("n", v)],
            Vec::new(),
            vec![log_id],
            vec![rmax_id],
            true,
        ))
        .step(kernel_step(
            "lse_row",
            4,
            vec![("m", s), ("n", v)],
            Vec::new(),
            vec![log_id, rmax_id],
            vec![lsum_id, lse_id],
            true,
        ))
        .step(kernel_step(
            "nll_loss",
            5,
            vec![("m", s), ("n", v)],
            Vec::new(),
            vec![log_id, lse_id, lbl_id],
            vec![nll_1],
            true,
        ))
        .step(kernel_step(
            "softmax_delta",
            6,
            vec![("m", s), ("n", v)],
            vec![inv_s],
            vec![log_id, lse_id, lbl_id],
            vec![del_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_tn",
            2,
            vec![("batch", 1), ("m", v), ("n", h), ("k", s)],
            vec![inv_s],
            vec![log_id, h1_id],
            vec![cyh_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_tn",
            2,
            vec![("batch", 1), ("m", v), ("n", v), ("k", s)],
            vec![inv_s],
            vec![log_id, log_id],
            vec![gyy_id],
            true,
        ))
        .step(kernel_step(
            "axpby",
            9,
            vec![("m", v), ("n", v)],
            vec![1.0, 0.0, ridge],
            vec![gyy_id, wh_0],
            vec![greg_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", v), ("n", v), ("k", v)],
            vec![1.0],
            vec![wh_0, greg_id],
            vec![pg_id],
            true,
        ))
        .step(kernel_step(
            "spd_congruence",
            7,
            vec![("n", v)],
            vec![spd_alpha],
            vec![pg_id],
            vec![lie_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", v), ("n", v), ("k", v)],
            vec![1.0],
            vec![lie_id, wh_0],
            vec![wtmp_id],
            true,
        ))
        .step(kernel_step(
            "axpby",
            9,
            vec![("m", v), ("n", v)],
            vec![1.0, 0.0, 0.0],
            vec![wtmp_id, wh_0],
            vec![wh_1],
            true,
        ))
        .step(kernel_step(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", v), ("n", h), ("k", v)],
            vec![1.0],
            vec![wh_1, cyh_id],
            vec![what_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", s), ("n", h), ("k", v)],
            vec![1.0],
            vec![del_id, what_id],
            vec![dh_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_tn",
            2,
            vec![("batch", 1), ("m", h), ("n", v), ("k", s)],
            vec![1.0],
            vec![h1_id, del_id],
            vec![g2_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_tn",
            2,
            vec![("batch", 1), ("m", d), ("n", h), ("k", s)],
            vec![1.0],
            vec![xn_id, dh_id],
            vec![g1_id],
            true,
        ))
        .step(kernel_step(
            "polya_gamma",
            8,
            vec![("m", h), ("n", v)],
            vec![1.0, beta, ridge, lr, decay],
            vec![w2_0, m2_0, g2_id, p2_id],
            vec![w2_1, m2_1],
            true,
        ))
        .step(kernel_step(
            "polya_gamma",
            8,
            vec![("m", d), ("n", h)],
            vec![1.0, beta, ridge, lr, decay],
            vec![w1_0, m1_0, g1_id, p1_id],
            vec![w1_1, m1_1],
            true,
        ))
        .compile()?;

    let def = TileSchedule::default();
    let specs = vec![
        (ops::rms_norm(), def),
        (ops::bgemm(false, false, false, gemm_sched), gemm_sched),
        (ops::bgemm(true, false, false, gemm_sched), gemm_sched),
        (ops::lse_max(), def),
        (ops::lse_row(), def),
        (ops::nll_loss(), def),
        (ops::softmax_delta(), def),
        (ops::spd_congruence(), def),
        (ops::polya_gamma(), def),
        (ops::axpby(), def),
    ];
    Ok(StepPlan {
        plan,
        specs,
        slots: StepSlots {
            x: x_id,
            labels: lbl_id,
            norm_w: nw_id,
            w_in: w1_0,
            w_out: w2_0,
            msg_in: m1_0,
            msg_out: m2_0,
            prec_in: Some(p1_id),
            prec_out: Some(p2_id),
            whitener: Some(wh_0),
            nll: nll_0,
        },
    })
}

fn append_polar(
    mut b: PlanBuilder,
    rows: u32,
    cols: u32,
    grad_id: ValId,
    w_in: ValId,
    w_out: ValId,
    mom_in: ValId,
    mom_out: ValId,
    lr: f32,
    mu: f32,
    decay: f32,
) -> Result<PlanBuilder, String> {
    let vw = make_view(
        &[u64::from(rows), u64::from(cols)],
        BlockLayout::f32(),
        "muon_w",
    )?;
    let vrr = make_view(
        &[u64::from(rows), u64::from(rows)],
        BlockLayout::f32(),
        "muon_a",
    )?;
    let v1 = make_view(&[1], BlockLayout::f32(), "muon_ssq")?;
    let (nb, upd_id) = b.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
    let (nb, ssq_id) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
    let (nb, mut cur_x) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
    b = nb
        .step(kernel_step(
            "muon_mom",
            8,
            vec![("m", rows), ("n", cols)],
            vec![mu],
            vec![grad_id, mom_in],
            vec![mom_out, upd_id],
            true,
        ))
        .step(kernel_step(
            "muon_norm",
            9,
            vec![("n", rows.saturating_mul(cols))],
            vec![MEQ_FLOOR],
            vec![upd_id],
            vec![ssq_id, cur_x],
            true,
        ));
    for poly in POLAR {
        let (nb, a_id) = b.scratch(BlockLayout::f32(), vrr, ArenaLane::Compute);
        let (nb, a2_id) = nb.scratch(BlockLayout::f32(), vrr, ArenaLane::Compute);
        let (nb, b_id) = nb.scratch(BlockLayout::f32(), vrr, ArenaLane::Compute);
        let (nb, nx_id) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
        b = nb
            .step(kernel_step(
                "bgemm_nt",
                3,
                vec![("batch", 1), ("m", rows), ("n", rows), ("k", cols)],
                vec![1.0],
                vec![cur_x, cur_x],
                vec![a_id],
                true,
            ))
            .step(kernel_step(
                "bgemm_nn",
                1,
                vec![("batch", 1), ("m", rows), ("n", rows), ("k", rows)],
                vec![1.0],
                vec![a_id, a_id],
                vec![a2_id],
                true,
            ))
            .step(kernel_step(
                "axpby",
                10,
                vec![("m", rows), ("n", rows)],
                vec![poly.b, poly.c, poly.a],
                vec![a_id, a2_id],
                vec![b_id],
                true,
            ))
            .step(kernel_step(
                "bgemm_nn",
                1,
                vec![("batch", 1), ("m", rows), ("n", cols), ("k", rows)],
                vec![1.0],
                vec![b_id, cur_x],
                vec![nx_id],
                true,
            ));
        cur_x = nx_id;
    }
    Ok(b.step(kernel_step(
        "axpby",
        10,
        vec![("m", rows), ("n", cols)],
        vec![1.0 - lr * decay, -lr, 0.0],
        vec![w_in, cur_x],
        vec![w_out],
        true,
    )))
}

/// Lower a full Polar-Express Muon training step (`semantics::muon::POLAR`,
/// Amsel et al. arXiv:2505.16932v2) into ONE pure SSA [`CompiledPlan`]
/// executable identically on `Cpu`, `Metal`, and `Cuda`.
pub fn lower_muon(
    shape: StepShape,
    lr: f32,
    mu: f32,
    decay: f32,
    gemm_sched: TileSchedule,
) -> Result<StepPlan, String> {
    if shape.seq == 0 || shape.dim == 0 || shape.hidden == 0 || shape.vocab == 0 {
        return Err(format!("lower_muon requires positive dims, got {shape:?}"));
    }
    let (s, d, h, v) = (shape.seq, shape.dim, shape.hidden, shape.vocab);
    let vx = make_view(&[u64::from(s), u64::from(d)], BlockLayout::f32(), "x")?;
    let vs = make_view(&[u64::from(s)], BlockLayout::f32(), "seq")?;
    let vd = make_view(&[u64::from(d)], BlockLayout::f32(), "dim")?;
    let vw1 = make_view(&[u64::from(d), u64::from(h)], BlockLayout::f32(), "w_in")?;
    let vw2 = make_view(&[u64::from(h), u64::from(v)], BlockLayout::f32(), "w_out")?;
    let vsh = make_view(&[u64::from(s), u64::from(h)], BlockLayout::f32(), "h_act")?;
    let vsv = make_view(&[u64::from(s), u64::from(v)], BlockLayout::f32(), "logits")?;

    let (b, x_id) =
        PlanBuilder::new("muon_step").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
    let (b, lbl_id) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, nw_id) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
    let (b, w1_0) = b.persistent(BlockLayout::f32(), vw1, Sharding::Replicated);
    let (b, w1_1) = b.linear(w1_0)?;
    let (b, m1_0) = b.persistent(BlockLayout::f32(), vw1, Sharding::Replicated);
    let (b, m1_1) = b.linear(m1_0)?;
    let (b, w2_0) = b.persistent(BlockLayout::f32(), vw2, Sharding::Replicated);
    let (b, w2_1) = b.linear(w2_0)?;
    let (b, m2_0) = b.persistent(BlockLayout::f32(), vw2, Sharding::Replicated);
    let (b, m2_1) = b.linear(m2_0)?;
    let (b, nll_0) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, nll_1) = b.linear(nll_0)?;

    let (b, ss_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
    let (b, xn_id) = b.scratch(BlockLayout::f32(), vx, ArenaLane::Compute);
    let (b, h1_id) = b.scratch(BlockLayout::f32(), vsh, ArenaLane::Compute);
    let (b, log_id) = b.scratch(BlockLayout::f32(), vsv, ArenaLane::Compute);
    let (b, rmax_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
    let (b, lsum_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
    let (b, lse_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
    let (b, del_id) = b.scratch(BlockLayout::f32(), vsv, ArenaLane::Compute);
    let (b, dh_id) = b.scratch(BlockLayout::f32(), vsh, ArenaLane::Compute);
    let (b, g2_id) = b.scratch(BlockLayout::f32(), vw2, ArenaLane::Compute);
    let (b, g1_id) = b.scratch(BlockLayout::f32(), vw1, ArenaLane::Compute);

    let inv_d = 1.0f32 / (d as f32);
    let inv_s = 1.0f32 / (s as f32);
    let b = b
        .step(kernel_step(
            "rms_norm",
            0,
            vec![("m", s), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![x_id, nw_id],
            vec![ss_id, xn_id],
            false,
        ))
        .step(kernel_step(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", s), ("n", h), ("k", d)],
            vec![1.0],
            vec![xn_id, w1_0],
            vec![h1_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", s), ("n", v), ("k", h)],
            vec![1.0],
            vec![h1_id, w2_0],
            vec![log_id],
            true,
        ))
        .step(kernel_step(
            "lse_max",
            4,
            vec![("m", s), ("n", v)],
            Vec::new(),
            vec![log_id],
            vec![rmax_id],
            true,
        ))
        .step(kernel_step(
            "lse_row",
            5,
            vec![("m", s), ("n", v)],
            Vec::new(),
            vec![log_id, rmax_id],
            vec![lsum_id, lse_id],
            true,
        ))
        .step(kernel_step(
            "nll_loss",
            6,
            vec![("m", s), ("n", v)],
            Vec::new(),
            vec![log_id, lse_id, lbl_id],
            vec![nll_1],
            true,
        ))
        .step(kernel_step(
            "softmax_delta",
            7,
            vec![("m", s), ("n", v)],
            vec![inv_s],
            vec![log_id, lse_id, lbl_id],
            vec![del_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_nt",
            3,
            vec![("batch", 1), ("m", s), ("n", h), ("k", v)],
            vec![1.0],
            vec![del_id, w2_0],
            vec![dh_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_tn",
            2,
            vec![("batch", 1), ("m", h), ("n", v), ("k", s)],
            vec![1.0],
            vec![h1_id, del_id],
            vec![g2_id],
            true,
        ))
        .step(kernel_step(
            "bgemm_tn",
            2,
            vec![("batch", 1), ("m", d), ("n", h), ("k", s)],
            vec![1.0],
            vec![xn_id, dh_id],
            vec![g1_id],
            true,
        ));
    let b = append_polar(b, h, v, g2_id, w2_0, w2_1, m2_0, m2_1, lr, mu, decay)?;
    let b = append_polar(b, d, h, g1_id, w1_0, w1_1, m1_0, m1_1, lr, mu, decay)?;
    let plan = b.compile()?;

    let def = TileSchedule::default();
    let specs = vec![
        (ops::rms_norm(), def),
        (ops::bgemm(false, false, false, gemm_sched), gemm_sched),
        (ops::bgemm(true, false, false, gemm_sched), gemm_sched),
        (ops::bgemm(false, true, false, gemm_sched), gemm_sched),
        (ops::lse_max(), def),
        (ops::lse_row(), def),
        (ops::nll_loss(), def),
        (ops::softmax_delta(), def),
        (ops::muon_mom(), def),
        (ops::muon_norm(), def),
        (ops::axpby(), def),
    ];
    Ok(StepPlan {
        plan,
        specs,
        slots: StepSlots {
            x: x_id,
            labels: lbl_id,
            norm_w: nw_id,
            w_in: w1_0,
            w_out: w2_0,
            msg_in: m1_0,
            msg_out: m2_0,
            prec_in: None,
            prec_out: None,
            whitener: None,
            nll: nll_0,
        },
    })
}
