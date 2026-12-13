//! Model chunk lowering (`lower_model`, `head_cols`, `HeadSlots`, `Lowered`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use baux_ir::plan::{CompiledPlan, PlanBuilder, PlanStep, Sharding, ValId};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
use baux_semantics::bayes_op::model::{GraphSpec, HeadKind, ModelConfig};

pub(super) const RMS_EPS: f32 = 1.0e-5;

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

const fn elem_bytes(layout: BlockLayout) -> u64 {
    let bytes = layout.elem_bits.div_ceil(8);
    if bytes == 0 { 1 } else { bytes as u64 }
}

pub(super) fn make_view(
    dims: &[u64],
    layout: BlockLayout,
    label: &str,
) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(dims, elem_bytes(layout))
        .ok_or_else(|| format!("invalid contiguous view for {label}: dims={dims:?}"))
}

fn check_pos(targets: u32, param: f32, name: &str, field: &str) -> Result<(u32, bool), String> {
    if targets == 0 || !param.is_finite() || param <= 0.0 {
        return Err(format!(
            "invalid {name} head: targets={targets} {field}={param}"
        ));
    }
    Ok((targets, true))
}

fn discrete_cols(head: HeadKind) -> Result<(u32, bool), String> {
    match head {
        HeadKind::SampledSoftmax { vocab, shortlist } if vocab > 0 && shortlist > 0 => {
            Ok((shortlist.min(8192), false))
        }
        HeadKind::SampledSoftmax { vocab, shortlist } => Err(format!(
            "invalid SampledSoftmax head: vocab={vocab} shortlist={shortlist}"
        )),
        HeadKind::ExactSoftmax { vocab } if vocab > 0 => Ok((vocab.min(8192), false)),
        HeadKind::ExactSoftmax { .. } => Err(String::from("invalid ExactSoftmax head: vocab=0")),
        HeadKind::GumbelSoftmax { vocab, k } if vocab > 0 && k > 0 => Ok((vocab.min(8192), false)),
        HeadKind::GumbelSoftmax { vocab, k } => {
            Err(format!("invalid GumbelSoftmax head: vocab={vocab} k={k}"))
        }
        _ => unreachable!(),
    }
}

pub fn head_cols(head: HeadKind) -> Result<(u32, bool), String> {
    match head {
        HeadKind::GaussianNll { targets, var_floor } => {
            check_pos(targets, var_floor, "GaussianNll", "var_floor")
        }
        HeadKind::PinballQuantile { targets, quantiles } if targets > 0 && quantiles > 0 => {
            let cols = targets
                .checked_mul(quantiles)
                .ok_or_else(|| String::from("PinballQuantile output columns overflow"))?;
            Ok((cols, true))
        }
        HeadKind::PinballQuantile { targets, quantiles } => Err(format!(
            "invalid PinballQuantile head: targets={targets} quantiles={quantiles}"
        )),
        HeadKind::Huber { targets, delta } => check_pos(targets, delta, "Huber", "delta"),
        HeadKind::CrpsGauss {
            targets,
            sigma_floor,
        } => check_pos(targets, sigma_floor, "CrpsGauss", "sigma_floor"),
        other => discrete_cols(other),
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

struct ModelDims {
    pred_cols: u32,
    is_cont: bool,
    two_param: bool,
    qkv_cols: u32,
    routed_rows: u32,
    ffn_gu: u32,
    pisa_nodes: u64,
    kv_slots: u64,
    block_size: u32,
    sel_leaf: u32,
    q_blocks: u32,
}

fn model_dims(cfg: &ModelConfig) -> Result<ModelDims, String> {
    let (pred_cols, is_cont) = head_cols(cfg.head)?;
    let two_param = matches!(
        cfg.head,
        HeadKind::GaussianNll { .. } | HeadKind::CrpsGauss { .. }
    );
    let qkv_heads = cfg
        .kv_heads
        .checked_mul(2)
        .and_then(|v| cfg.q_heads.checked_add(v))
        .ok_or_else(|| String::from("qkv head count overflow"))?;
    let qkv_cols = qkv_heads
        .checked_mul(cfg.head_dim)
        .ok_or_else(|| String::from("qkv_cols overflow"))?;
    let routed_rows = cfg
        .chunk_rows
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
    Ok(ModelDims {
        pred_cols,
        is_cont,
        two_param,
        qkv_cols,
        routed_rows,
        ffn_gu,
        pisa_nodes,
        kv_slots,
        block_size: tree.block_size,
        sel_leaf: tree.sel_leaf,
        q_blocks: cfg.chunk_rows.div_ceil(tree.block_size.max(1)),
    })
}

struct PersistSlots {
    kv0: ValId,
    kv1: ValId,
    pisa0: ValId,
    pisa1: ValId,
    weights: ValId,
    dkv: Option<(ValId, ValId)>,
}

struct ChunkSlots {
    persist: PersistSlots,
    rms_ss: ValId,
    x_norm: ValId,
    qkv: ValId,
    attn_out: ValId,
    routed_gu: ValId,
    routed_pull: ValId,
    head: HeadSlots,
}

fn alloc_persist(
    cfg: &ModelConfig,
    kv_layout: BlockLayout,
    dm: &ModelDims,
) -> Result<(PlanBuilder, PersistSlots), String> {
    let kv_dims = [
        dm.kv_slots,
        u64::from(cfg.context),
        u64::from(cfg.kv_heads),
        u64::from(cfg.head_dim),
    ];
    let kv_view = make_view(&kv_dims, kv_layout, "kv_cache")?;
    let pisa_view = make_view(
        &[
            u64::from(cfg.kv_anchors),
            dm.pisa_nodes,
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
    let (b, dkv) = if cfg.num_chunks() > 1 {
        let dv = make_view(&kv_dims, BlockLayout::f16(), "dkv_accum")?;
        let (b, dkv0) = b.persistent(BlockLayout::f16(), dv, Sharding::Replicated);
        let (b, dkv1) = b.linear(dkv0)?;
        (b, Some((dkv0, dkv1)))
    } else {
        (b, None)
    };
    Ok((
        b,
        PersistSlots {
            kv0,
            kv1,
            pisa0,
            pisa1,
            weights,
            dkv,
        },
    ))
}

fn alloc_scratch(
    b: PlanBuilder,
    cfg: &ModelConfig,
    dm: &ModelDims,
    persist: PersistSlots,
) -> Result<(PlanBuilder, ChunkSlots), String> {
    let (t, d) = (u64::from(cfg.chunk_rows), u64::from(cfg.d_model));
    let v_ss = make_view(&[t], BlockLayout::f32(), "rms_ss")?;
    let v_x = make_view(&[t, d], BlockLayout::f32(), "x_norm")?;
    let v_qkv = make_view(&[t, u64::from(dm.qkv_cols)], BlockLayout::f16(), "qkv")?;
    let v_attn = make_view(&[t, d], BlockLayout::f16(), "attn_out")?;
    let v_gu = make_view(
        &[u64::from(dm.routed_rows), u64::from(dm.ffn_gu)],
        BlockLayout::f16(),
        "routed_gu",
    )?;
    let v_pull = make_view(
        &[u64::from(dm.routed_rows), u64::from(cfg.ffn_width)],
        BlockLayout::f32(),
        "routed_pull",
    )?;
    let (b, rms_ss) = b.scratch(BlockLayout::f32(), v_ss, ArenaLane::Compute);
    let (b, x_norm) = b.scratch(BlockLayout::f32(), v_x, ArenaLane::Compute);
    let (b, qkv) = b.scratch(BlockLayout::f16(), v_qkv, ArenaLane::Compute);
    let (b, attn_out) = b.scratch(BlockLayout::f16(), v_attn, ArenaLane::Compute);
    let (b, routed_gu) = b.scratch(BlockLayout::f16(), v_gu, ArenaLane::Compute);
    let (b, routed_pull) = b.scratch(BlockLayout::f32(), v_pull, ArenaLane::Compute);
    let (b, head) = alloc_head(b, dm, v_ss, v_x, t)?;
    Ok((
        b,
        ChunkSlots {
            persist,
            rms_ss,
            x_norm,
            qkv,
            attn_out,
            routed_gu,
            routed_pull,
            head,
        },
    ))
}

fn alloc_head(
    b: PlanBuilder,
    dm: &ModelDims,
    v_ss: ViewSpec,
    v_x: ViewSpec,
    t: u64,
) -> Result<(PlanBuilder, HeadSlots), String> {
    let pred_lay = if dm.is_cont {
        BlockLayout::f32()
    } else {
        BlockLayout::f16()
    };
    let v_pred = make_view(&[t, u64::from(dm.pred_cols)], pred_lay, "head_pred")?;
    let v_out = if dm.is_cont {
        make_view(
            &[t, u64::from(dm.pred_cols)],
            BlockLayout::f32(),
            "head_out",
        )?
    } else {
        make_view(&[t], BlockLayout::f32(), "head_out")?
    };
    let (b, ss) = b.scratch(BlockLayout::f32(), v_ss, ArenaLane::Compute);
    let (b, x) = b.scratch(BlockLayout::f32(), v_x, ArenaLane::Compute);
    let (b, pred) = b.scratch(pred_lay, v_pred, ArenaLane::Compute);
    let (b, aux) = if dm.two_param {
        let (b, a) = b.scratch(BlockLayout::f32(), v_pred, ArenaLane::Compute);
        (b, Some(a))
    } else {
        (b, None)
    };
    let (b, out) = b.scratch(BlockLayout::f32(), v_out, ArenaLane::Compute);
    Ok((
        b,
        HeadSlots {
            ss,
            x,
            pred,
            aux,
            out,
        },
    ))
}

fn attn_dims(cfg: &ModelConfig, dm: &ModelDims) -> Vec<(&'static str, u32)> {
    vec![
        ("heads", cfg.q_heads),
        ("kv_heads", cfg.kv_heads),
        ("seq_q", cfg.chunk_rows),
        ("seq_kv", cfg.context),
        ("head_dim", cfg.head_dim),
        ("block_size", dm.block_size),
        ("sel_k", dm.sel_leaf),
        ("q_blocks", dm.q_blocks),
    ]
}

fn emit_trunk(b: PlanBuilder, cfg: &ModelConfig, dm: &ModelDims, sl: &ChunkSlots) -> PlanBuilder {
    let (t, d) = (cfg.chunk_rows, cfg.d_model);
    let inv_d = 1.0f32 / (d as f32);
    let scale = cfg.yarn.logit_scale(cfg.head_dim) as f32;
    let experts = cfg.experts.max(1);
    let p = &sl.persist;
    let mut pull_reads = vec![sl.routed_gu, p.kv1, p.pisa1];
    let mut pull_writes = vec![sl.routed_pull];
    if let Some((dkv0, dkv1)) = p.dkv {
        pull_reads.push(dkv0);
        pull_writes.push(dkv1);
    }
    b.step(PlanStep::kernel(
        "rms_norm",
        0,
        vec![("m", t), ("n", d)],
        vec![inv_d, RMS_EPS],
        vec![p.weights],
        vec![sl.rms_ss, sl.x_norm],
        false,
    ))
    .step(PlanStep::kernel(
        "gemm_epilogue",
        1,
        vec![("batch", 1), ("m", t), ("n", dm.qkv_cols), ("k", d)],
        vec![1.0],
        vec![sl.x_norm, p.weights, p.kv0, p.pisa0],
        vec![sl.qkv, p.kv1, p.pisa1],
        true,
    ))
    .step(PlanStep::kernel(
        "sparse_attn",
        2,
        attn_dims(cfg, dm),
        vec![scale],
        vec![sl.qkv, p.kv1, p.pisa1],
        vec![sl.attn_out],
        true,
    ))
    .step(PlanStep::kernel(
        "ragged_gemm",
        3,
        vec![
            ("experts", experts),
            ("experts_p1", experts.saturating_add(1)),
            ("rows", t),
            ("tokens", dm.routed_rows),
            ("n", dm.ffn_gu),
            ("k", d),
        ],
        vec![1.0],
        vec![sl.attn_out, p.weights],
        vec![sl.routed_gu],
        true,
    ))
    .step(PlanStep::kernel(
        "sparse_pull",
        4,
        attn_dims(cfg, dm),
        vec![scale],
        pull_reads,
        pull_writes,
        true,
    ))
}

fn emit_head(b: PlanBuilder, cfg: &ModelConfig, dm: &ModelDims, sl: &ChunkSlots) -> PlanBuilder {
    let (t, d) = (cfg.chunk_rows, cfg.d_model);
    let inv_d = 1.0f32 / (d as f32);
    let mut proj_writes = vec![sl.head.pred];
    let mut head_reads = vec![sl.head.pred];
    if let Some(aux) = sl.head.aux {
        proj_writes.push(aux);
        head_reads.push(aux);
    }
    let (head_name, head_scalars) = head_op(cfg.head);
    let proj_cols = if dm.two_param {
        dm.pred_cols.saturating_mul(2)
    } else {
        dm.pred_cols
    };
    b.step(PlanStep::kernel(
        "rms_norm",
        5,
        vec![("m", t), ("n", d)],
        vec![inv_d, RMS_EPS],
        vec![sl.routed_pull, sl.persist.weights],
        vec![sl.head.ss, sl.head.x],
        true,
    ))
    .step(PlanStep::kernel(
        "bgemm_nn",
        6,
        vec![("batch", 1), ("m", t), ("n", proj_cols), ("k", d)],
        vec![1.0],
        vec![sl.head.x, sl.persist.weights],
        proj_writes,
        true,
    ))
    .step(PlanStep::kernel(
        head_name,
        7,
        vec![("m", t), ("n", dm.pred_cols)],
        head_scalars,
        head_reads,
        vec![sl.head.out],
        true,
    ))
}

/// Lower any shape-polymorphic [`ModelConfig`] (`4K` to `1M` context, arbitrary
/// width/depth/GQA/MoE/head) into a verified pure-functional [`Lowered`] plan
/// with linear KV/PISA/dKV updates and a single static TLSF scratch arena.
pub fn lower_model(cfg: &ModelConfig, kv_layout: BlockLayout) -> Result<Lowered, String> {
    check_cfg(cfg)?;
    let dm = model_dims(cfg)?;
    let (b, persist) = alloc_persist(cfg, kv_layout, &dm)?;
    let (b, slots) = alloc_scratch(b, cfg, &dm, persist)?;
    let b = emit_trunk(b, cfg, &dm, &slots);
    let b = emit_head(b, cfg, &dm, &slots);
    let plan = b.compile()?;
    Ok(Lowered {
        plan,
        slots: slots.head,
    })
}
