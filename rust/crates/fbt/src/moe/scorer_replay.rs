use super::scorer::*;
use super::*;
use metal::MTLDispatchType;
use std::cell::RefCell;

#[allow(clippy::too_many_arguments)]
pub(crate) fn replay_site(
    command: &CommandBufferRef,
    pipelines: &Pipelines,
    tensorops: &TensorOpsPipelines,
    pisa: &Pisa,
    buffers: &Buffers,
    weights: CandidateRow<'_>,
    rows: u32,
    target: ReplaySite,
) -> Result<(), String> {
    if rows == 0 || rows > buffers.rows || !rows.is_multiple_of(128) {
        return Err("invalid training replay extent".into());
    }
    buffers.fine_grained.reset_routes(command);
    let scorer = Scorer {
        command,
        encoder: RefCell::new(Some(
            command.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial),
        )),
        pipelines,
        tensorops,
        pisa1: pisa,
        buffers,
        weights,
        row_start: 0,
        rows,
        active_rows: std::cell::Cell::new(rows),
        cache: None,
        dirty: false,
        trace: None,
        feedback: crate::config::FeedbackTransition::Identity,
        diffusion: None,
        cache_only: false,
    };
    let result = scorer.encode_to(target);
    if let Some(encoder) = scorer.encoder.borrow_mut().take() {
        encoder.end_encoding();
    }
    result
}

#[cfg(test)]
pub(crate) struct ForwardActivations {
    pub(crate) x_qkv: Vec<Buffer>,
    pub(crate) y_qkv: Vec<Buffer>,
    pub(crate) pisa_blocks: Vec<Buffer>,
    pub(crate) x_out: Vec<Buffer>,
    pub(crate) y_proj: Vec<Buffer>,
    pub(crate) x_moe: Vec<Buffer>,
    pub(crate) x_sdown: Vec<Buffer>,
    pub(crate) y_sdown: Vec<Buffer>,
    pub(crate) s_pre_gu: Vec<Buffer>,
    pub(crate) r_pre_gu: Vec<Buffer>,
    pub(crate) r_act: Vec<Buffer>,
    pub(crate) r_out: Vec<Buffer>,
    pub(crate) r_off: Vec<Buffer>,
    pub(crate) r_load: Vec<Buffer>,
    pub(crate) r_tok: Vec<Buffer>,
    pub(crate) r_wt: Vec<Buffer>,
    pub(crate) r_rows: Vec<Buffer>,
    pub(crate) r_exp: Vec<Buffer>,
    pub(crate) r_rwt: Vec<Buffer>,
    pub(crate) x_ro: Buffer,
}

#[cfg(test)]
impl ForwardActivations {
    pub(crate) fn new(runtime: &Runtime, visits: usize, rows: u32) -> Self {
        let rw = rows as usize * WIDTH as usize;
        let rq = rows as usize * QKV_WIDTH as usize;
        let rb = rows as usize * PISA_SELECTED as usize;
        let rs = rows as usize * routing::SHARED_WIDTH as usize;
        let assign = rows as usize * routing::ROUTED_TOPK as usize;
        let ra = assign * routing::ACTIVATION_STRIDE as usize;
        let ro = assign * WIDTH as usize;
        let re = routing::ROUTED_EXPERTS as usize;
        Self {
            x_qkv: (0..visits)
                .map(|_| runtime.private_buf::<u16>(rw))
                .collect(),
            y_qkv: (0..visits)
                .map(|_| runtime.private_buf::<u16>(rq))
                .collect(),
            pisa_blocks: (0..visits)
                .map(|_| runtime.private_buf::<u32>(rb))
                .collect(),
            x_out: (0..visits)
                .map(|_| runtime.private_buf::<u16>(rw))
                .collect(),
            y_proj: (0..visits)
                .map(|_| runtime.private_buf::<u16>(rw))
                .collect(),
            x_moe: (0..visits)
                .map(|_| runtime.private_buf::<u16>(rw))
                .collect(),
            x_sdown: (0..visits)
                .map(|_| runtime.private_buf::<u16>(rs))
                .collect(),
            y_sdown: (0..visits)
                .map(|_| runtime.private_buf::<u16>(rw))
                .collect(),
            s_pre_gu: (0..visits)
                .map(|_| runtime.private_buf::<u16>(rows as usize * routing::MOE_GATEUP as usize))
                .collect(),
            r_pre_gu: (0..visits)
                .map(|_| runtime.private_buf::<u16>(assign * routing::MOE_GATEUP as usize))
                .collect(),
            r_act: (0..visits)
                .map(|_| runtime.private_buf::<u16>(ra))
                .collect(),
            r_out: (0..visits)
                .map(|_| runtime.private_buf::<u16>(ro))
                .collect(),
            r_off: (0..visits)
                .map(|_| runtime.private_buf::<u32>(re))
                .collect(),
            r_load: (0..visits).map(|_| runtime.buffer::<u32>(re)).collect(),
            r_tok: (0..visits)
                .map(|_| runtime.private_buf::<u32>(assign))
                .collect(),
            r_wt: (0..visits)
                .map(|_| runtime.private_buf::<u16>(assign))
                .collect(),
            r_rows: (0..visits)
                .map(|_| runtime.private_buf::<u32>(assign))
                .collect(),
            r_exp: (0..visits)
                .map(|_| runtime.private_buf::<u32>(assign))
                .collect(),
            r_rwt: (0..visits)
                .map(|_| runtime.private_buf::<u16>(assign))
                .collect(),
            x_ro: runtime.private_buf::<u16>(rw),
        }
    }
}

/// Pure forward-only pass that captures each visit's layer input activations
/// and PISA selected block support for zero-derivative per-token lifting.
/// Supports both single-chunk (`T <= 4096`) and compact-KV multi-chunk
/// streaming up to `1,048,576` tokens (`cache = Some(...)`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_forward(
    command: &CommandBufferRef,
    pipelines: &Pipelines,
    tensorops: &TensorOpsPipelines,
    pisa: &Pisa,
    buffers: &Buffers,
    weights: CandidateRow<'_>,
    row_start: u32,
    rows: u32,
    cache: Option<&[crate::moe::decode::Cache]>,
    out: &ForwardActivations,
) -> Result<(), String> {
    if rows == 0
        || rows > buffers.rows
        || rows % 128 != 0
        || row_start
            .checked_add(rows)
            .is_none_or(|end| end > pisa.context())
    {
        return Err("invalid capture_forward extent".into());
    }
    buffers.fine_grained.reset_routes(command);
    let scorer = Scorer {
        command,
        encoder: RefCell::new(Some(
            command.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent),
        )),
        pipelines,
        tensorops,
        pisa1: pisa,
        buffers,
        weights,
        row_start,
        rows,
        active_rows: std::cell::Cell::new(rows),
        cache,
        dirty: cache.is_some(),
        trace: None,
        feedback: crate::config::FeedbackTransition::Identity,
        diffusion: None,
        cache_only: false,
    };
    let copy_u4 = Runtime::shared()?.precise(
        include_str!("../moe.metal"),
        "grouped MoE layer probe",
        "fbt_copy_u4",
    )?;
    let blit_batch = |copies: &[(&BufferRef, &BufferRef, u64)]| {
        let enc = scorer.active_encoder();
        crate::apple_gpu::barrier_buffers(enc);
        enc.set_compute_pipeline_state(&copy_u4);
        for &(src, dst, bytes) in copies {
            let count4 = (bytes / 16) as u32;
            enc.set_buffer(0, Some(src), 0);
            enc.set_buffer(1, Some(dst), 0);
            enc.set_bytes(2, 4, std::ptr::from_ref(&count4).cast());
            enc.dispatch_thread_groups(
                metal::MTLSize {
                    width: u64::from(count4).div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                metal::MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }
        crate::apple_gpu::barrier_buffers(enc);
    };
    let rw_bytes = u64::from(rows) * u64::from(WIDTH) * 2;
    let rq_bytes = u64::from(rows) * u64::from(QKV_WIDTH) * 2;
    let rb_bytes = u64::from(rows) * u64::from(PISA_SELECTED) * 4;
    let rs_bytes = u64::from(rows) * u64::from(routing::SHARED_WIDTH) * 2;
    let assign = u64::from(rows) * u64::from(routing::ROUTED_TOPK);
    let ra_bytes = assign * u64::from(routing::ACTIVATION_STRIDE) * 2;
    let ro_bytes = assign * u64::from(WIDTH) * 2;
    let re_bytes = u64::from(routing::ROUTED_EXPERTS) * 4;
    let rt_bytes = assign * 4;
    let rwt_bytes = assign * 2;
    let result = (|| -> Result<(), String> {
        scorer.prepare_gateup()?;
        scorer.start_stage("embed")?;
        scorer.embed()?;
        let steps = weights.architecture.layer_steps();
        for (vi, step) in steps.iter().enumerate() {
            scorer.mhc_attention(step.layer, step.execution)?;
            blit_batch(&[
                (&buffers.normalized, &out.x_qkv[vi], rw_bytes),
                (scorer.qkv(step.execution), &out.y_qkv[vi], rq_bytes),
                (&pisa.blocks, &out.pisa_blocks[vi], rb_bytes),
                (pisa.output(), &out.x_out[vi], rw_bytes),
            ]);
            scorer.mhc_cap(step.layer, &out.r_pre_gu[vi], &out.s_pre_gu[vi])?;
            blit_batch(&[
                (&buffers.normalized, &out.x_moe[vi], rw_bytes),
                (
                    &buffers.fine_grained.shared_activation,
                    &out.x_sdown[vi],
                    rs_bytes,
                ),
                (
                    &buffers.fine_grained.routed_activation,
                    &out.r_act[vi],
                    ra_bytes,
                ),
                (
                    &buffers.fine_grained.routed_output,
                    &out.r_out[vi],
                    ro_bytes,
                ),
                (
                    &buffers.fine_grained.expert_offsets,
                    &out.r_off[vi],
                    re_bytes,
                ),
                (
                    &buffers.fine_grained.expert_loads,
                    &out.r_load[vi],
                    re_bytes,
                ),
                (
                    &buffers.fine_grained.packed_tokens,
                    &out.r_tok[vi],
                    rt_bytes,
                ),
                (
                    &buffers.fine_grained.packed_weights,
                    &out.r_wt[vi],
                    rwt_bytes,
                ),
                (&buffers.fine_grained.packed_rows, &out.r_rows[vi], rt_bytes),
                (
                    &buffers.fine_grained.route_experts,
                    &out.r_exp[vi],
                    rt_bytes,
                ),
                (
                    &buffers.fine_grained.route_weights,
                    &out.r_rwt[vi],
                    rwt_bytes,
                ),
            ]);
        }
        scorer.start_stage("mhc_readout")?;
        let normalized = scorer.activations(&buffers.normalized);
        scorer
            .hyper()
            .finalize(scorer.active_encoder(), normalized.out());
        blit_batch(&[(&buffers.normalized, &out.x_ro, rw_bytes)]);
        Ok(())
    })();
    if let Some(encoder) = scorer.encoder.borrow_mut().take() {
        encoder.end_encoding();
    }
    result
}
