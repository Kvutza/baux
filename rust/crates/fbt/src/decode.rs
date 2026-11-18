//! Resident incremental PISA/MoE generation. One cache per physical
//! layer/visit. Each rollout starts at position zero under one immutable
//! candidate row.
use super::*;
use crate::config::{FeedbackTransition, GenerationConfig, GenerationTask};
use deser::Serialize;
use metal::ComputeCommandEncoderRef;

const PADDED_EXPERTS: u32 = 64;
const DECODE_WINDOW: u32 = 32;

#[path = "decode/mhc.rs"]
mod mhc;
#[cfg(test)]
#[path = "decode/tests.rs"]
mod tests;

pub(super) struct Cache {
    pub(super) qkv: Buffer,
    pub(super) pyramid: Buffer,
    pub(super) kv: Option<Buffer>,
}

impl Cache {
    #[inline(always)]
    pub(super) fn tree_kv(&self) -> crate::nn::attention::TreeKvCache<'_> {
        crate::nn::attention::TreeKvCache::new(&self.qkv, &self.pyramid)
    }
}

impl<'a> From<&'a Cache> for crate::nn::attention::TreeKvCache<'a> {
    #[inline(always)]
    fn from(cache: &'a Cache) -> Self {
        Self::new(&cache.qkv, &cache.pyramid)
    }
}

struct DecodeKernels {
    gemv: ComputePipelineState,
    gemv_vector: ComputePipelineState,
    pad_router: ComputePipelineState,
    embed: ComputePipelineState,
    leaf: ComputePipelineState,
    attention: ComputePipelineState,
    rms: ComputePipelineState,
    residual: ComputePipelineState,
    route: ComputePipelineState,
    activation: ComputePipelineState,
    combine_residual: ComputePipelineState,
    combine_branch: ComputePipelineState,
    feedback: ComputePipelineState,
    mhc_replicate: ComputePipelineState,
    mhc_predict: ComputePipelineState,
    mhc_mix_rms: ComputePipelineState,
    mhc_update: ComputePipelineState,
    mhc_mean_rms: ComputePipelineState,
    rope: ComputePipelineState,
    sample: ComputePipelineState,
    logprob: ComputePipelineState,
}

pub(crate) struct Decoder {
    context: u32,
    kernels: DecodeKernels,
    cache: Vec<Cache>,
    state: Buffer,
    pub(crate) normalized: Buffer,
    attention: Buffer,
    projected: Buffer,
    residual: Buffer,
    pub(crate) logits: Buffer,
    route_scores: Buffer,
    router: Buffer,
    experts: Buffer,
    route_weights: Buffer,
    margin: Buffer,
    gate: Buffer,
    activation: Buffer,
    down: Buffer,
    feedback_state: Buffer,
    feedback_gate: Buffer,
    mhc_streams: [Buffer; 2],
    mhc_coefficients: Buffer,
    unit_norm: Buffer,
    blocks: Buffer,
    pub(crate) tokens: Buffer,
    lp_buf: Buffer,
    top_buf: Buffer,
    top_lp_buf: Buffer,
    invalid: Buffer,
    rope: Buffer,
}

#[derive(Clone, Debug)]
pub(super) struct TokenScores {
    pub logprobs: Vec<f32>,
    pub top_ids: Vec<u32>,
    pub top_logprobs: Vec<f32>,
}

#[derive(Clone, Serialize)]
pub(super) struct RouteSample {
    /// Routed experts used by any MoE site in one GPU submission.
    pub active_experts: usize,
    /// Top-k row assignments in that same final layer.
    pub routed_rows: usize,
    /// Physical expert tiles dispatched for that same final layer.
    pub routed_tiles: usize,
    /// Exact routed-expert support across every MoE site in this submission.
    pub expert_mask: [u64; routing::ROUTE_WORDS],
}

pub(super) fn route_union(rollouts: &[Rollout]) -> [u64; routing::ROUTE_WORDS] {
    let mut union = [0; routing::ROUTE_WORDS];
    for sample in rollouts.iter().flat_map(|rollout| &rollout.route_samples) {
        for (word, mask) in union.iter_mut().zip(sample.expert_mask) {
            *word |= mask;
        }
    }
    union
}

/// Localized target-loss and realized token outcomes from one free-running
/// trajectory. These values reuse losses produced by verification; collecting
/// them does not execute another model forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(super) struct TargetQuality {
    /// Number of reference continuation tokens scored under their true causal
    /// prefixes. This is the complete episode output, not generated-prefix
    /// overlap after the model diverges.
    pub scored_tokens: usize,
    /// Sum of per-token negative log likelihoods, expressed in bits. This is
    /// the ideal lossless codelength assigned to the episode continuation.
    pub codelength_bits: f64,
    /// Episode codelength normalized by the number of scored tokens.
    pub bits_per_token: f32,
    pub mean_nll: f32,
    /// Sampling variance of the mean NLL over scored target positions.
    pub mean_nll_variance: f32,
    pub maximum_nll: f32,
    pub worst_window_nll: f32,
    pub window_tokens: usize,
    pub positional_accuracy: f32,
    pub positional_mismatches: usize,
    #[deser(skip_serializing_if = Option::is_none)]
    pub first_positional_mismatch: Option<usize>,
    #[deser(skip_serializing_if = Option::is_none)]
    pub mismatch_target_nll: Option<f32>,
    /// Mean incumbent-minus-candidate token loss for an aligned paired
    /// evaluation. Positive values improve negative log likelihood.
    #[deser(skip_serializing_if = Option::is_none)]
    pub paired_improvement: Option<f32>,
    /// Sampling variance of the paired mean, computed from aligned per-token
    /// loss differences so candidate/incumbent covariance is retained.
    #[deser(skip_serializing_if = Option::is_none)]
    pub paired_improvement_variance: Option<f32>,
    /// Mean conditional NLL in eight equal-width regions of each patch.
    /// This is diagnostic evidence about the fixed restriction boundary and
    /// does not participate in the optimization objective.
    #[deser(skip_serializing_if = Option::is_none)]
    pub patch_nll_octiles: Option<[f32; 8]>,
}

#[derive(Clone, Serialize)]
pub(super) struct Rollout {
    #[deser(skip_serializing_if = Option::is_none)]
    pub draft: Option<diffusion::DiffusionMetrics>,
    #[deser(skip_serializing)]
    pub tokens: Vec<u32>,
    /// Published truth label retained when the token payload is omitted.
    pub token_count: usize,
    pub finish_reason: &'static str,
    pub wall_seconds: f64,
    pub gpu_seconds: f64,
    pub evaluated_positions: usize,
    /// Exact output tokens committed through EOS or the configured limit.
    pub committed_tokens: usize,
    /// Whole- or remaining-sequence verification submissions.
    pub broad_passes: usize,
    /// Fixed-point correction waves after broad verification stops.
    pub correction_waves: usize,
    /// Metal submissions containing one or more fixed-point correction waves.
    pub repair_batches: usize,
    /// Model positions recomputed by fixed-point correction waves.
    pub repaired_tokens: usize,
    /// Draft tokens accepted before mismatches, summed across submissions.
    pub accepted_tokens: usize,
    /// Zero-based generated-token position in the incoming draft.
    #[deser(skip_serializing_if = Option::is_none)]
    pub first_mismatch: Option<usize>,
    /// Per verification submission, in dispatch order.
    pub evaluated_lengths: Vec<usize>,
    /// Draft-matching prefix lengths, excluding each corrective token.
    pub accepted_lengths: Vec<usize>,
    /// Exact output lengths committed, including each corrective token.
    pub committed_lengths: Vec<usize>,
    /// Final-layer routing samples, one per verifier GPU submission.
    pub route_samples: Vec<RouteSample>,
    #[deser(skip_serializing_if = Option::is_none)]
    pub conditional_target_nll: Option<f32>,
    #[deser(skip_serializing_if = Option::is_none)]
    pub target_quality: Option<TargetQuality>,
    /// Aligned incumbent-minus-candidate losses for every causal patch.
    ///
    /// This is optimizer evidence, not a reporting metric.  Keep it out of
    /// serialized rollouts so a million-token evaluation does not inflate the
    /// experiment journal with a 16K-element transient response field.
    #[deser(skip_serializing)]
    pub paired_patch_improvements: Vec<f32>,
}

fn bytes<T>(encoder: &ComputeCommandEncoderRef, slot: u64, value: &T) {
    encoder.set_bytes(
        slot,
        size_of::<T>() as u64,
        std::ptr::from_ref(value).cast(),
    );
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Sample {
    seed: u64,
    position: u32,
    eos: u32,
    first: u32,
    vocabulary: u32,
    temperature: f32,
}

fn launch(
    encoder: &ComputeCommandEncoderRef,
    kernel: &ComputePipelineState,
    buffers: &[(&BufferRef, u64)],
    groups: MTLSize,
    threads: u64,
) {
    encoder.set_compute_pipeline_state(kernel);
    for (index, (buffer, offset)) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), *offset);
    }
    encoder.dispatch_thread_groups(groups, thread_group(threads));
    let mut resources: [&metal::ResourceRef; 6] = [buffers[0].0; 6];
    for (target, (buffer, _)) in resources.iter_mut().zip(buffers) {
        *target = buffer;
    }
    let written = if buffers.len() == 3 {
        if buffers[2].0.length() > 4 {
            &resources[2..3]
        } else {
            &resources[1..3]
        }
    } else {
        &resources[..buffers.len()]
    };
    encoder.memory_barrier_with_resources(written);
}

fn decode_pipelines(
    runtime: &Runtime,
    context: u32,
    trial: Option<&crate::config::KernelTrial>,
) -> Result<DecodeKernels, String> {
    let custom_decode = trial
        .and_then(|t| t.decode.as_ref())
        .map(std::fs::read_to_string)
        .transpose()
        .map_err(|error| format!("read candidate decode: {error}"))?;
    let base_decode = custom_decode
        .as_deref()
        .unwrap_or(include_str!("decode.metal"));
    let source_text = format!("#define PISA_CONTEXT {context}\n{base_decode}");
    let source = source_text.as_str();
    let kernel = |name| runtime.metal4_precise(source, "resident decode", name, &[]);
    let utility = |name| runtime.pipeline(include_str!("moe.metal"), "decode utility", name);
    let custom_pisa = trial
        .and_then(|t| t.pisa.as_ref())
        .map(std::fs::read_to_string)
        .transpose()
        .map_err(|error| format!("read candidate pisa for decode: {error}"))?;
    let base_pisa = custom_pisa.as_deref().unwrap_or(include_str!("pisa.metal"));
    let pisa_rows = context.max(8192);
    let attention_source = format!(
        "#define PISA_CONTEXT {context}\n#define PISA_ROWS {pisa_rows}\n#define PISA_DECODE\n#define PISA_QUERY_TILE 1\n#define \
         PISA_SKIP_IDENTITY_RESCALE\n{base_pisa}"
    );
    let kernels = DecodeKernels {
        gemv: kernel("decode_gemv")?,
        gemv_vector: kernel("decode_gemv_vector")?,
        pad_router: kernel("decode_pad_router")?,
        embed: kernel("decode_embed")?,
        leaf: kernel("decode_leaf")?,
        combine_residual: kernel("decode_combine_residual_rms")?,
        combine_branch: kernel("decode_combine_branch")?,
        sample: kernel("decode_sample")?,
        logprob: kernel("decode_logprob")?,
        attention: runtime.metal4_pipeline(
            &attention_source,
            "cached PISA",
            "fbt_pisa1_select_attention_q4",
            &[],
        )?,
        rms: utility("fbt_moe_rms")?,
        residual: utility("fbt_moe_residual_rms")?,
        activation: utility("fbt_moe_swiglu")?,
        feedback: utility("fbt_moe_feedback_fuse_rms")?,
        mhc_replicate: utility("fbt_mhc_replicate")?,
        mhc_predict: utility("fbt_mhc_predict")?,
        mhc_mix_rms: utility("fbt_mhc_mix_rms")?,
        mhc_update: utility("fbt_mhc_update")?,
        mhc_mean_rms: utility("fbt_mhc_mean_rms")?,
        rope: utility("fbt_moe_rope")?,
        route: runtime.pipeline(
            include_str!("routing.metal"),
            "decode route",
            "fbt_moe_select_top3",
        )?,
    };
    if kernels.gemv.thread_execution_width() != 32
        || kernels.gemv.max_total_threads_per_threadgroup() < 128
        || kernels.sample.max_total_threads_per_threadgroup() < 256
        || kernels.logprob.max_total_threads_per_threadgroup() < 256
    {
        return Err("decode requires 32-lane SIMD and 256-thread groups".into());
    }
    Ok(kernels)
}

impl Decoder {
    pub(super) fn cache(&self) -> &[Cache] {
        &self.cache
    }

    pub fn new(runtime: &Runtime) -> Result<Self, String> {
        Self::with_context(runtime, CONTEXT)
    }

    pub(super) fn with_context(runtime: &Runtime, context: u32) -> Result<Self, String> {
        Self::with_cache(runtime, context, context > ROWS)
    }

    pub(super) fn with_cache(
        runtime: &Runtime,
        context: u32,
        compact: bool,
    ) -> Result<Self, String> {
        Self::with_visits(
            runtime,
            context,
            compact,
            (MODEL_LAYERS * FEEDBACK_PASSES) as usize,
        )
    }

    pub(super) fn with_visits(
        runtime: &Runtime,
        context: u32,
        compact: bool,
        visits: usize,
    ) -> Result<Self, String> {
        Self::for_trial(runtime, context, compact, visits, None)
    }

    pub(crate) fn for_trial(
        runtime: &Runtime,
        context: u32,
        compact: bool,
        visits: usize,
        trial: Option<&crate::config::KernelTrial>,
    ) -> Result<Self, String> {
        if !(4096..=crate::context::MAX_CONTEXT).contains(&context)
            || !context.is_power_of_two()
            || visits == 0
            || visits > 11
        {
            return Err(
                "decode requires a power-of-two context in 4096..2097152 and 1..11 visits".into(),
            );
        }
        let work = if compact { ROWS } else { context };
        let kernels = decode_pipelines(runtime, context, trial)?;
        let mut cache: Vec<Cache> = Vec::with_capacity(visits);
        for visit in 0..visits {
            let anchor = match (compact, visits, visit) {
                (true, 7, 1) => Some(0),
                (true, 7, 3) => Some(2),
                (true, 7, 5 | 6) => Some(4),
                _ => None,
            };
            let (pyramid, kv) = if let Some(source) = anchor {
                (
                    cache[source].pyramid.to_owned(),
                    cache[source].kv.as_ref().map(|buf| buf.to_owned()),
                )
            } else {
                (
                    filled(
                        runtime,
                        ((2 * context / PISA_BLOCK - 1) * HEAD_DIM) as usize,
                        0,
                    ),
                    compact.then(|| filled(runtime, (context * 2 * HEAD_DIM) as usize, 0)),
                )
            };
            cache.push(Cache {
                // PV's final eight-key tile can load masked future lanes.
                // Zero initialization prevents 0 * uninitialized NaN there.
                qkv: filled(runtime, (work * QKV_WIDTH) as usize, 0),
                pyramid,
                kv,
            });
        }
        Ok(Self {
            context,
            kernels,
            cache,
            state: runtime.buffer::<u16>(512),
            normalized: runtime.buffer::<u16>(512),
            attention: runtime.buffer::<u16>((work * WIDTH) as usize),
            projected: runtime.buffer::<u16>(512),
            residual: runtime.buffer::<u16>(512),
            logits: runtime.buffer::<u16>(VOCAB as usize),
            route_scores: runtime.buffer::<u16>(PADDED_EXPERTS as usize),
            router: runtime.buffer::<u16>((MODEL_LAYERS * WIDTH * PADDED_EXPERTS) as usize),
            experts: runtime.buffer::<u32>(3),
            route_weights: runtime.buffer::<u16>(3),
            margin: runtime.buffer::<f32>(1),
            gate: runtime.buffer::<u16>(4 * 512),
            activation: runtime.buffer::<u16>(4 * 256),
            down: runtime.buffer::<u16>(4 * 512),
            feedback_state: runtime.buffer::<u16>(512),
            feedback_gate: runtime.buffer::<u16>(512),
            mhc_streams: [
                runtime.buffer::<u16>(4 * 512),
                runtime.buffer::<u16>(4 * 512),
            ],
            mhc_coefficients: runtime.buffer::<f32>(24),
            unit_norm: runtime.buffer_with(&[0x3c00u16; 512]),
            blocks: runtime.buffer::<u32>((work * PISA_SELECTED) as usize),
            tokens: runtime.buffer::<u32>(context as usize + 1),
            lp_buf: runtime.buffer::<f32>(context as usize + 1),
            top_buf: runtime.buffer::<u32>(context as usize + 1),
            top_lp_buf: runtime.buffer::<f32>(context as usize + 1),
            invalid: runtime.buffer::<u32>(1),
            rope: rope_table(runtime, context.min(MAX_CONTEXT)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: (&BufferRef, u64),
        weight: (&BufferRef, u64),
        output: (&BufferRef, u64),
        k: u32,
        n: u32,
        mode: u32,
    ) {
        let in_rows = if mode == 2 { 4 } else { 1 };
        let out_rows = if mode == 0 { 1 } else { 4 };
        crate::nn::linear::Linear::new(
            &self.kernels.gemv,
            &self.kernels.gemv_vector,
            crate::tensor::View::<crate::tensor::U32>::whole(&self.experts),
        )
        .forward_vector(
            encoder,
            crate::tensor::View::<crate::tensor::F16>::slice(input.0, input.1, in_rows, k),
            crate::tensor::View::<crate::tensor::F16>::slice(weight.0, weight.1, k, n),
            crate::tensor::View::<crate::tensor::F16>::slice(output.0, output.1, out_rows, n).out(),
        );
    }

    pub(in crate::moe) fn prepare_router(
        &self,
        encoder: &ComputeCommandEncoderRef,
        weights: CandidateRow<'_>,
    ) {
        let elements = MODEL_LAYERS * WIDTH * PADDED_EXPERTS;
        crate::tensor::Dispatch::new(
            encoder,
            &self.kernels.pad_router,
            crate::tensor::Fence::Writes,
        )
        .read(crate::tensor::View::<crate::tensor::F16>::slice(
            weights.buffer,
            weights.router,
            MODEL_LAYERS * WIDTH,
            routing::ROUTED_EXPERTS,
        ))
        .write(crate::tensor::View::<crate::tensor::F16>::whole(&self.router).out())
        .groups(elements.div_ceil(256), 256);
    }

    fn sample(
        &self,
        encoder: &ComputeCommandEncoderRef,
        seed: u64,
        position: u32,
        first_token: u32,
        config: &GenerationConfig,
    ) {
        crate::tensor::Dispatch::new(encoder, &self.kernels.sample, crate::tensor::Fence::Writes)
            .read(crate::tensor::View::<crate::tensor::F16>::whole(
                &self.logits,
            ))
            .write(crate::tensor::View::<crate::tensor::U32>::whole(&self.tokens).out())
            .write(crate::tensor::View::<crate::tensor::U32>::whole(&self.invalid).out())
            .bytes(&Sample {
                seed,
                position,
                eos: config.eos_token.unwrap_or(u32::MAX),
                first: first_token,
                vocabulary: VOCAB,
                temperature: config.temperature,
            })
            .groups(1, 256);
    }

    fn logprob_step(&self, encoder: &ComputeCommandEncoderRef, position: u32) {
        crate::tensor::Dispatch::new(encoder, &self.kernels.logprob, crate::tensor::Fence::Writes)
            .read(crate::tensor::View::<crate::tensor::F16>::whole(
                &self.logits,
            ))
            .read(crate::tensor::View::<crate::tensor::U32>::whole(
                &self.tokens,
            ))
            .write(crate::tensor::View::<crate::tensor::F32>::whole(&self.lp_buf).out())
            .write(crate::tensor::View::<crate::tensor::U32>::whole(&self.top_buf).out())
            .write(crate::tensor::View::<crate::tensor::F32>::whole(&self.top_lp_buf).out())
            .write(crate::tensor::View::<crate::tensor::U32>::whole(&self.invalid).out())
            .bytes(&Sample {
                seed: 0,
                position,
                eos: u32::MAX,
                first: 0,
                vocabulary: VOCAB,
                temperature: 0.0,
            })
            .groups(1, 256);
    }

    /// Computes exact per-token conditional log-probabilities and greedy top-1
    /// tokens `log p(tokens[i] | tokens[0..i])` for `i = 1..tokens.len()` in
    /// one batched Metal 4 pass.
    pub(super) fn score_tokens(
        &self,
        runtime: &Runtime,
        weights: CandidateRow<'_>,
        tokens: &[u32],
    ) -> Result<TokenScores, String> {
        if weights.architecture.is_hnet() {
            return Err("H-Net scoring requires a continuous-state byte decoder".into());
        }
        if self.cache[0].kv.is_some() {
            return Err("compact context requires the chunked block executor".into());
        }
        if tokens.len() < 2 {
            return Ok(TokenScores {
                logprobs: Vec::new(),
                top_ids: Vec::new(),
                top_logprobs: Vec::new(),
            });
        }
        let positions = tokens.len() - 1;
        if positions > self.context as usize {
            return Err("scored sequence exceeds cache capacity".into());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                tokens.as_ptr(),
                self.tokens.contents().cast::<u32>(),
                tokens.len(),
            );
            *self.invalid.contents().cast::<u32>() = 0;
        }
        let end_position = positions as u32;
        let window_count = end_position.div_ceil(DECODE_WINDOW) as usize;
        let mut commands = Vec::with_capacity(window_count);
        let mut window_start = 0u32;
        while window_start < end_position {
            let window_end = (window_start + DECODE_WINDOW).min(end_position);
            let command = runtime.queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            if window_start == 0 {
                self.prepare_router(encoder, weights);
            }
            for position in window_start..window_end {
                self.token(encoder, weights, position, FeedbackTransition::default());
                self.gemv(
                    encoder,
                    (&self.normalized, 0),
                    (weights.buffer, weights.readout),
                    (&self.logits, 0),
                    WIDTH,
                    VOCAB,
                    0,
                );
                self.logprob_step(encoder, position);
            }
            encoder.end_encoding();
            command.commit();
            commands.push(command.to_owned());
            window_start = window_end;
        }
        for command in &commands {
            let _ = complete_committed(command)?;
        }
        if unsafe { *self.invalid.contents().cast::<u32>() } != 0 {
            return Err("nonfinite scoring logits".into());
        }
        let logprobs = unsafe {
            std::slice::from_raw_parts(self.lp_buf.contents().cast::<f32>().add(1), positions)
                .to_vec()
        };
        let top_ids = unsafe {
            std::slice::from_raw_parts(self.top_buf.contents().cast::<u32>().add(1), positions)
                .to_vec()
        };
        let top_logprobs = unsafe {
            std::slice::from_raw_parts(self.top_lp_buf.contents().cast::<f32>().add(1), positions)
                .to_vec()
        };
        Ok(TokenScores {
            logprobs,
            top_ids,
            top_logprobs,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_positions(
        &self,
        runtime: &Runtime,
        weights: CandidateRow<'_>,
        config: &GenerationConfig,
        seed: u64,
        first_token: u32,
        start_position: u32,
        end_position: u32,
    ) -> Result<f64, String> {
        if start_position >= end_position {
            return Ok(0.0);
        }
        let window_count = (end_position - start_position).div_ceil(DECODE_WINDOW) as usize;
        let mut commands = Vec::with_capacity(window_count);
        let mut window_start = start_position;
        while window_start < end_position {
            let window_end = (window_start + DECODE_WINDOW).min(end_position);
            let command = runtime.queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            if window_start == start_position {
                self.prepare_router(encoder, weights);
            }
            for position in window_start..window_end {
                self.token(encoder, weights, position, config.feedback_transition);
                if position + 1 >= first_token {
                    self.gemv(
                        encoder,
                        (&self.normalized, 0),
                        (weights.buffer, weights.readout),
                        (&self.logits, 0),
                        WIDTH,
                        VOCAB,
                        0,
                    );
                    self.sample(encoder, seed, position, first_token, config);
                }
            }
            encoder.end_encoding();
            command.commit();
            commands.push(command.to_owned());
            window_start = window_end;
        }
        let mut total_gpu_seconds = 0.0;
        for command in &commands {
            total_gpu_seconds += complete_committed(command)?;
        }
        Ok(total_gpu_seconds)
    }

    pub(super) fn generate(
        &self,
        runtime: &Runtime,
        weights: CandidateRow<'_>,
        task: &GenerationTask,
        config: &GenerationConfig,
        seed: u64,
    ) -> Result<Rollout, String> {
        if weights.architecture.is_hnet() {
            return Err("H-Net generation requires a continuous-state byte decoder".into());
        }
        if self.cache[0].kv.is_some() {
            return Err("compact context requires the chunked block executor".into());
        }
        let start = Instant::now();
        let positions = task.prompt.len() + config.max_tokens as usize - 1;
        if task.prompt.is_empty() || positions > self.context as usize {
            return Err("rollout exceeds cache capacity".into());
        }
        // No persistent cache is carried across candidate revisions or tasks.
        // Every readable prefix entry is overwritten in causal order below.
        unsafe {
            std::ptr::copy_nonoverlapping(
                task.prompt.as_ptr(),
                self.tokens.contents().cast::<u32>(),
                task.prompt.len(),
            );
            *self.invalid.contents().cast::<u32>() = 0;
        }
        let gpu_seconds = self.decode_positions(
            runtime,
            weights,
            config,
            seed,
            task.prompt.len() as u32,
            0,
            positions as u32,
        )?;
        if unsafe { *self.invalid.contents().cast::<u32>() } != 0 {
            return Err("nonfinite generation logits".into());
        }
        let generated = unsafe {
            std::slice::from_raw_parts(
                self.tokens.contents().cast::<u32>().add(task.prompt.len()),
                config.max_tokens as usize,
            )
        };
        if generated.iter().any(|&token| token >= VOCAB) {
            return Err("invalid generated token".into());
        }
        let end = generated
            .iter()
            .position(|token| Some(*token) == config.eos_token);
        Ok(Rollout {
            draft: None,
            tokens: generated[..end.map_or(generated.len(), |i| i + 1)].to_vec(),
            token_count: end.map_or(generated.len(), |i| i + 1),
            finish_reason: if end.is_some() { "eos" } else { "length" },
            wall_seconds: start.elapsed().as_secs_f64(),
            gpu_seconds,
            evaluated_positions: positions,
            committed_tokens: end.map_or(generated.len(), |i| i + 1),
            broad_passes: 0,
            correction_waves: 0,
            repair_batches: 0,
            repaired_tokens: 0,
            accepted_tokens: 0,
            first_mismatch: None,
            evaluated_lengths: Vec::new(),
            accepted_lengths: Vec::new(),
            committed_lengths: Vec::new(),
            route_samples: Vec::new(),
            conditional_target_nll: None,
            target_quality: None,
            paired_patch_improvements: Vec::new(),
        })
    }
}
