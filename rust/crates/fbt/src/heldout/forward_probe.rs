//! Explicit full-parameter initialized-model evidence. This is deliberately
//! separate from the fast component suite and does not perform optimizer steps.
use super::*;
use baux::semantics::mhc4::probe::initialized as case;
use metal::objc::rc::autoreleasepool;
#[path = "forward_runtime.rs"]
mod execution;

/// Concatenate parameter tensors into one packed buffer with a single blit.
fn pack(
    runtime: &Runtime,
    packed: &BufferRef,
    tensors: &[(&'static str, &BufferRef, usize)],
) -> Result<(), String> {
    let command = runtime.queue.new_command_buffer();
    let blit = command.new_blit_command_encoder();
    let mut offset = 0;
    for (_, tensor, _) in tensors {
        blit.copy_from_buffer(tensor, 0, packed, offset, tensor.length());
        offset += tensor.length();
    }
    blit.end_encoding();
    complete(command).map(|_| ())
}

/// Complete causal prefill, including vocabulary readout and loss, without
/// optimizer work. Long sequences retain every visit's KV cache across chunks.
pub fn run_latency(
    context: u32,
    samples: usize,
    profiled: bool,
    output: &std::path::Path,
) -> Result<baux::artifact::json::Value, String> {
    run_backend(context, samples, profiled, output, program::Backend::Native)
}

/// Execute the same full causal model through the selected runtime.
pub fn run_backend(
    context: u32,
    samples: usize,
    profiled: bool,
    output: &std::path::Path,
    backend: program::Backend,
) -> Result<baux::artifact::json::Value, String> {
    autoreleasepool(|| {
        if ![4096, 65_536, 1_048_576].contains(&context) {
            return Err("forward context must be 4096, 65536, or 1048576".into());
        }
        if samples == 0 {
            return Err("forward samples must be positive".into());
        }
        let runtime = Runtime::shared()?;
        let architecture = ResidualArchitecture::Mhc4;
        let weights = CandidateWeights::initialized(
            &runtime,
            case::SEED,
            crate::config::ModelInitialization::Mhc4,
            architecture,
        )?;
        let packed = runtime.buffer::<u16>(MHC_FULLPARAMS);
        pack(&runtime, &packed, &weights.tensors())?;
        let layout = Mhc4Layout::from_weights(&weights, 0);
        drop(weights);
        let decoder = decode::Decoder::with_visits(
            &runtime,
            context,
            context > ROWS,
            architecture.layer_steps().len(),
        )?;
        let mut scorer =
            block_decode::BlockDecoder::with_architecture(&runtime, context, architecture)?;
        let sequence: Vec<u32> = (0..=context)
            .map(|i| (crate::hash::splitmix64(73 + u64::from(i)) % u64::from(VOCAB)) as u32)
            .collect();
        let batch = crate::pretrain_data::CausalBatch {
            tokens: sequence[..context as usize].to_vec(),
            labels: sequence[1..].to_vec(),
            loss_mask: vec![1; context as usize],
            offset: 0,
        };
        if profiled {
            let passes = samples as u32 + u32::from(backend == program::Backend::Tvm);
            scorer.profile(&runtime, Some(context.div_ceil(ROWS) * passes))?;
        }
        let (forward, reference) = execution::Forward::new(
            execution::State {
                runtime: runtime.clone(),
                decoder,
                scorer,
                layout,
                batch,
            },
            packed,
            backend,
        )?;
        let mut measurements = Vec::new();
        let evidence = |measurements: &Vec<baux::artifact::json::Value>| {
            baux::artifact::json::json!({
                    "backend":"metal","device":runtime.device.name(),"architecture":"mhc4",
                    "runtime":if backend == program::Backend::Tvm { "tvm-relax" } else { "native" },
                    "kernels":"production-metal","audit_evaluations":usize::from(reference.is_some()),
                    "parameters":MHC_FULLPARAMS,"seed":case::SEED,"context":context,
                    "chunk_rows":ROWS,"visits":architecture.layer_steps().len(),
                    "scope":"complete-causal-prefill-with-readout-and-loss",
                    "input":"deterministic-synthetic-token-ids","profiled":profiled,
                    "initialization_in_timing":false,"measurements":measurements,
            })
        };
        for sample in 0..samples {
            eprintln!("FORWARD_START context={context} sample={sample}");
            let score = forward.run()?;
            if score.scored_tokens != context as usize
                || !score.mean_nll.is_finite()
                || !score.gpu_seconds.is_finite()
                || score.gpu_seconds <= 0.0
            {
                return Err("full forward failed coverage, finite loss, or timing checks".into());
            }
            if let Some(expected) = &reference
                && (score.losses != expected.losses || score.mean_nll != expected.mean_nll)
            {
                return Err("TVM full causal token losses differ from direct Metal".into());
            }
            let measurement = baux::artifact::json::json!({
                "sample":sample,"round":sample,"gpu_ms":score.gpu_seconds * 1000.0,
                "wall_ms":score.wall_seconds * 1000.0,"scored_tokens":score.scored_tokens,
                "mean_nll":score.mean_nll,
                "token_losses_bitwise_equal":reference.as_ref().map(|_| true),
            });
            println!(
                "FULL_FORWARD context={context} {}",
                baux::artifact::json::to_string(&measurement).map_err(|error| error.to_string())?
            );
            measurements.push(measurement);
            std::fs::write(
                output,
                baux::artifact::json::to_vec(&evidence(&measurements))
                    .map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
        }
        Ok(evidence(&measurements))
    })
}

#[test]
#[ignore = "full-model latency; set BAUX_FORWARD_CONTEXT and BAUX_FORWARD_TIMING"]
fn forward_latency() -> Result<(), String> {
    let context = std::env::var("BAUX_FORWARD_CONTEXT")
        .map_err(|error| error.to_string())?
        .parse::<u32>()
        .map_err(|error| error.to_string())?;
    let output = std::env::var_os("BAUX_FORWARD_TIMING")
        .ok_or("set BAUX_FORWARD_TIMING to an output JSON path")?;
    let samples = std::env::var("BAUX_FORWARD_SAMPLES")
        .unwrap_or_else(|_| "3".into())
        .parse::<usize>()
        .map_err(|error| error.to_string())?;
    let profiled = std::env::var_os("BAUX_FORWARD_PROFILE").is_some();
    run_latency(context, samples, profiled, std::path::Path::new(&output)).map(|_| ())
}

#[test]
#[ignore = "full-parameter initialized forward; set BAUX_FORWARD_TRACE to save evidence"]
fn initialized_forward() -> Result<(), String> {
    use baux::artifact::forward::{ForwardTrace, WordHash};
    autoreleasepool(|| {
        let output = std::env::var_os("BAUX_FORWARD_TRACE")
            .ok_or("set BAUX_FORWARD_TRACE to an output JSON path")?;
        let runtime = Runtime::shared()?;
        let architecture = ResidualArchitecture::Mhc4;
        let weights = CandidateWeights::initialized(
            &runtime,
            case::SEED,
            crate::config::ModelInitialization::Mhc4,
            architecture,
        )?;
        let mut hashes = Vec::new();
        let tensors = weights.tensors();
        if tensors.iter().map(|(name, _, _)| *name).collect::<Vec<_>>()
            != case::FAMILIES[..tensors.len()]
                .iter()
                .map(|family| family.name)
                .collect::<Vec<_>>()
        {
            return Err(
                "Metal initialized parameter inventory differs from the shared case".into(),
            );
        }
        for (name, tensor, _) in &tensors {
            let words = unsafe {
                std::slice::from_raw_parts(
                    tensor.contents().cast::<u16>(),
                    tensor.length() as usize / 2,
                )
            };
            let mut digest = WordHash::new(name);
            digest.update(words)?;
            hashes.push(digest.finish());
        }
        let elements = hashes.iter().map(|tensor| tensor.elements).sum::<u64>();
        if elements != MHC_FULLPARAMS as u64 {
            return Err(format!(
                "Metal initialized parameter count {elements} differs"
            ));
        }
        let packed = runtime.buffer::<u16>(elements as usize);
        pack(&runtime, &packed, &tensors)?;
        let row = weights.row(&packed)?;
        drop(tensors);
        drop(weights);
        let decoder = decode::Decoder::with_visits(
            &runtime,
            CONTEXT,
            false,
            architecture.layer_steps().len(),
        )?;
        let scorer =
            block_decode::BlockDecoder::with_architecture(&runtime, CONTEXT, architecture)?;
        let sequence = case::sequence();
        let batch = crate::pretrain_data::CausalBatch {
            tokens: sequence[..case::TOKENS].to_vec(),
            labels: sequence[1..].to_vec(),
            loss_mask: vec![1; case::TOKENS],
            offset: 0,
        };
        let score = scorer.score_batch(&runtime, &decoder, row, &batch)?;
        if score.quality.scored_tokens != case::TARGETS {
            return Err("Metal initialized score length differs".into());
        }
        let words = |buffer: &BufferRef| unsafe {
            std::slice::from_raw_parts(buffer.contents().cast::<u16>(), case::WORDS).to_vec()
        };
        let trace = ForwardTrace {
            format: ForwardTrace::FORMAT.into(),
            seed: case::SEED,
            input: batch.tokens,
            labels: batch.labels,
            rows: case::ROWS,
            width: WIDTH as usize,
            weights: hashes,
            encoded: words(&scorer.buffers.input),
            hidden: words(&scorer.buffers.normalized)[..case::TOKENS * WIDTH as usize].to_vec(),
            predictions: unsafe {
                std::slice::from_raw_parts(scorer.proposals.contents().cast::<u32>(), case::TARGETS)
                    .to_vec()
            },
            loss_bits: unsafe {
                std::slice::from_raw_parts(
                    scorer.buffers.losses.contents().cast::<f32>(),
                    case::TARGETS,
                )
            }
            .iter()
            .map(|v| v.to_bits())
            .collect(),
        };
        trace.validate()?;
        std::fs::write(
            &output,
            baux::artifact::json::to_vec(&trace).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        println!(
            "INITIALIZED_FORWARD backend=metal seed={} parameters={elements} rows={} targets={} \
             output={}",
            case::SEED,
            case::ROWS,
            case::TARGETS,
            std::path::Path::new(&output).display()
        );
        Ok(())
    })
}

#[cfg(test)]
mod wake_tests {
    use super::*;

    const WAKE_METAL: &str = include_str!("../wake.metal");
    const WAKE_TENSOROPS: &str = include_str!("../wake_tensorops.metal");

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WakeSampleShape {
        rows: u32,
        vocab: u32,
        k_samples: u32,
        reserved: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WakeArg {
        t_rows: u32,
        m_dim: u32,
        n_dim: u32,
        k_dim: u32,
        ro_start: u32,
        vocab: u32,
        accum: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmPisaArg {
        row_start: u32,
        chunk_rows: u32,
        kv_stride: u32,
        kv_col_offset: u32,
        scatter_kv: u32,
        reserved: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SpanArg {
        start: u32,
        len: u32,
        seed_lo: u32,
        seed_hi: u32,
        amp: f32,
    }

    #[derive(Clone)]
    struct TensorSpan {
        name: &'static str,
        start: u32,
        len: u32,
        scale: f32,
    }

    fn put<T>(enc: &ComputeCommandEncoderRef, index: u64, value: &T) {
        enc.set_bytes(
            index,
            size_of::<T>() as u64,
            std::ptr::from_ref(value).cast(),
        );
    }

    fn dims(width: u64, height: u64) -> metal::MTLSize {
        metal::MTLSize {
            width,
            height,
            depth: 1,
        }
    }

    fn per_layer<T>(runtime: &Runtime, layers: usize, elements: usize) -> Vec<Buffer> {
        (0..layers).map(|_| runtime.buffer::<T>(elements)).collect()
    }

    fn knob<T: std::str::FromStr>(name: &str, default: T) -> T {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    fn flag(name: &str) -> bool {
        std::env::var(name).ok().is_none_or(|v| v != "0")
    }

    fn corpus_dir(preset: &str) -> Result<std::path::PathBuf, String> {
        let base = std::path::Path::new(".cache/baux/corpora");
        let entries =
            std::fs::read_dir(base).map_err(|e| format!("read {}: {e}", base.display()))?;
        for entry in entries {
            let dir = entry.map_err(|e| e.to_string())?.path();
            let manifest_path = dir.join("manifest.json");
            if !manifest_path.is_file() {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&manifest_path) else {
                continue;
            };
            let Ok(doc) = baux::artifact::json::from_str::<baux::artifact::json::Value>(&raw)
            else {
                continue;
            };
            if doc["recipe"]["preset"].as_str() == Some(preset) {
                return Ok(dir);
            }
        }
        Err(format!(
            "no materialized corpus for preset '{preset}' under {}",
            base.display()
        ))
    }

    #[test]
    #[ignore = "stage 4 sub-second zero-derivative Wake-Sleep Woodbury flow on 265.6M mhc4"]
    fn wake_flow() -> Result<(), String> {
        autoreleasepool(|| {
            let corpus = corpus_dir("fineweb_slowrun_100m_v1")?;
            let train_path = corpus.join("train.bauxptn");
            let val_path = corpus.join("validation.bauxptn");
            let train_set = crate::pretrain_data::CorpusSet::load(&train_path)?;
            let val_eval = crate::pretrain_data::CorpusSet::load_eval(&val_path)?;
            let val_multi = crate::pretrain_data::CorpusSet::load(&val_path)?;
            let model_seed: u64 = knob("BAUX_WAKE_SEED", 2_633_123_443_059_689_178u64);
            let sample_seed = 164_988_109_928_035_179u64;

            let rounds: u32 = knob("BAUX_WAKE_ROUNDS", 256);
            let t_train: u32 = knob("BAUX_WAKE_T", 1024);
            let k_samples: u32 = knob("BAUX_WAKE_K", 8).clamp(1, 8);
            let val_every: u32 = knob("BAUX_WAKE_VAL_INTERVAL", 32);
            let lr_ro: f32 = knob("BAUX_WAKE_LR_RO", 0.045);
            let lr_core: f32 = knob("BAUX_WAKE_LR_CORE", 0.006);
            let lr_tp: f32 = knob("BAUX_WAKE_LR_TP", 0.006);
            let lr_routed: f32 = knob("BAUX_WAKE_LR_ROUTED", 0.0035);
            let lr_router: f32 = knob("BAUX_WAKE_LR_ROUTER", 0.006);
            let use_tp: bool = flag("BAUX_WAKE_TP");
            let direct_tp: bool = flag("BAUX_WAKE_DIRECT_TP");
            let use_em_attn: bool = flag("BAUX_WAKE_EM_ATTN");
            let use_routed: bool = flag("BAUX_WAKE_ROUTED");
            let use_router: bool = flag("BAUX_WAKE_ROUTER");
            let ridge_rel: f32 = knob("BAUX_WAKE_RIDGE", 0.50);
            let ns_iters: usize = knob("BAUX_WAKE_NS", 8);
            let whiten_alpha: f32 = knob("BAUX_WAKE_WHITEN", 0.45);
            let ro_beta: f32 = knob("BAUX_WAKE_RO_BETA", 0.0);
            let skip_eval: bool = std::env::var("BAUX_WAKE_SKIP_EVAL")
                .ok()
                .is_some_and(|v| v != "0");

            if t_train == 0 || t_train % 128 != 0 || (t_train > ROWS && !t_train.is_power_of_two())
            {
                return Err(format!(
                    "BAUX_WAKE_T={t_train} must be a 128-aligned length (and power of two above {ROWS})"
                ));
            }
            let chunk_rows = t_train.min(ROWS);
            let num_chunks = t_train / chunk_rows;
            let use_compact = t_train > ROWS;
            let train_ctx = t_train.max(CONTEXT);
            let c_rows = chunk_rows as usize;

            let runtime = Runtime::shared()?;
            let sample_tiles_pipe = runtime.metal4_pipeline(
                WAKE_TENSOROPS,
                "wake multi-sample tiles",
                "wake_sample_k_tiles",
                &[],
            )?;
            let sample_reduce_pipe = runtime.metal4_pipeline(
                WAKE_TENSOROPS,
                "wake multi-sample reduce",
                "wake_sample_k_reduce",
                &[],
            )?;
            let wake_pipe = |label, name| runtime.metal4_precise(WAKE_METAL, label, name, &[]);
            let zero_pipe = wake_pipe("zero", "zero_span")?;
            let zero_f32_pipe = wake_pipe("zerof32", "zero_f32")?;
            let delta_pipe = wake_pipe("cdeltak", "contrast_delta_k_f32")?;
            let mask_qkv_pipe = wake_pipe("maskqkv", "mask_qkv_tp_f32")?;
            let expand_sg_pipe = wake_pipe("expsg", "expand_swiglu_target")?;
            let gram_pipe = wake_pipe("gram_h", "gram_h16_f32")?;
            let cross_pipe = wake_pipe("cross_h", "cross_h16_f32")?;
            let cross_hh_pipe = wake_pipe("cross_hh", "cross_h16_h16_f32")?;
            let gemm_pipe = wake_pipe("gemm_nn", "gemm_nn_f32")?;
            let whiten_pipe = wake_pipe("whiten", "whiten_h16_f32")?;
            let ns_two_pipe = wake_pipe("ns_two", "ns_two_minus_f32")?;
            let frob_pipe = wake_pipe("frob_tr", "frob_trace_part")?;
            let init_ns_pipe = wake_pipe("init_ns", "init_ridge_ns")?;
            let rdown_grad_pipe = wake_pipe("rd_grad", "routed_down_grad")?;
            let rdown_apply_pipe = wake_pipe("rd_app", "routed_down_apply")?;
            let em_pisa_pipe = wake_pipe("em_pisa", "em_attn_pisa")?;
            let em_kv_fin_pipe = wake_pipe("em_kvf", "em_attn_kv_finalize")?;
            let em_rt_pipe = wake_pipe("em_rt", "em_router_tgt")?;
            let ema_stat_pipe = wake_pipe("ema_st", "ema_update_stats_f32")?;
            let step_rms_pipe = wake_pipe("step_r", "step_rms_half")?;
            let sparse_ro_pipe = wake_pipe("spro", "apply_sparse_ro_half")?;

            let arch = ResidualArchitecture::Mhc4;
            let steps = arch.layer_steps();
            let visits = steps.len();
            let layers = MODEL_LAYERS as usize;
            let width = WIDTH as usize;
            let qkv_w = QKV_WIDTH as usize;
            let s_width = routing::SHARED_WIDTH as usize;
            let s_gate = routing::MOE_GATEUP as usize;
            let moe_experts = routing::MOE_EXPERTS as usize;
            let routed_experts = routing::ROUTED_EXPERTS as usize;
            let qkv_elems = width * qkv_w;
            let out_elems = width * width;
            let sg_elems = width * s_gate;
            let sd_elems = s_width * width;
            let rt_elems = width * routed_experts;
            let layer_gate_stride = moe_experts * sg_elems;
            let layer_down_stride = moe_experts * sd_elems;
            let t_rows = t_train as usize;
            let ks = k_samples as usize;

            let weights = CandidateWeights::initialized(
                &runtime,
                model_seed,
                crate::config::ModelInitialization::Mhc4,
                arch,
            )?;
            let policy = baux::semantics::mhc4::Initialization::new();
            let base = runtime.buffer::<u16>(MHC_FULLPARAMS);
            let trial = runtime.buffer::<u16>(MHC_FULLPARAMS);
            let mut spans = Vec::new();
            {
                let cmd = runtime.queue.new_command_buffer();
                let blit = cmd.new_blit_command_encoder();
                let mut byte_off = 0u64;
                for (name, tensor, _) in weights.tensors() {
                    let elems = (tensor.length() / 2) as u32;
                    let scale = policy.proposal_scale(name)?;
                    spans.push(TensorSpan {
                        name,
                        start: (byte_off / 2) as u32,
                        len: elems,
                        scale,
                    });
                    blit.copy_from_buffer(tensor, 0, &base, byte_off, tensor.length());
                    byte_off += tensor.length();
                }
                blit.end_encoding();
                complete(cmd)?;
            }
            let layout = Mhc4Layout::from_weights(&weights, 0);
            drop(weights);

            let span_by = |name: &str| -> Result<TensorSpan, String> {
                spans
                    .iter()
                    .find(|s| s.name == name)
                    .cloned()
                    .ok_or_else(|| format!("missing span {name}"))
            };
            let ro_sp = span_by("embedding_readout")?;
            let qkv_sp = span_by("qkv")?;
            let out_sp = span_by("attention_output")?;
            let gate_sp = span_by("expert_gate_up")?;
            let down_sp = span_by("expert_down")?;
            let router_sp = span_by("router")?;

            let train_decoder =
                decode::Decoder::with_visits(&runtime, train_ctx, use_compact, visits)?;
            let train_scorer =
                block_decode::BlockDecoder::with_architecture(&runtime, train_ctx, arch)?;
            let eval_pair = if use_compact && !skip_eval {
                Some((
                    decode::Decoder::with_visits(&runtime, CONTEXT, false, visits)?,
                    block_decode::BlockDecoder::with_architecture(&runtime, CONTEXT, arch)?,
                ))
            } else {
                None
            };
            let (eval_decoder, eval_scorer) = match &eval_pair {
                Some((d, s)) => (d, s),
                None => (&train_decoder, &train_scorer),
            };

            // Bounded O(1)-memory activation capture buffers (always <= 4096
            // rows, even at 1,048,576 context via compact CSA2 persistent KV
            // streaming!)
            let fwd_acts =
                crate::moe::scorer_replay::ForwardActivations::new(&runtime, visits, chunk_rows);

            // Multi-sample Gumbel readout buffers (K <= 8 samples per chunk
            // row)
            let vocab_tiles = (VOCAB / 64) as usize;
            let sample_partials_buf = runtime.buffer::<[f32; 2]>(c_rows * ks * vocab_tiles);
            let samples_k_buf = runtime.buffer::<u32>(c_rows * ks);

            // Chunk-local GPU scratch for simdgroup_float8x8 Woodbury solves,
            // Direct Target Propagation, O(T*512) PISA Causal EM, and EM Router
            let delta_buf = runtime.buffer::<f32>(c_rows * width);
            let tp_tgt_buf = runtime.buffer::<f32>(c_rows * qkv_w);
            let kv_tgt_buf = runtime.buffer::<f32>(c_rows * 128);
            let act_tgt_buf = runtime.buffer::<f32>(c_rows * width);
            let rt_tgt_buf = runtime.buffer::<f32>(c_rows * routed_experts);
            let u_h_buf = runtime.buffer::<f32>(c_rows * width);
            let a_mat = runtime.buffer::<f32>(width * width);
            let inv_h_mat = runtime.buffer::<f32>(width * width);
            let y_mat = runtime.buffer::<f32>(width * width);
            let t_mat = runtime.buffer::<f32>(width * width);
            let y_next = runtime.buffer::<f32>(width * width);
            let rhs_mat = runtime.buffer::<f32>(qkv_elems);
            let g_inv_mat = runtime.buffer::<f32>(qkv_elems);
            let w_raw_mat = runtime.buffer::<f32>(qkv_elems);

            // Persistent O(1)-memory cross-chunk sufficient-statistic
            // accumulators
            let acc_out_g = per_layer::<f32>(&runtime, layers, out_elems);
            let acc_out_b = per_layer::<f32>(&runtime, layers, out_elems);
            let acc_sd_g = per_layer::<f32>(&runtime, layers, s_width * s_width);
            let acc_sd_b = per_layer::<f32>(&runtime, layers, sd_elems);
            let acc_qkv_g = per_layer::<f32>(&runtime, layers, out_elems);
            let acc_qkv_b = per_layer::<f32>(&runtime, layers, qkv_elems);
            let acc_sg_g = per_layer::<f32>(&runtime, layers, out_elems);
            let acc_sg_b = per_layer::<f32>(&runtime, layers, sg_elems);
            let acc_rt_b = per_layer::<f32>(&runtime, layers, rt_elems);
            let acc_rd_grad = per_layer::<f32>(&runtime, layers, routed_experts * sd_elems);
            let acc_rd_load = per_layer::<u32>(&runtime, layers, routed_experts);

            let ema_out_bufs = per_layer::<f32>(&runtime, layers, out_elems);
            let ema_sd_bufs = per_layer::<f32>(&runtime, layers, sd_elems);
            let ema_qkv_bufs = per_layer::<f32>(&runtime, layers, qkv_elems);
            let ema_sg_bufs = per_layer::<f32>(&runtime, layers, sg_elems);
            let ema_rt_bufs = per_layer::<f32>(&runtime, layers, rt_elems);
            let ema_rd_bufs = per_layer::<u16>(&runtime, layers, routed_experts * sd_elems);
            let ema_ro_buf = runtime.buffer::<u16>(width * VOCAB as usize);
            let part_groups = 128usize;
            let frob_groups = 64usize;
            let part_sq_buf = runtime.buffer::<f32>(part_groups);
            let part_ft_buf = runtime.buffer::<[f32; 2]>(frob_groups);
            let max_uniq = ((ks + 1) * t_rows).min(VOCAB as usize);
            let uniq_tok_buf = runtime.buffer::<u32>(max_uniq);
            let uniq_delta_buf = runtime.buffer::<f32>(max_uniq * width);
            let mut col_v = vec![0.0f32; VOCAB as usize];
            {
                let cmd = runtime.queue.new_command_buffer();
                let blit = cmd.new_blit_command_encoder();
                for b in ema_out_bufs
                    .iter()
                    .chain(ema_sd_bufs.iter())
                    .chain(ema_qkv_bufs.iter())
                    .chain(ema_sg_bufs.iter())
                    .chain(ema_rt_bufs.iter())
                    .chain(ema_rd_bufs.iter())
                    .chain(std::iter::once(&ema_ro_buf))
                {
                    blit.fill_buffer(b, metal::NSRange::new(0, b.length()), 0);
                }
                blit.end_encoding();
                complete(cmd)?;
            }

            let eval_batch = |buf: &BufferRef,
                              batch: &crate::pretrain_data::CausalBatch|
             -> Result<f64, String> {
                eval_scorer.clear_pair();
                let score =
                    eval_scorer.score_batch(&runtime, eval_decoder, layout.view(buf), batch)?;
                Ok(f64::from(score.quality.mean_nll))
            };
            let val_windows: Vec<crate::pretrain_data::CorpusBatch> = (0..4u32)
                .map(|w| val_multi.causal_batch(CONTEXT as usize, sample_seed, w))
                .collect::<Result<Vec<_>, _>>()?;
            let val_shuf_batch = {
                let mut b = val_windows[0].batch.clone();
                let n = b.tokens.len();
                for i in (1..n).rev() {
                    let j = (crate::hash::splitmix64(0x5a17_c0de ^ i as u64) as usize) % (i + 1);
                    b.tokens.swap(i, j);
                }
                b
            };
            let eval_val_suite = |buf: &BufferRef| -> Result<(f64, f64, f64, f64), String> {
                let canon = long::validate(
                    eval_scorer,
                    &runtime,
                    eval_decoder,
                    layout.view(buf),
                    &val_eval,
                    CONTEXT as usize,
                    sample_seed,
                    0,
                )?["nll"]
                    .as_f64()
                    .unwrap_or(f64::NAN);
                let mut sum = 0.0f64;
                let mut w0 = 0.0f64;
                for (wi, vw) in val_windows.iter().enumerate() {
                    let nll = eval_batch(buf, &vw.batch)?;
                    if wi == 0 {
                        w0 = nll;
                    }
                    sum += nll;
                }
                let shuf = eval_batch(buf, &val_shuf_batch)?;
                Ok((canon, sum / val_windows.len() as f64, w0, shuf))
            };
            let eval_knockout = |zero_names: &[&str]| -> Result<f64, String> {
                let cmd = runtime.queue.new_command_buffer();
                let blit = cmd.new_blit_command_encoder();
                blit.copy_from_buffer(&base, 0, &trial, 0, base.length());
                blit.end_encoding();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&zero_pipe);
                enc.set_buffer(0, Some(&trial), 0);
                for sp in &spans {
                    if zero_names.contains(&sp.name) {
                        let arg = SpanArg {
                            start: sp.start,
                            len: sp.len,
                            seed_lo: 0,
                            seed_hi: 0,
                            amp: 0.0,
                        };
                        put(enc, 1, &arg);
                        let tg = 256u64;
                        enc.dispatch_thread_groups(
                            dims(u64::from(sp.len).div_ceil(tg), 1),
                            dims(tg, 1),
                        );
                    }
                }
                enc.end_encoding();
                complete(cmd)?;
                Ok(long::validate(
                    eval_scorer,
                    &runtime,
                    eval_decoder,
                    layout.view(&trial),
                    &val_eval,
                    CONTEXT as usize,
                    sample_seed,
                    0,
                )?["nll"]
                    .as_f64()
                    .unwrap_or(f64::NAN))
            };

            let tg_sg = dims(128, 1);
            let grid_sg = |rows_m: u32, cols_n: u32| {
                dims(
                    u64::from(cols_n).div_ceil(32),
                    u64::from(rows_m).div_ceil(32),
                )
            };

            // Hardware simdgroup_float8x8 Frobenius-initialized Newton-Schulz
            // inverse on any d x d Gram buffer `a_buf` (mutates diagonal +tau)
            let encode_ns_inv =
                |enc: &metal::ComputeCommandEncoderRef, a_buf: &BufferRef, d: u32| {
                    let d_u64 = u64::from(d);
                    let init_arg = WakeArg {
                        t_rows: 0,
                        m_dim: d,
                        n_dim: d,
                        k_dim: frob_groups as u32,
                        ro_start: 0,
                        vocab: 0,
                        accum: 0,
                        scale: ridge_rel,
                    };
                    enc.set_compute_pipeline_state(&frob_pipe);
                    enc.set_buffer(0, Some(a_buf), 0);
                    enc.set_buffer(1, Some(&part_ft_buf), 0);
                    put(enc, 2, &init_arg);
                    enc.dispatch_thread_groups(dims(frob_groups as u64, 1), dims(256, 1));
                    enc.set_compute_pipeline_state(&init_ns_pipe);
                    enc.set_buffer(0, Some(a_buf), 0);
                    enc.set_buffer(1, Some(&y_mat), 0);
                    enc.set_buffer(2, Some(&part_ft_buf), 0);
                    put(enc, 3, &init_arg);
                    let total = d_u64 * d_u64;
                    enc.dispatch_thread_groups(dims(total.div_ceil(256), 1), dims(256, 1));
                    let gemm_arg = WakeArg {
                        t_rows: 0,
                        m_dim: d,
                        n_dim: d,
                        k_dim: d,
                        ro_start: 0,
                        vocab: 0,
                        accum: 0,
                        scale: 1.0,
                    };
                    let g_sq = grid_sg(d, d);
                    for it in 0..ns_iters {
                        let (y_src, y_dst) = if it % 2 == 0 {
                            (&y_mat, &y_next)
                        } else {
                            (&y_next, &y_mat)
                        };
                        enc.set_compute_pipeline_state(&gemm_pipe);
                        enc.set_buffer(0, Some(a_buf), 0);
                        enc.set_buffer(1, Some(y_src), 0);
                        enc.set_buffer(2, Some(&t_mat), 0);
                        put(enc, 3, &gemm_arg);
                        enc.dispatch_thread_groups(g_sq, tg_sg);

                        enc.set_compute_pipeline_state(&ns_two_pipe);
                        enc.set_buffer(0, Some(&t_mat), 0);
                        enc.set_bytes(1, 4, std::ptr::from_ref(&d).cast());
                        enc.dispatch_thread_groups(dims(total.div_ceil(256), 1), dims(256, 1));

                        enc.set_compute_pipeline_state(&gemm_pipe);
                        enc.set_buffer(0, Some(y_src), 0);
                        enc.set_buffer(1, Some(&t_mat), 0);
                        enc.set_buffer(2, Some(y_dst), 0);
                        put(enc, 3, &gemm_arg);
                        enc.dispatch_thread_groups(g_sq, tg_sg);
                    }
                };
            let inv_buf = if ns_iters % 2 == 0 { &y_mat } else { &y_next };

            let (vc0, vm0, vw0, vs0) = if skip_eval {
                (13.0, 13.0, 13.0, 13.0)
            } else {
                eval_val_suite(&base)?
            };
            let t_all = Instant::now();
            println!(
                "Wake-Sleep Gauss-Newton Target Propagation (PISA O(T log T), 0 FD, 0 derivatives, 0 W^T)"
            );
            println!(
                "Model: 265.6M mhc4 | T={t_train} (chunks={num_chunks}x{chunk_rows}, compact_kv={use_compact}) K={k_samples} | TP={use_tp} Direct={direct_tp} \
                 EmAttn={use_em_attn} Routed={use_routed} Router={use_router} | lr_ro={lr_ro} \
                 lr_core={lr_core} lr_tp={lr_tp} lr_rd={lr_routed} lr_rt={lr_router} \
                 ridge={ridge_rel} ns={ns_iters}"
            );
            println!(
                "round | ms/step |  tok/s | train  | val(4096) | 4-win  | shuffled | ctx gain | \
                 sample% | attn_ko | moe_ko | elapsed"
            );
            println!(
                "------+---------+--------+--------+-----------+--------+----------+----------+----\
                 -----+---------+--------+--------"
            );
            println!(
                "{:>5} | {:>7.1} | {:>6.0} | {:>6.3} | {:>9.4} | {:>6.3} | {:>8.4} | {:>+8.4} | \
                 {:>6.2}% | {:>+7.3} | {:>+6.3} | {:>6.1}s",
                0,
                0.0,
                0.0,
                vc0,
                vc0,
                vm0,
                vs0,
                vs0 - vw0,
                0.0,
                0.0,
                0.0,
                0.0
            );

            let mut tok_slot = vec![u32::MAX; VOCAB as usize];
            let mut sum_ms = 0.0f64;
            let mut nll_ema = vc0;
            let mut l_ref_cur = vc0 as f32;
            let inv_t = 1.0f32 / t_rows as f32;
            let inv_k = 1.0f32 / ks as f32;
            let inv_chunk = 1.0f32 / c_rows as f32;

            for round in 1..=rounds {
                let t_r = Instant::now();
                let prog = (round as f32 - 1.0) / (rounds.max(1) as f32);
                let eta_cur =
                    0.08f32 + 0.92f32 * 0.5f32 * (1.0f32 + (std::f32::consts::PI * prog).cos());
                let tr_b = train_set.causal_batch(t_rows, sample_seed, round)?;
                crate::apple_gpu::slice_mut::<u32>(&train_scorer.buffers.tokens, t_rows)?
                    .copy_from_slice(&tr_b.batch.tokens[..t_rows]);
                crate::apple_gpu::slice_mut::<u32>(&train_scorer.buffers.labels, t_rows)?
                    .copy_from_slice(&tr_b.batch.labels[..t_rows]);

                let mut n_uniq = 0usize;
                let mut matches = 0usize;
                let mut u_sq_sum = 0.0f64;
                let mut loss_sum = 0.0f64;
                let u_toks = unsafe {
                    std::slice::from_raw_parts_mut(uniq_tok_buf.contents().cast::<u32>(), max_uniq)
                };
                let u_deltas = unsafe {
                    std::slice::from_raw_parts_mut(
                        uniq_delta_buf.contents().cast::<f32>(),
                        max_uniq * width,
                    )
                };

                // Stream over chunks of <= 4096 rows in O(1) activation memory.
                // For T > 4096 (e.g. 64K / 1M), persistent CSA2 KV + binary
                // tree retain exact causal context across all prior chunks.
                let cache_opt = use_compact.then_some(train_decoder.cache());
                let beta_c = if round == 1 { 0.0f32 } else { 0.80f32 };

                for chunk in 0..num_chunks {
                    let row_start = chunk * chunk_rows;
                    let tok_byte_off = u64::from(row_start) * 4;
                    crate::apple_gpu::slice_mut::<u64>(&train_scorer.seeds, 1)?[0] =
                        crate::hash::splitmix64(
                            sample_seed
                                ^ (u64::from(round) << 16 | u64::from(chunk))
                                    .wrapping_mul(0x9e37_79b9_7f4a_7c15),
                        );

                    let cmd = runtime.queue.new_command_buffer();
                    let row_view = layout.view(&base);
                    crate::moe::scorer_replay::capture_forward(
                        cmd,
                        &train_scorer.pipelines,
                        &train_scorer.tensorops,
                        &train_scorer.pisa,
                        &train_scorer.buffers,
                        row_view,
                        row_start,
                        chunk_rows,
                        cache_opt,
                        &fwd_acts,
                    )?;

                    // 1. Single-pass K-sample Metal 4 Gumbel readout + exact NLL
                    let loss_partials = train_scorer.buffers.loss_partials()?;
                    let ws_shape = WakeSampleShape {
                        rows: chunk_rows,
                        vocab: VOCAB,
                        k_samples,
                        reserved: 0,
                    };
                    let tiles_u32 = VOCAB / 64;
                    let enc = cmd.new_compute_command_encoder();
                    enc.set_compute_pipeline_state(&sample_tiles_pipe);
                    enc.set_buffer(0, Some(&train_scorer.buffers.normalized), 0);
                    enc.set_buffer(1, Some(row_view.buffer), row_view.readout);
                    enc.set_buffer(2, Some(&sample_partials_buf), 0);
                    put(enc, 3, &ws_shape);
                    enc.set_buffer(4, Some(&train_scorer.seeds), 0);
                    enc.set_buffer(5, Some(&train_scorer.buffers.labels), tok_byte_off);
                    enc.set_buffer(6, Some(loss_partials), 0);
                    enc.dispatch_thread_groups(
                        dims(u64::from(tiles_u32), u64::from(chunk_rows.div_ceil(128))),
                        tg_sg,
                    );
                    enc.set_compute_pipeline_state(&sample_reduce_pipe);
                    enc.set_buffer(0, Some(&sample_partials_buf), 0);
                    enc.set_buffer(1, Some(&samples_k_buf), 0);
                    put(enc, 2, &ws_shape);
                    enc.dispatch_thread_groups(
                        dims(u64::from(chunk_rows), u64::from(k_samples)),
                        tg_sg,
                    );
                    enc.set_compute_pipeline_state(&train_scorer.pipelines.readout_loss_reduce);
                    enc.set_buffer(0, Some(loss_partials), 0);
                    enc.set_buffer(1, Some(&train_scorer.buffers.losses), tok_byte_off);
                    enc.set_bytes(2, 4, std::ptr::from_ref(&tiles_u32).cast());
                    enc.dispatch_thread_groups(dims(u64::from(chunk_rows), 1), tg_sg);

                    // 2. Chunk-local K-sample tangent residual Delta^perp & U_H
                    let d_arg = WakeArg {
                        t_rows: chunk_rows,
                        m_dim: WIDTH,
                        n_dim: WIDTH,
                        k_dim: k_samples,
                        ro_start: ro_sp.start,
                        vocab: VOCAB,
                        accum: 0,
                        scale: l_ref_cur,
                    };
                    enc.set_compute_pipeline_state(&delta_pipe);
                    enc.set_buffer(0, Some(&base), 0);
                    enc.set_buffer(1, Some(&fwd_acts.x_ro), 0);
                    enc.set_buffer(2, Some(&train_scorer.buffers.labels), tok_byte_off);
                    enc.set_buffer(3, Some(&samples_k_buf), 0);
                    enc.set_buffer(4, Some(&train_scorer.buffers.losses), tok_byte_off);
                    enc.set_buffer(5, Some(&delta_buf), 0);
                    put(enc, 6, &d_arg);
                    enc.dispatch_thread_groups(dims(u64::from(chunk_rows), 1), dims(256, 1));

                    let gh_arg = WakeArg {
                        t_rows: chunk_rows,
                        m_dim: WIDTH,
                        n_dim: WIDTH,
                        k_dim: WIDTH,
                        ro_start: 0,
                        vocab: 0,
                        accum: 0,
                        scale: inv_chunk,
                    };
                    enc.set_compute_pipeline_state(&gram_pipe);
                    enc.set_buffer(0, Some(&fwd_acts.x_ro), 0);
                    enc.set_buffer(1, Some(&a_mat), 0);
                    put(enc, 2, &gh_arg);
                    enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                    encode_ns_inv(enc, &a_mat, WIDTH);
                    let wh_arg = WakeArg {
                        scale: whiten_alpha,
                        ..gh_arg
                    };
                    enc.set_compute_pipeline_state(&whiten_pipe);
                    enc.set_buffer(0, Some(&fwd_acts.x_ro), 0);
                    enc.set_buffer(1, Some(inv_buf), 0);
                    enc.set_buffer(2, Some(&u_h_buf), 0);
                    put(enc, 3, &wh_arg);
                    enc.dispatch_thread_groups(grid_sg(chunk_rows, WIDTH), tg_sg);
                    if direct_tp {
                        enc.end_encoding();
                        let blit = cmd.new_blit_command_encoder();
                        blit.copy_from_buffer(inv_buf, 0, &inv_h_mat, 0, inv_h_mat.length());
                        blit.end_encoding();
                    }
                    let enc = if direct_tp {
                        cmd.new_compute_command_encoder()
                    } else {
                        enc
                    };

                    // 3. Accumulate sufficient statistics (Gram & Cross-Cov) for ALL 5 layers
                    for l in 0..layers {
                        // 3a. attention_output[l] [512, 512]
                        let mut first_a = chunk == 0;
                        for (vi, st) in steps.iter().enumerate() {
                            if st.layer as usize != l {
                                continue;
                            }
                            let g_arg = WakeArg {
                                t_rows: chunk_rows,
                                m_dim: WIDTH,
                                n_dim: WIDTH,
                                k_dim: WIDTH,
                                ro_start: 0,
                                vocab: 0,
                                accum: u32::from(!first_a),
                                scale: inv_t,
                            };
                            enc.set_compute_pipeline_state(&gram_pipe);
                            enc.set_buffer(0, Some(&fwd_acts.x_out[vi]), 0);
                            enc.set_buffer(1, Some(&acc_out_g[l]), 0);
                            put(enc, 2, &g_arg);
                            enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                            enc.set_compute_pipeline_state(&cross_pipe);
                            enc.set_buffer(0, Some(&fwd_acts.x_out[vi]), 0);
                            enc.set_buffer(1, Some(&delta_buf), 0);
                            enc.set_buffer(2, Some(&acc_out_b[l]), 0);
                            put(enc, 3, &g_arg);
                            enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                            first_a = false;
                        }

                        // 3b. shared_down[l] [256, 512]
                        let mut first_d = chunk == 0;
                        for (vi, st) in steps.iter().enumerate() {
                            if st.layer as usize != l {
                                continue;
                            }
                            let g_arg = WakeArg {
                                t_rows: chunk_rows,
                                m_dim: routing::SHARED_WIDTH,
                                n_dim: WIDTH,
                                k_dim: routing::SHARED_WIDTH,
                                ro_start: 0,
                                vocab: 0,
                                accum: u32::from(!first_d),
                                scale: inv_t,
                            };
                            enc.set_compute_pipeline_state(&gram_pipe);
                            enc.set_buffer(0, Some(&fwd_acts.x_sdown[vi]), 0);
                            enc.set_buffer(1, Some(&acc_sd_g[l]), 0);
                            put(enc, 2, &g_arg);
                            enc.dispatch_thread_groups(
                                grid_sg(routing::SHARED_WIDTH, routing::SHARED_WIDTH),
                                tg_sg,
                            );
                            enc.set_compute_pipeline_state(&cross_pipe);
                            enc.set_buffer(0, Some(&fwd_acts.x_sdown[vi]), 0);
                            enc.set_buffer(1, Some(&delta_buf), 0);
                            enc.set_buffer(2, Some(&acc_sd_b[l]), 0);
                            put(enc, 3, &g_arg);
                            enc.dispatch_thread_groups(
                                grid_sg(routing::SHARED_WIDTH, WIDTH),
                                tg_sg,
                            );
                            first_d = false;
                        }

                        // 3b'. ALL 64 routed MoE expert_down[l, 1..65]
                        if use_routed {
                            let mut first_r = chunk == 0;
                            for (vi, st) in steps.iter().enumerate() {
                                if st.layer as usize != l {
                                    continue;
                                }
                                let rd_arg = WakeArg {
                                    t_rows: chunk_rows,
                                    m_dim: routing::SHARED_WIDTH,
                                    n_dim: WIDTH,
                                    k_dim: routing::ROUTED_EXPERTS,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: u32::from(!first_r),
                                    scale: 1.0,
                                };
                                enc.set_compute_pipeline_state(&rdown_grad_pipe);
                                enc.set_buffer(0, Some(&fwd_acts.r_act[vi]), 0);
                                enc.set_buffer(1, Some(&fwd_acts.r_off[vi]), 0);
                                enc.set_buffer(2, Some(&fwd_acts.r_load[vi]), 0);
                                enc.set_buffer(3, Some(&fwd_acts.r_tok[vi]), 0);
                                enc.set_buffer(4, Some(&fwd_acts.r_wt[vi]), 0);
                                enc.set_buffer(5, Some(&delta_buf), 0);
                                enc.set_buffer(6, Some(&acc_rd_grad[l]), 0);
                                enc.set_buffer(7, Some(&acc_rd_load[l]), 0);
                                put(enc, 8, &rd_arg);
                                enc.dispatch_thread_groups(
                                    metal::MTLSize {
                                        width: u64::from(WIDTH).div_ceil(32),
                                        height: u64::from(routing::SHARED_WIDTH).div_ceil(32),
                                        depth: u64::from(routing::ROUTED_EXPERTS),
                                    },
                                    tg_sg,
                                );
                                first_r = false;
                            }
                        }

                        if use_tp {
                            // 3c. O(T * 512) PISA-Aligned Causal EM Attention
                            // (Q/K/V) on qkv[l]
                            if use_em_attn {
                                let mut first_q = chunk == 0;
                                for (vi, st) in steps.iter().enumerate() {
                                    if st.layer as usize != l {
                                        continue;
                                    }
                                    let g_o = WakeArg {
                                        t_rows: chunk_rows,
                                        m_dim: WIDTH,
                                        n_dim: WIDTH,
                                        k_dim: WIDTH,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: 0,
                                        scale: inv_chunk,
                                    };
                                    let src_o: &BufferRef = if direct_tp {
                                        &fwd_acts.x_ro
                                    } else {
                                        &fwd_acts.y_proj[vi]
                                    };
                                    if !direct_tp {
                                        enc.set_compute_pipeline_state(&gram_pipe);
                                        enc.set_buffer(0, Some(src_o), 0);
                                        enc.set_buffer(1, Some(&a_mat), 0);
                                        put(enc, 2, &g_o);
                                        enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                                    }
                                    enc.set_compute_pipeline_state(&cross_hh_pipe);
                                    enc.set_buffer(0, Some(src_o), 0);
                                    enc.set_buffer(1, Some(&fwd_acts.x_out[vi]), 0);
                                    enc.set_buffer(2, Some(&rhs_mat), 0);
                                    put(enc, 3, &g_o);
                                    enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                                    let tp_inv_o: &BufferRef = if direct_tp {
                                        &inv_h_mat
                                    } else {
                                        encode_ns_inv(enc, &a_mat, WIDTH);
                                        inv_buf
                                    };
                                    let mul_o = WakeArg {
                                        t_rows: 0,
                                        m_dim: WIDTH,
                                        n_dim: WIDTH,
                                        k_dim: WIDTH,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: 0,
                                        scale: 1.0,
                                    };
                                    enc.set_compute_pipeline_state(&gemm_pipe);
                                    enc.set_buffer(0, Some(tp_inv_o), 0);
                                    enc.set_buffer(1, Some(&rhs_mat), 0);
                                    enc.set_buffer(2, Some(&g_inv_mat), 0);
                                    put(enc, 3, &mul_o);
                                    enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                                    let proj_o = WakeArg {
                                        t_rows: chunk_rows,
                                        m_dim: chunk_rows,
                                        n_dim: WIDTH,
                                        k_dim: WIDTH,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: 0,
                                        scale: 1.0,
                                    };
                                    enc.set_compute_pipeline_state(&gemm_pipe);
                                    enc.set_buffer(0, Some(&delta_buf), 0);
                                    enc.set_buffer(1, Some(&g_inv_mat), 0);
                                    enc.set_buffer(2, Some(&act_tgt_buf), 0);
                                    put(enc, 3, &proj_o);
                                    enc.dispatch_thread_groups(grid_sg(chunk_rows, WIDTH), tg_sg);

                                    // PISA-Aligned O(T * 512) Causal EM: reads
                                    // exact 8 selected blocks from
                                    // fwd_acts.pisa_blocks[vi] & either local
                                    // y_qkv or the persistent 1M CSA2 KV cache!
                                    let csa_reuse =
                                        use_compact && matches!(st.execution, 1 | 3 | 5 | 6);
                                    let (kv_ref, kv_stride, kv_col_offset): (&BufferRef, u32, u32) =
                                        if use_compact {
                                            let anchor = match st.execution {
                                                1 => 0,
                                                3 => 2,
                                                5 | 6 => 4,
                                                _ => st.execution,
                                            }
                                                as usize;
                                            (
                                                train_decoder.cache()[anchor]
                                                    .kv
                                                    .as_ref()
                                                    .expect("compact cache kv"),
                                                128,
                                                0,
                                            )
                                        } else {
                                            (&fwd_acts.y_qkv[vi], QKV_WIDTH, WIDTH)
                                        };
                                    let scatter_kv = u32::from(!csa_reuse);
                                    if scatter_kv != 0 {
                                        let kv_len = chunk_rows * 128;
                                        enc.set_compute_pipeline_state(&zero_f32_pipe);
                                        enc.set_buffer(0, Some(&kv_tgt_buf), 0);
                                        enc.set_bytes(1, 4, std::ptr::from_ref(&kv_len).cast());
                                        enc.dispatch_thread_groups(
                                            dims(u64::from(kv_len).div_ceil(256), 1),
                                            dims(256, 1),
                                        );
                                    }
                                    let em_arg = EmPisaArg {
                                        row_start,
                                        chunk_rows,
                                        kv_stride,
                                        kv_col_offset,
                                        scatter_kv,
                                        reserved: 0,
                                    };
                                    enc.set_compute_pipeline_state(&em_pisa_pipe);
                                    enc.set_buffer(0, Some(&fwd_acts.y_qkv[vi]), 0);
                                    enc.set_buffer(1, Some(kv_ref), 0);
                                    enc.set_buffer(2, Some(&fwd_acts.pisa_blocks[vi]), 0);
                                    enc.set_buffer(3, Some(&act_tgt_buf), 0);
                                    enc.set_buffer(4, Some(&train_scorer.buffers.rope), 0);
                                    enc.set_buffer(5, Some(&tp_tgt_buf), 0);
                                    enc.set_buffer(6, Some(&kv_tgt_buf), 0);
                                    put(enc, 7, &em_arg);
                                    enc.dispatch_thread_groups(
                                        dims(u64::from(chunk_rows), 1),
                                        dims(256, 1),
                                    );
                                    enc.set_compute_pipeline_state(&em_kv_fin_pipe);
                                    enc.set_buffer(0, Some(&kv_tgt_buf), 0);
                                    enc.set_buffer(1, Some(&train_scorer.buffers.rope), 0);
                                    enc.set_buffer(2, Some(&tp_tgt_buf), 0);
                                    put(enc, 3, &em_arg);
                                    enc.dispatch_thread_groups(
                                        dims(u64::from(chunk_rows), 1),
                                        dims(32, 1),
                                    );
                                    let g_q = WakeArg {
                                        t_rows: chunk_rows,
                                        m_dim: WIDTH,
                                        n_dim: QKV_WIDTH,
                                        k_dim: WIDTH,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: u32::from(!first_q),
                                        scale: inv_t,
                                    };
                                    enc.set_compute_pipeline_state(&gram_pipe);
                                    enc.set_buffer(0, Some(&fwd_acts.x_qkv[vi]), 0);
                                    enc.set_buffer(1, Some(&acc_qkv_g[l]), 0);
                                    put(enc, 2, &g_q);
                                    enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                                    enc.set_compute_pipeline_state(&cross_pipe);
                                    enc.set_buffer(0, Some(&fwd_acts.x_qkv[vi]), 0);
                                    enc.set_buffer(1, Some(&tp_tgt_buf), 0);
                                    enc.set_buffer(2, Some(&acc_qkv_b[l]), 0);
                                    put(enc, 3, &g_q);
                                    enc.dispatch_thread_groups(grid_sg(WIDTH, QKV_WIDTH), tg_sg);
                                    first_q = false;
                                }
                            } else {
                                let inv_q_arg = WakeArg {
                                    t_rows: 0,
                                    m_dim: WIDTH,
                                    n_dim: QKV_WIDTH,
                                    k_dim: WIDTH,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: 0,
                                    scale: 1.0,
                                };
                                let mut first_p = true;
                                for (vi, st) in steps.iter().enumerate() {
                                    if st.layer as usize != l {
                                        continue;
                                    }
                                    let g_p = WakeArg {
                                        t_rows: chunk_rows,
                                        m_dim: WIDTH,
                                        n_dim: QKV_WIDTH,
                                        k_dim: WIDTH,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: u32::from(!first_p),
                                        scale: inv_chunk,
                                    };
                                    let src_y: &BufferRef = if direct_tp {
                                        &fwd_acts.x_ro
                                    } else {
                                        &fwd_acts.y_proj[vi]
                                    };
                                    if !direct_tp {
                                        enc.set_compute_pipeline_state(&gram_pipe);
                                        enc.set_buffer(0, Some(src_y), 0);
                                        enc.set_buffer(1, Some(&a_mat), 0);
                                        put(enc, 2, &g_p);
                                        enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                                    }
                                    enc.set_compute_pipeline_state(&cross_hh_pipe);
                                    enc.set_buffer(0, Some(src_y), 0);
                                    enc.set_buffer(1, Some(&fwd_acts.y_qkv[vi]), 0);
                                    enc.set_buffer(2, Some(&rhs_mat), 0);
                                    put(enc, 3, &g_p);
                                    enc.dispatch_thread_groups(grid_sg(WIDTH, QKV_WIDTH), tg_sg);
                                    first_p = false;
                                }
                                let tp_inv_q: &BufferRef = if direct_tp {
                                    &inv_h_mat
                                } else {
                                    encode_ns_inv(enc, &a_mat, WIDTH);
                                    inv_buf
                                };
                                enc.set_compute_pipeline_state(&gemm_pipe);
                                enc.set_buffer(0, Some(tp_inv_q), 0);
                                enc.set_buffer(1, Some(&rhs_mat), 0);
                                enc.set_buffer(2, Some(&g_inv_mat), 0);
                                put(enc, 3, &inv_q_arg);
                                enc.dispatch_thread_groups(grid_sg(WIDTH, QKV_WIDTH), tg_sg);
                                let proj_q = WakeArg {
                                    t_rows: chunk_rows,
                                    m_dim: chunk_rows,
                                    n_dim: QKV_WIDTH,
                                    k_dim: WIDTH,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: 0,
                                    scale: 1.0,
                                };
                                enc.set_compute_pipeline_state(&gemm_pipe);
                                enc.set_buffer(0, Some(&delta_buf), 0);
                                enc.set_buffer(1, Some(&g_inv_mat), 0);
                                enc.set_buffer(2, Some(&tp_tgt_buf), 0);
                                put(enc, 3, &proj_q);
                                enc.dispatch_thread_groups(grid_sg(chunk_rows, QKV_WIDTH), tg_sg);
                                enc.set_compute_pipeline_state(&mask_qkv_pipe);
                                enc.set_buffer(0, Some(&tp_tgt_buf), 0);
                                put(enc, 1, &proj_q);
                                enc.dispatch_thread_groups(
                                    dims(((c_rows * qkv_w) as u64).div_ceil(256), 1),
                                    dims(256, 1),
                                );
                                let mut first_q = chunk == 0;
                                for (vi, st) in steps.iter().enumerate() {
                                    if st.layer as usize != l {
                                        continue;
                                    }
                                    let g_q = WakeArg {
                                        t_rows: chunk_rows,
                                        m_dim: WIDTH,
                                        n_dim: QKV_WIDTH,
                                        k_dim: WIDTH,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: u32::from(!first_q),
                                        scale: inv_t,
                                    };
                                    enc.set_compute_pipeline_state(&gram_pipe);
                                    enc.set_buffer(0, Some(&fwd_acts.x_qkv[vi]), 0);
                                    enc.set_buffer(1, Some(&acc_qkv_g[l]), 0);
                                    put(enc, 2, &g_q);
                                    enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                                    enc.set_compute_pipeline_state(&cross_pipe);
                                    enc.set_buffer(0, Some(&fwd_acts.x_qkv[vi]), 0);
                                    enc.set_buffer(1, Some(&tp_tgt_buf), 0);
                                    enc.set_buffer(2, Some(&acc_qkv_b[l]), 0);
                                    put(enc, 3, &g_q);
                                    enc.dispatch_thread_groups(grid_sg(WIDTH, QKV_WIDTH), tg_sg);
                                    first_q = false;
                                }
                            }

                            // 3d. Statistical Gauss-Newton TP on
                            // shared_gate_up[l]
                            let mut first_s = true;
                            for (vi, st) in steps.iter().enumerate() {
                                if st.layer as usize != l {
                                    continue;
                                }
                                let g_s = WakeArg {
                                    t_rows: chunk_rows,
                                    m_dim: WIDTH,
                                    n_dim: routing::SHARED_WIDTH,
                                    k_dim: WIDTH,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: u32::from(!first_s),
                                    scale: inv_chunk,
                                };
                                let src_s: &BufferRef = if direct_tp {
                                    &fwd_acts.x_ro
                                } else {
                                    &fwd_acts.y_sdown[vi]
                                };
                                if !direct_tp {
                                    enc.set_compute_pipeline_state(&gram_pipe);
                                    enc.set_buffer(0, Some(src_s), 0);
                                    enc.set_buffer(1, Some(&a_mat), 0);
                                    put(enc, 2, &g_s);
                                    enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                                }
                                enc.set_compute_pipeline_state(&cross_hh_pipe);
                                enc.set_buffer(0, Some(src_s), 0);
                                enc.set_buffer(1, Some(&fwd_acts.x_sdown[vi]), 0);
                                enc.set_buffer(2, Some(&rhs_mat), 0);
                                put(enc, 3, &g_s);
                                enc.dispatch_thread_groups(
                                    grid_sg(WIDTH, routing::SHARED_WIDTH),
                                    tg_sg,
                                );
                                first_s = false;
                            }
                            let tp_inv_s: &BufferRef = if direct_tp {
                                &inv_h_mat
                            } else {
                                encode_ns_inv(enc, &a_mat, WIDTH);
                                inv_buf
                            };
                            let inv_s_arg = WakeArg {
                                t_rows: 0,
                                m_dim: WIDTH,
                                n_dim: routing::SHARED_WIDTH,
                                k_dim: WIDTH,
                                ro_start: 0,
                                vocab: 0,
                                accum: 0,
                                scale: 1.0,
                            };
                            enc.set_compute_pipeline_state(&gemm_pipe);
                            enc.set_buffer(0, Some(tp_inv_s), 0);
                            enc.set_buffer(1, Some(&rhs_mat), 0);
                            enc.set_buffer(2, Some(&g_inv_mat), 0);
                            put(enc, 3, &inv_s_arg);
                            enc.dispatch_thread_groups(
                                grid_sg(WIDTH, routing::SHARED_WIDTH),
                                tg_sg,
                            );
                            let proj_s = WakeArg {
                                t_rows: 0,
                                m_dim: chunk_rows,
                                n_dim: routing::SHARED_WIDTH,
                                k_dim: WIDTH,
                                ro_start: 0,
                                vocab: 0,
                                accum: 0,
                                scale: 1.0,
                            };
                            enc.set_compute_pipeline_state(&gemm_pipe);
                            enc.set_buffer(0, Some(&delta_buf), 0);
                            enc.set_buffer(1, Some(&g_inv_mat), 0);
                            enc.set_buffer(2, Some(&act_tgt_buf), 0);
                            put(enc, 3, &proj_s);
                            enc.dispatch_thread_groups(
                                grid_sg(chunk_rows, routing::SHARED_WIDTH),
                                tg_sg,
                            );
                            let mut first_g = chunk == 0;
                            for (vi, st) in steps.iter().enumerate() {
                                if st.layer as usize != l {
                                    continue;
                                }
                                let exp_arg = WakeArg {
                                    t_rows: chunk_rows,
                                    m_dim: WIDTH,
                                    n_dim: routing::MOE_GATEUP,
                                    k_dim: WIDTH,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: 0,
                                    scale: 1.0,
                                };
                                enc.set_compute_pipeline_state(&expand_sg_pipe);
                                enc.set_buffer(0, Some(&act_tgt_buf), 0);
                                enc.set_buffer(1, Some(&fwd_acts.x_sdown[vi]), 0);
                                enc.set_buffer(2, Some(&tp_tgt_buf), 0);
                                put(enc, 3, &exp_arg);
                                enc.dispatch_thread_groups(
                                    dims(((c_rows * s_gate) as u64).div_ceil(256), 1),
                                    dims(256, 1),
                                );
                                let g_g = WakeArg {
                                    t_rows: chunk_rows,
                                    m_dim: WIDTH,
                                    n_dim: routing::MOE_GATEUP,
                                    k_dim: WIDTH,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: u32::from(!first_g),
                                    scale: inv_t,
                                };
                                enc.set_compute_pipeline_state(&gram_pipe);
                                enc.set_buffer(0, Some(&fwd_acts.x_moe[vi]), 0);
                                enc.set_buffer(1, Some(&acc_sg_g[l]), 0);
                                put(enc, 2, &g_g);
                                enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                                enc.set_compute_pipeline_state(&cross_pipe);
                                enc.set_buffer(0, Some(&fwd_acts.x_moe[vi]), 0);
                                enc.set_buffer(1, Some(&tp_tgt_buf), 0);
                                enc.set_buffer(2, Some(&acc_sg_b[l]), 0);
                                put(enc, 3, &g_g);
                                enc.dispatch_thread_groups(
                                    grid_sg(WIDTH, routing::MOE_GATEUP),
                                    tg_sg,
                                );
                                first_g = false;
                            }

                            // 3e. EM Posterior MoE Router sufficient stats
                            if use_router {
                                let mut first_rt = chunk == 0;
                                for (vi, st) in steps.iter().enumerate() {
                                    if st.layer as usize != l {
                                        continue;
                                    }
                                    let rt_t_arg = WakeArg {
                                        t_rows: chunk_rows,
                                        m_dim: WIDTH,
                                        n_dim: routing::ROUTED_EXPERTS,
                                        k_dim: WIDTH,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: 0,
                                        scale: 1.0,
                                    };
                                    enc.set_compute_pipeline_state(&em_rt_pipe);
                                    enc.set_buffer(0, Some(&fwd_acts.r_out[vi]), 0);
                                    enc.set_buffer(1, Some(&fwd_acts.r_rows[vi]), 0);
                                    enc.set_buffer(2, Some(&fwd_acts.r_exp[vi]), 0);
                                    enc.set_buffer(3, Some(&fwd_acts.r_rwt[vi]), 0);
                                    enc.set_buffer(4, Some(&delta_buf), 0);
                                    enc.set_buffer(5, Some(&rt_tgt_buf), 0);
                                    put(enc, 6, &rt_t_arg);
                                    enc.dispatch_thread_groups(
                                        dims(u64::from(chunk_rows), 1),
                                        tg_sg,
                                    );
                                    let g_rt = WakeArg {
                                        t_rows: chunk_rows,
                                        m_dim: WIDTH,
                                        n_dim: routing::ROUTED_EXPERTS,
                                        k_dim: WIDTH,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: u32::from(!first_rt),
                                        scale: inv_t,
                                    };
                                    enc.set_compute_pipeline_state(&cross_pipe);
                                    enc.set_buffer(0, Some(&fwd_acts.x_moe[vi]), 0);
                                    enc.set_buffer(1, Some(&rt_tgt_buf), 0);
                                    enc.set_buffer(2, Some(&acc_rt_b[l]), 0);
                                    put(enc, 3, &g_rt);
                                    enc.dispatch_thread_groups(
                                        grid_sg(WIDTH, routing::ROUTED_EXPERTS),
                                        tg_sg,
                                    );
                                    first_rt = false;
                                }
                            }
                        }
                    }

                    // On the final chunk, solve Newton-Schulz & update all 5
                    // layers in the SAME command buffer (zero extra GPU syncs
                    // for T <= 4096!)
                    if chunk + 1 == num_chunks {
                        for l in 0..layers {
                            // Update attention_output[l]
                            encode_ns_inv(enc, &acc_out_g[l], WIDTH);
                            let mul_arg = WakeArg {
                                t_rows: 0,
                                m_dim: WIDTH,
                                n_dim: WIDTH,
                                k_dim: WIDTH,
                                ro_start: 0,
                                vocab: 0,
                                accum: 0,
                                scale: 1.0,
                            };
                            enc.set_compute_pipeline_state(&gemm_pipe);
                            enc.set_buffer(0, Some(inv_buf), 0);
                            enc.set_buffer(1, Some(&acc_out_b[l]), 0);
                            enc.set_buffer(2, Some(&w_raw_mat), 0);
                            put(enc, 3, &mul_arg);
                            enc.dispatch_thread_groups(grid_sg(WIDTH, WIDTH), tg_sg);
                            let ema_arg = WakeArg {
                                t_rows: 0,
                                m_dim: out_elems as u32,
                                n_dim: 0,
                                k_dim: part_groups as u32,
                                ro_start: 0,
                                vocab: 0,
                                accum: 0,
                                scale: beta_c,
                            };
                            enc.set_compute_pipeline_state(&ema_stat_pipe);
                            enc.set_buffer(0, Some(&w_raw_mat), 0);
                            enc.set_buffer(1, Some(&ema_out_bufs[l]), 0);
                            enc.set_buffer(2, Some(&part_sq_buf), 0);
                            put(enc, 3, &ema_arg);
                            enc.dispatch_thread_groups(dims(part_groups as u64, 1), dims(256, 1));
                            let st_arg = WakeArg {
                                t_rows: 0,
                                m_dim: out_elems as u32,
                                n_dim: 0,
                                k_dim: part_groups as u32,
                                ro_start: out_sp.start + (l * out_elems) as u32,
                                vocab: 0,
                                accum: 0,
                                scale: eta_cur * lr_core * out_sp.scale,
                            };
                            enc.set_compute_pipeline_state(&step_rms_pipe);
                            enc.set_buffer(0, Some(&base), 0);
                            enc.set_buffer(1, Some(&ema_out_bufs[l]), 0);
                            enc.set_buffer(2, Some(&part_sq_buf), 0);
                            put(enc, 3, &st_arg);
                            enc.dispatch_thread_groups(
                                dims((out_elems as u64).div_ceil(256), 1),
                                dims(256, 1),
                            );

                            // Update shared_down[l]
                            encode_ns_inv(enc, &acc_sd_g[l], routing::SHARED_WIDTH);
                            let mul_d = WakeArg {
                                t_rows: 0,
                                m_dim: routing::SHARED_WIDTH,
                                n_dim: WIDTH,
                                k_dim: routing::SHARED_WIDTH,
                                ro_start: 0,
                                vocab: 0,
                                accum: 0,
                                scale: 1.0,
                            };
                            enc.set_compute_pipeline_state(&gemm_pipe);
                            enc.set_buffer(0, Some(inv_buf), 0);
                            enc.set_buffer(1, Some(&acc_sd_b[l]), 0);
                            enc.set_buffer(2, Some(&w_raw_mat), 0);
                            put(enc, 3, &mul_d);
                            enc.dispatch_thread_groups(
                                grid_sg(routing::SHARED_WIDTH, WIDTH),
                                tg_sg,
                            );
                            let ema_d = WakeArg {
                                t_rows: 0,
                                m_dim: sd_elems as u32,
                                n_dim: 0,
                                k_dim: part_groups as u32,
                                ro_start: 0,
                                vocab: 0,
                                accum: 0,
                                scale: beta_c,
                            };
                            enc.set_compute_pipeline_state(&ema_stat_pipe);
                            enc.set_buffer(0, Some(&w_raw_mat), 0);
                            enc.set_buffer(1, Some(&ema_sd_bufs[l]), 0);
                            enc.set_buffer(2, Some(&part_sq_buf), 0);
                            put(enc, 3, &ema_d);
                            enc.dispatch_thread_groups(dims(part_groups as u64, 1), dims(256, 1));
                            let st_d = WakeArg {
                                t_rows: 0,
                                m_dim: sd_elems as u32,
                                n_dim: 0,
                                k_dim: part_groups as u32,
                                ro_start: down_sp.start + (l * layer_down_stride) as u32,
                                vocab: 0,
                                accum: 0,
                                scale: eta_cur * lr_core * down_sp.scale,
                            };
                            enc.set_compute_pipeline_state(&step_rms_pipe);
                            enc.set_buffer(0, Some(&base), 0);
                            enc.set_buffer(1, Some(&ema_sd_bufs[l]), 0);
                            enc.set_buffer(2, Some(&part_sq_buf), 0);
                            put(enc, 3, &st_d);
                            enc.dispatch_thread_groups(
                                dims((sd_elems as u64).div_ceil(256), 1),
                                dims(256, 1),
                            );

                            // Update ALL 64 routed MoE expert_down[l, 1..65]
                            if use_routed {
                                let app_arg = WakeArg {
                                    t_rows: 0,
                                    m_dim: sd_elems as u32,
                                    n_dim: 0,
                                    k_dim: 0,
                                    ro_start: down_sp.start + (l * layer_down_stride) as u32,
                                    vocab: 0,
                                    accum: u32::from(round > 1),
                                    scale: eta_cur * lr_routed * down_sp.scale,
                                };
                                enc.set_compute_pipeline_state(&rdown_apply_pipe);
                                enc.set_buffer(0, Some(&base), 0);
                                enc.set_buffer(1, Some(&acc_rd_grad[l]), 0);
                                enc.set_buffer(2, Some(&acc_rd_load[l]), 0);
                                enc.set_buffer(3, Some(&ema_rd_bufs[l]), 0);
                                put(enc, 4, &app_arg);
                                enc.dispatch_thread_groups(
                                    dims(u64::from(routing::ROUTED_EXPERTS), 1),
                                    dims(256, 1),
                                );
                            }

                            if use_tp {
                                // Update qkv[l]
                                encode_ns_inv(enc, &acc_qkv_g[l], WIDTH);
                                let inv_q_arg = WakeArg {
                                    t_rows: 0,
                                    m_dim: WIDTH,
                                    n_dim: QKV_WIDTH,
                                    k_dim: WIDTH,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: 0,
                                    scale: 1.0,
                                };
                                enc.set_compute_pipeline_state(&gemm_pipe);
                                enc.set_buffer(0, Some(inv_buf), 0);
                                enc.set_buffer(1, Some(&acc_qkv_b[l]), 0);
                                enc.set_buffer(2, Some(&w_raw_mat), 0);
                                put(enc, 3, &inv_q_arg);
                                enc.dispatch_thread_groups(grid_sg(WIDTH, QKV_WIDTH), tg_sg);
                                let ema_q = WakeArg {
                                    t_rows: 0,
                                    m_dim: qkv_elems as u32,
                                    n_dim: 0,
                                    k_dim: part_groups as u32,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: 0,
                                    scale: beta_c,
                                };
                                enc.set_compute_pipeline_state(&ema_stat_pipe);
                                enc.set_buffer(0, Some(&w_raw_mat), 0);
                                enc.set_buffer(1, Some(&ema_qkv_bufs[l]), 0);
                                enc.set_buffer(2, Some(&part_sq_buf), 0);
                                put(enc, 3, &ema_q);
                                enc.dispatch_thread_groups(
                                    dims(part_groups as u64, 1),
                                    dims(256, 1),
                                );
                                let st_q = WakeArg {
                                    t_rows: 0,
                                    m_dim: qkv_elems as u32,
                                    n_dim: 0,
                                    k_dim: part_groups as u32,
                                    ro_start: qkv_sp.start + (l * qkv_elems) as u32,
                                    vocab: 0,
                                    accum: 0,
                                    scale: eta_cur * lr_tp * qkv_sp.scale,
                                };
                                enc.set_compute_pipeline_state(&step_rms_pipe);
                                enc.set_buffer(0, Some(&base), 0);
                                enc.set_buffer(1, Some(&ema_qkv_bufs[l]), 0);
                                enc.set_buffer(2, Some(&part_sq_buf), 0);
                                put(enc, 3, &st_q);
                                enc.dispatch_thread_groups(
                                    dims((qkv_elems as u64).div_ceil(256), 1),
                                    dims(256, 1),
                                );

                                // Update shared_gate_up[l] (+ reuse inv_buf for
                                // router[l])
                                encode_ns_inv(enc, &acc_sg_g[l], WIDTH);
                                let mul_g = WakeArg {
                                    t_rows: 0,
                                    m_dim: WIDTH,
                                    n_dim: routing::MOE_GATEUP,
                                    k_dim: WIDTH,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: 0,
                                    scale: 1.0,
                                };
                                enc.set_compute_pipeline_state(&gemm_pipe);
                                enc.set_buffer(0, Some(inv_buf), 0);
                                enc.set_buffer(1, Some(&acc_sg_b[l]), 0);
                                enc.set_buffer(2, Some(&w_raw_mat), 0);
                                put(enc, 3, &mul_g);
                                enc.dispatch_thread_groups(
                                    grid_sg(WIDTH, routing::MOE_GATEUP),
                                    tg_sg,
                                );
                                let ema_g = WakeArg {
                                    t_rows: 0,
                                    m_dim: sg_elems as u32,
                                    n_dim: 0,
                                    k_dim: part_groups as u32,
                                    ro_start: 0,
                                    vocab: 0,
                                    accum: 0,
                                    scale: beta_c,
                                };
                                enc.set_compute_pipeline_state(&ema_stat_pipe);
                                enc.set_buffer(0, Some(&w_raw_mat), 0);
                                enc.set_buffer(1, Some(&ema_sg_bufs[l]), 0);
                                enc.set_buffer(2, Some(&part_sq_buf), 0);
                                put(enc, 3, &ema_g);
                                enc.dispatch_thread_groups(
                                    dims(part_groups as u64, 1),
                                    dims(256, 1),
                                );
                                let st_g = WakeArg {
                                    t_rows: 0,
                                    m_dim: sg_elems as u32,
                                    n_dim: 0,
                                    k_dim: part_groups as u32,
                                    ro_start: gate_sp.start + (l * layer_gate_stride) as u32,
                                    vocab: 0,
                                    accum: 0,
                                    scale: eta_cur * lr_tp * gate_sp.scale,
                                };
                                enc.set_compute_pipeline_state(&step_rms_pipe);
                                enc.set_buffer(0, Some(&base), 0);
                                enc.set_buffer(1, Some(&ema_sg_bufs[l]), 0);
                                enc.set_buffer(2, Some(&part_sq_buf), 0);
                                put(enc, 3, &st_g);
                                enc.dispatch_thread_groups(
                                    dims((sg_elems as u64).div_ceil(256), 1),
                                    dims(256, 1),
                                );

                                if use_router {
                                    let mul_rt = WakeArg {
                                        t_rows: 0,
                                        m_dim: WIDTH,
                                        n_dim: routing::ROUTED_EXPERTS,
                                        k_dim: WIDTH,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: 0,
                                        scale: 1.0,
                                    };
                                    enc.set_compute_pipeline_state(&gemm_pipe);
                                    enc.set_buffer(0, Some(inv_buf), 0);
                                    enc.set_buffer(1, Some(&acc_rt_b[l]), 0);
                                    enc.set_buffer(2, Some(&w_raw_mat), 0);
                                    put(enc, 3, &mul_rt);
                                    enc.dispatch_thread_groups(
                                        grid_sg(WIDTH, routing::ROUTED_EXPERTS),
                                        tg_sg,
                                    );
                                    let ema_rt = WakeArg {
                                        t_rows: 0,
                                        m_dim: rt_elems as u32,
                                        n_dim: 0,
                                        k_dim: part_groups as u32,
                                        ro_start: 0,
                                        vocab: 0,
                                        accum: 0,
                                        scale: beta_c,
                                    };
                                    enc.set_compute_pipeline_state(&ema_stat_pipe);
                                    enc.set_buffer(0, Some(&w_raw_mat), 0);
                                    enc.set_buffer(1, Some(&ema_rt_bufs[l]), 0);
                                    enc.set_buffer(2, Some(&part_sq_buf), 0);
                                    put(enc, 3, &ema_rt);
                                    enc.dispatch_thread_groups(
                                        dims(part_groups as u64, 1),
                                        dims(256, 1),
                                    );
                                    let st_rt = WakeArg {
                                        t_rows: 0,
                                        m_dim: rt_elems as u32,
                                        n_dim: 0,
                                        k_dim: part_groups as u32,
                                        ro_start: router_sp.start + (l * rt_elems) as u32,
                                        vocab: 0,
                                        accum: 0,
                                        scale: eta_cur * lr_router * router_sp.scale,
                                    };
                                    enc.set_compute_pipeline_state(&step_rms_pipe);
                                    enc.set_buffer(0, Some(&base), 0);
                                    enc.set_buffer(1, Some(&ema_rt_bufs[l]), 0);
                                    enc.set_buffer(2, Some(&part_sq_buf), 0);
                                    put(enc, 3, &st_rt);
                                    enc.dispatch_thread_groups(
                                        dims((rt_elems as u64).div_ceil(256), 1),
                                        dims(256, 1),
                                    );
                                }
                            }
                        }
                    }
                    enc.end_encoding();
                    complete(cmd)?;

                    // Accumulate chunk's sparse K-sample readout deltas (O(1)
                    // array table)
                    let losses = unsafe {
                        std::slice::from_raw_parts(
                            train_scorer
                                .buffers
                                .losses
                                .contents()
                                .cast::<f32>()
                                .add(row_start as usize),
                            c_rows,
                        )
                    };
                    let samples_k = unsafe {
                        std::slice::from_raw_parts(
                            samples_k_buf.contents().cast::<u32>(),
                            c_rows * ks,
                        )
                    };
                    let u_h = unsafe {
                        std::slice::from_raw_parts(u_h_buf.contents().cast::<f32>(), c_rows * width)
                    };
                    loss_sum += losses.iter().map(|&v| f64::from(v)).sum::<f64>();
                    u_sq_sum += u_h.iter().map(|&v| f64::from(v * v)).sum::<f64>();
                    let mut add_tok = |tok: u32, weight: f32, row: &[f32]| {
                        let slot = tok_slot[tok as usize];
                        let idx = if slot == u32::MAX {
                            let i = n_uniq;
                            n_uniq += 1;
                            tok_slot[tok as usize] = i as u32;
                            u_toks[i] = tok;
                            u_deltas[i * width..(i + 1) * width].fill(0.0);
                            i
                        } else {
                            slot as usize
                        };
                        let dst = &mut u_deltas[idx * width..(idx + 1) * width];
                        for r in 0..width {
                            dst[r] += weight * row[r];
                        }
                    };
                    for t in 0..c_rows {
                        let y = tr_b.batch.labels[row_start as usize + t];
                        let s_slice = &samples_k[t * ks..(t + 1) * ks];
                        let mut n_match = 0usize;
                        for &s in s_slice {
                            if s == y {
                                n_match += 1;
                            }
                        }
                        matches += n_match;
                        if n_match == ks {
                            continue;
                        }
                        let excess = (losses[t] - l_ref_cur).max(0.0);
                        let w_t = inv_t / ((1.0 + 0.15 * excess) * (1.0 + 0.15 * excess));
                        let row = &u_h[t * width..(t + 1) * width];
                        add_tok(y, w_t * (1.0 - n_match as f32 * inv_k), row);
                        let neg_w = -w_t * inv_k;
                        for &s in s_slice {
                            if s != y {
                                add_tok(s, neg_w, row);
                            }
                        }
                    }
                }

                // 4. Scale-free Jeffreys Wake-Sleep readout update
                let tr_nll = loss_sum / t_rows as f64;
                nll_ema = if round == 1 {
                    tr_nll
                } else {
                    0.85 * nll_ema + 0.15 * tr_nll
                };
                l_ref_cur = (nll_ema - 0.5).max(1.0) as f32;

                let u_rms = ((u_sq_sum / (t_rows * width) as f64).sqrt() as f32).max(1.0e-4);
                let eps_prior = 0.50f32 * inv_k * inv_t * u_rms;
                for i in 0..n_uniq {
                    let tok = u_toks[i] as usize;
                    tok_slot[tok] = u32::MAX;
                    let dst = &mut u_deltas[i * width..(i + 1) * width];
                    let mean_sq = dst.iter().map(|&v| v * v).sum::<f32>() / width as f32;
                    col_v[tok] = if col_v[tok] == 0.0 {
                        mean_sq
                    } else {
                        0.95 * col_v[tok] + 0.05 * mean_sq
                    };
                    let inv = 1.0f32 / (col_v[tok].sqrt() + eps_prior);
                    for v in dst.iter_mut() {
                        *v *= inv;
                    }
                }
                if n_uniq > 0 {
                    let cmd = runtime.queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    let sp_arg = WakeArg {
                        t_rows: 0,
                        m_dim: n_uniq as u32,
                        n_dim: 0,
                        k_dim: 0,
                        ro_start: ro_sp.start,
                        vocab: VOCAB,
                        accum: (ro_beta.clamp(0.0, 0.99) * 1000.0).round() as u32,
                        scale: eta_cur * lr_ro * ro_sp.scale,
                    };
                    enc.set_compute_pipeline_state(&sparse_ro_pipe);
                    enc.set_buffer(0, Some(&base), 0);
                    enc.set_buffer(1, Some(&uniq_tok_buf), 0);
                    enc.set_buffer(2, Some(&uniq_delta_buf), 0);
                    enc.set_buffer(3, Some(&ema_ro_buf), 0);
                    put(enc, 4, &sp_arg);
                    enc.dispatch_thread_groups(
                        dims(((n_uniq * width) as u64).div_ceil(256), 1),
                        dims(256, 1),
                    );
                    enc.end_encoding();
                    complete(cmd)?;
                }

                let ms = t_r.elapsed().as_secs_f64() * 1000.0;
                sum_ms += ms;
                let avg_step_wall_ms = sum_ms / f64::from(round);
                let tok_s = (t_rows as f64) / (avg_step_wall_ms * 1.0e-3);
                let sample_pct = 100.0 * matches as f64 / (t_rows * ks) as f64;

                if !skip_eval && (round % val_every == 0 || round == rounds) {
                    let (vc, vm, vw, vs) = eval_val_suite(&base)?;
                    let ko_attn = eval_knockout(&["attention_output"])?;
                    let ko_moe = eval_knockout(&["expert_down"])?;
                    println!(
                        "{:>5} | {:>7.1} | {:>6.0} | {:>6.3} | {:>9.4} | {:>6.3} | {:>8.4} | \
                         {:>+8.4} | {:>6.2}% | {:>+7.3} | {:>+6.3} | {:>6.1}s",
                        round,
                        avg_step_wall_ms,
                        tok_s,
                        nll_ema,
                        vc,
                        vm,
                        vs,
                        vs - vw,
                        sample_pct,
                        ko_attn - vc,
                        ko_moe - vc,
                        t_all.elapsed().as_secs_f64()
                    );
                } else if skip_eval || round == 1 || round == 8 || round == 16 {
                    println!(
                        "{:>5} | {:>7.1} | {:>6.0} | {:>6.3} | {:>9} | {:>6} | {:>8} | {:>8} | \
                         {:>6.2}% | {:>7} | {:>6} | {:>6.1}s",
                        round,
                        ms,
                        (t_rows as f64) / (ms * 1.0e-3),
                        tr_nll,
                        "-",
                        "-",
                        "-",
                        "-",
                        sample_pct,
                        "-",
                        "-",
                        t_all.elapsed().as_secs_f64()
                    );
                }
            }
            Ok(())
        })
    }
}
