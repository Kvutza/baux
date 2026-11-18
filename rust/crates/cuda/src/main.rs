use std::io;

use baux_cuda::{FbtPrefill, FbtPrefillProfile};

mod main_bench;
mod main_parity;

use main_bench::benchmark;
use main_parity::{AppResult, parity};

fn main() {
    if let Err(error) = run() {
        eprintln!("ERROR: {error}");
        std::process::exit(1);
    }
}

fn run() -> AppResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let tail = args.get(2..).unwrap_or(&[]);
    match args.get(1).map(String::as_str).unwrap_or("parity") {
        "parity" => parity(),
        "bench" => benchmark(tail),
        "prefill" => prefill(),
        "context" => baux_cuda::context::run(tail).map_err(|e| io::Error::other(e).into()),
        command => run_model(command, tail),
    }
}

fn run_model(command: &str, args: &[String]) -> AppResult<()> {
    match command {
        "model-check" => check_model(args),
        "diffusion" => baux_cuda::model_diffusion(args).map_err(|e| io::Error::other(e).into()),
        "diffusion-check" => baux_cuda::diffusion_check().map_err(|e| io::Error::other(e).into()),
        "generate" => baux_cuda::model_generate(args).map_err(|e| io::Error::other(e).into()),
        "generation-bench" => {
            baux_cuda::generation_bench(args).map_err(|e| io::Error::other(e).into())
        }
        "mhc4-bench" => baux_cuda::mhc4_bench(args).map_err(|e| io::Error::other(e).into()),
        "mhc4-bo-bench" => baux_cuda::mhc4_bo(args).map_err(|e| io::Error::other(e).into()),
        "model" => baux_cuda::model_run(args).map_err(|e| io::Error::other(e).into()),
        _ => run_boep(command, args),
    }
}

fn run_boep(command: &str, args: &[String]) -> AppResult<()> {
    match command {
        "boep" | "ir-train" => {
            baux_cuda::tile_exec::run_ir_train(args).map_err(|e| io::Error::other(e).into())
        }
        "boep-tune" | "tile-tune" => {
            baux_cuda::tile_tune::run_tune(args).map_err(|e| io::Error::other(e).into())
        }
        "boep-parity" | "tile-parity" => {
            baux_cuda::tile_exec::run_parity(args).map_err(|e| io::Error::other(e).into())
        }
        "boep-ptx" => {
            let dir = args.first().map(String::as_str).unwrap_or("/tmp/boep-ptx");
            dump_ptx(std::path::Path::new(dir)).map_err(|e| io::Error::other(e).into())
        }
        "tile-audit" => baux_cuda::tile_exec::run_audit(args).map_err(|e| io::Error::other(e).into()),
        _ => Err(io::Error::other(format!(
            "unknown command {command:?}; expected parity, prefill, model-check, model, generate, generation-bench, mhc4-bench, mhc4-bo-bench, boep, boep-tune, boep-parity, tile-audit, tile-parity, tile-tune, ir-train, diffusion, diffusion-check, context, or bench"
        ))
        .into()),
    }
}

fn dump_ptx(out_dir: &std::path::Path) -> Result<(), String> {
    use cuda_host::embedded::{ArtifactPayloadKind, artifact_bundles_from_binary_path};
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let bundles =
        artifact_bundles_from_binary_path(&exe).map_err(|e| format!("read bundles: {e}"))?;
    let mut written = 0usize;
    for (idx, bundle) in bundles.iter().enumerate() {
        let stem = format!("{}_{}", bundle.name.replace("::", "_"), idx);
        if let Some(ptx) = bundle.payload(ArtifactPayloadKind::Ptx) {
            std::fs::write(out_dir.join(format!("{stem}.ptx")), ptx).map_err(|e| e.to_string())?;
            written += 1;
        } else if let Some(ir) = bundle.payload(ArtifactPayloadKind::NvvmIr) {
            std::fs::write(out_dir.join(format!("{stem}.ll")), ir).map_err(|e| e.to_string())?;
            written += 1;
        }
    }
    if written == 0 {
        return Err(format!(
            "no PTX or NVVM-IR payloads found in {} ({} bundles)",
            exe.display(),
            bundles.len()
        ));
    }
    println!(
        "boep-ptx: wrote {written} embedded payload(s) to {}",
        out_dir.display()
    );
    Ok(())
}

fn check_model(args: &[String]) -> AppResult<()> {
    let initialized = match args {
        [] => None,
        [flag, path] if flag == "--initialized" => Some(std::path::Path::new(path)),
        _ => {
            return Err(io::Error::other("usage: model-check [--initialized OUTPUT]").into());
        }
    };
    baux_cuda::model_check().map_err(io::Error::other)?;
    if let Some(path) = initialized {
        baux_cuda::initialized_check(path).map_err(io::Error::other)?;
    }
    Ok(())
}

fn prefill() -> AppResult<()> {
    let embedding = vec![0x3c00_u16; baux_cuda_device::VOCAB as usize * 512];
    let rms = vec![0x3c00_u16; 512];
    let qkv = vec![0x1800_u16; 512 * 640];
    let output_weight = vec![0x1800_u16; 512 * 512];
    let router_weight = vec![0x1800_u16; 512 * 128];
    let mut executor = FbtPrefill::new(&embedding, &rms, &qkv, &output_weight, &router_weight)
        .map_err(|error| io::Error::other(format!("prefill init: {error}")))?;
    let tokens = (0..4096)
        .map(|index| (index % baux_cuda_device::VOCAB) as u32)
        .collect::<Vec<_>>();
    // Warm-up absorbs first-launch/module state. Keep all weights and scratch
    // buffers resident for the measured repetitions.
    let _ = executor
        .run(&tokens)
        .map_err(|error| io::Error::other(format!("prefill warmup: {error}")))?;
    let mut samples = Vec::with_capacity(5);
    let mut output = None;
    let mut experts = None;
    for _ in 0..5 {
        let (result, selected, profile) = executor
            .run(&tokens)
            .map_err(|error| io::Error::other(format!("prefill run: {error}")))?;
        output = Some(result);
        experts = Some(selected);
        samples.push(profile);
    }
    let output: Vec<u16> =
        output.ok_or_else(|| io::Error::other("prefill produced no measured output"))?;
    // Unit input with 1/512 projections gives unit attention and output
    // branches; the first residual is exactly two.
    if output.len() != 4096 * 512 || output.iter().any(|&value| value != 0x4000) {
        return Err(io::Error::other("prefill output parity failed").into());
    }
    let experts: Vec<u32> =
        experts.ok_or_else(|| io::Error::other("prefill produced no routes"))?;
    if experts.chunks_exact(3).any(|route| route != [0, 1, 2]) {
        return Err(io::Error::other("prefill route parity failed").into());
    }
    print_prefill(&samples);
    Ok(())
}

fn print_prefill(samples: &[FbtPrefillProfile]) {
    let median = |select: fn(&FbtPrefillProfile) -> f32| {
        let mut values: Vec<f32> = samples.iter().map(select).collect();
        values.sort_by(f32::total_cmp);
        values[values.len() / 2]
    };
    println!(
        "FBT routed-attention slice: embedding -> RMS -> QKV -> PISA -> residual -> top-k; rows=4096 width=512 qkv=640 warmup=1 measured=5 median_embed_ms={:.3} median_rms_ms={:.3} median_projection_ms={:.3} median_tree_ms={:.3} median_selection_ms={:.3} median_attention_ms={:.3} median_residual_ms={:.3} median_routing_ms={:.3} median_device_ms={:.3} median_end_to_end_ms={:.3}",
        median(|p| p.embed_ms),
        median(|p| p.rms_ms),
        median(|p| p.projection_ms),
        median(|p| p.tree_ms),
        median(|p| p.selection_ms),
        median(|p| p.attention_ms),
        median(|p| p.residual_ms),
        median(|p| p.routing_ms),
        median(|p| p.device_ms),
        median(|p| p.end_to_end_ms),
    );
}
