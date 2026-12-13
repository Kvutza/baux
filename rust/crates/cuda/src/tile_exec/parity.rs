use cuda_core::CudaContext;

use super::check_belief;
use super::check_elem;
use super::check_flash;
use super::check_gemm;
use super::check_krig;
use super::check_mhc;
use super::check_sparse;
use super::check_train;
use super::module::device_sm;
use super::parity_ctx::ParityCtx;
use super::tileiras;
use crate::capture::{CudaResult, cuda_error};

fn run_subset(runner: &mut ParityCtx<'_>, args: &[String]) -> CudaResult<bool> {
    let flags: [(&str, fn(&mut ParityCtx<'_>) -> CudaResult<()>); 10] = [
        ("sparse", check_sparse::check_sparse),
        ("attns", check_gemm::check_attns),
        ("topk", check_elem::check_topk),
        ("segment", check_elem::check_segment),
        ("scan", check_elem::check_scan),
        ("diff", check_elem::check_diff),
        ("knn", check_elem::check_knn),
        ("gauge", check_elem::check_polygauge),
        ("flash", check_flash::check_flash),
        ("tgraph", check_gemm::check_tgraph),
    ];
    let matched = flags.iter().any(|(k, _)| args.iter().any(|a| a == k));
    if !matched {
        return Ok(false);
    }
    for (key, run_fn) in flags {
        if args.iter().any(|a| a == key) {
            let before = runner.passed;
            run_fn(runner)?;
            println!("tile-parity {key}: {} passed", runner.passed - before);
        }
    }
    Ok(true)
}

/// Live NVIDIA GPU numerical parity suite for pure-Rust binary `.tileir` ->
/// `tileiras` `.cubin` kernels vs `baux_ir::cpu::eval_kernel`
/// (`baux-cuda tile-parity`).
pub fn run_parity(args: &[String]) -> CudaResult<()> {
    let ctx = CudaContext::new(0).map_err(cuda_error)?;
    let dev = ctx.device_name().map_err(cuda_error)?;
    let (maj, min, sm) = device_sm(&ctx)?;
    let bin = tileiras::find_tileiras();
    let avail = tileiras::probe_tileiras().ok_or_else(|| {
        format!(
            "tileiras not found at {} (requires CUDA 13.2/13.3+)",
            bin.display()
        )
    })?;
    let ver = tileiras::pick_version(maj, min, &avail)
        .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))?;
    println!(
        "tile-parity: device={dev} sm_{sm} ver={} tileiras={}",
        ver.tag(),
        bin.display()
    );
    let stream = ctx.new_stream().map_err(cuda_error)?;
    let mut runner = ParityCtx {
        ctx: &ctx,
        stream: &stream,
        ver,
        passed: 0,
    };
    if run_subset(&mut runner, args)? {
        return Ok(());
    }
    check_elem::check_maps(&mut runner)?;
    check_elem::check_reduces(&mut runner)?;
    check_elem::check_polygauge(&mut runner)?;
    check_mhc::check_mhc(&mut runner)?;
    check_elem::check_topk(&mut runner)?;
    check_elem::check_segment(&mut runner)?;
    check_elem::check_scan(&mut runner)?;
    check_elem::check_diff(&mut runner)?;
    check_elem::check_knn(&mut runner)?;
    check_gemm::check_gemms(&mut runner)?;
    check_gemm::check_tgraph(&mut runner)?;
    check_gemm::check_attns(&mut runner)?;
    check_sparse::check_sparse(&mut runner)?;
    check_flash::check_flash(&mut runner)?;
    check_belief::check_belief(&mut runner)?;
    check_gemm::check_arena(&runner)?;
    check_belief::check_state(&mut runner)?;
    check_train::check_train(&mut runner)?;
    let mut errs = Vec::new();
    if let Err(e) = check_belief::check_prox(&mut runner) {
        println!("ERROR: {e}");
        errs.push(e);
    }
    if let Err(e) = check_krig::check_krig(&mut runner) {
        println!("ERROR: {e}");
        errs.push(e);
    }
    if !errs.is_empty() {
        return Err(errs.join(" | "));
    }
    println!(
        "tile-parity: ALL {} KERNELS + ARENA PASS (0 B spills, pure Rust Tile IR)",
        runner.passed
    );
    Ok(())
}
