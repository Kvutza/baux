//! Metal 4 in-process binary archive spill & FP-atomic auditing
//! (`ArchiveMetrics` -> `AuditStats`) and live Apple Silicon capability query.

use metal::ComputePipelineState;

use crate::apple_gpu::{PipeSpec, Runtime};
use crate::artifact::autotune::{AuditStats, RejectReason, count_atomics};
use crate::semantics::autotune::HardwareCaps;

/// Query actual Apple GPU compute-unit, bandwidth, and threadgroup SRAM limits
/// from the live Metal device instead of assuming one hardcoded SKU.
pub fn metal_caps(runtime: &Runtime) -> HardwareCaps {
    let smem = (runtime.device.max_threadgroup_memory_length() as u32).max(32_768);
    let name = runtime.device.name();
    let (cores, bw_gbs) = if name.contains("Ultra") {
        (80, 800)
    } else if name.contains("Max") {
        (40, if name.contains("M4") { 546 } else { 400 })
    } else if name.contains("Pro") {
        (20, if name.contains("M4") { 273 } else { 150 })
    } else {
        (10, if name.contains("M4") { 120 } else { 100 })
    };
    HardwareCaps::apple_gpu(cores, bw_gbs, smem)
}

fn build_source(source: &str, defines: &[(&str, u32)]) -> String {
    if defines.is_empty() {
        return source.to_owned();
    }
    let mut head = String::new();
    for (k, v) in defines {
        head.push_str(&format!("#define {k} {v}\n"));
    }
    head.push_str(source);
    head
}

fn to_stats(
    metrics: Option<crate::apple_gpu::archive::ArchiveMetrics>,
    fp_atomics: u32,
) -> AuditStats {
    match metrics {
        Some(m) => AuditStats {
            regs: u32::from(m.gpr_count),
            smem: u32::from(m.threadgroup_memory_bytes),
            spill_bytes: u32::from(m.spill_bytes),
            fp_atomics,
        },
        None => AuditStats {
            fp_atomics,
            ..AuditStats::default()
        },
    }
}

/// Compile a Metal 4 kernel with optional preprocessor defines and `PipeSpec`,
/// returning both the compiled pipeline and its hardware `AuditStats`
/// (`gpr_count`, `threadgroup_memory_bytes`, `spill_bytes`, `fp_atomics`).
pub fn compile_audited(
    runtime: &Runtime,
    source: &str,
    defines: &[(&str, u32)],
    label: &str,
    name: &str,
    spec: PipeSpec,
) -> Result<(ComputePipelineState, AuditStats), RejectReason> {
    let specialized = build_source(source, defines);
    let fp_atomics = count_atomics(&specialized);
    let (pipe, metrics) = runtime
        .metal4_audited(&specialized, label, name, spec)
        .map_err(RejectReason::Build)?;
    Ok((pipe, to_stats(metrics, fp_atomics)))
}

/// Compile a Metal 4 kernel honoring the schedule precision contract:
/// `relax_fp == false` compiles with `MTLMathModeSafe` + precise
/// transcendentals (`MathMode::Precise`), while `relax_fp == true` permits
/// fast-math (`MathMode::Fast`).
pub fn compile_contract(
    runtime: &Runtime,
    source: &str,
    defines: &[(&str, u32)],
    label: &str,
    name: &str,
    spec: PipeSpec,
    relax_fp: bool,
) -> Result<(ComputePipelineState, AuditStats), RejectReason> {
    if relax_fp {
        return compile_audited(runtime, source, defines, label, name, spec);
    }
    let specialized = build_source(source, defines);
    let fp_atomics = count_atomics(&specialized);
    let (pipe, metrics) = runtime
        .metal4_exact(&specialized, label, name, spec)
        .map_err(RejectReason::Build)?;
    Ok((pipe, to_stats(metrics, fp_atomics)))
}

/// Compile a Metal 4 IEEE-safe (`MTLMathModeSafe`) kernel with optional
/// preprocessor defines and `PipeSpec`, preserving `NaN`/`Inf` finiteness
/// guards while returning hardware `AuditStats`.
pub fn compile_safe(
    runtime: &Runtime,
    source: &str,
    defines: &[(&str, u32)],
    label: &str,
    name: &str,
    spec: PipeSpec,
) -> Result<(ComputePipelineState, AuditStats), RejectReason> {
    let specialized = build_source(source, defines);
    let fp_atomics = count_atomics(&specialized);
    let (pipe, metrics) = runtime
        .metal4_safe(&specialized, label, name, spec)
        .map_err(RejectReason::Build)?;
    Ok((pipe, to_stats(metrics, fp_atomics)))
}
