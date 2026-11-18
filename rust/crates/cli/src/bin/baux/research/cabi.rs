use std::fs;
use std::path::Path;
use std::process::Command;

const PARITY_SOURCE: &str = include_str!("templates/cabi_parity.rs");

pub(super) fn ensure_cache(root: &Path) -> Result<(), String> {
    let lean_root = root.join("research/lean");
    let tc = fs::read_to_string(lean_root.join("lean-toolchain"))
        .map_err(|e| format!("cannot read lean-toolchain: {e}"))?;
    let mf = fs::read_to_string(lean_root.join("lake-manifest.json"))
        .map_err(|e| format!("cannot read lake-manifest.json: {e}"))?;
    let stamp = baux::artifact::blake3::hash_hex(format!("{tc}\n{mf}").as_bytes());
    let stamp_path = lean_root.join(".lake/.baux-stamp");
    let mathlib =
        lean_root.join(".lake/packages/mathlib/.lake/build/lib/lean/Mathlib/Data/Real/Basic.olean");
    if mathlib.is_file() && fs::read_to_string(&stamp_path).ok().as_deref() == Some(stamp.as_str())
    {
        return Ok(());
    }
    let mut cache = Command::new("lake");
    cache.current_dir(&lean_root).args(["exe", "cache", "get"]);
    crate::execute(cache)?;
    if let Some(parent) = stamp_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&stamp_path, &stamp);
    Ok(())
}

pub(super) fn verify_cabi(root: &Path) -> Result<(), String> {
    let archive = root.join("research/lean/.lake/build/lib/libbaux__research_BauxResearch.a");
    if !archive.is_file() {
        return Err(format!(
            "missing compiled Lean 4 C-ABI static archive {}",
            archive.display()
        ));
    }
    let bytes = fs::read(&archive)
        .map_err(|error| format!("cannot read {}: {error}", archive.display()))?;
    for symbol in [
        "baux_accept",
        "baux_world",
        "baux_anchored",
        "baux_routed",
        "baux_total",
        "baux_window",
    ] {
        if !bytes
            .windows(symbol.len())
            .any(|window| window == symbol.as_bytes())
        {
            return Err(format!(
                "compiled Lean 4 static archive lacks C-ABI symbol `{symbol}`"
            ));
        }
    }
    let cache = root.join(".cache/baux/cabi");
    fs::create_dir_all(&cache)
        .map_err(|error| format!("cannot create {}: {error}", cache.display()))?;
    let sem_dir = root.join("rust/crates/baux/semantics/src");
    let harness_src = cache.join("cabi_parity.rs");
    let harness_bin = cache.join("cabi_parity");
    fs::write(
        &harness_src,
        PARITY_SOURCE.replace(
            "../../../../../../baux/semantics/src",
            &sem_dir.display().to_string(),
        ),
    )
    .map_err(|error| format!("cannot write {}: {error}", harness_src.display()))?;
    let strip_flag = if cfg!(target_os = "macos") {
        "-C\nlink-arg=-Wl,-dead_strip"
    } else {
        "-C\nlink-arg=-Wl,--gc-sections"
    };
    let mut rustc_bin = Command::new("rustc");
    rustc_bin
        .arg("--edition=2024")
        .arg("--cfg=cabi_parity")
        .arg(&harness_src)
        .arg(format!("-Clink-arg={}", archive.display()));
    for arg in strip_flag.lines() {
        rustc_bin.arg(arg);
    }
    rustc_bin.arg("-o").arg(&harness_bin);
    crate::execute(rustc_bin)?;
    crate::execute(Command::new(&harness_bin))?;
    Ok(())
}

pub(super) fn check_contract(root: &Path, target: &str) -> Result<(), String> {
    let value = |key: &str| -> Result<&str, String> {
        target
            .lines()
            .find_map(|line| line.strip_prefix(key))
            .map(str::trim)
            .ok_or_else(|| format!("Lean target output lacks `{key}`"))
    };
    let number = |key: &str| -> Result<u64, String> {
        value(key)?
            .parse::<u64>()
            .map_err(|error| format!("invalid Lean target value for `{key}`: {error}"))
    };

    use baux::config::{ExperimentSpec, ModelArchitecture, ObjectiveFunction, OptimizerSpec};

    let context_tokens = u32::try_from(number("target.context_tokens: ")?)
        .map_err(|_| "Lean target context_tokens does not fit u32")?;
    let candidates = u32::try_from(number("target.candidates: ")?)
        .map_err(|_| "Lean target candidates does not fit u32")?;
    let neighbors = i32::try_from(number("target.neighbors: ")?)
        .map_err(|_| "Lean target neighbors does not fit i32")?;
    let target_ms = u32::try_from(number("target.transaction_target_ms: ")?)
        .map_err(|_| "Lean target transaction_target_ms does not fit u32")?;
    let ceiling_ms = u32::try_from(number("target.transaction_ceiling_ms: ")?)
        .map_err(|_| "Lean target transaction_ceiling_ms does not fit u32")?;
    let parameters = number("target.parameters: ")?;
    let dense_flops = number("target.dense_flops: ")?;
    let objective = value("target.objective: ")?;
    let sampling = value("target.sampling: ")?;

    let path = root.join("performance/configs/mhc4-1m-causal-1000.toml");
    let text = fs::read_to_string(&path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let spec = ExperimentSpec::parse(&text)?;
    let (spec_candidates, surrogate) = match &spec.optimizer {
        OptimizerSpec::BayesianSearch {
            candidates,
            surrogate,
            ..
        } => (*candidates, surrogate),
        _ => {
            return Err("active Lean target requires optimizer.algorithm = bayesian-search".into());
        }
    };
    let expected_flops = baux::experimental::MHC4_COEFFS
        .checked_mul(2)
        .and_then(|flops| {
            flops.checked_mul(u64::from(context_tokens) / baux::experimental::MHC4_PATCH)
        })
        .ok_or("Lean target dense flops overflow")?;
    let matches = parameters == baux::experimental::MHC4_PARAMS
        && context_tokens == spec.window_tokens.unwrap_or_default()
        && candidates == spec_candidates
        && neighbors == surrogate.neighbors
        && target_ms <= spec.round_target_ms
        && spec.round_target_ms <= ceiling_ms
        && dense_flops == expected_flops
        && spec.model == Some(ModelArchitecture::Mhc4)
        && spec.objective == Some(ObjectiveFunction::CrossEntropy)
        && objective == "BauxResearch.ObjectiveMode.causalNll"
        && sampling == "BauxResearch.SamplingMode.natural";
    if !matches {
        return Err("active Lean target disagrees with the typed experiment protocol".into());
    }
    Ok(())
}
