use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use baux::semantics::optimizer::param_tree::{ParamTree, routed_count, total_count};
use baux::semantics::optimizer::provenance::{exact_anchored, same_world};
use baux::semantics::optimizer::trust_region::controller::accept_bits;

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
    let shared = link_cabi(&archive, &cache)?;
    // SAFETY: `shared` is freshly linked from `libbaux__research_BauxResearch.a`
    // exporting pure `@[export baux_*]` C-ABI functions with no Lean runtime state.
    let lib = unsafe { libloading::Library::new(&shared) }
        .map_err(|error| format!("cannot load {}: {error}", shared.display()))?;
    check_symbols(&lib)
}

fn link_cabi(archive: &Path, cache: &Path) -> Result<PathBuf, String> {
    let ext = if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };
    let shared = cache.join(format!("libbaux_cabi.{ext}"));
    let mut cmd = Command::new("cc");
    cmd.arg("-shared");
    let syms = [
        "baux_accept",
        "baux_world",
        "baux_anchored",
        "baux_routed",
        "baux_total",
        "baux_window",
    ];
    if cfg!(target_os = "macos") {
        cmd.arg("-Wl,-dead_strip");
        for sym in syms {
            cmd.arg(format!("-Wl,-exported_symbol,_{sym}"));
        }
    } else {
        cmd.arg("-Wl,--gc-sections");
        for sym in syms {
            cmd.arg(format!("-Wl,-u,{sym}"));
        }
    }
    cmd.arg(archive).arg("-o").arg(&shared);
    crate::execute(cmd)?;
    Ok(shared)
}

fn check_symbols(lib: &libloading::Library) -> Result<(), String> {
    // SAFETY: Symbol signatures match the `@[export baux_*]` C-ABI definitions
    // in `BauxResearch.Semantics.Optimizer`.
    unsafe {
        let lean_accept: libloading::Symbol<unsafe extern "C" fn(u64, u64) -> u8> =
            lib.get(b"baux_accept\0").map_err(|e| e.to_string())?;
        let lean_world: libloading::Symbol<unsafe extern "C" fn(u64, u64) -> u8> =
            lib.get(b"baux_world\0").map_err(|e| e.to_string())?;
        let lean_anchored: libloading::Symbol<unsafe extern "C" fn(u8, u64, u64) -> u8> =
            lib.get(b"baux_anchored\0").map_err(|e| e.to_string())?;
        let lean_routed: libloading::Symbol<unsafe extern "C" fn(u64) -> u64> =
            lib.get(b"baux_routed\0").map_err(|e| e.to_string())?;
        let lean_total: libloading::Symbol<unsafe extern "C" fn(u64) -> u64> =
            lib.get(b"baux_total\0").map_err(|e| e.to_string())?;
        let lean_window: libloading::Symbol<unsafe extern "C" fn(u64, u64, u64) -> u8> =
            lib.get(b"baux_window\0").map_err(|e| e.to_string())?;

        let samples: [u64; 12] = [
            0x0000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x0000_0000_0000_0001,
            0x8000_0000_0000_0001,
            0x3ff0_0000_0000_0000,
            0xbff0_0000_0000_0000,
            0x4000_0000_0000_0000,
            0xc000_0000_0000_0000,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff8_0000_0000_0001,
            0xfff8_0000_0000_0001,
        ];
        for &imp in &samples {
            for &mar in &samples {
                let rust_acc = accept_bits(imp, mar);
                let lean_acc = lean_accept(imp, mar) != 0;
                if rust_acc != lean_acc {
                    return Err(format!(
                        "accept_bits mismatch for ({imp:#x}, {mar:#x}): rust={rust_acc} lean={lean_acc}"
                    ));
                }
            }
        }
        for &(l, r) in &[(0u64, 0u64), (42, 42), (42, 43), (u64::MAX, u64::MAX - 1)] {
            if same_world(l, r) != (lean_world(l, r) != 0) {
                return Err(format!("same_world mismatch for ({l}, {r})"));
            }
            for fixed in [false, true] {
                if exact_anchored(fixed, l, r) != (lean_anchored(u8::from(fixed), l, r) != 0) {
                    return Err(format!("exact_anchored mismatch for ({fixed}, {l}, {r})"));
                }
            }
        }
        if routed_count() != lean_routed(1) {
            return Err("routed_count mismatch".to_owned());
        }
        if total_count() != lean_total(1)
            || ParamTree::<usize>::total_parameters(1) as u64 != lean_total(1)
        {
            return Err("total_count mismatch".to_owned());
        }
        for &(planned, prefilled, scored) in &[
            (0u64, 0u64, 0u64),
            (4096, 0, 4096),
            (1_048_576, 0, 1_048_576),
            (1_048_576, 2048, 1024),
            (4096, 0, 2048),
        ] {
            if (planned > 0 && prefilled == 0 && scored == planned)
                != (lean_window(planned, prefilled, scored) != 0)
            {
                return Err(format!(
                    "window mismatch for ({planned}, {prefilled}, {scored})"
                ));
            }
        }
    }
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
