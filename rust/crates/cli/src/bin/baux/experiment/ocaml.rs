//! OxCaml SFU catalogue and Hardcaml circuit grid experiment runner.

use baux::artifact::{json, runs};
use baux_tooling::build::BuildSystem;
use std::{fs, path::Path, process::Command};

#[derive(Clone, Copy)]
enum OcamlKind {
    Catalogue,
    Hardware,
}

fn record_ocaml(
    root: &Path,
    output: &Path,
    worker: &Path,
    resolved_path: &Path,
    kind: OcamlKind,
) -> Result<(), String> {
    if matches!(kind, OcamlKind::Catalogue) {
        let sleef = root.join(".cache/baux/sleef-3.9.0/install/lib/libsleef.a");
        fs::write(output.join("sleef.sha256"), runs::file_digest(&sleef)?)
            .map_err(|e| e.to_string())?;
        fs::copy(
            root.join("ocaml/coverage.json"),
            output.join("coverage.json"),
        )
        .map_err(|e| e.to_string())?;
    }
    let switch = std::env::var("BAUX_OCAML_SWITCH").unwrap_or_else(|_| "5.2.0+ox".into());
    for (file, cmd, args, msg) in [
        (
            "compiler.txt",
            "opam",
            vec!["exec", "--switch", &switch, "--", "ocamlopt", "-config"],
            "Cannot record OxCaml configuration",
        ),
        (
            "packages.txt",
            "opam",
            vec![
                "list",
                "--switch",
                &switch,
                "--installed",
                "--columns=name,version",
            ],
            "Cannot record installed toolchain packages",
        ),
        (
            "hardware.txt",
            "sysctl",
            vec!["-n", "machdep.cpu.brand_string"],
            "Cannot record hardware configuration",
        ),
    ] {
        let out = Command::new(cmd)
            .args(args)
            .output()
            .map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(msg.into());
        }
        fs::write(output.join(file), out.stdout).map_err(|e| e.to_string())?;
    }
    let status = Command::new(worker)
        .current_dir(root)
        .arg("experiment")
        .arg(resolved_path)
        .arg(output)
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("OxCaml experiment failed: {status}"));
    }
    let notes = if matches!(kind, OcamlKind::Hardware) {
        json::json!({
            "scope": "Hardcaml cycle simulation and RTL generation; no FPGA execution or synthesis",
            "search": concat!(
                "exhaustive configured grid; single-design evaluator available ",
                "for future Rust ask/tell integration"
            ),
            "objective": concat!(
                "maximize reciprocal cycles per vector subject to corpus error and ",
                "signed-multiplier-output-bit budgets; infeasible reward is negative ",
                "normalized constraint violation"
            ),
            "resources": concat!(
                "pre-synthesis graph statistics, not LUTs, DSPs, area, power or ",
                "maximum clock frequency"
            ),
            "timing": concat!(
                "reset excluded; pipeline fill and drain included; unlimited input ",
                "bandwidth; no host-transfer cost"
            ),
            "precision": concat!(
                "signed fixed point with bits-2 fractional bits; nearest rounding ",
                "with halfway cases away from zero; full-width difference, square ",
                "and accumulation"
            )
        })
    } else {
        let audit = Command::new("python3")
            .current_dir(root)
            .arg(root.join("admin/ops/audit_simd.py"))
            .arg(output)
            .status()
            .map_err(|e| e.to_string())?;
        if !audit.success() {
            return Err("OxCaml generated-code audit failed".into());
        }
        json::json!({
            "timing": concat!(
                "monotonic samples collected inside the scheduler; geometric iteration ",
                "counts; Core_bench regression with 100 bootstrap trials; raw samples ",
                "and analysis saved"
            ),
            "allocation": concat!(
                "GC counters retain the runtime domain/global semantics; not aggregate ",
                "worker allocation. Cycle counter is not collected; only wall-time ",
                "regressions are interpreted"
            ),
            "comparison": concat!(
                "same formula definitions and inputs; float64; SLEEF 3.9.0 vector ",
                "elementary functions"
            ),
            "phases": concat!(
                "calibration searches backend/workers/block size; independent confirmation ",
                "uses changed inputs; packed_pipeline includes refill/run/fold; ",
                "direct_pipeline generates points/evaluates/reduces"
            ),
            "hardware_caveat": "uncontrolled local machine load; measurements are exploratory",
            "scope": "local microbenchmarks; no Rust comparison or optimizer convergence claim"
        })
    };
    let encoded = json::pretty_string(&notes).map_err(|e| e.to_string())?;
    fs::write(output.join("notes.json"), encoded).map_err(|e| e.to_string())?;
    Ok(())
}

pub(super) fn execute(
    root: &Path,
    path: &Path,
    rounds: Option<u32>,
    engine: BuildSystem,
) -> Result<bool, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let Ok(value) = baux::artifact::toml::from_str::<json::Value>(&text) else {
        return Ok(false);
    };
    let kind = match value["experiment"].as_str() {
        Some("oxcaml-catalogue") => OcamlKind::Catalogue,
        Some("hardcaml-distance") => OcamlKind::Hardware,
        _ => return Ok(false),
    };
    let (binary, model, optimizer, recipe, build) = match kind {
        OcamlKind::Catalogue => (
            "benchmarks.exe",
            "sfu-catalogue",
            "oxcaml-catalogue",
            "core-bench-packed-scheduling",
            "build",
        ),
        OcamlKind::Hardware => {
            if rounds.is_some() {
                return Err(concat!(
                    "Hardcaml runs enumerate the configured design grid; ",
                    "set samples instead of --rounds"
                )
                .into());
            }
            (
                "hardware_bench.exe",
                "squared-distance-circuit",
                "hardcaml-distance",
                "exhaustive-circuit-grid",
                "hardware-build",
            )
        }
    };
    if matches!(kind, OcamlKind::Catalogue) {
        engine.run(root, "//ocaml:tool", &["deps".into()])?;
    }
    engine.run(root, "//ocaml:tool", &[build.into()])?;
    let worker = root
        .join(".cache/baux/ocaml-build/default/bin")
        .join(binary);
    let commit = runs::jj(root, &["log", "-r", "@", "--no-graph", "-T", "commit_id"])?;
    let output = root.join(".cache/baux/runs/ocaml").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos()
            .to_string(),
    );
    fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let requested = output.join("requested.toml");
    let resolved_path = output.join("config.toml");
    fs::write(&requested, &text).map_err(|e| e.to_string())?;
    let mut resolve = Command::new(&worker);
    resolve.arg("resolve").arg(&requested).arg(&resolved_path);
    if let Some(rounds) = rounds {
        resolve.arg(rounds.to_string());
    }
    let status = resolve.status().map_err(|e| e.to_string())?;
    if !status.success() {
        return Err("OCaml rejected the experiment configuration".into());
    }
    let resolved = fs::read_to_string(&resolved_path).map_err(|e| e.to_string())?;
    let mut record = runs::start_worker(root, &output, &resolved, commit.trim(), &worker)?;
    record.model = model.into();
    record.optimizer = optimizer.into();
    record.recipe = recipe.into();
    record.protocol = runs::digest(resolved.as_bytes());
    let result = record_ocaml(root, &output, &worker, &resolved_path, kind);
    runs::finish(root, &mut record, &result)?;
    result?;
    println!("{optimizer} evidence: {}", output.display());
    Ok(true)
}
