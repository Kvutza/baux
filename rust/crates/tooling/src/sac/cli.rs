//! Clap CLI commands and human/JSON reporting for `./baux sac`.

use std::path::Path;

use clap::Subcommand;
use deser::Serialize;

use super::drive::{
    SacOpts, compute_plan, impacted, run_verify, run_watch, seed_store, select_crates,
};
use super::memo::MemoStore;
use super::to_json;
use super::types::{PlanStep, Regime, RunReport};

#[derive(Subcommand, Clone, Debug)]
pub enum SacAction {
    /// Compute the four-regime Acar propagation plan without executing builds.
    Plan {
        /// Limit planning to a single workspace crate (e.g. semantics, ir,
        /// baux, resident).
        #[arg(long = "crate")]
        crate_name: Option<String>,
        /// Disable Regime 1 micro-crate overlays and plan Buck2 targets only.
        #[arg(long)]
        no_patch: bool,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Execute self-adjusting verification across dirty crates.
    Verify {
        /// Also check all Rust extraction families and their Lean dependencies.
        #[arg(long, conflicts_with = "json")]
        proofs: bool,
        /// Limit verification to a single workspace crate.
        #[arg(long = "crate")]
        crate_name: Option<String>,
        /// Disable Regime 1 micro-crate overlays and run Buck2 targets only.
        #[arg(long)]
        no_patch: bool,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Analyze top-level module graph (layers, groups, crossings) per crate.
    Analyze {
        /// Analyze one workspace crate (default: all SAC crates).
        #[arg(long = "crate")]
        crate_name: Option<String>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Seed the ACID redb memo store from the current working tree.
    Seed {
        /// Seed only one workspace crate.
        #[arg(long = "crate")]
        crate_name: Option<String>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Keep the RSP graph hot in memory and verify edits on file save.
    Watch {
        /// Limit watch loop to a single workspace crate.
        #[arg(long = "crate")]
        crate_name: Option<String>,
        /// Disable Regime 1 micro-crate overlays.
        #[arg(long)]
        no_patch: bool,
        /// Poll interval in milliseconds.
        #[arg(long, default_value_t = 100)]
        poll_ms: u64,
        /// Stop after N non-empty edit cycles (0 = run indefinitely).
        #[arg(long, default_value_t = 0)]
        max_cycles: usize,
    },
    /// Inspect persisted memo store snapshots and active Regime 1 overlays.
    Status {
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Clear the persisted `.cache/baux/sac.redb` memo store.
    Reset,
}

#[derive(Serialize)]
struct PlanJson {
    scan_ms: u64,
    diff_ms: u64,
    steps: Vec<PlanStep>,
    impacted: Vec<String>,
}

#[derive(Serialize)]
struct StatusJson {
    store_path: String,
    base_files: usize,
    patched_files: usize,
}

#[derive(Serialize)]
struct SeedJson {
    seeded_files: usize,
}

fn make_opts(crate_name: Option<String>, no_patch: bool, json: bool) -> SacOpts {
    SacOpts {
        crate_filter: crate_name,
        allow_patch: !no_patch,
        seed_only: false,
        json,
    }
}

fn print_plan(
    scan_ms: u64,
    diff_ms: u64,
    steps: &[PlanStep],
    impacted: &[String],
    json: bool,
) -> Result<(), String> {
    if json {
        let payload = PlanJson {
            scan_ms,
            diff_ms,
            steps: steps.to_vec(),
            impacted: impacted.to_vec(),
        };
        println!("{}", to_json(&payload)?);
        return Ok(());
    }
    println!("sac plan (scan={}ms diff={}ms):", scan_ms, diff_ms);
    for step in steps {
        println!(
            "  [{:6}] {:20} {:3}/{:<3} tests  {}",
            step.regime.tag(),
            step.crate_name,
            step.tests.len(),
            step.total_tests,
            step.reason
        );
    }
    Ok(())
}

fn print_verify(rep: &RunReport, json: bool) -> Result<(), String> {
    if json {
        println!("{}", to_json(rep)?);
    } else {
        println!(
            "sac verify (scan={}ms diff={}ms total={}ms):",
            rep.scan_ms, rep.diff_ms, rep.total_ms
        );
        for s in &rep.steps {
            let status = if s.ok { "ok" } else { "FAIL" };
            let detail = if s.regime == Regime::Cutoff {
                "0ms".to_owned()
            } else if s.exec_ms > 0 {
                format!("compile={}ms exec={}ms", s.compile_ms, s.exec_ms)
            } else {
                format!("buck={}ms", s.compile_ms)
            };
            println!(
                "  [{:6}] {:20} {:3}/{:<3} tests  {:<24} {}  ({})",
                s.regime.tag(),
                s.crate_name,
                s.tests_run,
                s.total_tests,
                detail,
                status,
                s.reason
            );
        }
    }
    if rep.steps.iter().all(|s| s.ok) {
        Ok(())
    } else {
        Err("sac verification failed".into())
    }
}

/// Dispatch one `./baux sac <subcommand>` invocation.
pub fn run_cli(root: &Path, action: SacAction) -> Result<(), String> {
    match action {
        SacAction::Plan {
            crate_name,
            no_patch,
            json,
        } => {
            let opts = make_opts(crate_name, no_patch, json);
            let (scan_ms, diff_ms, steps, dirty) = compute_plan(root, &opts)?;
            let bound = if json {
                impacted(root, &dirty)?
            } else {
                Vec::new()
            };
            print_plan(scan_ms, diff_ms, &steps, &bound, json)
        }
        SacAction::Verify {
            proofs,
            crate_name,
            no_patch,
            json,
        } => {
            let opts = make_opts(crate_name, no_patch, json);
            let rep = run_verify(root, &opts)?;
            print_verify(&rep, json)?;
            if proofs {
                // A Rust memo hit cannot certify a Lean module or a changed extractor.
                let status = std::process::Command::new(root.join("baux"))
                    .current_dir(root)
                    .args(["research", "coverage"])
                    .status()
                    .map_err(|err| format!("proof verification: {err}"))?;
                if !status.success() {
                    return Err(format!("proof verification failed: {status}"));
                }
            }
            Ok(())
        }
        SacAction::Analyze { crate_name, json } => {
            let specs = select_crates(crate_name.as_deref())?;
            let mut reports = Vec::new();
            for spec in specs {
                let dir = root
                    .join(spec.src_dir)
                    .parent()
                    .map(|p| p.to_path_buf())
                    .ok_or_else(|| format!("bad src_dir for {}", spec.name))?;
                reports.push(super::graph::analyze(&dir)?);
            }
            if json {
                println!("{}", to_json(&reports)?);
            } else {
                for report in &reports {
                    println!(
                        "sac analyze {}: {} modules, {} groups, {} crossings, cycles={:?}",
                        report.crate_name,
                        report.modules.len(),
                        report.groups.len(),
                        report.crossings.len(),
                        report.cycles
                    );
                }
            }
            Ok(())
        }
        SacAction::Seed { crate_name, json } => {
            let opts = make_opts(crate_name, false, json);
            let count = seed_store(root, &opts)?;
            if json {
                println!(
                    "{}",
                    to_json(&SeedJson {
                        seeded_files: count
                    })?
                );
            } else {
                println!("sac seed: recorded {count} source snapshots");
            }
            Ok(())
        }
        SacAction::Watch {
            crate_name,
            no_patch,
            poll_ms,
            max_cycles,
        } => {
            let opts = make_opts(crate_name, no_patch, false);
            run_watch(root, &opts, poll_ms, max_cycles)
        }
        SacAction::Status { json } => {
            let memo = MemoStore::open_default(root);
            let base = memo.load_snaps()?;
            let patched = memo.load_patched()?;
            if json {
                let payload = StatusJson {
                    store_path: memo.path().display().to_string(),
                    base_files: base.len(),
                    patched_files: patched.len(),
                };
                println!("{}", to_json(&payload)?);
            } else {
                println!(
                    "sac status: store={} base_files={} patched_files={}",
                    memo.path().display(),
                    base.len(),
                    patched.len()
                );
            }
            Ok(())
        }
        SacAction::Reset => {
            let memo = MemoStore::open_default(root);
            memo.clear()?;
            println!("sac reset: cleared {}", memo.path().display());
            Ok(())
        }
    }
}
