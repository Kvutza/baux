//! Top-level execution driver for `./baux sac` (`plan`, `verify`, `watch`,
//! `status`, `reset`) across all four Acar change-propagation regimes.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, UNIX_EPOCH};

use super::memo::MemoStore;
use super::overlay::{PatchResult, run_patch};
use super::rsp::plan_crates;
use super::scan::scan_crates;
use super::types::{
    CRATES, CrateSpec, FileSnap, PlanStep, Regime, RunReport, StepReport, find_crate,
};

/// Execution options shared by `plan`, `verify`, and `watch`.
#[derive(Clone, Debug)]
pub struct SacOpts {
    pub crate_filter: Option<String>,
    pub allow_patch: bool,
    pub seed_only: bool,
    pub json: bool,
}

impl Default for SacOpts {
    fn default() -> Self {
        Self {
            crate_filter: None,
            allow_patch: true,
            seed_only: false,
            json: false,
        }
    }
}

/// Resolve selected workspace crates in topological order.
pub fn select_crates(filter: Option<&str>) -> Result<Vec<&'static CrateSpec>, String> {
    if let Some(names) = filter {
        let mut out = Vec::new();
        for name in names.split(',') {
            let name = name.trim();
            if name.is_empty() {
                continue;
            }
            out.push(find_crate(name).ok_or_else(|| format!("unknown SAC crate: {name}"))?);
        }
        return Ok(out);
    }
    Ok(CRATES
        .iter()
        .filter(|c| !c.macos_only || cfg!(target_os = "macos"))
        .collect())
}

fn overlay_snaps(
    base: &BTreeMap<String, FileSnap>,
    patched: &BTreeMap<String, FileSnap>,
) -> BTreeMap<String, FileSnap> {
    let mut merged = base.clone();
    for (k, v) in patched {
        merged.insert(k.clone(), v.clone());
    }
    merged
}

/// Buck2 BXL impacted-test bound for a file set (target granularity).
/// Advisory outer bound only: SAC's per-test selection stays authoritative.
pub fn impacted(root: &Path, files: &[String]) -> Result<Vec<String>, String> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let mut cmd = Command::new(root.join("admin/tools/buck2w"));
    cmd.current_dir(root);
    cmd.args(["bxl", "//admin/buck2:baux.bxl:impacted_tests", "--"]);
    for f in files {
        cmd.arg(format!("--files={f}"));
    }
    let out = cmd
        .output()
        .map_err(|e| format!("buck2w bxl impacted_tests: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "sac: impacted_tests failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Ok(text
        .lines()
        .filter(|l| l.starts_with("root//"))
        .map(str::to_owned)
        .collect())
}

/// Compute a propagation plan without running compilers or tests.
pub fn compute_plan(
    root: &Path,
    opts: &SacOpts,
) -> Result<(u64, u64, Vec<PlanStep>, Vec<String>), String> {
    let specs = select_crates(opts.crate_filter.as_deref())?;
    let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
    let memo = MemoStore::open_default(root);
    let base = memo.load_for(&names)?;
    let patched = memo.load_patched()?;
    let last_ok = overlay_snaps(&base, &patched);

    let t0 = Instant::now();
    let curr = scan_crates(root, &specs, &last_ok);
    let scan_ms = t0.elapsed().as_millis() as u64;

    let t1 = Instant::now();
    let steps = build_steps(
        &specs,
        &base,
        &last_ok,
        &curr,
        patched.is_empty(),
        opts.allow_patch,
    );
    let diff_ms = t1.elapsed().as_millis() as u64;
    let mut dirty: Vec<String> = curr
        .iter()
        .filter(|(k, v)| last_ok.get(*k) != Some(*v))
        .map(|(k, _)| k.clone())
        .collect();
    dirty.extend(last_ok.keys().filter(|k| !curr.contains_key(*k)).cloned());
    Ok((scan_ms, diff_ms, steps, dirty))
}

fn build_steps(
    specs: &[&CrateSpec],
    base: &BTreeMap<String, FileSnap>,
    last_ok: &BTreeMap<String, FileSnap>,
    curr: &BTreeMap<String, FileSnap>,
    no_patched: bool,
    allow_patch: bool,
) -> Vec<PlanStep> {
    if no_patched {
        return plan_crates(specs, base, curr, allow_patch);
    }
    let check_ok = plan_crates(specs, last_ok, curr, allow_patch);
    let from_base = plan_crates(specs, base, curr, allow_patch);
    check_ok
        .into_iter()
        .zip(from_base)
        .map(|(ok_step, base_step)| {
            if ok_step.regime == Regime::Cutoff {
                ok_step
            } else {
                base_step
            }
        })
        .collect()
}

/// Seed the memo store with current workspace snapshots (after an external
/// green build).
pub fn seed_store(root: &Path, opts: &SacOpts) -> Result<usize, String> {
    let specs = select_crates(opts.crate_filter.as_deref())?;
    let memo = MemoStore::open_default(root);
    let curr = scan_crates(root, &specs, &BTreeMap::new());
    let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
    memo.save_snaps(&names, &curr)?;
    memo.clear_patched(&names)?;
    Ok(curr.len())
}

/// Execute self-adjusting verification across all selected crates.
pub fn run_verify(root: &Path, opts: &SacOpts) -> Result<RunReport, String> {
    let total_t0 = Instant::now();
    if opts.seed_only {
        seed_store(root, opts)?;
        return Ok(RunReport {
            scan_ms: total_t0.elapsed().as_millis() as u64,
            diff_ms: 0,
            total_ms: total_t0.elapsed().as_millis() as u64,
            steps: Vec::new(),
        });
    }
    let specs = select_crates(opts.crate_filter.as_deref())?;
    let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
    let memo = MemoStore::open_default(root);
    let base = memo.load_for(&names)?;
    let patched = memo.load_patched()?;
    let last_ok = overlay_snaps(&base, &patched);

    let t0 = Instant::now();
    let curr = scan_crates(root, &specs, &last_ok);
    let scan_ms = t0.elapsed().as_millis() as u64;

    let t1 = Instant::now();
    let steps = build_steps(
        &specs,
        &base,
        &last_ok,
        &curr,
        patched.is_empty(),
        opts.allow_patch,
    );
    let diff_ms = t1.elapsed().as_millis() as u64;

    // Steps are independent across crates (memo saves are per-crate and
    // success-gated), so execute them concurrently and let the Buck2
    // daemon multiplex the underlying actions.
    let reports: Vec<StepReport> = thread::scope(|scope| {
        let handles: Vec<_> = specs
            .iter()
            .zip(&steps)
            .map(|(spec, step)| scope.spawn(|| exec_step(root, spec, step, &curr, &memo)))
            .collect();
        let mut out = Vec::with_capacity(handles.len());
        for handle in handles {
            let rep = handle
                .join()
                .map_err(|_| "sac step panicked".to_string())??;
            out.push(rep);
        }
        Ok::<Vec<StepReport>, String>(out)
    })?;
    Ok(RunReport {
        scan_ms,
        diff_ms,
        total_ms: total_t0.elapsed().as_millis() as u64,
        steps: reports,
    })
}

fn exec_step(
    root: &Path,
    spec: &CrateSpec,
    step: &PlanStep,
    curr: &BTreeMap<String, FileSnap>,
    memo: &MemoStore,
) -> Result<StepReport, String> {
    if step.regime == Regime::Cutoff {
        return Ok(StepReport {
            crate_name: step.crate_name.clone(),
            regime: Regime::Cutoff,
            reason: step.reason.clone(),
            tests_run: 0,
            total_tests: step.total_tests,
            compile_ms: 0,
            exec_ms: 0,
            ok: true,
        });
    }
    if step.regime == Regime::Patch
        && let Some(rel) = step.dirty_files.first()
        && let Some(snap) = curr.get(rel)
    {
        match run_patch(root, spec, step, snap, memo) {
            PatchResult::Passed {
                compile_ms,
                exec_ms,
            } => {
                memo.save_patched(snap)?;
                return Ok(StepReport {
                    crate_name: step.crate_name.clone(),
                    regime: Regime::Patch,
                    reason: step.reason.clone(),
                    tests_run: step.tests.len(),
                    total_tests: step.total_tests,
                    compile_ms,
                    exec_ms,
                    ok: true,
                });
            }
            PatchResult::Failed {
                compile_ms,
                exec_ms,
                detail,
            } => {
                eprintln!("{detail}");
                return Ok(StepReport {
                    crate_name: step.crate_name.clone(),
                    regime: Regime::Patch,
                    reason: "patch verification failed".into(),
                    tests_run: step.tests.len(),
                    total_tests: step.total_tests,
                    compile_ms,
                    exec_ms,
                    ok: false,
                });
            }
            PatchResult::Escalate(_) => {}
        }
    }
    run_buck(root, spec, step, curr, memo)
}

fn run_buck(
    root: &Path,
    spec: &CrateSpec,
    step: &PlanStep,
    curr: &BTreeMap<String, FileSnap>,
    memo: &MemoStore,
) -> Result<StepReport, String> {
    let t0 = Instant::now();
    let mut cmd = Command::new(root.join("admin/tools/buck2w"));
    cmd.current_dir(root);
    let (regime, tests_run) = if step.regime == Regime::Full {
        cmd.args(["test", &step.test_target]);
        (Regime::Full, step.total_tests)
    } else if step.tests.is_empty() {
        cmd.args(["build", &step.lib_target]);
        (Regime::Select, 0)
    } else {
        cmd.args(["test", &step.test_target, "--", "--test-arg=--exact"]);
        for t in &step.tests {
            cmd.arg(format!("--test-arg={t}"));
        }
        (Regime::Select, step.tests.len())
    };
    let out = cmd
        .output()
        .map_err(|e| format!("buck2w {}: {e}", step.crate_name))?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let ok = out.status.success();
    if ok {
        memo.save_snaps(&[spec.name], curr)?;
        memo.clear_patched(&[spec.name])?;
    } else {
        eprintln!("{}", String::from_utf8_lossy(&out.stderr));
        eprintln!("{}", String::from_utf8_lossy(&out.stdout));
    }
    Ok(StepReport {
        crate_name: step.crate_name.clone(),
        regime,
        reason: step.reason.clone(),
        tests_run,
        total_tests: step.total_tests,
        compile_ms: elapsed_ms,
        exec_ms: 0,
        ok,
    })
}

fn collectpaths(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collectpaths(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// True when every scanned file's mtime/length still matches its snapshot.
/// One-shot `verify` never uses this gate (it always full-scans), so
/// timestamp-preserving edits cannot be missed outside the watch loop.
fn statfresh(root: &Path, specs: &[&CrateSpec], snaps: &BTreeMap<String, FileSnap>) -> bool {
    let mut paths = Vec::new();
    for spec in specs {
        collectpaths(&root.join(spec.src_dir), &mut paths);
    }
    if paths.len() != snaps.len() {
        return false;
    }
    paths.iter().all(|path| {
        let rel = path
            .strip_prefix(root)
            .ok()
            .map(|p| p.to_string_lossy().replace('\\', "/"));
        let Some(rel) = rel else { return false };
        let Some(snap) = snaps.get(&rel) else {
            return false;
        };
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64);
        mtime == Some(snap.mtime_ns) && meta.len() == snap.byte_len
    })
}

/// Persistent in-memory resident SAC watch loop (polls file mtimes at
/// `poll_ms`).
pub fn run_watch(
    root: &Path,
    opts: &SacOpts,
    poll_ms: u64,
    max_cycles: usize,
) -> Result<(), String> {
    let specs = select_crates(opts.crate_filter.as_deref())?;
    let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
    let memo = MemoStore::open_default(root);
    let mut base = memo.load_for(&names)?;
    let mut last_ok = overlay_snaps(&base, &memo.load_patched()?);
    if base.is_empty() {
        let initial = scan_crates(root, &specs, &BTreeMap::new());
        let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
        memo.save_snaps(&names, &initial)?;
        base = initial.clone();
        last_ok = initial;
        println!("sac watch: seeded {} files in memory", base.len());
    }
    let mut has_patched = !memo.load_patched()?.is_empty();
    let mut cycles = 0usize;
    loop {
        if !base.is_empty() && statfresh(root, &specs, &last_ok) {
            thread::sleep(Duration::from_millis(poll_ms.max(25)));
            continue;
        }
        let t0 = Instant::now();
        let curr = scan_crates(root, &specs, &last_ok);
        let steps = build_steps(
            &specs,
            &base,
            &last_ok,
            &curr,
            !has_patched,
            opts.allow_patch,
        );
        let active: Vec<(&CrateSpec, PlanStep)> = specs
            .iter()
            .copied()
            .zip(steps)
            .filter(|(_, s)| s.regime != Regime::Cutoff)
            .collect();
        if !active.is_empty() {
            let scan_ms = t0.elapsed().as_millis();
            for (spec, step) in active {
                let rep = exec_step(root, spec, &step, &curr, &memo)?;
                println!(
                    "sac[{}] {}: {} ({}/{} tests, scan={}ms compile={}ms exec={}ms) -> {}",
                    rep.regime.tag(),
                    rep.crate_name,
                    rep.reason,
                    rep.tests_run,
                    rep.total_tests,
                    scan_ms,
                    rep.compile_ms,
                    rep.exec_ms,
                    if rep.ok { "ok" } else { "FAIL" }
                );
                if rep.ok {
                    if rep.regime == Regime::Patch {
                        let p = memo.load_patched()?;
                        has_patched = !p.is_empty();
                        last_ok = overlay_snaps(&base, &p);
                    } else {
                        base = memo.load_for(&names)?;
                        has_patched = false;
                        last_ok = base.clone();
                    }
                }
            }
            cycles += 1;
            if max_cycles > 0 && cycles >= max_cycles {
                return Ok(());
            }
        }
        thread::sleep(Duration::from_millis(poll_ms.max(25)));
    }
}
