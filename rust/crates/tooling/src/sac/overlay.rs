//! Regime 1 micro-crate overlay compiler and test executor.
//!
//! Compiles ONLY the edited pure FBIP module items + affected `#[test]` readers
//! against Buck2's pre-built `LPPRI` `.rlib` and `CPPLI` deps directory,
//! delivering `~220-450 ms` compile+link+exec verification with 100% real
//! `rustc`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use super::lex::{TokKind, tokenize};
use super::memo::{CrateArt, MemoStore};
use super::types::{CrateSpec, FileSnap, ItemKind, ItemVis, PlanStep};

/// Result of attempting a Regime 1 micro-crate overlay run.
pub enum PatchResult {
    /// Compiled and all affected `R_delta` tests passed.
    Passed { compile_ms: u64, exec_ms: u64 },
    /// Real compilation error in edited code or failing test assertion.
    Failed {
        compile_ms: u64,
        exec_ms: u64,
        detail: String,
    },
    /// Privacy or link boundary reached: caller must escalate soundly to Regime
    /// 2.
    Escalate(String),
}

fn find_rustc(root: &Path) -> Option<(PathBuf, PathBuf)> {
    let base = root.join("buck-out/dev/art/toolchains/__rust-host-sysroot__");
    let entries = fs::read_dir(&base).ok()?;
    for entry in entries.flatten() {
        let rustc = entry.path().join("sysroot/bin/rustc");
        if rustc.is_file() {
            let sysroot = entry.path().join("sysroot");
            return Some((rustc, sysroot));
        }
    }
    None
}

fn resolve_art(root: &Path, spec: &CrateSpec, memo: &MemoStore) -> Result<CrateArt, String> {
    if let Ok(Some(art)) = memo.load_art(spec.name)
        && Path::new(&art.rustc).is_file()
        && Path::new(&art.rlib).is_file()
        && Path::new(&art.deps_dir).is_dir()
    {
        return Ok(art);
    }
    let (rustc, sysroot) = find_rustc(root)
        .ok_or_else(|| "Buck2 host rustc sysroot not materialized yet".to_owned())?;
    let rlib = buck_rlib(root, spec.lib_target)?;
    let deps = deps_dir(Path::new(&rlib))
        .ok_or_else(|| format!("missing CPPLI depslink dir next to {rlib}"))?;
    let art = CrateArt {
        rustc: rustc.to_string_lossy().to_string(),
        sysroot: sysroot.to_string_lossy().to_string(),
        rlib,
        deps_dir: deps.to_string_lossy().to_string(),
    };
    let _ = memo.save_art(spec.name, &art);
    Ok(art)
}

fn buck_rlib(root: &Path, lib_target: &str) -> Result<String, String> {
    let rlib_target = format!("{lib_target}[static_pic]");
    let shared_target = format!("{lib_target}[shared]");
    let out = Command::new(root.join("admin/tools/buck2w"))
        .current_dir(root)
        .args(["build", "--show-full-output", &rlib_target, &shared_target])
        .output()
        .map_err(|e| format!("buck2w build {rlib_target}: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).to_string());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let path = text
        .lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            let tgt = parts.next()?;
            let out_path = parts.next()?;
            (tgt.ends_with("[static_pic]") || out_path.ends_with(".rlib"))
                .then(|| out_path.to_owned())
        })
        .ok_or_else(|| format!("no rlib output path from buck2 for {rlib_target}"))?;
    Ok(path)
}

fn deps_dir(rlib: &Path) -> Option<PathBuf> {
    let crate_dir = rlib.parent()?.parent()?;
    let cand = crate_dir
        .join("CPPLI-None-depslink-symlinked_dirs")
        .join("0");
    cand.is_dir().then_some(cand)
}

pub(super) fn rewrite_paths(code: &str, crate_ident: &str, mod_prefix: &str) -> String {
    let tokens = tokenize(code);
    let mut out = String::with_capacity(code.len() + 64);
    let mut cursor = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = &tokens[i];
        let path_root = tok.kind == TokKind::Ident
            && (tok.text == "crate" || tok.text == "super")
            && tokens.get(i + 1).is_some_and(|t| t.text == "::");
        if !path_root {
            i += 1;
            continue;
        }
        let start = tok.start;
        let mut cur: Vec<&str> = mod_prefix
            .split("::")
            .filter(|part| !part.is_empty())
            .collect();
        let mut j = i;
        while j < tokens.len()
            && tokens[j].kind == TokKind::Ident
            && (tokens[j].text == "crate" || tokens[j].text == "super")
            && tokens.get(j + 1).is_some_and(|t| t.text == "::")
        {
            if tokens[j].text == "crate" {
                cur.clear();
            } else {
                cur.pop();
            }
            j += 2;
        }
        out.push_str(&code[cursor..start]);
        out.push_str(crate_ident);
        for part in &cur {
            out.push_str("::");
            out.push_str(part);
        }
        out.push_str("::");
        cursor = tokens[j - 1].end;
        i = j;
    }
    out.push_str(&code[cursor..]);
    out
}

fn synth_overlay(
    src: &str,
    snap: &FileSnap,
    crate_ident: &str,
    wanted_tests: &BTreeSet<String>,
) -> String {
    let mut out = String::with_capacity(src.len() + 512);
    out.push_str("#![allow(dead_code, unused_imports, unused_variables, clippy::all)]\n");
    out.push_str("extern crate alloc;\n");
    out.push_str(&format!("extern crate {crate_ident};\n"));
    for u in &snap.uses {
        let trimmed = u.trim();
        if !trimmed.starts_with("use super::*") && !trimmed.starts_with("use self::") {
            out.push_str(&rewrite_paths(trimmed, crate_ident, &snap.mod_prefix));
            out.push('\n');
        }
    }
    for item in &snap.items {
        if item.in_cfgtest() || item.is_test() || item.in_impl() || item.end > src.len() {
            continue;
        }
        if matches!(item.kind, ItemKind::Fn | ItemKind::Const | ItemKind::Static) {
            out.push_str(&rewrite_paths(
                &src[item.start..item.end],
                crate_ident,
                &snap.mod_prefix,
            ));
            out.push('\n');
        } else if item.vis == ItemVis::Public && !snap.mod_prefix.is_empty() {
            out.push_str(&format!(
                "use {crate_ident}::{}::{};\n",
                snap.mod_prefix, item.name
            ));
        }
    }
    out.push_str("\nmod sac_tests {\n    use super::*;\n");
    for item in &snap.items {
        if !item.in_cfgtest() || item.in_impl() || item.end > src.len() {
            continue;
        }
        if item.is_test() && !wanted_tests.contains(&item.test_filter()) {
            continue;
        }
        out.push_str(&rewrite_paths(
            &src[item.start..item.end],
            crate_ident,
            &snap.mod_prefix,
        ));
        out.push('\n');
    }
    out.push_str("}\n");
    out
}

fn boundary_err(stderr: &str) -> bool {
    let boundary_codes = [
        "error[E0603]",
        "error[E0616]",
        "error[E0624]",
        "error[E0432]",
        "error[E0433]",
        "error[E0412]",
        "error[E0425]",
        "error[E0460]",
        "error[E0463]",
        "error[E0514]",
        "error: linking with",
    ];
    boundary_codes.iter().any(|code| stderr.contains(code))
}

/// Compile and execute a Regime 1 micro-crate overlay for `step`.
pub fn run_patch(
    root: &Path,
    spec: &CrateSpec,
    step: &PlanStep,
    snap: &FileSnap,
    memo: &MemoStore,
) -> PatchResult {
    let art = match resolve_art(root, spec, memo) {
        Ok(a) => a,
        Err(reason) => return PatchResult::Escalate(reason),
    };
    let file_path = root.join(&snap.rel_path);
    let Ok(src) = fs::read_to_string(&file_path) else {
        return PatchResult::Escalate(format!("unreadable {}", snap.rel_path));
    };
    let wanted: BTreeSet<String> = step.tests.iter().cloned().collect();
    let code = synth_overlay(&src, snap, spec.ident, &wanted);
    let dir = root.join(".cache/baux/sac_patch");
    if let Err(e) = fs::create_dir_all(&dir) {
        return PatchResult::Escalate(format!("mkdir patch dir: {e}"));
    }
    let rs_path = dir.join(format!("{}_patch.rs", spec.ident));
    let bin_path = dir.join(format!("{}_patch_test", spec.ident));
    if let Err(e) = fs::write(&rs_path, code) {
        return PatchResult::Escalate(format!("write patch: {e}"));
    }
    let t0 = Instant::now();
    let mut cmd = Command::new(&art.rustc);
    cmd.args([
        "--edition=2024",
        "--sysroot",
        &art.sysroot,
        "--test",
        "-Copt-level=0",
        "-Ccodegen-units=1",
        "-Cembed-bitcode=no",
        &format!("--extern={}={}", spec.ident, art.rlib),
        &format!("-Ldependency={}", art.deps_dir),
    ]);
    if cfg!(target_os = "macos") {
        cmd.args([
            "-Clink-arg=-Wl,-dead_strip",
            "-Clink-arg=-framework",
            "-Clink-arg=Metal",
            "-Clink-arg=-framework",
            "-Clink-arg=Foundation",
            "-Clink-arg=-framework",
            "-Clink-arg=CoreGraphics",
            "-Clink-arg=-lc++",
        ]);
    }
    cmd.arg(&rs_path).arg("-o").arg(&bin_path);
    let comp = match cmd.output() {
        Ok(o) => o,
        Err(e) => return PatchResult::Escalate(format!("spawn rustc: {e}")),
    };
    let compile_ms = t0.elapsed().as_millis() as u64;
    if !comp.status.success() {
        let stderr = String::from_utf8_lossy(&comp.stderr).to_string();
        if boundary_err(&stderr) {
            return PatchResult::Escalate("overlay hit crate privacy/link boundary".into());
        }
        return PatchResult::Failed {
            compile_ms,
            exec_ms: 0,
            detail: stderr,
        };
    }
    let t1 = Instant::now();
    let run = match Command::new(&bin_path).output() {
        Ok(o) => o,
        Err(e) => return PatchResult::Escalate(format!("run patch test: {e}")),
    };
    let exec_ms = t1.elapsed().as_millis() as u64;
    if run.status.success() {
        PatchResult::Passed {
            compile_ms,
            exec_ms,
        }
    } else {
        let detail = format!(
            "{}\n{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        PatchResult::Failed {
            compile_ms,
            exec_ms,
            detail,
        }
    }
}
