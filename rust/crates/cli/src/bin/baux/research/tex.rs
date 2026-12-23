use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime};

#[derive(clap::Args, Clone, Debug, Default)]
pub struct TexArgs {
    /// Theme name (`stix2`, `pagella`, `termes`, `lmodern`) and/or Lean module
    /// names (short names like `KronScreen` resolve automatically).
    pub targets: Vec<String>,
    /// Gate 3 publication mode (proof-DAG `\ref` closure + zero-Lean-leak
    /// lint).
    #[arg(long)]
    pub paper: bool,
    /// Include definitions and inductives (default: theorems only).
    #[arg(long)]
    pub all: bool,
    /// Emit `.tex` only without running `tectonic`.
    #[arg(long)]
    pub no_pdf: bool,
    /// Optional theme override (`stix2`, `pagella`, `termes`, `lmodern`).
    #[arg(short, long)]
    pub theme: Option<String>,
    /// Optional pipe-delimited empirical table file.
    #[arg(long)]
    pub tables: Option<PathBuf>,
    /// Output stem inside `.cache/baux/papers/` (or explicit `.tex` path).
    #[arg(short, long)]
    pub out: Option<PathBuf>,
}

const THEMES: [&str; 7] = [
    "bv",
    "newcm",
    "xcharter",
    "garamond",
    "libertinus",
    "erewhon",
    "kp",
];

fn mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok()?.modified().ok()
}

fn is_stale(target: &Path, inputs: &[PathBuf]) -> bool {
    let Some(t) = mtime(target) else {
        return true;
    };
    inputs.iter().filter_map(|p| mtime(p)).any(|m| m > t)
}

fn ensure_bin(lean_dir: &Path) -> Result<PathBuf, String> {
    let bin = lean_dir.join(".lake/build/bin/emit-tex");
    let inputs = [
        lean_dir.join("BauxResearch/Codegen/EmitTex.lean"),
        lean_dir.join("lakefile.lean"),
    ];
    if is_stale(&bin, &inputs) {
        let mut build = Command::new("lake");
        build.current_dir(lean_dir).args(["build", "emit-tex"]);
        crate::execute(build)?;
    }
    if !bin.is_file() {
        return Err(format!(
            "missing native emitter binary at {}",
            bin.display()
        ));
    }
    Ok(bin)
}

fn load_env(lean_dir: &Path, cache_dir: &Path) -> Result<(String, String), String> {
    let stamp = cache_dir.join("lean.env");
    let inputs = [
        lean_dir.join("lakefile.lean"),
        lean_dir.join("lake-manifest.json"),
        lean_dir.join("lean-toolchain"),
    ];
    if is_stale(&stamp, &inputs) {
        let out = Command::new("lake")
            .current_dir(lean_dir)
            .args([
                "env",
                "sh",
                "-c",
                "printf '%s\\n%s\\n' \"$LEAN_PATH\" \"$(lean --print-prefix)\"",
            ])
            .stderr(Stdio::inherit())
            .output()
            .map_err(|e| format!("failed to probe lake env: {e}"))?;
        if !out.status.success() {
            return Err("lake env probe failed".into());
        }
        let text =
            String::from_utf8(out.stdout).map_err(|e| format!("non-UTF-8 lake env output: {e}"))?;
        fs::create_dir_all(cache_dir)
            .map_err(|e| format!("create {}: {e}", cache_dir.display()))?;
        fs::write(&stamp, &text).map_err(|e| format!("write {}: {e}", stamp.display()))?;
    }
    let raw = fs::read_to_string(&stamp).map_err(|e| format!("read {}: {e}", stamp.display()))?;
    let mut lines = raw.lines();
    let lean_path = lines.next().unwrap_or_default().trim().to_owned();
    let sysroot = lines.next().unwrap_or_default().trim().to_owned();
    if lean_path.is_empty() || sysroot.is_empty() {
        return Err(format!("malformed env cache at {}", stamp.display()));
    }
    Ok((lean_path, sysroot))
}

fn find_olean(dir: &Path, stem: &str, base: &Path) -> Option<String> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_olean(&path, stem, base) {
                return Some(found);
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("olean")
            && path.file_stem().and_then(|s| s.to_str()) == Some(stem)
        {
            let rel = path.strip_prefix(base).ok()?;
            let no_ext = rel.with_extension("");
            let parts: Vec<&str> = no_ext
                .components()
                .filter_map(|c| c.as_os_str().to_str())
                .collect();
            return Some(parts.join("."));
        }
    }
    None
}

fn resolve_mod(lean_dir: &Path, raw: &str) -> String {
    if raw.contains('.') {
        return raw.to_owned();
    }
    let base = lean_dir.join(".lake/build/lib/lean");
    let pkg = base.join("BauxResearch");
    find_olean(&pkg, raw, &base).unwrap_or_else(|| raw.to_owned())
}

fn parse_targets(lean_dir: &Path, args: &TexArgs) -> (String, Vec<String>) {
    let mut theme = args.theme.clone();
    let mut mods: Vec<String> = Vec::new();
    for tok in &args.targets {
        if theme.is_none() && THEMES.contains(&tok.as_str()) {
            theme = Some(tok.clone());
        } else {
            mods.push(resolve_mod(lean_dir, tok));
        }
    }
    (theme.unwrap_or_else(|| "bv".to_owned()), mods)
}

fn resolve_tex(
    root: &Path,
    cache_dir: &Path,
    args: &TexArgs,
    theme: &str,
    mods: &[String],
) -> PathBuf {
    match &args.out {
        Some(p) if p.extension().is_some() => {
            if p.is_absolute() {
                p.clone()
            } else {
                root.join(p)
            }
        }
        Some(p) => cache_dir.join(format!("{}.tex", p.display())),
        None => {
            let suffix = if mods.len() == 1 {
                let short = mods[0].rsplit('.').next().unwrap_or("mod");
                format!("_{}", short.to_lowercase())
            } else {
                String::new()
            };
            let stem = if args.paper {
                format!("baux_paper_{theme}{suffix}")
            } else if theme == "bv" && suffix.is_empty() {
                "baux_ledger".to_owned()
            } else {
                format!("baux_{theme}{suffix}")
            };
            cache_dir.join(format!("{stem}.tex"))
        }
    }
}

fn run_emit(
    root: &Path,
    lean_dir: &Path,
    cache_dir: &Path,
    args: &TexArgs,
    theme: &str,
    mods: &[String],
    tex_path: &Path,
) -> Result<(String, u128), String> {
    let bin = ensure_bin(lean_dir)?;
    let (lean_path, sysroot) = load_env(lean_dir, cache_dir)?;
    let emit_t0 = Instant::now();
    let mut cmd = Command::new(&bin);
    cmd.current_dir(lean_dir)
        .env("LEAN_PATH", &lean_path)
        .env("LEAN_SYSROOT", &sysroot);
    let lib_dir = Path::new(&sysroot).join("lib/lean");
    #[cfg(target_os = "macos")]
    cmd.env("DYLD_LIBRARY_PATH", &lib_dir);
    #[cfg(target_os = "linux")]
    cmd.env("LD_LIBRARY_PATH", &lib_dir);

    cmd.args(["--theme", theme]);
    if args.paper {
        cmd.args(["--mode", "paper"]);
    }
    if !args.all {
        cmd.arg("--theorems");
    }
    let default_tbl = cache_dir.join("surrogate_bench.tsv");
    let tbl_path = args
        .tables
        .clone()
        .or_else(|| (!args.paper && default_tbl.is_file()).then_some(default_tbl));
    if let Some(tbl) = tbl_path {
        let abs = if tbl.is_absolute() {
            tbl
        } else {
            root.join(tbl)
        };
        cmd.arg("--tables").arg(abs);
    }
    cmd.arg("--out").arg(tex_path).args(mods);

    let emit_out = cmd
        .output()
        .map_err(|e| format!("failed to run {}: {e}", bin.display()))?;
    if !emit_out.status.success() {
        let err = String::from_utf8_lossy(&emit_out.stderr);
        let out = String::from_utf8_lossy(&emit_out.stdout);
        return Err(format!("emit-tex failed:\n{out}{err}"));
    }
    let msg = String::from_utf8_lossy(&emit_out.stdout).trim().to_owned();
    Ok((msg, emit_t0.elapsed().as_millis()))
}

fn run_tectonic(root: &Path, cache_dir: &Path, tex_path: &Path) -> Result<u128, String> {
    let pdf_t0 = Instant::now();
    let out_dir = tex_path.parent().unwrap_or(cache_dir);
    let sty_dir = root.join("papers");
    let tec_out = Command::new("tectonic")
        .current_dir(root)
        .args([
            "-X",
            "compile",
            "-Z",
            &format!("search-path={}", sty_dir.display()),
        ])
        .arg(tex_path)
        .arg("-o")
        .arg(out_dir)
        .output()
        .map_err(|e| format!("failed to run tectonic: {e}"))?;
    if !tec_out.status.success() {
        let err = String::from_utf8_lossy(&tec_out.stderr);
        let out = String::from_utf8_lossy(&tec_out.stdout);
        return Err(format!("tectonic failed:\n{out}{err}"));
    }
    Ok(pdf_t0.elapsed().as_millis())
}

pub fn run(root: &Path, args: &TexArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let lean_dir = root.join("research/lean");
    let cache_dir = root.join(".cache/baux/papers");
    fs::create_dir_all(&cache_dir).map_err(|e| format!("create {}: {e}", cache_dir.display()))?;

    let (theme, mods) = parse_targets(&lean_dir, args);
    let tex_path = resolve_tex(root, &cache_dir, args, &theme, &mods);
    let (emit_msg, emit_ms) =
        run_emit(root, &lean_dir, &cache_dir, args, &theme, &mods, &tex_path)?;
    if args.no_pdf {
        println!("tex: {emit_msg} (emit {emit_ms} ms)");
        return Ok(());
    }
    let pdf_ms = run_tectonic(root, &cache_dir, &tex_path)?;
    let total_ms = t0.elapsed().as_millis();
    let pdf_path = tex_path.with_extension("pdf");
    println!(
        "tex: {} -> {} (emit {emit_ms} ms, pdf {pdf_ms} ms, total {total_ms} ms)",
        emit_msg,
        pdf_path.display()
    );
    Ok(())
}
