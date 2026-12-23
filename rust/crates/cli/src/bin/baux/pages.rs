mod pages_build;
mod pages_env;
mod pages_http;
mod pages_kernel;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use baux::artifact::json;
use clap::Subcommand;

use crate::{pages_repl, pages_verify};

#[derive(Subcommand)]
pub enum PagesAction {
    /// Build OCaml 3D CAD UI, export FUSE.jl environments,
    /// run Forester, stamp SRI, and verify.
    Build {
        #[arg(long, default_value = ".cache/pages-bundle")]
        bundle_dir: PathBuf,
    },
    /// Verify CSP, SRI, zero machine-path leaks, and bundle hygiene.
    Check {
        #[arg(long, default_value = ".cache/pages-bundle")]
        bundle_dir: PathBuf,
        /// Check only HTML/CSP/SRI/leak/suffix security rules (skip full bundle
        /// inventory).
        #[arg(long)]
        security_only: bool,
    },
    /// Stamp content-hash cache busters (?v=...) and SHA-384 SRI attributes
    /// onto local assets.
    StampSri {
        #[arg(long, default_value = ".cache/pages-bundle")]
        bundle_dir: PathBuf,
    },
    /// Stage verified Pyodide assets, baux_py.zip, companion scripts, and
    /// repl_manifest.json.
    ReplAssets {
        #[arg(long)]
        wasm_so: Option<PathBuf>,
        #[arg(long = "assets-dir", required = true)]
        assets_dirs: Vec<PathBuf>,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        zip_only: bool,
        #[arg(long)]
        json: bool,
    },
    /// Audit public-tree hygiene, GitHub Actions, Semgrep rules, Python deps,
    /// and Pages bundle.
    Audit {
        #[arg(long)]
        bundle_dir: Option<PathBuf>,
        #[arg(long)]
        no_strict: bool,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        graceful_offline: bool,
        #[arg(long = "ignore-vuln")]
        ignore_vulns: Vec<String>,
        #[arg(long)]
        skip_zizmor: bool,
        #[arg(long)]
        skip_semgrep: bool,
        #[arg(long)]
        skip_pip_audit: bool,
    },
    /// Serve the static bundle with same-origin /api/env and /api/runs
    /// endpoints.
    Serve {
        #[arg(long, default_value = ".cache/pages-bundle")]
        bundle_dir: PathBuf,
        #[arg(long, default_value_t = 8787)]
        port: u16,
    },
    /// Build, verify, and deploy the clean static bundle to origin/gh-pages via
    /// a transient JJ workspace.
    Deploy,
}

pub fn run(root: &Path, command: PagesAction) -> Result<(), String> {
    match command {
        PagesAction::Build { bundle_dir } => {
            pages_build::build(root, &resolve_bundle(root, &bundle_dir))
        }
        PagesAction::Check {
            bundle_dir,
            security_only,
        } => {
            let dir = resolve_bundle(root, &bundle_dir);
            if security_only {
                pages_verify::check_security(&dir)
            } else {
                pages_verify::verify_bundle(&dir)
            }
        }
        PagesAction::StampSri { bundle_dir } => {
            pages_verify::stamp_sri(&resolve_bundle(root, &bundle_dir))
        }
        PagesAction::ReplAssets {
            wasm_so,
            assets_dirs,
            cache_dir,
            offline,
            zip_only,
            json: emit_json,
        } => {
            let resolved_dirs: Vec<PathBuf> = assets_dirs
                .iter()
                .map(|dir| resolve_bundle(root, dir))
                .collect();
            let resolved_cache = cache_dir.as_deref().map(|p| resolve_bundle(root, p));
            let manifest = pages_repl::stage_repl(
                root,
                &pages_repl::ReplStageConfig {
                    wasm_so: wasm_so.as_deref(),
                    assets_dirs: &resolved_dirs,
                    cache_dir: resolved_cache.as_deref(),
                    offline,
                    zip_only,
                },
            )?;
            if emit_json {
                println!(
                    "{}",
                    json::pretty_string(&manifest).map_err(|e| e.to_string())?
                );
            }
            Ok(())
        }
        PagesAction::Audit {
            bundle_dir,
            no_strict,
            offline,
            graceful_offline,
            ignore_vulns,
            skip_zizmor,
            skip_semgrep,
            skip_pip_audit,
        } => {
            let resolved_bundle = bundle_dir.as_deref().map(|p| resolve_bundle(root, p));
            let net = if offline {
                pages_repl::NetMode::Offline
            } else if graceful_offline {
                pages_repl::NetMode::GracefulOffline
            } else {
                pages_repl::NetMode::Online
            };
            pages_repl::security_audit(
                root,
                &pages_repl::AuditConfig {
                    bundle_dir: resolved_bundle,
                    strict: !no_strict,
                    net,
                    ignore_vulns,
                    skip_zizmor,
                    skip_semgrep,
                    skip_pip_audit,
                },
            )
        }
        PagesAction::Serve { bundle_dir, port } => {
            pages_http::serve(root, &resolve_bundle(root, &bundle_dir), port)
        }
        PagesAction::Deploy => deploy(root),
    }
}

fn resolve_bundle(root: &Path, bundle_dir: &Path) -> PathBuf {
    if bundle_dir.is_absolute() {
        bundle_dir.to_path_buf()
    } else {
        root.join(bundle_dir)
    }
}

fn augmented_path() -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        for rel in [".opam/5.2.0+ox/bin", ".opam/forester/bin", ".local/bin"] {
            let p = PathBuf::from(&home).join(rel);
            if p.is_dir() {
                parts.push(p.display().to_string());
            }
        }
    }
    if let Ok(cur) = std::env::var("PATH") {
        parts.push(cur);
    }
    parts.join(":")
}

fn run_checked(cmd: &mut Command, label: &str) -> Result<(), String> {
    let status = cmd
        .env("PATH", augmented_path())
        .status()
        .map_err(|e| format!("{label}: {e}"))?;
    if !status.success() {
        return Err(format!("{label} exited with {status}"));
    }
    Ok(())
}

struct DeployGuard<'a> {
    root: &'a Path,
    tmp_dir: PathBuf,
}

impl Drop for DeployGuard<'_> {
    fn drop(&mut self) {
        let _ = Command::new("jj")
            .args(["workspace", "forget", "gh-pages-deploy"])
            .current_dir(self.root)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = fs::remove_dir_all(&self.tmp_dir);
    }
}

fn deploy(root: &Path) -> Result<(), String> {
    let _ = Command::new("jj")
        .args(["workspace", "forget", "gh-pages-deploy"])
        .current_dir(root)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let tmp_dir =
        std::env::temp_dir().join(format!("baux-gh-pages-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
    let _guard = DeployGuard {
        root,
        tmp_dir: tmp_dir.clone(),
    };
    let ws_dir = tmp_dir.join("ws");

    run_checked(
        Command::new("jj")
            .args([
                "workspace",
                "add",
                &ws_dir.display().to_string(),
                "--name",
                "gh-pages-deploy",
                "-r",
                "gh-pages",
            ])
            .current_dir(root),
        "jj workspace add gh-pages-deploy",
    )?;
    run_checked(
        Command::new("jj")
            .args(["new", "gh-pages"])
            .current_dir(&ws_dir),
        "jj new gh-pages",
    )?;

    pages_build::build(root, &ws_dir)?;

    println!("o|pages: deploying verified bundle to origin/gh-pages...");
    run_checked(
        Command::new("jj")
            .args(["describe", "-m", "kvutza/pages"])
            .current_dir(&ws_dir),
        "jj describe",
    )?;
    run_checked(
        Command::new("jj")
            .args(["bookmark", "set", "gh-pages", "-r", "@"])
            .current_dir(&ws_dir),
        "jj bookmark set gh-pages",
    )?;
    run_checked(
        Command::new("jj")
            .args(["git", "push", "--bookmark", "gh-pages"])
            .current_dir(&ws_dir),
        "jj git push gh-pages",
    )?;
    println!("o|pages: deployed to origin/gh-pages");
    Ok(())
}
