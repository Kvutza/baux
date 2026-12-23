use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::pages_verify;

const NET_MARKERS: [&str; 6] = [
    "ConnectionError",
    "NameResolutionError",
    "Temporary failure in name resolution",
    "Failed to establish a new connection",
    "Max retries exceeded",
    "SSLError",
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NetMode {
    Online,
    GracefulOffline,
    Offline,
}

#[derive(Clone)]
pub struct AuditConfig {
    pub bundle_dir: Option<PathBuf>,
    pub strict: bool,
    pub net: NetMode,
    pub ignore_vulns: Vec<String>,
    pub skip_zizmor: bool,
    pub skip_semgrep: bool,
    pub skip_pip_audit: bool,
}

struct GateResult {
    name: &'static str,
    status: &'static str,
    detail: String,
}

fn capture_cmd(
    root: &Path,
    program: &str,
    args: &[&str],
    envs: &[(&str, &str)],
) -> Result<(i32, String), String> {
    let mut cmd = Command::new(program);
    cmd.current_dir(root).args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let output = cmd.output().map_err(|e| format!("spawn {program}: {e}"))?;
    let mut combined = String::new();
    let out = String::from_utf8_lossy(&output.stdout);
    let err = String::from_utf8_lossy(&output.stderr);
    if !out.trim().is_empty() {
        combined.push_str(out.trim());
    }
    if !err.trim().is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(err.trim());
    }
    Ok((output.status.code().unwrap_or(1), combined))
}

fn gate_tree(root: &Path) -> GateResult {
    println!("[1/5] Public repository hygiene & exclude guard");
    match pages_verify::verify_publictree(root) {
        Ok(()) => GateResult {
            name: "tree_guard",
            status: "PASS",
            detail: "Tracked files obey public allowlist and exclude gates".into(),
        },
        Err(e) => GateResult {
            name: "tree_guard",
            status: "FAIL",
            detail: e,
        },
    }
}

fn gate_zizmor(root: &Path, skip: bool) -> GateResult {
    println!("[2/5] GitHub Actions audit (zizmor --pedantic)");
    if skip {
        return GateResult {
            name: "zizmor",
            status: "SKIP",
            detail: "Skipped via --skip-zizmor".into(),
        };
    }
    let wf_dir = root.join(".github/workflows");
    if !wf_dir.is_dir() {
        return GateResult {
            name: "zizmor",
            status: "SKIP",
            detail: "No .github/workflows directory".into(),
        };
    }
    match capture_cmd(
        root,
        "uvx",
        &[
            "zizmor",
            "--pedantic",
            "-qq",
            "--no-progress",
            "--color=never",
            ".github/workflows/",
        ],
        &[],
    ) {
        Ok((0, _)) => GateResult {
            name: "zizmor",
            status: "PASS",
            detail: "0 workflow security findings".into(),
        },
        Ok((code, out)) => {
            if !out.is_empty() {
                println!("{out}");
            }
            GateResult {
                name: "zizmor",
                status: "FAIL",
                detail: format!("zizmor exited with {code}"),
            }
        }
        Err(e) => GateResult {
            name: "zizmor",
            status: "FAIL",
            detail: e,
        },
    }
}

fn gate_semgrep(root: &Path, skip: bool) -> GateResult {
    println!("[3/5] Semgrep static analysis (.semgrep/security.yml)");
    if skip {
        return GateResult {
            name: "semgrep",
            status: "SKIP",
            detail: "Skipped via --skip-semgrep".into(),
        };
    }
    let cfg_path = root.join(".semgrep/security.yml");
    if !cfg_path.is_file() {
        return GateResult {
            name: "semgrep",
            status: "FAIL",
            detail: "Missing .semgrep/security.yml".into(),
        };
    }
    let envs = [("SEMGREP_SEND_METRICS", "off"), ("NO_COLOR", "1")];
    match capture_cmd(
        root,
        "uvx",
        &[
            "semgrep",
            "scan",
            "--quiet",
            "--metrics=off",
            "--validate",
            "--config",
            ".semgrep/security.yml",
        ],
        &envs,
    ) {
        Ok((0, _)) => {}
        Ok((code, out)) => {
            if !out.is_empty() {
                println!("{out}");
            }
            return GateResult {
                name: "semgrep",
                status: "FAIL",
                detail: format!("Semgrep rule validation exited with {code}"),
            };
        }
        Err(e) => {
            return GateResult {
                name: "semgrep",
                status: "FAIL",
                detail: e,
            };
        }
    }

    let mut targets = Vec::new();
    for rel in ["admin/ops", "admin/ui", "forest/theme"] {
        if root.join(rel).exists() {
            targets.push(rel);
        }
    }
    let mut args = vec![
        "semgrep",
        "scan",
        "--quiet",
        "--metrics=off",
        "--no-git-ignore",
        "--error",
        "--config",
        ".semgrep/security.yml",
        "--exclude",
        "node_modules",
        "--exclude",
        "forester.js",
        "--exclude",
        "__pycache__",
        "--exclude",
        "_build",
        "--exclude",
        "fonts",
    ];
    args.extend(targets.iter().copied());
    match capture_cmd(root, "uvx", &args, &envs) {
        Ok((0, _)) => GateResult {
            name: "semgrep",
            status: "PASS",
            detail: format!("0 findings across {} target path(s)", targets.len()),
        },
        Ok((code, out)) => {
            if !out.is_empty() {
                println!("{out}");
            }
            GateResult {
                name: "semgrep",
                status: "FAIL",
                detail: format!("Semgrep reported findings (exit {code})"),
            }
        }
        Err(e) => GateResult {
            name: "semgrep",
            status: "FAIL",
            detail: e,
        },
    }
}

fn export_lock(root: &Path, tmp_req: &Path, tmp_req_str: &str) -> Result<(), GateResult> {
    match capture_cmd(
        root,
        "uv",
        &[
            "export",
            "--frozen",
            "--no-emit-project",
            "--no-hashes",
            "--output-file",
            tmp_req_str,
        ],
        &[],
    ) {
        Ok((0, _)) => Ok(()),
        Ok((code, out)) => {
            let _ = fs::remove_file(tmp_req);
            if !out.is_empty() {
                println!("{out}");
            }
            Err(GateResult {
                name: "pip-audit",
                status: "FAIL",
                detail: format!("uv export exited with {code}"),
            })
        }
        Err(e) => {
            let _ = fs::remove_file(tmp_req);
            Err(GateResult {
                name: "pip-audit",
                status: "FAIL",
                detail: e,
            })
        }
    }
}

fn pipaudit_result(res: Result<(i32, String), String>, net: NetMode) -> GateResult {
    match res {
        Ok((0, out)) => {
            if !out.is_empty() {
                println!("{out}");
            }
            GateResult {
                name: "pip-audit",
                status: "PASS",
                detail: "0 known vulnerabilities in uv.lock".into(),
            }
        }
        Ok((code, out)) => {
            if !out.is_empty() {
                println!("{out}");
            }
            if net == NetMode::GracefulOffline && NET_MARKERS.iter().any(|m| out.contains(m)) {
                GateResult {
                    name: "pip-audit",
                    status: "SKIP",
                    detail: "Network unreachable during OSV lookup (--graceful-offline)".into(),
                }
            } else {
                GateResult {
                    name: "pip-audit",
                    status: "FAIL",
                    detail: format!("pip-audit exited with {code}"),
                }
            }
        }
        Err(e) => GateResult {
            name: "pip-audit",
            status: "FAIL",
            detail: e,
        },
    }
}

fn gate_pipaudit(root: &Path, cfg: &AuditConfig) -> GateResult {
    println!("[4/5] Dependency vulnerability audit (pip-audit)");
    if cfg.skip_pip_audit {
        return GateResult {
            name: "pip-audit",
            status: "SKIP",
            detail: "Skipped via --skip-pip-audit".into(),
        };
    }
    if cfg.net == NetMode::Offline {
        return GateResult {
            name: "pip-audit",
            status: "SKIP",
            detail: "Offline mode requested (--offline); skipping OSV query".into(),
        };
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_req = std::env::temp_dir().join(format!("baux-req-{}-{nanos}.txt", std::process::id()));
    let tmp_req_str = tmp_req.display().to_string();
    let has_lock = root.join("uv.lock").is_file();

    if has_lock && let Err(fail) = export_lock(root, &tmp_req, &tmp_req_str) {
        return fail;
    }

    let mut args: Vec<&str> = vec!["pip-audit"];
    if cfg.strict {
        args.push("--strict");
    }
    if has_lock {
        args.extend(["--no-deps", "--disable-pip", "-r", &tmp_req_str]);
    }
    for vuln in &cfg.ignore_vulns {
        args.push("--ignore-vuln");
        args.push(vuln.as_str());
    }

    let res = capture_cmd(root, "uvx", &args, &[]);
    let _ = fs::remove_file(&tmp_req);
    pipaudit_result(res, cfg.net)
}

fn gate_bundle(bundle_dir: Option<&Path>) -> GateResult {
    println!("[5/5] Public Pages bundle verification");
    let Some(dir) = bundle_dir else {
        return GateResult {
            name: "verify_pages",
            status: "SKIP",
            detail: "No --bundle-dir provided; bundle check skipped".into(),
        };
    };
    match pages_verify::verify_bundle(dir) {
        Ok(()) => GateResult {
            name: "verify_pages",
            status: "PASS",
            detail: format!("Verified bundle at {}", dir.display()),
        },
        Err(e) => GateResult {
            name: "verify_pages",
            status: "FAIL",
            detail: e,
        },
    }
}

/// Run the full repository security audit suite without Python orchestration
/// scripts.
pub fn security_audit(root: &Path, cfg: &AuditConfig) -> Result<(), String> {
    let results = [
        gate_tree(root),
        gate_zizmor(root, cfg.skip_zizmor),
        gate_semgrep(root, cfg.skip_semgrep),
        gate_pipaudit(root, cfg),
        gate_bundle(cfg.bundle_dir.as_deref()),
    ];

    println!("Security audit summary:");
    let mut failed = Vec::new();
    for res in &results {
        println!("  [{:4}] {:14} : {}", res.status, res.name, res.detail);
        if res.status == "FAIL" {
            failed.push(format!("{}: {}", res.name, res.detail));
        }
    }
    if !failed.is_empty() {
        return Err(failed.join("; "));
    }
    Ok(())
}
