use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

const RETIRED_SCRIPTS: [&str; 5] = [
    "admin/ops/publish_pages.py",
    "admin/ops/verify_pages.py",
    "admin/ops/build_repl.py",
    "admin/ops/security_audit.py",
    "admin/ops/pyodide_manifest.json",
];

const HYGIENE_FILE: &str = ".hygiene.toml";

struct TextPolicy {
    exact: BTreeSet<String>,
    prefixes: Vec<String>,
}

fn parse_array(text: &str, key: &str) -> Result<Vec<String>, String> {
    let mut items = Vec::new();
    let mut in_text = false;
    let mut in_array = false;
    let mut saw_key = false;

    for (idx, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if in_array {
                return Err(format!(
                    "{HYGIENE_FILE}:{}: unclosed array for `{key}`",
                    idx + 1
                ));
            }
            in_text = line == "[text]";
            continue;
        }
        if !in_text {
            continue;
        }
        if in_array {
            if line == "]" {
                in_array = false;
                continue;
            }
            let item = line.strip_suffix(',').unwrap_or(line).trim();
            let val = item
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .ok_or_else(|| {
                    format!(
                        "{HYGIENE_FILE}:{}: expected quoted string in `{key}`",
                        idx + 1
                    )
                })?;
            items.push(val.to_string());
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once('=')
            && lhs.trim() == key
        {
            saw_key = true;
            let val = rhs.trim();
            if val == "[]" {
                continue;
            }
            if val != "[" {
                return Err(format!(
                    "{HYGIENE_FILE}:{}: `{key}` must be a multiline array",
                    idx + 1
                ));
            }
            in_array = true;
        }
    }

    if in_array {
        return Err(format!("{HYGIENE_FILE}: unclosed array for `{key}`"));
    }
    if !saw_key {
        return Err(format!("{HYGIENE_FILE}: missing `[text].{key}`"));
    }
    Ok(items)
}

fn load_policy(root: &Path) -> Result<TextPolicy, String> {
    let path = root.join(HYGIENE_FILE);
    let raw = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let exact = parse_array(&raw, "allow_exact")?.into_iter().collect();
    let prefixes = parse_array(&raw, "allow_prefixes")?;
    Ok(TextPolicy { exact, prefixes })
}

fn text_allowed(policy: &TextPolicy, rel: &str) -> bool {
    policy.exact.contains(rel) || policy.prefixes.iter().any(|p| rel.starts_with(p))
}

pub(super) const USER_MARKERS: [&str; 2] = ["/Users/", "/home/runner/"];

fn tracked_paths(root: &Path) -> Result<Vec<String>, String> {
    let output = if root.join(".jj").exists() {
        Command::new("jj")
            .current_dir(root)
            .args(["file", "list", "-T", "path ++ \"\\0\""])
            .output()
            .map_err(|e| format!("start jj file list: {e}"))?
    } else {
        Command::new("git")
            .current_dir(root)
            .args(["ls-files", "-z"])
            .output()
            .map_err(|e| format!("start git ls-files: {e}"))?
    };
    if !output.status.success() {
        return Err(format!(
            "list tracked files failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(output
        .stdout
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).replace('\\', "/"))
        .collect())
}

fn check_gitbypass(root: &Path, paths: &[String]) -> Result<(), String> {
    if !root.join(".git/info/exclude").is_file() {
        return Ok(());
    }
    let mut child = Command::new("git")
        .current_dir(root)
        .args(["check-ignore", "--no-index", "-v", "-z", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("start git check-ignore: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        for p in paths {
            stdin
                .write_all(p.as_bytes())
                .and_then(|()| stdin.write_all(&[0]))
                .map_err(|e| format!("write git check-ignore stdin: {e}"))?;
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("wait git check-ignore: {e}"))?;
    if output.status.code() == Some(1) {
        return Ok(());
    }
    if !output.status.success() {
        return Err(format!(
            "git check-ignore failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let fields: Vec<String> = output
        .stdout
        .split(|&b| b == 0)
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect();
    let mut matches = Vec::new();
    for tuple in fields.chunks(4) {
        if tuple.len() == 4 && !tuple[3].is_empty() {
            matches.push(format!(
                "{} (matched {}:{}: {})",
                tuple[3], tuple[0], tuple[1], tuple[2]
            ));
        }
    }
    if matches.is_empty() && !output.stdout.is_empty() {
        matches.push(String::from_utf8_lossy(&output.stdout).trim().to_string());
    }
    if !matches.is_empty() {
        return Err(format!(
            "Tracked file(s) match ignore/exclude rules (bypass via force-track):\n  {}",
            matches.join("\n  ")
        ));
    }
    Ok(())
}

/// Core pure validator over a list of repo-relative tracked POSIX paths.
pub fn check_publictree(root: &Path, paths: &[String]) -> Result<(), String> {
    let policy = load_policy(root)?;
    let retired: BTreeSet<&str> = RETIRED_SCRIPTS.iter().copied().collect();
    let mut violations = Vec::new();

    for rel in paths {
        if rel == "docs" || rel.starts_with("docs/") {
            violations.push(format!("{rel}: forbidden tracked documentation path"));
        }
        if retired.contains(rel.as_str()) {
            violations.push(format!(
                "{rel}: retired Python/manifest website script must remain absent"
            ));
        }
        let file_name = rel.rsplit('/').next().unwrap_or(rel);
        let lower_name = file_name.to_ascii_lowercase();
        let ext = file_name
            .rsplit_once('.')
            .map(|(_, e)| e.to_ascii_lowercase())
            .unwrap_or_default();

        if ext == "py"
            && (rel.starts_with(".github/")
                || rel.starts_with("forest/")
                || rel.starts_with("admin/ui/"))
        {
            violations.push(format!(
                "{rel}: unexpected Python script inside website/CI path"
            ));
        }

        if lower_name == ".env"
            || lower_name.starts_with(".env.")
            || (lower_name.starts_with("agent-") && ext == "log")
            || matches!(
                ext.as_str(),
                "pdf"
                    | "tex"
                    | "sty"
                    | "bib"
                    | "bbl"
                    | "aux"
                    | "toc"
                    | "lof"
                    | "lot"
                    | "fls"
                    | "fdb_latexmk"
                    | "log"
                    | "sqlite"
                    | "pem"
                    | "key"
            )
        {
            violations.push(format!(
                "{rel}: forbidden non-public artifact extension/name"
            ));
        }

        if matches!(ext.as_str(), "md" | "txt") && !text_allowed(&policy, rel) {
            violations.push(format!(
                "{rel}: unapproved .md/.txt file in tracked public tree"
            ));
        }

        let scan_public_text = rel == "README.md"
            || rel.starts_with("forest/trees/")
            || rel.starts_with("forest/theme/")
            || rel.starts_with("admin/ui/")
            || rel.starts_with(".github/");
        if scan_public_text {
            let full = root.join(rel);
            let raw = if full.is_file() {
                fs::read(&full).ok()
            } else {
                None
            };
            if let Some(raw) = raw {
                let text = String::from_utf8_lossy(&raw);
                for marker in USER_MARKERS {
                    if text.contains(marker) {
                        violations.push(format!(
                            "{rel}: tracked public source contains local path marker ({marker}...)"
                        ));
                    }
                }
            }
        }
    }

    if !violations.is_empty() {
        return Err(format!(
            "Public repository hygiene violation(s):\n  {}",
            violations.join("\n  ")
        ));
    }
    Ok(())
}

/// Enforce strict public-tree allowlist and verify no ignored/excluded files
/// were force-tracked.
pub fn verify_publictree(root: &Path) -> Result<(), String> {
    let paths = tracked_paths(root)?;
    check_publictree(root, &paths)?;
    check_gitbypass(root, &paths)?;
    println!(
        "[ok] Public tree hygiene: {} tracked files pass allowlist and exclude gates.",
        paths.len()
    );
    Ok(())
}
