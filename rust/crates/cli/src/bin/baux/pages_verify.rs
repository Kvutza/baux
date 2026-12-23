//! Standalone HTML/CSP/SRI/hygiene verifier and public-tree guard for `baux`.
//!
//! Zero external crate dependencies: compiles both as `mod pages_verify;`
//! inside `baux` and standalone via `rustc --edition 2024 -O --cfg
//! pages_verify_cli`.

#[cfg_attr(pages_verify_cli, path = "pages_verify/pv_csp.rs")]
mod pv_csp;
#[cfg_attr(pages_verify_cli, path = "pages_verify/pv_hash.rs")]
mod pv_hash;
#[cfg_attr(pages_verify_cli, path = "pages_verify/pv_html.rs")]
mod pv_html;
#[cfg_attr(pages_verify_cli, path = "pages_verify/pv_tree.rs")]
mod pv_tree;

pub use pv_hash::{sha256_hex, sri_digest};
#[cfg(test)]
pub use pv_tree::check_publictree;
pub use pv_tree::verify_publictree;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use pv_csp::validate_csp;
use pv_html::scan_html;
use pv_tree::USER_MARKERS;

const SRI_ASSETS: [&str; 4] = [
    "style.css",
    "katex.min.css",
    "forester.js",
    "assets/baux_ui.js",
];

const SENSITIVE_PATTERNS: [&str; 10] = [
    "tab-btn-monograph",
    "view-monograph",
    "renderMonographView",
    "renderFallbackMonographView",
    "monograph-shell",
    "monograph-switcher",
    "fb-mono-switcher",
    "BAUX FORMAL VERIFICATION CONTRACT",
    "VERIFICATION CONTRACT & TRUST BOUNDARY",
    "GATEWAY_GROUPS",
];

const REQUIRED_FILES: [&str; 26] = [
    "index.html",
    "docs.html",
    "simulation.html",
    "repl.html",
    "style.css",
    "katex.min.css",
    "forester.js",
    "coi-serviceworker.js",
    "forest.json",
    ".nojekyll",
    "assets/baux_ui.js",
    "assets/oxcaml_eval.js",
    "assets/webgpu_bridge.js",
    "assets/webgpu_worker.js",
    "assets/baux_env.json",
    "assets/repl_worker.js",
    "assets/baux_py.zip",
    "assets/repl_manifest.json",
    "assets/pyodide/pyodide.js",
    "assets/pyodide/pyodide.asm.js",
    "assets/pyodide/pyodide.asm.wasm",
    "assets/pyodide/python_stdlib.zip",
    "assets/pyodide/pyodide-lock.json",
    "assets/pyodide/numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl",
    "LICENSES/PYODIDE",
    "LICENSES/NUMPY",
];

const FORBIDDEN_PATHS: [&str; 12] = [
    "forest",
    "node_modules",
    "javascript-source",
    "package.json",
    "package-lock.json",
    "bundle-js.sh",
    "baux_api_data.json",
    "assets/site_style.css",
    "assets/site_data.js",
    "assets/site_manifest.json",
    "assets/blueprint_engine.js",
    "assets/explorer_engine.js",
];

#[cfg_attr(pages_verify_cli, allow(dead_code))]
pub fn stamp_sri(bundle_dir: &Path) -> Result<(), String> {
    stamp_assets(bundle_dir, bundle_dir)
}

#[cfg_attr(pages_verify_cli, allow(dead_code))]
pub fn stamp_assets(html_dir: &Path, asset_root: &Path) -> Result<(), String> {
    let mut hashes: BTreeMap<String, (String, String)> = BTreeMap::new();
    for rel in SRI_ASSETS {
        let path = asset_root.join(rel);
        if path.is_file() {
            let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            let ver = sha256_hex(&bytes)[..12].to_string();
            let sri = sri_digest(&bytes);
            hashes.insert(rel.to_string(), (ver, sri));
        }
    }

    let worker_ver = {
        let path = asset_root.join("assets/repl_worker.js");
        if path.is_file() {
            let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            Some(sha256_hex(&bytes)[..12].to_string())
        } else {
            None
        }
    };

    let mut files = Vec::new();
    collect_files(html_dir, &mut files)?;
    for path in files {
        if path.extension().and_then(|e| e.to_str()) != Some("html") {
            continue;
        }
        let mut content =
            fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        for (rel, (ver, sri)) in &hashes {
            for prefix in ["", "./"] {
                let raw_ref = format!("{prefix}{rel}");
                let needle_plain = format!("\"{raw_ref}\"");
                let stamped = format!("\"{raw_ref}?v={ver}\" integrity=\"{sri}\"");
                if content.contains(&needle_plain)
                    && !content.contains(&format!("\"{raw_ref}?v={ver}\""))
                {
                    content = content.replace(&needle_plain, &stamped);
                }
            }
        }
        if let Some(ref worker_ver) = worker_ver {
            let needle = "data-repl-worker=\"assets/repl_worker.js\"";
            let stamped = format!("data-repl-worker=\"assets/repl_worker.js?v={worker_ver}\"");
            if content.contains(needle) && !content.contains(&stamped) {
                content = content.replace(needle, &stamped);
            }
        }
        fs::write(&path, content).map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(())
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        if name == ".jj" || name == ".git" || name == "node_modules" {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out)?;
        } else {
            out.push(path);
        }
    }
    out.sort();
    Ok(())
}

fn rel_posix(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn check_views(target_dir: &Path) -> Result<(), String> {
    let index_html = target_dir.join("index.html");
    let content = fs::read_to_string(&index_html)
        .map_err(|e| format!("missing index.html at {}: {e}", index_html.display()))?;
    let lower = content.to_ascii_lowercase();
    if !lower.contains("<title>baux") && !lower.contains("baux") {
        return Err("index.html missing title 'baux'".into());
    }
    if !content.contains("id=\"quickstart\"") {
        return Err("index.html missing quickstart section".into());
    }
    if content.contains("Functions <span") || content.contains("Module Graph <span") {
        return Err("Found obsolete Functions or Module Graph tabs in index.html".into());
    }
    println!("[ok] Page layout: Clean baux black box optimization documentation.");
    Ok(())
}

fn check_sensitive(target_dir: &Path) -> Result<(), String> {
    let mut files = Vec::new();
    collect_files(target_dir, &mut files)?;
    let mut violations = Vec::new();
    for path in files {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "html" | "js" | "css" | "json" | "md") {
            continue;
        }
        let raw = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let text = String::from_utf8_lossy(&raw);
        let rel = rel_posix(target_dir, &path);
        for pat in SENSITIVE_PATTERNS {
            let count = text.matches(pat).count();
            if count > 0 {
                violations.push(format!("{rel}: matches '{pat}' ({count} occurrences)"));
            }
        }
    }
    if !violations.is_empty() {
        return Err(format!(
            "Sensitive internal text found in public bundle:\n  {}",
            violations.join("\n  ")
        ));
    }
    println!("[ok] Sensitive content check: Zero internal monograph text present.");
    Ok(())
}

fn check_assets(target_dir: &Path) -> Result<(), String> {
    for rel in REQUIRED_FILES {
        let p = target_dir.join(rel);
        let meta = fs::metadata(&p).map_err(|_| format!("Missing required bundle file: {rel}"))?;
        if !meta.is_file() {
            return Err(format!("Missing required bundle file: {rel}"));
        }
        if meta.len() == 0 && rel != ".nojekyll" {
            return Err(format!("Bundle file is empty: {rel}"));
        }
    }
    for rel in FORBIDDEN_PATHS {
        if target_dir.join(rel).exists() {
            return Err(format!(
                "Obsolete or build-only path present in bundle: {rel}"
            ));
        }
    }
    println!(
        "[ok] Link and asset integrity: All required runtime assets exist and build/legacy bloat excluded."
    );
    Ok(())
}

/// Verify HTML security gates (CSP, SRI, URI schemes, event handlers, forbidden
/// files, leaks).
pub fn check_security(target_dir: &Path) -> Result<(), String> {
    if !target_dir.is_dir() {
        return Err(format!(
            "bundle directory missing: {}",
            target_dir.display()
        ));
    }
    let mut files = Vec::new();
    collect_files(target_dir, &mut files)?;

    let mut violations = Vec::new();
    let mut html_files = Vec::new();

    for path in files {
        let rel = rel_posix(target_dir, &path);
        let name_lower = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if matches!(
            ext.as_str(),
            "map" | "env" | "pem" | "key" | "sqlite" | "xml" | "xsl" | "sh" | "ml" | "mli" | "toml"
        ) || name_lower == ".env"
            || name_lower.starts_with(".env.")
        {
            violations.push(format!("{rel}: forbidden file type in public bundle"));
        }

        let raw = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let is_known_text = matches!(
            ext.as_str(),
            "html"
                | "htm"
                | "js"
                | "mjs"
                | "cjs"
                | "css"
                | "json"
                | "md"
                | "xml"
                | "xsl"
                | "svg"
                | "txt"
                | "sh"
                | "toml"
                | "yaml"
                | "yml"
        );
        let decoded: Option<String> = if is_known_text {
            Some(String::from_utf8_lossy(&raw).into_owned())
        } else if !raw.contains(&0) {
            String::from_utf8(raw).ok()
        } else {
            None
        };
        if let Some(text) = &decoded {
            for marker in USER_MARKERS {
                if text.contains(marker) {
                    violations.push(format!(
                        "{rel}: leaks local build-machine path ({marker}...)"
                    ));
                }
            }
        }
        if ext == "html" {
            html_files.push(path);
        }
    }

    if html_files.is_empty() {
        return Err(format!(
            "No HTML files found in bundle directory: {}",
            target_dir.display()
        ));
    }

    for html_path in html_files {
        let rel_html = rel_posix(target_dir, &html_path);
        let rel_dir = html_path
            .strip_prefix(target_dir)
            .unwrap_or(&html_path)
            .parent()
            .unwrap_or_else(|| Path::new(""));
        let html_bytes =
            fs::read(&html_path).map_err(|e| format!("read {}: {e}", html_path.display()))?;
        let html = String::from_utf8_lossy(&html_bytes);
        let csps = scan_html(&rel_html, rel_dir, target_dir, &html, &mut violations);
        violations.extend(validate_csp(&rel_html, &csps));
    }

    if !violations.is_empty() {
        return Err(format!(
            "Security verification failed for public bundle:\n  {}",
            violations.join("\n  ")
        ));
    }
    println!(
        "[ok] Security gates: CSP, zero inline scripts, SHA-384 SRI, link/scheme hygiene, and secret hygiene verified."
    );
    Ok(())
}

fn check_smoke(target_dir: &Path) -> Result<(), String> {
    let mut js_files = Vec::new();
    let assets_dir = target_dir.join("assets");
    if assets_dir.is_dir() {
        for entry in fs::read_dir(&assets_dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("js") {
                js_files.push(path);
            }
        }
        js_files.sort();
    }
    for root_js in ["forester.js", "coi-serviceworker.js"] {
        let p = target_dir.join(root_js);
        if p.is_file() {
            js_files.push(p);
        }
    }
    for js in js_files {
        let status = Command::new("node")
            .arg("-c")
            .arg(&js)
            .status()
            .map_err(|e| format!("run node -c {}: {e}", js.display()))?;
        if !status.success() {
            return Err(format!("node -c {} exited with {status}", js.display()));
        }
    }
    println!("[ok] JavaScript syntax: All assets pass node syntax verification.");
    Ok(())
}

/// Full public Pages bundle verification (views, sensitive patterns, assets,
/// security, JS syntax).
pub fn verify_bundle(target_dir: &Path) -> Result<(), String> {
    if !target_dir.is_dir() {
        return Err(format!(
            "bundle directory missing: {}",
            target_dir.display()
        ));
    }
    println!("Verifying public bundle: {}", target_dir.display());
    check_views(target_dir)?;
    check_sensitive(target_dir)?;
    check_assets(target_dir)?;
    check_security(target_dir)?;
    check_smoke(target_dir)?;
    println!("Public bundle verification passed.");
    Ok(())
}

#[cfg(pages_verify_cli)]
#[derive(Default)]
struct CliOpts {
    tree_dir: Option<PathBuf>,
    bundle_dir: Option<PathBuf>,
    stamp_dir: Option<PathBuf>,
    security_only: bool,
}

#[cfg(pages_verify_cli)]
fn parse_cli(args: &[String]) -> Result<CliOpts, String> {
    if args.is_empty() {
        return Err(
            "Usage: verify-pages [--tree <REPO>] [--bundle <DIR>] [--security-only] [--stamp-sri <DIR>]"
                .into(),
        );
    }
    let mut opts = CliOpts::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tree" | "--bundle" | "--stamp-sri" => {
                let flag = args[i].as_str();
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| format!("{flag} requires a path"))?;
                let path = Some(PathBuf::from(val));
                match flag {
                    "--tree" => opts.tree_dir = path,
                    "--bundle" => opts.bundle_dir = path,
                    _ => opts.stamp_dir = path,
                }
            }
            "--security-only" => opts.security_only = true,
            flag if flag.starts_with('-') => return Err(format!("unknown option: {flag}")),
            positional => opts.bundle_dir = Some(PathBuf::from(positional)),
        }
        i += 1;
    }
    Ok(opts)
}

#[cfg(pages_verify_cli)]
fn run_cli(opts: &CliOpts) -> Result<(), String> {
    if let Some(root) = &opts.tree_dir {
        verify_publictree(root)?;
    }
    if let Some(dir) = &opts.stamp_dir {
        stamp_sri(dir)?;
    }
    if let Some(dir) = &opts.bundle_dir {
        if opts.security_only {
            check_security(dir)?;
        } else {
            verify_bundle(dir)?;
        }
    }
    Ok(())
}

#[cfg(pages_verify_cli)]
fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res = parse_cli(&args).and_then(|opts| run_cli(&opts));
    match res {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    const VALID_CSP: &str = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'self'; form-action 'none'";

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir()
                .join(format!("baux-pv-{label}-{}-{nanos}", std::process::id()));
            fs::create_dir_all(&dir).expect("mkdir temp");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_synthetic(dest: &Path) {
        fs::create_dir_all(dest.join("assets")).expect("mkdir assets");
        fs::write(dest.join("style.css"), "body { margin: 0; }\n").expect("style");
        fs::write(dest.join("katex.min.css"), ".katex { font-size: 1em; }\n").expect("katex");
        fs::write(dest.join("forester.js"), "export const ok = true;\n").expect("forester");
        fs::write(dest.join("assets/baux_ui.js"), "console.log('baux');\n").expect("ui");
        fs::write(
            dest.join("index.html"),
            format!(
                "<!DOCTYPE html>\n<html xmlns=\"http://www.w3.org/1999/xhtml\">\n<head>\n  <meta http-equiv=\"Content-Security-Policy\" content=\"{VALID_CSP}\" />\n  <link rel=\"stylesheet\" href=\"style.css\"></link>\n  <link rel=\"stylesheet\" href=\"katex.min.css\" />\n  <script type=\"module\" src=\"forester.js\"></script>\n  <script type=\"text/javascript\" src=\"assets/baux_ui.js\" defer=\"defer\"></script>\n  <title>Baux</title>\n</head>\n<body>\n  <a href=\"https://github.com/Kvutza/baux\" target=\"_blank\" rel=\"noopener noreferrer\">GitHub</a>\n</body>\n</html>\n"
            ),
        )
        .expect("index");
        stamp_sri(dest).expect("stamp_sri");
    }

    #[test]
    fn digest_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sri_digest(b"abc"),
            "sha384-ywB1P0WjXou1oD1pmsZQBycsMqsO3tFjGotgWkP/W+2AhgcroefMI1i67KE0yCWn"
        );
    }

    #[test]
    fn security_regressions() {
        let tmp = TempDir::new("sec");
        write_synthetic(&tmp.0);
        check_security(&tmp.0).expect("valid synthetic bundle");

        let index = fs::read_to_string(tmp.0.join("index.html")).expect("read index");
        stamp_sri(&tmp.0).expect("idempotent stamp");
        assert_eq!(
            fs::read_to_string(tmp.0.join("index.html")).expect("read stamped"),
            index
        );

        let tamper_dir = TempDir::new("tamper");
        write_synthetic(&tamper_dir.0);
        fs::write(
            tamper_dir.0.join("assets/baux_ui.js"),
            "console.log('x');\n",
        )
        .unwrap();
        assert!(
            check_security(&tamper_dir.0)
                .unwrap_err()
                .contains("sha384")
        );

        let onclick_dir = TempDir::new("onclick");
        write_synthetic(&onclick_dir.0);
        let h = fs::read_to_string(onclick_dir.0.join("index.html")).unwrap();
        fs::write(
            onclick_dir.0.join("index.html"),
            h.replace("<body>", "<body onclick=\"alert(1)\">"),
        )
        .unwrap();
        assert!(
            check_security(&onclick_dir.0)
                .unwrap_err()
                .contains("onclick")
        );

        let svg_dir = TempDir::new("svgdata");
        write_synthetic(&svg_dir.0);
        let h = fs::read_to_string(svg_dir.0.join("index.html")).unwrap();
        fs::write(
            svg_dir.0.join("index.html"),
            h.replace(
                "</body>",
                "<img src=\"data:image/svg+xml;base64,QQ==\" /></body>",
            ),
        )
        .unwrap();
        assert!(check_security(&svg_dir.0).unwrap_err().contains("data:"));

        let wasm_csp = TempDir::new("wasmcsp");
        write_synthetic(&wasm_csp.0);
        let h = fs::read_to_string(wasm_csp.0.join("index.html")).unwrap();
        fs::write(
            wasm_csp.0.join("index.html"),
            h.replace(
                "script-src 'self';",
                "script-src 'self' 'wasm-unsafe-eval'; worker-src 'self';",
            ),
        )
        .unwrap();
        check_security(&wasm_csp.0).expect("wasm-unsafe-eval with self worker allowed");
    }

    #[test]
    fn publictree_allowlist() {
        let tmp = TempDir::new("tree");
        let empty = vec!["README.md".to_string()];
        assert!(check_publictree(&tmp.0, &empty).is_err());

        fs::write(
            tmp.0.join(".hygiene.toml"),
            "[text]\nallow_exact = [\n  \"README.md\",\n  \"forest/theme/LICENSES/MIT.txt\",\n]\nallow_prefixes = [\n  \"admin/\",\n]\n",
        )
        .unwrap();

        let good = vec![
            "README.md".to_string(),
            "forest/theme/LICENSES/MIT.txt".to_string(),
            "admin/skills/code-review/SKILL.md".to_string(),
            "rust/crates/cli/src/bin/baux/pages.rs".to_string(),
        ];
        check_publictree(&tmp.0, &good).expect("allowlisted files pass");

        let mut bad_doc = good.clone();
        bad_doc.push("docs/internal-notes.md".to_string());
        assert!(check_publictree(&tmp.0, &bad_doc).is_err());

        let mut bad_md = good.clone();
        bad_md.push("research/notes.md".to_string());
        assert!(check_publictree(&tmp.0, &bad_md).is_err());

        let mut bad_py = good;
        bad_py.push("admin/ops/verify_pages.py".to_string());
        assert!(check_publictree(&tmp.0, &bad_py).is_err());
    }
}
