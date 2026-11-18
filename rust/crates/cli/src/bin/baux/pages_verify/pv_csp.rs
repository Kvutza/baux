use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use super::pv_hash::sri_digest;

pub(super) fn validate_csp(rel_html: &str, csp_contents: &[String]) -> Vec<String> {
    if csp_contents.is_empty() {
        return vec![format!(
            "{rel_html}: missing <meta http-equiv=\"Content-Security-Policy\">"
        )];
    }
    let mut errors = Vec::new();
    for csp in csp_contents {
        let mut directives: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for raw_dir in csp.split(';') {
            let parts: Vec<&str> = raw_dir.split_whitespace().collect();
            if parts.is_empty() {
                continue;
            }
            let name = parts[0].to_ascii_lowercase();
            let entry = directives.entry(name).or_default();
            for val in &parts[1..] {
                entry.push(val.to_ascii_lowercase());
            }
        }

        let default_vals = directives.get("default-src").cloned().unwrap_or_default();
        if default_vals != ["'none'"] {
            errors.push(format!(
                "{rel_html}: CSP must set default-src 'none' (got {default_vals:?})"
            ));
        }

        let script_vals = directives.get("script-src").cloned().unwrap_or_default();
        if !script_vals.iter().any(|v| v == "'self'") {
            errors.push(format!(
                "{rel_html}: CSP script-src must include 'self' (got {script_vals:?})"
            ));
        }
        if script_vals.iter().any(|v| v == "'unsafe-inline'") {
            errors.push(format!(
                "{rel_html}: CSP script-src forbids 'unsafe-inline'"
            ));
        }
        if script_vals.iter().any(|v| v == "'unsafe-eval'") {
            errors.push(format!("{rel_html}: CSP script-src forbids 'unsafe-eval'"));
        }
        let unexpected_script: Vec<&str> = script_vals
            .iter()
            .map(String::as_str)
            .filter(|v| !matches!(*v, "'self'" | "'wasm-unsafe-eval'"))
            .collect();
        if !unexpected_script.is_empty() {
            errors.push(format!(
                "{rel_html}: CSP script-src forbids unexpected sources {unexpected_script:?}"
            ));
        }

        if let Some(worker_vals) = directives
            .get("worker-src")
            .filter(|vals| *vals != &["'self'".to_string()])
        {
            errors.push(format!(
                "{rel_html}: CSP worker-src must equal ['self'] (got {worker_vals:?})"
            ));
        }

        if let Some(connect_vals) = directives.get("connect-src") {
            let bad_connect = connect_vals.is_empty()
                || !connect_vals
                    .iter()
                    .all(|v| matches!(v.as_str(), "'self'" | "'none'"));
            if bad_connect {
                errors.push(format!(
                    "{rel_html}: CSP connect-src forbids external destinations (got {connect_vals:?})"
                ));
            }
        }

        let base_vals = directives.get("base-uri").cloned().unwrap_or_default();
        if base_vals.is_empty()
            || !base_vals
                .iter()
                .all(|v| matches!(v.as_str(), "'self'" | "'none'"))
        {
            errors.push(format!(
                "{rel_html}: CSP must include base-uri ('self' or 'none', got {base_vals:?})"
            ));
        }

        let form_vals = directives.get("form-action").cloned().unwrap_or_default();
        if form_vals != ["'none'"] {
            errors.push(format!(
                "{rel_html}: CSP must set form-action 'none' (got {form_vals:?})"
            ));
        }
    }
    errors
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
            if let Some(byte) = hex.and_then(|s| u8::from_str_radix(s, 16).ok()) {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn has_netloc(raw_ref: &str) -> bool {
    if raw_ref.starts_with("//") {
        return true;
    }
    for ch in raw_ref.chars() {
        match ch {
            '/' | '?' | '#' => return false,
            ':' => return true,
            _ => {}
        }
    }
    false
}

fn normalize_lexical(rel: &Path) -> Option<PathBuf> {
    let mut clean = PathBuf::new();
    for comp in rel.components() {
        match comp {
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
            Component::ParentDir => {
                if !clean.pop() {
                    return None;
                }
            }
            Component::Normal(seg) => clean.push(seg),
        }
    }
    Some(clean)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_tagsri(
    rel_html: &str,
    html_dir_rel: &Path,
    target_root: &Path,
    tag_name: &str,
    raw_ref: &str,
    integrity: &str,
    line: usize,
    violations: &mut Vec<String>,
) {
    let sha384_tokens: Vec<&str> = integrity
        .split_whitespace()
        .filter(|t| t.starts_with("sha384-") && t.len() > "sha384-".len())
        .collect();
    if sha384_tokens.is_empty() {
        violations.push(format!(
            "{rel_html}:{line}: <{tag_name}> referencing '{raw_ref}' missing non-empty sha384-... integrity attribute"
        ));
        return;
    }
    if has_netloc(raw_ref) {
        violations.push(format!(
            "{rel_html}:{line}: <{tag_name}> references non-local asset '{raw_ref}'"
        ));
        return;
    }
    let path_only = raw_ref.split(['?', '#']).next().unwrap_or("");
    let clean_path = percent_decode(path_only);
    if clean_path.is_empty() {
        violations.push(format!(
            "{rel_html}:{line}: <{tag_name}> has empty asset path in '{raw_ref}'"
        ));
        return;
    }
    let joined = if let Some(stripped) = clean_path.strip_prefix('/') {
        PathBuf::from(stripped)
    } else {
        html_dir_rel.join(&clean_path)
    };
    let Some(rel_asset) = normalize_lexical(&joined) else {
        violations.push(format!(
            "{rel_html}:{line}: <{tag_name}> asset path escapes bundle root: '{raw_ref}'"
        ));
        return;
    };
    let asset_path = target_root.join(&rel_asset);
    let Ok(bytes) = fs::read(&asset_path) else {
        violations.push(format!(
            "{rel_html}:{line}: <{tag_name}> local asset not found: '{raw_ref}'"
        ));
        return;
    };
    let expected = sri_digest(&bytes);
    if sha384_tokens.iter().any(|tok| *tok != expected) {
        violations.push(format!(
            "{rel_html}:{line}: SRI sha384 mismatch for '{raw_ref}' (expected {expected}, got '{integrity}')"
        ));
    }
}
