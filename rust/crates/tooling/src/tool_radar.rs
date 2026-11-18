//! Tool update radar: inventory every pinned tool in this repo, discover the
//! latest stable upstream release, categorize what the update is for, and
//! recommend whether updating pays. Online lookups degrade to "unknown"
//! instead of failing, so `--offline` and a dead network still produce a
//! complete inventory report.

use std::cmp::Ordering;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Source {
    Github(String),
    Crates(String),
    BazelCentral(String),
    Manual(&'static str),
}

#[derive(Debug, Clone)]
struct RawTool {
    name: String,
    pinned: String,
    source: Source,
    changelog_url: Option<String>,
}

#[derive(Debug, Clone)]
struct Report {
    name: String,
    pinned: String,
    latest: Option<String>,
    categories: Vec<String>,
    recommendation: String,
}

pub fn run(root: &Path, json: bool, offline: bool) -> Result<(), String> {
    let raws = inventory(root);
    let reports: Vec<Report> = raws
        .iter()
        .map(|raw| {
            let (latest, notes) = if offline {
                (None, String::new())
            } else {
                lookup(raw)
            };
            report(raw, latest, &notes)
        })
        .collect();
    if json {
        println!("{}", to_json(&reports));
    } else {
        println!("o|radar tools: {} pinned tools", reports.len());
        for r in &reports {
            let latest = r.latest.as_deref().unwrap_or("unknown");
            println!(
                "o|{} pinned={} latest={} categories={} recommendation={}",
                r.name,
                r.pinned,
                latest,
                r.categories.join(","),
                r.recommendation
            );
        }
    }
    Ok(())
}

fn inventory(root: &Path) -> Vec<RawTool> {
    let mut tools = Vec::new();
    tools.extend(dotslash_tools(root));
    if let Ok(text) = std::fs::read_to_string(root.join(".bazelversion")) {
        let pinned = text.trim().to_string();
        if !pinned.is_empty() {
            tools.push(RawTool {
                name: "bazel".into(),
                pinned,
                source: Source::Github("bazelbuild/bazel".into()),
                changelog_url: None,
            });
        }
    }
    if let Ok(text) = std::fs::read_to_string(root.join("MODULE.bazel")) {
        for (name, version) in bazeldeps(&text) {
            let (source, changelog_url) = match name.as_str() {
                "rules_rust" => (Source::BazelCentral(name.clone()), None),
                "rules_python" => (Source::Github("bazelbuild/rules_python".into()), None),
                "rules_cc" => (Source::Github("bazelbuild/rules_cc".into()), None),
                _ => (
                    Source::Manual("bzlmod module without tracked upstream"),
                    None,
                ),
            };
            tools.push(RawTool {
                name,
                pinned: version,
                source,
                changelog_url,
            });
        }
    }
    if let Ok(text) = std::fs::read_to_string(root.join("rust-toolchain.toml")) {
        if let Some(channel) = quotedafter(&text, "channel") {
            tools.push(RawTool {
                name: "rust".into(),
                pinned: channel,
                source: Source::Manual("alignment: pinned by cuda-oxide rev toolchain"),
                changelog_url: None,
            });
        }
    }
    if let Ok(text) = std::fs::read_to_string(root.join("admin/pins.json")) {
        if let Some(at) = text.find("\"cuda_oxide\"") {
            if let Some(rev) = quotedafter(&text[at..], "\"rev\"") {
                tools.push(RawTool {
                    name: "cuda-oxide".into(),
                    pinned: rev.chars().take(12).collect(),
                    source: Source::Manual("alignment: HEAD migration is its own task"),
                    changelog_url: None,
                });
            }
        }
    }
    if let Ok(text) = std::fs::read_to_string(root.join("rust/crates/properties/Cargo.toml")) {
        if let Some(version) = pinnedversion(&text, "hegeltest") {
            tools.push(RawTool {
                name: "hegeltest".into(),
                pinned: version,
                source: Source::Crates("hegeltest".into()),
                changelog_url: Some(
                    "https://raw.githubusercontent.com/hegeldev/hegel/main/frontends/rust/CHANGELOG.md"
                        .into(),
                ),
            });
        }
    }
    for candidate in ["lean-toolchain", "research/lean/lean-toolchain"] {
        if let Ok(text) = std::fs::read_to_string(root.join(candidate)) {
            let pinned = text.trim().lines().next().unwrap_or("").to_string();
            if !pinned.is_empty() {
                tools.push(RawTool {
                    name: "lean".into(),
                    pinned,
                    source: Source::Manual("research pin: reseal extraction on change"),
                    changelog_url: None,
                });
                break;
            }
        }
    }
    tools.sort_by(|a, b| a.name.cmp(&b.name));
    tools
}

fn dotslash_tools(root: &Path) -> Vec<RawTool> {
    let dir = root.join("admin/tools");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut tools = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        if !text.starts_with("#!/usr/bin/env dotslash") {
            continue;
        }
        let Some(name) = quotedafter(&text, "\"name\"") else {
            continue;
        };
        let Some(url) = quotedafter(&text, "\"url\"") else {
            continue;
        };
        let (source, pinned) = match parseghurl(&url) {
            Some((repo, tag)) => (Source::Github(repo), tag),
            None => (
                Source::Manual("dotslash: non-github download source"),
                url.split("/downloads/")
                    .nth(1)
                    .and_then(|rest| rest.split('/').next())
                    .unwrap_or("")
                    .to_string(),
            ),
        };
        if pinned.is_empty() {
            continue;
        }
        tools.push(RawTool {
            name,
            pinned,
            source,
            changelog_url: None,
        });
    }
    tools
}

/// `https://github.com/{owner}/{repo}/releases/download/{tag}/{asset}`
fn parseghurl(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("https://github.com/")?;
    let mut parts = rest.split('/');
    let owner = parts.next()?;
    let repo = parts.next()?;
    if parts.next()? != "releases" || parts.next()? != "download" {
        return None;
    }
    let tag = parts.next()?;
    Some((format!("{owner}/{repo}"), tag.to_string()))
}

/// Version pinned for `crate_name` on its own Cargo.toml line, accepting
/// both `name = { version = "=1.2.3", ... }` and `name = "=1.2.3"` forms.
/// Line-scoped on purpose: an unbounded search picks up the *next* crate's
/// version when the form has no `version` key.
fn pinnedversion(toml: &str, crate_name: &str) -> Option<String> {
    let line = toml.lines().find(|l| {
        let t = l.trim_start();
        t.starts_with(crate_name)
            && t[crate_name.len()..]
                .trim_start()
                .starts_with(|c| c == '=' || c == '.')
    })?;
    let mut rest = line;
    while let Some(start) = rest.find('"') {
        let rest2 = &rest[start + 1..];
        let end = rest2.find('"')?;
        let token = &rest2[..end];
        let digits = token.trim_start_matches('=');
        let shaped =
            digits.chars().next().is_some_and(|c| c.is_ascii_digit()) && digits.contains('.');
        if shaped {
            return Some(digits.to_string());
        }
        rest = &rest2[end + 1..];
    }
    None
}

fn bazeldeps(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        if !line.contains("bazel_dep(") {
            continue;
        }
        let Some(name) = quotedafter(line, "name") else {
            continue;
        };
        let Some(version) = quotedafter(line, "version") else {
            continue;
        };
        if version != "0.0.0" {
            out.push((name, version));
        }
    }
    out
}

/// First quoted string after `key`, skipping the `:`/`=` separator.
fn quotedafter(text: &str, key: &str) -> Option<String> {
    let at = text.find(key)?;
    let rest = &text[at + key.len()..];
    let start = rest.find('"')? + 1;
    let rest = &rest[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn release_url(repo: &str, latest: bool) -> String {
    if latest {
        format!("https://api.github.com/repos/{repo}/releases/latest")
    } else {
        format!("https://api.github.com/repos/{repo}/releases?per_page=5")
    }
}

fn fetch(url: &str) -> Option<String> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "-fsSL",
        "--max-time",
        "20",
        "-A",
        "baux-radar-tools",
        "-H",
        "Accept: application/vnd.github+json",
    ]);
    // Unauthenticated GitHub API allows only 60 requests/hour/IP; borrow the
    // developer's `gh` login token when present (never printed).
    if url.starts_with("https://api.github.com/") {
        if let Some(token) = github_token() {
            cmd.args(["-H", &format!("Authorization: Bearer {token}")]);
        }
    }
    let output = cmd.arg(url).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

fn github_token() -> Option<String> {
    use std::sync::OnceLock;
    static TOKEN: OnceLock<Option<String>> = OnceLock::new();
    TOKEN
        .get_or_init(|| {
            if let Ok(token) = std::env::var("GH_TOKEN").or_else(|_| std::env::var("GITHUB_TOKEN"))
            {
                let token = token.trim().to_string();
                if !token.is_empty() {
                    return Some(token);
                }
            }
            let output = Command::new("gh").args(["auth", "token"]).output().ok()?;
            if !output.status.success() {
                return None;
            }
            let token = String::from_utf8(output.stdout).ok()?.trim().to_string();
            (!token.is_empty()).then_some(token)
        })
        .clone()
}

/// One upstream round-trip per tool: returns (latest version, release notes).
fn lookup(raw: &RawTool) -> (Option<String>, String) {
    match &raw.source {
        Source::Github(repo) => github_release(repo).unwrap_or((None, String::new())),
        Source::Crates(name) => {
            let Some(body) = fetch(&format!("https://crates.io/api/v1/crates/{name}")) else {
                return (None, String::new());
            };
            let latest = quotedafter(&body, "\"max_stable_version\"");
            let notes = match (&raw.changelog_url, &latest) {
                (Some(url), Some(latest)) => match fetch(url) {
                    Some(changelog) => changelog_segment(&changelog, &raw.pinned, latest),
                    None => String::new(),
                },
                _ => String::new(),
            };
            (latest, notes)
        }
        Source::BazelCentral(module) => {
            let latest = fetch(&format!("https://registry.bazel.build/modules/{module}/"))
                .and_then(|body| bcrlatest(&body, module));
            (latest, String::new())
        }
        Source::Manual(_) => (None, String::new()),
    }
}

fn version_shaped(tag: &str) -> bool {
    let digits = tag.strip_prefix('v').unwrap_or(tag);
    digits.chars().next().is_some_and(|c| c.is_ascii_digit())
}

/// Newest version-shaped release tag plus its notes from one API body.
/// Weekly tools (buck2, reindeer) publish only pre-release tags, so the
/// `/latest` endpoint misses them; callers fall back to the list endpoint.
fn bodyrelease(body: &str) -> Option<(String, String)> {
    let mut offset = 0;
    while let Some(rel) = body[offset..].find("\"tag_name\"") {
        let tag_at = offset + rel;
        let Some((tag, value_end)) = jsonvalue(body, tag_at) else {
            return None;
        };
        if version_shaped(&tag) {
            let notes = body[value_end..]
                .find("\"body\"")
                .and_then(|rel| jsonvalue(body, value_end + rel))
                .map(|(notes, _)| notes)
                .unwrap_or_default();
            return Some((tag, notes));
        }
        offset = value_end;
    }
    None
}

/// Value of the quoted key at `at` (e.g. `"tag_name":"v1"`); returns
/// (value, end index just past the value's closing quote), escapes resolved.
fn jsonvalue(text: &str, at: usize) -> Option<(String, usize)> {
    let rest = &text[at..];
    // Skip the key's own two quotes, then find the value's opening quote.
    let key_open = rest.find('"')?;
    let key_close = key_open + 1 + rest[key_open + 1..].find('"')?;
    let start = key_close + 1 + rest[key_close + 1..].find('"')? + 1;
    let mut out = String::new();
    let mut idx = start;
    let bytes = rest.as_bytes();
    while idx < bytes.len() {
        match bytes[idx] {
            b'"' => return Some((out, at + idx + 1)),
            b'\\' => {
                let next = *bytes.get(idx + 1)?;
                match next {
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    b'r' => out.push('\r'),
                    other => out.push(other as char),
                }
                idx += 2;
            }
            _ => {
                let ch_len = rest[idx..].chars().next()?.len_utf8();
                out.push_str(&rest[idx..idx + ch_len]);
                idx += ch_len;
            }
        }
    }
    None
}

fn github_release(repo: &str) -> Option<(Option<String>, String)> {
    if let Some(body) = fetch(&release_url(repo, true)) {
        if let Some((tag, notes)) = bodyrelease(&body) {
            return Some((Some(tag), notes));
        }
    }
    let body = fetch(&release_url(repo, false))?;
    let (tag, notes) = bodyrelease(&body)?;
    Some((Some(tag), notes))
}

fn bcrlatest(html: &str, module: &str) -> Option<String> {
    let needle = format!("modules/{module}/");
    let at = html.find(&needle)?;
    let rest = &html[at + needle.len()..];
    let mut end = 0;
    for (i, c) in rest.char_indices() {
        if c.is_ascii_digit() || c == '.' {
            end = i + c.len_utf8();
        } else {
            break;
        }
    }
    let version = &rest[..end];
    if version.contains('.') {
        Some(version.to_string())
    } else {
        None
    }
}

/// Changelog text for versions in `(pinned, latest]`, from `## x.y.z` sections.
fn changelog_segment(text: &str, pinned: &str, latest: &str) -> String {
    let mut out = String::new();
    for chunk in text.split("\n## ") {
        let Some(header) = chunk.lines().next() else {
            continue;
        };
        let version = header.trim().trim_start_matches('v');
        if compare_versions(version, pinned) == Some(Ordering::Greater)
            && compare_versions(version, latest) != Some(Ordering::Greater)
        {
            out.push_str(chunk);
            out.push('\n');
        }
    }
    out
}

fn compare_versions(a: &str, b: &str) -> Option<Ordering> {
    fn nums(v: &str) -> Vec<u64> {
        v.trim_start_matches(['v', '=', ' '])
            .split('.')
            .map(|part| {
                let digits: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
                digits.parse().unwrap_or(0)
            })
            .collect()
    }
    let (x, y) = (nums(a), nums(b));
    if x.is_empty() || y.is_empty() {
        return None;
    }
    for i in 0..x.len().max(y.len()) {
        let ord = x
            .get(i)
            .copied()
            .unwrap_or(0)
            .cmp(&y.get(i).copied().unwrap_or(0));
        if ord != Ordering::Equal {
            return Some(ord);
        }
    }
    Some(Ordering::Equal)
}

fn categorize(name: &str, pinned: &str, latest: Option<&str>, notes: &str) -> Vec<String> {
    let Some(latest) = latest else {
        return vec!["unknown".into()];
    };
    if pinned == latest || compare_versions(pinned, latest) == Some(Ordering::Greater) {
        return vec!["current".into()];
    }
    let lower = notes.to_lowercase();
    let mut tags: Vec<String> = Vec::new();
    fn push(tag: &str, tags: &mut Vec<String>) {
        if !tags.iter().any(|t| t == tag) {
            tags.push(tag.to_string());
        }
    }
    if lower.contains("cve") || lower.contains("security") {
        push("security", &mut tags);
    }
    if (lower.contains("shrink") && (lower.contains("fix") || lower.contains("regression")))
        || lower.contains("correctness")
    {
        push("correctness", &mut tags);
    }
    if lower.contains("breaking") {
        push("breaking", &mut tags);
    }
    if lower.contains("build script")
        || lower.contains("hermetic")
        || lower.contains("self-contained")
        || lower.contains("static-engine")
        || lower.contains("no longer has a build script")
    {
        push("hermeticity", &mut tags);
    }
    if lower.contains("perf") || lower.contains("cache") || lower.contains("faster") {
        push("performance", &mut tags);
    }
    let (p, l) = (nums3(pinned), nums3(latest));
    if let (Some(p), Some(l)) = (p, l) {
        if p.0 == l.0 && p.1 == l.1 && p.2 != l.2 {
            push("compat-patch", &mut tags);
        }
    }
    if name == "buck2" || name == "reindeer" {
        push("aligned-pair", &mut tags);
    }
    if tags.is_empty() {
        tags.push("internal".into());
    }
    tags
}

fn nums3(v: &str) -> Option<(u64, u64, u64)> {
    let parts: Vec<u64> = v
        .trim_start_matches(['v', '='])
        .split('.')
        .map(|part| {
            part.chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .parse()
                .ok()
        })
        .collect::<Option<Vec<_>>>()?;
    let get = |i: usize| parts.get(i).copied().unwrap_or(0);
    Some((get(0), get(1), get(2)))
}

fn recommend(raw: &RawTool, latest: Option<&str>, categories: &[String]) -> String {
    if categories.iter().any(|c| c == "current") {
        return "current".into();
    }
    if let Source::Manual(reason) = &raw.source {
        return format!("hold: {reason}");
    }
    if latest.is_none() {
        return "hold: upstream lookup failed".into();
    }
    if categories.iter().any(|c| c == "breaking") {
        return "review: breaking changes in notes".into();
    }
    if categories.iter().any(|c| {
        [
            "security",
            "correctness",
            "hermeticity",
            "compat-patch",
            "aligned-pair",
        ]
        .contains(&c.as_str())
    }) {
        return "update".into();
    }
    "review".into()
}

fn report(raw: &RawTool, latest: Option<String>, notes: &str) -> Report {
    let categories = categorize(&raw.name, &raw.pinned, latest.as_deref(), notes);
    let recommendation = recommend(raw, latest.as_deref(), &categories);
    Report {
        name: raw.name.clone(),
        pinned: raw.pinned.clone(),
        latest,
        categories,
        recommendation,
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

fn to_json(reports: &[Report]) -> String {
    let mut out = String::from("{\"tools\":[");
    for (i, r) in reports.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let latest = r
            .latest
            .as_ref()
            .map(|v| format!("\"{}\"", escape_json(v)))
            .unwrap_or_else(|| "null".into());
        let cats = r
            .categories
            .iter()
            .map(|c| format!("\"{}\"", escape_json(c)))
            .collect::<Vec<_>>()
            .join(",");
        out.push_str(&format!(
            "{{\"name\":\"{}\",\"pinned\":\"{}\",\"latest\":{},\"categories\":[{}],\"recommendation\":\"{}\"}}",
            escape_json(&r.name),
            escape_json(&r.pinned),
            latest,
            cats,
            escape_json(&r.recommendation)
        ));
    }
    out.push_str("]}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ghurl() {
        let url = "https://github.com/facebookincubator/reindeer/releases/download/v2026.11.16.00/reindeer-aarch64-apple-darwin.zst";
        assert_eq!(
            parseghurl(url),
            Some(("facebookincubator/reindeer".into(), "v2026.11.16.00".into()))
        );
        assert_eq!(parseghurl("https://example.com/x"), None);
    }

    #[test]
    fn test_bazeldeps() {
        let text = "bazel_dep(name = \"rules_rust\", version = \"0.71.3\")\nbazel_dep(name = \"opengrm\", version = \"0.0.0\")\n";
        assert_eq!(
            bazeldeps(text),
            vec![("rules_rust".to_string(), "0.71.3".to_string())]
        );
    }

    #[test]
    fn test_pinned() {
        let inline = "[dependencies]\nhegeltest = \"=0.54.5\"\nmetal = { version = \"0.33.0\" }\n";
        assert_eq!(pinnedversion(inline, "hegeltest"), Some("0.54.5".into()));
        let table = "hegeltest = { version = \"=0.50.2\", features = [\"static-engine\"] }\n";
        assert_eq!(pinnedversion(table, "hegeltest"), Some("0.50.2".into()));
    }

    #[test]
    fn test_bcr() {
        let html = "<a href=\"/modules/rules_rust/0.75.0/overview\">x</a>";
        assert_eq!(bcrlatest(html, "rules_rust"), Some("0.75.0".into()));
    }

    #[test]
    fn test_versions() {
        assert_eq!(
            compare_versions("v2026.12.07.00", "2026.11.16.00"),
            Some(Ordering::Greater)
        );
        assert_eq!(compare_versions("0.54.5", "0.54.5"), Some(Ordering::Equal));
        assert_eq!(compare_versions("9.3.1", "9.3.3"), Some(Ordering::Less));
    }

    #[test]
    fn test_hegel() {
        let notes = "## 0.53.0\nThis release links the engine as an ordinary dependency. hegeltest no longer has a build script. The static-engine feature is now a no-op.\n## 0.50.3\nwhich fixes a shrinking regression: a failure found while shrinking another could be reported without being shrunk itself.";
        let tags = categorize("hegeltest", "0.50.2", Some("0.54.5"), notes);
        assert!(tags.contains(&"correctness".to_string()), "{tags:?}");
        assert!(tags.contains(&"hermeticity".to_string()), "{tags:?}");
    }

    #[test]
    fn test_bazelpatch() {
        let tags = categorize(
            "bazel",
            "9.3.1",
            Some("9.3.3"),
            "Updated the embedded JDK to address CVE-2026-114938",
        );
        assert!(tags.contains(&"security".to_string()), "{tags:?}");
        assert!(tags.contains(&"compat-patch".to_string()), "{tags:?}");
    }

    #[test]
    fn test_segment() {
        let text = "## 0.54.5 - 2026-12-08\nnewest\n## 0.50.2 - 2026-10-19\noldest\n";
        let seg = changelog_segment(text, "0.50.2", "0.54.5");
        assert!(seg.contains("newest"), "{seg}");
        assert!(!seg.contains("oldest"), "{seg}");
    }

    #[test]
    fn test_release() {
        let body = r#"[{"tag_name":"v2026.12.07.00","body":"fixes a \"quoted\" regression\nsecond line"},{"tag_name":"v2026.11.30.00"}]"#;
        let expected_notes = "fixes a \"quoted\" regression\nsecond line";
        assert_eq!(
            bodyrelease(body),
            Some(("v2026.12.07.00".into(), expected_notes.into()))
        );
    }

    #[test]
    fn test_bodyskip() {
        let body = r#"[{"tag_name":"latest","body":"x"},{"tag_name":"2026-12-04","body":"ok"}]"#;
        assert_eq!(bodyrelease(body), Some(("2026-12-04".into(), "ok".into())));
    }

    #[test]
    fn test_json() {
        let reports = vec![Report {
            name: "buck2".into(),
            pinned: "2026-11-15".into(),
            latest: Some("2026-12-06".into()),
            categories: vec!["aligned-pair".into()],
            recommendation: "update".into(),
        }];
        let json = to_json(&reports);
        assert!(json.starts_with("{\"tools\":[{"), "{json}");
        assert!(json.contains("\"latest\":\"2026-12-06\""), "{json}");
    }
}
