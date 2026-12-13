//! Tool update radar: inventory every pinned tool in this repo, discover the
//! latest stable upstream release, categorize what the update is for, and
//! recommend whether updating pays. Online lookups degrade to "unknown"
//! instead of failing, so `--offline` and a dead network still produce a
//! complete inventory report.

mod upstream;

use std::cmp::Ordering;
use std::path::Path;

use upstream::{RawTool, Source, compare_versions, lookup, quotedafter};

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

fn bazel_tools(root: &Path, tools: &mut Vec<RawTool>) {
    if let Some(pinned) = std::fs::read_to_string(root.join(".bazelversion"))
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|pinned| !pinned.is_empty())
    {
        tools.push(RawTool {
            name: "bazel".into(),
            pinned,
            source: Source::Github("bazelbuild/bazel".into()),
            changelog_url: None,
        });
    }
    if let Ok(text) = std::fs::read_to_string(root.join("MODULE.bazel")) {
        for (name, version) in bazeldeps(&text) {
            let source = match name.as_str() {
                "rules_rust" => Source::BazelCentral(name.clone()),
                "rules_python" => Source::Github("bazelbuild/rules_python".into()),
                "rules_cc" => Source::Github("bazelbuild/rules_cc".into()),
                _ => Source::Manual("bzlmod module without tracked upstream"),
            };
            tools.push(RawTool {
                name,
                pinned: version,
                source,
                changelog_url: None,
            });
        }
    }
}

fn toolchain_tools(root: &Path, tools: &mut Vec<RawTool>) {
    if let Some(channel) = std::fs::read_to_string(root.join("rust-toolchain.toml"))
        .ok()
        .and_then(|text| quotedafter(&text, "channel"))
    {
        tools.push(RawTool {
            name: "rust".into(),
            pinned: channel,
            source: Source::Manual("alignment: pinned by cuda-oxide rev toolchain"),
            changelog_url: None,
        });
    }
    if let Some(rev) = std::fs::read_to_string(root.join("admin/pins.json"))
        .ok()
        .and_then(|text| {
            let at = text.find("\"cuda_oxide\"")?;
            quotedafter(&text[at..], "\"rev\"")
        })
    {
        tools.push(RawTool {
            name: "cuda-oxide".into(),
            pinned: rev.chars().take(12).collect(),
            source: Source::Manual("alignment: HEAD migration is its own task"),
            changelog_url: None,
        });
    }
    if let Some(version) = std::fs::read_to_string(root.join("rust/crates/properties/Cargo.toml"))
        .ok()
        .and_then(|text| pinnedversion(&text, "hegeltest"))
    {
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
    if let Some(pinned) = ["lean-toolchain", "research/lean/lean-toolchain"]
        .into_iter()
        .find_map(|candidate| {
            std::fs::read_to_string(root.join(candidate))
                .ok()
                .and_then(|text| text.trim().lines().next().map(str::to_string))
                .filter(|pinned| !pinned.is_empty())
        })
    {
        tools.push(RawTool {
            name: "lean".into(),
            pinned,
            source: Source::Manual("research pin: reseal extraction on change"),
            changelog_url: None,
        });
    }
}

fn inventory(root: &Path) -> Vec<RawTool> {
    let mut tools = dotslash_tools(root);
    bazel_tools(root, &mut tools);
    toolchain_tools(root, &mut tools);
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
    use super::upstream::{bcrlatest, bodyrelease, changelog_segment};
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
