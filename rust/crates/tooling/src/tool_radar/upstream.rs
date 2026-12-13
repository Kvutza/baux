//! Upstream release lookup, changelog slicing, and version comparison for tool
//! radar.

use std::cmp::Ordering;
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Source {
    Github(String),
    Crates(String),
    BazelCentral(String),
    Manual(&'static str),
}

#[derive(Debug, Clone)]
pub(super) struct RawTool {
    pub(super) name: String,
    pub(super) pinned: String,
    pub(super) source: Source,
    pub(super) changelog_url: Option<String>,
}

/// First quoted string after `key`, skipping the `:`/`=` separator.
pub(super) fn quotedafter(text: &str, key: &str) -> Option<String> {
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
    if url.starts_with("https://api.github.com/")
        && let Some(token) = github_token()
    {
        cmd.args(["-H", &format!("Authorization: Bearer {token}")]);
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
pub(super) fn lookup(raw: &RawTool) -> (Option<String>, String) {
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
pub(super) fn bodyrelease(body: &str) -> Option<(String, String)> {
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
    if let Some(body) = fetch(&release_url(repo, true))
        && let Some((tag, notes)) = bodyrelease(&body)
    {
        return Some((Some(tag), notes));
    }
    let body = fetch(&release_url(repo, false))?;
    let (tag, notes) = bodyrelease(&body)?;
    Some((Some(tag), notes))
}

pub(super) fn bcrlatest(html: &str, module: &str) -> Option<String> {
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
pub(super) fn changelog_segment(text: &str, pinned: &str, latest: &str) -> String {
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

pub(super) fn compare_versions(a: &str, b: &str) -> Option<Ordering> {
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
