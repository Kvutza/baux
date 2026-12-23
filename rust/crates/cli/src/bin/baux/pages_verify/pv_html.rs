use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::pv_csp::check_tagsri;

fn decode_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ if entity.starts_with("#x") || entity.starts_with("#X") => {
            u32::from_str_radix(&entity[2..], 16)
                .ok()
                .and_then(char::from_u32)
        }
        _ if entity.starts_with('#') => entity[1..].parse::<u32>().ok().and_then(char::from_u32),
        _ => None,
    }
}

fn unescape_entities(raw: &str) -> String {
    if !raw.contains('&') {
        return raw.to_string();
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < bytes.len() {
        let decoded = if bytes[i] == b'&' {
            raw[i + 1..]
                .find(';')
                .filter(|&rel| rel <= 10)
                .and_then(|rel| decode_entity(&raw[i + 1..i + 1 + rel]).map(|ch| (ch, rel)))
        } else {
            None
        };
        if let Some((ch, rel_semi)) = decoded {
            out.push(ch);
            i += rel_semi + 2;
            continue;
        }
        let ch = raw[i..]
            .chars()
            .next()
            .expect("loop guard ensures i < raw.len()");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

struct HtmlCursor<'a> {
    html: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> HtmlCursor<'a> {
    fn new(html: &'a str) -> Self {
        Self {
            html,
            bytes: html.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            if self.bytes[self.pos] == b'\n' {
                self.line += 1;
            }
            self.pos += 1;
        }
    }

    fn scan_script(&mut self, rel_html: &str, script_line: usize, violations: &mut Vec<String>) {
        let mut has_code = false;
        while self.pos < self.bytes.len() {
            let i = self.pos;
            if self.bytes.len() - i >= 8 && self.bytes[i..i + 8].eq_ignore_ascii_case(b"</script") {
                let mut j = i + 8;
                let mut added_lines = 0usize;
                while j < self.bytes.len() && self.bytes[j].is_ascii_whitespace() {
                    if self.bytes[j] == b'\n' {
                        added_lines += 1;
                    }
                    j += 1;
                }
                if j < self.bytes.len() && self.bytes[j] == b'>' {
                    if has_code {
                        violations.push(format!(
                            "{rel_html}:{script_line}: <script> contains inline executable script content"
                        ));
                    }
                    self.line += added_lines;
                    self.pos = j + 1;
                    return;
                }
            }
            if self.bytes[i] == b'\n' {
                self.line += 1;
            } else if !self.bytes[i].is_ascii_whitespace() {
                has_code = true;
            }
            self.pos += 1;
        }
        if has_code {
            violations.push(format!(
                "{rel_html}:{script_line}: unclosed <script> contains inline executable script content"
            ));
        }
    }

    fn read_val(&mut self) -> String {
        self.skip_ws();
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'"' | b'\'') {
            let quote = self.bytes[self.pos];
            self.pos += 1;
            let start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos] != quote {
                if self.bytes[self.pos] == b'\n' {
                    self.line += 1;
                }
                self.pos += 1;
            }
            let slice = &self.html[start..self.pos];
            if self.pos < self.bytes.len() {
                self.pos += 1;
            }
            unescape_entities(slice)
        } else {
            let start = self.pos;
            while self.pos < self.bytes.len()
                && !self.bytes[self.pos].is_ascii_whitespace()
                && self.bytes[self.pos] != b'>'
            {
                self.pos += 1;
            }
            unescape_entities(&self.html[start..self.pos])
        }
    }

    fn read_attrs(&mut self) -> Vec<(String, String)> {
        let mut attrs = Vec::new();
        while self.pos < self.bytes.len() {
            self.skip_ws();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] == b'>' {
                break;
            }
            if self.bytes[self.pos] == b'/' {
                self.pos += 1;
                continue;
            }
            let start = self.pos;
            while self.pos < self.bytes.len()
                && !self.bytes[self.pos].is_ascii_whitespace()
                && !matches!(self.bytes[self.pos], b'=' | b'>' | b'/')
            {
                self.pos += 1;
            }
            let raw_key = &self.html[start..self.pos];
            self.skip_ws();
            let val = if self.pos < self.bytes.len() && self.bytes[self.pos] == b'=' {
                self.pos += 1;
                self.read_val()
            } else {
                String::new()
            };
            if !raw_key.is_empty() {
                attrs.push((raw_key.to_string(), val));
            }
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'>' {
            self.pos += 1;
        }
        attrs
    }

    fn read_tag(&mut self) -> (bool, String, Vec<(String, String)>) {
        self.pos += 1;
        let is_end = self.bytes.get(self.pos).copied() == Some(b'/');
        if is_end {
            self.pos += 1;
        }
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len()
            && !self.bytes[self.pos].is_ascii_whitespace()
            && !matches!(self.bytes[self.pos], b'>' | b'/')
        {
            self.pos += 1;
        }
        let tag_lower = self.html[start..self.pos].to_ascii_lowercase();
        let attrs = self.read_attrs();
        (is_end, tag_lower, attrs)
    }
}

fn check_url(
    rel_html: &str,
    tag_line: usize,
    tag_lower: &str,
    raw_k: &str,
    key: &str,
    v: &str,
    violations: &mut Vec<String>,
) {
    let norm: String = v
        .chars()
        .filter(|c| (*c as u32) > 0x20)
        .flat_map(char::to_lowercase)
        .collect();
    if norm.starts_with("javascript:")
        || norm.starts_with("vbscript:")
        || norm.starts_with("file:")
        || norm.starts_with("blob:")
    {
        violations.push(format!(
            "{rel_html}:{tag_line}: forbidden URL scheme in {raw_k}='{v}'"
        ));
    } else if norm.starts_with("data:") {
        let allowed_raster = tag_lower == "img"
            && key == "src"
            && (norm.starts_with("data:image/png;")
                || norm.starts_with("data:image/jpeg;")
                || norm.starts_with("data:image/webp;")
                || norm.starts_with("data:image/gif;"));
        if !allowed_raster {
            violations.push(format!(
                "{rel_html}:{tag_line}: forbidden data: URI in {raw_k}='{v}'"
            ));
        }
    } else if norm.starts_with("http://") {
        violations.push(format!(
            "{rel_html}:{tag_line}: cleartext http:// URL in {raw_k}='{v}'"
        ));
    }
}

fn check_attrs(
    rel_html: &str,
    tag_line: usize,
    tag_lower: &str,
    attrs: &[(String, String)],
    violations: &mut Vec<String>,
) -> BTreeMap<String, String> {
    let mut attr_map = BTreeMap::new();
    for (raw_k, v) in attrs {
        let key = raw_k.to_ascii_lowercase();
        attr_map.entry(key.clone()).or_insert_with(|| v.clone());
        if key.starts_with("on") {
            violations.push(format!(
                "{rel_html}:{tag_line}: forbidden inline event handler attribute '{raw_k}' on <{tag_lower}>"
            ));
        }
        if matches!(key.as_str(), "href" | "src") {
            check_url(rel_html, tag_line, tag_lower, raw_k, &key, v, violations);
        }
    }
    attr_map
}

#[allow(clippy::too_many_arguments)]
fn check_tag(
    rel_html: &str,
    html_dir_rel: &Path,
    target_root: &Path,
    tag_line: usize,
    tag_lower: &str,
    attr_map: &BTreeMap<String, String>,
    csp_contents: &mut Vec<String>,
    violations: &mut Vec<String>,
) -> bool {
    if tag_lower == "a"
        && attr_map
            .get("target")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("_blank"))
    {
        let rel_attr = attr_map.get("rel").map(String::as_str).unwrap_or("");
        let tokens: BTreeSet<String> = rel_attr
            .split_whitespace()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        if !tokens.contains("noopener") || !tokens.contains("noreferrer") {
            violations.push(format!(
                "{rel_html}:{tag_line}: <a target=\"_blank\"> must include both noopener and noreferrer in rel (got '{rel_attr}')"
            ));
        }
    }
    if tag_lower == "meta"
        && attr_map
            .get("http-equiv")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("content-security-policy"))
    {
        csp_contents.push(attr_map.get("content").cloned().unwrap_or_default());
    }
    if tag_lower == "script" {
        let src = attr_map.get("src").map(|s| s.trim()).unwrap_or("");
        if src.is_empty() {
            violations.push(format!(
                "{rel_html}:{tag_line}: <script> tag lacks non-empty src attribute"
            ));
        } else {
            let integrity = attr_map.get("integrity").map(|s| s.trim()).unwrap_or("");
            check_tagsri(
                rel_html,
                html_dir_rel,
                target_root,
                "script",
                src,
                integrity,
                tag_line,
                violations,
            );
        }
        return true;
    }
    if tag_lower == "link"
        && attr_map.get("rel").is_some_and(|v| {
            v.split_whitespace()
                .any(|t| t.eq_ignore_ascii_case("stylesheet"))
        })
    {
        let href = attr_map.get("href").map(|s| s.trim()).unwrap_or("");
        if href.is_empty() {
            violations.push(format!(
                "{rel_html}:{tag_line}: <link rel=\"stylesheet\"> missing href"
            ));
        } else {
            let integrity = attr_map.get("integrity").map(|s| s.trim()).unwrap_or("");
            check_tagsri(
                rel_html,
                html_dir_rel,
                target_root,
                "link",
                href,
                integrity,
                tag_line,
                violations,
            );
        }
    }
    false
}

pub(super) fn scan_html(
    rel_html: &str,
    html_dir_rel: &Path,
    target_root: &Path,
    html: &str,
    violations: &mut Vec<String>,
) -> Vec<String> {
    let mut csp_contents = Vec::new();
    let mut cur = HtmlCursor::new(html);
    while cur.pos < cur.bytes.len() {
        let i = cur.pos;
        if cur.bytes[i] != b'<' {
            if cur.bytes[i] == b'\n' {
                cur.line += 1;
            }
            cur.pos += 1;
            continue;
        }
        if cur.html[i..].starts_with("<!--") {
            let end = cur.html[i + 4..]
                .find("-->")
                .map(|p| i + 4 + p + 3)
                .unwrap_or(cur.bytes.len());
            cur.line += cur.bytes[i..end].iter().filter(|&&b| b == b'\n').count();
            cur.pos = end;
            continue;
        }
        let tag_line = cur.line;
        if matches!(cur.bytes.get(i + 1).copied(), Some(b'!' | b'?')) {
            let end = cur.html[i + 1..]
                .find('>')
                .map(|p| i + 1 + p + 1)
                .unwrap_or(cur.bytes.len());
            cur.line += cur.bytes[i..end].iter().filter(|&&b| b == b'\n').count();
            cur.pos = end;
            continue;
        }
        let (is_end, tag_lower, attrs) = cur.read_tag();
        if is_end || tag_lower.is_empty() {
            continue;
        }
        let attr_map = check_attrs(rel_html, tag_line, &tag_lower, &attrs, violations);
        if check_tag(
            rel_html,
            html_dir_rel,
            target_root,
            tag_line,
            &tag_lower,
            &attr_map,
            &mut csp_contents,
            violations,
        ) {
            cur.scan_script(rel_html, tag_line, violations);
        }
    }
    csp_contents
}
