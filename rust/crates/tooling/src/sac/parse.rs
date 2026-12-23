//! Item-level canonical AST extractor for span-free `(sig_hash, body_hash)`
//! modifiables and conservative read sets.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use super::lex::{TokKind, Token, tokenize};
use super::types as ty;

const KEYWORDS: &[&str] = &[
    "as", "async", "await", "bool", "break", "char", "const", "continue", "crate", "dyn", "else",
    "enum", "extern", "f32", "f64", "false", "fn", "for", "i128", "i16", "i32", "i64", "i8", "if",
    "impl", "in", "isize", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
    "self", "static", "str", "struct", "super", "trait", "true", "type", "u128", "u16", "u32",
    "u64", "u8", "unsafe", "use", "usize", "where", "while",
];

fn hash_tokens(tokens: &[Token]) -> ty::Digest {
    let mut buf = Vec::with_capacity(tokens.len() * 6);
    for tok in tokens {
        buf.extend_from_slice(tok.text.as_bytes());
        buf.push(0x1f);
    }
    ty::hash_bytes(&buf)
}

fn collect_reads(tokens: &[Token], skip: &str) -> Vec<String> {
    let mut set = BTreeSet::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != TokKind::Ident {
            continue;
        }
        let s = tok.text.as_str();
        if s == skip || KEYWORDS.binary_search(&s).is_ok() {
            continue;
        }
        if is_noncall(tokens, idx, s) {
            continue;
        }
        set.insert(tok.text.clone());
    }
    set.into_iter().collect()
}

fn is_noncall(tokens: &[Token], idx: usize, s: &str) -> bool {
    let prev = idx.checked_sub(1).map(|i| tokens[i].text.as_str());
    let prev2 = idx.checked_sub(2).map(|i| tokens[i].text.as_str());
    let next = tokens.get(idx + 1).map(|t| t.text.as_str());
    if prev == Some("let") || (prev == Some("mut") && prev2 == Some("let")) {
        return true;
    }
    if next == Some(":") && prev != Some("::") && prev != Some(".") {
        return true;
    }
    let lower = s.as_bytes().first().is_some_and(u8::is_ascii_lowercase);
    lower && prev == Some(".") && !matches!(next, Some("(" | "::"))
}

fn match_close(tokens: &[Token], open_idx: usize, open: &str, close: &str) -> usize {
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < tokens.len() {
        let t = tokens[i].text.as_str();
        if t == open {
            depth += 1;
        } else if t == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return i;
            }
        }
        i += 1;
    }
    tokens.len().saturating_sub(1)
}

fn attr_flags(inner: &[Token]) -> u16 {
    let mut flags = 0u16;
    if inner.len() == 1 && inner[0].text == "test" {
        flags |= ty::FLAG_TEST;
    }
    if inner.len() == 1 && inner[0].text == "ignore" {
        flags |= ty::FLAG_IGNORE;
    }
    if inner.first().is_some_and(|t| t.text == "cfg") && inner.iter().any(|t| t.text == "test") {
        flags |= ty::FLAG_CFGTEST;
    }
    if inner.iter().any(|t| t.text == "test") && inner.iter().any(|t| t.text == "::") {
        flags |= ty::FLAG_TEST;
    }
    flags
}

fn skip_attrs(tokens: &[Token], mut i: usize) -> (usize, usize, u16, usize) {
    let mut outer_start = i;
    let mut flags = 0u16;
    while i + 1 < tokens.len() && tokens[i].text == "#" {
        let mut j = i + 1;
        let inner = tokens.get(j).is_some_and(|t| t.text == "!");
        if inner {
            j += 1;
        }
        if tokens.get(j).is_none_or(|t| t.text != "[") {
            break;
        }
        let end = match_close(tokens, j, "[", "]");
        if inner {
            outer_start = end + 1;
        } else {
            flags |= attr_flags(&tokens[j + 1..end]);
        }
        i = end + 1;
    }
    let byte_start = tokens.get(outer_start).map_or(0, |t| t.start);
    (outer_start, i, flags, byte_start)
}

fn parse_vis(tokens: &[Token], mut i: usize) -> (usize, ty::ItemVis) {
    if tokens.get(i).is_none_or(|t| t.text != "pub") {
        return (i, ty::ItemVis::Private);
    }
    i += 1;
    if tokens.get(i).is_some_and(|t| t.text == "(") {
        return (match_close(tokens, i, "(", ")") + 1, ty::ItemVis::Crate);
    }
    (i, ty::ItemVis::Public)
}

fn fn_after(tokens: &[Token], mut i: usize) -> bool {
    loop {
        match tokens.get(i).map(|t| t.text.as_str()) {
            Some("async" | "unsafe" | "const") => i += 1,
            Some("extern") => {
                i += 1;
                if tokens.get(i).is_some_and(|t| t.kind == TokKind::Literal) {
                    i += 1;
                }
            }
            Some("fn") => return true,
            _ => return false,
        }
    }
}

fn skip_quals(tokens: &[Token], mut i: usize) -> (usize, u16) {
    let mut flags = 0u16;
    while let Some(tok) = tokens.get(i) {
        match tok.text.as_str() {
            "async" => i += 1,
            "unsafe" => {
                flags |= ty::FLAG_UNSAFE;
                i += 1;
            }
            "const" if fn_after(tokens, i + 1) => {
                flags |= ty::FLAG_CONSTFN;
                i += 1;
            }
            "extern" => {
                i += 1;
                if tokens.get(i).is_some_and(|t| t.kind == TokKind::Literal) {
                    i += 1;
                }
            }
            _ => break,
        }
    }
    (i, flags)
}

fn item_end(tokens: &[Token], start: usize) -> (usize, Option<usize>) {
    let mut i = start;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    while i < tokens.len() {
        match tokens[i].text.as_str() {
            "(" => paren += 1,
            ")" => paren = paren.saturating_sub(1),
            "[" => bracket += 1,
            "]" => bracket = bracket.saturating_sub(1),
            ";" if paren == 0 && bracket == 0 => return (i, None),
            "{" if paren == 0 && bracket == 0 => {
                return (match_close(tokens, i, "{", "}"), Some(i));
            }
            _ => {}
        }
        i += 1;
    }
    (tokens.len().saturating_sub(1), None)
}

struct ParseCtx<'a> {
    src: &'a str,
    crate_name: &'a str,
    mod_path: String,
    cfg_test: bool,
    uses: Vec<String>,
    env_tokens: Vec<Token>,
    items: Vec<ty::ItemNode>,
    seen_ids: BTreeMap<String, usize>,
    file_flags: u8,
}

struct ItemSpan {
    start_idx: usize,
    kw_idx: usize,
    brace: Option<usize>,
    end_idx: usize,
    bstart: usize,
    vis: ty::ItemVis,
    flags: u16,
}

impl<'a> ParseCtx<'a> {
    fn parse_block(&mut self, tokens: &[Token], owner: &str, in_impl: bool) {
        let mut i = 0usize;
        while i < tokens.len() {
            let Some(span) = self.next_span(tokens, i) else {
                break;
            };
            if span.start_idx > i {
                self.env_tokens
                    .extend_from_slice(&tokens[i..span.start_idx]);
            }
            self.dispatch(tokens, &span, owner, in_impl);
            i = span.end_idx + 1;
        }
    }

    fn next_span(&mut self, tokens: &[Token], i: usize) -> Option<ItemSpan> {
        let (outer_start, after_attr, aflags, bstart) = skip_attrs(tokens, i);
        if after_attr >= tokens.len() {
            return None;
        }
        let (after_vis, vis) = parse_vis(tokens, after_attr);
        let (kw_idx, qflags) = skip_quals(tokens, after_vis);
        if kw_idx >= tokens.len() {
            return None;
        }
        let (end_idx, brace) = item_end(tokens, kw_idx);
        let base = if self.cfg_test { ty::FLAG_CFGTEST } else { 0 };
        Some(ItemSpan {
            start_idx: outer_start,
            kw_idx,
            brace,
            end_idx,
            bstart,
            vis,
            flags: aflags | qflags | base,
        })
    }

    fn dispatch(&mut self, tokens: &[Token], span: &ItemSpan, owner: &str, in_impl: bool) {
        let slice = &tokens[span.start_idx..=span.end_idx];
        self.scan_special(slice);
        let kw = tokens[span.kw_idx].text.as_str();
        if kw == "use" {
            self.record_use(tokens, span.start_idx, span.end_idx);
            return;
        }
        if kw == "macro_rules" && tokens.get(span.kw_idx + 1).is_some_and(|t| t.text == "!") {
            self.file_flags |= ty::FILE_MACRO;
            self.env_tokens.extend_from_slice(slice);
            return;
        }
        if kw == "mod" {
            self.handle_mod(tokens, span);
            return;
        }
        if kw == "impl" {
            self.handle_impl(tokens, span);
            return;
        }
        if let Some(kind) = item_kind(kw) {
            self.record_item(tokens, span, kind, owner, in_impl);
        } else {
            self.env_tokens.extend_from_slice(slice);
        }
    }

    fn scan_special(&mut self, slice: &[Token]) {
        for w in slice.windows(2) {
            if matches!(w[0].text.as_str(), "line" | "column") && w[1].text == "!" {
                self.file_flags |= ty::FILE_LINEMACRO;
            }
        }
    }

    fn record_use(&mut self, tokens: &[Token], start: usize, end: usize) {
        self.env_tokens.extend_from_slice(&tokens[start..=end]);
        let lo = tokens[start].start;
        let hi = tokens[end].end;
        if lo < hi && hi <= self.src.len() {
            let text = self.src[lo..hi].trim();
            if !(self.cfg_test && text.starts_with("use super::")) {
                self.uses.push(text.to_owned());
            }
        }
    }

    fn handle_mod(&mut self, tokens: &[Token], span: &ItemSpan) {
        let (Some(name_tok), Some(open)) = (tokens.get(span.kw_idx + 1), span.brace) else {
            return;
        };
        let prev_mod = self.mod_path.clone();
        let prev_cfg = self.cfg_test;
        self.mod_path = join_mod(&self.mod_path, &name_tok.text);
        if (span.flags & ty::FLAG_CFGTEST) != 0 {
            self.cfg_test = true;
        }
        if open + 1 < span.end_idx {
            self.parse_block(&tokens[open + 1..span.end_idx], "", false);
        }
        self.mod_path = prev_mod;
        self.cfg_test = prev_cfg;
    }

    fn handle_impl(&mut self, tokens: &[Token], span: &ItemSpan) {
        let Some(open) = span.brace else { return };
        let owner = impl_owner(&tokens[span.kw_idx..open]);
        let prev_cfg = self.cfg_test;
        if (span.flags & ty::FLAG_CFGTEST) != 0 {
            self.cfg_test = true;
        }
        if open + 1 < span.end_idx {
            self.parse_block(&tokens[open + 1..span.end_idx], &owner, true);
        }
        self.cfg_test = prev_cfg;
    }

    fn record_item(
        &mut self,
        tokens: &[Token],
        span: &ItemSpan,
        kind: ty::ItemKind,
        owner: &str,
        in_impl: bool,
    ) {
        let Some(name_tok) = tokens.get(span.kw_idx + 1) else {
            return;
        };
        if name_tok.kind != TokKind::Ident {
            return;
        }
        if name_tok.text == "_" {
            self.env_tokens
                .extend_from_slice(&tokens[span.start_idx..=span.end_idx]);
            return;
        }
        let name = name_tok.text.clone();
        let (sig_end, body_slice) = match span.brace {
            Some(open) => (open, &tokens[open..=span.end_idx]),
            None => (span.end_idx + 1, &tokens[0..0]),
        };
        let mut flags = span.flags | if in_impl { ty::FLAG_IMPL } else { 0 };
        if kind == ty::ItemKind::Fn && tokens.get(span.kw_idx + 2).is_some_and(|t| t.text == "<") {
            flags |= ty::FLAG_GENERIC;
        }
        let mut reads = collect_reads(&tokens[span.kw_idx..=span.end_idx], &name);
        if !owner.is_empty() && !reads.iter().any(|r| r == owner) {
            reads.push(owner.to_owned());
        }
        let base_id = make_id(self.crate_name, &self.mod_path, owner, &name);
        let ord = self.seen_ids.entry(base_id.clone()).or_insert(0);
        *ord += 1;
        let id = if *ord == 1 {
            base_id
        } else {
            format!("{base_id}#{ord}")
        };
        self.items.push(ty::ItemNode {
            id,
            name,
            mod_path: self.mod_path.clone(),
            kind,
            vis: span.vis,
            owner: owner.to_owned(),
            flags,
            sig_hash: hash_tokens(&tokens[span.start_idx..sig_end]),
            body_hash: hash_tokens(body_slice),
            start: span.bstart,
            end: tokens[span.end_idx].end,
            reads,
        });
    }
}

fn join_mod(base: &str, child: &str) -> String {
    if base.is_empty() {
        child.to_owned()
    } else {
        format!("{base}::{child}")
    }
}

fn item_kind(kw: &str) -> Option<ty::ItemKind> {
    match kw {
        "fn" => Some(ty::ItemKind::Fn),
        "struct" => Some(ty::ItemKind::Struct),
        "enum" => Some(ty::ItemKind::Enum),
        "trait" => Some(ty::ItemKind::Trait),
        "type" => Some(ty::ItemKind::Type),
        "const" => Some(ty::ItemKind::Const),
        "static" => Some(ty::ItemKind::Static),
        _ => None,
    }
}

fn impl_owner(head: &[Token]) -> String {
    let mut last = String::new();
    let mut depth = 0usize;
    for tok in head {
        if tok.text == "<" {
            depth += 1;
        } else if tok.text == ">" {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && tok.text == "where" {
            break;
        } else if depth == 0
            && tok.kind == TokKind::Ident
            && tok.text != "impl"
            && tok.text != "for"
        {
            last = tok.text.clone();
        }
    }
    last
}

fn make_id(crate_name: &str, mod_path: &str, owner: &str, name: &str) -> String {
    match (mod_path.is_empty(), owner.is_empty()) {
        (true, true) => format!("{crate_name}::{name}"),
        (false, true) => format!("{crate_name}::{mod_path}::{name}"),
        (true, false) => format!("{crate_name}::{owner}::{name}"),
        (false, false) => format!("{crate_name}::{mod_path}::{owner}::{name}"),
    }
}

fn scan_assets(tokens: &[Token], file_path: &Path) -> Vec<(String, ty::Digest)> {
    let mut out = Vec::new();
    let parent = file_path.parent().unwrap_or_else(|| Path::new("."));
    for idx in 0..tokens.len().saturating_sub(3) {
        let name = tokens[idx].text.as_str();
        if (name == "include_str" || name == "include_bytes")
            && tokens[idx + 1].text == "!"
            && tokens[idx + 2].text == "("
            && tokens[idx + 3].kind == TokKind::Literal
        {
            let raw = tokens[idx + 3].text.trim_matches('"');
            let digest = fs::read(parent.join(raw))
                .map_or_else(|_| "missing".into(), |b| ty::hash_bytes(&b));
            out.push((raw.to_owned(), digest));
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Parse one Rust file into a canonical [`ty::FileSnap`].
pub fn parse_source(
    src: &str,
    rel_path: &str,
    crate_name: &str,
    mod_prefix: &str,
    file_path: &Path,
) -> ty::FileSnap {
    let tokens = tokenize(src);
    let assets = scan_assets(&tokens, file_path);
    let mut ctx = ParseCtx {
        src,
        crate_name,
        mod_path: mod_prefix.to_owned(),
        cfg_test: false,
        uses: Vec::new(),
        env_tokens: Vec::new(),
        items: Vec::new(),
        seen_ids: BTreeMap::new(),
        file_flags: 0,
    };
    ctx.parse_block(&tokens, "", false);
    ty::FileSnap {
        rel_path: rel_path.to_owned(),
        crate_name: crate_name.to_owned(),
        mod_prefix: mod_prefix.to_owned(),
        mtime_ns: 0,
        byte_len: src.len() as u64,
        env_hash: hash_tokens(&ctx.env_tokens),
        flags: ctx.file_flags,
        uses: ctx.uses,
        items: ctx.items,
        assets,
    }
}
