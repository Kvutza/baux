//! Zero-dependency Rust 2024 span-free token lexer.
//!
//! Strips line comments (`//`), nested block comments (`/* ... */`), and
//! whitespace so canonical digests depend strictly on semantic tokens.

/// Token classification needed by the item-level RSP parser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokKind {
    Ident,
    Lifetime,
    Literal,
    Punct,
}

/// One lexical token with exact byte offsets in the original source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokKind,
    pub text: String,
    pub start: usize,
    pub end: usize,
}

fn is_idstart(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_idcont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_block(bytes: &[u8], mut i: usize) -> usize {
    let mut depth = 1usize;
    while i + 1 < bytes.len() && depth > 0 {
        if bytes[i] == b'/' && bytes[i + 1] == b'*' {
            depth += 1;
            i += 2;
        } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
            depth -= 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    i
}

fn scan_string(bytes: &[u8], mut i: usize) -> usize {
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i = (i + 2).min(bytes.len());
        } else if bytes[i] == b'"' {
            return i + 1;
        } else {
            i += 1;
        }
    }
    bytes.len()
}

fn scan_raw(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    if bytes.get(i) == Some(&b'b') || bytes.get(i) == Some(&b'c') {
        i += 1;
    }
    if bytes.get(i) != Some(&b'r') {
        return None;
    }
    i += 1;
    let mut hashes = 0usize;
    while i < bytes.len() && bytes[i] == b'#' {
        hashes += 1;
        i += 1;
    }
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let mut k = 0;
            while k < hashes && bytes.get(i + 1 + k) == Some(&b'#') {
                k += 1;
            }
            if k == hashes {
                return Some(i + 1 + hashes);
            }
        }
        i += 1;
    }
    Some(bytes.len())
}

fn scan_quote(bytes: &[u8], i: usize) -> (TokKind, usize) {
    if bytes.get(i + 1) == Some(&b'\\') {
        let mut j = i + 3;
        while j < bytes.len() && bytes[j] != b'\'' {
            j += 1;
        }
        return (TokKind::Literal, (j + 1).min(bytes.len()));
    }
    if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
        return (TokKind::Literal, i + 3);
    }
    if bytes.get(i + 1).is_some_and(|&b| b >= 0x80) {
        let mut k = i + 2;
        while k < bytes.len() && (bytes[k] & 0xc0) == 0x80 {
            k += 1;
        }
        if bytes.get(k) == Some(&b'\'') {
            return (TokKind::Literal, k + 1);
        }
    }
    let mut j = i + 1;
    while j < bytes.len() && is_idcont(bytes[j]) {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'\'' {
        return (TokKind::Literal, j + 1);
    }
    (TokKind::Lifetime, j.max(i + 1))
}

fn scan_number(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphanumeric() || b == b'_' {
            i += 1;
        } else if b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
            i += 1;
        } else if (b == b'+' || b == b'-') && i > 0 && matches!(bytes[i - 1], b'e' | b'E') {
            i += 1;
        } else {
            break;
        }
    }
    i
}

fn scan_punct(bytes: &[u8], i: usize) -> usize {
    let pair = bytes.get(i..i + 2);
    let two = matches!(
        pair,
        Some(
            b"::"
                | b"->"
                | b"=>"
                | b".."
                | b"&&"
                | b"||"
                | b"=="
                | b"!="
                | b"<="
                | b">="
                | b"+="
                | b"-="
                | b"*="
                | b"/="
                | b"%="
                | b"&="
                | b"|="
                | b"^="
                | b"<<"
                | b">>"
        )
    );
    if two { i + 2 } else { i + 1 }
}

/// Tokenize Rust source into span-tagged tokens with comments/whitespace
/// removed.
pub fn tokenize(src: &str) -> Vec<Token> {
    let bytes = src.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 6);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i = skip_block(bytes, i + 2);
            continue;
        }
        let (kind, end) = next_token(bytes, i);
        out.push(Token {
            kind,
            text: src[i..end].to_owned(),
            start: i,
            end,
        });
        i = end;
    }
    out
}

fn next_token(bytes: &[u8], i: usize) -> (TokKind, usize) {
    let b = bytes[i];
    if let Some(end) = scan_raw(bytes, i) {
        return (TokKind::Literal, end);
    }
    if (b == b'b' || b == b'c') && bytes.get(i + 1) == Some(&b'"') {
        return (TokKind::Literal, scan_string(bytes, i + 1));
    }
    if b == b'b' && bytes.get(i + 1) == Some(&b'\'') {
        let (_, end) = scan_quote(bytes, i + 1);
        return (TokKind::Literal, end);
    }
    if b == b'"' {
        return (TokKind::Literal, scan_string(bytes, i));
    }
    if b == b'\'' {
        return scan_quote(bytes, i);
    }
    if b.is_ascii_digit() {
        return (TokKind::Literal, scan_number(bytes, i));
    }
    if is_idstart(b) {
        let mut end = i + 1;
        while end < bytes.len() && is_idcont(bytes[end]) {
            end += 1;
        }
        return (TokKind::Ident, end);
    }
    if b >= 0x80 {
        let mut end = i + 1;
        while end < bytes.len() && (bytes[end] & 0xc0) == 0x80 {
            end += 1;
        }
        return (TokKind::Ident, end);
    }
    (TokKind::Punct, scan_punct(bytes, i))
}
