use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path};

use baux::artifact::json::{self, Map, Value, json};

use super::pages_env::env_json;
use super::pages_kernel::{kernel_interrupt, kernel_reset, kernel_roundtrip, kernel_status};

const MAX_HDRBYTES: usize = 64 * 1024;
const MAX_BODYBYTES: usize = 2 * 1024 * 1024;

pub(super) fn serve(root: &Path, bundle_dir: &Path, port: u16) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    println!(
        "o|pages: serving {} at http://{addr}/simulation.html",
        bundle_dir.display()
    );
    for mut s in listener.incoming().flatten() {
        let root_own = root.to_path_buf();
        let bundle_own = bundle_dir.to_path_buf();
        std::thread::spawn(move || {
            let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let _ = handle_http(&root_own, &bundle_own, &mut s);
        });
    }
    Ok(())
}

struct ParsedHttpRequest {
    method: String,
    path_only: String,
    origin: Option<String>,
    body: Vec<u8>,
}

enum ReadHttpResult {
    Eof,
    Req(ParsedHttpRequest),
    Reject(&'static str, &'static str),
}

fn header_end(buf: &[u8]) -> Option<(usize, usize)> {
    for i in 0..buf.len() {
        if i + 4 <= buf.len() && &buf[i..i + 4] == b"\r\n\r\n" {
            return Some((i, 4));
        }
        if i + 2 <= buf.len() && &buf[i..i + 2] == b"\n\n" {
            return Some((i, 2));
        }
    }
    None
}

fn read_head(
    stream: &mut TcpStream,
    raw: &mut Vec<u8>,
) -> Result<Result<(usize, usize), ReadHttpResult>, String> {
    let mut chunk = [0u8; 4096];
    loop {
        if let Some(found) = header_end(raw) {
            return Ok(Ok(found));
        }
        if raw.len() >= MAX_HDRBYTES {
            return Ok(Err(ReadHttpResult::Reject(
                "431 Request Header Fields Too Large",
                "headers too large",
            )));
        }
        match stream.read(&mut chunk) {
            Ok(0) if raw.is_empty() => return Ok(Err(ReadHttpResult::Eof)),
            Ok(0) => {
                return Ok(Err(ReadHttpResult::Reject(
                    "400 Bad Request",
                    "malformed HTTP request",
                )));
            }
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
}

fn parse_headers(
    hdr_text: &str,
) -> Result<(String, String, Option<String>, usize), ReadHttpResult> {
    let mut lines = hdr_text.lines();
    let first_line = lines.next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_ascii_uppercase();
    let raw_path = parts.next().unwrap_or("/");
    let path_only = raw_path.split('?').next().unwrap_or("/").to_string();

    let mut content_length: usize = 0;
    let mut origin: Option<String> = None;
    for line in lines {
        if let Some((name, val)) = line.split_once(':') {
            let name_trim = name.trim();
            if name_trim.eq_ignore_ascii_case("content-length") {
                content_length = val.trim().parse::<usize>().map_err(|_| {
                    ReadHttpResult::Reject("400 Bad Request", "invalid content-length")
                })?;
            } else if name_trim.eq_ignore_ascii_case("origin") {
                origin = Some(val.trim().to_string());
            }
        }
    }
    if content_length > MAX_BODYBYTES {
        return Err(ReadHttpResult::Reject(
            "413 Payload Too Large",
            "request body exceeds 2 MiB limit",
        ));
    }
    Ok((method, path_only, origin, content_length))
}

fn read_body(
    stream: &mut TcpStream,
    initial: &[u8],
    content_length: usize,
) -> Result<Result<Vec<u8>, ReadHttpResult>, String> {
    let mut body = Vec::with_capacity(content_length);
    body.extend_from_slice(initial);
    let mut chunk = [0u8; 4096];
    while body.len() < content_length {
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Ok(Err(ReadHttpResult::Reject(
                    "400 Bad Request",
                    "unexpected EOF in body",
                )));
            }
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    body.truncate(content_length);
    Ok(Ok(body))
}

fn read_http(stream: &mut TcpStream) -> Result<ReadHttpResult, String> {
    let mut raw = Vec::with_capacity(4096);
    let (hdr_end, sep_len) = match read_head(stream, &mut raw)? {
        Ok(found) => found,
        Err(reject) => return Ok(reject),
    };
    let hdr_text = String::from_utf8_lossy(&raw[..hdr_end]);
    let (method, path_only, origin, content_length) = match parse_headers(&hdr_text) {
        Ok(parsed) => parsed,
        Err(reject) => return Ok(reject),
    };
    let body_start = hdr_end + sep_len;
    let initial = if raw.len() > body_start {
        &raw[body_start..]
    } else {
        &[]
    };
    let body = match read_body(stream, initial, content_length)? {
        Ok(data) => data,
        Err(reject) => return Ok(reject),
    };
    Ok(ReadHttpResult::Req(ParsedHttpRequest {
        method,
        path_only,
        origin,
        body,
    }))
}

fn allowed_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    let Some(host_port) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };
    host_port == "127.0.0.1"
        || host_port.starts_with("127.0.0.1:")
        || host_port == "localhost"
        || host_port.starts_with("localhost:")
}

fn parse_body(req: &ParsedHttpRequest) -> Result<Value, String> {
    if req.body.is_empty() {
        return Ok(Value::from(Map::new()));
    }
    let s = std::str::from_utf8(&req.body).map_err(|_| "body must be valid UTF-8".to_string())?;
    json::from_str::<Value>(s).map_err(|e| format!("invalid JSON body: {e}"))
}

fn exec_response(root: &Path, payload: &Value) -> String {
    match kernel_roundtrip(root, payload) {
        Ok((_, val)) => json::to_string(&val).unwrap_or_else(|_| "{\"ok\":false}".to_string()),
        Err(msg) => json::to_string(&json!({
            "ok": false,
            "stdout": "",
            "stderr": msg,
            "incomplete": false,
            "elapsed_ms": 0.0,
            "state": null,
            "mode": "local_native",
        }))
        .unwrap_or_else(|_| "{\"ok\":false}".to_string()),
    }
}

fn bad_request(stream: &mut TcpStream, msg: &str) -> Result<(), String> {
    let err = json::to_string(&json!({ "ok": false, "stderr": msg }))
        .unwrap_or_else(|_| "{\"ok\":false}".to_string());
    write_api(stream, "400 Bad Request", err.as_bytes())
}

fn api_exec(root: &Path, stream: &mut TcpStream, req: &ParsedHttpRequest) -> Result<(), String> {
    let payload = match parse_body(req) {
        Ok(v) => v,
        Err(msg) => return bad_request(stream, &msg),
    };
    let code = payload.get("code").and_then(|v| v.as_str()).unwrap_or("");
    let reset_ns = payload
        .get("resetNamespace")
        .or_else(|| payload.get("reset_ns"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let resp = exec_response(
        root,
        &json!({ "op": "exec", "code": code, "resetNamespace": reset_ns }),
    );
    write_api(stream, "200 OK", resp.as_bytes())
}

fn api_repl(root: &Path, stream: &mut TcpStream, req: &ParsedHttpRequest) -> Result<(), String> {
    let payload = match parse_body(req) {
        Ok(v) => v,
        Err(msg) => return bad_request(stream, &msg),
    };
    let code = payload
        .get("code")
        .or_else(|| payload.get("line"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let resp = exec_response(root, &json!({ "op": "repl", "code": code }));
    write_api(stream, "200 OK", resp.as_bytes())
}

fn api_complete(
    root: &Path,
    stream: &mut TcpStream,
    req: &ParsedHttpRequest,
) -> Result<(), String> {
    let payload = match parse_body(req) {
        Ok(v) => v,
        Err(msg) => {
            let err = json::to_string(&json!({ "ok": false, "matches": [], "error": msg }))
                .unwrap_or_else(|_| "{\"ok\":false,\"matches\":[]}".to_string());
            return write_api(stream, "400 Bad Request", err.as_bytes());
        }
    };
    let prefix = payload.get("prefix").and_then(|v| v.as_str()).unwrap_or("");
    let resp = match kernel_roundtrip(root, &json!({ "op": "complete", "prefix": prefix })) {
        Ok((_, val)) => {
            json::to_string(&val).unwrap_or_else(|_| "{\"ok\":true,\"matches\":[]}".to_string())
        }
        Err(_) => "{\"ok\":false,\"matches\":[]}".to_string(),
    };
    write_api(stream, "200 OK", resp.as_bytes())
}

fn kernel_api(root: &Path, stream: &mut TcpStream, req: &ParsedHttpRequest) -> Result<(), String> {
    if let Some(orig) = req.origin.as_deref()
        && !allowed_origin(orig)
    {
        return write_api(
            stream,
            "403 Forbidden",
            r#"{"ok":false,"error":"cross-origin access forbidden"}"#.as_bytes(),
        );
    }

    match (req.method.as_str(), req.path_only.as_str()) {
        ("GET", "/api/kernel/status") => {
            let body = kernel_status(root);
            write_api(stream, "200 OK", body.as_bytes())
        }
        ("POST", "/api/kernel/exec") => api_exec(root, stream, req),
        ("POST", "/api/kernel/repl") => api_repl(root, stream, req),
        ("POST", "/api/kernel/complete") => api_complete(root, stream, req),
        ("POST", "/api/kernel/interrupt") => {
            let force = parse_body(req)
                .ok()
                .and_then(|v| v.get("force").and_then(|f| f.as_bool()))
                .unwrap_or(false);
            let resp = kernel_interrupt(force);
            write_api(stream, "200 OK", resp.as_bytes())
        }
        ("POST", "/api/kernel/reset") => {
            let restart = parse_body(req)
                .ok()
                .and_then(|v| v.get("restart").and_then(|f| f.as_bool()))
                .unwrap_or(false);
            let resp = kernel_reset(root, restart);
            write_api(stream, "200 OK", resp.as_bytes())
        }
        (
            _,
            "/api/kernel/status"
            | "/api/kernel/exec"
            | "/api/kernel/repl"
            | "/api/kernel/complete"
            | "/api/kernel/interrupt"
            | "/api/kernel/reset",
        ) => write_api(
            stream,
            "405 Method Not Allowed",
            r#"{"ok":false,"error":"method not allowed"}"#.as_bytes(),
        ),
        _ => write_api(
            stream,
            "404 Not Found",
            r#"{"ok":false,"error":"unknown kernel endpoint"}"#.as_bytes(),
        ),
    }
}

fn mime_type(target: &Path) -> &'static str {
    match target.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "wasm" => "application/wasm",
        "zip" => "application/zip",
        "woff2" => "font/woff2",
        "png" => "image/png",
        _ => "application/octet-stream",
    }
}

fn handle_http(root: &Path, bundle_dir: &Path, stream: &mut TcpStream) -> Result<(), String> {
    let req = match read_http(stream)? {
        ReadHttpResult::Eof => return Ok(()),
        ReadHttpResult::Reject(status, msg) => {
            return write_http(stream, status, "text/plain; charset=utf-8", msg.as_bytes());
        }
        ReadHttpResult::Req(r) => r,
    };

    if req.method == "GET" && (req.path_only == "/api/env" || req.path_only == "/api/runs") {
        let body = env_json(root)?;
        return write_api(stream, "200 OK", body.as_bytes());
    }

    if req.path_only.starts_with("/api/kernel/") {
        return kernel_api(root, stream, &req);
    }

    let rel = if req.path_only == "/" {
        "index.html"
    } else {
        req.path_only.trim_start_matches('/')
    };
    let rel_path = Path::new(rel);
    if rel_path
        .components()
        .any(|c| matches!(c, Component::ParentDir | Component::RootDir))
    {
        return write_http(stream, "403 Forbidden", "text/plain", b"forbidden");
    }
    let target = bundle_dir.join(rel_path);
    if !target.is_file() {
        return write_http(stream, "404 Not Found", "text/plain", b"not found");
    }
    let bytes = fs::read(&target).map_err(|e| e.to_string())?;
    write_http(stream, "200 OK", mime_type(&target), &bytes)
}

fn write_headers(
    stream: &mut TcpStream,
    status: &str,
    ctype: &str,
    body: &[u8],
    no_store: bool,
) -> Result<(), String> {
    let cache_line = if no_store {
        "Cache-Control: no-store\r\n"
    } else {
        ""
    };
    let hdr = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {ctype}\r\n\
         Content-Length: {}\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\n\
         Cross-Origin-Embedder-Policy: require-corp\r\n\
         Cross-Origin-Resource-Policy: same-origin\r\n\
         X-Content-Type-Options: nosniff\r\n\
         {cache_line}\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(hdr.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.write_all(body).map_err(|e| e.to_string())
}

fn write_api(stream: &mut TcpStream, status: &str, body: &[u8]) -> Result<(), String> {
    write_headers(
        stream,
        status,
        "application/json; charset=utf-8",
        body,
        true,
    )
}

fn write_http(
    stream: &mut TcpStream,
    status: &str,
    ctype: &str,
    body: &[u8],
) -> Result<(), String> {
    write_headers(stream, status, ctype, body, false)
}
