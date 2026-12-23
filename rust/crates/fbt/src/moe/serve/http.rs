//! HTTP/1.1 wire framing and `role_tool_channel_v4` chat formatting/parsing.

use super::{ChatReply, ParsedTurn};
use baux::artifact::json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{SystemTime, UNIX_EPOCH};

/// Formats OpenAI `messages` and optional `tools` into BAUX's exact
/// `role_tool_channel_v4` serialization (`rust/crates/corpus/src/traces.rs`).
pub fn format_chat(messages: &[Value], tools: Option<&[Value]>) -> Result<String, String> {
    let mut text = String::from("<|episode|><|repository|>\n");
    if let Some(tools) = tools
        && !tools.is_empty()
    {
        let encoded_tools: Vec<String> = tools
            .iter()
            .map(|t| baux::artifact::json::to_string(t).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        text.push_str("tools=");
        text.push_str(
            &baux::artifact::json::to_string(&Value::from(encoded_tools))
                .map_err(|e| e.to_string())?,
        );
        text.push('\n');
    }
    for msg in messages {
        let role = msg["role"].as_str().unwrap_or("user");
        let role_tok = match role {
            "system" | "developer" => "<|system|>",
            "user" => "<|user|>",
            "assistant" => "<|assistant|>",
            "tool" => "<|tool|>",
            other => return Err(format!("unsupported message role {other:?}")),
        };
        text.push_str("<|turn|>");
        text.push_str(role_tok);
        if let Some(name) = msg.get("name").and_then(|v| v.as_str()) {
            let q =
                baux::artifact::json::to_string(&Value::from(name)).map_err(|e| e.to_string())?;
            text.push_str(&format!(" name={q}"));
        }
        if let Some(call_id) = msg.get("tool_call_id").and_then(|v| v.as_str()) {
            let q = baux::artifact::json::to_string(&Value::from(call_id))
                .map_err(|e| e.to_string())?;
            text.push_str(&format!(" call={q}"));
        }
        text.push('\n');
        if let Some(reasoning) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
            text.push_str("<|reasoning|>");
            text.push_str(reasoning);
        }
        if let Some(content) = extract_text(msg.get("content")) {
            text.push_str("<|content|>");
            text.push_str(&content);
        }
        if let Some(calls) = msg.get("tool_calls").and_then(|v| v.as_seq())
            && !calls.is_empty()
        {
            text.push_str("<|toolcalls|>");
            text.push_str(
                &baux::artifact::json::to_string(&msg["tool_calls"]).map_err(|e| e.to_string())?,
            );
        }
        text.push_str("<|endturn|>\n");
    }
    text.push_str("<|turn|><|assistant|>\n");
    Ok(text)
}

fn extract_text(val: Option<&Value>) -> Option<String> {
    let val = val?;
    if let Some(s) = val.as_str() {
        return Some(s.to_owned());
    }
    let parts = val.as_seq()?;
    let mut out = String::new();
    for part in parts {
        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
            out.push_str(t);
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Parses an assistant turn generated in `role_tool_channel_v4` into OpenAI
/// `reasoning_content`, `content`, `tool_calls`, and `finish_reason`.
pub fn parse_turn(raw: &str, hit_stop: bool) -> ParsedTurn {
    let trimmed = raw
        .split("<|endturn|>")
        .next()
        .unwrap_or(raw)
        .split("<eos>")
        .next()
        .unwrap_or(raw);
    let (head, raw_tools) = match trimmed.split_once("<|toolcalls|>") {
        Some((h, t)) => (h, Some(t.trim())),
        None => (trimmed, None),
    };
    let (reasoning, mut content) = if let Some(after_r) = head.strip_prefix("<|reasoning|>") {
        match after_r.split_once("<|content|>") {
            Some((r, c)) => (
                (!r.trim().is_empty()).then(|| r.trim().to_owned()),
                c.to_owned(),
            ),
            None => (
                (!after_r.trim().is_empty()).then(|| after_r.trim().to_owned()),
                String::new(),
            ),
        }
    } else if let Some((_, c)) = head.split_once("<|content|>") {
        (None, c.to_owned())
    } else {
        (None, head.to_owned())
    };
    let mut tool_calls = None;
    if let Some(t_str) = raw_tools {
        if let Ok(parsed) = baux::artifact::json::from_str::<Value>(t_str)
            && parsed.as_seq().is_some_and(|s| !s.is_empty())
        {
            tool_calls = Some(parsed);
        } else if !t_str.is_empty() {
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(t_str);
        }
    }
    let finish_reason = if tool_calls.is_some() {
        "tool_calls"
    } else if hit_stop {
        "stop"
    } else {
        "length"
    };
    ParsedTurn {
        reasoning,
        content,
        tool_calls,
        finish_reason,
    }
}

pub(super) fn assistant_msg(turn: &ParsedTurn) -> Value {
    let mut map = baux::artifact::json::Map::new();
    map.insert("role", Value::from("assistant"));
    map.insert("content", Value::from(turn.content.as_str()));
    if let Some(ref r) = turn.reasoning {
        map.insert("reasoning_content", Value::from(r.as_str()));
    }
    if let Some(ref tc) = turn.tool_calls {
        map.insert("tool_calls", tc.clone());
    }
    Value::from(map)
}

pub(super) struct HttpReq {
    pub(super) method: String,
    pub(super) path: String,
    pub(super) body: String,
}

pub(super) fn read_http(stream: &mut TcpStream) -> Result<Option<HttpReq>, String> {
    let mut reader = BufReader::new(stream);
    let mut first = String::new();
    let n = reader
        .read_line(&mut first)
        .map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let path = parts.next().unwrap_or("/").to_owned();
    let mut content_len = 0usize;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {e}"))?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_len = vl.parse::<usize>().unwrap_or(0);
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        }
    }
    let body = if chunked {
        read_chunked(&mut reader)?
    } else if content_len > 0 {
        let mut buf = vec![0u8; content_len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("read body: {e}"))?;
        String::from_utf8_lossy(&buf).into_owned()
    } else {
        String::new()
    };
    Ok(Some(HttpReq { method, path, body }))
}

fn read_chunked<R: BufRead>(reader: &mut R) -> Result<String, String> {
    let mut out = Vec::new();
    loop {
        let mut sz_line = String::new();
        reader
            .read_line(&mut sz_line)
            .map_err(|e| format!("chunk size: {e}"))?;
        let hex = sz_line.trim().split(';').next().unwrap_or("0");
        let sz = usize::from_str_radix(hex, 16).map_err(|e| format!("invalid chunk len: {e}"))?;
        if sz == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        let mut chunk = vec![0u8; sz];
        reader
            .read_exact(&mut chunk)
            .map_err(|e| format!("chunk data: {e}"))?;
        out.extend_from_slice(&chunk);
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

pub(super) fn write_empty(stream: &mut TcpStream, code: u16, reason: &str) -> Result<(), String> {
    let resp = format!(
        "HTTP/1.1 {code} {reason}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(resp.as_bytes())
        .map_err(|e| format!("write response: {e}"))
}

pub(super) fn write_json(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    body: &Value,
) -> Result<(), String> {
    let payload = baux::artifact::json::to_string(body).map_err(|e| e.to_string())?;
    let header = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|()| stream.write_all(payload.as_bytes()))
        .and_then(|()| stream.flush())
        .map_err(|e| format!("write json: {e}"))
}

pub(super) fn write_sse(
    stream: &mut TcpStream,
    id: &str,
    created: u64,
    model: &str,
    reply: &ChatReply,
) -> Result<(), String> {
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    stream
        .write_all(header.as_bytes())
        .map_err(|e| format!("write sse header: {e}"))?;
    let emit = |s: &mut TcpStream, chunk: &Value| -> Result<(), String> {
        let data = baux::artifact::json::to_string(chunk).map_err(|e| e.to_string())?;
        s.write_all(format!("data: {data}\n\n").as_bytes())
            .map_err(|e| format!("write sse chunk: {e}"))
    };
    emit(
        stream,
        &json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
        }),
    )?;
    if let Some(ref r) = reply.turn.reasoning {
        emit(
            stream,
            &json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": null}]
            }),
        )?;
    }
    if !reply.turn.content.is_empty() {
        emit(
            stream,
            &json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": reply.turn.content}, "finish_reason": null}]
            }),
        )?;
    }
    if let Some(calls) = reply.turn.tool_calls.as_ref().and_then(|v| v.as_seq()) {
        let indexed: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut m = baux::artifact::json::Map::new();
                m.insert("index", Value::from(i as u64));
                if let Some(obj) = c.as_map() {
                    for (k, v) in obj {
                        if let Some(ks) = k.as_str() {
                            m.insert(ks, v.clone());
                        }
                    }
                }
                Value::from(m)
            })
            .collect();
        emit(
            stream,
            &json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"tool_calls": Value::from(indexed)}, "finish_reason": null}]
            }),
        )?;
    }
    emit(
        stream,
        &json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": reply.turn.finish_reason}],
            "usage": {
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
                "total_tokens": reply.prompt_tokens + reply.completion_tokens
            }
        }),
    )?;
    stream
        .write_all(b"data: [DONE]\n\n")
        .and_then(|()| stream.flush())
        .map_err(|e| format!("write sse done: {e}"))
}

pub(super) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
