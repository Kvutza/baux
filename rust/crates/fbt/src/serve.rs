//! Local OpenAI-compatible Metal 4 inference server for `pi` and `malvin`.
//!
//! Speaks the standard `openai-completions` wire protocol (`GET /health`,
//! `GET /v1/models`, `POST /v1/chat/completions` streaming SSE and JSON,
//! `POST /v1/completions`) backed directly by BAUX's resident Metal 4 `mhc4`
//! `Decoder` and `role_tool_channel_v4` turn framing.

#[path = "serve/http.rs"]
mod http;

pub use http::{format_chat, parse_turn};

use super::*;
use baux::artifact::json::{Map, Value, json};
use http::{assistant_msg, read_http, unix_now, write_empty, write_json, write_sse};
use metal::objc::rc::autoreleasepool;
use std::net::{TcpListener, TcpStream};
use std::path::Path;

const BOS_ID: u32 = 2;
const EOS_ID: u32 = 1;
const ENDTURN_ID: u32 = 13;

/// Raw completion output from one Metal 4 `mhc4` decoding pass.
#[derive(Clone, Debug)]
pub struct GenOutput {
    pub text: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub hit_stop: bool,
    pub wall_ms: f64,
    pub gpu_ms: f64,
}

/// Structured assistant turn decoded from `role_tool_channel_v4`.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedTurn {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Option<Value>,
    pub finish_reason: &'static str,
}

/// Full chat completion response including token usage and timing.
#[derive(Clone, Debug)]
pub struct ChatReply {
    pub turn: ParsedTurn,
    pub logprobs: Option<Value>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub wall_ms: f64,
    pub gpu_ms: f64,
}

enum PromptItem {
    Text(String),
    Tokens(Vec<u32>),
}

fn parse_stops(body: &Value) -> Vec<String> {
    match body.get("stop") {
        Some(v) if v.as_str().is_some() => {
            let s = v.as_str().unwrap_or("");
            if s.is_empty() {
                Vec::new()
            } else {
                vec![s.to_owned()]
            }
        }
        Some(v) => v
            .as_seq()
            .map(|seq| {
                seq.iter()
                    .filter_map(|x| x.as_str().filter(|s| !s.is_empty()).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default(),
        None => Vec::new(),
    }
}

fn apply_stops(text: &str, stops: &[String]) -> (String, bool) {
    let mut best: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            best = Some(best.map_or(pos, |cur| cur.min(pos)));
        }
    }
    match best {
        Some(pos) => (text[..pos].to_owned(), true),
        None => (text.to_owned(), false),
    }
}

fn parse_prompts(body: &Value) -> Result<Vec<PromptItem>, String> {
    let Some(val) = body.get("prompt") else {
        return Ok(vec![PromptItem::Text(String::new())]);
    };
    if let Some(s) = val.as_str() {
        return Ok(vec![PromptItem::Text(s.to_owned())]);
    }
    let Some(seq) = val.as_seq() else {
        return Ok(vec![PromptItem::Text(String::new())]);
    };
    if seq.is_empty() {
        return Ok(vec![PromptItem::Text(String::new())]);
    }
    if seq.iter().all(|v| v.as_u64().is_some()) {
        let ids: Vec<u32> = seq.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect();
        return Ok(vec![PromptItem::Tokens(ids)]);
    }
    let mut out = Vec::with_capacity(seq.len());
    for item in seq {
        if let Some(s) = item.as_str() {
            out.push(PromptItem::Text(s.to_owned()));
        } else if let Some(inner) = item.as_seq() {
            let ids: Vec<u32> = inner
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as u32)
                .collect();
            out.push(PromptItem::Tokens(ids));
        } else {
            return Err("unsupported prompt element in /v1/completions".into());
        }
    }
    Ok(out)
}

/// Resident Metal 4 `265.6M mhc4` inference server state.
pub struct ModelServer {
    runtime: std::sync::Arc<Runtime>,
    base: Buffer,
    layout: Mhc4Layout,
    decoder: decode::Decoder,
    tokenizer: crate::text::ByteDecoder,
    model_id: String,
}

impl ModelServer {
    /// Loads a canonical `baux.pisa-mhc4-rope.v1` `.safetensors` checkpoint and
    /// its matching `tokenizer.json` onto the Metal 4 GPU.
    pub fn load(
        checkpoint: &Path,
        tokenizer_path: &Path,
        model_id: String,
    ) -> Result<Self, String> {
        autoreleasepool(|| {
            let runtime = Runtime::shared()?;
            let arch = ResidualArchitecture::Mhc4;
            let weights = CandidateWeights::initialized(
                &runtime,
                0,
                crate::config::ModelInitialization::Mhc4,
                arch,
            )?;
            load_checkpoint(&weights, checkpoint)?;
            let base = runtime.buffer::<u16>(MHC_FULLPARAMS);
            {
                let cmd = runtime.queue.new_command_buffer();
                let blit = cmd.new_blit_command_encoder();
                let mut byte_off = 0u64;
                for (_, tensor, _) in weights.tensors() {
                    blit.copy_from_buffer(tensor, 0, &base, byte_off, tensor.length());
                    byte_off += tensor.length();
                }
                blit.end_encoding();
                complete(cmd)?;
            }
            let layout = Mhc4Layout::from_weights(&weights, 0);
            drop(weights);
            let visits = arch.layer_steps().len();
            let decoder = decode::Decoder::with_visits(&runtime, CONTEXT, false, visits)?;
            let tokenizer = crate::text::ByteDecoder::load(tokenizer_path)?;
            Ok(Self {
                runtime,
                base,
                layout,
                decoder,
                tokenizer,
                model_id,
            })
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Runs exact resident Metal 4 generation over token IDs.
    pub fn generate_tokens(
        &self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        temperature: f32,
        stop_token: Option<u32>,
        seed: u64,
    ) -> Result<GenOutput, String> {
        if prompt_tokens.is_empty() {
            return Err("prompt must contain at least one token".into());
        }
        autoreleasepool(|| {
            let max_prompt = (CONTEXT as usize).saturating_sub(1);
            let prompt: Vec<u32> = if prompt_tokens.len() > max_prompt {
                let keep_tail = max_prompt.saturating_sub(1);
                let mut trimmed = Vec::with_capacity(max_prompt);
                trimmed.push(prompt_tokens[0]);
                trimmed.extend_from_slice(&prompt_tokens[prompt_tokens.len() - keep_tail..]);
                trimmed
            } else {
                prompt_tokens.to_vec()
            };
            let room = (CONTEXT as usize + 1).saturating_sub(prompt.len()).max(1);
            let gen_len = (max_tokens.max(1) as usize).min(room) as u32;
            let task = crate::config::GenerationTask {
                prompt: prompt.clone(),
                expected: Vec::new(),
                decoys: Vec::new(),
            };
            let gcfg = crate::config::GenerationConfig {
                purpose: crate::config::GenerationPurpose::SystemsProbe,
                initialization: crate::config::ModelInitialization::Mhc4,
                feedback_transition: crate::config::FeedbackTransition::default(),
                max_tokens: gen_len,
                temperature: temperature.max(0.0),
                temperature_bounds: None,
                temperature_step: None,
                eos_token: stop_token,
                seed: Some(seed),
                checkpoint: None,
                qualification_manifest: None,
                save_checkpoint: None,
                save_final_checkpoint: false,
                record_tensor_updates: false,
                signal_gate: None,
                verify: crate::config::VerifyConfig::default(),
                draft: None,
                reward: crate::config::GenerationReward::SequenceKernel,
                corpus_prompt: Vec::new(),
                corpus_prompt_tokens: None,
                episode_dataset: None,
                tasks: Vec::new(),
            };
            let rollout = self.decoder.generate(
                &self.runtime,
                self.layout.view(&self.base),
                &task,
                &gcfg,
                seed,
            )?;
            let stop_pos = rollout
                .tokens
                .iter()
                .position(|&tok| tok == EOS_ID || tok == ENDTURN_ID || Some(tok) == stop_token);
            let hit_stop = stop_pos.is_some();
            let kept = match stop_pos {
                Some(idx) => &rollout.tokens[..idx],
                None => &rollout.tokens[..],
            };
            let bytes = self.tokenizer.decode_bytes(kept)?;
            let text = String::from_utf8_lossy(&bytes).into_owned();
            Ok(GenOutput {
                text,
                tokens: kept.to_vec(),
                prompt_tokens: prompt.len(),
                completion_tokens: kept.len(),
                hit_stop,
                wall_ms: rollout.wall_seconds * 1000.0,
                gpu_ms: rollout.gpu_seconds * 1000.0,
            })
        })
    }

    /// Completes a raw text prompt (useful for code completion / FIM checks).
    pub fn complete_text(
        &self,
        prompt: &str,
        max_tokens: u32,
        temperature: f32,
        seed: u64,
    ) -> Result<GenOutput, String> {
        let mut ids = vec![BOS_ID];
        ids.extend(self.tokenizer.encode(prompt)?);
        self.generate_tokens(&ids, max_tokens, temperature, Some(EOS_ID), seed)
    }

    fn tok_piece(&self, tok: u32) -> Result<String, String> {
        let bytes = self.tokenizer.decode_bytes(&[tok])?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn comp_logprobs(
        &self,
        tok_ids: &[u32],
        lps: &[Option<f32>],
        top_ids: &[Option<u32>],
        top_lps: &[Option<f32>],
        want_top: bool,
    ) -> Result<Value, String> {
        let mut tokens_v = Vec::with_capacity(tok_ids.len());
        let mut lp_v = Vec::with_capacity(tok_ids.len());
        let mut top_v = Vec::with_capacity(tok_ids.len());
        let mut off_v = Vec::with_capacity(tok_ids.len());
        let mut char_off = 0u64;
        for i in 0..tok_ids.len() {
            let piece = self.tok_piece(tok_ids[i])?;
            off_v.push(Value::from(char_off));
            char_off += piece.chars().count() as u64;
            tokens_v.push(Value::from(piece));
            lp_v.push(match lps[i] {
                Some(v) => Value::from(f64::from(v)),
                None => Value::null(),
            });
            if want_top {
                top_v.push(match (top_ids[i], top_lps[i]) {
                    (Some(tid), Some(tlp)) => {
                        let mut m = Map::new();
                        m.insert(self.tok_piece(tid)?, Value::from(f64::from(tlp)));
                        Value::from(m)
                    }
                    _ => Value::null(),
                });
            }
        }
        let mut obj = Map::new();
        obj.insert("tokens", Value::from(tokens_v));
        obj.insert("token_logprobs", Value::from(lp_v));
        obj.insert("text_offset", Value::from(off_v));
        if want_top {
            obj.insert("top_logprobs", Value::from(top_v));
        }
        Ok(Value::from(obj))
    }

    fn chat_logprobs(
        &self,
        tok_ids: &[u32],
        lps: &[f32],
        top_ids: &[u32],
        top_lps: &[f32],
    ) -> Result<Value, String> {
        let mut items = Vec::with_capacity(tok_ids.len());
        for i in 0..tok_ids.len() {
            let piece = self.tok_piece(tok_ids[i])?;
            let top_piece = self.tok_piece(top_ids[i])?;
            items.push(json!({
                "token": piece,
                "logprob": f64::from(lps[i]),
                "top_logprobs": [{
                    "token": top_piece,
                    "logprob": f64::from(top_lps[i])
                }]
            }));
        }
        Ok(json!({ "content": Value::from(items) }))
    }

    /// Scores exact per-token conditional log-probabilities over `tokens`
    /// (`log p(tokens[i] | tokens[0..i])`) using resident Metal 4 weights.
    pub fn score_seq(&self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>), String> {
        autoreleasepool(|| {
            let s =
                self.decoder
                    .score_tokens(&self.runtime, self.layout.view(&self.base), tokens)?;
            Ok((s.logprobs, s.top_ids, s.top_logprobs))
        })
    }

    /// Formats an OpenAI chat-completions request into `role_tool_channel_v4`,
    /// runs Metal 4 decoding, and parses `<|reasoning|>`, `<|content|>`, and
    /// `<|toolcalls|>` back into OpenAI fields.
    pub fn chat_reply(&self, req: &Value, default_seed: u64) -> Result<ChatReply, String> {
        let messages = req["messages"]
            .as_seq()
            .ok_or("request requires a messages array")?;
        let tools = req.get("tools").and_then(|v| v.as_seq()).map(|s| &***s);
        let prompt_str = format_chat(messages, tools)?;
        let mut ids = vec![BOS_ID];
        ids.extend(self.tokenizer.encode(&prompt_str)?);
        let max_tokens = req
            .get("max_completion_tokens")
            .or_else(|| req.get("max_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(512)
            .clamp(1, CONTEXT as u64 - 1) as u32;
        let temperature = req
            .get("temperature")
            .and_then(|v| v.as_f64())
            .map_or(0.2f32, |v| (v as f32).max(0.0));
        let seed = req
            .get("seed")
            .and_then(|v| v.as_u64())
            .unwrap_or(default_seed);
        let stops = parse_stops(req);
        let want_lp = req
            .get("logprobs")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let out = self.generate_tokens(&ids, max_tokens, temperature, Some(ENDTURN_ID), seed)?;
        let (cut_text, hit_user_stop) = apply_stops(&out.text, &stops);
        let logprobs = if want_lp && !out.tokens.is_empty() {
            let mut full = ids.clone();
            full.extend_from_slice(&out.tokens);
            let keep_len = full.len().min(CONTEXT as usize + 1);
            let full_trim = &full[full.len() - keep_len..];
            let (lps, tids, tlps) = self.score_seq(full_trim)?;
            let gen_n = out.tokens.len().min(lps.len());
            let off = lps.len() - gen_n;
            Some(self.chat_logprobs(
                &out.tokens[..gen_n],
                &lps[off..],
                &tids[off..],
                &tlps[off..],
            )?)
        } else {
            None
        };
        let turn = parse_turn(&cut_text, out.hit_stop || hit_user_stop);
        Ok(ChatReply {
            turn,
            logprobs,
            prompt_tokens: out.prompt_tokens,
            completion_tokens: out.completion_tokens,
            wall_ms: out.wall_ms,
            gpu_ms: out.gpu_ms,
        })
    }

    /// Starts the local OpenAI-compatible HTTP/1.1 server on `host:port`.
    pub fn listen(&self, host: &str, port: u16) -> Result<(), String> {
        let addr = format!("{host}:{port}");
        let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
        let bound = listener
            .local_addr()
            .map_err(|e| format!("local_addr: {e}"))?;
        eprintln!(
            "baux-serve listening on http://{bound}/v1 (model={}, context={CONTEXT}, backend=metal4-mhc4)",
            self.model_id
        );
        self.serve_listener(&listener, None)
    }

    /// Serves requests from an already-bound listener (up to `max_requests`
    /// when set, enabling deterministic loopback integration tests).
    pub fn serve_listener(
        &self,
        listener: &TcpListener,
        max_requests: Option<usize>,
    ) -> Result<(), String> {
        let mut served = 0usize;
        for stream in listener.incoming() {
            let mut stream = stream.map_err(|e| format!("accept: {e}"))?;
            let seed = 0xba0c_5e00u64 ^ (served as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            if let Err(err) = self.handle_conn(&mut stream, seed) {
                let _ = write_json(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &json!({"error":{"message":err,"type":"server_error"}}),
                );
            }
            served += 1;
            if max_requests.is_some_and(|limit| served >= limit) {
                break;
            }
        }
        Ok(())
    }

    fn handle_conn(&self, stream: &mut TcpStream, seed: u64) -> Result<(), String> {
        let Some(req) = read_http(stream)? else {
            return Ok(());
        };
        if req.method == "OPTIONS" {
            return write_empty(stream, 204, "No Content");
        }
        let path = req.path.split('?').next().unwrap_or(&req.path);
        match (req.method.as_str(), path) {
            ("GET", "/health") => write_json(
                stream,
                200,
                "OK",
                &json!({"status":"ok","model":self.model_id,"context":CONTEXT}),
            ),
            ("GET", "/v1/models") => write_json(
                stream,
                200,
                "OK",
                &json!({
                    "object": "list",
                    "data": [{
                        "id": self.model_id,
                        "object": "model",
                        "created": unix_now(),
                        "owned_by": "baux"
                    }]
                }),
            ),
            ("POST", "/v1/chat/completions") => self.handle_chat(stream, &req.body, seed),
            ("POST", "/v1/completions") => self.handle_complete(stream, &req.body, seed),
            _ => write_json(
                stream,
                404,
                "Not Found",
                &json!({"error":{"message":format!("unknown route {} {}", req.method, path),"type":"not_found"}}),
            ),
        }
    }

    fn handle_chat(&self, stream: &mut TcpStream, raw: &str, seed: u64) -> Result<(), String> {
        let body: Value = match baux::artifact::json::from_str(raw) {
            Ok(v) => v,
            Err(e) => {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({"error":{"message":format!("invalid JSON: {e}"),"type":"invalid_request_error"}}),
                );
            }
        };
        let streaming = body
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let reply = self.chat_reply(&body, seed)?;
        let id = format!("chatcmpl-baux-{seed:016x}");
        let created = unix_now();
        if streaming {
            return write_sse(stream, &id, created, &self.model_id, &reply);
        }
        let msg = assistant_msg(&reply.turn);
        let mut choice = Map::new();
        choice.insert("index", Value::from(0u64));
        choice.insert("message", msg);
        choice.insert("finish_reason", Value::from(reply.turn.finish_reason));
        if let Some(lp) = reply.logprobs {
            choice.insert("logprobs", lp);
        }
        write_json(
            stream,
            200,
            "OK",
            &json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": self.model_id,
                "choices": [Value::from(choice)],
                "usage": {
                    "prompt_tokens": reply.prompt_tokens,
                    "completion_tokens": reply.completion_tokens,
                    "total_tokens": reply.prompt_tokens + reply.completion_tokens
                }
            }),
        )
    }

    fn run_choice(
        &self,
        item: &PromptItem,
        index: usize,
        max_tokens: u32,
        temperature: f32,
        echo: bool,
        want_lp: bool,
        stops: &[String],
        seed: u64,
    ) -> Result<(Value, usize, usize), String> {
        let (raw_ids, prompt_text, has_bos) = match item {
            PromptItem::Text(s) => (self.tokenizer.encode(s)?, s.clone(), false),
            PromptItem::Tokens(ids) => {
                let bytes = self.tokenizer.decode_bytes(ids)?;
                let has_bos = ids.first().copied() == Some(BOS_ID);
                (
                    ids.clone(),
                    String::from_utf8_lossy(&bytes).into_owned(),
                    has_bos,
                )
            }
        };
        let mut model_in = Vec::with_capacity(raw_ids.len() + 1);
        if !has_bos {
            model_in.push(BOS_ID);
        }
        model_in.extend_from_slice(&raw_ids);
        let max_ctx = CONTEXT as usize + 1;
        if model_in.len() > max_ctx {
            let keep = max_ctx - 1;
            let mut trimmed = Vec::with_capacity(max_ctx);
            trimmed.push(BOS_ID);
            trimmed.extend_from_slice(&model_in[model_in.len() - keep..]);
            model_in = trimmed;
        }
        let prepended_bos = !has_bos;
        let prompt_toks = raw_ids.len();

        if max_tokens == 0 {
            let lp_val = if want_lp {
                if model_in.len() < 2 {
                    Some(self.comp_logprobs(&[], &[], &[], &[], true)?)
                } else {
                    let (lps, tids, tlps) = self.score_seq(&model_in)?;
                    if prepended_bos {
                        let shown = &model_in[1..];
                        let opt_lp: Vec<Option<f32>> = lps.into_iter().map(Some).collect();
                        let opt_tid: Vec<Option<u32>> = tids.into_iter().map(Some).collect();
                        let opt_tlp: Vec<Option<f32>> = tlps.into_iter().map(Some).collect();
                        Some(self.comp_logprobs(shown, &opt_lp, &opt_tid, &opt_tlp, true)?)
                    } else {
                        let mut opt_lp = Vec::with_capacity(model_in.len());
                        let mut opt_tid = Vec::with_capacity(model_in.len());
                        let mut opt_tlp = Vec::with_capacity(model_in.len());
                        opt_lp.push(None);
                        opt_tid.push(None);
                        opt_tlp.push(None);
                        opt_lp.extend(lps.into_iter().map(Some));
                        opt_tid.extend(tids.into_iter().map(Some));
                        opt_tlp.extend(tlps.into_iter().map(Some));
                        Some(self.comp_logprobs(&model_in, &opt_lp, &opt_tid, &opt_tlp, true)?)
                    }
                }
            } else {
                None
            };
            let mut c = Map::new();
            c.insert("index", Value::from(index as u64));
            c.insert(
                "text",
                Value::from(if echo { prompt_text } else { String::new() }),
            );
            c.insert("finish_reason", Value::from("length"));
            if let Some(lp) = lp_val {
                c.insert("logprobs", lp);
            }
            return Ok((Value::from(c), prompt_toks, 0));
        }

        let out = self.generate_tokens(&model_in, max_tokens, temperature, Some(EOS_ID), seed)?;
        let (gen_text, hit_user_stop) = apply_stops(&out.text, stops);
        let finish = if out.hit_stop || hit_user_stop {
            "stop"
        } else {
            "length"
        };
        let full_text = if echo {
            format!("{prompt_text}{gen_text}")
        } else {
            gen_text
        };
        let lp_val = if want_lp {
            let mut seq = model_in.clone();
            seq.extend_from_slice(&out.tokens);
            let keep = seq.len().min(max_ctx);
            let seq_trim = &seq[seq.len() - keep..];
            let (lps, tids, tlps) = self.score_seq(seq_trim)?;
            if echo {
                let start = if prepended_bos { 1 } else { 0 };
                let shown = &seq_trim[start..];
                let mut opt_lp = Vec::with_capacity(shown.len());
                let mut opt_tid = Vec::with_capacity(shown.len());
                let mut opt_tlp = Vec::with_capacity(shown.len());
                if !prepended_bos {
                    opt_lp.push(None);
                    opt_tid.push(None);
                    opt_tlp.push(None);
                }
                opt_lp.extend(lps.into_iter().map(Some));
                opt_tid.extend(tids.into_iter().map(Some));
                opt_tlp.extend(tlps.into_iter().map(Some));
                Some(self.comp_logprobs(shown, &opt_lp, &opt_tid, &opt_tlp, true)?)
            } else {
                let gen_n = out.tokens.len().min(lps.len());
                let off = lps.len() - gen_n;
                let opt_lp: Vec<Option<f32>> = lps[off..].iter().copied().map(Some).collect();
                let opt_tid: Vec<Option<u32>> = tids[off..].iter().copied().map(Some).collect();
                let opt_tlp: Vec<Option<f32>> = tlps[off..].iter().copied().map(Some).collect();
                Some(self.comp_logprobs(&out.tokens[..gen_n], &opt_lp, &opt_tid, &opt_tlp, true)?)
            }
        } else {
            None
        };
        let mut c = Map::new();
        c.insert("index", Value::from(index as u64));
        c.insert("text", Value::from(full_text));
        c.insert("finish_reason", Value::from(finish));
        if let Some(lp) = lp_val {
            c.insert("logprobs", lp);
        }
        Ok((Value::from(c), prompt_toks, out.completion_tokens))
    }

    fn handle_complete(&self, stream: &mut TcpStream, raw: &str, seed: u64) -> Result<(), String> {
        let body: Value = match baux::artifact::json::from_str(raw) {
            Ok(v) => v,
            Err(e) => {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({"error":{"message":format!("invalid JSON: {e}"),"type":"invalid_request_error"}}),
                );
            }
        };
        let prompts = parse_prompts(&body)?;
        let max_tokens = body
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(256)
            .min(CONTEXT as u64 - 1) as u32;
        let temperature = body
            .get("temperature")
            .and_then(|v| v.as_f64())
            .map_or(0.2f32, |v| (v as f32).max(0.0));
        let echo = body.get("echo").and_then(|v| v.as_bool()).unwrap_or(false);
        let want_lp = body
            .get("logprobs")
            .is_some_and(|v| v.as_u64().is_some_and(|n| n > 0) || v.as_bool().unwrap_or(false));
        let stops = parse_stops(&body);
        let req_seed = body.get("seed").and_then(|v| v.as_u64()).unwrap_or(seed);
        let mut choices = Vec::with_capacity(prompts.len());
        let mut total_p = 0usize;
        let mut total_c = 0usize;
        for (i, item) in prompts.iter().enumerate() {
            let (c, pt, ct) = self.run_choice(
                item,
                i,
                max_tokens,
                temperature,
                echo,
                want_lp,
                &stops,
                req_seed.wrapping_add(i as u64),
            )?;
            choices.push(c);
            total_p += pt;
            total_c += ct;
        }
        write_json(
            stream,
            200,
            "OK",
            &json!({
                "id": format!("cmpl-baux-{req_seed:016x}"),
                "object": "text_completion",
                "created": unix_now(),
                "model": self.model_id,
                "choices": Value::from(choices),
                "usage": {
                    "prompt_tokens": total_p,
                    "completion_tokens": total_c,
                    "total_tokens": total_p + total_c
                }
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn chat_prompt() {
        let msgs = vec![
            json!({"role":"system","content":"You are a coding agent."}),
            json!({"role":"user","content":"List Cargo.toml."}),
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "bash", "parameters": {"type": "object"}}
        })];
        let p = format_chat(&msgs, Some(&tools)).unwrap();
        assert!(p.starts_with("<|episode|><|repository|>\ntools=["));
        assert!(p.contains("<|turn|><|system|>\n<|content|>You are a coding agent.<|endturn|>\n"));
        assert!(p.contains("<|turn|><|user|>\n<|content|>List Cargo.toml.<|endturn|>\n"));
        assert!(p.ends_with("<|turn|><|assistant|>\n"));
    }

    #[test]
    fn turn_parse() {
        let raw = "<|reasoning|>Inspect Cargo.toml first.<|content|>Running bash.\n<|toolcalls|>[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\"}}]<|endturn|>";
        let parsed = parse_turn(raw, true);
        assert_eq!(
            parsed.reasoning.as_deref(),
            Some("Inspect Cargo.toml first.")
        );
        assert_eq!(parsed.content, "Running bash.\n");
        assert_eq!(parsed.finish_reason, "tool_calls");
        let calls = parsed.tool_calls.unwrap();
        assert_eq!(calls[0]["function"]["name"].as_str(), Some("bash"));

        let bad = "<|content|>Plain answer<|toolcalls|>not-valid-json<|endturn|>";
        let fallback = parse_turn(bad, true);
        assert!(fallback.tool_calls.is_none());
        assert_eq!(fallback.finish_reason, "stop");
        assert!(fallback.content.contains("Plain answer"));
    }

    #[test]
    fn http_loop() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n9\r\n{\"a\":123}\r\n0\r\n\r\n";
            s.write_all(req.as_bytes()).unwrap();
            s.flush().unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        });
        let (mut srv, _) = listener.accept().unwrap();
        let parsed = read_http(&mut srv).unwrap().unwrap();
        assert_eq!(parsed.method, "POST");
        assert_eq!(parsed.path, "/v1/chat/completions");
        assert_eq!(parsed.body, "{\"a\":123}");
        let reply = ChatReply {
            turn: ParsedTurn {
                reasoning: Some("plan".into()),
                content: "ok".into(),
                tool_calls: None,
                finish_reason: "stop",
            },
            logprobs: None,
            prompt_tokens: 10,
            completion_tokens: 2,
            wall_ms: 1.0,
            gpu_ms: 0.5,
        };
        write_sse(&mut srv, "chatcmpl-test", 1, "baux-boep-mhc4", &reply).unwrap();
        drop(srv);
        let resp = client.join().unwrap();
        assert!(resp.contains("text/event-stream"));
        assert!(resp.contains("\"reasoning_content\":\"plan\""));
        assert!(resp.contains("\"content\":\"ok\""));
        assert!(resp.contains("data: [DONE]"));
    }

    #[test]
    fn stop_prompt() {
        let v = json!({"stop": ["\n\n", "Q:"], "prompt": ["hello", "world"]});
        let stops = parse_stops(&v);
        assert_eq!(stops, vec!["\n\n", "Q:"]);
        let (cut, hit) = apply_stops("answer is 42\n\nQ: next", &stops);
        assert!(hit);
        assert_eq!(cut, "answer is 42");
        let (keep, miss) = apply_stops("answer is 42", &stops);
        assert!(!miss);
        assert_eq!(keep, "answer is 42");
        let prompts = parse_prompts(&v).unwrap();
        assert_eq!(prompts.len(), 2);
        let tok_req = json!({"prompt": [2u64, 10u64, 20u64]});
        let tok_p = parse_prompts(&tok_req).unwrap();
        assert_eq!(tok_p.len(), 1);
    }

    #[test]
    #[ignore = "End-to-end Metal 4 generation & OpenAI HTTP server audit on trained BO-EP coding-agent checkpoint"]
    fn serve_eval() -> Result<(), String> {
        let ckpt = Path::new(".cache/baux/checkpoints/boep-coding-agent-final.safetensors");
        let tok = super::bayes_op::corpus_dir("agent_v1_swe_traces_1m")?.join("tokenizer.json");
        let server = ModelServer::load(ckpt, &tok, "baux-boep-mhc4".into())?;

        let prompts = [
            "pub fn binary_search(slice: &[i32], target: i32) -> Option<usize> {\n",
            "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
        ];
        for (i, p) in prompts.iter().enumerate() {
            let out = server.complete_text(p, 96, 0.0, 42 + i as u64)?;
            println!(
                "=== CODE PROBE {i} ({} tok, {:.1} ms, {:.1} tok/s) ===\n{}{}\n",
                out.completion_tokens,
                out.wall_ms,
                out.completion_tokens as f64 / (out.wall_ms * 1.0e-3).max(1.0e-6),
                p,
                out.text
            );
        }

        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let client = std::thread::spawn(move || -> Result<(String, String, String), String> {
            let send = |raw: &str| -> Result<String, String> {
                let mut s = TcpStream::connect(addr).map_err(|e| e.to_string())?;
                s.write_all(raw.as_bytes()).map_err(|e| e.to_string())?;
                s.flush().map_err(|e| e.to_string())?;
                let mut resp = String::new();
                s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
                Ok(resp)
            };
            let r_models = send("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
            let chat_body = baux::artifact::json::to_string(&json!({
                "model": "baux-boep-mhc4",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant that can interact with a computer shell to solve programming tasks."},
                    {"role": "user", "content": "Inspect the files in /testbed using bash."}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Execute a bash command",
                        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
                    }
                }],
                "max_tokens": 96,
                "temperature": 0.0,
                "stream": false
            }))
            .map_err(|e| e.to_string())?;
            let r_json = send(&format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                chat_body.len(),
                chat_body
            ))?;
            let sse_body = baux::artifact::json::to_string(&json!({
                "model": "baux-boep-mhc4",
                "messages": [{"role": "user", "content": "Write a Rust function to sum a slice of u64."}],
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": true
            }))
            .map_err(|e| e.to_string())?;
            let r_sse = send(&format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                sse_body.len(),
                sse_body
            ))?;
            Ok((r_models, r_json, r_sse))
        });
        server.serve_listener(&listener, Some(3))?;
        let (r_models, r_json, r_sse) = client.join().map_err(|_| "client panic".to_owned())??;
        println!("=== /v1/models ===\n{r_models}");
        println!("=== /v1/chat/completions (JSON) ===\n{r_json}");
        println!("=== /v1/chat/completions (SSE) ===\n{r_sse}");
        assert!(r_models.contains("200 OK") && r_models.contains("baux-boep-mhc4"));
        assert!(r_json.contains("200 OK") && r_json.contains("\"chat.completion\""));
        assert!(r_sse.contains("200 OK") && r_sse.contains("data: [DONE]"));
        Ok(())
    }
}
