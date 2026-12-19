//! Text completion, stop-sequence trimming, and logprob formatting for
//! `ModelServer`.

use super::http::{unix_now, write_json};
use super::{BOS_ID, CONTEXT, EOS_ID, ModelServer};
use baux::artifact::json::{Map, Value, json};
use std::net::TcpStream;

pub(super) enum PromptItem {
    Text(String),
    Tokens(Vec<u32>),
}

struct PreparedPrompt {
    model_in: Vec<u32>,
    prompt_text: String,
    prepended_bos: bool,
    prompt_toks: usize,
}

pub(super) fn parse_stops(body: &Value) -> Vec<String> {
    let Some(v) = body.get("stop") else {
        return Vec::new();
    };
    if let Some(s) = v.as_str() {
        return if s.is_empty() {
            Vec::new()
        } else {
            vec![s.to_owned()]
        };
    }
    let Some(seq) = v.as_seq() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for x in seq {
        if let Some(s) = x.as_str()
            && !s.is_empty()
        {
            out.push(s.to_owned());
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StopHit {
    Continue,
    Hit,
}

pub(super) fn apply_stops(text: &str, stops: &[String]) -> (String, StopHit) {
    let mut best: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            best = Some(best.map_or(pos, |cur| cur.min(pos)));
        }
    }
    match best {
        Some(pos) => (text[..pos].to_owned(), StopHit::Hit),
        None => (text.to_owned(), StopHit::Continue),
    }
}

pub(super) fn parse_prompts(body: &Value) -> Result<Vec<PromptItem>, String> {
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

fn choice_json(index: usize, text: String, finish: &str, lp_val: Option<Value>) -> Value {
    let mut c = Map::new();
    c.insert("index", Value::from(index as u64));
    c.insert("text", Value::from(text));
    c.insert("finish_reason", Value::from(finish));
    if let Some(lp) = lp_val {
        c.insert("logprobs", lp);
    }
    Value::from(c)
}

impl ModelServer {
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

    pub(super) fn chat_logprobs(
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

    fn format_scores(
        &self,
        shown: &[u32],
        lps: &[f32],
        tids: &[u32],
        tlps: &[f32],
        lead_none: bool,
    ) -> Result<Value, String> {
        let cap = lps.len() + usize::from(lead_none);
        let mut opt_lp = Vec::with_capacity(cap);
        let mut opt_tid = Vec::with_capacity(cap);
        let mut opt_tlp = Vec::with_capacity(cap);
        if lead_none {
            opt_lp.push(None);
            opt_tid.push(None);
            opt_tlp.push(None);
        }
        opt_lp.extend(lps.iter().copied().map(Some));
        opt_tid.extend(tids.iter().copied().map(Some));
        opt_tlp.extend(tlps.iter().copied().map(Some));
        self.comp_logprobs(shown, &opt_lp, &opt_tid, &opt_tlp, true)
    }

    fn prepare_prompt(&self, item: &PromptItem) -> Result<PreparedPrompt, String> {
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
        Ok(PreparedPrompt {
            model_in,
            prompt_text,
            prepended_bos: !has_bos,
            prompt_toks: raw_ids.len(),
        })
    }

    fn score_prompt(&self, prep: &PreparedPrompt) -> Result<Value, String> {
        if prep.model_in.len() < 2 {
            return self.comp_logprobs(&[], &[], &[], &[], true);
        }
        let (lps, tids, tlps) = self.score_seq(&prep.model_in)?;
        let start = usize::from(prep.prepended_bos);
        self.format_scores(
            &prep.model_in[start..],
            &lps,
            &tids,
            &tlps,
            !prep.prepended_bos,
        )
    }

    fn score_gen(
        &self,
        prep: &PreparedPrompt,
        tokens: &[u32],
        echo: bool,
    ) -> Result<Value, String> {
        let max_ctx = CONTEXT as usize + 1;
        let mut seq = prep.model_in.clone();
        seq.extend_from_slice(tokens);
        let keep = seq.len().min(max_ctx);
        let seq_trim = &seq[seq.len() - keep..];
        let (lps, tids, tlps) = self.score_seq(seq_trim)?;
        if echo {
            let start = usize::from(prep.prepended_bos);
            self.format_scores(&seq_trim[start..], &lps, &tids, &tlps, !prep.prepended_bos)
        } else {
            let gen_n = tokens.len().min(lps.len());
            let off = lps.len() - gen_n;
            self.format_scores(
                &tokens[..gen_n],
                &lps[off..],
                &tids[off..],
                &tlps[off..],
                false,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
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
        let prep = self.prepare_prompt(item)?;
        if max_tokens == 0 {
            let lp_val = if want_lp {
                Some(self.score_prompt(&prep)?)
            } else {
                None
            };
            let text = if echo {
                prep.prompt_text
            } else {
                String::new()
            };
            return Ok((
                choice_json(index, text, "length", lp_val),
                prep.prompt_toks,
                0,
            ));
        }
        let out =
            self.generate_tokens(&prep.model_in, max_tokens, temperature, Some(EOS_ID), seed)?;
        let (gen_text, user_stop) = apply_stops(&out.text, stops);
        let finish = if out.hit_stop || user_stop == StopHit::Hit {
            "stop"
        } else {
            "length"
        };
        let full_text = if echo {
            format!("{}{gen_text}", prep.prompt_text)
        } else {
            gen_text
        };
        let lp_val = if want_lp {
            Some(self.score_gen(&prep, &out.tokens, echo)?)
        } else {
            None
        };
        Ok((
            choice_json(index, full_text, finish, lp_val),
            prep.prompt_toks,
            out.completion_tokens,
        ))
    }

    pub(super) fn handle_complete(
        &self,
        stream: &mut TcpStream,
        raw: &str,
        seed: u64,
    ) -> Result<(), String> {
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
