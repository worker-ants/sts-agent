//! Claude Messages API with SSE streaming (raw HTTP: there is no official
//! Rust SDK).

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::config::LlmConfig;

const API_URL: &str = "https://api.anthropic.com/v1/messages";
const API_VERSION: &str = "2026-10-21";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub text: String,
}

/// How to ask for "no thinking", fastest first. Models differ: older ones
/// take `disabled`, some only `between_tools` (no thinking before the reply),
/// and some cannot turn thinking off at all (omit it and rely on low effort).
const THINKING_OFF: [Option<&str>; 3] = [Some("disabled"), Some("between_tools"), None];

#[derive(Clone)]
pub struct Claude {
    http: reqwest::Client,
    cfg: LlmConfig,
    /// The `thinking.type` sent (`None` = field omitted). For `LLM_THINKING=off`
    /// it is settled by `warm_up` and shared by every clone.
    thinking: std::sync::Arc<std::sync::RwLock<Option<String>>>,
}

impl Claude {
    pub fn new(cfg: LlmConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .tcp_nodelay(true)
            .pool_idle_timeout(std::time::Duration::from_secs(300))
            .build()?;
        let thinking = match cfg.thinking.as_str() {
            "off" => THINKING_OFF[0],
            "omit" => None,
            t => Some(t),
        }
        .map(str::to_owned);
        Ok(Self {
            http,
            cfg,
            thinking: std::sync::Arc::new(std::sync::RwLock::new(thinking)),
        })
    }

    pub fn model(&self) -> &str {
        &self.cfg.model
    }

    fn body(&self, history: &[Message], stream: bool, max_tokens: u32) -> Value {
        // The API requires alternating roles starting with `user`: merge
        // consecutive same-role turns (e.g. after an interrupted reply).
        let mut messages: Vec<(Role, String)> = Vec::new();
        for m in history.iter().filter(|m| !m.text.trim().is_empty()) {
            match messages.last_mut() {
                Some((role, text)) if *role == m.role => {
                    text.push('\n');
                    text.push_str(&m.text);
                }
                _ => messages.push((m.role, m.text.clone())),
            }
        }
        while messages.first().is_some_and(|(r, _)| *r == Role::Assistant) {
            messages.remove(0);
        }
        let messages: Vec<Value> = messages
            .into_iter()
            .map(|(role, text)| json!({ "role": role, "content": text }))
            .collect();
        let mut body = json!({
            "model": self.cfg.model,
            "max_tokens": max_tokens,
            "stream": stream,
            "system": self.cfg.system_prompt,
            "messages": messages,
        });
        if let Some(t) = self.thinking.read().unwrap().as_deref() {
            body["thinking"] = json!({ "type": t });
        }
        if !self.cfg.effort.is_empty() {
            body["output_config"] = json!({ "effort": self.cfg.effort });
        }
        body
    }

    async fn send(&self, body: &Value) -> Result<reqwest::Response> {
        let resp = self
            .http
            .post(API_URL)
            .header("x-api-key", &self.cfg.api_key)
            .header("anthropic-version", API_VERSION)
            .header("content-type", "application/json")
            .json(body)
            .send()
            .await
            .context("Claude API request failed")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("Claude API {status}: {}", api_error_message(&text));
        }
        Ok(resp)
    }

    /// Stream a reply. Text deltas go to `tx` as they arrive; the full text
    /// is returned. Dropping the future cancels the request.
    pub async fn stream(&self, history: &[Message], tx: mpsc::UnboundedSender<String>) -> Result<String> {
        let body = self.body(history, true, self.cfg.max_tokens);
        let resp = self.send(&body).await?;
        let mut bytes = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        let mut full = String::new();
        while let Some(chunk) = bytes.next().await {
            buf.extend_from_slice(&chunk.context("Claude stream interrupted")?);
            // SSE events are separated by a blank line.
            while let Some(end) = find_event_end(&buf) {
                let event: Vec<u8> = buf.drain(..end.1).collect();
                let event = String::from_utf8_lossy(&event[..end.0]);
                if let Some(done) = handle_event(&event, &mut full, &tx)? {
                    if done {
                        return Ok(full);
                    }
                }
            }
        }
        Ok(full)
    }

    /// One tiny non-streaming request at startup: checks the key and model
    /// and opens the HTTPS connection so the first real turn skips the
    /// handshake.
    ///
    /// With `LLM_THINKING=off` it also finds how this model turns thinking
    /// off: each form the model rejects with a 400 about `thinking` moves on
    /// to the next one.
    pub async fn warm_up(&self) -> Result<()> {
        let history = [Message {
            role: Role::User,
            text: "안녕".into(),
        }];
        let mut forms = THINKING_OFF.iter().skip(1);
        loop {
            match self.send(&self.body(&history, false, 8)).await {
                Ok(_) => break,
                Err(e) if self.cfg.thinking == "off" && is_thinking_rejection(&e) => {
                    let Some(next) = forms.next() else { return Err(e) };
                    tracing::debug!("model rejected thinking {:?}: {e:#}", self.thinking.read().unwrap());
                    *self.thinking.write().unwrap() = next.map(str::to_owned);
                }
                Err(e) => return Err(e),
            }
        }
        tracing::info!(
            "Claude thinking: {}",
            self.thinking.read().unwrap().as_deref().unwrap_or("model default (cannot be turned off)")
        );
        Ok(())
    }
}

/// `(event_len, consumed_len)` of the first complete SSE event in `buf`.
fn find_event_end(buf: &[u8]) -> Option<(usize, usize)> {
    for i in 0..buf.len() {
        if buf[i..].starts_with(b"\n\n") {
            return Some((i, i + 2));
        }
        if buf[i..].starts_with(b"\r\n\r\n") {
            return Some((i, i + 4));
        }
    }
    None
}

/// Returns `Some(true)` at `message_stop`.
fn handle_event(
    event: &str,
    full: &mut String,
    tx: &mpsc::UnboundedSender<String>,
) -> Result<Option<bool>> {
    let data: String = event
        .lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim_start)
        .collect::<Vec<_>>()
        .join("\n");
    if data.is_empty() {
        return Ok(None);
    }
    let v: Value = serde_json::from_str(&data).context("bad SSE JSON from Claude")?;
    match v["type"].as_str().unwrap_or_default() {
        "content_block_delta" => {
            if v["delta"]["type"] == "text_delta" {
                if let Some(t) = v["delta"]["text"].as_str() {
                    full.push_str(t);
                    let _ = tx.send(t.to_owned());
                }
            }
        }
        "message_delta" => {
            let reason = v["delta"]["stop_reason"].as_str().unwrap_or_default();
            if reason == "refusal" {
                tracing::warn!("Claude declined the request: {}", v["delta"]["stop_details"]);
            } else if reason == "max_tokens" {
                tracing::warn!("Claude reply hit LLM_MAX_TOKENS");
            }
        }
        "message_stop" => return Ok(Some(true)),
        "error" => bail!("Claude stream error: {}", v["error"]["message"]),
        _ => {}
    }
    Ok(Some(false))
}

fn is_thinking_rejection(e: &anyhow::Error) -> bool {
    let msg = format!("{e:#}");
    msg.contains("400") && msg.to_lowercase().contains("thinking")
}

fn api_error_message(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
        .unwrap_or_else(|| body.chars().take(300).collect())
}
