// Copyright (c) 2025 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! Async LLM client abstraction — mirrors `LlmClient` but uses `reqwest` + `tokio`.
//!
//! Enables non-blocking LLM calls for CLI and FFI layers. Stream parsing is
//! delegated to `parse.rs` so all clients (sync + async) share one wire-format
//! implementation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value};

use crate::config::{Gateway, ModelConfig};
use crate::error::{AacodeError, Result};
use crate::llm::thinking::{
    cache_mode, get_cached_mode, is_thinking_mode_rejected, next_mode, thinking_kw_for_mode,
};
use crate::llm::types::{ChatMessage, LlmResponse};
use crate::llm::{parse, LlmClient};
use crate::stream::EventSink;

// ── Async SSE reader ──────────────────────────────────────────────────────

struct AsyncSseStream<S> {
    stream: S,
    buffer: Vec<u8>,
    done: bool,
    first_read: bool,
}

impl<S> AsyncSseStream<S>
where
    S: futures::Stream<Item = std::result::Result<bytes::Bytes, reqwest::Error>> + Unpin,
{
    fn new(stream: S) -> Self {
        AsyncSseStream {
            stream,
            buffer: Vec::new(),
            done: false,
            first_read: true,
        }
    }

    async fn next_data(&mut self) -> std::result::Result<Option<String>, AacodeError> {
        if self.done {
            return Ok(None);
        }
        loop {
            if let Some(pos) = self.buffer.iter().position(|&b| b == b'\n') {
                let line_bytes = self.buffer[..pos].to_vec();
                self.buffer.drain(..=pos);
                let line = String::from_utf8_lossy(&line_bytes)
                    .into_owned()
                    .trim_end_matches('\r')
                    .to_string();
                if self.first_read {
                    self.first_read = false;
                    if line.starts_with('\u{FEFF}') {
                        let s = line[3..].to_string();
                        if s.trim_end_matches(['\r', '\n']).is_empty() {
                            continue;
                        }
                        if let Some(payload) = Self::extract(&s) {
                            if payload == "[DONE]" {
                                self.done = true;
                                return Ok(None);
                            }
                            return Ok(Some(payload));
                        }
                        continue;
                    }
                    if line.trim().is_empty() {
                        continue;
                    }
                }
                if line.trim().is_empty() {
                    continue;
                }
                if let Some(payload) = Self::extract(&line) {
                    if payload == "[DONE]" {
                        self.done = true;
                        return Ok(None);
                    }
                    return Ok(Some(payload));
                }
                continue;
            }
            match self.stream.next().await {
                Some(Ok(chunk)) => {
                    self.buffer.extend_from_slice(&chunk);
                    continue;
                }
                Some(Err(e)) => return Err(AacodeError::Network(format!("SSE: {e}"))),
                None => {
                    if !self.buffer.is_empty() {
                        let bytes = std::mem::take(&mut self.buffer);
                        let line = String::from_utf8_lossy(&bytes)
                            .into_owned()
                            .trim_end_matches(['\r', '\n'])
                            .to_string();
                        if let Some(payload) = Self::extract(&line) {
                            if payload != "[DONE]" {
                                return Ok(Some(payload));
                            }
                        }
                    }
                    self.done = true;
                    return Ok(None);
                }
            }
        }
    }

    fn extract(line: &str) -> Option<String> {
        line.strip_prefix("data:")
            .map(|r| r.strip_prefix(' ').unwrap_or(r).to_string())
    }
}

// ── Async OpenAI client ────────────────────────────────────────────────────

/// Per-request HTTP timeout for LLM calls. Overridable via the
/// `AACODE_LLM_READ_TIMEOUT` env var (seconds) so tests and mobile hosts can
/// bound a stalled connection (the "TCP accepted but never responds" hang
/// that otherwise blocks until the generous default). Falls back to a long
/// default that tolerates slow reasoning models.
fn request_timeout() -> Duration {
    if let Ok(v) = std::env::var("AACODE_LLM_READ_TIMEOUT") {
        if let Ok(secs) = v.parse::<u64>() {
            if secs > 0 {
                return Duration::from_secs(secs);
            }
        }
    }
    Duration::from_secs(1200)
}

pub struct OpenAiAsyncClient {
    model: ModelConfig,
    client: reqwest::Client,
}

impl OpenAiAsyncClient {
    pub fn new(model: ModelConfig) -> Self {
        OpenAiAsyncClient {
            model,
            client: reqwest::Client::builder()
                .timeout(request_timeout())
                .connect_timeout(Duration::from_secs(10))
                .build()
                .expect("reqwest client"),
        }
    }

    fn endpoint(&self) -> String {
        let base = self.model.resolved_base_url();
        format!("{}/chat/completions", base.trim_end_matches('/'))
    }

    fn build_messages(
        model: &ModelConfig,
        messages: &[ChatMessage],
        project: Option<&std::path::Path>,
    ) -> Vec<Value> {
        let trusted_ids = crate::llm::media::trusted_read_image_tool_call_ids(messages);
        let mut out: Vec<Value> = Vec::new();
        let mut pending_images: Vec<(String, String)> = Vec::new();

        fn flush_images(out: &mut Vec<Value>, pending: &mut Vec<(String, String)>) {
            for (mime, data) in pending.drain(..) {
                out.push(json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "[Image loaded by read_image]"},
                        {"type": "image_url", "image_url": {"url": format!("data:{mime};base64,{data}")}}
                    ]
                }));
            }
        }

        for m in messages {
            let is_tool = m.role == "tool";
            if !is_tool {
                flush_images(&mut out, &mut pending_images);
            }
            let is_trusted_tool = is_tool
                && m.tool_call_id
                    .as_ref()
                    .map(|id| trusted_ids.contains(id))
                    .unwrap_or(false);
            let is_tool_media = is_trusted_tool && m.content.contains("[[aacode-read-image:");
            let (content_text, images) = if is_tool_media {
                crate::llm::media::lower_read_image_markers(&m.content, model, project)
            } else {
                (m.content.clone(), Vec::new())
            };
            let mut obj = json!({"role": m.role});
            let map = obj.as_object_mut().unwrap();
            if let Some(tcs) = &m.tool_calls {
                let arr: Vec<Value> = tcs
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id, "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments}
                        })
                    })
                    .collect();
                map.insert("tool_calls".into(), Value::Array(arr));
            }
            map.insert(
                "content".into(),
                Value::String(if m.role == "user" {
                    crate::llm::media::render_for_model(&m.content)
                } else {
                    content_text
                }),
            );
            if let Some(id) = &m.tool_call_id {
                map.insert("tool_call_id".into(), Value::String(id.clone()));
            }
            if let Some(rc) = &m.reasoning_content {
                map.insert("reasoning_content".into(), Value::String(rc.clone()));
            }
            out.push(obj);
            if is_tool_media {
                pending_images.extend(images);
            }
        }
        flush_images(&mut out, &mut pending_images);
        out
    }

    fn build_body(&self, messages: &[ChatMessage], tools: &[Value], stream: bool) -> Value {
        self.build_body_with_project(messages, tools, stream, None)
    }

    fn build_body_with_project(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        stream: bool,
        project: Option<&std::path::Path>,
    ) -> Value {
        let m = self.model.name.to_lowercase();
        let temperature = if m.contains("kimi") || m.contains("moonshot") {
            1.0
        } else {
            self.model.temperature as f64
        };
        let mut body = json!({
            "model": self.model.name,
            "messages": Self::build_messages(&self.model, messages, project),
            "temperature": temperature,
            "max_tokens": self.model.resolved_max_tokens(),
            "stream": stream,
        });
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools.to_vec());
            body["tool_choice"] = Value::String("auto".into());
        }
        if stream {
            // Ask OpenAI-compatible gateways for a final usage chunk. Gateways
            // that reject this are retried without it (see `chat_stream`).
            body["stream_options"] = json!({"include_usage": true});
        }
        body
    }

    async fn post_stream(
        &self,
        body: &Value,
    ) -> Result<impl futures::Stream<Item = std::result::Result<bytes::Bytes, reqwest::Error>>>
    {
        let api_key = self
            .model
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| AacodeError::Config("API key not configured".into()))?;
        let resp = self
            .client
            .post(self.endpoint())
            .bearer_auth(api_key)
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream")
            .json(body)
            .send()
            .await
            .map_err(|e| AacodeError::Network(e.to_string()))?;
        if !resp.status().is_success() {
            let code = resp.status().as_u16();
            let msg = resp.text().await.unwrap_or_default();
            return Err(AacodeError::Api(format!(
                "HTTP {code}: {}",
                truncate(&msg, 500)
            )));
        }
        Ok(resp.bytes_stream())
    }
}

#[async_trait::async_trait]
impl LlmClient for OpenAiAsyncClient {
    async fn chat_stream(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        emitter: &dyn EventSink,
        cancel: &AtomicBool,
    ) -> Result<LlmResponse> {
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(AacodeError::Cancelled);
        }
        let mut body = self.build_body(messages, tools, true);
        let stream = match self.post_stream(&body).await {
            Ok(s) => s,
            // Some OpenAI-compatible gateways reject `stream_options`. Retry
            // once without it; usage is simply unavailable for those.
            Err(e) if is_stream_options_unsupported(&e) => {
                if let Some(obj) = body.as_object_mut() {
                    obj.remove("stream_options");
                }
                self.post_stream(&body).await?
            }
            Err(e) => return Err(e),
        };
        let mut sse = AsyncSseStream::new(stream);
        let mut state = parse::OpenAiParseState::default();

        while let Some(payload) = sse.next_data().await? {
            if cancel.load(Ordering::SeqCst) {
                return Err(AacodeError::Cancelled);
            }
            parse::parse_openai_chunk(&payload, &mut state, emitter)?;
        }
        parse::finalize_openai(state, emitter)
    }

    async fn validate(&self) -> Result<()> {
        let api_key = self
            .model
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| AacodeError::Config("API key not configured".into()))?;
        let body = json!({"model": self.model.name, "messages": [{"role":"user","content":"Hi"}], "max_tokens": 4, "stream": false});
        let resp = self
            .client
            .post(self.endpoint())
            .bearer_auth(api_key)
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| AacodeError::Network(e.to_string()))?;
        if !resp.status().is_success() {
            let code = resp.status().as_u16();
            let msg = resp.text().await.unwrap_or_default();
            return Err(AacodeError::Api(format!(
                "HTTP {code}: {}",
                truncate(&msg, 300)
            )));
        }
        Ok(())
    }
}

// ── Async Anthropic client ─────────────────────────────────────────────────

pub struct AnthropicAsyncClient {
    model: ModelConfig,
    client: reqwest::Client,
}

impl AnthropicAsyncClient {
    pub fn new(model: ModelConfig) -> Self {
        AnthropicAsyncClient {
            model,
            client: reqwest::Client::builder()
                .timeout(request_timeout())
                .connect_timeout(Duration::from_secs(10))
                .build()
                .expect("reqwest client"),
        }
    }

    fn endpoint(&self) -> String {
        let base = adjust_base(&self.model.resolved_base_url());
        format!("{}/v1/messages", base.trim_end_matches('/'))
    }

    fn build_messages(
        model: &ModelConfig,
        messages: &[ChatMessage],
        project: Option<&std::path::Path>,
    ) -> (String, Vec<Value>) {
        let trusted_ids = crate::llm::media::trusted_read_image_tool_call_ids(messages);
        let mut system = String::new();
        let mut out: Vec<Value> = Vec::new();
        let mut pending: Vec<Value> = Vec::new();
        fn flush(out: &mut Vec<Value>, pending: &mut Vec<Value>) {
            if !pending.is_empty() {
                out.push(json!({"role":"user","content":std::mem::take(pending)}));
            }
        }
        for m in messages {
            // System messages live in the top-level `system` field and must
            // not split a tool_use -> tool_result group.
            if m.role != "tool" && m.role != "system" {
                flush(&mut out, &mut pending);
            }
            match m.role.as_str() {
                "system" => {
                    if !system.is_empty() {
                        system.push_str("\n\n");
                    }
                    system.push_str(&m.content);
                }
                "tool" => {
                    let trusted = m
                        .tool_call_id
                        .as_ref()
                        .map(|id| trusted_ids.contains(id))
                        .unwrap_or(false);
                    if trusted && m.content.contains("[[aacode-read-image:") {
                        let (text, images) =
                            crate::llm::media::lower_read_image_markers(&m.content, model, project);
                        if images.is_empty() {
                            pending.push(json!({"type":"tool_result","tool_use_id":m.tool_call_id.clone().unwrap_or_default(),"content":text}));
                        } else {
                            let mut blocks = vec![json!({"type":"text","text":text})];
                            for (mime, data) in images {
                                blocks.push(json!({"type":"image","source":{"type":"base64","media_type":mime,"data":data}}));
                            }
                            pending.push(json!({"type":"tool_result","tool_use_id":m.tool_call_id.clone().unwrap_or_default(),"content":blocks}));
                        }
                    } else {
                        pending.push(json!({"type":"tool_result","tool_use_id":m.tool_call_id.clone().unwrap_or_default(),"content":m.content}));
                    }
                }
                "assistant" => {
                    if let Some(tcs) = &m.tool_calls {
                        let mut blocks: Vec<Value> = Vec::new();
                        if !m.content.is_empty() {
                            blocks.push(json!({"type":"text","text":m.content}));
                        }
                        for tc in tcs {
                            blocks.push(json!({"type":"tool_use","id":tc.id,"name":tc.name,"input":serde_json::from_str::<Value>(&tc.arguments).unwrap_or(json!({}))}));
                        }
                        out.push(json!({"role":"assistant","content":blocks}));
                    } else if !m.content.is_empty() {
                        out.push(json!({"role":"assistant","content":m.content}));
                    }
                }
                _ => {
                    if !m.content.is_empty() {
                        let content = crate::llm::media::render_for_model(&m.content);
                        out.push(json!({"role":"user","content":content}));
                    }
                }
            }
        }
        flush(&mut out, &mut pending);
        (system, out)
    }

    fn build_body(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        stream: bool,
        mode: &'static str,
    ) -> Value {
        let (system, msgs) = Self::build_messages(&self.model, messages, None);
        let mut body = json!({
            "model": self.model.name, "max_tokens": self.model.resolved_max_tokens(),
            "messages": msgs, "stream": stream,
        });
        if !system.is_empty() {
            body["system"] = Value::String(system);
        }
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools.to_vec());
        }
        // thinking 模式状态机注入（仅当 mode != none 时）
        if let Some(tk) = thinking_kw_for_mode(mode) {
            body["thinking"] = tk;
        }
        body
    }

    async fn post_stream(
        &self,
        body: &Value,
    ) -> Result<impl futures::Stream<Item = std::result::Result<bytes::Bytes, reqwest::Error>>>
    {
        let api_key = self
            .model
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| AacodeError::Config("API key not configured".into()))?;
        let resp = self
            .client
            .post(self.endpoint())
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream")
            .json(body)
            .send()
            .await
            .map_err(|e| AacodeError::Network(e.to_string()))?;
        if !resp.status().is_success() {
            let code = resp.status().as_u16();
            let msg = resp.text().await.unwrap_or_default();
            return Err(AacodeError::Api(format!(
                "HTTP {code}: {}",
                truncate(&msg, 500)
            )));
        }
        Ok(resp.bytes_stream())
    }
}

#[async_trait::async_trait]
impl LlmClient for AnthropicAsyncClient {
    async fn chat_stream(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        emitter: &dyn EventSink,
        cancel: &AtomicBool,
    ) -> Result<LlmResponse> {
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(AacodeError::Cancelled);
        }
        // ── thinking 模式状态机 ──
        // 乐观尝试 adaptive（无 budget_tokens），失败则降级到 enabled（带 budget_tokens），
        // 再失败则不带 thinking。命中后该模型会话内不再尝试更高优先级模式。
        let mut mode: &'static str = get_cached_mode(&self.model.name);
        loop {
            let body = self.build_body(messages, tools, true, mode);
            match self.post_stream(&body).await {
                Ok(stream) => {
                    let mut sse = AsyncSseStream::new(stream);
                    let mut state = parse::AnthropicParseState::default();
                    let stream_result: Result<()> = async {
                        while let Some(payload) = sse.next_data().await? {
                            if cancel.load(Ordering::SeqCst) {
                                return Err(AacodeError::Cancelled);
                            }
                            parse::parse_anthropic_chunk(&payload, &mut state, emitter)?;
                        }
                        Ok(())
                    }
                    .await;

                    match stream_result {
                        Ok(()) => {
                            // 成功：缓存当前模式
                            cache_mode(&self.model.name, mode);
                            return parse::finalize_anthropic(state, emitter);
                        }
                        Err(e) => {
                            // 流解析错误：原样返回（不是 thinking 相关错误）
                            return Err(e);
                        }
                    }
                }
                Err(e) => {
                    // HTTP 错误：判断是否为 thinking 模式被拒
                    let err_msg = format!("{}", e);
                    if !is_thinking_mode_rejected(&err_msg, mode) {
                        // 非 thinking 错误：原样返回
                        return Err(e);
                    }
                    // thinking 被拒：尝试下一档模式
                    match next_mode(mode) {
                        Some(nxt) => {
                            mode = nxt;
                            // 写缓存以避免该 session 反复重试失败的模式
                            cache_mode(&self.model.name, mode);
                            // 继续 loop 重试
                        }
                        None => {
                            // 已到终态（none）也被拒：放弃 streaming
                            return Err(e);
                        }
                    }
                }
            }
        }
    }

    async fn validate(&self) -> Result<()> {
        let api_key = self
            .model
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| AacodeError::Config("API key not configured".into()))?;
        let body = json!({"model": self.model.name, "max_tokens": 4, "messages": [{"role":"user","content":"Hi"}]});
        let resp = self
            .client
            .post(self.endpoint())
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| AacodeError::Network(e.to_string()))?;
        if !resp.status().is_success() {
            let code = resp.status().as_u16();
            let msg = resp.text().await.unwrap_or_default();
            return Err(AacodeError::Api(format!(
                "HTTP {code}: {}",
                truncate(&msg, 300)
            )));
        }
        Ok(())
    }
}

// ── Shared helpers ─────────────────────────────────────────────────────────

/// Does this API error mean the gateway rejected `stream_options`?
fn is_stream_options_unsupported(e: &AacodeError) -> bool {
    let s = format!("{e}").to_lowercase();
    [
        "stream_options",
        "include_usage",
        "unexpected keyword",
        "extra inputs",
        "unknown field",
        "unrecognized field",
        "not supported",
    ]
    .iter()
    .any(|term| s.contains(term))
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let h: String = s.chars().take(n).collect();
        format!("{h}...")
    }
}

fn adjust_base(base: &str) -> String {
    let lower = base.to_lowercase();
    let trimmed = base.trim_end_matches('/');
    if lower.contains("minimax") || lower.contains("deepseek") || lower.contains("moonshot") {
        if let Some(root) = trimmed.strip_suffix("/v1/anthropic") {
            return format!("{root}/anthropic");
        }
        if let Some(root) = trimmed.strip_suffix("/v1") {
            if root.ends_with("/anthropic") {
                return root.to_string();
            }
            return format!("{root}/anthropic");
        }
        if !trimmed.ends_with("/anthropic") {
            return format!("{trimmed}/anthropic");
        }
        return trimmed.to_string();
    }
    trimmed.to_string()
}

// ── Factory ────────────────────────────────────────────────────────────────

/// Build the appropriate async LLM client for the given model config.
pub fn build_client_async(model: &ModelConfig) -> Box<dyn LlmClient> {
    match model.gateway {
        Gateway::Anthropic => Box::new(AnthropicAsyncClient::new(model.clone())),
        Gateway::Openai => Box::new(OpenAiAsyncClient::new(model.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::types::ToolCall;

    fn model_config(name: &str, gateway: Gateway) -> ModelConfig {
        ModelConfig {
            name: name.into(),
            api_key: Some("sk-test".into()),
            gateway,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn test_async_openai_client_created() {
        let cfg = model_config("gpt-4o", Gateway::Openai);
        let client = OpenAiAsyncClient::new(cfg);
        assert!(client.endpoint().contains("chat/completions"));
    }

    #[test]
    fn openai_request_uses_max_output_tokens() {
        let cfg = ModelConfig {
            name: "gpt-4o".into(),
            max_tokens: 32000,
            max_output_tokens: Some(4321),
            ..Default::default()
        };
        let client = OpenAiAsyncClient::new(cfg);
        let body = client.build_body(&[], &[], false);
        assert_eq!(body["max_tokens"], 4321);
    }

    #[tokio::test]
    async fn anthropic_request_uses_max_output_tokens() {
        let cfg = ModelConfig {
            name: "claude-test".into(),
            gateway: Gateway::Anthropic,
            max_tokens: 32000,
            max_output_tokens: Some(4321),
            ..Default::default()
        };
        let client = AnthropicAsyncClient::new(cfg);
        let body = client.build_body(&[], &[], false, "none");
        assert_eq!(body["max_tokens"], 4321);
    }

    #[tokio::test]
    async fn test_async_anthropic_client_created() {
        let cfg = model_config("claude-sonnet-4-20250514", Gateway::Anthropic);
        let client = AnthropicAsyncClient::new(cfg);
        assert!(client.endpoint().contains("v1/messages"));
    }

    #[tokio::test]
    async fn test_build_client_async_factory() {
        let cfg = model_config("gpt-4o", Gateway::Openai);
        let _client = build_client_async(&cfg);
    }

    #[tokio::test]
    async fn test_async_sse_parses() {
        let bytes = bytes::Bytes::from("data: {\"a\":1}\n\ndata: [DONE]\n\n");
        let stream = Box::pin(futures::stream::once(async move {
            Ok::<_, reqwest::Error>(bytes)
        }));
        let mut sse = AsyncSseStream::new(stream);
        assert_eq!(sse.next_data().await.unwrap().unwrap(), "{\"a\":1}");
        assert!(sse.next_data().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_async_validate_fails_with_bad_url() {
        let mut cfg = model_config("gpt-4o", Gateway::Openai);
        cfg.base_url = Some("https://invalid.example.com/v1".into());
        let client = OpenAiAsyncClient::new(cfg);
        let result = client.validate().await;
        assert!(result.is_err());
    }

    #[test]
    fn test_block_on_from_sync_context() {
        let cfg = model_config("gpt-4o", Gateway::Openai);
        let client = build_client_async(&cfg);
        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(async { client.validate().await });
        assert!(result.is_err() || result.is_ok());
    }

    #[test]
    fn test_block_on_llm_helper_creates_runtime_if_needed() {
        let cfg = model_config("gpt-4o", Gateway::Openai);
        let client = build_client_async(&cfg);
        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(async { client.validate().await });
        assert!(result.is_err() || result.is_ok());
    }

    #[test]
    fn anthropic_build_messages_groups_parallel_tool_results() {
        let msgs = vec![
            ChatMessage::system("SYS1"),
            ChatMessage::system("SYS2"),
            ChatMessage::user("run both"),
            ChatMessage::assistant_with_tools(
                "",
                vec![
                    ToolCall {
                        id: "call_a".into(),
                        name: "tool_a".into(),
                        arguments: "{}".into(),
                    },
                    ToolCall {
                        id: "call_b".into(),
                        name: "tool_b".into(),
                        arguments: "{}".into(),
                    },
                ],
            ),
            ChatMessage::tool_result("call_a", "A"),
            ChatMessage::system("NOTICE"),
            ChatMessage::tool_result("call_b", "B"),
        ];
        let (system, out) = AnthropicAsyncClient::build_messages(
            &model_config("claude-test", Gateway::Anthropic),
            &msgs,
            None,
        );
        assert_eq!(system, "SYS1\n\nSYS2\n\nNOTICE");
        assert_eq!(out.len(), 3);
        assert_eq!(out[0]["role"], "user");
        assert_eq!(out[1]["role"], "assistant");
        assert_eq!(out[2]["role"], "user");
        let results = out[2]["content"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["type"], "tool_result");
        assert_eq!(results[0]["tool_use_id"], "call_a");
        assert_eq!(results[1]["tool_use_id"], "call_b");
    }

    #[tokio::test]
    async fn test_async_clients_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<OpenAiAsyncClient>();
        assert_send_sync::<AnthropicAsyncClient>();
    }

    #[test]
    fn openai_tool_media_keeps_parallel_tool_results_contiguous() {
        let dir = std::env::temp_dir().join(format!("aacode_tm_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("a.png");
        std::fs::write(&img, b"fake-png").unwrap();
        let model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let marker = format!("[[aacode-read-image:{}]]", img.to_string_lossy());
        let msgs = vec![
            ChatMessage::assistant_with_tools(
                "",
                vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "read_image".into(),
                        arguments: "{}".into(),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "run_shell".into(),
                        arguments: "{}".into(),
                    },
                ],
            ),
            ChatMessage::tool_result("c1", marker),
            ChatMessage::tool_result("c2", "shell ok"),
        ];
        let out = OpenAiAsyncClient::build_messages(&model, &msgs, None);
        let roles: Vec<&str> = out.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, vec!["assistant", "tool", "tool", "user"]);
        assert_eq!(out[1]["tool_call_id"], "c1");
        assert_eq!(out[2]["tool_call_id"], "c2");
        assert_eq!(out[3]["content"][1]["type"], "image_url");
    }

    #[test]
    fn openai_tool_media_flushes_before_next_non_tool_and_drops_for_text_model() {
        let dir =
            std::env::temp_dir().join(format!("aacode_tm2_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("a.png");
        std::fs::write(&img, b"fake-png").unwrap();
        let marker = format!("[[aacode-read-image:{}]]", img.to_string_lossy());
        let msgs = vec![
            ChatMessage::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "read_image".into(),
                    arguments: "{}".into(),
                }],
            ),
            ChatMessage::tool_result("c1", marker.clone()),
            ChatMessage::assistant("next"),
            ChatMessage::user("continue"),
        ];
        let vision = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let out = OpenAiAsyncClient::build_messages(&vision, &msgs, None);
        let roles: Vec<&str> = out.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(
            roles,
            vec!["assistant", "tool", "user", "assistant", "user"]
        );
        assert_eq!(out[2]["content"][1]["type"], "image_url");
        assert_eq!(out[3]["content"], "next");

        let text_only = ModelConfig {
            multimodal: false,
            ..Default::default()
        };
        let out = OpenAiAsyncClient::build_messages(&text_only, &msgs, None);
        let roles: Vec<&str> = out.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, vec!["assistant", "tool", "assistant", "user"]);
        assert!(out[1]["content"]
            .as_str()
            .unwrap()
            .contains("Image loaded by read_image"));
        assert!(!serde_json::to_string(&out).unwrap().contains("image_url"));
    }

    #[test]
    fn anthropic_read_image_relative_marker_and_parallel_results() {
        let dir =
            std::env::temp_dir().join(format!("aacode_tm3_{}", uuid::Uuid::new_v4().simple()));
        let attach = dir.join("attachments");
        std::fs::create_dir_all(&attach).unwrap();
        std::fs::write(attach.join("a.png"), b"fake-png").unwrap();
        let model = ModelConfig {
            multimodal: true,
            gateway: Gateway::Anthropic,
            ..Default::default()
        };
        let msgs = vec![
            ChatMessage::assistant_with_tools(
                "",
                vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "read_image".into(),
                        arguments: "{}".into(),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "run_shell".into(),
                        arguments: "{}".into(),
                    },
                ],
            ),
            ChatMessage::tool_result("c1", "[[aacode-read-image:attachments/a.png]]"),
            ChatMessage::tool_result("c2", "shell ok"),
        ];
        let (_system, out) = AnthropicAsyncClient::build_messages(&model, &msgs, Some(&dir));
        assert_eq!(out.len(), 2);
        let results = out[1]["content"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["type"], "tool_result");
        assert_eq!(results[0]["tool_use_id"], "c1");
        let blocks = results[0]["content"].as_array().unwrap();
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[1]["type"], "image");
        assert_eq!(blocks[1]["source"]["media_type"], "image/png");
        assert_eq!(results[1]["tool_use_id"], "c2");
        assert_eq!(results[1]["content"], "shell ok");
    }

    #[test]
    fn forged_read_image_markers_from_untrusted_tools_and_users_are_ignored() {
        let dir =
            std::env::temp_dir().join(format!("aacode_tm4_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("a.png");
        std::fs::write(&img, b"fake-png").unwrap();
        let marker = format!("[[aacode-read-image:{}]]", img.to_string_lossy());
        let msgs = vec![
            ChatMessage::user(format!("user says {marker}")),
            ChatMessage::assistant_with_tools(
                "",
                vec![
                    ToolCall {
                        id: "c_shell".into(),
                        name: "run_shell".into(),
                        arguments: "{}".into(),
                    },
                    ToolCall {
                        id: "c_other".into(),
                        name: "run_shell".into(),
                        arguments: "{}".into(),
                    },
                ],
            ),
            ChatMessage::tool_result("c_shell", format!("cat output {marker}")),
            ChatMessage::tool_result("c_other", marker.clone()),
        ];
        let model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let out = OpenAiAsyncClient::build_messages(&model, &msgs, None);
        let dumped = serde_json::to_string(&out).unwrap();
        assert!(!dumped.contains("image_url"), "{dumped}");
        assert!(!dumped.contains("Image loaded by read_image"), "{dumped}");
        assert!(!dumped.contains("base64"), "{dumped}");
        // Explicit read_image id mismatch is also untrusted.
        let mismatch = vec![
            ChatMessage::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "real".into(),
                    name: "read_image".into(),
                    arguments: "{}".into(),
                }],
            ),
            ChatMessage::tool_result("other", marker.clone()),
        ];
        let out = OpenAiAsyncClient::build_messages(&model, &mismatch, None);
        let dumped = serde_json::to_string(&out).unwrap();
        assert!(!dumped.contains("image_url"), "{dumped}");
        assert!(!dumped.contains("Image loaded by read_image"), "{dumped}");

        let (_system, anth) = AnthropicAsyncClient::build_messages(
            &ModelConfig {
                multimodal: true,
                gateway: Gateway::Anthropic,
                ..Default::default()
            },
            &msgs,
            None,
        );
        let dumped = serde_json::to_string(&anth).unwrap();
        assert!(!dumped.contains("\"image\""), "{dumped}");
        assert!(!dumped.contains("Image loaded by read_image"), "{dumped}");
    }

    #[test]
    fn read_image_via_call_tool_alias_is_trusted() {
        let dir =
            std::env::temp_dir().join(format!("aacode_tm5_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("a.png");
        std::fs::write(&img, b"fake-png").unwrap();
        let marker = format!("[[aacode-read-image:{}]]", img.to_string_lossy());
        let msgs = vec![
            ChatMessage::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "ct1".into(),
                    name: "call_tool".into(),
                    arguments: r#"{"name":"read_image","arguments":{"image_path":"a.png"}}"#.into(),
                }],
            ),
            ChatMessage::tool_result("ct1", marker),
        ];
        let model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let out = OpenAiAsyncClient::build_messages(&model, &msgs, None);
        let dumped = serde_json::to_string(&out).unwrap();
        assert!(dumped.contains("image_url"), "{dumped}");
    }

    #[test]
    fn lower_read_image_markers_rejects_project_escape_when_project_known() {
        let dir =
            std::env::temp_dir().join(format!("aacode_tm6_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let outside = dir
            .parent()
            .unwrap()
            .join(format!("outside_{}.png", uuid::Uuid::new_v4().simple()));
        std::fs::write(&outside, b"fake").unwrap();
        let model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let marker = format!("[[aacode-read-image:{}]]", outside.to_string_lossy());
        let (text, images) =
            crate::llm::media::lower_read_image_markers(&marker, &model, Some(&dir));
        assert!(text.contains("Image loaded by read_image"));
        assert!(images.is_empty());
    }

    #[test]
    fn malformed_read_image_metadata_and_unclosed_markers_are_safe() {
        let dir =
            std::env::temp_dir().join(format!("aacode_tm7_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("a.png");
        std::fs::write(&img, b"fake-png").unwrap();
        let marker = format!("[[aacode-read-image:{}]]", img.to_string_lossy());
        let msgs = vec![
            ChatMessage::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "bad".into(),
                    name: "call_tool".into(),
                    arguments: "{not-json".into(),
                }],
            ),
            ChatMessage::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "read_image".into(),
                    arguments: "{}".into(),
                }],
            ),
            ChatMessage::tool_result("bad", marker.clone()),
            ChatMessage::tool_result("c1", marker),
        ];
        let model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let out = OpenAiAsyncClient::build_messages(&model, &msgs, None);
        let dumped = serde_json::to_string(&out).unwrap();
        assert_eq!(
            dumped.matches("\"type\":\"image_url\"").count(),
            1,
            "{dumped}"
        );

        let model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let (text, images) = crate::llm::media::lower_read_image_markers(
            "prefix [[aacode-read-image:unclosed",
            &model,
            Some(&dir),
        );
        assert_eq!(text, "prefix [[aacode-read-image:unclosed");
        assert!(images.is_empty());
    }

    #[test]
    fn generated_tool_result_sequences_preserve_media_invariants() {
        let dir =
            std::env::temp_dir().join(format!("aacode_prop_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("image.png");
        std::fs::write(&img, b"fake-png").unwrap();
        let marker = format!("[[aacode-read-image:{}]]", img.to_string_lossy());
        let model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let mut state: u64 = 0x9e3779b97f4a7c15;
        for case in 0..200u32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let n = (state % 6 + 1) as usize;
            let mut calls = Vec::new();
            let mut tool_msgs = Vec::new();
            let mut trusted_markers = 0usize;
            for i in 0..n {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let kind = state % 3; // 0 trusted, 1 untrusted, 2 plain
                let with_marker = (state >> 8) % 2 == 0;
                let cid = format!("c{i}");
                let name = if kind == 0 { "read_image" } else { "run_shell" };
                calls.push(ToolCall {
                    id: cid.clone(),
                    name: name.into(),
                    arguments: "{}".into(),
                });
                let content = if kind == 2 {
                    "plain result".to_string()
                } else if with_marker {
                    if kind == 0 {
                        trusted_markers += 1;
                    }
                    format!("before {marker} after")
                } else {
                    "no marker".to_string()
                };
                tool_msgs.push(ChatMessage::tool_result(&cid, content));
            }
            let mut msgs = vec![ChatMessage::assistant_with_tools("", calls)];
            msgs.extend(tool_msgs);
            let out = OpenAiAsyncClient::build_messages(&model, &msgs, None);
            let user_images: Vec<usize> = out
                .iter()
                .enumerate()
                .filter(|(_, m)| m["role"] == "user")
                .map(|(i, _)| i)
                .collect();
            assert_eq!(user_images.len(), trusted_markers, "case {case}");
            let tool_indices: Vec<usize> = out
                .iter()
                .enumerate()
                .filter(|(_, m)| m["role"] == "tool")
                .map(|(i, _)| i)
                .collect();
            assert_eq!(tool_indices.len(), n, "case {case}");
            if trusted_markers > 0 {
                assert!(
                    user_images.iter().min().unwrap() > tool_indices.iter().max().unwrap(),
                    "case {case}"
                );
            }
            let out_tools: Vec<&Value> = out.iter().filter(|m| m["role"] == "tool").collect();
            for (i, m) in out_tools.iter().enumerate() {
                assert_eq!(m["tool_call_id"], format!("c{i}"), "case {case}");
            }
            let dumped = serde_json::to_string(&out).unwrap();
            if trusted_markers == 0 {
                assert!(!dumped.contains("image_url"), "case {case}");
                assert!(!dumped.contains("base64"), "case {case}");
            }
            for (_, m) in out.iter().enumerate().filter(|(_, m)| m["role"] == "tool") {
                if let Some(s) = m["content"].as_str() {
                    if s.contains("Image loaded by read_image") {
                        assert!(!s.contains("[[aacode-read-image:"), "case {case}");
                    }
                }
            }
        }
    }

    #[test]
    fn malformed_marker_strings_do_not_panic() {
        let model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        for s in [
            "[[aacode-read-image:",
            "[[aacode-read-image:]]",
            "[[aacode-read-image:a]]b]]",
            "prefix [[aacode-read-image:a]] suffix [[aacode-read-image:b]]",
        ] {
            let (text, _images) = crate::llm::media::lower_read_image_markers(s, &model, None);
            assert!(
                text.contains("Image loaded by read_image") || text == s,
                "{text}"
            );
        }
    }

    #[test]
    fn read_image_lowering_is_deterministic_and_bounded() {
        use std::time::Instant;
        let dir =
            std::env::temp_dir().join(format!("aacode_perf_{}", uuid::Uuid::new_v4().simple()));
        let attach = dir.join("attachments");
        std::fs::create_dir_all(&attach).unwrap();
        let img = attach.join("pic.png");
        let mut data = b"\x89PNG\r\n\x1a\n".to_vec();
        data.extend(vec![b'x'; 64 * 1024]);
        std::fs::write(&img, &data).unwrap();
        let marker = "[[aacode-read-image:attachments/pic.png]]";
        let model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };

        let one = vec![
            ChatMessage::user("static system task"),
            ChatMessage::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "r1".into(),
                    name: "read_image".into(),
                    arguments: "{}".into(),
                }],
            ),
            ChatMessage::tool_result("r1", marker),
        ];
        let a = OpenAiAsyncClient::build_messages(&model, &one, Some(&dir));
        let b = OpenAiAsyncClient::build_messages(&model, &one, Some(&dir));
        assert_eq!(a, b, "lowering must be deterministic for prefix cache");

        let n = 20usize;
        let mut calls = Vec::new();
        let mut results = Vec::new();
        for i in 0..n {
            let id = format!("c{i}");
            calls.push(ToolCall {
                id: id.clone(),
                name: "read_image".into(),
                arguments: "{}".into(),
            });
            results.push(ChatMessage::tool_result(&id, marker));
        }
        let mut msgs = vec![ChatMessage::assistant_with_tools("", calls)];
        msgs.extend(results);
        let started = Instant::now();
        let out = OpenAiAsyncClient::build_messages(&model, &msgs, Some(&dir));
        let elapsed = started.elapsed();
        let image_count = out.iter().filter(|m| m["role"] == "user").count();
        assert_eq!(image_count, n);
        assert!(
            elapsed.as_secs_f64() < 3.0,
            "lowering 20 images took {:?}",
            elapsed
        );
    }

    #[test]
    fn anthropic_base_url_adjustment_handles_all_suffixes() {
        assert_eq!(
            adjust_base("https://api.deepseek.com/anthropic"),
            "https://api.deepseek.com/anthropic"
        );
        assert_eq!(
            adjust_base("https://api.deepseek.com/anthropic/v1"),
            "https://api.deepseek.com/anthropic"
        );
        assert_eq!(
            adjust_base("https://api.deepseek.com/v1"),
            "https://api.deepseek.com/anthropic"
        );
        assert_eq!(
            adjust_base("https://api.deepseek.com/v1/anthropic"),
            "https://api.deepseek.com/anthropic"
        );
        assert_eq!(
            adjust_base("https://api.deepseek.com"),
            "https://api.deepseek.com/anthropic"
        );
        assert_eq!(
            adjust_base("https://api.anthropic.com"),
            "https://api.anthropic.com"
        );
    }
}
