// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! Multimodal tools — understand_image / understand_video / understand_ui_design
//! / analyze_image_consistency.
//!
//! Supports both OpenAI and Anthropic vision formats based on the configured
//! model gateway. Uses `reqwest` async HTTP for vision API calls.

use super::registry::Tool;
use super::schema::{ParamType, ToolParameter, ToolSchema};
use crate::config::{Gateway, ModelConfig};
use crate::error::Result;
use base64::Engine;
use image::{GenericImageView, ImageEncoder};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, UNIX_EPOCH};
use tokio::sync::Semaphore;

/// Connect timeout for HTTP client (seconds). Separate from the total request
/// timeout so DNS/TCP hang is detected quickly rather than waiting for the
/// full request deadline.
const CONNECT_TIMEOUT_SECS: u64 = 10;
const DEFAULT_MM_CONCURRENCY: usize = 2;
const DEFAULT_MM_RETRIES: u32 = 1;
const MAX_IMAGE_BYTES: u64 = 10 * 1024 * 1024;
const MAX_VIDEO_BYTES: u64 = 100 * 1024 * 1024;
const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "gif", "webp", "bmp"];
const VIDEO_EXTS: &[&str] = &["mp4", "avi", "mov", "mkv", "webm"];

/// Maximum short-side pixel dimension before an image is downscaled.
/// Most vision models (GPT-4V, Claude, Kimi) recommend ≤ 1024 px for
/// cost/performance; sticking to this keeps uploads fast on mobile.
const MAX_IMAGE_DIMENSION: u32 = 1024;

/// JPEG quality for resized photos (trade-off between size and visual fidelity).
const JPEG_QUALITY: u8 = 80;

/// Downsize and re-encode an image if it exceeds `max_dim` on its short side.
/// Photos (JPEG / WebP / HEIC) are re-encoded as JPEG; screenshots / UI mocks
/// (PNG / BMP) stay as PNG to preserve text sharpness.
///
/// Never panics — on any failure the original bytes and MIME are returned
/// unchanged so downstream processing is not affected.
fn prepare_image(bytes: &[u8], ext: &str, max_dim: u32) -> (Vec<u8>, &'static str) {
    let original_mime = ext_to_mime(ext);

    // GIF — don't touch; frames would be lost, and GIFs are typically small.
    if ext == "gif" {
        return (bytes.to_vec(), original_mime);
    }

    let img = match image::load_from_memory(bytes) {
        Ok(v) => v,
        Err(_) => return (bytes.to_vec(), original_mime),
    };

    let (w, h) = img.dimensions();
    let short = w.min(h);
    if short <= max_dim {
        return (bytes.to_vec(), original_mime);
    }

    // Scale so the short side equals max_dim, preserving aspect ratio.
    let ratio = max_dim as f64 / short as f64;
    let new_w = (w as f64 * ratio).round() as u32;
    let new_h = (h as f64 * ratio).round() as u32;
    let resized = img.resize_exact(new_w, new_h, image::imageops::FilterType::Lanczos3);

    let is_photo = matches!(ext, "jpg" | "jpeg" | "webp" | "heic" | "heif");
    if is_photo {
        let rgb = resized.to_rgb8();
        let mut buf = Vec::new();
        let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, JPEG_QUALITY);
        if encoder
            .write_image(
                &rgb,
                rgb.width(),
                rgb.height(),
                image::ExtendedColorType::Rgb8,
            )
            .is_ok()
        {
            return (buf, "image/jpeg");
        }
    } else {
        let rgba = resized.to_rgba8();
        let mut buf = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut buf);
        if encoder
            .write_image(
                &rgba,
                rgba.width(),
                rgba.height(),
                image::ExtendedColorType::Rgba8,
            )
            .is_ok()
        {
            return (buf, "image/png");
        }
    }

    // Encoding failed — return originals.
    (bytes.to_vec(), original_mime)
}

fn ext_to_mime(ext: &str) -> &'static str {
    match ext {
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        _ => "image/png",
    }
}

/// Shared config for the multimodal tools.
#[derive(Clone)]
pub struct MultimodalCtx {
    pub model: Option<ModelConfig>,
    pub project_path: PathBuf,
    pub timeout_secs: u64,
    pub max_concurrency: usize,
    pub max_retries: u32,
    /// Lazily-initialised HTTP clients keyed by timeout (seconds).
    clients: Arc<Mutex<HashMap<u64, reqwest::Client>>>,
    /// Prepared image data-URI cache keyed by path + (mtime, size).
    encoded_cache: Arc<Mutex<HashMap<PathBuf, (u64, u64, String)>>>,
    semaphore: Arc<Semaphore>,
}

impl MultimodalCtx {
    pub fn new(model: Option<ModelConfig>, project_path: PathBuf, timeout_secs: u64) -> Self {
        Self::with_limits(
            model,
            project_path,
            timeout_secs,
            DEFAULT_MM_CONCURRENCY,
            DEFAULT_MM_RETRIES,
        )
    }

    pub fn with_limits(
        model: Option<ModelConfig>,
        project_path: PathBuf,
        timeout_secs: u64,
        max_concurrency: usize,
        max_retries: u32,
    ) -> Self {
        let concurrency = max_concurrency.max(1);
        MultimodalCtx {
            model,
            project_path,
            timeout_secs,
            max_concurrency: concurrency,
            max_retries,
            clients: Arc::new(Mutex::new(HashMap::new())),
            encoded_cache: Arc::new(Mutex::new(HashMap::new())),
            semaphore: Arc::new(Semaphore::new(concurrency)),
        }
    }

    /// Effective multimodal capabilities of the selected model.
    pub fn capabilities(&self) -> serde_json::Value {
        let m = self.model.as_ref();
        json!({
            "image": m.map(|m| m.multimodal).unwrap_or(false),
            "video": m.map(|m| m.video).unwrap_or(false),
            "audio": m.map(|m| m.audio).unwrap_or(false),
            "pdf": m.map(|m| m.pdf).unwrap_or(false),
        })
    }

    fn supports_image(&self) -> bool {
        self.model.as_ref().map(|m| m.multimodal).unwrap_or(false)
    }

    fn supports_video(&self) -> bool {
        self.model.as_ref().map(|m| m.video).unwrap_or(false)
    }

    fn resolve_path(&self, p: &str) -> PathBuf {
        let path = PathBuf::from(p);
        if path.is_absolute() {
            path
        } else {
            self.project_path.join(p)
        }
    }

    fn require_model(&self) -> Result<&ModelConfig> {
        self.model.as_ref().ok_or_else(|| {
            crate::error::AacodeError::Config(
                "no multimodal (vision) model configured — set a vision-capable model in Settings (multimodal model) to use image/vision tools"
                    .into(),
            )
        })
    }

    fn validate_file(&self, path: &str, kind: &str) -> Result<PathBuf> {
        let full = self.resolve_path(path);
        let meta = std::fs::metadata(&full)
            .map_err(|_| crate::error::AacodeError::Io(format!("File not found: {path}")))?;
        if !meta.is_file() {
            return Err(crate::error::AacodeError::Io(format!(
                "File not found: {path}"
            )));
        }
        let ext = full
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let model = self.model.as_ref();
        let max_size = if kind == "video" {
            model
                .and_then(|m| m.max_video_size)
                .filter(|v| *v > 0)
                .unwrap_or(MAX_VIDEO_BYTES)
        } else {
            model
                .and_then(|m| m.max_image_size)
                .filter(|v| *v > 0)
                .unwrap_or(MAX_IMAGE_BYTES)
        };
        let allowed: Vec<String> = model
            .and_then(|m| m.supported_formats.as_ref())
            .and_then(|v| v.get(if kind == "video" { "videos" } else { "images" }))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str())
                    .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| {
                if kind == "video" {
                    VIDEO_EXTS.iter().map(|s| s.to_string()).collect()
                } else {
                    IMAGE_EXTS.iter().map(|s| s.to_string()).collect()
                }
            });
        if !allowed.iter().any(|e| e == &ext) {
            return Err(crate::error::AacodeError::Io(format!(
                "Unsupported file format: .{ext}, supported formats: {}",
                allowed
                    .iter()
                    .map(|e| format!(".{e}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        if meta.len() > max_size {
            return Err(crate::error::AacodeError::Io(format!(
                "File too large: {:.1}MB, max supported: {}MB",
                meta.len() as f64 / (1024.0 * 1024.0),
                max_size / (1024 * 1024)
            )));
        }
        Ok(full)
    }

    fn cache_key(full: &Path) -> PathBuf {
        std::fs::canonicalize(full).unwrap_or_else(|_| full.to_path_buf())
    }

    async fn image_data_uri(&self, path: &str) -> Option<String> {
        let full = self.resolve_path(path);
        let key = Self::cache_key(&full);
        let (mtime, size) = std::fs::metadata(&full).ok().and_then(|m| {
            let modified = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
            Some((modified.as_nanos() as u64, m.len()))
        })?;
        if let Some(cached) = self.encoded_cache.lock().unwrap().get(&key) {
            if cached.0 == mtime && cached.1 == size {
                return Some(cached.2.clone());
            }
        }
        let full_for_read = full.clone();
        let uri = tokio::task::spawn_blocking(move || {
            let bytes = std::fs::read(&full_for_read).ok()?;
            let ext = full_for_read
                .extension()
                .map(|e| e.to_string_lossy().to_lowercase())
                .unwrap_or_else(|| "png".into());
            let (img_bytes, mime) = prepare_image(&bytes, &ext, MAX_IMAGE_DIMENSION);
            let b64 = base64::engine::general_purpose::STANDARD.encode(&img_bytes);
            Some(format!("data:{mime};base64,{b64}"))
        })
        .await
        .ok()??;
        let mut cache = self.encoded_cache.lock().unwrap();
        if cache.len() > 64 {
            cache.clear();
        }
        cache.insert(key, (mtime, size, uri.clone()));
        Some(uri)
    }

    async fn video_data_uri(&self, full: &Path) -> Option<String> {
        let full = full.to_path_buf();
        let ext = full
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_else(|| "mp4".into());
        let bytes = tokio::task::spawn_blocking(move || std::fs::read(&full))
            .await
            .ok()?
            .ok()?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        Some(format!("data:video/{ext};base64,{b64}"))
    }

    fn endpoint(&self, model: &ModelConfig, is_anthropic: bool) -> String {
        if is_anthropic {
            let base = model.resolved_base_url();
            let trimmed = base.trim_end_matches('/');
            if base.contains("minimax") || base.contains("deepseek") || base.contains("moonshot") {
                let base_root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
                if base_root.ends_with("/anthropic") {
                    format!("{base_root}/v1/messages")
                } else {
                    format!("{base_root}/anthropic/v1/messages")
                }
            } else {
                let base_root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
                format!("{base_root}/v1/messages")
            }
        } else {
            format!(
                "{}/chat/completions",
                model.resolved_base_url().trim_end_matches('/')
            )
        }
    }

    fn timeout_for(&self, model: &ModelConfig) -> u64 {
        model
            .request_timeout_secs
            .unwrap_or(self.timeout_secs)
            .max(1)
    }

    async fn call_vision(
        &self,
        model: &ModelConfig,
        is_anthropic: bool,
        body: &Value,
        auth_name: &str,
        auth_val: &str,
        anthropic_ver: &str,
    ) -> Result<String> {
        let endpoint = self.endpoint(model, is_anthropic);
        let timeout_secs = self.timeout_for(model);
        let retries = self.max_retries;
        let _permit = self.semaphore.acquire().await.map_err(|e| {
            crate::error::AacodeError::Other(format!("multimodal semaphore closed: {e}"))
        })?;
        let mut last_err: Option<crate::error::AacodeError> = None;
        for attempt in 0..=retries {
            match self
                .call_vision_once(
                    &endpoint,
                    body,
                    auth_name,
                    auth_val,
                    anthropic_ver,
                    is_anthropic,
                    timeout_secs,
                )
                .await
            {
                Ok(text) => return Ok(text),
                Err(err) => {
                    let retryable = is_retryable_error(&err);
                    if attempt >= retries || !retryable {
                        return Err(err);
                    }
                    last_err = Some(err);
                }
            }
            let wait_ms = (500u64.saturating_mul((attempt + 1) as u64)).min(2000);
            tokio::time::sleep(Duration::from_millis(wait_ms)).await;
        }
        Err(last_err.unwrap_or_else(|| {
            crate::error::AacodeError::Network("multimodal request failed".into())
        }))
    }

    async fn call_vision_once(
        &self,
        endpoint: &str,
        body: &Value,
        auth_name: &str,
        auth_val: &str,
        anthropic_ver: &str,
        is_anthropic: bool,
        timeout_secs: u64,
    ) -> Result<String> {
        let client = self.get_or_init_http_client(timeout_secs)?;
        let fut = async {
            let mut req = client
                .post(endpoint)
                .header(auth_name, auth_val)
                .header("Content-Type", "application/json");
            if !anthropic_ver.is_empty() {
                req = req.header("anthropic-version", anthropic_ver);
            }
            let resp = req.json(body).send().await.map_err(|e| {
                crate::error::AacodeError::Network(format!("vision: {}", error_chain_display(&e)))
            })?;
            if !resp.status().is_success() {
                let code = resp.status().as_u16();
                let msg = resp.text().await.unwrap_or_default();
                return Err(crate::error::AacodeError::Api(format!(
                    "vision HTTP {code}: {}",
                    truncate(&msg, 300)
                )));
            }
            let v: Value = resp.json().await.map_err(|e| {
                crate::error::AacodeError::Network(format!(
                    "vision response: {}",
                    error_chain_display(&e)
                ))
            })?;
            Ok(extract_text(&v, is_anthropic))
        };
        tokio::time::timeout(Duration::from_secs(timeout_secs), fut)
            .await
            .map_err(|_| crate::error::AacodeError::Network("vision request timed out".into()))?
    }

    async fn vision_chat(&self, prompt: &str, image_paths: &[&str]) -> Result<String> {
        let model = self.require_model()?;
        if !self.supports_image() {
            return Err(crate::error::AacodeError::Config(format!(
                "Current model {} does not support image understanding",
                model.name
            )));
        }
        for p in image_paths {
            self.validate_file(p, "image")?;
        }
        let is_anthropic = model.gateway == Gateway::Anthropic;
        let (body, auth_name, auth_val, anthropic_ver) = if is_anthropic {
            self.build_anthropic_body(model, prompt, image_paths)
                .await?
        } else {
            self.build_openai_body(model, prompt, image_paths).await?
        };
        self.call_vision(
            model,
            is_anthropic,
            &body,
            &auth_name,
            &auth_val,
            &anthropic_ver,
        )
        .await
    }

    async fn video_chat(&self, prompt: &str, video_path: &str) -> Result<String> {
        let model = self.require_model()?;
        if !self.supports_video() {
            return Err(crate::error::AacodeError::Config(format!(
                "Current model {} does not support video understanding",
                model.name
            )));
        }
        let full = self.validate_file(video_path, "video")?;
        if model.gateway == Gateway::Anthropic {
            return Err(crate::error::AacodeError::Config(
                "Anthropic gateway does not support video input".into(),
            ));
        }
        let api_key = model
            .api_key
            .clone()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| {
                crate::error::AacodeError::Config("multimodal api key missing".into())
            })?;
        let uri = self.video_data_uri(&full).await.ok_or_else(|| {
            crate::error::AacodeError::Io(format!("cannot read video: {video_path}"))
        })?;
        let body = json!({
            "model": model.name,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "video_url", "video_url": {"url": uri}}
            ]}],
            "max_tokens": model.max_tokens
        });
        self.call_vision(
            model,
            false,
            &body,
            "Authorization",
            &format!("Bearer {api_key}"),
            "",
        )
        .await
    }

    async fn build_openai_body(
        &self,
        model: &ModelConfig,
        prompt: &str,
        image_paths: &[&str],
    ) -> Result<(Value, String, String, String)> {
        let api_key = model
            .api_key
            .clone()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| {
                crate::error::AacodeError::Config("multimodal api key missing".into())
            })?;
        let mut parts: Vec<Value> = vec![json!({"type":"text","text":prompt})];
        for p in image_paths {
            match self.image_data_uri(p).await {
                Some(uri) => parts.push(json!({"type":"image_url","image_url":{"url":uri}})),
                None => {
                    return Err(crate::error::AacodeError::Io(format!(
                        "cannot read image: {p}"
                    )))
                }
            }
        }
        let body = json!({"model":model.name,"messages":[{"role":"user","content":parts}],"max_tokens":model.max_tokens});
        Ok((
            body,
            "Authorization".into(),
            format!("Bearer {api_key}"),
            String::new(),
        ))
    }

    async fn build_anthropic_body(
        &self,
        model: &ModelConfig,
        prompt: &str,
        image_paths: &[&str],
    ) -> Result<(Value, String, String, String)> {
        let api_key = model
            .api_key
            .clone()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| {
                crate::error::AacodeError::Config("multimodal api key missing".into())
            })?;
        let mut blocks: Vec<Value> = vec![json!({"type":"text","text":prompt})];
        for p in image_paths {
            let uri = self
                .image_data_uri(p)
                .await
                .ok_or_else(|| crate::error::AacodeError::Io(format!("cannot read image: {p}")))?;
            let (media_type, b64) = parse_data_uri(&uri);
            blocks.push(json!({"type":"image","source":{"type":"base64","media_type":media_type,"data":b64}}));
        }
        let body = json!({"model":model.name,"max_tokens":model.max_tokens,"messages":[{"role":"user","content":blocks}]});
        Ok((body, "x-api-key".into(), api_key, "2023-06-01".into()))
    }

    fn get_or_init_http_client(&self, timeout_secs: u64) -> Result<reqwest::Client> {
        let mut guard = self.clients.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = guard.get(&timeout_secs) {
            return Ok(c.clone());
        }
        let c = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SECS))
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .map_err(|e| crate::error::AacodeError::Network(e.to_string()))?;
        guard.insert(timeout_secs, c.clone());
        Ok(c)
    }
}

fn is_retryable_error(e: &crate::error::AacodeError) -> bool {
    let text = e.to_string().to_lowercase();
    [
        "timeout",
        "connection",
        "429",
        "rate limit",
        "500",
        "502",
        "503",
        "504",
        "temporar",
    ]
    .iter()
    .any(|m| text.contains(m))
}

/// Walk an error's source chain for full diagnostics (e.g. reqwest errors
/// whose Display only says "error sending request for url" while the real
/// cause — timeout / DNS / TLS — is buried in the source).
fn error_chain_display(e: &dyn std::error::Error) -> String {
    let mut s = e.to_string();
    let mut source = e.source();
    while let Some(src) = source {
        s.push_str(": ");
        s.push_str(&src.to_string());
        source = src.source();
    }
    s
}

fn parse_data_uri(uri: &str) -> (String, String) {
    if let Some(rest) = uri.strip_prefix("data:") {
        let parts: Vec<&str> = rest.splitn(2, ';').collect();
        let media = parts
            .first()
            .map(|s| s.to_string())
            .unwrap_or_else(|| "image/png".into());
        let b64 = parts
            .last()
            .map(|s| s.strip_prefix("base64,").unwrap_or(s))
            .unwrap_or(uri)
            .to_string();
        (media, b64)
    } else {
        ("image/png".into(), uri.to_string())
    }
}

fn extract_text(v: &Value, is_anthropic: bool) -> String {
    if is_anthropic {
        v["content"]
            .as_array()
            .and_then(|arr| {
                arr.iter()
                    .find_map(|b| b["text"].as_str().map(|s| s.to_string()))
            })
            .unwrap_or_default()
    } else {
        v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let h: String = s.chars().take(n).collect();
        format!("{h}...")
    }
}

fn split_paths(s: &str) -> Vec<&str> {
    s.split(',')
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect()
}

fn arg_str(args: &Value, keys: &[&str]) -> String {
    for k in keys {
        if let Some(v) = args.get(*k).and_then(|v| v.as_str()) {
            if !v.trim().is_empty() {
                return v.trim().to_string();
            }
        }
    }
    String::new()
}

pub struct UnderstandImageTool {
    pub ctx: MultimodalCtx,
}
#[async_trait::async_trait]
impl Tool for UnderstandImageTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "understand_image",
            "Understand image content - supports single or multiple images. Can be used to analyze screenshots, photos, design drafts, etc.",
            vec![
                ToolParameter::new("image_path", ParamType::String, true, "Image path(s), comma-separated", &["image", "path", "file"]),
                ToolParameter::new("prompt", ParamType::String, false, "What to ask about the image", &["question", "query"]),
            ],
        )
    }
    async fn call(&self, args: &Value, _c: &AtomicBool) -> Result<String> {
        let paths_s = arg_str(args, &["image_path", "image", "path", "file"]);
        if paths_s.is_empty() {
            return Ok(json!({"success":false,"error":"no image_path"}).to_string());
        }
        let prompt = args
            .get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("Please describe the content of this image in detail");
        let paths = split_paths(&paths_s);
        match self.ctx.vision_chat(prompt, &paths).await {
            Ok(desc) => Ok(json!({
                "success": true,
                "description": desc,
                "images_count": paths.len(),
                "images": paths,
            })
            .to_string()),
            Err(e) => Ok(json!({"success":false,"error":e.to_string()}).to_string()),
        }
    }
}

pub struct UnderstandVideoTool {
    pub ctx: MultimodalCtx,
}
#[async_trait::async_trait]
impl Tool for UnderstandVideoTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "understand_video",
            "Understand video content - analyze scenes, characters, actions, etc. in the video.",
            vec![
                ToolParameter::new(
                    "video_path",
                    ParamType::String,
                    true,
                    "Video file path",
                    &["video", "path", "file"],
                ),
                ToolParameter::new(
                    "prompt",
                    ParamType::String,
                    false,
                    "What happened in the video?",
                    &["question", "query"],
                ),
            ],
        )
    }
    async fn call(&self, args: &Value, _c: &AtomicBool) -> Result<String> {
        let path = arg_str(args, &["video_path", "video", "path", "file"]);
        if path.is_empty() {
            return Ok(json!({"success":false,"error":"no video_path"}).to_string());
        }
        let prompt = args.get("prompt").and_then(|v| v.as_str())
            .unwrap_or("Please describe the content of this video in detail, including scenes, characters, actions, etc.");
        match self.ctx.video_chat(prompt, &path).await {
            Ok(desc) => Ok(json!({
                "success": true,
                "description": desc,
                "video": self.ctx.resolve_path(&path).to_string_lossy(),
            })
            .to_string()),
            Err(e) => Ok(json!({"success":false,"error":e.to_string()}).to_string()),
        }
    }
}

pub struct UnderstandUiDesignTool {
    pub ctx: MultimodalCtx,
}
#[async_trait::async_trait]
impl Tool for UnderstandUiDesignTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "understand_ui_design",
            "Analyze UI design mockups/screenshots and generate frontend code.",
            vec![
                ToolParameter::new(
                    "design_path",
                    ParamType::String,
                    true,
                    "Design image path(s), comma-separated",
                    &["design", "image", "path", "file"],
                ),
                ToolParameter::new(
                    "prompt",
                    ParamType::String,
                    false,
                    "How to analyze this design",
                    &["question", "focus"],
                ),
                ToolParameter::new(
                    "generate_code",
                    ParamType::Boolean,
                    false,
                    "Whether to generate frontend code (default true)",
                    &["code", "html"],
                ),
            ],
        )
    }
    async fn call(&self, args: &Value, _c: &AtomicBool) -> Result<String> {
        let design_s = arg_str(args, &["design_path", "design", "image", "path", "file"]);
        if design_s.is_empty() {
            return Ok(json!({"success":false,"error":"no design_path"}).to_string());
        }
        let gen_code = args
            .get("generate_code")
            .or_else(|| args.get("code"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let base = args.get("prompt").and_then(|v| v.as_str())
            .unwrap_or("Please analyze this UI design in detail, describe the layout, colors, components, etc., and try to generate corresponding HTML/CSS code");
        let prompt = if gen_code {
            format!("{base}\n\nPlease output the analysis result in the following format:\n\n## UI Analysis\n1. Overall layout:\n2. Color scheme:\n3. Typography:\n4. Components:\n5. Responsive design:\n\n## Frontend Code\nPlease generate corresponding HTML/CSS code (use pure CSS, no frameworks):\n```html\n<!-- Complete code -->\n```")
        } else {
            base.to_string()
        };
        let paths = split_paths(&design_s);
        match self.ctx.vision_chat(&prompt, &paths).await {
            Ok(desc) => Ok(json!({
                "success": true,
                "analysis": desc,
                "description": desc,
                "designs_count": paths.len(),
                "designs": paths,
                "code_generated": gen_code,
            })
            .to_string()),
            Err(e) => Ok(json!({"success":false,"error":e.to_string()}).to_string()),
        }
    }
}

pub struct ImageConsistencyTool {
    pub ctx: MultimodalCtx,
}
#[async_trait::async_trait]
impl Tool for ImageConsistencyTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "analyze_image_consistency",
            "Analyze consistency across multiple images (people or objects).",
            vec![
                ToolParameter::new(
                    "image_paths",
                    ParamType::String,
                    true,
                    "Comma-separated image paths (at least 2)",
                    &["images", "paths", "files", "image_path"],
                ),
                ToolParameter::new(
                    "prompt",
                    ParamType::String,
                    false,
                    "What aspect to check",
                    &["question", "aspect"],
                ),
            ],
        )
    }
    async fn call(&self, args: &Value, _c: &AtomicBool) -> Result<String> {
        let paths_s = arg_str(
            args,
            &["image_paths", "images", "paths", "files", "image_path"],
        );
        let paths = split_paths(&paths_s);
        if paths.len() < 2 {
            return Ok(json!({"success":false,"error":"At least two images are required for consistency analysis"}).to_string());
        }
        let base = args.get("prompt").and_then(|v| v.as_str())
            .unwrap_or("Please analyze the similarity of people in these images and determine if they are the same person");
        let prompt = format!("{base}\n\nPlease analyze the consistency of these images:\n1. If they are images of people, determine if facial features, clothing, scenes, etc. are consistent\n2. If they are images of objects, analyze if style, color, features, etc. are consistent\n3. Provide a similarity score (0-100%) and detailed analysis");
        match self.ctx.vision_chat(&prompt, &paths).await {
            Ok(desc) => Ok(json!({
                "success": true,
                "analysis": desc,
                "description": desc,
                "images_count": paths.len(),
                "images": paths,
            })
            .to_string()),
            Err(e) => Ok(json!({"success":false,"error":e.to_string()}).to_string()),
        }
    }
}

pub struct ReadImageTool {
    pub project_path: PathBuf,
    pub main_model: ModelConfig,
}

fn lexical_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[async_trait::async_trait]
impl Tool for ReadImageTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "read_image",
            "Load a project image into the current model context for direct inspection (not via the configured vision model). Requires the routed main model and provider to support image input in tool results; if unavailable, use understand_image for a text description.",
            vec![ToolParameter::new(
                "image_path",
                ParamType::String,
                true,
                "Project image path, e.g. 'attachments/screenshot.png'",
                &["image", "path", "file"],
            )],
        )
    }
    async fn call(&self, args: &Value, _c: &AtomicBool) -> Result<String> {
        if !self.main_model.multimodal {
            return Ok("read_image is unavailable for the current routed model: it does not declare image input. Use understand_image(image_path=...) for a text description.".to_string());
        }
        let path = arg_str(args, &["image_path", "image", "path", "file"]);
        if path.is_empty() {
            return Ok("read_image requires image_path.".to_string());
        }
        let candidate = {
            let p = PathBuf::from(&path);
            if p.is_absolute() {
                p
            } else {
                self.project_path.join(p)
            }
        };
        let root_lexical = lexical_normalize(&self.project_path);
        let candidate_lexical = lexical_normalize(&candidate);
        if !candidate_lexical.starts_with(&root_lexical) {
            return Ok("read_image path must stay inside the project directory.".to_string());
        }
        let Ok(full) = std::fs::canonicalize(&candidate) else {
            return Ok(format!("read_image file not found: {path}"));
        };
        let root = std::fs::canonicalize(&self.project_path).unwrap_or(root_lexical);
        if !full.starts_with(&root) {
            return Ok("read_image path must stay inside the project directory.".to_string());
        }
        let meta = match std::fs::metadata(&full) {
            Ok(m) => m,
            Err(_) => return Ok(format!("read_image file not found: {path}")),
        };
        if !meta.is_file() {
            return Ok(format!("read_image file not found: {path}"));
        }
        let size = meta.len();
        if size == 0 {
            return Ok("read_image failed: image file is empty".to_string());
        }
        let max_size = self
            .main_model
            .max_image_size
            .filter(|v| *v > 0)
            .unwrap_or(MAX_IMAGE_BYTES);
        if size > max_size {
            return Ok(format!(
                "read_image failed: File too large: {:.1}MB, max supported: {:.1}MB",
                size as f64 / (1024.0 * 1024.0),
                max_size as f64 / (1024.0 * 1024.0)
            ));
        }
        let ext = full
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let allowed_formats: Vec<String> = match self
            .main_model
            .supported_formats
            .as_ref()
            .and_then(|v| v.get("images"))
            .and_then(|v| v.as_array())
        {
            Some(arr) => arr
                .iter()
                .filter_map(|x| x.as_str())
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect(),
            None => IMAGE_EXTS.iter().map(|s| format!(".{s}")).collect(),
        };
        let ext_dot = format!(".{ext}");
        if !allowed_formats.iter().any(|e| e == &ext_dot) {
            return Ok(format!(
                "read_image failed: Unsupported file format: {ext_dot}, supported formats: {}",
                allowed_formats.join(", ")
            ));
        }
        let rel = full
            .strip_prefix(&root)
            .unwrap_or(&full)
            .to_string_lossy()
            .replace('\\', "/");
        if rel.contains(['[', ']', '\n', '\r']) {
            return Ok(
                "read_image failed: image path cannot contain '[', ']', or newlines".to_string(),
            );
        }
        Ok(format!("[[aacode-read-image:{rel}]]"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_chain_display_single() {
        let e = std::io::Error::new(std::io::ErrorKind::TimedOut, "operation timed out");
        let out = error_chain_display(&e);
        assert!(out.contains("operation timed out"));
    }

    #[test]
    fn error_chain_display_source_chain() {
        let inner = std::io::Error::new(std::io::ErrorKind::TimedOut, "operation timed out");
        let outer = std::io::Error::new(std::io::ErrorKind::Other, inner);
        let out = error_chain_display(&outer);
        assert!(
            out.contains("operation timed out"),
            "must include source: {out}"
        );
    }

    #[test]
    fn error_chain_no_source() {
        let e = std::io::Error::new(std::io::ErrorKind::NotFound, "file not found");
        let out = error_chain_display(&e);
        assert_eq!(out, "file not found");
    }

    #[test]
    fn truncate_short_enough() {
        assert_eq!(truncate("hi", 10), "hi");
    }

    #[test]
    fn truncate_too_long() {
        let s = "0123456789".repeat(5);
        let out = truncate(&s, 5);
        assert!(out.len() <= 10);
        assert!(out.ends_with("..."));
    }

    #[test]
    fn split_paths_empty() {
        assert!(split_paths("").is_empty());
    }

    #[test]
    fn split_paths_multiple() {
        let v = split_paths("a.jpg, b.png , c.gif");
        assert_eq!(v, vec!["a.jpg", "b.png", "c.gif"]);
    }

    // ── prepare_image tests ──────────────────────────────────────────

    fn make_test_rgba(w: u32, h: u32) -> Vec<u8> {
        let mut img = image::RgbaImage::new(w, h);
        // fill with a simple gradient so it's not blank
        for (x, _y, px) in img.enumerate_pixels_mut() {
            *px = image::Rgba([(x % 256) as u8, 128, 200, 255]);
        }
        let mut buf = Vec::new();
        let enc = image::codecs::png::PngEncoder::new(&mut buf);
        enc.write_image(&img, w, h, image::ExtendedColorType::Rgba8)
            .unwrap();
        buf
    }

    #[test]
    fn prepare_image_resizes_large_photo() {
        let png = make_test_rgba(2048, 1536);
        let (out, mime) = prepare_image(&png, "jpg", MAX_IMAGE_DIMENSION);
        assert_eq!(mime, "image/jpeg");
        // Verify short side is ≤ max_dim after resize
        let decoded = image::load_from_memory(&out).unwrap();
        let (w, h) = decoded.dimensions();
        assert_eq!(w.min(h), MAX_IMAGE_DIMENSION);
    }

    #[test]
    fn prepare_image_resizes_large_screenshot() {
        let png = make_test_rgba(3000, 4000);
        let (out, mime) = prepare_image(&png, "png", MAX_IMAGE_DIMENSION);
        assert_eq!(mime, "image/png");
        let decoded = image::load_from_memory(&out).unwrap();
        let (w, h) = decoded.dimensions();
        assert_eq!(w.min(h), MAX_IMAGE_DIMENSION);
    }

    #[test]
    fn prepare_image_small_unchanged() {
        let png = make_test_rgba(200, 150);
        let (out, mime) = prepare_image(&png, "png", MAX_IMAGE_DIMENSION);
        assert_eq!(mime, "image/png");
        assert_eq!(out, png, "small image must be returned unchanged");
    }

    #[test]
    fn prepare_image_gif_untouched() {
        let png = make_test_rgba(2000, 2000);
        let (out, mime) = prepare_image(&png, "gif", MAX_IMAGE_DIMENSION);
        assert_eq!(mime, "image/gif");
        assert_eq!(out, png, "GIF must be returned unchanged");
    }

    #[test]
    fn prepare_image_invalid_bytes_fallback() {
        let garbage = b"not an image at all";
        let (out, mime) = prepare_image(garbage, "jpg", MAX_IMAGE_DIMENSION);
        assert_eq!(mime, "image/jpeg");
        assert_eq!(
            out,
            garbage.as_slice(),
            "invalid bytes must fall back to original"
        );
    }

    #[test]
    fn prepare_image_webp_to_jpeg() {
        let png = make_test_rgba(3000, 2000);
        let (out, mime) = prepare_image(&png, "webp", MAX_IMAGE_DIMENSION);
        assert_eq!(mime, "image/jpeg");
        let decoded = image::load_from_memory(&out).unwrap();
        let (w, h) = decoded.dimensions();
        assert_eq!(w.min(h), MAX_IMAGE_DIMENSION);
    }

    // ── parity tests ───────────────────────────────────────────────
    fn test_ctx(model: ModelConfig, dir: PathBuf) -> MultimodalCtx {
        MultimodalCtx::with_limits(Some(model), dir, 30, 2, 1)
    }

    fn tiny_png(dir: &Path) -> PathBuf {
        let p = dir.join("tiny.png");
        std::fs::write(&p, make_test_rgba(8, 8)).unwrap();
        p
    }

    #[test]
    fn capabilities_report_model_flags() {
        let dir = std::env::temp_dir();
        let m = ModelConfig {
            multimodal: true,
            video: true,
            audio: true,
            pdf: true,
            ..Default::default()
        };
        let caps = test_ctx(m, dir).capabilities();
        assert_eq!(caps["image"], true);
        assert_eq!(caps["video"], true);
        assert_eq!(caps["audio"], true);
        assert_eq!(caps["pdf"], true);
    }

    #[test]
    fn validate_image_rejects_unsupported_and_large() {
        let dir = std::env::temp_dir().join(format!("aacode_mm_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = test_ctx(ModelConfig::default(), dir.clone());
        let bad = dir.join("x.txt");
        std::fs::write(&bad, b"hello").unwrap();
        let err = ctx
            .validate_file(bad.to_str().unwrap(), "image")
            .unwrap_err()
            .to_string();
        assert!(err.contains("Unsupported file format"), "{err}");
        let missing = ctx
            .validate_file("missing.png", "image")
            .unwrap_err()
            .to_string();
        assert!(missing.contains("File not found"), "{missing}");
    }

    #[tokio::test]
    async fn image_rejected_without_capability() {
        let dir = std::env::temp_dir().join(format!("aacode_mm_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = tiny_png(&dir);
        let ctx = test_ctx(
            ModelConfig {
                multimodal: false,
                ..Default::default()
            },
            dir,
        );
        let err = ctx
            .vision_chat("hi", &[png.to_str().unwrap()])
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("does not support image understanding"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn video_rejected_without_capability_or_on_anthropic() {
        let dir = std::env::temp_dir().join(format!("aacode_mm_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let video = dir.join("v.mp4");
        std::fs::write(&video, b"fake").unwrap();
        let ctx = test_ctx(ModelConfig::default(), dir.clone());
        let err = ctx
            .video_chat("hi", video.to_str().unwrap())
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("does not support video understanding"),
            "{err}"
        );
        let ctx = test_ctx(
            ModelConfig {
                gateway: Gateway::Anthropic,
                video: true,
                ..Default::default()
            },
            dir,
        );
        let err = ctx
            .video_chat("hi", video.to_str().unwrap())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not support video input"), "{err}");
    }

    #[tokio::test]
    async fn openai_body_contains_image_data_uri() {
        let dir = std::env::temp_dir().join(format!("aacode_mm_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = tiny_png(&dir);
        let model = ModelConfig {
            api_key: Some("k".into()),
            multimodal: true,
            ..Default::default()
        };
        let ctx = test_ctx(model.clone(), dir);
        let (body, _, auth, _) = ctx
            .build_openai_body(&model, "look", &[png.to_str().unwrap()])
            .await
            .unwrap();
        assert_eq!(auth, "Bearer k");
        assert_eq!(body["messages"][0]["content"][1]["type"], "image_url");
        assert!(body["messages"][0]["content"][1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));
    }

    #[test]
    fn validate_file_uses_per_model_format_and_size_overrides() {
        let dir = std::env::temp_dir().join(format!("aacode_mm_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = tiny_png(&dir);
        let model = ModelConfig {
            multimodal: true,
            max_image_size: Some(1),
            supported_formats: Some(json!({"images": [".jpg"]})),
            ..Default::default()
        };
        let ctx = test_ctx(model, dir);
        let err = ctx
            .validate_file(png.to_str().unwrap(), "image")
            .unwrap_err()
            .to_string();
        assert!(err.contains("Unsupported file format"), "{err}");
    }

    #[tokio::test]
    async fn image_cache_reuses_result_until_file_changes() {
        let dir = std::env::temp_dir().join(format!("aacode_mm_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = tiny_png(&dir);
        let ctx = test_ctx(
            ModelConfig {
                multimodal: true,
                ..Default::default()
            },
            dir,
        );
        let a = ctx.image_data_uri(png.to_str().unwrap()).await.unwrap();
        let b = ctx.image_data_uri(png.to_str().unwrap()).await.unwrap();
        assert_eq!(a, b);
        assert_eq!(ctx.encoded_cache.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn read_image_tool_matches_python_contract() {
        let dir = std::env::temp_dir().join(format!("aacode_ri_{}", uuid::Uuid::new_v4().simple()));
        let attach = dir.join("attachments");
        std::fs::create_dir_all(&attach).unwrap();
        std::fs::write(attach.join("pic.png"), b"fake-png").unwrap();
        let cancel = AtomicBool::new(false);

        let text_only = ReadImageTool {
            project_path: dir.clone(),
            main_model: ModelConfig {
                multimodal: false,
                ..Default::default()
            },
        };
        let err = text_only
            .call(&json!({"image_path": "attachments/pic.png"}), &cancel)
            .await
            .unwrap();
        assert_eq!(
            err,
            "read_image is unavailable for the current routed model: it does not declare image input. Use understand_image(image_path=...) for a text description."
        );
        let empty_arg = text_only.call(&json!({}), &cancel).await.unwrap();
        assert_eq!(empty_arg, "read_image is unavailable for the current routed model: it does not declare image input. Use understand_image(image_path=...) for a text description.");

        let tool = ReadImageTool {
            project_path: dir.clone(),
            main_model: ModelConfig {
                multimodal: true,
                ..Default::default()
            },
        };
        let ok = tool
            .call(&json!({"image_path": "attachments/pic.png"}), &cancel)
            .await
            .unwrap();
        assert_eq!(ok, "[[aacode-read-image:attachments/pic.png]]");

        let missing_arg = tool.call(&json!({}), &cancel).await.unwrap();
        assert_eq!(missing_arg, "read_image requires image_path.");
        let outside = dir.parent().unwrap().join("outside_read_image.png");
        std::fs::write(&outside, b"x").unwrap();
        let out = tool
            .call(&json!({"image_path": outside.to_str().unwrap()}), &cancel)
            .await
            .unwrap();
        assert_eq!(
            out,
            "read_image path must stay inside the project directory."
        );
        let missing = tool
            .call(&json!({"image_path": "attachments/nope.png"}), &cancel)
            .await
            .unwrap();
        assert_eq!(missing, "read_image file not found: attachments/nope.png");

        let bad = attach.join("pic.txt");
        std::fs::write(&bad, b"text").unwrap();
        let bad_out = tool
            .call(&json!({"image_path": "attachments/pic.txt"}), &cancel)
            .await
            .unwrap();
        assert_eq!(
            bad_out,
            "read_image failed: Unsupported file format: .txt, supported formats: .jpg, .jpeg, .png, .gif, .webp, .bmp"
        );

        let empty_file = attach.join("empty.png");
        std::fs::write(&empty_file, b"").unwrap();
        let empty_out = tool
            .call(&json!({"image_path": "attachments/empty.png"}), &cancel)
            .await
            .unwrap();
        assert_eq!(empty_out, "read_image failed: image file is empty");

        let custom = ReadImageTool {
            project_path: dir.clone(),
            main_model: ModelConfig {
                multimodal: true,
                supported_formats: Some(json!({"images": [".jpg"]})),
                max_image_size: Some(1024),
                ..Default::default()
            },
        };
        let custom_out = custom
            .call(&json!({"image_path": "attachments/pic.png"}), &cancel)
            .await
            .unwrap();
        assert_eq!(
            custom_out,
            "read_image failed: Unsupported file format: .png, supported formats: .jpg"
        );
        // Aliases match Python schema aliases.
        let alias = tool
            .call(&json!({"path": "attachments/pic.png"}), &cancel)
            .await
            .unwrap();
        assert_eq!(alias, "[[aacode-read-image:attachments/pic.png]]");
        let normalized = tool
            .call(
                &json!({"image_path": "attachments/../attachments/pic.png"}),
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(normalized, "[[aacode-read-image:attachments/pic.png]]");
    }

    #[tokio::test]
    async fn read_image_tool_schema_and_edge_errors() {
        let dir =
            std::env::temp_dir().join(format!("aacode_ri2_{}", uuid::Uuid::new_v4().simple()));
        let attach = dir.join("attachments");
        std::fs::create_dir_all(&attach).unwrap();
        let tool = ReadImageTool {
            project_path: dir.clone(),
            main_model: ModelConfig {
                multimodal: true,
                ..Default::default()
            },
        };
        let schema = tool.schema();
        assert_eq!(schema.name, "read_image");
        assert!(schema.description.contains("routed main model"));
        assert_eq!(schema.parameters.len(), 1);
        let p = &schema.parameters[0];
        assert_eq!(p.name, "image_path");
        assert_eq!(
            p.description,
            "Project image path, e.g. 'attachments/screenshot.png'"
        );
        assert_eq!(p.aliases, &["image", "path", "file"]);
        let cancel = AtomicBool::new(false);
        assert_eq!(
            tool.call(&json!({}), &cancel).await.unwrap(),
            "read_image requires image_path."
        );

        let big = attach.join("big.png");
        std::fs::write(&big, vec![b'x'; 2048]).unwrap();
        let small_limit = ReadImageTool {
            project_path: dir.clone(),
            main_model: ModelConfig {
                multimodal: true,
                max_image_size: Some(1024),
                ..Default::default()
            },
        };
        assert_eq!(
            small_limit
                .call(&json!({"image_path": "attachments/big.png"}), &cancel)
                .await
                .unwrap(),
            "read_image failed: File too large: 0.0MB, max supported: 0.0MB"
        );

        #[cfg(unix)]
        {
            let outside = dir
                .parent()
                .unwrap()
                .join(format!("outside_ri_{}.png", uuid::Uuid::new_v4().simple()));
            std::fs::write(&outside, b"outside").unwrap();
            let link = attach.join("escape.png");
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            assert_eq!(
                tool.call(&json!({"image_path": "attachments/escape.png"}), &cancel)
                    .await
                    .unwrap(),
                "read_image path must stay inside the project directory."
            );
        }
    }

    #[test]
    fn anthropic_vision_endpoint_does_not_double_anthropic_suffix() {
        let dir = std::env::temp_dir();
        let ctx = test_ctx(ModelConfig::default(), dir);
        let mut model = ModelConfig {
            gateway: Gateway::Anthropic,
            ..Default::default()
        };
        model.base_url = Some("https://api.deepseek.com/anthropic".into());
        assert_eq!(
            ctx.endpoint(&model, true),
            "https://api.deepseek.com/anthropic/v1/messages"
        );
        model.base_url = Some("https://api.deepseek.com/anthropic/v1".into());
        assert_eq!(
            ctx.endpoint(&model, true),
            "https://api.deepseek.com/anthropic/v1/messages"
        );
        model.base_url = Some("https://api.deepseek.com/v1".into());
        assert_eq!(
            ctx.endpoint(&model, true),
            "https://api.deepseek.com/anthropic/v1/messages"
        );
        model.base_url = Some("https://api.deepseek.com".into());
        assert_eq!(
            ctx.endpoint(&model, true),
            "https://api.deepseek.com/anthropic/v1/messages"
        );
        model.base_url = Some("https://api.anthropic.com".into());
        assert_eq!(
            ctx.endpoint(&model, true),
            "https://api.anthropic.com/v1/messages"
        );
    }

    #[tokio::test]
    async fn read_image_rejects_marker_unsafe_path_and_respects_lower_limit() {
        let dir =
            std::env::temp_dir().join(format!("aacode_ri3_{}", uuid::Uuid::new_v4().simple()));
        let attach = dir.join("attachments");
        std::fs::create_dir_all(&attach).unwrap();
        let bracket = attach.join("a[b].png");
        std::fs::write(&bracket, b"fake-png").unwrap();
        let tool = ReadImageTool {
            project_path: dir.clone(),
            main_model: ModelConfig {
                multimodal: true,
                ..Default::default()
            },
        };
        let cancel = AtomicBool::new(false);
        assert_eq!(
            tool.call(&json!({"image_path": "attachments/a[b].png"}), &cancel)
                .await
                .unwrap(),
            "read_image failed: image path cannot contain '[', ']', or newlines"
        );

        let img = attach.join("big.png");
        std::fs::write(&img, vec![b'x'; 16]).unwrap();
        let mut model = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        model.max_image_size = Some(4);
        let (_, images) = crate::llm::media::lower_read_image_markers(
            "[[aacode-read-image:attachments/big.png]]",
            &model,
            Some(&dir),
        );
        assert!(images.is_empty());
        model.max_image_size = Some(64);
        let (_, images) = crate::llm::media::lower_read_image_markers(
            "[[aacode-read-image:attachments/big.png]]",
            &model,
            Some(&dir),
        );
        assert_eq!(images.len(), 1);
    }
}
