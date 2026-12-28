// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! String-safe multimodal attachment markers and provider materialization.
//!
//! Persisted messages keep `content: String` with markers like
//! `[[aacode-attachment:image:attachments/x.png]]`. Only the request copy is
//! turned into native OpenAI/Anthropic content parts.

use base64::Engine as _;
use std::path::{Path, PathBuf};

use crate::config::{Gateway, ModelConfig};
use crate::llm::types::ChatMessage;
use serde_json::{json, Value};
use std::collections::HashSet;

const PREFIX: &str = "[[aacode-attachment:";
const READ_IMAGE_PREFIX: &str = "[[aacode-read-image:";
const KINDS: [&str; 4] = ["image", "video", "audio", "pdf"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Marker {
    pub kind: String,
    pub path: String,
    pub start: usize,
    pub end: usize,
}

pub fn parse_markers(content: &str) -> Vec<Marker> {
    if !content.contains(PREFIX) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cursor = 0;
    while let Some(rel) = content[cursor..].find(PREFIX) {
        let start = cursor + rel;
        let body_start = start + PREFIX.len();
        let Some(end_rel) = content[body_start..].find("]]") else {
            break;
        };
        let end = body_start + end_rel + 2;
        let body = &content[body_start..body_start + end_rel];
        if let Some((kind, path)) = body.split_once(':') {
            let kind = kind.trim().to_ascii_lowercase();
            if KINDS.contains(&kind.as_str()) && !path.trim().is_empty() {
                out.push(Marker {
                    kind,
                    path: path.trim().to_string(),
                    start,
                    end,
                });
            }
        }
        cursor = end;
    }
    out
}

pub fn has_markers(content: &str) -> bool {
    !parse_markers(content).is_empty()
}

/// Only a read_image (or call_tool(name=read_image)) result may carry media.
pub fn trusted_read_image_tool_call_ids(messages: &[ChatMessage]) -> HashSet<String> {
    let mut trusted = HashSet::new();
    for m in messages {
        if m.role != "assistant" {
            continue;
        }
        let Some(calls) = &m.tool_calls else { continue };
        for tc in calls {
            let called_read_image = tc.name == "read_image"
                || (tc.name == "call_tool"
                    && serde_json::from_str::<Value>(&tc.arguments)
                        .ok()
                        .and_then(|v| {
                            v.get("name")
                                .and_then(|n| n.as_str())
                                .map(|n| n == "read_image")
                        })
                        .unwrap_or(false));
            if called_read_image {
                trusted.insert(tc.id.clone());
            }
        }
    }
    trusted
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

/// Replace read_image tool-result markers with absolute project paths in the
/// request view (persisted session keeps the relative marker). Paths that
/// escape the project are neutralized so the provider adapter never reads them.
pub fn resolve_read_image_markers(content: &str, project: &Path) -> String {
    if !content.contains(READ_IMAGE_PREFIX) {
        return content.to_string();
    }
    let mut out = String::with_capacity(content.len() + 64);
    let mut cursor = 0;
    while let Some(rel) = content[cursor..].find(READ_IMAGE_PREFIX) {
        let start = cursor + rel;
        let body_start = start + READ_IMAGE_PREFIX.len();
        let Some(end_rel) = content[body_start..].find("]]") else {
            break;
        };
        let end = body_start + end_rel + 2;
        let raw = content[body_start..body_start + end_rel].trim();
        out.push_str(&content[cursor..start]);
        let p = PathBuf::from(raw);
        let candidate = if p.is_absolute() { p } else { project.join(p) };
        let root_lexical = lexical_normalize(project);
        let candidate_lexical = lexical_normalize(&candidate);
        let mut safe_path: Option<PathBuf> = None;
        if candidate_lexical.starts_with(&root_lexical)
            && !raw.is_empty()
            && !raw.contains(['[', ']', '\n', '\r'])
        {
            match std::fs::canonicalize(&candidate) {
                Ok(full) => {
                    let root = std::fs::canonicalize(project).unwrap_or(root_lexical);
                    if full.starts_with(&root) {
                        safe_path = Some(full);
                    }
                }
                Err(_) => {
                    safe_path = Some(candidate_lexical);
                }
            }
        }
        if let Some(path) = safe_path {
            out.push_str(&format!("[[aacode-read-image:{}]]", path.to_string_lossy()));
        } else {
            out.push_str(&format!("[read_image unavailable: {raw}]"));
        }
        cursor = end;
    }
    out.push_str(&content[cursor..]);
    out
}

/// Lower read_image markers in a tool result into a text placeholder plus
/// (optionally) image payloads. Persisted content is untouched.
pub fn lower_read_image_markers(
    content: &str,
    model: &ModelConfig,
    project: Option<&Path>,
) -> (String, Vec<(String, String)>) {
    if !content.contains(READ_IMAGE_PREFIX) {
        return (content.to_string(), Vec::new());
    }
    let mut out = String::with_capacity(content.len());
    let mut images = Vec::new();
    let mut cursor = 0;
    while let Some(rel) = content[cursor..].find(READ_IMAGE_PREFIX) {
        let start = cursor + rel;
        let body_start = start + READ_IMAGE_PREFIX.len();
        let Some(end_rel) = content[body_start..].find("]]") else {
            break;
        };
        let end = body_start + end_rel + 2;
        let path = content[body_start..body_start + end_rel].trim().to_string();
        out.push_str(&content[cursor..start]);
        out.push_str(&format!("[Image loaded by read_image: {path}]"));
        if model.multimodal {
            let max_image = model.max_image_size.filter(|v| *v > 0);
            if let Some((mime, data)) = read_attachment(&path, "image", project, max_image) {
                images.push((mime, data));
            }
        }
        cursor = end;
    }
    out.push_str(&content[cursor..]);
    (out, images)
}

/// Default React model-view renderer: attachment markers become neutral text
/// references only. No base64/native media is injected automatically; the
/// model autonomously decides whether to call multimodal tools.
pub fn render_for_model(content: &str) -> String {
    let markers = parse_markers(content);
    if markers.is_empty() {
        return content.to_string();
    }
    let mut out = String::with_capacity(content.len());
    let mut cursor = 0;
    for marker in markers {
        out.push_str(&content[cursor..marker.start]);
        out.push_str(&format!("[Attached {}: {}]", marker.kind, marker.path));
        cursor = marker.end;
    }
    out.push_str(&content[cursor..]);
    out
}

/// Replace relative attachment paths in marker strings with paths relative to
/// the project (prefixed). The persisted string is untouched; callers pass a
/// cloned request view. We keep the path relative and resolve it at read time
/// via the `project_path` variant of materialize; this function therefore only
/// normalizes backslashes and strips control chars.
pub fn normalize_marker_paths(messages: &mut [crate::llm::types::ChatMessage]) {
    for m in messages {
        if m.role == "user" && m.content.contains(PREFIX) {
            m.content = normalize_content(&m.content);
        }
    }
}

pub fn absolutize_markers(content: &str, project: &Path) -> String {
    let markers = parse_markers(content);
    if markers.is_empty() {
        return content.to_string();
    }
    let mut out = String::with_capacity(content.len() + 64);
    let mut cursor = 0;
    for marker in markers {
        out.push_str(&content[cursor..marker.start]);
        let p = PathBuf::from(&marker.path);
        let resolved = if p.is_absolute() { p } else { project.join(p) };
        out.push_str(&format!(
            "[[aacode-attachment:{}:{}]]",
            marker.kind,
            resolved.to_string_lossy()
        ));
        cursor = marker.end;
    }
    out.push_str(&content[cursor..]);
    out
}

fn normalize_content(content: &str) -> String {
    let markers = parse_markers(content);
    if markers.is_empty() {
        return content.to_string();
    }
    let mut out = String::with_capacity(content.len());
    let mut cursor = 0;
    for marker in markers {
        out.push_str(&content[cursor..marker.start]);
        let clean = marker.path.replace(['\n', '\r'], "");
        out.push_str(&format!("{PREFIX}{}:{}]]", marker.kind, clean));
        cursor = marker.end;
    }
    out.push_str(&content[cursor..]);
    out
}

fn max_bytes(kind: &str) -> u64 {
    match kind {
        "image" => 10 * 1024 * 1024,
        "video" => 100 * 1024 * 1024,
        "audio" => 50 * 1024 * 1024,
        "pdf" => 50 * 1024 * 1024,
        _ => 10 * 1024 * 1024,
    }
}

fn mime_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("png") => "image/png",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("bmp") => "image/bmp",
        Some("mp4") => "video/mp4",
        Some("webm") => "video/webm",
        Some("mov") => "video/quicktime",
        Some("mkv") => "video/x-matroska",
        Some("avi") => "video/x-msvideo",
        Some("mp3") => "audio/mpeg",
        Some("wav") => "audio/wav",
        Some("m4a") => "audio/mp4",
        Some("ogg") => "audio/ogg",
        Some("pdf") => "application/pdf",
        _ => "application/octet-stream",
    }
}

fn read_attachment(
    path: &str,
    kind: &str,
    project_path: Option<&Path>,
    max_override: Option<u64>,
) -> Option<(String, String)> {
    let p = PathBuf::from(path);
    // Security policy: when a project root is known, attachment files must
    // resolve inside that project (canonicalized, so `..`/symlink escapes fail).
    // Absolute paths outside the project are rejected and fall back to text.
    let candidate = if p.is_absolute() {
        p
    } else if let Some(project) = project_path {
        project.join(p)
    } else {
        std::env::current_dir().ok()?.join(p)
    };
    let resolved = std::fs::canonicalize(&candidate).ok()?;
    if let Some(project) = project_path {
        let root = std::fs::canonicalize(project).ok()?;
        if !resolved.starts_with(&root) {
            return None;
        }
    }
    if !resolved.is_file() {
        return None;
    }
    let meta = std::fs::metadata(&resolved).ok()?;
    let limit = max_override
        .filter(|v| *v > 0)
        .unwrap_or_else(|| max_bytes(kind));
    if meta.len() == 0 || meta.len() > limit {
        return None;
    }
    let bytes = std::fs::read(&resolved).ok()?;
    let mime = mime_for(&resolved).to_string();
    Some((
        mime,
        base64::engine::general_purpose::STANDARD.encode(bytes),
    ))
}

fn model_supports(model: &ModelConfig, kind: &str) -> bool {
    match kind {
        "image" => model.multimodal,
        "video" => model.video,
        "audio" => model.audio,
        "pdf" => model.pdf,
        _ => false,
    }
}

fn parts_with_text_fallback(content: &str, fallback: String) -> Value {
    let _ = content;
    Value::String(fallback)
}

/// Materialize one content string into an OpenAI-compatible content value.
pub fn materialize_openai(model: &ModelConfig, content: &str, project: Option<&Path>) -> Value {
    materialize(model, content, project, Gateway::Openai)
}

/// Materialize one content string into an Anthropic-compatible content value.
pub fn materialize_anthropic(model: &ModelConfig, content: &str, project: Option<&Path>) -> Value {
    materialize(model, content, project, Gateway::Anthropic)
}

fn materialize(
    model: &ModelConfig,
    content: &str,
    project: Option<&Path>,
    gateway: Gateway,
) -> Value {
    let markers = parse_markers(content);
    if markers.is_empty() {
        return Value::String(content.to_string());
    }
    let mut parts: Vec<Value> = Vec::new();
    let mut cursor = 0;
    let mut changed = false;
    let push_text = |parts: &mut Vec<Value>, text: &str| {
        if text.is_empty() {
            return;
        }
        if let Some(last) = parts.last_mut() {
            if last.get("type").and_then(Value::as_str) == Some("text") {
                if let Some(obj) = last.as_object_mut() {
                    let prev = obj
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    obj.insert("text".into(), Value::String(format!("{prev}{text}")));
                    return;
                }
            }
        }
        parts.push(json!({"type": "text", "text": text}));
    };
    for marker in markers {
        let text = &content[cursor..marker.start];
        push_text(&mut parts, text);
        let kind = marker.kind.as_str();
        let placeholder = format!("[Attached {kind}: {}]", marker.path);
        if !model_supports(model, kind) {
            push_text(&mut parts, &placeholder);
            cursor = marker.end;
            continue;
        }
        let Some((mime, data)) = read_attachment(&marker.path, kind, project, None) else {
            push_text(&mut parts, &placeholder);
            cursor = marker.end;
            continue;
        };
        match gateway {
            Gateway::Anthropic => match kind {
                "image" => {
                    parts.push(json!({
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime, "data": data}
                    }));
                    changed = true;
                }
                "pdf" => {
                    parts.push(json!({
                        "type": "document",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": data}
                    }));
                    changed = true;
                }
                _ => push_text(&mut parts, &placeholder),
            },
            Gateway::Openai => match kind {
                "image" => {
                    parts.push(json!({
                        "type": "image_url",
                        "image_url": {"url": format!("data:{mime};base64,{data}")}
                    }));
                    changed = true;
                }
                "video" => {
                    parts.push(json!({
                        "type": "video_url",
                        "video_url": {"url": format!("data:{mime};base64,{data}")}
                    }));
                    changed = true;
                }
                _ => push_text(&mut parts, &placeholder),
            },
        }
        cursor = marker.end;
    }
    push_text(&mut parts, &content[cursor..]);
    if !changed {
        let fallback: String = parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect();
        return parts_with_text_fallback(content, fallback);
    }
    Value::Array(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    fn tmp_file(name: &str, bytes: &[u8]) -> (PathBuf, String) {
        let d = std::env::temp_dir().join(format!(
            "aacode_media_{}_{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, bytes).unwrap();
        (d, p.to_string_lossy().to_string())
    }

    #[test]
    fn no_marker_content_is_string_unchanged() {
        let m = ModelConfig::default();
        assert_eq!(
            materialize_openai(&m, "hello", None),
            Value::String("hello".into())
        );
    }

    #[test]
    fn image_marker_materializes_for_vision_model_only() {
        let (dir, path) = tmp_file("a.png", b"pngdata");
        let content = format!("look [[aacode-attachment:image:{}]]", path);
        let mut m = ModelConfig::default();
        m.multimodal = true;
        let v = materialize_openai(&m, &content, Some(&dir));
        let arr = v.as_array().unwrap();
        assert_eq!(arr[0]["type"], "text");
        assert_eq!(arr[1]["type"], "image_url");
        assert!(arr[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));
        m.multimodal = false;
        let v = materialize_openai(&m, &content, Some(&dir));
        assert!(v.as_str().unwrap().contains("[Attached image:"));
    }

    #[test]
    fn anthropic_pdf_marker_uses_document_block() {
        let (dir, path) = tmp_file("a.pdf", b"%PDF");
        let content = format!("[[aacode-attachment:pdf:{}]]", path);
        let mut m = ModelConfig::default();
        m.gateway = Gateway::Anthropic;
        m.pdf = true;
        let v = materialize_anthropic(&m, &content, Some(&dir));
        let arr = v.as_array().unwrap();
        assert_eq!(arr[0]["type"], "document");
        assert_eq!(arr[0]["source"]["media_type"], "application/pdf");
    }

    #[test]
    fn render_for_model_is_text_only_without_base64() {
        let content = "look [[aacode-attachment:image:attachments/x.png]]";
        let out = render_for_model(content);
        assert_eq!(out, "look [Attached image: attachments/x.png]");
        assert!(!out.contains("base64"));
        assert!(!out.contains("[[aacode-attachment:"));
        assert_eq!(render_for_model("plain"), "plain");
    }

    #[test]
    fn marker_outside_project_is_rejected_to_text_placeholder() {
        let inside_dir =
            std::env::temp_dir().join(format!("aacode_proj_{}", uuid::Uuid::new_v4().simple()));
        let outside_dir =
            std::env::temp_dir().join(format!("aacode_out_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&inside_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside = outside_dir.join("secret.png");
        std::fs::write(&outside, b"secret").unwrap();
        let m = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let content = format!("[[aacode-attachment:image:{}]]", outside.to_string_lossy());
        let v = materialize_openai(&m, &content, Some(&inside_dir));
        assert!(
            v.is_string(),
            "outside-project file must not be materialized: {v}"
        );
        assert!(v.as_str().unwrap().contains("[Attached image:"));
    }

    #[test]
    fn relative_marker_resolves_against_project() {
        let (dir, _) = tmp_file("attachments/x.png", b"img");
        let m = ModelConfig {
            multimodal: true,
            ..Default::default()
        };
        let v = materialize_openai(
            &m,
            "[[aacode-attachment:image:attachments/x.png]]",
            Some(&dir),
        );
        assert!(v.is_array());
    }
}
