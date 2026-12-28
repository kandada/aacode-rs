// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full terms.

//! Provider model discovery shared by desktop/mobile FFI.

use serde_json::{json, Value};

fn str_field<'a>(v: &'a Value, keys: &[&str]) -> &'a str {
    keys.iter()
        .find_map(|k| v.get(*k).and_then(|x| x.as_str()))
        .unwrap_or("")
}

fn extract_modalities(v: &Value) -> Option<(bool, bool, bool, bool)> {
    let mut lists: Vec<&Value> = Vec::new();
    if let Some(x) = v.get("input_modalities") {
        lists.push(x);
    }
    if let Some(x) = v.get("modalities").and_then(|m| m.get("input")) {
        lists.push(x);
    }
    if let Some(x) = v
        .get("architecture")
        .and_then(|a| a.get("input_modalities"))
    {
        lists.push(x);
    }
    let mut found = false;
    let (mut image, mut video, mut audio, mut pdf) = (false, false, false, false);
    for list in lists {
        let Some(arr) = list.as_array() else { continue };
        found = true;
        for item in arr {
            match item.as_str().unwrap_or("").to_ascii_lowercase().as_str() {
                "image" | "images" | "vision" => image = true,
                "video" | "videos" => video = true,
                "audio" | "audios" => audio = true,
                "pdf" | "document" | "documents" | "file" | "files" => pdf = true,
                _ => {}
            }
        }
    }
    if found {
        Some((image, video, audio, pdf))
    } else {
        None
    }
}

fn catalog_metadata(model_id: &str, provider_id: &str) -> Option<Value> {
    let models = crate::catalog::model_catalog().get("models")?.as_object()?;
    let mut fallback = None;
    for key in models.keys() {
        let entry = models.get(key)?;
        let name = entry.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let id = entry.get("id").and_then(|v| v.as_str()).unwrap_or(name);
        if name == model_id || id == model_id || key == model_id {
            let provider = entry.get("provider").and_then(|v| v.as_str()).unwrap_or("");
            if provider_id.is_empty() || provider == provider_id {
                return Some(entry.clone());
            }
            if fallback.is_none() {
                fallback = Some(entry.clone());
            }
        }
    }
    fallback
}

fn parse_models(provider: &Value, root: &Value) -> Vec<Value> {
    let provider_id = str_field(provider, &["provider_id", "id"]);
    let provider_type = str_field(provider, &["type", "provider_type"]);
    let base_url = str_field(provider, &["base_url", "baseUrl"]);
    let default_gateway = if provider_type.to_ascii_lowercase().contains("anthropic")
        || base_url.to_ascii_lowercase().contains("anthropic")
    {
        "anthropic"
    } else {
        "openai"
    };
    let arr = root
        .as_array()
        .cloned()
        .or_else(|| root.get("data").and_then(|v| v.as_array()).cloned())
        .or_else(|| root.get("models").and_then(|v| v.as_array()).cloned())
        .unwrap_or_default();
    let mut out = Vec::new();
    for item in arr {
        let id = if let Some(s) = item.as_str() {
            s.to_string()
        } else {
            str_field(&item, &["id", "name", "model"]).to_string()
        };
        if id.is_empty() {
            continue;
        }
        let display = if item.is_object() {
            let d = str_field(&item, &["display_name", "displayName", "name"]);
            if d.is_empty() {
                id.clone()
            } else {
                d.to_string()
            }
        } else {
            id.clone()
        };
        let meta = catalog_metadata(&id, provider_id);
        let limit = item.get("limit").filter(|v| v.is_object());
        let ctx = item
            .get("context_window")
            .and_then(|v| v.as_u64())
            .or_else(|| item.get("context_length").and_then(|v| v.as_u64()))
            .or_else(|| item.get("max_context_length").and_then(|v| v.as_u64()))
            .or_else(|| {
                limit
                    .and_then(|l| l.get("context"))
                    .and_then(|v| v.as_u64())
            })
            .or_else(|| {
                meta.as_ref()
                    .and_then(|m| m.get("context_window"))
                    .and_then(|v| v.as_u64())
            })
            .unwrap_or(0);
        let max_out = item
            .get("max_output_tokens")
            .and_then(|v| v.as_u64())
            .or_else(|| item.get("max_tokens").and_then(|v| v.as_u64()))
            .or_else(|| limit.and_then(|l| l.get("output")).and_then(|v| v.as_u64()))
            .or_else(|| {
                item.get("top_provider")
                    .and_then(|t| t.get("max_completion_tokens"))
                    .and_then(|v| v.as_u64())
            })
            .or_else(|| {
                meta.as_ref()
                    .and_then(|m| m.get("max_output_tokens"))
                    .and_then(|v| v.as_u64())
            })
            .unwrap_or(0);
        let pricing = item
            .get("pricing")
            .filter(|v| v.as_object().map(|o| !o.is_empty()).unwrap_or(false))
            .or_else(|| {
                meta.as_ref()
                    .and_then(|m| m.get("pricing"))
                    .filter(|v| v.as_object().map(|o| !o.is_empty()).unwrap_or(false))
            })
            .cloned()
            .unwrap_or_else(|| json!({}));
        let (image, video, audio, pdf, source) = if let Some(caps) = extract_modalities(&item) {
            (caps.0, caps.1, caps.2, caps.3, "api".to_string())
        } else if item
            .get("attachment")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || item
                .get("multimodal")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            || item
                .get("vision")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            || item
                .get("capabilities")
                .and_then(|c| c.get("vision"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        {
            (true, false, false, false, "api".to_string())
        } else if let Some(m) = meta.as_ref() {
            (
                m.get("multimodal")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                m.get("video").and_then(|v| v.as_bool()).unwrap_or(false),
                m.get("audio").and_then(|v| v.as_bool()).unwrap_or(false),
                m.get("pdf").and_then(|v| v.as_bool()).unwrap_or(false),
                m.get("multimodal_source")
                    .and_then(|v| v.as_str())
                    .unwrap_or("catalog")
                    .to_string(),
            )
        } else {
            (false, false, false, false, "unknown".to_string())
        };
        let gateway = meta
            .as_ref()
            .and_then(|m| m.get("gateway"))
            .and_then(|v| v.as_str())
            .unwrap_or(default_gateway);
        out.push(json!({
            "id": id,
            "name": id,
            "display_name": display,
            "provider": provider_id,
            "base_url": base_url,
            "gateway": gateway,
            "multimodal": image || video,
            "image": image,
            "video": video,
            "audio": audio,
            "pdf": pdf,
            "multimodal_source": source,
            "context_window": ctx,
            "max_output_tokens": max_out,
            "pricing": pricing,
        }));
    }
    out.sort_by(|a, b| {
        a.get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_lowercase()
            .cmp(
                &b.get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase(),
            )
    });
    out
}

fn endpoint(base_url: &str, anthropic: bool) -> String {
    let base = base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return String::new();
    }
    let lower = base.to_ascii_lowercase();
    if anthropic {
        if lower.ends_with("/v1") {
            format!("{base}/models")
        } else if lower.ends_with("/anthropic") {
            format!("{base}/v1/models")
        } else {
            format!("{base}/v1/models")
        }
    } else if lower.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    }
}

fn validate_discovery_url(base_url: &str) -> std::result::Result<reqwest::Url, String> {
    let parsed = reqwest::Url::parse(base_url).map_err(|e| format!("invalid base_url: {e}"))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => return Err(format!("unsupported URL scheme: {other}")),
    }
    if let Some(host) = parsed.host_str() {
        let lower = host.to_ascii_lowercase();
        if lower == "metadata.google.internal" || lower == "metadata" {
            return Err("link-local/metadata hosts are not allowed".into());
        }
        if let Ok(ip) = host.parse::<std::net::IpAddr>() {
            let blocked = match ip {
                std::net::IpAddr::V4(v4) => v4.is_link_local() || v4.is_unspecified(),
                std::net::IpAddr::V6(v6) => {
                    v6.is_unspecified() || (v6.segments()[0] & 0xffc0) == 0xfe80
                }
            };
            if blocked {
                return Err(format!(
                    "link-local/unspecified address not allowed: {host}"
                ));
            }
        }
    }
    Ok(parsed)
}

/// Discover models for a provider config JSON.
/// Returns `{"models":[...]}` or `{"error":"..."}`.
pub fn discover(provider_json: &str) -> String {
    let provider: Value = match serde_json::from_str(provider_json) {
        Ok(v) => v,
        Err(e) => return json!({"error": format!("bad provider config: {e}")}).to_string(),
    };
    let base_url = str_field(&provider, &["base_url", "baseUrl"]);
    let api_key = str_field(&provider, &["api_key", "apiKey"]);
    let env_key = str_field(&provider, &["env_key", "envKey"]);
    let key = if !api_key.trim().is_empty() {
        api_key.trim().to_string()
    } else if !env_key.trim().is_empty() {
        std::env::var(env_key.trim()).unwrap_or_default()
    } else {
        String::new()
    };
    if base_url.trim().is_empty() {
        return json!({"error": "provider base_url is required"}).to_string();
    }
    if key.trim().is_empty() {
        return json!({"error": "provider API key is required"}).to_string();
    }
    if let Err(e) = validate_discovery_url(base_url.trim()) {
        return json!({"error": e}).to_string();
    }
    let provider_type = str_field(&provider, &["type", "provider_type"]).to_ascii_lowercase();
    let anthropic =
        provider_type.contains("anthropic") || base_url.to_ascii_lowercase().contains("anthropic");
    let url = endpoint(base_url, anthropic);
    let client = match reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()
    {
        Ok(c) => c,
        Err(e) => return json!({"error": e.to_string()}).to_string(),
    };
    let mut req = client.get(&url);
    if anthropic {
        req = req
            .header("x-api-key", key.trim())
            .header("anthropic-version", "2023-06-01")
            .header("Authorization", format!("Bearer {}", key.trim()));
    } else {
        req = req.header("Authorization", format!("Bearer {}", key.trim()));
    }
    let resp = match req.send() {
        Ok(r) => r,
        Err(e) => return json!({"error": e.to_string()}).to_string(),
    };
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let text = resp.text().unwrap_or_default();
        let short: String = text.chars().take(300).collect();
        return json!({"error": format!("HTTP {status}: {short}")}).to_string();
    }
    let root: Value = match resp.json() {
        Ok(v) => v,
        Err(e) => return json!({"error": format!("invalid JSON: {e}")}).to_string(),
    };
    let models = parse_models(&provider, &root);
    json!({"models": models}).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_openai_and_anthropic() {
        assert_eq!(
            endpoint("https://api.openai.com/v1", false),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            endpoint("https://api.openai.com", false),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            endpoint("https://api.anthropic.com", true),
            "https://api.anthropic.com/v1/models"
        );
        assert_eq!(
            endpoint("https://api.minimax.chat/anthropic", true),
            "https://api.minimax.chat/anthropic/v1/models"
        );
    }

    #[test]
    fn parse_openai_model_capabilities() {
        let provider = json!({"id":"openai","type":"openai_compatible","base_url":"http://x/v1"});
        let root = json!({"data":[
            {"id":"gpt-4o","display_name":"GPT-4o","input_modalities":["text","image","pdf"],"context_length":128000,"max_output_tokens":4096},
            {"id":"gpt-4o-mini","name":"GPT-4o mini","multimodal":true}
        ]});
        let rows = parse_models(&provider, &root);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["name"], "gpt-4o");
        assert_eq!(rows[0]["display_name"], "GPT-4o");
        assert_eq!(rows[0]["multimodal"], true);
        assert_eq!(rows[0]["pdf"], true);
        assert_eq!(rows[0]["context_window"], 128000);
        assert_eq!(rows[1]["name"], "gpt-4o-mini");
        assert_eq!(rows[1]["multimodal"], true);
    }

    #[test]
    fn parse_models_accepts_bare_array() {
        let provider = json!({"id":"p","type":"openai_compatible","base_url":"http://x/v1"});
        let rows = parse_models(&provider, &json!([{"id":"m1"}]));
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["name"], "m1");
    }

    #[test]
    fn discover_rejects_unsafe_urls() {
        let file = discover(r#"{"base_url":"file:///etc/passwd","api_key":"k"}"#);
        assert!(file.contains("unsupported URL scheme"), "{file}");
        let meta = discover(r#"{"base_url":"http://169.254.169.254/latest","api_key":"k"}"#);
        assert!(meta.contains("not allowed"), "{meta}");
        let zero = discover(r#"{"base_url":"http://0.0.0.0:8080/v1","api_key":"k"}"#);
        assert!(zero.contains("not allowed"), "{zero}");
        let gmeta = discover(r#"{"base_url":"http://metadata.google.internal/v1","api_key":"k"}"#);
        assert!(gmeta.contains("not allowed"), "{gmeta}");
    }

    #[test]
    fn discover_rejects_missing_config() {
        let no_url = discover(r#"{"api_key":"k"}"#);
        assert!(no_url.contains("base_url"), "{no_url}");
        let no_key = discover(r#"{"base_url":"http://127.0.0.1:9/v1"}"#);
        assert!(no_key.contains("API key"), "{no_key}");
        let bad = discover("not json");
        assert!(bad.contains("bad provider config"), "{bad}");
    }

    #[test]
    fn catalog_metadata_fills_missing_capabilities_and_limits() {
        let provider = json!({"id":"deepseek","type":"openai_compatible","base_url":"https://api.deepseek.com/v1"});
        let rows = parse_models(
            &provider,
            &json!({"data":[
                {"id":"deepseek-flash","limit":{"context":70000,"output":4000}}
            ]}),
        );
        assert_eq!(rows[0]["name"], "deepseek-flash");
        assert_eq!(rows[0]["multimodal"], true);
        assert_eq!(rows[0]["multimodal_source"], "catalog");
        assert_eq!(rows[0]["context_window"], 70000);
        assert_eq!(rows[0]["max_output_tokens"], 4000);
    }

    #[test]
    fn attachment_flag_marks_model_multimodal() {
        let provider = json!({"id":"p","type":"openai_compatible","base_url":"http://x/v1"});
        let rows = parse_models(
            &provider,
            &json!({"data":[{"id":"unknown-vision","attachment":true}]}),
        );
        assert_eq!(rows[0]["multimodal"], true);
        assert_eq!(rows[0]["multimodal_source"], "api");
    }

    #[test]
    fn parse_anthropic_modalities() {
        let provider =
            json!({"id":"anthropic","type":"anthropic","base_url":"https://api.anthropic.com"});
        let root = json!({"data":[{"id":"claude-3","display_name":"Claude 3","architecture":{"input_modalities":["text","image"]}}]});
        let rows = parse_models(&provider, &root);
        assert_eq!(rows[0]["gateway"], "anthropic");
        assert_eq!(rows[0]["multimodal"], true);
    }
}
