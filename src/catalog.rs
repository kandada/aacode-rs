// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! Packaged provider/model catalogs shared by CLI, FFI, Android and iOS.

use serde_json::Value;
use std::sync::OnceLock;

static PROVIDER_JSON: &str = include_str!("../assets/provider_catalog.json");
static MODEL_JSON: &str = include_str!("../assets/model_catalog.json");

static PROVIDERS: OnceLock<Value> = OnceLock::new();
static MODELS: OnceLock<Value> = OnceLock::new();

pub fn provider_catalog() -> &'static Value {
    PROVIDERS.get_or_init(|| {
        serde_json::from_str(PROVIDER_JSON).unwrap_or_else(|_| serde_json::json!({"providers":{}}))
    })
}

pub fn model_catalog() -> &'static Value {
    MODELS.get_or_init(|| {
        serde_json::from_str(MODEL_JSON).unwrap_or_else(|_| serde_json::json!({"models":{}}))
    })
}

pub fn provider_entry(id: &str) -> Option<Value> {
    provider_catalog().get("providers")?.get(id).cloned()
}

pub fn model_entry(key: &str) -> Option<Value> {
    let models = model_catalog().get("models")?.as_object()?;
    if let Some(v) = models.get(key) {
        return Some(v.clone());
    }
    // Also allow provider/model-id lookups against catalog entries.
    if let Some((provider, model_id)) = key.split_once('/') {
        for value in models.values() {
            let obj = match value.as_object() {
                Some(o) => o,
                None => continue,
            };
            if obj.get("provider").and_then(|v| v.as_str()) == Some(provider)
                && (obj.get("name").and_then(|v| v.as_str()) == Some(model_id)
                    || obj.get("id").and_then(|v| v.as_str()) == Some(model_id))
            {
                return Some(value.clone());
            }
        }
    }
    None
}

pub fn catalog_json() -> (String, String) {
    (provider_catalog().to_string(), model_catalog().to_string())
}
