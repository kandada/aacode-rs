// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full terms.

//! Differential/contract checks shared with the Python implementation.

use aacode_rs::config::{AgentConfig, Gateway, ModelConfig};
use aacode_rs::ffi::{
    aacode_cancel_subagent, aacode_discover_provider_models, aacode_free_string,
    aacode_get_model_catalog, aacode_get_provider_catalog, aacode_resolve_config,
};
use aacode_rs::tools::{build_default_registry, ShellBackend};
use serde_json::Value;
use std::collections::HashSet;
use std::ffi::{CStr, CString};

fn fixture() -> Value {
    let raw = include_str!("fixtures/parity_vectors.json");
    serde_json::from_str(raw).expect("parity fixture")
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "aacode_parity_{}_{}_{}",
        tag,
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn backend() -> std::sync::Arc<dyn ShellBackend> {
    std::sync::Arc::new(aacode_rs::tools::backend::NativeShell::new())
}

fn take_json(ptr: *mut std::ffi::c_char) -> Value {
    assert!(!ptr.is_null());
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
    aacode_free_string(ptr);
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("bad json ({e}): {s}"))
}

#[test]
fn rust_tool_profiles_match_shared_fixture() {
    let vectors = fixture();
    for profile in ["core", "auto"] {
        let mut cfg = AgentConfig::default();
        cfg.tool_profile = profile.into();
        cfg.model.api_key = Some("sk-test".into());
        // auto exposes only light media tools once capability is available;
        // core is unaffected.
        cfg.model.multimodal = true;
        let reg = build_default_registry(backend(), tmp_dir(profile), &cfg);
        let actual: HashSet<String> = reg.active_names().into_iter().collect();
        let expected: HashSet<String> = vectors["tool_profiles"][profile]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        // Browser tools like fetch_rendered are only registered when the
        // browser feature/host backend is available; allow that optional delta.
        let with_optional: HashSet<String> = expected
            .union(
                &vectors["tool_profiles"]["optional"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect(),
            )
            .cloned()
            .collect();
        assert!(
            actual == expected || actual == with_optional,
            "profile {profile} drifted from Python fixture: actual={actual:?} expected={expected:?}"
        );
    }
}

#[test]
fn unknown_tool_profile_falls_back_to_auto() {
    let expected: HashSet<String> = fixture()["tool_profiles"]["auto"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let mut cfg = AgentConfig::default();
    cfg.tool_profile = "nonsense".into();
    cfg.model.api_key = Some("sk-test".into());
    cfg.model.multimodal = true;
    let reg = build_default_registry(backend(), tmp_dir("unknown"), &cfg);
    let actual: HashSet<String> = reg.active_names().into_iter().collect();
    let optional: HashSet<String> = fixture()["tool_profiles"]["optional"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert!(actual == expected || actual == expected.union(&optional).cloned().collect());
}

#[test]
fn legacy_config_matrix_is_preserved_and_compatible() {
    // Old flat v1/v2 shapes: no config_version/model_key/providers/models.
    let mut flat: AgentConfig = serde_json::from_value(serde_json::json!({
        "model": {"name": "legacy", "api_key": "sk-legacy", "base_url": "https://legacy/v1", "gateway": "openai"},
        "multimodal": {"name": "legacy-vision", "api_key": "sk-mm", "base_url": "https://mm/v1", "gateway": "openai", "multimodal": true},
        "max_iterations": 42
    }))
    .unwrap();
    flat.resolve_catalog_defaults();
    assert_eq!(flat.model.name, "legacy");
    assert_eq!(flat.model.api_key.as_deref(), Some("sk-legacy"));
    assert_eq!(flat.model.base_url.as_deref(), Some("https://legacy/v1"));
    assert_eq!(flat.max_iterations, 42);
    assert_eq!(
        flat.multimodal.as_ref().map(|m| m.name.as_str()),
        Some("legacy-vision")
    );

    // Zero/null/string lenient values must not crash or produce zero budgets.
    let mut weird: AgentConfig = serde_json::from_value(serde_json::json!({
        "model": {"name": "m", "max_tokens": "32000", "context_window": "0", "max_output_tokens": null},
        "context": {"window_ratio": 0, "retain_ratio": 0, "retain_tokens": "0"},
        "tool_profile": null
    }))
    .unwrap();
    weird.apply_compat_defaults();
    assert!(weird.model.max_tokens > 0);
    assert_eq!(weird.model.context_window, None);
    assert!(weird.context.window_ratio > 0.0);
    assert!(weird.tool_profile == "auto");
}

#[test]
fn ffi_null_and_invalid_inputs_are_safe_json() {
    // catalog getters never return null.
    let providers = take_json(aacode_get_provider_catalog());
    assert!(providers["providers"].as_object().unwrap().len() >= 300);
    let models = take_json(aacode_get_model_catalog());
    assert!(models["models"].as_object().unwrap().len() >= 20);

    // null config inputs return structured errors, not crashes.
    let null_resolve = take_json(aacode_resolve_config(std::ptr::null()));
    assert!(null_resolve["error"]
        .as_str()
        .unwrap_or("")
        .contains("null"));
    let null_discovery = take_json(aacode_discover_provider_models(std::ptr::null()));
    assert!(null_discovery["error"]
        .as_str()
        .unwrap_or("")
        .contains("null"));
    let null_cancel = take_json(aacode_cancel_subagent(std::ptr::null()));
    assert_eq!(null_cancel["success"], false);

    // invalid JSON returns an error object or safe default JSON, never panics.
    let bad = CString::new("{not-json").unwrap();
    let bad_resolve = take_json(aacode_resolve_config(bad.as_ptr()));
    assert!(bad_resolve.is_object());
    let bad_discovery = take_json(aacode_discover_provider_models(bad.as_ptr()));
    assert!(bad_discovery["error"]
        .as_str()
        .unwrap_or("")
        .contains("bad provider config"));
}

#[tokio::test]
async fn list_tool_schemas_exposes_required_parameters() {
    let mut cfg = AgentConfig::default();
    cfg.model.api_key = Some("sk-test".into());
    cfg.tool_profile = "full".into();
    let reg = build_default_registry(backend(), tmp_dir("schemas"), &cfg);
    let out = reg
        .execute(
            "list_tool_schemas",
            serde_json::json!({"query": "understand_image"}),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .await;
    assert!(out.contains("understand_image"), "{out}");
    assert!(out.contains("required: image_path"), "{out}");
    let read_out = reg
        .execute(
            "list_tool_schemas",
            serde_json::json!({"query": "read_image"}),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .await;
    assert!(read_out.contains("read_image"), "{read_out}");
    assert!(read_out.contains("required: image_path"), "{read_out}");
}

#[test]
fn full_profile_media_tools_follow_capability_and_flag() {
    // Default model is text-only -> media tools must not be advertised.
    let mut cfg = AgentConfig::default();
    cfg.model.api_key = Some("sk-test".into());
    cfg.tool_profile = "full".into();
    let reg = build_default_registry(backend(), tmp_dir("media_off"), &cfg);
    assert!(
        !reg.is_active("understand_image"),
        "text-only full profile must hide media"
    );
    assert!(
        !reg.is_active("read_image"),
        "text-only full profile must hide read_image"
    );

    cfg.model.multimodal = true;
    let reg = build_default_registry(backend(), tmp_dir("media_on"), &cfg);
    assert!(
        reg.is_active("understand_image"),
        "vision full profile should include media"
    );
    assert!(
        reg.is_active("read_image"),
        "main vision model should include read_image"
    );

    cfg.enable_media_tools = false;
    let reg = build_default_registry(backend(), tmp_dir("media_flag"), &cfg);
    assert!(
        !reg.is_active("understand_image"),
        "enable_media_tools=false must hide media"
    );
    assert!(
        !reg.is_active("read_image"),
        "enable_media_tools=false must hide read_image"
    );
}

#[test]
fn auto_profile_exposes_light_media_only_when_capable() {
    let mut cfg = AgentConfig::default();
    cfg.model.api_key = Some("sk-test".into());
    cfg.tool_profile = "auto".into();

    // Text-only main model, no vision service: no media tools.
    let reg = build_default_registry(backend(), tmp_dir("auto_text"), &cfg);
    assert!(!reg.is_active("understand_image"));
    assert!(!reg.is_active("read_image"));
    assert!(!reg.is_active("understand_video"));

    // Main vision model: light media exposed, heavy media remains hidden.
    cfg.model.multimodal = true;
    let reg = build_default_registry(backend(), tmp_dir("auto_vision"), &cfg);
    assert!(reg.is_active("understand_image"));
    assert!(reg.is_active("read_image"));
    assert!(!reg.is_active("understand_video"));
    assert!(!reg.is_active("analyze_image_consistency"));

    // Dedicated vision service + text-only main: understand_image only.
    cfg.model.multimodal = false;
    cfg.multimodal = Some(ModelConfig {
        name: "vision".into(),
        gateway: Gateway::Openai,
        multimodal: true,
        ..Default::default()
    });
    let reg = build_default_registry(backend(), tmp_dir("auto_vision_service"), &cfg);
    assert!(reg.is_active("understand_image"));
    assert!(!reg.is_active("read_image"));
    assert!(!reg.is_active("understand_video"));

    // media flag off hides all.
    cfg.model.multimodal = true;
    cfg.enable_media_tools = false;
    let reg = build_default_registry(backend(), tmp_dir("auto_media_off"), &cfg);
    assert!(!reg.is_active("understand_image"));
    assert!(!reg.is_active("read_image"));
}

#[tokio::test]
async fn call_tool_cannot_bypass_media_policy() {
    use aacode_rs::tools::ToolRegistry;
    let mut cfg = AgentConfig::default();
    cfg.model.api_key = Some("sk-test".into());
    cfg.tool_profile = "full".into();
    let reg = build_default_registry(backend(), tmp_dir("media_meta"), &cfg);
    let out = reg
        .execute(
            "call_tool",
            serde_json::json!({"name": "understand_image", "arguments": {"image_path": "x.png"}}),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .await;
    assert!(
        out.contains("disabled"),
        "meta call_tool must enforce media policy: {out}"
    );
    let read_out = reg
        .execute(
            "call_tool",
            serde_json::json!({"name": "read_image", "arguments": {"image_path": "x.png"}}),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .await;
    assert!(
        read_out.contains("read_image is unavailable") && read_out.contains("understand_image"),
        "meta call_tool must explain read_image gating: {read_out}"
    );
    let _ = ToolRegistry::new();
}

#[tokio::test]
async fn submit_result_records_authoritative_summary() {
    use aacode_rs::agent::subagent_context::{SubmitResultState, SubmitResultTool};
    use aacode_rs::tools::Tool;
    use std::sync::atomic::AtomicBool;
    let state = SubmitResultState::default();
    let tool = SubmitResultTool {
        state: state.clone(),
    };
    let out = tool
        .call(
            &serde_json::json!({"summary": "done via submit", "files_changed": ["a.rs"]}),
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
    assert!(out.contains("success"));
    assert_eq!(state.summary().as_deref(), Some("done via submit"));
}

#[test]
fn subagent_model_route_resolves_independently() {
    let cfg: AgentConfig = serde_json::from_value(serde_json::json!({
        "config_version": 3,
        "model_key": "deepseek",
        "providers": {"deepseek": {"api_key": "sk-main", "base_url": "https://main/v1"}},
        "models": {
            "child": {"name": "child-model", "api_key": "sk-child", "base_url": "https://child/v1", "gateway": "openai"}
        },
        "subagent_model": "child"
    }))
    .unwrap();
    let mut cfg = cfg;
    cfg.resolve_catalog_defaults();
    let child = cfg.resolve_subagent_model();
    assert_eq!(child.name, "child-model");
    assert_eq!(child.api_key.as_deref(), Some("sk-child"));
    assert_eq!(child.base_url.as_deref(), Some("https://child/v1"));

    #[test]
    fn mobile_model_overlay_context_window_overrides_catalog() {
        let mut cfg: AgentConfig = serde_json::from_str(
            r#"{
        "config_version": 3,
        "model_key": "deepseek",
        "default_model": "deepseek",
        "models": {
            "deepseek": {
                "name": "deepseek-flash",
                "api_key": "k",
                "gateway": "openai",
                "context_window": 128000,
                "max_output_tokens": 16000
            }
        }
    }"#,
        )
        .unwrap();
        cfg.resolve_catalog_defaults();
        cfg.apply_flat_context();
        cfg.apply_compat_defaults();
        assert_eq!(cfg.effective_context_window(), 128000);
        assert_eq!(cfg.effective_max_output(), 16000);
    }
}
