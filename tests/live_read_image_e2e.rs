// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! Opt-in live gateway tests for read_image / understand_image.
//!
//! All secrets come from environment variables only. Run explicitly:
//! `LLM_API_KEY=... cargo test --test live_read_image_e2e -- --ignored --nocapture`

use aacode_rs::config::{AgentConfig, Gateway, ModelConfig};
use aacode_rs::runtime::AgentRuntime;
use aacode_rs::stream::CollectingSink;
use aacode_rs::tools::multimodal::{MultimodalCtx, UnderstandImageTool};
use aacode_rs::tools::Tool;
use base64::Engine as _;
use serde_json::json;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

const RED_SQUARE_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAjUlEQVR4nO3aQQrAMBDDQK3o/7+cviGEEgSdu2HBJ8MOLMokTuIkTuIkTuIkTuIkTuIkTuIkTuIk7tkNLIaPzc5EyTcgcRIncRIncRIncRIncRIncRIncRIncRIncRIncRIncRIncRIncRIncRIncRIncfM/PF0mcRIncRIncRIncRIncRIncRLn7QNOvWwpBH+Yc5eHAAAAAElFTkSuQmCC";

fn live_model(gateway: Gateway, name: &str, multimodal: bool) -> ModelConfig {
    let api_key = std::env::var("LLM_API_KEY").expect("LLM_API_KEY not set");
    let base_url = if gateway == Gateway::Anthropic {
        std::env::var("LLM_ANTHROPIC_URL")
            .or_else(|_| std::env::var("LLM_API_URL"))
            .unwrap_or_else(|_| "https://api.deepseek.com/anthropic".into())
    } else {
        std::env::var("LLM_URL")
            .or_else(|_| std::env::var("LLM_API_URL"))
            .unwrap_or_else(|_| "https://api.deepseek.com/v1".into())
    };
    ModelConfig {
        name: name.into(),
        api_key: Some(api_key),
        base_url: Some(base_url),
        gateway,
        multimodal,
        temperature: 0.0,
        max_tokens: 2048,
        ..Default::default()
    }
}

fn live_config(gateway: Gateway, model_name: &str, multimodal: bool) -> AgentConfig {
    let mut cfg = AgentConfig::default();
    cfg.model = live_model(gateway, model_name, multimodal);
    cfg.tool_profile = "full".into();
    cfg.enable_media_tools = true;
    cfg.max_iterations = 6;
    cfg.limits.max_retries = 1;
    cfg
}

fn tmp_project(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "aacode_live_ri_{}_{}_{}",
        tag,
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(d.join("attachments")).unwrap();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(RED_SQUARE_PNG_B64)
        .unwrap();
    std::fs::write(d.join("attachments").join("pic.png"), bytes).unwrap();
    d
}

fn vision_name() -> String {
    std::env::var("LLM_VISION_MODEL").unwrap_or_else(|_| "deepseek-flash".into())
}

fn text_name() -> String {
    std::env::var("LLM_TEXT_MODEL").unwrap_or_else(|_| "deepseek-v4-pro".into())
}

async fn run_task(
    gateway: Gateway,
    model_name: &str,
    multimodal: bool,
    tag: &str,
    task: &str,
) -> (aacode_rs::agent::RunResult, Vec<String>, PathBuf) {
    let proj = tmp_project(tag);
    let rt =
        AgentRuntime::init(live_config(gateway, model_name, multimodal), proj.clone()).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task(task, None, &sink, &cancel)
        .await
        .expect("live task failed");
    let lines = sink.lines();
    (res, lines, proj)
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_openai_read_image_main() {
    let (res, lines, proj) = run_task(
        Gateway::Openai,
        &vision_name(),
        true,
        "openai_main",
        "Call read_image with image_path='attachments/pic.png', then answer exactly one word: what color is the inner square?",
    ).await;
    assert_eq!(
        format!("{:?}", res.status),
        "Completed",
        "{}",
        res.final_text
    );
    assert!(
        res.final_text.to_lowercase().contains("red"),
        "{}",
        res.final_text
    );
    assert!(
        lines.iter().any(|l| l.contains("read_image")),
        "no read_image event"
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_anthropic_read_image_main() {
    let (res, lines, proj) = run_task(
        Gateway::Anthropic,
        &vision_name(),
        true,
        "anthropic_main",
        "Call read_image with image_path='attachments/pic.png', then answer exactly one word: what color is the inner square?",
    ).await;
    assert_eq!(
        format!("{:?}", res.status),
        "Completed",
        "{}",
        res.final_text
    );
    assert!(
        res.final_text.to_lowercase().contains("red"),
        "{}",
        res.final_text
    );
    assert!(
        lines.iter().any(|l| l.contains("read_image")),
        "no read_image event"
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_openai_non_multimodal_text_chat() {
    let (res, _, proj) = run_task(
        Gateway::Openai,
        &text_name(),
        false,
        "openai_text",
        "Reply with exactly: OK",
    )
    .await;
    assert_eq!(format!("{:?}", res.status), "Completed");
    assert!(
        res.final_text.to_lowercase().contains("ok"),
        "{}",
        res.final_text
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_anthropic_non_multimodal_text_chat() {
    let (res, _, proj) = run_task(
        Gateway::Anthropic,
        &text_name(),
        false,
        "anthropic_text",
        "Reply with exactly: OK",
    )
    .await;
    assert_eq!(format!("{:?}", res.status), "Completed");
    assert!(
        res.final_text.to_lowercase().contains("ok"),
        "{}",
        res.final_text
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_openai_parallel_read_image_and_tool() {
    let (res, _, proj) = run_task(
        Gateway::Openai,
        &vision_name(),
        true,
        "openai_parallel",
        "In one assistant response issue exactly two parallel tool calls: read_image(image_path='attachments/pic.png') and list_tool_schemas(query='read_image'). After both results answer the inner square color in one word.",
    ).await;
    assert_eq!(
        format!("{:?}", res.status),
        "Completed",
        "{}",
        res.final_text
    );
    assert!(
        res.final_text.to_lowercase().contains("red"),
        "{}",
        res.final_text
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_anthropic_parallel_read_image_and_tool() {
    let (res, _, proj) = run_task(
        Gateway::Anthropic,
        &vision_name(),
        true,
        "anthropic_parallel",
        "In one assistant response issue exactly two parallel tool calls: read_image(image_path='attachments/pic.png') and list_tool_schemas(query='read_image'). After both results answer the inner square color in one word.",
    ).await;
    assert_eq!(
        format!("{:?}", res.status),
        "Completed",
        "{}",
        res.final_text
    );
    assert!(
        res.final_text.to_lowercase().contains("red"),
        "{}",
        res.final_text
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_openai_read_image_missing_file() {
    let (res, _, proj) = run_task(
        Gateway::Openai,
        &vision_name(),
        true,
        "openai_missing",
        "Call read_image with image_path='attachments/missing.png', then briefly report the tool error.",
    ).await;
    assert_eq!(
        format!("{:?}", res.status),
        "Completed",
        "{}",
        res.final_text
    );
    let t = res.final_text.to_lowercase();
    assert!(
        t.contains("missing") || t.contains("not found") || t.contains("error"),
        "{}",
        res.final_text
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_anthropic_read_image_missing_file() {
    let (res, _, proj) = run_task(
        Gateway::Anthropic,
        &vision_name(),
        true,
        "anthropic_missing",
        "Call read_image with image_path='attachments/missing.png', then briefly report the tool error.",
    ).await;
    assert_eq!(
        format!("{:?}", res.status),
        "Completed",
        "{}",
        res.final_text
    );
    let t = res.final_text.to_lowercase();
    assert!(
        t.contains("missing") || t.contains("not found") || t.contains("error"),
        "{}",
        res.final_text
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_openai_text_only_read_image_gate() {
    let (res, _, proj) = run_task(
        Gateway::Openai,
        &text_name(),
        false,
        "openai_gate",
        "Call call_tool with name 'read_image' and arguments {'image_path':'attachments/pic.png'}, then tell me the exact error message.",
    ).await;
    assert_eq!(format!("{:?}", res.status), "Completed");
    let t = res.final_text.to_lowercase();
    assert!(
        t.contains("unavailable") || t.contains("understand_image") || t.contains("disabled"),
        "{}",
        res.final_text
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_anthropic_text_only_read_image_gate() {
    let (res, _, proj) = run_task(
        Gateway::Anthropic,
        &text_name(),
        false,
        "anthropic_gate",
        "Call call_tool with name 'read_image' and arguments {'image_path':'attachments/pic.png'}, then tell me the exact error message.",
    ).await;
    assert_eq!(format!("{:?}", res.status), "Completed");
    let t = res.final_text.to_lowercase();
    assert!(
        t.contains("unavailable") || t.contains("understand_image") || t.contains("disabled"),
        "{}",
        res.final_text
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_openai_understand_image() {
    let proj = tmp_project("openai_understand");
    let model = live_model(Gateway::Openai, &vision_name(), true);
    let ctx = MultimodalCtx::new(Some(model), proj.clone(), 60);
    let tool = UnderstandImageTool { ctx };
    let out = tool
        .call(
            &json!({"image_path": "attachments/pic.png", "prompt": "What color is the inner square? Answer one word."}),
            &AtomicBool::new(false),
        )
        .await
        .expect("understand_image call failed");
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("understand_image json");
    assert_eq!(parsed["success"], true, "{}", out);
    assert!(
        parsed["description"]
            .as_str()
            .unwrap_or("")
            .to_lowercase()
            .contains("red"),
        "{}",
        out
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[tokio::test]
#[ignore = "requires LLM_API_KEY and network"]
async fn live_anthropic_understand_image() {
    let proj = tmp_project("anthropic_understand");
    let model = live_model(Gateway::Anthropic, &vision_name(), true);
    let ctx = MultimodalCtx::new(Some(model), proj.clone(), 60);
    let tool = UnderstandImageTool { ctx };
    let out = tool
        .call(
            &json!({"image_path": "attachments/pic.png", "prompt": "What color is the inner square? Answer one word."}),
            &AtomicBool::new(false),
        )
        .await
        .expect("understand_image call failed");
    let parsed: serde_json::Value = serde_json::from_str(&out).expect("understand_image json");
    assert_eq!(parsed["success"], true, "{}", out);
    assert!(
        parsed["description"]
            .as_str()
            .unwrap_or("")
            .to_lowercase()
            .contains("red"),
        "{}",
        out
    );
    let _ = std::fs::remove_dir_all(proj);
}

#[test]
fn live_env_not_required_for_compile() {
    // Ensures base64 test asset is valid and constants compile without network.
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(RED_SQUARE_PNG_B64)
        .unwrap();
    assert!(bytes.starts_with(b"\x89PNG"));
    assert_eq!(AtomicBool::new(false).load(Ordering::SeqCst), false);
}
