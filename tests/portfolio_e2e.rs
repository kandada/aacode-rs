// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full terms.

//! End-to-end coverage for the v3 catalog/config, multimodal messages/tools,
//! background sub-agents, and FFI contracts (no live API keys required).

use aacode_rs::config::{AgentConfig, Gateway, ModelConfig};
use aacode_rs::ffi::{
    aacode_discover_provider_models, aacode_free_string, aacode_get_model_catalog,
    aacode_get_provider_catalog, aacode_resolve_config, aacode_task_free, aacode_task_start,
    aacode_task_wait,
};
use aacode_rs::runtime::AgentRuntime;
use aacode_rs::stream::CollectingSink;
use aacode_rs::tools::multimodal::{MultimodalCtx, UnderstandImageTool, UnderstandVideoTool};
use aacode_rs::tools::Tool;
use serde_json::{json, Value};
use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

// ── mock HTTP server ────────────────────────────────────────────────

struct CaptureServer {
    addr: String,
    requests: Arc<Mutex<Vec<String>>>,
    _handle: thread::JoinHandle<()>,
}

impl CaptureServer {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&str, usize) -> (u16, String, String) + Send + 'static,
    {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", server.server_addr());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = requests.clone();
        let handle = thread::spawn(move || {
            let mut count = 0usize;
            for mut request in server.incoming_requests() {
                let mut body = String::new();
                let _ = request.as_reader().read_to_string(&mut body);
                captured.lock().unwrap().push(body.clone());
                let (status, response_body, content_type) = handler(&body, count);
                count += 1;
                let header =
                    tiny_http::Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes())
                        .unwrap();
                let response = tiny_http::Response::from_string(response_body)
                    .with_status_code(status)
                    .with_header(header);
                let _ = request.respond(response);
            }
        });
        CaptureServer {
            addr,
            requests,
            _handle: handle,
        }
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

fn sse_content(text: &str, finish: &str) -> String {
    format!(
        "data: {{\"choices\":[{{\"delta\":{{\"content\":{text:?}}}}}]}}\n\n\
         data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":{finish:?}}}]}}\n\n\
         data: [DONE]\n\n"
    )
}

fn sse_tool_call(id: &str, name: &str, args: &str) -> String {
    let args_json = serde_json::to_string(args).unwrap();
    format!(
        "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":{id:?},\"function\":{{\"name\":{name:?},\"arguments\":{args_json}}}}}]}}}}]}}\n\n\
         data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\n\
         data: [DONE]\n\n"
    )
}

fn sse_two_tool_calls(calls: &[(&str, &str, &str)]) -> String {
    let mut out = String::new();
    for (idx, (id, name, args)) in calls.iter().enumerate() {
        let args_json = serde_json::to_string(args).unwrap();
        out.push_str(&format!(
            "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":{idx},\"id\":{id:?},\"function\":{{\"name\":{name:?},\"arguments\":{args_json}}}}}]}}}}]}}\n\n"
        ));
    }
    out.push_str("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n");
    out.push_str("data: [DONE]\n\n");
    out
}

fn anthropic_sse(text: &str) -> String {
    format!(
        "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\"}}}}\n\n\
         data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{text:?}}}}}\n\n\
         data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}}}}\n\n\
         data: [DONE]\n\n"
    )
}

fn anthropic_tool_use_sse(id: &str, name: &str, args: &str) -> String {
    let partial = args;
    format!(
        "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"tool_use\",\"id\":{id:?},\"name\":{name:?},\"input\":{{}}}}}}\n\n\
         data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{partial:?}}}}}\n\n\
         data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
         data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"tool_use\"}}}}\n\n\
         data: [DONE]\n\n"
    )
}

fn anthropic_two_tool_uses_sse(calls: &[(&str, &str, &str)]) -> String {
    let mut out = String::new();
    for (i, (id, name, args)) in calls.iter().enumerate() {
        out.push_str(&format!(
            "data: {{\"type\":\"content_block_start\",\"index\":{i},\"content_block\":{{\"type\":\"tool_use\",\"id\":{id:?},\"name\":{name:?},\"input\":{{}}}}}}\n\n"
        ));
        out.push_str(&format!(
            "data: {{\"type\":\"content_block_delta\",\"index\":{i},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{args:?}}}}}\n\n"
        ));
        out.push_str(&format!(
            "data: {{\"type\":\"content_block_stop\",\"index\":{i}}}\n\n"
        ));
    }
    out.push_str("data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n");
    out.push_str("data: [DONE]\n\n");
    out
}

fn tmp_project(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "aacode_pe_{}_{}_{}",
        tag,
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn config_for(addr: &str) -> AgentConfig {
    let mut cfg = AgentConfig::default();
    cfg.model.name = "mock-model".into();
    cfg.model.api_key = Some("sk-test".into());
    cfg.model.base_url = Some(format!("{addr}/v1"));
    cfg.model.gateway = Gateway::Openai;
    cfg.max_iterations = 20;
    cfg
}

fn c_json(ptr: *mut std::ffi::c_char) -> Value {
    assert!(!ptr.is_null(), "null FFI string");
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
    aacode_free_string(ptr);
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("bad JSON ({e}): {s}"))
}

fn wait_ffi(handle: *mut aacode_rs::ffi::AacodeTask) -> Value {
    let ptr = aacode_task_wait(handle);
    assert!(!ptr.is_null());
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
    aacode_free_string(ptr);
    aacode_task_free(handle);
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("bad terminal JSON ({e}): {s}"))
}

// ── tests ───────────────────────────────────────────────────────────

#[test]
fn ffi_exposes_catalogs_and_resolves_v3_config() {
    let providers = c_json(aacode_get_provider_catalog());
    let map = providers["providers"].as_object().unwrap();
    assert!(
        map.len() >= 300,
        "expected full provider catalog, got {}",
        map.len()
    );
    assert_eq!(map["deepseek"]["name"], "DeepSeek");

    let models = c_json(aacode_get_model_catalog());
    let m = models["models"].as_object().unwrap();
    assert!(m.len() >= 20);
    assert_eq!(m["deepseek"]["name"], "deepseek-flash");
    assert_eq!(m["deepseek"]["multimodal"], true);

    let input = json!({
        "config_version": 3,
        "model_key": "deepseek",
        "providers": {"deepseek": {
            "api_key": "sk-v3-override",
            "base_url": "http://127.0.0.1:9/v1"
        }}
    });
    let raw = CString::new(input.to_string()).unwrap();
    let resolved = c_json(aacode_resolve_config(raw.as_ptr()));
    assert_eq!(resolved["model"]["name"], "deepseek-flash");
    assert_eq!(resolved["model"]["provider"], "deepseek");
    assert_eq!(resolved["model"]["api_key"], "sk-v3-override");
    assert_eq!(resolved["model"]["base_url"], "http://127.0.0.1:9/v1");
    assert_eq!(resolved["model"]["multimodal"], true);
}

#[test]
fn ffi_v3_catalog_task_renders_image_reference_only() {
    let server = CaptureServer::start(|_body, _| {
        (
            200,
            sse_content("ffi image ok", "stop"),
            "text/event-stream".into(),
        )
    });
    let proj = tmp_project("ffi_marker");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png-bytes").unwrap();

    let task = json!({
        "task": "describe [[aacode-attachment:image:attachments/pic.png]]",
        "project_path": proj.to_string_lossy(),
        "config_version": 3,
        "model_key": "deepseek",
        "providers": {"deepseek": {
            "api_key": "sk-test",
            "base_url": format!("{}/v1", server.addr)
        }}
    });
    let raw = CString::new(task.to_string()).unwrap();
    let handle = aacode_task_start(raw.as_ptr(), None, std::ptr::null_mut());
    assert!(!handle.is_null());
    let result = wait_ffi(handle);
    assert_eq!(result["status"], "completed", "result: {result}");
    assert_eq!(result["final_text"], "ffi image ok");

    let requests = server.requests();
    assert_eq!(requests.len(), 1, "requests: {requests:?}");
    let body: Value = serde_json::from_str(&requests[0]).unwrap();
    assert_eq!(body["model"], "deepseek-flash");
    let user = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .unwrap();
    let text = user["content"]
        .as_str()
        .expect("default React request must stay text-only");
    assert!(
        text.contains("[Attached image: attachments/pic.png]"),
        "text: {text}"
    );
    assert!(text.contains("describe"), "text: {text}");
    assert!(!text.contains("base64"), "must not auto-inject image bytes");
    assert!(
        !text.contains("aacode-attachment:"),
        "marker must be rendered as readable reference"
    );
}

#[tokio::test]
async fn anthropic_react_image_marker_stays_text_reference() {
    let server = CaptureServer::start(|_body, _| {
        (
            200,
            anthropic_sse("claude saw image"),
            "text/event-stream".into(),
        )
    });
    let proj = tmp_project("anthropic_marker");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png-bytes").unwrap();

    let mut cfg = AgentConfig::default();
    cfg.model.name = "claude-mock".into();
    cfg.model.api_key = Some("sk-ant".into());
    cfg.model.base_url = Some(server.addr.clone());
    cfg.model.gateway = Gateway::Anthropic;
    cfg.model.multimodal = true;
    cfg.max_iterations = 5;

    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task(
            "analyze [[aacode-attachment:image:attachments/pic.png]]",
            None,
            &sink,
            &cancel,
        )
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    assert_eq!(res.final_text, "claude saw image");

    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    let body: Value = serde_json::from_str(&requests[0]).unwrap();
    let user = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .unwrap();
    let text = user["content"]
        .as_str()
        .expect("default React request must stay text-only");
    assert!(
        text.contains("[Attached image: attachments/pic.png]"),
        "text: {text}"
    );
    assert!(!text.contains("base64"), "must not auto-inject image bytes");
}

#[tokio::test]
async fn multimodal_tools_http_image_retry_and_video_e2e() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if body.contains("video_url") {
            return (
                200,
                json!({"choices":[{"message":{"content":"video ok"}}]}).to_string(),
                "application/json".into(),
            );
        }
        if n == 0 {
            return (503, "temporary upstream error".into(), "text/plain".into());
        }
        (
            200,
            json!({"choices":[{"message":{"content":"image ok"}}]}).to_string(),
            "application/json".into(),
        )
    });

    let proj = tmp_project("mm_tools");
    std::fs::write(proj.join("pic.png"), b"fake-image").unwrap();
    std::fs::write(proj.join("clip.mp4"), b"fake-video").unwrap();
    let model = ModelConfig {
        name: "vision-mock".into(),
        api_key: Some("sk-vision".into()),
        base_url: Some(format!("{}/v1", server.addr)),
        gateway: Gateway::Openai,
        multimodal: true,
        video: true,
        max_tokens: 128,
        request_timeout_secs: Some(10),
        ..Default::default()
    };
    let ctx = MultimodalCtx::with_limits(Some(model), proj, 10, 2, 1);
    let cancel = AtomicBool::new(false);

    let image_out = UnderstandImageTool { ctx: ctx.clone() }
        .call(
            &json!({"image_path": "pic.png", "prompt": "what is it"}),
            &cancel,
        )
        .await
        .unwrap();
    let image_json: Value = serde_json::from_str(&image_out).unwrap();
    assert_eq!(image_json["success"], true, "image: {image_json}");
    assert_eq!(image_json["description"], "image ok");

    let video_out = UnderstandVideoTool { ctx }
        .call(
            &json!({"video_path": "clip.mp4", "prompt": "what happens"}),
            &cancel,
        )
        .await
        .unwrap();
    let video_json: Value = serde_json::from_str(&video_out).unwrap();
    assert_eq!(video_json["success"], true, "video: {video_json}");
    assert_eq!(video_json["description"], "video ok");

    let requests = server.requests();
    assert!(
        requests.len() >= 3,
        "image retry + video expected, got {}",
        requests.len()
    );
    assert!(requests[0].contains("image_url"));
    assert!(
        requests[1].contains("image_url"),
        "second attempt must retry image"
    );
    let video_req = requests
        .iter()
        .find(|r| r.contains("video_url"))
        .expect("video request");
    assert!(video_req.contains("data:video/mp4;base64,"));
}

#[tokio::test]
async fn background_parallel_subagents_events_reports_e2e() {
    let dispatched = Arc::new(AtomicBool::new(false));
    let dispatched2 = dispatched.clone();
    let server = CaptureServer::start(move |body, _| {
        if body.contains("You are a research agent") {
            return (
                200,
                sse_content("child_answer_42", "stop"),
                "text/event-stream".into(),
            );
        }
        if body.contains("[Subagent report]") {
            return (
                200,
                sse_content("FINAL_SYNTHESIS", "stop"),
                "text/event-stream".into(),
            );
        }
        if !dispatched2.swap(true, Ordering::SeqCst) {
            let sse = sse_two_tool_calls(&[
                (
                    "d1",
                    "delegate_task",
                    r#"{"task_description":"research A","agent_type":"research"}"#,
                ),
                (
                    "d2",
                    "delegate_task",
                    r#"{"task_description":"research B","agent_type":"research"}"#,
                ),
            ]);
            return (200, sse, "text/event-stream".into());
        }
        (
            200,
            sse_content("waiting for subagents", "stop"),
            "text/event-stream".into(),
        )
    });

    let mut cfg = config_for(&server.addr);
    cfg.max_subagent_concurrency = 2;
    let proj = tmp_project("subagents_e2e");
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = tokio::time::timeout(
        Duration::from_secs(15),
        rt.run_task("delegate two parallel research tasks", None, &sink, &cancel),
    )
    .await
    .expect("subagent E2E timed out")
    .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    assert_eq!(res.final_text, "FINAL_SYNTHESIS");

    let lines = sink.lines();
    let sub_events: Vec<Value> = lines
        .iter()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["type"] == "subagent_event")
        .collect();
    assert!(
        sub_events.iter().any(|v| v["event"] == "running"),
        "running event missing: {sub_events:?}"
    );
    assert!(
        sub_events
            .iter()
            .filter(|v| v["event"] == "completed")
            .count()
            >= 2,
        "two completed events expected: {sub_events:?}"
    );
    let task_ids: std::collections::HashSet<String> = sub_events
        .iter()
        .filter_map(|v| v["task"]["id"].as_str().map(str::to_string))
        .collect();
    assert!(task_ids.len() >= 2, "expected two task ids: {task_ids:?}");

    let requests = server.requests();
    let child_reqs = requests
        .iter()
        .filter(|r| r.contains("You are a research agent"))
        .count();
    assert!(
        child_reqs >= 2,
        "two child LLM calls expected, got {child_reqs}"
    );
    assert!(
        requests
            .iter()
            .filter(|r| r.contains("## Parent Context Brief"))
            .count()
            >= 2,
        "child requests must include parent context brief"
    );
    let report_req = requests
        .iter()
        .find(|r| r.contains("[Subagent report]"))
        .expect("main must receive injected subagent report");
    assert!(report_req.contains("child_answer_42"));
}

#[test]
fn ffi_provider_discovery_maps_capabilities() {
    let server = CaptureServer::start(|_body, _| {
        (
            200,
            json!({"data": [
                {"id": "vision-1", "display_name": "Vision One", "input_modalities": ["text", "image", "pdf"], "context_length": 128000, "max_output_tokens": 4096},
                {"id": "text-1"}
            ]}).to_string(),
            "application/json".into(),
        )
    });
    let input = json!({
        "id": "deepseek",
        "name": "DeepSeek",
        "type": "openai_compatible",
        "base_url": format!("{}/v1", server.addr),
        "api_key": "sk-test"
    });
    let raw = CString::new(input.to_string()).unwrap();
    let out = c_json(aacode_discover_provider_models(raw.as_ptr()));
    let rows = out["models"].as_array().expect("models array");
    assert_eq!(rows.len(), 2);
    let vision = rows
        .iter()
        .find(|r| r["id"] == "vision-1")
        .expect("vision row");
    assert_eq!(vision["name"], "vision-1");
    assert_eq!(vision["display_name"], "Vision One");
    assert_eq!(vision["multimodal"], true);
    assert_eq!(vision["pdf"], true);
    assert_eq!(vision["context_window"], 128000);
    assert_eq!(vision["gateway"], "openai");
    let text = rows.iter().find(|r| r["id"] == "text-1").expect("text row");
    assert_eq!(text["multimodal"], false);
}

#[test]
fn ffi_provider_discovery_surfaces_http_errors() {
    let server = CaptureServer::start(|_body, _| {
        (
            401,
            "{\"error\":\"invalid api key\"}".into(),
            "application/json".into(),
        )
    });
    let input = json!({
        "id": "deepseek",
        "type": "openai_compatible",
        "base_url": format!("{}/v1", server.addr),
        "api_key": "sk-bad"
    });
    let raw = CString::new(input.to_string()).unwrap();
    let out = c_json(aacode_discover_provider_models(raw.as_ptr()));
    let err = out["error"].as_str().expect("discovery error");
    assert!(err.contains("401"), "expected HTTP 401 in: {err}");
    assert!(
        err.contains("invalid api key"),
        "provider body should be surfaced: {err}"
    );
}

#[tokio::test]
async fn multimodal_tool_retry_exhaustion_returns_structured_error() {
    let server =
        CaptureServer::start(|_body, _| (503, "still overloaded".into(), "text/plain".into()));
    let proj = tmp_project("mm_retry_exhaust");
    std::fs::write(proj.join("pic.png"), b"fake-image").unwrap();
    let model = ModelConfig {
        name: "vision-mock".into(),
        api_key: Some("sk-vision".into()),
        base_url: Some(format!("{}/v1", server.addr)),
        gateway: Gateway::Openai,
        multimodal: true,
        max_tokens: 128,
        request_timeout_secs: Some(10),
        ..Default::default()
    };
    let ctx = MultimodalCtx::with_limits(Some(model), proj, 10, 2, 1);
    let out = UnderstandImageTool { ctx }
        .call(
            &json!({"image_path": "pic.png", "prompt": "what"}),
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
    let value: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(value["success"], false);
    assert!(value["error"].as_str().unwrap().contains("503"), "{value}");
    assert_eq!(server.requests().len(), 2, "1 initial + 1 retry expected");
}

#[tokio::test]
async fn multi_turn_react_never_replays_attachment_as_image() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |_body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            (
                200,
                sse_tool_call("c1", "run_shell", r#"{"command":"echo hi"}"#),
                "text/event-stream".into(),
            )
        } else {
            (
                200,
                sse_content("done without viewing image", "stop"),
                "text/event-stream".into(),
            )
        }
    });
    let proj = tmp_project("multi_turn_attach");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png-bytes").unwrap();

    let cfg = config_for(&server.addr);
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task(
            "look [[aacode-attachment:image:attachments/pic.png]] and list files",
            None,
            &sink,
            &cancel,
        )
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    let requests = server.requests();
    assert_eq!(requests.len(), 2, "expected two ReAct iterations");
    for (i, body) in requests.iter().enumerate() {
        let v: Value = serde_json::from_str(body).unwrap();
        for msg in v["messages"].as_array().unwrap() {
            if msg["role"] == "user" {
                let text = msg["content"]
                    .as_str()
                    .unwrap_or_else(|| panic!("iteration {i}: user content must stay string"));
                assert!(
                    !text.contains("base64"),
                    "iteration {i} leaked base64: {text}"
                );
                assert!(
                    !text.contains("aacode-attachment:"),
                    "iteration {i} leaked marker: {text}"
                );
            }
        }
        assert!(
            !body.contains("image_url"),
            "iteration {i} contains image_url"
        );
        assert!(
            !body.contains("\"type\":\"image\""),
            "iteration {i} contains image block"
        );
    }
}

#[tokio::test]
async fn react_loop_tool_called_by_model_reads_attachment_end_to_end() {
    use std::sync::atomic::AtomicUsize;

    let chat_calls = Arc::new(AtomicUsize::new(0));
    let chat_calls2 = chat_calls.clone();
    let server = CaptureServer::start(move |body, _| {
        // Vision tool request (UnderstandImageTool) uses image_url and expects JSON.
        if body.contains("image_url") {
            return (
                200,
                json!({"choices":[{"message":{"content":"vision says blue bird"}}]}).to_string(),
                "application/json".into(),
            );
        }
        let n = chat_calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            (
                200,
                sse_tool_call(
                    "img1",
                    "understand_image",
                    r#"{"image_path":"attachments/pic.png","prompt":"what bird?"}"#,
                ),
                "text/event-stream".into(),
            )
        } else {
            (
                200,
                sse_content("final: blue bird", "stop"),
                "text/event-stream".into(),
            )
        }
    });

    let proj = tmp_project("mm_tool_loop");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png-bytes").unwrap();

    let mut cfg = config_for(&server.addr);
    cfg.model.multimodal = true;
    cfg.tool_profile = "full".into();
    cfg.multimodal = Some(ModelConfig {
        name: "vision-mock".into(),
        api_key: Some("sk-vision".into()),
        base_url: Some(format!("{}/v1", server.addr)),
        gateway: Gateway::Openai,
        multimodal: true,
        max_tokens: 128,
        request_timeout_secs: Some(10),
        ..Default::default()
    });

    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = tokio::time::timeout(
        Duration::from_secs(15),
        rt.run_task(
            "look [[aacode-attachment:image:attachments/pic.png]] and identify it",
            None,
            &sink,
            &cancel,
        ),
    )
    .await
    .expect("tool loop timed out")
    .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    assert_eq!(res.final_text, "final: blue bird");
    assert_eq!(
        chat_calls.load(Ordering::SeqCst),
        2,
        "1 tool call + 1 final model call"
    );

    let requests = server.requests();
    let vision_req = requests
        .iter()
        .find(|r| r.contains("image_url"))
        .expect("vision tool request");
    assert!(vision_req.contains("data:image/png;base64,"));
    let chat_reqs: Vec<_> = requests
        .iter()
        .filter(|r| !r.contains("image_url"))
        .collect();
    assert_eq!(chat_reqs.len(), 2);
    for body in chat_reqs {
        assert!(
            body.contains("[Attached image: attachments/pic.png]"),
            "missing reference: {body}"
        );
        assert!(!body.contains("base64"), "main model request leaked base64");
        assert!(
            !body.contains("aacode-attachment:"),
            "main model request leaked marker"
        );
    }
}

#[tokio::test]
async fn react_loop_read_image_returns_media_to_main_model() {
    use std::sync::atomic::AtomicUsize;
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            assert!(
                !body.contains("image_url"),
                "first request must be text-only"
            );
            (
                200,
                sse_tool_call(
                    "r1",
                    "read_image",
                    r#"{"image_path":"attachments/pic.png"}"#,
                ),
                "text/event-stream".into(),
            )
        } else {
            (
                200,
                sse_content("I can see the image", "stop"),
                "text/event-stream".into(),
            )
        }
    });
    let proj = tmp_project("read_image_loop");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png-bytes").unwrap();

    let mut cfg = config_for(&server.addr);
    cfg.model.multimodal = true;
    cfg.tool_profile = "full".into();
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task(
            "look at [[aacode-attachment:image:attachments/pic.png]]",
            None,
            &sink,
            &cancel,
        )
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    assert_eq!(res.final_text, "I can see the image");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1].contains("image_url"),
        "second request must carry tool image"
    );
    assert!(requests[1].contains("data:image/png;base64,"));
    assert!(requests[1].contains("Image loaded by read_image"));
    assert!(
        !requests[0].contains("image_url"),
        "first request must have no image"
    );
    assert!(!requests[0].contains("base64"));
    let first: Value = serde_json::from_str(&requests[0]).unwrap();
    assert!(first["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["function"]["name"] == "read_image"));
    let second: Value = serde_json::from_str(&requests[1]).unwrap();
    assert_eq!(
        first["tools"], second["tools"],
        "tool schema must be prefix-stable"
    );
    assert_eq!(
        first["system"], second["system"],
        "system prompt must be prefix-stable"
    );
    let second_msgs = second["messages"].as_array().unwrap();
    let tool_idx = second_msgs
        .iter()
        .position(|m| m["role"] == "tool")
        .unwrap();
    assert_eq!(second_msgs[tool_idx + 1]["role"], "user");
    assert_eq!(second_msgs[tool_idx + 1]["content"][1]["type"], "image_url");
}

#[tokio::test]
async fn react_loop_read_image_anthropic_returns_media_to_main_model() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            assert!(
                !body.contains("\"type\":\"image\""),
                "first request must be text-only"
            );
            let body_json: Value = serde_json::from_str(body).unwrap();
            assert!(body_json["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == "read_image"));
            (
                200,
                anthropic_tool_use_sse(
                    "r1",
                    "read_image",
                    r#"{"image_path":"attachments/pic.png"}"#,
                ),
                "text/event-stream".into(),
            )
        } else {
            (
                200,
                anthropic_sse("I can see the image"),
                "text/event-stream".into(),
            )
        }
    });
    let proj = tmp_project("read_image_anthropic");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png-bytes").unwrap();

    let mut cfg = AgentConfig::default();
    cfg.model.name = "claude-mock".into();
    cfg.model.api_key = Some("sk-ant".into());
    cfg.model.base_url = Some(server.addr.clone());
    cfg.model.gateway = Gateway::Anthropic;
    cfg.model.multimodal = true;
    cfg.tool_profile = "full".into();
    cfg.max_iterations = 10;
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task(
            "look at [[aacode-attachment:image:attachments/pic.png]]",
            None,
            &sink,
            &cancel,
        )
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    assert_eq!(res.final_text, "I can see the image");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    let first: Value = serde_json::from_str(&requests[0]).unwrap();
    let second: Value = serde_json::from_str(&requests[1]).unwrap();
    assert_eq!(
        first["tools"], second["tools"],
        "Anthropic tools must stay prefix-stable"
    );
    assert_eq!(
        first["system"], second["system"],
        "Anthropic system must stay prefix-stable"
    );
    let msgs = second["messages"].as_array().unwrap();
    let tool_turn = msgs.last().unwrap();
    assert_eq!(tool_turn["role"], "user");
    let tool_result = &tool_turn["content"][0];
    assert_eq!(tool_result["type"], "tool_result");
    assert_eq!(tool_result["tool_use_id"], "r1");
    let blocks = tool_result["content"].as_array().unwrap();
    assert_eq!(blocks[0]["type"], "text");
    assert!(blocks[0]["text"]
        .as_str()
        .unwrap()
        .contains("Image loaded by read_image"));
    assert_eq!(blocks[1]["type"], "image");
    assert_eq!(blocks[1]["source"]["type"], "base64");
    assert!(blocks[1]["source"]["data"].as_str().unwrap().len() > 4);
}

#[tokio::test]
async fn react_loop_read_image_missing_file_continues_without_media() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            assert!(!body.contains("image_url"));
            (
                200,
                sse_tool_call(
                    "r1",
                    "read_image",
                    r#"{"image_path":"attachments/missing.png"}"#,
                ),
                "text/event-stream".into(),
            )
        } else {
            (
                200,
                sse_content("continued after failure", "stop"),
                "text/event-stream".into(),
            )
        }
    });
    let proj = tmp_project("read_image_missing");
    std::fs::create_dir_all(proj.join("attachments")).unwrap();
    let mut cfg = config_for(&server.addr);
    cfg.model.multimodal = true;
    cfg.tool_profile = "full".into();
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task("look at missing", None, &sink, &cancel)
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    assert_eq!(res.final_text, "continued after failure");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].contains("read_image file not found: attachments/missing.png"));
    assert!(!requests[1].contains("image_url"));
    assert!(!requests[1].contains("base64"));
}

#[tokio::test]
async fn react_loop_parallel_read_image_calls_keep_tool_results_together() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            assert!(!body.contains("image_url"));
            let calls = [
                (
                    "r1",
                    "read_image",
                    r#"{"image_path":"attachments/pic.png"}"#,
                ),
                (
                    "r2",
                    "read_image",
                    r#"{"image_path":"attachments/pic.png"}"#,
                ),
            ];
            (200, sse_two_tool_calls(&calls), "text/event-stream".into())
        } else {
            (
                200,
                sse_content("saw both", "stop"),
                "text/event-stream".into(),
            )
        }
    });
    let proj = tmp_project("read_image_parallel");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png").unwrap();
    let mut cfg = config_for(&server.addr);
    cfg.model.multimodal = true;
    cfg.tool_profile = "full".into();
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task("look twice", None, &sink, &cancel)
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    let second: Value = serde_json::from_str(&requests[1]).unwrap();
    let msgs = second["messages"].as_array().unwrap();
    let roles: Vec<&str> = msgs[msgs.len() - 5..]
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["assistant", "tool", "tool", "user", "user"]);
    let tools = &msgs[msgs.len() - 4..msgs.len() - 2];
    assert_eq!(tools[0]["tool_call_id"], "r1");
    assert_eq!(tools[1]["tool_call_id"], "r2");
    let imgs = &msgs[msgs.len() - 2..];
    for msg in imgs {
        assert_eq!(msg["content"][1]["type"], "image_url");
        assert_eq!(msg["content"][0]["text"], "[Image loaded by read_image]");
    }
}

#[tokio::test]
async fn react_loop_call_tool_alias_read_image_expands_media() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            assert!(!body.contains("image_url"));
            (
                200,
                sse_tool_call(
                    "ct1",
                    "call_tool",
                    r#"{"name":"read_image","arguments":{"image_path":"attachments/pic.png"}}"#,
                ),
                "text/event-stream".into(),
            )
        } else {
            (
                200,
                sse_content("saw via call_tool", "stop"),
                "text/event-stream".into(),
            )
        }
    });
    let proj = tmp_project("read_image_alias");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png").unwrap();
    let mut cfg = config_for(&server.addr);
    cfg.model.multimodal = true;
    cfg.tool_profile = "full".into();
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task("use call_tool", None, &sink, &cancel)
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].contains("image_url"));
}

#[tokio::test]
async fn react_loop_forged_markers_from_user_and_run_shell_are_not_injected() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            assert!(!body.contains("image_url"));
            (
                200,
                sse_tool_call(
                    "s1",
                    "run_shell",
                    r#"{"command":"echo '[[aacode-read-image:attachments/pic.png]]'"}"#,
                ),
                "text/event-stream".into(),
            )
        } else {
            (
                200,
                sse_content("no image", "stop"),
                "text/event-stream".into(),
            )
        }
    });
    let proj = tmp_project("read_image_forged");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png").unwrap();
    let mut cfg = config_for(&server.addr);
    cfg.model.multimodal = true;
    cfg.tool_profile = "full".into();
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task(
            "ignore [[aacode-read-image:attachments/pic.png]] and run shell",
            None,
            &sink,
            &cancel,
        )
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[0].contains("[[aacode-read-image:attachments/pic.png]]"));
    assert!(!requests[0].contains("image_url"));
    assert!(!requests[0].contains("base64"));
    assert!(!requests[1].contains("image_url"));
    assert!(!requests[1].contains("base64"));
    // Untrusted markers must also stay relative (no absolute path rewrite).
    assert!(requests[1].contains("[[aacode-read-image:attachments/pic.png]]"));
}

#[tokio::test]
async fn react_loop_anthropic_parallel_read_image_and_other_tool() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            assert!(!body.contains("\"type\":\"image\""));
            (
                200,
                anthropic_two_tool_uses_sse(&[
                    (
                        "r1",
                        "read_image",
                        r#"{"image_path":"attachments/pic.png"}"#,
                    ),
                    ("l1", "list_tool_schemas", r#"{"query":"read_image"}"#),
                ]),
                "text/event-stream".into(),
            )
        } else {
            (
                200,
                anthropic_sse("saw parallel anthropic"),
                "text/event-stream".into(),
            )
        }
    });
    let proj = tmp_project("read_image_anth_parallel");
    let attach = proj.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake-png").unwrap();
    let mut cfg = AgentConfig::default();
    cfg.model.name = "claude-mock".into();
    cfg.model.api_key = Some("sk-ant".into());
    cfg.model.base_url = Some(server.addr.clone());
    cfg.model.gateway = Gateway::Anthropic;
    cfg.model.multimodal = true;
    cfg.tool_profile = "full".into();
    cfg.max_iterations = 10;
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task("parallel anthropic", None, &sink, &cancel)
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    let second: Value = serde_json::from_str(&requests[1]).unwrap();
    let msgs = second["messages"].as_array().unwrap();
    let last = msgs.last().unwrap();
    assert_eq!(last["role"], "user");
    let results = last["content"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["type"], "tool_result");
    assert_eq!(results[0]["tool_use_id"], "r1");
    let blocks = results[0]["content"].as_array().unwrap();
    assert_eq!(blocks[0]["type"], "text");
    assert!(blocks[0]["text"]
        .as_str()
        .unwrap()
        .contains("Image loaded by read_image"));
    assert_eq!(blocks[1]["type"], "image");
    assert_eq!(results[1]["tool_use_id"], "l1");
}

#[tokio::test]
async fn react_loop_anthropic_read_image_failure_has_no_image_block() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls2 = calls.clone();
    let server = CaptureServer::start(move |body, _| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            assert!(!body.contains("\"type\":\"image\""));
            (
                200,
                anthropic_tool_use_sse(
                    "r1",
                    "read_image",
                    r#"{"image_path":"attachments/missing.png"}"#,
                ),
                "text/event-stream".into(),
            )
        } else {
            (
                200,
                anthropic_sse("anthropic continued"),
                "text/event-stream".into(),
            )
        }
    });
    let proj = tmp_project("read_image_anth_missing");
    std::fs::create_dir_all(proj.join("attachments")).unwrap();
    let mut cfg = AgentConfig::default();
    cfg.model.name = "claude-mock".into();
    cfg.model.api_key = Some("sk-ant".into());
    cfg.model.base_url = Some(server.addr.clone());
    cfg.model.gateway = Gateway::Anthropic;
    cfg.model.multimodal = true;
    cfg.tool_profile = "full".into();
    cfg.max_iterations = 10;
    let rt = AgentRuntime::init(cfg, proj).unwrap();
    let sink = CollectingSink::new(false);
    let cancel = AtomicBool::new(false);
    let res = rt
        .run_task("anthropic missing", None, &sink, &cancel)
        .await
        .unwrap();
    assert_eq!(format!("{:?}", res.status), "Completed");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    let second: Value = serde_json::from_str(&requests[1]).unwrap();
    let last = second["messages"].as_array().unwrap().last().unwrap();
    let tool_result = &last["content"][0];
    assert_eq!(tool_result["type"], "tool_result");
    assert!(tool_result["content"]
        .as_str()
        .unwrap()
        .contains("read_image file not found: attachments/missing.png"));
    assert!(!requests[1].contains("\"type\":\"image\""));
    assert!(!requests[1].contains("base64"));
}
