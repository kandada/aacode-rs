// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! Tool system: schema, registry, and the concrete tools.

pub mod backend;
pub mod registry;
pub mod schema;
pub mod shell;

pub mod code_tools;
pub mod delegate;
pub mod history;
pub mod jobs;
pub mod mcp;
pub mod mobile;
pub mod multimodal;
pub mod session_tools;
pub mod skills;
pub mod todo;
pub mod web;

#[cfg(feature = "browser")]
pub mod browser;

pub use backend::{BackendKind, ShellBackend};
pub use registry::{Tool, ToolRegistry};
pub use schema::{ParamType, ToolParameter, ToolSchema};
pub use shell::{SharedShell, ShellTool};

use crate::config::AgentConfig;
use crate::llm::{build_client, LlmClient};
use crate::mcp::{McpManager, McpServerSpec};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;

/// Build the sub-agent registry: all tools EXCEPT delegation (prevents
/// recursion) and MCP by default (kept lean).
pub fn build_sub_registry(
    backend: Arc<dyn ShellBackend>,
    project_path: PathBuf,
    config: &AgentConfig,
) -> ToolRegistry {
    let mut reg = ToolRegistry::new();
    // (c) 2026 xiefujin <490021684@qq.com> — GPL-3.0
    reg.enable_sanitizer(&project_path, sanitize_limits_from(config));
    let _ = register_core_tools(&mut reg, backend, &project_path, config);
    reg.install_meta_schemas();
    apply_tool_profile(&mut reg, config);
    reg
}

/// Map the agent's output limits onto the observation sanitiser.
fn sanitize_limits_from(config: &AgentConfig) -> crate::observation::SanitizeLimits {
    crate::observation::SanitizeLimits {
        // 0 = no text truncation (see `d_tool_output`).
        max_observation_chars: config.limits.tool_output_chars,
        ..Default::default()
    }
}

/// Build the full default registry with every tool wired up.
pub fn build_default_registry(
    backend: Arc<dyn ShellBackend>,
    project_path: PathBuf,
    config: &AgentConfig,
) -> ToolRegistry {
    // (c) 2026 xiefujin <490021684@qq.com> — GPL-3.0
    build_default_registry_with_holder(backend, project_path, config).0
}

/// Build the full default registry and return the session-id holder
/// so callers can keep the todo store in sync with the active session.
pub fn build_default_registry_with_holder(
    backend: Arc<dyn ShellBackend>,
    project_path: PathBuf,
    config: &AgentConfig,
) -> (ToolRegistry, Arc<Mutex<Option<String>>>) {
    let mut reg = ToolRegistry::new();
    reg.enable_sanitizer(&project_path, sanitize_limits_from(config));
    let holder = register_core_tools(&mut reg, backend.clone(), &project_path, config);

    // MCP tools.
    let mcp_specs: Vec<McpServerSpec> = Vec::new(); // configured externally in future
    let mcp_mgr = Arc::new(McpManager::new(mcp_specs, config.timeouts.web_request));
    reg.register(Box::new(mcp::ListMcpToolsTool {
        mgr: mcp_mgr.clone(),
    }));
    reg.register(Box::new(mcp::CallMcpToolTool {
        mgr: mcp_mgr.clone(),
    }));
    reg.register(Box::new(mcp::McpStatusTool { mgr: mcp_mgr }));

    // Delegation tools (sub-agent uses a delegation-free registry).
    let llm: Arc<dyn LlmClient> = Arc::from(build_client(&config.model));
    let subagent_llm: Option<Arc<dyn LlmClient>> = if config.subagent_model.trim().is_empty() {
        None
    } else {
        let child_model = config.resolve_subagent_model();
        Some(Arc::from(build_client(&child_model)))
    };
    let sub_backend = backend.clone();
    let sub_pp = project_path.clone();
    let sub_cfg = config.clone();
    let factory: delegate::SubRegistryFactory =
        Arc::new(move || build_sub_registry(sub_backend.clone(), sub_pp.clone(), &sub_cfg));
    let manager = Arc::new(crate::agent::subagent_tasks::SubagentTaskManager::new(
        config.max_subagent_concurrency.max(1) as usize,
    ));
    reg.set_subagent_manager(manager.clone());
    reg.register(Box::new(delegate::DelegateTaskTool {
        llm,
        config: config.clone(),
        project_path: project_path.clone(),
        sub_registry: factory,
        manager: manager.clone(),
        subagent_llm,
    }));
    reg.register(Box::new(delegate::CollectTasksTool {
        manager: manager.clone(),
    }));
    reg.register(Box::new(delegate::GetTaskStatusTool {
        manager: manager.clone(),
    }));
    reg.register(Box::new(delegate::CancelTaskTool { manager }));

    reg.install_meta_schemas();
    apply_tool_profile(&mut reg, config);
    (reg, holder)
}

fn apply_tool_profile(reg: &mut ToolRegistry, config: &AgentConfig) {
    reg.set_profile(
        &config.tool_profile,
        config.safety.permission_mode == crate::config::PermissionMode::ReadOnly,
    );
    let media_capable = config.enable_media_tools
        && (config.model.multimodal
            || config
                .multimodal
                .as_ref()
                .map(|m| m.multimodal || m.video || m.audio || m.pdf)
                .unwrap_or(false));
    if !media_capable {
        reg.deactivate_where(|n| n.starts_with("understand_") || n.starts_with("analyze_image"));
    }
    if !config.model.multimodal || !config.enable_media_tools {
        reg.deactivate_where(|n| n == "read_image");
    }
}

/// Register the core tool set shared by main + sub agents.
/// Returns the shared session-id holder for todo tools.
fn register_core_tools(
    reg: &mut ToolRegistry,
    backend: Arc<dyn ShellBackend>,
    project_path: &PathBuf,
    config: &AgentConfig,
) -> Arc<Mutex<Option<String>>> {
    // Clone backend before ShellTool consumes it — needed by ExecutePythonTool later.
    let backend_for_python = backend.clone();
    let backend_for_jobs = backend.clone();
    let backend_for_mobile = backend.clone();

    // Background jobs (same backend; process-local, best-effort cancel).
    let job_store = jobs::store_for_project(project_path);

    // run_shell (native OS shell on desktop, fastshell sandbox on mobile)
    reg.register(Box::new(
        ShellTool::new(
            backend,
            project_path.clone(),
            config.limits.tool_output_chars,
            config.limits.tool_output_lines,
            config.timeouts.shell_command,
            config.timeouts.shell_idle,
            config.safety.clone(),
        )
        .with_jobs(
            job_store.clone(),
            config.timeouts.shell_background,
            config.timeouts.shell_foreground_max,
        ),
    ));
    reg.register(Box::new(jobs::JobStartTool {
        backend: backend_for_jobs,
        project_path: project_path.clone(),
        timeout_secs: config.timeouts.shell_background,
        idle_timeout_secs: config.timeouts.shell_idle,
        store: job_store.clone(),
    }));
    reg.register(Box::new(jobs::JobStatusTool {
        store: job_store.clone(),
    }));
    reg.register(Box::new(jobs::JobCollectTool {
        store: job_store.clone(),
        project_path: project_path.clone(),
    }));
    reg.register(Box::new(jobs::JobCancelTool {
        store: job_store.clone(),
    }));
    reg.register(Box::new(jobs::JobListTool { store: job_store }));

    // Read-only Mobile Use observation tools (ui snapshot/find/list/wait).
    // Mutating ui_* stay host-only until per-call approval exists.
    for tool in [
        Box::new(mobile::UiBackendsTool {
            backend: backend_for_mobile.clone(),
        }) as Box<dyn Tool>,
        Box::new(mobile::UiListWindowsTool {
            backend: backend_for_mobile.clone(),
        }),
        Box::new(mobile::UiSnapshotTool {
            backend: backend_for_mobile.clone(),
        }),
        Box::new(mobile::UiFindTool {
            backend: backend_for_mobile.clone(),
        }),
        Box::new(mobile::UiWaitTool {
            backend: backend_for_mobile.clone(),
        }),
    ] {
        reg.register(tool);
    }

    // Todo tools (shared store + session-id resolver)
    let session_id_holder: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let sid = session_id_holder.clone();
    let todo_store = Arc::new(todo::TodoStore::with_session_resolver(
        project_path,
        Arc::new(move || sid.lock().unwrap().clone()),
    ));
    reg.register(Box::new(todo::AddTodoTool {
        store: todo_store.clone(),
    }));
    reg.register(Box::new(todo::MarkTodoTool {
        store: todo_store.clone(),
    }));
    reg.register(Box::new(todo::UpdateTodoTool {
        store: todo_store.clone(),
    }));
    reg.register(Box::new(todo::TodoSummaryTool {
        store: todo_store.clone(),
    }));
    reg.register(Box::new(todo::AddExecutionRecordTool));
    reg.register(Box::new(todo::ListTodoFilesTool { store: todo_store }));

    // Web tools
    reg.register(Box::new(web::SearchWebTool::new(
        config.search.clone(),
        config.timeouts.web_request,
    )));
    reg.register(Box::new(web::FetchUrlTool {
        project_path: project_path.clone(),
        timeout_secs: config.timeouts.web_request,
    }));
    reg.register(Box::new(web::SearchCodeTool {
        cfg: config.search.clone(),
        timeout_secs: config.timeouts.web_request,
    }));

    // Browser tools (fastbrowser, offscreen host WebView). Registered only when
    // a browser backend is available (feature `browser` + host registered ops).
    #[cfg(feature = "browser")]
    browser::register(reg, project_path.clone());

    // Skills
    reg.register(Box::new(skills::RunSkillsTool {
        project_path: project_path.clone(),
        user_dir: config.skills.user_dir.as_ref().map(PathBuf::from),
        vfs_skills_dir: config.skills.vfs_skills_dir.clone(),
        extra_builtins: config.skills.extra_builtins.clone(),
        timeout_secs: config.timeouts.skill_discovery,
    }));

    // Session tools
    reg.register(Box::new(session_tools::ListSessionsTool {
        project_path: project_path.clone(),
        active_session_id: session_id_holder.clone(),
    }));
    reg.register(Box::new(session_tools::GetConversationHistoryTool {
        project_path: project_path.clone(),
        active_session_id: session_id_holder.clone(),
    }));
    reg.register(Box::new(session_tools::GetSessionStatsTool {
        project_path: project_path.clone(),
    }));
    reg.register(Box::new(session_tools::DeleteSessionTool {
        project_path: project_path.clone(),
    }));
    reg.register(Box::new(session_tools::SwitchSessionTool {
        project_path: project_path.clone(),
    }));
    reg.register(Box::new(session_tools::NewSessionTool {
        project_path: project_path.clone(),
    }));
    reg.register(Box::new(session_tools::ContinueSessionTool {
        project_path: project_path.clone(),
    }));

    // Read-only history retrieval (for messages omitted by the retrieval
    // cutoff). Never switches the active session.
    reg.register(Box::new(history::SearchHistoryTool {
        project_path: project_path.clone(),
        active_session_id: session_id_holder.clone(),
    }));
    reg.register(Box::new(history::ReadHistoryTool {
        project_path: project_path.clone(),
        active_session_id: session_id_holder.clone(),
    }));

    // Code tools (execute_python, run_tests, debug_code, analyze_code)
    reg.register(Box::new(code_tools::ExecutePythonTool {
        project_path: project_path.clone(),
        backend: backend_for_python,
        default_timeout_secs: config.timeouts.code_execution,
    }));
    reg.register(Box::new(code_tools::RunTestsTool {
        project_path: project_path.clone(),
    }));
    reg.register(Box::new(code_tools::DebugCodeTool {
        project_path: project_path.clone(),
    }));
    reg.register(Box::new(code_tools::AnalyzeCodeTool {
        project_path: project_path.clone(),
    }));

    // Multimodal tools
    let mm_ctx = multimodal::MultimodalCtx::with_limits(
        config.multimodal.clone(),
        project_path.clone(),
        config.timeouts.web_request,
        config.multimodal_max_concurrency.max(1) as usize,
        config.multimodal_max_retries,
    );
    reg.register(Box::new(multimodal::UnderstandImageTool {
        ctx: mm_ctx.clone(),
    }));
    reg.register(Box::new(multimodal::UnderstandVideoTool {
        ctx: mm_ctx.clone(),
    }));
    reg.register(Box::new(multimodal::UnderstandUiDesignTool {
        ctx: mm_ctx.clone(),
    }));
    reg.register(Box::new(multimodal::ReadImageTool {
        project_path: project_path.clone(),
        main_model: config.model.clone(),
    }));
    reg.register(Box::new(multimodal::ImageConsistencyTool { ctx: mm_ctx }));

    session_id_holder
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::backend::NativeShell;

    fn make_backend() -> (Arc<dyn ShellBackend>, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "aacode_reg_{}_{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        (Arc::new(NativeShell::new()), dir)
    }

    #[test]
    fn default_registry_has_all_tools() {
        let (backend, dir) = make_backend();
        let mut cfg = AgentConfig::default();
        cfg.model.api_key = Some("x".into());
        let reg = build_default_registry(backend, dir, &cfg);
        for name in [
            "run_shell",
            "add_todo_item",
            "mark_todo_completed",
            "update_todo_item",
            "get_todo_summary",
            "list_todo_files",
            "search_web",
            "fetch_url",
            "search_code",
            "run_skills",
            "list_sessions",
            "get_conversation_history",
            "get_session_stats",
            "delete_session",
            "switch_session",
            "new_session",
            "continue_session",
            "read_image",
            "understand_image",
            "understand_video",
            "understand_ui_design",
            "analyze_image_consistency",
            "list_mcp_tools",
            "call_mcp_tool",
            "get_mcp_status",
            "delegate_task",
        ] {
            assert!(reg.contains(name), "missing tool: {name}");
        }
    }

    #[cfg(feature = "browser")]
    #[test]
    fn browser_tools_absent_without_host_webview() {
        // No host WebView is registered in tests → the default registry must not
        // advertise browser tools (agent behaves exactly as before).
        let (backend, dir) = make_backend();
        let mut cfg = AgentConfig::default();
        cfg.model.api_key = Some("x".into());
        let reg = build_default_registry(backend, dir, &cfg);
        assert!(!reg.contains("fetch_rendered"));
        assert!(!reg.contains("browser_tools"));
        assert!(!reg.contains("browser_call"));
    }

    #[test]
    fn sub_registry_excludes_delegation() {
        let (backend, dir) = make_backend();
        let cfg = AgentConfig::default();
        let reg = build_sub_registry(backend, dir, &cfg);
        assert!(reg.contains("run_shell"));
        assert!(!reg.contains("delegate_task"));
        assert!(!reg.contains("list_mcp_tools"));
    }

    #[test]
    fn native_tools_export_nonempty() {
        let (backend, dir) = make_backend();
        let mut cfg = AgentConfig::default();
        cfg.model.api_key = Some("x".into());
        let reg = build_default_registry(backend, dir, &cfg);
        assert!(!reg.openai_tools().is_empty());
        assert!(!reg.anthropic_tools().is_empty());
    }
}
