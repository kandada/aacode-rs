// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! Delegation tool — delegate_task.
//!
//! `delegate_task` runs a specialized sub-agent (code/test/research) inline to
//! completion and returns its summary. The sub-agent uses a registry WITHOUT
//! delegation tools to prevent unbounded recursion.
//!
//! Ported from Python `core/main_agent.py` (delegate_task) + `core/sub_agent.py`.

use super::registry::{Tool, ToolRegistry};
use super::schema::{ParamType, ToolParameter, ToolSchema};
use crate::agent::sub_agent::run_sub_agent;
use crate::agent::subagent_context::{register_subagent_aux_tools, SubmitResultState};
use crate::agent::subagent_tasks::SubagentTaskManager;
use crate::config::AgentConfig;
use crate::error::Result;
use crate::llm::LlmClient;
use crate::stream::CollectingSink;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Factory that builds a sub-agent registry (no delegation tools).
pub type SubRegistryFactory = Arc<dyn Fn() -> ToolRegistry + Send + Sync>;

pub struct DelegateTaskTool {
    pub llm: Arc<dyn LlmClient>,
    pub config: AgentConfig,
    pub project_path: PathBuf,
    pub sub_registry: SubRegistryFactory,
    pub manager: Arc<SubagentTaskManager>,
    pub subagent_llm: Option<Arc<dyn LlmClient>>,
}

#[async_trait::async_trait]
impl Tool for DelegateTaskTool {
    fn lane(&self) -> Option<&'static str> {
        Some("delegate")
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "delegate_task",
            "Delegate a task to a specialized sub-agent (agent_type: general|code|test|research). Background by default; launch multiple tasks then collect_tasks(wait=true).",
            vec![
                ToolParameter::new("task_description", ParamType::String, true, "Task for the sub-agent", &["task", "description"]),
                ToolParameter::new("agent_type", ParamType::String, false, "general|code|test|research", &["type", "task_type"]),
                ToolParameter::new("background", ParamType::Boolean, false, "Run in background and return task_id (default true)", &[]),
            ],
        )
    }

    async fn call(&self, args: &Value, cancel: &AtomicBool) -> Result<String> {
        let task = args
            .get("task_description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if task.is_empty() {
            return Ok(json!({"success": false, "error": "missing task_description"}).to_string());
        }
        let agent_type = args
            .get("agent_type")
            .and_then(|v| v.as_str())
            .unwrap_or("general");
        let background = args
            .get("background")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let parent_ctx = self.manager.parent_context();
        let child_task = if let Some(ctx) = &parent_ctx {
            format!("{}\n\n## Assigned Task\n{}", ctx.summary(), task)
        } else {
            task.to_string()
        };
        let child_llm = self
            .subagent_llm
            .clone()
            .unwrap_or_else(|| self.llm.clone());
        if background {
            let record = self.manager.register(agent_type, task);
            let task_id = record.id.clone();
            let task_id_for_spawn = task_id.clone();
            let child_cancel = record.cancel.clone();
            let manager = self.manager.clone();
            let llm = child_llm.clone();
            let config = self.config.clone();
            let project_path = self.project_path.clone();
            let factory = self.sub_registry.clone();
            let task_text = child_task.clone();
            let agent = agent_type.to_string();
            let ctx_for_child = parent_ctx.clone();
            tokio::spawn(async move {
                let watcher = {
                    let watcher_manager = manager.clone();
                    let watcher_flag = child_cancel.clone();
                    let watcher_id = task_id_for_spawn.clone();
                    tokio::spawn(async move {
                        loop {
                            if watcher_manager.parent_cancelled()
                                && !watcher_flag.load(Ordering::SeqCst)
                            {
                                watcher_flag.store(true, Ordering::SeqCst);
                                let _ = watcher_manager.cancel(&watcher_id);
                            }
                            if watcher_flag.load(Ordering::SeqCst) {
                                break;
                            }
                            tokio::time::sleep(Duration::from_millis(25)).await;
                        }
                    })
                };
                let _permit = manager.concurrency().acquire_owned().await;
                let mut registry = (factory)();
                let submit_state = SubmitResultState::default();
                register_subagent_aux_tools(
                    &mut registry,
                    ctx_for_child.as_ref(),
                    submit_state.clone(),
                );
                let sink = CollectingSink::new(false);
                let outcome = tokio::time::timeout(
                    Duration::from_secs(config.timeouts.subagent.max(1)),
                    run_sub_agent(
                        &agent,
                        &task_text,
                        llm.as_ref(),
                        &registry,
                        &config,
                        &project_path,
                        &sink,
                        child_cancel.as_ref(),
                    ),
                )
                .await;
                watcher.abort();
                if child_cancel.load(Ordering::SeqCst) {
                    manager.finish(&task_id_for_spawn, "cancelled", None, None);
                    return;
                }
                match outcome {
                    Ok(Ok(text)) => {
                        let text = submit_state.summary().unwrap_or(text);
                        manager.finish(&task_id_for_spawn, "completed", Some(text), None)
                    }
                    Ok(Err(e)) => {
                        manager.finish(&task_id_for_spawn, "failed", None, Some(e.to_string()))
                    }
                    Err(_) => manager.finish(
                        &task_id_for_spawn,
                        "failed",
                        None,
                        Some("sub-agent timed out".into()),
                    ),
                }
            });
            return Ok(json!({
                "success": true,
                "task_id": task_id,
                "agent_type": agent_type,
                "status": "running",
                "background": true,
            })
            .to_string());
        }
        let mut registry = (self.sub_registry)();
        let submit_state = SubmitResultState::default();
        register_subagent_aux_tools(&mut registry, parent_ctx.as_ref(), submit_state.clone());
        let sink = CollectingSink::new(false);
        let summary = tokio::time::timeout(
            Duration::from_secs(self.config.timeouts.subagent.max(1)),
            run_sub_agent(
                agent_type,
                &child_task,
                child_llm.as_ref(),
                &registry,
                &self.config,
                &self.project_path,
                &sink,
                cancel,
            ),
        )
        .await
        .map_err(|_| crate::error::AacodeError::Tool("sub-agent timed out".into()))??;
        let summary = submit_state.summary().unwrap_or(summary);
        Ok(json!({
            "success": true,
            "agent_type": agent_type,
            "result": summary,
        })
        .to_string())
    }
}

pub struct CollectTasksTool {
    pub manager: Arc<SubagentTaskManager>,
}
#[async_trait::async_trait]
impl Tool for CollectTasksTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "collect_tasks",
            "Collect background sub-agent task results.",
            vec![
                ToolParameter::new(
                    "task_ids",
                    ParamType::Array,
                    false,
                    "Optional task ids",
                    &["ids"],
                ),
                ToolParameter::new(
                    "wait",
                    ParamType::Boolean,
                    false,
                    "Wait for running tasks (default true)",
                    &[],
                ),
                ToolParameter::new(
                    "timeout",
                    ParamType::Integer,
                    false,
                    "Optional wait timeout seconds",
                    &["timeout_seconds"],
                ),
            ],
        )
    }
    async fn call(&self, args: &Value, _cancel: &AtomicBool) -> Result<String> {
        let ids = match args.get("task_ids").or_else(|| args.get("ids")) {
            Some(Value::Array(arr)) => Some(
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect::<Vec<_>>(),
            ),
            Some(Value::String(s)) => {
                let v: Vec<String> = s
                    .split(',')
                    .map(str::trim)
                    .filter(|x| !x.is_empty())
                    .map(str::to_string)
                    .collect();
                (!v.is_empty()).then_some(v)
            }
            _ => None,
        };
        let wait = args.get("wait").and_then(|v| v.as_bool()).unwrap_or(true);
        let timeout = args
            .get("timeout")
            .or_else(|| args.get("timeout_seconds"))
            .and_then(|v| v.as_u64())
            .filter(|v| *v > 0)
            .map(Duration::from_secs);
        Ok(self.manager.collect(ids, wait, timeout).await.to_string())
    }
}

pub struct GetTaskStatusTool {
    pub manager: Arc<SubagentTaskManager>,
}
#[async_trait::async_trait]
impl Tool for GetTaskStatusTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "get_task_status",
            "Inspect one background sub-agent task.",
            vec![ToolParameter::new(
                "task_id",
                ParamType::String,
                true,
                "Task id",
                &["id"],
            )],
        )
    }
    async fn call(&self, args: &Value, _cancel: &AtomicBool) -> Result<String> {
        let id = args
            .get("task_id")
            .or_else(|| args.get("id"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        Ok(self.manager.status(id).to_string())
    }
}

pub struct CancelTaskTool {
    pub manager: Arc<SubagentTaskManager>,
}
#[async_trait::async_trait]
impl Tool for CancelTaskTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "cancel_task",
            "Cancel a running background sub-agent.",
            vec![ToolParameter::new(
                "task_id",
                ParamType::String,
                true,
                "Task id",
                &["id"],
            )],
        )
    }
    async fn call(&self, args: &Value, _cancel: &AtomicBool) -> Result<String> {
        let id = args
            .get("task_id")
            .or_else(|| args.get("id"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        Ok(self.manager.cancel(id).to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::types::{ChatMessage, LlmResponse};
    use crate::stream::EventSink;
    use std::sync::Mutex;

    struct OneShot {
        text: Mutex<Option<String>>,
    }
    #[async_trait::async_trait]
    impl LlmClient for OneShot {
        async fn chat_stream(
            &self,
            _m: &[ChatMessage],
            _t: &[Value],
            _e: &dyn EventSink,
            _c: &AtomicBool,
        ) -> Result<LlmResponse> {
            Ok(LlmResponse {
                text: self.text.lock().unwrap().take().unwrap_or_default(),
                ..Default::default()
            })
        }
        async fn validate(&self) -> Result<()> {
            Ok(())
        }
    }

    fn tmp() -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "aacode_deleg_{}_{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn delegate_runs_sub_agent() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let llm: Arc<dyn LlmClient> = Arc::new(OneShot {
                text: Mutex::new(Some("sub result".into())),
            });
            let factory: SubRegistryFactory = Arc::new(|| ToolRegistry::new());
            let tool = DelegateTaskTool {
                llm,
                config: AgentConfig::default(),
                project_path: tmp(),
                sub_registry: factory,
                manager: Arc::new(SubagentTaskManager::new(2)),
                subagent_llm: None,
            };
            let cancel = AtomicBool::new(false);
            let out = tool
                .call(
                    &json!({"task_description": "do sub", "agent_type": "code", "background": false}),
                    &cancel,
                )
                .await
                .unwrap();
            let v: Value = serde_json::from_str(&out).unwrap();
            assert_eq!(v["success"], true);
            assert_eq!(v["result"], "sub result");
        });
    }

    #[tokio::test]
    async fn delegate_missing_task() {
        let llm: Arc<dyn LlmClient> = Arc::new(OneShot {
            text: Mutex::new(None),
        });
        let factory: SubRegistryFactory = Arc::new(|| ToolRegistry::new());
        let tool = DelegateTaskTool {
            llm,
            config: AgentConfig::default(),
            project_path: tmp(),
            sub_registry: factory,
            manager: Arc::new(SubagentTaskManager::new(2)),
            subagent_llm: None,
        };
        let cancel = AtomicBool::new(false);
        let out = tool.call(&json!({}), &cancel).await.unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&out).unwrap()["success"],
            false
        );
    }
}

#[cfg(test)]
mod background_tests {
    use super::*;

    fn tmp() -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "aacode_deleg_bg_{}_{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    use crate::llm::types::{ChatMessage, LlmResponse};
    use crate::stream::EventSink;
    use std::sync::Mutex;

    struct OneShot {
        text: Mutex<Option<String>>,
    }
    #[async_trait::async_trait]
    impl LlmClient for OneShot {
        async fn chat_stream(
            &self,
            _m: &[ChatMessage],
            _t: &[Value],
            _e: &dyn EventSink,
            _c: &AtomicBool,
        ) -> Result<LlmResponse> {
            Ok(LlmResponse {
                text: self.text.lock().unwrap().take().unwrap_or_default(),
                ..Default::default()
            })
        }
        async fn validate(&self) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn background_delegate_returns_task_and_collects() {
        let llm: Arc<dyn LlmClient> = Arc::new(OneShot {
            text: Mutex::new(Some("bg result".into())),
        });
        let factory: SubRegistryFactory = Arc::new(|| ToolRegistry::new());
        let manager = Arc::new(SubagentTaskManager::new(2));
        let tool = DelegateTaskTool {
            llm,
            config: AgentConfig::default(),
            project_path: tmp(),
            sub_registry: factory,
            manager: manager.clone(),
            subagent_llm: None,
        };
        let cancel = AtomicBool::new(false);
        let out = tool
            .call(
                &json!({"task_description": "do bg", "agent_type": "code"}),
                &cancel,
            )
            .await
            .unwrap();
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["status"], "running");
        let task_id = v["task_id"].as_str().unwrap().to_string();
        let collect = CollectTasksTool {
            manager: manager.clone(),
        };
        let collected = collect
            .call(&json!({"task_ids": [task_id], "wait": true}), &cancel)
            .await
            .unwrap();
        let cv: Value = serde_json::from_str(&collected).unwrap();
        assert_eq!(cv["tasks"][0]["status"], "completed");
        assert_eq!(cv["tasks"][0]["result"], "bg result");
    }

    struct BlockingLlm {
        saw_cancel: Arc<AtomicBool>,
    }
    #[async_trait::async_trait]
    impl LlmClient for BlockingLlm {
        async fn chat_stream(
            &self,
            _m: &[ChatMessage],
            _t: &[Value],
            _e: &dyn EventSink,
            cancel: &AtomicBool,
        ) -> Result<LlmResponse> {
            loop {
                if cancel.load(Ordering::SeqCst) {
                    self.saw_cancel.store(true, Ordering::SeqCst);
                    return Err(crate::error::AacodeError::Cancelled);
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
        async fn validate(&self) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn parent_cancel_flag_stops_background_subagent() {
        let manager = Arc::new(SubagentTaskManager::new(2));
        let parent_cancel = Arc::new(AtomicBool::new(false));
        manager.set_parent_cancel(parent_cancel.clone());
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let llm: Arc<dyn LlmClient> = Arc::new(BlockingLlm {
            saw_cancel: saw_cancel.clone(),
        });
        let factory: SubRegistryFactory = Arc::new(|| ToolRegistry::new());
        let tool = DelegateTaskTool {
            llm,
            config: AgentConfig::default(),
            project_path: tmp(),
            sub_registry: factory,
            manager: manager.clone(),
            subagent_llm: None,
        };
        let cancel = AtomicBool::new(false);
        let out = tool
            .call(
                &json!({"task_description": "wait", "agent_type": "code"}),
                &cancel,
            )
            .await
            .unwrap();
        let v: Value = serde_json::from_str(&out).unwrap();
        let task_id = v["task_id"].as_str().unwrap().to_string();
        tokio::time::sleep(Duration::from_millis(80)).await;
        parent_cancel.store(true, Ordering::SeqCst);
        let mut status = String::new();
        for _ in 0..100 {
            status = manager.status(&task_id)["status"]
                .as_str()
                .unwrap_or("")
                .to_string();
            if status == "cancelled" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(status, "cancelled");
        assert!(
            saw_cancel.load(Ordering::SeqCst),
            "subagent LLM must observe cancellation"
        );
    }
}
