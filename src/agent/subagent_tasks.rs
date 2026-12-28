// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! In-process background sub-agent task registry shared by tools and ReAct loop.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::Semaphore;

static GLOBAL_CANCELS: OnceLock<Mutex<HashMap<String, Arc<AtomicBool>>>> = OnceLock::new();
static GLOBAL_NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn global_cancels() -> &'static Mutex<HashMap<String, Arc<AtomicBool>>> {
    GLOBAL_CANCELS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Cancel a background sub-agent from a host (FFI/UI) by task id.
pub fn cancel_task_global(id: &str) -> Value {
    let hit = global_cancels()
        .lock()
        .unwrap()
        .get(id)
        .cloned()
        .map(|flag| {
            flag.store(true, Ordering::SeqCst);
        })
        .is_some();
    if hit {
        json!({"success": true, "task_id": id, "status": "cancelling"})
    } else {
        json!({"success": false, "task_id": id, "error": "Task not found"})
    }
}

#[derive(Debug, Clone)]
pub struct SubagentTaskRecord {
    pub id: String,
    pub agent_type: String,
    pub description: String,
    pub status: String,
    pub result: Option<String>,
    pub error: Option<String>,
    pub cancel: Arc<std::sync::atomic::AtomicBool>,
}

pub struct SubagentTaskManager {
    tasks: Mutex<HashMap<String, SubagentTaskRecord>>,
    reports: Mutex<Vec<Value>>,
    events: Mutex<Vec<Value>>,
    parent_cancel: Mutex<Option<Arc<AtomicBool>>>,
    parent_context: Mutex<Option<crate::agent::subagent_context::ParentContext>>,
    next_id: AtomicU64,
    semaphore: Arc<Semaphore>,
}

impl SubagentTaskManager {
    pub fn new(concurrency: usize) -> Self {
        Self {
            tasks: Mutex::new(HashMap::new()),
            reports: Mutex::new(Vec::new()),
            events: Mutex::new(Vec::new()),
            parent_cancel: Mutex::new(None),
            parent_context: Mutex::new(None),
            next_id: AtomicU64::new(1),
            semaphore: Arc::new(Semaphore::new(concurrency.max(1))),
        }
    }

    pub fn concurrency(&self) -> Arc<Semaphore> {
        self.semaphore.clone()
    }

    /// Link this manager to the parent task's cancellation flag so FFI/host
    /// aborts (which drop the parent future without running its cancel branch)
    /// still cancel background sub-agents.
    pub fn set_parent_cancel(&self, flag: Arc<AtomicBool>) {
        *self.parent_cancel.lock().unwrap() = Some(flag);
    }

    pub fn set_parent_context(&self, ctx: crate::agent::subagent_context::ParentContext) {
        *self.parent_context.lock().unwrap() = Some(ctx);
    }

    pub fn parent_context(&self) -> Option<crate::agent::subagent_context::ParentContext> {
        self.parent_context.lock().unwrap().clone()
    }

    pub fn parent_cancelled(&self) -> bool {
        self.parent_cancel
            .lock()
            .unwrap()
            .as_ref()
            .map(|f| f.load(Ordering::SeqCst))
            .unwrap_or(false)
    }

    pub fn register(&self, agent_type: &str, description: &str) -> SubagentTaskRecord {
        let _ = self.next_id.fetch_add(1, Ordering::SeqCst);
        let n = GLOBAL_NEXT_ID.fetch_add(1, Ordering::SeqCst);
        let record = SubagentTaskRecord {
            id: format!("subagent_{n}"),
            agent_type: agent_type.to_string(),
            description: description.to_string(),
            status: "running".to_string(),
            result: None,
            error: None,
            cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        self.tasks
            .lock()
            .unwrap()
            .insert(record.id.clone(), record.clone());
        global_cancels()
            .lock()
            .unwrap()
            .insert(record.id.clone(), record.cancel.clone());
        self.events.lock().unwrap().push(json!({
            "type": "subagent_event",
            "event": "running",
            "task": {
                "id": record.id,
                "task_id": record.id,
                "agent_type": record.agent_type,
                "description": record.description,
                "status": "running",
                "result": Value::Null,
                "error": Value::Null,
            }
        }));
        record
    }

    pub fn finish(&self, id: &str, status: &str, result: Option<String>, error: Option<String>) {
        let mut tasks = self.tasks.lock().unwrap();
        if let Some(task) = tasks.get_mut(id) {
            task.status = status.to_string();
            task.result = result;
            task.error = error;
            let report = json!({
                "task_id": task.id,
                "agent_type": task.agent_type,
                "description": task.description,
                "status": task.status,
                "result": task.result,
                "error": task.error,
            });
            let event = json!({
                "type": "subagent_event",
                "event": task.status,
                "task": {
                    "id": task.id,
                    "task_id": task.id,
                    "agent_type": task.agent_type,
                    "description": task.description,
                    "status": task.status,
                    "result": task.result,
                    "error": task.error,
                }
            });
            drop(tasks);
            global_cancels().lock().unwrap().remove(id);
            self.events.lock().unwrap().push(event);
            self.reports.lock().unwrap().push(report);
        }
    }

    pub fn cancel(&self, id: &str) -> Value {
        let mut tasks = self.tasks.lock().unwrap();
        if let Some(task) = tasks.get_mut(id) {
            task.cancel.store(true, Ordering::SeqCst);
            if task.status == "running" || task.status == "pending" {
                task.status = "cancelling".to_string();
            }
            return json!({"task_id": id, "status": task.status});
        }
        json!({"task_id": id, "status": "error", "error": "Task not found"})
    }

    pub fn status(&self, id: &str) -> Value {
        self.tasks
            .lock()
            .unwrap()
            .get(id)
            .map(|t| {
                json!({
                    "task_id": t.id,
                    "agent_type": t.agent_type,
                    "description": t.description,
                    "status": t.status,
                    "result": t.result,
                    "error": t.error,
                })
            })
            .unwrap_or_else(|| json!({"task_id": id, "status": "error", "error": "Task not found"}))
    }

    pub fn drain_events(&self) -> Vec<Value> {
        let mut events = self.events.lock().unwrap();
        std::mem::take(&mut *events)
    }

    pub fn drain_reports(&self) -> Vec<Value> {
        let mut reports = self.reports.lock().unwrap();
        std::mem::take(&mut *reports)
    }

    pub fn has_pending(&self) -> bool {
        self.tasks
            .lock()
            .unwrap()
            .values()
            .any(|t| matches!(t.status.as_str(), "running" | "pending" | "cancelling"))
    }

    /// Request cancellation for every unfinished sub-agent task.
    pub fn cancel_all(&self) {
        let mut tasks = self.tasks.lock().unwrap();
        for task in tasks.values_mut() {
            if matches!(task.status.as_str(), "running" | "pending" | "cancelling") {
                task.cancel.store(true, Ordering::SeqCst);
                task.status = "cancelling".to_string();
            }
        }
    }

    pub async fn collect(
        &self,
        ids: Option<Vec<String>>,
        wait: bool,
        timeout: Option<std::time::Duration>,
    ) -> Value {
        let selected: Vec<String> = match ids {
            Some(v) if !v.is_empty() => v,
            _ => self.tasks.lock().unwrap().keys().cloned().collect(),
        };
        if wait {
            let deadline = timeout.map(|d| std::time::Instant::now() + d);
            loop {
                let done = selected.iter().all(|id| {
                    self.tasks
                        .lock()
                        .unwrap()
                        .get(id)
                        .map(|t| !matches!(t.status.as_str(), "running" | "pending" | "cancelling"))
                        .unwrap_or(true)
                });
                if done
                    || deadline
                        .map(|d| std::time::Instant::now() >= d)
                        .unwrap_or(false)
                {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            }
        }
        let rows: Vec<Value> = selected.iter().map(|id| self.status(id)).collect();
        json!({"tasks": rows})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_cancel_flag_is_observed() {
        let mgr = SubagentTaskManager::new(2);
        assert!(!mgr.parent_cancelled());
        let flag = Arc::new(AtomicBool::new(false));
        mgr.set_parent_cancel(flag.clone());
        assert!(!mgr.parent_cancelled());
        flag.store(true, Ordering::SeqCst);
        assert!(mgr.parent_cancelled());
    }

    #[test]
    fn has_pending_includes_cancelling_and_cancel_all_sets_flags() {
        let mgr = SubagentTaskManager::new(2);
        let task = mgr.register("code", "x");
        assert!(mgr.has_pending());
        mgr.cancel(&task.id);
        assert!(mgr.has_pending());
        mgr.cancel_all();
        assert!(task.cancel.load(Ordering::SeqCst));
    }
}
