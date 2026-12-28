// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full terms.

//! Parent context brief + read-only history tools shared with sub-agents.

use crate::error::Result;
use crate::llm::types::ChatMessage;
use crate::tools::registry::{Tool, ToolRegistry};
use crate::tools::schema::{ParamType, ToolParameter, ToolSchema};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone)]
pub struct ParentContext {
    pub parent_session_id: String,
    pub project_path: String,
    pub messages: Arc<Vec<ChatMessage>>,
}

impl ParentContext {
    pub fn new(
        parent_session_id: impl Into<String>,
        project_path: impl Into<String>,
        messages: Vec<ChatMessage>,
    ) -> Self {
        Self {
            parent_session_id: parent_session_id.into(),
            project_path: project_path.into(),
            messages: Arc::new(messages),
        }
    }

    fn redact(text: &str) -> String {
        static RE: OnceLock<regex::Regex> = OnceLock::new();
        let re = RE.get_or_init(|| regex::Regex::new(r"sk-[A-Za-z0-9_\-]{8,}").unwrap());
        re.replace_all(text, "sk-***").to_string()
    }

    fn visible_messages(&self) -> Vec<(usize, &ChatMessage)> {
        self.messages
            .iter()
            .filter(|m| m.role != "system")
            .enumerate()
            .collect()
    }

    pub fn summary(&self) -> String {
        let visible = self.visible_messages();
        let last_user = visible
            .iter()
            .rev()
            .find(|(_, m)| m.role == "user")
            .map(|(_, m)| Self::redact(m.content.trim()))
            .unwrap_or_default();
        let objective: String = last_user.chars().take(400).collect();
        let mut out = String::new();
        out.push_str("## Parent Context Brief\n");
        out.push_str(&format!(
            "- parent_session_id: {}\n",
            self.parent_session_id
        ));
        out.push_str(&format!("- workspace: {}\n", self.project_path));
        out.push_str(&format!("- snapshot_messages: {}\n", visible.len()));
        out.push_str("\n### Objective\n");
        if objective.is_empty() {
            out.push_str("(none)\n");
        } else {
            out.push_str(&objective);
            out.push('\n');
        }
        out.push_str("\n### Recent user messages\n");
        let users: Vec<_> = visible
            .iter()
            .filter(|(_, m)| m.role == "user")
            .rev()
            .take(4)
            .collect();
        if users.is_empty() {
            out.push_str("(none)\n");
        } else {
            for (idx, m) in users.iter().rev() {
                let text: String = Self::redact(m.content.trim()).chars().take(240).collect();
                out.push_str(&format!("[{}] {}\n", idx + 1, text));
            }
        }
        out.push_str("\n### Parent notes\n");
        let notes: Vec<_> = visible
            .iter()
            .filter(|(_, m)| m.role == "assistant")
            .rev()
            .take(4)
            .collect();
        if notes.is_empty() {
            out.push_str("(none)\n");
        } else {
            for (idx, m) in notes.iter().rev() {
                let text: String = Self::redact(m.content.trim()).chars().take(240).collect();
                if !text.is_empty() {
                    out.push_str(&format!("[{}] {}\n", idx + 1, text));
                }
            }
        }
        out.push_str("\nParent history is read-only. Use search_parent_history / read_parent_history / get_parent_summary for more detail.");
        out
    }

    pub fn search(&self, query: &str, limit: usize, max_chars: usize) -> String {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return "{}".into();
        }
        let limit = limit.max(1).min(50);
        let max_chars = max_chars.max(200).min(30000);
        let mut hits = Vec::new();
        let mut used = 0usize;
        for (idx, m) in self.visible_messages() {
            let content = Self::redact(&m.content);
            let hay = content.to_lowercase();
            let tool_args = m
                .tool_calls
                .as_ref()
                .map(|tcs| format!("{tcs:?}"))
                .unwrap_or_default()
                .to_lowercase();
            if !hay.contains(&q) && !tool_args.contains(&q) {
                continue;
            }
            let pos = hay.find(&q).unwrap_or(0);
            let start = content
                .char_indices()
                .map(|(i, _)| i)
                .filter(|i| *i <= pos)
                .last()
                .unwrap_or(0);
            let snippet: String = content[start..].chars().take(300).collect();
            let line = format!("[{}] {}: {}", idx + 1, m.role, snippet);
            if used + line.len() > max_chars && !hits.is_empty() {
                break;
            }
            used += line.len();
            hits.push(line);
            if hits.len() >= limit {
                break;
            }
        }
        if hits.is_empty() {
            "{}".into()
        } else {
            hits.join("\n")
        }
    }

    pub fn read(&self, start_index: usize, max_messages: usize, max_chars: usize) -> String {
        let visible = self.visible_messages();
        let max_messages = max_messages.clamp(1, 50);
        let max_chars = max_chars.clamp(200, 30000);
        let mut out = Vec::new();
        let mut used = 0usize;
        for (idx, m) in visible.into_iter().skip(start_index).take(max_messages) {
            let content = Self::redact(&m.content);
            let snippet: String = content.chars().take(600).collect();
            let line = format!("[{}] {}: {}", idx + 1, m.role, snippet);
            if used + line.len() > max_chars && !out.is_empty() {
                break;
            }
            used += line.len();
            out.push(line);
        }
        if out.is_empty() {
            "{}".into()
        } else {
            out.join("\n")
        }
    }
}

fn json_str(args: &Value, keys: &[&str]) -> String {
    keys.iter()
        .find_map(|k| args.get(*k).and_then(|v| v.as_str()))
        .unwrap_or("")
        .to_string()
}

pub struct SearchParentHistoryTool {
    pub ctx: ParentContext,
}
#[async_trait::async_trait]
impl Tool for SearchParentHistoryTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "search_parent_history",
            "Search the parent conversation history (read-only, redacted).",
            vec![
                ToolParameter::new(
                    "query",
                    ParamType::String,
                    true,
                    "Search text",
                    &["q", "keyword"],
                ),
                ToolParameter::new(
                    "limit",
                    ParamType::Integer,
                    false,
                    "Max matches (default 20)",
                    &["max_results"],
                ),
                ToolParameter::new(
                    "max_chars",
                    ParamType::Integer,
                    false,
                    "Max total chars",
                    &[],
                ),
            ],
        )
    }
    async fn call(&self, args: &Value, _c: &std::sync::atomic::AtomicBool) -> Result<String> {
        let query = json_str(args, &["query", "q", "keyword"]);
        if query.is_empty() {
            return Ok(json!({"error":"query is required"}).to_string());
        }
        let limit = args
            .get("limit")
            .or_else(|| args.get("max_results"))
            .and_then(|v| v.as_u64())
            .unwrap_or(20) as usize;
        let max_chars = args
            .get("max_chars")
            .and_then(|v| v.as_u64())
            .unwrap_or(12000) as usize;
        let text = self.ctx.search(&query, limit, max_chars);
        if text == "{}" {
            Ok(json!({"matches":[]}).to_string())
        } else {
            Ok(json!({"matches": text}).to_string())
        }
    }
}

pub struct ReadParentHistoryTool {
    pub ctx: ParentContext,
}
#[async_trait::async_trait]
impl Tool for ReadParentHistoryTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "read_parent_history",
            "Read a bounded range of parent history by index.",
            vec![
                ToolParameter::new(
                    "start_index",
                    ParamType::Integer,
                    false,
                    "0-based start index",
                    &["start"],
                ),
                ToolParameter::new(
                    "max_messages",
                    ParamType::Integer,
                    false,
                    "Max messages (default 20)",
                    &["limit"],
                ),
                ToolParameter::new(
                    "max_chars",
                    ParamType::Integer,
                    false,
                    "Max total chars",
                    &[],
                ),
            ],
        )
    }
    async fn call(&self, args: &Value, _c: &std::sync::atomic::AtomicBool) -> Result<String> {
        let start = args
            .get("start_index")
            .or_else(|| args.get("start"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let max_messages = args
            .get("max_messages")
            .or_else(|| args.get("limit"))
            .and_then(|v| v.as_u64())
            .unwrap_or(20) as usize;
        let max_chars = args
            .get("max_chars")
            .and_then(|v| v.as_u64())
            .unwrap_or(12000) as usize;
        let text = self.ctx.read(start, max_messages, max_chars);
        if text == "{}" {
            Ok(json!({"messages":[]}).to_string())
        } else {
            Ok(json!({"messages": text}).to_string())
        }
    }
}

pub struct GetParentSummaryTool {
    pub ctx: ParentContext,
}
#[async_trait::async_trait]
impl Tool for GetParentSummaryTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "get_parent_summary",
            "Get the parent context brief.",
            vec![],
        )
    }
    async fn call(&self, _args: &Value, _c: &std::sync::atomic::AtomicBool) -> Result<String> {
        Ok(json!({"summary": self.ctx.summary()}).to_string())
    }
}

#[derive(Clone, Default)]
pub struct SubmitResultState(pub Arc<Mutex<Option<Value>>>);
impl SubmitResultState {
    pub fn set(&self, value: Value) {
        *self.0.lock().unwrap() = Some(value);
    }
    pub fn summary(&self) -> Option<String> {
        self.0.lock().unwrap().as_ref().and_then(|v| {
            v.get("summary")
                .and_then(|s| s.as_str())
                .map(str::to_string)
        })
    }
}

pub struct SubmitResultTool {
    pub state: SubmitResultState,
}
#[async_trait::async_trait]
impl Tool for SubmitResultTool {
    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            "submit_result",
            "Submit the final structured result for this sub-agent exactly once.",
            vec![
                ToolParameter::new(
                    "summary",
                    ParamType::String,
                    true,
                    "Concise final summary",
                    &["result"],
                ),
                ToolParameter::new(
                    "files_changed",
                    ParamType::Array,
                    false,
                    "Changed files",
                    &["files"],
                ),
                ToolParameter::new(
                    "next_steps",
                    ParamType::Array,
                    false,
                    "Remaining steps",
                    &[],
                ),
                ToolParameter::new("errors", ParamType::Array, false, "Errors encountered", &[]),
                ToolParameter::new(
                    "key_evidence",
                    ParamType::Array,
                    false,
                    "Key evidence",
                    &["evidence"],
                ),
            ],
        )
    }
    async fn call(&self, args: &Value, _c: &std::sync::atomic::AtomicBool) -> Result<String> {
        let summary = args
            .get("summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if summary.is_empty() {
            return Ok(json!({"error":"submit_result requires a non-empty summary"}).to_string());
        }
        let mut v = args.clone();
        if let Some(o) = v.as_object_mut() {
            for key in [
                "summary",
                "files_changed",
                "next_steps",
                "errors",
                "key_evidence",
            ] {
                if let Some(x) = o.get(key) {
                    if !(x.is_string() || x.is_array()) {
                        o.remove(key);
                    }
                }
            }
        }
        self.state.set(v);
        Ok(json!({"success": true, "message": "Structured result recorded. The sub-agent task is complete."}).to_string())
    }
}

/// Register parent-context read-only tools + submit_result, and ensure they are
/// active even under a lean sub-agent tool profile.
pub fn register_subagent_aux_tools(
    registry: &mut ToolRegistry,
    ctx: Option<&ParentContext>,
    state: SubmitResultState,
) {
    if let Some(ctx) = ctx {
        registry.register(Box::new(SearchParentHistoryTool { ctx: ctx.clone() }));
        registry.register(Box::new(ReadParentHistoryTool { ctx: ctx.clone() }));
        registry.register(Box::new(GetParentSummaryTool { ctx: ctx.clone() }));
        registry.activate("search_parent_history");
        registry.activate("read_parent_history");
        registry.activate("get_parent_summary");
    }
    registry.register(Box::new(SubmitResultTool { state }));
    registry.activate("submit_result");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn summary_redacts_secret_and_skips_system() {
        let ctx = ParentContext::new(
            "parent-session",
            "/tmp/proj",
            vec![
                ChatMessage::system("system prompt must stay private"),
                ChatMessage::user("Implement users API; key sk-abcdefghijklmnop"),
                ChatMessage::assistant("Decision: keep auth middleware"),
                ChatMessage::user("Only touch src/api"),
            ],
        );
        let brief = ctx.summary();
        assert!(brief.contains("Parent Context Brief"));
        assert!(!brief.contains("system prompt must stay private"));
        assert!(!brief.contains("sk-abcdefghijklmnop"));
        assert!(brief.contains("Implement users API"));
        assert!(brief.contains("Decision: keep auth middleware"));
        let found = ctx.search("auth", 10, 2000);
        assert!(found.contains("auth middleware"));
        assert!(!found.contains("sk-abcdefghijklmnop"));
        let sliced = ctx.read(1, 2, 2000);
        assert!(sliced.contains("[2]"));
        assert!(!sliced.contains("system prompt"));
    }
}
