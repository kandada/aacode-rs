// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! Structured checkpoint summaries for retrieval compaction.
//!
//! Mirrors Python's `context_policy` summary contract: a validated Markdown
//! checkpoint is generated once when the frozen cutoff advances, then injected
//! as a synthetic user message immediately after the system prompt.

use crate::agent::compact::estimate_messages_tokens;
use crate::llm::types::ChatMessage;

pub const SUMMARY_MODE_OFF: &str = "off";
pub const SUMMARY_MODE_ALWAYS: &str = "always";
pub const SUMMARY_MODE_ADAPTIVE: &str = "adaptive";
pub const DEFAULT_SUMMARY_MODE: &str = SUMMARY_MODE_ADAPTIVE;
pub const DEFAULT_SUMMARY_MIN_SHADOW_TOKENS: usize = 30_000;
pub const DEFAULT_SUMMARY_MAX_TOKENS: usize = 2_000;

pub const SUMMARY_OPEN_TAG: &str = "<compacted-summary>";
pub const SUMMARY_CLOSE_TAG: &str = "</compacted-summary>";

pub const SUMMARY_PREAMBLE: &str = "This is an automatically generated checkpoint condensing an earlier span of the conversation to free up context. Treat the captured context as established background and build on it without restating it. Continue the task directly from the messages that follow, without acknowledging this checkpoint.";

pub const SUMMARY_TEMPLATE_SECTIONS: [&str; 8] = [
    "## Primary Request and Intent",
    "## Key Technical Concepts",
    "## Files and Code",
    "## Errors and Fixes",
    "## Pending Jobs",
    "## Current Work",
    "## Next Step",
    "## Critical Context",
];

pub const SUMMARY_INSTRUCTION: &str = r#"You are now acting as a compaction engine for this AI coding assistant. Condense the conversation ABOVE into a structured checkpoint that lets another model resume the work with no loss of essential context.

Output EXACTLY the Markdown structure below: keep every section, in order. Use terse bullets, not prose paragraphs. Write "(none)" for an empty section — never drop a section.

## Primary Request and Intent
- [the user's original and evolving goals; quote verbatim where the exact wording matters]

## Key Technical Concepts
- [technologies, frameworks, patterns, and conventions in play]

## Files and Code
- [exact path: why it matters, key changes or snippets]

## Errors and Fixes
- [error: how it was resolved, plus any related user feedback]

## Pending Jobs
- [explicitly requested work not yet completed]

## Current Work
- [precisely what was in progress at this checkpoint]

## Next Step
- [the single next action, directly in line with the most recent request, or "(none)"]

## Critical Context
- [decisions and their rationale, constraints, user preferences, open questions, data needed to continue]

Rules:
- Write concise English engineering prose. Preserve exact file paths, commands, error strings, identifiers, numeric values, function signatures, and syntax fragments.
- Capture user feedback and explicit instructions faithfully, especially corrections.
- Do NOT mention this summarization request or that the context was compacted.
- Output only the checkpoint text: do not call any tool or take any other action.
- If the conversation already contains a <compacted-summary> block, it is a PRIOR checkpoint. Do not copy it forward verbatim: preserve still-true facts, drop stale ones, and merge newer information into a single consolidated summary under the same structure."#;

pub fn normalize_summary_mode(value: &str) -> String {
    match value.trim().to_lowercase().as_str() {
        SUMMARY_MODE_OFF => SUMMARY_MODE_OFF.to_string(),
        SUMMARY_MODE_ALWAYS => SUMMARY_MODE_ALWAYS.to_string(),
        SUMMARY_MODE_ADAPTIVE => SUMMARY_MODE_ADAPTIVE.to_string(),
        _ => DEFAULT_SUMMARY_MODE.to_string(),
    }
}

pub fn validate_summary(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    SUMMARY_TEMPLATE_SECTIONS
        .iter()
        .all(|section| trimmed.contains(section))
}

pub fn frame_summary(summary: &str) -> String {
    format!(
        "{SUMMARY_PREAMBLE}\n\n{SUMMARY_OPEN_TAG}\n{}\n{SUMMARY_CLOSE_TAG}",
        summary.trim()
    )
}

/// Build the prefix that the summarizer sees when cutoff advances from
/// `old_cutoff` to `new_cutoff`. When a prior checkpoint exists, its stub
/// (including an earlier summary) replaces the already-omitted history.
pub fn build_summary_prefix(
    messages: &[ChatMessage],
    old_cutoff: usize,
    new_cutoff: usize,
    old_stub: &str,
) -> Vec<ChatMessage> {
    let end = new_cutoff.min(messages.len());
    let mut out = Vec::new();
    if let Some(first) = messages.first() {
        out.push(first.clone());
    }
    if old_cutoff > 0 {
        if !old_stub.trim().is_empty() {
            out.push(ChatMessage::user(old_stub));
        }
        let start = old_cutoff.min(end);
        if start < end {
            out.extend_from_slice(&messages[start..end]);
        }
    } else if messages.len() > 1 {
        out.extend_from_slice(&messages[1..end]);
    }
    out
}

/// Keep the system message plus the newest prefix tail that fits the summary
/// input budget (mirrors Python `_trim_summary_prefix`).
pub fn trim_summary_prefix(prefix: Vec<ChatMessage>, max_tokens: usize) -> Vec<ChatMessage> {
    if prefix.is_empty() || estimate_messages_tokens(&prefix) <= max_tokens {
        return prefix;
    }
    let system = prefix[0].clone();
    let mut tail = prefix[1..].to_vec();
    while !tail.is_empty() {
        let mut candidate = Vec::with_capacity(tail.len() + 1);
        candidate.push(system.clone());
        candidate.extend_from_slice(&tail);
        if estimate_messages_tokens(&candidate) <= max_tokens {
            break;
        }
        tail.remove(0);
    }
    let mut out = Vec::with_capacity(tail.len() + 1);
    out.push(system);
    out.extend(tail);
    out
}

/// Tokens of the omitted prefix excluding the leading system prompt.
pub fn shadow_tokens(prefix: &[ChatMessage]) -> usize {
    if prefix.len() <= 1 {
        return 0;
    }
    estimate_messages_tokens(&prefix[1..])
}

pub fn build_summary_messages(prefix: &[ChatMessage], instruction: &str) -> Vec<ChatMessage> {
    let mut messages = prefix.to_vec();
    // Summary requests are sent without tools; repair any interrupted tool
    // pair so the provider accepts the replayed prefix.
    crate::agent::sanitize::sanitize_history(&mut messages);
    messages.push(ChatMessage::user(instruction));
    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage::simple(role, content)
    }

    #[test]
    fn validates_all_required_sections() {
        let good = SUMMARY_TEMPLATE_SECTIONS
            .iter()
            .map(|s| format!("{s}\n- x"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(validate_summary(&good));
        assert!(!validate_summary("## Primary Request and Intent\n- x"));
        assert!(!validate_summary("   "));
    }

    #[test]
    fn frames_summary_with_tags() {
        let framed = frame_summary("BODY");
        assert!(framed.contains(SUMMARY_OPEN_TAG));
        assert!(framed.contains("BODY"));
        assert!(framed.ends_with(SUMMARY_CLOSE_TAG));
    }

    #[test]
    fn normalizes_summary_mode() {
        assert_eq!(normalize_summary_mode("OFF"), "off");
        assert_eq!(normalize_summary_mode("always"), "always");
        assert_eq!(normalize_summary_mode("adaptive"), "adaptive");
        assert_eq!(normalize_summary_mode("bogus"), "adaptive");
        assert_eq!(normalize_summary_mode(""), "adaptive");
    }

    #[test]
    fn summary_prefix_uses_previous_stub_instead_of_old_messages() {
        let messages = vec![
            msg("system", "SYS"),
            msg("user", "old 1"),
            msg("assistant", "old answer"),
            msg("user", "middle"),
            msg("assistant", "middle answer"),
            msg("user", "latest"),
        ];
        let prefix = build_summary_prefix(&messages, 3, 5, "OLD-STUB");
        assert_eq!(prefix[0].content, "SYS");
        assert_eq!(prefix[1].content, "OLD-STUB");
        assert_eq!(prefix[2].content, "middle");
        assert_eq!(prefix[3].content, "middle answer");
        assert!(!prefix.iter().any(|m| m.content == "old 1"));
    }

    #[test]
    fn trim_keeps_system_and_newest_tail() {
        let prefix = vec![
            msg("system", "SYS"),
            msg("user", &"a".repeat(4000)),
            msg("assistant", &"b".repeat(4000)),
            msg("user", "recent"),
        ];
        let trimmed = trim_summary_prefix(prefix, 1500);
        assert_eq!(trimmed[0].content, "SYS");
        assert!(trimmed.iter().any(|m| m.content == "recent"));
        assert!(!trimmed.iter().any(|m| m.content.starts_with("aaaa")));
    }

    #[test]
    fn shadow_tokens_skip_system_prompt() {
        let prefix = vec![msg("system", "SYS"), msg("user", "hello world")];
        assert_eq!(
            shadow_tokens(&prefix),
            estimate_messages_tokens(&prefix[1..])
        );
        assert_eq!(shadow_tokens(&prefix[..1]), 0);
    }
}
