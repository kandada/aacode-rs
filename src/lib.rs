// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! # aacode-rs
//!
//! A Rust port of the AACode ReAct coding agent, built on top of the
//! `fastshell` sandbox runtime for mobile (Android/iOS) AI agents.
//!
//! Module layout mirrors `design.md` §4.

pub mod catalog;
pub mod config;
pub mod error;
pub mod provider_discovery;
pub mod stream;

pub mod agent;
pub mod artifacts;
pub mod context;
pub mod llm;
pub mod mcp;
pub mod observation;
pub mod session;
#[cfg(feature = "pty")]
pub mod terminal;
pub mod tools;
pub mod usage;

pub mod ffi;
pub mod runtime;

pub use config::AgentConfig;
pub use error::{AacodeError, Result};
pub use runtime::AgentRuntime;
