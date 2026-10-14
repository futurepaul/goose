//! Host glue for running goose's agent loop (goose-agent, the GDK) over
//! durable storage, with durable steering. Nothing here depends on Workers:
//! the Worker (`crate::worker`) and the host tests supply the storage, the
//! model transport and the tools.
//!
//! - `sql`: the storage seam (synchronous SQL plus an atomic block);
//! - `store`: the conversation's tables, goose's session loader and effect
//!   handler over them, and the journals;
//! - `steer`: the steer operation with its queue behind a trait (#12890);
//! - `provider`: a goose `Provider` over goose's own OpenAI format;
//! - `tools`: the host's tools, run at most once each;
//! - `turn`: the machine's assembly and the live loop.

pub mod provider;
pub mod sql;
pub mod steer;
pub mod store;
pub mod tools;
pub mod turn;

use serde::Serialize;

/// Every bound a conversation keeps.
#[derive(Clone, Debug, Serialize)]
pub struct Limits {
    pub model_calls_per_turn: i64,
    pub tool_calls_per_turn: i64,
    /// The conversation's stored messages (their JSON), all turns together.
    pub conversation_bytes: i64,
    /// How far one message may carry a conversation past `conversation_bytes`.
    pub message_slack_bytes: i64,
    /// One model request, as goose's format writes it.
    pub request_bytes: usize,
    pub message_chars: usize,
    pub queued_steers: i64,
    pub tool_result_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            model_calls_per_turn: 12,
            tool_calls_per_turn: 16,
            conversation_bytes: 256 * 1024,
            message_slack_bytes: 64 * 1024,
            request_bytes: 384 * 1024,
            message_chars: 2000,
            queued_steers: 20,
            tool_result_bytes: 8 * 1024,
        }
    }
}
