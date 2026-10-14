//! goose's agent loop (goose-agent, the GDK) in a Cloudflare Durable Object,
//! driven live from the object's alarm, with durable steering.
//!
//! - `glue`: the reusable host glue (storage, the steer operation and its
//!   queue, the provider over goose's own format, the tool journal, the
//!   loop); no Workers dependency.
//! - `demo`: the scripted model and the toy tools.
//! - `worker` (wasm32 only): the Worker, the conversation Durable Object and
//!   the daily model-call counter.

// goose's API takes `Arc`s on every target; on wasm32 (one thread) the
// values in them are not `Send`, by design (goose's `MaybeSend`).
#![cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]

pub mod demo;
pub mod glue;

#[cfg(target_arch = "wasm32")]
mod worker;
