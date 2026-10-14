//! Steering: messages a person sends while a turn runs, delivered between
//! a tool result (or a finished answer) and the next model call.
//!
//! This is goose's `SteerOperation` (crates/goose/src/agents/state_machine/
//! ops_steer.rs) with its queue behind a trait, as #12890 proposes, and one
//! change of contract that makes a durable queue safe:
//!
//! - **The operation never removes a message from the queue.** It reads the
//!   queue, and the effect it returns carries each message with its queue id
//!   noted on it (`steer.queue_id`, goose's operation notes).
//! - **A message leaves the queue when the conversation holding it is
//!   saved.** A store that can do both in one write (a Durable Object's
//!   transaction) consumes it there; any other queue is told on the next
//!   pass (`SteerQueue::delivered`), because the operation sees the id in the
//!   saved conversation and never delivers that id again.
//!
//! So a process that stops after reading the queue but before the save loses
//! nothing (the message is still queued), and one that stops after the save
//! delivers nothing twice (the id is in the conversation).

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use goose_agent::operation::{
    applied, ends_turn, last_effective_role, messages_since_kickoff, not_applicable, Emitter,
    Operation, OperationResult,
};
use goose_provider_types::conversation::message::Message;
use goose_provider_types::conversation::{Conversation, EffectiveRole};
use goose_provider_types::maybe_send::{MaybeSend, MaybeSync};
use serde_json::json;

/// The operation's name, the scope of its notes.
pub const STEER: &str = "steer";
/// The note on a delivered message that names its queue entry.
pub const QUEUE_ID: &str = "queue_id";

pub struct Queued {
    pub id: String,
    pub message: Message,
}

/// Where steering messages wait until the machine can deliver them.
#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait SteerQueue<S>: MaybeSend + MaybeSync {
    /// The messages waiting, oldest first. Reading must not remove them.
    async fn pending(&self, session: &S) -> Result<Vec<Queued>>;

    /// The saved conversation holds these ids: they may leave the queue.
    /// Called on a pass after the save, so after a crash it may be called
    /// again for the same ids: it must be idempotent. A store that consumes
    /// a message in the same write that saves it never sees this called.
    async fn delivered(&self, _session: &S, _ids: &[String]) -> Result<()> {
        Ok(())
    }
}

/// The queue id noted on a message this operation delivered.
pub fn queue_id(message: &Message) -> Option<&str> {
    message
        .metadata
        .operation_note(STEER, QUEUE_ID)
        .and_then(|value| value.as_str())
}

pub struct SteerOperation<S> {
    queue: Arc<dyn SteerQueue<S>>,
}

impl<S> SteerOperation<S> {
    pub fn new(queue: Arc<dyn SteerQueue<S>>) -> Self {
        Self { queue }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl<S, E> Operation<S, E> for SteerOperation<S>
where
    S: MaybeSend + MaybeSync + 'static,
    E: From<Message> + MaybeSend + 'static,
{
    fn name(&self) -> &'static str {
        STEER
    }

    // No `finalize_cancellation`: the operation holds nothing. What it read
    // and did not see saved is still in the queue, for the next turn.

    async fn run(
        &self,
        session: &S,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        let pending = self.queue.pending(session).await?;
        if pending.is_empty() {
            return not_applicable();
        }

        let saved: HashSet<&str> = conversation.messages().iter().filter_map(queue_id).collect();
        let (done, waiting): (Vec<_>, Vec<_>) = pending
            .into_iter()
            .partition(|queued| saved.contains(queued.id.as_str()));
        if !done.is_empty() {
            let ids: Vec<String> = done.into_iter().map(|queued| queued.id).collect();
            self.queue.delivered(session, &ids).await?;
        }

        let messages = messages_since_kickoff(conversation)?;
        let between_turns =
            ends_turn(messages) || last_effective_role(messages)? == EffectiveRole::Tool;
        if !between_turns || waiting.is_empty() {
            return not_applicable();
        }

        let effects = waiting
            .into_iter()
            .map(|queued| {
                let mut message = queued.message.with_steer();
                Operation::<S, E>::set_message_meta(self, &mut message, QUEUE_ID, json!(queued.id));
                E::from(emit.message(message))
            })
            .collect::<Vec<_>>();
        applied(effects)
    }
}
