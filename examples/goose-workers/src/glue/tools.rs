//! The host's tools, behind goose's `ToolProvider`, run at most once each.
//!
//! Before a tool runs, the journal records that it started; after, its
//! result. A turn resumed after a crash asks again for every call whose
//! result is not in the conversation, and the journal answers:
//! - finished: its recorded result (it is not run again);
//! - started, never finished: "interrupted" (it is not run again: its
//!   effect, if any, already happened or never will);
//! - never started: run it.
//!
//! On Workers the start is durable before the tool's first outgoing request
//! leaves: the output gate holds network output until writes are confirmed.

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use goose_agent::operation::{
    applied, messages_since_kickoff, not_applicable, Emitter, Operation, OperationResult,
};
use goose_agent::tool::ToolProvider;
use goose_provider_types::conversation::message::{Message, MessageContent};
use goose_provider_types::conversation::Conversation;
use goose_provider_types::maybe_send::{MaybeSend, MaybeSync};
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, ErrorData, JsonObject, Tool};

use super::store::{Begin, LocalWrite, Session, Store};

pub struct ToolOutput {
    pub is_error: bool,
    pub text: String,
    /// A write to the conversation's own tables, committed with the result.
    pub local: Option<LocalWrite>,
}

impl ToolOutput {
    pub fn ok(text: impl Into<String>) -> Self {
        Self { is_error: false, text: text.into(), local: None }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self { is_error: true, text: text.into(), local: None }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait HostTool: MaybeSend + MaybeSync {
    fn definition(&self) -> Tool;
    async fn run(&self, args: &JsonObject) -> ToolOutput;
}

/// Ends the process running the turn. On Workers it never returns; a test's
/// returns, and from then on its storage refuses everything.
#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait Crash: MaybeSend + MaybeSync {
    async fn crash(&self);
}

pub struct JournaledTools {
    store: Arc<Store>,
    tools: Vec<Arc<dyn HostTool>>,
    crash: Arc<dyn Crash>,
}

impl JournaledTools {
    pub fn new(store: Arc<Store>, tools: Vec<Arc<dyn HostTool>>, crash: Arc<dyn Crash>) -> Self {
        Self { store, tools, crash }
    }
}

fn result(is_error: bool, text: String) -> CallToolResult {
    if is_error {
        CallToolResult::error(vec![ContentBlock::text(text)])
    } else {
        CallToolResult::success(vec![ContentBlock::text(text)])
    }
}

fn internal(error: anyhow::Error) -> ErrorData {
    ErrorData::internal_error(error.to_string(), None)
}

/// The journal's key for a call: the assistant message that asked for it and
/// the call's id (models may reuse ids from one answer to the next).
fn journal_key(session: &Session, request_id: &str) -> Result<String> {
    use goose_agent::machine::MachineSession;
    let conversation = session
        .conversation()
        .ok_or_else(|| anyhow::anyhow!("a session without a conversation"))?;
    let message = conversation
        .messages()
        .iter()
        .rev()
        .find(|message| {
            message
                .content
                .iter()
                .filter_map(MessageContent::as_tool_request)
                .any(|request| request.id == request_id)
        })
        .ok_or_else(|| anyhow::anyhow!("no message asks for tool call {request_id}"))?;
    let message_id = message
        .id
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("a saved message has no id"))?;
    Ok(format!("{message_id}/{request_id}"))
}

fn truncate(mut text: String, max: usize) -> String {
    if text.len() > max {
        let mut cut = max;
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
        text.truncate(cut);
        text.push_str(" …[truncated]");
    }
    text
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl ToolProvider<Session> for JournaledTools {
    async fn tools(&self, _session: &Session) -> Result<Vec<Tool>> {
        Ok(self.tools.iter().map(|tool| tool.definition()).collect())
    }

    async fn call(
        &self,
        session: &Session,
        request_id: &str,
        call: CallToolRequestParams,
        _emit: &Emitter,
    ) -> Result<CallToolResult, ErrorData> {
        let tool = self
            .tools
            .iter()
            .find(|tool| tool.definition().name == call.name)
            .ok_or_else(|| ErrorData::invalid_params(format!("no tool named {}", call.name), None))?;
        let args = call.arguments.unwrap_or_default();
        let args_json = serde_json::to_string(&args).map_err(|e| internal(e.into()))?;
        let key = journal_key(session, request_id).map_err(internal)?;
        match self
            .store
            .tool_begin(session.turn, &key, &call.name, &args_json)
            .map_err(internal)?
        {
            Begin::Done { is_error, text } => Ok(result(is_error, text)),
            Begin::Interrupted(text) | Begin::OverBudget(text) => Ok(result(true, text)),
            Begin::Fresh { crash } => {
                if crash {
                    self.crash.crash().await;
                    return Err(ErrorData::internal_error("this process was killed", None));
                }
                let output = tool.run(&args).await;
                let text = truncate(output.text, self.store.limits.tool_result_bytes);
                self.store
                    .tool_end(&key, output.is_error, &text, output.local)
                    .map_err(internal)?;
                Ok(result(output.is_error, text))
            }
        }
    }
}

/// Answers the tool calls no tool took (a model's invented name), so that
/// the turn goes on: goose's own is in the `goose` crate
/// (`ops_unknown_tool.rs`), not in the GDK.
pub struct UnknownTools;

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl Operation<Session, super::store::Effect> for UnknownTools {
    fn name(&self) -> &'static str {
        "unknown_tools"
    }

    async fn run(
        &self,
        _session: &Session,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<super::store::Effect>> {
        let turn = messages_since_kickoff(conversation)?;
        let answered: HashSet<&str> = turn.iter().flat_map(Message::get_tool_response_ids).collect();
        let mut response = Message::user();
        for request in turn
            .iter()
            .flat_map(|message| &message.content)
            .filter_map(MessageContent::as_tool_request)
            .filter(|request| !request.was_executed_externally() && !answered.contains(request.id.as_str()))
        {
            let name = request.tool_call.as_ref().map(|call| call.name.to_string()).unwrap_or_default();
            response.add_tool_response_with_metadata(
                request.id.clone(),
                Ok(result(true, format!("There is no tool named {name:?}."))),
                request.metadata.as_ref(),
            );
        }
        if response.get_tool_response_ids().is_empty() {
            return not_applicable();
        }
        applied([super::store::Effect::from(emit.message(response))])
    }
}
