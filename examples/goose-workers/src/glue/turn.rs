//! One turn, driven live: goose's `StateMachine` stepped in memory until it
//! yields, with every effect saved as it lands. Nothing is replayed. A
//! process that dies mid-turn leaves the session as of its last save; the
//! next process (the alarm's retry) builds the machine again and steps on
//! from there, which goose's machine supports by design: each step is a
//! function of the saved conversation.

use std::sync::Arc;

use anyhow::{bail, Result};
use async_trait::async_trait;
use goose_agent::inference::InferenceRunner;
use goose_agent::machine::{SessionLoader, StateMachine, Step};
use goose_agent::operation::{
    last_effective_role, messages_since_kickoff, not_applicable, trailing_error, yielded_with,
    Emitter, Operation, OperationResult, RunStatus,
};
use goose_agent::tool::ToolOperation;
use goose_provider_types::base::Provider;
use goose_provider_types::conversation::message::Message;
use goose_provider_types::conversation::{Conversation, EffectiveRole};
use goose_provider_types::model::ModelConfig;
use tokio_util::sync::CancellationToken;

use super::steer::{SteerOperation, SteerQueue};
use super::store::{Effect, Runtime, Session, Store, TurnStatus};
use super::tools::{Crash, HostTool, JournaledTools, UnknownTools};

/// Passes a turn may take before the loop calls it broken. Each model call
/// or tool batch is one pass; this is far above what the limits allow.
const MAX_PASSES: usize = 200;
/// Processes that may take one turn (the first, then resumes after crashes)
/// before it is failed rather than tried again.
pub const MAX_ATTEMPTS: i64 = 5;

/// Stops a turn that has used its model calls or its conversation's bytes,
/// saying so, before the call that would exceed them.
pub struct TurnLimits(pub Arc<Store>);

pub const LIMITS: &str = "limits";

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl Operation<Session, Effect> for TurnLimits {
    fn name(&self) -> &'static str {
        LIMITS
    }

    async fn run(&self, session: &Session, conversation: &Conversation, emit: &Emitter) -> Result<OperationResult<Effect>> {
        let messages = messages_since_kickoff(conversation)?;
        let would_infer = trailing_error(conversation).is_none()
            && matches!(last_effective_role(messages)?, EffectiveRole::User | EffectiveRole::Tool);
        if !would_infer {
            return not_applicable();
        }
        let counts = self.0.counts(session.turn)?;
        let limits = &self.0.limits;
        let why = if counts.model_calls >= limits.model_calls_per_turn {
            format!("this turn made its {} model calls", limits.model_calls_per_turn)
        } else if counts.bytes >= limits.conversation_bytes {
            format!("this conversation holds its {} bytes", limits.conversation_bytes)
        } else {
            return not_applicable();
        };
        let message = emit.message(Message::assistant().with_text(format!("I stopped here: {why}.")));
        yielded_with([Effect::from(message)])
    }
}

pub struct SystemPrompt(pub String);

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl Operation<Session, Effect> for SystemPrompt {
    fn name(&self) -> &'static str {
        "system_prompt"
    }

    async fn prompt_parts(&self, _session: &Session, _conversation: &Conversation) -> Result<Vec<(String, String)>> {
        Ok(vec![("system".into(), self.0.clone())])
    }
}

/// What a turn runs with. The host builds one per process taking the turn.
pub struct TurnParts {
    pub store: Arc<Store>,
    pub queue: Arc<dyn SteerQueue<Session>>,
    pub provider: Arc<dyn Provider>,
    pub model: ModelConfig,
    pub system: String,
    pub tools: Vec<Arc<dyn HostTool>>,
    pub crash: Arc<dyn Crash>,
}

/// goose's machine, in goose's order: steer first, then the host's limits,
/// tools, unknown tools, and inference last.
pub fn machine<'a>(parts: &TurnParts, cancel: CancellationToken) -> StateMachine<'a, Session, Effect> {
    let tools = ToolOperation::<Session>::new().with_provider(Arc::new(JournaledTools::new(
        parts.store.clone(),
        parts.tools.clone(),
        parts.crash.clone(),
    )));
    let operations: Vec<Arc<dyn Operation<Session, Effect> + 'a>> = vec![
        Arc::new(SystemPrompt(parts.system.clone())),
        Arc::new(SteerOperation::new(parts.queue.clone())),
        Arc::new(TurnLimits(parts.store.clone())),
        Arc::new(tools),
        Arc::new(UnknownTools),
    ];
    let inference = InferenceRunner::<Session, Effect>::new(parts.provider.clone(), parts.model.clone());
    StateMachine::new(
        operations
            .into_iter()
            .map(Step::Operation)
            .chain(std::iter::once(Step::Inference(Arc::new(inference))))
            .collect(),
        cancel,
    )
}

pub fn session_id(turn: i64) -> String {
    format!("turn-{turn}")
}

/// Drives `turn` to its end in this process. `cancel` is the in-memory Stop;
/// a Stop recorded by the store (before a crash, say) cancels it too.
pub async fn drive(parts: &TurnParts, turn: i64, cancel: CancellationToken) -> Result<TurnStatus> {
    let store = &parts.store;
    let attempt = store.begin_attempt(turn)?;
    if attempt > MAX_ATTEMPTS {
        let why = format!("{} processes took this turn and none finished it", attempt - 1);
        store.finish_turn(turn, TurnStatus::Failed, Some(&why), false)?;
        return Ok(TurnStatus::Failed);
    }
    let machine = machine(parts, cancel.clone());
    let runtime = Runtime(store.clone());
    // The events are for streaming clients; viewers here read the store.
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let emit = Emitter::new(tx, cancel.clone());
    let id = session_id(turn);

    let mut passes = 0;
    let mut first_round = true;
    loop {
        let mut progressed = false;
        let ended = loop {
            passes += 1;
            if passes > MAX_PASSES {
                bail!("turn {turn} took {MAX_PASSES} passes");
            }
            if store.stop_requested(turn)? {
                cancel.cancel();
            }
            let session = runtime.load(&id).await?;
            let mut step = machine.step(&session, &emit).await?;
            machine.apply(&runtime, &session, &mut step.effects, &emit).await?;
            progressed |= step.applied_step.is_some();
            match step.status {
                RunStatus::Continuing => {}
                RunStatus::Yielded if step.applied_step == Some(LIMITS) => break TurnStatus::Bounded,
                RunStatus::Yielded => break TurnStatus::Done,
                RunStatus::Cancelled => break TurnStatus::Stopped,
            }
        };
        // Answers what a Stop interrupted (goose: "Tool call was interrupted
        // before completing") and saves what the interrupted step held.
        machine.finalize(&runtime, &id, &emit).await?;
        // A turn that ends `Done` while steers wait goes round again to
        // deliver them, as long as rounds deliver something; when one
        // cannot (a model error ends the turn), they open the next turn.
        let deliver_late = ended == TurnStatus::Done && (first_round || progressed);
        if store.finish_turn(turn, ended.clone(), None, deliver_late)? {
            return Ok(ended);
        }
        first_round = false;
    }
}
