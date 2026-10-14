//! A goose `Provider` whose request and answer are goose's own OpenAI chat
//! format (`goose_provider_types::formats::openai`): goose builds the request
//! from its conversation and reads the answer into its `Message`. The host
//! supplies only the transport (the AI binding, or the scripted fake).

use std::sync::Arc;

use async_trait::async_trait;
use goose_provider_types::base::{stream_from_single_message, MessageStream, Provider};
use goose_provider_types::conversation::message::Message;
use goose_provider_types::conversation::token_usage::ProviderUsage;
use goose_provider_types::errors::ProviderError;
use goose_provider_types::formats::openai;
use goose_provider_types::images::ImageFormat;
use goose_provider_types::maybe_send::{MaybeSend, MaybeSync};
use goose_provider_types::model::ModelConfig;
use rmcp::model::Tool;
use serde_json::{json, Value};

use super::store::{Store, MODEL_CALL};

/// Carries one OpenAI-shaped chat completion request (goose's, unchanged) to
/// a model and answers the model's JSON.
#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait ChatTransport: MaybeSend + MaybeSync {
    async fn complete(&self, request: Value) -> Result<Value, ProviderError>;
}

pub struct OpenAiChat {
    name: String,
    transport: Arc<dyn ChatTransport>,
    store: Arc<Store>,
    turn: i64,
}

impl OpenAiChat {
    pub fn new(name: impl Into<String>, transport: Arc<dyn ChatTransport>, store: Arc<Store>, turn: i64) -> Self {
        Self { name: name.into(), transport, store, turn }
    }
}

fn execution(error: impl std::fmt::Display) -> ProviderError {
    ProviderError::ExecutionError(error.to_string())
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl Provider for OpenAiChat {
    fn get_name(&self) -> &str {
        &self.name
    }

    async fn stream(
        &self,
        model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<MessageStream, ProviderError> {
        let request = openai::create_request(model_config, system, messages, tools, &ImageFormat::OpenAi, false)
            .map_err(execution)?;
        let bytes = serde_json::to_vec(&request).map_err(execution)?.len();
        if bytes > self.store.limits.request_bytes {
            return Err(ProviderError::ContextLengthExceeded(format!(
                "the request is {bytes} bytes, over this demo's {}",
                self.store.limits.request_bytes
            )));
        }
        if self.store.counts(self.turn).map_err(execution)?.model_calls >= self.store.limits.model_calls_per_turn {
            return Err(execution("this turn has made all its model calls"));
        }

        let call = self.store.model_begin(self.turn).map_err(execution)?;
        let started = self.store.now_ms();
        let response = match self.transport.complete(request).await {
            Ok(response) => response,
            Err(error) => {
                self.store.model_end(call, &format!("error: {error}"), None).map_err(execution)?;
                return Err(error);
            }
        };
        let latency = self.store.now_ms() - started;
        let mut message = match openai::response_to_message(&response) {
            Ok(message) => message,
            Err(error) => {
                self.store.model_end(call, &format!("unreadable: {error}"), None).map_err(execution)?;
                return Err(execution(error));
            }
        };
        let usage = openai::get_usage(&response);
        let tokens = (
            usage.input_tokens.unwrap_or(0) as i64,
            usage.output_tokens.unwrap_or(0) as i64,
        );
        self.store
            .model_end(call, "answered", Some(tokens))
            .map_err(execution)?;
        // Which call answered, read back when a resumed turn sorts saved
        // answers from lost ones. Notes are never sent to a provider.
        message.metadata.set_operation_note(MODEL_CALL, "id", json!(call));
        message.metadata.set_operation_note(MODEL_CALL, "latency_ms", json!(latency));
        let model = response["model"].as_str().unwrap_or(&model_config.model_name).to_owned();
        Ok(stream_from_single_message(message, ProviderUsage::new(model, usage)))
    }
}
