//! One conversation: a SQLite-backed Durable Object. Its alarm drives the
//! running turn live; its fetch handlers (chat, steer, stop, the viewers'
//! WebSockets) run between the loop's awaits, as Durable Objects let them:
//! the input gate opens whenever the object awaits anything but storage.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::future::{select, Either};
use goose_provider_types::errors::ProviderError;
use goose_provider_types::model::ModelConfig;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;
use wasm_bindgen::{JsCast, JsValue};
use worker::*;

use super::js::{self, DoSql};
use crate::demo::{self, fake, toys};
use crate::glue::provider::{ChatTransport, OpenAiChat};
use crate::glue::store::{Changes, Clock, NoChanges, Refusal, Store, StoreQueue, TurnStatus};
use crate::glue::tools::Crash;
use crate::glue::turn::{drive, TurnParts};
use crate::glue::Limits;

struct JsClock;

impl Clock for JsClock {
    fn now_ms(&self) -> i64 {
        js_sys::Date::now() as i64
    }
}

/// Pushes what changed to every viewer's WebSocket after each commit.
struct Broadcast {
    state: State,
    reader: Store,
    sent: Cell<i64>,
}

impl Changes for Broadcast {
    fn changed(&self) {
        let sockets = self.state.get_websockets();
        if sockets.is_empty() {
            return;
        }
        match self.reader.snapshot(self.sent.get()) {
            Ok(mut delta) => {
                if let Some(seq) = delta["messages"].as_array().and_then(|m| m.last()).and_then(|m| m["seq"].as_i64()) {
                    self.sent.set(seq);
                }
                delta["type"] = json!("delta");
                let text = delta.to_string();
                for socket in sockets {
                    let _ = socket.send_with_str(&text);
                }
            }
            Err(error) => console_error!("snapshot: {error:#}"),
        }
    }
}

/// The crash button's end: this process dies in the middle of a tool call.
///
/// It dies by `ctx.abort()`, which resets the object (its memory, this
/// loop) and runs the interrupted alarm again. A Rust panic is not used:
/// under worker-build 0.8.5 the wasm is reinitialized, but the alarm's
/// promise never settles, so the runtime neither retries the alarm nor
/// starts another until the alarm's time limit (README.md).
struct Kill {
    state: JsValue,
    storage: JsValue,
}

#[async_trait(?Send)]
impl Crash for Kill {
    async fn crash(&self) {
        // The journal's "started" is committed; wait until it is durable.
        let _ = js::sync(&self.storage).await;
        if let Err(error) = js::abort_soon(&self.state, "the crash button: this process dies mid-tool") {
            console_error!("abort: {error:#}");
        }
        js::forever().await;
    }
}

struct WorkerToys;

#[async_trait(?Send)]
impl toys::ToyHost for WorkerToys {
    async fn sleep_ms(&self, ms: u64) {
        Delay::from(Duration::from_millis(ms)).await;
    }

    async fn get(&self, url: &str, max_bytes: usize) -> std::result::Result<(u16, String, String), String> {
        let fetch = async {
            let headers = Headers::new();
            headers.set("user-agent", "goose-workers-demo").map_err(|e| e.to_string())?;
            let mut init = RequestInit::new();
            init.with_method(Method::Get).with_headers(headers);
            let request = Request::new_with_init(url, &init).map_err(|e| e.to_string())?;
            let mut response = Fetch::Request(request).send().await.map_err(|e| e.to_string())?;
            let status = response.status_code();
            let content_type = response.headers().get("content-type").ok().flatten().unwrap_or_default();
            let mut body = Vec::new();
            let mut stream = response.stream().map_err(|e| e.to_string())?;
            use futures::StreamExt;
            while let Some(chunk) = stream.next().await {
                body.extend_from_slice(&chunk.map_err(|e| e.to_string())?);
                if body.len() >= max_bytes {
                    body.truncate(max_bytes);
                    break;
                }
            }
            Ok((status, content_type, String::from_utf8_lossy(&body).into_owned()))
        };
        let timeout = Delay::from(Duration::from_secs(10));
        futures::pin_mut!(fetch);
        match select(fetch, timeout).await {
            Either::Left((answer, _)) => answer,
            Either::Right(_) => Err("no answer in 10 s".into()),
        }
    }
}

/// The scripted model, slowed down so a person can steer it mid-call.
struct FakeModel {
    delay_ms: u64,
}

#[async_trait(?Send)]
impl ChatTransport for FakeModel {
    async fn complete(&self, request: Value) -> std::result::Result<Value, ProviderError> {
        Delay::from(Duration::from_millis(self.delay_ms)).await;
        Ok(fake::answer(&request))
    }
}

/// Workers AI through the `AI` binding: goose's request, with the model
/// named by the binding's argument rather than the body.
struct WorkersAi {
    env: Env,
    model: String,
}

/// A Workers AI answer in OpenAI's shape. Newer models answer so already;
/// older ones answer `{response, tool_calls, usage}`.
fn openai_shaped(answer: Value) -> Value {
    if answer.get("choices").is_some() {
        return answer;
    }
    let calls: Vec<Value> = answer["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(i, call)| {
            let arguments = match &call["arguments"] {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            json!({"id": call["id"].as_str().map_or(format!("call_{i}"), str::to_owned), "type": "function",
                "function": {"name": call["name"], "arguments": arguments}})
        })
        .collect();
    let mut message = json!({"role": "assistant", "content": answer["response"].as_str().unwrap_or("")});
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    json!({"choices": [{"index": 0, "message": message}], "usage": answer["usage"]})
}

#[async_trait(?Send)]
impl ChatTransport for WorkersAi {
    async fn complete(&self, mut request: Value) -> std::result::Result<Value, ProviderError> {
        if let Some(body) = request.as_object_mut() {
            for key in ["model", "stream", "stream_options"] {
                body.remove(key);
            }
        }
        let answer = js::ai_run(self.env.as_ref(), &self.model, &request)
            .await
            .map_err(|e| ProviderError::RequestFailed(e.to_string()))?;
        Ok(openai_shaped(answer))
    }
}

/// Every model call, fake or real, first takes one from the day's budget.
struct Budgeted {
    env: Env,
    inner: Box<dyn ChatTransport>,
}

#[async_trait(?Send)]
impl ChatTransport for Budgeted {
    async fn complete(&self, request: Value) -> std::result::Result<Value, ProviderError> {
        let taken = super::budget::take(&self.env)
            .await
            .map_err(|e| ProviderError::ExecutionError(format!("the daily budget did not answer: {e}")))?;
        if !taken.ok {
            return Err(ProviderError::RateLimitExceeded {
                details: taken.refusal(),
                retry_delay: None,
            });
        }
        self.inner.complete(request).await
    }
}

fn var(env: &Env, name: &str) -> Option<String> {
    env.var(name).ok().map(|v| v.to_string()).filter(|v| !v.is_empty())
}

#[durable_object]
pub struct Conversation {
    raw: JsValue,
    state: State,
    env: Env,
    sql: Arc<DoSql>,
    broadcast: Arc<Broadcast>,
    store: Arc<Store>,
    ready: Cell<bool>,
    live: RefCell<Option<CancellationToken>>,
    /// Local fault injection (`DEBUG_FAULTS`): the next turn's process dies
    /// right after so many writes. Kept in memory, so a test can tell a
    /// reset object (the kill fired) from one that never reached it.
    faults: RefCell<Option<Rc<Faults>>>,
}

struct Faults {
    left: Cell<usize>,
    dead: Cell<bool>,
    taken: Cell<bool>,
}

/// The process dies right after its `left`th write: the statement (and the
/// transaction it is in, rolled back) or the commit; after that, every call
/// fails until `ctx.abort()` resets the object, and the alarm runs again.
struct KillAfter {
    inner: Arc<DoSql>,
    state: JsValue,
    faults: Rc<Faults>,
}

impl KillAfter {
    fn alive(&self) -> anyhow::Result<()> {
        if self.faults.dead.get() {
            anyhow::bail!("this process was killed after a write (DEBUG_FAULTS)");
        }
        Ok(())
    }

    fn wrote(&self) {
        let faults = &self.faults;
        let left = faults.left.get().saturating_sub(1);
        faults.left.set(left);
        if left == 0 && !faults.dead.get() {
            faults.dead.set(true);
            if let Err(error) = js::abort_soon(&self.state, "DEBUG_FAULTS: killed after a write") {
                console_error!("abort: {error:#}");
            }
        }
    }
}

impl crate::glue::sql::Sql for KillAfter {
    fn query(&self, sql: &str, params: &[crate::glue::sql::Val]) -> anyhow::Result<Vec<crate::glue::sql::Row>> {
        self.alive()?;
        let rows = self.inner.query(sql, params)?;
        if crate::glue::sql::is_write(sql) {
            self.wrote();
            self.alive()?;
        }
        Ok(rows)
    }

    fn atomically(&self, body: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.alive()?;
        self.inner.atomically(body)?;
        self.wrote();
        Ok(())
    }
}

fn status_of(error: &anyhow::Error) -> u16 {
    match error.downcast_ref::<Refusal>() {
        Some(Refusal::Busy(_)) => 409,
        Some(Refusal::QueueFull(_)) => 429,
        Some(Refusal::ConversationFull(_)) => 413,
        Some(Refusal::Empty | Refusal::TooLong(_)) => 400,
        None => 500,
    }
}

fn answer(result: anyhow::Result<Value>) -> Result<Response> {
    match result {
        Ok(body) => Response::from_json(&body),
        Err(error) => Ok(Response::from_json(&json!({"error": format!("{error:#}")}))?.with_status(status_of(&error))),
    }
}

impl Conversation {
    fn ready(&self) -> anyhow::Result<()> {
        if !self.ready.get() {
            self.store.migrate()?;
            self.ready.set(true);
        }
        Ok(())
    }

    /// Makes sure a running turn has a process driving it: this one's
    /// alarm, now. A no-op while this object's loop runs.
    async fn wake(&self) -> Result<()> {
        if self.live.borrow().is_some() {
            return Ok(());
        }
        if self.store.running_turn().map_err(|e| Error::RustError(format!("{e:#}")))?.is_some() {
            self.state.storage().set_alarm(1).await?;
        }
        Ok(())
    }

    async fn text_of(req: &mut Request) -> anyhow::Result<String> {
        let body: Value = req.json().await.map_err(|e| anyhow::anyhow!("expected JSON {{\"text\": …}}: {e}"))?;
        body["text"].as_str().map(str::to_owned).ok_or_else(|| anyhow::anyhow!("expected JSON {{\"text\": …}}"))
    }

    fn parts(&self, turn: i64) -> anyhow::Result<TurnParts> {
        let armed = self.faults.borrow().clone().filter(|f| !f.taken.replace(true));
        let store = match armed {
            None => self.store.clone(),
            Some(faults) => Arc::new(Store::new(
                Arc::new(KillAfter { inner: self.sql.clone(), state: self.raw.clone(), faults }),
                Arc::new(JsClock),
                self.broadcast.clone(),
                Limits::default(),
            )),
        };
        let fake = var(&self.env, "MODEL").as_deref() != Some("workers-ai");
        let model_name = if fake { "fake".to_owned() } else { demo::MODEL.to_owned() };
        let inner: Box<dyn ChatTransport> = if fake {
            let delay_ms = var(&self.env, "FAKE_MODEL_DELAY_MS").and_then(|v| v.parse().ok()).unwrap_or(1500);
            Box::new(FakeModel { delay_ms })
        } else {
            Box::new(WorkersAi { env: self.env.clone(), model: model_name.clone() })
        };
        let transport = Arc::new(Budgeted { env: self.env.clone(), inner });
        let model = ModelConfig::new(&model_name)
            .with_max_tokens(Some(2048))
            // GLM reads a missing effort as its dearest; goose writes this one
            // into its request
            .with_merged_request_params([("reasoning_effort".to_owned(), json!("low"))].into());
        Ok(TurnParts {
            store: store.clone(),
            queue: Arc::new(StoreQueue(store.clone())),
            provider: Arc::new(OpenAiChat::new(if fake { "fake" } else { "workers-ai" }, transport, store.clone(), turn)),
            model,
            system: demo::SYSTEM_PROMPT.to_owned(),
            tools: toys::toys(store, Arc::new(WorkerToys)),
            crash: Arc::new(Kill {
                state: self.raw.clone(),
                storage: js_sys::Reflect::get(&self.raw, &"storage".into()).map_err(|_| anyhow::anyhow!("no storage"))?,
            }),
        })
    }

    async fn chat(&self, req: &mut Request) -> anyhow::Result<Value> {
        let text = Self::text_of(req).await?;
        let budget = super::budget::peek(&self.env).await?;
        if !budget.ok {
            return Err(anyhow::anyhow!(budget.refusal()));
        }
        let turn = self.store.start_turn(Some(&text))?;
        Ok(json!({"turn": turn}))
    }

    async fn steer(&self, req: &mut Request) -> anyhow::Result<Value> {
        let text = Self::text_of(req).await?;
        let id = self.store.queue_steer(&text)?;
        // No turn to steer (it just ended, or was stopped): this one opens
        // the next, with any others waiting.
        let turn = match self.store.running_turn()? {
            Some(turn) => turn.id,
            None => self.store.start_turn(None)?,
        };
        Ok(json!({"steer": id, "turn": turn}))
    }

    fn stop(&self) -> anyhow::Result<Value> {
        let turn = self.store.request_stop()?;
        if let Some(cancel) = self.live.borrow().as_ref() {
            cancel.cancel();
        }
        Ok(json!({"stopped": turn}))
    }

    fn connect(&self) -> Result<Response> {
        let pair = WebSocketPair::new()?;
        self.state.accept_web_socket(&pair.server);
        let mut snapshot = self.store.snapshot(0).map_err(|e| Error::RustError(format!("{e:#}")))?;
        snapshot["type"] = json!("snapshot");
        pair.server.send_with_str(snapshot.to_string())?;
        Response::from_websocket(pair.client)
    }
}

impl DurableObject for Conversation {
    fn new(state: State, env: Env) -> Self {
        let raw: JsValue = state._inner().into();
        let state_of = |raw: &JsValue| State::from(raw.clone().unchecked_into::<worker::worker_sys::DurableObjectState>());
        let state = state_of(&raw);
        let sql: Arc<DoSql> = Arc::new(DoSql::new(&raw, state.storage().sql()).expect("a Durable Object has storage"));
        let broadcast = Arc::new(Broadcast {
            state: state_of(&raw),
            reader: Store::new(sql.clone(), Arc::new(JsClock), Arc::new(NoChanges), Limits::default()),
            sent: Cell::new(0),
        });
        let store = Arc::new(Store::new(sql.clone(), Arc::new(JsClock), broadcast.clone(), Limits::default()));
        Self {
            raw,
            state,
            env,
            sql,
            broadcast,
            store,
            ready: Cell::new(false),
            live: RefCell::new(None),
            faults: RefCell::new(None),
        }
    }

    async fn fetch(&self, mut req: Request) -> Result<Response> {
        if let Err(error) = self.ready() {
            return Response::error(format!("{error:#}"), 500);
        }
        let path = req.path();
        let action = path.rsplit('/').next().unwrap_or("").to_owned();
        let response = match (req.method(), action.as_str()) {
            (Method::Get, "ws") => {
                if req.headers().get("upgrade")?.as_deref() != Some("websocket") {
                    return Response::error("expected a WebSocket upgrade", 426);
                }
                self.connect()
            }
            (Method::Get, "state") => answer(self.store.snapshot(0)),
            (Method::Post, "chat") => answer(self.chat(&mut req).await),
            (Method::Post, "steer") => answer(self.steer(&mut req).await),
            (Method::Post, "stop") => answer(self.stop()),
            (Method::Post, "crash") => answer(self.store.arm_crash().map(|()| json!({"armed": true}))),
            (Method::Post, "kill-after") if var(&self.env, "DEBUG_FAULTS").as_deref() == Some("1") => {
                let body: Value = req.json().await?;
                let n = body["n"].as_u64().filter(|n| *n > 0).ok_or_else(|| Error::RustError("expected {\"n\": > 0}".into()))?;
                let faults = Faults { left: Cell::new(n as usize), dead: Cell::new(false), taken: Cell::new(false) };
                *self.faults.borrow_mut() = Some(Rc::new(faults));
                answer(Ok(json!({"kill_after": n})))
            }
            (Method::Get, "kill-after") if var(&self.env, "DEBUG_FAULTS").as_deref() == Some("1") => {
                answer(Ok(match self.faults.borrow().as_ref() {
                    // armed in this object's memory and never reset since
                    Some(f) => json!({"armed": true, "left": f.left.get(), "fired": f.dead.get()}),
                    None => json!({"armed": false}),
                }))
            }
            _ => Response::error("not found", 404),
        };
        self.wake().await?;
        response
    }

    async fn alarm(&self) -> Result<Response> {
        let fail = |e: anyhow::Error| Error::RustError(format!("{e:#}"));
        self.ready().map_err(fail)?;
        let Some(turn) = self.store.running_turn().map_err(fail)? else {
            return Response::ok("no turn is running");
        };
        if self.live.borrow().is_some() {
            return Response::ok("this object's loop is running the turn");
        }
        let cancel = CancellationToken::new();
        *self.live.borrow_mut() = Some(cancel.clone());
        let parts = self.parts(turn.id).map_err(fail);
        let driven = match parts {
            Ok(parts) => drive(&parts, turn.id, cancel).await.map_err(fail),
            Err(error) => Err(error),
        };
        *self.live.borrow_mut() = None;
        match driven {
            Ok(status) => {
                if status == TurnStatus::Failed {
                    console_error!("turn {} failed", turn.id);
                }
                Response::ok(format!("turn {} ended {status:?}", turn.id))
            }
            // thrown, so the runtime runs the alarm again: the next process
            // resumes the turn from what this one saved
            Err(error) => Err(error),
        }
    }

    async fn websocket_message(&self, ws: WebSocket, message: WebSocketIncomingMessage) -> Result<()> {
        if let WebSocketIncomingMessage::String(text) = message {
            if text == "snapshot" {
                if let Err(error) = self.ready() {
                    return Err(Error::RustError(format!("{error:#}")));
                }
                let mut snapshot = self.store.snapshot(0).map_err(|e| Error::RustError(format!("{e:#}")))?;
                snapshot["type"] = json!("snapshot");
                ws.send_with_str(snapshot.to_string())?;
            }
        }
        Ok(())
    }

    async fn websocket_close(&self, ws: WebSocket, _code: usize, _reason: String, _clean: bool) -> Result<()> {
        let _ = ws.close(Some(1000), Some("bye"));
        Ok(())
    }

    async fn websocket_error(&self, _ws: WebSocket, _error: Error) -> Result<()> {
        Ok(())
    }
}
