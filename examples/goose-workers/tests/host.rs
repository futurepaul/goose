//! The loop, the steer operation and the journals on the host, over SQLite
//! (rusqlite), with the same statements the Durable Object runs.
//!
//! A "process" here is everything built in memory for one `drive`: the
//! machine, the provider, the tools. Killing it (`FaultySql::kill_at`) makes
//! every later storage call fail, rolls back the open transaction, and drops
//! the process; the next one is built from the database alone, as the
//! alarm's retry builds it in the Worker. What survives a kill is what the
//! database committed and the outside world (`World`): the tools' effects,
//! the model's requests, and the person's messages.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use goose_agent::machine::MachineSession;
use goose_provider_types::conversation::message::{Message, MessageContent};
use goose_provider_types::errors::ProviderError;
use goose_provider_types::model::ModelConfig;
use goose_workers::demo::{fake, toys};
use goose_workers::glue::provider::{ChatTransport, OpenAiChat};
use goose_workers::glue::sql::{Row, Sql, Val};
use goose_workers::glue::steer::{self, Queued, SteerQueue};
use goose_workers::glue::store::{Clock, NoChanges, Session, Store, StoreQueue, TurnStatus};
use goose_workers::glue::tools::{Crash, HostTool, ToolOutput};
use goose_workers::glue::turn::{drive, TurnParts, MAX_ATTEMPTS};
use goose_workers::glue::Limits;
use rmcp::model::{JsonObject, Tool};
use rusqlite::types::Value as SqlValue;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

// ---------------------------------------------------------------- storage

#[derive(Default)]
struct Faults {
    /// Writes so far: each write statement, and each commit.
    points: usize,
    kill_at: Option<usize>,
    dead: bool,
}

struct FaultySql {
    conn: Mutex<rusqlite::Connection>,
    faults: Mutex<Faults>,
}

fn is_write(sql: &str) -> bool {
    let head = sql.trim_start().get(..6).unwrap_or("").to_ascii_uppercase();
    matches!(head.as_str(), "INSERT" | "UPDATE" | "DELETE" | "CREATE")
}

impl FaultySql {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            conn: Mutex::new(rusqlite::Connection::open_in_memory().unwrap()),
            faults: Mutex::default(),
        })
    }

    /// A new process: alive, to be killed after write `kill_at` (counted
    /// from now), if any.
    fn revive(&self, kill_at: Option<usize>) {
        *self.faults.lock().unwrap() = Faults { points: 0, kill_at, dead: false };
    }

    fn kill(&self) {
        self.faults.lock().unwrap().dead = true;
    }

    fn points(&self) -> usize {
        self.faults.lock().unwrap().points
    }

    fn alive(&self) -> Result<()> {
        if self.faults.lock().unwrap().dead {
            return Err(anyhow!("killed"));
        }
        Ok(())
    }

    /// Counts a write; past the kill point the process is dead.
    fn point(&self) {
        let mut faults = self.faults.lock().unwrap();
        faults.points += 1;
        if Some(faults.points) == faults.kill_at {
            faults.dead = true;
        }
    }

    fn raw(&self, sql: &str, params: &[Val]) -> Result<Vec<Row>> {
        let conn = self.conn.lock().unwrap();
        let mut statement = conn.prepare(sql)?;
        let params: Vec<SqlValue> = params
            .iter()
            .map(|v| match v {
                Val::Null => SqlValue::Null,
                Val::Int(v) => SqlValue::Integer(*v),
                Val::Real(v) => SqlValue::Real(*v),
                Val::Text(v) => SqlValue::Text(v.clone()),
            })
            .collect();
        let columns = statement.column_count();
        let mut rows = statement.query(rusqlite::params_from_iter(params))?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(
                (0..columns)
                    .map(|i| {
                        Ok(match row.get::<_, SqlValue>(i)? {
                            SqlValue::Null => Val::Null,
                            SqlValue::Integer(v) => Val::Int(v),
                            SqlValue::Real(v) => Val::Real(v),
                            SqlValue::Text(v) => Val::Text(v),
                            SqlValue::Blob(_) => return Err(anyhow!("no blobs here")),
                        })
                    })
                    .collect::<Result<Row>>()?,
            );
        }
        Ok(out)
    }
}

impl Sql for FaultySql {
    fn query(&self, sql: &str, params: &[Val]) -> Result<Vec<Row>> {
        self.alive()?;
        let rows = self.raw(sql, params)?;
        if is_write(sql) {
            self.point();
            self.alive()?;
        }
        Ok(rows)
    }

    fn atomically(&self, body: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        self.alive()?;
        self.conn.lock().unwrap().execute_batch("BEGIN")?;
        let ran = body();
        if ran.is_err() || self.alive().is_err() {
            // a process that died mid-transaction committed none of it
            self.conn.lock().unwrap().execute_batch("ROLLBACK")?;
            return ran.and_then(|_| self.alive());
        }
        self.conn.lock().unwrap().execute_batch("COMMIT")?;
        self.point();
        Ok(())
    }
}

/// The same database, written from outside the process under test (a
/// person's request): never killed, and not counted.
struct Outside(Arc<FaultySql>);

impl Sql for Outside {
    fn query(&self, sql: &str, params: &[Val]) -> Result<Vec<Row>> {
        self.0.raw(sql, params)
    }

    fn atomically(&self, body: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        self.0.conn.lock().unwrap().execute_batch("BEGIN")?;
        match body() {
            Ok(()) => Ok(self.0.conn.lock().unwrap().execute_batch("COMMIT")?),
            Err(error) => {
                self.0.conn.lock().unwrap().execute_batch("ROLLBACK")?;
                Err(error)
            }
        }
    }
}

struct WallClock;

impl Clock for WallClock {
    fn now_ms(&self) -> i64 {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as i64
    }
}

// ---------------------------------------------------------------- the world

#[derive(Default)]
struct Plan {
    /// While the tool call labelled so runs: steer with this text.
    steer_during_tool: HashMap<String, String>,
    /// While the model answers a request whose last message holds this:
    /// steer with this text.
    steer_during_model: Vec<(String, String)>,
    /// While the tool call labelled so runs: stop the turn.
    stop_during_tool: Option<String>,
    /// While the tool call labelled so runs: the process dies.
    die_during_tool: Option<String>,
    /// A model request whose last message holds this fails.
    fail_model_on: Option<String>,
}

#[derive(Default)]
struct World {
    plan: Mutex<Plan>,
    /// Each tool run, by label: what the outside world saw happen.
    runs: Mutex<BTreeMap<String, usize>>,
    requests: Mutex<Vec<Value>>,
    done: Mutex<HashSet<String>>,
    /// The person's live Stop, for the process now running.
    cancel: Mutex<Option<CancellationToken>>,
}

impl World {
    /// Something that happens once in the world, however often a process
    /// retries the step it happens during.
    fn once(&self, key: String) -> bool {
        self.done.lock().unwrap().insert(key)
    }
}

struct Harness {
    sql: Arc<FaultySql>,
    world: Arc<World>,
    /// The person's side: writes from outside the process.
    person: Arc<Store>,
    /// Steers through a queue that is not the store's (`SideQueue`).
    side_queue: bool,
}

fn store_over(sql: Arc<dyn Sql>) -> Arc<Store> {
    Arc::new(Store::new(sql, Arc::new(WallClock), Arc::new(NoChanges), Limits::default()))
}

impl Harness {
    fn new(side_queue: bool) -> Self {
        let sql = FaultySql::new();
        let person = store_over(Arc::new(Outside(sql.clone())));
        person.migrate().unwrap();
        if side_queue {
            person
                .sql()
                .query("CREATE TABLE side_queue (id INTEGER PRIMARY KEY, text TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0)", &[])
                .unwrap();
        }
        Self { sql, world: Arc::default(), person, side_queue }
    }

    fn steer(&self, text: &str) {
        if self.side_queue {
            self.person
                .sql()
                .query("INSERT INTO side_queue (text) VALUES (?)", &[text.into()])
                .unwrap();
        } else {
            self.person.queue_steer(text).unwrap();
        }
    }

    fn stop(&self) {
        self.person.request_stop().unwrap();
        if let Some(cancel) = self.world.cancel.lock().unwrap().as_ref() {
            cancel.cancel();
        }
    }

    /// One process takes the running turn and drives it, until it ends or
    /// the process dies.
    async fn process(self: &Arc<Self>, kill_at: Option<usize>) -> Result<TurnStatus> {
        self.sql.revive(kill_at);
        let store = store_over(self.sql.clone());
        let turn = store.running_turn()?.ok_or_else(|| anyhow!("no turn is running"))?.id;
        let cancel = CancellationToken::new();
        *self.world.cancel.lock().unwrap() = Some(cancel.clone());
        let queue: Arc<dyn SteerQueue<Session>> = if self.side_queue {
            Arc::new(SideQueue(self.sql.clone()))
        } else {
            Arc::new(StoreQueue(store.clone()))
        };
        let transport = Arc::new(Model(self.clone()));
        let mut tools: Vec<Arc<dyn HostTool>> = vec![Arc::new(Work(self.clone()))];
        tools.extend(
            toys::toys(store.clone(), Arc::new(NoHost))
                .into_iter()
                .filter(|tool| ["note_write", "note_read", "now"].contains(&tool.definition().name.as_ref())),
        );
        let parts = TurnParts {
            store: store.clone(),
            queue,
            provider: Arc::new(OpenAiChat::new("fake", transport, store.clone(), turn)),
            model: ModelConfig::new("fake"),
            system: "You are a test.".into(),
            tools,
            crash: Arc::new(Die(self.sql.clone())),
        };
        drive(&parts, turn, cancel).await
    }

    /// Processes take the turn until one finishes it: the first killed at
    /// `kill_at`, the rest left to run.
    async fn run_turn(self: &Arc<Self>, kill_at: Option<usize>) -> TurnStatus {
        let mut kill = kill_at;
        for _ in 0..=MAX_ATTEMPTS {
            match self.process(kill.take()).await {
                Ok(status) => return status,
                Err(error) => assert!(
                    self.sql.alive().is_err(),
                    "a process that was not killed failed: {error:#}"
                ),
            }
        }
        panic!("no process finished the turn");
    }

    fn conversation(&self) -> Vec<Message> {
        let turn = self.person.running_turn().unwrap().map_or(0, |t| t.id);
        self.person.load_session(turn).unwrap().conversation().unwrap().messages().clone()
    }

    fn snapshot(&self) -> Value {
        self.person.snapshot(0).unwrap()
    }
}

struct SideQueue(Arc<FaultySql>);

#[async_trait]
impl SteerQueue<Session> for SideQueue {
    async fn pending(&self, _session: &Session) -> Result<Vec<Queued>> {
        self.0
            .query("SELECT id, text FROM side_queue WHERE delivered = 0 ORDER BY id", &[])?
            .into_iter()
            .map(|row| {
                Ok(Queued {
                    id: format!("side-{}", row[0].int()?),
                    message: Message::user().with_text(row[1].text()?),
                })
            })
            .collect()
    }

    async fn delivered(&self, _session: &Session, ids: &[String]) -> Result<()> {
        for id in ids {
            let id: i64 = id.strip_prefix("side-").ok_or_else(|| anyhow!("not ours: {id}"))?.parse()?;
            self.0.atomically(&mut || {
                self.0.query("UPDATE side_queue SET delivered = 1 WHERE id = ?", &[id.into()])?;
                Ok(())
            })?;
        }
        Ok(())
    }
}

struct Model(Arc<Harness>);

#[async_trait]
impl ChatTransport for Model {
    async fn complete(&self, request: Value) -> Result<Value, ProviderError> {
        let h = &self.0;
        h.world.requests.lock().unwrap().push(request.clone());
        let last = request["messages"].as_array().and_then(|m| m.last()).map(Value::to_string).unwrap_or_default();
        let planned: Vec<(String, String)> = h.world.plan.lock().unwrap().steer_during_model.clone();
        for (marker, text) in planned {
            if last.contains(&marker) && h.world.once(format!("model:{marker}")) {
                h.steer(&text);
            }
        }
        tokio::task::yield_now().await;
        let fail = h.world.plan.lock().unwrap().fail_model_on.clone();
        if fail.is_some_and(|marker| last.contains(&marker)) && h.world.once("fail".into()) {
            return Err(ProviderError::ServerError("the model is down".into()));
        }
        Ok(fake::answer(&request))
    }
}

/// `work {label}`: a tool whose every run the world counts.
struct Work(Arc<Harness>);

#[async_trait]
impl HostTool for Work {
    fn definition(&self) -> Tool {
        let schema: JsonObject = serde_json::from_value(json!({"type": "object",
            "properties": {"label": {"type": "string"}}, "required": ["label"]}))
        .unwrap();
        Tool::new("work", "Do some work.", Arc::new(schema))
    }

    async fn run(&self, args: &JsonObject) -> ToolOutput {
        let h = &self.0;
        let label = args["label"].as_str().unwrap().to_owned();
        *h.world.runs.lock().unwrap().entry(label.clone()).or_default() += 1;
        let (steer, stop, die) = {
            let plan = h.world.plan.lock().unwrap();
            (
                plan.steer_during_tool.get(&label).cloned(),
                plan.stop_during_tool.as_deref() == Some(label.as_str()),
                plan.die_during_tool.as_deref() == Some(label.as_str()),
            )
        };
        if let Some(text) = steer {
            if h.world.once(format!("tool:{label}")) {
                h.steer(&text);
            }
        }
        if stop && h.world.once(format!("stop:{label}")) {
            h.stop();
            // the Stop drops this future at its next await
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        if die && h.world.once(format!("die:{label}")) {
            h.sql.kill();
        }
        tokio::task::yield_now().await;
        ToolOutput::ok(format!("worked on {label}"))
    }
}

struct NoHost;

#[async_trait]
impl toys::ToyHost for NoHost {
    async fn sleep_ms(&self, _ms: u64) {}
    async fn get(&self, _url: &str, _max: usize) -> Result<(u16, String, String), String> {
        Err("no network in tests".into())
    }
}

struct Die(Arc<FaultySql>);

#[async_trait]
impl Crash for Die {
    async fn crash(&self) {
        self.0.kill();
    }
}

// ---------------------------------------------------------------- checks

fn text(message: &Message) -> String {
    message.as_concat_text()
}

fn tool_results(messages: &[Message]) -> Vec<(String, String)> {
    messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(MessageContent::as_tool_response)
        .map(|r| {
            let text = match &r.tool_result {
                Ok(result) => result
                    .content
                    .iter()
                    .filter_map(|c| c.as_text().map(|t| t.text.clone()))
                    .collect::<Vec<_>>()
                    .join(""),
                Err(error) => error.message.to_string(),
            };
            (r.id.clone(), text)
        })
        .collect()
}

/// What every finished turn must satisfy, however many processes it took.
fn check_consistent(h: &Harness) {
    let messages = h.conversation();
    // every tool request answered exactly once, and only those
    let requests: Vec<String> = messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(MessageContent::as_tool_request)
        .map(|r| r.id.clone())
        .collect();
    let mut answered: Vec<String> = tool_results(&messages).into_iter().map(|(id, _)| id).collect();
    answered.sort();
    let mut asked = requests.clone();
    asked.sort();
    assert_eq!(asked, answered, "each tool request has exactly one answer");
    // no tool ran twice
    for (label, runs) in h.world.runs.lock().unwrap().iter() {
        assert!(*runs <= 1, "tool {label} ran {runs} times");
    }
    // each steer delivered at most once, and consumed exactly where it is
    let snapshot = h.snapshot();
    let mut delivered = HashMap::<String, usize>::new();
    for message in &messages {
        if let Some(id) = steer::queue_id(message) {
            *delivered.entry(id.to_owned()).or_default() += 1;
        }
    }
    for (id, n) in &delivered {
        assert_eq!(*n, 1, "steer {id} delivered {n} times");
    }
    let seqs: Vec<i64> = snapshot["messages"].as_array().unwrap().iter().map(|m| m["seq"].as_i64().unwrap()).collect();
    assert_eq!(seqs, (1..=seqs.len() as i64).collect::<Vec<_>>(), "messages are numbered without gaps");
    for steer in snapshot["steers"].as_array().unwrap() {
        let id = format!("q{}", steer["id"]);
        match steer["consumed_seq"].as_i64() {
            Some(seq) => {
                let message = &snapshot["messages"][(seq - 1) as usize]["message"];
                assert_eq!(message["metadata"]["operations"]["steer"]["queue_id"], json!(id));
                assert_eq!(delivered.get(&id), Some(&1));
            }
            None => assert!(!delivered.contains_key(&id), "steer {id} is in the conversation but still queued"),
        }
    }
    // every journal entry is finished, and no running turn is left behind
    for call in snapshot["tool_calls"].as_array().unwrap() {
        assert!(call["finished_ms"].is_i64(), "tool call {} never finished", call["key"]);
    }
    assert!(h.person.running_turn().unwrap().is_none());
}

fn last_answer(h: &Harness) -> String {
    let messages = h.conversation();
    let last = messages.last().unwrap();
    assert_eq!(last.role, rmcp::model::Role::Assistant);
    text(last)
}

// ---------------------------------------------------------------- tests

#[tokio::test]
async fn a_steer_during_a_tool_call_reaches_the_next_model_call() {
    let h = Arc::new(Harness::new(false));
    h.world.plan.lock().unwrap().steer_during_tool.insert("a".into(), "turn left".into());
    h.person.start_turn(Some(r#"go [[work {"label": "a"}]]"#)).unwrap();
    assert_eq!(h.run_turn(None).await, TurnStatus::Done);
    check_consistent(&h);

    let messages = h.conversation();
    let roles: Vec<String> = messages.iter().map(|m| format!("{:?}", m.role)).collect();
    assert_eq!(roles, ["User", "Assistant", "User", "User", "Assistant"], "{messages:#?}");
    assert!(messages[2].is_tool_response());
    assert_eq!(text(&messages[3]), "turn left");
    assert!(messages[3].metadata.steer);
    // the model call right after the tool result read it
    let requests = h.world.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let second = requests[1]["messages"].as_array().unwrap();
    let tail: Vec<&str> = second.iter().rev().take(2).map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(tail, ["user", "tool"]);
    assert_eq!(second.last().unwrap()["content"], "turn left");
    assert!(last_answer(&h).contains("«turn left»"));
    // consumed into the conversation at message #4, in turn 1
    let steers = h.snapshot()["steers"].clone();
    assert_eq!(steers[0]["consumed_seq"], 4);
    assert_eq!(steers[0]["consumed_turn"], 1);
}

#[tokio::test]
async fn a_steer_during_a_model_call_is_answered_in_the_same_turn() {
    let h = Arc::new(Harness::new(false));
    h.world
        .plan
        .lock()
        .unwrap()
        .steer_during_model
        .push(("hello".into(), "and another thing".into()));
    h.person.start_turn(Some("hello")).unwrap();
    assert_eq!(h.run_turn(None).await, TurnStatus::Done);
    check_consistent(&h);

    let texts: Vec<String> = h.conversation().iter().map(text).collect();
    assert_eq!(
        texts,
        ["hello", "I read: «hello».", "and another thing", "I read: «and another thing»."]
    );
    assert_eq!(h.snapshot()["turn"]["id"], 1, "one turn");
}

#[tokio::test]
async fn a_stop_leaves_a_pending_steer_queued_and_it_opens_the_next_turn() {
    let h = Arc::new(Harness::new(false));
    {
        let mut plan = h.world.plan.lock().unwrap();
        plan.steer_during_tool.insert("a".into(), "actually, wait".into());
        plan.stop_during_tool = Some("a".into());
    }
    h.person.start_turn(Some(r#"[[work {"label": "a"}]]"#)).unwrap();
    assert_eq!(h.run_turn(None).await, TurnStatus::Stopped);
    check_consistent(&h);

    let messages = h.conversation();
    let results = tool_results(&messages);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, "Tool call was interrupted before completing");
    let snapshot = h.snapshot();
    assert_eq!(snapshot["turn"]["status"], "stopped");
    assert!(snapshot["steers"][0]["consumed_seq"].is_null(), "the steer waits: {snapshot:#}");
    assert_eq!(h.world.requests.lock().unwrap().len(), 1, "no model call after the Stop");

    // the next turn opens with it, before the new message
    h.person.start_turn(Some("next")).unwrap();
    assert_eq!(h.run_turn(None).await, TurnStatus::Done);
    check_consistent(&h);
    let texts: Vec<String> = h.conversation().iter().skip(3).map(text).collect();
    assert_eq!(texts[..2], ["actually, wait", "next"]);
    // the model read both, as one message: goose merges consecutive user
    // messages into one request message (and, since the model gave no plain
    // answer in turn 1, it read that turn too)
    assert!(texts[2].contains("«actually, wait\nnext»"), "{}", texts[2]);
    assert_eq!(h.snapshot()["steers"][0]["consumed_turn"], 2);
}

#[tokio::test]
async fn a_restart_with_a_steer_pending_delivers_it_exactly_once() {
    let h = Arc::new(Harness::new(false));
    {
        let mut plan = h.world.plan.lock().unwrap();
        plan.steer_during_tool.insert("a".into(), "left, please".into());
        plan.die_during_tool = Some("a".into());
    }
    h.person.start_turn(Some(r#"[[work {"label": "a"}]] [[work {"label": "b"}]]"#)).unwrap();
    // the first process dies during `a`, with the steer queued and the
    // tool's result not saved; the second resumes
    assert_eq!(h.run_turn(None).await, TurnStatus::Done);
    check_consistent(&h);

    assert_eq!(h.world.runs.lock().unwrap().get("a"), Some(&1), "a is not run again");
    let messages = h.conversation();
    let results = tool_results(&messages);
    assert!(results[0].1.contains("was not run again"), "{results:?}");
    assert_eq!(results[1].1, "worked on b");
    let steers: Vec<String> = messages.iter().filter(|m| m.metadata.steer).map(text).collect();
    assert_eq!(steers, ["left, please"]);
    assert!(last_answer(&h).contains("«left, please»"));
    assert_eq!(h.snapshot()["turn"]["attempts"], 2);
}

#[tokio::test]
async fn the_crash_button_kills_the_next_tool_call_and_the_turn_resumes() {
    let h = Arc::new(Harness::new(false));
    h.person.arm_crash().unwrap();
    h.person.start_turn(Some(r#"[[work {"label": "a"}]]"#)).unwrap();
    assert_eq!(h.run_turn(None).await, TurnStatus::Done);
    check_consistent(&h);
    assert_eq!(h.world.runs.lock().unwrap().get("a"), None, "it died before the tool ran");
    let results = tool_results(&h.conversation());
    assert!(results[0].1.contains("was not run again"));
    let snapshot = h.snapshot();
    assert_eq!(snapshot["turn"]["attempts"], 2);
    assert_eq!(snapshot["crash_armed"], false);
    assert_eq!(snapshot["tool_calls"][0]["outcome"], "interrupted");
}

#[tokio::test]
async fn a_model_call_with_no_saved_answer_is_made_again() {
    // Find the kill point between "the model answered" (recorded) and "its
    // answer is in the conversation" (saved), then resume from it.
    for k in 1..20 {
        let h = Arc::new(Harness::new(false));
        h.person.start_turn(Some("hello")).unwrap();
        let _ = h.process(Some(k)).await;
        let snapshot = h.snapshot();
        let answered_unsaved = snapshot["model_calls"][0]["outcome"] == "answered"
            && snapshot["messages"].as_array().unwrap().len() == 1;
        if !answered_unsaved {
            continue;
        }
        assert_eq!(h.run_turn(None).await, TurnStatus::Done);
        check_consistent(&h);
        let calls = h.snapshot()["model_calls"].clone();
        // newest first
        assert_eq!(calls[0]["outcome"], "answered");
        assert_eq!(calls[1]["outcome"], "answered, lost before it was saved; asked again");
        assert_eq!(h.conversation().len(), 2);
        assert_eq!(h.world.requests.lock().unwrap().len(), 2);
        return;
    }
    panic!("no kill point between a model's answer and its save");
}

/// The scenario every fault-injection run plays: two tools (one of them a
/// note written with its result), a steer during the first tool that adds a
/// call, and a steer during a later model call.
fn plan_fault_scenario(h: &Harness) {
    let mut plan = h.world.plan.lock().unwrap();
    plan.steer_during_tool
        .insert("a".into(), r#"steer one [[work {"label": "c"}]]"#.into());
    // during the model call that reads c's result (call_3), whatever it says
    plan.steer_during_model.push((r#""tool_call_id":"call_3""#.into(), "steer two".into()));
}

const FAULT_KICKOFF: &str =
    r#"start [[work {"label": "a"}]] [[note_write {"key": "k", "value": "v"}]]"#;

async fn fault_sweep(side_queue: bool) -> usize {
    // a run with no fault, to count its writes
    let clean = Arc::new(Harness::new(side_queue));
    plan_fault_scenario(&clean);
    clean.person.start_turn(Some(FAULT_KICKOFF)).unwrap();
    assert_eq!(clean.run_turn(None).await, TurnStatus::Done);
    check_consistent(&clean);
    let expected: Vec<String> = clean.conversation().iter().map(text).collect();
    let writes = clean.sql.points();
    assert!(writes > 20, "only {writes} writes");

    let mut same = 0;
    for k in 1..=writes {
        let h = Arc::new(Harness::new(side_queue));
        plan_fault_scenario(&h);
        h.person.start_turn(Some(FAULT_KICKOFF)).unwrap();
        let status = h.run_turn(Some(k)).await;
        assert_eq!(status, TurnStatus::Done, "kill after write {k}");
        check_consistent(&h);

        let messages = h.conversation();
        let texts: Vec<String> = messages.iter().map(text).collect();
        // both steers reached the conversation exactly once
        for steer in ["steer one", "steer two"] {
            let n = texts.iter().filter(|t| t.starts_with(steer)).count();
            assert_eq!(n, 1, "kill after write {k}: {steer} appears {n} times: {texts:#?}");
        }
        // the note and its call's result agree
        let note = h.person.note("k").unwrap();
        let note_call = messages
            .iter()
            .flat_map(|m| &m.content)
            .filter_map(MessageContent::as_tool_request)
            .find(|r| r.tool_call.as_ref().is_ok_and(|c| c.name == "note_write"))
            .map(|r| r.id.clone())
            .expect("the model asked for note_write");
        let note_result = tool_results(&messages)
            .into_iter()
            .find(|(id, _)| *id == note_call)
            .map(|(_, t)| t)
            .unwrap_or_default();
        assert_eq!(note.is_some(), note_result == "Noted k.", "kill after write {k}: note {note:?}, result {note_result:?}");
        // The last steer reached a model call. (A kill can move a steer
        // earlier: one queued during a model call whose answer was lost is
        // waiting when that call is made again, and is delivered before it.)
        assert!(last_answer(&h).contains("«steer two»"), "kill after write {k}: {texts:#?}");
        if texts == expected {
            same += 1;
        }
        if side_queue {
            // A steer saved but not yet marked delivered (a kill between the
            // two writes) is marked on a later pass, never delivered again.
            let undelivered = h.person.sql().query("SELECT COUNT(*) FROM side_queue WHERE delivered = 0", &[]).unwrap();
            assert_eq!(undelivered[0][0].int().unwrap(), 0, "kill after write {k}");
        }
    }
    eprintln!("{same} of {writes} killed runs read exactly as the clean run");
    writes
}

#[tokio::test]
async fn a_kill_after_any_write_loses_and_duplicates_nothing() {
    let writes = fault_sweep(false).await;
    eprintln!("killed after each of {writes} writes, resumed each");
}

#[tokio::test]
async fn a_queue_that_cannot_share_the_save_still_delivers_exactly_once() {
    let writes = fault_sweep(true).await;
    eprintln!("side queue: killed after each of {writes} writes, resumed each");
}

#[tokio::test]
async fn limits_end_a_turn_and_say_so() {
    let h = Arc::new(Harness::new(false));
    let calls: String = (0..20).map(|i| format!(r#"[[work {{"label": "w{i}"}}]] "#)).collect();
    h.person.start_turn(Some(&calls)).unwrap();
    assert_eq!(h.run_turn(None).await, TurnStatus::Bounded);
    check_consistent(&h);
    assert_eq!(last_answer(&h), "I stopped here: this turn made its 12 model calls.");
    assert_eq!(h.snapshot()["model_calls"].as_array().unwrap().len(), 12);
}

#[tokio::test]
async fn a_busy_conversation_refuses_a_second_turn_and_takes_steers() {
    let h = Arc::new(Harness::new(false));
    h.person.start_turn(Some("one")).unwrap();
    let refused = h.person.start_turn(Some("two")).unwrap_err();
    assert_eq!(refused.to_string(), "turn 1 is running: steer it, or stop it");
    h.person.queue_steer("two").unwrap();
    assert_eq!(h.run_turn(None).await, TurnStatus::Done);
    check_consistent(&h);
    let texts: Vec<String> = h.conversation().iter().map(text).collect();
    assert_eq!(texts, ["one", "I read: «one».", "two", "I read: «two»."]);
}

#[tokio::test]
async fn a_model_error_ends_the_turn_and_a_waiting_steer_opens_the_next() {
    let h = Arc::new(Harness::new(false));
    {
        let mut plan = h.world.plan.lock().unwrap();
        plan.steer_during_model.push(("doomed".into(), "are you there?".into()));
        plan.fail_model_on = Some("doomed".into());
    }
    h.person.start_turn(Some("doomed")).unwrap();
    // the steer cannot be delivered after an error: the turn ends, it waits
    assert_eq!(h.run_turn(None).await, TurnStatus::Done);
    check_consistent(&h);
    let snapshot = h.snapshot();
    assert!(snapshot["steers"][0]["consumed_seq"].is_null());
    assert_eq!(h.world.requests.lock().unwrap().len(), 1);
    h.person.start_turn(Some("again")).unwrap();
    assert_eq!(h.run_turn(None).await, TurnStatus::Done);
    check_consistent(&h);
    assert!(last_answer(&h).contains("are you there?"), "{}", last_answer(&h));
}
