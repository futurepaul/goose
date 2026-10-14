//! One conversation's durable state: goose's messages (the session), the
//! steer queue, the turn, and the journals that make a resumed turn safe.
//!
//! Every write is one `Sql::atomically` block. In a Durable Object that is
//! one `transactionSync`: its statements commit together or not at all.

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use goose_agent::inference::InferenceEffect;
use goose_agent::machine::{EffectHandler, MachineSession, SessionLoader};
use goose_agent::operation::{Emitter, MachineEffect};
use goose_provider_types::conversation::message::Message;
use goose_provider_types::conversation::token_usage::ProviderUsage;
use goose_provider_types::conversation::Conversation;
use goose_provider_types::maybe_send::{MaybeSend, MaybeSync};
use serde_json::{json, Value};

use super::sql::{one, Row, Sql, Val};
use super::steer::{self, Queued, SteerQueue};
use super::Limits;

/// Bumped when a stored message's shape or a table changes; a store written
/// by another version refuses to load rather than guess.
pub const SCHEMA_VERSION: i64 = 1;

const SCHEMA: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    // goose's conversation, one goose `Message` (its JSON) per row
    "CREATE TABLE IF NOT EXISTS messages (seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, \
     turn INTEGER NOT NULL, json TEXT NOT NULL, bytes INTEGER NOT NULL, at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS steers (id INTEGER PRIMARY KEY, text TEXT NOT NULL, \
     queued_ms INTEGER NOT NULL, queued_in_turn INTEGER, consumed_seq INTEGER, \
     consumed_turn INTEGER, consumed_ms INTEGER)",
    "CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY, status TEXT NOT NULL, \
     started_ms INTEGER NOT NULL, ended_ms INTEGER, stop_requested INTEGER NOT NULL DEFAULT 0, \
     attempts INTEGER NOT NULL DEFAULT 0, input_tokens INTEGER NOT NULL DEFAULT 0, \
     output_tokens INTEGER NOT NULL DEFAULT 0, error TEXT)",
    "CREATE TABLE IF NOT EXISTS model_calls (id INTEGER PRIMARY KEY, turn INTEGER NOT NULL, \
     attempt INTEGER NOT NULL, started_ms INTEGER NOT NULL, finished_ms INTEGER, outcome TEXT, \
     input_tokens INTEGER, output_tokens INTEGER)",
    // keyed by the assistant message and the call's id: a model may reuse call ids
    "CREATE TABLE IF NOT EXISTS tool_calls (key TEXT PRIMARY KEY, turn INTEGER NOT NULL, \
     name TEXT NOT NULL, args TEXT NOT NULL, started_ms INTEGER NOT NULL, finished_ms INTEGER, \
     outcome TEXT, result TEXT)",
    "CREATE TABLE IF NOT EXISTS notes (key TEXT PRIMARY KEY, value TEXT NOT NULL, \
     updated_ms INTEGER NOT NULL)",
];

pub trait Clock: MaybeSend + MaybeSync {
    fn now_ms(&self) -> i64;
}

/// Told after every commit, so a host can push the new state to viewers.
pub trait Changes: MaybeSend + MaybeSync {
    fn changed(&self);
}

pub struct NoChanges;

impl Changes for NoChanges {
    fn changed(&self) {}
}

/// Why a request was refused. Hosts map these to their own answers.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    Busy(i64),
    Empty,
    TooLong(usize),
    QueueFull(i64),
    ConversationFull(i64),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::Busy(turn) => write!(f, "turn {turn} is running: steer it, or stop it"),
            Refusal::Empty => write!(f, "the message is empty"),
            Refusal::TooLong(max) => write!(f, "a message is at most {max} characters"),
            Refusal::QueueFull(max) => write!(f, "at most {max} messages may wait in the queue"),
            Refusal::ConversationFull(max) => {
                write!(f, "this conversation holds its {max} bytes: start another")
            }
        }
    }
}

impl std::error::Error for Refusal {}

#[derive(Clone)]
pub struct Session {
    id: String,
    pub turn: i64,
    conversation: Conversation,
}

impl MachineSession for Session {
    fn id(&self) -> &str {
        &self.id
    }

    fn conversation(&self) -> Option<&Conversation> {
        Some(&self.conversation)
    }
}

pub enum Effect {
    Append(Message),
    Usage(ProviderUsage),
}

impl From<Message> for Effect {
    fn from(message: Message) -> Self {
        Effect::Append(message)
    }
}

impl MachineEffect for Effect {
    fn ensure_message_ids(&mut self) {
        if let Effect::Append(message) = self {
            if message.id.is_none() {
                *message = std::mem::replace(message, Message::user()).with_generated_id_if_missing();
            }
        }
    }
}

impl InferenceEffect for Effect {
    fn record_usage(usage: ProviderUsage) -> Self {
        Effect::Usage(usage)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TurnStatus {
    Running,
    Done,
    /// It reached a limit (model calls, bytes) and said so.
    Bounded,
    Stopped,
    Failed,
}

impl TurnStatus {
    fn as_str(&self) -> &'static str {
        match self {
            TurnStatus::Running => "running",
            TurnStatus::Done => "done",
            TurnStatus::Bounded => "bounded",
            TurnStatus::Stopped => "stopped",
            TurnStatus::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Turn {
    pub id: i64,
    pub stop_requested: bool,
    pub attempts: i64,
}

pub struct Counts {
    pub model_calls: i64,
    pub tool_calls: i64,
    pub bytes: i64,
}

/// What the journal says about a tool call about to run.
#[derive(Debug, PartialEq)]
pub enum Begin {
    /// Never started: run it. `crash` asks the host to die first (the demo's
    /// crash button), after the start is recorded.
    Fresh { crash: bool },
    /// It finished before; its result was not saved in the conversation.
    Done { is_error: bool, text: String },
    /// It started and its result was lost: never run it again.
    Interrupted(String),
    /// The turn has made all the tool calls it may.
    OverBudget(String),
}

pub const INTERRUPTED: &str = "This tool call started, but the process running this turn \
     stopped before its result was saved. It was not run again: its effect, if any, is unknown.";

/// A tool's write to this conversation's own tables, committed with its
/// result so the two cannot part.
pub type LocalWrite = Box<dyn FnOnce(&dyn Sql, i64) -> Result<()> + Send>;

pub struct Store {
    sql: Arc<dyn Sql>,
    clock: Arc<dyn Clock>,
    changes: Arc<dyn Changes>,
    pub limits: Limits,
}

fn meta(sql: &dyn Sql, key: &str) -> Result<Option<String>> {
    let rows = sql.query("SELECT value FROM meta WHERE key = ?", &[key.into()])?;
    match rows.into_iter().next() {
        Some(row) => Ok(Some(row[0].text()?.to_owned())),
        None => Ok(None),
    }
}

fn set_meta(sql: &dyn Sql, key: &str, value: &str) -> Result<()> {
    sql.query(
        "INSERT INTO meta (key, value) VALUES (?, ?) \
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        &[key.into(), value.into()],
    )?;
    Ok(())
}

fn count(sql: &dyn Sql, query: &str, params: &[Val]) -> Result<i64> {
    one(sql.query(query, params)?)?[0].int()
}

impl Store {
    pub fn new(sql: Arc<dyn Sql>, clock: Arc<dyn Clock>, changes: Arc<dyn Changes>, limits: Limits) -> Self {
        Self { sql, clock, changes, limits }
    }

    pub fn sql(&self) -> &dyn Sql {
        self.sql.as_ref()
    }

    pub fn now_ms(&self) -> i64 {
        self.clock.now_ms()
    }

    /// One atomic write, then the viewers hear of it.
    fn write<T>(&self, mut body: impl FnMut(&dyn Sql) -> Result<T>) -> Result<T> {
        let mut out = None;
        let sql = self.sql.as_ref();
        sql.atomically(&mut || {
            out = Some(body(sql)?);
            Ok(())
        })?;
        self.changes.changed();
        out.ok_or_else(|| anyhow!("a committed write answered nothing"))
    }

    pub fn migrate(&self) -> Result<()> {
        self.write(|sql| {
            for statement in SCHEMA {
                sql.query(statement, &[])?;
            }
            match meta(sql, "schema_version")? {
                None => set_meta(sql, "schema_version", &SCHEMA_VERSION.to_string())?,
                Some(v) if v == SCHEMA_VERSION.to_string() => {}
                Some(v) => bail!("this conversation was stored by schema {v}, this code reads {SCHEMA_VERSION}"),
            }
            if meta(sql, "session_version")?.is_none() {
                set_meta(sql, "session_version", "0")?;
            }
            Ok(())
        })
    }

    fn check_text(&self, text: &str) -> Result<()> {
        if text.trim().is_empty() {
            return Err(Refusal::Empty.into());
        }
        if text.chars().count() > self.limits.message_chars {
            return Err(Refusal::TooLong(self.limits.message_chars).into());
        }
        Ok(())
    }

    pub fn running_turn(&self) -> Result<Option<Turn>> {
        let rows = self.sql.query(
            "SELECT id, stop_requested, attempts FROM turns WHERE status = 'running'",
            &[],
        )?;
        if rows.len() > 1 {
            bail!("{} turns are running at once", rows.len());
        }
        rows.into_iter()
            .next()
            .map(|row| {
                Ok(Turn {
                    id: row[0].int()?,
                    stop_requested: row[1].int()? != 0,
                    attempts: row[2].int()?,
                })
            })
            .transpose()
    }

    fn append(&self, sql: &dyn Sql, turn: i64, message: &Message, now: i64) -> Result<i64> {
        let id = message
            .id
            .clone()
            .ok_or_else(|| anyhow!("a message is saved without an id"))?;
        let json = serde_json::to_string(message)?;
        let seq = count(sql, "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages", &[])?;
        // Only this store's queue (ids `q<n>`) is consumed here; another
        // queue hears of its messages through `SteerQueue::delivered`.
        if let Some(queue_id) = steer::queue_id(message).and_then(|id| id.strip_prefix('q')) {
            let queue_id: i64 = queue_id.parse()?;
            // Consumed in the write that saves it: both or neither.
            let consumed = sql.query(
                "UPDATE steers SET consumed_seq = ?, consumed_turn = ?, consumed_ms = ? \
                 WHERE id = ? AND consumed_seq IS NULL RETURNING id",
                &[seq.into(), turn.into(), now.into(), queue_id.into()],
            )?;
            if consumed.len() != 1 {
                bail!("steer {queue_id} is not waiting: saving it again would deliver it twice");
            }
        }
        let bytes = json.len() as i64;
        sql.query(
            "INSERT INTO messages (seq, id, turn, json, bytes, at_ms) VALUES (?, ?, ?, ?, ?, ?)",
            &[seq.into(), id.into(), turn.into(), json.into(), bytes.into(), now.into()],
        )?;
        let total = count(sql, "SELECT COALESCE(SUM(bytes), 0) FROM messages", &[])?;
        // The limits operation stops a turn at `conversation_bytes`; this is
        // the hard stop past one more message.
        if total > self.limits.conversation_bytes + self.limits.message_slack_bytes {
            bail!("the conversation would hold {total} bytes");
        }
        Ok(seq)
    }

    fn bump_version(sql: &dyn Sql) -> Result<()> {
        sql.query(
            "UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'session_version'",
            &[],
        )?;
        Ok(())
    }

    /// Starts a turn with the waiting steers, then `text`, as its first
    /// messages: a message queued when no turn could take it opens the next.
    pub fn start_turn(&self, text: Option<&str>) -> Result<i64> {
        if let Some(text) = text {
            self.check_text(text)?;
        }
        let now = self.clock.now_ms();
        self.write(|sql| {
            if let Some(turn) = self.running_turn()? {
                return Err(Refusal::Busy(turn.id).into());
            }
            let bytes = count(sql, "SELECT COALESCE(SUM(bytes), 0) FROM messages", &[])?;
            if bytes >= self.limits.conversation_bytes {
                return Err(Refusal::ConversationFull(self.limits.conversation_bytes).into());
            }
            let waiting = self.waiting(sql)?;
            if waiting.is_empty() && text.is_none() {
                return Err(Refusal::Empty.into());
            }
            let turn = one(sql.query(
                "INSERT INTO turns (status, started_ms) VALUES ('running', ?) RETURNING id",
                &[now.into()],
            )?)?[0]
                .int()?;
            for queued in waiting {
                let mut message = queued.message.with_steer();
                message
                    .metadata
                    .set_operation_note(steer::STEER, steer::QUEUE_ID, json!(queued.id));
                self.append(sql, turn, &message.with_generated_id_if_missing(), now)?;
            }
            if let Some(text) = text {
                let message = Message::user().with_text(text).with_generated_id_if_missing();
                self.append(sql, turn, &message, now)?;
            }
            Self::bump_version(sql)?;
            Ok(turn)
        })
    }

    pub fn queue_steer(&self, text: &str) -> Result<i64> {
        self.check_text(text)?;
        let now = self.clock.now_ms();
        self.write(|sql| {
            let waiting = count(sql, "SELECT COUNT(*) FROM steers WHERE consumed_seq IS NULL", &[])?;
            if waiting >= self.limits.queued_steers {
                return Err(Refusal::QueueFull(self.limits.queued_steers).into());
            }
            let turn = self.running_turn()?.map(|turn| turn.id);
            one(sql.query(
                "INSERT INTO steers (text, queued_ms, queued_in_turn) VALUES (?, ?, ?) RETURNING id",
                &[text.into(), now.into(), turn.into()],
            )?)?[0]
                .int()
        })
    }

    fn waiting(&self, sql: &dyn Sql) -> Result<Vec<Queued>> {
        sql.query(
            "SELECT id, text FROM steers WHERE consumed_seq IS NULL ORDER BY id",
            &[],
        )?
        .into_iter()
        .map(|row| {
            Ok(Queued {
                id: format!("q{}", row[0].int()?),
                message: Message::user().with_text(row[1].text()?),
            })
        })
        .collect()
    }

    pub fn waiting_steers(&self) -> Result<usize> {
        Ok(self.waiting(self.sql.as_ref())?.len())
    }

    /// Records a Stop for the running turn, if any. Durable, so a turn
    /// resumed after a crash stops too.
    pub fn request_stop(&self) -> Result<Option<i64>> {
        self.write(|sql| {
            let Some(turn) = self.running_turn()? else {
                return Ok(None);
            };
            sql.query("UPDATE turns SET stop_requested = 1 WHERE id = ?", &[turn.id.into()])?;
            Ok(Some(turn.id))
        })
    }

    pub fn stop_requested(&self, turn: i64) -> Result<bool> {
        Ok(count(self.sql.as_ref(), "SELECT stop_requested FROM turns WHERE id = ?", &[turn.into()])? != 0)
    }

    /// A process takes the turn: the first one, or one resuming it after
    /// another stopped. Model calls the stopped process left open are lost
    /// (their answer never came back to a live process), and answered ones
    /// whose answer was not saved are marked so; both are asked again.
    pub fn begin_attempt(&self, turn: i64) -> Result<i64> {
        let now = self.clock.now_ms();
        self.write(|sql| {
            let attempt = one(sql.query(
                "UPDATE turns SET attempts = attempts + 1 WHERE id = ? AND status = 'running' \
                 RETURNING attempts",
                &[turn.into()],
            )?)?[0]
                .int()?;
            sql.query(
                "UPDATE model_calls SET finished_ms = ?, outcome = 'lost: the process stopped before \
                 its answer; asked again' WHERE turn = ? AND finished_ms IS NULL",
                &[now.into(), turn.into()],
            )?;
            let saved: HashSet<i64> = self
                .messages(sql)?
                .iter()
                .filter_map(|m| m.metadata.operation_note(MODEL_CALL, "id").and_then(Value::as_i64))
                .collect();
            for row in sql.query(
                "SELECT id FROM model_calls WHERE turn = ? AND outcome = 'answered'",
                &[turn.into()],
            )? {
                let id = row[0].int()?;
                if !saved.contains(&id) {
                    sql.query(
                        "UPDATE model_calls SET outcome = 'answered, lost before it was saved; \
                         asked again' WHERE id = ?",
                        &[id.into()],
                    )?;
                }
            }
            Ok(attempt)
        })
    }

    /// Ends the turn. With `deliver_late`, a turn that would end with steers
    /// waiting does not (answers `false`): the loop goes round to deliver
    /// them. Without, they stay queued and open the next turn.
    pub fn finish_turn(&self, turn: i64, status: TurnStatus, error: Option<&str>, deliver_late: bool) -> Result<bool> {
        assert_ne!(status, TurnStatus::Running, "a turn finishes as something other than running");
        let now = self.clock.now_ms();
        self.write(|sql| {
            if deliver_late && !self.waiting(sql)?.is_empty() {
                return Ok(false);
            }
            let ended = sql.query(
                "UPDATE turns SET status = ?, ended_ms = ?, error = ? WHERE id = ? AND status = 'running' \
                 RETURNING id",
                &[status.as_str().into(), now.into(), error.into(), turn.into()],
            )?;
            if ended.len() != 1 {
                bail!("turn {turn} is not running");
            }
            sql.query(
                "UPDATE model_calls SET finished_ms = ?, outcome = 'cancelled' \
                 WHERE turn = ? AND finished_ms IS NULL",
                &[now.into(), turn.into()],
            )?;
            sql.query(
                "UPDATE tool_calls SET finished_ms = ?, outcome = 'interrupted', result = ? \
                 WHERE turn = ? AND finished_ms IS NULL",
                &[now.into(), json!({"is_error": true, "text": "stopped before it finished"}).to_string().into(), turn.into()],
            )?;
            Ok(true)
        })
    }

    fn messages(&self, sql: &dyn Sql) -> Result<Vec<Message>> {
        sql.query("SELECT json FROM messages ORDER BY seq", &[])?
            .into_iter()
            .map(|row| Ok(serde_json::from_str(row[0].text()?)?))
            .collect()
    }

    pub fn load_session(&self, turn: i64) -> Result<Session> {
        let messages = self.messages(self.sql.as_ref())?;
        Ok(Session {
            id: "conversation".into(),
            turn,
            conversation: Conversation::new_unvalidated(messages),
        })
    }

    pub fn apply_effects(&self, session: &Session, effects: &[Effect]) -> Result<()> {
        let now = self.clock.now_ms();
        self.write(|sql| {
            for effect in effects {
                match effect {
                    Effect::Append(message) => {
                        self.append(sql, session.turn, message, now)?;
                    }
                    Effect::Usage(usage) => {
                        sql.query(
                            "UPDATE turns SET input_tokens = input_tokens + ?, \
                             output_tokens = output_tokens + ? WHERE id = ?",
                            &[
                                Val::Int(usage.usage.input_tokens.unwrap_or(0) as i64),
                                Val::Int(usage.usage.output_tokens.unwrap_or(0) as i64),
                                session.turn.into(),
                            ],
                        )?;
                    }
                }
            }
            Self::bump_version(sql)
        })
    }

    pub fn counts(&self, turn: i64) -> Result<Counts> {
        let sql = self.sql.as_ref();
        Ok(Counts {
            model_calls: count(sql, "SELECT COUNT(*) FROM model_calls WHERE turn = ?", &[turn.into()])?,
            tool_calls: count(sql, "SELECT COUNT(*) FROM tool_calls WHERE turn = ?", &[turn.into()])?,
            bytes: count(sql, "SELECT COALESCE(SUM(bytes), 0) FROM messages", &[])?,
        })
    }

    pub fn model_begin(&self, turn: i64) -> Result<i64> {
        let now = self.clock.now_ms();
        self.write(|sql| {
            let attempt = count(sql, "SELECT attempts FROM turns WHERE id = ?", &[turn.into()])?;
            one(sql.query(
                "INSERT INTO model_calls (turn, attempt, started_ms) VALUES (?, ?, ?) RETURNING id",
                &[turn.into(), attempt.into(), now.into()],
            )?)?[0]
                .int()
        })
    }

    pub fn model_end(&self, call: i64, outcome: &str, tokens: Option<(i64, i64)>) -> Result<()> {
        let now = self.clock.now_ms();
        self.write(|sql| {
            sql.query(
                "UPDATE model_calls SET finished_ms = ?, outcome = ?, input_tokens = ?, output_tokens = ? \
                 WHERE id = ? AND finished_ms IS NULL",
                &[now.into(), outcome.into(), tokens.map(|t| t.0).into(), tokens.map(|t| t.1).into(), call.into()],
            )?;
            Ok(())
        })
    }

    pub fn tool_begin(&self, turn: i64, key: &str, name: &str, args: &str) -> Result<Begin> {
        let now = self.clock.now_ms();
        self.write(|sql| {
            let rows = sql.query(
                "SELECT finished_ms, result FROM tool_calls WHERE key = ?",
                &[key.into()],
            )?;
            if let Some(row) = rows.into_iter().next() {
                if row[0].opt_int()?.is_some() {
                    let result: Value = serde_json::from_str(row[1].text()?)?;
                    return Ok(Begin::Done {
                        is_error: result["is_error"].as_bool().unwrap_or(true),
                        text: result["text"].as_str().unwrap_or_default().to_owned(),
                    });
                }
                sql.query(
                    "UPDATE tool_calls SET finished_ms = ?, outcome = 'interrupted', result = ? WHERE key = ?",
                    &[now.into(), json!({"is_error": true, "text": INTERRUPTED}).to_string().into(), key.into()],
                )?;
                return Ok(Begin::Interrupted(INTERRUPTED.to_owned()));
            }
            let made = count(sql, "SELECT COUNT(*) FROM tool_calls WHERE turn = ?", &[turn.into()])?;
            if made >= self.limits.tool_calls_per_turn {
                return Ok(Begin::OverBudget(format!(
                    "Not run: this turn has made its {} tool calls.",
                    self.limits.tool_calls_per_turn
                )));
            }
            let crash = meta(sql, "crash_armed")?.as_deref() == Some("1");
            if crash {
                set_meta(sql, "crash_armed", "0")?;
            }
            sql.query(
                "INSERT INTO tool_calls (key, turn, name, args, started_ms) VALUES (?, ?, ?, ?, ?)",
                &[key.into(), turn.into(), name.into(), args.into(), now.into()],
            )?;
            Ok(Begin::Fresh { crash })
        })
    }

    pub fn tool_end(&self, key: &str, is_error: bool, text: &str, local: Option<LocalWrite>) -> Result<()> {
        let now = self.clock.now_ms();
        let mut local = local;
        self.write(|sql| {
            if let Some(write) = local.take() {
                write(sql, now)?;
            }
            let done = sql.query(
                "UPDATE tool_calls SET finished_ms = ?, outcome = ?, result = ? \
                 WHERE key = ? AND finished_ms IS NULL RETURNING key",
                &[
                    now.into(),
                    if is_error { "error" } else { "ok" }.into(),
                    json!({"is_error": is_error, "text": text}).to_string().into(),
                    key.into(),
                ],
            )?;
            if done.len() != 1 {
                bail!("tool call {key} is not running");
            }
            Ok(())
        })
    }

    /// The demo's crash button: the next tool call kills the process that
    /// runs it, after recording that it started.
    pub fn arm_crash(&self) -> Result<()> {
        self.write(|sql| set_meta(sql, "crash_armed", "1"))
    }

    pub fn note(&self, key: &str) -> Result<Option<String>> {
        let rows = self.sql.query("SELECT value FROM notes WHERE key = ?", &[key.into()])?;
        rows.into_iter().next().map(|row| Ok(row[0].text()?.to_owned())).transpose()
    }

    pub fn note_keys(&self) -> Result<Vec<String>> {
        self.sql
            .query("SELECT key FROM notes ORDER BY key", &[])?
            .into_iter()
            .map(|row| Ok(row[0].text()?.to_owned()))
            .collect()
    }

    /// What a viewer sees: the turn, the queue, the journals, and the
    /// messages after `since` (all of them for 0).
    pub fn snapshot(&self, since: i64) -> Result<Value> {
        let sql = self.sql.as_ref();
        let rows = |query: &str, params: &[Val], f: &dyn Fn(&Row) -> Result<Value>| -> Result<Value> {
            Ok(Value::Array(sql.query(query, params)?.iter().map(f).collect::<Result<_>>()?))
        };
        let turn = rows(
            "SELECT id, status, started_ms, ended_ms, stop_requested, attempts, input_tokens, \
             output_tokens, error FROM turns ORDER BY id DESC LIMIT 1",
            &[],
            &|r| {
                Ok(json!({"id": r[0].int()?, "status": r[1].text()?, "started_ms": r[2].int()?,
                    "ended_ms": r[3].opt_int()?, "stop_requested": r[4].int()? != 0,
                    "attempts": r[5].int()?, "input_tokens": r[6].int()?, "output_tokens": r[7].int()?,
                    "error": r[8].opt_text()?}))
            },
        )?;
        let messages = rows(
            "SELECT seq, turn, at_ms, json FROM messages WHERE seq > ? ORDER BY seq",
            &[since.into()],
            &|r| {
                Ok(json!({"seq": r[0].int()?, "turn": r[1].int()?, "at_ms": r[2].int()?,
                    "message": serde_json::from_str::<Value>(r[3].text()?)?}))
            },
        )?;
        let steers = rows(
            "SELECT id, text, queued_ms, queued_in_turn, consumed_seq, consumed_turn, consumed_ms \
             FROM steers ORDER BY id DESC LIMIT 50",
            &[],
            &|r| {
                Ok(json!({"id": r[0].int()?, "text": r[1].text()?, "queued_ms": r[2].int()?,
                    "queued_in_turn": r[3].opt_int()?, "consumed_seq": r[4].opt_int()?,
                    "consumed_turn": r[5].opt_int()?, "consumed_ms": r[6].opt_int()?}))
            },
        )?;
        let model_calls = rows(
            "SELECT id, turn, attempt, started_ms, finished_ms, outcome, input_tokens, output_tokens \
             FROM model_calls ORDER BY id DESC LIMIT 40",
            &[],
            &|r| {
                Ok(json!({"id": r[0].int()?, "turn": r[1].int()?, "attempt": r[2].int()?,
                    "started_ms": r[3].int()?, "finished_ms": r[4].opt_int()?, "outcome": r[5].opt_text()?,
                    "input_tokens": r[6].opt_int()?, "output_tokens": r[7].opt_int()?}))
            },
        )?;
        let tool_calls = rows(
            "SELECT key, turn, name, args, started_ms, finished_ms, outcome, result FROM tool_calls \
             ORDER BY started_ms DESC, rowid DESC LIMIT 40",
            &[],
            &|r| {
                Ok(json!({"key": r[0].text()?, "turn": r[1].int()?, "name": r[2].text()?,
                    "args": r[3].text()?, "started_ms": r[4].int()?, "finished_ms": r[5].opt_int()?,
                    "outcome": r[6].opt_text()?,
                    "result": r[7].opt_text()?.map(serde_json::from_str::<Value>).transpose()?}))
            },
        )?;
        let notes = rows("SELECT key, value FROM notes ORDER BY key", &[], &|r| {
            Ok(json!({"key": r[0].text()?, "value": r[1].text()?}))
        })?;
        Ok(json!({
            "version": meta(sql, "session_version")?.unwrap_or_default().parse::<i64>().unwrap_or(0),
            "schema": SCHEMA_VERSION,
            "crash_armed": meta(sql, "crash_armed")?.as_deref() == Some("1"),
            "turn": turn.as_array().and_then(|t| t.first()).cloned(),
            "since": since,
            "messages": messages,
            "steers": steers,
            "model_calls": model_calls,
            "tool_calls": tool_calls,
            "notes": notes,
            "bytes": count(sql, "SELECT COALESCE(SUM(bytes), 0) FROM messages", &[])?,
            "limits": self.limits,
        }))
    }
}

/// The scope of the note the provider leaves on a model's answer.
pub const MODEL_CALL: &str = "model_call";

/// The store as goose's machine sees it.
pub struct Runtime(pub Arc<Store>);

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl SessionLoader<Session> for Runtime {
    async fn load(&self, session_id: &str) -> Result<Session> {
        let turn: i64 = session_id
            .strip_prefix("turn-")
            .ok_or_else(|| anyhow!("unknown session {session_id}"))?
            .parse()?;
        let mut session = self.0.load_session(turn)?;
        session.id = session_id.to_owned();
        Ok(session)
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl EffectHandler<Session, Effect> for Runtime {
    async fn apply_effects(&self, session: &Session, effects: &mut [Effect], _emit: &Emitter) -> Result<()> {
        self.0.apply_effects(session, effects)
    }
}

/// The steer queue in the store's own table. A message is consumed in the
/// write that saves it (`Store::append`), so no saved message is ever still
/// waiting and `delivered` is never called: if it is, the two writes parted,
/// and the turn fails rather than guess.
pub struct StoreQueue(pub Arc<Store>);

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl SteerQueue<Session> for StoreQueue {
    async fn pending(&self, _session: &Session) -> Result<Vec<Queued>> {
        self.0.waiting(self.0.sql.as_ref())
    }

    async fn delivered(&self, _session: &Session, ids: &[String]) -> Result<()> {
        bail!("steers {ids:?} are in the conversation but still queued: the store consumes each in the write that saves it")
    }
}
