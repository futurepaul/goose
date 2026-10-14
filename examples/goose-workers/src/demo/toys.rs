//! Toy tools that make steering visible: `wait` holds a turn open long
//! enough to steer it, `fetch_text` reaches the outside world, the notes
//! write to the conversation's own SQLite, and `now` reads the clock.

use std::sync::Arc;

use async_trait::async_trait;
use goose_provider_types::maybe_send::{MaybeSend, MaybeSync};
use rmcp::model::{JsonObject, Tool};
use serde_json::{json, Value};

use crate::glue::sql::Sql;
use crate::glue::store::Store;
use crate::glue::tools::{HostTool, ToolOutput};

pub const WAIT_MAX_SECONDS: f64 = 20.0;
pub const FETCH_MAX_BYTES: usize = 32 * 1024;
pub const FETCH_MAX_CHARS: usize = 4000;
pub const NOTE_KEY_MAX: usize = 64;
pub const NOTE_VALUE_MAX: usize = 2000;
pub const NOTES_MAX: i64 = 100;

/// What the toys need from their host.
#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait ToyHost: MaybeSend + MaybeSync {
    async fn sleep_ms(&self, ms: u64);
    /// GETs `url`, reading at most `max_bytes` of its body: the status, the
    /// content type, and the body as text.
    async fn get(&self, url: &str, max_bytes: usize) -> Result<(u16, String, String), String>;
}

fn tool(name: &str, description: &str, schema: Value) -> Tool {
    let schema: JsonObject = serde_json::from_value(schema).expect("a tool schema is an object");
    Tool::new(name.to_owned(), description.to_owned(), Arc::new(schema))
}

struct Wait(Arc<dyn ToyHost>);
struct FetchText(Arc<dyn ToyHost>);
struct NoteWrite(Arc<Store>);
struct NoteRead(Arc<Store>);
struct Now(Arc<Store>);

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl HostTool for Wait {
    fn definition(&self) -> Tool {
        tool(
            "wait",
            "Wait some seconds (at most 20), then go on with `then`, a reminder of what to do next.",
            json!({"type": "object", "properties": {
                "seconds": {"type": "number", "minimum": 0, "maximum": WAIT_MAX_SECONDS},
                "then": {"type": "string"}},
                "required": ["seconds"]}),
        )
    }

    async fn run(&self, args: &JsonObject) -> ToolOutput {
        let Some(seconds) = args.get("seconds").and_then(Value::as_f64) else {
            return ToolOutput::error("`seconds` must be a number");
        };
        if !(0.0..=WAIT_MAX_SECONDS).contains(&seconds) {
            return ToolOutput::error(format!("`seconds` is 0 to {WAIT_MAX_SECONDS}"));
        }
        self.0.sleep_ms((seconds * 1000.0) as u64).await;
        let then = args.get("then").and_then(Value::as_str).unwrap_or("");
        ToolOutput::ok(format!("Waited {seconds} s. Then: {then}"))
    }
}

fn plain_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len().min(FETCH_MAX_CHARS * 2));
    let mut rest = html;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        let tag = &rest[open..];
        let lower: String = tag.chars().take(8).collect::<String>().to_ascii_lowercase();
        let skip_to = if lower.starts_with("<script") {
            tag.to_ascii_lowercase().find("</script>").map(|i| i + 9)
        } else if lower.starts_with("<style") {
            tag.to_ascii_lowercase().find("</style>").map(|i| i + 8)
        } else {
            tag.find('>').map(|i| i + 1)
        };
        match skip_to {
            Some(i) => {
                out.push(' ');
                rest = &tag[i..];
            }
            None => {
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl HostTool for FetchText {
    fn definition(&self) -> Tool {
        tool(
            "fetch_text",
            "Fetch an http(s) URL and read its text (the first 4000 characters).",
            json!({"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}),
        )
    }

    async fn run(&self, args: &JsonObject) -> ToolOutput {
        let Some(url) = args.get("url").and_then(Value::as_str) else {
            return ToolOutput::error("`url` must be a string");
        };
        if !(url.starts_with("https://") || url.starts_with("http://")) || url.len() > 2000 {
            return ToolOutput::error("`url` is an http(s) URL of at most 2000 characters");
        }
        match self.0.get(url, FETCH_MAX_BYTES).await {
            Err(error) => ToolOutput::error(format!("fetch failed: {error}")),
            Ok((status, content_type, body)) => {
                let text = if content_type.contains("html") { plain_text(&body) } else { body };
                let text: String = text.chars().take(FETCH_MAX_CHARS).collect();
                ToolOutput { is_error: status >= 400, text: format!("HTTP {status}\n{text}"), local: None }
            }
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl HostTool for NoteWrite {
    fn definition(&self) -> Tool {
        tool(
            "note_write",
            "Keep a note in this conversation, under a key.",
            json!({"type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
                "required": ["key", "value"]}),
        )
    }

    async fn run(&self, args: &JsonObject) -> ToolOutput {
        let (Some(key), Some(value)) = (
            args.get("key").and_then(Value::as_str),
            args.get("value").and_then(Value::as_str),
        ) else {
            return ToolOutput::error("`key` and `value` must be strings");
        };
        if key.is_empty() || key.chars().count() > NOTE_KEY_MAX || value.chars().count() > NOTE_VALUE_MAX {
            return ToolOutput::error(format!("a key is 1 to {NOTE_KEY_MAX} characters, a value at most {NOTE_VALUE_MAX}"));
        }
        match self.0.note_keys() {
            Ok(keys) if keys.len() as i64 >= NOTES_MAX && !keys.iter().any(|k| k == key) => {
                return ToolOutput::error(format!("This conversation keeps at most {NOTES_MAX} notes."));
            }
            Ok(_) => {}
            Err(error) => return ToolOutput::error(error.to_string()),
        }
        let (key, value) = (key.to_owned(), value.to_owned());
        let text = format!("Noted {key}.");
        ToolOutput {
            is_error: false,
            text,
            // The note and the call's result commit together: the note is
            // written exactly when the journal says the call finished.
            local: Some(Box::new(move |sql: &dyn Sql, now: i64| {
                sql.query(
                    "INSERT INTO notes (key, value, updated_ms) VALUES (?, ?, ?) \
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_ms = excluded.updated_ms",
                    &[key.into(), value.into(), now.into()],
                )?;
                Ok(())
            })),
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl HostTool for NoteRead {
    fn definition(&self) -> Tool {
        tool(
            "note_read",
            "Read the note under a key, or list the keys when none is given.",
            json!({"type": "object", "properties": {"key": {"type": "string"}}}),
        )
    }

    async fn run(&self, args: &JsonObject) -> ToolOutput {
        match args.get("key").and_then(Value::as_str) {
            None => match self.0.note_keys() {
                Ok(keys) if keys.is_empty() => ToolOutput::ok("There are no notes."),
                Ok(keys) => ToolOutput::ok(format!("Keys: {}", keys.join(", "))),
                Err(error) => ToolOutput::error(error.to_string()),
            },
            Some(key) => match self.0.note(key) {
                Ok(Some(value)) => ToolOutput::ok(value),
                Ok(None) => ToolOutput::error(format!("There is no note {key:?}.")),
                Err(error) => ToolOutput::error(error.to_string()),
            },
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl HostTool for Now {
    fn definition(&self) -> Tool {
        tool("now", "The current date and time, in UTC.", json!({"type": "object", "properties": {}}))
    }

    async fn run(&self, _args: &JsonObject) -> ToolOutput {
        let ms = self.0.now_ms();
        match chrono::DateTime::from_timestamp_millis(ms) {
            Some(time) => ToolOutput::ok(time.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)),
            None => ToolOutput::error("the clock is out of range"),
        }
    }
}

pub fn toys(store: Arc<Store>, host: Arc<dyn ToyHost>) -> Vec<Arc<dyn HostTool>> {
    vec![
        Arc::new(Wait(host.clone())),
        Arc::new(FetchText(host)),
        Arc::new(NoteWrite(store.clone())),
        Arc::new(NoteRead(store.clone())),
        Arc::new(Now(store)),
    ]
}

#[cfg(test)]
mod tests {
    use super::plain_text;

    #[test]
    fn html_to_plain_text() {
        assert_eq!(
            plain_text("<html><style>p{}</style><p>Hello <b>you</b></p><script>x()</script> there"),
            "Hello you there"
        );
    }
}
