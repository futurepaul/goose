//! A scripted model, so everything runs with no account and no model: it
//! reads goose's OpenAI-shaped request and answers in OpenAI's shape.
//!
//! Its script is in the messages. A user message may hold directives,
//! `[[tool_name {json args}]]`; the model calls them one per answer, in
//! order, across every user message since its last plain answer (so a steer
//! that holds a directive adds a call). When none is left it answers in
//! words, quoting each user message it read since its last plain answer and
//! each tool result: what reached it is visible in what it says.

use serde_json::{json, Map, Value};

fn text_of(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// The directives in `text`, in order: `[[name {json}]]` or `[[name]]`.
pub fn directives(text: &str) -> Vec<(String, Map<String, Value>)> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("[[") {
        let after = &rest[start + 2..];
        let Some(end) = after.find("]]") else { break };
        let inner = after[..end].trim();
        let (name, args) = inner.split_once(char::is_whitespace).unwrap_or((inner, ""));
        let args = if args.trim().is_empty() {
            Some(Map::new())
        } else {
            serde_json::from_str::<Map<String, Value>>(args.trim()).ok()
        };
        if let Some(args) = args {
            if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                found.push((name.to_owned(), args));
            }
        }
        rest = &after[end + 2..];
    }
    found
}

/// The model's answer to `request`. Deterministic: asked twice (a call
/// repeated after a crash), it answers the same.
pub fn answer(request: &Value) -> Value {
    let messages = request["messages"].as_array().cloned().unwrap_or_default();
    let offered: Vec<&str> = request["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect();
    // The window: everything after the model's last plain answer.
    let start = messages
        .iter()
        .rposition(|m| m["role"] == "assistant" && m["tool_calls"].as_array().is_none_or(|c| c.is_empty()))
        .map_or(0, |i| i + 1);
    let window = &messages[start..];
    let told: Vec<String> = window
        .iter()
        .filter(|m| m["role"] == "user")
        .map(|m| text_of(&m["content"]))
        .collect();
    let wanted: Vec<_> = told
        .iter()
        .flat_map(|text| directives(text))
        .filter(|(name, _)| offered.contains(&name.as_str()))
        .collect();
    let made = window
        .iter()
        .filter(|m| m["role"] == "assistant")
        .map(|m| m["tool_calls"].as_array().map_or(0, Vec::len))
        .sum::<usize>();
    let all_calls = messages
        .iter()
        .map(|m| m["tool_calls"].as_array().map_or(0, Vec::len))
        .sum::<usize>();
    let input_tokens = serde_json::to_string(&messages).map_or(0, |s| s.len() / 4) as i64;

    let message = if let Some((name, args)) = wanted.get(made) {
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": format!("call_{}", all_calls + 1),
                "type": "function",
                "function": {"name": name, "arguments": Value::Object(args.clone()).to_string()},
            }],
        })
    } else {
        let results: Vec<String> = window
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| format!("«{}»", text_of(&m["content"])))
            .collect();
        let read: Vec<String> = told.iter().map(|t| format!("«{t}»")).collect();
        let mut text = format!("I read: {}.", read.join(", "));
        if !results.is_empty() {
            text.push_str(&format!(" Tool results: {}.", results.join(", ")));
        }
        json!({"role": "assistant", "content": text})
    };
    let output_tokens = message.to_string().len() as i64 / 4;
    json!({
        "id": "fake",
        "object": "chat.completion",
        "model": "fake",
        "choices": [{"index": 0, "message": message,
            "finish_reason": if message["tool_calls"].is_null() { "stop" } else { "tool_calls" }}],
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens},
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_directives_in_order() {
        let found = directives(r#"first [[wait {"seconds": 2}]] then [[now]] and [[bad {]] [[note_read {"key":"a"}]]"#);
        let names: Vec<_> = found.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["wait", "now", "note_read"]);
        assert_eq!(found[0].1["seconds"], 2);
    }

    #[test]
    fn calls_then_answers_with_what_it_read() {
        let tools = json!([{"type": "function", "function": {"name": "wait"}}]);
        let first = answer(&json!({"messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "go [[wait {\"seconds\": 1}]]"}], "tools": tools}));
        let call = &first["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(call["function"]["name"], "wait");
        let second = answer(&json!({"messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "go [[wait {\"seconds\": 1}]]"},
            first["choices"][0]["message"].clone(),
            {"role": "tool", "tool_call_id": call["id"], "content": "waited"},
            {"role": "user", "content": "steer"}], "tools": tools}));
        let text = second["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(text.contains("«steer»") && text.contains("«waited»"), "{text}");
    }
}
