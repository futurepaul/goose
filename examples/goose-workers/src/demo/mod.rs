//! The demo's own pieces: the scripted model, the toy tools, the prompt.

pub mod fake;
pub mod toys;

/// Workers AI's GLM-5.3 Flash: a cheap tool-calling model.
pub const MODEL: &str = "@cf/zai-org/glm-5.3-flash";

pub const SYSTEM_PROMPT: &str = "You are a small agent in a demo of goose's agent loop running \
inside a Cloudflare Durable Object. Your tools: wait (hold the turn open some seconds), \
fetch_text (read a web page), note_write and note_read (notes kept in this conversation), and \
now (the time). The person may send you new messages while you work: they arrive as user \
messages between a tool result and your next step. Read them and follow the latest. Keep \
answers short.";
