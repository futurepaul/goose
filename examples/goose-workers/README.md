# goose-workers: goose's agent loop in a Durable Object, with durable steering

goose's agent loop (the GDK: `goose-agent` and `goose-provider-types`),
compiled to WebAssembly and run inside a Cloudflare Durable Object, one
object per conversation. A person can steer a turn while it runs, stop it,
or kill the process running it (the page's crash button). The turn resumes
from what was saved, and no steering message is lost or delivered twice.

It answers a question from [#12890](https://github.com/aaif-goose/goose/issues/12890):
*what happens if the process stops after taking a message from the queue
but before saving it to the conversation?* The answer is in code and tests
below.

Live: <https://goose-steer.finite-dev.workers.dev>, behind a passphrase
(ask Paul). Model: Workers AI's `@cf/zai-org/glm-5.3-flash` through the
`AI` binding. A shared budget allows 300 model calls a day.

## How a turn runs

- `POST /c/<name>/chat` records the turn and its first message, then sets
  the object's alarm. It answers 409 while a turn runs.
- The alarm handler builds goose's `StateMachine` and steps it live: no
  replay, no Workflow. Each step's effects are saved in one SQLite
  transaction as they land. The machine never caches the session: each
  step reads it from storage again.
- While the loop awaits the model or a tool, the object serves other
  requests: steer, stop, and the viewers' WebSockets (hibernation API).
  Durable Objects open the input gate across any await other than storage.
  This was checked under `wrangler dev` (a timer, the fake model's timer)
  and live (an `AI.run` call).
- If the process dies, the alarm runs again (its retry, or a fresh alarm
  set by the next request). A new process builds the machine from the
  stored session and steps on:
  - a model call with no saved answer is made again;
  - a tool call that started but has no recorded result is reported to the
    model as interrupted, and never run again;
  - a tool call that finished but whose result was not saved returns its
    recorded result.
- Bounds per turn: 12 model calls, 16 tool calls. Per conversation:
  256 KiB of stored messages. Per request: 384 KiB. Each message: 2000
  characters. The queue: 20 waiting messages. After 5 processes have
  taken a turn without finishing it, the turn fails.

## Steering semantics

The steer operation (`src/glue/steer.rs`) is goose's `SteerOperation` with
its queue behind a trait, plus one change of contract:

1. **The operation never takes a message from the queue.** Between a tool
   result (or a finished answer) and the next model call, it *reads* the
   waiting messages. It returns them as effects, each with its queue id
   noted on the message (goose's operation notes: `steer.queue_id`).
2. **A message leaves the queue in the write that saves it into the
   conversation.** The store appends the message and marks its queue entry
   consumed at message #n in one `transactionSync`. The callback is
   synchronous, so nothing can run between the two writes. Its commit
   holds both or neither.
3. **On restart,** a message still waiting is delivered by the next
   process, exactly once.
4. **On Stop,** a message not yet consumed stays queued. It opens the next
   turn, whichever request starts it (a chat, or a steer sent when no turn
   runs), ahead of that turn's own message.
5. **At the end of a turn,** if a steer arrived after the last check, the
   turn does not end: the loop goes round and delivers it. If it cannot
   (the model returned an error), the steer opens the next turn.

So, to jbg's question: **no process ever holds a message taken from the
queue.** A process that stops after reading the queue and before the save
leaves the message waiting. A process that stops after the save leaves it
in the conversation and consumed, so it is not delivered again.

A queue that cannot share the save's transaction can still get exactly-once
delivery: goose's in-memory `VecDeque`, or a queue in another store. Remove
the message *after* the save (`SteerQueue::delivered`, called on a later
pass), and never deliver an id already noted in the saved conversation.
Removal is at-least-once and delivery is idempotent, so delivery happens
exactly once. Both kinds of queue are tested with a kill after every write.

The Cloudflare guarantees this relies on (Durable Objects docs):
- `transactionSync(callback)` runs the callback in a transaction, and rolls
  it back if the callback throws. Only synchronous SQL may run in it.
  workers-rs 0.8.5 does not wrap it, so `src/worker/js.rs` binds it.
- Writes with no `await` between them are coalesced into one atomic
  implicit transaction. Here the explicit transaction makes this moot.
- Output gates hold outgoing messages (responses, subrequests) until the
  writes before them are confirmed. A viewer, or the model, never sees a
  saved steer that could still be lost.
- An alarm interrupted by `ctx.abort()`, or whose handler throws, runs
  again (at-least-once, with backoff from 2 s).

goose today differs: when a run ends (Stop included), it discards pending
steers (`discard_pending_steers`, `crates/goose/src/acp/server.rs`). This
demo keeps them for the next turn instead.

### The trait shape, as proposed for the GDK

```rust
pub struct Queued { pub id: String, pub message: Message }

pub trait SteerQueue<S>: MaybeSend + MaybeSync {
    /// The messages waiting, oldest first. Reading must not remove them.
    async fn pending(&self, session: &S) -> Result<Vec<Queued>>;
    /// The saved conversation holds these ids: they may leave the queue.
    /// Called on a later pass, so it must be idempotent. A store that
    /// consumes a message in the write that saves it never sees this.
    async fn delivered(&self, _session: &S, _ids: &[String]) -> Result<()> { Ok(()) }
}

pub struct SteerOperation<S> { /* Arc<dyn SteerQueue<S>> */ }
pub fn queue_id(message: &Message) -> Option<&str>; // the note a store reads
```

goose keeps its hooks and session handling: for example, a thin wrapper
fires `UserPromptSubmit` for each message the operation returns. Its
in-memory queue becomes a `VecDeque` with ids: `pending` clones it, and
`delivered` removes those ids.

## What is goose's, and what is host glue

| goose (unchanged GDK crates)                                        | host glue (`src/glue`, no Workers dependency)                        |
|---------------------------------------------------------------------|----------------------------------------------------------------------|
| `StateMachine`: stepping, applying, cancellation, `finalize`        | `sql`: the storage seam (`query`, `atomically`)                      |
| `InferenceRunner`: the inference step, empty-answer retries         | `store`: the tables, `SessionLoader`/`EffectHandler`, the journals   |
| `ToolOperation`: dispatching tool calls, interrupted answers        | `steer`: the steer operation over the `SteerQueue` trait             |
| the conversation (`Message`, `Conversation`, operation notes)       | `provider`: a `Provider` whose HTTP is a `ChatTransport` trait       |
| the OpenAI request and answer (`formats::openai`)                   | `tools`: host tools behind `ToolProvider`, run at most once          |
| message merging, provider projection, usage                         | `turn`: the machine's assembly, the limits operation, the live loop  |

The provider sends goose's conversation through goose's own format code.
`create_request` builds the request, `response_to_message` and `get_usage`
read the answer. The host only carries the JSON (the `AI` binding, or the
scripted fake). goose owns the conversation: the store holds goose
`Message`s as goose serializes them. The table has a schema version, and a
store written by another version refuses to load.

`src/worker` is Workers-only: the router and passphrase, the conversation
object, the daily budget object, and the page. `src/demo` holds the
scripted model and the toy tools: `wait`, `fetch_text`,
`note_write`/`note_read`, `now`. `note_write`'s note is committed in the
same transaction as its result.

One change to goose's crates was needed to build (commit 490e7febe):
goose-provider-types takes reqwest's `stream` feature only off wasm32.
- On wasm32, that feature brings wasm-streams 0.5, and workers-rs 0.8.4+
  brings wasm-streams 0.6.
- Both export `IntoUnderlyingByteSource` and its siblings, and
  wasm-bindgen 0.2.128 refuses a module that exports a name twice.
- So no embedder on workers-rs can build without this change.
- Its one use, the remote-catalog fetch, reads its body whole on wasm32.

## Findings

- **The crash button uses `ctx.abort()`, not a panic.** Under worker-build
  0.8.5, a Rust panic in an alarm handler reinitializes the wasm. But the
  alarm's promise never settles, because the panic happens inside the
  futures executor's microtask. So the runtime neither retries the alarm
  nor starts another until the alarm's time limit. The turn sat `running`
  for as long as this was watched. `ctx.abort()` resets the object, and
  Cloudflare documents that it runs an interrupted alarm again. Measured:
  the retry came about 2 s later.
- goose merges consecutive user messages into one request message. A
  steer queued after Stop and the next chat reach the model as one
  message.
- GLM-5.3 Flash through the `AI` binding takes goose's OpenAI-shaped
  request as is (`model`, `stream` removed; `reasoning_effort: low` set
  through goose's `request_params`) and answers in OpenAI's shape.
  Live model calls took 1.0 to 6.4 s, median 1.9 s.

## Size

`build/index_bg.wasm` after `wasm-opt -Os`: **2.32 MB raw, 771 KB gzip**.
Before wasm-bindgen and wasm-opt it is 3.77 MB. The deployed Worker
(wasm and JS) uploads 2321 KiB, 788 KiB gzipped. Startup is 9 ms. The
bundled model catalog is off (`default-features = false`).

## Run it locally

You need:
- the toolchain in goose's `rust-toolchain.toml`, with
  `rustup target add wasm32-unknown-unknown`;
- `cargo install worker-build --version 0.8.5 --locked`;
- Node v24.21.0;
- `npm ci` here, which installs wrangler 4.145.0 from `package.json`.

The local config uses the scripted model: no account, no network.

```sh
printf 'PASSPHRASE=pick-one' > .dev.vars
node node_modules/wrangler/bin/wrangler.js dev -c wrangler.local.jsonc
# open http://localhost:8787, sign in, and try: [[wait {"seconds": 8}]] then [[now]]
```

The scripted model calls the `[[tool {args}]]` directives it reads, one
per answer. When none are left, it says which messages and tool results
it read, so it shows what each steer reached.

Tests:

```sh
cargo test        # 11 host tests and 3 unit tests, over rusqlite
NODE=/path/to/node cargo test --test wrangler -- --ignored --nocapture
```

The host tests cover:
- a steer during a tool call;
- a steer during a model call;
- Stop with a steer pending;
- a restart with a steer pending;
- the crash button;
- a model call whose answer was lost;
- a model error with a steer waiting;
- the limits;
- two sweeps that kill the process after every write statement and every
  commit of a turn, then resume (77 and 79 kill points): one with the
  store's queue, one with a queue that cannot share the save.

The wrangler test starts its own `wrangler dev` and runs, against workerd's
SQLite, `transactionSync` and alarm retries:
- the passphrase;
- a steer during a tool call, and during a model call;
- Stop and the crash button, each with a steer pending;
- the live WebSocket view;
- a sweep that kills the turn's process right after each of its writes
  (84) through a local-only hook (`DEBUG_FAULTS`). A local server counts
  each `fetch_text` request, so "never run twice" is observed from outside.

## Deploy

`wrangler.jsonc` deploys `goose-steer` with the `AI` binding, the two
Durable Object classes and `workers_dev`. Set the passphrase as a secret,
read from a file:

```sh
node node_modules/wrangler/bin/wrangler.js deploy -c wrangler.jsonc
node node_modules/wrangler/bin/wrangler.js secret put PASSPHRASE -c wrangler.jsonc < passphrase-file
```

The page asks for the passphrase once and sets an HttpOnly, Secure,
SameSite=Strict cookie derived from it. Every route but the sign-in
checks the cookie.
