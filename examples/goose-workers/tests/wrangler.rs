//! The Worker under `wrangler dev` (workerd), with the scripted model: the
//! passphrase, steering during a tool call and during a model call, Stop
//! with a steer pending, the crash button with a steer pending, the live
//! view over the WebSocket, and a kill right after each write of a turn,
//! resumed by the alarm's retry.
//!
//! It starts its own `wrangler dev` (fresh state, its own port) on the Node
//! named by `NODE`, with the wrangler `npm ci` installed here:
//!
//!     NODE=/path/to/node-v24.21.0/bin/node cargo test --test wrangler -- --ignored --nocapture

use std::collections::{BTreeMap, HashMap};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const PASSPHRASE: &str = "e2e passphrase, local only";
const MODEL_DELAY_MS: u64 = 1200;

struct Dev {
    child: Child,
    base: String,
    cookie: String,
    http: reqwest::Client,
    scratch: PathBuf,
}

impl Drop for Dev {
    fn drop(&mut self) {
        // wrangler and its workerd are one process group
        let _ = Command::new("kill").args(["-TERM", &format!("-{}", self.child.id())]).status();
        let _ = self.child.wait();
        // the state and wrangler's log stay when a check failed
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.scratch);
        }
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

async fn start() -> Dev {
    let node = std::env::var("NODE").expect("NODE names a node binary (v24.21.0)");
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let scratch = std::env::temp_dir().join(format!("goose-workers-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let port = free_port();
    let log = std::fs::File::create(scratch.join("wrangler.log")).unwrap();
    eprintln!("wrangler dev on :{port}, log {}", scratch.join("wrangler.log").display());
    let child = Command::new(&node)
        .current_dir(&here)
        .arg("node_modules/wrangler/bin/wrangler.js")
        .args(["dev", "-c", "wrangler.local.jsonc", "--ip", "127.0.0.1", "--port", &port.to_string()])
        .arg("--persist-to")
        .arg(scratch.join("state"))
        .args(["--var", &format!("PASSPHRASE:{PASSPHRASE}")])
        .args(["--var", &format!("FAKE_MODEL_DELAY_MS:{MODEL_DELAY_MS}")])
        .args(["--var", "DAILY_MODEL_CALLS:100000"])
        .env("PATH", format!("{}:{}", PathBuf::from(&node).parent().unwrap().display(), std::env::var("PATH").unwrap()))
        .env("XDG_CONFIG_HOME", scratch.join("config"))
        .env("WRANGLER_SEND_METRICS", "false")
        .env_remove("CLOUDFLARE_API_TOKEN")
        .stdin(Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log)
        .process_group(0)
        .spawn()
        .expect("wrangler starts");
    let base = format!("http://127.0.0.1:{port}");
    let http = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).build().unwrap();
    let deadline = Instant::now() + Duration::from_secs(180);
    while http.get(&base).send().await.is_err() {
        assert!(Instant::now() < deadline, "wrangler dev did not come up");
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    Dev { child, base, cookie: String::new(), http, scratch }
}

impl Dev {
    async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let response = self
            .http
            .post(format!("{}{path}", self.base))
            .header("cookie", &self.cookie)
            .json(&body)
            .send()
            .await
            .unwrap();
        let status = response.status().as_u16();
        (status, response.json().await.unwrap_or(Value::Null))
    }

    async fn state(&self, conversation: &str) -> Value {
        for _ in 0..50 {
            if let Ok(response) = self
                .http
                .get(format!("{}/c/{conversation}/state", self.base))
                .header("cookie", &self.cookie)
                .send()
                .await
            {
                if response.status() == 200 {
                    return response.json().await.unwrap();
                }
            }
            // a Durable Object that was just reset answers again shortly
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        panic!("{conversation} did not answer");
    }

    async fn wait_for(&self, conversation: &str, what: &str, limit: Duration, done: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + limit;
        loop {
            let state = self.state(conversation).await;
            if done(&state) {
                return state;
            }
            assert!(Instant::now() < deadline, "{conversation}: waited {limit:?} for {what}: {state:#}");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    async fn chat(&self, conversation: &str, text: &str) -> i64 {
        let (status, body) = self.post(&format!("/c/{conversation}/chat"), json!({"text": text})).await;
        assert_eq!(status, 200, "{body}");
        body["turn"].as_i64().unwrap()
    }

    async fn steer(&self, conversation: &str, text: &str) -> Value {
        let (status, body) = self.post(&format!("/c/{conversation}/steer"), json!({"text": text})).await;
        assert_eq!(status, 200, "{body}");
        body
    }

    async fn settled(&self, conversation: &str, limit: Duration) -> Value {
        self.wait_for(conversation, "the turn to end with nothing queued", limit, |s| {
            s["turn"]["status"] != "running" && s["steers"].as_array().unwrap().iter().all(|q| !q["consumed_seq"].is_null())
        })
        .await
    }
}

fn texts(state: &Value) -> Vec<String> {
    state["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row["message"]["content"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|c| c["text"].as_str())
                .collect::<Vec<_>>()
                .join("")
        })
        .collect()
}

/// Each tool request's results, by call id, in the conversation's order.
fn tool_results(state: &Value) -> Vec<(String, String)> {
    state["messages"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row["message"]["content"].as_array().unwrap().clone())
        .filter(|c| c["type"] == "toolResponse")
        .map(|c| {
            let text = c["toolResult"]["value"]["content"]
                .as_array()
                .map(|parts| parts.iter().filter_map(|p| p["text"].as_str()).collect::<String>())
                .unwrap_or_else(|| c["toolResult"].to_string());
            (c["id"].as_str().unwrap().to_owned(), text)
        })
        .collect()
}

fn tool_requests(state: &Value) -> Vec<(String, String)> {
    state["messages"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row["message"]["content"].as_array().unwrap().clone())
        .filter(|c| c["type"] == "toolRequest")
        .map(|c| (c["id"].as_str().unwrap().to_owned(), c["toolCall"]["value"]["name"].as_str().unwrap_or("").to_owned()))
        .collect()
}

/// What every settled conversation must satisfy.
fn check_consistent(name: &str, state: &Value) {
    let mut asked: Vec<String> = tool_requests(state).into_iter().map(|(id, _)| id).collect();
    let mut answered: Vec<String> = tool_results(state).into_iter().map(|(id, _)| id).collect();
    asked.sort();
    answered.sort();
    assert_eq!(asked, answered, "{name}: each tool request has exactly one answer");
    let seqs: Vec<i64> = state["messages"].as_array().unwrap().iter().map(|m| m["seq"].as_i64().unwrap()).collect();
    assert_eq!(seqs, (1..=seqs.len() as i64).collect::<Vec<_>>(), "{name}: numbered without gaps");
    let mut delivered: HashMap<String, usize> = HashMap::new();
    for row in state["messages"].as_array().unwrap() {
        if let Some(id) = row["message"]["metadata"]["operations"]["steer"]["queue_id"].as_str() {
            *delivered.entry(id.to_owned()).or_default() += 1;
        }
    }
    for steer in state["steers"].as_array().unwrap() {
        let id = format!("q{}", steer["id"]);
        match steer["consumed_seq"].as_i64() {
            Some(seq) => {
                assert_eq!(delivered.get(&id), Some(&1), "{name}: steer {id} delivered once");
                let row = &state["messages"][(seq - 1) as usize];
                assert_eq!(row["message"]["metadata"]["operations"]["steer"]["queue_id"], json!(id), "{name}");
            }
            None => assert_eq!(delivered.get(&id), None, "{name}: steer {id} queued and delivered"),
        }
    }
    for call in state["tool_calls"].as_array().unwrap() {
        assert!(call["finished_ms"].is_i64(), "{name}: tool call {} never finished", call["key"]);
    }
}

async fn pages_and_passphrase(dev: &mut Dev) {
    let page = dev.http.get(&dev.base).send().await.unwrap().text().await.unwrap();
    assert!(page.contains("name=\"passphrase\""), "the login page");
    let wrong = dev.http.post(format!("{}/login", dev.base)).form(&[("passphrase", "nope")]).send().await.unwrap();
    assert_eq!(wrong.status(), 401);
    for path in ["/info", "/c/x/state"] {
        let status = dev.http.get(format!("{}{path}", dev.base)).send().await.unwrap().status();
        assert_eq!(status, 401, "{path} without the cookie");
    }
    let right = dev.http.post(format!("{}/login", dev.base)).form(&[("passphrase", PASSPHRASE)]).send().await.unwrap();
    assert_eq!(right.status(), 303);
    let cookie = right.headers()["set-cookie"].to_str().unwrap().to_owned();
    for flag in ["HttpOnly", "Secure", "SameSite=Strict"] {
        assert!(cookie.contains(flag), "{cookie}");
    }
    dev.cookie = cookie.split(';').next().unwrap().to_owned();
    let page = dev.http.get(&dev.base).header("cookie", &dev.cookie).send().await.unwrap().text().await.unwrap();
    assert!(page.contains("Crash next tool"), "the app's page");
    let info: Value = dev.http.get(format!("{}/info", dev.base)).header("cookie", &dev.cookie).send().await.unwrap().json().await.unwrap();
    assert_eq!(info["model"], "fake (scripted)");
    let (status, _) = dev.post("/c/Bad_Name/chat", json!({"text": "x"})).await;
    assert_eq!(status, 400);
    let (status, _) = dev.post("/c/x/kill-after", json!({"n": 0})).await;
    assert_ne!(status, 200, "kill-after takes a positive count");
    eprintln!("ok: pages and passphrase");
}

async fn steer_during_a_tool_call(dev: &Dev) {
    let c = "tool-steer";
    dev.chat(c, r#"[[wait {"seconds": 3}]]"#).await;
    dev.wait_for(c, "the wait to start", Duration::from_secs(10), |s| {
        s["tool_calls"].as_array().unwrap().iter().any(|t| t["name"] == "wait" && t["finished_ms"].is_null())
    })
    .await;
    dev.steer(c, "go left").await;
    let state = dev.settled(c, Duration::from_secs(20)).await;
    check_consistent(c, &state);
    let texts = texts(&state);
    assert_eq!(texts.len(), 5, "{texts:#?}");
    assert_eq!(texts[3], "go left");
    assert!(texts[4].contains("«go left»"), "{}", texts[4]);
    assert_eq!(state["steers"][0]["consumed_seq"], 4, "right after the tool result (#3)");
    assert_eq!(state["turn"]["id"], 1);
    eprintln!("ok: a steer during a tool call reached the next model call");
}

async fn steer_during_a_model_call(dev: &Dev) {
    let c = "model-steer";
    dev.chat(c, "hello").await;
    dev.wait_for(c, "the model call to start", Duration::from_secs(10), |s| {
        s["model_calls"].as_array().unwrap().first().is_some_and(|m| m["finished_ms"].is_null())
    })
    .await;
    dev.steer(c, "and another thing").await;
    let state = dev.settled(c, Duration::from_secs(20)).await;
    check_consistent(c, &state);
    assert_eq!(
        texts(&state),
        ["hello", "I read: «hello».", "and another thing", "I read: «and another thing»."]
    );
    assert_eq!(state["turn"]["id"], 1, "one turn");
    eprintln!("ok: a steer during a model call was answered in the same turn");
}

async fn stop_with_a_steer_pending(dev: &Dev) {
    let c = "stop-steer";
    dev.chat(c, r#"[[wait {"seconds": 15}]]"#).await;
    dev.wait_for(c, "the wait to start", Duration::from_secs(10), |s| {
        s["tool_calls"].as_array().unwrap().iter().any(|t| t["name"] == "wait" && t["finished_ms"].is_null())
    })
    .await;
    dev.steer(c, "never mind").await;
    let sent = Instant::now();
    let (status, body) = dev.post(&format!("/c/{c}/stop"), json!({})).await;
    assert_eq!((status, &body["stopped"]), (200, &json!(1)));
    let state = dev.wait_for(c, "the stop", Duration::from_secs(5), |s| s["turn"]["status"] == "stopped").await;
    eprintln!("  stopped within {:?} of the request", sent.elapsed());
    check_consistent(c, &state);
    assert_eq!(tool_results(&state)[0].1, "Tool call was interrupted before completing");
    assert!(state["steers"][0]["consumed_seq"].is_null(), "the steer waits for the next turn");
    assert_eq!(state["model_calls"].as_array().unwrap().len(), 1, "no model call after the Stop");

    assert_eq!(dev.chat(c, "next").await, 2);
    let state = dev.settled(c, Duration::from_secs(20)).await;
    check_consistent(c, &state);
    let texts = texts(&state);
    assert_eq!(texts[3..5], ["never mind", "next"], "the waiting steer opens the next turn");
    assert_eq!(state["steers"][0]["consumed_turn"], 2);
    eprintln!("ok: Stop left the pending steer queued; it opened the next turn");
}

async fn crash_with_a_steer_pending(dev: &Dev) {
    let c = "crash-steer";
    let (status, _) = dev.post(&format!("/c/{c}/crash"), json!({})).await;
    assert_eq!(status, 200);
    dev.chat(c, r#"[[wait {"seconds": 2}]]"#).await;
    dev.wait_for(c, "the first model call", Duration::from_secs(10), |s| {
        s["model_calls"].as_array().unwrap().first().is_some_and(|m| m["finished_ms"].is_null())
    })
    .await;
    dev.steer(c, "left, please").await;
    let state = dev.settled(c, Duration::from_secs(40)).await;
    check_consistent(c, &state);
    assert_eq!(state["turn"]["attempts"], 2, "a second process resumed it");
    assert_eq!(state["crash_armed"], false);
    let wait = &state["tool_calls"][0];
    assert_eq!((wait["name"].as_str(), wait["outcome"].as_str()), (Some("wait"), Some("interrupted")));
    assert!(tool_results(&state)[0].1.contains("It was not run again"));
    let texts = texts(&state);
    assert_eq!(texts.iter().filter(|t| *t == "left, please").count(), 1, "{texts:#?}");
    assert!(texts.last().unwrap().contains("«left, please»"));
    eprintln!("ok: the crash button killed the process mid-tool; the alarm's retry resumed the turn, delivered the steer once");
}

async fn live_view(dev: &Dev) {
    let c = "live";
    let mut request = tokio_tungstenite::tungstenite::client::IntoClientRequest::into_client_request(
        format!("{}/c/{c}/ws", dev.base.replace("http://", "ws://")),
    )
    .unwrap();
    request.headers_mut().insert("cookie", dev.cookie.parse().unwrap());
    let (mut socket, _) = tokio_tungstenite::connect_async(request).await.unwrap();
    let first: Value = serde_json::from_str(&socket.next().await.unwrap().unwrap().into_text().unwrap()).unwrap();
    assert_eq!(first["type"], "snapshot");

    dev.chat(c, r#"[[wait {"seconds": 3}]]"#).await;
    let mut seen = Vec::new();
    let mut steered = false;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let message = tokio::time::timeout(Duration::from_secs(10), socket.next()).await.unwrap().unwrap().unwrap();
        let delta: Value = serde_json::from_str(&message.into_text().unwrap()).unwrap();
        assert_eq!(delta["type"], "delta");
        let waiting = delta["tool_calls"].as_array().unwrap().iter().any(|t| t["finished_ms"].is_null());
        if waiting && !steered {
            steered = true;
            dev.steer(c, "from the live view").await;
        }
        if let Some(q) = delta["steers"].as_array().unwrap().first() {
            let state = if q["consumed_seq"].is_null() { "queued".to_owned() } else { format!("consumed into #{}", q["consumed_seq"]) };
            if seen.last() != Some(&state) {
                seen.push(state);
            }
        }
        if delta["turn"]["status"] == "done" {
            break;
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(seen, ["queued", "consumed into #4"], "the view saw the steer queued, then consumed");
    socket.send(tokio_tungstenite::tungstenite::Message::Text("snapshot".into())).await.unwrap();
    let last: Value = serde_json::from_str(&socket.next().await.unwrap().unwrap().into_text().unwrap()).unwrap();
    assert_eq!(last["type"], "snapshot");
    assert!(texts(&last).last().unwrap().contains("«from the live view»"));
    eprintln!("ok: the live view saw the steer go from queued to consumed into #4");
}

/// Counts every request a tool makes to the outside world, by path.
async fn counting_server() -> (u16, Arc<Mutex<BTreeMap<String, usize>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let hits: Arc<Mutex<BTreeMap<String, usize>>> = Arc::default();
    let counted = hits.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else { return };
            let counted = counted.clone();
            tokio::spawn(async move {
                let mut buffer = vec![0u8; 4096];
                let mut read = 0;
                while !buffer[..read].windows(4).any(|w| w == b"\r\n\r\n") {
                    match socket.read(&mut buffer[read..]).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => read += n,
                    }
                }
                let head = String::from_utf8_lossy(&buffer[..read]);
                let path = head.split_whitespace().nth(1).unwrap_or("/").to_owned();
                let n = {
                    let mut counted = counted.lock().unwrap();
                    let n = counted.entry(path).or_default();
                    *n += 1;
                    *n
                };
                let body = format!("hit {n}");
                let _ = socket
                    .write_all(format!("HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).as_bytes())
                    .await;
            });
        }
    });
    (port, hits)
}

/// One run of the sweep: the turn's process dies right after its `k`th
/// write; steers arrive from outside whenever they arrive.
async fn killed_run(dev: &Dev, k: usize, port: u16, hits: &Arc<Mutex<BTreeMap<String, usize>>>) -> bool {
    let c = format!("kill-{k}");
    let (status, _) = dev.post(&format!("/c/{c}/kill-after"), json!({"n": k})).await;
    assert_eq!(status, 200);
    let kickoff = format!(
        r#"start [[fetch_text {{"url": "http://127.0.0.1:{port}/hit/{c}"}}]] [[wait {{"seconds": 1}}]] [[note_write {{"key": "k", "value": "v"}}]]"#
    );
    dev.chat(&c, &kickoff).await;
    for (after, text) in [(600, "steer one [[now]]"), (2600, "steer two")] {
        tokio::time::sleep(Duration::from_millis(after)).await;
        // A steer sent while the object is being reset may fail; the
        // person sends it again only if it did not land.
        for _ in 0..20 {
            let (status, _) = dev.post(&format!("/c/{c}/steer"), json!({"text": text})).await;
            if status == 200 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
            let state = dev.state(&c).await;
            if state["steers"].as_array().unwrap().iter().any(|q| q["text"] == text) {
                break;
            }
        }
    }
    let state = dev.settled(&c, Duration::from_secs(90)).await;
    check_consistent(&c, &state);
    let texts = texts(&state);
    for steer in ["steer one", "steer two"] {
        let n = texts.iter().filter(|t| t.starts_with(steer)).count();
        assert_eq!(n, 1, "{c}: {steer} appears {n} times: {texts:#?}");
    }
    let fetched = hits.lock().unwrap().get(&format!("/hit/{c}")).copied().unwrap_or(0);
    assert!(fetched <= 1, "{c}: fetch_text reached the outside world {fetched} times");
    let requests = tool_requests(&state);
    let results: HashMap<String, String> = tool_results(&state).into_iter().collect();
    for (id, name) in &requests {
        let result = &results[id];
        if name == "fetch_text" {
            assert_eq!(result.contains("hit 1"), fetched == 1 && !result.contains("not run again"), "{c}: {result}");
        }
        if name == "note_write" {
            let noted = state["notes"].as_array().unwrap().iter().any(|n| n["key"] == "k");
            assert_eq!(noted, result == "Noted k.", "{c}: the note and its result agree: {result}");
        }
    }
    // The counter lives in the object's memory: gone means the object was
    // reset, which only the kill does here.
    let faults: Value = dev
        .http
        .get(format!("{}/c/{c}/kill-after", dev.base))
        .header("cookie", &dev.cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    // (A kill inside the first transaction rolls back the attempt it was
    // counting, so the turn's attempts need not show it.)
    faults["armed"] == false || faults["fired"] == true
}

async fn kill_after_each_write(dev: &Dev) {
    let (port, hits) = counting_server().await;
    let batch = 12;
    let mut k = 1;
    let mut killed_total = 0;
    loop {
        let runs = (k..k + batch).map(|k| killed_run(dev, k, port, &hits));
        let killed: Vec<bool> = futures::future::join_all(runs).await;
        killed_total += killed.iter().filter(|k| **k).count();
        eprintln!("  kill points {k}..{}: {} killed and resumed", k + batch - 1, killed.iter().filter(|k| **k).count());
        if killed.iter().all(|k| !k) {
            break;
        }
        k += batch;
        assert!(k < 400, "a turn writes fewer than 400 times");
    }
    eprintln!("ok: killed after each of the first {killed_total} writes of a turn, each resumed by the alarm's retry: no steer lost or duplicated, no tool run twice");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "starts wrangler dev: NODE=… cargo test --test wrangler -- --ignored"]
async fn under_wrangler_dev() {
    let mut dev = start().await;
    pages_and_passphrase(&mut dev).await;
    steer_during_a_tool_call(&dev).await;
    steer_during_a_model_call(&dev).await;
    stop_with_a_steer_pending(&dev).await;
    crash_with_a_steer_pending(&dev).await;
    live_view(&dev).await;
    kill_after_each_write(&dev).await;
}
