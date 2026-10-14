//! The day's model calls, across every conversation: one Durable Object.
//! Each call takes one before it is made; when the day's are spent, a call
//! is refused plainly (and a new turn is refused before it starts).

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use wasm_bindgen::{JsCast, JsValue};
use worker::*;

use super::js::DoSql;
use crate::glue::sql::{one, Sql};

pub const DEFAULT_DAILY_MODEL_CALLS: i64 = 300;

#[derive(Serialize, Deserialize)]
pub struct Taken {
    pub ok: bool,
    pub used: i64,
    pub cap: i64,
    pub day: String,
}

impl Taken {
    pub fn refusal(&self) -> String {
        format!(
            "this demo's {} model calls for {} (UTC) are spent; they come back at midnight UTC",
            self.cap, self.day
        )
    }
}

fn stub(env: &Env) -> Result<Stub> {
    env.durable_object("BUDGET")?.get_by_name("global")
}

async fn ask(env: &Env, what: &str) -> anyhow::Result<Taken> {
    let asked = async {
        let mut init = RequestInit::new();
        init.with_method(Method::Post);
        let request = Request::new_with_init(&format!("https://budget/{what}"), &init)?;
        let mut response = stub(env)?.fetch_with_request(request).await?;
        response.json::<Taken>().await
    };
    asked.await.map_err(|e: Error| anyhow::anyhow!("{e}"))
}

pub async fn take(env: &Env) -> anyhow::Result<Taken> {
    ask(env, "take").await
}

pub async fn peek(env: &Env) -> anyhow::Result<Taken> {
    ask(env, "peek").await
}

#[durable_object(fetch)]
pub struct Budget {
    sql: Arc<DoSql>,
    env: Env,
}

fn today() -> String {
    let date = js_sys::Date::new_0();
    format!("{:04}-{:02}-{:02}", date.get_utc_full_year(), date.get_utc_month() + 1, date.get_utc_date())
}

impl DurableObject for Budget {
    fn new(state: State, env: Env) -> Self {
        let js: JsValue = state._inner().into();
        let state = State::from(js.clone().unchecked_into::<worker::worker_sys::DurableObjectState>());
        let sql = Arc::new(DoSql::new(&js, state.storage().sql()).expect("a Durable Object has storage"));
        Self { sql, env }
    }

    async fn fetch(&self, req: Request) -> Result<Response> {
        let cap = self
            .env
            .var("DAILY_MODEL_CALLS")
            .ok()
            .and_then(|v| v.to_string().parse().ok())
            .unwrap_or(DEFAULT_DAILY_MODEL_CALLS);
        let take = match req.path().as_str() {
            "/take" => true,
            "/peek" => false,
            _ => return Response::error("not found", 404),
        };
        let day = today();
        let mut taken = None;
        let sql = self.sql.as_ref();
        let ran = sql.atomically(&mut || {
            sql.query("CREATE TABLE IF NOT EXISTS days (day TEXT PRIMARY KEY, used INTEGER NOT NULL)", &[])?;
            sql.query("INSERT INTO days (day, used) VALUES (?, 0) ON CONFLICT(day) DO NOTHING", &[day.as_str().into()])?;
            let used = one(sql.query("SELECT used FROM days WHERE day = ?", &[day.as_str().into()])?)?[0].int()?;
            let ok = used < cap;
            let used = if ok && take {
                sql.query("UPDATE days SET used = used + 1 WHERE day = ?", &[day.as_str().into()])?;
                used + 1
            } else {
                used
            };
            taken = Some(Taken { ok, used, cap, day: day.clone() });
            Ok(())
        });
        match (ran, taken) {
            (Ok(()), Some(taken)) => Response::from_json(&taken),
            (Err(error), _) => Response::error(format!("{error:#}"), 500),
            (Ok(()), None) => Response::error("the budget answered nothing", 500),
        }
    }
}
