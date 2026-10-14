//! What workers-rs 0.8.5 does not wrap: `transactionSync`, `abort`, the AI
//! binding with plain JSON objects, and the Durable Object's SQL as `Sql`.

use std::cell::RefCell;
use std::rc::Rc;

use anyhow::{anyhow, Result};
use js_sys::{Function, Promise, Reflect, JSON};
use serde_json::Value;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use worker::{SqlStorage, SqlStorageValue};

use crate::glue::sql::{Row, Sql, Val};

fn message(e: &JsValue) -> String {
    e.dyn_ref::<js_sys::Error>()
        .map(|e| String::from(e.message()))
        .or_else(|| e.as_string())
        .unwrap_or_else(|| format!("{e:?}"))
}

fn get(obj: &JsValue, key: &str) -> Result<JsValue> {
    Reflect::get(obj, &key.into()).map_err(|e| anyhow!("{key}: {}", message(&e)))
}

fn method(obj: &JsValue, name: &str) -> Result<Function> {
    get(obj, name)?
        .dyn_into::<Function>()
        .map_err(|_| anyhow!("{name} is not a function"))
}

/// A Durable Object's SQLite as `Sql`: `exec` answers synchronously, and
/// `atomically` is `storage.transactionSync`, which commits when its
/// callback returns and rolls back when it throws.
pub struct DoSql {
    sql: SqlStorage,
    storage: JsValue,
}

impl DoSql {
    pub fn new(state: &JsValue, sql: SqlStorage) -> Result<Self> {
        Ok(Self { sql, storage: get(state, "storage")? })
    }
}

fn to_sql(v: &Val) -> SqlStorageValue {
    match v {
        Val::Null => SqlStorageValue::Null,
        Val::Int(v) => SqlStorageValue::Integer(*v),
        Val::Real(v) => SqlStorageValue::Float(*v),
        Val::Text(v) => SqlStorageValue::String(v.clone()),
    }
}

fn from_sql(v: SqlStorageValue) -> Result<Val> {
    Ok(match v {
        SqlStorageValue::Null => Val::Null,
        SqlStorageValue::Boolean(b) => Val::Int(b as i64),
        SqlStorageValue::Integer(v) => Val::Int(v),
        SqlStorageValue::Float(v) => Val::Real(v),
        SqlStorageValue::String(v) => Val::Text(v),
        SqlStorageValue::Blob(_) => return Err(anyhow!("no blobs here")),
    })
}

impl Sql for DoSql {
    fn query(&self, sql: &str, params: &[Val]) -> Result<Vec<Row>> {
        let cursor = self
            .sql
            .exec(sql, params.iter().map(to_sql).collect::<Vec<_>>())
            .map_err(|e| anyhow!("{sql}: {e}"))?;
        cursor
            .raw()
            .map(|row| {
                row.map_err(|e| anyhow!("{e}"))?
                    .into_iter()
                    .map(from_sql)
                    .collect::<Result<Row>>()
            })
            .collect()
    }

    fn atomically(&self, body: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        // The callback is 'static for wasm-bindgen; `body` is not, so it is
        // reached through a raw pointer that lives only for this call:
        // `transactionSync` runs its callback before it returns.
        let body: *mut (dyn FnMut() -> Result<()> + '_) = body;
        let body: *mut (dyn FnMut() -> Result<()> + 'static) = unsafe { std::mem::transmute(body) };
        let failed: Rc<RefCell<Option<anyhow::Error>>> = Rc::default();
        let out = failed.clone();
        let callback = Closure::once(move || -> Result<JsValue, JsValue> {
            // SAFETY: called synchronously inside `transactionSync`, while
            // `atomically`'s caller still holds `body`.
            match unsafe { (*body)() } {
                Ok(()) => Ok(JsValue::UNDEFINED),
                Err(error) => {
                    *out.borrow_mut() = Some(error);
                    // thrown, so the runtime rolls the transaction back
                    Err(js_sys::Error::new("rolled back").into())
                }
            }
        });
        let ran = method(&self.storage, "transactionSync")?.call1(&self.storage, callback.as_ref());
        let failed = failed.borrow_mut().take();
        match (ran, failed) {
            (Ok(_), None) => Ok(()),
            (Err(_), Some(error)) => Err(error),
            (Err(e), None) => Err(anyhow!("transactionSync: {}", message(&e))),
            (Ok(_), Some(_)) => unreachable!("transactionSync returned past a callback that threw"),
        }
    }
}

/// `ctx.abort(reason)`: the runtime resets the Durable Object at once (its
/// memory is gone, its storage is not), and an alarm it interrupted runs
/// again. Called from a timer, outside any Rust frame that is running.
pub fn abort_soon(state: &JsValue, reason: &str) -> Result<()> {
    let abort = method(state, "abort")?;
    let state = state.clone();
    let reason = JsValue::from_str(reason);
    let fire = Closure::once_into_js(move || {
        let _ = abort.call1(&state, &reason);
    });
    let global = js_sys::global();
    method(&global, "setTimeout")?
        .call2(&global, &fire, &JsValue::from(0))
        .map_err(|e| anyhow!("setTimeout: {}", message(&e)))?;
    Ok(())
}

/// A promise that never settles: what a killed process waits on.
pub async fn forever() {
    let _ = JsFuture::from(Promise::new(&mut |_, _| {})).await;
}

/// `env.AI.run(model, input)` with `input` and the answer as plain JSON.
pub async fn ai_run(env: &JsValue, model: &str, input: &Value) -> Result<Value> {
    let ai = get(env, "AI")?;
    if ai.is_undefined() {
        return Err(anyhow!("this Worker has no AI binding"));
    }
    let input = JSON::parse(&input.to_string()).map_err(|e| anyhow!("{}", message(&e)))?;
    let promise = method(&ai, "run")?
        .call2(&ai, &model.into(), &input)
        .map_err(|e| anyhow!("AI.run: {}", message(&e)))?;
    let out = JsFuture::from(Promise::resolve(&promise))
        .await
        .map_err(|e| anyhow!("AI.run: {}", message(&e)))?;
    let text = JSON::stringify(&out).map_err(|e| anyhow!("{}", message(&e)))?;
    Ok(serde_json::from_str(&String::from(text))?)
}

/// `storage.sync()`: resolves once every write so far is durable.
pub async fn sync(storage: &JsValue) -> Result<()> {
    let promise = method(storage, "sync")?
        .call0(storage)
        .map_err(|e| anyhow!("sync: {}", message(&e)))?;
    JsFuture::from(Promise::resolve(&promise))
        .await
        .map_err(|e| anyhow!("sync: {}", message(&e)))?;
    Ok(())
}
