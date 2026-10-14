//! The one storage seam: synchronous SQL with an atomic block.
//!
//! A Durable Object's SQLite answers `exec` synchronously and offers
//! `transactionSync`; the host tests implement the same trait over rusqlite,
//! so the statements the Worker runs are the statements the tests run.

use anyhow::{anyhow, Result};
use goose_provider_types::maybe_send::{MaybeSend, MaybeSync};

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Null,
    Int(i64),
    Real(f64),
    Text(String),
}

pub type Row = Vec<Val>;

impl Val {
    pub fn int(&self) -> Result<i64> {
        match self {
            Val::Int(v) => Ok(*v),
            // a Durable Object answers every number as a JavaScript double
            Val::Real(v) if v.fract() == 0.0 && v.abs() < 9.0e15 => Ok(*v as i64),
            other => Err(anyhow!("expected an integer, got {other:?}")),
        }
    }

    pub fn opt_int(&self) -> Result<Option<i64>> {
        match self {
            Val::Null => Ok(None),
            other => other.int().map(Some),
        }
    }

    pub fn text(&self) -> Result<&str> {
        match self {
            Val::Text(v) => Ok(v),
            other => Err(anyhow!("expected text, got {other:?}")),
        }
    }

    pub fn opt_text(&self) -> Result<Option<&str>> {
        match self {
            Val::Null => Ok(None),
            other => other.text().map(Some),
        }
    }
}

impl From<i64> for Val {
    fn from(v: i64) -> Self {
        Val::Int(v)
    }
}

impl From<&str> for Val {
    fn from(v: &str) -> Self {
        Val::Text(v.to_owned())
    }
}

impl From<String> for Val {
    fn from(v: String) -> Self {
        Val::Text(v)
    }
}

impl<T: Into<Val>> From<Option<T>> for Val {
    fn from(v: Option<T>) -> Self {
        v.map_or(Val::Null, Into::into)
    }
}

pub trait Sql: MaybeSend + MaybeSync {
    /// Runs one statement and answers its rows (none for a write without
    /// `RETURNING`).
    fn query(&self, sql: &str, params: &[Val]) -> Result<Vec<Row>>;

    /// Runs `body` as one transaction: every statement it runs commits
    /// together, or, when it answers `Err`, none does.
    fn atomically(&self, body: &mut dyn FnMut() -> Result<()>) -> Result<()>;
}

/// The single row a statement must answer.
pub fn one(rows: Vec<Row>) -> Result<Row> {
    let mut rows = rows.into_iter();
    match (rows.next(), rows.next()) {
        (Some(row), None) => Ok(row),
        (None, _) => Err(anyhow!("expected one row, got none")),
        (Some(_), Some(_)) => Err(anyhow!("expected one row, got several")),
    }
}

/// Whether a statement writes: what fault injection counts.
pub fn is_write(sql: &str) -> bool {
    let head = sql.trim_start().get(..6).unwrap_or("").to_ascii_uppercase();
    matches!(head.as_str(), "INSERT" | "UPDATE" | "DELETE" | "CREATE")
}
