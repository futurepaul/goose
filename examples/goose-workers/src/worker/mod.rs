//! The Worker: a page, a passphrase, and one Durable Object per
//! conversation (`/c/<name>/…`).

mod budget;
mod conversation;
mod js;

use serde_json::json;
use sha2::{Digest, Sha256};
use worker::*;

const PAGE: &str = include_str!("page.html");
const LOGIN: &str = include_str!("login.html");
const COOKIE: &str = "gw_session";
/// A month: the passphrase's cookie, until the passphrase changes.
const COOKIE_MAX_AGE: u32 = 30 * 24 * 3600;
const NAME_MAX: usize = 40;

/// The session cookie's value: derived from the passphrase, so changing the
/// secret signs everyone out, and the cookie never holds the secret itself.
fn session_token(passphrase: &str) -> String {
    let digest = Sha256::digest(format!("goose-workers session v1\0{passphrase}"));
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn passphrase(env: &Env) -> Result<String> {
    let secret = env.secret("PASSPHRASE")?.to_string();
    if secret.trim().is_empty() {
        return Err(Error::RustError("PASSPHRASE is empty".into()));
    }
    Ok(secret)
}

fn signed_in(req: &Request, env: &Env) -> Result<bool> {
    let expected = session_token(&passphrase(env)?);
    let cookies = req.headers().get("cookie")?.unwrap_or_default();
    Ok(cookies
        .split(';')
        .filter_map(|c| c.trim().split_once('='))
        .any(|(name, value)| name == COOKIE && same(value, &expected)))
}

fn html(body: &str) -> Result<Response> {
    let headers = Headers::new();
    headers.set("content-type", "text/html; charset=utf-8")?;
    headers.set(
        "content-security-policy",
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; \
         connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
    )?;
    headers.set("referrer-policy", "no-referrer")?;
    headers.set("cache-control", "no-store")?;
    Ok(Response::ok(body)?.with_headers(headers))
}

async fn login(mut req: Request, env: &Env) -> Result<Response> {
    let form = req.form_data().await?;
    let given = match form.get("passphrase") {
        Some(FormEntry::Field(given)) => given,
        _ => String::new(),
    };
    let expected = passphrase(env)?;
    if !same(&session_token(given.trim()), &session_token(&expected)) {
        let page = LOGIN.replace("<!--error-->", "<p class=error>That is not the passphrase.</p>");
        return Ok(html(&page)?.with_status(401));
    }
    let headers = Headers::new();
    headers.set("location", "/")?;
    headers.set(
        "set-cookie",
        &format!(
            "{COOKIE}={}; HttpOnly; Secure; SameSite=Strict; Path=/; Max-Age={COOKIE_MAX_AGE}",
            session_token(&expected)
        ),
    )?;
    Ok(Response::empty()?.with_status(303).with_headers(headers))
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= NAME_MAX
        && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

#[event(fetch)]
async fn fetch(req: Request, env: Env, _ctx: Context) -> Result<Response> {
    let path = req.path();
    match (req.method(), path.as_str()) {
        (Method::Post, "/login") => return login(req, &env).await,
        (Method::Get, "/") => {
            return if signed_in(&req, &env)? { html(PAGE) } else { html(LOGIN) };
        }
        _ => {}
    }
    if !signed_in(&req, &env)? {
        return Ok(Response::from_json(&json!({"error": "sign in first"}))?.with_status(401));
    }
    if path == "/info" {
        let model = match env.var("MODEL").map(|v| v.to_string()).as_deref() {
            Ok("workers-ai") => crate::demo::MODEL,
            _ => "fake (scripted)",
        };
        return match budget::peek(&env).await {
            Ok(taken) => Response::from_json(&json!({"model": model, "budget": taken})),
            Err(error) => Response::error(format!("{error:#}"), 500),
        };
    }
    let mut parts = path.trim_start_matches('/').split('/');
    match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some("c"), Some(name), Some(_action), None) if valid_name(name) => {
            env.durable_object("CONVERSATION")?
                .get_by_name(name)?
                .fetch_with_request(req)
                .await
        }
        (Some("c"), Some(_), _, _) => Response::error(
            format!("a conversation's name is 1 to {NAME_MAX} of a-z, 0-9 and -"),
            400,
        ),
        _ => Response::error("not found", 404),
    }
}
