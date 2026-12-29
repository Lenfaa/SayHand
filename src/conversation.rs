//! One long conversation with the model, over a WebSocket that stays open. Nothing of it is stored at OpenAI (`store: false`):
//! an answer can be gone on from only as long as this connection lives. Several questions can be under way at a time, each on a lane of
//! its own; the newest answer of a lane is the one that can be gone on from.
//!
//! DeepSeek has nothing like that: it remembers nothing, and there is no connection to keep. There every question is a request of its own
//! that brings along everything said before it, which is kept here. For everybody else this looks like a connection that never breaks.
use crate::auth::Auth;
use crate::config::Provider;
use crate::log::Log;
use anyhow::{Context, Result, bail};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use bytes::Bytes;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use std::sync::atomic::Ordering;
use tokio_tungstenite::tungstenite::{self, Message, client::IntoClientRequest};

/// OpenAI answers at most sixteen questions at a time on one connection.
const LANES: usize = 16;
/// OpenAI closes a connection after an hour. A new one is opened a little earlier, when nothing is under way.
const OLD: Duration = Duration::from_secs(55 * 60);
/// After a connection could not be made, the next try comes no sooner than this.
const AGAIN: Duration = Duration::from_secs(5);
const PING: Duration = Duration::from_secs(15);
const NO_LIFE: Duration = Duration::from_secs(40);
/// So many answers can still be gone on from, where all that was said is kept here.
const KEPT: usize = 16;

/// A part of a message with this field goes along once, and is not told again with the rest of the conversation. Nobody else knows the field.
pub const ONCE: &str = "once";

/// Send one request. If the strict address does not take it and the usual one does, it is the usual one from now on.
pub async fn post(http: &reqwest::Client, to: &Provider, auth: &HeaderValue, body: Bytes) -> reqwest::Result<reqwest::Response> {
    post_to(http, to.strict(), to, auth, body).await
}

async fn post_to(http: &reqwest::Client, strict: Option<String>, to: &Provider, auth: &HeaderValue, body: Bytes) -> reqwest::Result<reqwest::Response> {
    let send = |url: String| http.post(url).header(AUTHORIZATION, auth.clone()).header(CONTENT_TYPE, "application/json").body(body.clone()).send();
    let usual = to.at(if crate::chat::Dialect::of(to.api).is_some() { "chat/completions" } else { "responses" });
    let Some(strict) = strict else { return send(usual).await };
    let r = send(strict).await?;
    // it is gone, or does not like how the functions are described; whatever else is wrong would be wrong at the other one as well
    if !matches!(r.status().as_u16(), 400 | 404 | 405 | 410 | 422 | 501) {
        return Ok(r);
    }
    let r = send(usual).await?;
    if r.status().is_success() {
        to.loose.store(true, Ordering::Relaxed);
    }
    Ok(r)
}

/// The message as the service is to get it.
pub fn as_sent(message: &mut Value) {
    for part in parts(message).into_iter().flatten().filter_map(Value::as_object_mut) {
        part.remove(ONCE);
    }
}

/// Not everything has parts: the result of a step has none. Asking for them by `[]` would add an empty field, which is turned down.
fn parts(message: &mut Value) -> Option<&mut Vec<Value>> {
    message.get_mut("content")?.as_array_mut()
}

/// The message as it is told again later.
fn as_kept(message: &mut Value) {
    if let Some(parts) = parts(message) {
        parts.retain(|p| p.get(ONCE).is_none());
    }
}

/// One Chat Completions request that does not belong to the long conversation (warm-up, a wish, or a benchmark). Its stream
/// is translated to the same internal events as a conversation request, in the dialect of the provider.
pub fn once_chat(to: &Provider, auth: Auth, http: reqwest::Client, body: Value) -> Result<Answer> {
    let d = crate::chat::Dialect::of(to.api).context("该提供商不走 Chat Completions")?;
    let (tx, events) = mpsc::unbounded_channel();
    let wire = crate::chat::wire(d, &body);
    let to = to.clone();
    tokio::spawn(async move {
        let went = async {
            let r = post(&http, &to, &auth.header().await?, wire.to_string().into()).await?;
            if !r.status().is_success() {
                bail!("HTTP {}: {}", r.status(), r.text().await.unwrap_or_default().chars().take(300).collect::<String>());
            }
            let (mut buf, mut stream, mut tr) = (vec![], r.bytes_stream(), crate::chat::Stream::new(d));
            while let Some(chunk) = stream.next().await {
                buf.extend_from_slice(&chunk?);
                while let Some(p) = buf.iter().position(|&c| c == b'\n') {
                    let line: Vec<u8> = buf.drain(..=p).collect();
                    let text = String::from_utf8_lossy(&line);
                    let events = if matches!(text.trim(), "data: [DONE]" | "data:[DONE]") {
                        tr.finish()
                    } else if let Some(v) = crate::vision::sse_json(&line) {
                        tr.feed(&v)
                    } else {
                        vec![]
                    };
                    for v in events {
                        if tx.send(v).is_err() {
                            return Ok(());
                        }
                    }
                }
            }
            for v in tr.finish() {
                if tx.send(v).is_err() {
                    return Ok(());
                }
            }
            anyhow::Ok(())
        };
        if let Err(e) = went.await {
            let _ = tx.send(json!({"type":"error", "message": auth.redact(&format!("{e:#}"))}));
        }
    });
    Ok(Answer { lane: "once".into(), events })
}

#[derive(Default)]
struct State {
    /// Counts the connections: what was said on an earlier one is gone.
    number: u64,
    out: Option<mpsc::UnboundedSender<String>>,
    born: Option<Instant>,
    opening: bool,
    failed: Option<Instant>,
    /// Questions whose answers are not complete yet.
    lanes: HashMap<String, mpsc::UnboundedSender<Value>>,
    /// The lane to try first: each in turn, so that what was said last on one of them stays there for a while.
    turn: usize,
    /// What was said up to each of the last answers and with it, where the other side does not remember it: every piece as it is sent.
    /// Conversations that share a beginning share the pieces, for the pictures in them are large.
    told: VecDeque<(String, Vec<Arc<str>>)>,
}

#[derive(Clone)]
pub struct Line {
    url: String,
    auth: Auth,
    log: Log,
    /// Set for a service that remembers nothing.
    http: Option<(reqwest::Client, Provider)>,
    state: Arc<Mutex<State>>,
}

/// The answer to one question, piece by piece.
pub struct Answer {
    pub lane: String,
    pub events: mpsc::UnboundedReceiver<Value>,
}

/// Nothing more comes on this lane after that.
fn last(kind: &str) -> bool {
    matches!(kind, "response.completed" | "response.incomplete" | "response.failed" | "error")
}

impl Line {
    /// `url`: the address for ordinary requests.
    pub fn new(url: &str, auth: Auth, log: Log) -> Self {
        Self { url: url.replacen("http", "ws", 1), auth, log, http: None, state: Arc::default() }
    }

    /// For a service that remembers nothing.
    pub fn telling_all(to: Provider, auth: Auth, log: Log, http: reqwest::Client) -> Self {
        Self { url: String::new(), auth, log, http: Some((http, to)), state: Arc::default() }
    }

    /// The number of the connection, if there is one that can be used now.
    pub fn number(&self) -> Option<u64> {
        let mut s = self.state.lock().unwrap();
        if self.http.is_some() {
            return Some(s.number);
        }
        if s.lanes.is_empty() && s.born.is_some_and(|b| b.elapsed() > OLD) {
            (s.out, s.born) = (None, None);
        }
        s.out.as_ref().map(|_| s.number)
    }

    /// Connect in the background, unless that is done or being done.
    pub fn open(&self) {
        if self.http.is_some() {
            return;
        }
        {
            let mut s = self.state.lock().unwrap();
            if s.out.is_some() || s.opening || s.failed.is_some_and(|t| t.elapsed() < AGAIN) {
                return;
            }
            s.opening = true;
        }
        let me = self.clone();
        tokio::spawn(async move {
            let t0 = Instant::now();
            if let Err(e) = me.serve(t0).await {
                me.log.ev("line_down", json!({"error": me.auth.redact(&format!("{e:#}")), "after_s": t0.elapsed().as_secs()}));
            }
        });
    }

    async fn serve(&self, t0: Instant) -> Result<()> {
        let connect = async {
            let (mut req, auth) = (self.url.as_str().into_client_request()?, self.auth.header().await?);
            req.headers_mut().insert(AUTHORIZATION, auth.clone());
            let c = tokio::time::timeout(Duration::from_secs(10), crate::proxy::connect(req)).await.context("连接超时")?;
            if let (Err(tungstenite::Error::Http(r)), Some(p)) = (&c, self.auth.plan())
                && r.status() == 401
            {
                p.renew_refused(&auth).await?;
            }
            anyhow::Ok(c?.0)
        };
        let ws = connect.await;
        let (out, mut to_send) = mpsc::unbounded_channel::<String>();
        let number = {
            let mut s = self.state.lock().unwrap();
            s.opening = false;
            if ws.is_err() {
                s.failed = Some(Instant::now());
            } else {
                s.number += 1;
                (s.out, s.born, s.failed) = (Some(out), Some(Instant::now()), None);
                s.lanes.clear();
            }
            s.number
        };
        let (mut write, mut read) = ws?.split();
        self.log.ev("line_up", json!({"ms": t0.elapsed().as_millis() as u64, "number": number}));
        let writing = tokio::spawn(async move {
            let mut ping = tokio::time::interval(PING);
            loop {
                let m = tokio::select! {
                    t = to_send.recv() => match t {
                        Some(t) => Message::text(t),
                        None => break drop(write.close().await),
                    },
                    _ = ping.tick() => Message::Ping(Default::default()),
                };
                if write.send(m).await.is_err() {
                    break;
                }
            }
        });
        let r = loop {
            let m = match tokio::time::timeout(NO_LIFE, read.next()).await {
                Err(_) => break Err(anyhow::anyhow!("连接无响应")),
                Ok(None) => break Ok(()),
                Ok(Some(Err(e))) => break Err(e.into()),
                Ok(Some(Ok(m))) => m,
            };
            match m {
                Message::Text(t) => {
                    if let Ok(v) = serde_json::from_str::<Value>(&t) {
                        self.pass_on(v);
                    }
                }
                Message::Close(c) => break c.map_or(Ok(()), |c| Err(anyhow::anyhow!("{} {}", c.code, c.reason))),
                _ => {}
            }
        };
        writing.abort();
        self.drop_line(number);
        r
    }

    /// Give this connection up. The next one gets another number.
    pub fn cut(&self) {
        let number = self.state.lock().unwrap().number;
        self.drop_line(number);
    }

    /// Whoever still waits for an answer on this connection finds the end of it.
    fn drop_line(&self, number: u64) {
        let mut s = self.state.lock().unwrap();
        if s.number == number {
            (s.out, s.born) = (None, None);
            s.lanes.clear();
            if self.http.is_some() {
                s.number += 1;
                s.told.clear();
            }
        }
    }

    fn pass_on(&self, v: Value) {
        let (kind, mut s) = (v["type"].as_str().unwrap_or("").to_string(), self.state.lock().unwrap());
        // an error may come without a name; it can only be about the one question there is, or about all of them
        let lanes: Vec<String> = match v["stream_id"].as_str() {
            Some(l) => vec![l.into()],
            None => s.lanes.keys().cloned().collect(),
        };
        for l in lanes {
            if let Some(tx) = s.lanes.get(&l) {
                let _ = tx.send(v.clone());
            }
            if last(&kind) {
                s.lanes.remove(&l);
            }
        }
    }

    /// One request with all that was said before it.
    fn tell_all(&self, (http, to): &(reqwest::Client, Provider), number: u64, mut body: Value) -> Result<Answer> {
        if crate::chat::Dialect::of(to.api).is_some() {
            return self.tell_all_chat(http, to, number, body);
        }
        let (tx, events) = mpsc::unbounded_channel();
        let b = body.as_object_mut().context("请求格式错误")?;
        let (from, new) = (b.remove("previous_response_id"), b.remove("input"));
        let (mut said, lane) = {
            let mut s = self.state.lock().unwrap();
            if s.number != number {
                bail!("之前的对话已失效");
            }
            s.turn += 1;
            let before = match from.as_ref().and_then(Value::as_str) {
                Some(id) => s.told.iter().find(|t| t.0 == id).context("之前的对话已失效")?.1.clone(),
                None => vec![],
            };
            (before, format!("lane-{}", s.turn))
        };
        let written = |as_: fn(&mut Value)| new.as_ref().and_then(Value::as_array).into_iter().flatten().map(move |i| {
            let mut i = i.clone();
            as_(&mut i);
            Arc::<str>::from(i.to_string())
        });
        // the pictures are put into the request as they are, not read and written again each time
        let rest = body.to_string();
        let whole = said.iter().cloned().chain(written(as_sent)).collect::<Vec<_>>().join(",");
        let whole = format!("{{\"input\":[{whole}],{}", &rest[1..]);
        said.extend(written(as_kept));
        let (http, to, me) = (http.clone(), to.clone(), self.clone());
        tokio::spawn(async move {
            let went = async {
                let r = post(&http, &to, &me.auth.header().await?, whole.into()).await?;
                if !r.status().is_success() {
                    bail!("HTTP {}: {}", r.status(), r.text().await.unwrap_or_default().chars().take(300).collect::<String>());
                }
                let (mut buf, mut stream) = (vec![], r.bytes_stream());
                while let Some(chunk) = stream.next().await {
                    buf.extend_from_slice(&chunk?);
                    while let Some(p) = buf.iter().position(|&c| c == b'\n') {
                        let line: Vec<u8> = buf.drain(..=p).collect();
                        let Some(v) = crate::vision::sse_json(&line) else { continue };
                        if v["type"] == "response.completed" {
                            me.keep(number, &v["response"], std::mem::take(&mut said));
                        }
                        // nobody waits for it any more: that also ends the request
                        if tx.send(v).is_err() {
                            return Ok(());
                        }
                    }
                }
                anyhow::Ok(())
            };
            if let Err(e) = went.await {
                let _ = tx.send(json!({"type": "error", "message": me.auth.redact(&format!("{e:#}"))}));
            }
        });
        Ok(Answer { lane, events })
    }

    /// Kimi and Qwen remember nothing and speak Chat Completions: keep the Responses-shaped transcript here, turn the whole
    /// of it into Chat messages for each request, and translate the streamed chunks back for `vision.rs`.
    fn tell_all_chat(&self, http: &reqwest::Client, to: &Provider, number: u64, mut body: Value) -> Result<Answer> {
        let d = crate::chat::Dialect::of(to.api).context("该提供商不走 Chat Completions")?;
        let (tx, events) = mpsc::unbounded_channel();
        let b = body.as_object_mut().context("请求格式错误")?;
        let (from, new) = (b.remove("previous_response_id"), b.remove("input"));
        let (mut said, lane) = {
            let mut s = self.state.lock().unwrap();
            if s.number != number {
                bail!("之前的对话已失效");
            }
            s.turn += 1;
            let before = match from.as_ref().and_then(Value::as_str) {
                Some(id) => s.told.iter().find(|t| t.0 == id).context("之前的对话已失效")?.1.clone(),
                None => vec![],
            };
            (before, format!("lane-{}", s.turn))
        };
        let before = said.iter().map(|s| serde_json::from_str::<Value>(s)).collect::<Result<Vec<_>, _>>().context("之前的对话格式错误")?;
        let new: Vec<Value> = match new {
            Some(Value::Array(a)) => a,
            Some(Value::String(s)) => vec![json!({"role":"user", "content":s})],
            Some(Value::Null) | None => vec![],
            Some(v) => vec![v],
        };
        let mut sent = new.clone();
        sent.iter_mut().for_each(as_sent);
        let mut whole = before;
        whole.extend(sent);
        let base = Value::Object(b.clone());
        let wire = crate::chat::wire_items(d, &base, &whole);
        let mut keep_new = new;
        keep_new.iter_mut().for_each(as_kept);
        said.extend(keep_new.into_iter().map(|i| Arc::<str>::from(i.to_string())));
        let (http, to, me) = (http.clone(), to.clone(), self.clone());
        tokio::spawn(async move {
            let went = async {
                let r = post(&http, &to, &me.auth.header().await?, wire.to_string().into()).await?;
                if !r.status().is_success() {
                    bail!("HTTP {}: {}", r.status(), r.text().await.unwrap_or_default().chars().take(300).collect::<String>());
                }
                let (mut buf, mut stream, mut tr) = (vec![], r.bytes_stream(), crate::chat::Stream::new(d));
                while let Some(chunk) = stream.next().await {
                    buf.extend_from_slice(&chunk?);
                    while let Some(p) = buf.iter().position(|&c| c == b'\n') {
                        let line: Vec<u8> = buf.drain(..=p).collect();
                        let text = String::from_utf8_lossy(&line);
                        let events = if matches!(text.trim(), "data: [DONE]" | "data:[DONE]") {
                            tr.finish()
                        } else if let Some(v) = crate::vision::sse_json(&line) {
                            tr.feed(&v)
                        } else {
                            vec![]
                        };
                        for v in events {
                            if v["type"] == "response.completed" {
                                me.keep(number, &v["response"], std::mem::take(&mut said));
                            }
                            if tx.send(v).is_err() {
                                return Ok(());
                            }
                        }
                    }
                }
                for v in tr.finish() {
                    if v["type"] == "response.completed" {
                        me.keep(number, &v["response"], std::mem::take(&mut said));
                    }
                    if tx.send(v).is_err() {
                        return Ok(());
                    }
                }
                anyhow::Ok(())
            };
            if let Err(e) = went.await {
                let _ = tx.send(json!({"type":"error", "message": me.auth.redact(&format!("{e:#}"))}));
            }
        });
        Ok(Answer { lane, events })
    }

    /// This answer can be gone on from. All of it belongs to the conversation: DeepSeek turns down a request without the thoughts that
    /// led to an earlier step.
    fn keep(&self, number: u64, answer: &Value, mut said: Vec<Arc<str>>) {
        let Some(id) = answer["id"].as_str() else { return };
        said.extend(answer["output"].as_array().into_iter().flatten().map(|i| i.to_string().into()));
        let mut s = self.state.lock().unwrap();
        if s.number == number {
            s.told.push_back((id.into(), said));
            if s.told.len() > KEPT {
                s.told.pop_front();
            }
        }
    }

    /// Ask on the connection with this number. `not`: the lane of the answer it goes on from, which other questions may still need.
    pub fn ask(&self, number: u64, mut body: Value, not: Option<&str>) -> Result<Answer> {
        if let Some(http) = &self.http {
            return self.tell_all(http, number, body);
        }
        let mut s = self.state.lock().unwrap();
        let out = s.out.clone().filter(|_| s.number == number).context("长连接已断开")?;
        let mut lanes = (s.turn..s.turn + LANES).map(|i| (i, format!("lane-{}", i % LANES)));
        let Some((i, lane)) = lanes.find(|(_, l)| !s.lanes.contains_key(l) && not != Some(l)) else {
            bail!("并发请求过多");
        };
        s.turn = (i + 1) % LANES;
        let (tx, events) = mpsc::unbounded_channel();
        s.lanes.insert(lane.clone(), tx);
        drop(s);
        let b = body.as_object_mut().context("请求格式错误")?;
        b.insert("type".into(), json!("response.create"));
        b.insert("stream_id".into(), json!(lane));
        b.remove("stream");
        // the other side keeps the conversation itself and does not know the field
        b.get_mut("input").and_then(Value::as_array_mut).into_iter().flatten().for_each(as_sent);
        out.send(body.to_string()).ok().context("长连接已断开")?;
        Ok(Answer { lane, events })
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Answers every question that comes over a WebSocket by what `reply` says: events, each some milliseconds after the one before.
    /// The lane is added to them. None: the connection breaks.
    pub async fn stand_in(reply: impl Fn(&Value) -> Option<Vec<(u64, Value)>> + Send + Sync + 'static) -> (String, mpsc::UnboundedReceiver<Value>) {
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", server.local_addr().unwrap());
        let ((tx, rx), reply) = (mpsc::unbounded_channel(), Arc::new(reply));
        tokio::spawn(async move {
            while let Ok((s, _)) = server.accept().await {
                let (tx, reply) = (tx.clone(), reply.clone());
                tokio::spawn(async move {
                    let Ok(ws) = tokio_tungstenite::accept_async(s).await else { return };
                    let (mut write, mut read) = ws.split();
                    let (back, mut out) = mpsc::unbounded_channel::<Option<String>>();
                    tokio::spawn(async move {
                        while let Some(Some(t)) = out.recv().await {
                            if write.send(Message::text(t)).await.is_err() {
                                break;
                            }
                        }
                        let _ = write.close().await;
                    });
                    while let Some(Ok(m)) = read.next().await {
                        let Message::Text(t) = m else { continue };
                        let q: Value = serde_json::from_str(&t).unwrap();
                        let (lane, events, back) = (q["stream_id"].clone(), reply(&q), back.clone());
                        let _ = tx.send(q);
                        tokio::spawn(async move {
                            let Some(events) = events else { return drop(back.send(None)) };
                            for (ms, mut e) in events {
                                tokio::time::sleep(Duration::from_millis(ms)).await;
                                e["stream_id"] = lane.clone();
                                let _ = back.send(Some(e.to_string()));
                            }
                        });
                    }
                });
            }
        });
        (url, rx)
    }

    pub async fn connected(l: &Line) -> u64 {
        l.open();
        for _ in 0..200 {
            if let Some(n) = l.number() {
                return n;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("no connection");
    }

    /// Answers one request after another with these statuses, and counts them.
    async fn answering(statuses: Vec<u16>) -> (String, Arc<Mutex<Vec<u16>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (url, left) = (format!("http://{}", server.local_addr().unwrap()), Arc::new(Mutex::new(statuses)));
        let mine = left.clone();
        tokio::spawn(async move {
            while let Ok((mut s, _)) = server.accept().await {
                let mut b = vec![];
                while !b.ends_with(b"{}") && s.read_buf(&mut b).await.unwrap_or(0) > 0 {}
                let status = mine.lock().unwrap().remove(0);
                let _ = s.write_all(format!("HTTP/1.1 {status} X\r\ncontent-length: 0\r\nconnection: close\r\n\r\n").as_bytes()).await;
            }
        });
        (url, left)
    }

    #[tokio::test]
    async fn the_usual_address_is_there_when_the_strict_one_is_not() {
        use crate::config::{Api, DEEPSEEK};
        let dir = std::env::temp_dir().join(format!("sayhand-strict-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let provider = |text: &str| {
            std::fs::write(dir.join("s.toml"), text).unwrap();
            crate::config::Config::load(&dir.join("s.toml"), Some(DEEPSEEK), None).unwrap().provider
        };
        let p = provider("");
        assert_eq!((p.api, p.strict().as_deref(), p.at("models").as_str()), (Api::DeepSeek, Some("https://api.deepseek.com/beta/responses"), "https://api.deepseek.com/models"));
        assert_eq!(provider("[provider.deepseek]\nurl = \"https://example.com/v1\"").strict(), None, "somebody else's address is taken as it is");
        std::fs::remove_dir_all(&dir).unwrap();
        // strict, usual, what comes back, and whether it is the usual one from then on
        for (strict, usual, back, loose) in [(200, 500, 200, false), (429, 200, 429, false), (404, 200, 200, true), (400, 400, 400, false)] {
            let ((a, _), (b, left)) = (answering(vec![strict]).await, answering(vec![usual]).await);
            let to = Provider { url: b, loose: Arc::default(), ..p.clone() };
            let r = post_to(&crate::vision::client().unwrap(), Some(a), &to, &HeaderValue::from_static("x"), Bytes::from_static(b"{}")).await.unwrap();
            assert_eq!((r.status().as_u16(), to.loose.load(Ordering::Relaxed)), (back, loose), "{strict} {usual}");
            assert_eq!(left.lock().unwrap().is_empty(), matches!(strict, 400 | 404));
        }
        p.loose.store(true, Ordering::Relaxed);
        assert_eq!(p.clone().strict(), None, "for all that belongs to this run");
    }

    #[test]
    fn what_has_no_parts_stays_as_it_is() {
        let result = json!({"type": "function_call_output", "call_id": "c", "output": "done"});
        for f in [as_sent, as_kept] {
            let mut r = result.clone();
            f(&mut r);
            assert_eq!(r, result);
        }
    }

    #[tokio::test]
    async fn our_own_marks_do_not_go_out_on_the_line() {
        let dir = std::env::temp_dir().join(format!("sayhand-marks-{}", std::process::id()));
        let (url, mut got) = stand_in(|_| Some(vec![(0, json!({"type": "response.completed"}))])).await;
        let l = Line::new(&url, Auth::Key(crate::key::Key::fake("test")), Log::open(&dir, true).unwrap());
        let n = connected(&l).await;
        let mut part = json!({"type": "input_text", "text": "a part"});
        part[ONCE] = json!(true);
        l.ask(n, json!({"input": [{"type": "function_call_output", "call_id": "c", "output": "done"}, {"role": "user", "content": [part, {"type": "input_text", "text": "all"}]}]}), None).unwrap();
        let q = got.recv().await.unwrap();
        let result = json!({"type": "function_call_output", "call_id": "c", "output": "done"});
        let sent = json!([result, {"role": "user", "content": [{"type": "input_text", "text": "a part"}, {"type": "input_text", "text": "all"}]}]);
        assert_eq!(q["input"], sent, "all of it is sent, without the mark and with nothing added");
        let mut kept = result.clone();
        as_kept(&mut kept);
        assert_eq!(kept, result);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn several_questions_at_a_time_each_get_their_own_answer() {
        let dir = std::env::temp_dir().join(format!("sayhand-line-{}", std::process::id()));
        let (url, mut got) = stand_in(|q| {
            let n = q["input"].as_u64().unwrap();
            (n < 9).then(|| vec![(80 / n, json!({"type": "response.created", "n": n})), (20, json!({"type": "response.completed", "n": n}))])
        })
        .await;
        let l = Line::new(&url, Auth::Key(crate::key::Key::fake("test")), Log::open(&dir, true).unwrap());
        assert!(l.number().is_none() && l.ask(1, json!({}), None).is_err(), "nothing without a connection");
        let n = connected(&l).await;
        let ask = |v: u64, not: Option<&str>| l.ask(n, json!({"input": v, "stream": true}), not).unwrap();
        let (mut a, mut b) = (ask(1, None), ask(4, Some("lane-1")));
        assert_eq!((a.lane.as_str(), b.lane.as_str()), ("lane-0", "lane-2"), "the lane that is still needed is left alone");
        for (x, n) in [(&mut b, 4), (&mut a, 1)] {
            for kind in ["response.created", "response.completed"] {
                let e = x.events.recv().await.unwrap();
                assert_eq!((e["type"].as_str(), e["n"].as_u64()), (Some(kind), Some(n)));
            }
            assert!(x.events.recv().await.is_none(), "that was all");
        }
        let q = got.recv().await.unwrap();
        assert_eq!((q["type"].as_str(), q.get("stream")), (Some("response.create"), None));
        // the connection breaks: whoever waits is told, and a new one gets another number
        let mut c = ask(9, None);
        assert!(c.events.recv().await.is_none() && l.number().is_none());
        assert!(connected(&l).await > n && l.ask(n, json!({}), None).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn kimi_sends_chat_completions_and_keeps_the_full_tool_call_context() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
        let log = seen.clone();
        let sse = |events: Vec<Value>| {
            let mut body = events.into_iter().map(|e| format!("data: {e}\n\n")).collect::<String>();
            body.push_str("data: [DONE]\n\n");
            format!("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}", body.len(), body)
        };
        let first = sse(vec![
            json!({"id":"chat-1", "choices":[{"index":0, "delta":{"role":"assistant", "reasoning_content":"one step", "tool_calls":[{"index":0, "id":"call_1", "type":"function", "function":{"name":"act", "arguments":"{\"steps\":[{\"do\":\"done\"}]}"}}]}, "finish_reason":"tool_calls"}], "usage":null}),
            json!({"id":"chat-1", "choices":[], "usage":{"prompt_tokens":100, "completion_tokens":20, "prompt_tokens_details":{"cached_tokens":30}, "completion_tokens_details":{"reasoning_tokens":5}}}),
        ]);
        let second = sse(vec![json!({"id":"chat-2", "choices":[{"index":0, "delta":{"role":"assistant", "content":"finished"}, "finish_reason":"stop"}], "usage":{"prompt_tokens":120, "completion_tokens":3}})]);
        let script = Arc::new(Mutex::new(Vec::from([first, second])));
        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut s, _) = listener.accept().await.unwrap();
                let mut buf = vec![];
                let mut tmp = [0u8; 4096];
                let (end, len) = loop {
                    let n = s.read(&mut tmp).await.unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                    let Some(h) = buf.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                    let head = String::from_utf8_lossy(&buf[..h]);
                    let len = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap())).unwrap_or(0);
                    if buf.len() >= h + 4 + len {
                        break (h, len);
                    }
                };
                let head = String::from_utf8_lossy(&buf[..end]);
                let path = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().to_string();
                let body: Value = serde_json::from_slice(&buf[end + 4..end + 4 + len]).unwrap();
                log.lock().unwrap().push((path, body));
                let answer = script.lock().unwrap().remove(0);
                s.write_all(answer.as_bytes()).await.unwrap();
                s.shutdown().await.unwrap();
            }
        });

        let dir = std::env::temp_dir().join(format!("sayhand-kimi-line-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut provider = crate::config::Config::delivered().named(crate::config::KIMI).unwrap();
        provider.url = format!("{base}/v1");
        let line = Line::telling_all(provider.clone(), Auth::Key(crate::key::Key::fake("test-key")), Log::open(&dir, true).unwrap(), crate::vision::client().unwrap());
        let n = line.number().unwrap();
        let instructions = "system";
        let tools = json!([{"type":"function", "name":"act", "description":"steps", "parameters":{"type":"object"}}]);
        let first_body = json!({"model":provider.model, "stream":true, "reasoning_effort":"high", "tool_choice":"required", "instructions":instructions, "tools":tools,
            "input":[{"role":"user", "content":[{"type":"input_text", "text":"look"}, {"type":"input_image", "image_url":"data:image/jpeg;base64,QUJD"}]}]});
        let mut a = line.ask(n, first_body.clone(), None).unwrap();
        let mut events = vec![];
        while let Some(v) = tokio::time::timeout(Duration::from_secs(3), a.events.recv()).await.unwrap() {
            let over = v["type"] == "response.completed";
            events.push(v);
            if over {
                break;
            }
        }
        let end = events.iter().find(|e| e["type"] == "response.completed").unwrap();
        assert_eq!(end["response"]["id"], json!("chat-1"));
        assert!(events.iter().any(|e| e["type"] == "response.output_item.added" && e["item"]["call_id"] == "call_1"));

        let second_body = json!({"model":provider.model, "stream":true, "reasoning_effort":"high", "tool_choice":"required", "instructions":instructions, "tools":tools,
            "previous_response_id":"chat-1", "input":[{"type":"function_call_output", "call_id":"call_1", "output":"done"}]});
        let mut b = line.ask(n, second_body, None).unwrap();
        while let Some(v) = tokio::time::timeout(Duration::from_secs(3), b.events.recv()).await.unwrap() {
            if v["type"] == "response.completed" {
                assert_eq!(v["response"]["id"], json!("chat-2"));
                break;
            }
        }
        server.await.unwrap();
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        assert_eq!(seen.len(), 2);
        assert!(seen.iter().all(|(path, _)| path == "/v1/chat/completions"));
        for (_, q) in &seen {
            for k in crate::kimi::FIXED_SAMPLING {
                assert!(q.get(k).is_none(), "{k}");
            }
            assert_eq!(q["reasoning_effort"], json!("high"));
            assert!(q.get("input").is_none() && q.get("instructions").is_none());
        }
        let (_, one) = &seen[0];
        assert_eq!(one["messages"][0], json!({"role":"system", "content":"system"}));
        assert_eq!(one["messages"][1]["content"][1]["image_url"]["url"], json!("data:image/jpeg;base64,QUJD"));
        assert_eq!(one["tools"][0]["function"]["name"], json!("act"));
        let (_, two) = &seen[1];
        assert_eq!(two["messages"].as_array().unwrap().len(), 4);
        assert_eq!(two["messages"][2]["role"], json!("assistant"));
        assert_eq!(two["messages"][2]["reasoning_content"], json!("one step"));
        assert_eq!(two["messages"][2]["tool_calls"][0]["id"], json!("call_1"));
        assert_eq!(two["messages"][2]["tool_calls"][0]["function"]["arguments"], json!("{\"steps\":[{\"do\":\"done\"}]}"));
        assert_eq!(two["messages"][3], json!({"role":"tool", "tool_call_id":"call_1", "content":"done"}));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn qwen_maps_required_to_auto_and_keeps_context_through_errors_and_a_cut_stream() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
        let log = seen.clone();
        let sse = |events: Vec<Value>| {
            let mut body = events.into_iter().map(|e| format!("data: {e}\n\n")).collect::<String>();
            body.push_str("data: [DONE]\n\n");
            format!("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}", body.len(), body)
        };
        let first = sse(vec![
            json!({"id":"q-1", "choices":[{"index":0, "delta":{"role":"assistant", "reasoning_content":"think", "tool_calls":[{"index":0, "id":"call_a", "type":"function", "function":{"name":"act", "arguments":"{\"steps\":[{\"do\":\"go\"}]}"}}]}, "finish_reason":"tool_calls"}], "usage":null}),
            json!({"id":"q-1", "choices":[], "usage":{"prompt_tokens":80, "completion_tokens":12, "prompt_tokens_details":{"cached_tokens":20}, "completion_tokens_details":{"reasoning_tokens":4}}}),
        ]);
        let err_body = json!({"error":{"message":"Requests rate limit exceeded","type":"limit_requests","code":"429"}}).to_string();
        let rate_limited = format!("HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}", err_body.len(), err_body);
        let third = sse(vec![json!({"id":"q-3", "choices":[{"index":0, "delta":{"role":"assistant", "content":"done"}, "finish_reason":"stop"}], "usage":{"prompt_tokens":90, "completion_tokens":2}})]);
        // a stream that breaks off without [DONE]: what arrived must still be completed locally
        let cut = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\ndata: {\"id\":\"q-4\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"half\"}}]}\n\n".to_string();
        let script = Arc::new(Mutex::new(Vec::from([first, rate_limited, third, cut])));
        let server = tokio::spawn(async move {
            for _ in 0..4 {
                let (mut s, _) = listener.accept().await.unwrap();
                let mut buf = vec![];
                let mut tmp = [0u8; 4096];
                let (end, len) = loop {
                    let n = s.read(&mut tmp).await.unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                    let Some(h) = buf.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                    let head = String::from_utf8_lossy(&buf[..h]);
                    let len = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap())).unwrap_or(0);
                    if buf.len() >= h + 4 + len {
                        break (h, len);
                    }
                };
                let head = String::from_utf8_lossy(&buf[..end]);
                let path = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().to_string();
                let body: Value = serde_json::from_slice(&buf[end + 4..end + 4 + len]).unwrap();
                log.lock().unwrap().push((path, body));
                let answer = script.lock().unwrap().remove(0);
                s.write_all(answer.as_bytes()).await.unwrap();
                s.shutdown().await.unwrap();
            }
        });

        let dir = std::env::temp_dir().join(format!("sayhand-qwen-line-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut provider = crate::config::Config::delivered().named(crate::config::QWEN).unwrap();
        provider.url = format!("{base}/v1");
        let line = Line::telling_all(provider.clone(), Auth::Key(crate::key::Key::fake("sk-sp-fake-test-key")), Log::open(&dir, true).unwrap(), crate::vision::client().unwrap());
        let n = line.number().unwrap();
        let tools = json!([{"type":"function", "name":"act", "description":"steps", "parameters":{"type":"object"}}]);
        let body = |input: Value, prev: Option<&str>| {
            let mut b = json!({"model":provider.model, "stream":true, "reasoning_effort":"high", "tool_choice":"required", "instructions":"system", "tools":tools, "input":input});
            if let Some(id) = prev {
                b["previous_response_id"] = json!(id);
            }
            b
        };
        async fn drain(a: &mut Answer) -> Vec<Value> {
            let mut events = vec![];
            while let Some(v) = tokio::time::timeout(Duration::from_secs(3), a.events.recv()).await.unwrap() {
                let over = matches!(v["type"].as_str(), Some("response.completed" | "error"));
                events.push(v);
                if over {
                    break;
                }
            }
            events
        }
        let mut a = line.ask(n, body(json!([{"role":"user", "content":[{"type":"input_text", "text":"look"}, {"type":"input_image", "image_url":"data:image/jpeg;base64,QUJD"}]}]), None), None).unwrap();
        let events = drain(&mut a).await;
        let end = events.iter().find(|e| e["type"] == "response.completed").unwrap();
        assert_eq!(end["response"]["id"], json!("q-1"));
        assert_eq!(end["response"]["usage"]["input_tokens"], json!(80));
        assert_eq!(end["response"]["usage"]["input_tokens_details"]["cached_tokens"], json!(20));
        assert_eq!(end["response"]["usage"]["output_tokens_details"]["reasoning_tokens"], json!(4));
        assert!(events.iter().any(|e| e["type"] == "response.output_item.added" && e["item"]["call_id"] == "call_a"));

        // a rate-limit error comes to the caller as an error event, redacted, and the conversation goes on
        let mut b = line.ask(n, body(json!([{"type":"function_call_output", "call_id":"call_a", "output":"done"}]), Some("q-1")), None).unwrap();
        let events = drain(&mut b).await;
        let err = events.iter().find(|e| e["type"] == "error").unwrap();
        assert!(err["message"].as_str().unwrap().contains("429"));
        assert!(!err["message"].as_str().unwrap().contains("sk-sp-fake-test-key"));
        let mut c = line.ask(n, body(json!([{"type":"function_call_output", "call_id":"call_a", "output":"done"}]), Some("q-1")), None).unwrap();
        let events = drain(&mut c).await;
        assert!(events.iter().any(|e| e["type"] == "response.completed" && e["response"]["id"] == "q-3"));

        // the stream breaks off without [DONE]: the text that arrived is still completed
        let mut d = line.ask(n, body(json!([{"role":"user", "content":[{"type":"input_text", "text":"again"}]}]), None), None).unwrap();
        let events = drain(&mut d).await;
        let end = events.iter().find(|e| e["type"] == "response.completed").unwrap();
        assert_eq!(end["response"]["id"], json!("q-4"));
        assert_eq!(end["response"]["output"][0]["content"][0]["text"], json!("half"));

        server.await.unwrap();
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        assert_eq!(seen.len(), 4);
        assert!(seen.iter().all(|(path, _)| path == "/v1/chat/completions"));
        for (_, q) in &seen {
            assert_eq!(q["tool_choice"], json!("auto"), "the Qwen series does not take required");
            assert_eq!(q["stream_options"]["include_usage"], json!(true));
            assert_eq!(q["reasoning_effort"], json!("high"));
            for k in crate::chat::FIXED_SAMPLING {
                assert!(q.get(k).is_none(), "{k}");
            }
            assert!(q.get("input").is_none() && q.get("instructions").is_none() && q.get("max_output_tokens").is_none());
        }
        let (_, one) = &seen[0];
        assert_eq!(one["messages"][1]["content"][1]["image_url"]["url"], json!("data:image/jpeg;base64,QUJD"));
        assert_eq!(one["tools"][0]["function"]["name"], json!("act"));
        // the retry after the error still carries the whole tool-call context
        let (_, three) = &seen[2];
        assert_eq!(three["messages"].as_array().unwrap().len(), 4);
        assert_eq!(three["messages"][2]["role"], json!("assistant"));
        assert_eq!(three["messages"][2]["reasoning_content"], json!("think"));
        assert_eq!(three["messages"][2]["tool_calls"][0]["id"], json!("call_a"));
        assert_eq!(three["messages"][3], json!({"role":"tool", "tool_call_id":"call_a", "content":"done"}));
        let _ = std::fs::remove_dir_all(dir);
    }
}
