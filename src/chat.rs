//! The OpenAI-compatible Chat Completions adapter shared by the providers that speak it: Kimi (Moonshot) and Qwen (the personal Token Plan).
//!
//! SayHand describes a request in the Responses-shaped form used by `vision.rs`. This module turns that request (and the
//! complete list of earlier input/output items) into Chat Completions messages. It also turns the streaming
//! `chat.completion.chunk` events back into the small Responses-shaped event vocabulary read by `vision::Reader`.
//!
//! What differs between the makers is gathered in `Dialect`: the reasoning strengths each accepts, whether `tool_choice`
//! "required" must become "auto" (the Qwen series does not accept "required"), the name of the output-limit field, and the
//! brand shown in errors and local ids. Everything else is the same conversion for both.
use crate::config::Api;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

static LOCAL_ID: AtomicU64 = AtomicU64::new(1);

/// Sampling controls that these services fix or do not accept. They are never part of a Chat Completions wire request.
pub const FIXED_SAMPLING: [&str; 12] = [
    "temperature",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "seed",
    "stop",
    "n",
    "logprobs",
    "top_logprobs",
    "best_of",
    "repetition_penalty",
];

/// The reasoning strengths offered by Kimi K3. Other names from OpenAI or DeepSeek are not sent as-is.
fn kimi_effort(value: &str) -> Option<&'static str> {
    match value.trim().to_ascii_lowercase().as_str() {
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        _ => None,
    }
}

/// The strengths the Qwen Token Plan accepts as `reasoning_effort`. The official Qwen3.8 and Qwen4 series both take
/// low/medium/high (the service maps them per model); `none` turns thinking off and is used by the small helper requests,
/// whose output limit includes the chain of thought. Other OpenAI or DeepSeek names are not sent as-is.
fn qwen_effort(value: &str) -> Option<&'static str> {
    match value.trim().to_ascii_lowercase().as_str() {
        "none" => Some("none"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        _ => None,
    }
}

/// What one maker's Chat Completions service does differently.
#[derive(Clone, Copy)]
pub struct Dialect {
    /// The name shown to the user in errors and helper messages.
    pub brand: &'static str,
    id_prefix: &'static str,
    call_prefix: &'static str,
    /// The reasoning strengths it accepts; None: the value is not sent.
    pub effort: fn(&str) -> Option<&'static str>,
    /// The Qwen series does not accept tool_choice "required"; it becomes "auto".
    required_to_auto: bool,
    /// The field that limits the answer: Kimi `max_tokens`, Qwen `max_completion_tokens` (includes the chain of thought).
    limit_key: &'static str,
    /// The strength of the small helper requests that only answer one word or find one point.
    pub helper_effort: &'static str,
}

pub const KIMI: Dialect = Dialect { brand: "Kimi", id_prefix: "kimi-local-", call_prefix: "call_kimi_", effort: kimi_effort, required_to_auto: false, limit_key: "max_tokens", helper_effort: "low" };
pub const QWEN: Dialect = Dialect { brand: "Qwen", id_prefix: "qwen-local-", call_prefix: "call_qwen_", effort: qwen_effort, required_to_auto: true, limit_key: "max_completion_tokens", helper_effort: "none" };

impl Dialect {
    /// The dialect of a provider that speaks Chat Completions; None: it speaks something else.
    pub fn of(api: Api) -> Option<Self> {
        match api {
            Api::Kimi => Some(KIMI),
            Api::Qwen => Some(QWEN),
            _ => None,
        }
    }
}

/// Defensive cleanup for a request assembled by a caller. Only the top-level request object is touched, never JSON Schema
/// objects inside `tools`.
pub fn omit_fixed_sampling(body: &mut Value) {
    if let Some(o) = body.as_object_mut() {
        for key in FIXED_SAMPLING {
            o.remove(key);
        }
    }
}

fn input_items(input: Option<&Value>) -> Vec<Value> {
    match input {
        Some(Value::Array(a)) => a.clone(),
        Some(Value::String(s)) => vec![json!({"role":"user", "content":s})],
        Some(Value::Null) | None => vec![],
        Some(v) => vec![v.clone()],
    }
}

/// Convert SayHand's internal Responses-shaped request into a Chat Completions request.
pub fn wire(d: Dialect, body: &Value) -> Value {
    wire_items(d, body, &input_items(body.get("input")))
}

/// The same conversion when the caller already holds the complete, chronological input/output transcript.
pub fn wire_items(d: Dialect, body: &Value, items: &[Value]) -> Value {
    let mut req = Map::new();
    if let Some(m) = body.get("model") {
        req.insert("model".into(), m.clone());
    }
    let mut messages = vec![];
    if let Some(system) = body.get("instructions").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        messages.push(json!({"role":"system", "content":system}));
    }
    messages.extend(chat_messages(items));
    req.insert("messages".into(), Value::Array(messages));

    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        req.insert("stream".into(), json!(true));
        req.insert("stream_options".into(), json!({"include_usage":true}));
    }
    if let Some(tools) = body.get("tools").and_then(Value::as_array).filter(|t| !t.is_empty()) {
        req.insert("tools".into(), Value::Array(chat_tools(tools)));
        if let Some(choice) = body.get("tool_choice").filter(|v| !v.is_null()) {
            let choice = if d.required_to_auto && choice.as_str() == Some("required") { json!("auto") } else { choice.clone() };
            req.insert("tool_choice".into(), choice);
        }
    }
    if let Some(limit) = body.get("max_output_tokens").and_then(Value::as_u64) {
        req.insert(d.limit_key.into(), json!(limit));
    }
    let wanted = body.get("reasoning_effort").and_then(Value::as_str).or_else(|| body.get("reasoning").and_then(|r| r.get("effort")).and_then(Value::as_str));
    if let Some(e) = wanted.and_then(d.effort) {
        req.insert("reasoning_effort".into(), json!(e));
    }
    let mut req = Value::Object(req);
    omit_fixed_sampling(&mut req);
    req
}

/// Chat Completions tools have a nested `function` object. The strict Responses-only marker is deliberately omitted because
/// these services accept the JSON Schema itself, while not every compatible deployment accepts OpenAI's `strict` extension.
pub fn chat_tools(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .filter_map(|t| {
            let f = t.get("function").filter(|v| v.is_object()).unwrap_or(t);
            let name = f.get("name")?.as_str()?;
            let mut fun = Map::new();
            fun.insert("name".into(), json!(name));
            if let Some(d) = f.get("description") {
                fun.insert("description".into(), d.clone());
            }
            if let Some(p) = f.get("parameters") {
                fun.insert("parameters".into(), p.clone());
            }
            Some(json!({"type":"function", "function":Value::Object(fun)}))
        })
        .collect()
}

fn joined_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

fn user_content(content: &Value) -> Value {
    let Some(parts) = content.as_array() else { return content.clone() };
    let mut out = Vec::with_capacity(parts.len());
    for p in parts {
        match p.get("type").and_then(Value::as_str).unwrap_or("") {
            "input_text" | "text" => {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    out.push(json!({"type":"text", "text":t}));
                }
            }
            "input_image" => {
                let url = p.get("image_url").and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)));
                if let Some(url) = url {
                    // SayHand's `url()` has already produced `data:image/jpeg;base64,...`; keep that exact data URI.
                    out.push(json!({"type":"image_url", "image_url":{"url":url}}));
                }
            }
            "image_url" => out.push(p.clone()),
            _ => {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    out.push(json!({"type":"text", "text":t}));
                }
            }
        }
    }
    Value::Array(out)
}

#[derive(Default)]
struct Assistant {
    content: String,
    reasoning: String,
    calls: Vec<Value>,
}

impl Assistant {
    fn is_empty(&self) -> bool {
        self.content.is_empty() && self.reasoning.is_empty() && self.calls.is_empty()
    }

    fn flush(&mut self, out: &mut Vec<Value>) {
        if self.is_empty() {
            return;
        }
        let mut m = Map::new();
        m.insert("role".into(), json!("assistant"));
        if self.content.is_empty() {
            if !self.calls.is_empty() {
                m.insert("content".into(), Value::Null);
            }
        } else {
            m.insert("content".into(), json!(self.content));
        }
        if !self.reasoning.is_empty() && !self.calls.is_empty() {
            // The thinking models of both makers use `reasoning_content` in assistant history (Qwen calls it
            // preserve_thinking). Keeping it beside the calls retains the full reasoning/tool-call context that led to
            // each tool result. A finished answer without tool calls only contributes its final content to later turns,
            // which is what ordinary multi-turn chat expects.
            m.insert("reasoning_content".into(), json!(self.reasoning));
        }
        if !self.calls.is_empty() {
            m.insert("tool_calls".into(), Value::Array(std::mem::take(&mut self.calls)));
        }
        out.push(Value::Object(m));
        self.content.clear();
        self.reasoning.clear();
        self.calls.clear();
    }
}

fn assistant_call(item: &Value) -> Option<Value> {
    let name = item.get("name")?.as_str()?;
    let id = item.get("call_id").or_else(|| item.get("id"))?.as_str()?;
    let args = match item.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => "{}".into(),
    };
    Some(json!({"id":id, "type":"function", "function":{"name":name, "arguments":args}}))
}

/// The entire chronological transcript (user input, stored assistant output, tool results, later user input) as Chat
/// Completions messages. Contiguous assistant reasoning/message/function-call output items become one assistant message;
/// every `function_call_output` becomes the matching `role: tool` message.
pub fn chat_messages(items: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    let mut pending = Assistant::default();
    for item in items {
        let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
        match ty {
            "function_call_output" => {
                pending.flush(&mut out);
                if let Some(id) = item.get("call_id").and_then(Value::as_str) {
                    let text = match item.get("output") {
                        Some(Value::String(s)) => s.clone(),
                        Some(v) => v.to_string(),
                        None => String::new(),
                    };
                    out.push(json!({"role":"tool", "tool_call_id":id, "content":text}));
                }
            }
            "reasoning" => {
                let r = item.get("content").map(joined_text).unwrap_or_default();
                let r = if r.is_empty() { item.get("summary").map(joined_text).unwrap_or_default() } else { r };
                pending.reasoning += &r;
            }
            "function_call" => {
                if let Some(call) = assistant_call(item) {
                    pending.calls.push(call);
                }
            }
            "message" if item.get("role").and_then(Value::as_str).is_none_or(|r| r == "assistant") => {
                pending.content += &item.get("content").map(joined_text).unwrap_or_default();
            }
            _ => match item.get("role").and_then(Value::as_str) {
                Some("assistant") => {
                    let mut a = Assistant { content: item.get("content").map(joined_text).unwrap_or_default(), reasoning: item.get("reasoning_content").and_then(Value::as_str).unwrap_or("").to_string(), calls: vec![] };
                    if let Some(calls) = item.get("tool_calls").and_then(Value::as_array) {
                        a.calls.extend(calls.iter().cloned());
                    }
                    a.flush(&mut out);
                }
                Some(role @ ("user" | "system" | "developer")) => {
                    pending.flush(&mut out);
                    let content = if role == "user" { user_content(item.get("content").unwrap_or(&Value::Null)) } else { item.get("content").cloned().unwrap_or(Value::Null) };
                    out.push(json!({"role":role, "content":content}));
                }
                _ => {}
            },
        }
    }
    pending.flush(&mut out);
    out
}

#[derive(Default)]
struct StreamCall {
    item: String,
    id: String,
    name: String,
    args: String,
    added: bool,
    done: bool,
}

/// Translates Chat Completions chunks into Responses-shaped events consumed by the existing vision state machine.
pub struct Stream {
    d: Dialect,
    id: String,
    calls: BTreeMap<usize, StreamCall>,
    content: String,
    reasoning: String,
    usage: Option<Value>,
    finish_reason: Option<String>,
    failed: bool,
    completed: bool,
}

impl Stream {
    pub fn new(d: Dialect) -> Self {
        Self { d, id: format!("{}{}", d.id_prefix, LOCAL_ID.fetch_add(1, Ordering::Relaxed)), calls: BTreeMap::new(), content: String::new(), reasoning: String::new(), usage: None, finish_reason: None, failed: false, completed: false }
    }

    fn added(&mut self, idx: usize, out: &mut Vec<Value>) {
        let Some(c) = self.calls.get_mut(&idx) else { return };
        if c.added || c.name.is_empty() {
            return;
        }
        if c.id.is_empty() {
            c.id = format!("{}{}", self.d.call_prefix, idx + 1);
        }
        c.added = true;
        out.push(json!({"type":"response.output_item.added", "item":{"type":"function_call", "id":c.item, "call_id":c.id, "name":c.name}}));
    }

    /// Feed one decoded SSE JSON object. `[DONE]` is not JSON; the caller invokes `finish()` when it sees it or at EOF.
    pub fn feed(&mut self, raw: &Value) -> Vec<Value> {
        let mut out = vec![];
        if self.completed {
            return out;
        }
        if let Some(e) = raw.get("error").filter(|v| !v.is_null()) {
            self.failed = true;
            let fallback = format!("{} API error", self.d.brand);
            out.push(json!({"type":"error", "error":e.clone(), "message":e.get("message").and_then(Value::as_str).unwrap_or(&fallback)}));
            return out;
        }
        if let Some(id) = raw.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            self.id = id.into();
        }
        if let Some(u) = raw.get("usage").filter(|u| u.is_object()) {
            self.usage = Some(u.clone());
        }
        let Some(choice) = raw.get("choices").and_then(Value::as_array).and_then(|a| a.first()) else { return out };
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(reason.into());
        }
        let Some(d) = choice.get("delta").or_else(|| choice.get("message")) else { return out };
        if let Some(r) = d.get("reasoning_content").and_then(Value::as_str).or_else(|| d.get("reasoning").and_then(Value::as_str)).filter(|s| !s.is_empty()) {
            self.reasoning += r;
            out.push(json!({"type":"response.reasoning_text.delta", "delta":r}));
        }
        if let Some(c) = d.get("content").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            self.content += c;
            out.push(json!({"type":"response.output_text.delta", "delta":c}));
        }
        for (position, tc) in d.get("tool_calls").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let idx = tc.get("index").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(position);
            let entry = self.calls.entry(idx).or_insert_with(|| StreamCall { item: format!("fc_{idx}"), ..StreamCall::default() });
            if let Some(id) = tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                entry.id = id.into();
            }
            let mut arguments = String::new();
            if let Some(f) = tc.get("function") {
                if let Some(name) = f.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    if entry.name.is_empty() {
                        entry.name = name.into();
                    } else if entry.name != name {
                        entry.name += name;
                    }
                }
                match f.get("arguments") {
                    Some(Value::String(s)) => arguments = s.clone(),
                    Some(Value::Null) | None => {}
                    Some(v) => arguments = v.to_string(),
                }
            }
            self.added(idx, &mut out);
            if !arguments.is_empty() {
                if let Some(c) = self.calls.get_mut(&idx) {
                    c.args += &arguments;
                }
                out.push(json!({"type":"response.function_call_arguments.delta", "item_id":format!("fc_{idx}"), "delta":arguments}));
            }
        }
        out
    }

    /// Finish the stream once: complete every function call and emit the final synthetic `response.completed`.
    pub fn finish(&mut self) -> Vec<Value> {
        let mut out = vec![];
        if self.completed {
            return out;
        }
        self.completed = true;
        if self.failed {
            return out;
        }
        let indices: Vec<usize> = self.calls.keys().copied().collect();
        for idx in &indices {
            self.added(*idx, &mut out);
            let is_done = self.calls.get(idx).is_some_and(|c| c.done);
            if let Some(c) = self.calls.get_mut(idx) {
                if c.name.is_empty() {
                    continue;
                }
                if !is_done {
                    c.done = true;
                    out.push(json!({"type":"response.function_call_arguments.done", "item_id":c.item, "arguments":c.args}));
                }
            }
        }
        let mut output = vec![];
        if !self.reasoning.is_empty() {
            output.push(json!({"type":"reasoning", "id":format!("rs_{}", self.id), "content":[{"type":"reasoning_text", "text":self.reasoning}]}));
        }
        if !self.content.is_empty() {
            output.push(json!({"type":"message", "id":format!("msg_{}", self.id), "role":"assistant", "status":"completed", "content":[{"type":"output_text", "text":self.content}]}));
        }
        for idx in &indices {
            if let Some(c) = self.calls.get(idx).filter(|c| !c.name.is_empty()) {
                output.push(json!({"type":"function_call", "id":c.item, "call_id":c.id, "name":c.name, "arguments":c.args}));
            }
        }
        out.push(json!({"type":"response.completed", "response":{"id":self.id, "status":"completed", "service_tier":"", "finish_reason":self.finish_reason, "output":output, "usage":normalized_usage(self.usage.as_ref())}}));
        out
    }
}

fn normalized_usage(u: Option<&Value>) -> Value {
    let n = |v: Option<&Value>| v.and_then(Value::as_f64).unwrap_or(0.0);
    let number = |v: Option<&Value>| {
        let f = n(v);
        if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= u64::MAX as f64 { json!(f as u64) } else { json!(f) }
    };
    let u = u.cloned().unwrap_or_else(|| json!({}));
    let input = u.get("prompt_tokens").or_else(|| u.get("input_tokens"));
    let output = u.get("completion_tokens").or_else(|| u.get("output_tokens"));
    let cached = u.pointer("/prompt_tokens_details/cached_tokens").or_else(|| u.get("prompt_cache_hit_tokens")).or_else(|| u.pointer("/input_tokens_details/cached_tokens"));
    let thought = u.pointer("/completion_tokens_details/reasoning_tokens").or_else(|| u.pointer("/output_tokens_details/reasoning_tokens"));
    json!({"input_tokens":number(input), "input_tokens_details":{"cached_tokens":number(cached), "cache_write_tokens":0}, "output_tokens":number(output), "output_tokens_details":{"reasoning_tokens":number(thought)}})
}

/// Normalize one non-streaming `chat.completion` response to the Responses-shaped JSON used by helper requests.
pub fn response_from_chat(d: Dialect, raw: &Value) -> Option<Value> {
    let mut s = Stream::new(d);
    let _ = s.feed(raw);
    let events = s.finish();
    events.into_iter().rev().find_map(|e| (e["type"] == "response.completed").then(|| e["response"].clone()))
}