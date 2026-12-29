use super::*;
pub(super) async fn detect() -> Value {
    let number = port_number();
    let active = running("codex-plus-plus.exe");
    let port = tokio::time::timeout(Duration::from_millis(300), tokio::net::TcpStream::connect(("127.0.0.1", number))).await.ok().and_then(|r| r.ok()).is_some();
    if port && let Some((agent, token)) = codex_binding() {
        return gateway("codexpp", "Codex++", endpoint(&agent), token).await;
    }
    json!({"id":"codexpp","name":"Codex++","status":if !port && !active {"offline"} else if codex_binding().is_none() {"disabled"} else {"failed"}})
}

/// The first enabled Codex++ gateway binding: the agent whose path the gateway serves, and the token it takes.
fn codex_binding() -> Option<(String, String)> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    let text = std::fs::read_to_string(std::path::PathBuf::from(home).join(".codex-session-delete").join("gateway.json")).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    let bindings = v["bindings"].as_object()?;
    let enabled = |binding: &Value| binding["enabled"].as_bool() == Some(true) && binding["token"].as_str().is_some_and(|t| !t.is_empty());
    if let Some(codex) = bindings.get("codex").filter(|b| enabled(b)) {
        return Some(("codex".into(), codex["token"].as_str()?.to_string()));
    }
    for (agent, binding) in bindings {
        if enabled(binding) && !agent.is_empty() && agent.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
            return Some((agent.clone(), binding["token"].as_str()?.to_string()));
        }
    }
    None
}


pub(super) fn port_number() -> u16 {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    std::env::var("CODEX_PLUS_PROTOCOL_PROXY_PORT").ok()
        .or_else(|| std::fs::read_to_string(std::path::PathBuf::from(home?).join(".codex-session-delete/protocol-proxy-port")).ok())
        .and_then(|s| s.trim().parse().ok()).filter(|p| *p > 0).unwrap_or(57321)
}

fn endpoint(agent: &str) -> String {
    format!("http://127.0.0.1:{}/gw/{agent}/v1",port_number())
}

pub(super) fn generation() -> Option<reqwest::header::HeaderValue> {
    let (_, token)=codex_binding()?;
    Some(Key::from("Codex++",&token).ok()?.bearer())
}

pub(super) fn token(url: &str) -> Option<String> {
    let (agent, token) = codex_binding()?;
    (endpoint(&agent) == url).then_some(token)
}
