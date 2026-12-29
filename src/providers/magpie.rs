use super::*;
pub(super) async fn detect() -> Value {
    let mut addresses = vec![String::from("127.0.0.1:3425")];
    if let Some(addr) = magpie_addr() && !addresses.contains(&addr) { addresses.insert(0, addr); }
    for addr in addresses {
        let base = format!("http://{addr}");
        let check = async {
            let http = reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).build().ok()?;
            let v: Value = http.get(format!("{base}/api/hello")).send().await.ok()?.error_for_status().ok()?.json().await.ok()?;
            Some(v["name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case("magpie")))
        };
        if tokio::time::timeout(Duration::from_millis(1200), check).await.ok().flatten().unwrap_or(false) {
            return gateway("magpie", "Magpie", format!("{base}/v1"), "magpie".into()).await;
        }
    }
    json!({"id":"magpie","name":"Magpie","status":if running("magpie.exe") {"failed"} else {"offline"}})
}

/// Where Magpie wrote down that it serves, if it is on this computer.
fn magpie_addr() -> Option<String> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    let text = std::fs::read_to_string(std::path::PathBuf::from(home).join(".config").join("magpie").join("gateway.json")).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    let addr = v["addr"].as_str()?.trim().trim_end_matches('/');
    let addr = addr.strip_prefix("http://").or_else(|| addr.strip_prefix("https://")).unwrap_or(addr);
    local_address(addr)
}

pub(super) fn local_address(addr: &str) -> Option<String> {
    let mut socket = addr.replace("localhost:", "127.0.0.1:").parse::<std::net::SocketAddr>().ok()?;
    if socket.ip().is_unspecified() { socket.set_ip(std::net::Ipv4Addr::LOCALHOST.into()); }
    (socket.ip().is_loopback() && socket.port() != 0).then(|| socket.to_string())
}


pub(super) fn matches(url: &str) -> bool {
    url == "http://127.0.0.1:3425/v1" || magpie_addr().is_some_and(|addr| url == format!("http://{addr}/v1"))
}
