//! Local discovery never changes a selected provider or exposes its token to the WebView.
use serde_json::{Value,json};
use std::time::Duration;
use crate::key::Key;
mod compatible;
mod magpie;
mod codex;
pub mod fallback;

pub const PREFIX: &str = "SAYHAND_LOCAL_";
pub fn reference(local: &str, id: &str) -> String {
    format!("{PREFIX}{}_{}",local.to_ascii_uppercase(),id.to_ascii_uppercase())
}

pub fn kind(s: &crate::services::Service) -> Option<&'static str> {
    ["codexpp","magpie","compatible"].into_iter().find(|id| reference(id,&s.id)==s.key_env)
}

pub fn credential(local: &str, url: &str) -> Option<Key> {
    match local {
        "compatible" if compatible::valid(url) => Some(Key::none()),
        "magpie" if magpie::matches(url) => Key::from("Magpie","magpie").ok(),
        "codexpp" => Key::from("Codex++",&codex::token(url)?).ok(),
        _ => None
    }
}

pub fn resolve(accounts:&crate::accounts::Accounts, id:&str, url:&str, key:&str, local:&str) -> Result<Option<Key>,String> {
    if local.is_empty() {return accounts.key_for(id,url,key);}
    if local=="compatible" && compatible::valid(url) {return Ok(None)}
    credential(local,url).map(Some).ok_or_else(||"本地服务地址或凭据已变化，请重新检测".into())
}

// Coalesce startup and settings discovery. Never persist discovery results.
static DISCOVERY: tokio::sync::Mutex<Option<(std::time::Instant, Value)>> = tokio::sync::Mutex::const_new(None);
pub async fn warm_local_services() {
    local_services(false).await;
}

pub async fn local_services(force: bool) -> Value {
    let mut cache = DISCOVERY.lock().await;
    if !force && let Some((when, result)) = cache.as_ref() && when.elapsed() < Duration::from_secs(4) {
        return result.clone();
    }
    let (magpie, codex, extra) = tokio::join!(magpie::detect(), codex::detect(), compatible::detect());
    let mut services=vec![magpie,codex];
    for item in extra {
        if !services.iter().any(|s|s["url"]==item["url"]){services.push(item);}
    }
    let result = json!({"say":"magpie","services":services});
    *cache = Some((std::time::Instant::now(), result.clone()));
    result
}

fn running(name:&str)->bool {processes().values().any(|n|n==name)}
fn processes()->std::collections::HashMap<u32,String>{
    let mut result=std::collections::HashMap::new();
    use windows::Win32::System::Diagnostics::ToolHelp::*;
    unsafe {
        let Ok(snapshot) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else { return result };
        let mut entry = PROCESSENTRY32W { dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32, ..Default::default() };
        let mut next = Process32FirstW(snapshot, &mut entry);
        loop {
            if next.is_err() { break; }
            let end = entry.szExeFile.iter().position(|&c| c == 0).unwrap_or(entry.szExeFile.len());
            result.insert(entry.th32ProcessID,String::from_utf16_lossy(&entry.szExeFile[..end]).to_lowercase());
            next = Process32NextW(snapshot, &mut entry);
        };
        let _ = windows::Win32::Foundation::CloseHandle(snapshot);
        result
    }
}

async fn check_models(url: &str, key: &str) -> &'static str {
    let check = async {
        let http = reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).build().ok()?;
        let req = http.get(format!("{url}/models"));
        let response = if key.is_empty() { req } else { req.bearer_auth(key) }.send().await.ok()?;
        if matches!(response.status().as_u16(), 401 | 403) { return Some("auth"); }
        let data: Value = response.error_for_status().ok()?.json().await.ok()?;
        let rows = data["data"].as_array().or_else(|| data["models"].as_array()).or_else(|| data.as_array())?;
        Some(if rows.is_empty() { "empty" } else if rows.iter().any(|m| [m, &m["id"], &m["model"], &m["name"]].iter().any(|v| v.as_str().is_some_and(|s| !s.trim().is_empty()))) { "ready" } else { "failed" })
    };
    tokio::time::timeout(Duration::from_secs(3), check).await.ok().flatten().unwrap_or("failed")
}

async fn gateway(id: &str, name: &str, url: String, key: String) -> Value {
    let status = check_models(&url, &key).await;
    let mut item = json!({"id":id,"name":name,"status":status});
    if status == "ready" {
        item["url"] = url.into();

    }
    item
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn credentials_are_bound_to_exact_endpoints() {
        for id in ["codexpp","magpie","compatible"] {
            assert!(credential(id,"https://example.org/v1").is_none());
            if id!="compatible" {assert!(credential(id,"http://127.0.0.1:57321/gw/other/../v1").is_none());}
        }
        assert!(credential("compatible","http://localhost:9234/v1").is_some());
    }
    #[test]
    fn local_addresses_stay_on_loopback() {
        for addr in ["0.0.0.0:3425", "localhost:3425", "[::]:3425"] {
            assert_eq!(magpie::local_address(addr).as_deref(), Some("127.0.0.1:3425"));
        }
        for addr in ["192.168.1.2:3425", "127.0.0.1:0", "127.0.0.1:12@example.com"] {
            assert!(magpie::local_address(addr).is_none());
        }
    }

    #[tokio::test]
    async fn local_gateway_checks_auth_and_model_list() {
        for (code, body, expected) in [
            (200, json!({"data":[{"id":"demo"}]}), "ready"),
            (200, json!({"data":[]}), "empty"),
            (200, json!({"data":[{}]}), "failed"),
            (401, json!({}), "auth"),
            (503, json!({}), "failed"),
        ] {
            let (url, got) = crate::wire::tests::service(move |_| (code, "application/json", body.to_string())).await;
            let result = gateway("mock", "Mock", url, "sample".into()).await;
            assert_eq!(result["status"], expected);
            assert!(result.get("key").is_none());
            let asked = got.lock().unwrap();
            assert_eq!(asked[0].path, "/models");
            assert!(asked[0].head.contains("authorization: bearer sample"));
        }
    }

    #[tokio::test]
    #[ignore = "manual local gateway smoke test"]
    async fn installed_gateways() {
        let result = local_services(true).await;
        for item in result["services"].as_array().unwrap() {
            println!("{} {}", item["id"], item["status"]);
        }
    }

}
