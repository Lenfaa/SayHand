//! Discover local OpenAI-compatible catalogs without sending any keys or user data.
use super::*;
use std::collections::BTreeMap;
use windows::Win32::NetworkManagement::IpHelper::{GetTcpTable2,MIB_TCPROW2,MIB_TCPTABLE2};
use futures_util::{stream,StreamExt};

pub fn valid(url:&str)->bool {
    reqwest::Url::parse(url).is_ok_and(|u| u.scheme()=="http" &&
        matches!(u.host_str(),Some("127.0.0.1"|"localhost"|"[::1]")) &&
        u.username().is_empty() && u.password().is_none() && u.query().is_none() && u.fragment().is_none())
}

fn candidates() -> BTreeMap<u16,String> {
    let mut ports = BTreeMap::new();
    let processes=super::processes();
    let reserved=super::codex::port_number();
    // Only consider listeners already advertised by Windows. No LAN or port-range scan.
    let mut size=0;
    unsafe { GetTcpTable2(None,&mut size,false); }
    if size==0 || size>16*1024*1024 {return ports;}
    let mut buf=vec![0u32;(size as usize).div_ceil(4)];
    if unsafe {GetTcpTable2(Some(buf.as_mut_ptr().cast::<MIB_TCPTABLE2>()),&mut size,false)}!=0 {return ports;}
    let offset=std::mem::offset_of!(MIB_TCPTABLE2,table);
    let count=buf[0] as usize;
    if offset+count*std::mem::size_of::<MIB_TCPROW2>()>buf.len()*4 {return ports;}
    // The returned rows have u32 alignment and remain borrowed from buf.
    let rows=unsafe {std::slice::from_raw_parts(buf.as_ptr().cast::<u8>().add(offset).cast::<MIB_TCPROW2>(),count)};
    for row in rows {
        if row.dwState!=2 || !matches!(row.dwLocalAddr.to_ne_bytes(),[127,0,0,1]|[0,0,0,0]) {continue}
        let port=u16::from_be(row.dwLocalPort as u16);
        let name=processes.get(&row.dwOwningPid).map(String::as_str).unwrap_or("");
        let label=match name {
            "ollama.exe"|"ollama app.exe"=>"Ollama",
            "lm studio.exe"|"lms.exe"=>"LM Studio",
            "llama-server.exe"|"llama-server-rpc.exe"=>"llama.cpp",
            "whisper-server.exe"|"whisper.cpp.exe"=>"Whisper",
            "local-ai.exe"|"localai.exe"=>"LocalAI",
            "vllm.exe"|"xinference.exe"|"uvicorn.exe"|"python.exe"|"pythonw.exe"|"koboldcpp.exe"|"jan.exe"|"mlx_lm.server.exe"=>"Local",
            _ if matches!(port,11434|1234|8080|8000|8001|5000|9000|9997|1337|10000|7860)=>"Local",
            _=>continue,
        };
        if port>=1024 && port!=reserved && port!=3425 {ports.insert(port,label.to_string());}
    }
    ports
}

fn classify(data:&Value,base:&str,label:&str)->Option<Value>{
    let rows=[&data["data"],&data["models"],data].into_iter().find_map(Value::as_array)?;
    let (work,hear)=crate::offers::catalog_sides(rows);
    if !work && !hear {return None}
    let mut item=json!({"id":"compatible","uid":base,"name":format!("{label} {}",reqwest::Url::parse(base).ok()?.port_or_known_default()?),"url":base,"status":"ready","count":rows.len()});
    if !work {item["side"]="hear".into();}
    if !hear {item["side"]="work".into();}
    Some(item)
}

async fn inspect(http:&reqwest::Client,base:String,label:String)->Option<Value>{
    let mut bytes=Vec::new();
    let mut r=http.get(format!("{base}/models")).send().await.ok()?;
    if !r.status().is_success(){return None}
    while let Some(chunk)=r.chunk().await.ok()? {
        if bytes.len()+chunk.len()>2_000_000 {return None}
        bytes.extend_from_slice(&chunk);
    }
    classify(&serde_json::from_slice(&bytes).ok()?,&base,&label)
}

pub(super) async fn detect()->Vec<Value>{
    let Ok(http)=reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).timeout(Duration::from_millis(1250)).build() else{return vec![]};
    let mut urls=BTreeMap::new();
    for url in std::env::var("SAYHAND_LOCAL_URLS").unwrap_or_default().split(';') {
        let url=url.trim().trim_end_matches('/');
        if valid(url){urls.insert(url.to_string(),"Local".to_string());}
    }
    for (port,label) in candidates(){
        urls.entry(format!("http://127.0.0.1:{port}/v1")).or_insert(label);
    }
    let mut items:Vec<_>=stream::iter(urls.into_iter().take(32)).map(|(url,label)|inspect(&http,url,label)).buffer_unordered(12).filter_map(|v|async{v}).collect().await;
    items.sort_by_key(|v|v["url"].to_string());
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_loopback() {
        for url in ["http://192.168.0.1:8000","http://localhost@remote.example/","http://host/"]{assert!(!valid(url))}
        assert!(valid("http://127.0.0.1:9274/v1"));
    }
    #[tokio::test]
    async fn discover_unfamiliar_models_without_auth() {
        for (body,side) in [
          (json!({"data":[{"id":"new-model","type":"transcription"}]}),Some("hear")),
          (json!({"models":[{"name":"new-model","input_modalities":["image","text"],"supported_parameters":["tools"]}]}),Some("work")),
          (json!({"data":[{"id":"unknown-model"}]}),None),
        ] {
          let (url,got)=crate::wire::tests::service(move |_|(200,"application/json",body.to_string())).await;
          let item=inspect(&reqwest::Client::builder().no_proxy().build().unwrap(),format!("{url}/v1"),"Local".into()).await.unwrap();
          assert_eq!(item["side"].as_str(),side);
          assert!(!got.lock().unwrap()[0].head.contains("authorization:"));
        }
    }
}
