//! Switch once, only after a previously healthy local service goes offline.
//! Consent binds both URLs and both models. Never replay a failed user request.
use super::*;
use crate::{accounts::{Accounts, Side}, app::App, prompts, ui::{Front,t}};
use anyhow::{Result,ensure};
use std::sync::Arc;

fn file(a:&Accounts, side:Side) -> std::path::PathBuf {
    a.0.0.join(format!("fallback-{}.json",side.name()))
}
fn read(a:&Accounts, side:Side) -> Value {
    prompts::read_text(&file(a,side)).ok().and_then(|b|serde_json::from_str(&b).ok()).unwrap_or(Value::Null)
}
fn pair(state:&Value,side:Side,to:&str)->Option<Value>{
    let k=side.name();
    let services=state["services"].as_array()?;
    let entry=|id:&str| {
        let s=services.iter().find(|s|s["id"]==id && s["local"].is_string() && s[k].as_str().is_some_and(|m|!m.is_empty()))?;
        Some(json!({"id":id,"kind":s["local"],"url":s["url"],"model":s[k]}))
    };
    let from=entry(state["service"][k].as_str()?)?;
    let target=entry(to)?;
    if from["url"]==target["url"] {return None;}
    Some(json!({"from":from,"to":target}))
}

fn tested(side:Side,target:&Value)->bool {
    let (Some(url),Some(model))=(target["url"].as_str(),target["model"].as_str()) else {return false};
    match side {
        Side::Work=>crate::probe::kept(url,model).is_some(),
        Side::Hear=>crate::hearing::kept(url,model).is_some()
    }
}

pub fn set(a:&Accounts,side:Side,to:&str)->Result<()> {
    let rule=if to.is_empty(){Value::Null}else{
        let rule=pair(&a.state(&[]),side,to).ok_or_else(||anyhow::anyhow!("请先选择两个不同的本地服务"))?;
        ensure!(tested(side,&rule["to"]),"请先测试备用模型并保存");
        rule
    };
    prompts::write_text(&file(a,side),&rule.to_string())
}

pub fn selected(a:&Accounts,state:&Value,side:Side)->String {
    let rule=read(a,side);
    let id=rule["to"]["id"].as_str().unwrap_or_default();
    if pair(state,side,id).as_ref()==Some(&rule){id.into()}else{String::new()}
}

#[derive(Default)]
struct Watch { rule:Value, armed:bool, misses:u8 }
impl Watch {
 fn due(&mut self,rule:&Value,healthy:bool,backup:bool)->bool {
    if self.rule!=*rule { *self=Self{rule:rule.clone(),..Default::default()}; }
    if healthy {self.armed=true;self.misses=0;return false}
    if !self.armed {return false}
    self.misses=self.misses.saturating_add(1);
    self.misses>=2 && backup
 }
}

pub async fn monitor(app:Arc<App>) {
    let mut watches=[Watch::default(),Watch::default()];
    let mut generation=super::codex::generation();
    loop {
        tokio::time::sleep(Duration::from_secs(10)).await;
        let accounts=app.accounts();
        let next=super::codex::generation();
        if next!=generation {
            generation=next;
            let state=accounts.state(&[]);
            if state["services"].as_array().is_some_and(|rows|rows.iter().any(|s|
                s["local"]=="codexpp" && (state["service"]["work"]==s["id"] || state["service"]["hear"]==s["id"]))) {
                app.changed(false);
            }
        }
        for side in [Side::Work,Side::Hear] {
            let w=&mut watches[side as usize];
            let rule=read(&accounts,side);
            let Some(to)=rule["to"]["id"].as_str() else {*w=Watch::default();continue};
            if pair(&accounts.state(&[]),side,to).as_ref()!=Some(&rule) {*w=Watch::default();continue}
            let health=local_services(false).await;
            let ready=|k:&str|health["services"].as_array().is_some_and(|rows|rows.iter().any(|s|s["status"]=="ready" && s["url"]==rule[k]["url"] && s["id"]==rule[k]["kind"]));
            if !w.due(&rule,ready("from"),ready("to")) || crate::settings_window::is_open() || !tested(side,&rule["to"]) {continue}
            let target=&rule["to"];
            let (Some(url),Some(model),Some(local))=(target["url"].as_str(),target["model"].as_str(),target["kind"].as_str()) else {continue};
            let (Ok(http),Some(key))=(crate::vision::client(),credential(local,url)) else {continue};
            let auth=crate::auth::Auth::Key(key);
            let list=match side {
                Side::Work=>crate::offers::for_work(&http,url,Some(&auth)).await,
                Side::Hear=>crate::offers::for_speech(&http,url,Some(&auth)).await
            };
            if !list.iter().any(|m|m.id==model) || crate::settings_window::is_open() || read(&accounts,side)!=rule || pair(&accounts.state(&[]),side,to).as_ref()!=Some(&rule){continue}
            if accounts.pick(side,to).is_ok() {
                *w=Watch::default();
                let _=set(&accounts,side,"");
                app.changed(false);
                app.ball.told(Front::Note(t(format!("已切换备用模型 {model}"),format!("Switched to backup {model}"))));
            }
        }
    }
}

#[cfg(test)]
mod tests{
 use super::*;
 #[test]
 fn requires_an_online_transition_and_two_misses(){
    let mut watch=Watch::default();
    let r=json!(1);
    assert!(!watch.due(&r,false,true));
    assert!(!watch.due(&r,false,true));
    assert!(!watch.due(&r,true,true));
    assert!(!watch.due(&r,false,true));
    assert!(!watch.due(&r,false,false));
    assert!(watch.due(&r,false,true));
    assert!(!watch.due(&json!(2),false,true));
 }
 #[test]
 fn only_separate_local_services_with_a_saved_model_qualify(){
    let mut s=json!({"service":{"work":"a","hear":"a"},"services":[{"id":"a","local":"magpie","work":"x","hear":"x","url":"a"},{"id":"b","local":"codexpp","work":"y","url":"b"}]});
    assert!(pair(&s,Side::Work,"b").is_some());
    assert!(pair(&s,Side::Hear,"b").is_none());
    assert!(pair(&s,Side::Work,"a").is_none());
    s["services"][1]["local"]=Value::Null;
    assert!(pair(&s,Side::Work,"b").is_none());
 }
}
