//! Which models a service has, so that the user can pick one instead of looking up its name. It is only read, which costs nothing anywhere.
//! Whatever goes wrong, there is no list, and the name is typed.
//!
//! Left out is only what the service itself says is made for something else. Most tell nothing but the names; then all of them are offered,
//! and those that sound like something else come last. Whether a model really can do it is found out by trying, see `probe` and `hearing`.
use crate::auth::Auth;
use crate::key::Safe;
use crate::probe::{keep_in, kept_in};
use crate::wire::{self, Format, Manner};
use anyhow::{Context, Result};
use reqwest::{Url, header::HeaderValue};
use serde_json::Value;
use std::cmp::Reverse;
use std::collections::HashSet;
use std::time::Duration;

/// Somebody looks at the window and waits.
const PATIENCE: Duration = Duration::from_secs(5);
const PAGES: usize = 10;
/// Magpie lists chat models alone unless `kind` asks for the kinds that do not chat. These are the two SayHand uses.
const MAGPIE_KINDS: &str = "chat,transcription";
/// How long a service has to say it is Magpie before the list is asked for in the old way.
const HELLO_PATIENCE: Duration = Duration::from_millis(1500);

/// Made for something else than working on a screen. `type`: as Together calls them.
const NO_WORKER: [&str; 11] = ["image", "embedding", "embeddings", "rerank", "moderation", "video", "transcribe", "transcription", "audio", "tts", "speech"];
/// Words in names that say the same. They only decide about the order.
const WRITES_DOWN: [&str; 7] = ["transcribe", "transcription", "whisper", "asr", "stt", "paraformer", "sensevoice"];
const SOUNDS: [&str; 4] = ["speech", "audio", "realtime", "live"];
const ELSE: [&str; 18] = ["embed", "embedding", "embeddings", "rerank", "reranker", "moderation", "tts", "image", "images", "imagen", "dall", "flux", "seedream", "sora", "veo", "video", "seedance", "translate"];

/// A list, and how it is told page by page.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pages {
    /// All at once, or each one begins after the last name of the one before (Anthropic).
    Cursor,
    /// By their numbers (阿里云百炼).
    Numbers,
}

/// A model that can be chosen. `id`: what it is asked for by. `full`: what the service calls it, where the id leaves out which version it is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Offer {
    pub id: String,
    pub full: String,
    pub capability: &'static str,
}

const FULL: &str = "full";

/// Remember what the service calls this model, to show it. Empty: its id says everything.
pub fn keep(url: &str, model: &str, full: &str) -> Result<()> {
    keep_in(Safe::usual().context("找不到用户文件夹")?.folder(), FULL, url, model, &full)
}

/// None: the service has not been asked yet. The same id may be a newer version by now.
pub fn kept(url: &str, model: &str) -> Option<String> {
    kept_in(Safe::usual()?.folder(), FULL, url, model)
}

/// The names of all the models there, as the service sorts them.
pub async fn models(http: &reqwest::Client, written: &str, auth: Option<&Auth>) -> Vec<String> {
    all(http, written, auth).await.into_iter().map(|m| m.id).collect()
}

/// All of them, whatever they are made for.
pub async fn all(http: &reqwest::Client, written: &str, auth: Option<&Auth>) -> Vec<Offer> {
    told(http, written, auth).await.into_iter().map(|m| Offer { id: m.id, full: m.full, capability: "" }).collect()
}

pub fn catalog_sides(rows:&[Value])->(bool,bool) {
    let all:Vec<_>=rows.iter().filter_map(read).collect();
    (all.iter().any(can_work),all.iter().any(can_hear))
}
fn can_work(m:&Told)->bool {
    ![m.sees, m.calls, m.writes].contains(&Some(false)) && !NO_WORKER.contains(&m.kind.as_str())
}
fn can_hear(m:&Told)->bool {
    ![m.hears, m.writes].contains(&Some(false)) && !NO_WORKER[..6].contains(&m.kind.as_str()) && m.kind != "tts"
}

/// Those that may be able to work on a screen, the likely ones first.
pub async fn for_work(http: &reqwest::Client, written: &str, auth: Option<&Auth>) -> Vec<Offer> {
    let able = can_work;
    sorted(told(http, written, auth).await.into_iter().filter(able), false, |name| [&ELSE[..], &SOUNDS, &WRITES_DOWN].iter().any(|w| named(name, w)) as u8)
}

/// Those that may be able to write down what is said, the likely ones first.
pub async fn for_speech(http: &reqwest::Client, written: &str, auth: Option<&Auth>) -> Vec<Offer> {
    let able = can_hear;
    sorted(told(http, written, auth).await.into_iter().filter(able), true, |name| match () {
        _ if named(name, &WRITES_DOWN) => 0,
        _ if named(name, &ELSE) => 3,
        _ if named(name, &SOUNDS) => 1,
        _ => 2,
    })
}

fn sorted(all: impl Iterator<Item = Told>, speech: bool, rank: impl Fn(&str) -> u8) -> Vec<Offer> {
    let mut all: Vec<_> = all.map(|m| ((rank(&m.id), bits(&m.id), m.id.clone()), m)).collect();
    all.sort_by(|a, b| a.0.cmp(&b.0));
    all.into_iter().map(|(_, m)| {
        let capability = if speech {
            match m.kind.as_str() {
                "transcription" | "transcribe" => "asr",
                "realtime" if m.hears == Some(true) => "live",
                _ if m.hears == Some(true) => "audioIn",
                _ => "unknown",
            }
        } else {
            match (m.sees, m.calls) {
                (Some(true), Some(true)) => "visionTools",
                (Some(true), _) => "visionOnly",
                (_, Some(true)) => "toolsOnly",
                _ => "unknown",
            }
        };
        Offer { id: m.id, full: m.full, capability }
    }).collect()
}

/// The name, if there is a number in it that the id does not have: "deepseek-flash" is "DeepSeek-V4.1-Flash" there. Otherwise it is only the
/// same in other letters.
fn fuller(id: &str, name: &str) -> String {
    let numbers = |s: &str| s.split(|c: char| !c.is_ascii_digit()).filter(|n| !n.is_empty()).map(String::from).collect::<HashSet<_>>();
    if numbers(name).is_subset(&numbers(id)) { String::new() } else { name.split_whitespace().collect::<Vec<_>>().join(" ") }
}

/// A part of a name. What belongs together stands together, and of two versions the higher one comes first.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Bit {
    Number(Reverse<Vec<u64>>),
    Word(String),
}

fn bits(name: &str) -> Vec<Bit> {
    let name = name.to_lowercase();
    let (mut out, mut rest) = (vec![], name.as_str());
    while let Some(first) = rest.chars().next() {
        let number = first.is_ascii_digit();
        // 6.1 is one number, and the dot at the end of a word none
        let ends = |(i, c): &(usize, char)| if number { !c.is_ascii_digit() && !(*c == '.' && rest[i + 1..].starts_with(|c: char| c.is_ascii_digit())) } else { c.is_ascii_digit() };
        let (bit, left) = rest.split_at(rest.char_indices().find(ends).map_or(rest.len(), |(i, _)| i));
        out.push(if number { Bit::Number(Reverse(bit.split('.').map(|n| n.parse().unwrap_or(u64::MAX)).collect())) } else { Bit::Word(bit.into()) });
        rest = left;
    }
    out
}

fn named(id: &str, words: &[&str]) -> bool {
    id.to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|w| words.contains(&w))
}

/// What a service tells about one of its models. None: nothing.
#[derive(Clone, Debug, Default, PartialEq)]
struct Told {
    id: String,
    full: String,
    kind: String,
    sees: Option<bool>,
    hears: Option<bool>,
    writes: Option<bool>,
    calls: Option<bool>,
}

fn read(m: &Value) -> Option<Told> {
    let Some(id) = m.as_str().or_else(|| ["id", "model", "name"].iter().find_map(|k| m[*k].as_str())).map(str::trim).filter(|id| !id.is_empty()) else { return None };
    let list = |v: &Value| v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_lowercase)).collect::<Vec<_>>());
    let has = |l: &Option<Vec<String>>, words: &[&str]| l.as_ref().filter(|l| !l.is_empty()).map(|l| l.iter().any(|x| words.contains(&x.as_str())));
    // OpenRouter, DeepSeek, 阿里云百炼, Magpie
    let goes_in = [&m["architecture"]["input_modalities"], &m["input_modalities"], &m["modalities"]["input"], &m["inference_metadata"]["request_modality"]].into_iter().find_map(list);
    let comes_out = [&m["architecture"]["output_modalities"], &m["output_modalities"], &m["modalities"]["output"], &m["inference_metadata"]["response_modality"]].into_iter().find_map(list);
    let can = &m["capabilities"];
    // Magpie names the endpoints in `native_endpoints`; its speech-to-text models are listed only when asked for by kind.
    let endpoints = list(&m["native_endpoints"]).unwrap_or_default();
    let transcribes = endpoints.iter().any(|e| e.ends_with("/audio/transcriptions"))
        || ["task","type","pipeline_tag"].iter().any(|k|matches!(m[*k].as_str(),Some("asr"|"stt"|"automatic-speech-recognition"|"speech-to-text"|"transcription"|"transcribe")))
        || can["transcription"]==true;
    Some(Told {
        id: id.into(),
        // Anthropic, Gemini; all the others
        full: ["display_name", "name"].iter().find_map(|k| m[*k].as_str()).map_or(String::new(), |name| fuller(id, name)),
        kind: if transcribes { "transcription".into() } else { m["type"].as_str().unwrap_or("").to_lowercase() },
        // Kimi, Anthropic, Mistral
        sees: has(&goes_in, &["image", "vision"]).or(m["supports_image_in"].as_bool()).or(can["image_input"]["supported"].as_bool()).or(can["vision"].as_bool()),
        hears: if transcribes { Some(true) } else { has(&goes_in, &["audio"]).or(can["audio_input"].as_bool()) },
        writes: has(&comes_out, &["text"]).or(can["completion_chat"].as_bool()),
        calls: has(&list(&m["supported_parameters"]), &["tools"]).or(has(&list(&m["features"]), &["function-calling"])).or(can["function_calling"].as_bool()),
    })
}

/// Where Magpie says its name: the root of the service, not below the versioned part.
fn hello_url(written: &str) -> Option<Url> {
    let written = written.trim();
    let plain = written.strip_prefix("wss://").map(|r| format!("https://{r}")).or(written.strip_prefix("ws://").map(|r| format!("http://{r}"))).unwrap_or(written.into());
    let full = plain.split(['?', '#']).next().unwrap_or(&plain).trim_end_matches('/');
    let bare = ["/audio/transcriptions", "/tools/asr", "/realtime"].iter().find_map(|e| full.strip_suffix(e)).unwrap_or(&plain);
    let (base, _) = wire::base(bare).ok()?;
    let mut url = base.clone();
    let path = base.path().trim_end_matches('/');
    let prefix = path.strip_suffix("/v1").unwrap_or(path);
    url.set_path(&format!("{prefix}/api/hello"));
    url.set_query(None);
    Some(url)
}

/// Magpie answers `/api/hello` with its name. Only it is asked for the kinds that do not chat; every other service keeps its own list.
async fn is_magpie(http: &reqwest::Client, written: &str, auth: Option<&HeaderValue>) -> bool {
    let Some(url) = hello_url(written) else { return false };
    let ask = async {
        let r = Manner::new(Format::Chat).signed(http.get(url), auth).send().await.ok()?;
        let v: Value = r.json().await.ok()?;
        Some(v["name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case("magpie")))
    };
    tokio::time::timeout(HELLO_PATIENCE, ask).await.ok().flatten().unwrap_or(false)
}

async fn told(http: &reqwest::Client, written: &str, auth: Option<&Auth>) -> Vec<Told> {
    let header = match auth {
        Some(a) => a.header().await.ok(),
        None => None,
    };
    let mut got = vec![];
    // what has come until then is better than nothing
    let _ = tokio::time::timeout(PATIENCE, async {
        let lists = places(written);
        for (pages, address) in &lists {
            fill(&mut got, http, *pages, address.clone(), header.as_ref()).await;
            if !got.is_empty() {
                break;
            }
        }
        // Magpie's own rows name their native endpoints; only such a service is asked for the kinds that do not chat.
        if got.iter().any(|m| m["native_endpoints"].is_array()) && is_magpie(http, written, header.as_ref()).await {
            let normal = got.clone();
            got.clear();
            for (pages, address) in &lists {
                let mut address = address.clone();
                let _ = address.query_pairs_mut().append_pair("kind", MAGPIE_KINDS);
                fill(&mut got, http, *pages, address, header.as_ref()).await;
                if !got.is_empty() {
                    return;
                }
            }
            // A Magpie without `kind`, or a gateway that refused it, still has the old list.
            got = normal;
        }
    })
    .await;
    let mut seen = HashSet::new();
    got.iter().filter_map(read).filter(|m| seen.insert(m.id.clone())).collect()
}

async fn fill(got: &mut Vec<Value>, http: &reqwest::Client, pages: Pages, address: Url, auth: Option<&HeaderValue>) {
    let anthropic = address.as_str().to_lowercase().contains("anthropic");
    let manner = Manner::new(if anthropic { Format::Messages } else { Format::Chat });
    let mut after = String::new();
    for n in 1..=PAGES {
        let mut url = address.clone();
        match pages {
            Pages::Numbers => drop(url.query_pairs_mut().append_pair("page_no", &n.to_string()).append_pair("page_size", "100")),
            Pages::Cursor if anthropic => drop(url.query_pairs_mut().append_pair("limit", "1000")),
            Pages::Cursor => {}
        }
        if !after.is_empty() {
            url.query_pairs_mut().append_pair("after_id", &after);
        }
        let Ok(r) = manner.signed(http.get(url), auth).send().await.and_then(|r| r.error_for_status()) else { return };
        let Ok(v) = r.json::<Value>().await else { return };
        let Some(some) = [&v["data"], &v["models"], &v["output"]["models"], &v].into_iter().find_map(Value::as_array).filter(|a| !a.is_empty()) else { return };
        got.extend(some.iter().cloned());
        let more = match pages {
            Pages::Numbers => v["output"]["total"].as_u64().is_some_and(|t| (got.len() as u64) < t),
            Pages::Cursor => v["has_more"] == true && v["last_id"].as_str().is_some_and(|l| l != std::mem::replace(&mut after, l.into())),
        };
        if !more {
            return;
        }
    }
}

/// Where the list may be, the likeliest first. All of these are at the service the user has entered: the key goes nowhere else.
fn places(written: &str) -> Vec<(Pages, Url)> {
    let written = written.trim();
    // the list of a service on a line is not on the line
    let plain = written.strip_prefix("wss://").map(|r| format!("https://{r}")).or(written.strip_prefix("ws://").map(|r| format!("http://{r}"))).unwrap_or(written.into());
    let full = plain.split(['?', '#']).next().unwrap_or(&plain).trim_end_matches('/');
    let bare = ["/audio/transcriptions", "/tools/asr", "/realtime"].iter().find_map(|e| full.strip_suffix(e)).unwrap_or(&plain);
    let Ok((base, _)) = wire::base(bare) else { return vec![] };
    let at = |path: &str| {
        let mut url = base.clone();
        url.set_path(path);
        url.set_query(None);
        url
    };
    let mut roots = wire::roots(&base);
    let mut out = vec![];
    if base.host_str().is_some_and(|h| h.ends_with(".aliyuncs.com")) {
        out.push((Pages::Numbers, at("/api/v1/models")));
        if base.path().contains("/api-ws/") {
            roots = vec![at("/compatible-mode/v1")];
        }
    }
    if let Some((before, _)) = base.path().split_once("/anthropic") {
        // some have Anthropic's language in a place of its own, and only one list
        roots.extend(wire::roots(&at(before)));
    }
    out.extend(roots.iter().filter_map(|r| Some((Pages::Cursor, Url::parse(&wire::under(r, "models")).ok()?))));
    out
}

/// Up to three names that are written much like this one.
pub fn alike(name: &str, all: &[String]) -> Vec<String> {
    let bare = |s: &str| s.rsplit('/').next().unwrap_or(s).to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect::<Vec<_>>();
    let mine = bare(name);
    // how many letters have to be changed
    let far = |a: &[char], b: &[char]| {
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, x) in a.iter().enumerate() {
            let mut before = std::mem::replace(&mut row[0], i + 1);
            for (j, y) in b.iter().enumerate() {
                let here = (before + (x != y) as usize).min(row[j] + 1).min(row[j + 1] + 1);
                before = std::mem::replace(&mut row[j + 1], here);
            }
        }
        row[b.len()]
    };
    let mut near: Vec<(usize, &String)> = all.iter().map(|m| (far(&mine, &bare(m)), m)).filter(|(d, m)| *d <= mine.len().max(4) / 2 || bare(m).starts_with(&mine)).collect();
    near.sort_by_key(|(d, m)| (*d, m.len()));
    near.into_iter().take(3).map(|(_, m)| m.clone()).collect()
}

#[cfg(test)]
#[path = "offers_tests.rs"]
mod tests;
