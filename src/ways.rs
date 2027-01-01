//! OpenAI has many machines, and for the same question some of them take twice as long as others until the first word is there: 0.45 s against
//! 0.9 s, measured. A question goes where its beginning has been read before, and that is always the same here; so it is quick or slow every
//! time, for half an hour or so. The name of a group (`prompt_cache_key`) changes nothing about that, but another beginning does, even if it is
//! only a number in front of the rules. So a few numbers are tried ahead with a tiny question, and every conversation that begins goes by the
//! quickest. One that is going on keeps its number: its rules and its pictures have been read there.
use crate::ledger::{Ledger, token_cost};
use crate::log::Log;
use crate::vision::Vision;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// So many numbers are tried at the same time, and no more than so many times others, if none of them is quick.
const AT_ONCE: usize = 4;
const GOES: usize = 2;
/// Of the quickest so far so many are among them.
const AGAIN: usize = 2;
/// So many answers count, after the one for which the machine has to read the rules.
const COUNT: usize = 3;
/// What was found counts for so long. Then it is looked at again, but only when the program is used.
const STALE: Duration = Duration::from_secs(15 * 60);
/// This much slower than the best that was ever seen is as good as that.
const AS_GOOD: f64 = 1.15;
/// So long one of these answers may take.
const PATIENCE: Duration = Duration::from_secs(6);
/// So long the connection may take to be there.
const CONNECTING: Duration = Duration::from_secs(5);
/// A machine that has read the rules before says so.
const READ: u64 = 2000;

#[derive(Default, Debug)]
pub struct Ways(Mutex<State>);

#[derive(Default, Debug)]
struct State {
    /// The mark every conversation goes by, chosen by hand.
    fixed: Option<Arc<str>>,
    now: Option<Arc<str>>,
    /// What was tried last, the quickest first: the number, and its milliseconds until the first word.
    known: Vec<(u32, u64)>,
    /// The next number that has not been tried.
    next: u32,
    /// The best that was ever seen.
    best: Option<u64>,
    looked: Option<Instant>,
    busy: bool,
}

fn name(n: u32) -> Arc<str> {
    n.to_string().into()
}

/// The rules as they go out by this way.
pub fn marked(way: Option<&str>, rules: String) -> String {
    match way {
        Some(w) => format!("（{w}）\n{rules}"),
        None => rules,
    }
}

impl Ways {
    /// This mark and no other. Empty: none.
    pub fn fix(&self, name: &str) {
        self.0.lock().unwrap().fixed = Some(name.into());
    }

    /// The mark for a conversation that begins now.
    pub fn now(&self) -> Option<Arc<str>> {
        let s = self.0.lock().unwrap();
        s.fixed.clone().or_else(|| s.now.clone()).filter(|n| !n.is_empty())
    }

    /// Whether it is time to look for a quick one. Whoever is told so does it.
    fn begin(&self) -> Option<Vec<u32>> {
        let mut s = self.0.lock().unwrap();
        if s.busy || s.fixed.is_some() || s.looked.is_some_and(|t| t.elapsed() < STALE) {
            return None;
        }
        s.busy = true;
        Some(s.pick())
    }

    /// These have been tried. Some: none of them is quick, and these are next.
    fn found(&self, mut tried: Vec<(u32, u64)>, go: usize) -> Option<Vec<u32>> {
        let mut s = self.0.lock().unwrap();
        if go > 1 {
            // of the round before
            tried.extend(s.known.iter().filter(|k| !tried.iter().any(|t| t.0 == k.0)).copied().collect::<Vec<_>>());
        }
        tried.sort_by_key(|t| t.1);
        if !tried.is_empty() {
            s.known = tried;
        }
        let quickest = s.known.first().copied();
        let good = quickest.zip(s.best).is_some_and(|(q, b)| q.1 as f64 <= b as f64 * AS_GOOD);
        s.now = quickest.map(|q| name(q.0)).or(s.now.take());
        s.best = s.best.into_iter().chain(quickest.map(|q| q.1)).min();
        if quickest.is_some() && !good && go < GOES {
            return Some(s.fresh(AT_ONCE));
        }
        (s.busy, s.looked) = (false, Some(Instant::now()));
        None
    }

    /// What an earlier run of the program has found.
    fn load(&self, file: &Path) {
        let Some(v) = std::fs::read(file).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else { return };
        let mut s = self.0.lock().unwrap();
        if s.known.is_empty() && s.looked.is_none() {
            s.known = v["known"].as_array().into_iter().flatten().filter_map(|k| Some((k[0].as_u64()? as u32, k[1].as_u64()?))).collect();
            (s.next, s.best) = (v["next"].as_u64().unwrap_or(0) as u32, v["best"].as_u64());
            s.now = s.known.first().map(|k| name(k.0));
        }
    }

    fn save(&self, file: &Path) {
        let s = self.0.lock().unwrap();
        let _ = std::fs::write(file, json!({"known": s.known, "next": s.next, "best": s.best}).to_string());
    }
}

impl State {
    fn fresh(&mut self, n: usize) -> Vec<u32> {
        (0..n).map(|_| (self.next, self.next = (self.next + 1) % 1000).0).collect()
    }

    fn pick(&mut self) -> Vec<u32> {
        let mut all: Vec<u32> = self.known.iter().take(AGAIN).map(|k| k.0).collect();
        let rest = AT_ONCE - all.len();
        all.extend(self.fresh(rest));
        all
    }
}

impl Vision {
    /// Try some ways to the model, if it is time for that. `file`: where what was found is kept.
    pub async fn look_for_a_quick_way(&self, ledger: &Ledger, log: &Log, file: &Path) {
        let Some(line) = &self.line else { return };
        let ways = &self.provider.ways;
        ways.load(file);
        let Some(mut names) = ways.begin() else { return };
        let t0 = Instant::now();
        while line.number().is_none() && t0.elapsed() < CONNECTING {
            line.open();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        for go in 1.. {
            let tried = futures_util::future::join_all(names.iter().map(|&n| async move { Some((n, self.try_way(&name(n), ledger).await?)) })).await;
            let tried: Vec<_> = tried.into_iter().flatten().collect();
            log.ev("ways", json!({"go": go, "tried": tried, "ms": t0.elapsed().as_millis() as u64}));
            match ways.found(tried, go) {
                Some(next) => names = next,
                None => break,
            }
        }
        ways.save(file);
        log.ev("way", json!({"name": ways.now().as_deref(), "ms": t0.elapsed().as_millis() as u64}));
    }

    /// How long this way takes until the first word, in the middle.
    async fn try_way(&self, name: &str, ledger: &Ledger) -> Option<u64> {
        let (line, p) = (self.line.as_ref()?, &self.provider);
        let mut all = vec![];
        for _ in 0..=COUNT {
            let hold = ledger.hold(&p.model, &p.tier, 0)?;
            let mut body = self.tiny(name);
            self.fast().leave_out(&mut body);
            let (t0, mut first) = (Instant::now(), None);
            let mut a = line.ask(line.number()?, body, None).ok()?;
            let r = loop {
                let e = tokio::time::timeout(PATIENCE, a.events.recv()).await.ok()??;
                match e["type"].as_str().unwrap_or("") {
                    "response.completed" | "response.incomplete" => break e["response"].clone(),
                    "response.failed" | "error" => return None,
                    k if k.ends_with(".delta") => drop(first.get_or_insert_with(|| t0.elapsed().as_millis() as u64)),
                    _ => {}
                }
            };
            let usage = &r["usage"];
            hold.settle(token_cost(&p.model, &p.price, r["service_tier"].as_str().unwrap_or(""), usage), json!({"model": p.model, "way": name, "usage": usage}));
            if usage["input_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) > READ {
                all.extend(first);
            }
            if all.len() == COUNT {
                break;
            }
        }
        all.sort_unstable();
        all.get(all.len() / 2).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn more_are_tried_as_long_as_none_is_quick() {
        let w = Ways::default();
        assert_eq!((w.now(), w.begin()), (None, Some(vec![0, 1, 2, 3])));
        assert_eq!(w.begin(), None, "one look at a time");
        // nobody knows yet what quick is, so there is a second go
        assert_eq!(w.found(vec![(0, 900), (1, 600), (3, 880)], 1), Some(vec![4, 5, 6, 7]));
        assert_eq!(w.now().as_deref(), Some("1"), "the best so far counts at once");
        assert_eq!(w.found(vec![(4, 700), (5, 450)], 2), None);
        assert_eq!((w.now().as_deref(), w.begin()), (Some("5"), None));
        // later the best two are looked at again, and two new ones
        let later = |w: &Ways| w.0.lock().unwrap().looked = None;
        later(&w);
        assert_eq!(w.begin(), Some(vec![5, 1, 8, 9]));
        assert_eq!(w.found(vec![(5, 480), (1, 620), (8, 900), (9, 800)], 1), None, "as good as the best that was ever seen");
        // when it has become slow, another one takes its place
        later(&w);
        assert_eq!(w.begin(), Some(vec![5, 1, 10, 11]));
        assert_eq!(w.found(vec![(5, 900), (1, 610), (10, 700), (11, 800)], 1), Some(vec![12, 13, 14, 15]));
        assert_eq!(w.found(vec![(12, 460)], 2), None);
        assert_eq!(w.now().as_deref(), Some("12"));
        // nothing came back: it stays as it was
        later(&w);
        w.begin();
        assert_eq!(w.found(vec![], 1), None);
        assert_eq!(w.now().as_deref(), Some("12"));
        // the next run of the program knows it
        let file = std::env::temp_dir().join(format!("sayhand-ways-{}.json", std::process::id()));
        w.save(&file);
        let next = Ways::default();
        next.load(&file);
        std::fs::remove_file(&file).unwrap();
        assert_eq!((next.now().as_deref(), next.begin()), (Some("12"), Some(vec![12, 1, 18, 19])));
        // by hand
        next.fix("mine");
        assert_eq!((next.now().as_deref(), next.begin()), (Some("mine"), None));
        next.fix("");
        assert_eq!((next.now(), next.begin()), (None, None));
    }
}
