//! What the user is about to want, guessed while they are still talking. Only with OpenAI and an API key, if `model.ultra` says so.
//!
//! When the key goes down the screen is sent ahead, into a small conversation of its own that knows nothing but how to guess. Every time new
//! words are written down it is asked what is to be done, on one of a few connections, and answers with lines of plain text: what can be done
//! whatever follows (`now`), what is right if this was all (`end`), and that only the name of a thing is missing (`name`). For that all names on
//! the screen have been read here, with their places, while the user began to speak: when one of them is said, nobody has to be asked any more. If
//! the user has fallen silent it is pressed at once; if they go on, the pointer goes there and the next guess decides. As long as something has
//! been said that is not written down yet, nothing is pressed that a later guess has not said again: it may have been "哦不".
//! Where a model listens all the time there is no key. There the screen is sent with the first words, before anybody has judged whom they are
//! for, unless people have just been talking to each other; from the moment they are taken for ours it goes on in the same way. Without such a
//! model every word counts, and whoever guesses is told that it may have been for somebody else.
//! What will only appear with the step, such as an entry of the list that it opens, can be named instead of pointed at: the program waits until
//! these words are newly there, reads where, and presses them (`Action::ClickText`).
//! A guess that counts is carried out like any other answer: whoever wants to do something first wins, a target that has changed is not
//! pressed, and the long conversation sees what was done with its next question.
use super::*;
use crate::action::Way;
use crate::conversation::Line;
use crate::ledger::token_cost;
use crate::vision::data_url;
use crate::screen_text::{self, Letter, Line as Text, plain};
use anyhow::Result;
use std::collections::BTreeSet;
use tokio::sync::watch;

/// Several answers at a time come sooner over several connections.
const LINES: usize = 3;
/// Whoever has said less than that has not said anything yet.
const LETTERS: usize = 2;
/// Of so many questions the answers are still of interest.
const FORGOTTEN: usize = 8;
/// So long a connection may take to be there.
const CONNECTING: Duration = Duration::from_secs(4);
/// So quiet, measured by the loudest sound so far, or by itself, that nobody is speaking.
const LOUD: f32 = 0.12;
const ROOM: f32 = 0.01;
/// Between two words there is less silence than this.
const HUSH: Duration = Duration::from_millis(280);
/// So many letters after a name change nothing: 用量吧.
const AFTER: usize = 1;
/// The words come in bits. No more than this lies between those that belong together.
const LAST_OF_THEM: Duration = Duration::from_millis(120);
/// Whoever has read so many more letters and says the same has seen that nobody has changed their mind.
const CLEAR: usize = 2;
const LOOK_EVERY: Duration = Duration::from_millis(120);
/// The next words may still come, where nobody holds a key.
const BETWEEN_WORDS: Duration = Duration::from_millis(1200);
/// A picture from the sentence that is being said is good for so long, whatever moves on the screen meanwhile. Every new one has to be read
/// first, and guesses wait for that. What is pressed is compared with the screen anyway.
const STILL_GOOD: Duration = Duration::from_secs(2);
/// So long after the end of a task the screen shows what has come of it.
const LEFT_ALONE: Duration = Duration::from_millis(500);
const MOST_TOKENS: u32 = 160;
/// After so many answers in a row that name no step nobody guesses any more until the next sentence. This one is long or no order, and whoever
/// knows the whole conversation answers it.
const IN_VAIN: usize = 3;
/// The first few letters name no step in any sentence, so what is guessed from fewer than that says nothing about it.
const ENOUGH: usize = 6;
/// Of what was said before, these are the last ones: "do nothing for now" comes right before the sentence that it is about.
const EARLIER_WORDS: usize = 160;
/// Whoever has been silent for so long may speak more softly the next time.
const ANEW: Duration = Duration::from_secs(2);
/// Whoever has said so many letters in one go is telling something, and that is for whoever knows the whole conversation.
const A_LOT: usize = 60;

#[derive(Clone, Debug, PartialEq)]
pub enum When {
    Now,
    End,
    /// Something is to be pressed in this way; only its name is still missing.
    Name(Way),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Guess {
    pub when: When,
    /// On the picture that was sent. Empty: there is something to say and nothing to do.
    pub steps: Vec<Action>,
    /// How much had been heard when this was first said.
    pub since: usize,
}

pub enum GuessEv {
    /// What is written on the picture with this number.
    Read(Vec<Text>),
    Line(String),
    Over { ms: u64, usd: f64 },
    Failed(String),
}

/// Where a guess goes on from: the connection, the answer, and its lane. None: it could not be sent.
type Place = Option<(u64, String, String)>;

struct Seen {
    frame: Arc<Frame>,
    foreground: u64,
    size: (u32, u32),
    /// One for each connection; nothing yet: it is on its way.
    places: Vec<watch::Receiver<Option<Place>>>,
    /// Counts the pictures.
    number: u64,
    texts: Vec<Text>,
    at: Instant,
    /// The task then, and how many steps it had taken.
    steps: (u64, usize),
}

#[derive(Clone)]
pub(super) struct Asked {
    pub t0: Instant,
    pub task: u64,
    pub heard: usize,
    pub steps: usize,
    pub basis: Basis,
    pub size: (u32, u32),
}

pub(super) struct Guesser {
    lines: Vec<Line>,
    rules: String,
    turn: usize,
    seen: Option<Seen>,
    asked: BTreeMap<u64, Asked>,
    kept: Vec<(u64, Asked, Guess)>,
    aimed: Option<(i32, i32)>,
    looked: Instant,
    /// When the last words came, and when the first ones of this sentence.
    heard: Instant,
    began: Instant,
    /// The loudest sound since the key went down, and since when nobody has been speaking.
    loudest: f32,
    quiet: Option<Instant>,
    /// The answers that came from here.
    ours: BTreeSet<u64>,
    going: Option<Going>,
    /// The sentence that is being said: its task, and where it begins.
    sentence: (u64, usize),
    /// What was asked once there were enough letters of it, in this order, and whether the answer has named a step. None: it is not over.
    told: BTreeMap<u64, Option<bool>>,
    /// Since when nobody has been at work in this task, and how many steps it had taken by then.
    rest: Option<(u64, usize, Instant)>,
}

/// The guess that is being carried out. Whoever has heard more by now writes the same steps again and some more, and those are done as well.
#[derive(Clone)]
struct Going {
    flight: u64,
    /// What it was decided on.
    from: Asked,
    /// As they were written.
    steps: Vec<Action>,
}

impl Guesser {
    pub fn new(cfg: &Config, vision: &Vision, log: &Log) -> Option<Self> {
        if !cfg.model.ultra || !cfg.model.guess || cfg.provider.api != crate::config::Api::OpenAi || vision.auth.plan().is_some() {
            return None;
        }
        let rules = std::env::var("SAYHAND_GUESS").ok().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_else(|| include_str!("../defaults/prompts/openai/guess.md").into());
        let rules = crate::prompts::pick(&rules, &[(crate::prompts::STREAMED, !cfg.whole())]);
        let lines = (0..LINES).map(|_| Line::new(&cfg.provider.at("responses"), vision.auth.clone(), log.clone())).collect();
        Some(Self { lines, rules, turn: 0, seen: None, asked: BTreeMap::new(), kept: vec![], aimed: None, looked: Instant::now(), heard: Instant::now(), began: Instant::now(), loudest: 0.0, quiet: None, ours: BTreeSet::new(), going: None, sentence: (0, 0), told: BTreeMap::new(), rest: None })
    }

    #[cfg(test)]
    pub fn newest(&self) -> Option<u64> {
        self.asked.keys().last().copied()
    }

    /// How many pictures have been sent ahead.
    #[cfg(test)]
    pub fn looks(&self) -> u64 {
        self.seen.as_ref().map_or(0, |s| s.number)
    }

    /// So much time goes by.
    #[cfg(test)]
    pub fn later(&mut self, by: Duration) {
        [&mut self.looked, &mut self.heard, &mut self.began].into_iter().chain(self.seen.as_mut().map(|s| &mut s.at)).chain(self.rest.as_mut().map(|r| &mut r.2)).for_each(|t| *t -= by);
    }

    /// It has been tried often enough with this sentence.
    fn in_vain(&self) -> bool {
        self.told.values().rev().flatten().take_while(|&&named| !named).count() >= IN_VAIN
    }

    /// The connections are there before they are needed.
    pub fn open(&self) {
        self.lines.iter().filter(|l| l.number().is_none()).for_each(Line::open);
    }
}

/// One step as it is written: `click 12 34`. Places are on the picture. Not all there are: a guess holds nothing down and is never done.
fn step(text: &str) -> Option<Action> {
    let allowed = |a: &Action| matches!(a, Action::Click { .. } | Action::DoubleClick { .. } | Action::RightClick { .. } | Action::ClickText { .. } | Action::Scroll { .. } | Action::OpenApp { .. } | Action::Hotkey { .. } | Action::Type { .. });
    Action::from_line(text).filter(allowed)
}

const VERBS: [&str; 7] = ["click ", "double ", "right ", "scroll ", "open ", "key ", "type "];

/// Steps in a row; the first one is to be done on this picture, so its place has to be known. A semicolon in a text that is to be typed is no end
/// of a step. What comes after one that cannot be read is left out.
fn steps(text: &str) -> Vec<Action> {
    let mut parts: Vec<String> = vec![];
    for p in text.split([';', '；']) {
        match parts.last_mut() {
            Some(last) if !VERBS.iter().any(|v| p.trim_start().starts_with(v)) => *last += &format!(";{p}"),
            _ => parts.push(p.into()),
        }
    }
    let first = |i: usize, a: &Action| i == 0 && matches!(a, Action::ClickText { .. });
    parts.iter().enumerate().map_while(|(i, p)| step(p).filter(|a| !first(i, a))).collect()
}

/// One line of the answer. None: it says nothing that could be used.
pub fn read(line: &str) -> Option<Guess> {
    let (head, rest) = line.trim().split_once([':', '：'])?;
    let (head, rest) = (head.trim(), rest.trim());
    let when = match head.to_lowercase().as_str() {
        "now" => When::Now,
        "end" => When::End,
        "name" => {
            return Some(Guess { when: When::Name(Way::read(rest)?), steps: vec![], since: 0 });
        }
        _ => return None,
    };
    if rest == "answer" {
        return (when == When::End).then_some(Guess { when, steps: vec![], since: 0 });
    }
    Some(Guess { when, steps: steps(rest), since: 0 }).filter(|g| !g.steps.is_empty())
}

/// Only what is heard, not how it is written down.
fn bare(words: &str) -> String {
    words.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// Whether it was understood in the middle of a number: 乘以四 may still become 四十六. First: it ends with a number, and nothing has come after
/// it. Second: the number has gone on since.
pub(super) fn in_a_number(then: &str, since: &str) -> (bool, bool) {
    const DIGITS: &str = "零〇一二两三四五六七八九十百千万亿";
    let digit = |c: char| c.is_ascii_digit() || DIGITS.contains(c);
    let (mut back, mut on) = (then.chars().rev().filter(|c| c.is_alphanumeric()), since.chars().filter(|c| c.is_alphanumeric()));
    let (last, before, next) = (back.next(), back.next(), on.next());
    // 三点 may become 三点半 or 三点四十
    let ends = last.is_some_and(digit) || last == Some('点') && before.is_some_and(digit);
    (ends && next.is_none(), ends && next.is_some_and(|c| digit(c) || "点半".contains(c)))
}

/// The place that these words name: where the longest piece stands that they share with something on the screen, if it is long enough to mean
/// something, two Chinese letters or four others. None: there is none, or more than one, or they go on after it: 用量旁边那个 is not 用量.
fn which(said: &str, all: &[Text]) -> Option<(f64, f64)> {
    let said: Vec<char> = plain(said).collect();
    let (mut most, mut found): (usize, Vec<(bool, &[Letter])>) = (0, vec![]);
    for line in all {
        for from in 0..line.len() {
            let longest = (0..said.len()).map(|i| line[from..].iter().zip(&said[i..]).take_while(|(a, b)| a.c == **b).count()).max().unwrap_or(0);
            if longest == 0 || longest < most {
                continue;
            }
            if longest > most {
                (most, found) = (longest, vec![]);
            }
            found.push((longest == line.len(), &line[from..from + longest]));
        }
    }
    // one that was named in full comes before one that only begins in the same way
    let whole = found.iter().any(|f| f.0);
    let mut pieces = found.iter().filter(|f| f.0 == whole).map(|f| f.1);
    let one = pieces.next().filter(|_| pieces.next().is_none())?;
    let end = said.windows(most).rposition(|w| w.iter().zip(one).all(|(a, b)| *a == b.c))? + most;
    let enough = if one.iter().any(|l| l.c as u32 > 0x2e80) { 2 } else { 4 };
    let ([first, .., last] | [first @ last]) = one else { return None };
    (most >= enough && said.len() - end <= AFTER).then_some(((first.at.0 + last.at.0) / 2.0, (first.at.1 + last.at.1) / 2.0))
}

/// Both do the same at the same place.
pub(super) fn alike(a: &Action, b: &Action) -> bool {
    let at = |s: &Action| match *s {
        Action::Click { x, y } => Some((0, (x, y))),
        Action::DoubleClick { x, y } => Some((1, (x, y))),
        Action::RightClick { x, y } => Some((2, (x, y))),
        _ => None,
    };
    match (at(a), at(b)) {
        (Some((i, p)), Some((j, q))) => i == j && close_by(p, q),
        (None, None) => a == b,
        _ => false,
    }
}

/// What all questions here have in common.
fn body(p: &crate::config::Provider, rules: &str) -> serde_json::Value {
    json!({"model": p.model, "store": false, "service_tier": p.tier, "reasoning": {"effort": "none"}, "instructions": rules})
}

/// Reads one answer to its end, line by line, and returns its name.
async fn read_on(mut a: crate::conversation::Answer, mut on: impl FnMut(String)) -> Result<(String, serde_json::Value, String)> {
    let mut rest = String::new();
    while let Some(e) = a.events.recv().await {
        match e["type"].as_str().unwrap_or("") {
            "response.output_text.delta" => {
                rest += e["delta"].as_str().unwrap_or("");
                while let Some(p) = rest.find('\n') {
                    let line: String = rest.drain(..=p).collect();
                    if !line.trim().is_empty() {
                        on(line.trim().into());
                    }
                }
            }
            "response.completed" | "response.incomplete" => {
                if !rest.trim().is_empty() {
                    on(rest.trim().into());
                }
                let r = &e["response"];
                return Ok((r["id"].as_str().unwrap_or("").into(), r["usage"].clone(), r["service_tier"].as_str().unwrap_or("").into()));
            }
            "error" | "response.failed" => anyhow::bail!("{}", e.to_string().chars().take(300).collect::<String>()),
            _ => {}
        }
    }
    anyhow::bail!("连接已断开")
}

/// The last `n` letters.
fn newest(s: &str, n: usize) -> String {
    match s.char_indices().rev().nth(n - 1) {
        Some((i, _)) if i > 0 => format!("…{}", s[i..].trim_start()),
        _ => s.into(),
    }
}

impl Agent {
    /// The key went down.
    pub(super) fn guess_begins(&mut self) {
        if let Some(g) = &mut self.guesser {
            (g.loudest, g.quiet, g.began) = (0.0, None, Instant::now());
        }
    }

    /// These words are new. Without a key a sentence begins after a pause.
    fn guess_sentence(&mut self, new: &str) {
        let whole = self.whole();
        if let Some(g) = self.guesser.as_mut().filter(|g| !whole && new.contains(char::is_alphanumeric) && g.heard.elapsed() > open_mic::LINE_GAP) {
            g.began = Instant::now();
        }
    }

    /// While somebody speaks to us, whatever changes on the screen goes ahead before the next words come. So does what a task has left there:
    /// what is said next is most likely about it.
    pub(super) fn guess_ahead(&mut self) {
        if self.guesser.is_none() || self.among_others() {
            return;
        }
        self.guess_settles();
        self.guess_rests();
        // where something moves all the time, one picture is enough until there are new words or something has been done
        let due = self.guesser.as_ref().is_some_and(|g| g.looked.elapsed() > LOOK_EVERY && g.seen.as_ref().is_none_or(|s| g.heard > g.looked || s.steps != (self.task.id, self.task.steps.len())));
        let rests = self.task.resting && self.rests_since().is_some_and(|r| r.2.elapsed() > LEFT_ALONE);
        let over = self.stands_by() && self.task.finished.is_some_and(|t| t.elapsed() > LEFT_ALONE) || rests;
        let speaks = self.key_is_down() || !self.whole() && (over || self.task.last_heard.elapsed() < BETWEEN_WORDS && self.for_us());
        if due && speaks && self.acting.is_none() {
            self.guess_look();
        }
    }

    /// The screen goes ahead, unless it is there already.
    pub(super) fn guess_look(&mut self) {
        let Some(frame) = self.picture().filter(|_| self.guesser.is_some() && !self.in_good_hands()) else { return };
        let (foreground, steps) = (self.foreground(), (self.task.id, self.task.steps.len()));
        let now = Instant::now();
        let g = self.guesser.as_mut().expect("checked above");
        g.looked = now;
        g.open();
        if let Some(s) = &g.seen {
            let lost = s.places.iter().zip(&g.lines).all(|(p, l)| p.borrow().as_ref().is_some_and(|p| p.as_ref().is_none_or(|p| l.number() != Some(p.0))));
            let nobody_knows_it = s.places.iter().all(|p| p.borrow().is_none());
            let good = s.steps == steps && s.at.elapsed() < STILL_GOOD && (nobody_knows_it || s.at >= g.began);
            if !lost && s.foreground == foreground && (good || Arc::ptr_eq(&s.frame, &frame) || !self.store.differs(&s.frame, &frame, now)) {
                return;
            }
        }
        let size = self.vision.size(&frame, true);
        let (to, places): (Vec<_>, Vec<_>) = (0..g.lines.len()).map(|_| watch::channel(None)).unzip();
        // what was thought of on the old picture is worth nothing now
        g.kept.clear();
        let number = g.seen.as_ref().map_or(0, |s| s.number) + 1;
        g.seen = Some(Seen { frame: frame.clone(), foreground, size, places, number, texts: vec![], at: now, steps });
        let (news, picture, notes) = (self.tx.clone(), frame.clone(), self.log.clone());
        std::thread::spawn(move || {
            let r = screen_text::read(&picture);
            notes.ev("guess_reads", json!({"lines": r.as_ref().map_or(0, Vec::len), "ms": now.elapsed().as_millis() as u64, "error": r.as_ref().err().map(|e| format!("{e:#}"))}));
            let _ = news.send(Ev::Guess(number, GuessEv::Read(r.unwrap_or_default())));
        });
        let (lines, p, quality, ledger, log) = (g.lines.clone(), self.cfg.provider.clone(), self.vision.quality, self.ledger.clone(), self.log.clone());
        let rules = g.rules.replace("{W}", &size.0.to_string()).replace("{H}", &size.1.to_string());
        let shown = self.preferences_for_a_guess() + "现在的屏幕：";
        tokio::spawn(async move {
            let url = tokio::task::spawn_blocking(move || frame.jpeg_in(quality, size).map(|j| data_url(&j))).await;
            let Ok(Ok(url)) = url else { return };
            let content = json!([{"type": "input_text", "text": shown}, {"type": "input_image", "image_url": url, "detail": "original"}]);
            let mut b = body(&p, &rules);
            b["input"] = json!([{"role": "user", "content": content}]);
            b["generate"] = json!(false);
            b["prompt_cache_options"] = json!({"prewarm": true});
            let one = async |line: Line, b: serde_json::Value| -> Result<(u64, String, String)> {
                while line.number().is_none() && now.elapsed() < CONNECTING {
                    line.open();
                    tokio::time::sleep(Duration::from_millis(15)).await;
                }
                let number = line.number().ok_or_else(|| anyhow::anyhow!("没有连接"))?;
                let hold = ledger.hold(&p.model, &p.tier, 0).ok_or_else(|| anyhow::anyhow!("达到费用上限"))?;
                let a = line.ask(number, b, None)?;
                let lane = a.lane.clone();
                let (id, usage, tier) = read_on(a, |_| ()).await?;
                hold.settle(token_cost(&p.model, &p.price, &tier, &usage), json!({"model": p.model, "guess": "look", "usage": usage}));
                Ok((number, id, lane))
            };
            // the first one puts the picture into the cache, the others find it there
            let mut to = to.into_iter().zip(lines);
            let tell = |r: Result<(u64, String, String)>, to: watch::Sender<Option<Place>>, n: usize| {
                log.ev("guess_look", json!({"line": n, "ms": now.elapsed().as_millis() as u64, "error": r.as_ref().err().map(|e| format!("{e:#}"))}));
                let _ = to.send(Some(r.ok()));
            };
            let Some((tx, line)) = to.next() else { return };
            tell(one(line.clone(), b.clone()).await, tx, 0);
            let others = futures_util::future::join_all(to.enumerate().map(|(n, (tx, line))| { let (one, tell, b) = (&one, &tell, b.clone()); async move { tell(one(line, b).await, tx, n + 1) } }));
            others.await;
        });
    }

    /// In the middle of a task the hand may have nothing to do as well: the model waits for what the user wants next.
    fn guess_rests(&mut self) {
        let nobody = self.acting.is_none() && self.marking.is_none() && self.flights.is_empty();
        if !self.cfg.model.guess_on || !self.task.resting || !nobody {
            return;
        }
        let now = (self.task.id, self.task.steps.len());
        if self.rests_since().is_none_or(|r| r.1 != now.1) && let Some(g) = &mut self.guesser {
            g.rest = Some((now.0, now.1, Instant::now()));
        }
    }

    fn rests_since(&self) -> Option<(u64, usize, Instant)> {
        self.guesser.as_ref()?.rest.filter(|r| r.0 == self.task.id)
    }

    /// Whoever has looked at everything has begun to work on it. From then on every step changes the screen, and to keep up with that costs more
    /// than the beginning of the next step is worth. That is so until there is nothing left to do for the moment.
    fn in_good_hands(&self) -> bool {
        let mut since = self.task.steps.iter().skip(self.task.over.1.max(self.rests_since().map_or(0, |r| r.1)));
        self.task.finished.is_none() && self.guesser.as_ref().is_some_and(|g| since.any(|s| !g.ours.contains(&s.flight)))
    }

    /// What was said last is meant for us, as far as anybody knows by now. Nobody waits for a judgement about the newest letters: whoever has
    /// begun a sentence with us goes on with us. Between two tasks everything is asked about as well, but nothing is pressed for others.
    fn for_us(&self) -> bool {
        let begun = self.task.meant > self.task.heard.len().saturating_sub(self.task.utterance.len());
        self.whole() || begun || self.open() && self.task.finished.is_none()
    }

    /// The task is over, and nothing has been said since that could take it up again.
    fn over_for_good(&self) -> bool {
        self.task.finished.is_some() && (!self.stands_by() || self.task.nothing_new(self.task.since(self.task.over.0)))
    }

    /// Nobody is at work, and nothing else is to be settled first. While something is agreed on for as long as the user wants it, and whoever
    /// knows the whole conversation has just found nothing to do with what was said, it is not for a guess to do something.
    fn may_guess(&self) -> bool {
        !self.in_good_hands() && !(self.keeps_still && self.task.lasting) && self.session.is_some() && !self.stopped && self.acting.is_none() && self.marking.is_none() && self.confirm.is_none() && self.paused.is_none() && self.look.is_none() && !self.over_for_good()
    }

    /// The guess whose steps are being done, if there is still something to be added to them.
    fn guess_going(&self) -> Option<&Going> {
        let (g, a) = (self.guesser.as_ref()?.going.as_ref()?, self.acting.as_ref()?);
        let free = !self.stopped && self.confirm.is_none() && self.paused.is_none() && self.task.finished.is_none();
        (g.flight == a.flight && a.generation == self.generation.load(Ordering::Relaxed) && g.from.task == self.task.id && free).then_some(g)
    }

    /// More words are no reason to give up what was guessed and still holds.
    pub(super) fn guess_stands(&self) -> bool {
        self.guess_going().is_some()
    }

    /// The words that count now, and what was before them. Without the steps of the answer `but`, for whoever sees the picture from before them.
    fn guess_text(&self, but: Option<u64>) -> String {
        let (before, now) = self.before_and_now();
        let mut s = String::new();
        if let Some(p) = self.past.back().filter(|p| p.at.elapsed() < EARLIER_FOR) {
            let did: Vec<_> = p.task.steps.iter().filter(|s| !s.private && !s.label.is_empty()).map(|s| s.label.as_str()).collect();
            s += &format!("上一件事：{}。当时做了：{}\n", newest(p.task.heard.trim(), EARLIER_WORDS), newest(&did.join("、"), EARLIER_WORDS));
        }
        if let Some(name) = self.task.called.as_ref().filter(|_| self.task.lasting) {
            s += &format!("跟他约好、还在进行的事：{}\n", clip(name.trim(), EARLIER_WORDS));
        }
        if !before.trim().is_empty() {
            s += &format!("他先前说的：{}\n", newest(before.trim(), EARLIER_WORDS));
        }
        let did: Vec<_> = self.task.lines(false, |_, _| true).into_iter().filter(|l| Some(self.task.steps[l.step].flight) != but).map(|l| l.text).collect();
        s += &format!("已经做了的步骤：{}\n他说到现在的话：{}", if did.is_empty() { "无".into() } else { did[did.len().saturating_sub(6)..].join("；") }, now.trim());
        s
    }

    /// What was said earlier, and what is being said now.
    pub(super) fn before_and_now(&self) -> (&str, &str) {
        let heard = &self.task.heard;
        // everything is written one after the other, and a new sentence begins after a pause
        if !self.whole() && !self.task.utterance.is_empty() && let Some(before) = heard.strip_suffix(self.task.utterance.as_str()) {
            return (before, &heard[before.len()..]);
        }
        heard.rsplit_once('\n').unwrap_or(("", heard))
    }

    /// The same without a key: these words have just been written down, and may not be for us.
    pub(super) fn guess_along(&mut self, new: &str) {
        if self.guesser.is_none() || self.among_others() {
            return;
        }
        self.guess_sentence(new);
        self.guess_rests();
        if self.for_us() || self.open() {
            return self.guess_on(new);
        }
        let begins = self.task.utterance.trim() == new.trim();
        let g = self.guesser.as_mut().expect("checked above");
        if new.contains(char::is_alphanumeric) {
            g.heard = Instant::now();
        }
        // the picture takes as long as it takes to say some more
        if begins && self.may_guess() {
            self.guess_look();
        }
    }

    /// The last words count as said to us.
    pub(super) fn guess_for_us(&mut self) {
        let Some(g) = &self.guesser else { return };
        let len = self.task.heard.len();
        if !g.asked.values().any(|a| a.task == self.task.id && a.heard == len) {
            let words = self.task.utterance.clone();
            self.guess_on(&words);
        }
        self.guess_settles();
    }

    /// A pause, where that is the end of a sentence.
    pub(super) fn guess_next_sentence(&mut self) {
        if let Some(g) = &mut self.guesser {
            g.told.clear();
        }
    }

    /// The user has changed their mind.
    pub(super) fn guess_anew(&mut self) {
        if let Some(g) = &mut self.guesser {
            g.kept.clear();
            g.asked.clear();
            g.told.clear();
        }
    }

    /// The task has just heard something new.
    pub(super) fn guess_on(&mut self, new: &str) {
        if self.guesser.is_none() {
            return;
        }
        self.guess_sentence(new);
        if phrases::turned_around(&self.task.heard, new.len().min(self.task.heard.len())) {
            self.guess_anew();
        }
        let going = self.guess_going().map(|g| (g.flight, g.from.steps));
        if going.is_none() {
            if !self.may_guess() {
                return;
            }
            self.guess_look();
        }
        if new.contains(char::is_alphanumeric) && let Some(g) = &mut self.guesser {
            g.heard = Instant::now();
        }
        self.guess_settles();
        if self.acting.is_some() && going.is_none() {
            return;
        }
        let (len, letters) = (self.task.heard.len(), bare(self.before_and_now().1).chars().count());
        let few = if self.whole() { bare(&self.task.heard).chars().count() < LETTERS } else { letters < LETTERS || letters > A_LOT };
        if few || !new.contains(char::is_alphanumeric) {
            return;
        }
        let sentence = (self.task.id, self.before_and_now().0.len());
        let g = self.guesser.as_mut().expect("checked above");
        if g.sentence != sentence {
            g.sentence = sentence;
            g.told.clear();
        }
        if g.in_vain() {
            return self.log.ev("guess_in_vain", json!({"heard": len}));
        }
        let text = self.guess_text(going.map(|g| g.0));
        let marks = self.ink.watch.seen().rev;
        let (id, p, ledger, tx) = (self.next_id(), self.cfg.provider.clone(), self.ledger.clone(), self.tx.clone());
        let (task, steps) = (self.task.id, going.map_or(self.task.steps.len(), |g| g.1));
        let g = self.guesser.as_mut().expect("checked above");
        let Some(s) = &g.seen else { return };
        let Some(hold) = ledger.hold(&p.model, &p.tier, 0) else { return };
        let basis = Basis { frame: s.frame.clone(), foreground: s.foreground, marks, insist: false, under: s.foreground };
        let t0 = Instant::now();
        g.asked.insert(id, Asked { t0, task, heard: len, steps, basis, size: s.size });
        if letters >= ENOUGH {
            g.told.insert(id, None);
        }
        while g.asked.len() > FORGOTTEN {
            g.asked.pop_first();
        }
        // each in turn, but none that does not know the screen yet while another does
        let n = g.lines.len();
        let ready = |i: &usize| s.places[*i].borrow().as_ref().is_some_and(Option::is_some);
        let i = (0..n).map(|k| (g.turn + k) % n).find(ready).unwrap_or(0);
        g.turn = i + 1;
        let (line, mut place) = (g.lines[i].clone(), s.places[i].clone());
        let rules = g.rules.replace("{W}", &s.size.0.to_string()).replace("{H}", &s.size.1.to_string());
        self.log.ev("guess", json!({"id": id, "line": i, "heard": len, "in_task": self.task.finished.is_none() && steps > self.task.over.1, "text": self.log.private(&text)}));
        tokio::spawn(async move {
            let went = async {
                let (number, from, lane) = place.wait_for(Option::is_some).await?.clone().flatten().ok_or_else(|| anyhow::anyhow!("没有画面"))?;
                let mut b = body(&p, &rules);
                b["input"] = json!([{"role": "user", "content": [{"type": "input_text", "text": text}]}]);
                b["previous_response_id"] = json!(from);
                b["max_output_tokens"] = json!(MOST_TOKENS);
                let a = line.ask(number, b, Some(&lane))?;
                let (_, usage, tier) = read_on(a, |l| drop(tx.send(Ev::Guess(id, GuessEv::Line(l))))).await?;
                let usd = token_cost(&p.model, &p.price, &tier, &usage);
                hold.settle(usd, json!({"model": p.model, "guess": "words", "usage": usage}));
                anyhow::Ok(usd)
            };
            let e = match went.await {
                Ok(usd) => GuessEv::Over { ms: t0.elapsed().as_millis() as u64, usd },
                Err(e) => GuessEv::Failed(format!("{e:#}")),
            };
            let _ = tx.send(Ev::Guess(id, e));
        });
    }

    /// What was thought of before may count by now: more words have come, or the user has fallen silent.
    pub(super) fn guess_settles(&mut self) {
        let Some(g) = self.guesser.as_ref().filter(|g| !g.kept.is_empty()) else { return };
        for (id, a, g) in g.kept.iter().rev().cloned().collect::<Vec<_>>() {
            self.judge_guess(id, a, g, true);
            if self.acting.is_some() && !self.guess_stands() || self.guesser.as_ref().is_none_or(|g| g.kept.is_empty()) {
                return;
            }
        }
    }

    /// The microphone delivers. Whether somebody is speaking is known here half a second before it is known what they say.
    pub(super) fn guess_hears(&mut self, level: f32) {
        let whole = self.whole();
        let Some(g) = &mut self.guesser else { return };
        // no key says when somebody begins
        if !whole && g.quiet.is_some_and(|q| q.elapsed() > ANEW) {
            g.loudest = 0.0;
        }
        g.loudest = g.loudest.max(level);
        if level >= (LOUD * g.loudest).max(ROOM) {
            g.quiet = None;
        } else {
            g.quiet.get_or_insert_with(Instant::now);
        }
    }

    /// Something has been said since the last words were written down, so this is no silence, whatever it looks like without the microphone.
    pub(super) fn speaks_on(&self) -> bool {
        self.key_is_down() && self.guesser.as_ref().is_some_and(|g| g.quiet.is_none_or(|q| q > g.heard))
    }

    /// The user has fallen silent, and all words from before that are there. As long as something has been said that nobody has read yet it may
    /// be "哦不".
    fn all_heard(&self) -> bool {
        let Some(g) = &self.guesser else { return false };
        let all = self.task.heard.trim_end().ends_with(['。', '？', '！', '.', '?', '!']) || g.heard.elapsed() >= LAST_OF_THEM;
        // whoever writes along knows when there was a pause
        self.task.whole || self.word_by_word() && !self.coming || all && g.quiet.is_some_and(|q| q <= g.heard && q.elapsed() >= HUSH)
    }

    /// The hand goes there already.
    fn guess_aims(&mut self, a: &Asked, step: &Action) {
        let (Action::Click { x, y } | Action::DoubleClick { x, y } | Action::RightClick { x, y }) = *step else { return };
        let p = a.basis.frame.to_desktop(x, y, a.size);
        if self.guesser.as_ref().and_then(|g| g.aimed).is_some_and(|w| close_by(w, p)) {
            return;
        }
        self.log.ev("guess_aims", json!({"at": [x, y]}));
        let _ = self.jobs.send(Job::Aim { gen_: self.generation.load(Ordering::Relaxed), x: p.0, y: p.1, basis: a.basis.clone() });
        if let Some(g) = &mut self.guesser {
            g.aimed = Some(p);
        }
    }

    pub(super) fn on_guess(&mut self, id: u64, e: GuessEv) {
        if let GuessEv::Read(all) = e {
            if let Some(s) = self.guesser.as_mut().and_then(|g| g.seen.as_mut()).filter(|s| s.number == id) {
                s.texts = all;
            }
            return self.guess_settles();
        }
        let Some(a) = self.guesser.as_ref().and_then(|g| g.asked.get(&id)).cloned() else { return };
        let ms = a.t0.elapsed().as_millis() as u64;
        match e {
            GuessEv::Read(_) => {}
            GuessEv::Line(l) => {
                self.log.ev("guessed", json!({"id": id, "ms": ms, "line": self.log.private(&l)}));
                let Some(guess) = read(&l) else { return };
                if let Some(t) = self.guesser.as_mut().and_then(|g| g.told.get_mut(&id)) {
                    *t = Some(*t == Some(true) || !guess.steps.is_empty() || matches!(guess.when, When::Name(_)));
                }
                self.judge_guess(id, a, guess, false);
            }
            GuessEv::Over { ms, usd } => {
                self.log.ev("guess_over", json!({"id": id, "ms": ms, "usd": usd}));
                // whoever has read more words knows better
                if let Some(g) = &mut self.guesser {
                    if let Some(t) = g.told.get_mut(&id) {
                        t.get_or_insert(false);
                    }
                    g.kept.retain(|k| k.0 >= id || matches!(k.2.when, When::Name(_)));
                }
            }
            GuessEv::Failed(why) => self.log.ev("guess_over", json!({"id": id, "ms": ms, "error": why})),
        }
    }

    /// Whether this guess counts by what has been said since. `kept`: it has been looked at before.
    fn judge_guess(&mut self, id: u64, a: Asked, mut g: Guess, kept: bool) {
        let t = &self.task;
        // it goes on where the one that is being done, or has just been done, ends
        let going = self.guesser.as_ref().and_then(|g| g.going.clone()).filter(|g| g.from.steps == a.steps && g.from.task == a.task && t.steps.len() > a.steps);
        let on = self.guess_going().is_some();
        let through = |g: &Going| !on && t.steps.len() == a.steps + g.steps.len() && t.steps[a.steps..].iter().all(|s| s.flight == g.flight && s.result.starts_with("done"));
        let fits = match &going {
            Some(o) => (on || through(o) && self.may_guess()) && g.steps.len() > o.steps.len() && o.steps.iter().zip(&g.steps).all(|(a, b)| alike(a, b)),
            None => t.steps.len() == a.steps && self.may_guess(),
        };
        if t.id != a.task || a.heard > t.heard.len() || !fits {
            return;
        }
        let Some(new) = t.heard.get(a.heard..).map(bare) else { return };
        let (ends, goes_on) = in_a_number(&t.heard[..a.heard], &t.heard[a.heard..]);
        // it was made before they said no, and another one that knows of that is on its way
        if phrases::turned_around(&t.heard, t.heard.len() - a.heard) || phrases::ends_in_no(&t.heard) || goes_on {
            return;
        }
        if !kept {
            let before = |k: &&(u64, Asked, Guess)| k.2.when == When::Now && matches!((k.2.steps.first(), g.steps.first()), (Some(a), Some(b)) if alike(a, b));
            let older = self.guesser.as_ref().and_then(|g| g.kept.iter().filter(before).map(|k| k.2.since).min());
            g.since = older.unwrap_or(a.heard).min(a.heard);
        }
        if !self.for_us() {
            // it is kept until somebody knows
            if !kept && let Some(all) = &mut self.guesser {
                all.kept.push((id, a, g));
            }
            return;
        }
        let settled = self.all_heard();
        match &g.when {
            // two more words that take nothing back; with `SAYHAND_TWICE` a later guess has to agree instead
            When::Now if settled || new.chars().count() >= CLEAR && std::env::var_os("SAYHAND_TWICE").is_none() || !ends && self.task.heard.get(g.since..a.heard).is_some_and(|h| bare(h).chars().count() >= CLEAR) => return self.carry_out(id, a, g, "now"),
            When::End if settled && new.is_empty() => return self.carry_out(id, a, g, "end"),
            When::Now | When::End if new.is_empty() || g.when == When::Now => {
                if let Some(s) = g.steps.first().filter(|_| going.is_none()) {
                    self.guess_aims(&a, s);
                }
            }
            When::Name(way) => {
                let hit = self.guesser.as_ref().and_then(|g| g.seen.as_ref()).and_then(|s| Some((which(&new, &s.texts)?, s.frame.clone(), s.size)));
                if let Some(((x, y), frame, size)) = hit {
                    // it was read on the newest picture, so that is the one it has to look like
                    let mut a = a.clone();
                    (a.basis.frame, a.size) = (frame, size);
                    let step = way.at((x * a.size.0 as f64).round() as i32, (y * a.size.1 as f64).round() as i32);
                    if settled {
                        self.log.ev("guess_named", json!({"id": id}));
                        return self.carry_out(id, a, Guess { when: g.when, steps: vec![step], since: 0 }, "name");
                    }
                    self.guess_aims(&a, &step);
                }
            }
            _ => {}
        }
        if !kept && let Some(all) = &mut self.guesser {
            all.kept.push((id, a, g));
        }
    }

    /// These were all the words: what was thought of for that case is done. False: there is nothing.
    pub(super) fn guess_ends(&mut self) -> bool {
        let Some(g) = &self.guesser else { return false };
        let all: Vec<_> = g.kept.iter().rev().filter(|k| k.2.when == When::End && !k.2.steps.is_empty()).cloned().collect();
        for (id, a, g) in all {
            self.judge_guess(id, a, g, true);
            if self.acting.is_some() {
                return true;
            }
        }
        false
    }

    /// It is an answer like any other from here on.
    fn carry_out(&mut self, asked: u64, a: Asked, g: Guess, how: &str) {
        if g.steps.is_empty() {
            return;
        }
        let before = self.guesser.as_ref().and_then(|o| o.going.clone()).filter(|o| o.from.steps == a.steps && self.task.steps.len() > a.steps);
        let (mut a, mut g) = (a, g);
        if let Some(o) = before {
            let more = g.steps.split_off(o.steps.len());
            self.log.ev("guess_goes_on", json!({"id": o.flight, "guess": asked, "how": how, "ms": a.t0.elapsed().as_millis() as u64, "steps": more.len(), "late": self.acting.is_none()}));
            if self.guess_stands() {
                for s in &more {
                    if let Some(row) = &mut self.acting {
                        row.closed = false;
                    }
                    self.in_a_row(s.clone(), String::new(), None, a.size, false);
                }
                g.steps.extend(more);
                if let Some(o) = self.guesser.as_mut().and_then(|g| g.going.as_mut()) {
                    o.steps = g.steps;
                }
                return;
            }
            // only what has come up since can be told apart on the old picture
            if !matches!(more.first(), Some(Action::ClickText { .. })) {
                return;
            }
            (g.steps, a.steps) = (more, self.task.steps.len());
        }
        let id = self.counter + 1;
        self.log.ev("guess_counts", json!({"id": id, "guess": asked, "how": how, "in_task": self.task.finished.is_none() && a.steps > self.task.over.1, "ms": a.t0.elapsed().as_millis() as u64, "steps": g.steps.len()}));
        if let Some(o) = &mut self.guesser {
            o.ours.insert(id);
            (o.kept, o.aimed) = (vec![], None);
            o.going = Some(Going { flight: id, from: a.clone(), steps: g.steps.clone() });
        }
        self.task.engaged = true;
        self.as_an_answer("guess", &a, g.steps);
    }

    /// Steps that were thought of before count from now on, as if the model had just answered with them.
    pub(super) fn as_an_answer(&mut self, why: &'static str, a: &Asked, steps: Vec<Action>) {
        let id = self.next_id();
        let t = &self.task;
        let known = Known { task: t.id, heard: a.heard, steps: a.steps, frame: a.basis.frame.clone(), sharp: true, page: 0, back: vec![], way: None, open: t.open, whole: t.whole, awaits: false, rested: self.task.resting, clearing: false, base: None, preferences: self.preferences(), asked: a.t0 };
        let mut f = Flight::new(why, a.basis.clone(), known, None);
        f.t0 = a.t0;
        self.task.knew.insert(id, a.heard);
        self.flights.insert(id, f);
        for s in steps {
            self.on_model(id, a.size, ModelEv::Call { action: s, call: String::new(), target: None });
        }
        if self.flights.remove(&id).is_some() {
            self.flight_over(id, why, None, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_read() {
        let one = |s: &str| read(s).map(|g| (g.when, g.steps));
        let text = |way, text: &str| Action::ClickText { way, text: text.into() };
        assert_eq!(one("now: click 270 95; click \"demo-app\""), Some((When::Now, vec![Action::Click { x: 270, y: 95 }, text(Way::Click, "demo-app")])));
        assert_eq!(one("end: click 1 2; double “第 2 集”; key enter").map(|g| g.1.len()), Some(3));
        assert_eq!(one("now: click \"a b\""), None, "nothing that is not there comes first");
        assert_eq!(one("now: open 记事本"), Some((When::Now, vec![Action::OpenApp { name: "记事本".into() }])));
        assert_eq!(one("end: click 12 34; type 你好; 世界; key enter"), Some((When::End, vec![Action::Click { x: 12, y: 34 }, Action::Type { text: "你好; 世界".into() }, Action::Hotkey { keys: "enter".into() }])));
        assert_eq!((one("name: click"), one("name：double"), one("name: 用量")), (Some((When::Name(Way::Click), vec![])), Some((When::Name(Way::Double), vec![])), None));
        assert_eq!(one("end: answer"), Some((When::End, vec![])));
        assert_eq!((one("none"), one("now: answer"), one("now: click here")), (None, None, None));
        assert_eq!(one("now: scroll 500 300 down 8"), Some((When::Now, vec![Action::Scroll { x: 500, y: 300, down: true, notches: 8 }])));
    }

    #[test]
    fn a_name_is_enough() {
        let all = ["用量", "用量限制", "请求日志", "demo-app", "demo-app-staging", "打开", "打开", "季度复盘", "Microsoft Edge", "已发送 草稿箱"];
        let all: Vec<Text> = all.iter().zip(1..).map(|(l, y)| plain(l).zip(0..).map(|(c, x)| Letter { c, at: (x as f64, y as f64), tall: 1.0 }).collect()).collect();
        let y = |said: &str| which(said, &all).map(|p| p.1 as i32);
        assert_eq!((y("用量"), y("那个用量。"), y("用量限制"), y("请求日志吧")), (Some(1), Some(1), Some(2), Some(3)));
        assert_eq!((y("demo app 吧"), y("demo app staging"), y("季度"), y("edge")), (Some(4), Some(5), Some(8), Some(9)));
        assert_eq!((y("用量旁边"), y("请求日志下面那个")), (None, None), "it goes on");
        assert_eq!((y("打开"), y("的"), y("量"), y("计算器")), (None, None, None, None), "more than one, or nothing");
        assert_eq!(which("那个草稿箱", &all), Some((4.0, 10.0)), "only this part of the line");
    }
}
