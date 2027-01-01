//! The main loop between speech input, the model and the executor. Single-threaded state; everything else sends it events.
use crate::action::{ACT, Action, Pen, WATCH, WaitFor, aside, beside, draws, ends_the_answer, fields};
use crate::audio::{self, AudioEv, Source};
use crate::capture;
use crate::config::Config;
use crate::vision::{Ask, Target as Pressed, Vision, Link, ModelEv, Place as From};
use crate::frame::{FULL, Frame, FrameStore, Rect, Settle};
use crate::displays::{self, View};
use crate::input_hook::{GuardEv, Touch};
use crate::executor::{ANY_WINDOW, Basis, Job, Kind, NOT_SEEN, Next, OUT_OF_REACH, Outcome, TARGET_CHANGED};
use crate::annotate::{self, Cmd, Effect, How, Ink, Look, P, Place, Seen, Shape, Stay};
use crate::ledger::{Hold, Ledger};
use crate::level_meter::{Hint, Monitor, db};
use crate::overlay::{Bar, Press, Tip};
use crate::{fast, keys, say, settings_window, ui};
use crate::log::Log;
use crate::laps::Laps;
use crate::snaps::Snaps;
use crate::frame_history::Pages;
use crate::sim::Sim;
use crate::phrases;
use crate::trouble::Trouble;
use crate::track::{Ids, News, Target, Tracker};
use crate::crops::{self, Whole};
use serde_json::json;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::task::AbortHandle;

#[path = "push_to_talk.rs"]
mod push_to_talk;
pub use push_to_talk::{Ears, Hearing};
use push_to_talk::{Talk, Unwritten};
#[path = "kept.rs"]
mod kept;
use kept::Kept;
#[path = "open_mic.rs"]
mod open_mic;
use open_mic::SoFar;
pub use open_mic::ListenEv;
#[path = "word_by_word.rs"]
mod word_by_word;
use open_mic::Talked;
#[path = "overtaken.rs"]
mod overtaken;
#[path = "guessing.rs"]
mod guessing;
#[path = "in_between.rs"]
mod in_between;
#[path = "beside.rs"]
mod beside;
use in_between::{BETWEEN, Between, FOLLOWS};

/// Looks after a pause: a half sentence, a dictation or a risky request may be complete now. The first comes after `live.pause_ms`,
/// the second so much later.
const SILENCE_LOOKS: usize = 2;
const SECOND_LOOK: Duration = Duration::from_millis(800);
const PHRASE_SETTLED: Duration = Duration::from_millis(450);
/// So long after something short that is no yes, it is no beginning of one either.
const NO_YES: Duration = Duration::from_millis(900);
const DONE_CLEAR: Duration = Duration::from_secs(3);
/// But whoever has had a page opened reads it first and then goes on. So for this long after the last word, the last touch of the user and the
/// end itself (`stand_by_s`) the task stands by, and what is said goes to the model as if it were not over yet.
/// Why a task goes: it was over; or what was said was never meant for us.
const WAS_OVER: &str = "完成";
const NOT_FOR_US: &str = "非指令";
/// So many times it may turn out that this was not meant for it. Then it is over.
const IN_VAIN: u32 = 2;
const CHATTER_CLEAR: Duration = Duration::from_secs(8);
/// A few characters said right after a question before a risky step belong to the answer; later they are something new.
const CONFIRM_FRESH: Duration = Duration::from_secs(60);
/// A look at our own marks once they are finished; and one after the user has done something while marks show what to do.
/// The answers to both may only draw, write and wipe: the user has the mouse.
const REVIEW: &str = "review";
/// A look at texts that were meant to stay, some time after everything is done: does the user still need them?
const TIDY: &str = "tidy up";
const TIDY_AFTER: [Duration; 2] = [Duration::from_secs(120), Duration::from_secs(30)];
const CLICKED: &str = "user clicked";
/// What a mark points at is no longer where it was.
const LOST: &str = "target lost";
/// The model wants to wait for the user, who has said all of it and waits for the model.
const STOPS_SHORT: &str = "stops short";
/// The user had taken over and has let go of mouse and keyboard again.
const HANDS_OFF: &str = "hands off";
/// So many looks at a screen that is still busy before the model is told for how long that has been so, and so many one after another before
/// it is only looked at now and then: after `WAIT_NET`, and twice as long every time.
const WAIT_TOLD: u32 = 2;
const WAIT_LOOKS: u32 = 6;
const WAIT_NET: Duration = Duration::from_secs(5);
/// Where the model has said how soon it wants to look again, that counts. But nothing has been done meanwhile, so the longer it has been waiting the
/// further apart the looks are: never closer than this part of the time that has passed. That makes about 35 in the first minute at the very
/// most, and as many again in the nine after it, however long a film or a wallpaper goes on.
const LOOKS_APART: u32 = 15;
/// A screen that has changed and then stands still for this long is looked at without waiting for the net. Every time that was for nothing
/// it has to stand still twice as long, so something that moves on every few seconds is soon left alone; beyond the last there is the net.
const STILL: Duration = Duration::from_millis(1500);
const STILL_MOST: Duration = Duration::from_secs(6);
/// Whether it stands still is looked up this often.
const PEEK: Duration = Duration::from_millis(200);
/// Without an answer from the model, or with the line of the speech model gone, it is tried again later and later, at most this far apart and this often.
const RETRY_MOST: Duration = Duration::from_secs(60);
const RETRIES: u32 = 30;
/// An open task in which nothing is under way and nothing is waited for has stalled. In 592 logs, 547 such moments: whenever it went on by itself
/// that took 1.5 s at most, and what stood still for longer stayed so until the user did something.
const STALLED: Duration = Duration::from_secs(4);
/// One that takes the questions and does not answer may be back any moment, so it is not left alone for that long.
const QUIET_MOST: Duration = Duration::from_secs(20);
/// What was done before the present task, for "the same again" and for going on later. The last few are told with more of their steps.
const EARLIER: usize = 8;
const EARLIER_FOR: Duration = Duration::from_secs(2 * 3600);
const EARLIER_LAST: usize = 3;
const EARLIER_STEPS: [usize; 2] = [8, 2];
/// A question that follows from an answer waits so long for the last bytes of it, to go on from there.
const TAIL_WAIT: Duration = Duration::from_millis(200);
/// So many failures in a row, and the conversation goes on without the line.
const LINE_FAILURES: u32 = 3;
/// After that the line gets another chance.
const LINE_PAUSE: Duration = Duration::from_secs(60);
/// From so many answers in a row without mouse or keyboard on, the model is told how many there were.
const ONLY_LOOKING: u32 = 8;
/// When nothing is going on, the conversation is shortened earlier than it has to be: from this share of its limit.
const REST_SHARE: f64 = 0.7;
const REST_FOR: Duration = Duration::from_secs(5);
/// From this share of its limit on, the model is told once that the old pictures are about to go.
const CLEARING_SHARE: f64 = 0.85;
/// However much a conversation begins with, there is room for this share of the limit on top of it.
const ROOM_SHARE: f64 = 0.5;
/// Whoever reads the log of a task for the first time gets about so many of its last lines in full, and of those before them what matters later.
/// The border moves in steps, so that most of the text stays as it was.
const LINES_IN_FULL: usize = 40;
const LINES_BLOCK: usize = 20;
/// The most of an old line, and of the words the user had said by then.
const OLD_LINE: usize = 100;
const WORDS_TOLD: usize = 80;
/// So often in a row it is asked again when nothing at all came back.
const NUDGES: u8 = 2;
/// Earlier screens the model wanted to see go along with this many questions; at most so many at a time.
const BACK_FOR: u32 = 3;
const BACK_MOST: usize = 4;
/// About as much one earlier screen takes in a conversation. It may get longer by that, or it would be begun anew right after looking back,
/// without what was looked up.
const BACK_TOKENS: u64 = 2500;
/// While a task is going on, a word counts for the talk nothing was done about with the pause before it, but with no more than this.
const PIECE: Duration = Duration::from_secs(2);
/// More talk than any limit: what is said is no part of the task any more.
const SHUT: Duration = Duration::MAX;
/// Between steps that are told on one line.
const THEN: &str = ", then ";
/// A finished mark is on the captured picture after this long.
const SHOWN: Duration = Duration::from_millis(150);
/// So long the screen gets to react to a click of the user.
const REACTED: Duration = Duration::from_millis(600);
/// And so long after the newest key, for the user may be typing a word.
const TYPED: Duration = Duration::from_millis(900);
/// "Listening" stands at the top of the screen for so long after the beginning.
const GREETING: Duration = Duration::from_millis(2500);
/// While marks show the user what to do, the task they belong to is kept this long.
const TEACHING: Duration = Duration::from_secs(300);
/// The question before a risky step, on the screen.
const QUESTION: &str = "confirm";

/// The rest of an answer is given up if nothing of it has come in for so long after its last step was done.
const ROW_WAIT: Duration = Duration::from_millis(500);
/// Where the next question waits for the end of the answer anyway, nothing is gained by that: GPT often sends nothing for seconds while it writes
/// a long text, and then all of it at once with the steps that follow.
const ROW_WAIT_ALONE: Duration = Duration::from_secs(8);
const HOTKEY: &str = "快捷键";
const STARTED: &str = "started";
/// Words that come so soon after the user has stopped everything were said before that.
const DEAF: Duration = Duration::from_millis(1000);
/// After "done", if so.
const DRIFTED: &str = "; the target area had changed since your screenshot";
/// The result of a step that was written in a way the program does not know begins with this, and shows so much of it.
const UNREAD: &str = "not carried out: the program cannot read it";
/// What a model has written instead of answering as it should is shown to the user up to this length.
const WRITTEN_SHOWN: usize = 500;
/// The place it is to go to does not exist. At the edge, where it was moved to at first, there may be something else to press.
const BESIDE: &str = "not carried out: there is no such place on the picture";
const UNREAD_SHOWN: usize = 300;
/// An enlarged look has not found there what it wanted to press: something else would be pressed.
const NOT_THERE: &str = "not carried out: enlarged, that place does not show";
/// If it wants to press the same place all the same, it may. So near is the same.
const SAME_PLACE: i32 = 12;
/// Why the model is asked after a yes, and what is done without asking it is put down to the same.
const AGREED: &str = "confirmed";
/// Why steps were left out, for the model and for the user.
type Left = (&'static str, &'static str);
/// So many letters tell where a text was broken off.
const LAST_TYPED: usize = 12;
const SPOKE: Left = ("not done: the user spoke or took over first", "有新的输入");
const FAILED_BEFORE: Left = ("not done: the step before could not be done", "前一步失败");
const ELSE_FIRST: Left = ("not done: the user wanted something else first. If this is still wanted after that, go on with it from what the screen shows then", "已改为执行新指令");
const HALF: &str = "not shown: the user was still in the middle of the sentence. Answer all of it";
/// So the model is told of the end of a sentence that it had answered already.
const TAIL: &str = "Your answer is on the screen. Before it was there the user had said the end of that sentence, which you did not know yet:";
const TAIL_THEN: &str = "If that changes nothing and asks for nothing else, done; do not say the same again in other words.";
/// What a yes was asked for is done once. Pages take a while to answer to it, and until then it is not pressed again.
const TOO_SOON: &str = "held back, nothing was pressed: the user agreed to pressing here once, you did so";
const ANSWERED_BY: Duration = Duration::from_secs(10);
/// Every press is to be checked, and this one does not say what is there. So often in a row it is sent back for that: whoever has left it
/// out once goes on doing so, but learns it again when told.
const UNNAMED: &str = "not carried out: just before it is pressed the place is looked at enlarged, and for that its \"target\" is needed";
const UNNAMED_MOST: usize = 2;
/// And after so many in a row nobody stands in its way any more.
const NOT_THERE_MOST: usize = 2;
/// The ways in which the user stops a task.
const HOTKEY_STOP: &str = "连按两次 Esc";
const PRESSED_STOP: &str = "停止按钮";
const BEGUN: &str = "the user confirmed, and the steps you had ready for this were begun at once; see below what came of them, and do not do them again";
const SOMETHING_ELSE: &str = "the user did not confirm and said something else";
const CONFIRMED: &str = "the user confirmed; do exactly this step now, once";
const STOPPED: &str = "The user stopped this before it was finished.";
const FINISHED: &str = "It was finished.";
/// So many of the things the user has done while the work rested are told to the model, and kept.
const TOUCHES_TOLD: usize = 4;
const TOUCHES_KEPT: usize = 12;
/// What the user did themselves, and where; never which key.
type Touched = (Touch, Option<(i32, i32)>);

pub enum Ev {
    Listen(u64, ListenEv),
    Model(u64, (u32, u32), ModelEv),
    Executed(Outcome),
    Guard(GuardEv),
    ScreenWaited(u64),
    Audio(AudioEv),
    /// What marks point at has moved, or is gone.
    Track(News),
    /// What was said while the key was held, or what to tell the user instead; and the recording if it could not be written down.
    Written(u64, Result<String, String>, Unwritten),
    /// What has been said so far; the key is still held.
    SoFar(u64, SoFar),
    /// Whether somebody is speaking while the key is held, or what they said is not written down yet.
    Speaks(u64, bool),
    Typed(crate::console_input::Typed),
    /// Something has come of a guess at what the user is about to want.
    Guess(u64, guessing::GuessEv),
    /// The program goes on without this agent: with other settings, or not at all.
    Leave,
}

/// So much of what the model calls its target is kept.
const WHAT: usize = 40;
/// Results of steps that were carried out begin with this.
const DONE: &str = "done";
/// A program without a window is taken to be starting for so long.
const STARTING: Duration = Duration::from_secs(20);
/// What is known about a program that was opened. Whether the window is the right one nobody can tell but the model.
const WINDOW_CAME: &str = "done; another window than before is in front now";
const NO_WINDOW_YET: &str = "later the window in front is still the one from before. If that is not the program, it is still starting, and opening it again \
may give a second one";

struct Step {
    id: usize,
    flight: u64,
    text: String,
    /// The same for the user.
    label: String,
    private: bool,
    /// Only something of ours on the screen, nothing done to the computer.
    mark: bool,
    /// The mark this step has put on the screen.
    made: Option<String>,
    result: String,
    /// The function call it comes from.
    call: String,
    /// Where it pressed.
    point: Option<(i32, i32)>,
    /// Nothing on the screen was seen to change after it.
    unmoved: bool,
    /// What it pressed, in the model's words.
    what: Option<String>,
    /// And whether that is small, so that it may well have been missed.
    small: bool,
    /// All of what it noted or answered.
    words: Option<String>,
    /// What was to be done to the computer, with the places on the virtual desktop. `text` has them as they are on the picture that is
    /// uploaded along with it, or the model would press where its picture has something else.
    acts: Vec<Action>,
    /// It opened a program, and by then no window of it had come: the one in front was still this one.
    behind: Option<(u64, Instant)>,
    /// This is no step of ours: what the user has done meanwhile, and where on the virtual desktop.
    theirs: Option<Vec<Touched>>,
}

/// One line of the log, and the last step it is about.
struct Line {
    step: usize,
    text: String,
}

/// Old steps in a row, told by how often each of them was done.
#[derive(Default)]
struct Few {
    from: usize,
    to: usize,
    last: String,
    names: Vec<(String, usize)>,
}

impl Few {
    fn add(&mut self, n: usize, name: &str, line: String) {
        if self.names.is_empty() {
            self.from = n;
        }
        (self.to, self.last) = (n, line);
        match self.names.iter_mut().find(|k| k.0 == name) {
            Some(k) => k.1 += 1,
            None => self.names.push((name.into(), 1)),
        }
    }

    fn told(&mut self) -> String {
        let few = std::mem::take(self);
        match few.names.len() {
            0 => String::new(),
            _ if few.from == few.to => format!("\n{}", few.last),
            _ => format!("\n{} to {}. {}", few.from, few.to, few.names.iter().map(|(n, k)| format!("{n} x{k}")).collect::<Vec<_>>().join(", ")),
        }
    }
}

/// The end of a longer text.
fn ending(s: &str, n: usize) -> String {
    match s.chars().count().checked_sub(n) {
        Some(over) if over > 0 => format!("…{}", s.chars().skip(over).collect::<String>().trim_start()),
        _ => s.into(),
    }
}

/// The beginning of a longer text.
fn clip(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}…", s[..i].trim_end()),
        None => s.into(),
    }
}

impl Step {
    /// A name or a note.
    fn aside(&self) -> bool {
        self.text.split('(').next().is_some_and(aside)
    }

    /// Worth a line of its own long afterwards: what was written, opened, answered or noted, and what the user did.
    fn stays(&self) -> bool {
        self.aside() && self.name() != WATCH || self.theirs.is_some() || ["type_text", "open_app", "reply", "ask_confirm"].contains(&self.name())
    }

    fn name(&self) -> &str {
        self.text.split('(').next().unwrap_or_default()
    }

    fn plain(id: usize, text: &str, label: &str, result: &str) -> Self {
        Self { id, flight: 0, text: text.into(), label: label.into(), private: false, mark: false, made: None, result: result.into(), call: String::new(), point: None, unmoved: false, what: None, small: false, words: None, acts: vec![], behind: None, theirs: None }
    }

    /// From now on it is told with the places as they are on this picture.
    fn put_on(&mut self, frame: &Frame, sent: (u32, u32)) {
        if self.acts.iter().any(|a| a.point().is_some()) {
            let on = |a: &Action| a.clone().with_points(|p| frame.from_desktop(p.0 as f32, p.1 as f32, sent)).describe();
            self.text = self.acts.iter().map(on).collect::<Vec<_>>().join(THEN);
        }
        let Some(all) = self.theirs.as_ref().filter(|t| !t.is_empty()) else { return };
        let place = |p: (i32, i32)| {
            let (x, y) = frame.from_desktop(p.0 as f32, p.1 as f32, sent);
            if x >= 0 && y >= 0 && x < sent.0 as i32 && y < sent.1 as i32 { format!("at ({x}, {y})") } else { "on another screen".into() }
        };
        let mut did: Vec<String> = all.iter().map(|&(touch, at)| match (touch, at.map(place)) {
            (Touch::Key, _) => "typed something".into(),
            (Touch::Button, Some(p)) => format!("clicked {p}"),
            (Touch::Button, None) => "clicked, but that reached no program".into(),
            (Touch::Wheel, Some(p)) => format!("scrolled {p}"),
            (Touch::Wheel, None) => "scrolled, but that reached no program".into(),
        }).collect();
        did.dedup();
        let left = did.len().saturating_sub(TOUCHES_TOLD);
        let more = if left > 0 { "... " } else { "" };
        self.result = format!("{more}they {}; the screen may be different now, and what they have changed stays as they left it", did[left..].join(", then "));
    }

    /// The user does something more. A turn of the wheel and a word are many events, but one thing they do.
    fn also(&mut self, t: Touched) {
        if let Some(all) = &mut self.theirs {
            all.pop_if(|last| last.0 == t.0 && t.0 != Touch::Button);
            all.push(t);
            if all.len() > TOUCHES_KEPT {
                all.remove(0);
            }
        }
    }

    /// The step in words, for the model.
    fn told(&self) -> String {
        self.what.as_ref().map_or_else(|| self.text.clone(), |w| format!("{} on {w:?}", self.text))
    }
}

struct Task {
    id: u64,
    heard: String,
    steps: Vec<Step>,
    /// Last speech or finished step.
    touched: Instant,
    last_heard: Instant,
    finished: Option<Instant>,
    /// What it was called then, and how much had been said and done, in words and steps.
    was: Option<String>,
    over: (usize, usize),
    /// So much of it was another task, which stands on record already.
    recorded: (usize, usize),
    /// So many questions about new words have led to nothing since it was over, and how far the last of them had read.
    vain: (u32, usize),
    /// Speech since the last pause, for whole-phrase checks.
    utterance: String,
    phrase_checked: bool,
    /// When the first words came that no question with a picture has covered yet.
    unseen: Option<Instant>,
    /// What was said last counts as said to us.
    for_us: bool,
    /// How long people have talked since the model last took something up, or their words were last taken as meant for us.
    talked: Duration,
    /// Something was said after the task was over. Whether it is taken up again for that depends on whom it was meant for.
    more: bool,
    /// Something in this task was meant for us, so it is more than chatter.
    engaged: bool,
    silence_looks: usize,
    screen_waits: u32,
    /// There has been one look on top of these, for the screen had changed before the model said that it wants to wait for it.
    glanced: bool,
    /// So many looks were taken because the screen had come to rest, and the last question was one of them.
    stills: u32,
    still: bool,
    peeked: Instant,
    /// So many times in a row the model could not be reached.
    trouble: u32,
    /// Nothing more to do until the user speaks again.
    resting: bool,
    /// The user does the next step by hand, and is shown the one after it once they have.
    step: bool,
    /// What was agreed on goes on until the user says that it is over, so no time that passes ends it.
    lasting: bool,
    /// So many times has the user taken over since they last spoke to us.
    taken: u32,
    /// So much of what was heard was meant for us.
    meant: usize,
    /// Answers in a row that did nothing with mouse or keyboard, since the last words.
    only_looked: u32,
    /// The last answer has called no function and only written something. It is told so with the next question.
    wrote: bool,
    /// So often has it been asked again because nothing came of an answer. After that something has to happen first.
    nudged: u8,
    /// How much of what was heard was known when a question was asked, so that every step can be told with the words it came from.
    knew: std::collections::BTreeMap<u64, usize>,
    /// The last answer that the user could read, and how much had been said by then.
    replied: Option<(u64, usize)>,
    /// So much of what was heard has led to a step or an answer.
    led: usize,
    /// So much of it was known to an answer that is there by now, whatever that has made of it.
    read: usize,
    /// So much of it had been heard when the model wanted to wait for the user although nothing had come of the words, and was asked again.
    pressed: usize,
    /// Something is going on on the screen that has to be over first: the last look at it, and what it showed.
    waiting: Option<(Instant, Arc<Frame>)>,
    waiting_since: Instant,
    /// So soon the model wants to look again; None: once it is over there, or now and then.
    look_in: Option<Duration>,
    /// Earlier screens the model wants to see, and with how many more questions.
    back: Vec<(i32, Arc<Vec<u8>>)>,
    back_for: u32,
    /// When the user last said something that was certainly for us.
    spoken: Instant,
    /// The model could not be reached: when to try again.
    again: Option<Instant>,
    /// The newest answer that wanted to press something was sent back because its target had changed.
    sent_back: bool,
    /// Where it wanted to press something that a second look did not find there, since the last press.
    not_there: Vec<(i32, i32)>,
    /// How many presses were sent back because nobody knew what they were for.
    unnamed: usize,
    /// Where something was pressed because the user had agreed to it, and when that was last done.
    agreed: Vec<((i32, i32), Instant)>,
    /// The newest words are a whole sentence: they were typed, or the key was let go after them.
    whole: bool,
    /// Somebody goes on speaking, or more is on its way.
    open: bool,
    /// When the first question of this task was asked, what the model had cost until then, and how many answers there were since.
    begun: Option<(Instant, f64)>,
    answers: u32,
    /// The user has been told what it took.
    told: bool,
    /// The last name the model gave it.
    called: Option<String>,
}

impl Task {
    /// Whether it wants to press there although it has been told that a second look did not find it at that place.
    fn insists(&self, p: (i32, i32)) -> bool {
        self.not_there.len() >= NOT_THERE_MOST || self.not_there.iter().any(|o| (o.0 - p.0).abs().max((o.1 - p.1).abs()) <= SAME_PLACE)
    }

    /// So long ago what the user had agreed to was pressed here, and the screen has not answered yet.
    /// None: with the enter key, which presses whatever was pressed last.
    fn too_soon(&self, p: Option<(i32, i32)>) -> Option<Duration> {
        let since: Vec<_> = self.steps.iter().rev().filter(|s| !s.acts.is_empty()).take_while(|s| s.unmoved).filter_map(|s| s.point).collect();
        let here = |a: &&((i32, i32), Instant)| p.is_none_or(|p| close_by(a.0, p)) && since.iter().any(|&q| close_by(a.0, q));
        self.agreed.iter().filter(here).map(|a| a.1.elapsed()).min().filter(|&ago| ago < ANSWERED_BY)
    }

    fn new(id: u64, whole: bool) -> Self {
        let now = Instant::now();
        Self {
            id,
            heard: String::new(),
            steps: vec![],
            touched: now,
            last_heard: now,
            finished: None,
            was: None,
            over: (0, 0),
            recorded: (0, 0),
            vain: (0, 0),
            utterance: String::new(),
            phrase_checked: true,
            unseen: None,
            for_us: false,
            talked: Duration::ZERO,
            more: false,
            engaged: false,
            silence_looks: 0,
            screen_waits: 0,
            glanced: false,
            stills: 0,
            still: false,
            peeked: now,
            agreed: vec![],
            trouble: 0,
            resting: false,
            step: false,
            lasting: false,
            taken: 0,
            meant: 0,
            only_looked: 0,
            wrote: false,
            nudged: 0,
            knew: Default::default(),
            replied: None,
            led: 0,
            read: 0,
            pressed: 0,
            waiting: None,
            waiting_since: now,
            look_in: None,
            back: vec![],
            back_for: 0,
            spoken: now,
            again: None,
            sent_back: false,
            not_there: vec![],
            unnamed: 0,
            whole,
            open: false,
            begun: None,
            answers: 0,
            told: false,
            called: None,
        }
    }

    /// How long ago the newest words came, and what can be heard now. Only facts: whether more will follow nobody knows, not even from a key that
    /// is still held.
    fn silence(&self) -> String {
        let ms = self.last_heard.elapsed().as_millis();
        if self.open { format!("The last of these words came {ms} ms ago, and somebody is speaking right now") } else if self.whole { format!("That was said completely, {ms} ms ago") } else { format!("Silence since the last word: {ms} ms") }
    }

    /// Whatever is waited for from now on is something else.
    fn wait_anew(&mut self) {
        (self.screen_waits, self.glanced, self.stills, self.still) = (0, false, 0, false);
    }

    /// The user has said something to us.
    fn spoken_to(&mut self) {
        self.meant = self.heard.len();
        self.spoken = Instant::now();
        // talk in the background does not count, only words for us
        (self.only_looked, self.taken) = (0, 0);
        self.talked = Duration::ZERO;
    }

    /// An answer to these words has led to something.
    fn led_to(&mut self, heard: usize) {
        self.led = self.led.max(heard);
    }

    /// Nothing is left to do.
    fn ends(&mut self) {
        // to say so once more is not to have done anything
        if self.finished.is_none() {
            self.vain = (0, 0);
        }
        (self.finished, self.over) = (Some(Instant::now()), (self.led, self.steps.len()));
    }

    /// What the executor still holds down, as far as the results say.
    fn holding(&self) -> Vec<&str> {
        let since = self.steps.iter().rposition(|s| s.text == "release" && s.result.starts_with(DONE)).map_or(0, |i| i + 1);
        self.steps[since..].iter().filter(|s| s.result.starts_with(DONE)).filter_map(|s| s.text.strip_prefix("hold(")?.strip_suffix(')')).collect()
    }

    /// What was said from this place on. Should the place ever lie inside a character, all of that character was: rather heard twice than
    /// lost.
    fn since(&self, at: usize) -> &str {
        &self.heard[self.heard.floor_char_boundary(at)..]
    }

    /// Words that were not meant for us go, and what was done about them goes with them: it must not count for the words that come next.
    fn forget_talk(&mut self) {
        self.heard.truncate(self.meant);
        self.unseen = None;
        self.led = self.led.min(self.meant);
        self.read = self.read.min(self.meant);
        self.pressed = self.pressed.min(self.meant);
        self.vain.1 = self.vain.1.min(self.meant);
        self.over.0 = self.over.0.min(self.meant);
        self.recorded.0 = self.recorded.0.min(self.meant);
        self.replied = self.replied.map(|(f, heard)| (f, heard.min(self.meant)));
    }

    /// Something has already been done about everything that was said.
    fn dealt_with(&self) -> bool {
        self.led > 0 && self.nothing_new(self.since(self.led))
    }

    /// All that was said has been answered on the screen, and nothing was done since. So the user is looking at that.
    fn answered(&self) -> bool {
        let last = self.steps.iter().rfind(|s| !s.aside() && s.theirs.is_none()).and_then(|s| s.text.split(['(', ' ']).next());
        self.dealt_with() && last.is_some_and(|n| ["reply", "ask_confirm", "draw", "label", "edit_text", "move_mark", "restyle"].contains(&n))
    }

    /// Something was said since an answer last knew all the words, while the work was going on.
    fn spoken_up(&self) -> bool {
        self.finished.is_none() && self.led > 0 && self.read > 0 && !self.nothing_new(self.since(self.read))
    }

    /// These words say nothing that could change what was decided before them: "吧。" after "擦掉". In a dictation every word counts,
    /// but there has to be one.
    fn nothing_new(&self, words: &str) -> bool {
        words.is_empty() || phrases::is_tail(words) && !self.steps.iter().any(|s| s.text.starts_with("type_text"))
    }

    /// Answers so far that did something, however many steps each had, without those that only drew or wrote on the screen.
    #[cfg(test)]
    fn acts(&self) -> usize {
        self.steps.iter().filter(|s| !s.mark).map(|s| s.flight).collect::<std::collections::BTreeSet<_>>().len()
    }

    /// `screens`: one line about the displays, empty when there is only one.
    fn prompt(&self, screens: &str, seen: &Seen) -> String {
        let mut s = if screens.is_empty() { String::new() } else { format!("{screens}\n") };
        s += &self.said("What the user has said in this task", &self.heard);
        s += "Steps so far:";
        if self.steps.is_empty() {
            s += " none";
        }
        // a mark is described where the marks are listed; the log only says that it was made. Everything that changed one afterwards stays
        // as it was, and so does the last of several drawings of the same mark: that is how the model knows what it has corrected already.
        let there = |id: &str| seen.marks.iter().any(|m| m.id == id);
        let short = |i: usize, id: &str| {
            let same = |s: &Step| s.made.as_deref() == Some(id);
            let (before, after) = (self.steps[..i].iter().any(same), self.steps[i + 1..].iter().any(same));
            after || there(id) && !before || self.steps[i].text.starts_with("reply(") && seen.past.iter().any(|p| p.id == id)
        };
        s + &self.story(&self.lines(true, short))
    }

    /// The log, and between its lines what the user had said by then. Told apart, nobody can see whether the last words have been answered, and
    /// a conversation that began after the answer gave it once more (2026-12-30: 12 times in 11 minutes).
    fn story(&self, lines: &[Line]) -> String {
        let (mut s, mut words, mut few) = (String::new(), 0, Few::default());
        let old = lines.len().saturating_sub(LINES_IN_FULL) / LINES_BLOCK * LINES_BLOCK;
        for (i, l) in lines.iter().enumerate() {
            let st = &self.steps[l.step];
            let known = self.knew.get(&st.flight).map_or(words, |k| self.heard.floor_char_boundary(*k));
            if known > words {
                let new = self.heard[words..known].trim();
                if !new.is_empty() {
                    s += &format!("{}\n   The user: {}", few.told(), ending(new, WORDS_TOLD));
                }
                words = known;
            }
            if i < old && !st.stays() {
                few.add(i + 1, st.name(), clip(&l.text, OLD_LINE));
                continue;
            }
            s += &format!("{}\n{}", few.told(), if i < old && !st.aside() { clip(&l.text, OLD_LINE) } else { l.text.clone() });
        }
        s += &few.told();
        let (tail, new) = self.after_it(lines.last().map_or(0, |l| self.steps[l.step].flight), words);
        if words > 0 && !tail.is_empty() {
            s += &format!("\n{TAIL} {}\n{TAIL_THEN}", ending(tail, WORDS_TOLD));
        }
        match (words, new.is_empty()) {
            (0, _) => {}
            (_, true) if !tail.is_empty() => {}
            (_, true) => s += "\nThe user has said nothing more since that was decided",
            (_, false) => s += &format!("\nSince then the user has said: {}", ending(new, WORDS_TOLD)),
        }
        s
    }

    /// What was said since `from`, which this answer did not know: what had been said when it could be read, and what came after that.
    fn after_it(&self, flight: u64, from: usize) -> (&str, &str) {
        let read = self.replied.filter(|a| a.0 == flight).map_or(from, |a| a.1.max(from));
        let (from, read) = (self.heard.floor_char_boundary(from), self.heard.floor_char_boundary(read));
        (self.heard[from..read].trim(), self.heard[read..].trim())
    }

    fn said(&self, what: &str, words: &str) -> String {
        format!("{what}: {words}\n{}\n", self.silence())
    }

    /// The log line by line. What one answer has put on the screen goes on one line if `short` says so, by the names of the marks.
    /// `notes`: with the names and what the model wrote down for later.
    fn lines(&self, notes: bool, short: impl Fn(usize, &str) -> bool) -> Vec<Line> {
        let mut all: Vec<Line> = vec![];
        // the names so far on a line that can still grow, and what they belong to
        let mut open: Option<(u64, &str, String)> = None;
        for (i, st) in self.steps.iter().enumerate().filter(|(_, s)| notes || !s.aside()) {
            let Some(id) = st.made.as_ref().filter(|id| short(i, id)) else {
                open = None;
                all.push(Line { step: i, text: format!("{}. {} -> {}", all.len() + 1, st.told(), st.result) });
                continue;
            };
            let mut name = format!("{} {id:?}", st.text.split('(').next().unwrap_or_default());
            if st.text.ends_with("finished=false)") {
                name += " (finished=false)";
            }
            let names = match open.take().filter(|o| o.0 == st.flight && o.1 == st.result) {
                Some((_, _, names)) => {
                    all.pop();
                    format!("{names}, {name}")
                }
                None => name,
            };
            all.push(Line { step: i, text: format!("{}. {names} -> {}", all.len() + 1, st.result) });
            open = Some((st.flight, &st.result, names));
        }
        all
    }
}

/// How things stood when a question was asked. What has come since then is news to whoever goes on from its answer.
#[derive(Clone)]
struct Known {
    task: u64,
    heard: usize,
    steps: usize,
    frame: Arc<Frame>,
    /// The picture was as sharp as it can be.
    sharp: bool,
    /// The newest of the earlier screens.
    page: i32,
    /// The earlier screens that the conversation has seen with this question.
    back: Vec<i32>,
    /// The way it went to the model, see `ways`. A conversation stays on it.
    way: Option<Arc<str>>,
    /// Somebody was speaking.
    open: bool,
    /// It was certain that nothing more would follow.
    whole: bool,
    /// The last step was to wait for something that may not be on the picture yet.
    awaits: bool,
    /// It was the user's turn, or the screen's, before this was asked.
    rested: bool,
    /// It has been told that the old pictures are about to go.
    clearing: bool,
    /// How long the conversation was with its first answer. None: this begins one.
    base: Option<u64>,
    /// The user's preferences it has been told.
    preferences: Arc<str>,
    asked: Instant,
}

/// A place whose looks the model wants to see with the next picture.
struct Filmed {
    flight: u64,
    /// Two corners on the desktop.
    part: [(i32, i32); 2],
    /// When the picture was taken that the model had in front of it.
    seen: Instant,
}

/// The answer from which the conversation goes on.
struct Head {
    flight: u64,
    at: From,
    calls: Vec<(String, String)>,
    tokens: u64,
    /// So many of them it has had from its first answer on.
    base: u64,
    known: Known,
    /// Nobody was waiting for it any more when it came, so nothing of it was done.
    void: bool,
}

/// A task that is over, was put off or was stopped.
struct Past {
    at: Instant,
    task: Task,
    ending: &'static str,
}

struct Flight {
    t0: Instant,
    why: &'static str,
    basis: Basis,
    /// None for a question over the line: its answer is read to the end in any case, so that its cost is known.
    abort: Option<AbortHandle>,
    /// Only where nothing goes on from an answer: it ends as soon as nobody waits for it any more, see `see_out`.
    cancel: Option<AbortHandle>,
    known: Known,
    /// Something came of it, so that it is part of the conversation.
    won: bool,
    /// Some output arrived.
    got: bool,
    /// Its step was carried out; only more of them and the usage report are still to come.
    used: bool,
    hedged: bool,
    waits: Option<WaitFor>,
    /// Newest sign that more steps of this answer are on their way.
    alive: Instant,
    /// Newest sign of anything at all.
    heard_of: Instant,
    /// Some of it could not be read, and the model has to be told.
    misread: bool,
    /// So many milliseconds until it began to do something.
    first: Option<u64>,
    /// What it has thought so far, if that can be heard.
    thoughts: String,
    /// It has only written something, and that has been seen to.
    spoke: bool,
    /// Asked while the steps of another answer were being done.
    between: Option<Between>,
}

impl Drop for Flight {
    fn drop(&mut self) {
        if let Some(a) = &self.abort {
            a.abort();
        }
    }
}

struct Acting {
    flight: u64,
    generation: u64,
    /// What the step being done goes by.
    basis: Basis,
    running: Option<usize>,
    /// The picture the whole answer was decided on.
    seen: Basis,
    /// These words are known to whoever has decided that it is done like this.
    heard: usize,
    /// The user was asked before it and has said yes, as before something that cannot be taken back.
    agreed: bool,
    /// More steps of the same answer, in desktop coordinates. They are done one after another without asking in between. Whether they had
    /// the effect they were meant to have is for the model to say, from the next picture.
    queue: VecDeque<Queued>,
    /// Nothing more is taken from this answer: what follows cannot have been decided on that picture, or needs the user's word.
    closed: bool,
    /// The executor is through with what there is, and since then the rest of the answer is awaited.
    idle: Option<Instant>,
    /// The window in front when the newest step began.
    front: u64,
    /// Where this answer has pressed so far.
    pressed: Vec<(i32, i32)>,
    /// It is carried out even where its targets have changed since.
    insist: bool,
    /// Where its own texts and filled shapes lay that it has wiped: what is under them nobody has seen yet.
    wiped: Vec<[f32; 4]>,
}

impl Acting {
    /// `a`: in desktop coordinates.
    fn unseen(&self, a: &Action) -> bool {
        a.places().any(|p| self.wiped.iter().any(|r| annotate::holds(r, (p.0 as f32, p.1 as f32))))
    }
}

struct Queued {
    action: Action,
    call: String,
    target: Option<Pressed>,
}

/// Only for the log: would it have been right to press all the same?
struct HeldBack {
    step: usize,
    at: Instant,
    point: (i32, i32),
}

/// For the log.
fn told_in_numbers(r: Option<crate::frame::Recolored>) -> serde_json::Value {
    let short = |v: f64| (v * 100.0).round() / 100.0;
    r.map_or(serde_json::Value::Null, |r| json!({"changed": short(r.changed), "alike": r.alike.map(short), "contrast": [short(r.contrast.0), short(r.contrast.1)], "shift": r.shift.map(short)}))
}

fn close_by(p: (i32, i32), q: (i32, i32)) -> bool {
    (p.0 - q.0).abs() <= 16 && (p.1 - q.1).abs() <= 16
}

/// How long to wait before the `n`th try.
fn later(n: u32) -> Duration {
    Duration::from_secs(1 << n.min(6)).min(RETRY_MOST)
}

/// The screen has changed since the question that is still open.
const AFRESH: &str = "afresh";

fn after_marks(why: &str) -> bool {
    matches!(why, REVIEW | CLICKED | LOST | TIDY)
}

/// Follows at once from an answer whose last bytes may still be on their way.
fn follows(why: &str) -> bool {
    matches!(why, STOPS_SHORT | BETWEEN | "next step" | "stale" | "looked back" | "look closer" | "switched" | "no such screen" | "display")
}

/// The picture on which a mark was put where it is.
struct Placed {
    id: String,
    /// Tells this place of the mark from earlier ones.
    stamp: u64,
    frame: Arc<Frame>,
    /// What it points at has gone.
    lost: bool,
}

impl Flight {
    fn new(why: &'static str, basis: Basis, known: Known, abort: Option<AbortHandle>) -> Self {
        let now = Instant::now();
        Self { t0: now, why, basis, abort, cancel: None, known, won: false, got: false, used: false, hedged: false, waits: None, alive: now, heard_of: now, misread: false, first: None, thoughts: String::new(), spoke: false, between: None }
    }

    /// Only looks after the marks.
    fn looks(&self) -> bool {
        after_marks(self.why)
    }

    /// For the log: one that is given up never tells how much it has thought.
    fn so_far(&self, id: u64, log: &Log) -> serde_json::Value {
        json!({"id": id, "ms": self.t0.elapsed().as_millis() as u64, "thoughts": log.thoughts(&self.thoughts)})
    }
}

/// An answer that draws or writes, while it arrives.
struct Marking {
    flight: u64,
    why: &'static str,
    /// The mark whose points or words are still on their way.
    open: Option<String>,
    /// The answer being written: its id and where it starts.
    reply: Option<(String, P)>,
    /// There is something new to see, worth a look whether it came out well.
    drew: bool,
    /// Nothing but wiping so far.
    only_wiped: bool,
}

/// What a pen draws through these points of the desktop.
fn shape(pen: Pen, p: &[P], scale: f32) -> Option<Shape> {
    let (a, b) = (*p.first()?, *p.last()?);
    let around = || {
        let mut r = p.iter().fold([a.0, a.1, a.0, a.1], |r, p| [r[0].min(p.0), r[1].min(p.1), r[2].max(p.0), r[3].max(p.1)]);
        // a single point is still something to go around
        for k in 0..2 {
            let short = (16.0 * scale - (r[k + 2] - r[k])).max(0.0) / 2.0;
            (r[k], r[k + 2]) = (r[k] - short, r[k + 2] + short);
        }
        r
    };
    match pen {
        Pen::Circle => Some(Shape::Circle(around())),
        Pen::Box => Some(Shape::Box(around())),
        _ if p.len() < 2 || a == b && p.len() == 2 => None,
        Pen::Arrow => Some(Shape::Arrow(a, b)),
        Pen::Line => Some(Shape::Line(p.to_vec())),
    }
}

struct Confirm {
    what: String,
    step: usize,
    since: Instant,
    heard: usize,
    /// The answer it comes from.
    flight: u64,
    /// What that was decided on and which marks were on the picture; None if something had come up that it did not know about.
    asked: Option<(guessing::Asked, Vec<String>)>,
    /// What it has written down for a yes. It arrives after the question.
    then: Vec<Action>,
}

struct Session {
    id: u64,
    audio_tx: mpsc::UnboundedSender<Vec<i16>>,
    _audio: Option<audio::Capture>,
    _screen: Option<capture::Capture>,
    up: bool,
}

pub struct Opts {
    pub source: Source,
    pub sim: Option<Arc<Sim>>,
    pub execute: bool,
    /// Play the wav while the session is still connecting, as a real microphone would.
    pub early_audio: bool,
    /// Leave after the wav ended and everything is quiet, or after this long.
    pub once: Option<Duration>,
    pub autostart: bool,
    /// The microphone already shown to the user at the start.
    pub mic: String,
    /// Test only: pretend the user clicks this long after the first word.
    pub touch: VecDeque<(Duration, Option<(i32, i32)>)>,
    /// Test only: pretend the user types these, each once the one before is done.
    pub say: VecDeque<String>,
}

pub struct Agent {
    pub cfg: Config,
    pub view: Arc<View>,
    /// The display shown in the newest picture.
    display: usize,
    /// The display the model asked for, until its picture arrives.
    switching: Option<usize>,
    pub log: Log,
    pub ledger: Ledger,
    pub vision: Arc<Vision>,
    pub store: Arc<FrameStore>,
    pages: Arc<Pages>,
    pub generation: Arc<AtomicU64>,
    pub jobs: std::sync::mpsc::Sender<Job>,
    pub tx: mpsc::UnboundedSender<Ev>,
    pub opts: Opts,
    hearing: Hearing,
    /// Presses of the key to talk with whose words have not been passed on yet.
    talks: VecDeque<Talk>,
    /// Where the taskbar is on the display with this point.
    taskbar: fn((i32, i32)) -> Option<[i32; 4]>,
    /// Whether the program of this name has a window already.
    /// The last recording that could not be written down.
    unwritten: Unwritten,
    /// What the user has typed so far.
    typing: String,
    /// A question that waits for the first picture.
    put_off: Option<&'static str>,
    /// Pictures from before this moment are too old to go by.
    fresh: Option<Instant>,
    session: Option<Session>,
    task: Task,
    flights: BTreeMap<u64, Flight>,
    /// Where the conversation goes on from, if there is one.
    head: Option<Head>,
    /// Answers that were given up before their end; it may still come.
    tails: BTreeMap<u64, overtaken::Tail>,
    /// Answers that nobody waits for any more, but that are given to their end: why they were given up. For the log.
    gone: BTreeMap<u64, &'static str>,
    laps: Laps,
    snaps: Snaps,
    /// A press that was held back because its target had changed.
    held_back: Option<HeldBack>,
    /// What became of steps that were not even begun: the answer, the function call, the kind of step, the result.
    fates: Vec<(u64, String, String, String)>,
    /// A question that waits for the end of the answer it follows from.
    held: Option<(Instant, &'static str)>,
    line_failures: u32,
    /// This model answers without a function even though it has been told how to answer.
    writes: bool,
    line_failed: Instant,
    /// So many of the next pictures are to be sharp: the model has asked for one, and whoever reads small print seldom needs it only once.
    sharp: u32,
    /// The part of the screen it wants to see enlarged, and the answer that asked for it.
    closer: Option<(u64, [i32; 4])>,
    /// The place it wanted to watch.
    filmed: Option<Filmed>,
    /// What the user reads at the top of the screen.
    name: Option<String>,
    bar: Option<Bar>,
    /// What the ball was told last.
    face: ui::Face,
    /// The microphone is to be open all the time, but the user has switched it off and types: until it is wanted again there is a session without it.
    quiet: bool,
    /// Since when somebody listens.
    greeted: Instant,
    tip: Tip,
    /// It has been told to stay on the screen.
    stays: bool,
    /// When the last task that is gone by now was done; None if it ended in another way.
    was_done: Option<Instant>,
    /// The user has stopped everything; until they say something new nothing is begun.
    stopped: bool,
    /// Nobody listens until the user wants it again, see `Face::off`.
    off: bool,
    acting: Option<Acting>,
    pub ink: Ink,
    /// Set while the answer in `acting` draws.
    marking: Option<Marking>,
    placed: Vec<Placed>,
    tracker: Tracker,
    /// Since when something that a mark points at is gone, and when the model last got a picture.
    lost_since: Instant,
    looked: Instant,
    /// Since when an open task has stood still, see `stands_still`.
    stood: Option<Instant>,
    /// Look at the screen again once it is ready: since when that is wanted, and why.
    look: Option<(Instant, &'static str)>,
    /// The screen before the user clicked.
    before_click: Option<Arc<Frame>>,
    /// Marks the user closed, and when.
    closed: Vec<(String, Instant)>,
    replies: u32,
    /// How many steps each answer had that did something.
    rows: Vec<usize>,
    /// When the user took over, and how much had been heard by then.
    paused: Option<(Instant, usize)>,
    /// When the user last pressed something themselves.
    touch: Instant,
    /// Whether they have a button of the mouse down.
    drags: fn() -> bool,
    next: Arc<Next>,
    confirm: Option<Confirm>,
    dirty: bool,
    deaf_until: Instant,
    last_voice: Instant,
    /// The microphone was opened with the button beside the line and not with the key: when there was last a voice, and whether there was one at all.
    by_hand: Option<(Instant, bool)>,
    /// The user has been told that something is wrong.
    troubled: bool,
    /// So often it was asked again because nothing came, since the service last gave a sign or the user said something new.
    unheard: u32,
    reconnects: u32,
    /// The line of the speech model is gone: when to connect again.
    reopen: Option<Instant>,
    /// Looks at left-over texts still to come, and when something was last drawn or written.
    tidy: (usize, Instant),
    wav_ended: Option<Instant>,
    monitor: Monitor,
    mic: String,
    mic_lost: bool,
    /// Chunks and overruns since the last `mic_level` line in the log, and when that was.
    mic_stats: (u32, u32, f32, Instant),
    counter: u64,
    practice: bool,
    /// Tasks that are over or were put off.
    past: VecDeque<Past>,
    /// With an open microphone: somebody is speaking, or what they said is not here yet.
    coming: bool,
    /// With an open microphone: what is said is written down while it is being said, see `word_by_word`; it is certain that these are all
    /// the words; and when the sentence began that the last of them belong to.
    letters: bool,
    written: bool,
    sentence: Option<Instant>,
    talk: Talked,
    /// There was nothing to do with what was said last, while something is agreed on that lasts: they tell something, or want nothing done.
    keeps_still: bool,
    /// When the connections were last used, or made ready.
    warmed: Instant,
    /// What is kept about the user.
    kept: Kept,
    /// Guesses while the user is still talking, if that is switched on.
    guesser: Option<guessing::Guesser>,
}

pub struct Parts {
    pub cfg: Config,
    pub view: Arc<View>,
    pub log: Log,
    pub ledger: Ledger,
    pub vision: Arc<Vision>,
    pub store: Arc<FrameStore>,
    pub pages: Arc<Pages>,
    pub generation: Arc<AtomicU64>,
    pub next: Arc<Next>,
    pub tip: Tip,
    pub jobs: std::sync::mpsc::Sender<Job>,
    pub tx: mpsc::UnboundedSender<Ev>,
    pub ink: Ink,
    pub opts: Opts,
    pub hearing: Hearing,
    pub memory: Option<crate::memory::Memory>,
}

/// The instructions say how large a text of ours usually is, as a part of the screen. Where that is far off, because the display has another shape
/// or scaling, it is said in pixels.
fn usual_text(screen: (u32, u32), scale: f32, sent: (u32, u32)) -> String {
    // one line with the space around it, and one Chinese character
    let (line, letter) = (40.0 * scale / screen.1 as f32, crate::annotate::FONT * scale / screen.0 as f32);
    if (0.02..=0.05).contains(&line) && (0.004..=0.015).contains(&letter) {
        return String::new();
    }
    format!(" On this screen a line of text of yours in the normal size is {:.0} pixels high, and a Chinese character {:.0} wide.", line * sent.1 as f32, letter * sent.0 as f32)
}

impl Agent {
    pub fn new(p: Parts) -> Self {
        let now = Instant::now();
        let snaps = Snaps::start(&p.cfg.log);
        let Parts { cfg, view, log, ledger, vision, store, pages, generation, next, tip, jobs, tx, ink, opts, hearing, memory } = p;
        // tests must not depend on this computer, nor on what the user is doing meanwhile
        let taskbar: fn((i32, i32)) -> Option<[i32; 4]> = if opts.sim.is_some() || cfg!(test) { |_| None } else { displays::taskbar };
        let drags: fn() -> bool = if opts.sim.is_some() || cfg!(test) { || false } else { || crate::input::real_buttons_held(&[]) };
        let (practice, off) = (!opts.execute && opts.sim.is_none(), !opts.autostart);
        let news = tx.clone();
        let guesser = guessing::Guesser::new(&cfg, &vision, &log);
        let tracker = Tracker::start(store.clone(), ink.watch.clone(), move |n| news.send(Ev::Track(n)).is_ok());
        Self {
            practice,
            display: view.want(),
            view,
            switching: None,
            cfg,
            log,
            ledger,
            vision,
            store,
            pages,
            generation,
            jobs,
            tx,
            opts,
            session: None,
            task: Task::new(1, matches!(hearing, Hearing::Held(_))),
            hearing,
            talks: VecDeque::new(),
            taskbar,
            unwritten: None,
            typing: String::new(),
            put_off: None,
            fresh: None,
            flights: BTreeMap::new(),
            guesser,
            head: None,
            tails: BTreeMap::new(),
            gone: BTreeMap::new(),
            laps: Laps::default(),
            snaps,
            held_back: None,
            fates: vec![],
            held: None,
            line_failures: 0,
            writes: false,
            line_failed: Instant::now(),
            sharp: 0,
            closer: None,
            filmed: None,
            name: None,
            bar: None,
            face: Default::default(),
            quiet: false,
            greeted: now,
            tip,
            stays: false,
            was_done: None,
            stopped: false,
            off,
            acting: None,
            ink,
            marking: None,
            placed: Vec::new(),
            tracker,
            lost_since: now,
            looked: now,
            stood: None,
            look: None,
            before_click: None,
            closed: vec![],
            replies: 0,
            rows: vec![],
            paused: None,
            touch: now,
            drags,
            next,
            confirm: None,
            dirty: false,
            deaf_until: now,
            last_voice: now,
            by_hand: None,
            troubled: false,
            unheard: 0,
            reconnects: 0,
            reopen: None,
            tidy: (0, now),
            wav_ended: None,
            monitor: Monitor::new(now),
            mic: "测试音频".into(),
            mic_lost: false,
            mic_stats: (0, 0, 0.0, now),
            counter: 1,
            past: VecDeque::new(),
            coming: false,
            letters: false,
            written: true,
            sentence: None,
            talk: Talked::new(),
            keeps_still: false,
            warmed: now,
            kept: Kept::new(memory),
        }
    }

    /// Something is wrong, and there is a button for it.
    fn trouble(&mut self, x: Trouble) {
        self.log.ev("trouble", json!({"what": format!("{x:?}")}));
        self.troubled = true;
        ui::front(ui::Front::Trouble(Some(x)));
    }

    fn no_trouble(&mut self) {
        if std::mem::take(&mut self.troubled) {
            ui::front(ui::Front::Trouble(None));
        }
    }

    /// Whose service hears the user.
    fn ears(&self) -> crate::config::Api {
        match &self.hearing {
            Hearing::Open(Ears::Writer(t)) | Hearing::Held(Some(t)) => t.api(),
            _ => crate::config::Api::OpenAi,
        }
    }

    fn next_id(&mut self) -> u64 {
        self.counter += 1;
        self.counter
    }

    pub async fn run(mut self, mut rx: mpsc::UnboundedReceiver<Ev>) {
        let t0 = Instant::now();
        let mut tick = tokio::time::interval(Duration::from_millis(40));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        if self.opts.autostart {
            self.open_session();
        }
        // what was left when the program was closed the last time
        self.write_up();
        let ctrl_c = tokio::signal::ctrl_c();
        tokio::pin!(ctrl_c);
        // Windows allows a few seconds for this, enough to let go of everything and book the costs
        let mut closing = tokio::signal::windows::ctrl_close().ok();
        loop {
            tokio::select! {
                Some(ev) = rx.recv() => {
                    if matches!(ev, Ev::Leave) {
                        // what the user did last counts for whatever comes after this
                        self.show_bar();
                        break;
                    }
                    self.on(ev)
                }
                _ = tick.tick() => {
                    self.on_tick();
                    if let Some(max) = self.opts.once {
                        let idle = self.flights.is_empty() && self.acting.is_none() && self.look.is_none() && !self.listening() && self.put_off.is_none() && !self.kept.pending() && self.task.touched.elapsed() > Duration::from_secs(4);
                        let over = self.wav_ended.is_some_and(|t| t.elapsed() > Duration::from_secs(4)) && idle && self.confirm.is_none();
                        if over || t0.elapsed() > max || (self.session.is_none() && !self.kept.pending() && t0.elapsed() > Duration::from_secs(1)) {
                            break;
                        }
                    }
                }
                _ = &mut ctrl_c => break,
                _ = async {
                    match &mut closing {
                        Some(c) => drop(c.recv().await),
                        None => std::future::pending().await,
                    }
                } => break,
            }
        }
        self.drop_work();
        self.kept.leaves();
        let task = std::mem::replace(&mut self.task, Task::new(0, false));
        if task.engaged {
            self.remember(task, false);
        }
        ui::live(String::new());
        // a session of GPT Live says at its end what it has cost
        if matches!(self.hearing, Hearing::Open(Ears::Live(_))) && self.session.take().is_some() {
            let _ = tokio::time::timeout(Duration::from_secs(6), async {
                while let Some(ev) = rx.recv().await {
                    if matches!(ev, Ev::Listen(_, ListenEv::Down { .. })) {
                        break;
                    }
                }
            })
            .await;
        }
        let (run, today, total) = self.ledger.spent();
        let (all, rows, most) = (self.rows.len(), self.rows.iter().filter(|n| **n > 1).count(), self.rows.iter().max().copied().unwrap_or(0));
        self.log.ev("exit", json!({"usd": run, "acting_answers": all, "with_several_steps": rows, "most_steps": most}));
        say!("费用：本次 ${run:.4}，今日 ${today:.3}，累计 ${total:.3}");
        if self.vision.auth.plan().is_some() {
            say!("模型请求使用 ChatGPT 订阅，按 API 价格约 ${:.4}。用量：{}", self.ledger.worth(), crate::chatgpt::USAGE);
        }
    }

    fn on(&mut self, ev: Ev) {
        match ev {
            Ev::Listen(id, e) => {
                if self.session.as_ref().is_some_and(|s| s.id == id) {
                    self.on_listen(e)
                }
            }
            Ev::Model(id, size, e) => self.on_model(id, size, e),
            Ev::Executed(o) => self.on_executed(o),
            Ev::Guard(g) => self.on_guard(g),
            Ev::ScreenWaited(task) => {
                if task == self.task.id && self.flights.is_empty() && self.acting.is_none() {
                    self.screen_ready();
                }
            }
            Ev::Audio(e) => self.on_audio(e),
            Ev::Track(n) => self.on_track(n),
            Ev::Written(id, words, left) => self.on_written(id, words, left),
            Ev::SoFar(id, s) => self.on_so_far(id, s),
            Ev::Speaks(id, more) => self.on_speaks(id, more),
            Ev::Typed(t) => self.on_typed(t),
            Ev::Guess(id, e) => self.on_guess(id, e),
            Ev::Leave => {}
        }
        self.show_bar();
    }

    /// What stands at the top of the screen while something is going on: what the model calls it, and the button that stops it. It is there
    /// from the moment the user has said what they want until it is done, and as long as it is our turn something in it moves.
    fn bar(&self) -> Option<Bar> {
        if !self.session.as_ref().is_some_and(|s| s.up) {
            return None;
        }
        let t = &self.task;
        let at_work = (!t.resting || t.waiting.is_some() || t.step) && (self.paused.is_none() || self.pause().is_some());
        // as long as the name is there, everything that is said goes to the model
        let named = self.name.is_some() && self.open();
        // the first answer may take a while, and until then nothing else shows that the user was heard
        // but where people talk to each other, it would come and go with every sentence of theirs
        let asked = self.whole() || !self.among_others() && !self.flights.is_empty();
        // it goes on after the end, if that is certain
        let again = self.stands_by() && t.for_us && !self.among_others() && self.flights.values().any(|f| !f.looks() && f.known.heard > t.over.0);
        let working = (self.begun() || asked) && t.engaged && (t.finished.is_none() || again) && (at_work || named) && self.confirm.is_none();
        let text = match &self.name {
            _ if self.recording() => return Some(self.at_the_top("聆听中", working, false)),
            _ if self.listening() && !self.key_is_down() => return Some(self.at_the_top("正在转写", working, true)),
            _ if !working && !self.whole() && self.greeted.elapsed() < GREETING => return Some(self.at_the_top("聆听中", false, false)),
            _ if !working => return None,
            Some(n) => n,
            None if t.step => "等待用户操作",
            None => "执行中",
        };
        Some(self.at_the_top(text, true, at_work && !t.step && self.paused.is_none()))
    }

    /// The model has taken the task up.
    fn begun(&self) -> bool {
        self.acting.is_some() || self.name.is_some() || self.task.steps.iter().any(|s| s.flight > 0)
    }

    /// Whether a task is going on decides what becomes of the words, if the user wants it so. Whoever holds a key while speaking means us anyway.
    fn by_task(&self) -> bool {
        self.cfg.live.open_task && !self.whole()
    }

    /// A task is going on: the model has taken it up and has not said that it is over. Whatever is said now goes to the model, which knows
    /// what was agreed on, and not only what sounds like a request. It is not for ever, for a model may forget to say that it is through.
    fn open(&self) -> bool {
        self.by_task() && self.task.engaged && (self.task.finished.is_none() || self.stands_by()) && self.begun() && !self.talked_enough()
    }

    /// It is over, but the user may just be looking at what came of it, and go on from there.
    fn stands_by(&self) -> bool {
        self.by_task() && self.task.finished.is_some() && self.task.vain.0 < IN_VAIN
    }

    /// New words after the end have led to nothing.
    fn in_vain(&mut self, read: usize) {
        self.task.vain = (self.task.vain.0 + 1, read);
        self.log.ev("in_vain", json!({"times": self.task.vain.0}));
    }

    /// It is over, and there is nothing new that the model could be asked about.
    fn settled(&self) -> bool {
        self.task.finished.is_some() && !(self.task.more && self.stands_by())
    }

    /// The task was over already when this was asked.
    fn after_the_end(&self, id: u64) -> bool {
        self.task.finished.is_some_and(|t| self.flights.get(&id).is_some_and(|f| f.known.asked > t))
    }

    /// The model does something again in a task that was over, so it goes on, under the name it had.
    fn goes_on(&mut self) {
        if self.task.finished.take().is_some() {
            self.log.ev("goes_on", json!({"name": self.task.was.is_some()}));
            (self.task.more, self.task.vain) = (false, (0, 0));
            self.name = self.name.take().or(self.task.was.take());
        }
    }

    /// The model gives what is wanted now a name. If that is not the one it had, the task that stood by is over for good, and this is another.
    fn goes_on_as(&mut self, name: &str) {
        if self.task.called.as_deref() != Some(name) {
            self.log.ev("another_task", json!({}));
            self.put_on_record(&self.task, self.task.over, FINISHED);
            (self.task.recorded, self.task.begun, self.task.answers) = (self.task.over, Some((Instant::now(), self.ledger.model())), 0);
        }
        self.goes_on();
    }

    /// People have talked for so long without the model doing anything about it that they cannot mean us.
    fn talked_enough(&self) -> bool {
        let most = self.cfg.live.task_talk_s;
        self.task.talked >= if most == 0 || self.task.lasting { SHUT } else { Duration::from_secs(most) }
    }

    /// The model does something about these words, so they were meant for us, whatever was thought of them.
    fn taken_up(&mut self, heard: usize) {
        if self.by_task() {
            self.task.meant = self.task.meant.max(heard.min(self.task.heard.len()));
            self.task.talked = Duration::ZERO;
        }
    }

    fn at_the_top(&self, text: &str, stop: bool, moves: bool) -> Bar {
        let d = self.view.displays().get(self.display).copied();
        Bar { text: text.into(), stop, moves, screen: d.map_or([0, 0, 1920, 1080], |d| [d.x, d.y, d.w as i32, d.h as i32]), scale: d.map_or(1.0, |d| d.scale as f32 / 100.0) }
    }

    /// What the user wanted is not done yet, whether it is our turn or theirs.
    fn under_way(&self) -> bool {
        self.task.engaged && self.task.finished.is_none() && self.task.talked != SHUT && self.begun()
    }

    /// So long a task stands by once it is done.
    fn standby(&self) -> Duration {
        Duration::from_secs(self.cfg.session.stand_by_s)
    }

    /// Our pointer waits where it did something last, also for a while after the end: one small thing often follows the other, and between them
    /// it does not matter who judges what is said, or that half a sentence led to nothing. But only work brings it out.
    fn pointer_stays(&self, bar: Option<&Bar>) -> bool {
        let wait = if self.whole() { Duration::from_secs_f64(self.cfg.mouse.rest_s) } else { self.standby() };
        let lately = [self.task.finished, self.was_done].iter().flatten().any(|t| t.elapsed() < wait);
        self.under_way() || self.stays && (lately || bar.is_some_and(|b| b.stop))
    }

    /// The same and more for the ball of the interface.
    fn face(&self) -> ui::Face {
        // where the user has switched the microphone off nobody listens
        let s = self.session.as_ref().filter(|_| !self.quiet);
        let (up, live) = (s.is_some_and(|s| s.up), !matches!(self.hearing, Hearing::Held(_)));
        ui::Face {
            bar: self.bar(),
            open: s.is_some(),
            up,
            off: self.off,
            live,
            hears: self.recording() || self.coming,
            mic: if live { up } else { self.recording() },
            typed_only: matches!(self.hearing, Hearing::Held(None)),
            question: self.confirm.as_ref().map(|c| c.what.clone()),
            lost: self.reopen.is_some(),
            place: self.view.displays().get(self.display).map(|d| ([d.x, d.y, d.w as i32, d.h as i32], d.scale as f32 / 100.0)),
        }
    }

    fn show_bar(&mut self) {
        if ui::has_front() {
            let face = self.face();
            if face != self.face {
                self.face = face.clone();
                ui::front(ui::Front::Face(face));
            }
        }
        let bar = self.bar();
        let stays = self.pointer_stays(bar.as_ref());
        if stays != std::mem::replace(&mut self.stays, stays) {
            if stays { self.tip.stay() } else { self.tip.leave() }
        }
        if bar == self.bar {
            return;
        }
        self.log.ev("bar", json!({"what": match &bar { None => "off", Some(b) if !b.stop => "listening", _ if self.name.is_some() => "name", _ => "working" }, "moves": bar.as_ref().is_some_and(|b| b.moves)}));
        if self.cfg.screen.stop_button {
            self.tip.bar(bar.clone());
        }
        self.bar = bar;
    }

    // ---- session ----

    fn open_session(&mut self) {
        self.off = false;
        if self.ledger.exhausted() {
            say!("已达到费用上限（[budget]）");
            self.trouble(Trouble::Budget);
            return;
        }
        if let Some(p) = self.vision.auth.plan() {
            p.go();
        }
        let id = self.next_id();
        let (audio_tx, audio_rx) = mpsc::unbounded_channel();
        let mut s = Session { id, audio_tx, _audio: None, _screen: None, up: false };
        if !self.whole() && (matches!(self.opts.source, Source::Mic(_)) || self.opts.early_audio) && !self.open_audio(&mut s) {
            return;
        }
        if self.opts.sim.is_none() {
            s._screen = Some(capture::start(self.store.clone(), self.cfg.screen.fps, self.view.clone()));
        }
        if self.open_mic() {
            self.open_ears(id, audio_rx);
        } else {
            self.open_whole(&mut s);
        }
        let vision = self.vision.clone();
        if let Some(l) = self.line() {
            l.open();
        }
        tokio::spawn(async move { vision.warm().await });
        self.look_for_a_quick_way();
        self.session = Some(s);
        self.last_voice = Instant::now();
        self.log.ev("session_open", json!({}));
        if self.whole() {
            self.play();
        }
    }

    fn open_audio(&mut self, s: &mut Session) -> bool {
        let tx = self.tx.clone();
        match audio::start(&self.opts.source, s.audio_tx.clone(), move |e| drop(tx.send(Ev::Audio(e)))) {
            Ok(a) => {
                s._audio = Some(a);
                true
            }
            Err(e) => {
                say!("无法打开麦克风：{e:#}");
                self.trouble(Trouble::NoMic);
                false
            }
        }
    }

    fn on_audio(&mut self, e: AudioEv) {
        if matches!(e, AudioEv::Opened(_) | AudioEv::Level(_)) {
            self.mic_is_open();
        }
        match e {
            AudioEv::Opened(m) => {
                self.log.ev("mic_open", json!({"name": m.name, "default": m.default, "rate": m.rate, "channels": m.channels, "format": m.format}));
                // the one announced at the start needs no second line
                let (back, m2) = (std::mem::take(&mut self.mic_lost), m.to_string());
                if back || m2 != self.opts.mic {
                    say!("麦克风{}：{m2}", if back { "已恢复" } else { "" });
                    self.opts.mic = m2;
                }
                if back {
                    self.no_trouble();
                }
                self.mic = m.name;
            }
            AudioEv::Level(l) => {
                self.monitor.level(l);
                self.guess_hears(l);
                let s = &mut self.mic_stats;
                (s.0, s.2) = (s.0 + 1, s.2.max(l));
            }
            AudioEv::Glitch => self.mic_stats.1 += 1,
            AudioEv::Lost(why) => {
                self.log.ev("mic_lost", json!({"why": why}));
                if !std::mem::replace(&mut self.mic_lost, true) {
                    say!("麦克风中断：{why}，正在重新打开");
                    self.trouble(Trouble::NoMic);
                }
            }
            AudioEv::Ended => {
                self.wav_ended = Some(Instant::now());
                self.log.ev("wav_end", json!({}));
                if self.opts.autostart {
                    self.on_talk(false);
                }
            }
        }
    }

    /// The live line, finished captions, and a word when speech gets lost on the way.
    fn show(&mut self, now: Instant) {
        let up = self.session.as_ref().is_some_and(|s| s.up);
        let state = match &self.session {
            Some(_) if self.whole() => self.listening_line(),
            Some(s) if s.up => self.monitor.live_line(self.paused.is_some()),
            Some(_) => "○ 连接中".into(),
            None if self.reopen.is_some() => "○ 语音连接已断开，等待重连".into(),
            None if self.whole() => self.listening_line(),
            None => format!("○ 未开始，{} 开始", keys::pretty(&self.cfg.hotkeys.toggle)),
        };
        let (run, today, _) = self.ledger.spent();
        // a cheap model moves nothing in the first two places
        let digits = if run < 0.1 { 4 } else { 2 };
        ui::live(format!("{}  ${run:.digits$} / 今日 ${today:.2}  {state}", self.cfg.provider.label()));
        if let Some(c) = self.monitor.caption(now) {
            say!("{c}");
        }
        // whoever only listens while a key is held knows without hints whether there was anything to hear
        if !up || self.whole() {
            return;
        }
        if self.mic_stats.3.elapsed() > Duration::from_secs(5) {
            let (chunks, glitches, loudest, _) = std::mem::replace(&mut self.mic_stats, (0, 0, 0.0, now));
            self.log.ev("mic_level", json!({"chunks": chunks, "overruns": glitches, "loudest_db": db(loudest)}));
        }
        let max = db(self.monitor.loudest);
        let Some(h) = self.monitor.hint(now) else { return };
        // a wav file ends in silence, which is no muted microphone
        if h == Hint::Muted && self.wav_ended.is_some() {
            return;
        }
        self.log.ev("mic_hint", json!({"hint": format!("{h:?}"), "loudest_db": max}));
        let which = concat!("用 ", env!("CARGO_PKG_NAME"), " mic 检查各麦克风的音量");
        if matches!(h, Hint::Muted | Hint::Silent) {
            self.trouble(Trouble::Silent);
        }
        match h {
            Hint::Silent => say!("麦克风“{}”完全静音，{which}", self.mic),
            Hint::Quiet => say!("未检测到语音，最大音量 {max} dB，{which}"),
            Hint::Muted => say!("麦克风“{}”已静音", self.mic),
        }
    }

    fn close_session(&mut self, why: &str) {
        self.quiet = false;
        if self.session.take().is_some() {
            self.talks.clear();
            self.stop_task(why);
            // whoever switches us off wants the screen back; otherwise there may be something left to read
            self.ink.post(Cmd::Fade { after: Duration::from_secs(if why == HOTKEY { 1 } else { 30 }) });
            self.log.ev("session_closed", json!({"why": why}));
            say!("○ 会话已关闭（{why}）");
        }
    }

    fn on_listen(&mut self, e: ListenEv) {
        match e {
            ListenEv::Up { ms } => {
                self.log.ev("ears_up", json!({"ms": ms}));
                let back = std::mem::take(&mut self.reconnects) > 0;
                self.no_trouble();
                self.monitor = Monitor::new(Instant::now());
                say!("● 已开始，{}", self.how_to_talk());
                if let Some(mut s) = self.session.take() {
                    s.up = true;
                    self.greeted = Instant::now();
                    if s._audio.is_none() {
                        self.open_audio(&mut s);
                    }
                    self.session = Some(s);
                }
                if back {
                    self.after_the_break();
                }
            }
            ListenEv::Words { text, began, ended, more } => self.on_words(&text, began, ended, more),
            ListenEv::Coming(more) => self.on_coming(more),
            ListenEv::Letters(on) => self.letters = on,
            ListenEv::Pause(ended) => self.on_pause(ended),
            ListenEv::Closed => self.written = true,
            ListenEv::Warn(e) => {
                say!("！{e}");
                if let Some(x) = Trouble::of(&e, self.ears()) {
                    self.trouble(x);
                }
            }
            ListenEv::Down { error } => {
                self.session = None;
                self.log.ev("ears_down", json!({"error": error}));
                if let Some(e) = error {
                    say!("语音连接断开：{e}");
                    self.reconnects += 1;
                    let known = Trouble::of(&e, self.ears());
                    if matches!(self.opts.source, Source::Wav(_)) || self.reconnects > RETRIES || known.is_some_and(Trouble::lasts) {
                        self.stop_task("语音连接断开");
                        self.reconnects = 0;
                        if let Some(x) = known {
                            self.trouble(x);
                        }
                    } else if self.reconnects <= 3 {
                        self.open_session();
                    } else {
                        // the task is kept: a network that is gone for a while is no reason to give it up
                        self.reopen = Some(Instant::now() + later(self.reconnects - 3));
                    }
                }
            }
        }
    }

    /// The line is there again. While it was gone nothing could be asked.
    fn after_the_break(&mut self) {
        let going = self.task.engaged && self.task.finished.is_none() && !self.task.resting;
        if going && self.acting.is_none() && self.flights.is_empty() && self.look.is_none() {
            self.ask("next step");
        }
    }

    // ---- listening ----

    /// Words of somebody who may still be speaking, and may not mean us.
    fn take_down(&mut self, text: &str, began: Instant, ended: Instant, end_ms: u64) {
        let (now, by_task) = (Instant::now(), self.by_task());
        let t = &mut self.task;
        if began.saturating_duration_since(t.last_heard) > open_mic::LINE_GAP {
            t.utterance.clear();
        }
        t.talked = t.talked.saturating_add((ended - began).max(ended.saturating_duration_since(t.last_heard).min(PIECE)));
        t.utterance += text;
        t.heard += text;
        t.phrase_checked = false;
        if !t.nothing_new(text) {
            t.unseen.get_or_insert(now);
            self.laps.words(began, ended);
        }
        (t.last_heard, t.touched) = (ended, now);
        // what is done is not taken up again for the tail of its sentence
        if t.finished.is_none() || !t.nothing_new(text) {
            t.silence_looks = 0;
            // a task that is over is not going on again because somebody in the room says something
            if by_task {
                t.more |= t.finished.is_some();
            } else {
                t.finished = None;
            }
        }
        self.log.ev("heard", json!({"text": self.log.private(text), "end_ms": end_ms}));
        self.guess_along(text);
    }

    /// Of who has spoken nothing is known but the words, so they count as said to us. Whether there is anything to do is for the model at work to
    /// say. `whole`: that was most likely all of it.
    fn said_to_us(&mut self, whole: bool) {
        self.log.ev("decision", json!({"whole": whole}));
        self.task.for_us = true;
        self.spoken_to();
        self.stopped = false;
        self.take_up_again();
        if !self.go_on() || self.settled() {
            return; // nothing new was said since then
        }
        let idle = self.acting.is_none();
        self.guess_for_us();
        if idle && self.acting.is_some() {
            return; // that was guessed already
        }
        let len = self.task.heard.len();
        if !whole || self.flights.values().any(|f| !f.used && f.known.heard == len) {
            return; // not certain yet, or these words are already being looked at
        }
        self.task.engaged = true;
        if let Some(c) = &self.confirm {
            // still answering the question, or already asking for something else?
            let said = self.task.since(c.heard);
            let short = said.chars().count() < 6 && c.since.elapsed() < CONFIRM_FRESH;
            if short || [said, &self.task.utterance].iter().any(|s| phrases::is_confirm(s)) {
                return;
            }
            self.answer(false, SOMETHING_ELSE);
        }
        self.ask("speech");
    }

    /// More was said after the task was over, and it is for us. As long as it stands by, the model says whether it goes on.
    fn take_up_again(&mut self) {
        if !self.stands_by() && std::mem::take(&mut self.task.more) {
            self.task.finished = None;
        }
    }

    /// After the user has taken over, only new words go on with the task.
    fn go_on(&mut self) -> bool {
        let Some((since, at)) = self.paused else { return true };
        // the tail of a sentence spoken while grabbing the mouse does not count as "go on"
        if self.task.heard.len() == at || self.task.last_heard < since + Duration::from_millis(800) {
            return false;
        }
        self.paused = None;
        self.log.ev("resume", json!({}));
        say!("▶ 继续");
        // an answer to a picture from before may do what the user has done by now; one that only draws is in nobody's way
        let draws = self.marking.is_some();
        self.drop_flights(|f| !draws && !f.looks() && f.known.asked < since);
        true
    }

    /// How long the user has to keep still before it goes on by itself; None: it waits for their words. Whoever takes over again and again
    /// has something of their own to do, so it takes longer every time.
    fn pause(&self) -> Option<Duration> {
        let s = self.cfg.session.go_on_s;
        (s > 0.0).then(|| Duration::from_secs_f64(s) * (1 << self.task.taken.saturating_sub(1).min(3)))
    }

    /// The user has let go of mouse and keyboard, and has not said that it is over. The model sees what they did, and says how to go on.
    /// Moving the mouse is nothing: whoever reads along does that all the time.
    fn hands_off(&mut self, quiet: Duration) {
        if self.paused.is_some() && (self.drags)() {
            self.touch = Instant::now();
        }
        let still = self.paused.is_some() && self.pause().is_some_and(|p| self.touch.elapsed() >= p);
        // whoever is speaking may be saying that it is over
        let speaks = crate::type_box::is_open() || self.listening() || quiet < Duration::from_millis(self.cfg.live.pause_ms);
        if !still || speaks || self.acting.is_some() || self.confirm.is_some() || self.session.as_ref().is_none_or(|s| !s.up) {
            return;
        }
        self.paused = None;
        self.log.ev("resume", json!({"by": "itself", "taken": self.task.taken}));
        say!("▶ 继续");
        // an answer to a picture from before may do what the user has done by now
        self.drop_flights(|_| true);
        self.ask(HANDS_OFF);
    }

    /// Words that were not meant for us go. Every place in the text that somebody keeps has to go back with them.
    fn forget_talk(&mut self) {
        self.task.forget_talk();
        self.laps.forget();
        let (id, len) = (self.task.id, self.task.heard.len());
        if let Some(p) = &mut self.paused {
            p.1 = p.1.min(len);
        }
        if let Some(c) = &mut self.confirm {
            c.heard = c.heard.min(len);
        }
        for k in self.flights.values_mut().map(|f| &mut f.known).chain(self.tails.values_mut().map(|t| &mut t.known)).chain(self.head.as_mut().map(|h| &mut h.known)) {
            if k.task == id {
                k.heard = k.heard.min(len);
            }
        }
    }

    // ---- asking the model ----

    /// The line for one long conversation, if there is to be one.
    fn line(&self) -> Option<&crate::conversation::Line> {
        let usable = self.line_failures < LINE_FAILURES || self.line_failed.elapsed() > LINE_PAUSE;
        self.vision.line.as_ref().filter(|_| self.cfg.model.session && usable)
    }

    /// So long nothing more has to be heard before somebody looks whether that was all.
    fn pause_after_words(&self) -> Duration {
        Duration::from_millis(self.cfg.live.pause_ms) + SECOND_LOOK * self.task.silence_looks as u32
    }

    fn ask(&mut self, why: &'static str) {
        // new words do not wait for the end of a long row of steps
        let between = self.may_ask_between(why);
        let why = if between { BETWEEN } else { why };
        let looks = after_marks(why);
        // while the user has the mouse, the model may still draw along with what they say
        let along = self.along(why);
        if self.session.is_none() || self.paused.is_some() && !looks && !along || self.confirm.is_some() {
            self.put_off = None;
            return;
        }
        if self.task.heard.trim().is_empty() && (why != TIDY || self.past.is_empty()) {
            return;
        }
        // to go on from an answer it has to be there completely
        if follows(why) && self.held.is_none() && self.flights.values().any(|f| f.won && f.abort.is_none()) {
            self.held = Some((Instant::now(), why));
            return;
        }
        self.held = None;
        self.let_hang(self.first_patience());
        let most = self.cfg.model.max_parallel;
        // whoever has the steps being done has been answered
        if self.acting.is_some() && !between || self.flights.values().filter(|f| !f.hedged && !(between && f.used)).count() >= most && !self.give_way(why) {
            self.dirty = true;
            return;
        }
        let Some(frame) = self.picture() else {
            return if self.whole() || self.open_mic() { self.put_off(why) } else { say!("尚无画面") };
        };
        self.put_off = None;
        self.look_up_what_is_kept();
        let mut conn = self.line().and_then(|l| {
            l.open();
            l.number()
        });
        if self.head.as_ref().is_some_and(|h| Some(h.at.conn) != conn || h.tokens > self.room(h) + h.known.back.len() as u64 * BACK_TOKENS) {
            self.begin_anew("too long, or the connection is a new one");
        }
        // a question that does not wait for the one before it goes a way of its own and tells everything; the conversation goes on after it
        conn.take_if(|_| self.lane_taken());
        let several = self.view.displays().len() > 1;
        if self.vision.case.screens != several {
            Arc::make_mut(&mut self.vision).case.screens = several;
        }
        // what the conversation has seen already is not sent once more
        let mut seen = self.head.as_ref().filter(|_| conn.is_some()).map_or(vec![], |h| h.known.back.clone());
        let mut back = if looks { vec![] } else { self.task.back.clone() };
        back.retain(|b| !seen.contains(&b.0));
        seen.extend(back.iter().map(|b| b.0));
        // without a memory of earlier pictures each of them has to be a good one
        // and the answer whose steps are being done has had the good one it wanted
        let small = self.vision.case.small && conn.is_some() && (between || self.sharp == 0);
        let size = self.vision.size(&frame, small);
        let scale = self.view.scale(frame.display) as f64;
        let views = if looks { vec![] } else { self.views(&frame, size) };
        let t = Instant::now();
        let film = if looks { None } else { self.film(&frame, size) };
        let took = t.elapsed().as_millis() as u64;
        let images = 1 + back.len() + views.len() + film.as_ref().is_some_and(|f| !f.px.is_empty()) as usize;
        let Some(hold) = self.ledger.hold(&self.cfg.provider.model, &self.cfg.provider.tier, images) else {
            self.close_session("达到费用上限");
            return self.trouble(Trouble::Budget);
        };
        if let Some(f) = &film {
            self.film_shown(f);
        }
        let head = self.head.take_if(|_| conn.is_none());
        self.dirty = false;
        if !looks {
            self.laps.asked();
        }
        (self.look, self.before_click, self.task.again) = (None, None, None);
        self.looked = Instant::now();
        let spent = self.ledger.model();
        self.task.begun.get_or_insert((self.looked, spent));
        // a look at the marks does not take the task up again
        let rested = self.task.resting;
        self.task.resting &= looks;
        if !looks {
            self.task.more = false;
            self.task.unseen = None;
            (self.task.waiting, self.task.step) = (None, false);
            self.task.back_for = self.task.back_for.saturating_sub(1);
            if self.task.back_for == 0 {
                self.task.back.clear();
            }
        }
        if matches!(why, "speech" | "live") {
            self.task.wait_anew();
        }
        let starting = self.starting();
        let id = self.next_id();
        let way = match &self.head {
            Some(h) => h.known.way.clone(),
            None => self.vision.provider.ways.now().filter(|_| self.goes_by_a_way()),
        };
        let front = self.foreground();
        let basis = Basis { frame: frame.clone(), foreground: front, marks: self.ink.watch.rev(), insist: false, under: front };
        // said with a question that is asked anyway, and again only if nothing came of that one
        let full = self.head.as_ref().map_or(0, |h| (self.room(h) as f64 * CLEARING_SHARE) as u64);
        let told = self.head.as_ref().is_some_and(|h| h.known.clearing);
        let clearing = !told && !looks && self.head.as_ref().is_some_and(|h| h.tokens > full);
        let awaits = why == "next step" && (starting || self.task.steps.last().is_some_and(|s| s.text == Action::Wait { on: WaitFor::Screen }.describe() || s.text.starts_with("look_again(")));
        // what comes of the step being done is still news to it
        let under_way = self.acting.as_ref().and_then(|a| a.running).and_then(|id| self.task.steps.iter().position(|s| s.id == id));
        let since = self.head.as_ref().filter(|h| h.known.task == self.task.id).map_or(0, |h| h.known.heard);
        let known = Known { task: self.task.id, heard: self.task.heard.len(), steps: under_way.unwrap_or(self.task.steps.len()), frame: frame.clone(), sharp: !small || self.cfg.provider.small_height == FULL, page: self.pages.newest(), back: seen, way: way.clone(), open: self.task.open, whole: self.task.whole, awaits, rested, clearing: told || clearing, base: self.head.as_ref().map(|h| h.base), preferences: self.preferences(), asked: self.looked };
        self.log.ev("ask", json!({"id": id, "why": why, "heard": self.task.heard.chars().count(), "new": self.task.since(since).chars().count(), "after_last_word": self.task.last_heard.elapsed().as_millis() as u64, "images": images, "height": size.1, "stays_large": !small && (1..=self.cfg.stays_large()).contains(&self.sharp), "parts": views.iter().map(|v| v.area).collect::<Vec<_>>(), "film": film.as_ref().map(|f| json!({"looks": f.looks, "size": f.size, "ms": took})), "screen": frame.display + 1,
            "line": conn, "way": way.as_deref(), "from": self.head.as_ref().map(|h| h.flight), "tokens": self.head.as_ref().map(|h| h.tokens)}));
        let layout = displays::layout(&self.view.displays(), frame.display, self.keys_elsewhere());
        self.task.steps.iter_mut().chain(self.past.iter_mut().flat_map(|p| p.task.steps.iter_mut())).for_each(|s| s.put_on(&frame, size));
        let mut text = match &self.head {
            Some(h) => {
                let moved = h.known.frame.display != frame.display && !layout.is_empty();
                self.preferences_news(&h.known.preferences) + &self.news(h) + &if moved { format!("\n{layout}") } else { String::new() } + &self.pages.list(&frame, h.known.page)
            }
            None => self.preferences_text() + &self.task.prompt(&layout, &self.ink.watch.seen()) + &self.earlier() + &self.records_text() + &self.pages.list(&frame, 0),
        };
        text += &self.marks_text(&frame, size);
        let cross = self.doubtful(&frame).filter(|_| !looks);
        if cross.is_some() {
            text += &format!("\n{}", self.vision.prompts.note("crossed", &[]));
        }
        text += &self.notes(why, clearing);
        if between {
            text += &self.row_text(&frame, size);
        }
        text += &self.state(&frame, size);
        let link = conn.map(|conn| Link {
            conn,
            from: self.head.as_ref().map(|h| h.at.clone()),
            results: self.head.as_ref().map_or(vec![], |h| self.results(h)),
        });
        if conn.is_none() && !looks {
            // nothing goes on from an answer, so nothing else would ever end it
            self.filmed = None;
        }
        let ask = Ask { frame, cross, back, text, views, film, size, scale, link, way: way.clone() };
        self.launch(id, why, ask, hold, basis, known);
        if between {
            self.asked_between(id);
        }
        self.head = self.head.take().or(head);
    }

    /// The program that was opened last has no window yet, as far as anybody can tell.
    fn starting(&mut self) -> bool {
        let front = self.foreground();
        let Some(st) = self.task.steps.iter_mut().rfind(|s| !s.mark && !s.aside() && !["wait(", "look_again(", "pause("].iter().any(|k| s.text.starts_with(k))) else { return false };
        let Some((behind, since)) = st.behind else { return false };
        if front != behind {
            st.behind = None;
            if st.result.starts_with(DONE) {
                st.result = WINDOW_CAME.into();
            }
        }
        front == behind && since.elapsed() < STARTING
    }

    /// A question of which nothing is heard for this long is asked once more; if that brings nothing either, the next time comes twice as late.
    fn patience(&self) -> Duration {
        let first = self.first_patience();
        (first * (1 << self.unheard.min(5))).min(RETRY_MOST.max(first))
    }

    /// The first is not given up for the second, so that one can only win. Replayed with the times of a day of trouble at DeepSeek, giving up after
    /// 2.5 s made everything twice as slow.
    fn first_patience(&self) -> Duration {
        self.vision.silence(Duration::from_millis(self.cfg.model.hedge_ms))
    }

    /// These words are for us. How long the service has been silent about earlier ones does not count for new ones.
    fn spoken_to(&mut self) {
        let new = self.task.heard.len() > self.task.meant;
        self.task.spoken_to();
        if new {
            self.from_the_start();
        }
    }

    /// Ask as if nothing had gone wrong.
    fn from_the_start(&mut self) {
        (self.unheard, self.task.trouble, self.task.again, self.task.nudged) = (0, 0, None, 0);
    }

    /// What hangs may still answer, but it takes nobody's place any more. True if there was something.
    fn let_hang(&mut self, after: Duration) -> bool {
        // one that can be heard thinking is not late
        let (ponders, heard) = (self.vision.ponders(), self.vision.lenient());
        self.flights.values_mut().filter(|f| !ponders && !f.looks() && !f.got && !f.hedged && if heard { f.heard_of } else { f.t0 }.elapsed() > after).map(|f| f.hedged = true).count() > 0
    }

    /// New words in a task that is going on, whoever they are meant for.
    fn along(&self, why: &str) -> bool {
        matches!(why, "meanwhile" | "silence") && self.task.unseen.is_some() && self.open()
    }

    /// Parts of the screen that go along enlarged: what the model wanted to see, the place it has pressed without anything happening there,
    /// and the four parts if the user wants them.
    fn views(&self, frame: &Frame, sent: (u32, u32)) -> Vec<crops::View> {
        if !self.vision.case.parts {
            return vec![];
        }
        let scale = self.view.scale(frame.display) as f64;
        let whole = Whole { screen: (frame.w, frame.h), sent, scale, limit: self.vision.limit() };
        let (mut views, b) = (vec![], &self.cfg.provider);
        views.extend(self.closer.map(|(_, part)| whole.closer(part)));
        // only what the newest answer did last: later ones have seen what came of it
        let last = self.task.steps.iter().rfind(|s| !s.mark).filter(|s| s.unmoved && self.head.as_ref().is_none_or(|h| h.flight == s.flight));
        let at = last.and_then(|s| s.point).map(|(x, y)| (x - frame.x, y - frame.y)).filter(|&(x, y)| x >= 0 && y >= 0 && x < frame.w as i32 && y < frame.h as i32);
        views.extend(at.filter(|_| b.show_press).map(|p| whole.pressed(p)));
        if b.quarters {
            views.extend(whole.quarters());
        }
        views
    }

    /// Where on this picture the newest answer has pressed last, if it may have missed: nothing has happened since, or what it was after is
    /// small. Whoever hit what they wanted needs no mark there, and it would only hide something.
    fn doubtful(&self, frame: &Frame) -> Option<(i32, i32)> {
        if !self.cfg.provider.red_cross {
            return None;
        }
        let mut still = true;
        for s in self.task.steps.iter().rev().filter(|s| !s.mark && !s.aside()) {
            if self.head.as_ref().is_some_and(|h| h.flight != s.flight) || !s.result.starts_with(DONE) {
                return None;
            }
            let Some((x, y)) = s.point.filter(|_| s.acts.iter().any(Action::presses)) else {
                // what comes after the press may only have waited for it
                still &= s.unmoved;
                match s.acts.first() {
                    Some(Action::Pause { .. } | Action::Wait { .. }) => continue,
                    _ => return None,
                }
            };
            let on = (x - frame.x, y - frame.y);
            let there = on.0 >= 0 && on.1 >= 0 && on.0 < frame.w as i32 && on.1 < frame.h as i32;
            return Some(on).filter(|_| there && (s.small || s.unmoved && still));
        }
        None
    }

    /// How the place has looked that the newest answer wanted to watch: since its picture if it did something, for what came of that is what
    /// counts then, and otherwise as far back as is remembered.
    fn film(&self, frame: &Frame, sent: (u32, u32)) -> Option<crops::Strip> {
        let f = self.filmed.as_ref().filter(|f| self.head.as_ref().is_none_or(|h| h.flight <= f.flight))?;
        let did = self.task.steps.iter().any(|s| s.flight == f.flight && !s.mark);
        let since = if did { f.seen } else { Instant::now().checked_sub(crate::replay::MEMORY).unwrap_or(f.seen) };
        let whole = Whole { screen: (frame.w, frame.h), sent, scale: self.view.scale(frame.display) as f64, limit: self.vision.limit() };
        let part = [frame.from_desktop(f.part[0].0 as f32, f.part[0].1 as f32, sent), frame.from_desktop(f.part[1].0 as f32, f.part[1].1 as f32, sent)];
        whole.film(&self.store, [part[0].0, part[0].1, part[1].0, part[1].1], since, !did)
    }

    /// The conversation may be begun anew, and then the list of steps is all that is known of this: without it the model said that it had
    /// never looked (2026-12-30, after 49 times).
    fn film_shown(&mut self, film: &crops::Strip) {
        let flight = self.filmed.as_ref().map(|f| f.flight);
        if let Some(s) = self.task.steps.iter_mut().rfind(|s| Some(s.flight) == flight && s.name() == WATCH) {
            s.result = if film.px.is_empty() { "done, nothing came and went there".into() } else { format!("done, you were shown {} pictures of it", film.looks) };
        }
    }

    /// What the user's own files say about the occasion of this question.
    fn notes(&self, why: &str, clearing: bool) -> String {
        let mut text = String::new();
        let mut note = |name: &str, values: &[(&str, u64)]| {
            let n = self.vision.prompts.note(name, values);
            if !n.trim().is_empty() {
                text += &format!("\n{n}");
            }
        };
        if let Some(t) = self.task.finished.filter(|_| !after_marks(why)) {
            note("just_done", &[("seconds", t.elapsed().as_secs())]);
        } else if self.open() && self.task.talked >= Duration::from_secs(self.cfg.live.task_talk_s) / 2 && self.cfg.live.task_talk_s > 0 {
            note("still_open", &[("seconds", self.task.talked.as_secs())]);
        } else if self.task.spoken_up() && !after_marks(why) && !matches!(why, STOPS_SHORT | BETWEEN) {
            note("spoken_up", &[]);
        } else if self.task.only_looked >= ONLY_LOOKING {
            note("only_looking", &[("answers", self.task.only_looked as u64)]);
        }
        if self.task.wrote {
            note("only_text", &[]);
        }
        if self.paused.is_some() && !after_marks(why) {
            note("mouse_taken", &[]);
        }
        if why == "screen" && (self.task.screen_waits > WAIT_TOLD || self.task.look_in.is_some()) {
            note("waiting", &[("seconds", self.task.waiting_since.elapsed().as_secs())]);
        }
        match why {
            REVIEW => note("review", &[]),
            CLICKED => note("clicked", &[]),
            LOST => note("lost", &[]),
            TIDY => note("tidy", &[]),
            HANDS_OFF => note("hands_off", &[("seconds", self.touch.elapsed().as_secs().max(1))]),
            STOPS_SHORT => note("stops_short", &[("seconds", self.task.last_heard.elapsed().as_secs())]),
            _ => {}
        }
        if clearing {
            note("clearing", &[]);
        }
        text
    }

    /// What was said and done before this task.
    fn earlier(&self) -> String {
        let old: Vec<_> = self.past.iter().filter(|p| p.at.elapsed() < EARLIER_FOR).collect();
        if old.is_empty() {
            return String::new();
        }
        let mut s = String::from("\nEarlier tasks, newest last. They help to understand what the user means now, and to go on with one of them if they want that:");
        for (i, p) in old.iter().enumerate() {
            let few = i + EARLIER_LAST < old.len();
            s += &format!("\n- {} s ago the user said: {}", p.at.elapsed().as_secs(), clip(p.task.heard.trim(), if few { 120 } else { 300 }));
            let lines = p.task.lines(true, |_, _| true);
            let first = lines.iter().filter(|l| !p.task.steps[l.step].aside()).count().saturating_sub(EARLIER_STEPS[few as usize]);
            let mut n = 0;
            for l in &lines {
                // names and notes stay, however old they are
                let note = p.task.steps[l.step].aside();
                n += !note as usize;
                if note || n > first {
                    s += &format!("\n    {}", clip(&l.text, 300));
                }
            }
            s += &format!("\n    {}", p.ending);
        }
        s
    }

    /// The time, and the state of the user's pointer and keys.
    fn state(&self, frame: &Frame, size: (u32, u32)) -> String {
        let ((x, y), held) = if self.opts.sim.is_some() || cfg!(test) { ((960, 540), vec![]) } else { crate::input::real_pointer() };
        let (x, y) = frame.from_desktop(x as f32, y as f32, size);
        // Windows does not say who holds a key down
        let ours = self.task.holding();
        let held = if ours.is_empty() { held } else { vec![] };
        let ours = if ours.is_empty() { String::new() } else { format!(" You still hold down {}.", ours.join(", ")) };
        format!(
            "\nIt is {}. Nothing on the screen has changed for {} ms. The user's mouse pointer is at ({x}, {y}), and they hold down {}.{ours}{}",
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
            frame.at.elapsed().as_millis(),
            if held.is_empty() { "nothing".into() } else { held.join(", ") },
            usual_text((frame.w, frame.h), self.view.scale(frame.display), size)
        )
    }

    /// What has been said and done since the answer from which the conversation goes on, apart from its own steps.
    fn news(&self, h: &Head) -> String {
        let (mut s, mut words) = (String::new(), false);
        let past = self.past.iter().map(|p| (&p.task, p.ending));
        for (t, ending) in past.chain([(&self.task, "")]).filter(|t| t.0.id >= h.known.task) {
            let (h0, s0) = if t.id == h.known.task { (h.known.heard, h.known.steps) } else { (0, 0) };
            let (tail, new) = t.after_it(h.flight, h0);
            if !tail.is_empty() {
                s += &format!("{TAIL} {tail}\n{TAIL_THEN}\n");
            }
            if !new.is_empty() {
                s += &format!("The user says: {new}\n");
            }
            words |= !tail.is_empty() || !new.is_empty();
            for st in t.steps.iter().skip(s0).filter(|st| st.flight != h.flight) {
                s += &format!("Besides your last answer: {} -> {}\n", st.told(), st.result);
            }
            if ending == STOPPED {
                s += &format!("{ending}\n");
            }
        }
        if !words {
            s += "The user has said nothing new.\n";
        }
        s + &self.task.silence()
    }

    /// What became of the function calls of the answer from which the conversation goes on. Each of them needs a word.
    fn results(&self, h: &Head) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = vec![];
        for (id, _) in &h.calls {
            if out.iter().any(|o| o.0 == *id) {
                continue;
            }
            let steps = self.past.iter().map(|p| &p.task).chain([&self.task]).flat_map(|t| &t.steps).filter(|s| s.call == *id);
            // a name or a note works in any case
            let mut all: Vec<(&str, &str)> = steps.filter(|s| !s.aside()).map(|s| (s.text.split('(').next().unwrap_or(""), s.result.as_str())).collect();
            all.extend(self.fates.iter().filter(|f| f.1 == *id).map(|f| (f.2.as_str(), f.3.as_str())));
            let names: Vec<String> = self.acting.iter().filter(|a| a.flight == h.flight).flat_map(|a| &a.queue).filter(|q| q.call == *id).map(|q| q.action.name().to_string()).collect();
            all.extend(names.iter().map(|n| (n.as_str(), FOLLOWS)));
            let asked = h.calls.iter().filter(|c| c.0 == *id && !aside(&c.1)).count();
            let first = |what: &str| all.iter().any(|a| a.1.starts_with(what));
            let left = match () {
                _ if first(UNREAD) => "not carried out: it came after what could not be read",
                _ if first(BESIDE) || first(NOT_THERE) || first(UNNAMED) => "not carried out: it came after what could not be done",
                _ => "not carried out: something else came first",
            };
            let text = match (all.as_slice(), asked) {
                ([], 0) => if h.void { left } else { "ok" }.into(),
                ([], _) => {
                    // a list of steps goes by the name of its first one, which may be a note
                    let mut rest = h.calls.iter().filter(|c| c.0 == *id && !aside(&c.1));
                    if rest.all(|c| matches!(c.1.as_str(), "wait" | "done" | "look_closer")) { "ok" } else { left }.into()
                }
                ([one], 1) => one.1.to_string(),
                _ => {
                    let mut s = String::new();
                    for (i, (name, result)) in all.iter().enumerate() {
                        s += if i > 0 && all[i - 1].1 == *result { ", " } else if i > 0 { "; " } else { "" };
                        s += name;
                        if all.get(i + 1).is_none_or(|n| n.1 != *result) {
                            s += &format!(" -> {result}");
                        }
                    }
                    if asked > all.len() {
                        s += &format!("; the last {}: {left}", asked - all.len());
                    }
                    s
                }
            };
            out.push((id.clone(), text));
        }
        out
    }

    /// So long may the conversation become. What it began with is there again however often it is begun anew, and in a long task that alone is more
    /// than the limit: after some 550 steps every question began one, at eight times the price, and forgot that it had just looked closely.
    fn room(&self, h: &Head) -> u64 {
        let keep = self.cfg.provider.keep_tokens;
        keep.max(h.base + (keep as f64 * ROOM_SHARE) as u64)
    }

    /// The conversation goes on from this answer.
    fn adopt(&mut self, flight: u64, known: Known, at: Option<From>, calls: Vec<(String, String)>, tokens: u64) {
        let Some(at) = at.filter(|_| self.head.as_ref().is_none_or(|h| h.flight < flight)) else { return };
        // those that were looked up with this very answer are still to be shown
        self.task.back.retain(|b| !known.back.contains(&b.0));
        if self.task.back.is_empty() {
            self.task.back_for = 0;
        }
        if known.sharp {
            self.sharp = self.sharp.saturating_sub(1);
        }
        self.closer.take_if(|c| c.0 < flight);
        self.filmed.take_if(|f| f.flight < flight);
        self.fates.retain(|f| f.0 >= flight);
        self.head = Some(Head { flight, at, calls, tokens, base: known.base.unwrap_or(tokens), known, void: false });
    }

    /// Only with OpenAI itself has this been measured, and with a key.
    fn goes_by_a_way(&self) -> bool {
        self.cfg.provider.api == crate::config::Api::OpenAi && self.vision.auth.plan().is_none()
    }

    /// While the user begins to speak, see `ways`. Most of the time nothing is to be done.
    fn look_for_a_quick_way(&mut self) {
        if !self.cfg.looks_for_a_way() || !self.goes_by_a_way() {
            return;
        }
        // the rules have to be the very same as in the real questions
        let several = self.view.displays().len() > 1;
        if self.vision.case.screens != several {
            Arc::make_mut(&mut self.vision).case.screens = several;
        }
        let (vision, ledger, log, file) = (self.vision.clone(), self.ledger.clone(), self.log.clone(), std::path::Path::new(&self.cfg.log.dir).join("ways.json"));
        tokio::spawn(async move { vision.look_for_a_quick_way(&ledger, &log, &file).await });
    }

    /// The next question tells in words what has been, without the old pictures.
    fn begin_anew(&mut self, why: &str) {
        if let Some(h) = self.head.take() {
            self.log.ev("anew", json!({"why": why, "tokens": h.tokens}));
        }
    }

    /// Give up these questions. The answers that something came of may still have their end to come.
    fn drop_flights(&mut self, which: impl Fn(&Flight) -> bool) {
        self.drop_for("", which);
    }

    /// `why`: for the log.
    fn drop_for(&mut self, why: &'static str, which: impl Fn(&Flight) -> bool) {
        for (id, f) in std::mem::take(&mut self.flights) {
            if !which(&f) {
                self.flights.insert(id, f);
                continue;
            }
            if !f.used {
                let mut v = f.so_far(id, &self.log);
                (v["for"], v["asked"]) = (why.into(), f.why.into());
                if !why.is_empty() {
                    self.laps.given_up();
                }
                if why == overtaken::WINDOW {
                    self.snaps.keep(&self.log, id, "voided", [("asked", Some(f.basis.frame.clone())), ("now", self.store.latest())]);
                }
                self.log.ev("given_up", v);
            }
            self.see_out(id, &f, why);
        }
    }

    /// A name for the user or a note for later: neither done to the computer nor drawn.
    /// `size`: of the picture its points are on.
    fn jot(&mut self, flight: u64, call: String, a: Action, size: (u32, u32)) {
        self.counter += 1;
        let (id, label) = (self.counter as usize, a.label());
        say!("◆ {label}");
        let result = match &a {
            Action::Task { name, lasting } => {
                // out of sight for something small in between, it is still agreed on
                if let Some(n) = name {
                    if self.after_the_end(flight) {
                        self.goes_on_as(n);
                    }
                    self.task.lasting = *lasting;
                    self.task.called = name.clone();
                }
                self.name = name.as_ref().map(|n| clip(n.trim(), 16)).filter(|n| !n.is_empty());
                self.task.resting = false;
                if name.is_some() { "shown at the top of the screen" } else { "taken away" }
            }
            Action::Watch { part: [x, y, a, b] } => {
                let Some(f) = self.flights.get(&flight).filter(|_| self.vision.case.film) else {
                    (self.task.engaged, self.task.touched) = (true, Instant::now());
                    return;
                };
                let on = |x, y| f.basis.frame.to_desktop(x, y, size);
                self.filmed = Some(Filmed { flight, part: [on(*x, *y), on(*a, *b)], seen: f.known.asked });
                // a pause may be under way already
                self.announce();
                // what came of it is known with the next picture, see `film_shown`
                "done, it comes with the next screenshot"
            }
            Action::Remember => self.a_wish(),
            _ => "kept",
        };
        let words = if let Action::TakeNote { text } = &a { Some(text.clone()) } else { None };
        self.task.steps.push(Step { flight, call, private: true, mark: true, words, ..Step::plain(id, &a.describe(), &label, result) });
        (self.task.engaged, self.task.touched) = (true, Instant::now());
        if let Some(heard) = self.flights.get(&flight).map(|f| f.known.heard).filter(|_| a.name() != WATCH) {
            self.taken_up(heard);
        }
    }

    /// What there is of ours on the screen, and what there was, for the model. `frame`: the picture it gets.
    fn marks_text(&self, frame: &Frame, (w, h): (u32, u32)) -> String {
        let (seen, mut s) = (self.ink.watch.seen(), String::new());
        let over = |id: &str| seen.covers.iter().find(|(c, _)| c == id).map(|(_, r)| Rect { x0: r[0] as i32, y0: r[1] as i32, x1: r[2] as i32, y1: r[3] as i32 });
        if !seen.marks.is_empty() {
            s += "\nYour marks on the screen now:";
        }
        for m in &seen.marks {
            let (a, b) = (frame.from_desktop(m.area[0], m.area[1], (w, h)), frame.from_desktop(m.area[2], m.area[3], (w, h)));
            let here = b.0 > 0 && b.1 > 0 && a.0 < w as i32 && a.1 < h as i32;
            s += &if here { format!("\n- {}, from ({}, {}) to ({}, {})", m.what, a.0, a.1, b.0, b.1) } else { format!("\n- {}, on another screen", m.what) };
            if !m.text.is_empty() {
                s += &format!(". Written {} s ago{}", m.since.elapsed().as_secs(), if m.stay == Stay::Keep { ", stays until you erase it" } else { "" });
            }
            // under a text the model sees nothing, and what sticks out at its edge is easily missed
            let placed = self.placed.iter().find(|p| p.id == m.id);
            if placed.is_some_and(|p| p.lost) {
                s += ". What it pointed at is not there any more";
            } else if let Some((p, r)) = placed.filter(|_| !m.text.is_empty()).zip(over(&m.id)).filter(|_| here)
                && self.store.changed_around(&p.frame, frame, r)
            {
                s += ". The screen around it has changed since it was put there, so it may hide something now";
            }
        }
        if !seen.past.is_empty() {
            s += "\nTexts you wrote that are gone, newest last:";
        }
        for p in &seen.past {
            let how = if p.how == How::Closed { ", closed by the user" } else { "" };
            s += &format!("\n- {:?}, gone for {} s{how}: {:?}", p.id, p.at.elapsed().as_secs(), p.text);
        }
        s
    }

    /// While somebody talks to us, new words are looked at with a picture from time to time. While a task is going on, all words are.
    fn ask_meanwhile(&mut self) {
        let every = Duration::from_millis(self.cfg.live.ask_every_ms);
        if every.is_zero() || self.all_there() || self.among_others() || self.task.unseen.is_none_or(|t| t.elapsed() < every) || !self.task.for_us && !self.open() {
            return;
        }
        // whoever is at work, or about to look, sees the new words with the next question anyway
        let paused = self.paused.is_some() && !self.open();
        let busy = self.acting.is_some() || self.look.is_some_and(|l| !self.can_wait(l.1)) || self.held.is_some() || paused || self.confirm.is_some();
        let asked = self.flights.values().filter(|f| f.got || !self.can_wait(f.why));
        if busy || self.settled() || self.task.trouble > 4 || asked.count() >= self.cfg.model.max_parallel || self.picture().is_none() {
            return;
        }
        self.task.engaged = true;
        self.ask("meanwhile");
    }

    /// What was still on its way when the question was asked is there now, such as a page that has loaded. The new picture is asked about at
    /// once: the older answer still counts if it does something, and if it only wants to wait for this, nothing has been lost.
    fn ask_afresh(&mut self, now: Instant) {
        let asked = || self.flights.values();
        let busy = self.acting.is_some() || self.marking.is_some() || self.paused.is_some() || self.confirm.is_some() || self.look.is_some() || self.held.is_some();
        if !self.keeps_both() || busy || asked().count() > 2 || asked().any(|f| f.looks() || f.used) {
            return;
        }
        let Some(newest) = asked().max_by_key(|f| f.t0) else { return };
        // once for every step, and only while nothing has come of the older answer
        if !newest.known.awaits || newest.got {
            return;
        }
        // it can be read as soon as it stands there, whatever still moves beside it
        if self.store.something_rests(&newest.basis.frame, Duration::from_millis(self.cfg.screen.quiet_ms), now) {
            self.ask_beside();
        }
    }

    fn launch(&mut self, id: u64, why: &'static str, ask: Ask, hold: Hold, basis: Basis, known: Known) {
        let lined = ask.link.is_some();
        let (vision, tx) = (self.vision.clone(), self.tx.clone());
        let h = tokio::spawn(async move { vision.ask(ask, hold, |size, e| drop(tx.send(Ev::Model(id, size, e)))).await });
        let abort = (!lined).then(|| h.abort_handle());
        let mut f = Flight::new(why, basis, known, abort);
        f.cancel = (lined && !self.cfg.provider.remembers()).then(|| h.abort_handle());
        self.task.knew.insert(id, f.known.heard);
        self.flights.insert(id, f);
    }

    /// The display with the window that has the keyboard, if another one is looked at.
    fn keys_elsewhere(&self) -> Option<usize> {
        let now = match &self.opts.sim {
            Some(s) => s.in_front(),
            None if cfg!(test) => displays::Front::default(),
            None => displays::front(&self.view.displays()),
        };
        self.view.keys_elsewhere(now)
    }

    fn foreground(&self) -> u64 {
        // tests must not depend on what the user is doing meanwhile
        self.opts.sim.as_ref().map_or_else(|| if cfg!(test) { 0 } else { crate::input::real_foreground() }, |s| s.foreground())
    }

    /// The first answer that wants to do something wins; answers to older questions are dropped.
    fn claim(&mut self, id: u64) -> bool {
        if let Some(a) = &self.acting {
            return a.flight == id && a.running.is_none() && a.idle.is_none();
        }
        let Some(f) = self.flights.get_mut(&id).filter(|f| !f.used) else { return false };
        f.won = true;
        let (basis, ms, heard, agreed) = (f.basis.clone(), f.t0.elapsed().as_millis() as u64, f.known.heard, f.why == AGREED);
        let left: Vec<_> = self.flights.iter().filter(|&(&k, _)| k != id).map(|(k, f)| f.so_far(*k, &self.log)).collect();
        if !left.is_empty() {
            self.log.ev("won", json!({"id": id, "ms": ms, "left": left}));
        }
        let others: Vec<_> = self.flights.extract_if(.., |k, _| *k != id).collect();
        others.iter().for_each(|(k, f)| self.see_out(*k, f, "another came first"));
        // whatever is given up is given up with a new number, so what is held down for the next answer stays down
        let generation = self.generation.load(Ordering::Relaxed);
        self.dirty = false;
        let (seen, front) = (basis.clone(), basis.foreground);
        self.acting = Some(Acting { flight: id, generation, basis, running: None, seen, heard, agreed, front, queue: VecDeque::new(), closed: false, idle: None, pressed: vec![], insist: false, wiped: vec![] });
        true
    }

    fn on_model(&mut self, id: u64, size: (u32, u32), e: ModelEv) {
        // nobody else is at work, or this answer has been drawing so far
        let mine = self.acting.as_ref().is_none_or(|a| a.flight == id && a.running.is_none() && self.marking.is_some());
        let in_sight = matches!(&e, ModelEv::Call { action, .. } if self.in_sight(id, action, size));
        let by_task = self.by_task();
        let Some(f) = self.flights.get_mut(&id) else { return self.too_late(id, e) };
        f.heard_of = Instant::now();
        if !matches!(e, ModelEv::Failed(_) | ModelEv::Alive | ModelEv::Coming) {
            self.unheard = 0;
        }
        if f.between.is_some() {
            return self.on_between(id, size, e);
        }
        let (whole, others) = (self.whole(), self.among_others());
        if matches!(e, ModelEv::End { .. }) && self.flights.contains_key(&id) {
            self.no_trouble();
        }
        if self.does_it_again(id, &e, size) {
            return;
        }
        let Some(f) = self.flights.get_mut(&id) else { return };
        // the user has the mouse, or only the marks are in question
        let only_marks = self.paused.is_some() || f.looks();
        let (ms, frame) = (f.t0.elapsed().as_millis() as u64, f.basis.frame.clone());
        let (words, looks) = (f.known.heard, f.looks());
        // a note or a name is nothing the user has been waiting for
        if matches!(e, ModelEv::Aim { .. } | ModelEv::Growing { .. }) || matches!(&e, ModelEv::Call { action, .. } if !aside(&action.name())) {
            f.first.get_or_insert(ms);
        }
        // They are still speaking, and it knows only the beginning of the sentence. Nobody waits for an answer to that: all of it is asked about as
        // soon as it is there. An answer that comes of a step or of the screen is about something else, and so is one that can be read already
        let half = self.task.open && matches!(f.why, "speech" | "new words" | "meanwhile") && f.known.task == self.task.id
            && !self.task.nothing_new(self.task.since(f.known.heard)) && self.marking.as_ref().is_none_or(|m| m.flight != id || m.only_wiped && m.open.is_none());
        // nor does it begin what cannot be taken back: the user may have thought better of it since
        if f.why == AGREED && self.acting.is_none() && f.known.task == self.task.id && !self.task.nothing_new(self.task.since(words)) && matches!(e, ModelEv::Aim { .. } | ModelEv::Call { .. }) {
            self.drop_for(overtaken::WORDS, |f| f.why == AGREED);
            let len = self.task.heard.len();
            // somebody may be reading them already
            if !self.flights.values().any(|f| !f.used && f.known.heard == len) {
                self.ask("speech");
            }
            return;
        }
        match e {
            ModelEv::Growing { action: Action::Reply { .. } } if half => f.got = true,
            ModelEv::Aim { x, y } => {
                f.got = true;
                if !only_marks && !beside((x, y), size) && mine && self.marking.is_none() && self.claim(id) {
                    let a = self.acting.as_ref().expect("claimed");
                    let (x, y) = frame.to_desktop(x, y, size);
                    let _ = self.jobs.send(Job::Aim { gen_: a.generation, x, y, basis: a.basis.clone() });
                }
            }
            ModelEv::Call { action, call, .. } if !only_marks && let Some(p) = action.beside(size) => {
                f.got = true;
                self.log.ev("beside_the_picture", json!({"id": id, "ms": ms, "action": action.name(), "at": [p.0, p.1], "size": [size.0, size.1]}));
                if self.acting.as_ref().is_none_or(|a| a.flight == id) {
                    (f.won, f.misread) = (true, true);
                    say!("→ 坐标不在画面内，已退回模型重写");
                    self.send_back(id, &action.name(), format!("{BESIDE}: ({}, {}); it is {}x{}", p.0, p.1, size.0, size.1), call);
                }
            }
            ModelEv::Call { action, call, target: Some(t) } if !only_marks && t.gone && self.acting.as_ref().is_none_or(|a| a.flight == id && !a.closed)
                && let Some((x, y)) = action.point().map(|p| frame.to_desktop(p.0, p.1, size)) && !self.task.insists((x, y)) =>
            {
                (f.got, f.won, f.misread) = (true, true, true);
                self.task.not_there.push((x, y));
                self.log.ev("not_there", json!({"id": id, "ms": ms, "action": action.name(), "on": self.log.private(&t.what), "at": [x, y]}));
                say!("→ 放大后没找到要点的目标，已退回模型重新看");
                self.send_back(id, &action.name(), format!("{NOT_THERE} “{}”. Find it on the new screenshot and press it where it is; if you are certain that it is this place, press it again", clip(&t.what, WHAT)), call);
            }
            ModelEv::Call { action, call, .. } if !only_marks && self.acting.as_ref().is_none_or(|a| a.flight == id && !a.closed)
                && let Some(ago) = match (&action, action.point()) {
                    (Action::Hotkey { keys }, _) if keys.to_lowercase().split('+').any(|k| k.trim().starts_with("enter")) => self.task.too_soon(None),
                    (_, Some(p)) if action.presses() => self.task.too_soon(Some(frame.to_desktop(p.0, p.1, size))),
                    _ => None,
                } =>
            {
                (f.got, f.won, f.misread) = (true, true, true);
                self.log.ev("too_soon_again", json!({"id": id, "ms": ms, "action": action.name(), "ago": ago.as_millis() as u64}));
                say!("→ 等待画面响应");
                self.send_back(id, &action.name(), format!("{TOO_SOON} {:.1} s ago, and nothing on the screen has changed since. It may well be on its way, and pressing once more would do it twice. Wait for the screen; only if still nothing has come of it after that, press again", ago.as_secs_f64()), call);
            }
            // a service of the user's own need not keep to what is asked for
            ModelEv::Call { action: action @ (Action::Click { .. } | Action::DoubleClick { .. } | Action::RightClick { .. }), call, target: None }
                if self.cfg.provider.precise && !only_marks && self.task.unnamed < UNNAMED_MOST && self.acting.as_ref().is_none_or(|a| a.flight == id && !a.closed) =>
            {
                (f.got, f.won, f.misread) = (true, true, true);
                self.task.unnamed += 1;
                self.log.ev("unnamed", json!({"id": id, "ms": ms, "action": action.name()}));
                say!("→ 没写明要点的是什么，已退回模型重写");
                self.send_back(id, &action.name(), format!("{UNNAMED} — {}", self.vision.how_to_write(&action.name())), call);
            }
            ModelEv::Ready(then) => self.is_ready(id, then),
            ModelEv::Coming => f.alive = Instant::now(),
            ModelEv::Alive => {}
            ModelEv::Thought(t) => f.thoughts += &t,
            ModelEv::Misread { name, written, call } => {
                f.got = true;
                let fields: Vec<_> = fields(&written).closed.into_iter().map(|f| f.0).collect();
                self.log.ev("misread", json!({"id": id, "ms": ms, "name": clip(&name, 40), "fields": fields}));
                // only the answer that is being carried out is worth correcting
                if self.acting.as_ref().is_none_or(|a| a.flight == id) {
                    (f.won, f.misread) = (true, true);
                    self.cannot_read(id, &name, &written, call);
                }
            }
            // after a step there is no drawing without a look
            ModelEv::Growing { .. } if f.used => {}
            ModelEv::Growing { action } => {
                f.got = true;
                self.mark(id, action, size, None);
            }
            ModelEv::Call { action, call, target } => {
                f.got = true;
                if target.is_some() {
                    self.task.unnamed = 0;
                }
                let shown = if action.private() { self.log.private_step(&action.describe()) } else { json!(action.describe()) };
                let newer = !self.task.nothing_new(self.task.since(f.known.heard));
                // when everybody goes on talking there are always newer words; those that are not for us do not keep a task going
                let only_talk = by_task && others && self.task.spoken <= f.known.asked;
                let stale_words = newer && !only_talk;
                self.log.ev("call", json!({"id": id, "ms": ms, "action": shown, "stay": action.stays(), "small": target.as_ref().map(|t| t.small), "on": target.as_ref().map(|t| self.log.private(&t.what))}));
                if aside(&action.name()) {
                    // whoever is at work may name and note things; an answer that comes too late may not
                    if self.acting.as_ref().is_none_or(|a| a.flight == id) && !f.looks() {
                        f.won = true;
                        self.jot(id, call, action, size);
                    }
                    return;
                }
                if f.used {
                    return if self.acting.as_ref().is_some_and(|a| a.flight == id) {
                        self.in_a_row(action, call, target, size, only_marks)
                    } else {
                        // too late: the next question is under way
                        self.log.ev("ignored", json!({"id": id, "action": action.name()}))
                    };
                }
                match action {
                    Action::Wait { on } => {
                        if mine {
                            self.task.look_in = if let WaitFor::Again(ms) = on { Some(Duration::from_millis(ms)) } else { None };
                            f.waits = Some(if self.task.look_in.is_some() { WaitFor::Screen } else { on });
                        }
                    }
                    Action::Done => {
                        let going_on = self.task.step || by_task && self.task.finished.is_none();
                        if mine && (f.why == TIDY || f.why == REVIEW && going_on) {
                            // the marks are fine, and the user goes on with what they show or with what was agreed on
                            f.won = true;
                        } else if mine && !stale_words {
                            f.won = true;
                            // new words, and nothing more to do: they have ended it, and what comes next is not to stand there under its name
                            let ended = self.task.led < words;
                            self.task.led_to(words);
                            self.settled_beside(id);
                            self.finish();
                            self.task.was.take_if(|_| ended);
                            self.task.more |= by_task && newer;
                        }
                    }
                    Action::Reply { finished: true, .. } if half => {
                        f.won = true;
                        self.log.ev("half_a_sentence", json!({"id": id, "ms": ms}));
                        self.send_back(id, "reply", HALF.into(), call);
                    }
                    a if a.is_mark() => {
                        // newer words may have changed the question; then the task goes on
                        let last = matches!(a, Action::Reply { finished: true, .. });
                        if self.mark(id, a, size, Some(call)) {
                            self.led_to(id, words, looks);
                            if last && !stale_words {
                                self.finish();
                                self.task.more |= by_task && newer;
                            }
                        }
                    }
                    a if only_marks || self.marking.is_some() && a.point().is_some() && !in_sight => {
                        // not now; or decided without seeing the marks that were just drawn, so it is decided again with them
                        self.log.ev("ignored", json!({"id": id, "action": a.name()}));
                        // and what comes after it relies on it
                        if let Some(a) = self.acting.as_mut().filter(|a| a.flight == id) {
                            a.closed = true;
                        }
                    }
                    Action::AskConfirm { what, then } => {
                        // a whole sentence that has come since then is to be read first; its full stop alone brings no other question
                        let overtaken = newer && whole;
                        if mine && self.confirm.is_none() && !overtaken {
                            f.won = true;
                            // as long as nothing has been said or marked that it did not know about
                            let known = self.task.heard.get(f.known.heard..).is_some_and(|n| !n.contains(char::is_alphanumeric)) && f.basis.marks == self.ink.watch.rev();
                            let asked = Some(guessing::Asked { t0: f.t0, task: self.task.id, heard: words, steps: 0, basis: f.basis.clone(), size }).filter(|_| known);
                            self.led_to(id, words, looks);
                            self.settled_beside(id);
                            // its end is not waited for, and who is asked something has been talking to us
                            self.was_for_us(id, (self.task.id, words), false, 0.0);
                            self.start_confirm(id, call, what, asked.map(|a| (a, self.marks_there())));
                            self.is_ready(id, then);
                        }
                    }
                    Action::SwitchDisplay { screen } => {
                        if self.claim(id) {
                            (self.acting, self.marking) = (None, None);
                            self.led_to(id, words, looks);
                            self.switch_display(id, call, screen);
                        }
                    }
                    Action::LookBack { pages } => {
                        if self.claim(id) {
                            (self.acting, self.marking) = (None, None);
                            self.led_to(id, words, looks);
                            self.look_back(id, call, pages);
                        }
                    }
                    Action::PastDays { from, to } => {
                        if self.claim(id) {
                            (self.acting, self.marking) = (None, None);
                            self.led_to(id, words, looks);
                            self.past_days(id, call, from, to);
                        }
                    }
                    Action::LookCloser { part } => {
                        if self.claim(id) {
                            (self.acting, self.marking) = (None, None);
                            self.led_to(id, words, looks);
                            self.look_closer(id, call, part);
                            self.ask("look closer");
                        }
                    }
                    a => {
                        if self.claim(id) && self.acting.as_ref().is_some_and(|a| !a.closed) {
                            self.marking = None;
                            self.led_to(id, words, looks);
                            self.begin(a.with_points(|p| frame.to_desktop(p.0, p.1, size)), call, target, false);
                        }
                    }
                }
            }
            ModelEv::Said(text) => {
                self.log.ev("only_text", json!({"id": id, "ms": ms, "text": self.log.private(&text)}));
                if only_marks || self.acting.as_ref().is_some_and(|a| a.flight != id) {
                    return;
                }
                let lines = self.vision.case.lines;
                if by_task && matches!(f.why, "meanwhile" | "silence") && (f.known.rested || !lines || self.task.finished.is_some()) {
                    // it only listens, and has nothing to do
                    (f.spoke, f.waits) = (true, Some(WaitFor::User));
                    return;
                }
                // It is told once how to answer. If it goes on like that, what it writes is what it has to say
                if self.task.wrote || lines && self.task.nudged > 0 || self.writes && !self.task.dealt_with() {
                    f.spoke = true;
                    (self.writes, self.task.wrote) = (true, false);
                    let action = Action::Reply { near: None, look: Look::default(), stay: Stay::Long, text: clip(text.trim(), WRITTEN_SHOWN), finished: true };
                    return self.on_model(id, size, ModelEv::Call { action, call: String::new(), target: None });
                }
                self.task.wrote = true;
            }
            ModelEv::End { ms, usage, usd, tier, calls, tokens, place } => {
                let names: Vec<_> = calls.iter().map(|c| c.1.as_str()).collect();
                self.log.ev("answered", json!({"id": id, "ms": ms, "usage": usage, "usd": usd, "tier": tier, "calls": names, "tokens": tokens, "thoughts": self.log.thoughts(&f.thoughts)}));
                let steps = names.iter().filter(|c| !draws(c) && !ends_the_answer(c) && !aside(c) && **c != "pause").count();
                if steps > 0 {
                    self.rows.push(steps);
                }
                let lines = self.vision.case.lines;
                // steps, or something for the user to read
                let got_on = names.iter().any(|c| !aside(c) && !ends_the_answer(c) && *c != "pause");
                if lines && names.is_empty() && by_task && (f.known.rested || self.task.finished.is_some()) && matches!(f.why, "meanwhile" | "silence") {
                    // nothing is said to what it has only listened to
                    (f.spoke, f.waits) = (true, Some(WaitFor::User));
                }
                // an answer without a single thing that could be carried out is no better than none
                let did = self.task.steps.iter().any(|s| s.flight == id && !s.call.is_empty());
                let fruitless = !did && (f.misread || names.is_empty() && (self.vision.lenient() || lines) && !f.spoke);
                self.task.wrote &= names.is_empty();
                // where steps are lines of text nobody makes it call a function, and it is told so after an answer with nothing in it, too
                self.task.wrote |= lines && fruitless && names.is_empty() && !f.looks();
                if got_on {
                    self.task.nudged = 0;
                }
                self.task.trouble = if fruitless { self.task.trouble + 1 } else { 0 };
                let names_none = names.is_empty();
                let only_jots = !names_none && names.iter().all(|c| aside(c));
                // whoever listens while a task is going on has nothing to do with every word
                let listened = by_task && matches!(f.why, "meanwhile" | "silence");
                if steps > 0 || !listened {
                    self.task.only_looked = if steps > 0 { 0 } else { self.task.only_looked + 1 };
                }
                let f = self.flights.remove(&id).expect("found above");
                // after the end it was asked about these words, and there was nothing to do
                let t = &self.task;
                let read = f.known.task == t.id && t.finished.is_some_and(|t| f.known.asked > t) && f.known.heard > t.vain.1;
                // it waits for the rest of a sentence that is there by now
                let over = f.known.open && !self.task.open || self.whole() && self.task.whole && !f.known.whole;
                let half = over && f.waits == Some(WaitFor::User);
                let short = !f.looks() && self.stops_short(&f.known, f.waits);
                let waits = f.waits.filter(|_| !half);
                let all = waits == Some(WaitFor::User) && !f.known.open && f.known.heard == self.task.heard.len();
                if all && (self.open_mic() || self.presses_on()) {
                    // it knew that these were all the words, so the silence after them says nothing new
                    self.task.silence_looks = SILENCE_LOOKS;
                }
                if !f.known.open && f.known.task == self.task.id && !names.is_empty() && !only_jots && !fruitless {
                    self.task.read = self.task.read.max(f.known.heard);
                }
                if f.abort.is_none() {
                    self.line_failures = 0;
                }
                if f.won || self.one_lane() {
                    self.adopt(id, f.known.clone(), place, calls, tokens);
                }
                if !f.used && waits == Some(WaitFor::Screen) && matches!(f.why, "next step" | "screen")
                    && let Some(ms) = self.laps.after_a_step(f.basis.frame.at.max(f.known.asked))
                {
                    // the picture was taken too early, and the model says so
                    self.log.ev("too_early", json!({"id": id, "asked": f.why, "after_step_ms": ms}));
                    self.snaps.keep(&self.log, id, "early", [("asked", Some(f.basis.frame.clone())), ("now", self.store.latest())]);
                }
                self.account(&f, usd);
                let acts = got_on || steps > 0 || did || self.acting.as_ref().is_some_and(|a| a.flight == id);
                // whoever has something done was talking to us, also if it was done before the end of the sentence
                if !f.looks() && !only_jots && !fruitless && (acts || !f.known.open && (read || f.waits == Some(WaitFor::User))) {
                    self.was_for_us(id, (f.known.task, f.known.heard), !acts, usd);
                }
                self.flight_over(id, f.why, waits, Some(&f.basis.frame));
                if let Some((_, why)) = self.held.take() {
                    self.ask(why);
                } else if short && self.acting.is_none() && self.flights.is_empty() {
                    self.task.pressed = self.task.heard.len();
                    self.log.ev("stops_short", json!({"id": id}));
                    self.ask(STOPS_SHORT);
                } else if (only_jots || half) && self.acting.is_none() && self.flights.is_empty() {
                    // the name comes first, the step with the next answer
                    self.ask("next step");
                } else if (f.misread || fruitless) && !f.looks() && self.acting.is_none() && self.look.is_none() && (self.task.finished.is_none() || self.stands_by()) && self.flights.is_empty() {
                    if !(lines && names_none) {
                        self.once_more("next step", "模型多次返回无效步骤", None);
                    } else if self.paused.is_none() {
                        self.nudge("nothing in the answer");
                    }
                }
            }
            ModelEv::Failed(err) => {
                self.log.ev("ask_failed", json!({"id": id, "ms": ms, "error": err}));
                say!("模型请求失败：{err}");
                let (looks, lined) = self.flights.remove(&id).map_or((false, false), |f| (f.looks(), f.abort.is_none()));
                if lined {
                    self.line_failed();
                }
                if looks && self.marking.as_ref().is_none_or(|m| m.flight != id) {
                    return; // marks can do without a second look
                }
                let known = Trouble::of(&err, self.cfg.provider.api);
                self.task.trouble = if known.is_some_and(Trouble::lasts) { RETRIES } else { self.task.trouble } + 1;
                let acted = self.task.steps.iter().any(|s| s.flight == id);
                // others are still on their way, but the user has watched nothing happen for long enough to be told
                if let Some(x @ Trouble::Quiet(_)) = known && self.acting.is_none() && !self.flights.values().any(|f| f.got) {
                    self.trouble(x);
                }
                self.flight_over(id, "", None, None);
                if let Some((_, why)) = self.held.take() {
                    self.ask(why);
                } else if !acted && !looks && self.flights.is_empty() {
                    self.once_more("retry", "无法连接模型", known);
                }
            }
        }
    }

    /// Whoever writes the instructions for this model wants it to be asked again before it leaves the user without an answer.
    fn presses_on(&self) -> bool {
        !self.vision.prompts.note("stops_short", &[]).trim().is_empty()
    }

    /// An answer that knew all the words wants to wait for the user, but they have said what they want, it is not done, and nothing was said
    /// to them. They would sit before a screen on which nothing happens. So it is asked again, once for these words, and then its word counts.
    /// Not if the user has called it off; and where others may be talking as well, not about words of which nothing has come.
    fn stops_short(&self, known: &Known, waits: Option<WaitFor>) -> bool {
        let t = &self.task;
        let all = waits == Some(WaitFor::User) && known.task == t.id && t.nothing_new(t.since(known.heard)) && !known.open && !self.speaking();
        let free = t.finished.is_none() && !t.lasting && !t.step && self.paused.is_none() && self.confirm.is_none();
        all && free && !t.nothing_new(t.since(t.pressed)) && (self.whole() || t.dealt_with()) && !t.answered() && !phrases::calls_off(&t.heard) && self.presses_on()
    }

    /// What is still there of the conversation is not certain, so the next question tells everything again.
    fn line_failed(&mut self) {
        self.begin_anew("failed");
        (self.line_failures, self.line_failed) = (self.line_failures + 1, Instant::now());
        if self.line_failures == LINE_FAILURES {
            say!("长连接不可用，改用单次请求");
        }
    }

    /// An answer to these words has led to something. `looks`: it was only about the marks.
    fn led_to(&mut self, id: u64, words: usize, looks: bool) {
        self.task.led_to(words);
        if !looks {
            if self.after_the_end(id) {
                self.goes_on();
            }
            self.taken_up(words);
        }
    }

    /// Nothing came of the last answer. It is asked again, later and later if that goes on.
    /// `known`: what the user can do something about.
    fn once_more(&mut self, why: &'static str, what: &str, known: Option<Trouble>) {
        match self.task.trouble {
            ..=2 => self.ask(why),
            n if n <= RETRIES => {
                let most = if matches!(known, Some(Trouble::Quiet(_))) { QUIET_MOST } else { RETRY_MOST };
                self.task.again = Some(Instant::now() + later(n - 2).min(most));
                if let Some(x) = known {
                    self.trouble(x);
                }
            }
            _ => {
                self.task.resting = true;
                say!("{what}，已停止当前任务");
                self.trouble(known.unwrap_or(Trouble::Lost));
            }
        }
    }

    /// The task is open, and nobody is at work on it any more. It is asked how to go on, the second time without the conversation that has led to
    /// nothing; if nothing comes of that either, the user is told instead of watching a screen on which nothing happens.
    fn nudge(&mut self, what: &str) {
        self.task.nudged = self.task.nudged.saturating_add(1);
        let again = self.task.nudged <= NUDGES;
        self.log.ev("stalled", json!({"what": what, "again": again}));
        if again {
            if self.task.nudged > 1 {
                self.begin_anew("nothing came of it twice");
            }
            return self.ask("next step");
        }
        self.task.resting = true;
        // talk that it never took up is nobody's task, and neither is what was said after the end
        if (self.begun() || self.whole()) && self.task.finished.is_none() {
            say!("模型未返回下一步，已停止");
            self.trouble(Trouble::Lost);
        }
    }

    /// Nothing is under way in a task that is not done, and nothing is waited for: neither the screen nor the user, nor a moment they have agreed on.
    fn stands_still(&self) -> bool {
        let t = &self.task;
        let calm = self.acting.is_none() && self.flights.is_empty() && self.look.is_none() && self.held.is_none() && self.put_off.is_none() && self.switching.is_none();
        let turn = t.resting || t.step || t.lasting || t.waiting.is_some() || t.again.is_some() || self.confirm.is_some() || self.paused.is_some();
        let talks = self.listening() || self.speaking() || t.last_heard.elapsed() < Duration::from_millis(self.cfg.live.pause_ms);
        let there = self.reopen.is_none() && self.session.as_ref().is_some_and(|s| s.up);
        t.engaged && t.finished.is_none() && self.begun() && calm && !turn && !talks && there
    }

    /// The user has pressed the button beside a trouble, or has done something about it.
    fn try_again(&mut self) {
        self.from_the_start();
        self.no_trouble();
        self.let_hang(self.patience());
        if self.session.is_none() {
            (self.reopen, self.reconnects) = (None, 0);
            self.open_session();
        } else if self.task.engaged && self.task.finished.is_none() && self.flights.values().all(|f| f.hedged) && self.acting.is_none() {
            self.task.resting = false;
            self.ask("retry");
        }
    }

    /// A step the program cannot read. The model is told what it wrote and how that is written; what came before stays done.
    fn cannot_read(&mut self, flight: u64, name: &str, written: &str, call: String) {
        let how = self.vision.how_to_write(name);
        say!("→ 无效步骤{}，已退回模型重写", if name.is_empty() || name == ACT { String::new() } else { format!(" {name}") });
        self.send_back(flight, name, format!("{UNREAD}: {} — {how}", clip(written, UNREAD_SHOWN)), call);
    }

    /// This step cannot be done as it is written. The model hears why, and what came after it is left.
    fn send_back(&mut self, flight: u64, name: &str, result: String, call: String) {
        self.counter += 1;
        // the call is left out here, for its result comes from `fates`
        self.task.steps.push(Step { flight, private: true, mark: true, ..Step::plain(self.counter as usize, &format!("{name}(?)"), "", &result) });
        self.fates.push((flight, call, name.into(), result));
        // a mark that cannot be drawn stands in nobody's way, but after anything else the next step would come too early
        if draws(name) {
            return;
        }
        if let Some(a) = self.acting.as_mut() {
            a.closed = true;
            if a.idle.is_some() {
                self.go_on_in_the_row();
            } else {
                self.announce();
            }
        }
    }

    /// What this answer took, and at the end of a task what all of them did.
    fn account(&mut self, f: &Flight, usd: f64) {
        let name = &self.cfg.provider.name;
        let first = f.first.filter(|_| f.won).map_or(String::new(), |ms| format!("首个动作 {:.1} 秒，", ms as f64 / 1000.0));
        say!("  {name}：{first}共 {:.1} 秒，${usd:.4}", f.t0.elapsed().as_secs_f64());
        let t = &mut self.task;
        if f.known.task != t.id {
            return;
        }
        t.answers += 1;
        if let (Some(end), Some((begun, spent)), false) = (t.finished, t.begun, t.told) {
            t.told = true;
            say!("  任务共 {:.1} 秒，{} 次看图请求，${:.4}", (end - begun).as_secs_f64(), t.answers, self.ledger.model() - spent);
        }
    }

    /// `seen`: the picture this answer goes by.
    fn flight_over(&mut self, id: u64, why: &str, waits: Option<WaitFor>, seen: Option<&Arc<Frame>>) {
        if let Some(a) = &self.acting {
            if a.flight == id && a.idle.is_some() {
                self.row_over();
            } else if a.flight == id && a.running.is_none() {
                match self.marking.take() {
                    Some(m) => self.marks_over(m, waits, seen),
                    // the pointer was already moving, but the click never came
                    None => self.interrupt(),
                }
            } else {
                // the step being done may be a pause, and it goes by the screen if nothing comes after it
                self.announce();
                if self.dirty && self.may_ask_between(BETWEEN) {
                    self.ask(BETWEEN);
                }
            }
            return;
        }
        if waits == Some(WaitFor::Screen) && self.flights.is_empty() && !self.dirty {
            self.wait_for_screen(why, seen);
        } else if self.dirty {
            self.ask("new words");
        } else if matches!(waits, Some(WaitFor::User | WaitFor::Step)) && self.flights.values().all(|f| f.used) {
            (self.task.resting, self.task.step) = (true, waits == Some(WaitFor::Step));
        }
    }

    /// The model wants to see the screen again once what is going on there is over. That may have happened while it was still thinking
    /// about the picture it has `seen`; then nothing more may come, and it is enough that the screen is at rest.
    fn wait_for_screen(&mut self, why: &str, seen: Option<&Arc<Frame>>) {
        let now = Instant::now();
        let news = seen.zip(self.store.latest()).is_some_and(|(f, l)| !self.store.calm(now).blind && self.store.differs(f, &l, now));
        if self.task.screen_waits == 0 && !self.task.glanced {
            self.task.waiting_since = now;
        }
        if self.task.look_in.is_some() {
            self.task.glanced = true;
            return self.look_now_and_then(seen);
        }
        // the first look that comes at once is not one of those that wait, so a slow screen is waited for as long as ever
        let glance = news && !self.task.glanced;
        // the pauses only grow with the looks the wait itself has taken, not with those that came from talk or from a screen that stood still
        let extra = std::mem::take(&mut self.task.still) || self.task.screen_waits > 0 && matches!(why, "meanwhile" | "silence");
        if glance {
            self.task.glanced = true;
        } else if !extra {
            self.task.screen_waits += 1;
        }
        if self.task.screen_waits > WAIT_LOOKS && !glance {
            if self.task.screen_waits == WAIT_LOOKS + 1 {
                say!("… 等待画面变化");
            }
            return self.look_now_and_then(seen);
        }
        let (store, tx, task) = (self.store.clone(), self.tx.clone(), self.task.id);
        let q = Duration::from_millis(self.cfg.screen.quiet_ms);
        let patient = Settle::patient(q);
        let (since, s) = if news { (now - q, Settle { first: q, max: patient.max + q, ..patient }) } else { (now, patient) };
        let log = self.log.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let over = store.wait(since, s, || false);
            let _ = tx.send(Ev::ScreenWaited(task));
            log.ev("waited", json!({"ms": t0.elapsed().as_millis() as u64, "over": over.name(), "news": news}));
        });
    }

    /// What has changed since the picture the model has `seen` is news to it, also if that happened while it was still thinking.
    fn look_now_and_then(&mut self, seen: Option<&Arc<Frame>>) {
        let Some(f) = seen.cloned().or_else(|| self.store.latest()) else { return };
        self.task.waiting = Some((Instant::now(), f));
        self.task.resting = true;
        self.log.ev("waiting", json!({"looks": self.task.screen_waits, "look_in_ms": self.task.look_in.map(|t| t.as_millis() as u64)}));
    }

    /// While the user has the mouse only the marks are in question.
    fn screen_ready(&mut self) {
        self.ask(if self.paused.is_some() { CLICKED } else { "screen" });
    }

    // ---- drawing and writing ----

    fn finish(&mut self) {
        if self.task.finished.is_none() {
            // whoever was asked about it in the middle knows less
            self.drop_for(overtaken::WORDS, |f| f.between.is_some());
            self.task.ends();
            self.task.was = self.name.take();
            (self.task.step, self.task.told, self.task.lasting) = (false, false, false);
            say!("✓ 完成");
        }
    }

    /// Draw, write, change or wipe something on the screen. `call`: the function call, once the model has finished saying what.
    /// False if another answer came first.
    fn mark(&mut self, flight: u64, a: Action, size: (u32, u32), call: Option<String>) -> bool {
        let whole = call.is_some();
        if !self.claim(flight) {
            return false;
        }
        let Some(f) = self.flights.get(&flight) else { return false };
        let (asked, why, mut frame) = (f.t0, f.why, f.basis.frame.clone());
        if self.marking.as_ref().is_none_or(|m| m.flight != flight) {
            if !after_marks(why) && !matches!(a, Action::Erase { .. })
                && let Some(v) = self.laps.shown(flight, asked)
            {
                self.log.ev("first_act", v);
            }
            self.marking = Some(Marking { flight, why, open: None, reply: None, drew: false, only_wiped: true });
        }
        if matches!(a, Action::Reply { near: None, .. }) {
            frame = self.store.latest().unwrap_or(frame);
        }
        let scale = self.view.scale(frame.display);
        let (x, y) = (frame.x as f32, frame.y as f32);
        let place = Place { bounds: [x, y, x + frame.w as f32, y + frame.h as f32], scale };
        let at = |p: (i32, i32)| {
            let p = frame.to_desktop(p.0, p.1, size);
            (p.0 as f32, p.1 as f32)
        };
        let cmd = match &a {
            Action::Reply { near, look, stay, text, .. } => {
                let (id, corner) = match self.marking.as_ref().and_then(|m| m.reply.clone()) {
                    Some(r) => r,
                    None => {
                        self.replies += 1;
                        (format!("r{}", self.replies), near.map_or_else(|| self.free_place(&frame, look, scale), at))
                    }
                };
                let m = self.marking.as_mut().expect("set above");
                // another answer in the same breath gets its own place
                m.reply = (!whole).then(|| (id.clone(), corner));
                let text = text.trim_end().to_string();
                Some(Cmd::Put { id, shape: Shape::Text(corner), text, more: !whole, look: *look, stay: *stay, answer: true, with: None, place })
            }
            Action::Label { id, x, y, with, look, stay, text } => {
                let (shape, text) = (Shape::Text(at((*x, *y))), text.trim_end().to_string());
                Some(Cmd::Put { id: id.clone(), shape, text, more: !whole, look: *look, stay: *stay, answer: false, with: with.clone(), place })
            }
            Action::Draw { id, pen, look, stay, text, points } => {
                let points: Vec<P> = points.iter().map(|p| at(*p)).collect();
                let put = |shape| Cmd::Put { id: id.clone(), shape, text: text.clone(), more: !whole, look: *look, stay: *stay, answer: false, with: None, place };
                shape(*pen, &points, scale).map(put)
            }
            Action::EditText { id, line, text } => Some(Cmd::Line { id: id.clone(), n: *line.max(&0) as usize, text: text.trim_end().into() }),
            Action::MoveMark { id, x, y } => Some(Cmd::Move { id: id.clone(), corner: at((*x, *y)) }),
            Action::Erase { id, .. } => Some(Cmd::Erase { which: id.as_str().into() }),
            Action::Restyle { id, look } => Some(Cmd::Restyle { which: id.as_str().into(), look: *look }),
            _ => None,
        };
        // the user may close a text while it is still being written, or while the model thinks about an older picture
        let put = match &cmd {
            Some(Cmd::Put { id, .. }) => Some(id.clone()),
            _ => None,
        };
        let shut = put.as_ref().is_some_and(|id| self.closed.iter().any(|c| c.0 == *id && c.1 > asked));
        let m = self.marking.as_mut().expect("set above");
        m.open = put.clone().filter(|_| !whole && !shut);
        if !whole {
            if let Some(c) = cmd.filter(|_| !shut) {
                self.ink.post(c);
            }
            return true;
        }
        m.only_wiped &= matches!(a, Action::Erase { .. });
        let before = self.ink.watch.seen();
        let effect = match cmd {
            _ if shut => None,
            Some(c) => Some(self.ink.run(c)),
            None => None,
        };
        if matches!(a, Action::Erase { .. })
            && self.cfg.wipes_along()
            && let Some(act) = self.acting.as_mut()
        {
            let now = self.ink.watch.seen();
            act.wiped.extend(before.covers.iter().filter(|c| !now.covers.iter().any(|n| n.0 == c.0)).map(|c| c.1));
            // the model knows what it has wiped itself, so that is no other picture than the one it has seen
            for b in [&mut act.basis, &mut act.seen] {
                if b.marks == before.rev {
                    b.marks = now.rev;
                }
            }
        }
        m.drew |= put.is_some() && effect.is_some() || effect == Some(Effect::Changed) && !matches!(a, Action::Erase { .. });
        let result = match effect {
            None if shut => "skipped: the user has closed it",
            None => "failed: it needs two different points",
            Some(Effect::Missing) => "failed: there is no such mark or line",
            Some(_) if matches!(a, Action::Reply { .. }) => "shown to the user",
            Some(Effect::Same) if put.is_none() => "it was like that already",
            Some(_) => "done",
        };
        let made = put.clone().filter(|_| effect.is_some());
        if why != TIDY && made.is_some() {
            self.tidy = (TIDY_AFTER.len(), Instant::now());
        }
        let moved = if let Action::MoveMark { id, .. } = &a { Some(id.clone()) } else { put };
        if let Some(id) = moved.filter(|_| matches!(effect, Some(Effect::Changed | Effect::Same))) {
            let stamp = self.next_id();
            let live = self.ink.watch.seen().marks;
            self.placed.retain(|p| p.id != id && live.iter().any(|m| m.id == p.id));
            if let Some(m) = live.into_iter().find(|m| m.id == id && m.points) {
                self.tracker.put(Target { id: m.id, stamp, group: flight, aim: m.aim, with: m.with, area: m.area, scale, frame: frame.clone() });
            }
            self.placed.push(Placed { id, stamp, frame, lost: false });
        }
        self.counter += 1;
        let id = self.counter as usize;
        let label = a.label();
        if result.starts_with("failed") { say!("→ {label}（失败）") } else if let Action::Reply { text, .. } = &a { say!("→ 回复：{}", text.trim()) } else { say!("→ {label}") }
        let words = if let Action::Reply { text, .. } = &a && !result.starts_with("failed") { Some(text.clone()) } else { None };
        self.task.steps.push(Step { flight, private: a.private(), mark: true, made, words, call: call.unwrap_or_default(), ..Step::plain(id, &a.describe(), &label, result) });
        (self.task.engaged, self.task.touched) = (true, Instant::now());
        if let (Action::Reply { finished: true, .. }, false) = (&a, result.starts_with("failed")) {
            self.task.replied = Some((flight, self.task.heard.len()));
        }
        true
    }

    /// This answer has only wiped marks so far, and what it wants to do now does not concern a place that was hidden by them.
    fn in_sight(&self, flight: u64, a: &Action, size: (u32, u32)) -> bool {
        let (Some(f), Some(act)) = (self.flights.get(&flight), self.acting.as_ref().filter(|a| a.flight == flight)) else { return false };
        let wiping = self.marking.as_ref().is_some_and(|m| m.flight == flight && m.only_wiped);
        self.cfg.wipes_along() && wiping && !act.unseen(&a.clone().with_points(|p| f.basis.frame.to_desktop(p.0, p.1, size)))
    }

    /// Where to write if the model does not say: a calm place where nothing of ours is yet.
    fn free_place(&self, frame: &Frame, look: &Look, scale: f32) -> P {
        // the text is not known yet, so this is the room for two or three lines
        let k = scale * look.size.unwrap_or(1.0);
        let taken: Vec<_> = self.ink.watch.seen().marks.iter().map(|m| m.area).collect();
        let p = frame.calm_place(((440.0 * k) as i32, (92.0 * k) as i32), scale, &taken);
        (p.0 as f32, p.1 as f32)
    }

    /// An answer that drew something has arrived completely.
    fn marks_over(&mut self, m: Marking, waits: Option<WaitFor>, seen: Option<&Arc<Frame>>) {
        self.acting = None;
        if let Some(id) = m.open {
            self.ink.post(Cmd::Discard { id });
        }
        self.task.touched = Instant::now();
        if self.dirty {
            return self.ask("new words");
        }
        if m.why == TIDY && self.task.meant == 0 {
            // tidying up is no new task
            self.task.engaged = false;
        }
        let over = self.task.finished.is_some() || matches!(waits, Some(WaitFor::User | WaitFor::Step));
        if matches!(m.why, REVIEW | TIDY) || over {
            // a look at the marks alone does not change whose turn it is
            self.task.step = waits == Some(WaitFor::Step) || self.task.step && after_marks(m.why) && self.task.finished.is_none() && waits.is_none();
            self.rest();
            // whether everything can be read and is in the right place is for the model to see, also after it has corrected something
            if m.drew && self.look.is_none() {
                self.look = Some((Instant::now(), REVIEW));
            }
        } else if waits == Some(WaitFor::Screen) {
            self.wait_for_screen(m.why, seen);
        } else if m.drew {
            // the task goes on, and the picture for the next step shows the marks as well
            self.look = Some((Instant::now(), "next step"));
        } else {
            self.ask("next step");
        }
    }

    /// It is the user's turn. What they said has been answered, so their silence means nothing more.
    fn rest(&mut self) {
        self.task.resting = true;
        self.task.silence_looks = SILENCE_LOOKS;
    }

    /// Marks that point at something on the screen show the user what to do.
    fn teaching(&self) -> bool {
        self.ink.watch.seen().marks.iter().any(|m| m.points)
    }

    /// The user did something while marks show what to do: these may be out of place now, or the next step is due.
    fn on_user_touch(&mut self, touch: Touch) {
        let executor = touch == Touch::Button && self.teaching() || self.task.step && matches!(touch, Touch::Button | Touch::Key);
        if !executor || self.confirm.is_some() || self.task.heard.trim().is_empty() {
            return;
        }
        // what is being checked on the old picture no longer matters
        let drawing = self.marking.as_ref().map(|m| m.flight);
        self.drop_flights(|f| f.looks() && drawing.is_none());
        if self.before_click.is_none() {
            self.before_click = self.store.latest();
        }
        self.look = Some((Instant::now() + if touch == Touch::Key { TYPED } else { Duration::ZERO }, CLICKED));
    }

    /// What marks point at has moved, is gone or is back. The model decides only about what could not be found.
    fn on_track(&mut self, n: News) {
        let known = |s: &Self, ids: Ids| -> Vec<String> { ids.into_iter().filter(|(id, t)| s.placed.iter().any(|p| p.id == *id && p.stamp == *t)).map(|i| i.0).collect() };
        match n {
            News::Moved { marks, by, frame } => {
                // a mark the model has just put somewhere else is not carried off from there
                let ids = known(self, marks);
                if ids.is_empty() || self.ink.run(Cmd::Follow { ids: ids.clone(), by }) != Effect::Changed {
                    return;
                }
                self.log.ev("marks_followed", json!({"marks": ids.len(), "by": [by.0, by.1], "after_ms": frame.at.elapsed().as_millis() as u64}));
                for p in self.placed.iter_mut().filter(|p| ids.contains(&p.id)) {
                    (p.frame, p.lost) = (frame.clone(), false);
                }
            }
            News::Back { marks } => {
                let ids = known(self, marks);
                self.placed.iter_mut().filter(|p| ids.contains(&p.id)).for_each(|p| p.lost = false);
            }
            News::Lost { marks, since } => {
                let ids = known(self, marks);
                self.placed.iter_mut().filter(|p| ids.contains(&p.id)).for_each(|p| p.lost = true);
                if ids.is_empty() || self.confirm.is_some() || self.task.heard.trim().is_empty() {
                    return;
                }
                self.log.ev("target_lost", json!({"marks": ids.len()}));
                self.lost_since = since;
                if self.look.is_none() {
                    self.look = Some((Instant::now(), LOST));
                }
            }
        }
    }

    /// Look at the screen again if that was wanted and everything is in place.
    fn look_again(&mut self, now: Instant) {
        let Some((since, why)) = self.look else { return };
        if self.acting.is_some() || self.confirm.is_some() || !self.flights.is_empty() {
            return;
        }
        if now < since + if why == CLICKED { REACTED } else { SHOWN } || self.ink.watch.seen().settled_at.is_some_and(|t| now < t + SHOWN) {
            return;
        }
        if why == CLICKED && self.store.moving(Duration::from_millis(300)).is_some() && now < since + REACTED * 4 {
            return;
        }
        if why != "next step" && self.task.heard.len() > self.task.meant && !self.open() {
            // the user may be asking for something, and if not, the model does not get to read them
            if now < self.task.last_heard + Duration::from_secs(2) {
                return;
            }
            self.forget_talk();
        }
        if self.can_wait(why) && self.task.unseen.is_some() && now < self.task.last_heard + Duration::from_secs(2) {
            return; // the question about these words brings the marks along
        }
        self.look = None;
        if why == LOST {
            if self.looked > self.lost_since {
                return; // the model has seen it already
            }
        }
        if why == CLICKED {
            // whoever is being shown a step has most likely done it; otherwise a click that did nothing to the screen moved no mark either
            let same = self.before_click.take().zip(self.store.latest()).is_some_and(|(b, f)| !self.store.differs(&b, &f, since));
            if same && !self.task.step {
                return self.log.ev("click_without_effect", json!({}));
            }
            self.task.only_looked = 0;
            // the user follows the marks, so the session stays open
            (self.last_voice, self.task.touched) = (now, now);
        }
        self.ask(why);
    }

    /// The user pressed the small cross of a text.
    fn on_close(&mut self, id: String) {
        let text = self.ink.watch.seen().marks.into_iter().find(|m| m.id == id).map_or(String::new(), |m| m.text);
        self.ink.run(Cmd::Close { id: id.clone() });
        self.log.ev("mark_closed", json!({}));
        if self.task.engaged {
            self.counter += 1;
            let n = self.counter as usize;
            let what = format!("the user closed your mark {id:?}: {text:?}");
            self.task.steps.push(Step { private: true, mark: true, ..Step::plain(n, &what, "", "it is gone") });
        }
        self.closed.push((id, Instant::now()));
        if self.closed.len() > 20 {
            self.closed.remove(0);
        }
    }

    /// Texts that stay until they are erased are on the screen while nothing is being done, and may still be looked at.
    fn untidy(&self) -> bool {
        let idle = self.task.finished.is_some() || self.task.resting || !self.task.engaged;
        self.tidy.0 > 0 && idle && self.paused.is_none() && self.session.as_ref().is_some_and(|s| s.up) && !self.teaching() && !self.task.step
            && self.ink.watch.seen().marks.iter().any(|m| m.stay == Stay::Keep && !m.text.is_empty())
    }

    /// How long nobody has said or touched anything, and nothing was done either.
    fn away(&self) -> Duration {
        // tests must not depend on what the user is doing meanwhile
        let executor = if self.opts.sim.is_some() || cfg!(test) { Duration::MAX } else { crate::input::real_untouched() };
        self.last_voice.elapsed().min(self.task.touched.elapsed()).min(executor)
    }

    /// The task is over. But while marks still show the user what to do, it has to be known what for once the user has clicked.
    /// And one that has a name, or that the user has only taken over for a while, is not over because nobody says anything.
    fn end_task(&mut self, why: &str) {
        let open = self.task.finished.is_none() && (self.name.is_some() || self.paused.is_some() || self.task.step);
        if !open && (self.task.touched.elapsed() > TEACHING || !self.teaching()) {
            return self.stop_task(why);
        }
        if !self.task.resting || self.task.talked != SHUT {
            // it keeps its name and may be gone on with, so this is no end; but the strip goes, and the pointer goes home
            self.log.ev("set_down", json!({"why": why, "steps": self.task.steps.len()}));
        }
        // what is said from now on has to be meant for us again, and other talk is forgotten as usual
        (self.task.for_us, self.task.talked) = (false, SHUT);
        self.task.resting = true;
        if self.task.last_heard.elapsed() > CHATTER_CLEAR {
            self.forget_talk();
        }
    }

    // ---- acting ----

    /// One more call of the answer whose first steps are being done.
    fn in_a_row(&mut self, action: Action, call: String, target: Option<Pressed>, size: (u32, u32), paused: bool) {
        let Some(a) = &mut self.acting else { return };
        let last = matches!(action, Action::Wait { .. });
        if let (Action::LookCloser { part }, true, false) = (&action, self.vision.case.parts, a.closed || paused) {
            // enlarged on the picture that shows what the steps before it did
            let (flight, part) = (a.flight, *part);
            a.closed = true;
            self.look_closer(flight, call, part);
        } else if matches!(action, Action::Erase { .. }) && !a.closed && !paused && self.cfg.wipes_along() {
            // the hand is on its way and goes by the marks as they were; the steps that follow do not need it, and it is told that it was left
            self.log.ev("ignored", json!({"id": a.flight, "action": action.name()}));
        } else if a.closed || paused || !action.by_hand() {
            // drawing, waiting, finishing and questions to the user come after a look at what the steps have done;
            // and what follows them relies on them
            self.log.ev("ignored", json!({"id": a.flight, "action": action.name()}));
            a.closed = true;
        } else {
            let frame = &a.seen.frame;
            let (name, action) = (action.name(), action.with_points(|p| frame.to_desktop(p.0, p.1, size)));
            if a.unseen(&action) {
                self.log.ev("ignored", json!({"id": a.flight, "action": name}));
                a.closed = true;
            } else {
                a.queue.push_back(Queued { action, call, target });
                // what comes after the next picture is for the next answer
                a.closed = last;
            }
        }
        if self.turning().is_some() {
            self.cut_row(false);
        }
        if self.acting.as_ref().is_some_and(|a| a.idle.is_some()) {
            return self.go_on_in_the_row();
        }
        self.announce();
    }

    /// Let the executor know what comes after the current step.
    fn announce(&self) {
        let Some(a) = &self.acting else { return };
        let q = a.queue.front().map(|q| &q.action);
        // the user has said something new, and all that is left of this answer is to let time go by
        let through = a.closed || !self.flights.contains_key(&a.flight);
        let idle = through && a.queue.iter().all(|q| matches!(q.action, Action::Pause { .. } | Action::Wait { .. }));
        self.next.watched(self.filmed.as_ref().is_some_and(|f| f.flight == a.flight));
        self.next.spoken(idle && !self.task.nothing_new(self.task.since(self.task.led.max(a.heard))) || self.turning().is_some());
        let again = q.and_then(Action::point).is_some_and(|p| a.pressed.iter().any(|&o| close_by(o, p)));
        if q.is_none() && (a.closed || !self.flights.contains_key(&a.flight)) {
            return self.next.none_comes();
        }
        self.next.set(q, again);
    }

    /// The next step of the same answer, or the end of it.
    fn go_on_in_the_row(&mut self) {
        let (frame, front, marks) = (self.store.latest(), self.foreground(), self.ink.watch.rev());
        let Some(a) = &mut self.acting else { return };
        // it cannot be taken back, and the user may just have said that they do not want it any more
        if a.agreed && !a.queue.is_empty() {
            if self.flights.values().any(|f| f.between.as_ref().is_some_and(Between::open)) {
                return; // see `row_stays`
            }
            if !self.task.nothing_new(self.task.since(a.heard)) {
                self.cut_row(true); // nobody has read that yet
            }
        }
        let Some(a) = &mut self.acting else { return };
        let Some(q) = a.queue.pop_front() else {
            return if a.closed { self.row_over() };
        };
        let frame = frame.unwrap_or_else(|| a.seen.frame.clone());
        a.basis = match q.action.point() {
            // what is meant is new since the picture the model saw
            None if matches!(q.action, Action::ClickText { .. }) => Basis { foreground: ANY_WINDOW, insist: a.insist, ..a.seen.clone() },
            // the keyboard goes to whatever has the focus by now
            None => Basis { frame, foreground: ANY_WINDOW, marks, insist: a.insist, under: a.front },
            // pressing it may well have changed it, but must not have put another window there
            Some(p) if a.pressed.iter().any(|&o| close_by(o, p)) => Basis { frame, foreground: a.front, marks: a.seen.marks, insist: a.insist, under: a.front },
            // the target has to look as it did on the picture, whichever window is in front
            Some(_) => Basis { foreground: ANY_WINDOW, insist: a.insist, ..a.seen.clone() },
        };
        a.front = front;
        self.begin(q.action, q.call, q.target, true);
    }

    /// Everything the answer wanted has been done.
    fn row_over(&mut self) {
        if self.acting.take().is_some() {
            if let Some(id) = self.turning() {
                return self.turn_now(id);
            }
            self.after_step("next step");
        }
    }

    /// `row`: comes right after another step of the same answer.
    fn begin(&mut self, action: Action, call: String, target: Option<Pressed>, row: bool) {
        self.counter += 1;
        let id = self.counter as usize;
        let Some(a) = &mut self.acting else { return };
        a.running = Some(id);
        if !row {
            // for all of this answer: a click may come after a move to the same moving thing
            a.insist = std::mem::take(&mut self.task.sent_back);
            a.basis.insist = a.insist;
        }
        self.task.engaged = true;
        if let Some(f) = self.flights.get_mut(&a.flight) {
            f.used = true;
        }
        let (flight, point) = (a.flight, action.point());
        a.idle = None;
        let goes_down = action.presses() || action.grabs();
        let sure = point.or_else(|| self.tip.last()).is_some_and(|p| self.task.insists(p));
        let look = target.as_ref().filter(|_| self.cfg.provider.precise && goes_down && !sure).map(|t| t.what.clone());
        let job = Job::Do { gen_: a.generation, step: id, action: action.clone(), basis: a.basis.clone(), follows: row, look };
        if let Some(p) = point.filter(|_| action.presses()) {
            let first = a.pressed.is_empty() && self.flights.get(&flight).is_some_and(|f| f.why == AGREED);
            match self.task.agreed.iter_mut().find(|o| close_by(o.0, p)) {
                Some(o) => o.1 = Instant::now(),
                None if first => self.task.agreed.push((p, Instant::now())),
                None => {}
            }
        }
        a.pressed.extend(point);
        self.task.steps.push(Step { flight, point, call, small: target.as_ref().is_some_and(|t| t.small), what: target.map(|t| clip(&t.what, WHAT)), private: action.private(), acts: vec![action.clone()], ..Step::plain(id, &action.describe(), &action.label(), STARTED) });
        self.announce();
        let _ = self.jobs.send(job);
        self.note_begun(id, flight, &action);
    }

    /// For the log, once the hand is on its way: nothing here may hold it up.
    fn note_begun(&mut self, step: usize, flight: u64, action: &Action) {
        let Some(asked) = self.flights.get(&flight).map(|f| f.t0) else { return };
        self.laps.begun(step, flight, asked);
        if let Some(b) = self.held_back.take() {
            let to = action.point().filter(|_| action.presses());
            self.log.ev("after_held_back", json!({"step": b.step, "id": flight, "ms": b.at.elapsed().as_millis() as u64, "action": action.name(), "same_place": to.map(|p| close_by(p, b.point)), "away": to.map(|p| [p.0 - b.point.0, p.1 - b.point.1])}));
        }
    }

    fn on_executed(&mut self, o: Outcome) {
        if let (0, Kind::Failed((why, said))) = (o.step, &o.kind) {
            // something that was to stay down did not
            self.log.ev("let_go", json!({"why": why}));
            if !self.task.holding().is_empty() {
                let n = self.next_id() as usize;
                self.task.steps.push(Step::plain(n, "release", "松开", &format!("{DONE} by the program: {why}")));
                say!("→ {said}");
            }
            return;
        }
        let Some(mut a) = self.acting.take_if(|a| a.running == Some(o.step)) else { return };
        let moved = self.where_it_was(&o);
        let times = self.pressed_here(o.step);
        let by = if self.paused.is_some() { ", because the user took over" } else { "" };
        let front = self.foreground();
        let Some(st) = self.task.steps.iter_mut().find(|s| s.id == o.step) else { return };
        // what was done, and nothing about whether it helped: that is for the model to see on the next picture
        st.result = match &o.kind {
            Kind::Done { .. } if self.practice => "practice run, not really carried out; treat it as done".into(),
            Kind::Done { .. } if times > 1 => format!("done; you have pressed at this place {times} times now{}", if o.drifted { DRIFTED } else { "" }),
            Kind::Done { .. } if o.drifted => format!("done{DRIFTED}"),
            // it is told what to do instead, or next time it puts a useless step after the pause, so that it takes its time
            Kind::Done { .. } if o.rested && a.queue.front().is_some_and(|q| matches!(q.action, Action::Wait { .. })) => {
                "done; with only a wait after it, it did not go by its time: the next picture was taken once the screen was at rest. If that is too early, just wait again, with no other step".into()
            }
            Kind::Done { .. } if o.rested => "done; as the last step it did not go by its time: the next picture was taken once the screen was at rest".into(),
            Kind::Done { .. } => match o.notes.shown {
                Some(Ok(_)) => WINDOW_CAME.into(),
                Some(Err(t)) => format!("done; {:.1} s {NO_WINDOW_YET}", t.as_secs_f64()),
                None => DONE.into(),
            },
            Kind::Stale((why, _)) => format!("skipped, nothing was pressed: {why}"),
            Kind::Covered(id) => format!("skipped, nothing was pressed: your own mark {id:?} lies over the target"),
            Kind::Aborted { typed: 0 } => format!("stopped before it took effect{by}"),
            Kind::Aborted { typed } => {
                let text = st.acts.first().map_or("", |a| if let Action::Type { text } = a { text.as_str() } else { "" }).replace("\r\n", "\n");
                let last: String = text.chars().skip(typed.saturating_sub(LAST_TYPED)).take(*typed.min(&LAST_TYPED)).collect();
                format!("stopped after {typed} of {} characters{by}; the last ones there are {last:?}, the rest is missing", text.chars().count())
            }
            Kind::Failed((why, _)) => format!("failed: {why}"),
        };
        st.behind = matches!(o.notes.shown, Some(Err(_))).then(|| (front, Instant::now()));
        if moved && st.result.starts_with(DONE) {
            st.result += "; enlarged, it was found a little beside the place you gave, and pressed there";
        }
        st.unmoved = o.kind == Kind::Done { changed: false } && ["click(", "double_click(", "right_click(", "wait(", "look_again(", "pause("].iter().any(|k| st.text.starts_with(k));
        // that much is known without looking: the taskbar has a place of its own
        let bar = st.what.as_ref().is_some_and(|w| w.contains("任务栏") || w.to_lowercase().contains("taskbar"));
        if let Some(side) = st.point.filter(|_| bar && st.result.starts_with(DONE) && !self.practice).and_then(|p| displays::beside((self.taskbar)(p)?, p)) {
            st.result += &format!("; this place is not on the taskbar but {side} it");
        }
        let text = st.acts.first().map_or_else(|| st.text.clone(), Action::describe);
        let point = st.point;
        let shown = if st.private { self.log.private_step(&text) } else { json!(text) };
        let since = |t: Instant| t.saturating_duration_since(self.task.last_heard).as_millis() as u64;
        // a step that waited for the full time: where did the screen keep moving?
        let busy = (o.acted.elapsed().as_millis() as u64 + 100 >= self.cfg.screen.max_settle_ms)
            .then(|| self.store.moving(Duration::from_millis(400)))
            .flatten()
            .map(|(r, n)| json!({"area": [r.x0, r.y0, r.x1, r.y1], "squares": n}));
        self.log.ev(
            "step",
            json!({"id": a.flight, "action": shown, "result": match &o.kind { Kind::Stale(_) => "过期".into(), Kind::Covered(_) => "被标注遮挡".into(), k => format!("{k:?}") },
                "started_ago": o.started.map(|t| t.elapsed().as_millis() as u64), "acted_ago": o.acted.elapsed().as_millis() as u64,
                "after_last_word": o.started.map(since), "kept_moving": busy, "hurried": o.hurried, "rested": o.rested, "drifted": o.drifted, "times_here": times,
                "waited_ms": o.notes.waited.map(|w| w.0.as_millis() as u64), "wait_over": o.notes.waited.map(|w| w.1.name()),
                "changed_target": o.notes.recolored.map(|r| r.map(told_in_numbers)), "only_color": o.notes.recolored.map(|r| r[0].is_some_and(|r| r.only_color())),
                "window_after_ms": o.notes.shown.and_then(Result::ok).map(|t| t.as_millis() as u64), "no_window_ms": o.notes.shown.and_then(Result::err).map(|t| t.as_millis() as u64),
                "pressed": o.notes.pressed.map(|p| [p.0, p.1]), "why": match &o.kind { Kind::Stale((_, why)) => Some(*why), _ => None }}),
        );
        if let Some(v) = self.laps.done(o.step, o.started, o.acted) {
            self.log.ev("first_act", v);
        }
        if o.kind == Kind::Stale(TARGET_CHANGED) {
            self.held_back = point.map(|point| HeldBack { step: o.step, at: Instant::now(), point });
            self.snaps.keep(&self.log, a.flight, "blocked", [("asked", Some(a.seen.frame.clone())), ("now", self.store.latest())]);
        }
        self.task.sent_back |= o.kind == Kind::Stale(TARGET_CHANGED);
        let result = match &o.kind {
            Kind::Done { .. } if self.practice => "仅记录".into(),
            Kind::Done { .. } if o.drifted => "已执行，目标区域在截图后有变化".into(),
            Kind::Done { .. } if times > 1 => format!("已执行，同一位置第 {times} 次"),
            Kind::Done { .. } => "已执行".into(),
            Kind::Stale((_, why)) => format!("未执行，{why}"),
            Kind::Covered(_) => "未执行，目标被标注遮挡".into(),
            Kind::Aborted { typed: 0 } => "已取消".into(),
            Kind::Aborted { typed } => format!("已中断，已输入 {typed} 个字"),
            Kind::Failed((_, why)) => format!("失败，{why}"),
        };
        say!("→ {}（{result}）", st.label);
        // the rest is only given up if this step could not be done at all, or the user has something else in mind by now
        let going = matches!(o.kind, Kind::Done { .. }) && self.generation.load(Ordering::Relaxed) == a.generation;
        if !going && !a.queue.is_empty() {
            self.leave_out(a.flight, std::mem::take(&mut a.queue), if matches!(o.kind, Kind::Done { .. } | Kind::Aborted { .. }) { SPOKE } else { FAILED_BEFORE });
        }
        if o.kind == Kind::Failed(OUT_OF_REACH) {
            // what to do about it is for the model to say, but the user should know how it could be done
            self.log.ev("admin_window", json!({}));
            say!("  以管理员身份运行本程序才能操作此窗口");
        }
        self.task.touched = Instant::now();
        match o.kind {
            Kind::Done { .. } => {
                self.task.wait_anew();
                let more = going && (!a.queue.is_empty() || !a.closed && self.flights.contains_key(&a.flight));
                (a.running, a.idle) = (None, Some(Instant::now()));
                self.acting = Some(a);
                self.show_beside();
                if more { self.go_on_in_the_row() } else { self.row_over() }
            }
            k => {
                if let Some(id) = self.turning() {
                    return self.turn_now(id);
                }
                self.drop_flights(|_| true);
                self.after_step(if matches!(k, Kind::Stale(_) | Kind::Covered(_)) { "stale" } else { "not done" });
            }
        }
    }

    /// What a look just before the press has shown about its place. Returns whether that is another one than the model had in mind.
    fn where_it_was(&mut self, o: &Outcome) -> bool {
        let Some(st) = self.task.steps.iter_mut().find(|s| s.id == o.step) else { return false };
        let Some(a) = st.acts.first().filter(|a| a.presses() || a.grabs()) else { return false };
        let named = st.point.or_else(|| self.tip.last());
        match (&o.kind, o.notes.pressed) {
            (Kind::Stale(why), _) if *why == NOT_SEEN => {
                self.task.not_there.extend(named);
                return false;
            }
            (Kind::Done { .. }, _) => self.task.not_there.clear(),
            _ => {}
        }
        let (Some(was), Some(to)) = (st.point, o.notes.pressed) else { return false };
        st.acts[0] = a.clone().moved_to(to);
        st.point = Some(to);
        (was.0 - to.0).abs().max((was.1 - to.1).abs()) > SAME_PLACE
    }

    /// How many times this task has pressed where this step did, itself included, if more than one answer did so.
    fn pressed_here(&self, step: usize) -> usize {
        let Some(st) = self.task.steps.iter().find(|s| s.id == step) else { return 0 };
        let kind = |s: &Step| s.text.split('(').next().map(String::from);
        let there: Vec<&Step> = self.task.steps.iter().filter(|s| {
            let never = ["skipped", "stopped", "failed", "not done"].iter().any(|r| s.result.starts_with(r));
            !never && kind(s) == kind(st) && matches!(kind(s).as_deref(), Some("click" | "double_click" | "right_click")) && s.point.zip(st.point).is_some_and(|(p, q)| close_by(p, q))
        }).collect();
        if there.iter().any(|s| s.flight != st.flight) { there.len() } else { 0 }
    }

    /// Steps of an answer that are not done because of the one before them.
    fn leave_out(&mut self, flight: u64, rest: VecDeque<Queued>, (why, said): Left) {
        self.counter += 1;
        let id = self.counter as usize;
        let list = |f: fn(&Action) -> String, by: &str| rest.iter().map(|q| f(&q.action)).collect::<Vec<_>>().join(by);
        let private = rest.iter().any(|q| q.action.private());
        self.fates.extend(rest.iter().map(|q| (flight, q.call.clone(), q.action.name().to_string(), why.to_string())));
        self.log.ev("left_out", json!({"id": flight, "steps": rest.len(), "user": why != FAILED_BEFORE.0, "why": said}));
        say!("→ {}（未执行，{}）", list(Action::label, "、"), said);
        let text = list(Action::describe, THEN);
        self.task.steps.push(Step { flight, private, acts: rest.into_iter().map(|q| q.action).collect(), ..Step::plain(id, &text, "", why) });
    }

    fn after_step(&mut self, why: &'static str) {
        // record-only on the real screen: nothing happened, so looking again only makes sense after new words
        if self.practice {
            self.task.silence_looks = SILENCE_LOOKS;
            self.task.resting = true;
            return;
        }
        self.ask(why);
    }

    /// Cancel everything that was decided so far, keep the task.
    fn interrupt(&mut self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
        self.drop_flights(|_| true);
        (self.dirty, self.look, self.held, self.put_off) = (false, None, None, None);
        if let Some(id) = self.marking.take().and_then(|m| m.open) {
            self.ink.post(Cmd::Discard { id });
        }
        // the executor reports back within milliseconds if something was running; the next question is asked then
        if let Some(a) = self.acting.take_if(|a| a.running.is_none()).filter(|a| !a.queue.is_empty()) {
            self.leave_out(a.flight, a.queue, SPOKE);
        }
    }

    fn drop_work(&mut self) {
        self.interrupt();
        self.acting = None;
        self.take_question();
        self.paused = None;
        self.before_click = None;
    }

    /// End the current task. It is kept, for the user may want to go on with it.
    fn stop_task(&mut self, why: &str) {
        self.drop_work();
        (self.name, self.sharp, self.closer, self.filmed) = (None, 0, None, None);
        let by_user = matches!(why, HOTKEY_STOP | PRESSED_STOP);
        if by_user {
            // not even a look whether the texts on the screen are still needed
            (self.stopped, self.tidy.0) = (true, 0);
        }
        let id = self.next_id();
        let new = Task::new(id, self.whole());
        let task = std::mem::replace(&mut self.task, new);
        self.was_done = match why {
            WAS_OVER => task.finished,
            NOT_FOR_US => self.was_done,
            _ => None,
        };
        if task.engaged || !task.steps.is_empty() {
            self.log.ev("task_end", json!({"why": why, "steps": task.steps.len()}));
            self.remember(task, by_user);
        }
    }

    /// Keep what the task was about, and how far it got.
    fn remember(&mut self, mut task: Task, stopped: bool) {
        task.forget_talk();
        if task.heard.trim().is_empty() {
            return;
        }
        for s in task.steps.iter_mut().filter(|s| s.result == STARTED) {
            s.result = "stopped by the user; it may or may not have taken effect".into();
        }
        (task.back, task.waiting) = (vec![], None);
        let ending = if task.finished.is_some() { FINISHED } else if stopped { STOPPED } else { "It was not finished." };
        self.put_on_record(&task, (task.heard.len(), task.steps.len()), ending);
        self.kept.known();
        self.past.push_back(Past { at: Instant::now(), task, ending });
        if self.past.len() > EARLIER {
            self.past.pop_front();
        }
    }

    // ---- confirmation and takeover ----

    fn marks_there(&self) -> Vec<String> {
        self.ink.watch.seen().marks.into_iter().map(|m| m.id).filter(|id| id != QUESTION).collect()
    }

    /// The rest of the answer that asks for a yes: what is to be done then.
    fn is_ready(&mut self, flight: u64, then: Vec<Action>) {
        if let Some(c) = self.confirm.as_mut().filter(|c| c.flight == flight && !then.is_empty()) {
            self.log.ev("ready_for_a_yes", json!({"id": flight, "steps": then.len(), "counts": c.asked.is_some()}));
            c.then = then;
        }
    }

    fn start_confirm(&mut self, id: u64, call: String, what: String, asked: Option<(guessing::Asked, Vec<String>)>) {
        self.interrupt();
        self.counter += 1;
        let step = self.counter as usize;
        let (say, or) = self.how_to_answer();
        say!("需要确认：{what}\n  {say}“确认”{or}或按 {} 执行，{say}“不要”{or}取消", keys::pretty(&self.cfg.hotkeys.confirm));
        self.log.ev("confirm_asked", json!({"what": self.log.private(&what)}));
        self.task.steps.push(Step { flight: id, call, private: true, ..Step::plain(step, &format!("ask_confirm({what:?})"), "", "waiting for the user") });
        self.confirm = Some(Confirm { what: what.clone(), step, since: Instant::now(), heard: self.task.heard.len(), flight: id, asked, then: vec![] });
        self.task.utterance.clear();
        self.task.phrase_checked = true;
        // beside the ball there are buttons for it
        if let Some(f) = self.store.latest().filter(|_| !ui::has_front()) {
            let scale = self.view.scale(f.display);
            let (x, y, look) = (f.x as f32, f.y as f32, Look::default());
            let text = format!("需要确认：{what}\n{say}“确认”执行，{say}“不要”取消");
            let place = Place { bounds: [x, y, x + f.w as f32, y + f.h as f32], scale };
            let shape = Shape::Text(self.free_place(&f, &look, scale));
            self.ink.post(Cmd::Put { id: QUESTION.into(), shape, text, more: false, look, stay: Stay::Keep, answer: true, with: None, place });
        }
        if self.opts.execute {
            let _ = unsafe { windows::Win32::System::Diagnostics::Debug::MessageBeep(windows::Win32::UI::WindowsAndMessaging::MB_ICONASTERISK) };
        }
    }

    /// The question is answered or dropped, so it goes from the screen too.
    fn take_question(&mut self) -> Option<Confirm> {
        let c = self.confirm.take()?;
        self.ink.run(Cmd::Discard { id: QUESTION.into() });
        Some(c)
    }

    fn answer(&mut self, yes: bool, words: &str) {
        let Some(c) = self.take_question() else { return };
        // nothing but the yes has come since, and what is marked on the screen is what was marked there then
        let only_yes = self.task.heard.get(c.heard..).is_some_and(|n| !n.contains(char::is_alphanumeric) || phrases::is_confirm(n));
        let then = c.then;
        let ready = c.asked.filter(|r| yes && only_yes && !then.is_empty() && r.0.task == self.task.id && r.1 == self.marks_there());
        if let Some(s) = self.task.steps.iter_mut().find(|s| s.id == c.step) {
            s.result = if ready.is_some() { BEGUN } else { words }.into();
        }
        self.log.ev("confirm_answer", json!({"yes": yes, "ms": c.since.elapsed().as_millis() as u64}));
        say!("{}", if yes { "已确认" } else { "已取消" });
        self.task.touched = Instant::now();
        if let Some((mut a, _)) = ready {
            // the question itself was one more mark that came and went
            (a.heard, a.steps, a.basis.marks) = (self.task.heard.len(), self.task.steps.len(), self.ink.watch.rev());
            self.as_an_answer(AGREED, &a, then);
        } else if yes {
            self.ask(AGREED);
        }
    }

    /// Somebody has said something while the question is on the screen, and has fallen silent. Only a clear yes is an answer to it: all else is for the
    /// model to understand, and until then nothing is done. False: that is not settled yet.
    fn answers_it(&mut self, quiet: Duration) -> bool {
        // "确认" may still become "确认一下再发", and what is done now cannot be taken back
        let all = !self.word_by_word() || self.written;
        if phrases::is_confirm(&self.task.utterance) {
            if all {
                self.task.phrase_checked = true;
                self.answer(true, CONFIRMED);
            }
            return all;
        }
        // whoever begins with 嗯 may be about to say yes
        if !all || quiet < NO_YES || !self.task.utterance.contains(char::is_alphanumeric) {
            return false;
        }
        self.task.phrase_checked = true;
        self.answer(false, SOMETHING_ELSE);
        self.ask("speech");
        true
    }

    fn on_guard(&mut self, g: GuardEv) {
        match g {
            GuardEv::Toggle if self.quiet => self.on_guard(GuardEv::Session(true)),
            GuardEv::Toggle => match self.session {
                Some(_) => {
                    self.off = true;
                    self.close_session(HOTKEY)
                }
                None if self.reopen.take().is_some() => {
                    self.off = true;
                    self.stop_task(HOTKEY);
                    say!("○ 停止重连");
                }
                None => self.open_session(),
            },
            GuardEv::Miss { missing, extra } => {
                self.log.ev("hotkey_miss", json!({"missing": keys::modifier_names(missing), "extra": keys::modifier_names(extra)}));
                let n = keys::modifier_names(if missing != 0 { missing } else { extra });
                let what = if missing != 0 { "未按下" } else { "多余" };
                say!("快捷键不完整：{n} {what}，应为 {}", keys::pretty(&self.cfg.hotkeys.toggle));
            }
            GuardEv::Talk(down) => self.on_talk(down),
            GuardEv::NoTalk => self.on_no_talk(),
            GuardEv::Confirm => self.answer(true, CONFIRMED),
            GuardEv::Refuse => {
                self.answer(false, "the user refused");
                self.task.ends();
            }
            GuardEv::Session(true) => {
                // what was typed goes on
                if std::mem::take(&mut self.quiet) {
                    self.session = None;
                }
                self.task.whole = self.whole();
                if self.session.is_none() {
                    self.reopen = None;
                    self.open_session();
                }
            }
            GuardEv::Session(false) => {
                self.off = true;
                if self.reopen.take().is_some() {
                    self.stop_task(HOTKEY);
                }
                self.close_session(HOTKEY);
            }
            // whoever types needs the keyboard for that, so the work waits
            GuardEv::Front(Press::Ball) => self.takes_over(None),
            GuardEv::Front(Press::Mic) => self.open_by_hand(),
            GuardEv::Front(_) => {}
            GuardEv::Again => self.try_again(),
            GuardEv::Stop => {
                self.talks.clear();
                self.stop_task(HOTKEY_STOP);
                self.ink.post(Cmd::Erase { which: annotate::Which::All });
                self.deaf_until = Instant::now() + DEAF;
                say!("■ 已停止");
            }
            GuardEv::Halt => {
                self.talks.clear();
                self.stop_task(PRESSED_STOP);
                // the end of a sentence that was still on its way does not start anything again
                self.deaf_until = Instant::now() + DEAF;
                say!("■ 已停止");
            }
            GuardEv::Takeover(touch, at) => self.takes_over(Some((touch, at))),
            GuardEv::Close(id) => self.on_close(id),
        }
    }

    /// The user does something themselves. `did`: what; None if they want to write to us, which needs the keyboard as well.
    fn takes_over(&mut self, did: Option<Touched>) {
        let touch = did.map_or(Touch::Key, |d| d.0);
        self.touch = Instant::now();
        let going = !self.task.steps.is_empty() && self.task.finished.is_none() && !self.task.resting;
        // before the first step there is nothing to stop: the user may click where the command is meant to go
        let busy = self.acting.is_some() && self.marking.is_none() || going;
        if busy && self.paused.is_none() && self.confirm.is_none() {
            // the executor stops; drawing and writing may go on, as they are in nobody's way
            self.generation.fetch_add(1, Ordering::Relaxed);
            self.acting.take_if(|a| a.running.is_none() && self.marking.is_none());
            self.drop_flights(|f| f.used);
            self.dirty = false;
            self.paused = Some((Instant::now(), self.task.heard.len()));
            self.task.taken += 1;
            self.counter += 1;
            let id = self.counter as usize;
            let what = if did.is_some() { "the user took over mouse and keyboard" } else { "the user opened the box to write to you" };
            self.task.steps.push(Step { theirs: Some(vec![]), ..Step::plain(id, what, "", "the screen may be different now") });
            self.log.ev("takeover", json!({"what": format!("{touch:?}"), "at": did.and_then(|d| d.1)}));
            let how = if matches!(self.hearing, Hearing::Held(_)) { format!("{}继续", self.how_to_talk()) } else { "说话继续".into() };
            let alone = self.pause().map_or(String::new(), |p| format!("停手 {} 秒后接着做，或", p.as_secs_f64()));
            say!("‖ 已暂停（{touch}），{alone}{how}");
        }
        if self.paused.is_some() && let Some(d) = did && let Some(s) = self.task.steps.iter_mut().rfind(|s| s.theirs.is_some()) {
            s.also(d);
        }
        self.on_user_touch(touch);
    }

    /// The model wants to see earlier screens again.
    fn look_back(&mut self, flight: u64, call: String, pages: Vec<i32>) {
        self.counter += 1;
        let id = self.counter as usize;
        let text = Action::LookBack { pages: pages.clone() }.describe();
        let talk = self.flights.get(&flight).filter(|f| f.abort.is_none());
        let shown = |p: &i32| self.task.back.iter().any(|b| b.0 == *p) || talk.is_some_and(|f| f.known.back.contains(p));
        let found: Vec<_> = pages.iter().filter_map(|&p| Some((p, self.pages.get(p)?))).take(BACK_MOST).collect();
        let missing: Vec<_> = pages.iter().filter(|p| !found.iter().any(|f| f.0 == **p)).map(|p| p.to_string()).collect();
        let mut result = match () {
            _ if found.is_empty() => "failed: there is no such earlier screen".to_string(),
            _ if found.iter().all(|f| shown(&f.0)) => "it is shown already".into(),
            _ if talk.is_some() => "done, shown together with the next screenshot".into(),
            _ => format!("done, shown together with the next {BACK_FOR} screenshots"),
        };
        if !found.is_empty() && !missing.is_empty() {
            result += &format!("; not shown: {}", missing.join(", "));
        }
        self.log.ev("look_back", json!({"pages": pages, "found": found.len()}));
        say!("→ 查看之前的画面（{} 张）", found.len());
        self.task.steps.push(Step { flight, call, mark: true, ..Step::plain(id, &text, "", &result) });
        if !found.is_empty() {
            (self.task.back, self.task.back_for) = (found, BACK_FOR);
        }
        self.task.touched = Instant::now();
        self.ask("looked back");
    }

    /// The model wants to read something it cannot make out.
    fn look_closer(&mut self, flight: u64, call: String, part: Option<[i32; 4]>) {
        self.counter += 1;
        let (id, a) = (self.counter as usize, Action::LookCloser { part });
        let sharp = self.flights.get(&flight).is_some_and(|f| f.known.sharp);
        let result = match () {
            _ if self.vision.case.parts => "done, that part comes enlarged with the next screenshot",
            _ if sharp => "the last screenshot was sharp already, there is no sharper one",
            _ => "done, the next screenshot is sharp",
        };
        self.log.ev("look_closer", json!({"id": flight, "sharp_already": sharp, "part": part}));
        say!("→ {}", a.label());
        self.task.steps.push(Step { flight, call, mark: true, ..Step::plain(id, &a.describe(), "", result) });
        match part {
            Some(p) if self.vision.case.parts => self.closer = Some((flight, p)),
            // the answer that has seen a sharp one is still to be counted
            _ => self.sharp = 1 + self.cfg.stays_large(),
        }
        (self.task.engaged, self.task.touched) = (true, Instant::now());
    }

    // ---- displays ----

    fn switch_display(&mut self, flight: u64, call: String, screen: i32) {
        self.counter += 1;
        let id = self.counter as usize;
        let i = (screen - 1).max(0) as usize;
        let text = format!("switch_display({screen})");
        if screen < 1 || !self.view.switch(i) {
            self.task.steps.push(Step { flight, call, ..Step::plain(id, &text, "", &format!("failed: there is no screen {screen}")) });
            return self.ask("no such screen");
        }
        self.task.resting = false;
        self.task.steps.push(Step { flight, call, ..Step::plain(id, &text, "", "done, the screenshot shows it now") });
        self.log.ev("display_wanted", json!({"screen": screen}));
        if self.display == i {
            return self.ask("switched");
        }
        self.switching = Some(i);
        if let Some(s) = &self.opts.sim {
            s.refresh();
        }
    }

    /// The newest picture shows another display than before.
    fn on_display(&mut self, to: usize) {
        let from = std::mem::replace(&mut self.display, to);
        let chosen = self.switching.take() == Some(to);
        let name = displays::name_zh(&self.view.displays(), to);
        self.log.ev("display", json!({"from": from + 1, "to": to + 1, "by": if chosen { "model" } else { "front window" }}));
        say!("↔ {name}{}", if chosen { "" } else { "（跟随前台窗口）" });
        // what was decided on a picture of the other display no longer fits
        self.drop_flights(|f| f.basis.frame.display != to);
        if self.acting.as_ref().is_some_and(|a| a.running.is_none()) {
            self.interrupt();
        }
        if !chosen && !self.task.steps.is_empty() {
            self.counter += 1;
            let id = self.counter as usize;
            self.task.steps.push(Step::plain(id, &format!("the view moved to screen {}", to + 1), "", "the window in front is there"));
        }
        let going = self.task.engaged && self.task.finished.is_none() && !self.task.resting;
        if self.acting.is_none() && (going || chosen) {
            self.ask("display");
        }
    }

    // ---- time ----

    fn on_capture(&mut self, n: capture::News) {
        match n {
            capture::News::Slow => self.log.ev("capture", json!({"way": "gdi"})),
            capture::News::Nothing(why) => {
                self.log.ev("capture", json!({"way": null, "why": why}));
                ui::note(ui::t("截不到屏幕，暂时没法操作", "The screen can’t be captured, so nothing can be done"));
            }
        }
    }

    /// It has turned out whether the fast tier can be had. The settings show it.
    fn on_fast(&mut self, why: Option<fast::Why>, said: &str) {
        let (plan, p, said) = (self.vision.auth.plan().is_some(), &self.cfg.provider, self.vision.auth.redact(said));
        self.log.ev("fast", json!({"off": why, "said": said}));
        match why {
            Some(fast::Why::Refused) => say!("{}拒绝了“快速”，改用普通速度：{said}", if plan { " ChatGPT 订阅" } else { " OpenAI " }),
            Some(fast::Why::Slower) => say!("要的是“快速”，OpenAI 现在给的是普通速度"),
            Some(fast::Why::Missing) | None => {}
        }
        let before = fast::kept(plan, &p.url, &p.model);
        match fast::keep(plan, &p.url, &p.model, why) {
            Ok(()) if before != why => settings_window::refresh(),
            Ok(()) => {}
            Err(e) => say!("{e:#}"),
        }
    }

    fn on_tick(&mut self) {
        let now = Instant::now();
        self.show(now);
        if let Some((why, said)) = self.vision.fast().news() {
            self.on_fast(why, &said);
        }
        for n in self.session.as_ref().and_then(|s| s._screen.as_ref()).map(|c| c.news()).unwrap_or_default() {
            self.on_capture(n);
        }
        self.work_in();
        self.guess_ahead();
        if let Some(d) = self.store.latest().map(|f| f.display).filter(|&d| d != self.display) {
            self.on_display(d);
        }
        if let Some((_, at)) = self.opts.touch.pop_front_if(|(t, _)| self.log.since_audio().is_some_and(|a| a > *t)) {
            self.on_guard(GuardEv::Takeover(Touch::Button, at));
            if let (Some((x, y)), Some(s)) = (at, &self.opts.sim) {
                s.apply(&Action::Click { x, y });
            }
        }
        let since = now - self.task.last_heard;
        // whoever is speaking has not paused, although the words are not here yet
        let quiet = if self.speaking() { Duration::ZERO } else { since };
        if self.confirm.is_some() && !self.task.phrase_checked && quiet >= PHRASE_SETTLED && self.answers_it(quiet) {
            return;
        }
        self.alone(now);
        self.closes_by_itself(now);
        if self.held.is_some_and(|(t, _)| now > t + TAIL_WAIT) && let Some((_, why)) = self.held {
            self.ask(why);
        }
        if let Some(why) = self.put_off.filter(|_| self.picture().is_some()) {
            self.ask(why);
        }
        self.look_again(now);
        self.hands_off(quiet);
        let patience = if self.cfg.model.max_parallel == 1 { ROW_WAIT_ALONE } else { ROW_WAIT };
        if self.acting.as_ref().is_some_and(|a| a.idle.is_some_and(|t| t.elapsed() > ROW_WAIT) && (a.agreed && !a.queue.is_empty() || self.flights.get(&a.flight).is_none_or(|f| f.alive.elapsed() > patience))) {
            // what cannot be taken back waits for the answer about newer words, and for nothing else
            if self.acting.as_ref().is_some_and(|a| !a.queue.is_empty()) { self.go_on_in_the_row() } else { self.row_over() }
        }
        if let Some((_, f)) = self.task.waiting.clone().filter(|_| self.paused.is_none() && now >= self.task.peeked + PEEK) {
            self.task.peeked = now;
            let still = STILL * (1 << self.task.stills.min(8));
            if still <= STILL_MOST && self.store.came_to_rest(&f, still, now) {
                (self.task.stills, self.task.still) = (self.task.stills + 1, true);
                self.log.ev("still", json!({"ms": still.as_millis() as u64}));
                self.screen_ready();
            }
        }
        if let Some((looked, f)) = &self.task.waiting {
            // counted from when the looks one after another were over
            let pause = self.task.look_in.map_or(WAIT_NET * (1 << self.task.screen_waits.saturating_sub(WAIT_LOOKS + 1).min(4)), |t| t.max(self.task.waiting_since.elapsed() / LOOKS_APART));
            // whoever watches something that moves all the time wants to see just that
            let changed = || self.store.latest().is_some_and(|l| if self.task.look_in.is_some() { !self.store.same(f, &l) } else { self.store.differs(f, &l, now) });
            // even if nothing changes at all it is for the model to say how long that is worth waiting for
            if looked.elapsed() > Duration::from_secs(self.cfg.session.wait_screen_s) || looked.elapsed() > pause && changed() {
                self.screen_ready();
            }
        }
        if self.task.again.is_some_and(|t| now >= t) && self.paused.is_none() && self.flights.is_empty() && self.acting.is_none() {
            self.ask("retry");
        }
        if self.reopen.is_some_and(|t| now >= t) {
            self.reopen = None;
            self.open_session();
        }
        let waiting = self.task.waiting.is_some();
        // one with a name waits longer for the next word
        let clear = match self.cfg.live.task_quiet_s {
            // it was agreed that it goes on, or the model has said that it is the user's turn: neither ends because nobody says anything
            _ if self.open() && (self.task.lasting || self.name.is_some() && self.task.resting) => u64::MAX,
            _ if self.name.is_none() || !self.open() => self.cfg.session.task_clear_s,
            0 => u64::MAX,
            s => s,
        };
        let talked_enough = self.by_task() && self.begun() && self.task.talked != SHUT && self.talked_enough() && quiet > DONE_CLEAR;
        // so long nothing has been going on since the end. Marks may keep the task even then, but what is said is no part of it any more
        let since = self.task.finished.map_or(Duration::ZERO, |t| t.elapsed().min(quiet));
        if self.stands_by() && since.min(self.touch.elapsed()) > self.standby() {
            self.task.vain.0 = IN_VAIN;
        }
        let gone = !self.stands_by() && since > DONE_CLEAR;
        let calm = self.acting.is_none() && self.flights.is_empty() && self.look.is_none() && self.held.is_none() && self.put_off.is_none() && !self.listening();
        let free = calm && self.confirm.is_none();
        // a good moment to let the old pictures go
        let long = |h: &Head| ((self.room(h) as f64 * REST_SHARE) as u64).max(h.base + (self.cfg.provider.keep_tokens as f64 * ROOM_SHARE / 2.0) as u64);
        if free && quiet > REST_FOR && self.task.touched.elapsed() > REST_FOR && self.head.as_ref().is_some_and(|h| h.tokens > long(h)) {
            self.begin_anew("at rest");
        }
        // the account may have got the fast tier meanwhile. The next question finds that out; it goes on from nothing, so that a refusal costs nothing
        if free && (self.task.begun.is_none() || self.task.finished.is_some()) {
            if self.vision.fast().due() {
                self.begin_anew("fast is tried again");
                self.vision.try_fast_again();
            } else if self.vision.fast().list_due() {
                self.vision.list_again();
            }
        }
        if self.confirm.is_some() {
            // the question stays until it is answered; only talk that has nothing to do with it goes
            if quiet > CHATTER_CLEAR && self.task.heard.len() > self.task.meant {
                self.forget_talk();
            }
        } else if gone && free {
            self.end_task(WAS_OVER);
        } else if !self.task.engaged && !self.task.heard.is_empty() && quiet > CHATTER_CLEAR && free {
            // nothing has come of it several times, so it was not meant for us
            self.stop_task(NOT_FOR_US);
        } else if self.task.engaged && free && !waiting && self.task.again.is_none() && self.reopen.is_none() && (talked_enough || self.task.finished.is_none() && self.task.touched.elapsed() > Duration::from_secs(clear)) {
            self.end_task(if talked_enough { "听到的话与任务无关" } else { "长时间无活动" });
        }

        if free && self.session.is_some() && (self.task.heard.is_empty() || self.task.finished.is_some())
            && let Some(words) = self.opts.say.pop_front()
        {
            self.on_typed(crate::console_input::Typed::Line(words));
            if self.opts.say.is_empty() {
                self.wav_ended = Some(now);
            }
        }
        if self.untidy() && free && quiet > CHATTER_CLEAR && self.tidy.1.elapsed() > TIDY_AFTER[self.tidy.0 - 1] {
            self.tidy = (self.tidy.0 - 1, now);
            if self.task.heard.len() > self.task.meant && !self.open() {
                self.forget_talk();
            }
            self.ask(TIDY);
        }
        let looks = self.task.silence_looks;
        // it was known that these were all the words when they were asked about
        let asked = self.flights.values().any(|f| !f.used && f.known.heard == self.task.heard.len());
        if !self.all_there() && !asked && !self.speaks_on() && looks < SILENCE_LOOKS && quiet >= self.pause_after_words() {
            self.task.silence_looks += 1;
            // among people who talk to each other nothing has been decided about these words yet, and this look is what they were left for
            if self.among_others() && self.task.for_us {
                self.take_up_again();
            }
            let idle = (self.acting.is_none() || self.may_ask_between("silence")) && self.confirm.is_none() && !self.settled();
            // the second look is for a request that sounded unfinished
            let wanted = self.task.for_us || self.open() && (looks == 0 || self.task.unseen.is_some());
            if idle && wanted && self.task.trouble <= 4 {
                self.task.engaged = true;
                self.ask("silence");
            }
        }
        self.ask_meanwhile();
        // the window in front changed while the model is still thinking about the old picture: ask again with a new one
        let front = self.foreground();
        if self.acting.is_none() && self.flights.values().any(|f| !f.got && f.basis.foreground != front) {
            self.log.ev("picture_outdated", json!({}));
            let looks = self.flights.values().find(|f| f.looks()).map(|f| f.why);
            self.drop_for(overtaken::WINDOW, |_| true);
            if let Some(why) = looks {
                self.look = Some((now, why));
                return;
            }
            let (store, tx, task) = (self.store.clone(), self.tx.clone(), self.task.id);
            let q = Duration::from_millis(self.cfg.screen.quiet_ms);
            // the window of a program that is just starting is there before anything is painted in it
            let first = if self.task.steps.iter().any(|s| s.behind.is_some()) { q.max(Duration::from_millis(self.cfg.screen.first_change_ms)) } else { q };
            std::thread::spawn(move || {
                store.settle(Instant::now() - q, Settle { first, quiet: q, max: q * 6 }, || false);
                let _ = tx.send(Ev::ScreenWaited(task));
            });
        }
        // a request without any output for too long gets a twin; whichever answers first counts
        if self.let_hang(self.patience()) && self.acting.is_none() {
            self.unheard += 1;
            self.ask("hedge");
        }
        self.ask_afresh(now);
        if !self.stands_still() {
            self.stood = None;
        } else if now.duration_since(*self.stood.get_or_insert(now)) > STALLED {
            self.stood = None;
            self.nudge("nobody at work");
        }

        if self.session.as_ref().is_some_and(|s| s.up) {
            // a line that was lost or is too old is made anew before it is needed
            if let Some(l) = self.line().filter(|l| l.number().is_none()) {
                l.open();
            }
            // without a key nobody says beforehand that somebody is about to speak
            if let Some(g) = self.guesser.as_ref().filter(|_| !self.whole()) {
                g.open();
            }
            if let Some(why) = self.vision.auth.plan().and_then(|p| p.stopped()) {
                // never on to an API key by itself: that would cost money the user has not agreed to
                self.close_session(&why);
                if let Some(x) = Trouble::of(&why, self.cfg.provider.api) {
                    self.trouble(x);
                }
            } else if self.ledger.exhausted() {
                self.close_session("达到费用上限");
                self.trouble(Trouble::Budget);
            } else if calm && !waiting && self.cfg.session.away_s > 0 && !matches!(self.hearing, Hearing::Open(Ears::Writer(_))) && self.away() > Duration::from_secs(self.cfg.session.away_s) {
                // GPT Live costs money also while nobody speaks. Silence alone says nothing: the user may be reading or working.
                // Where a key is held nobody was listening anyway
                self.off |= !matches!(self.hearing, Hearing::Held(_));
                self.close_session("长时间无活动");
            }
        }
        self.show_bar();
    }
}

#[cfg(test)]
#[path = "agent_tests.rs"]
mod tests;
