//! Answers that nobody waits for any more. One that comes over the open connection cannot be called off: it is given to its end, and the
//! conversation may go on from it.
use super::*;
use std::sync::atomic::AtomicU8;

/// Why an answer is given up: it was only a look at our own marks.
const CHECK: &str = "check";
/// Another window has come to the front since.
pub(super) const WINDOW: &str = "window";
/// The user has said something else.
pub(super) const WORDS: &str = "words";

/// An answer nobody waits for any more, and that is still being given.
pub(super) struct Tail {
    pub(super) known: Known,
    /// Something had come of it by then.
    won: bool,
}

#[derive(Default)]
pub(super) struct Progress(AtomicU8);

const RETURNING: u8 = 1;
const ENDED: u8 = 2;

impl Progress {
    /// Observe terminal events before they can wait in the agent's queue.
    pub(super) fn note(&self, event: &ModelEv) {
        let progress = match event {
            ModelEv::End { .. } | ModelEv::Failed(_) => ENDED,
            ModelEv::Coming => return, // also emitted as a heartbeat while local work is pending
            _ => RETURNING,
        };
        self.0.fetch_max(progress, Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub(super) struct Response {
    progress: Arc<Progress>,
    worker: tokio::task::AbortHandle,
}

impl Response {
    pub(super) fn new(progress: Arc<Progress>, worker: tokio::task::AbortHandle) -> Self {
        Self { progress, worker }
    }
}

struct Look {
    at: Instant,
    display: usize,
    front: u64,
    task: u64,
}

impl Look {
    fn new(basis: &Basis, task: u64) -> Self {
        Self { at: basis.frame.at, display: basis.frame.display, front: basis.foreground, task }
    }
}

pub(super) struct Gone {
    why: &'static str,
    look: Look,
    response: Option<Response>,
}

impl Agent {
    pub(super) fn note_held_back_looks(&self, step: usize, acting: &Acting) {
        let basis = Look::new(&acting.basis, acting.task);
        let mut candidates = Vec::new();
        let (mut waiting_count, mut returning_count, mut unknown_count) = (0, 0, 0);
        let mut consider = |id, look: &Look, response: Option<&Response>, waiting| {
            if id == acting.flight || look.display != basis.display || look.task != basis.task || look.at <= basis.at {
                return;
            }
            let (bucket, state) = match response {
                Some(r) => match r.progress.0.load(Ordering::Relaxed) {
                    ENDED => return,
                    _ if r.worker.is_finished() => return,
                    _ if waiting => (&mut waiting_count, "waiting"),
                    RETURNING => (&mut returning_count, "given_up_returning"),
                    _ => (&mut unknown_count, "unknown"),
                },
                None => (&mut unknown_count, "unknown"),
            };
            *bucket += 1;
            let known_window = |w| w != 0 && w != ANY_WINDOW;
            let same_window = (known_window(basis.front) && known_window(look.front)).then_some(basis.front == look.front);
            candidates.push(json!({"id": id, "state": state, "frame_ms": (look.at - basis.at).as_millis() as u64, "same_window": same_window}));
        };
        for (&id, f) in &self.flights {
            if !f.quick && !f.accepted_done {
                consider(id, &Look::new(&f.basis, f.known.task), f.response.as_ref(), true);
            }
        }
        for (&id, g) in &self.gone {
            consider(id, &g.look, g.response.as_ref(), false);
        }
        self.log.ev("held_back_looks", json!({"step": step, "id": acting.flight, "screen": basis.display + 1,
            "match": "later_capture_same_display_and_task", "waiting": waiting_count, "given_up_returning": returning_count,
            "unknown": unknown_count, "candidates": candidates}));
    }

    /// Every answer takes the place of the one before, so the conversation can only go on from the last one, whatever came of it.
    pub(super) fn one_lane(&self) -> bool {
        self.vision.line.as_ref().is_some_and(|l| l.one_lane())
    }

    /// There is only one lane, and somebody is still being answered on it.
    pub(super) fn lane_taken(&self) -> bool {
        self.one_lane() && (!self.tails.is_empty() || self.flights.values().any(|f| !f.quick && f.abort.is_none()))
    }

    /// Nobody waits for this answer any more, but the conversation may go on from it. `why`: for the log.
    pub(super) fn see_out(&mut self, id: u64, f: &Flight, why: &'static str) {
        // nothing has come of it, and the next one is to be the only one that is paid for
        if let Some(c) = f.cancel.as_ref().filter(|_| !f.won) {
            c.abort();
            self.log.ev("called_off", json!({"id": id, "for": why, "ms": f.t0.elapsed().as_millis() as u64}));
            return;
        }
        if f.abort.is_some() || f.quick {
            return;
        }
        self.gone.insert(id, Gone { why, look: Look::new(&f.basis, f.known.task), response: f.response.clone() });
        if f.won || self.one_lane() {
            self.tails.insert(id, Tail { known: f.known.clone(), won: f.won });
        }
    }

    /// The answers that are waited for can still be given up: nothing has come of any of them yet.
    fn nothing_yet(&self) -> bool {
        let mut open = self.flights.values().filter(|f| !f.quick).peekable();
        open.peek().is_some() && open.all(|f| !(f.got || f.used || f.won || f.ahead.is_some() || f.unsure.is_some()))
    }

    /// A look at our own marks is nothing the user is waiting for. The next question brings the marks along, so it takes the place of the look.
    /// Where several questions are asked at a time nobody has to wait for it.
    pub(super) fn can_wait(&self, why: &str) -> bool {
        self.cfg.model.max_parallel == 1 && matches!(why, REVIEW | TIDY)
    }

    /// Something is to be asked while the answer to another question is still on its way. True: that one was only about our marks, and it was
    /// given up.
    pub(super) fn give_way(&mut self, why: &'static str) -> bool {
        let only_looks = self.nothing_yet() && self.flights.values().all(|f| f.quick || self.can_wait(f.why));
        if !only_looks || self.acting.is_some() || after_marks(why) || self.picture().is_none() {
            return false;
        }
        if self.flights.values().any(|f| f.why == TIDY) {
            // nobody has looked, so there is one look more left
            self.tidy.0 = (self.tidy.0 + 1).min(TIDY_AFTER.len());
        }
        self.drop_for(CHECK, |f| !f.quick);
        true
    }

    /// Something of such an answer.
    pub(super) fn too_late(&mut self, id: u64, e: ModelEv) {
        match e {
            ModelEv::End { ms, usage, usd, tier, calls, tokens, place } => {
                if let Some(Gone { why, .. }) = self.gone.remove(&id) {
                    let names: Vec<_> = calls.iter().map(|c| c.1.as_str()).collect();
                    self.log.ev("given_up_over", json!({"id": id, "for": why, "ms": ms, "usage": usage, "usd": usd, "tier": tier, "calls": names}));
                }
                // the conversation can go on from it
                if let Some(t) = self.tails.remove(&id) {
                    self.adopt(id, t.known, place, calls, tokens);
                    if let Some(h) = self.head.as_mut().filter(|h| h.flight == id) {
                        h.void = !t.won;
                    }
                }
            }
            ModelEv::Failed(error) => {
                if let Some(Gone { why, .. }) = self.gone.remove(&id) {
                    self.log.ev("given_up_over", json!({"id": id, "for": why, "error": error}));
                }
                // with it goes the picture it was about, which is large
                if self.tails.remove(&id).is_some() && self.one_lane() {
                    // the answer before it is gone as well
                    self.line_failed();
                }
            }
            _ => {}
        }
    }
}
