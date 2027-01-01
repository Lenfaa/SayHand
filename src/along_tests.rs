//! Guessing without a key: a model listens all the time, and says of every few letters whom they are for.
use super::*;
use crate::agent::guessing::{GuessEv, Guesser};

const OPEN: &str = "now: open 记事本";

fn along(name: &str) -> Rig {
    let mut r = rig(name);
    (r.a.cfg.model.max_parallel, r.a.cfg.model.ultra) = (1, true);
    r.a.cfg.provider.url = "http://127.0.0.1:9/".into();
    r.a.guesser = Guesser::new(&r.a.cfg, &r.a.vision, &r.a.log);
    assert!(r.a.guesser.is_some());
    r
}

impl Rig {
    fn newest_guess(&self) -> Option<u64> {
        self.a.guesser.as_ref().unwrap().newest()
    }
    fn guess(&mut self, id: u64, line: &str) {
        self.a.on_guess(id, GuessEv::Line(line.into()));
    }
    /// The user has fallen silent, and the microphone knows it.
    fn hush(&mut self) {
        self.a.guess_hears(0.3);
        self.a.guess_hears(0.0);
        std::thread::sleep(Duration::from_millis(10));
    }
    /// The same a while later. The question in the pause is not what this is about.
    fn hushed(&mut self) {
        std::thread::sleep(Duration::from_millis(320));
        self.a.on_tick();
    }
}

#[tokio::test]
async fn it_begins_before_the_sentence_is_over() {
    let mut r = along("along-now");
    r.begins("帮我打开");
    let id = r.newest_guess().expect("it is asked as soon as it is known that this is for us");
    r.begins("记事本");
    let second = r.newest_guess().unwrap();
    assert!(second > id);
    r.guess(second, OPEN);
    assert!(r.presses().is_empty(), "it may still go on: 不对");
    r.begins("然后写");
    assert_eq!(r.presses(), ["open_app(\"记事本\")"], "more letters that take nothing back");
    assert!(r.a.task.engaged);
}

#[tokio::test]
async fn the_last_words_count_once_nobody_speaks_any_more() {
    let mut r = along("along-end");
    r.a.guess_hears(0.3);
    r.a.guess_hears(0.0);
    r.begins("打开记事本");
    let id = r.newest_guess().unwrap();
    r.guess(id, "end: open 记事本");
    assert!(r.presses().is_empty());
    r.hushed();
    assert_eq!(r.presses(), ["open_app(\"记事本\")"], "and nobody had to ask in between: {:?}", r.asked());
}

#[tokio::test]
async fn nothing_is_pressed_for_others() {
    let mut r = along("along-others");
    r.begins("你先，SayHand，打开记事本");
    let id = r.newest_guess().expect("it is for us");
    r.guess(id, OPEN);
    r.begins("吧好吗");
    assert_eq!(r.presses().len(), 1);
}

/// 88 short sentences in his records: 73 had been taken for his before the last word was written down, so nothing is lost by it.
#[tokio::test]
async fn between_two_tasks_it_is_asked_at_once_and_pressed_once_the_words_count() {
    let mut r = along("along-next");
    r.hear("打开记事本");
    let id = r.flight();
    r.reply(id, Action::OpenApp { name: "记事本".into() });
    r.done(true);
    let next = r.flight();
    r.answers(next, vec![Action::Done]);
    r.presses();
    assert!(r.a.stands_by() && r.a.open());
    let before = r.newest_guess();
    // a new sentence begins after a pause
    r.a.task.last_heard -= Duration::from_secs(3);
    // the sound is over before the words are here
    r.hush();
    r.a.hears("打开计算器");
    let id = r.newest_guess().filter(|n| Some(*n) > before).expect("nobody waits for the end of it");
    r.guess(id, "now: open 计算器");
    r.hushed();
    assert!(r.presses().is_empty());
    r.a.said_to_us(false);
    r.a.on_tick();
    assert_eq!(r.presses().len(), 1);
    assert!(r.a.task.finished.is_none(), "then the task goes on");
}

#[tokio::test]
async fn what_was_said_before_is_told_apart_from_what_is_said_now() {
    let mut r = along("along-text");
    r.begins("打开浏览器");
    r.a.task.last_heard -= Duration::from_secs(3);
    r.begins("打开 bilibili");
    assert_eq!(r.a.before_and_now(), ("打开浏览器", "打开 bilibili"));
}

#[tokio::test]
async fn a_change_of_mind_ends_it_here_too() {
    let mut r = along("along-turned");
    r.begins("打开");
    r.begins("记事本");
    let id = r.newest_guess().unwrap();
    r.guess(id, OPEN);
    r.begins("不对，先别动");
    r.hush();
    r.hushed();
    assert!(r.presses().is_empty());
}

#[tokio::test]
async fn the_screen_goes_ahead_with_the_first_words() {
    let mut r = along("along-ahead");
    let looks = |r: &Rig| r.a.guesser.as_ref().unwrap().looks();
    r.a.hears("帮我");
    assert_eq!(looks(&r), 1, "before the sentence is over");
    // the next sentence, on another screen
    r.a.store.push(flat(1920, 1080, 90));
    r.a.task.last_heard -= Duration::from_secs(3);
    r.a.guesser.as_mut().unwrap().later(Duration::from_secs(3));
    r.a.hears("他说");
    r.a.on_tick();
    assert_eq!(looks(&r), 2);
    r.a.said_to_us(false);
    assert_eq!(looks(&r), 2, "once for a sentence");
}

#[tokio::test]
async fn one_picture_is_enough_for_a_sentence() {
    let mut r = along("along-one-picture");
    let looks = |r: &Rig| r.a.guesser.as_ref().unwrap().looks();
    r.begins("帮我");
    for (n, words) in ["把那个", "窗口", "关掉"].into_iter().enumerate() {
        // something moves all the time
        r.a.store.push(flat(1920, 1080, 20 + 60 * n as u8));
        r.a.guesser.as_mut().unwrap().later(Duration::from_millis(300));
        r.begins(words);
        r.a.on_tick();
        assert_eq!(looks(&r), 1, "{words}: a guess would have to wait for the new one");
    }
    // whoever goes on for long, or begins anew, wants it as it is by then
    r.a.store.push(flat(1920, 1080, 250));
    r.a.guesser.as_mut().unwrap().later(Duration::from_millis(1500));
    r.begins("然后打开计算器");
    assert_eq!(looks(&r), 2);
}

const OLD: Action = Action::Click { x: 218, y: 183 };

/// The words of his exam, with and without a key: 先看远澜 V27，不，看鸿图 H24. The question knew the 不, and was answered with the old one.
#[tokio::test]
async fn nobody_waits_for_what_may_come_after_a_no() {
    let mut r = rig("no-live");
    r.a.cfg.model.max_parallel = 2;
    r.hear("先看远兰V二十七");
    let id = r.flight();
    r.a.hears("。不");
    r.answers(id, vec![OLD, Action::Click { x: 700, y: 500 }]);
    assert_eq!(r.presses().len(), 1);
    r.hear("，看鸿图");
    assert_eq!(r.asked(), Some("in between"));
    let id = r.flight();
    r.answers(id, vec![Action::Click { x: 300, y: 300 }]);
    r.hands_done(true);
    assert_eq!(r.presses(), ["click(300, 300)"], "one step of the old, and then the new");
}

#[tokio::test]
async fn whoever_only_adds_something_takes_nothing_back() {
    for (name, first, then) in [("adds", "", "，顺便把发票也下载了"), ("adds-no", "。不", "错，顺便把发票也下载了"), ("adds-not", "，不用", "管弹窗")] {
        let mut r = rig(name);
        r.a.cfg.model.max_parallel = 1;
        r.hear("先看远兰V二十七");
        let id = r.flight();
        if !first.is_empty() {
            r.a.hears(first);
        }
        r.answers(id, vec![OLD, Action::Click { x: 700, y: 500 }]);
        assert_eq!(r.presses().len(), 1, "{name}: it is pressed without another question");
        r.a.hears(then);
        r.hands_done(true);
        assert_eq!(r.presses(), ["click(700, 500)"], "{name}: and so is what comes after it");
    }
}

#[tokio::test]
async fn a_guess_from_before_a_no_is_not_used() {
    for (name, then) in [("along-no", "，看那个"), ("along-not-bad", "错啊")] {
        let mut r = along(name);
        r.begins("打开");
        r.begins("记事本");
        let id = r.newest_guess().unwrap();
        r.begins("。不");
        r.guess(id, OPEN);
        r.hush();
        r.hushed();
        r.begins(then);
        r.hushed();
        assert!(r.presses().is_empty(), "{name}");
        assert!(r.newest_guess().unwrap() > id, "{name}: another one knows of it");
    }
}

/// A task may go on for long. In the middle of it there is often nothing to do but to listen, and then it is guessed as well.
#[tokio::test]
async fn it_guesses_in_the_middle_of_a_task_when_nobody_is_at_work() {
    for on in [true, false] {
        let mut r = along(if on { "along-task" } else { "along-task-off" });
        r.a.cfg.model.guess_on = on;
        r.hear("把那个窗口点开");
        let id = r.flight();
        r.reply(id, Action::Click { x: 100, y: 100 });
        r.end(id);
        r.presses();
        r.hands_done(true);
        // somebody is still at work on it
        let (id, before) = (r.flight(), r.newest_guess());
        std::thread::sleep(Duration::from_millis(1300));
        r.begins("帮我");
        r.begins("打开");
        assert_eq!(r.newest_guess(), before);
        let id = r.a.flights.keys().copied().max().unwrap_or(id);
        r.reply(id, Action::Wait { on: WaitFor::User });
        r.end(id);
        r.a.on_tick();
        assert!(r.a.task.finished.is_none() && r.a.task.resting);
        std::thread::sleep(Duration::from_millis(1300));
        r.begins("再打开");
        r.begins("记事本");
        let Some(guess) = r.newest_guess().filter(|g| Some(*g) > before) else {
            assert!(!on, "it has not guessed: {}", r.written());
            continue;
        };
        assert!(on);
        r.guess(guess, OPEN);
        r.begins("然后写");
        assert_eq!(r.presses(), ["open_app(\"记事本\")"]);
        assert!(r.written().contains("\"in_task\":true"));
    }
}
