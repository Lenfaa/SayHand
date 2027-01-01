//! A program that needs a while until its window is there, with DeepSeek at the fast speed: the quick question opens it without having seen
//! the screen, and everything after that is asked twice.
use super::*;

/// What the model at work does: how long it thinks, and its answer. It gets the question, what the screen shows by then, and how many
/// questions about the same picture came before.
type Brain = dyn Fn(&Value, &str, usize) -> (u64, Vec<(&'static str, Value)>) + Send + Sync;

fn chrome() -> (&'static str, Value) {
    ("open_app", json!({"name": "Google Chrome"}))
}

/// Everything that is in the question itself, without what came before.
fn newest(q: &Value) -> String {
    q["input"].as_str().map_or_else(|| q["input"].as_array().unwrap().last().unwrap().to_string(), String::from)
}

/// Stands in for DeepSeek, on this computer: it sees the pretend desktop as it is when it is asked.
async fn looking_on(sim: Arc<Sim>, brain: Arc<Brain>) -> (String, Arc<std::sync::Mutex<Vec<(String, Value)>>>) {
    let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (url, asked) = (format!("http://{}/", server.local_addr().unwrap()), Arc::new(std::sync::Mutex::new(Vec::<(String, Value)>::new())));
    let all = asked.clone();
    tokio::spawn(async move {
        while let Ok((mut s, _)) = server.accept().await {
            let (sim, brain, all) = (sim.clone(), brain.clone(), all.clone());
            tokio::spawn(async move {
                let mut b = vec![];
                let body = loop {
                    if s.read_buf(&mut b).await.unwrap_or(0) == 0 {
                        return;
                    }
                    let Some(at) = b.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                    let head = String::from_utf8_lossy(&b[..at]).to_lowercase();
                    let len = head.split("content-length:").nth(1).and_then(|l| l.lines().next()?.trim().parse().ok()).unwrap_or(0);
                    if b.len() >= at + 4 + len {
                        break serde_json::from_slice::<Value>(&b[at + 4..]).unwrap_or_default();
                    }
                };
                let state = if body["input"].is_string() { "words".to_string() } else { sim.state() };
                let before = {
                    let mut all = all.lock().unwrap();
                    all.push((state.clone(), body.clone()));
                    all.iter().filter(|a| a.0 == state).count() - 1
                };
                let (thinks, answer) = brain(&body, &state, before);
                let mut events = stream(&answer, 0);
                and_all_of_it(&mut events, before);
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n").await;
                tokio::time::sleep(Duration::from_millis(thinks)).await;
                let all: String = events.iter().map(|(_, e)| format!("event: x\ndata: {e}\n\n")).collect();
                let _ = s.write_all(all.as_bytes()).await;
            });
        }
    });
    (url, asked)
}

/// What came of it once everything is done: the steps with their results, what the screen shows, and all questions with what it showed then.
struct Course {
    steps: Vec<String>,
    state: String,
    asked: Vec<(String, Value)>,
    /// From the words to the first key, in ms.
    first: u64,
}

impl Course {
    fn opened(&self) -> usize {
        self.steps.iter().filter(|s| s.starts_with("open_app")).count()
    }

    /// What was in the questions that were asked when the screen was like this.
    fn looks(&self, state: &str) -> Vec<String> {
        self.asked.iter().filter(|a| a.0 == state).map(|a| newest(&a.1)).collect()
    }
}

/// These sentences, each of them once the one before is done.
async fn asked_for(name: &str, sentences: &[&str], brain: Arc<Brain>) -> Course {
    asked_with(name, sentences, brain, None).await
}

/// `open`: the user has opened the browser before, and whether we can tell.
async fn asked_with(name: &str, sentences: &[&str], brain: Arc<Brain>, open: Option<bool>) -> Course {
    let mut r = held(name, None);
    let sim = with_a_hand_on(&mut r, "slow", None);
    sim.watch(r.a.view.clone(), None);
    if let Some(known) = open {
        sim.apply(&Action::DoubleClick { x: 50, y: 250 });
        while sim.state() != "browser" {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        r.a.has_window = if known { |n| n == "Google Chrome" } else { |_| false };
    }
    let (url, asked) = looking_on(sim.clone(), brain).await;
    deepseek(&mut r, url);
    (r.a.cfg.model.quick, r.a.cfg.provider.twice) = (true, true);
    let mut first = None;
    for words in sentences {
        r.type_in(words);
        let (t0, mut over) = (Instant::now(), None);
        while over.is_none_or(|t: Instant| t.elapsed() < Duration::from_millis(300)) {
            assert!(t0.elapsed() < Duration::from_secs(20), "no end\n{}\n{}", r.log(), r.written());
            while let Ok(e) = r._ev.try_recv() {
                r.a.on(e);
            }
            r.a.on_tick();
            if sim.state() != "desktop" {
                first.get_or_insert(t0.elapsed().as_millis() as u64);
            }
            if r.a.task.finished.is_some() {
                over.get_or_insert_with(Instant::now);
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
    let all = r.a.past.iter().map(|p| &p.task).chain([&r.a.task]).flat_map(|t| &t.steps);
    let steps = all.map(|s| format!("{} -> {}", s.text, s.result)).collect();
    let asked = asked.lock().unwrap().clone();
    let c = Course { steps, state: sim.state(), asked, first: first.unwrap() };
    println!("{name}: first key after {} ms, {:?}, {}, asked: {:?}", c.first, c.steps, c.state, c.asked.iter().map(|a| a.0.as_str()).collect::<Vec<_>>());
    c
}

/// As in the log of 2026-12-27: of two answers about a screen without the browser one waits for it, and the other one opens it again.
fn of_two_minds(_: &Value, state: &str, before: usize) -> (u64, Vec<(&'static str, Value)>) {
    match state {
        "words" => (150, vec![chrome()]),
        "browser" | "twice" => (300, vec![("done", json!({}))]),
        _ if before % 2 == 0 => (300, vec![("wait", json!({"for": "screen"}))]),
        _ => (450, vec![chrome()]),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_browser_that_takes_its_time_is_opened_once() {
    let c = asked_for("opens-once", &["打开浏览器"], Arc::new(of_two_minds)).await;
    assert_eq!((c.opened(), c.state.as_str()), (1, "browser"), "{:?}", c.steps);
    assert!(c.looks("opening").is_empty(), "nobody looks before it is there");
    let after = c.looks("browser");
    assert!(after.len() == 2 && after.iter().all(|q| q.contains(WINDOW_CAME)), "{after:?}");
}

/// Longer than anybody wants to stand still for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_that_takes_much_longer_is_waited_for_by_the_model() {
    let knows = |q: &Value, state: &str, before: usize| match state {
        "words" => (150, vec![("open_app", json!({"name": "微信"}))]),
        "opening_slowly" if newest(q).contains(NO_WINDOW_YET) => (300, vec![("wait", json!({"for": "screen"}))]),
        _ => of_two_minds(q, state, before),
    };
    let c = asked_for("opens-slowly", &["打开微信"], Arc::new(knows)).await;
    assert_eq!((c.opened(), c.state.as_str()), (1, "browser"), "{:?}", c.steps);
    assert_eq!(c.looks("opening_slowly").len(), 1, "one that would open it again does not come before the one that waits");
}

/// The words alone do not say whether it is still there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_was_opened_before_is_opened_again_only_by_whoever_sees_the_screen() {
    for (again, end) in [("打开浏览器看看", "browser"), ("再开一个浏览器窗口", "twice")] {
        let sees = move |q: &Value, state: &str, before: usize| match state {
            // it is on the screen; and one more is what the user wants
            "browser" if end == "twice" && newest(q).contains(again) => (300, vec![chrome()]),
            _ => of_two_minds(q, state, before),
        };
        let c = asked_for(&format!("opens-again-{end}"), &["打开浏览器", again], Arc::new(sees)).await;
        assert_eq!((c.opened(), c.state.as_str()), (if end == "twice" { 2 } else { 1 }, end), "{:?}", c.steps);
        assert_eq!(c.looks("words").len(), 2, "the words alone were asked about too");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_the_user_has_opened_is_not_opened_again_either() {
    for (known, times, end) in [(true, 0, "browser"), (false, 1, "twice")] {
        let c = asked_with(&format!("opens-own-{known}"), &["打开浏览器"], Arc::new(of_two_minds), Some(known)).await;
        assert_eq!((c.opened(), c.state.as_str()), (times, end), "{:?}", c.steps);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_windows_are_two_windows() {
    let both = |q: &Value, state: &str, before: usize| match state {
        "words" => (150, vec![("wait", json!({"for": "user"}))]),
        "desktop" => (300, vec![chrome(), chrome()]),
        _ => of_two_minds(q, state, before),
    };
    let c = asked_for("opens-two", &["开两个浏览器窗口"], Arc::new(both)).await;
    assert_eq!((c.opened(), c.state.as_str()), (2, "twice"), "{:?}", c.steps);
}
