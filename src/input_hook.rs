//! Watches the real mouse and keyboard. Moving the mouse is always free, because we have a pointer of our own.
//! A real click, a turn of the wheel or a key press means the user takes over: the executor stops before the next event.
use crate::annotate::{Cmd, Hit, Ink};
use crate::chord::Chord;
use crate::keys::{ALT, CTRL, Combo, Hold, ESC, MOUSE4, MOUSE5, RIGHT_ALT, SHIFT, modifier};
use crate::pointer_lease::{Lease, Verdict};
use crate::overlay::{Press, StopButton};
use anyhow::{Result, anyhow};
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::WindowsAndMessaging::*;

/// Windows repeats a key that is held at least this often, whatever the user has set.
pub const REPEATS: Duration = Duration::from_millis(1500);

/// Tab is a yes while the user is asked for one. But whoever is typing may press it at that very moment for the program they type in: so long
/// they must have been able to read the question, and so long they must not have pressed any other key.
const TO_READ: Duration = Duration::from_millis(700);
const NOT_TYPING: Duration = Duration::from_millis(1000);
const TAB: u16 = 0x09;

/// Whoever moves the mouse further than this with the button down means to move the ball or a mark, in pixels.
const DRAGS: i32 = 4;

/// Volume and media keys.
const VOLUME: std::ops::RangeInclusive<u16> = 0xAD..=0xB7;

/// Which kind of input took over. Never which key: that is nobody's business.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Touch {
    Key,
    Button,
    Wheel,
}

impl std::fmt::Display for Touch {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Self::Key => "键盘输入",
            Self::Button => "鼠标点击",
            Self::Wheel => "滚轮",
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GuardEv {
    /// Where the mouse was with it; None for a key, and for a click that was held back and so reached no program.
    Takeover(Touch, Option<(i32, i32)>),
    Stop,
    Toggle,
    Confirm,
    /// The key to talk with was pressed, or let go.
    Talk(bool),
    /// It was not to talk: more keys followed, and it is a shortcut for the program in front.
    NoTalk,
    /// The key of the session hotkey with the wrong modifiers: which are missing, which are too many.
    Miss { missing: u8, extra: u8 },
    /// The button that closes the mark with this id was pressed. No takeover: the click never reaches another program.
    Close(String),
    /// The user finished dragging the mark with this id.
    DropMark(String),
    /// The stop button beside our pointer was pressed. No takeover either.
    Halt,
    /// No to a question.
    Refuse,
    /// The session is wanted, or not wanted any more, whether or not there is one.
    Session(bool),
    /// Something at the top of the screen was pressed that is no business of the work.
    Front(Press),
    /// Try once more what has failed.
    Again,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mouse {
    /// How far this event wants to move the pointer.
    Move(i32, i32),
    /// Button number, pressed or released.
    Button(u8, bool),
    Wheel,
}

/// A mark the user is holding with the left mouse button to drag.
struct MarkDrag {
    hit: Hit,
    last: (i32, i32),
    moved: bool,
}

impl MarkDrag {
    /// Go straight to the painter even when the agent is busy. Include the release point
    /// in case Windows delivered no move there. Ignore jitter until the threshold is crossed.
    fn update(&mut self, ink: &Ink, at: (i32, i32), done: bool) {
        let (dx, dy) = (at.0 - self.last.0, at.1 - self.last.1);
        self.moved |= dx.abs().max(dy.abs()) > DRAGS;
        if self.moved && (done || self.last != at) {
            ink.post(Cmd::Drag { hit: self.hit.clone(), by: (dx as f32, dy as f32), at: Some((at.0 as f32, at.1 as f32)), done });
            self.last = at;
        }
    }
}

/// Pure decision logic, so it can be tested without hooks.
pub struct Core {
    toggle: Combo,
    confirm: Combo,
    lease: Arc<Lease>,
    marks: Option<Ink>,
    stop: StopButton,
    last_esc: Option<Instant>,
    swallowed: Option<u16>,
    /// The key that is held to talk, if there is one; and when it was last heard of while it is down.
    talk: Option<u16>,
    talking: Option<Instant>,
    /// Or modifiers that are held together.
    chord: Option<Chord>,
    /// Modifiers the executor has pressed and not let go yet.
    ours: u8,
    /// Buttons whose press was hidden, so the release has to be hidden too.
    hidden: u8,
    /// The button went down on the ball: where the user's mouse was then, and whether it has gone further than a press needs.
    grabbed: Option<((i32, i32), bool)>,
    /// The left button went down on a mark to drag it.
    mark_drag: Option<MarkDrag>,
    /// This press is on a menu that belongs to what the user types for us.
    on_our_menu: bool,
}

impl Core {
    pub fn new(toggle: Combo, confirm: Combo, lease: Arc<Lease>, marks: Option<Ink>, stop: StopButton) -> Self {
        Self { toggle, confirm, lease, marks, stop, last_esc: None, swallowed: None, talk: None, talking: None, chord: None, ours: 0, hidden: 0, grabbed: None, mark_drag: None, on_our_menu: false }
    }

    /// The user holds this to talk, see `keys::to_hold`.
    pub fn talking_with(self, talk: Option<Hold>) -> Self {
        match talk {
            Some(Hold::Mods(m)) => Self { talk: None, chord: Some(Chord::new(m)), ..self },
            Some(Hold::Key(k)) => Self { talk: Some(k), chord: None, ..self },
            None => Self { talk: None, chord: None, ..self },
        }
    }

    /// Where the right Alt is AltGr, Windows says before it that the left Ctrl went down or up as well. Without its Alt that must not be seen.
    fn half_of_altgr(&self, vk: u16, scan: u32) -> bool {
        self.talk == Some(RIGHT_ALT) && vk == 0xA2 && scan == 0x21D
    }

    /// One key event from Windows: what is to be said about it, whether other programs hear of it, and what they are told instead.
    pub fn press(&mut self, (vk, scan): (u16, u32), down: bool, injected: bool, held: u8, now: Instant) -> (Vec<GuardEv>, bool, Vec<(u16, bool)>) {
        if !injected && self.half_of_altgr(vk, scan) {
            return (vec![], true, vec![]);
        }
        // Esc and the volume mean the same whatever is held to talk
        let alone = vk == ESC || VOLUME.contains(&vk);
        let (mut step, mut held) = (crate::chord::Step::default(), held);
        if !injected && let Some(c) = &mut self.chord {
            if modifier(vk) != 0 {
                let s = c.modifier(vk, scan, down, held, now);
                return (s.evs, s.hide, s.tell);
            }
            if down && !alone {
                step = c.other(vk, now);
                if !step.tell.is_empty() {
                    held |= c.known();
                }
            }
        }
        let (ev, hide) = self.key(vk, down, injected, held, now);
        // one of our own hotkeys: the others learn only of its modifiers
        if hide {
            step.tell.pop();
        }
        step.evs.extend(ev);
        (step.evs, hide || step.hide, step.tell)
    }

    /// Returns (event, hide this key from other programs).
    /// `held` are the modifiers Windows says are down. Counting them here would go wrong for good after one missed release.
    pub fn key(&mut self, vk: u16, down: bool, injected: bool, held: u8, now: Instant) -> (Option<GuardEv>, bool) {
        if injected {
            self.ours = if down { self.ours | modifier(vk) } else { self.ours & !modifier(vk) };
        }
        // a modifier alone may be the start of one of our own hotkeys
        if injected || modifier(vk) != 0 && self.talk != Some(vk) {
            return (None, false);
        }
        // one whose release nobody saw
        self.ours &= held;
        if self.talk == Some(vk) {
            if !down && self.talking.take().is_some() {
                return (Some(GuardEv::Talk(false)), true);
            }
            // together with another key it is for the program in front, unless that key is one we hold down ourselves: the user talks while
            // the executor is at work, and these may just be pressing a shortcut
            if down && (self.talking.is_some() || held & !self.ours == 0 || self.lease.keys_held()) {
                // while it is down it repeats many times a second. After a longer silence it is pressed again, and nobody saw it go up:
                // that happens on the lock screen, for one
                let repeat = self.talking.replace(now).is_some_and(|t| now - t < REPEATS);
                return ((!repeat).then_some(GuardEv::Talk(true)), true);
            }
        }
        if !down {
            let hide = self.swallowed == Some(vk);
            if hide {
                self.swallowed = None;
            }
            return (None, hide);
        }
        if vk == TAB && held == 0 && self.swallowed != Some(vk) && self.stop.asked().is_some_and(|t| now.saturating_duration_since(t) >= TO_READ)
            && !self.lease.just_used(Duration::ZERO, NOT_TYPING) && !crate::type_box::is_open()
        {
            self.swallowed = Some(vk);
            return (Some(GuardEv::Confirm), true);
        }
        for (c, ev) in [(&self.toggle, GuardEv::Toggle), (&self.confirm, GuardEv::Confirm)] {
            if c.mods == held && c.main() == Some(vk) {
                let repeat = self.swallowed == Some(vk);
                self.swallowed = Some(vk);
                return ((!repeat).then_some(ev), true);
            }
        }
        // our own hotkey still held down while its modifiers were already let go
        if self.swallowed == Some(vk) {
            return (None, true);
        }
        // the plain key belongs to other programs, but with some of the modifiers it was meant for us
        if self.toggle.main() == Some(vk) && held & self.toggle.mods != 0 {
            return (Some(GuardEv::Miss { missing: self.toggle.mods & !held, extra: held & !self.toggle.mods }), false);
        }
        // together with the keys we hold down it would be a shortcut nobody meant
        let hide = self.lease.keys_held();
        if hide {
            self.swallowed = Some(vk);
        }
        if vk == ESC {
            let twice = self.last_esc.is_some_and(|t| now - t <= Duration::from_secs(1));
            self.last_esc = (!twice).then_some(now);
            return (twice.then_some(GuardEv::Stop), hide);
        }
        // volume and media keys have nothing to do with the screen
        if VOLUME.contains(&vk) {
            return (None, hide);
        }
        // what is typed for us is no takeover
        if crate::type_box::is_open() {
            return (None, hide);
        }
        self.lease.touched(true, now);
        (Some(GuardEv::Takeover(Touch::Key, None)), hide)
    }

    /// What a press on the mouse means for the keys that are held: `mouse` says what it means for everything else.
    fn clicked(&mut self, m: Mouse, injected: bool, now: Instant) -> Vec<GuardEv> {
        match &mut self.chord {
            Some(c) if !injected && matches!(m, Mouse::Button(_, true) | Mouse::Wheel) => c.clicked(now),
            _ => vec![],
        }
    }

    /// `at`: where the pointer is with this event.
    pub fn mouse(&mut self, m: Mouse, at: (i32, i32), injected: bool, now: Instant) -> (Option<GuardEv>, Verdict) {
        if injected {
            return (None, Verdict::default());
        }
        if let Mouse::Button(b @ 3.., down) = m && self.talk == Some(if b == 3 { MOUSE4 } else { MOUSE5 }) {
            // whatever is held along with it, nobody else hears of this button
            let was = if down { self.talking.replace(now) } else { self.talking.take() };
            return ((down || was.is_some()).then_some(GuardEv::Talk(down)), Verdict { hide: down || was.is_some(), warp: None });
        }
        match m {
            Mouse::Move(dx, dy) => {
                let v = self.lease.on_move((dx, dy), now);
                // while the pointer is on loan it is not where the user's mouse is
                if !v.hide && let Some(ink) = &self.marks {
                    ink.watch.mouse_at(at.0, at.1);
                }
                let hand = v.warp.or(self.lease.home()).unwrap_or(at);
                self.stop.hand_at(Some(hand));
                if let Some((from, far)) = &mut self.grabbed {
                    *far |= (hand.0 - from.0).abs().max((hand.1 - from.1).abs()) > DRAGS;
                }
                if let (Some(d), Some(ink)) = (&mut self.mark_drag, &self.marks) {
                    d.update(ink, hand, false);
                }
                (None, v)
            }
            Mouse::Button(b, false) => {
                let hide = self.hidden & (1 << b) != 0;
                self.hidden &= !(1 << b);
                if !hide {
                    // whoever has dragged something is done only now
                    self.lease.touched(false, now);
                }
                if let (Some(mut d), Some(ink)) = (self.mark_drag.take_if(|_| b == 0), &self.marks) {
                    d.update(ink, self.lease.home().unwrap_or(at), true);
                    return (d.moved.then_some(GuardEv::DropMark(d.hit.id)), Verdict { hide, warp: None });
                }
                let held = self.grabbed.take_if(|_| b == 0);
                (held.map(|(_, far)| GuardEv::Front(if far { Press::Drop } else { Press::Ball })), Verdict { hide, warp: None })
            }
            Mouse::Button(b, true) => {
                // such as paste. It may lie on our buttons, and what is typed for us is no takeover
                if self.on_our_menu {
                    return (None, Verdict::default());
                }
                // while the pointer is on loan the user's mouse is where it was borrowed
                let hand = self.lease.home().unwrap_or(at);
                // Marks and their close controls are above the ball and its native edit.
                // A click in covered controls must not fall through to the window below.
                let control = (b <= 1).then(|| self.stop.at(hand.0, hand.1)).flatten();
                if (b == 0 || control.is_some()) && let Some(ink) = &self.marks {
                    if let Some(id) = ink.watch.button_at(hand.0, hand.1) {
                        self.hidden |= 1 << b;
                        return ((b == 0).then_some(GuardEv::Close(id)), Verdict { hide: true, warp: None });
                    }
                    if let Some(hit) = ink.watch.mark_at(hand.0, hand.1) {
                        if b == 0 {
                            self.hidden |= 1;
                            self.mark_drag = Some(MarkDrag { hit, last: hand, moved: false });
                            return (None, Verdict { hide: true, warp: None });
                        }
                        self.hidden |= 1 << b;
                        return (None, Verdict { hide: true, warp: None });
                    }
                }
                if let Some(p) = control {
                    if p == Press::Field {
                        return (None, Verdict::default());
                    }
                    self.hidden |= 1 << b;
                    let ev = match p {
                        _ if b == 1 => GuardEv::Front(Press::Menu),
                        Press::Stop => GuardEv::Halt,
                        Press::Yes => GuardEv::Confirm,
                        Press::No => GuardEv::Refuse,
                        // it may be moved, so what is meant is not known yet
                        Press::Ball => {
                            self.grabbed = Some((hand, false));
                            GuardEv::Front(Press::Grab)
                        }
                        p => GuardEv::Front(p),
                    };
                    return (Some(ev), Verdict { hide: true, warp: None });
                }
                let mut v = self.lease.on_press(now);
                v.hide |= self.lease.keys_held();
                self.hidden |= (v.hide as u8) << b;
                (Some(GuardEv::Takeover(Touch::Button, (!v.hide).then_some(at))), v)
            }
            Mouse::Wheel => {
                let mut v = self.lease.on_press(now);
                v.hide |= self.lease.keys_held();
                (Some(GuardEv::Takeover(Touch::Wheel, (!v.hide).then_some(at))), v)
            }
        }
    }
}

fn held() -> u8 {
    use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    [CTRL, ALT, SHIFT, 0x5B, 0x5C].into_iter().filter(|&k| unsafe { GetAsyncKeyState(k as i32) } < 0).fold(0, |m, k| m | modifier(k))
}

type Sink = Box<dyn Fn(GuardEv)>;

thread_local! {
    static STATE: RefCell<Option<(Core, Sink)>> = const { RefCell::new(None) };
}

unsafe extern "system" fn key_proc(code: i32, w: WPARAM, l: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 {
        let k = unsafe { &*(l.0 as *const KBDLLHOOKSTRUCT) };
        let injected = k.flags.0 & (LLKHF_INJECTED.0 | LLKHF_LOWER_IL_INJECTED.0) != 0;
        let down = matches!(w.0 as u32, WM_KEYDOWN | WM_SYSKEYDOWN);
        // what we say in the user's name was dealt with when they pressed it
        let ours = injected && k.dwExtraInfo == crate::input::USERS;
        let (hide, tell) = STATE.with_borrow_mut(|s| {
            let (Some((core, sink)), false) = (s, ours) else { return (false, vec![]) };
            let (evs, hide, tell) = core.press((k.vkCode as u16, k.scanCode), down, injected, held(), Instant::now());
            evs.into_iter().for_each(sink);
            (hide, tell)
        });
        // outside the borrow above: this calls the hook again
        if !tell.is_empty() {
            crate::input::tell(&tell);
        }
        if hide {
            return LRESULT(1);
        }
    }
    unsafe { CallNextHookEx(None, code, w, l) }
}

/// The number of the button at the side: the back one comes first.
fn side(m: &MSLLHOOKSTRUCT) -> u8 {
    if m.mouseData >> 16 == 2 { 4 } else { 3 }
}

unsafe extern "system" fn mouse_proc(code: i32, w: WPARAM, l: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 {
        let m = unsafe { &*(l.0 as *const MSLLHOOKSTRUCT) };
        let injected = m.flags & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED) != 0;
        let ev = match w.0 as u32 {
            WM_MOUSEMOVE => {
                let mut p = Default::default();
                let _ = unsafe { GetCursorPos(&mut p) };
                Some(Mouse::Move(m.pt.x - p.x, m.pt.y - p.y))
            }
            WM_LBUTTONDOWN => Some(Mouse::Button(0, true)),
            WM_LBUTTONUP => Some(Mouse::Button(0, false)),
            WM_RBUTTONDOWN => Some(Mouse::Button(1, true)),
            WM_RBUTTONUP => Some(Mouse::Button(1, false)),
            WM_MBUTTONDOWN => Some(Mouse::Button(2, true)),
            WM_MBUTTONUP => Some(Mouse::Button(2, false)),
            WM_XBUTTONDOWN => Some(Mouse::Button(side(m), true)),
            WM_XBUTTONUP => Some(Mouse::Button(side(m), false)),
            WM_MOUSEWHEEL | WM_MOUSEHWHEEL => Some(Mouse::Wheel),
            _ => None,
        };
        let v = STATE.with_borrow_mut(|s| {
            let (Some((core, sink)), Some(ev)) = (s, ev) else { return Verdict::default() };
            let now = Instant::now();
            // whoever opens a menu anywhere else leaves the line they type in, and that closes it
            core.on_our_menu = matches!(ev, Mouse::Button(0 | 1, true)) && crate::type_box::is_open() && crate::type_box::menu_at(m.pt.x, m.pt.y);
            core.clicked(ev, injected, now).into_iter().for_each(&mut *sink);
            let (g, v) = core.mouse(ev, (m.pt.x, m.pt.y), injected, now);
            if let Some(g) = g {
                sink(g);
            }
            v
        });
        // outside the borrow above: moving the pointer may call this hook again
        if let Some((x, y)) = v.warp {
            let _ = unsafe { SetCursorPos(x, y) };
        }
        if v.hide {
            return LRESULT(1);
        }
    }
    unsafe { CallNextHookEx(None, code, w, l) }
}

/// The hooks are there as long as this is.
pub struct Hooks(u32);

impl Drop for Hooks {
    fn drop(&mut self) {
        let _ = unsafe { PostThreadMessageW(self.0, WM_QUIT, WPARAM(0), LPARAM(0)) };
    }
}

/// Install the hooks on a dedicated thread. `generation` is bumped right inside the hook, so the executor stops without
/// waiting for any other thread.
pub fn start(core: Core, generation: Arc<AtomicU64>, on: impl Fn(GuardEv) + Send + 'static) -> Result<Hooks> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || unsafe {
        let sink = move |ev| {
            if matches!(ev, GuardEv::Takeover(..) | GuardEv::Stop | GuardEv::Halt | GuardEv::Front(Press::Ball)) {
                generation.fetch_add(1, Ordering::Relaxed);
            }
            on(ev)
        };
        STATE.set(Some((core, Box::new(sink))));
        let module = GetModuleHandleW(None).ok().map(|m| m.into());
        let hooks = SetWindowsHookExW(WH_KEYBOARD_LL, Some(key_proc), module, 0)
            .and_then(|k| Ok((k, SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), module, 0)?)));
        let up = hooks.as_ref().ok().copied();
        let _ = tx.send(hooks.map(|_| Hooks(GetCurrentThreadId())).map_err(|e| anyhow!("无法安装键鼠钩子：{e}")));
        let Some((keys, mouse)) = up else { return };
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {}
        let _ = (UnhookWindowsHookEx(keys), UnhookWindowsHookEx(mouse));
    });
    rx.recv()?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keys::vk;

    /// A core with a keyboard: knows which modifiers are really down.
    struct Desk {
        c: Core,
        held: u8,
    }

    impl Desk {
        fn key(&mut self, vk: u16, down: bool, injected: bool, now: Instant) -> (Option<GuardEv>, bool) {
            let r = self.c.key(vk, down, injected, self.held, now);
            // what is hidden never gets as far as the state of the keyboard
            if down && !r.1 { self.held |= modifier(vk) } else { self.held &= !modifier(vk) }
            r
        }
        fn mouse(&mut self, m: Mouse, injected: bool, now: Instant) -> (Option<GuardEv>, Verdict) {
            self.c.mouse(m, (0, 0), injected, now)
        }
    }

    fn with_marks(marks: Option<Ink>) -> Desk {
        with(marks, StopButton::default())
    }

    fn with(marks: Option<Ink>, stop: StopButton) -> Desk {
        let c = Core::new(Combo::parse("ctrl+alt+shift+f9").unwrap(), Combo::parse("ctrl+alt+shift+enter").unwrap(), Arc::default(), marks, stop);
        Desk { c, held: 0 }
    }

    fn core() -> Desk {
        with_marks(None)
    }

    #[test]
    fn the_stop_button_swallows_its_click_and_nothing_else() {
        let stop = StopButton::default();
        let (mut c, t) = (with(None, stop.clone()), Instant::now());
        let (press, release) = (Mouse::Button(0, true), Mouse::Button(0, false));
        let normal = |x, y| (Some(GuardEv::Takeover(Touch::Button, Some((x, y)))), Verdict::default());
        assert_eq!(c.c.mouse(press, (110, 110), false, t), normal(110, 110), "no button there");
        c.c.mouse(release, (110, 110), false, t);
        stop.set(Some([100, 100, 120, 120]));
        assert_eq!(c.c.mouse(press, (110, 110), true, t), (None, Verdict::default()), "our own click on what lies below it goes through");
        assert_eq!(c.c.mouse(press, (130, 110), false, t), normal(130, 110), "beside it");
        c.c.mouse(release, (130, 110), false, t);
        let hidden = || Verdict { hide: true, warp: None };
        assert_eq!(c.c.mouse(press, (110, 110), false, t), (Some(GuardEv::Halt), hidden()));
        assert_eq!(c.c.mouse(release, (110, 110), false, t), (None, hidden()));
        // the pointer has been borrowed while the user was about to press the button
        c.c.lease.begin(|| (110, 110), Duration::from_secs(5));
        assert_eq!(c.c.mouse(press, (700, 700), false, t), (Some(GuardEv::Halt), hidden()));
        c.c.mouse(release, (700, 700), false, t);
        c.c.lease.end();
        c.c.lease.begin(|| (500, 500), Duration::from_secs(5));
        assert_eq!(c.c.mouse(press, (110, 110), false, t).0, Some(GuardEv::Takeover(Touch::Button, None)), "our click is there, not the user's hand");
    }

    /// Whoever moves the ball does not want to type, and the work goes on meanwhile.
    #[test]
    fn a_press_on_the_ball_is_one_only_if_it_is_not_moved() {
        let stop = StopButton::default();
        stop.set_all(vec![(Press::Ball, [100, 0, 144, 44])]);
        let (mut c, t) = (with(None, stop.clone()), Instant::now());
        let hidden = || Verdict { hide: true, warp: None };
        for (way, meant) in [(vec![(1, 1), (3, -2)], Press::Ball), (vec![(9, 0), (-9, 0)], Press::Drop)] {
            let mut at = (120, 20);
            assert_eq!(c.c.mouse(Mouse::Button(0, true), at, false, t), (Some(GuardEv::Front(Press::Grab)), hidden()));
            for d in way {
                at = (at.0 + d.0, at.1 + d.1);
                assert_eq!(c.c.mouse(Mouse::Move(d.0, d.1), at, false, t), (None, Verdict::default()));
                assert_eq!(stop.hand(), Some(at));
            }
            assert_eq!(c.c.mouse(Mouse::Button(0, false), at, false, t), (Some(GuardEv::Front(meant)), hidden()));
            assert_eq!(c.c.mouse(Mouse::Button(0, false), at, false, t), (None, Verdict::default()));
        }
        // while the pointer is on loan the hand is where it was borrowed, and goes on from there
        c.c.lease.begin(|| (120, 20), Duration::from_secs(5));
        c.c.mouse(Mouse::Button(0, true), (900, 900), false, t);
        c.c.mouse(Mouse::Move(7, 0), (907, 900), false, t);
        assert_eq!(stop.hand(), Some((127, 20)));
        assert_eq!(c.c.mouse(Mouse::Button(0, false), (900, 900), false, t).0, Some(GuardEv::Front(Press::Drop)));
    }

    /// Paste is picked from a menu that may lie on our buttons. That is no takeover either: it is for the line the user types to us.
    #[test]
    fn the_menu_of_the_line_gets_its_clicks() {
        let stop = StopButton::default();
        stop.set_all(vec![(Press::Mic, [160, 100, 200, 144]), (Press::Field, [0, 100, 200, 144])]);
        let (mut c, t) = (with(None, stop), Instant::now());
        let hidden = || Verdict { hide: true, warp: None };
        for (b, at, meant) in [(0, (170, 110), Some(GuardEv::Front(Press::Mic))), (1, (170, 110), Some(GuardEv::Front(Press::Menu))), (0, (170, 200), Some(GuardEv::Takeover(Touch::Button, Some((170, 200)))))] {
            let v = if at.1 < 144 { hidden() } else { Verdict::default() };
            assert_eq!(c.c.mouse(Mouse::Button(b, true), at, false, t), (meant, v));
            c.c.mouse(Mouse::Button(b, false), at, false, t);
            c.c.on_our_menu = true;
            assert_eq!(c.c.mouse(Mouse::Button(b, true), at, false, t), (None, Verdict::default()));
            assert_eq!(c.c.mouse(Mouse::Button(b, false), at, false, t), (None, Verdict::default()));
            c.c.on_our_menu = false;
        }
        for b in [0, 1] {
            assert_eq!(c.c.mouse(Mouse::Button(b, true), (20, 110), false, t), (None, Verdict::default()), "the strip gets its clicks itself");
            c.c.mouse(Mouse::Button(b, false), (20, 110), false, t);
        }
    }

    #[test]
    fn the_closing_button_swallows_its_click_and_nothing_else() {
        use crate::annotate::tests::text;
        let ink = Ink::unseen(|_| ());
        ink.run(text("t1", (100.0, 100.0), "点这里"));
        ink.watch.wait_for_mark(115, 125);
        let (mut c, t) = (with_marks(Some(ink.clone())), Instant::now());
        let (press, release) = (Mouse::Button(0, true), Mouse::Button(0, false));
        let normal = |x, y| (Some(GuardEv::Takeover(Touch::Button, Some((x, y)))), Verdict::default());
        let hidden = || Verdict { hide: true, warp: None };
        assert_eq!(c.c.mouse(press, (50, 50), false, t), normal(50, 50), "outside the text lets clicks through");
        c.c.mouse(release, (50, 50), false, t);
        // the mouse moves onto the text; the button appears on the corner
        c.c.mouse(Mouse::Move(1, 0), (110, 110), false, t);
        let corner = (0..100).find_map(|_| {
            std::thread::sleep(Duration::from_millis(10));
            (100..400).find(|&x| ink.watch.button_at(x, 100).is_some()).map(|x| (x + 11, 100))
        });
        let corner = corner.expect("a button is shown");
        assert_eq!(c.c.mouse(press, (110, 125), false, t), (None, hidden()), "pressing on the text prepares to drag without takeover");
        assert_eq!(c.c.mouse(release, (110, 125), false, t), (None, hidden()));
        assert_eq!(c.c.mouse(press, corner, true, t), (None, Verdict::default()), "our own clicks never close anything");
        assert_eq!(c.c.mouse(Mouse::Button(1, true), corner, false, t), normal(corner.0, corner.1), "nor does the right button");
        c.c.mouse(Mouse::Button(1, false), corner, false, t);
        assert_eq!(c.c.mouse(press, corner, false, t), (Some(GuardEv::Close("t1".into())), hidden()));
        assert_eq!(c.c.mouse(release, corner, false, t), (None, hidden()), "the program below hears nothing of it");
        assert_eq!(c.c.mouse(release, corner, false, t), (None, Verdict::default()));
        // while the executor has the pointer, the user's press is about something else
        c.c.lease.begin(|| (7, 7), Duration::from_secs(5));
        assert_eq!(c.c.mouse(press, corner, false, t).0, Some(GuardEv::Takeover(Touch::Button, None)));
    }

    #[test]
    fn a_text_mark_can_be_dragged_without_taking_over() {
        use crate::annotate::tests::text;
        let ink = Ink::unseen(|_| ());
        ink.run(text("t1", (100.0, 100.0), "拖我走"));
        ink.watch.wait_for_mark(115, 125);
        let stop = StopButton::default();
        stop.set_all(vec![(Press::Field, [100, 100, 200, 144]), (Press::Ball, [300, 200, 350, 250])]);
        let (mut c, t) = (with(Some(ink.clone()), stop), Instant::now());
        let (press, release) = (Mouse::Button(0, true), Mouse::Button(0, false));
        let hidden = || Verdict { hide: true, warp: None };
        // small hand tremor does not start a drag
        assert_eq!(c.c.mouse(press, (115, 115), false, t), (None, hidden()));
        assert_eq!(c.c.mouse(Mouse::Move(2, -1), (117, 114), false, t), (None, Verdict::default()));
        assert_eq!(c.c.mouse(release, (117, 114), false, t), (None, hidden()));
        // The first move includes the initial offset. Release keeps the final location.
        assert_eq!(c.c.mouse(press, (115, 115), false, t), (None, hidden()));
        assert_eq!(c.c.mouse(Mouse::Move(200, 15), (315, 130), false, t), (None, Verdict::default()));
        assert_eq!(c.c.mouse(Mouse::Move(10, 95), (325, 225), false, t), (None, Verdict::default()));
        assert_eq!(c.c.mouse(release, (325, 225), false, t), (Some(GuardEv::DropMark("t1".into())), hidden()));
        ink.watch.wait_for_mark(325, 225);
        assert!(ink.watch.mark_at(115, 115).is_none());
        // A fast drag can end without an intermediate move.
        assert_eq!(c.c.mouse(press, (325, 225), false, t), (None, hidden()));
        assert_eq!(c.c.mouse(release, (445, 325), false, t), (Some(GuardEv::DropMark("t1".into())), hidden()));
        ink.watch.wait_for_mark(445, 325);
        let area = ink.watch.seen().marks[0].area;
        assert_eq!((area[0], area[1]), (430.0, 310.0));
        assert_eq!(c.c.mouse(press, (115, 115), false, t), (None, Verdict::default()), "the field is uncovered");
        c.c.mouse(release, (115, 115), false, t);
        // clicking elsewhere works normally afterwards
        assert_eq!(c.c.mouse(press, (50, 50), false, t), (Some(GuardEv::Takeover(Touch::Button, Some((50, 50)))), Verdict::default()));
    }

    #[test]
    fn a_text_mark_can_be_dragged_onto_a_negative_coordinate_secondary_screen() {
        use crate::annotate::{Look, Measure, Place, Rf, Shape, Stay};
        struct Dual([Place; 2]);
        impl Measure for Dual {
            fn places(&self) -> Vec<Place> {
                self.0.to_vec()
            }
            fn text(&self, text: &str, font: f32, max_w: f32) -> (f32, f32) {
                crate::annotate::Unseen.text(text, font, max_w)
            }
        }
        impl crate::annotate::Painter for Dual {
            fn show(&mut self, _: &[crate::annotate::Draw], _: Option<Rf>) -> Result<()> {
                Ok(())
            }
        }
        let left = Place { bounds: [-1920.0, 0.0, 0.0, 1080.0], scale: 1.0 };
        let main = Place { bounds: [0.0, 0.0, 1920.0, 1080.0], scale: 1.0 };
        let ink = Ink::start(move || Ok(Box::new(Dual([left, main]))), |_| (), Default::default()).unwrap();
        ink.run(Cmd::Put {
            id: "t".into(),
            shape: Shape::Text((80.0, 200.0)),
            text: "拖去左屏".into(),
            more: false,
            look: Look::default(),
            stay: Stay::Keep,
            answer: true,
            with: None,
            place: main,
        });
        ink.watch.wait_for_mark(95, 215);
        let (mut c, t) = (with_marks(Some(ink.clone())), Instant::now());
        let hidden = || Verdict { hide: true, warp: None };
        assert_eq!(c.c.mouse(Mouse::Button(0, true), (95, 215), false, t), (None, hidden()));
        assert_eq!(c.c.mouse(Mouse::Move(-600, 30), (-505, 245), false, t), (None, Verdict::default()));
        assert_eq!(c.c.mouse(Mouse::Button(0, false), (-505, 245), false, t), (Some(GuardEv::DropMark("t".into())), hidden()));
        assert_eq!(ink.watch.wait_for_mark(-505, 245).id, "t");
        assert!(ink.watch.mark_at(95, 215).is_none());
    }

    #[test]
    fn an_incomplete_hotkey_is_explained_and_never_pauses() {
        let (mut c, t) = (core(), Instant::now());
        let f9 = vk("f9").unwrap();
        assert_eq!(c.key(f9, true, false, t), (Some(GuardEv::Takeover(Touch::Key, None)), false), "plain F9 is for the program in front");
        c.key(0xA2, true, false, t);
        c.key(0xA4, true, false, t);
        assert_eq!(c.key(f9, true, false, t), (Some(GuardEv::Miss { missing: 4, extra: 0 }), false));
        c.key(0xA0, true, false, t);
        c.key(0x5B, true, false, t);
        assert_eq!(c.key(f9, true, false, t).0, Some(GuardEv::Miss { missing: 0, extra: 8 }));
        c.key(0x5B, false, false, t);
        assert_eq!(c.key(f9, true, false, t).0, Some(GuardEv::Toggle));
    }

    #[test]
    fn the_key_to_talk_is_ours_from_press_to_release() {
        let mut c = core();
        let (t, ms, f8) = (Instant::now(), Duration::from_millis, vk("f8").unwrap());
        assert_eq!(c.key(f8, true, false, t), (Some(GuardEv::Takeover(Touch::Key, None)), false), "nobody talks with it while Live listens");
        c.c = c.c.talking_with(vk("f8").map(Hold::Key));
        assert_eq!(c.key(f8, false, false, t), (None, false));
        assert_eq!(c.key(f8, true, false, t), (Some(GuardEv::Talk(true)), true));
        for n in 1..60 {
            assert_eq!(c.key(f8, true, false, t + ms(500 + n * 33)), (None, true), "it repeats while it is down");
        }
        let t = t + ms(2600);
        assert_eq!(c.key(vk("a").unwrap(), true, false, t).0, Some(GuardEv::Takeover(Touch::Key, None)), "other keys mean what they always do");
        assert_eq!(c.key(f8, false, false, t), (Some(GuardEv::Talk(false)), true));
        assert_eq!(c.key(f8, false, false, t), (None, false));
        // nobody saw it go up
        c.key(f8, true, false, t);
        assert_eq!(c.key(f8, true, false, t + ms(9000)), (Some(GuardEv::Talk(true)), true));
        c.key(f8, false, false, t + ms(9100));
        // shift+F8 is for the program in front; but we may be holding shift for the model
        c.key(0xA0, true, false, t);
        assert_eq!(c.key(f8, true, false, t).0, Some(GuardEv::Takeover(Touch::Key, None)));
        c.c.lease.hold_keys(true);
        assert_eq!(c.key(f8, true, false, t), (Some(GuardEv::Talk(true)), true));
        assert_eq!(c.key(f8, false, true, t), (None, false), "the model lets go of its own");
    }

    #[test]
    fn a_key_at_the_right_or_a_side_button_can_be_held_as_well() {
        let (mut c, t, s) = (core(), Instant::now(), Duration::from_millis);
        for (key, left) in [(crate::keys::RIGHT_CTRL, 0xA2), (RIGHT_ALT, 0xA4)] {
            c.c = c.c.talking_with(Some(Hold::Key(key)));
            assert_eq!(c.key(key, true, false, t), (Some(GuardEv::Talk(true)), true));
            assert_eq!(c.key(key, true, false, t + s(600)), (None, true));
            assert_eq!(c.held, 0, "nobody else knows that it is down, so no letter becomes a shortcut");
            assert_eq!(c.key(vk("a").unwrap(), true, true, t), (None, false), "the model types");
            assert_eq!(c.key(key, false, false, t + s(900)), (Some(GuardEv::Talk(false)), true));
            assert_eq!(c.key(left, true, false, t), (None, false), "the one at the left is what it always was");
            c.key(left, false, false, t);
            assert_eq!(c.c.half_of_altgr(0xA2, 0x21D), key == RIGHT_ALT);
            assert!(!c.c.half_of_altgr(0xA2, 0x1D));
        }
        c.c = c.c.talking_with(Some(Hold::Key(MOUSE5)));
        let hidden = |e| (Some(e), Verdict { hide: true, warp: None });
        assert_eq!(c.mouse(Mouse::Button(4, true), false, t), hidden(GuardEv::Talk(true)));
        assert_eq!(c.mouse(Mouse::Button(0, true), false, t).0, Some(GuardEv::Takeover(Touch::Button, Some((0, 0)))));
        c.c.lease.begin(|| (7, 7), Duration::from_secs(5));
        assert_eq!(c.mouse(Mouse::Button(4, false), false, t), hidden(GuardEv::Talk(false)), "also while the pointer is on loan");
        c.c.lease.end();
        assert_eq!(c.mouse(Mouse::Button(4, false), false, t), (None, Verdict::default()));
        assert_eq!(c.mouse(Mouse::Button(3, true), false, t), (Some(GuardEv::Takeover(Touch::Button, Some((0, 0)))), Verdict::default()), "the other one");
        assert_eq!(c.mouse(Mouse::Button(4, true), true, t), (None, Verdict::default()), "the model cannot talk for the user");
    }

    #[test]
    fn modifiers_together_can_be_held_to_talk() {
        let (mut c, t, f9) = (core().c.talking_with(crate::keys::to_hold("ctrl+alt")), Instant::now(), vk("f9").unwrap());
        assert_eq!(c.press((0xA2, 0), true, false, 0, t), (vec![], false, vec![]));
        assert_eq!(c.press((0xA4, 0), true, false, 1, t), (vec![GuardEv::Talk(true)], true, vec![(0xA2, false)]));
        assert_eq!(c.press((vk("a").unwrap(), 0), true, true, 0, t), (vec![], false, vec![]), "the model types");
        assert_eq!(c.press((ESC, 0), true, false, 0, t), (vec![], false, vec![]), "a plain Esc, and the user goes on talking");
        assert_eq!(c.press((0xAF, 0), true, false, 0, t), (vec![], false, vec![]));
        // the hotkey for the session begins with the same two
        assert_eq!(c.press((0xA0, 0), true, false, 0, t), (vec![GuardEv::NoTalk], true, vec![(0xA2, true), (0xA4, true), (0xA0, true)]));
        assert_eq!(c.press((f9, 0), true, false, 7, t), (vec![GuardEv::Toggle], true, vec![]));
        for k in [f9, 0xA0, 0xA4, 0xA2] {
            c.press((k, 0), false, false, 7, t);
        }
        // a shortcut of another program: it is one, and it takes over
        c.press((0xA2, 0), true, false, 0, t);
        c.press((0xA4, 0), true, false, 1, t);
        let a = vk("a").unwrap();
        assert_eq!(c.press((a, 0), true, false, 0, t), (vec![GuardEv::NoTalk, GuardEv::Takeover(Touch::Key, None)], true, vec![(0xA2, true), (0xA4, true), (a, true)]));
        assert_eq!(c.press((a, 0), false, false, 3, t), (vec![], false, vec![]));
    }

    /// The executor goes on while the user talks, so the key may go down in the very moment in which they press Ctrl+C.
    #[test]
    fn a_shortcut_of_our_own_does_not_get_in_the_way_of_talking() {
        let (mut c, t, f8, ctrl) = (core(), Instant::now(), vk("f8").unwrap(), 0xA2);
        c.c = c.c.talking_with(vk("f8").map(Hold::Key));
        c.key(ctrl, true, true, t);
        assert_eq!(c.key(f8, true, false, t), (Some(GuardEv::Talk(true)), true));
        c.key(vk("c").unwrap(), true, true, t);
        c.key(ctrl, false, true, t);
        assert_eq!(c.key(f8, false, false, t), (Some(GuardEv::Talk(false)), true));
        // the user's own Ctrl still makes it a shortcut for the program in front
        c.key(ctrl, true, false, t);
        assert_eq!(c.key(f8, true, false, t).0, Some(GuardEv::Takeover(Touch::Key, None)));
    }

    #[test]
    fn tab_is_a_yes_only_while_the_user_is_asked_and_has_seen_it() {
        let stop = StopButton::default();
        let (mut c, t, ms) = (with(None, stop.clone()), Instant::now(), Duration::from_millis);
        let usual = || (Some(GuardEv::Takeover(Touch::Key, None)), false);
        let long_ago = |c: &Desk| c.c.lease.touched(true, Instant::now() - Duration::from_secs(5));
        let press = |c: &mut Desk, injected, at| {
            let r = c.key(TAB, true, injected, at);
            c.key(TAB, false, injected, at);
            r
        };
        assert_eq!(press(&mut c, false, t), usual(), "nobody asks");
        long_ago(&c);
        stop.asks(Some(t));
        assert_eq!(press(&mut c, false, t + ms(300)), usual(), "pressed for something else, just when the question came up");
        assert_eq!(press(&mut c, false, t + ms(5000)), usual(), "still typing there");
        long_ago(&c);
        assert_eq!(press(&mut c, true, t + ms(5000)), (None, false), "our own is none");
        c.key(0xA4, true, false, t);
        assert_eq!(c.key(TAB, true, false, t + ms(5000)), usual(), "they go to another window");
        c.key(0xA4, false, false, t);
        c.key(TAB, false, false, t);
        long_ago(&c);
        assert_eq!(c.key(TAB, true, false, t + ms(5000)), (Some(GuardEv::Confirm), true));
        assert_eq!(c.key(TAB, true, false, t + ms(5030)), (None, true), "once, however long it is held");
        stop.asks(None);
        assert_eq!((c.key(TAB, true, false, t + ms(5060)), c.key(TAB, false, false, t + ms(5090))), ((None, true), (None, true)), "no other program hears of it");
        assert_eq!(press(&mut c, false, t + ms(6000)), usual());
    }

    #[test]
    fn injected_input_is_ours() {
        let (mut c, t) = (core(), Instant::now());
        assert_eq!(c.key(vk("a").unwrap(), true, true, t), (None, false));
        assert_eq!(c.key(ESC, true, true, t), (None, false));
        assert_eq!(c.key(ESC, true, true, t), (None, false));
        for m in [Mouse::Button(0, true), Mouse::Wheel, Mouse::Move(500, 0)] {
            assert_eq!(c.mouse(m, true, t), (None, Verdict::default()));
        }
    }

    #[test]
    fn moving_is_free_clicking_and_typing_take_over() {
        let (mut c, t) = (core(), Instant::now());
        for _ in 0..50 {
            assert_eq!(c.mouse(Mouse::Move(90, 40), false, t), (None, Verdict::default()));
        }
        assert_eq!(c.mouse(Mouse::Button(0, true), false, t).0, Some(GuardEv::Takeover(Touch::Button, Some((0, 0)))));
        assert_eq!(c.mouse(Mouse::Button(0, false), false, t), (None, Verdict::default()), "letting go is not a second click");
        assert_eq!(c.mouse(Mouse::Wheel, false, t).0, Some(GuardEv::Takeover(Touch::Wheel, Some((0, 0)))));
        assert_eq!(c.key(vk("a").unwrap(), true, false, t), (Some(GuardEv::Takeover(Touch::Key, None)), false));
        assert_eq!(c.key(0xAF, true, false, t), (None, false), "volume");
    }

    #[test]
    fn the_last_touch_is_remembered_but_no_movement() {
        let long = Duration::from_secs(9);
        let used = |c: &Desk| (c.c.lease.just_used(long, Duration::ZERO), c.c.lease.just_used(Duration::ZERO, long));
        let (mut c, t) = (core(), Instant::now());
        c.mouse(Mouse::Move(90, 40), false, t);
        c.mouse(Mouse::Button(0, true), true, t);
        c.key(vk("a").unwrap(), true, true, t);
        assert!(used(&c) == (false, false) && c.c.lease.in_use(long), "neither a movement nor what we do ourselves");
        c.key(vk("a").unwrap(), true, false, t);
        assert_eq!(used(&c), (false, true));
        c.mouse(Mouse::Wheel, false, t);
        assert_eq!(used(&c), (true, true));
        // a button that is let go after a long way counts again
        let mut c = core();
        c.mouse(Mouse::Button(0, false), false, t);
        assert_eq!(used(&c), (true, false));
    }

    #[test]
    fn a_click_during_a_loan_is_hidden_as_a_whole() {
        let (mut c, t) = (core(), Instant::now());
        c.c.lease.begin(|| (7, 7), Duration::from_secs(5));
        let (ev, v) = c.mouse(Mouse::Button(1, true), false, t);
        assert_eq!((ev, v), (Some(GuardEv::Takeover(Touch::Button, None)), Verdict { hide: true, warp: None }));
        assert_eq!(c.c.lease.end(), Some((7, 7)));
        assert!(c.mouse(Mouse::Button(1, false), false, t).1.hide);
        assert!(!c.mouse(Mouse::Button(1, false), false, t).1.hide);
        assert!(!c.mouse(Mouse::Button(1, true), false, t).1.hide, "the next click is a normal one");
    }

    #[test]
    fn while_we_hold_keys_the_user_makes_no_shortcut_by_accident() {
        let (mut c, t) = (core(), Instant::now());
        c.c.lease.hold_keys(true);
        let w = vk("w").unwrap();
        assert_eq!(c.key(w, true, true, t), (None, false), "our own keys go through");
        assert_eq!(c.key(w, true, false, t), (Some(GuardEv::Takeover(Touch::Key, None)), true), "ctrl+w would have closed something");
        // the executor lets go at once, and only this one press is lost
        c.c.lease.hold_keys(false);
        assert_eq!((c.key(w, true, false, t), c.key(w, false, false, t)), ((None, true), (None, true)));
        assert_eq!(c.key(w, true, false, t), (Some(GuardEv::Takeover(Touch::Key, None)), false));
        c.c.lease.hold_keys(true);
        let (ev, v) = c.mouse(Mouse::Button(0, true), false, t);
        assert_eq!((ev, v.hide), (Some(GuardEv::Takeover(Touch::Button, None)), true));
        c.c.lease.hold_keys(false);
        assert!(c.mouse(Mouse::Button(0, false), false, t).1.hide && !c.mouse(Mouse::Button(0, true), false, t).1.hide);
        c.c.lease.hold_keys(true);
        assert!(c.mouse(Mouse::Wheel, false, t).1.hide, "or it would zoom");
    }

    #[test]
    fn double_esc_stops_and_a_single_one_does_nothing() {
        let (mut c, t) = (core(), Instant::now());
        let s = Duration::from_millis;
        assert_eq!(c.key(ESC, true, false, t), (None, false));
        assert_eq!(c.key(ESC, true, false, t + s(900)).0, Some(GuardEv::Stop));
        assert_eq!(c.key(ESC, true, false, t + s(3000)).0, None);
        assert_eq!(c.key(ESC, true, false, t + s(4200)).0, None, "too slow");
    }

    #[test]
    fn own_hotkeys_need_real_keys_and_do_not_leak() {
        let (mut c, t) = (core(), Instant::now());
        for k in [0xA2, 0xA4, 0xA0] {
            assert_eq!(c.key(k, true, false, t), (None, false), "modifiers alone are not a takeover");
        }
        let f9 = vk("f9").unwrap();
        assert_eq!(c.key(f9, true, false, t), (Some(GuardEv::Toggle), true));
        assert_eq!(c.key(f9, true, false, t), (None, true), "auto-repeat");
        assert_eq!(c.key(f9, false, false, t), (None, true));
        assert_eq!(c.key(vk("enter").unwrap(), true, false, t), (Some(GuardEv::Confirm), true));
        c.key(0xA0, false, false, t);
        assert_eq!(c.key(f9, true, false, t), (Some(GuardEv::Miss { missing: 4, extra: 0 }), false), "shift was released");
        let mut c = core();
        for k in [0xA2, 0xA4, 0xA0, f9] {
            c.key(k, true, false, t);
        }
        c.key(0xA2, false, false, t);
        assert_eq!(c.key(f9, true, false, t), (None, true), "the hotkey itself never pauses, even when let go in a strange order");
        let mut c = core();
        for k in [0xA2, 0xA4, 0xA0] {
            c.key(k, true, true, t);
        }
        assert_eq!(c.key(vk("enter").unwrap(), true, true, t), (None, false), "the model cannot confirm for the user");
    }
}
