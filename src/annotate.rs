//! Marks on the screen: circles, boxes, arrows, lines and texts, drawn the way a person draws them, stroke by stroke and
//! letter by letter, corrected in place, carried around and wiped again. Everything here is in desktop pixels; `annotate_window` paints it.
use crate::ease::curve;
use crate::overlay::Tip;
use anyhow::{Context, Result};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub type P = (f32, f32);

/// x0, y0, x1, y1.
pub type Rf = [f32; 4];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rgb(pub u8, pub u8, pub u8);

pub const INK: Rgb = Rgb(124, 92, 255);
/// Behind words, and around the ball that writes them.
pub const PLATE: Rgb = Rgb(8, 9, 11);
const WHITE: Rgb = Rgb(255, 255, 255);
const BLACK: Rgb = Rgb(20, 20, 24);

/// English name, other names, color.
const PALETTE: [(&str, &[&str], Rgb); 10] = [
    ("violet", &["purple", "紫", "蓝紫"], INK),
    ("red", &["红"], Rgb(255, 69, 58)),
    ("orange", &["橙", "橘"], Rgb(255, 149, 0)),
    ("yellow", &["黄"], Rgb(255, 214, 10)),
    ("green", &["绿"], Rgb(48, 209, 88)),
    ("blue", &["蓝"], Rgb(10, 132, 255)),
    ("pink", &["粉", "粉红"], Rgb(255, 55, 145)),
    ("white", &["白"], WHITE),
    ("black", &["黑"], BLACK),
    ("gray", &["grey", "灰"], Rgb(142, 142, 147)),
];

/// What the model may choose from; auto is the usual look, or no change.
pub const COLORS: [&str; 11] = ["auto", "violet", "red", "orange", "yellow", "green", "blue", "pink", "white", "black", "gray"];
pub const PLATES: [&str; 12] = ["auto", "none", "violet", "red", "orange", "yellow", "green", "blue", "pink", "white", "black", "gray"];
pub const SIZES: [&str; 5] = ["auto", "small", "normal", "large", "huge"];
pub const STAYS: [&str; 3] = ["short", "long", "keep"];

/// The color of that name; None for "auto" and anything unknown.
pub fn color(name: &str) -> Option<Rgb> {
    let n = name.trim().to_lowercase();
    let n = n.trim_end_matches('色');
    PALETTE.iter().find(|(en, more, _)| *en == n || more.contains(&n)).map(|p| p.2)
}

/// The background of that name: None for "auto", Some(None) for no background.
pub fn plate(name: &str) -> Option<Option<Rgb>> {
    if name == "none" { Some(None) } else { color(name).map(Some) }
}

pub fn size(name: &str) -> Option<f32> {
    Some(match name {
        "small" => 0.8,
        "normal" => 1.0,
        "large" => 1.45,
        "huge" => 2.1,
        _ => return None,
    })
}

fn color_name(c: Rgb) -> &'static str {
    PALETTE.iter().find(|p| p.2 == c).map_or("dark", |p| p.0)
}

pub fn brightness(c: Rgb) -> f32 {
    0.299 * c.0 as f32 + 0.587 * c.1 as f32 + 0.114 * c.2 as f32
}

/// Letters that can be read on this plate.
fn letters_on(plate: Rgb) -> Rgb {
    if brightness(plate) > 150.0 { BLACK } else { WHITE }
}

/// Roughly how long a mark is meant to be seen. The rest is a matter of feeling: longer texts stay longer, and no two are alike.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Stay {
    #[default]
    Short,
    Long,
    /// Until it is wiped.
    Keep,
}

impl Stay {
    pub fn from_name(n: &str) -> Self {
        match n {
            "long" => Self::Long,
            "keep" => Self::Keep,
            _ => Self::Short,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Short => "short",
            Self::Long => "long",
            Self::Keep => "keep",
        }
    }

    fn time(self, letters: usize, seed: u64) -> Option<Duration> {
        let (base, more) = match self {
            Self::Short => (5.0, 2.5),
            Self::Long => (25.0, 10.0),
            Self::Keep => return None,
        };
        Some(Duration::from_secs_f32(base + more * (0.5 + 0.5 * noise(seed, 9)) + 0.2 * letters as f32))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    /// A loop around the box.
    Circle(Rf),
    Box(Rf),
    Arrow(P, P),
    /// Through these points, smoothed: underlines, ticks, free drawing.
    Line(Vec<P>),
    /// Only text, with its top left corner here.
    Text(P),
}

impl Shape {
    /// Top left corner.
    fn corner(&self) -> P {
        match self {
            Self::Circle(r) | Self::Box(r) => (r[0], r[1]),
            Self::Arrow(a, b) => (a.0.min(b.0), a.1.min(b.1)),
            Self::Line(p) => p.iter().fold((f32::MAX, f32::MAX), |a, p| (a.0.min(p.0), a.1.min(p.1))),
            Self::Text(p) => *p,
        }
    }

    fn shift(&mut self, d: P) {
        let go = |p: &mut P| *p = add(*p, d);
        match self {
            Self::Circle(r) | Self::Box(r) => *r = [r[0] + d.0, r[1] + d.1, r[2] + d.0, r[3] + d.1],
            Self::Arrow(a, b) => {
                go(a);
                go(b);
            }
            Self::Line(p) => p.iter_mut().for_each(go),
            Self::Text(p) => go(p),
        }
    }

    fn rescale(&mut self, anchor: P, ratio: f32) {
        let go = |p: &mut P| *p = rescale_pt(*p, anchor, ratio);
        match self {
            Self::Circle(r) | Self::Box(r) => {
                let (mut a, mut b) = ((r[0], r[1]), (r[2], r[3]));
                go(&mut a);
                go(&mut b);
                *r = [a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1)];
            }
            Self::Arrow(a, b) => {
                go(a);
                go(b);
            }
            Self::Line(p) => p.iter_mut().for_each(go),
            Self::Text(p) => go(p),
        }
    }
}

/// Text size and plate measurements come from DirectWrite on the screen and from a simple rule in tests.
pub trait Measure {
    /// Desktop pixels available to a text on this display, excluding the taskbar.
    fn work_area(&self, bounds: Rf) -> Rf { bounds }

    /// Connected displays on the virtual desktop. Empty when only a mark's own `Place` is known.
    fn places(&self) -> Vec<Place> { vec![] }

    /// Width and height of `text` at `font` pixels, wrapped at `max_w`.
    fn text(&self, text: &str, font: f32, max_w: f32) -> (f32, f32);
    /// Where each letter stands: in which row, and how far it reaches from where the row begins.
    fn letters(&self, text: &str, font: f32, max_w: f32) -> Rc<[(usize, f32)]> {
        let (mut row, mut x) = (0, 0.0);
        text.chars().map(|c| {
            if c == '\n' {
                row += 1;
                return (row - 1, std::mem::take(&mut x));
            }
            let w = self.text(c.encode_utf8(&mut [0; 4]), font, f32::MAX).0;
            if x > 0.0 && x + w > max_w + 0.01 {
                (row, x) = (row + 1, 0.0);
            }
            x += w;
            (row, x)
        }).collect()
    }
}

/// How a mark is to look. None: the usual.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Look {
    pub color: Option<Rgb>,
    /// Some(None): no background at all.
    pub plate: Option<Option<Rgb>>,
    pub size: Option<f32>,
}

impl Look {
    pub fn named(c: &str, p: &str, s: &str) -> Self {
        Self { color: color(c), plate: plate(p), size: size(s) }
    }
}

/// The display a mark is on, so texts stay inside it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub bounds: Rf,
    /// Display scaling, 1.0 at 100 %.
    pub scale: f32,
}

/// Being carried to a new place, which `shape` already says.
#[derive(Clone, Debug)]
struct Slide {
    by: P,
    /// Where our pointer comes from, and where it takes hold, before the move.
    tip: P,
    grab: P,
    /// The pointer sets out, has arrived, and lets go.
    out: Instant,
    start: Instant,
    end: Instant,
}

fn ease(from: Instant, to: Instant, now: Instant) -> f32 {
    let t = (now.saturating_duration_since(from).as_secs_f32() / (to - from).as_secs_f32().max(1e-3)).clamp(0.0, 1.0);
    t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
}

impl Slide {
    fn new(by: P, tip: P, grab: P, out: Instant) -> Self {
        let time = |d: f32| Duration::from_secs_f32(if d < 1.0 { 0.0 } else { (0.09 + 0.17 * d / 1000.0).min(0.38) });
        let start = out + time(dist(tip, grab));
        // carrying something is slower than moving without a load
        let end = start + time(dist((0.0, 0.0), by)) * 2;
        Self { by, tip, grab, out, start, end }
    }

    /// How far from its new place the mark still is.
    fn offset(&self, now: Instant) -> P {
        let t = ease(self.start, self.end, now) - 1.0;
        (self.by.0 * t, self.by.1 * t)
    }

    fn pointer(&self, now: Instant) -> P {
        if now < self.start { lerp(self.tip, self.grab, ease(self.out, self.start, now)) } else { add(add(self.grab, self.by), self.offset(now)) }
    }
}

/// The ball goes on to another text: to this place, from this moment on.
#[derive(Clone, Debug)]
struct Pass {
    next: String,
    to: P,
    at: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum How {
    Faded,
    Wiped,
    /// The user closed it.
    Closed,
    /// Something else is written there now.
    Replaced,
}

#[derive(Clone, Debug)]
pub struct Mark {
    pub id: String,
    pub shape: Shape,
    /// The text itself, or what is written inside a box or circle or on an arrow.
    pub text: String,
    /// Lines, or the letters of a text.
    pub color: Rgb,
    /// Filled background.
    pub plate: Option<Rgb>,
    pub size: f32,
    pub place: Place,
    pub stay: Stay,
    /// An answer to the user, which does not point at anything.
    pub answer: bool,
    /// The mark this text explains; both go when the user closes the text.
    pub with: Option<String>,
    /// Arrows: the ends as they were asked for, and the boxes they are tied to.
    ends: [P; 2],
    ties: [Option<String>; 2],
    /// Texts the ends start from; when one is carried away, its end goes along.
    texts: [Option<String>; 2],
    /// Stable while a streamed line is extended and its drawing timer restarts.
    created: Instant,
    dragged_by: P,
    born: Instant,
    /// How much of the line was already drawn at `born`: a line can get longer while it is being drawn.
    pen0: f32,
    /// What could be read when the text last changed, at `typed_at`: the part that differs is wiped, then the new part is written.
    was: String,
    typed_at: Instant,
    /// How it is being written: from this moment on, when so many letters are there, so many come each second; the newest last.
    runs: Vec<(Instant, f32, f32)>,
    /// Since when the ball that writes it is there, and whether it came from somewhere.
    ball: (Instant, bool),
    /// It was so far outside, and has been on its way back to the words since then.
    back: Option<(f32, Instant)>,
    passes: Option<Pass>,
    /// Our pointer was the ball, and is a pointer again.
    left: bool,
    /// There is more of the text to come.
    more: bool,
    /// Since when all of it is known.
    whole: Instant,
    /// At the edge of the screen a text that gets longer has to make room for itself. So far it has still to go, and since when.
    room: Option<(P, Instant)>,
    /// Pixels of a tall text above the reading area.
    scroll: f32,
    /// Moved across screens by the user, so it is no longer confined to a single display.
    roams: bool,
    /// Scrolled vertically during the current drag gesture.
    scrolled: bool,
    slide: Option<Slide>,
    dragging: bool,
    gone: Option<Instant>,
    how: How,
    /// Already on the list of texts that are gone.
    noted: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Draw {
    Fill { rect: Rf, ellipse: bool, color: Rgb, alpha: f32 },
    Stroke { points: Vec<P>, width: f32, color: Rgb, alpha: f32 },
    Text { area: Rf, text: String, font: f32, pad: P, center: bool, color: Rgb, plate: Option<Rgb>, alpha: f32 },
    /// A text of its own, from this corner on; its rows end after `wide`.
    Words { text: String, at: P, font: f32, wide: f32, color: Rgb, plate: Option<Plate>, alpha: f32, upto: Option<Upto>, ball: Option<Ball>, clip: Rf },
}

/// What is behind a text, with round corners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plate {
    pub rect: Rf,
    pub round: f32,
    pub color: Rgb,
}

/// So far a text is written: up to here in the row between these heights, and all rows above. `below`: those below are there as well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Upto {
    pub x: f32,
    pub row: [f32; 2],
    pub below: bool,
}

/// The ball that writes, and the ring around it, which runs together with a plate that is as near as `neck`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ball {
    pub at: P,
    pub ring: f32,
    pub white: f32,
    pub neck: f32,
    pub dark: Rgb,
    pub alpha: f32,
}

const ERASE: Duration = Duration::from_millis(300);
const FADE: Duration = Duration::from_millis(700);
/// Pen speed in pixels per second at 100 %.
const PEN: f32 = 1700.0;
const LETTERS_PER_S: f32 = 76.0;
/// Long text is written faster rather than taking long.
const MAX_WRITE: f32 = 1.0;
/// How long it takes to make room.
const MAKES_ROOM: Duration = Duration::from_millis(200);
/// Letters are wiped faster than they are written.
const WIPED_PER_S: f32 = 90.0;
const MAX_WIPE: f32 = 0.35;
pub const FONT: f32 = 18.0;
const TEXT_W: f32 = 560.0;

// The ball that writes. All lengths as a part of the size of the letters, all times in seconds.
/// A row of a text, what is behind a single one, and the room at its sides.
pub const ROWS: f32 = 1.9;
const HIGH: f32 = 2.2;
const SIDE: f32 = 0.7;
/// From the middle: the white ball, the dark ring around it, and the dark dot both are when there is nothing to write.
const BALL: f32 = 0.42;
const RING: f32 = 0.67;
const DOT: f32 = 0.39;
const NECK: f32 = 0.5;
/// It runs so far ahead of the letters, and what is behind them ends so far ahead of it.
const AHEAD: f32 = 0.5;
const SPARE: f32 = 0.92;
/// So long our pointer flies to where a text begins; the white ball grows in it, or in a dot that was not there before; then the first letter comes.
pub const COMES: f32 = 0.13;
const GROWS: [f32; 2] = [0.15, 0.09];
const AGAIN: f32 = 0.11;
/// The ring opens and lets the words out, and one more row opens.
const OPENS: f32 = 0.06;
/// Where no more words are known it waits a moment, slips out beside them, and is back quickly. In the end it is a dot that goes.
const WAITS: f32 = 0.12;
const SLIPS: f32 = 0.23;
const BACK: f32 = 0.09;
const HIDES: f32 = 0.09;
/// To the next text it goes from here if this one is finished so soon.
const FLIES: f32 = 0.4;
const SOON: f32 = 0.35;

const EVEN: [f32; 4] = [0.45, 0.0, 0.55, 1.0];
const AWAY: [f32; 4] = [0.7, 0.0, 0.3, 1.0];
const DOWN: [f32; 4] = [0.55, 0.0, 0.5, 1.0];
const OFF: [f32; 4] = [0.9, 0.0, 0.55, 0.75];

fn secs(s: f32) -> Duration {
    Duration::from_micros((s * 1e6).round() as u64)
}

/// How much of `long` seconds is over, on a curve.
fn far(by: [f32; 4], from: Instant, long: f32, now: Instant) -> f32 {
    curve(by, (now.saturating_duration_since(from).as_secs_f32() / long).min(1.0))
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
/// Edges of diagram boxes closer than this are meant to line up, and arrow ends this close to a box are meant to touch it.
const ALIGN: f32 = 14.0;
const NEAR: f32 = 28.0;
/// The button that closes a mark: its radius, and how long it stays after the mouse has left.
const BUTTON: f32 = 11.0;
const LINGER: Duration = Duration::from_millis(700);
/// Texts that are gone are remembered this long, and this many of them.
const MEMORY: Duration = Duration::from_secs(600);
const MEMORIES: usize = 12;

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Repeatable wobble in -1..1, so a mark looks the same in every frame.
fn noise(seed: u64, k: u64) -> f32 {
    (splitmix(seed ^ k.wrapping_mul(0x2545_f491_4f6c_dd1d)) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

fn seed(id: &str) -> u64 {
    id.bytes().fold(1469598103934665603u64, |h, b| (h ^ b as u64).wrapping_mul(1099511628211))
}

fn add(a: P, b: P) -> P {
    (a.0 + b.0, a.1 + b.1)
}

fn dist(a: P, b: P) -> f32 {
    (b.0 - a.0).hypot(b.1 - a.1)
}

fn len(pts: &[P]) -> f32 {
    pts.windows(2).map(|w| dist(w[0], w[1])).sum()
}

fn lerp(a: P, b: P, t: f32) -> P {
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

fn grow(r: Rf, by: f32) -> Rf {
    [r[0] - by, r[1] - by, r[2] + by, r[3] + by]
}

pub fn holds(r: &Rf, p: P) -> bool {
    (r[0]..r[2]).contains(&p.0) && (r[1]..r[3]).contains(&p.1)
}

pub fn intersection(a: Rf, b: Rf) -> Option<Rf> {
    let r = [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])];
    (r[0] < r[2] && r[1] < r[3]).then_some(r)
}

fn rescale_pt(p: P, anchor: P, ratio: f32) -> P {
    (anchor.0 + (p.0 - anchor.0) * ratio, anchor.1 + (p.1 - anchor.1) * ratio)
}

fn closest_on_segment(p: P, a: P, b: P) -> P {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let d2 = dx * dx + dy * dy;
    if d2 <= 1e-6 {
        return a;
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / d2).clamp(0.0, 1.0);
    (a.0 + dx * t, a.1 + dy * t)
}

fn dist2(a: P, b: P) -> f32 {
    (b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)
}

/// All displays known to `m`, falling back to `current` in single-screen or synthetic-bounds tests.
fn screens_for(m: &dyn Measure, current: Place) -> Vec<Place> {
    let all = m.places();
    if all.is_empty() || cfg!(test) && !all.iter().any(|p| p.bounds == current.bounds) {
        vec![current]
    } else {
        all
    }
}

/// The display containing `p`, or the nearest one if `p` lies outside every monitor.
fn place_at(screens: &[Place], current: Place, p: P) -> Place {
    if let Some(&s) = screens.iter().find(|s| holds(&s.bounds, p)) {
        return s;
    }
    let away = |b: Rf| {
        let dx = (b[0] - p.0).max(0.0).max(p.0 - b[2]);
        let dy = (b[1] - p.1).max(0.0).max(p.1 - b[3]);
        dx * dx + dy * dy
    };
    screens
        .iter()
        .copied()
        .min_by(|a, b| away(a.bounds).total_cmp(&away(b.bounds)).then_with(|| (*b == current).cmp(&(*a == current))))
        .unwrap_or(current)
}

/// Clamp the top-left corner `want` of a `(w, h)` box across all connected displays and their shared seams.
fn clamp_across_screens(screens: &[Place], m: &dyn Measure, text_margin: bool, want: P, (w, h): P) -> P {
    if screens.is_empty() {
        return want;
    }
    let usable = |s: &Place| -> Rf {
        if text_margin {
            let b = m.work_area(s.bounds);
            let e = BUTTON * s.scale;
            [b[0] + e, b[1] + e, (b[2] - e).max(b[0] + e), (b[3] - e).max(b[1] + e)]
        } else {
            s.bounds
        }
    };
    let units: Vec<(Rf, Rf, Rf)> = screens
        .iter()
        .map(|s| {
            let u = usable(s);
            (s.bounds, u, [u[0], u[1], (u[2] - w).max(u[0]), (u[3] - h).max(u[1])])
        })
        .collect();
    let clamp_r = |r: Rf, p: P| (p.0.clamp(r[0], r[2]), p.1.clamp(r[1], r[3]));
    if units.len() == 1 {
        return clamp_r(units[0].2, want);
    }

    let mut bridged_x = vec![false; units.len()];
    let mut bridged_y = vec![false; units.len()];
    let mut h_pairs = vec![];
    let mut v_pairs = vec![];
    for i in 0..units.len() {
        for j in 0..units.len() {
            if i == j {
                continue;
            }
            let (ri, ui, _) = units[i];
            let (rj, uj, _) = units[j];
            if (-2.0..=64.0).contains(&(rj[0] - ri[2])) && ri[1].max(rj[1]) < ri[3].min(rj[3]) {
                h_pairs.push((i, j));
                if uj[2] - ui[0] > ui[2] - ui[0] && ui[2] - ui[0] < w {
                    bridged_x[i] = true;
                }
                if uj[2] - ui[0] > uj[2] - uj[0] && uj[2] - uj[0] < w {
                    bridged_x[j] = true;
                }
            }
            if (-2.0..=64.0).contains(&(rj[1] - ri[3])) && ri[0].max(rj[0]) < ri[2].min(rj[2]) {
                v_pairs.push((i, j));
                if uj[3] - ui[1] > ui[3] - ui[1] && ui[3] - ui[1] < h {
                    bridged_y[i] = true;
                }
                if uj[3] - ui[1] > uj[3] - uj[1] && uj[3] - uj[1] < h {
                    bridged_y[j] = true;
                }
            }
        }
    }

    let mut best: Option<P> = None;
    let mut consider = |c: P| {
        if best.is_none_or(|b| dist2(c, want) < dist2(b, want)) {
            best = Some(c);
        }
    };

    for (idx, &(_, _, b)) in units.iter().enumerate() {
        if !bridged_x[idx] && !bridged_y[idx] {
            let c = clamp_r(b, want);
            if c == want {
                return want;
            }
            consider(c);
        }
    }

    for &(i, j) in &h_pairs {
        let (_, ui, bi) = units[i];
        let (_, uj, bj) = units[j];
        let x0 = if ui[2] - ui[0] < w { ui[0] } else { bi[2] };
        let x1 = if uj[2] - uj[0] < w { (uj[2] - w).max(ui[0]) } else { bj[0].min((uj[2] - w).max(x0)) };
        let (x0, x1) = (x0.min(x1), x0.max(x1));
        if (x0..=x1).contains(&want.0) {
            let t = if x1 > x0 { (want.0 - x0) / (x1 - x0) } else { 0.5 };
            let (y0, y1) = (mix(bi[1], bj[1], t), mix(bi[3], bj[3], t));
            if (y0..=y1).contains(&want.1) {
                return want;
            }
        }
        consider(closest_on_segment(want, (x0, bi[1]), (x1, bj[1])));
        consider(closest_on_segment(want, (x0, bi[3]), (x1, bj[3])));
        consider(closest_on_segment(want, (x0, bi[1]), (x0, bi[3])));
        consider(closest_on_segment(want, (x1, bj[1]), (x1, bj[3])));
    }

    for &(i, j) in &v_pairs {
        let (_, ui, bi) = units[i];
        let (_, uj, bj) = units[j];
        let y0 = if ui[3] - ui[1] < h { ui[1] } else { bi[3] };
        let y1 = if uj[3] - uj[1] < h { (uj[3] - h).max(ui[1]) } else { bj[1].min((uj[3] - h).max(y0)) };
        let (y0, y1) = (y0.min(y1), y0.max(y1));
        if (y0..=y1).contains(&want.1) {
            let t = if y1 > y0 { (want.1 - y0) / (y1 - y0) } else { 0.5 };
            let (x0, x1) = (mix(bi[0], bj[0], t), mix(bi[2], bj[2], t));
            if (x0..=x1).contains(&want.0) {
                return want;
            }
        }
        consider(closest_on_segment(want, (bi[0], y0), (bj[0], y1)));
        consider(closest_on_segment(want, (bi[2], y0), (bj[2], y1)));
        consider(closest_on_segment(want, (bi[0], y0), (bi[2], y0)));
        consider(closest_on_segment(want, (bj[0], y1), (bj[2], y1)));
    }

    // 4-way corner where two horizontal pairs stack vertically.
    for &(tl, tr) in &h_pairs {
        for &(bl, br) in &h_pairs {
            if v_pairs.contains(&(tl, bl)) && v_pairs.contains(&(tr, br)) {
                let (btl, btr, bbl, bbr) = (units[tl].2, units[tr].2, units[bl].2, units[br].2);
                let cx0 = btl[2].min(bbl[2]);
                let cx1 = btr[0].max(bbr[0]);
                let cy0 = btl[3].min(btr[3]);
                let cy1 = bbl[1].max(bbr[1]);
                if cx0 <= cx1 && cy0 <= cy1 {
                    let c = clamp_r([cx0, cy0, cx1, cy1], want);
                    if c == want {
                        return want;
                    }
                    consider(c);
                }
            }
        }
    }

    best.unwrap_or(want)
}

/// Points along a-b every `step` pixels, a included, b excluded.
fn along(a: P, b: P, step: f32, out: &mut Vec<P>) {
    let n = (dist(a, b) / step).ceil().max(1.0) as usize;
    out.extend((0..n).map(|i| lerp(a, b, i as f32 / n as f32)));
}

/// Catmull-Rom through the points.
fn smooth(pts: &[P], step: f32) -> Vec<P> {
    if pts.len() < 3 {
        let mut out = vec![];
        if let [a, b] = pts {
            along(*a, *b, step, &mut out);
        }
        out.extend(pts.last());
        return out;
    }
    let mut out = vec![];
    for i in 0..pts.len() - 1 {
        let (p0, p1, p2) = (pts[i.saturating_sub(1)], pts[i], pts[i + 1]);
        let p3 = pts[(i + 2).min(pts.len() - 1)];
        let n = (dist(p1, p2) / step).ceil().max(1.0) as usize;
        for k in 0..n {
            let t = k as f32 / n as f32;
            let (t2, t3) = (t * t, t * t * t);
            let f = |a: f32, b: f32, c: f32, d: f32| 0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2 + (3.0 * b - a - 3.0 * c + d) * t3);
            out.push((f(p0.0, p1.0, p2.0, p3.0), f(p0.1, p1.1, p2.1, p3.1)));
        }
    }
    out.extend(pts.last());
    out
}

/// How many characters stay when `old` turns into `new`: at the start, and at the end, where only whole lines count,
/// because a person wipes a line from the mistake to its end.
fn kept(old: &str, new: &str) -> (usize, usize) {
    let (a, b): (Vec<&str>, Vec<&str>) = (old.split('\n').collect(), new.split('\n').collect());
    let lines = a.iter().rev().zip(b.iter().rev()).take_while(|(x, y)| x == y).count();
    let mut tail = a[a.len() - lines..].iter().map(|l| l.chars().count() + 1).sum::<usize>().saturating_sub(1);
    let (a, b): (Vec<char>, Vec<char>) = (old.chars().collect(), new.chars().collect());
    // the line break before the lines that stay belongs to them
    if lines > 0 && a[..a.len() - tail].last() == Some(&'\n') && b[..b.len() - tail].last() == Some(&'\n') {
        tail += 1;
    }
    let head = a[..a.len() - tail].iter().zip(&b[..b.len() - tail]).take_while(|(x, y)| x == y).count();
    (head, tail)
}

/// Letters per second, if so many are to be written.
fn speed(letters: f32) -> f32 {
    LETTERS_PER_S.max(letters / MAX_WRITE)
}

/// The first `n` characters of a piece between lines that stay; a line break at its end is always there, so those lines keep their place.
fn part(piece: &[char], n: usize) -> String {
    match piece.split_last() {
        Some(('\n', rest)) if n > 0 => rest.iter().take(n).chain(&['\n']).collect(),
        _ => piece.iter().take(n).collect(),
    }
}

impl Mark {
    pub fn new(id: &str, shape: Shape, text: &str, look: Look, place: Place, now: Instant) -> Self {
        let lines = !matches!(shape, Shape::Text(_));
        // a box or circle with words in it belongs to a diagram and gets a background; one without goes around something
        let auto = if lines && text.is_empty() || matches!(shape, Shape::Line(_) | Shape::Arrow(..)) { None } else { Some(PLATE) };
        let plate = look.plate.unwrap_or(auto);
        let color = look.color.unwrap_or(match plate {
            _ if lines => INK,
            Some(p) => letters_on(p),
            None => WHITE,
        });
        let ends = if let Shape::Arrow(a, b) = shape { [a, b] } else { [(0.0, 0.0); 2] };
        let mut m = Self {
            id: id.into(),
            shape,
            text: text.into(),
            color,
            plate,
            size: look.size.unwrap_or(1.0),
            place,
            stay: Stay::Keep,
            answer: false,
            with: None,
            ends,
            ties: [None, None],
            texts: [None, None],
            created: now,
            dragged_by: (0.0, 0.0),
            born: now,
            pen0: 0.0,
            was: String::new(),
            typed_at: now,
            runs: vec![],
            ball: (now, false),
            back: None,
            passes: None,
            left: false,
            more: false,
            whole: now,
            room: None,
            scroll: 0.0,
            roams: false,
            scrolled: false,
            slide: None,
            dragging: false,
            gone: None,
            how: How::Faded,
            noted: false,
        };
        if lines {
            // first the shape, then the words in it
            m.typed_at = now + m.duration();
        } else {
            m.typed_at = now + secs(COMES + AGAIN);
        }
        m.begin();
        m
    }

    fn scale(&self) -> f32 {
        self.place.scale
    }

    /// Not on its way out, although it may already be known when it will go.
    fn live(&self, now: Instant) -> bool {
        self.gone.is_none_or(|g| g > now)
    }

    fn is_text(&self) -> bool {
        matches!(self.shape, Shape::Text(_))
    }

    /// Part of a diagram rather than pointing at something on the screen.
    fn drawn_thing(&self) -> bool {
        matches!(self.shape, Shape::Circle(_) | Shape::Box(_)) && (self.plate.is_some() || !self.text.is_empty())
    }

    /// Points at something on the screen, so it means nothing once that has moved away.
    fn points_at_something(&self) -> bool {
        !self.answer && !self.drawn_thing() && !self.ties.iter().all(Option::is_some)
    }

    /// The place on the screen it points at.
    fn aim(&self) -> Option<Rf> {
        let s = self.scale();
        match &self.shape {
            _ if !self.points_at_something() => None,
            Shape::Circle(r) | Shape::Box(r) => Some(*r),
            // what an arrow means lies ahead of its tip
            Shape::Arrow(a, b) if self.ties[1].is_none() => {
                let c = lerp(*a, *b, 1.0 + 22.0 * s / dist(*a, *b).max(1.0));
                Some([c.0 - 36.0 * s, c.1 - 22.0 * s, c.0 + 36.0 * s, c.1 + 22.0 * s])
            }
            Shape::Line(p) => {
                let r = p.iter().fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |r, p| [r[0].min(p.0), r[1].min(p.1), r[2].max(p.0), r[3].max(p.1)]);
                // a line under words means the words
                Some(if r[3] - r[1] < 24.0 * s { [r[0], r[1] - 30.0 * s, r[2], r[3]] } else { r })
            }
            _ => None,
        }
    }

    fn width(&self) -> f32 {
        if matches!(self.shape, Shape::Line(_)) { 3.5 * self.scale() * self.size } else { 4.0 * self.scale() * self.size }
    }

    /// The exponent of a circle's outline |x|^n + |y|^n = 1. Around something small it is an ellipse; around something large
    /// that would run far into what is next to it, so the loop gets flatter sides and tighter corners.
    fn roundness(&self) -> f32 {
        match &self.shape {
            Shape::Circle(r) if self.plate.is_none() => 2.0 + 2.0 * (((r[2] - r[0]).max(r[3] - r[1]) / self.scale() - 50.0) / 130.0).clamp(0.0, 1.0),
            _ => 2.0,
        }
    }

    /// The line around a circle or box, with the room the pen leaves.
    fn outline(&self) -> Option<Rf> {
        let s = self.scale();
        match &self.shape {
            Shape::Box(r) => Some(grow(*r, 6.0 * s)),
            // a loop through the corners that is equally far from all four sides, and a bit more so that it looks drawn
            Shape::Circle(r) => {
                let (n, a, b) = (self.roundness(), ((r[2] - r[0]) / 2.0).max(1.0), ((r[3] - r[1]) / 2.0).max(1.0));
                let (mut lo, mut hi) = (0.0, a.max(b));
                for _ in 0..16 {
                    let m = (lo + hi) / 2.0;
                    let crosses = (a / (a + m)).powf(n) + (b / (b + m)).powf(n) > 1.0;
                    (lo, hi) = if crosses { (m, hi) } else { (lo, m) };
                }
                Some(grow(*r, hi + 8.0 * s))
            }
            _ => None,
        }
    }

    /// Every stroke of the finished mark, in drawing order.
    pub fn strokes(&self) -> Vec<Vec<P>> {
        let (s, sd) = (self.scale(), seed(&self.id));
        match &self.shape {
            Shape::Circle(_) => {
                let o = self.outline().expect("a circle has one");
                let (cx, cy, rx, ry) = ((o[0] + o[2]) / 2.0, (o[1] + o[3]) / 2.0, (o[2] - o[0]) / 2.0, (o[3] - o[1]) / 2.0);
                let (a0, sweep) = (-2.0 + 0.3 * noise(sd, 1), std::f32::consts::TAU + 0.35 + 0.1 * noise(sd, 2));
                let (f1, f2) = (noise(sd, 3) * 3.0, noise(sd, 4) * 3.0);
                let n = ((rx + ry) * std::f32::consts::PI / 4.0).max(48.0) as usize;
                let (e, loose) = (self.roundness(), (100.0 * self.scale() / rx.max(ry)).min(1.0));
                // the loop opens a little, so start and end do not meet exactly
                vec![(0..=n)
                    .map(|i| {
                        let t = i as f32 / n as f32;
                        let a = a0 + sweep * t;
                        let k = 1.0 + loose * (0.02 * (2.0 * a + f1).sin() + 0.01 * (5.0 * a + f2).sin() + 0.04 * (t - 0.5));
                        let k = k / (a.cos().abs().powf(e) + a.sin().abs().powf(e)).powf(1.0 / e);
                        (cx + rx * k * a.cos(), cy + ry * k * a.sin())
                    })
                    .collect()]
            }
            Shape::Box(_) => {
                let [x0, y0, x1, y1] = self.outline().expect("a box has one");
                let j = |k| noise(sd, k) * 1.5 * s;
                let corners = [(x0 - 5.0 * s, y0 + j(1)), (x1 + j(2), y0 + j(3)), (x1 + j(4), y1 + j(5)), (x0 + j(6), y1 + j(7)), (x0 + j(8), y0 - 4.0 * s)];
                let mut out = vec![];
                for w in corners.windows(2) {
                    along(w[0], w[1], 6.0 * s, &mut out);
                }
                out.push(corners[4]);
                vec![out]
            }
            Shape::Arrow(a, b) => {
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                let l = dx.hypot(dy).max(1.0);
                // between two boxes of a diagram an arrow is nearly straight
                let bend = if self.ties.iter().all(Option::is_some) { 0.012 } else { 0.07 } * l * if noise(sd, 1) < 0.0 { -1.0 } else { 1.0 };
                let c = ((a.0 + b.0) / 2.0 - dy / l * bend, (a.1 + b.1) / 2.0 + dx / l * bend);
                let n = (l / (5.0 * s)).ceil().max(8.0) as usize;
                let shaft: Vec<P> = (0..=n)
                    .map(|i| {
                        let t = i as f32 / n as f32;
                        lerp(lerp(*a, c, t), lerp(c, *b, t), t)
                    })
                    .collect();
                // the head follows the direction the shaft arrives in
                let (tx, ty) = (b.0 - c.0, b.1 - c.1);
                let tl = tx.hypot(ty).max(1.0);
                let (ux, uy) = (tx / tl, ty / tl);
                let hl = (0.28 * l).clamp(12.0 * s, 26.0 * s);
                let wing = |side: f32| {
                    let (c, sn) = (0.45f32.cos(), 0.45f32.sin() * side);
                    (b.0 - hl * (ux * c - uy * sn), b.1 - hl * (uy * c + ux * sn))
                };
                let mut head = vec![];
                along(wing(1.0), *b, 4.0 * s, &mut head);
                along(*b, wing(-1.0), 4.0 * s, &mut head);
                head.push(wing(-1.0));
                vec![shaft, head]
            }
            Shape::Line(pts) => vec![smooth(pts, 4.0 * s)],
            Shape::Text(_) => vec![],
        }
    }

    /// How long drawing what is still missing at `born` takes.
    fn duration(&self) -> Duration {
        let l = self.strokes().iter().map(|s| len(s)).sum::<f32>() - self.pen0;
        let (lo, hi) = match self.shape {
            Shape::Circle(_) => (0.26, 0.52),
            Shape::Box(_) => (0.30, 0.60),
            Shape::Arrow(..) => (0.22, 0.45),
            Shape::Line(_) if self.pen0 > 0.0 => (0.01, 0.90),
            Shape::Line(_) => (0.12, 0.90),
            Shape::Text(_) => return Duration::ZERO,
        };
        Duration::from_secs_f32((l / (PEN * self.scale())).clamp(lo, hi))
    }

    /// Length of the line drawn at `now`.
    fn drawn(&self, now: Instant) -> f32 {
        let t = (now.saturating_duration_since(self.born).as_secs_f32() / self.duration().as_secs_f32().max(1e-3)).clamp(0.0, 1.0);
        // the pen speeds up and slows down, but does not stop in the middle of a line that goes on
        let t = if self.pen0 > 0.0 { t } else { t * t * (3.0 - 2.0 * t) };
        let all: f32 = self.strokes().iter().map(|s| len(s)).sum();
        self.pen0 + t * (all - self.pen0)
    }

    /// Seconds for wiping what no longer fits, and how many letters have to be written then.
    fn pace(&self) -> (f32, usize) {
        let (head, tail) = kept(&self.was, &self.text);
        let (old, new) = (self.was.chars().count() - head - tail, self.text.chars().count() - head - tail);
        ((old as f32 / WIPED_PER_S).min(MAX_WIPE), new)
    }

    /// The text is a different one from `typed_at` on.
    fn begin(&mut self) {
        let (wiping, letters) = self.pace();
        self.runs = vec![(self.typed_at + secs(wiping), 0.0, speed(letters as f32))];
    }

    fn run(&self) -> (Instant, f32, f32) {
        *self.runs.last().expect("there is always one")
    }

    /// So many letters have been written, or would have been if there were more.
    fn written(&self, now: Instant) -> f32 {
        let i = self.runs.partition_point(|r| r.0 <= now);
        let (from, done, rate) = self.runs[i.max(1) - 1];
        let n = done + now.saturating_duration_since(from).as_secs_f32() * rate;
        self.runs.get(i).map_or(n, |next| n.min(next.1))
    }

    /// When this one of the new letters begins to be written.
    fn when(&self, letter: usize) -> Instant {
        let (from, done, rate) = *self.runs.iter().rev().find(|r| r.1 <= letter as f32).unwrap_or(&self.runs[0]);
        from + secs((letter as f32 - done).max(0.0) / rate)
    }

    /// The text that can be read at `now`.
    pub fn visible(&self, now: Instant) -> String {
        let (old, new): (Vec<char>, Vec<char>) = (self.was.chars().collect(), self.text.chars().collect());
        let (head, tail) = kept(&self.was, &self.text);
        let (wiping, _) = self.pace();
        let t = now.saturating_duration_since(self.typed_at).as_secs_f32();
        let middle = if t < wiping {
            let piece = &old[head..old.len() - tail];
            part(piece, piece.len() - (t / wiping * piece.len() as f32) as usize)
        } else {
            part(&new[head..new.len() - tail], self.written(now) as usize)
        };
        new[..head].iter().collect::<String>() + &middle + &new[new.len() - tail..].iter().collect::<String>()
    }

    /// The same while it is a text of its own, with what the ball is about to pass: the words, how many of their letters are there, and whether
    /// that is not at their end, so that others stand below.
    fn there(&self, now: Instant) -> (String, f32, bool) {
        let (head, tail) = kept(&self.was, &self.text);
        let (wiping, letters) = self.pace();
        let t = now.saturating_duration_since(self.typed_at).as_secs_f32();
        let (all, n) = if t < wiping {
            let old = self.was.chars().count() - head - tail;
            (&self.was, old as f32 * (1.0 - t / wiping))
        } else {
            (&self.text, self.written(now).min(letters as f32))
        };
        if tail == 0 {
            return (all.clone(), head as f32 + n, false);
        }
        let all: Vec<char> = all.chars().collect();
        let text = all[..head].iter().collect::<String>() + &part(&all[head..all.len() - tail], n.ceil() as usize) + &all[all.len() - tail..].iter().collect::<String>();
        (text, head as f32 + n, true)
    }

    /// When the last letter is written, the last line drawn and the mark in its place.
    fn finished_at(&self) -> Instant {
        let (from, done, rate) = self.run();
        let written = (self.born + self.duration()).max(from + secs((self.pace().1 as f32 - done).max(0.0) / rate));
        self.slide.as_ref().map_or(written, |s| written.max(s.end))
    }

    /// When the ball leaves the words: at once after the last one, or a moment later if more may come.
    fn slips_at(&self) -> Instant {
        let end = self.finished_at();
        let late = end + secs(WAITS);
        if self.more { late } else { end.max(self.whole.min(late)) }
    }

    /// When it has nothing to do with this text any more.
    fn over(&self) -> Instant {
        self.passes.as_ref().map_or((self.slips_at() + secs(SLIPS)).max(self.whole), |p| p.at)
    }

    /// The ball is at this text.
    fn has_ball(&self, now: Instant) -> bool {
        self.is_text() && self.live(now) && (self.more || now < self.over() || self.passes.as_ref().is_some_and(|p| now < p.at + secs(FLIES)))
    }

    /// How far it has got on its way from the words to beside them.
    fn out(&self, now: Instant) -> f32 {
        match self.back {
            Some((k, t)) if now < t + secs(BACK) => k * (1.0 - far(AWAY, t, BACK, now)),
            _ => far(AWAY, self.slips_at(), SLIPS, now),
        }
    }

    /// Decide when it goes, counted from when it is finished.
    fn schedule(&mut self) {
        self.gone = self.stay.time(self.text.chars().count(), seed(&self.id)).map(|t| self.finished_at() + t);
    }

    /// Attention was just drawn to it, so it stays a little longer.
    fn linger(&mut self, now: Instant) {
        self.gone = self.gone.map(|g| g.max(now + Duration::from_secs(5)));
    }

    /// Set the text. More of the text that is being written just goes on; otherwise what differs is wiped and written again.
    fn write(&mut self, new: &str, now: Instant) -> bool {
        if self.text == new {
            return false;
        }
        let here = if self.is_text() { now >= self.ball.0 && (self.more || now < self.over()) } else { now < self.finished_at() };
        let (begun, out) = (now >= self.typed_at, self.out(now));
        // beside the words it first has to come back
        let from = if self.is_text() && here && begun && out > 0.0 {
            self.back = Some((out, now));
            now + secs(BACK)
        } else {
            now
        };
        (self.passes, self.left) = (None, false);
        if new.starts_with(self.text.as_str()) && (here || !begun) {
            let (start, done, _) = self.run();
            let done = if start > now { done } else { self.written(now).min(self.pace().1 as f32) };
            self.text = new.to_string();
            let run = (from.max(start), done, speed(self.pace().1 as f32 - done));
            if start > now {
                self.runs.pop();
            }
            self.runs.push(run);
            return true;
        }
        let was = self.visible(now);
        if here || !self.is_text() {
            self.typed_at = if begun { from } else { self.typed_at };
        } else if begun {
            self.ball = (now, false);
            self.typed_at = now + secs(COMES + AGAIN);
        }
        (self.was, self.text) = (was, new.to_string());
        self.begin();
        true
    }

    /// Where the rows of a text of its own end.
    fn wide(&self, m: &dyn Measure) -> f32 {
        let b = m.work_area(self.place.bounds);
        let free = b[2] - b[0] - 2.0 * (BUTTON + SIDE * FONT * self.size) * self.scale();
        (TEXT_W * self.scale() * self.size.max(1.0)).min(free.max(1.0))
    }


    /// A short text slides inside the viewport. For a tall one the two limits
    /// exchange places: the first row can reach the top and the last row the bottom.
    fn text_limits(&self, m: &dyn Measure, x: f32, w: f32, h: f32) -> (f32, f32, f32) {
        let (b, edge) = (m.work_area(self.place.bounds), BUTTON * self.scale());
        let x = x.clamp(b[0] + edge, (b[2] - edge - w).max(b[0] + edge));
        (x, b[1] + edge, b[3] - edge - h)
    }

    fn roaming(&self, now: Instant) -> bool {
        self.roams || self.slide.as_ref().is_some_and(|s| now < s.end)
    }

    fn text_box(&self, now: Instant, m: &dyn Measure) -> (P, f32, P) {
        let font = FONT * self.scale() * self.size;
        let old = now < self.runs[0].0 && !self.was.is_empty();
        let wide = self.wide(m);
        let room = |text: &str| m.letters(text, font, wide).iter().fold((0.0, 1), |r: (f32, usize), l| (r.0.max(l.1), r.1.max(l.0 + 1)));
        let (new, was) = (room(&self.text), if old { room(&self.was) } else { (0.0, 1) });
        let pad = (SIDE * font, (HIGH - ROWS) / 2.0 * font);
        let (w, h) = (new.0.max(was.0).ceil() + 2.0 * pad.0, new.1.max(was.1) as f32 * ROWS * font + 2.0 * pad.1);
        ((w, h), font, pad)
    }

    fn text_clip(&self, area: Rf, now: Instant, m: &dyn Measure) -> Rf {
        let work = m.work_area(self.place.bounds);
        if !self.roaming(now) {
            return work;
        }
        let screens = screens_for(m, self.place);
        let all = union(&screens.iter().map(|p| p.bounds).collect::<Vec<_>>()).unwrap_or(work);
        let edge = BUTTON * self.scale();
        if work[1] + edge > work[3] - edge - (area[3] - area[1]) {
            [all[0], work[1], all[2], work[3]]
        } else {
            all
        }
    }

    /// Font size and padding of the text, and the place it takes: its own corner, or the middle of its shape.
    fn text_area(&self, now: Instant, m: &dyn Measure) -> Option<(Rf, f32, P)> {
        let s = self.scale();
        let mut font = FONT * s * self.size;
        let old = now < self.runs[0].0 && !self.was.is_empty();
        // while the old words are being wiped they still need their room
        let measure = |font: f32, max_w: f32| {
            let (a, b) = (m.text(&self.text, font, max_w), if old { m.text(&self.was, font, max_w) } else { (0.0, 0.0) });
            (a.0.max(b.0), a.1.max(b.1))
        };
        if let Shape::Text(at) = self.shape {
            let ((w, h), font, pad) = self.text_box(now, m);
            let (x, top, bottom) = self.text_limits(m, at.0, w, h);
            let (x, y) = if !self.roaming(now) {
                (x, if top <= bottom { at.1.clamp(top, bottom) } else { (top - self.scroll).max(bottom) })
            } else {
                let screens = screens_for(m, self.place);
                if top <= bottom {
                    clamp_across_screens(&screens, m, true, at, (w, h))
                } else {
                    let b = m.work_area(self.place.bounds);
                    let view_h = (b[3] - b[1] - 2.0 * BUTTON * s).max(1.0);
                    let cx = clamp_across_screens(&screens, m, true, (at.0, top), (w, view_h)).0;
                    (cx, (top - self.scroll).max(bottom))
                }
            };
            let (dx, dy) = self.still_to_go(now);
            return Some(([x + dx, y + dy, x + dx + w, y + dy + h], font, pad));
        }
        if self.text.is_empty() && !old {
            return None;
        }
        let around = |c: P, w: f32, h: f32| [c.0 - w / 2.0, c.1 - h / 2.0, c.0 + w / 2.0, c.1 + h / 2.0];
        if let Shape::Circle(r) | Shape::Box(r) = self.shape {
            // words that do not fit are written smaller, down to a point
            let (rw, rh) = ((r[2] - r[0]).max(20.0), r[3] - r[1]);
            let mut t = measure(font, rw);
            for _ in 0..5 {
                if t.1 <= rh {
                    break;
                }
                font *= 0.9;
                t = measure(font, rw);
            }
            return Some((around(((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0), rw, t.1), font, (0.0, 0.0)));
        }
        // on the middle of an arrow or a line
        font *= 0.85;
        let pad = (7.0 * s, 3.0 * s);
        let line = self.strokes().swap_remove(0);
        let t = measure(font, 0.5 * TEXT_W * s);
        Some((around(line[line.len() / 2], t.0 + 2.0 * pad.0, t.1 + 2.0 * pad.1), font, pad))
    }

    fn alpha(&self, now: Instant) -> f32 {
        match self.gone {
            Some(g) if now >= g => {
                let fade = if self.how == How::Faded { FADE } else { ERASE };
                1.0 - now.saturating_duration_since(g).as_secs_f32() / fade.as_secs_f32()
            }
            _ => 1.0,
        }
    }

    fn still_to_go(&self, now: Instant) -> P {
        self.room.map_or((0.0, 0.0), |(by, t)| lerp(by, (0.0, 0.0), ease(t, t + MAKES_ROOM, now)))
    }

    /// Still drawing, writing, moving or fading.
    fn busy(&self, now: Instant) -> bool {
        self.written_now(now) || now < self.finished_at() || !self.live(now) || self.room.is_some_and(|r| now < r.1 + MAKES_ROOM)
    }

    /// The ball moves, or the words behind it.
    fn written_now(&self, now: Instant) -> bool {
        let end = match &self.passes {
            Some(p) => p.at + secs(FLIES),
            None if self.more => self.slips_at() + secs(SLIPS),
            None => self.over() + secs(HIDES),
        };
        self.is_text() && now < end
    }

    /// How a text of its own stands at this moment.
    fn stands(&self, now: Instant, m: &dyn Measure) -> Option<Stand> {
        if !self.is_text() {
            return None;
        }
        let (area, em, pad) = self.text_area(now, m)?;
        let (at, wide) = ((area[0] + pad.0, area[1] + pad.1), self.wide(m));
        let (text, shown, below) = self.there(now);
        let letters = m.letters(&text, em, wide);
        let n = (shown as usize).min(letters.len().saturating_sub(1));
        let (row, to) = letters.get(n).copied().unwrap_or_default();
        let from = if n > 0 && letters[n - 1].0 == row { letters[n - 1].1 } else { 0.0 };
        let pen = at.0 + mix(from, to, (shown - n as f32).min(1.0));
        let mid = |row: usize| at.1 + (row as f32 + 0.5) * ROWS * em;
        // the ring opens, and what is behind the words goes along with the ball and gets a row more when that begins
        let (fresh, begun) = (self.was.is_empty(), now >= self.typed_at);
        let open = if fresh { far(EVEN, self.typed_at, OPENS, now) } else { 1.0 };
        let first = letters.partition_point(|l| l.0 < row);
        let reach = |l: &[(usize, f32)]| l.iter().fold(0.0, |w: f32, l| w.max(l.1));
        let (before, own) = (reach(&letters[..first]), reach(&letters[first..letters.partition_point(|l| l.0 <= row)]));
        let last = letters.last().map_or(0, |l| l.0);
        let head = kept(&self.was, &self.text).0;
        let down = if below {
            last as f32
        } else if row == 0 {
            0.0
        } else if now < self.runs[0].0 {
            row as f32 - 1.0 + curve(EVEN, ((shown - first as f32) / 4.0).clamp(0.0, 1.0))
        } else if first < head {
            row as f32
        } else {
            row as f32 - 1.0 + far(EVEN, self.when(first - head), OPENS, now)
        };
        let (k, words) = (self.out(now), (pen + AHEAD * em * open, mid(row)));
        // the ball needs more room at the side than the words do: also behind the last word there is if more may come, until the ball has left
        let extra = (AHEAD + SPARE - SIDE) * em;
        let spare = if row < last { 0.0 } else { extra * (1.0 - k) * if self.more { 1.0 } else { 1.0 - far(EVEN, self.whole, BACK, now) } };
        let high = mix(2.0 * RING, HIGH, open) * em;
        let (left, top) = (area[0], mid(0) - high / 2.0);
        let right = if below { area[2] } else { (words.0 + SPARE * em - extra * k).min(at.0 + own.max(before) + SIDE * em + spare).max(if before > 0.0 { at.0 + before + SIDE * em } else { left + high }) };
        let plate = [left, top, right, top + high + down * ROWS * em];
        let round = (high / 2.0).min(mix(1.1, 0.85, down.min(1.0)) * em);
        // beside the words, or below them where the screen ends
        let screens = screens_for(m, self.place);
        let (b, free) = (place_at(&screens, self.place, (right, words.1)).bounds, 1.05 * em);
        let beside = if right + free + em <= b[2] {
            (right + free, words.1)
        } else if plate[3] + free + em <= b[3] {
            (words.0.min(b[2] - em), plate[3] + free)
        } else {
            words
        };
        let (mut ball, mut out, mut size) = (lerp(words, beside, k), ((k - 0.55) / 0.45).clamp(0.0, 1.0), 1.0);
        match &self.passes {
            // out of the plate first, then over to where the next text begins
            Some(p) if now > p.at => {
                let (from, t) = (self.stands(p.at, m)?.pen, now.saturating_duration_since(p.at).as_secs_f32() / FLIES);
                let aside = 0.27 * em * (std::f32::consts::PI * (t / 0.42).min(1.0)).sin();
                ball = (mix(from.0, p.to.0, curve(OFF, t.min(1.0))) + aside, mix(from.1, p.to.1, curve(DOWN, t.min(1.0))));
                let edge = (ball.1 - plate[3]).max(ball.0 - plate[2]).max(plate[0] - ball.0).max(plate[1] - ball.1);
                out = out.max(((edge + 0.1 * em) / (0.75 * em)).clamp(0.0, 1.0));
                size = if t < 1.0 { 1.0 } else { 0.0 };
            }
            Some(_) => {}
            None if self.more => {}
            // just long enough for the pointer to be there
            None if self.left => size = if now < self.over() + secs(0.02) { 1.0 } else { 0.0 },
            None => size = 1.0 - (now.saturating_duration_since(self.over()).as_secs_f32() / HIDES).min(1.0),
        }
        let (since, came) = self.ball;
        let grown = far(EVEN, since, GROWS[came as usize], now);
        let looks = (mix(mix(DOT, RING, grown), DOT, out) * em * size, BALL * em * grown * (1.0 - out), if came { 1.0 } else { (now.saturating_duration_since(since).as_secs_f32() / 0.07).min(1.0) });
        let upto = (shown < letters.len() as f32).then(|| Upto { x: pen + 0.04 * em, row: [mid(row) - ROWS / 2.0 * em, mid(row) + ROWS / 2.0 * em], below });
        let there = begun || !fresh;
        Some(Stand {
            clip: self.text_clip(area, now, m),
            text: if there { text } else { String::new() },
            at,
            em,
            plate: there.then_some((plate, round)),
            upto,
            pen: ball,
            ball: (size > 0.0 && now >= since && self.live(now)).then_some(looks),
        })
    }

    /// What hides the screen below: a text or a filled shape.
    fn covers(&self, now: Instant, m: &dyn Measure) -> Option<Rf> {
        if self.plate.is_some() && self.outline().is_some() { return self.outline() }
        let a = self.text_area(now, m)?.0;
        if self.is_text() { intersection(a, self.text_clip(a, now, m)) } else { Some(a) }
    }

    /// Where the ball that writes it is at this moment, which is no part of the mark, and the plate as far as it is open.
    fn passing(&self, now: Instant, m: &dyn Measure, out: &mut Vec<Rf>) {
        if self.written_now(now) && let Some(s) = self.stands(now, m) {
            // in large steps, because others are told each time this changes
            let (r, step) = ((RING + NECK) * s.em, 16.0);
            let round = |a: Rf| [(a[0] / step).floor() * step, (a[1] / step).floor() * step, (a[2] / step).ceil() * step, (a[3] / step).ceil() * step];
            out.extend(s.ball.and_then(|_| intersection(round([s.pen.0 - r, s.pen.1 - r, s.pen.0 + r, s.pen.1 + r]), s.clip)));
            out.extend(s.plate.and_then(|p| intersection(round(p.0), s.clip)));
        }
    }

    /// Everything this mark touches: what it hides, and small boxes along its lines. What an empty circle goes around is not touched.
    fn areas(&self, now: Instant, m: &dyn Measure, out: &mut Vec<Rf>) {
        out.extend(self.covers(now, m));
        let (w, side) = (self.width() / 2.0 + 4.0 * self.scale(), 14.0 * self.scale());
        for s in self.strokes() {
            let mut b: Option<Rf> = None;
            for p in s {
                let r = b.map_or([p.0, p.1, p.0, p.1], |b| [b[0].min(p.0), b[1].min(p.1), b[2].max(p.0), b[3].max(p.1)]);
                b = Some(r);
                if (r[2] - r[0]).max(r[3] - r[1]) > side {
                    out.push(grow(r, w));
                    b = Some([p.0, p.1, p.0, p.1]);
                }
            }
            out.extend(b.map(|r| grow(r, w)));
        }
    }

    /// Return the visible part of a standalone text, including one without a background.
    fn draws(&self, now: Instant, m: &dyn Measure, out: &mut Vec<Draw>) -> Option<Rf> {
        let alpha = self.alpha(now).clamp(0.0, 1.0);
        if let (Some(rect), Some(color)) = (self.outline(), self.plate) {
            let t = now.saturating_duration_since(self.born).as_secs_f32() / self.duration().as_secs_f32();
            out.push(Draw::Fill { rect, ellipse: matches!(self.shape, Shape::Circle(_)), color, alpha: alpha * t.clamp(0.0, 1.0) });
        }
        let mut left = self.drawn(now);
        for s in self.strokes() {
            let l = len(&s);
            if left <= 0.0 {
                break;
            }
            if left >= l {
                out.push(Draw::Stroke { points: s, width: self.width(), color: self.color, alpha });
                left -= l;
                continue;
            }
            let mut part = vec![s[0]];
            for w in s.windows(2) {
                let d = dist(w[0], w[1]);
                if d >= left {
                    part.push(lerp(w[0], w[1], left / d.max(1e-3)));
                    break;
                }
                left -= d;
                part.push(w[1]);
            }
            out.push(Draw::Stroke { points: part, width: self.width(), color: self.color, alpha });
            break;
        }
        if let Some(s) = self.stands(now, m) {
            let dark = self.plate.unwrap_or(if brightness(self.color) > 110.0 { PLATE } else { WHITE });
            let ball = s.ball.map(|(ring, white, there)| Ball { at: s.pen, ring, white, neck: NECK * s.em, dark, alpha: there * alpha });
            let plate = s.plate.zip(self.plate).map(|((rect, round), color)| Plate { rect, round, color });
            out.push(Draw::Words { text: s.text, at: s.at, font: s.em, wide: self.wide(m), color: self.color, plate, alpha, upto: s.upto, ball, clip: s.clip });
            return s.plate.and_then(|p| intersection(p.0, s.clip));
        }
        let text = self.visible(now);
        if let Some((area, font, pad)) = self.text_area(now, m).filter(|_| !text.is_empty()) {
            let filled = self.outline().is_some();
            // words on a line need something behind them, or the line would run through
            let plate = if filled { None } else { Some(self.plate.unwrap_or(PLATE)) };
            let color = plate.or(self.plate).map_or(self.color, letters_on);
            out.push(Draw::Text { area, text, font, pad, center: filled, color, plate, alpha });
        }
        None
    }

    /// Where an arrow meets this box or circle: the point asked for, moved onto the outline, with a small gap.
    fn meet(&self, p: P, other: P) -> P {
        let Some(o) = self.outline().map(|o| grow(o, 5.0 * self.scale())) else { return p };
        let c = ((o[0] + o[2]) / 2.0, (o[1] + o[3]) / 2.0);
        if let Shape::Circle(_) = self.shape {
            let (rx, ry) = ((o[2] - o[0]) / 2.0, (o[3] - o[1]) / 2.0);
            let e = self.roundness();
            let r = |q: P| (((q.0 - c.0) / rx).abs().powf(e) + ((q.1 - c.1) / ry).abs().powf(e)).powf(1.0 / e);
            // a point near the middle means the whole thing: come from where the other end is
            let q = if r(p) < 0.6 { other } else { p };
            let k = r(q).max(1e-3);
            return (c.0 + (q.0 - c.0) / k, c.1 + (q.1 - c.1) / k);
        }
        if !holds(&o, p) {
            return (p.0.clamp(o[0], o[2]), p.1.clamp(o[1], o[3]));
        }
        let (dx, dy) = (other.0 - p.0, other.1 - p.1);
        let reach = |d: f32, lo: f32, hi: f32| if d > 0.0 { hi / d } else if d < 0.0 { lo / d } else { f32::MAX };
        let t = reach(dx, o[0] - p.0, o[2] - p.0).min(reach(dy, o[1] - p.1, o[3] - p.1)).min(1.0);
        (p.0 + dx * t, p.1 + dy * t)
    }

    /// One line for the task log the model reads.
    fn kind(&self) -> String {
        let shape = match self.shape {
            Shape::Circle(_) => "circle",
            Shape::Box(_) => "box",
            Shape::Arrow(..) => "arrow",
            Shape::Line(_) => "line",
            Shape::Text(_) if self.answer => "reply",
            Shape::Text(_) => "label",
        };
        format!("{} {shape}", color_name(self.color))
    }

    fn describe(&self) -> String {
        let on = match self.plate {
            Some(p) => format!(" on {}", color_name(p)),
            None => String::new(),
        };
        let mut s = format!("{:?}: {}{on}", self.id, self.kind());
        if !self.text.is_empty() {
            let lines: Vec<String> = self.text.split('\n').enumerate().map(|(i, l)| format!("line {} {l:?}", i + 1)).collect();
            s += &format!(", {}", lines.join(", "));
        }
        s
    }
}

/// Put the ends of an arrow onto the outlines of the boxes it is tied to.
fn attach(m: &mut Mark, a: Option<&Mark>, b: Option<&Mark>) {
    let [p, q] = m.ends;
    let (mut s, mut e) = (a.map_or(p, |k| k.meet(p, q)), b.map_or(q, |k| k.meet(q, p)));
    if a.is_some() && b.is_some() {
        // nearly level or upright arrows between two boxes are meant to be exactly that
        let near = 0.8 * ALIGN * m.scale();
        if (s.1 - e.1).abs() <= near {
            (s.1, e.1) = ((s.1 + e.1) / 2.0, (s.1 + e.1) / 2.0);
        } else if (s.0 - e.0).abs() <= near {
            (s.0, e.0) = ((s.0 + e.0) / 2.0, (s.0 + e.0) / 2.0);
        }
    }
    m.shape = Shape::Arrow(s, e);
}

/// A text at one moment.
struct Stand {
    clip: Rf,
    text: String,
    at: P,
    em: f32,
    /// What is behind it, and how round its corners are.
    plate: Option<(Rf, f32)>,
    upto: Option<Upto>,
    /// Where the ball is, or will be when it comes; how large its ring is and how large the ball, and how much of both is to be seen.
    pen: P,
    ball: Option<(f32, f32, f32)>,
}

/// A mark the user's mouse is on. Keep the cross near the first contact on long strokes.
struct Hover {
    id: String,
    last: Instant,
    offset: P,
}

/// Everything on the screen now.
#[derive(Default)]
pub struct Scene {
    pub marks: Vec<Mark>,
    /// Texts that are gone, newest last, with the time.
    past: VecDeque<(Instant, Mark)>,
    hover: Option<Hover>,
    mouse_moved: Option<Instant>,
    hits: Arc<[Region]>,
}

/// Which marks a command is about.
#[derive(Clone, Debug, PartialEq)]
pub enum Which {
    All,
    One(String),
}

impl From<&str> for Which {
    fn from(id: &str) -> Self {
        if id == "all" { Self::All } else { Self::One(id.into()) }
    }
}

impl Which {
    fn fits(&self, m: &Mark) -> bool {
        match self {
            Self::All => true,
            Self::One(id) => m.id == *id,
        }
    }
}

/// What a command did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Effect {
    Changed,
    /// Everything was already like that.
    Same,
    /// There is no such mark, or no such line.
    Missing,
}

impl Effect {
    fn of(changed: bool) -> Self {
        if changed { Self::Changed } else { Self::Same }
    }
}

impl Scene {
    /// Add a mark. One with the same id is replaced, but what is already there of it is not drawn or written again.
    pub fn put(&mut self, mut m: Mark, now: Instant) -> Effect {
        // Chunks use the original screen coordinates, even after a drag. A freehand
        // stroke can gain points while the user is holding it.
        if let Some(old) = self.get(&m.id, now)
            && old.more && (old.place == m.place || old.roams || old.dragging) && std::mem::discriminant(&old.shape) == std::mem::discriminant(&m.shape)
        {
            let from_scale = m.place.scale;
            m.created = old.created;
            m.place = old.place;
            m.roams = old.roams;
            m.scroll = old.scroll;
            m.scrolled = old.scrolled;
            m.dragged_by = old.dragged_by;
            m.dragging = old.dragging;
            if m.is_text() {
                m.shape = old.shape.clone();
            } else if m.dragged_by != (0.0, 0.0) || m.dragging {
                if (m.place.scale - from_scale).abs() > 1e-3 {
                    let c = m.shape.corner();
                    let ratio = m.place.scale / from_scale;
                    m.shape.rescale(c, ratio);
                    m.ends = m.ends.map(|p| rescale_pt(p, c, ratio));
                }
                m.shape.shift(m.dragged_by);
                m.ends = m.ends.map(|p| add(p, m.dragged_by));
            }
        }
        if m.dragged_by == (0.0, 0.0) && !m.dragging {
            self.tidy(&mut m, now);
        }
        if let Shape::Text(at) = m.shape {
            // nobody can read two texts in the same place
            let (dx, dy) = (30.0 * m.scale(), 14.0 * m.scale());
            self.wipe(How::Replaced, now, |o| matches!(o.shape, Shape::Text(p) if o.id != m.id && (p.0 - at.0).abs() < dx && (p.1 - at.1).abs() < dy));
        }
        let Some(i) = self.marks.iter().position(|o| o.live(now) && o.id == m.id) else {
            m.schedule();
            self.marks.push(m);
            return Effect::Changed;
        };
        if self.marks[i].is_text() && !m.text.starts_with(self.marks[i].text.as_str()) {
            let mut old = self.marks[i].clone();
            old.how = How::Replaced;
            self.remember(old, now);
        }
        let o = &mut self.marks[i];
        let looks = |k: &Mark| (k.color, k.plate, k.size, k.stay, k.answer);
        let restyled = looks(o) != looks(&m);
        let stays = o.place == m.place;
        if stays && o.shape == m.shape {
            (o.color, o.plate, o.size, o.stay, o.answer) = looks(&m);
            o.with = m.with;
            let changed = o.write(&m.text, now) || restyled;
            if o.more && !m.more {
                o.whole = now;
            }
            o.more = m.more;
            if changed {
                o.schedule();
            }
            return Effect::of(changed);
        }
        if let (Shape::Line(a), Shape::Line(b)) = (&o.shape, &m.shape)
            && stays
            && b.starts_with(a)
        {
            m.pen0 = o.drawn(now);
            if m.pen0 == 0.0 {
                m.born = o.born;
            }
        }
        m.schedule();
        *o = m;
        self.follow_boxes(now);
        Effect::Changed
    }

    /// Tidying that needs no instruction: boxes of a diagram that nearly line up do line up, and arrows end at the boxes.
    fn tidy(&self, m: &mut Mark, now: Instant) {
        let others = || self.marks.iter().filter(|o| o.live(now) && o.id != m.id && o.place == m.place);
        let near = ALIGN * m.scale();
        if m.drawn_thing()
            && let Shape::Box(r) | Shape::Circle(r) = &m.shape
        {
            let mut r = *r;
            let w = r[2] - r[0];
            for o in others().filter(|o| o.drawn_thing()) {
                let (Shape::Box(q) | Shape::Circle(q)) = &o.shape else { continue };
                for k in 0..4 {
                    if (r[k] - q[k]).abs() <= near {
                        r[k] = q[k];
                    }
                }
                // the same width side by side
                if r[0] != q[0] && (w - (q[2] - q[0])).abs() <= near {
                    r[2] = r[0] + q[2] - q[0];
                }
            }
            if let Shape::Box(q) | Shape::Circle(q) = &mut m.shape {
                *q = r;
            }
            return;
        }
        if !matches!(m.shape, Shape::Arrow(..)) {
            return;
        }
        let reach = NEAR * m.scale();
        let ends = m.ends;
        let ties = [0, 1].map(|k| {
            let (p, other) = (ends[k], ends[1 - k]);
            let fits = |o: &&Mark| {
                let Some(b) = o.outline() else { return false };
                // deep inside a background or a large frame means something that lies there
                let large = (b[2] - b[0]).min(b[3] - b[1]) > 160.0 * m.scale();
                let deep = o.text.is_empty() && (large || o.plate.is_some()) && holds(&grow(b, -reach), p);
                holds(&grow(b, reach), p) && !holds(&b, other) && !deep
            };
            let area = |o: &&Mark| o.outline().map_or(0, |b| ((b[2] - b[0]) * (b[3] - b[1])) as i64);
            others().filter(fits).min_by_key(area).map(|o| o.id.clone())
        });
        m.ties = ties;
        self.tie(m, now);
    }

    fn tie(&self, m: &mut Mark, now: Instant) {
        let at = |id: &Option<String>| self.marks.iter().find(|o| o.live(now) && Some(&o.id) == id.as_ref());
        let (a, b) = (at(&m.ties[0]), at(&m.ties[1]));
        attach(m, a, b);
    }

    /// Arrows go with the boxes they are tied to, and with the texts they start from.
    fn follow_boxes(&mut self, now: Instant) {
        for i in 0..self.marks.len() {
            if self.marks[i].ties.iter().chain(&self.marks[i].texts).any(Option::is_some) {
                let mut m = self.marks[i].clone();
                self.tie(&mut m, now);
                self.marks[i] = m;
            }
        }
    }

    fn get(&mut self, id: &str, now: Instant) -> Option<&mut Mark> {
        self.marks.iter_mut().find(|m| m.live(now) && m.id == id)
    }

    /// Rewrite line `n` (from 1) of a text; one past the last adds a line, empty text removes the line, and with the last line the text goes.
    pub fn set_line(&mut self, id: &str, n: usize, line: &str, now: Instant) -> Effect {
        let Some(m) = self.get(id, now) else { return Effect::Missing };
        let mut lines: Vec<&str> = m.text.split('\n').collect();
        match n {
            0 => return Effect::Missing,
            n if n <= lines.len() && line.is_empty() => drop(lines.remove(n - 1)),
            n if n <= lines.len() => lines[n - 1] = line,
            n if n == lines.len() + 1 && !line.is_empty() => lines.push(line),
            _ => return Effect::Missing,
        }
        if lines.is_empty() && m.is_text() {
            return self.erase(&id.into(), now);
        }
        let new = lines.join("\n");
        let changed = m.write(&new, now);
        if changed {
            m.schedule();
        }
        Effect::of(changed)
    }

    pub fn restyle(&mut self, which: &Which, look: Look, now: Instant) -> Effect {
        let mut e = Effect::Missing;
        for m in self.marks.iter_mut().filter(|m| m.live(now) && which.fits(m)) {
            let before = (m.color, m.plate, m.size);
            m.plate = look.plate.unwrap_or(m.plate);
            m.color = look.color.unwrap_or(m.color);
            m.size = look.size.unwrap_or(m.size);
            // white letters on a plate that just became yellow could not be read
            if let (true, None, Some(Some(p))) = (m.is_text(), look.color, look.plate)
                && (brightness(m.color) - brightness(p)).abs() < 100.0
            {
                m.color = letters_on(p);
            }
            if before != (m.color, m.plate, m.size) {
                m.linger(now);
                e = Effect::Changed;
            } else if e == Effect::Missing {
                e = Effect::Same;
            }
        }
        e
    }

    /// Find loose arrow ends once, before moving. Never pick up another arrow along the way.
    fn tie_text(&mut self, id: &str, near: Rf, now: Instant) {
        for o in self.marks.iter_mut().filter(|o| o.live(now) && matches!(o.shape, Shape::Arrow(..))) {
            for e in 0..2 {
                if o.ties[e].is_none() && o.texts[e].is_none() && holds(&near, o.ends[e]) {
                    o.texts[e] = Some(id.into());
                }
            }
        }
    }

    /// Carry a mark until its top left corner is at `corner`. `tip` is where our pointer is now; arrows tied to the mark follow.
    pub fn carry(&mut self, id: &str, corner: P, tip: Option<P>, now: Instant, m: &dyn Measure) -> Effect {
        // one pen: whatever is being carried already comes first
        let before = self.marks.iter().filter_map(|k| k.slide.as_ref()).max_by_key(|s| s.end).filter(|s| s.end > now).cloned();
        let Some(k) = self.get(id, now) else { return Effect::Missing };
        let screens = screens_for(m, k.place);
        let target_place = place_at(&screens, k.place, corner);
        let mut corner = corner;
        if k.drawn_thing() {
            // boxes of a diagram line up in their new place as well
            let (mut to, from) = (k.clone(), k.shape.corner());
            to.place = target_place;
            to.shape.shift((corner.0 - from.0, corner.1 - from.1));
            self.tidy(&mut to, now);
            corner = to.shape.corner();
        }
        let k = self.get(id, now).expect("found above");
        let hold = k.text_area(now, m).map(|t| t.0).filter(|_| k.is_text());
        k.room = None;
        if let (Some(a), Shape::Text(at)) = (hold, &mut k.shape) {
            // a text at the edge of the screen may not be where it was asked for
            *at = (a[0], a[1]);
            let near = grow(a, NEAR * k.scale());
            self.tie_text(id, near, now);
        }
        let k = self.get(id, now).expect("found above");
        let area = hold.or(k.outline()).unwrap_or_else(|| {
            let mut a = vec![];
            k.areas(now, m, &mut a);
            union(&a).unwrap_or([0.0; 4])
        });
        let grab = (area[0] + (0.5 * (area[2] - area[0])).min(40.0 * k.scale()), area[3] - 5.0 * k.scale());
        let old_place = k.place;
        if target_place != old_place {
            if !k.is_text() && (target_place.scale - old_place.scale).abs() > 1e-3 {
                let c = k.shape.corner();
                let ratio = target_place.scale / old_place.scale;
                k.shape.rescale(c, ratio);
                k.ends = k.ends.map(|p| rescale_pt(p, c, ratio));
            }
            k.place = target_place;
            k.roams = false;
            k.scroll = 0.0;
        }
        if k.is_text() {
            k.roams = false;
            let ((w, h), ..) = k.text_box(now, m);
            let (cx, top, bottom) = k.text_limits(m, corner.0, w, h);
            let cy = if top <= bottom { corner.1.clamp(top, bottom) } else { (top - k.scroll).max(bottom) };
            corner = (cx, cy);
        }
        let from = k.shape.corner();
        let by = (corner.0 - from.0, corner.1 - from.1);
        let (tip, out) = match before {
            Some(s) => (s.pointer(s.end), s.end),
            None => (tip.unwrap_or(grab), now),
        };
        let mut e = self.shift(id, by, now);
        if e == Effect::Same && target_place != old_place {
            self.follow_boxes(now);
            e = Effect::Changed;
        }
        if e == Effect::Changed
            && let Some(k) = self.get(id, now)
        {
            let s = Slide::new(by, tip, grab, out);
            k.linger(s.end);
            k.slide = Some(s);
        }
        e
    }

    /// Drag the entire mark. Attached arrows follow a box, but an arrow picked up
    /// directly comes free of both anchors and keeps its visible endpoints.
    #[cfg(test)]
    pub fn drag(&mut self, id: &str, by: P, now: Instant, m: &dyn Measure) -> Effect {
        self.drag_at(id, by, None, now, m)
    }

    /// Like `drag`, with the user's cursor `at` on the virtual desktop when known.
    pub fn drag_at(&mut self, id: &str, by: P, at: Option<P>, now: Instant, m: &dyn Measure) -> Effect {
        let Some(k) = self.get(id, now) else { return Effect::Missing };
        if by == (0.0, 0.0) {
            return Effect::Same;
        }
        // A slide stores its destination in the shape. Resume from the displayed position.
        let offset = k.slide.take().map(|s| s.offset(now)).unwrap_or_default();
        if offset != (0.0, 0.0) {
            self.shift(id, offset, now);
        }
        let k = self.get(id, now).expect("found above");
        if !k.dragging {
            k.scrolled = false;
        }
        let screens = screens_for(m, k.place);
        let old_place = k.place;
        let corner_before = k.shape.corner();
        let (a, to) = if k.is_text() {
            let Some((a, ..)) = k.text_area(now, m) else { return Effect::Same };
            let (old_w, old_h) = (a[2] - a[0], a[3] - a[1]);
            let old_work = m.work_area(old_place.bounds);
            let old_edge = BUTTON * old_place.scale;
            let (old_top, old_bottom) = (old_work[1] + old_edge, old_work[3] - old_edge - old_h);
            let was_tall = old_top > old_bottom;
            let (rx, ry, ref_pt) = match at {
                Some(hand) => {
                    let prev = (hand.0 - by.0, hand.1 - by.1);
                    (((prev.0 - a[0]) / old_w.max(1.0)).clamp(0.0, 1.0), ((prev.1 - a[1]) / old_h.max(1.0)).clamp(0.0, 1.0), hand)
                }
                None => {
                    let vis = intersection(a, old_work).unwrap_or(a);
                    (0.5, 0.5, ((vis[0] + vis[2]) * 0.5 + by.0, (vis[1] + vis[3]) * 0.5 + by.1))
                }
            };
            k.room = None;
            k.roams = true;
            k.shape = Shape::Text((a[0], a[1]));

            let cand = place_at(&screens, old_place, ref_pt);
            if cand != old_place {
                if !was_tall {
                    k.place = cand;
                } else {
                    let side_by_side = cand.bounds[0] >= old_place.bounds[2] - 2.0 || cand.bounds[2] <= old_place.bounds[0] + 2.0;
                    let down_into = by.1 > 0.0 && k.scroll <= 0.5 && cand.bounds[1] >= old_place.bounds[3] - 2.0;
                    let up_into = by.1 < 0.0 && k.scroll >= (old_top - old_bottom) - 0.5 && cand.bounds[3] <= old_place.bounds[1] + 2.0;
                    if side_by_side {
                        k.scroll *= cand.scale / old_place.scale;
                        k.place = cand;
                    } else if !k.scrolled && (down_into || up_into) {
                        k.scroll = if up_into { f32::MAX } else { 0.0 };
                        k.place = cand;
                    }
                }
            }

            let ((w, h), ..) = k.text_box(now, m);
            let (want_x, mut want_y) = if (k.place.scale - old_place.scale).abs() > 1e-3 {
                match at {
                    Some(hand) => (hand.0 - rx * w, hand.1 - ry * h),
                    None => ((a[0] + a[2]) * 0.5 + by.0 - 0.5 * w, (a[1] + a[3]) * 0.5 + by.1 - 0.5 * h),
                }
            } else {
                (a[0] + by.0, a[1] + by.1)
            };
            let work = m.work_area(k.place.bounds);
            let edge = BUTTON * k.scale();
            let (top, bottom) = (work[1] + edge, work[3] - edge - h);
            if top <= bottom {
                if was_tall && k.place != old_place && at.is_none() {
                    want_y = top;
                }
                k.scroll = 0.0;
                (a, clamp_across_screens(&screens, m, true, (want_x, want_y), (w, h)))
            } else {
                let view_h = (work[3] - work[1] - 2.0 * edge).max(1.0);
                let x = clamp_across_screens(&screens, m, true, (want_x, top), (w, view_h)).0;
                let y = if k.place != old_place {
                    k.scroll = k.scroll.clamp(0.0, top - bottom);
                    (top - k.scroll).max(bottom)
                } else {
                    let prev_scroll = k.scroll;
                    let y = want_y.clamp(bottom, top);
                    k.scroll = (top - y).max(0.0);
                    if (k.scroll - prev_scroll).abs() > 0.5 {
                        k.scrolled = true;
                    }
                    y
                };
                (a, (x, y))
            }
        } else {
            if let Shape::Arrow(start, end) = k.shape {
                k.ends = [start, end];
            }
            let mut areas = vec![];
            k.areas(now, m, &mut areas);
            let Some(a0) = union(&areas) else { return Effect::Same };
            k.roams = true;
            let ref_pt = at.unwrap_or(((a0[0] + a0[2]) * 0.5 + by.0, (a0[1] + a0[3]) * 0.5 + by.1));
            let new_place = place_at(&screens, old_place, ref_pt);
            let mut a = a0;
            if (new_place.scale - old_place.scale).abs() > 1e-3 {
                let ratio = new_place.scale / old_place.scale;
                let anchor = at.map_or(((a0[0] + a0[2]) * 0.5, (a0[1] + a0[3]) * 0.5), |h| (h.0 - by.0, h.1 - by.1));
                k.shape.rescale(anchor, ratio);
                k.ends = k.ends.map(|p| rescale_pt(p, anchor, ratio));
                k.place = new_place;
                areas.clear();
                k.areas(now, m, &mut areas);
                a = union(&areas).unwrap_or(a0);
                for o in self.marks.iter_mut() {
                    for e in 0..2 {
                        if o.ties[e].as_deref() == Some(id) {
                            o.ends[e] = rescale_pt(o.ends[e], anchor, ratio);
                        }
                    }
                }
            } else {
                k.place = new_place;
            }
            let (w, h) = (a[2] - a[0], a[3] - a[1]);
            let to = clamp_across_screens(&screens, m, false, (a[0] + by.0, a[1] + by.1), (w, h));
            (a, to)
        };
        let moved = (to.0 - a[0], to.1 - a[1]);
        let k = self.get(id, now).expect("found above");
        let place_changed = k.place != old_place;
        k.linger(now);
        if !k.dragging {
            k.dragging = true;
            if k.is_text() {
                let near = grow(a, NEAR * old_place.scale);
                self.tie_text(id, near, now);
            }
            if let Some(i) = self.marks.iter().position(|o| o.live(now) && o.id == id) {
                self.marks[i..].rotate_left(1);
            }
        }
        let mut e = self.shift(id, moved, now);
        if let Some(k) = self.get(id, now) {
            let corner_after = k.shape.corner();
            k.dragged_by = add(k.dragged_by, (corner_after.0 - corner_before.0, corner_after.1 - corner_before.1));
        }
        if e == Effect::Same && place_changed {
            self.follow_boxes(now);
            e = Effect::Changed;
        }
        e
    }

    /// Move a mark at once; arrows tied to it follow.
    pub fn shift(&mut self, id: &str, by: P, now: Instant) -> Effect {
        let Some(m) = self.get(id, now) else { return Effect::Missing };
        if by == (0.0, 0.0) {
            return Effect::Same;
        }
        m.shape.shift(by);
        m.ends = m.ends.map(|p| add(p, by));
        (m.ties, m.texts) = ([None, None], [None, None]);
        for o in self.marks.iter_mut() {
            for k in 0..2 {
                if o.ties[k].as_deref().or(o.texts[k].as_deref()) == Some(id) {
                    o.ends[k] = add(o.ends[k], by);
                }
            }
        }
        self.follow_boxes(now);
        Effect::Changed
    }

    /// What these marks point at has moved, and they go along. An arrow that comes from something that stays keeps that end there.
    pub fn follow(&mut self, ids: &[String], by: P, now: Instant, m: &dyn Measure) -> Effect {
        let held = self.marks.iter().find(|k| k.dragging && k.live(now)).map(|k| k.id.clone());
        let goes = |id: &str| held.as_deref() != Some(id) && ids.iter().any(|i| i == id);
        let stay: Vec<Rf> = self.marks.iter().filter(|k| k.live(now) && k.is_text() && !goes(&k.id)).filter_map(|k| k.text_area(now, m).map(|t| grow(t.0, NEAR * k.scale()))).collect();
        let mut e = Effect::Missing;
        for k in self.marks.iter_mut().filter(|k| k.live(now)) {
            let own = goes(&k.id);
            if own {
                e = Effect::Changed;
            }
            if !matches!(k.shape, Shape::Arrow(..)) {
                if own {
                    k.shape.shift(by);
                }
                continue;
            }
            for i in 0..2 {
                let along = match k.ties[i].as_deref().or(k.texts[i].as_deref()) {
                    Some(t) => goes(t),
                    None => own && (i == 1 || !stay.iter().any(|a| holds(a, k.ends[i]))),
                };
                if along {
                    k.ends[i] = add(k.ends[i], by);
                }
            }
            if own {
                attach(k, None, None);
            }
        }
        self.follow_boxes(now);
        e
    }

    /// The marks where they are at `now`, which matters while one is being carried.
    fn posed(&self, now: Instant) -> Vec<Cow<'_, Mark>> {
        let off = |id: &str| self.marks.iter().find(|m| m.id == id && m.live(now)).and_then(|m| m.slide.as_ref()).filter(|s| now < s.end).map(|s| s.offset(now));
        let mut out: Vec<Cow<Mark>> = self.marks.iter().map(Cow::Borrowed).collect();
        if !self.marks.iter().any(|m| m.slide.as_ref().is_some_and(|s| now < s.end)) {
            return out;
        }
        for m in out.iter_mut() {
            if let Some(d) = m.slide.as_ref().filter(|s| now < s.end).map(|s| s.offset(now)) {
                m.to_mut().shape.shift(d);
            }
        }
        for i in 0..out.len() {
            let (ties, texts) = (out[i].ties.clone(), out[i].texts.clone());
            let moved = [0, 1].map(|k| ties[k].as_deref().or(texts[k].as_deref()).and_then(off));
            if moved.iter().any(Option::is_some) {
                let mut m = out[i].clone().into_owned();
                for k in 0..2 {
                    m.ends[k] = add(m.ends[k], moved[k].unwrap_or_default());
                }
                let at = |id: &Option<String>| out.iter().find(|o| o.live(now) && Some(&o.id) == id.as_ref()).map(|o| o.as_ref());
                attach(&mut m, at(&ties[0]), at(&ties[1]));
                out[i] = Cow::Owned(m);
            }
        }
        out
    }

    /// Where our pointer is while it carries something.
    pub fn tip(&self, now: Instant) -> Option<P> {
        self.marks.iter().filter_map(|m| m.slide.as_ref()).find(|s| s.out <= now && now < s.end).map(|s| s.pointer(now))
    }

    /// A text that has just been begun is written by the ball of another one that is finished soon.
    fn hand_on(&mut self, id: &str, now: Instant, m: &dyn Measure) {
        let begins = |k: &Mark| k.id == id && k.live(now) && k.is_text() && k.ball == (now, false);
        let Some(to) = self.marks.iter().find(|k| begins(k)).and_then(|k| k.stands(now, m)).map(|s| s.pen) else { return };
        let ends = |k: &&mut Mark| k.id != id && k.has_ball(now) && !k.more && k.passes.is_none() && k.finished_at() < now + secs(SOON);
        let Some(k) = self.marks.iter_mut().filter(ends).max_by_key(|k| k.finished_at()) else { return };
        let at = k.finished_at().max(now);
        k.passes = Some(Pass { next: id.into(), to, at });
        if let Some(k) = self.marks.iter_mut().find(|k| begins(k)) {
            k.ball = (at + secs(FLIES), true);
            k.typed_at = k.ball.0 + secs(AGAIN);
            k.begin();
            k.schedule();
        }
    }

    /// Our pointer is the ball that writes, unless it has something else to do. `lent`: at which text it is, and where.
    fn lend(&mut self, lent: &mut Option<(String, P)>, tip: &Tip, now: Instant, m: &dyn Measure) {
        let whole = |p: P| (p.0.round() as i32, p.1.round() as i32);
        if let Some((id, last)) = lent.take() {
            let at = |id: &str| self.marks.iter().find(|k| k.id == id);
            let gone_on = at(&id).and_then(|k| k.passes.as_ref()).filter(|p| now >= p.at + secs(FLIES)).and_then(|p| at(&p.next));
            match gone_on.or(at(&id)).filter(|k| k.has_ball(now)).and_then(|k| Some((k.id.clone(), k.stands(now, m)?.pen))) {
                Some((id, p)) => *lent = tip.along(whole(p)).then_some((id, p)),
                None => {
                    tip.back(whole(last));
                    self.marks.iter_mut().filter(|k| k.id == id).for_each(|k| k.left = true);
                }
            }
        }
        if lent.is_none()
            && let Some(k) = self.marks.iter_mut().rev().find(|k| k.is_text() && k.live(now) && k.ball == (now, false))
            && let Some(p) = k.stands(now, m).map(|s| s.pen)
            && tip.lend(whole(p))
        {
            k.ball = (now + secs(COMES), true);
            *lent = Some((k.id.clone(), p));
        }
    }

    fn remember(&mut self, m: Mark, now: Instant) {
        if m.text.trim().is_empty() {
            return;
        }
        self.past.retain(|(t, o)| now.saturating_duration_since(*t) < MEMORY && o.text != m.text);
        self.past.push_back((now, m));
        if self.past.len() > MEMORIES {
            self.past.pop_front();
        }
    }

    /// Drop what has faded away, and keep the texts in mind.
    fn sweep(&mut self, now: Instant) {
        let mut gone = vec![];
        for m in self.marks.iter_mut().filter(|m| !m.live(now)) {
            if !std::mem::replace(&mut m.noted, true) && m.is_text() {
                gone.push(m.clone());
            }
        }
        gone.into_iter().for_each(|m| self.remember(m, now));
        self.marks.retain(|m| m.alpha(now) > 0.0);
    }

    fn wipe(&mut self, how: How, now: Instant, fits: impl Fn(&Mark) -> bool) -> Effect {
        let mut e = Effect::Missing;
        for m in self.marks.iter_mut().filter(|m| m.live(now) && fits(m)) {
            (m.gone, m.how, e) = (Some(now), how, Effect::Changed);
        }
        self.sweep(now);
        e
    }

    /// Wipe quickly.
    pub fn erase(&mut self, which: &Which, now: Instant) -> Effect {
        self.wipe(How::Wiped, now, |m| which.fits(m))
    }

    /// The user closes a mark. What belongs to it goes too: the mark it explains, unless another text explains that as well,
    /// and the arrows tied to what is gone. Everything else stays.
    pub fn close(&mut self, id: &str, now: Instant) -> Effect {
        let Some(m) = self.get(id, now) else { return Effect::Missing };
        let mut out = vec![m.id.clone()];
        if let Some(w) = m.with.clone()
            && !self.marks.iter().any(|o| o.live(now) && o.id != id && o.with.as_ref() == Some(&w))
        {
            out.push(w);
        }
        let tied = self.marks.iter().filter(|o| o.ties.iter().flatten().any(|t| out.contains(t))).map(|o| o.id.clone()).collect::<Vec<_>>();
        out.extend(tied);
        self.wipe(How::Closed, now, |m| out.contains(&m.id))
    }

    /// Let everything fade away slowly at `at`, unless it goes earlier anyway.
    pub fn fade_at(&mut self, at: Instant, now: Instant) {
        for m in self.marks.iter_mut().filter(|m| m.live(now)) {
            m.gone = Some(m.gone.map_or(at, |g| g.min(at)));
        }
    }

    /// What to paint at `now`. Shapes first, so that no line runs through words.
    pub fn draws(&mut self, now: Instant, m: &dyn Measure) -> Vec<Draw> {
        self.sweep(now);
        let marks = self.posed(now);
        let mut out = vec![];
        let mut hits = vec![];
        for texts in [false, true] {
            for k in marks.iter().filter(|k| k.is_text() == texts) {
                let start = out.len();
                let words = k.draws(now, m, &mut out);
                if k.live(now) {
                    let hit = Hit { id: k.id.clone(), created: k.created };
                    for draw in &out[start..] {
                        let shape = match draw {
                            Draw::Words { .. } => match words {
                                Some(r) => Body::Rect(r),
                                None => continue,
                            },
                            Draw::Text { area, .. } => Body::Rect(*area),
                            Draw::Fill { rect, ellipse, alpha, .. } if *alpha > 0.0 => {
                                if *ellipse { Body::Ellipse(*rect) } else { Body::Rect(*rect) }
                            }
                            Draw::Stroke { points, width, .. } if points.len() >= 2 => {
                                Body::Stroke(points.clone(), width / 2.0 + 4.0 * k.scale())
                            }
                            _ => continue,
                        };
                        hits.push(Region { hit: hit.clone(), shape });
                    }
                }
            }
        }
        self.hits = hits.into();
        out
    }

    /// Something is still moving, so the screen needs painting again soon.
    pub fn busy(&self, now: Instant) -> bool {
        self.marks.iter().any(|m| m.busy(now))
    }

    /// Letters are being written, and the ball should not move in jerks.
    fn writes(&self, now: Instant) -> bool {
        self.marks.iter().any(|m| m.written_now(now))
    }

    /// What our marks touch, for leaving that out when looking for changes on the screen.
    pub fn areas(&self, now: Instant, m: &dyn Measure) -> Vec<Rf> {
        let mut out = vec![];
        self.posed(now).iter().filter(|k| k.alpha(now) > 0.0).for_each(|k| {
            k.areas(now, m, &mut out);
            k.passing(now, m, &mut out);
        });
        out
    }

    /// Hover and press use exactly the same painted strokes, in front-to-back order.
    pub fn hover(&mut self, p: P, moved: bool, now: Instant, m: &dyn Measure) {
        if moved {
            self.mouse_moved = Some(now);
        }
        if self.marks.iter().any(|k| k.dragging && k.live(now)) {
            self.hover = None;
            return;
        }
        let on_button = self.button(now, m).is_some_and(|(_, r)| holds(&r, p));
        let on = Region::at(&self.hits, p);
        if let Some(h) = &mut self.hover && (on_button || on.is_some_and(|hit| hit.id == h.id)) {
            h.last = now;
        } else if let Some(hit) = on && self.mouse_moved.is_some_and(|at| at >= hit.created) {
            let marks = self.posed(now);
            let Some(k) = marks.iter().find(|k| k.id == hit.id && k.live(now)) else { return };
            let corner = k.shape.corner();
            let screens = screens_for(m, k.place);
            let (b, r) = (place_at(&screens, k.place, p).bounds, BUTTON * k.scale());
            // Pick the side once, so the cross stays still as the hand approaches.
            // Avoid covering the stroke itself, especially on diagonal arrows.
            let d = 1.6 * r;
            let choices = [(d, -d), (-d, -d), (d, d), (-d, d)].map(|v| add(p, v));
            let inside = |q: &P| holds(&grow(b, -r), *q);
            let q = choices.into_iter().filter(inside).find(|&q| Region::at(&self.hits, q).is_none())
                .or_else(|| choices.into_iter().find(inside)).unwrap_or(p);
            let offset = (q.0 - corner.0, q.1 - corner.1);
            drop(marks);
            self.hover = Some(Hover { id: hit.id.clone(), last: now, offset });
        } else {
            self.hover.take_if(|h| now.saturating_duration_since(h.last) > LINGER);
        }
    }

    /// At the upper right of a text, or just beside the point where the mouse met a drawing.
    pub fn button(&self, now: Instant, m: &dyn Measure) -> Option<(String, Rf)> {
        let h = self.hover.as_ref()?;
        let marks = self.posed(now);
        let k = marks.iter().find(|k| k.id == h.id && k.live(now))?;
        let r = BUTTON * k.scale();
        let screens = screens_for(m, k.place);
        let (p, bounds) = if k.is_text() {
            let a = k.covers(now, m)?;
            let work_places: Vec<Place> = screens.into_iter().map(|s| Place { bounds: m.work_area(s.bounds), scale: s.scale }).collect();
            ((a[2], a[1]), work_places)
        } else {
            (add(k.shape.corner(), h.offset), screens)
        };
        let tl = clamp_across_screens(&bounds, m, false, (p.0 - r, p.1 - r), (2.0 * r, 2.0 * r));
        Some((k.id.clone(), [tl.0, tl.1, tl.0 + 2.0 * r, tl.1 + 2.0 * r]))
    }

    fn seen(&self, now: Instant, m: &dyn Measure, rev: u64) -> Seen {
        let live = || self.marks.iter().filter(|k| k.live(now));
        let one = |k: &Mark| {
            let mut a = vec![];
            k.areas(now, m, &mut a);
            let area = union(&a).unwrap_or([0.0; 4]);
            SeenMark { id: k.id.clone(), what: k.describe(), kind: k.kind(), text: k.text.clone(), area, points: k.points_at_something(), aim: k.aim(), with: k.with.clone(), stay: k.stay, since: k.finished_at() }
        };
        let past = self.past.iter().filter(|(t, p)| now.saturating_duration_since(*t) < MEMORY && !live().any(|k| k.text == p.text));
        Seen {
            marks: live().map(one).collect(),
            covers: live().filter_map(|k| k.covers(now, m).map(|r| (k.id.clone(), r))).collect(),
            past: past.map(|(t, p)| SeenPast { id: p.id.clone(), text: p.text.clone(), at: *t, how: p.how }).collect(),
            settled_at: live().map(Mark::finished_at).max(),
            rev,
        }
    }
}

/// The button that closes a mark, drawn at `r`. `hot`: the mouse is on it.
pub fn cross(r: Rf, hot: bool) -> Vec<Draw> {
    let (c, k) = (((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0), (r[2] - r[0]) * 0.18);
    let line = |s: f32| Draw::Stroke { points: vec![(c.0 - k, c.1 - k * s), (c.0 + k, c.1 + k * s)], width: (r[2] - r[0]) * 0.09, color: WHITE, alpha: 1.0 };
    vec![
        Draw::Fill { rect: r, ellipse: true, color: WHITE, alpha: 1.0 },
        Draw::Fill { rect: grow(r, -1.5), ellipse: true, color: if hot { Rgb(255, 69, 58) } else { Rgb(92, 88, 112) }, alpha: 1.0 },
        line(1.0),
        line(-1.0),
    ]
}

pub fn union(areas: &[Rf]) -> Option<Rf> {
    let first = *areas.first()?;
    Some(areas.iter().fold(first, |u, a| [u[0].min(a[0]), u[1].min(a[1]), u[2].max(a[2]), u[3].max(a[3])]))
}

/// Shows marks somewhere: a window on the screen, the pictures of the pretend desktop, or nothing in tests.
pub trait Painter: Measure {
    /// Show `draws`, all inside `area` (desktop pixels); nothing to draw hides the window.
    fn show(&mut self, draws: &[Draw], area: Option<Rf>) -> Result<()>;
    /// Show the button that closes a mark, or hide it. It is for the user only: no picture for the model contains it.
    fn button(&mut self, _draws: &[Draw], _area: Option<Rf>) {}
    /// Answer the window messages of this thread.
    fn pump(&mut self) {}
    /// Wait until the screen shows its next picture. False: there is no screen.
    fn next(&mut self) -> bool {
        false
    }
}

/// Measures with a simple rule and shows nothing.
pub struct Unseen;

impl Measure for Unseen {
    fn text(&self, text: &str, font: f32, max_w: f32) -> (f32, f32) {
        let width = |l: &str| l.chars().map(|c| if c.is_ascii() { 0.55 } else { 1.0 }).sum::<f32>() * font;
        let (mut w, mut rows) = (0f32, 0f32);
        for l in text.split('\n') {
            let lw = width(l);
            w = w.max(lw.min(max_w));
            rows += (lw / max_w).ceil().max(1.0);
        }
        (w.ceil(), (rows * font * 1.33).ceil())
    }
}

impl Painter for Unseen {
    fn show(&mut self, _: &[Draw], _: Option<Rf>) -> Result<()> {
        Ok(())
    }
}

/// A painted piece of the desktop: premultiplied BGRA rows, and where its top left corner is.
pub struct Layer {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub px: Vec<u8>,
}

impl Layer {
    /// Lay it over an opaque BGRA picture `w` pixels wide whose top left corner is at `at` on the desktop.
    pub fn onto(&self, under: &mut [u8], w: i32, at: (i32, i32)) {
        let h = under.len() as i32 / 4 / w;
        for y in (self.y - at.1).max(0)..(self.y - at.1 + self.h).min(h) {
            for x in (self.x - at.0).max(0)..(self.x - at.0 + self.w).min(w) {
                let s = &self.px[(((y + at.1 - self.y) * self.w + x + at.0 - self.x) * 4) as usize..][..4];
                if s[3] == 0 {
                    continue;
                }
                let d = &mut under[((y * w + x) * 4) as usize..][..4];
                for c in 0..3 {
                    d[c] = (s[c] as u32 + d[c] as u32 * (255 - s[3] as u32) / 255).min(255) as u8;
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SeenMark {
    pub id: String,
    /// In words, for the model.
    pub what: String,
    /// Only its color and shape.
    pub kind: String,
    pub text: String,
    /// All it touches.
    pub area: Rf,
    /// Points at something on the screen, unlike an answer or a diagram.
    pub points: bool,
    /// What it points at; None for texts, which only explain another mark.
    pub aim: Option<Rf>,
    pub with: Option<String>,
    pub stay: Stay,
    /// When it was finished.
    pub since: Instant,
}

/// A text that is gone.
#[derive(Clone, Debug)]
pub struct SeenPast {
    pub id: String,
    pub text: String,
    pub at: Instant,
    pub how: How,
}

/// What is on the screen of our marks, as far as others need to know. Marks on their way out are left out.
#[derive(Clone, Debug, Default)]
pub struct Seen {
    pub marks: Vec<SeenMark>,
    /// Texts and filled shapes, which hide what is under them.
    pub covers: Vec<(String, Rf)>,
    /// Texts that were there a while ago, newest last.
    pub past: Vec<SeenPast>,
    /// When the last line is drawn and the last letter written.
    pub settled_at: Option<Instant>,
    /// Counts every change the model makes. A picture taken at another count shows other marks.
    pub rev: u64,
}

/// A gesture belongs to one mark even if its name is later reused.
#[derive(Clone, Debug)]
pub struct Hit {
    pub id: String,
    created: Instant,
}

/// Only the pixels that have actually been drawn can start a drag.
enum Body {
    Rect(Rf),
    Ellipse(Rf),
    Stroke(Vec<P>, f32),
}

struct Region {
    hit: Hit,
    shape: Body,
}

impl Region {
    fn at(regions: &[Self], p: P) -> Option<&Hit> {
        regions.iter().rev().find(|r| match &r.shape {
            Body::Rect(a) => holds(a, p),
            Body::Ellipse([l, t, r, b]) => {
                let x = (2.0 * p.0 - l - r) / (r - l).max(1.0);
                let y = (2.0 * p.1 - t - b) / (b - t).max(1.0);
                x * x + y * y <= 1.0
            }
            Body::Stroke(points, radius) => points.windows(2).any(|pair| {
                let (a, b) = (pair[0], pair[1]);
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                let along = ((p.0 - a.0) * dx + (p.1 - a.1) * dy) / (dx * dx + dy * dy).max(1e-6);
                let q = lerp(a, b, along.clamp(0.0, 1.0));
                (p.0 - q.0).powi(2) + (p.1 - q.1).powi(2) <= radius * radius
            }),
        }).map(|r| &r.hit)
    }
}

#[derive(Default)]
struct Shared {
    seen: Mutex<Seen>,
    hits: Mutex<Arc<[Region]>>,
    /// The button that closes a mark, while it is shown.
    button: Mutex<Option<(String, Rf)>>,
    /// Where the user's mouse is, both halves in one number, and how often it moved.
    mouse: AtomicU64,
    moves: AtomicU64,
}

/// The marks as seen from other threads.
#[derive(Clone, Default)]
pub struct Watch(Arc<Shared>);

impl Watch {
    pub fn seen(&self) -> Seen {
        self.0.seen.lock().unwrap().clone()
    }

    pub fn rev(&self) -> u64 {
        self.0.seen.lock().unwrap().rev
    }

    /// Our own text or filled shape over a point: a click there would hit something the model cannot see.
    pub fn cover_at(&self, x: i32, y: i32) -> Option<String> {
        self.0.seen.lock().unwrap().covers.iter().rev().find(|(_, r)| holds(r, (x as f32, y as f32))).map(|(id, _)| id.clone())
    }

    /// The user moved the mouse. Called inside the mouse hook, so it only takes a note; the drawing thread does the rest.
    pub fn mouse_at(&self, x: i32, y: i32) {
        self.0.mouse.store((x as u32 as u64) << 32 | y as u32 as u64, Ordering::Relaxed);
        self.0.moves.fetch_add(1, Ordering::Relaxed);
    }

    /// Where the user's mouse is, and how often it moved.
    pub fn mouse(&self) -> (P, u64) {
        let (v, n) = (self.0.mouse.load(Ordering::Relaxed), self.0.moves.load(Ordering::Relaxed));
        (((v >> 32) as u32 as i32 as f32, v as u32 as i32 as f32), n)
    }

    /// The mark whose closing button is at this point.
    pub fn button_at(&self, x: i32, y: i32) -> Option<String> {
        self.0.button.lock().unwrap().as_ref().filter(|(_, r)| holds(r, (x as f32, y as f32))).map(|(id, _)| id.clone())
    }

    /// The topmost visible mark here. Keep the hook independent of font and stroke layout.
    pub fn mark_at(&self, x: i32, y: i32) -> Option<Hit> {
        let hits = self.0.hits.lock().unwrap().clone();
        Region::at(&hits, (x as f32, y as f32)).cloned()
    }

    #[cfg(test)]
    pub fn wait_for_mark(&self, x: i32, y: i32) -> Hit {
        (0..200).find_map(|_| {
            std::thread::sleep(Duration::from_millis(10));
            self.mark_at(x, y)
        }).expect("mark visible")
    }
}

pub enum Cmd {
    /// `more`: the text is still arriving.
    Put { id: String, shape: Shape, text: String, more: bool, look: Look, stay: Stay, answer: bool, with: Option<String>, place: Place },
    Line { id: String, n: usize, text: String },
    Restyle { which: Which, look: Look },
    /// Our pointer carries the mark until its top left corner is here.
    Move { id: String, corner: P },
    /// The user drags a mark by this offset, with the mouse at `at` when known.
    Drag { hit: Hit, by: P, at: Option<P>, done: bool },
    /// These marks go along with what they point at.
    Follow { ids: Vec<String>, by: P },
    Erase { which: Which },
    /// Take away a mark that was never finished; nobody has to remember it.
    Discard { id: String },
    /// The user closes a mark.
    Close { id: String },
    /// Everything fades away after this long.
    Fade { after: Duration },
}

type Done = Sender<Effect>;

const FRAME: Duration = Duration::from_millis(16);

/// `tip`: where our pointer is.
pub fn apply(sc: &mut Scene, c: Cmd, tip: Option<P>, now: Instant, m: &dyn Measure) -> Effect {
    match c {
        Cmd::Put { id, shape, text, more, look, stay, answer, with, place } => {
            let mut k = Mark::new(&id, shape, &text, look, place, now);
            (k.stay, k.answer, k.with, k.more) = (stay, answer, with, more);
            let before = sc.get(&id, now).filter(|k| k.is_text()).and_then(|k| Some((k.shape.clone(), k.text_area(now, m)?.0)));
            let e = sc.put(k, now);
            if let (Some((was, a)), Some(k)) = (before, sc.get(&id, now)) && k.shape == was {
                let left = k.still_to_go(now);
                if let Some((b, ..)) = k.text_area(now, m) {
                    let by = (a[0] - b[0] + left.0, a[1] - b[1] + left.1);
                    if by != left {
                        k.room = Some((by, now));
                    }
                }
            }
            sc.hand_on(&id, now, m);
            e
        }
        Cmd::Line { id, n, text } => sc.set_line(&id, n, &text, now),
        Cmd::Restyle { which, look } => sc.restyle(&which, look, now),
        Cmd::Move { id, corner } => sc.carry(&id, corner, tip, now, m),
        Cmd::Drag { hit, by, at, done } => {
            if sc.get(&hit.id, now).is_none_or(|k| k.created != hit.created) {
                return Effect::Missing;
            }
            let e = sc.drag_at(&hit.id, by, at, now, m);
            if done && let Some(k) = sc.get(&hit.id, now) {
                k.dragging = false;
                k.scrolled = false;
                k.linger(now);
            }
            e
        }
        Cmd::Follow { ids, by } => sc.follow(&ids, by, now, m),
        Cmd::Erase { which } => sc.erase(&which, now),
        Cmd::Discard { id } => {
            if let Some(k) = sc.get(&id, now) {
                k.noted = true;
            }
            sc.erase(&Which::One(id), now)
        }
        Cmd::Close { id } => sc.close(&id, now),
        Cmd::Fade { after } => {
            sc.fade_at(now + after, now);
            Effect::Same
        }
    }
}

fn serve(mut p: Box<dyn Painter>, rx: Receiver<(Cmd, Option<Done>)>, watch: Watch, on_areas: Box<dyn Fn(&[Rf]) + Send>, tip: Tip) {
    let mut sc = Scene::default();
    let mut last_areas: Vec<Rf> = vec![];
    let mut button: Option<(String, Rf, bool)> = None;
    let (mut moving, mut writes, mut rev, mut moves, mut alive, mut lent) = (false, false, 0, 0, 0, None);
    loop {
        let wait = if writes && p.next() { Duration::ZERO } else if moving { FRAME } else if sc.marks.is_empty() { Duration::from_millis(250) } else { Duration::from_millis(40) };
        let mut next = match rx.recv_timeout(wait) {
            Ok(c) => Some(c),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => {
                p.button(&[], None);
                let _ = p.show(&[], None);
                return;
            }
        };
        let now = Instant::now();
        p.pump();
        let mut answers = vec![];
        for k in sc.marks.iter_mut().filter(|k| k.dragging && k.live(now)) {
            k.linger(now);
        }
        while let Some((c, done)) = next {
            // what the user closes, drags, or what fades does not make the model's picture wrong
            let ours = !matches!(c, Cmd::Close { .. } | Cmd::Drag { .. } | Cmd::Fade { .. });
            let e = apply(&mut sc, c, tip.get().map(|p| (p.0 as f32, p.1 as f32)), now, p.as_ref());
            rev += (ours && e == Effect::Changed) as u64;
            answers.push((done, e));
            next = rx.try_recv().ok();
        }
        if let Some(t) = sc.tip(now) {
            tip.at(t.0.round() as i32, t.1.round() as i32);
        }
        sc.lend(&mut lent, &tip, now, p.as_ref());
        // once more after the last movement, so that the finished picture is shown
        let paint = !answers.is_empty() || sc.busy(now) || moving;
        (moving, writes) = (sc.busy(now), sc.writes(now));
        if paint {
            let draws = sc.draws(now, p.as_ref());
            let areas = sc.areas(now, p.as_ref());
            if areas != last_areas {
                // told before anything appears there, so that no capture shows it unannounced
                on_areas(&areas);
                last_areas = areas;
            }
            let live = sc.marks.iter().filter(|m| m.live(now)).count();
            // others look at this under a lock, so it is written only when there is something new
            if !answers.is_empty() || live != alive || !moving {
                *watch.0.seen.lock().unwrap() = sc.seen(now, p.as_ref(), rev);
                alive = live;
            }
            if p.show(&draws, union(&last_areas)).is_err() {
                sc.hits = Arc::default();
            }
            *watch.0.hits.lock().unwrap() = sc.hits.clone();
            for (done, e) in answers {
                done.map(|d| d.send(e));
            }
        }
        if sc.marks.is_empty() && button.is_none() {
            continue;
        }
        let (at, n) = watch.mouse();
        sc.hover(at, n != moves, now, p.as_ref());
        moves = n;
        let b = sc.button(now, p.as_ref()).map(|(id, r)| (id, r, holds(&r, at)));
        if b != button {
            *watch.0.button.lock().unwrap() = b.as_ref().map(|(id, r, _)| (id.clone(), *r));
            match &b {
                Some((_, r, hot)) => p.button(&cross(*r, *hot), Some(*r)),
                None => p.button(&[], None),
            }
            button = b;
        }
    }
}

/// The marks, drawn on a thread of their own until the last sender is dropped.
#[derive(Clone)]
pub struct Ink {
    tx: Sender<(Cmd, Option<Done>)>,
    pub watch: Watch,
}

impl Ink {
    /// `make` builds the painter on the drawing thread; `on_areas` hears what our marks touch (desktop pixels) whenever that changes;
    /// `tip` is our pointer, which carries marks around.
    pub fn start(make: impl FnOnce() -> Result<Box<dyn Painter>> + Send + 'static, on_areas: impl Fn(&[Rf]) + Send + 'static, tip: Tip) -> Result<Self> {
        let ((tx, rx), (up_tx, up)) = (channel(), channel());
        let watch = Watch::default();
        let w = watch.clone();
        std::thread::spawn(move || match make() {
            Ok(p) => {
                let _ = up_tx.send(Ok(()));
                serve(p, rx, w, Box::new(on_areas), tip)
            }
            Err(e) => drop(up_tx.send(Err(e))),
        });
        up.recv().context("画标注的线程退出")??;
        Ok(Self { tx, watch })
    }

    /// Marks that are kept track of but shown nowhere.
    pub fn unseen(on_areas: impl Fn(&[Rf]) + Send + 'static) -> Self {
        Self::start(|| Ok(Box::new(Unseen) as Box<dyn Painter>), on_areas, Tip::default()).expect("nothing can fail")
    }

    /// Carry out a command. When this returns, `watch` knows about it.
    pub fn run(&self, c: Cmd) -> Effect {
        let (done, got) = channel();
        if self.tx.send((c, Some(done))).is_err() {
            return Effect::Missing;
        }
        got.recv_timeout(Duration::from_millis(500)).unwrap_or(Effect::Missing)
    }

    /// The same without waiting, for streaming text and mouse movement.
    pub fn post(&self, c: Cmd) {
        let _ = self.tx.send((c, None));
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Every character as wide as the font is high; lines wrap at the width.
    pub struct Mono;

    impl Measure for Mono {
        fn text(&self, text: &str, font: f32, max_w: f32) -> (f32, f32) {
            let lines: Vec<usize> = text.split('\n').map(|l| l.chars().count().max(1)).collect();
            let per = (max_w / font).floor().max(1.0) as usize;
            let rows: usize = lines.iter().map(|n| n.div_ceil(per)).sum();
            let widest = lines.iter().map(|&n| n.min(per)).max().unwrap_or(1);
            (widest as f32 * font, rows as f32 * font * 1.4)
        }
    }

    pub const SCREEN: Place = Place { bounds: [0.0, 0.0, 1920.0, 1080.0], scale: 1.0 };
    const MS: fn(u64) -> Duration = Duration::from_millis;

    /// A command for a text, as an answer of the model would lead to.
    pub fn text(id: &str, at: P, text: &str) -> Cmd {
        Cmd::Put { id: id.into(), shape: Shape::Text(at), text: text.into(), more: false, look: Look::default(), stay: Stay::Keep, answer: false, with: None, place: SCREEN }
    }

    fn mark(id: &str, s: Shape, text: &str, now: Instant) -> Mark {
        Mark::new(id, s, text, Look::default(), SCREEN, now)
    }

    fn put(sc: &mut Scene, id: &str, s: Shape, text: &str, now: Instant) -> Effect {
        sc.put(mark(id, s, text, now), now)
    }

    fn read(sc: &mut Scene, id: &str, now: Instant) -> String {
        sc.get(id, now).unwrap().visible(now)
    }

    fn drawn(m: &Mark, now: Instant) -> f32 {
        let mut out = vec![];
        m.draws(now, &Mono, &mut out);
        out.iter().map(|d| if let Draw::Stroke { points, .. } = d { len(points) } else { 0.0 }).sum()
    }

    fn arrow(sc: &mut Scene, id: &str, now: Instant) -> (P, P) {
        let Shape::Arrow(a, b) = sc.get(id, now).unwrap().shape else { panic!() };
        (a, b)
    }

    fn ids(sc: &Scene, now: Instant) -> Vec<String> {
        sc.marks.iter().filter(|m| m.live(now)).map(|m| m.id.clone()).collect()
    }

    #[test]
    fn names_for_colors_plates_and_sizes() {
        assert_eq!(color("红色"), Some(Rgb(255, 69, 58)));
        assert_eq!(color("Blue"), color("蓝"));
        assert_eq!((color("chartreuse"), color("auto"), color("")), (None, None, None));
        assert!(COLORS[1..].iter().all(|c| color(c).is_some()), "every offered name means something");
        assert_eq!((plate("auto"), plate("none"), plate("white")), (None, Some(None), Some(Some(WHITE))));
        assert!(SIZES[1..].iter().all(|s| size(s).is_some()) && size("auto").is_none());
    }

    #[test]
    fn a_circle_goes_around_the_box_and_a_little_past_its_start() {
        let now = Instant::now();
        let m = mark("c", Shape::Circle([100.0, 100.0, 300.0, 160.0]), "", now);
        let s = &m.strokes()[0];
        assert!(s.iter().all(|p| !holds(&[100.0, 100.0, 300.0, 160.0], *p)), "never crosses what it circles");
        assert!(dist(s[0], s[s.len() - 1]) < 60.0, "the loop closes");
        assert!(len(s) > 2.0 * (200.0 + 60.0), "longer than the box it goes around");
        assert_eq!(m.strokes(), mark("c", Shape::Circle([100.0, 100.0, 300.0, 160.0]), "", now).strokes(), "the same in every frame");
    }

    #[test]
    fn a_circle_around_something_wide_stays_close_to_it() {
        let now = Instant::now();
        // an entry in a calendar with the next one right below its corner
        let r = [710.0, 345.0, 932.0, 416.0];
        let m = mark("c", Shape::Circle(r), "", now);
        let s = &m.strokes()[0];
        assert!(s.iter().all(|p| !holds(&r, *p)), "still never crosses it");
        let o = m.outline().unwrap();
        assert!(r[0] - o[0] < 24.0 && o[2] - r[2] < 24.0 && r[1] - o[1] < 24.0 && o[3] - r[3] < 24.0, "{o:?}");
        // a small thing keeps its round loop, and the arrow still ends on the outline of any
        for r in [r, [100.0, 100.0, 140.0, 130.0], [100.0, 100.0, 124.0, 124.0], [60.0, 168.0, 198.0, 208.0], [200.0, 200.0, 1100.0, 800.0], [500.0, 100.0, 530.0, 700.0]] {
            let m = mark("c", Shape::Circle(r), "", now);
            assert!(m.strokes()[0].iter().all(|p| !holds(&r, *p)), "{r:?}");
            let e = m.meet(((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0), (r[2] + 400.0, r[3] + 300.0));
            let gap = m.strokes()[0].iter().map(|p| dist(*p, e)).fold(f32::MAX, f32::min);
            assert!(!holds(&r, e) && gap < 14.0, "{gap}");
        }
    }

    #[test]
    fn a_text_written_over_another_one_takes_its_place() {
        let now = Instant::now();
        let mut sc = Scene::default();
        put(&mut sc, "r1", Shape::Text((1484.0, 220.0)), "飞白最便宜", now);
        put(&mut sc, "far", Shape::Text((1484.0, 260.0)), "下一行", now);
        put(&mut sc, "r2", Shape::Text((1480.0, 222.0)), "刚才说的是：飞白最便宜", now);
        assert_eq!(ids(&sc, now), ["far", "r2"]);
        // writing the same one again is not that
        put(&mut sc, "r2", Shape::Text((1480.0, 222.0)), "刚才说的是：飞白最便宜。", now);
        assert_eq!(ids(&sc, now), ["far", "r2"]);
    }

    #[test]
    fn strokes_appear_over_time_like_a_pen() {
        let now = Instant::now();
        let m = mark("a", Shape::Arrow((100.0, 500.0), (700.0, 200.0)), "", now);
        let full: f32 = m.strokes().iter().map(|s| len(s)).sum();
        let d = m.duration();
        assert!((MS(220)..=MS(450)).contains(&d), "{d:?}");
        assert_eq!(drawn(&m, now), 0.0);
        let half = drawn(&m, now + d / 2);
        assert!(half > 0.3 * full && half < 0.7 * full, "{half} of {full}");
        assert!((drawn(&m, now + d) - full).abs() < 1.0);
        // the shaft first, then the head, which ends at the tip's side
        let mut out = vec![];
        m.draws(now + d, &Mono, &mut out);
        assert_eq!(out.len(), 2);
        let Draw::Stroke { points, .. } = &out[0] else { panic!() };
        assert!((points.last().unwrap().0 - 700.0).abs() < 1.0);
        assert!(m.busy(now + d / 2) && !m.busy(now + d + MS(1)));
    }

    #[test]
    fn arrow_head_points_along_the_arrow() {
        let m = mark("a", Shape::Arrow((0.0, 300.0), (400.0, 300.0)), "", Instant::now());
        let head = &m.strokes()[1];
        assert!(head[0].0 < 400.0 && head.last().unwrap().0 < 400.0, "both wings lie behind the tip");
        assert!((head[0].1 - 300.0) * (head.last().unwrap().1 - 300.0) < 0.0, "one on each side");
        assert!((head[0].1 - head.last().unwrap().1).abs() > 10.0);
    }

    #[test]
    fn a_line_grows_while_its_points_arrive() {
        let now = Instant::now();
        let mut sc = Scene::default();
        let line = |n: usize| Shape::Line((0..n).map(|i| (100.0 * i as f32, 0.0)).collect());
        put(&mut sc, "u", line(2), "", now);
        let t = now + MS(100);
        let before = drawn(&sc.marks[0], t);
        assert!(before > 20.0);
        assert_eq!(put(&mut sc, "u", line(4), "", t), Effect::Changed);
        let after = drawn(&sc.marks[0], t);
        assert!((before - after).abs() < 1.0, "the pen goes on where it was: {before} {after}");
        assert!(drawn(&sc.marks[0], t + MS(50)) > after);
        assert!((drawn(&sc.marks[0], t + MS(900)) - 300.0).abs() < 1.0);
        assert_eq!(put(&mut sc, "u", line(4), "", t + MS(50)), Effect::Same, "the final call changes nothing");
        assert!(drawn(&sc.marks[0], t + MS(60)) > after, "and does not start over");
        assert_eq!(sc.marks.len(), 1);
    }

    /// Every ball at this moment, and the plate of this text.
    fn looks(sc: &mut Scene, n: usize, now: Instant) -> (Vec<Ball>, Option<Plate>) {
        let words: Vec<_> = sc.draws(now, &Mono).into_iter().filter_map(|d| if let Draw::Words { ball, plate, .. } = d { Some((ball, plate)) } else { None }).collect();
        (words.iter().filter_map(|w| w.0).collect(), words[n].1)
    }

    fn arrives(sc: &mut Scene, id: &str, at: P, text: &str, more: bool, now: Instant) {
        apply(sc, Cmd::Put { id: id.into(), shape: Shape::Text(at), text: text.into(), more, look: Look::default(), stay: Stay::Keep, answer: true, with: None, place: SCREEN }, None, now, &Mono);
    }

    #[test]
    fn a_ball_writes_the_words_and_slips_out_of_them() {
        let now = Instant::now();
        let mut sc = Scene::default();
        arrives(&mut sc, "r", (100.0, 100.0), "第一行有八个字\n第二行", false, now);
        let area = sc.marks[0].text_area(now, &Mono).unwrap().0;
        let (mut last, mut rows): (Option<(Ball, Option<Plate>)>, usize) = (None, 0);
        for ms in (0..900).step_by(4) {
            let (balls, plate) = looks(&mut sc, 0, now + MS(ms));
            assert!(balls.len() <= 1);
            let Some(&b) = balls.first() else { break };
            assert!(plate.is_some() == (ms >= 240), "nothing but the ball before the first letter");
            if let Some((l, p)) = last {
                let row = b.at.1 - l.at.1 > 20.0;
                rows += row as usize;
                assert!(row || dist(b.at, l.at) < 8.0, "{ms} ms: from {l:?} to {b:?}");
                assert!((b.ring - l.ring).abs() < 1.5 && (b.white - l.white).abs() < 1.5, "{ms} ms: {l:?} {b:?}");
                if let (Some(p), Some(q)) = (p, plate) {
                    assert!((0..4).all(|i| (p.rect[i] - q.rect[i]).abs() < 9.0) && q.rect[0] == area[0], "{ms} ms: {p:?} {q:?}");
                }
            }
            last = Some((b, plate));
        }
        let (b, p) = last.unwrap();
        assert!(rows == 1 && b.white == 0.0 && b.at.0 > area[2] + 10.0, "at last it is a dot beside the words: {b:?}");
        assert_eq!(p.unwrap().rect.map(f32::round), area.map(f32::round));
        assert!(!sc.busy(now + MS(900)));
        let [Draw::Words { upto: None, ball: None, text, .. }] = &sc.draws(now + MS(900), &Mono)[..] else { panic!() };
        assert_eq!(text, "第一行有八个字\n第二行");
    }

    #[test]
    fn the_ball_waits_beside_the_words_for_more_of_them() {
        let now = Instant::now();
        let mut sc = Scene::default();
        arrives(&mut sc, "r", (100.0, 100.0), "先写", true, now);
        let (inside, _) = looks(&mut sc, 0, now + MS(280));
        let (out, plate) = looks(&mut sc, 0, now + MS(3000));
        assert!(inside[0].white > 7.0 && out[0].white == 0.0 && out[0].at.0 > plate.unwrap().rect[2] + 10.0, "{inside:?} {out:?}");
        assert!(!sc.busy(now + MS(3000)), "nothing moves while it waits");
        let mut last = out[0];
        for ms in (3000..3400).step_by(4) {
            if ms == 3000 {
                arrives(&mut sc, "r", (100.0, 100.0), "先写这一", true, now + MS(ms));
            } else if ms == 3120 {
                arrives(&mut sc, "r", (100.0, 100.0), "先写这一句再说", false, now + MS(ms));
            }
            let b = looks(&mut sc, 0, now + MS(ms)).0[0];
            assert!(dist(b.at, last.at) < 9.0, "{ms} ms: {last:?} {b:?}");
            last = b;
        }
        assert_eq!(read(&mut sc, "r", now + MS(3080)), "先写", "first it comes back");
        assert_eq!(read(&mut sc, "r", now + MS(3300)), "先写这一句再说");
        // in small pieces it goes as fast as in one
        for n in 1..=30 {
            arrives(&mut sc, "s", (100.0, 500.0), &"字".repeat(n * 3), true, now + MS(5000 + 40 * n as u64));
        }
        assert!(read(&mut sc, "s", now + MS(6200)).chars().count() > 65);
        assert!(sc.areas(now + MS(3396), &Mono).iter().any(|a| holds(a, last.at)), "others know where it is");
        assert!(!holds(&sc.seen(now + MS(3396), &Mono, 0).marks[0].area, last.at), "but it is no part of the text");
        assert!(looks(&mut sc, 0, now + MS(3900)).0.is_empty());
    }

    #[test]
    fn the_ball_goes_on_to_the_next_text() {
        let now = Instant::now();
        let mut sc = Scene::default();
        arrives(&mut sc, "a", (100.0, 100.0), "第一段", false, now);
        arrives(&mut sc, "b", (300.0, 400.0), "第二段", false, now + MS(100));
        let mut last: Option<Ball> = None;
        for ms in (0..1300).step_by(4) {
            let t = now + MS(ms);
            let balls = looks(&mut sc, 1, t).0;
            assert!(balls.len() <= 1, "{ms} ms: {balls:?}");
            assert_eq!(!read(&mut sc, "b", t).is_empty(), ms > 802, "{ms} ms");
            if let (Some(l), Some(b)) = (last, balls.first()) {
                assert!(dist(l.at, b.at) < 16.0, "{ms} ms: {l:?} {b:?}");
            }
            last = balls.first().copied().or(last);
        }
        assert!(last.unwrap().at.1 > 400.0 && !sc.busy(now + MS(1300)));
        // while a long one is being written another one gets a ball of its own
        arrives(&mut sc, "c", (100.0, 600.0), &"很长".repeat(30), false, now + MS(2000));
        arrives(&mut sc, "d", (900.0, 600.0), "不等", false, now + MS(2050));
        assert_eq!(looks(&mut sc, 0, now + MS(2310)).0.len(), 2);
        assert_eq!(read(&mut sc, "d", now + MS(2330)), "不等");
    }

    #[test]
    fn our_pointer_writes_unless_it_has_something_else_to_do() {
        let now = Instant::now();
        let (mut sc, mut lent) = (Scene::default(), None);
        let tip = Tip::new(crate::overlay::NoPointer, Duration::from_secs(1));
        arrives(&mut sc, "a", (100.0, 100.0), "第一段", false, now);
        sc.lend(&mut lent, &tip, now, &Mono);
        assert!(lent.is_some() && sc.marks[0].ball == (now + MS(130), true) && tip.last().is_none());
        assert!(looks(&mut sc, 0, now + MS(100)).0.is_empty(), "it is still on its way");
        arrives(&mut sc, "b", (300.0, 400.0), "第二段", false, now + MS(100));
        sc.lend(&mut lent, &tip, now + MS(300), &Mono);
        assert!(lent.as_ref().unwrap().0 == "a" && (118..130).contains(&tip.get().unwrap().1));
        sc.lend(&mut lent, &tip, now + MS(850), &Mono);
        assert!(lent.as_ref().unwrap().0 == "b" && tip.get().unwrap().1 == 420);
        sc.lend(&mut lent, &tip, now + MS(3000), &Mono);
        assert!(lent.is_none() && tip.get().unwrap().0 > 360, "it stays where it was last");
        // work comes first, and what is pressed is where it was last at work
        arrives(&mut sc, "c", (100.0, 700.0), "第三段", false, now + MS(4000));
        sc.lend(&mut lent, &tip, now + MS(4000), &Mono);
        assert!(lent.is_some());
        tip.at(1, 2);
        sc.lend(&mut lent, &tip, now + MS(4100), &Mono);
        assert!(lent.is_none() && tip.get() == Some((1, 2)) && looks(&mut sc, 2, now + MS(4300)).0.len() == 1, "the rest is written without it");
        assert!(!tip.lend((7, 8)) && tip.get() == Some((1, 2)));
        std::thread::sleep(MS(450));
        assert!(tip.lend((7, 8)) && tip.get() == Some((7, 8)) && tip.last() == Some((1, 2)));
    }

    #[test]
    fn a_text_at_the_edge_makes_room_without_a_jump() {
        let now = Instant::now();
        let mut sc = Scene::default();
        let write = |sc: &mut Scene, text: &str, ms| {
            let c = Cmd::Put { id: "r".into(), shape: Shape::Text((1700.0, 100.0)), text: text.into(), more: true, look: Look::default(), stay: Stay::Keep, answer: true, with: None, place: SCREEN };
            apply(sc, c, None, now + MS(ms), &Mono);
        };
        let left = |sc: &Scene, ms| sc.marks[0].text_area(now + MS(ms), &Mono).unwrap().0[0];
        write(&mut sc, "一二三", 0);
        assert_eq!(left(&sc, 0), 1700.0);
        write(&mut sc, &"一二三四五六七八九十".repeat(2), 100);
        assert!((left(&sc, 100) - 1700.0).abs() < 1.0);
        let half = left(&sc, 200);
        write(&mut sc, &"一二三四五六七八九十".repeat(3), 200);
        assert!((left(&sc, 200) - half).abs() < 1.0 && half < 1700.0);
        assert!(sc.busy(now + MS(300)) && left(&sc, 450) + 30.0 * 18.0 + 30.0 <= 1920.0);
    }

    #[test]
    fn text_is_written_letter_by_letter_and_more_of_it_just_goes_on() {
        let now = Instant::now();
        let mut sc = Scene::default();
        let at = Shape::Text((100.0, 100.0));
        put(&mut sc, "r", at.clone(), "飞白", now);
        assert_eq!(read(&mut sc, "r", now), "");
        // the rest arrives while the first letters are still being written
        for (ms, t) in [(10, "飞白 L"), (20, "飞白 Lite"), (30, "飞白 Lite 最便宜")] {
            put(&mut sc, "r", at.clone(), t, now + MS(ms));
        }
        assert_eq!(read(&mut sc, "r", now + MS(300)), "飞白 L", "76 letters a second, once the ball is there");
        assert_eq!(read(&mut sc, "r", now + MS(2000)), "飞白 Lite 最便宜");
        // very long text does not take forever
        put(&mut sc, "long", at, &"很".repeat(200), now);
        assert_eq!(read(&mut sc, "long", now + MS(1250)).chars().count(), 200);
    }

    #[test]
    fn a_line_is_wiped_and_written_again_while_the_others_stay() {
        let now = Instant::now();
        let mut sc = Scene::default();
        put(&mut sc, "r", Shape::Text((0.0, 0.0)), "最便宜的是飞白\n画质一般\n还在查别的", now);
        let t = now + MS(3000);
        assert_eq!(sc.set_line("r", 2, "画质排第四", t), Effect::Changed);
        assert_eq!(read(&mut sc, "r", t), "最便宜的是飞白\n画质一般\n还在查别的");
        let mut seen = vec![];
        for ms in (0..640).step_by(5) {
            let v = read(&mut sc, "r", t + MS(ms));
            assert!(v.starts_with("最便宜的是飞白\n画质") && v.ends_with("\n还在查别的"), "the other lines never move: {v:?}");
            if seen.last() != Some(&v) {
                seen.push(v);
            }
        }
        let middle: Vec<&str> = seen.iter().map(|v| v.split('\n').nth(1).unwrap()).collect();
        assert_eq!(middle, ["画质一般", "画质一", "画质", "画质排", "画质排第", "画质排第四"], "wiped backwards to what stays, then written");
        assert_eq!(sc.set_line("r", 4, "第四行", t + MS(1000)), Effect::Changed, "one past the last adds a line");
        assert_eq!(sc.set_line("r", 3, "", t + MS(2000)), Effect::Changed);
        assert_eq!(sc.marks[0].text, "最便宜的是飞白\n画质排第四\n第四行");
        assert_eq!(sc.set_line("r", 1, "最便宜的是飞白", t + MS(3000)), Effect::Same);
        assert_eq!((sc.set_line("r", 9, "x", t), sc.set_line("nobody", 1, "x", t)), (Effect::Missing, Effect::Missing));
        for _ in 0..3 {
            sc.set_line("r", 1, "", t + MS(4000));
        }
        assert!(sc.get("r", t + MS(4001)).is_none(), "without lines there is no text");
    }

    #[test]
    fn whole_lines_at_the_end_stay_where_they_are() {
        assert_eq!(kept("二\n三", "一\n二\n三"), (0, 3));
        assert_eq!(kept("一\n二\n三", "一\n三"), (1, 2));
        assert_eq!(kept("一\n二\n三", "一\n新\n三"), (2, 2));
        assert_eq!(kept("abc", "abd"), (2, 0));
        assert_eq!(kept("", "abc"), (0, 0));
        assert_eq!(kept("a", "a"), (0, 1));
    }

    #[test]
    fn tall_text_can_be_read_to_the_end_and_back_on_a_scaled_secondary_display() {
        let (mut sc, now) = (Scene::default(), Instant::now());
        let place = Place { bounds: [-1280.0, -300.0, 0.0, 420.0], scale: 1.25 };
        let text = "多行内容\n".repeat(60) + "最后一行";
        sc.put(Mark::new("long", Shape::Text((-900.0, 0.0)), &text, Look::default(), place, now), now);
        let t = now + MS(3000);
        let area = |sc: &Scene| sc.marks[0].text_area(t, &Mono).unwrap().0;
        let edge = BUTTON * place.scale;
        let start = area(&sc);
        assert_eq!(start[1], place.bounds[1] + edge);
        assert!(start[3] > place.bounds[3] + 1000.0);
        for dy in [-250.0, -250.0, -10000.0, 25.0, 10000.0] {
            sc.draws(t, &Mono);
            let at = (-870.0, 40.0);
            let hit = Region::at(&sc.hits, at).unwrap().clone();
            let was = area(&sc);
            let cmd = Cmd::Drag { hit, by: (0.0, dy), at: None, done: true };
            assert_eq!(apply(&mut sc, cmd, None, t, &Mono), Effect::Changed);
            let a = area(&sc);
            if dy == -10000.0 {
                assert!((a[3] - (place.bounds[3] - edge)).abs() < 0.01, "{a:?}");
            } else if dy.abs() < 1000.0 {
                assert!((a[1] - was[1] - dy).abs() < 0.01, "{was:?} -> {a:?}");
            }
            sc.draws(t, &Mono);
            sc.hover(at, true, t, &Mono);
            let (_, cross) = sc.button(t, &Mono).unwrap();
            assert!(cross[1] >= place.bounds[1] && cross[3] <= place.bounds[3]);
            assert!(Region::at(&sc.hits, (-870.0, -301.0)).is_none());
        }
        assert_eq!(area(&sc), start);
    }

    #[test]
    fn texts_stay_on_their_display_and_grow_with_the_size() {
        let now = Instant::now();
        let area = |m: &Mark| m.text_area(now, &Mono).unwrap().0;
        let p = area(&mark("l", Shape::Text((1900.0, 1070.0)), "这里", now));
        assert!(p[0] >= 8.0 && p[2] <= 1912.0 && p[1] >= 8.0 && p[3] <= 1072.0, "{p:?}");
        let free = area(&mark("l", Shape::Text((100.0, 100.0)), "这里", now));
        assert_eq!((free[0], free[1]), (100.0, 100.0), "its corner is where it was asked for");
        let big = area(&Mark::new("l", Shape::Text((100.0, 100.0)), "这里", Look::named("auto", "auto", "huge"), SCREEN, now));
        assert!(big[2] - big[0] > 1.8 * (free[2] - free[0]));
        // a display left of the primary one, at negative coordinates
        let left = Place { bounds: [-2560.0, 0.0, 0.0, 1440.0], scale: 1.5 };
        let p = area(&Mark::new("l", Shape::Text((-10.0, 50.0)), "左边的屏", Look::default(), left, now));
        assert!(p[2] <= 0.0 && p[0] >= -2560.0, "{p:?}");
    }

    #[test]
    fn how_long_a_mark_stays_is_up_to_the_model() {
        let now = Instant::now();
        let mut sc = Scene::default();
        for (i, (id, stay, text)) in [
            ("s", Stay::Short, "好了"),
            ("t", Stay::Short, "好了"),
            ("l", Stay::Long, "好了"),
            ("k", Stay::Keep, "好了"),
            ("w", Stay::Short, "字很多的一句话，要多看一会儿才能看完"),
        ].into_iter().enumerate() {
            let mut m = mark(id, Shape::Text((0.0, 100.0 * i as f32)), text, now);
            m.stay = stay;
            sc.put(m, now);
        }
        let left = |sc: &mut Scene, s: u64| {
            sc.draws(now + Duration::from_secs(s), &Mono);
            sc.marks.iter().map(|m| m.id.clone()).collect::<Vec<_>>().concat()
        };
        let gone = |sc: &Scene, i: usize| sc.marks[i].gone.unwrap() - now;
        assert_ne!(gone(&sc, 0), gone(&sc, 1), "no two are quite alike");
        assert!(gone(&sc, 4) > gone(&sc, 0) + Duration::from_secs(1), "more to read, more time");
        assert_eq!(left(&mut sc, 4), "stlkw");
        // a correction starts the clock again
        sc.set_line("s", 1, "还没好", now + Duration::from_secs(4));
        assert!(gone(&sc, 0) > Duration::from_secs(9));
        assert_eq!(left(&mut sc, 20), "lk");
        assert_eq!(left(&mut sc, 60), "k");
        sc.fade_at(now + Duration::from_secs(61), now + Duration::from_secs(60));
        assert_eq!(left(&mut sc, 62), "", "when the user switches us off, everything goes");
    }

    #[test]
    fn texts_that_are_gone_are_remembered_for_a_while() {
        let now = Instant::now();
        let s = Duration::from_secs;
        let mut sc = Scene::default();
        let at = Shape::Text((40.0, 50.0));
        let mut m = Mark::new("r1", at.clone(), "便宜的是飞白", Look::named("red", "white", "large"), SCREEN, now);
        m.stay = Stay::Short;
        sc.put(m, now);
        put(&mut sc, "c", Shape::Circle([0.0, 0.0, 50.0, 50.0]), "", now);
        assert!(sc.seen(now, &Mono, 0).past.is_empty(), "still there");
        sc.draws(now + s(20), &Mono);
        sc.erase(&"c".into(), now + s(20));
        let past = sc.seen(now + s(20), &Mono, 0).past;
        assert_eq!(past.iter().map(|p| (p.id.as_str(), p.text.as_str(), p.how)).collect::<Vec<_>>(), [("r1", "便宜的是飞白", How::Faded)], "only texts");
        // what can be read needs no remembering
        put(&mut sc, "r1", at.clone(), "便宜的是飞白", now + s(30));
        assert!(sc.seen(now + s(30), &Mono, 0).past.is_empty());
        // written over with something else
        put(&mut sc, "r1", at.clone(), "贵的是山海", now + s(31));
        assert_eq!(sc.seen(now + s(31), &Mono, 0).past[0].how, How::Replaced);
        // not for ever, and not everything
        for i in 0..20 {
            put(&mut sc, "x", at.clone(), &format!("第{i}句"), now + s(40));
            sc.erase(&"x".into(), now + s(40));
        }
        let past = sc.seen(now + s(41), &Mono, 0).past;
        assert_eq!((past.len(), past.last().unwrap().text.as_str()), (MEMORIES, "第19句"));
        assert!(sc.seen(now + s(700), &Mono, 0).past.is_empty());
    }

    #[test]
    fn marks_can_be_wiped_even_when_they_would_go_soon_anyway() {
        let now = Instant::now();
        let mut sc = Scene::default();
        let mut m = mark("a", Shape::Box([10.0, 10.0, 50.0, 50.0]), "", now);
        m.stay = Stay::Short;
        sc.put(m, now);
        put(&mut sc, "b", Shape::Line(vec![(0.0, 0.0), (50.0, 20.0), (100.0, 0.0)]), "", now);
        let t = now + MS(1000);
        assert_eq!(sc.erase(&"a".into(), t), Effect::Changed);
        assert_eq!(sc.erase(&"a".into(), t), Effect::Missing);
        assert_eq!(sc.draws(t + MS(350), &Mono).len(), 1, "a quick wipe");
        assert_eq!(sc.erase(&"all".into(), t + MS(400)), Effect::Changed);
        assert!(sc.draws(t + MS(800), &Mono).is_empty() && sc.marks.is_empty());
    }

    #[test]
    fn looks_can_change_and_stay_readable() {
        let now = Instant::now();
        let mut sc = Scene::default();
        put(&mut sc, "l", Shape::Text((0.0, 0.0)), "字", now);
        put(&mut sc, "c", Shape::Circle([0.0, 0.0, 50.0, 50.0]), "", now);
        assert_eq!(sc.restyle(&"l".into(), Look::named("auto", "yellow", "large"), now), Effect::Changed);
        assert_eq!((sc.marks[0].color, sc.marks[0].size), (BLACK, 1.45), "white letters on yellow could not be read");
        assert_eq!(sc.restyle(&"l".into(), Look::named("auto", "auto", "auto"), now), Effect::Same);
        assert_eq!(sc.restyle(&"all".into(), Look::named("red", "auto", "auto"), now), Effect::Changed);
        assert!(sc.marks.iter().all(|m| m.color == color("red").unwrap()));
        assert_eq!(sc.restyle(&"l".into(), Look::named("auto", "none", "auto"), now), Effect::Changed);
        assert_eq!(sc.marks[0].plate, None);
        assert_eq!(sc.restyle(&"x".into(), Look::named("red", "auto", "auto"), now), Effect::Missing);
    }

    #[test]
    fn our_pointer_carries_a_mark_to_its_new_place() {
        let now = Instant::now();
        let mut sc = Scene::default();
        put(&mut sc, "l", Shape::Text((1900.0, 100.0)), "靠边的字", now);
        let area = |sc: &Scene, t: Instant| sc.posed(t)[0].text_area(t, &Mono).unwrap().0;
        let t = now + MS(1000);
        let start = area(&sc, t);
        assert!(start[2] <= 1912.0, "pushed in from the edge");
        assert_eq!(sc.carry("l", (300.0, 400.0), Some((900.0, 900.0)), t, &Mono), Effect::Changed);
        assert_eq!(area(&sc, t), start, "it does not jump");
        assert_eq!(sc.tip(t), Some((900.0, 900.0)), "the pointer sets out from where it is");
        let s = sc.marks[0].slide.clone().unwrap();
        assert!(s.start > t && s.end < t + MS(1300), "{:?}", s.end - t);
        assert_eq!(area(&sc, s.start), start, "it waits for the pointer");
        assert!(holds(&grow(start, 2.0), sc.tip(s.start).unwrap()), "which takes hold of it");
        let mid = s.start + (s.end - s.start) / 2;
        let (a, p) = (area(&sc, mid), sc.tip(mid).unwrap());
        assert!(a[0] < start[0] && a[0] > 300.0 && holds(&grow(a, 2.0), p), "they move together: {a:?} {p:?}");
        assert!(sc.busy(mid) && sc.areas(mid, &Mono).contains(&a));
        assert_eq!((area(&sc, s.end)[0], area(&sc, s.end)[1]), (300.0, 400.0));
        assert_eq!(sc.tip(s.end), None, "lets go");
        // two at once: one pen carries them one after the other
        put(&mut sc, "m", Shape::Text((50.0, 50.0)), "第二段", s.end);
        sc.carry("l", (500.0, 500.0), None, s.end, &Mono);
        sc.carry("m", (700.0, 500.0), None, s.end, &Mono);
        let (a, b) = (sc.marks[0].slide.clone().unwrap(), sc.marks[1].slide.clone().unwrap());
        assert_eq!(b.out, a.end);
        assert_eq!(sc.carry("x", (0.0, 0.0), None, now, &Mono), Effect::Missing);
    }

    #[test]
    fn boxes_of_a_diagram_line_up_and_arrows_end_at_their_edges() {
        let now = Instant::now();
        let mut sc = Scene::default();
        put(&mut sc, "m", Shape::Box([200.0, 300.0, 400.0, 380.0]), "模型", now);
        put(&mut sc, "h", Shape::Box([600.0, 309.0, 805.0, 372.0]), "Harness", now);
        let Shape::Box(h) = sc.marks[1].shape else { panic!() };
        assert_eq!(h, [600.0, 300.0, 800.0, 380.0], "same height, same row, same width");
        // from middle to middle, and a little off
        put(&mut sc, "a", Shape::Arrow((300.0, 335.0), (700.0, 342.0)), "调用工具", now);
        let (s, e) = arrow(&mut sc, "a", now);
        assert_eq!((s.0, e.0), (411.0, 589.0), "just outside both boxes");
        assert_eq!(s.1, e.1, "level");
        // the words on the arrow are in its middle and have something behind them
        let t = now + MS(3000);
        let words = sc.draws(t, &Mono).into_iter().find(|d| matches!(d, Draw::Text { text, .. } if text == "调用工具"));
        let Some(Draw::Text { area, plate: Some(_), .. }) = words else { panic!() };
        assert!(((area[0] + area[2]) / 2.0 - 500.0).abs() < 6.0);
        assert!(!sc.marks.iter().any(Mark::points_at_something), "nothing here points at the screen");
        // a box that is carried away takes its arrows along
        assert_eq!(sc.carry("h", (600.0, 600.0), None, t, &Mono), Effect::Changed);
        let s = sc.marks[1].slide.clone().unwrap();
        let tip = |sc: &Scene, t: Instant| if let Shape::Arrow(_, b) = sc.posed(t)[2].shape { b } else { panic!() };
        assert_eq!(tip(&sc, s.start), e, "still where it was");
        let (mid, end) = (tip(&sc, s.start + (s.end - s.start) / 2), tip(&sc, s.end));
        assert!(e.1 < mid.1 && mid.1 < end.1, "{e:?} {mid:?} {end:?}");
        let Shape::Box(h) = sc.marks[1].shape else { panic!() };
        assert!(!holds(&h, end) && dist(end, (700.0, 640.0)) < 130.0, "{end:?}");
        // nearly under the first box means exactly under it
        sc.carry("h", (207.0, 600.0), None, t + MS(5000), &Mono);
        assert_eq!(sc.marks[1].shape, Shape::Box([200.0, 600.0, 400.0, 680.0]));
    }

    #[test]
    fn an_arrow_stays_with_the_text_it_starts_from() {
        let now = Instant::now();
        let mut sc = Scene::default();
        put(&mut sc, "c", Shape::Circle([300.0, 300.0, 380.0, 330.0]), "", now);
        put(&mut sc, "a", Shape::Arrow((790.0, 505.0), (390.0, 320.0)), "", now);
        put(&mut sc, "t", Shape::Text((800.0, 500.0)), "点这里", now);
        let (_, tip) = arrow(&mut sc, "a", now);
        sc.carry("t", (800.0, 700.0), None, now + MS(2000), &Mono);
        let (s, e) = arrow(&mut sc, "a", now + MS(2000));
        assert_eq!(s, (790.0, 705.0), "its start goes along");
        assert!(dist(e, tip) < 15.0, "its head stays at the circle: {e:?} {tip:?}");
    }

    #[test]
    fn an_arrow_on_a_background_is_not_pulled_to_its_edge() {
        let now = Instant::now();
        let mut sc = Scene::default();
        let mut bg = mark("bg", Shape::Box([0.0, 0.0, 1000.0, 800.0]), "", now);
        bg.plate = Some(WHITE);
        sc.put(bg, now);
        put(&mut sc, "a", Shape::Arrow((300.0, 300.0), (500.0, 500.0)), "", now);
        assert_eq!(arrow(&mut sc, "a", now), ((300.0, 300.0), (500.0, 500.0)));
        // a circle around a button on the screen: the arrow from the label stops at the loop
        put(&mut sc, "c", Shape::Circle([1300.0, 500.0, 1400.0, 540.0]), "", now);
        put(&mut sc, "b", Shape::Arrow((1600.0, 700.0), (1395.0, 535.0)), "", now);
        let (_, tip) = arrow(&mut sc, "b", now);
        assert!(!holds(&[1300.0, 500.0, 1400.0, 540.0], tip) && dist(tip, (1395.0, 535.0)) < 60.0, "{tip:?}");
    }

    #[test]
    fn words_fit_into_their_box() {
        let now = Instant::now();
        let m = mark("b", Shape::Box([100.0, 100.0, 200.0, 140.0]), "比较长的一句说明", now);
        let (area, font, _) = m.text_area(now, &Mono).unwrap();
        assert!(font < FONT && area[0] >= 100.0 && area[2] <= 200.0, "{area:?} {font}");
        assert_eq!((area[1] + area[3]) / 2.0, 120.0);
    }

    #[test]
    fn what_a_circle_goes_around_is_not_touched() {
        let now = Instant::now();
        let mut sc = Scene::default();
        let target = [400.0, 400.0, 600.0, 460.0];
        put(&mut sc, "c", Shape::Circle(target), "", now);
        let a = sc.areas(now, &Mono);
        assert!(a.len() > 8, "small pieces along the line");
        let hit = |p: P| a.iter().any(|r| holds(r, p));
        assert!(!hit((500.0, 430.0)) && !hit((420.0, 430.0)), "a change inside is still seen");
        assert!(sc.marks[0].strokes()[0].iter().all(|p| hit(*p)), "every point of the line is covered");
        put(&mut sc, "t", Shape::Text((700.0, 400.0)), "点这里", now);
        put(&mut sc, "d", Shape::Box([100.0, 700.0, 300.0, 800.0]), "一步", now);
        let seen = sc.seen(now, &Mono, 1);
        let covers: Vec<_> = seen.covers.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(covers, ["t", "d"], "a circle hides nothing");
        assert_eq!(seen.marks.iter().map(|m| m.points).collect::<Vec<_>>(), [true, true, false]);
        assert_eq!(seen.marks[1].what, "\"t\": white label on dark, line 1 \"点这里\"");
        assert!(seen.marks[0].what.contains("violet circle"));
    }

    #[test]
    fn a_text_under_the_mouse_shows_a_button_that_closes_only_it() {
        let now = Instant::now();
        let mut sc = Scene::default();
        put(&mut sc, "low", Shape::Text((100.0, 100.0)), "下面的一段话", now);
        put(&mut sc, "top", Shape::Text((150.0, 110.0)), "上面的一段话", now);
        put(&mut sc, "c", Shape::Circle([600.0, 100.0, 700.0, 140.0]), "", now);
        let now = now + MS(2000);
        sc.draws(now, &Mono);
        sc.hover((160.0, 120.0), false, now, &Mono);
        assert!(sc.button(now, &Mono).is_none(), "the text appeared under a resting mouse");
        sc.hover((160.0, 120.0), true, now, &Mono);
        let (id, r) = sc.button(now, &Mono).unwrap();
        assert_eq!(id, "top", "where two texts overlap, the one on top");
        let a = sc.marks[1].text_area(now, &Mono).unwrap().0;
        assert_eq!(((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0), (a[2], a[1]), "on the upper right corner");
        // the mouse goes to the button, half of which lies outside the text
        let outside = (r[2] - 2.0, r[1] + 2.0);
        let t = now + MS(2000);
        sc.hover(outside, true, t, &Mono);
        assert_eq!(sc.button(t, &Mono).unwrap().0, "top");
        sc.hover((900.0, 900.0), true, t + MS(100), &Mono);
        assert!(sc.button(t + MS(100), &Mono).is_some(), "it does not vanish at once");
        sc.hover((900.0, 900.0), false, t + MS(800), &Mono);
        assert!(sc.button(t + MS(800), &Mono).is_none());
        sc.hover((650.0, 120.0), true, t, &Mono);
        assert!(sc.button(t, &Mono).is_none(), "the empty center of a circle is transparent");
        assert_eq!(sc.close("top", t), Effect::Changed);
        assert_eq!(ids(&sc, t), ["low", "c"], "the others stay");
        assert_eq!(sc.seen(t, &Mono, 0).past[0].how, How::Closed);
    }

    #[test]
    fn the_closing_button_is_always_on_the_screen_and_never_on_the_words() {
        let now = Instant::now();
        for (place, at) in [
            (SCREEN, (5000.0, -100.0)),
            (SCREEN, (300.0, 0.0)),
            (Place { bounds: [2560.0, 249.0, 5120.0, 1689.0], scale: 1.5 }, (9000.0, 0.0)),
        ] {
            let mut sc = Scene::default();
            sc.put(Mark::new("t", Shape::Text(at), "靠边的一段话", Look::default(), place, now), now);
            let now = now + MS(2000);
            sc.draws(now, &Mono);
            let (a, _, pad) = sc.marks[0].text_area(now, &Mono).unwrap();
            sc.hover((a[0] + 5.0, a[1] + 5.0), true, now, &Mono);
            let (_, r) = sc.button(now, &Mono).unwrap();
            let b = place.bounds;
            assert!(r[0] >= b[0] && r[1] >= b[1] && r[2] <= b[2] && r[3] <= b[3], "{r:?} in {b:?}");
            // the round button against the corner of the letters
            let c = ((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0);
            assert!(dist(c, (a[2] - pad.0, a[1] + pad.1)) > (r[2] - r[0]) / 2.0 - 1.0, "{c:?} {a:?}");
        }
    }

    #[test]
    fn what_belongs_to_a_closed_text_goes_with_it() {
        let now = Instant::now();
        let mut sc = Scene::default();
        let mut y = 400.0;
        let mut explain = |sc: &mut Scene, id: &str, with: Option<&str>| {
            y += 100.0;
            let mut m = mark(id, Shape::Text((900.0, y)), "点这里", now);
            m.with = with.map(Into::into);
            sc.put(m, now);
        };
        put(&mut sc, "c1", Shape::Circle([300.0, 500.0, 400.0, 540.0]), "", now);
        put(&mut sc, "c2", Shape::Circle([300.0, 800.0, 400.0, 840.0]), "", now);
        explain(&mut sc, "t1", Some("c1"));
        explain(&mut sc, "t2", None);
        // the arrow ends at the circle it was drawn to
        put(&mut sc, "a", Shape::Arrow((880.0, 520.0), (405.0, 520.0)), "", now);
        sc.close("t1", now);
        assert_eq!(ids(&sc, now), ["c2", "t2"], "the circle it explains and the arrow to that circle");
        sc.close("t2", now);
        assert_eq!(ids(&sc, now), ["c2"], "nothing is guessed");
        explain(&mut sc, "t3", Some("c2"));
        explain(&mut sc, "t4", Some("c2"));
        sc.close("t3", now);
        assert_eq!(ids(&sc, now), ["c2", "t4"], "still explained by another text");
        // a box of a diagram takes only its own arrows along
        put(&mut sc, "b1", Shape::Box([1200.0, 100.0, 1400.0, 180.0]), "模型", now);
        put(&mut sc, "b2", Shape::Box([1600.0, 100.0, 1800.0, 180.0]), "工具", now);
        put(&mut sc, "b12", Shape::Arrow((1300.0, 140.0), (1700.0, 140.0)), "", now);
        sc.close("b1", now);
        assert_eq!(ids(&sc, now), ["c2", "t4", "b2"]);
        assert_eq!(sc.close("b1", now), Effect::Missing);
    }

    #[test]
    fn others_know_about_a_command_as_soon_as_it_is_done() {
        let areas = Arc::new(Mutex::new(0));
        let a = areas.clone();
        let ink = Ink::unseen(move |r| *a.lock().unwrap() = r.len());
        assert_eq!(ink.run(text("t", (100.0, 100.0), "你好")), Effect::Changed);
        let seen = ink.watch.seen();
        assert_eq!((seen.marks[0].text.as_str(), seen.rev, *areas.lock().unwrap()), ("你好", 1, 1));
        assert!(seen.settled_at.unwrap() > Instant::now());
        assert_eq!(ink.watch.cover_at(110, 110).as_deref(), Some("t"));
        assert_eq!(ink.watch.cover_at(90, 110), None);
        assert_eq!(ink.run(text("t", (100.0, 100.0), "你好")), Effect::Same);
        assert_eq!(ink.watch.rev(), 1, "nothing changed");
        ink.post(Cmd::Move { id: "t".into(), corner: (500.0, 300.0) });
        assert_eq!(ink.run(Cmd::Erase { which: Which::All }), Effect::Changed);
        assert_eq!(ink.watch.rev(), 3);
        assert!(ink.watch.seen().marks.is_empty() && ink.watch.cover_at(510, 310).is_none());
    }

    #[test]
    fn the_button_follows_the_real_mouse() {
        let ink = Ink::unseen(|_| ());
        ink.run(text("t", (100.0, 100.0), "你好"));
        let until = |want: bool| (0..100).any(|_| {
            std::thread::sleep(MS(10));
            ink.watch.0.button.lock().unwrap().is_some() == want
        });
        ink.watch.mouse_at(110, 110);
        assert!(until(true), "shown soon after the mouse is on the text");
        let r = ink.watch.0.button.lock().unwrap().clone().unwrap().1;
        assert_eq!(ink.watch.button_at(r[0] as i32 + 11, r[1] as i32 + 11).as_deref(), Some("t"));
        assert_eq!(ink.watch.button_at(110, 125), None, "the rest of the text is not a button");
        ink.watch.mouse_at(-300, 900);
        assert!(until(false), "and hidden a moment after it left");
        assert_eq!(ink.watch.button_at(r[0] as i32 + 11, r[1] as i32 + 11), None);
        let rev = ink.watch.rev();
        assert_eq!(ink.run(Cmd::Close { id: "t".into() }), Effect::Changed);
        assert_eq!(ink.watch.rev(), rev, "the model's picture is not outdated by it");
    }

    #[test]
    fn empty_interiors_pass_through_and_painted_parts_can_be_closed() {
        let (mut sc, now) = (Scene::default(), Instant::now());
        put(&mut sc, "box", Shape::Box([100.0, 100.0, 300.0, 200.0]), "", now);
        put(&mut sc, "circle", Shape::Circle([400.0, 100.0, 600.0, 200.0]), "", now);
        put(&mut sc, "filled", Shape::Circle([700.0, 100.0, 900.0, 200.0]), "图示", now);
        put(&mut sc, "line", Shape::Line(vec![(100.0, 300.0), (500.0, 700.0)]), "", now);
        let t = now + MS(2000);
        sc.draws(t, &Mono);
        for p in [(200.0, 150.0), (500.0, 150.0), (120.0, 680.0)] {
            assert!(Region::at(&sc.hits, p).is_none(), "{p:?}");
        }
        for (p, id) in [((210.0, 94.0), "box"), ((800.0, 150.0), "filled"), ((300.0, 500.0), "line")] {
            assert_eq!(Region::at(&sc.hits, p).unwrap().id, id);
            sc.hover(p, true, t, &Mono);
            let (name, r) = sc.button(t, &Mono).unwrap();
            assert_eq!(name, id);
            assert!(!holds(&r, p));
        }
    }

    #[test]
    fn dragging_a_box_takes_its_arrow_but_dragging_the_arrow_frees_it() {
        let (mut sc, now) = (Scene::default(), Instant::now());
        put(&mut sc, "b", Shape::Box([100.0, 100.0, 300.0, 200.0]), "", now);
        put(&mut sc, "a", Shape::Arrow((300.0, 150.0), (600.0, 150.0)), "", now);
        let t = now + MS(1500);
        let (s, e) = arrow(&mut sc, "a", t);
        sc.drag("b", (50.0, 0.0), t, &Mono);
        let (s1, e1) = arrow(&mut sc, "a", t);
        assert_eq!((s1, e1), (add(s, (50.0, 0.0)), e));
        let by = (0.0, 120.0);
        sc.drag("a", by, t, &Mono);
        sc.drag("b", (70.0, 0.0), t, &Mono);
        assert_eq!(arrow(&mut sc, "a", t), (add(s1, by), add(e1, by)));
        sc.close("b", t);
        assert_eq!(ids(&sc, t), ["a"]);
    }

    #[test]
    fn a_line_can_grow_mid_drag_but_a_replacement_is_not_grabbed() {
        let (mut sc, now) = (Scene::default(), Instant::now());
        let mut line = mark("l", Shape::Line(vec![(100.0, 100.0), (200.0, 100.0)]), "", now);
        line.more = true;
        sc.put(line, now);
        let t = now + MS(1000);
        sc.draws(t, &Mono);
        let hit = Region::at(&sc.hits, (150.0, 100.0)).unwrap().clone();
        let drag = |done| Cmd::Drag { hit: hit.clone(), by: (10.0, 20.0), at: None, done };
        assert_eq!(apply(&mut sc, drag(false), None, t, &Mono), Effect::Changed);
        put(&mut sc, "l", Shape::Line(vec![(100.0, 100.0), (200.0, 100.0), (300.0, 200.0)]), "", t);
        assert_eq!(apply(&mut sc, drag(true), None, t, &Mono), Effect::Changed);
        assert_eq!(sc.marks[0].shape, Shape::Line(vec![(120.0, 140.0), (220.0, 140.0), (320.0, 240.0)]));
        sc.close("l", t);
        put(&mut sc, "l", Shape::Text((400.0, 300.0)), "新的", t);
        assert_eq!(apply(&mut sc, drag(true), None, t, &Mono), Effect::Missing);
    }

    #[test]
    fn a_dragged_reply_stays_put_as_the_rest_arrives() {
        let (mut sc, now) = (Scene::default(), Instant::now());
        let reply = |words: &str, more| Cmd::Put {
            id: "r".into(), shape: Shape::Text((100.0, 100.0)), text: words.into(), more,
            look: Look::default(), stay: Stay::Keep, answer: true, with: None, place: SCREEN,
        };
        apply(&mut sc, reply("开头", true), None, now, &Mono);
        let t = now + MS(800);
        sc.drag("r", (200.0, 150.0), t, &Mono);
        for (words, more) in [("开头和中间", true), ("开头和中间和结尾", false)] {
            apply(&mut sc, reply(words, more), None, t, &Mono);
            let k = sc.get("r", t).unwrap();
            assert_eq!(k.shape, Shape::Text((300.0, 250.0)));
            assert_eq!(k.text, words);
        }
        assert!(sc.past.is_empty());
    }

    #[test]
    fn dragging_past_an_arrow_does_not_pick_it_up() {
        let (mut sc, now) = (Scene::default(), Instant::now());
        put(&mut sc, "t", Shape::Text((100.0, 100.0)), "拖动", now);
        put(&mut sc, "a", Shape::Arrow((400.0, 120.0), (800.0, 120.0)), "", now);
        let t = now + MS(1000);
        let before = arrow(&mut sc, "a", t);
        sc.drag("t", (300.0, 0.0), t, &Mono);
        sc.drag("t", (300.0, 0.0), t, &Mono);
        assert_eq!(arrow(&mut sc, "a", t), before);
    }

    #[test]
    fn a_text_can_be_dragged_within_its_display_and_arrows_follow() {
        let now = Instant::now();
        let mut sc = Scene::default();
        put(&mut sc, "c", Shape::Circle([300.0, 300.0, 380.0, 340.0]), "", now);
        put(&mut sc, "a", Shape::Arrow((790.0, 505.0), (390.0, 320.0)), "", now);
        let mut m = mark("t1", Shape::Text((800.0, 500.0)), "拖我看看", now);
        m.stay = Stay::Short;
        sc.put(m, now);
        put(&mut sc, "t2", Shape::Text((840.0, 510.0)), "另一个标注", now);
        let t = now + MS(2000);
        let (_, tip) = arrow(&mut sc, "a", t);
        let before = sc.get("t1", t).unwrap().text_area(t, &Mono).unwrap().0;
        assert_eq!(sc.drag("t1", (120.0, -80.0), t, &Mono), Effect::Changed);
        let after = sc.get("t1", t).unwrap().text_area(t, &Mono).unwrap().0;
        assert_eq!((after[0] - before[0], after[1] - before[1]), (120.0, -80.0));
        assert_eq!(sc.marks.last().unwrap().id, "t1", "dragged text is brought to front");
        let (s, e) = arrow(&mut sc, "a", t);
        assert_eq!(s, (910.0, 425.0), "arrow start moves along with the dragged text");
        assert!(dist(e, tip) < 15.0, "arrow head stays at the circle");
        // clamped cleanly at the screen edge, with no dead zone when dragged back
        assert_eq!(sc.drag("t1", (5000.0, 5000.0), t, &Mono), Effect::Changed);
        let edge = sc.get("t1", t).unwrap().text_area(t, &Mono).unwrap().0;
        assert!(edge[2] <= 1920.0 - BUTTON + 0.1 && edge[3] <= 1080.0 - BUTTON + 0.1, "{edge:?}");
        assert_eq!(sc.drag("t1", (-30.0, -20.0), t, &Mono), Effect::Changed);
        let back = sc.get("t1", t).unwrap().text_area(t, &Mono).unwrap().0;
        assert!((back[0] - (edge[0] - 30.0)).abs() < 0.1 && (back[1] - (edge[1] - 20.0)).abs() < 0.1, "{edge:?} -> {back:?}");
        // dragging through Ink updates Watch without bumping rev
        let ink = Ink::unseen(|_| ());
        ink.run(text("m", (100.0, 100.0), "可拖动"));
        let rev = ink.watch.rev();
        let hit = ink.watch.wait_for_mark(110, 115);
        assert_eq!(hit.id, "m");
        assert_eq!(ink.run(Cmd::Drag { hit, by: (200.0, 150.0), at: None, done: true }), Effect::Changed);
        assert_eq!(ink.watch.rev(), rev);
        assert!(ink.watch.mark_at(110, 115).is_none());
        assert_eq!(ink.watch.wait_for_mark(310, 265).id, "m");
    }

    struct Multi(Vec<(Place, Rf)>);

    impl Measure for Multi {
        fn places(&self) -> Vec<Place> {
            self.0.iter().map(|(p, _)| *p).collect()
        }

        fn work_area(&self, bounds: Rf) -> Rf {
            self.0.iter().find(|(p, _)| p.bounds == bounds).map_or(bounds, |(_, w)| *w)
        }

        fn text(&self, text: &str, font: f32, max_w: f32) -> (f32, f32) {
            Mono.text(text, font, max_w)
        }
    }

    fn desk() -> (Place, Place, Place, Multi) {
        let left = Place { bounds: [-1920.0, 200.0, 0.0, 1280.0], scale: 1.0 };
        let main = Place { bounds: [0.0, 0.0, 2560.0, 1440.0], scale: 1.5 };
        let low = Place { bounds: [0.0, 1440.0, 1920.0, 2520.0], scale: 1.0 };
        let m = Multi(vec![
            (left, [-1920.0, 200.0, 0.0, 1240.0]),
            (main, [0.0, 0.0, 2560.0, 1392.0]),
            (low, [0.0, 1440.0, 1920.0, 2480.0]),
        ]);
        (left, main, low, m)
    }

    #[test]
    fn text_and_shapes_cross_screens_straddle_seams_and_adapt_to_scaling() {
        let (left, main, low, m) = desk();
        let (mut sc, now) = (Scene::default(), Instant::now());
        let t = now + MS(2500);

        // Fresh marks placed by the model stay on their own display until dragged.
        sc.put(Mark::new("edge", Shape::Text((10.0, 20.0)), "靠左边的说明", Look::default(), main, now), now);
        let initial = sc.get("edge", t).unwrap().text_area(t, &m).unwrap().0;
        assert!(initial[0] >= 0.0, "{initial:?}");

        // Drag across x = 0 so the text straddles the left and primary displays without clipping.
        sc.put(Mark::new("r", Shape::Text((120.0, 400.0)), "跨屏幕的文字标注", Look::default(), main, now), now);
        let before = sc.get("r", t).unwrap().text_area(t, &m).unwrap().0;
        let mut hand = (before[0] + 60.0, before[1] + 20.0);
        let mut step = |sc: &mut Scene, id: &str, dx: f32, dy: f32| {
            hand = (hand.0 + dx, hand.1 + dy);
            (sc.drag_at(id, (dx, dy), Some(hand), t, &m), hand)
        };
        assert_eq!(step(&mut sc, "r", -220.0, 0.0).0, Effect::Changed);
        let seam = sc.get("r", t).unwrap().text_area(t, &m).unwrap().0;
        assert!(seam[0] < -40.0 && seam[2] > 40.0, "straddles x=0: {seam:?}");
        let draws = sc.draws(t, &m);
        let Some(Draw::Words { clip, .. }) = draws.iter().find(|d| matches!(d, Draw::Words { text, .. } if text == "跨屏幕的文字标注")) else {
            panic!("missing straddling words");
        };
        assert!(clip[0] <= -1920.0 && clip[2] >= 2560.0, "unclipped across seam: {clip:?}");
        assert_eq!(Region::at(&sc.hits, (-25.0, seam[1] + 15.0)).unwrap().id, "r");
        assert_eq!(Region::at(&sc.hits, (25.0, seam[1] + 15.0)).unwrap().id, "r");
        sc.get("r", t).unwrap().dragging = false;
        sc.hover((-25.0, seam[1] + 15.0), true, t, &m);
        let (_, cross) = sc.button(t, &m).unwrap();
        assert!(((cross[0] + cross[2]) * 0.5 - seam[2]).abs() < 1.0, "close button stays on upper-right corner on primary: {cross:?} vs {seam:?}");

        // Continue dragging onto the 100 % left display: scaling drops from 1.5 to 1.0 without cursor slip or boundary flutter.
        for dx in [-40.0, -40.0, -3.0, 2.0, -2.0, 3.0, -300.0] {
            let (_, cur) = step(&mut sc, "r", dx, 0.0);
            let a = sc.get("r", t).unwrap().text_area(t, &m).unwrap().0;
            assert!(holds(&grow(a, 1.0), cur), "cursor {cur:?} stayed on text {a:?}");
        }
        let on_left = sc.get("r", t).unwrap();
        assert_eq!(on_left.place, left);
        let (a_left, font_left, _) = on_left.text_area(t, &m).unwrap();
        assert!((font_left - FONT).abs() < 0.01 && a_left[2] < 0.0, "{a_left:?} {font_left}");
        // Respects the left display's outer edge and taskbar.
        step(&mut sc, "r", -5000.0, 5000.0);
        let clamped = sc.get("r", t).unwrap().text_area(t, &m).unwrap().0;
        assert!(clamped[0] >= -1920.0 + BUTTON - 0.1 && clamped[3] <= 1240.0 - BUTTON + 0.1, "{clamped:?}");

        // Dragging at the top of primary (above the staggered left screen) glides smoothly down the bridge ramp into the left screen.
        for _ in 0..30 {
            sc.drag("edge", (-30.0, 0.0), t, &m);
        }
        let ramped = sc.get("edge", t).unwrap().text_area(t, &m).unwrap().0;
        assert!(ramped[0] < -100.0 && ramped[1] >= 200.0 + BUTTON - 0.1, "entered staggered left display cleanly: {ramped:?}");

        // Short text can also straddle a vertical seam (between primary and the bottom display).
        sc.put(Mark::new("v", Shape::Text((300.0, 1300.0)), "上下接缝", Look::default(), main, now), now);
        sc.drag("v", (0.0, 110.0), t, &m);
        let v_seam = sc.get("v", t).unwrap().text_area(t, &m).unwrap().0;
        assert!(v_seam[1] < 1440.0 && v_seam[3] > 1440.0, "straddles y=1440: {v_seam:?}");

        // Shapes and attached arrows also cross screens and rescale cleanly.
        for k in &mut sc.marks {
            k.dragging = false;
        }
        sc.put(Mark::new("b1", Shape::Box([400.0, 500.0, 640.0, 590.0]), "主屏节点", Look::default(), main, now), now);
        sc.put(Mark::new("b2", Shape::Box([200.0, 500.0, 440.0, 590.0]), "跨屏节点", Look::default(), main, now), now);
        sc.put(Mark::new("ab", Shape::Arrow((520.0, 545.0), (320.0, 545.0)), "", Look::default(), main, now), now);
        sc.drag_at("b2", (-900.0, 0.0), Some((-600.0, 545.0)), t, &m);
        sc.get("b2", t).unwrap().dragging = false;
        let b2 = sc.get("b2", t).unwrap();
        assert_eq!(b2.place, left);
        let Shape::Box(r2) = b2.shape else { panic!() };
        assert!(((r2[2] - r2[0]) - 240.0 / 1.5).abs() < 2.0 && r2[2] < 0.0, "box rescaled to 100 % on left display: {r2:?}");
        let (a_start, a_end) = arrow(&mut sc, "ab", t);
        assert!(a_start.0 > 350.0 && a_end.0 < -400.0, "arrow spans from primary to left display: {a_start:?} -> {a_end:?}");
        sc.draws(t, &m);
        let on_shaft = lerp(a_start, a_end, 0.85);
        sc.hover(on_shaft, true, t, &m);
        let (closed_id, cross_ab) = sc.button(t, &m).unwrap();
        assert!(closed_id == "ab" && cross_ab[2] < 0.0, "arrow close button appears on the left display beside mouse: {cross_ab:?}");

        // Model move_mark (`carry`) slides smoothly across displays and updates `place`.
        sc.put(Mark::new("mv", Shape::Text((300.0, 500.0)), "挪到副屏", Look::default(), main, now), now);
        assert_eq!(sc.carry("mv", (-800.0, 500.0), Some((400.0, 400.0)), t, &m), Effect::Changed);
        let slide = sc.get("mv", t).unwrap().slide.clone().unwrap();
        let mid_t = slide.start + (slide.end - slide.start) / 2;
        let mid_x = sc.posed(mid_t).into_iter().find(|k| k.id == "mv").unwrap().text_area(mid_t, &m).unwrap().0[0];
        assert!(mid_x < 300.0 && mid_x > -800.0, "slides across border without jumping: {mid_x}");
        let landed = sc.get("mv", slide.end).unwrap();
        assert_eq!(landed.place, left);
        assert!((landed.text_area(slide.end, &m).unwrap().0[0] - -800.0).abs() < 1.0);
        let _ = low;
    }

    #[test]
    fn streaming_and_tall_texts_keep_working_across_displays() {
        let (left, main, low, m) = desk();
        let (mut sc, now) = (Scene::default(), Instant::now());
        let reply = |words: &str, more| Cmd::Put {
            id: "stream".into(),
            shape: Shape::Text((200.0, 400.0)),
            text: words.into(),
            more,
            look: Look::default(),
            stay: Stay::Keep,
            answer: true,
            with: None,
            place: main,
        };
        apply(&mut sc, reply("第一句", true), None, now, &m);
        let t = now + MS(1000);
        sc.drag_at("stream", (-900.0, 50.0), Some((-650.0, 460.0)), t, &m);
        for (words, more) in [("第一句，继续在副屏写", true), ("第一句，继续在副屏写完。", false)] {
            apply(&mut sc, reply(words, more), None, t + MS(100), &m);
            let k = sc.get("stream", t + MS(100)).unwrap();
            assert_eq!(k.place, left);
            assert!(k.text_area(t + MS(100), &m).unwrap().0[2] < 0.0);
            assert_eq!(k.text, words);
        }

        // A tall text scrolls vertically without spilling onto the monitor below, crosses horizontally unclipped,
        // and crosses downward onto the lower monitor when pulled down from line 1.
        let tall_words = "长标注内容\n".repeat(70) + "末尾行";
        sc.put(Mark::new("tall", Shape::Text((300.0, 100.0)), &tall_words, Look::default(), main, now), now);
        let t = now + MS(3000);
        sc.drag_at("tall", (0.0, -300.0), Some((400.0, 200.0)), t, &m);
        let draws = sc.draws(t, &m);
        let Some(Draw::Words { clip, .. }) = draws.iter().find(|d| matches!(d, Draw::Words { text, .. } if text.ends_with("末尾行"))) else {
            panic!("missing tall words");
        };
        assert_eq!(clip[3], 1392.0, "never spills onto the monitor below");
        assert!(sc.get("tall", t).unwrap().scroll > 250.0);

        // Drag sideways across the left seam onto the 100 % left display.
        sc.drag_at("tall", (-420.0, 0.0), Some((20.0, 500.0)), t, &m);
        let seam_area = sc.get("tall", t).unwrap().text_area(t, &m).unwrap().0;
        assert!(seam_area[0] < 0.0 && seam_area[2] > 0.0, "tall text straddles horizontal seam: {seam_area:?}");
        sc.drag_at("tall", (-700.0, 0.0), Some((-680.0, 500.0)), t, &m);
        let on_left = sc.get("tall", t).unwrap();
        assert_eq!(on_left.place, left);
        assert!((on_left.scroll - 300.0 / 1.5).abs() < 2.0, "scroll scaled proportionally: {}", on_left.scroll);

        // Move back to primary, scroll back to top, release, then pull down onto the bottom display.
        sc.drag_at("tall", (1100.0, 0.0), Some((400.0, 500.0)), t, &m);
        sc.drag_at("tall", (0.0, 5000.0), Some((400.0, 900.0)), t, &m);
        sc.get("tall", t).unwrap().dragging = false;
        assert_eq!(sc.get("tall", t).unwrap().scroll, 0.0);
        sc.drag_at("tall", (0.0, 700.0), Some((400.0, 1600.0)), t, &m);
        assert_eq!(sc.get("tall", t).unwrap().place, low);
    }
}
