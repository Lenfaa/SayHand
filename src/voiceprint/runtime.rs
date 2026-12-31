//! Live voiceprint services: a passive bounded sliding-window worker and a sentence gate.
//!
//! The passive worker never affects the command path. The sentence gate is called only after a
//! complete sentence was transcribed and is still before `ListenEv::Words` reaches Agent.

use crate::audio::{self, VoiceFrame, VoiceTap};
use crate::config::{Voiceprint, VoiceprintFailPolicy, VoiceprintMode};
use crate::log::Log;
use crate::transcriber;
use crate::voiceprint::embedding::{self, Decision};
use crate::voiceprint::model::Model;
use crate::voiceprint::store::{Enrolled, Store};
use anyhow::{Context, Result, bail};
use serde_json::json;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Instant;

/// 640 ms of queued 40 ms chunks. When inference falls behind, the audio thread drops a chunk and
/// the worker detects the sequence gap instead of silently joining unrelated audio.
const TAP_CHUNKS: usize = 16;

struct Engine {
    cfg: Voiceprint,
    log: Log,
    model: Model,
    enrolled: Enrolled,
}

#[derive(Clone)]
enum Live {
    Ready(Arc<Engine>),
    Unavailable { cfg: Voiceprint, log: Log, why: Arc<str> },
}

static NEXT_RUNTIME: AtomicU64 = AtomicU64::new(1);
static LIVE: LazyLock<RwLock<Option<(u64, Live)>>> = LazyLock::new(|| RwLock::new(None));

/// Keeps the bounded audio tap and sentence gate installed for as long as the run lasts.
pub struct Runtime {
    token: u64,
    _tap: Option<VoiceTap>,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        if let Ok(mut live) = LIVE.write()
            && live.as_ref().is_some_and(|(token, _)| *token == self.token)
        {
            live.take();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentVerdict {
    pub allow: bool,
    pub mark: bool,
    decision: Option<Decision>,
}

pub fn start(cfg: &Voiceprint, log: Log, gates_commands: bool) -> Result<Option<Runtime>> {
    if !cfg.enabled {
        return Ok(None);
    }
    cfg.check().map_err(anyhow::Error::msg)?;
    supported(cfg, gates_commands)?;
    if LIVE.read().map_err(|_| anyhow::anyhow!("voiceprint live lock is poisoned"))?.is_some() {
        bail!("a voiceprint live service is already running");
    }

    let (live, tap) = match prepare(cfg) {
        Ok((model, enrolled)) => {
            let manifest = model.manifest();
            log.ev(
                "voiceprint",
                json!({
                    "state": "ready",
                    "passive": true,
                    "profile": enrolled.profile,
                    "model": manifest.id,
                    "mode": mode(&cfg.mode),
                    "policy": policy(&cfg.fail_policy),
                    "window_ms": cfg.window_ms,
                    "hop_ms": cfg.hop_ms
                }),
            );
            let engine = Arc::new(Engine { cfg: cfg.clone(), log: log.clone(), model, enrolled });
            let (tap, frames) = audio::voice_tap(TAP_CHUNKS)?;
            let worker = engine.clone();
            let worker_log = log.clone();
            if let Err(error) = std::thread::Builder::new()
                .name("sayhand-voiceprint".into())
                .spawn(move || run_worker(worker, worker_log, frames))
                .context("无法启动声纹旁路线程")
            {
                return Err(error);
            }
            (Live::Ready(engine), Some(tap))
        }
        Err(error) => {
            let why = format!("{error:#}");
            log.ev(
                "voiceprint",
                json!({"state": "unavailable", "mode": mode(&cfg.mode), "policy": policy(&cfg.fail_policy), "why": why}),
            );
            (Live::Unavailable { cfg: cfg.clone(), log: log.clone(), why: Arc::from(why) }, None)
        }
    };
    let token = NEXT_RUNTIME.fetch_add(1, Ordering::Relaxed);
    *LIVE.write().map_err(|_| anyhow::anyhow!("voiceprint live lock is poisoned"))? = Some((token, live));
    Ok(Some(Runtime { token, _tap: tap }))
}

fn supported(cfg: &Voiceprint, gates_commands: bool) -> Result<()> {
    if cfg.mode == VoiceprintMode::MultiUser {
        bail!("[voiceprint] mode = \"multi_user\" 尚未实现");
    }
    if cfg.mode == VoiceprintMode::AttributionOnly && cfg.fail_policy == VoiceprintFailPolicy::Reject {
        bail!("[voiceprint] attribution_only 不能与 fail_policy = \"reject\" 同用");
    }
    if cfg.fail_policy == VoiceprintFailPolicy::Reject && !gates_commands {
        bail!("[voiceprint] 当前持续语音模型不经过 Gate，不能安全启用 fail_policy = \"reject\"");
    }
    Ok(())
}

/// True after an enabled runtime has installed a sentence gate.
pub fn live_active() -> bool {
    LIVE.read().is_ok_and(|live| live.is_some())
}

/// Judge one delivered sentence on a blocking worker. Disabled voiceprints allow without work.
pub async fn judge_segment(sound: Vec<i16>) -> SegmentVerdict {
    if !live_active() {
        return SegmentVerdict { allow: true, mark: false, decision: None };
    }
    match tokio::task::spawn_blocking(move || judge_now(&sound)).await {
        Ok(verdict) => verdict,
        Err(error) => {
            let why = format!("sentence worker failed: {error}");
            if let Ok(live) = LIVE.read()
                && let Some((_, live)) = live.as_ref()
            {
                match live {
                    Live::Ready(engine) => engine.failed(&why),
                    Live::Unavailable { cfg, log, why } => unavailable(cfg, log, why),
                }
            } else {
                SegmentVerdict { allow: true, mark: false, decision: None }
            }
        }
    }
}

fn judge_now(sound: &[i16]) -> SegmentVerdict {
    let Some(live) = LIVE.read().ok().and_then(|live| live.as_ref().map(|(_, live)| live.clone())) else {
        return SegmentVerdict { allow: true, mark: false, decision: None };
    };
    match live {
        Live::Ready(engine) => engine.judge(sound),
        Live::Unavailable { cfg, log, why } => unavailable(&cfg, &log, &why),
    }
}

impl Engine {
    fn judge(&self, sound: &[i16]) -> SegmentVerdict {
        let began = Instant::now();
        let vectors = match self.model.windows(sound, self.cfg.window_ms) {
            Ok(vectors) => vectors,
            Err(error) => return self.failed(&format!("{error:#}")),
        };
        let embedding = match embedding::average_embeddings(&vectors, self.model.manifest().embedding_dimension) {
            Ok(embedding) => embedding,
            Err(error) => return self.failed(&format!("{error:#}")),
        };
        let score = match embedding::cosine(&embedding, &self.enrolled.embedding) {
            Ok(score) => score,
            Err(error) => return self.failed(&format!("{error:#}")),
        };
        let decision = embedding::decide(score, self.cfg.threshold, self.cfg.reject_threshold);
        let verdict = policy_verdict(self.cfg.fail_policy, decision);
        self.log.ev(
            "voiceprint",
            json!({
                "state": "segment",
                "profile": self.enrolled.profile,
                "decision": decision.name(),
                "score": ((score as f64) * 1_000_000.0).round() / 1_000_000.0,
                "ms": began.elapsed().as_millis() as u64,
                "mode": mode(&self.cfg.mode),
                "policy": policy(&self.cfg.fail_policy),
                "allow": verdict.allow,
                "mark": verdict.mark
            }),
        );
        verdict
    }

    fn failed(&self, why: &str) -> SegmentVerdict {
        self.log.ev(
            "voiceprint",
            json!({"state": "failed", "stage": "segment", "policy": policy(&self.cfg.fail_policy), "why": why}),
        );
        failure(&self.cfg)
    }
}

fn unavailable(cfg: &Voiceprint, log: &Log, why: &str) -> SegmentVerdict {
    log.ev(
        "voiceprint",
        json!({"state": "gate_unavailable", "policy": policy(&cfg.fail_policy), "why": why}),
    );
    failure(cfg)
}

fn failure(cfg: &Voiceprint) -> SegmentVerdict {
    SegmentVerdict {
        allow: cfg.fail_policy != VoiceprintFailPolicy::Reject,
        mark: cfg.fail_policy == VoiceprintFailPolicy::AllowAndMark,
        decision: None,
    }
}

fn policy_verdict(policy: VoiceprintFailPolicy, decision: Decision) -> SegmentVerdict {
    SegmentVerdict {
        allow: policy != VoiceprintFailPolicy::Reject || decision != Decision::Other,
        mark: policy == VoiceprintFailPolicy::AllowAndMark,
        decision: Some(decision),
    }
}

fn run_worker(engine: Arc<Engine>, log: Log, frames: Receiver<VoiceFrame>) {
    let window = audio::RATE as usize * engine.cfg.window_ms as usize / 1000;
    let hop = audio::RATE as usize * engine.cfg.hop_ms as usize / 1000;
    let mut windows = Windows::new(window, hop);
    while let Ok(frame) = frames.recv() {
        let Some(sound) = windows.push(frame) else { continue };
        if !transcriber::speaks(&sound) {
            continue;
        }
        let began = Instant::now();
        let vector = match engine.model.windows(&sound, engine.cfg.window_ms) {
            Ok(mut all) if all.len() == 1 => all.pop().expect("there is one"),
            Ok(_) => {
                log.ev("voiceprint", json!({"state": "failed", "why": "internal window count mismatch"}));
                return;
            }
            Err(error) => {
                log.ev("voiceprint", json!({"state": "failed", "why": format!("{error:#}")}));
                return;
            }
        };
        let score = match embedding::cosine(&vector, &engine.enrolled.embedding) {
            Ok(score) => score,
            Err(error) => {
                log.ev("voiceprint", json!({"state": "failed", "why": format!("{error:#}")}));
                return;
            }
        };
        let decision = embedding::decide(score, engine.cfg.threshold, engine.cfg.reject_threshold);
        log.ev(
            "voiceprint",
            json!({
                "state": "score",
                "passive": true,
                "profile": engine.enrolled.profile,
                "decision": decision.name(),
                "score": ((score as f64) * 1_000_000.0).round() / 1_000_000.0,
                "ms": began.elapsed().as_millis() as u64,
                "mode": mode(&engine.cfg.mode),
                "policy": policy(&engine.cfg.fail_policy),
                "mark": engine.cfg.fail_policy == VoiceprintFailPolicy::AllowAndMark
            }),
        );
    }
}

fn prepare(cfg: &Voiceprint) -> Result<(Model, Enrolled)> {
    let store = Store::usual(cfg)?;
    let enrolled = store.load(&cfg.profile)?;
    let model = Model::open(cfg)?;
    let manifest = model.manifest();
    let configured_hash = cfg.model_sha256.trim().to_ascii_lowercase();
    if !enrolled.matches_model(
        &manifest.id,
        &configured_hash,
        manifest.sample_rate,
        manifest.window_ms,
        manifest.embedding_dimension,
    ) {
        bail!("注册声纹与当前模型不兼容");
    }
    Ok((model, enrolled))
}

fn mode(mode: &VoiceprintMode) -> &'static str {
    match mode {
        VoiceprintMode::SoftGate => "soft_gate",
        VoiceprintMode::AttributionOnly => "attribution_only",
        VoiceprintMode::MultiUser => "multi_user",
    }
}

fn policy(policy: &VoiceprintFailPolicy) -> &'static str {
    match policy {
        VoiceprintFailPolicy::AllowAndMark => "allow_and_mark",
        VoiceprintFailPolicy::Reject => "reject",
        VoiceprintFailPolicy::LogOnly => "log_only",
    }
}

/// A continuous tail with a fixed maximum length, scored every `hop` samples.
#[derive(Default)]
pub(super) struct Windows {
    sound: VecDeque<i16>,
    width: usize,
    hop: usize,
    since_score: usize,
    stream: Option<u64>,
    sequence: u64,
}

impl Windows {
    fn new(width: usize, hop: usize) -> Self {
        Self { sound: VecDeque::with_capacity(width), width, hop, since_score: 0, stream: None, sequence: 0 }
    }

    fn reset(&mut self, stream: u64, sequence: u64) {
        self.sound.clear();
        self.since_score = 0;
        self.stream = Some(stream);
        self.sequence = sequence;
    }

    fn push(&mut self, frame: VoiceFrame) -> Option<Vec<i16>> {
        if frame.samples.len() != audio::CHUNK || self.width < audio::CHUNK || self.hop == 0 {
            self.sound.clear();
            self.since_score = 0;
            self.stream = None;
            return None;
        }
        let continuous = self.stream == Some(frame.stream) && self.sequence.checked_add(1) == Some(frame.sequence);
        if !continuous {
            self.reset(frame.stream, frame.sequence);
        } else {
            self.sequence = frame.sequence;
        }
        self.sound.extend(frame.samples);
        while self.sound.len() > self.width {
            self.sound.pop_front();
        }
        self.since_score = self.since_score.saturating_add(audio::CHUNK);
        if self.sound.len() == self.width && self.since_score >= self.hop {
            self.since_score = 0;
            Some(self.sound.iter().copied().collect())
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(stream: u64, sequence: u64) -> VoiceFrame {
        VoiceFrame { stream, sequence, samples: vec![0; audio::CHUNK] }
    }

    #[test]
    fn a_tail_is_scored_after_one_window_then_every_hop() {
        let mut w = Windows::new(4 * audio::CHUNK, audio::CHUNK);
        for sequence in 0..8 {
            let scored = w.push(frame(1, sequence)).is_some();
            assert_eq!(scored, sequence >= 3, "sequence {sequence}");
        }
    }

    #[test]
    fn a_dropped_chunk_resets_instead_of_joining_unrelated_audio() {
        let mut w = Windows::new(3 * audio::CHUNK, audio::CHUNK);
        assert!(w.push(frame(1, 0)).is_none());
        assert!(w.push(frame(1, 1)).is_none());
        assert!(w.push(frame(1, 3)).is_none(), "the gap starts a new tail");
        assert!(w.push(frame(1, 4)).is_none());
        assert!(w.push(frame(1, 5)).is_some());
    }

    #[test]
    fn a_new_audio_stream_resets_the_tail() {
        let mut w = Windows::new(2 * audio::CHUNK, audio::CHUNK);
        assert!(w.push(frame(1, 0)).is_none());
        assert!(w.push(frame(2, 0)).is_none(), "zero may be continuous in number, but not in stream");
        assert!(w.push(frame(2, 1)).is_some());
    }

    #[test]
    fn unsupported_live_gates_are_not_silently_treated_as_log_only() {
        let mut cfg = Voiceprint::default();
        cfg.enabled = true;
        cfg.mode = VoiceprintMode::MultiUser;
        assert!(supported(&cfg, true).is_err());
        cfg.mode = VoiceprintMode::SoftGate;
        cfg.fail_policy = VoiceprintFailPolicy::Reject;
        assert!(supported(&cfg, true).is_ok());
        assert!(supported(&cfg, false).is_err(), "continuous Live bypasses Gate");
        cfg.mode = VoiceprintMode::AttributionOnly;
        assert!(supported(&cfg, true).is_err());
        cfg.mode = VoiceprintMode::SoftGate;
        cfg.fail_policy = VoiceprintFailPolicy::LogOnly;
        assert!(supported(&cfg, false).is_ok());
    }

    #[test]
    fn unavailable_voiceprint_obeys_the_configured_failure_policy() {
        let mut cfg = Voiceprint::default();
        cfg.fail_policy = VoiceprintFailPolicy::AllowAndMark;
        assert_eq!(failure(&cfg), SegmentVerdict { allow: true, mark: true, decision: None });
        cfg.fail_policy = VoiceprintFailPolicy::LogOnly;
        assert_eq!(failure(&cfg), SegmentVerdict { allow: true, mark: false, decision: None });
        cfg.fail_policy = VoiceprintFailPolicy::Reject;
        assert_eq!(failure(&cfg), SegmentVerdict { allow: false, mark: false, decision: None });
    }

    #[test]
    fn reject_blocks_confident_others_but_not_uncertain_or_the_owner() {
        assert!(!policy_verdict(VoiceprintFailPolicy::Reject, Decision::Other).allow);
        assert!(policy_verdict(VoiceprintFailPolicy::Reject, Decision::Uncertain).allow);
        assert!(policy_verdict(VoiceprintFailPolicy::Reject, Decision::Owner).allow);
        assert!(policy_verdict(VoiceprintFailPolicy::LogOnly, Decision::Other).allow);
        assert!(policy_verdict(VoiceprintFailPolicy::AllowAndMark, Decision::Other).mark);
    }
}
