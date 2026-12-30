//! Passive, bounded sliding-window speaker scores.
//!
//! This worker never feeds a decision back into transcription or the executor. It can therefore
//! make a late classification without delaying or suppressing the existing command path.

use crate::audio::{self, VoiceFrame, VoiceTap};
use crate::config::{Voiceprint, VoiceprintFailPolicy, VoiceprintMode};
use crate::log::Log;
use crate::transcriber;
use crate::voiceprint::embedding;
use crate::voiceprint::model::Model;
use crate::voiceprint::store::Store;
use anyhow::{Context, Result, bail};
use serde_json::json;
use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::time::Instant;

/// 640 ms of queued 40 ms chunks. When inference falls behind, the audio thread drops a chunk and
/// the worker detects the sequence gap instead of silently joining unrelated audio.
const TAP_CHUNKS: usize = 16;

/// Keeps the bounded audio tap installed for as long as the run lasts.
pub struct Runtime {
    _tap: VoiceTap,
}

pub fn start(cfg: &Voiceprint, log: Log) -> Result<Option<Runtime>> {
    if !cfg.enabled {
        return Ok(None);
    }
    cfg.check().map_err(anyhow::Error::msg)?;
    supported(cfg)?;
    let (tap, frames) = audio::voice_tap(TAP_CHUNKS)?;
    let worker_cfg = cfg.clone();
    let worker_log = log.clone();
    std::thread::Builder::new()
        .name("sayhand-voiceprint".into())
        .spawn(move || run_worker(worker_cfg, worker_log, frames))
        .context("无法启动声纹旁路线程")?;
    Ok(Some(Runtime { _tap: tap }))
}

fn supported(cfg: &Voiceprint) -> Result<()> {
    if cfg.mode == VoiceprintMode::MultiUser {
        bail!("[voiceprint] mode = \"multi_user\" 尚未实现");
    }
    if cfg.fail_policy == VoiceprintFailPolicy::Reject {
        bail!("[voiceprint] fail_policy = \"reject\" 尚未接入；当前旁路只能使用 allow_and_mark 或 log_only");
    }
    Ok(())
}

fn run_worker(cfg: Voiceprint, log: Log, frames: Receiver<VoiceFrame>) {
    let prepared = prepare(&cfg);
    let (model, enrolled) = match prepared {
        Ok(value) => value,
        Err(error) => {
            log.ev(
                "voiceprint",
                json!({"state": "unavailable", "mode": mode(&cfg.mode), "policy": policy(&cfg.fail_policy), "why": format!("{error:#}")}),
            );
            return;
        }
    };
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

    let window = audio::RATE as usize * cfg.window_ms as usize / 1000;
    let hop = audio::RATE as usize * cfg.hop_ms as usize / 1000;
    let mut windows = Windows::new(window, hop);
    while let Ok(frame) = frames.recv() {
        let Some(sound) = windows.push(frame) else { continue };
        if !transcriber::speaks(&sound) {
            continue;
        }
        let began = Instant::now();
        let vector = match model.windows(&sound, cfg.window_ms) {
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
        let score = match embedding::cosine(&vector, &enrolled.embedding) {
            Ok(score) => score,
            Err(error) => {
                log.ev("voiceprint", json!({"state": "failed", "why": format!("{error:#}")}));
                return;
            }
        };
        let decision = embedding::decide(score, cfg.threshold, cfg.reject_threshold);
        log.ev(
            "voiceprint",
            json!({
                "state": "score",
                "passive": true,
                "profile": enrolled.profile,
                "decision": decision.name(),
                "score": ((score as f64) * 1_000_000.0).round() / 1_000_000.0,
                "ms": began.elapsed().as_millis() as u64,
                "mode": mode(&cfg.mode),
                "policy": policy(&cfg.fail_policy),
                "mark": cfg.fail_policy == VoiceprintFailPolicy::AllowAndMark
            }),
        );
    }
}

fn prepare(cfg: &Voiceprint) -> Result<(Model, super::store::Enrolled)> {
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
        assert!(supported(&cfg).is_err());
        cfg.mode = VoiceprintMode::SoftGate;
        cfg.fail_policy = VoiceprintFailPolicy::Reject;
        assert!(supported(&cfg).is_err());
        cfg.fail_policy = VoiceprintFailPolicy::LogOnly;
        assert!(supported(&cfg).is_ok());
    }
}
