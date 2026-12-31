//! Local speaker embedding and offline diagnostics.
//!
//! Live scoring uses a bounded passive tail and an optional sentence gate before `ListenEv::Words`.
//! It never alters the confirmation gate or affects Esc, pause and user takeover.

mod embedding;
mod model;
mod runtime;
mod store;

use crate::audio;
use crate::config::Config;
use crate::voiceprint::model::Model;
use crate::voiceprint::store::{Enrolled, Store};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub use runtime::{Runtime, judge_segment, live_active};

const ENROLL_LEAST_FILES: usize = 3;
const ENROLL_MOST_FILES: usize = 5;
const ENROLL_LEAST_MS: u64 = 10_000;
const ENROLL_MOST_MS: u64 = 30_000;

/// Starts the passive sliding-window worker when configured. Disabled is a no-op.
pub fn start_runtime(cfg: &crate::config::Voiceprint, log: crate::log::Log, gates_commands: bool) -> Result<Option<Runtime>> {
    runtime::start(cfg, log, gates_commands)
}

pub fn enroll(cfg: &Config, profile: &str, files: &[PathBuf], replace: bool) -> Result<()> {
    store::validate_profile(profile)?;
    if !(ENROLL_LEAST_FILES..=ENROLL_MOST_FILES).contains(&files.len()) {
        bail!("注册需要 {ENROLL_LEAST_FILES} 到 {ENROLL_MOST_FILES} 个 WAV 文件");
    }
    let model = Model::open(&cfg.voiceprint)?;
    let mut embeddings = Vec::new();
    let mut samples = 0usize;
    for file in files {
        let sound = read_24k(file).with_context(|| format!("无法读取注册音频 {}", file.display()))?;
        if sound.is_empty() {
            bail!("注册音频为空：{}", file.display());
        }
        samples = samples.checked_add(sound.len()).context("注册音频总长度溢出")?;
        let mut windows = model.windows(&sound, cfg.voiceprint.hop_ms)?;
        embeddings.append(&mut windows);
    }
    let duration_ms = (samples as u64).saturating_mul(1000) / audio::RATE as u64;
    if !(ENROLL_LEAST_MS..=ENROLL_MOST_MS).contains(&duration_ms) {
        bail!("注册音频总时长应在 10 到 30 秒之间，当前约 {:.1} 秒", duration_ms as f64 / 1000.0);
    }
    let manifest = model.manifest();
    let vector = embedding::average_embeddings(&embeddings, manifest.embedding_dimension)?;
    let enrolled = Enrolled {
        schema: 1,
        profile: profile.into(),
        model_id: manifest.id.clone(),
        model_sha256: cfg.voiceprint.model_sha256.trim().to_ascii_lowercase(),
        model_sample_rate: manifest.sample_rate,
        model_window_ms: manifest.window_ms,
        embedding_dimension: manifest.embedding_dimension,
        created_at: Utc::now().to_rfc3339(),
        source_files: files.len(),
        audio_samples: samples,
        duration_ms,
        embedding: vector,
    };
    let store = Store::usual(&cfg.voiceprint)?;
    store.save(&enrolled, replace)?;
    println!(
        "已注册声纹配置“{profile}”：{} 个文件，{:.1} 秒，{} 维；注册向量已用 DPAPI 加密。",
        files.len(),
        duration_ms as f64 / 1000.0,
        manifest.embedding_dimension
    );
    Ok(())
}

pub fn run_test(cfg: &Config, profile: &str, wav: &Path) -> Result<()> {
    store::validate_profile(profile)?;
    let store = Store::usual(&cfg.voiceprint)?;
    let enrolled = store.load(profile)?;
    let model = Model::open(&cfg.voiceprint)?;
    let manifest = model.manifest();
    let configured_hash = cfg.voiceprint.model_sha256.trim().to_ascii_lowercase();
    if !enrolled.matches_model(
        &manifest.id,
        &configured_hash,
        manifest.sample_rate,
        manifest.window_ms,
        manifest.embedding_dimension,
    ) {
        bail!("注册声纹与当前模型不兼容；请重新注册，拒绝比较两个不同向量空间的 embedding");
    }

    let sound = read_24k(wav).with_context(|| format!("无法读取测试音频 {}", wav.display()))?;
    let started = Instant::now();
    let windows = model.windows(&sound, cfg.voiceprint.hop_ms)?;
    let inference = started.elapsed();
    let overall = embedding::average_embeddings(&windows, manifest.embedding_dimension)?;
    let score = embedding::cosine(&overall, &enrolled.embedding)?;
    let decision = embedding::decide(score, cfg.voiceprint.threshold, cfg.voiceprint.reject_threshold);
    let mut window_scores = Vec::with_capacity(windows.len());
    for window in &windows {
        window_scores.push(embedding::cosine(window, &enrolled.embedding)?);
    }

    println!("配置: {profile}");
    println!("模型: {}", manifest.id);
    println!("窗口数: {}，窗口长度: {} ms，步长: {} ms", windows.len(), manifest.window_ms, cfg.voiceprint.hop_ms);
    println!(
        "窗口相似度: {}",
        window_scores.iter().map(|s| format!("{s:.6}")).collect::<Vec<_>>().join(", ")
    );
    println!("最终相似度: {score:.6}");
    println!(
        "阈值: 本人 >= {:.6}，他人 < {:.6}",
        cfg.voiceprint.threshold,
        cfg.voiceprint.reject_threshold
    );
    println!("判定: {}", decision.zh());
    println!("推理耗时: {:.1} ms", inference.as_secs_f64() * 1000.0);
    Ok(())
}

pub fn status(cfg: &Config, profile: &str) -> Result<()> {
    store::validate_profile(profile)?;
    let enrolled = Store::usual(&cfg.voiceprint)?.load(profile)?;
    let same_hash = !cfg.voiceprint.model_sha256.trim().is_empty()
        && enrolled.model_sha256.eq_ignore_ascii_case(cfg.voiceprint.model_sha256.trim());
    println!("配置: {}", enrolled.profile);
    println!("模型: {}", enrolled.model_id);
    println!("模型 SHA-256: {}…", &enrolled.model_sha256[..enrolled.model_sha256.len().min(12)]);
    println!("采样率: {} Hz，窗口: {} ms，维度: {}", enrolled.model_sample_rate, enrolled.model_window_ms, enrolled.embedding_dimension);
    println!("注册时间: {}", enrolled.created_at);
    println!("来源: {} 个文件，{} 个音频样本，约 {:.1} 秒", enrolled.source_files, enrolled.audio_samples, enrolled.duration_ms as f64 / 1000.0);
    println!("与当前配置的模型哈希相同: {}", if same_hash { "是" } else { "否或尚未配置" });
    println!("运行期接入: 滑窗旁路；soft_gate + reject 可在完整句子提交前拒绝");
    Ok(())
}

pub fn delete(cfg: &Config, profile: &str) -> Result<()> {
    Store::usual(&cfg.voiceprint)?.delete(profile)?;
    println!("已删除声纹配置“{profile}”的本地加密数据。");
    Ok(())
}

fn read_24k(path: &Path) -> Result<Vec<i16>> {
    let chunks = audio::read_wav(path)?;
    let samples = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(samples);
    for mut chunk in chunks {
        out.append(&mut chunk);
    }
    Ok(out)
}
