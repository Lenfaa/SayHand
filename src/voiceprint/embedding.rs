//! Small, model-independent audio and vector operations used by the offline commands.
//!
//! This module deliberately has no notion of an enrolled person or a policy. It only turns
//! fixed-size audio windows into normalized vectors and compares those vectors by cosine.

use anyhow::{Result, bail};
use std::ops::Range;

pub fn normalize(embedding: &mut [f32]) -> Result<()> {
    if embedding.is_empty() {
        bail!("声纹模型返回了空向量");
    }
    if embedding.iter().any(|v| !v.is_finite()) {
        bail!("声纹模型返回了非有限数值");
    }
    let norm = embedding.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    if !norm.is_finite() || norm < 1e-12 {
        bail!("声纹模型返回了零范数向量");
    }
    let inv = (1.0 / norm) as f32;
    for v in embedding {
        *v *= inv;
    }
    Ok(())
}

pub fn average_embeddings(embeddings: &[Vec<f32>], dimension: usize) -> Result<Vec<f32>> {
    if embeddings.is_empty() {
        bail!("没有可用于生成注册声纹的有效窗口");
    }
    let mut sum = vec![0.0f64; dimension];
    for embedding in embeddings {
        if embedding.len() != dimension {
            bail!("声纹向量维度不一致：需要 {dimension}，实际 {}", embedding.len());
        }
        for (all, &v) in sum.iter_mut().zip(embedding) {
            if !v.is_finite() {
                bail!("声纹向量包含非有限数值");
            }
            *all += v as f64;
        }
    }
    let n = embeddings.len() as f64;
    let mut out: Vec<f32> = sum.into_iter().map(|v| (v / n) as f32).collect();
    normalize(&mut out)?;
    Ok(out)
}

pub fn cosine(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        bail!("无法比较维度不同的声纹向量：{} 与 {}", a.len(), b.len());
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            bail!("声纹向量包含非有限数值");
        }
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    let den = (na * nb).sqrt();
    if !den.is_finite() || den < 1e-12 {
        bail!("不能比较零范数声纹向量");
    }
    Ok((dot / den).clamp(-1.0, 1.0) as f32)
}

/// Full windows are used. A recording shorter than one window is padded by the model call.
pub fn window_ranges(len: usize, window: usize, hop: usize) -> Vec<Range<usize>> {
    if len == 0 || window == 0 || hop == 0 {
        return vec![];
    }
    if len < window {
        return vec![0..len];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start + window <= len {
        out.push(start..start + window);
        match start.checked_add(hop) {
            Some(next) if next > start => start = next,
            _ => break,
        }
    }
    out
}

/// Convert a selected PCM16 range to the model's float input, padding a short final input.
pub fn pcm_window(sound: &[i16], range: Range<usize>, width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(width);
    out.extend(sound[range].iter().map(|&v| v as f32 / 32768.0));
    if out.len() < width {
        out.resize(width, 0.0);
    }
    out.truncate(width);
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Owner,
    Other,
    Uncertain,
}

impl Decision {
    pub fn name(self) -> &'static str {
        match self {
            Self::Owner => "owner",
            Self::Other => "other",
            Self::Uncertain => "uncertain",
        }
    }

    pub fn zh(self) -> &'static str {
        match self {
            Self::Owner => "本人",
            Self::Other => "他人",
            Self::Uncertain => "不确定",
        }
    }
}

pub fn decide(score: f32, threshold: f32, reject_threshold: f32) -> Decision {
    if score >= threshold {
        Decision::Owner
    } else if score < reject_threshold {
        Decision::Other
    } else {
        Decision::Uncertain
    }
}

/// Confirmation is deliberately separate from live audio. A future adapter may feed committed
/// segments here, but must not feed speculative `Cut::Try` values as independent segments.
#[derive(Debug, Default)]
pub struct Confirmation {
    consecutive: usize,
}

impl Confirmation {
    pub fn observe(&mut self, decision: Decision, needed: usize) -> Option<Decision> {
        match decision {
            Decision::Owner => {
                self.consecutive = self.consecutive.saturating_add(1);
                (self.consecutive >= needed).then_some(Decision::Owner)
            }
            Decision::Other => {
                self.consecutive = 0;
                Some(Decision::Other)
            }
            Decision::Uncertain => {
                self.consecutive = 0;
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_and_cosine_keep_direction() {
        let mut a = vec![3.0, 4.0];
        normalize(&mut a).unwrap();
        assert!((a[0] - 0.6).abs() < 1e-6);
        assert!((a[1] - 0.8).abs() < 1e-6);
        assert!((cosine(&a, &a).unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_short_recording_becomes_one_padded_window() {
        let ranges = window_ranges(10, 16, 4);
        assert_eq!(ranges, vec![0..10]);
        assert_eq!(pcm_window(&[1; 10], 0..10, 16).len(), 16);
    }

    #[test]
    fn windows_do_not_pass_the_end() {
        assert_eq!(window_ranges(17, 8, 4), vec![0..8, 4..12, 8..16]);
    }

    #[test]
    fn uncertain_breaks_a_confirmation_run() {
        let mut c = Confirmation::default();
        assert_eq!(c.observe(Decision::Owner, 2), None);
        assert_eq!(c.observe(Decision::Uncertain, 2), None);
        assert_eq!(c.observe(Decision::Owner, 2), None);
        assert_eq!(c.observe(Decision::Owner, 2), Some(Decision::Owner));
    }
}
