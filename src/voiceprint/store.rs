//! Encrypted, per-user speaker profiles.
//!
//! The entire JSON document is protected with Windows DPAPI before it reaches disk. This hides
//! the embedding and metadata and lets Windows detect corruption. It is not a security boundary
//! against a process already running as the same Windows user.

use crate::config::Voiceprint;
use crate::key::Safe;
use crate::voiceprint::embedding;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

const PROFILE_SCHEMA: u32 = 1;
const MAX_SEALED_BYTES: u64 = 4 * 1024 * 1024;
const MAX_DIMENSION: usize = 16_384;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Enrolled {
    pub schema: u32,
    pub profile: String,
    pub model_id: String,
    pub model_sha256: String,
    pub model_sample_rate: u32,
    pub model_window_ms: u64,
    pub embedding_dimension: usize,
    pub created_at: String,
    pub source_files: usize,
    pub audio_samples: usize,
    pub duration_ms: u64,
    pub embedding: Vec<f32>,
}

impl Enrolled {
    pub fn matches_model(&self, id: &str, sha256: &str, rate: u32, window_ms: u64, dimension: usize) -> bool {
        self.model_id == id
            && self.model_sha256.eq_ignore_ascii_case(sha256)
            && self.model_sample_rate == rate
            && self.model_window_ms == window_ms
            && self.embedding_dimension == dimension
            && self.embedding.len() == dimension
    }
}

pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn usual(cfg: &Voiceprint) -> Result<Self> {
        let safe = Safe::usual().context("找不到当前用户的数据目录")?;
        let dir = safe.folder().join(&cfg.embedding_dir);
        Ok(Self { dir })
    }

    pub fn at(dir: PathBuf) -> Self {
        Self { dir }
    }

    fn file(&self, profile: &str) -> Result<PathBuf> {
        validate_profile(profile)?;
        Ok(self.dir.join(format!("{profile}.dpapi")))
    }

    pub fn load(&self, profile: &str) -> Result<Enrolled> {
        let file = self.file(profile)?;
        let metadata = std::fs::metadata(&file).with_context(|| format!("还没有注册声纹配置“{profile}”"))?;
        if metadata.len() > MAX_SEALED_BYTES {
            bail!("注册声纹文件异常过大，拒绝读取");
        }
        let sealed = std::fs::read(&file).with_context(|| format!("无法读取注册声纹配置“{profile}”"))?;
        let plain = crate::wincrypt::unseal(&sealed).context("无法解密注册声纹；它可能已损坏或属于另一个 Windows 用户")?;
        let enrolled: Enrolled = serde_json::from_slice(&plain).context("注册声纹的解密内容格式错误")?;
        check_enrolled(&enrolled, profile)?;
        Ok(enrolled)
    }

    pub fn save(&self, enrolled: &Enrolled, replace: bool) -> Result<()> {
        check_enrolled(enrolled, &enrolled.profile)?;
        std::fs::create_dir_all(&self.dir).context("无法创建声纹注册目录")?;
        let file = self.file(&enrolled.profile)?;
        if file.exists() && !replace {
            bail!("配置“{}”已经注册；如需覆盖请加 --replace", enrolled.profile);
        }
        let mut json = serde_json::to_vec(enrolled).context("无法序列化声纹注册数据")?;
        let sealed = crate::wincrypt::seal(&json);
        json.fill(0);
        let sealed = sealed.context("无法用 DPAPI 加密声纹注册数据")?;
        let part = file.with_extension("part");
        let backup = file.with_extension("backup");
        std::fs::write(&part, &sealed).context("无法写入临时声纹注册文件")?;

        if file.exists() {
            if backup.exists() {
                std::fs::remove_file(&backup).context("无法清理旧的声纹注册备份")?;
            }
            std::fs::rename(&file, &backup).context("无法准备替换旧声纹注册")?;
        }
        if let Err(err) = std::fs::rename(&part, &file) {
            if backup.exists() {
                let _ = std::fs::rename(&backup, &file);
            }
            let _ = std::fs::remove_file(&part);
            return Err(err).context("无法保存声纹注册文件");
        }
        if backup.exists() {
            let _ = std::fs::remove_file(backup);
        }
        Ok(())
    }

    pub fn delete(&self, profile: &str) -> Result<()> {
        let file = self.file(profile)?;
        if !file.exists() {
            bail!("配置“{profile}”没有注册声纹");
        }
        std::fs::remove_file(&file).with_context(|| format!("无法删除配置“{profile}”的注册声纹"))?;
        for cleanup in [file.with_extension("part"), file.with_extension("backup")] {
            if cleanup.exists() {
                let _ = std::fs::remove_file(cleanup);
            }
        }
        Ok(())
    }
}

pub fn validate_profile(profile: &str) -> Result<()> {
    if profile.is_empty()
        || profile.len() > 64
        || !profile.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        bail!("配置名只能由 1 到 64 个英文字母、数字、下划线或连字符组成");
    }
    Ok(())
}

fn check_enrolled(enrolled: &Enrolled, expected_profile: &str) -> Result<()> {
    validate_profile(&enrolled.profile)?;
    if enrolled.profile != expected_profile {
        bail!("声纹注册文件中的配置名与请求不一致");
    }
    if enrolled.schema != PROFILE_SCHEMA {
        bail!("不支持声纹注册数据版本 {}，当前仅支持 {PROFILE_SCHEMA}", enrolled.schema);
    }
    if enrolled.model_id.trim().is_empty() || enrolled.model_sha256.len() != 64 {
        bail!("声纹注册文件缺少有效的模型标识");
    }
    if enrolled.embedding_dimension == 0
        || enrolled.embedding_dimension > MAX_DIMENSION
        || enrolled.embedding.len() != enrolled.embedding_dimension
    {
        bail!("声纹注册文件中的向量维度无效");
    }
    let mut copy = enrolled.embedding.clone();
    embedding::normalize(&mut copy).context("声纹注册文件中的向量无效")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn profile(name: &str, vector: Vec<f32>) -> Enrolled {
        Enrolled {
            schema: 1,
            profile: name.into(),
            model_id: "test-model".into(),
            model_sha256: "a".repeat(64),
            model_sample_rate: 16_000,
            model_window_ms: 800,
            embedding_dimension: vector.len(),
            created_at: "2026-12-30T00:00:00Z".into(),
            source_files: 3,
            audio_samples: 240_000,
            duration_ms: 10_000,
            embedding: vector,
        }
    }

    #[test]
    fn profiles_round_trip_without_plaintext_vectors() {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("sayhand-voiceprint-test-{}-{nonce}", std::process::id()));
        let store = Store::at(dir.clone());
        let original = profile("default", vec![3.0, 4.0]);
        store.save(&original, false).unwrap();
        let bytes = std::fs::read(dir.join("default.dpapi")).unwrap();
        assert!(!bytes.windows(4).any(|b| b == b"3.0,"));
        let loaded = store.load("default").unwrap();
        assert_eq!(loaded.embedding, original.embedding);
        store.save(&profile("default", vec![1.0, 0.0]), true).unwrap();
        store.delete("default").unwrap();
        assert!(store.load("default").is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_names_cannot_escape_the_directory() {
        assert!(validate_profile("../default").is_err());
        assert!(validate_profile("default").is_ok());
    }
}
