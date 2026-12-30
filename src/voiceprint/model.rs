//! ONNX Runtime is loaded from an explicit, hash-checked DLL only when a voiceprint command
//! needs a model. Normal SayHand startup never initializes it.
//!
//! The supported artifact contract is intentionally small:
//! * one float32 input named `input`, shaped `[1, samples]` or `[1, 1, samples]`;
//! * the first output contains one float32 speaker embedding;
//! * the manifest states the exact input rate, window length, layout and output dimension.

use crate::audio;
use crate::config::Voiceprint;
use crate::voiceprint::embedding;
use anyhow::{Context, Result, bail};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

const MANIFEST_SCHEMA: u32 = 1;
const MAX_EMBEDDING_DIMENSION: usize = 16_384;
const MAX_MODEL_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InputLayout {
    BatchSamples,
    BatchChannelSamples,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: u32,
    pub id: String,
    pub sample_rate: u32,
    pub window_ms: u64,
    pub input_layout: InputLayout,
    pub embedding_dimension: usize,
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("无法读取声纹模型清单 {}", path.display()))?;
        let manifest: Self = toml::from_str(&text).with_context(|| format!("声纹模型清单格式错误：{}", path.display()))?;
        if manifest.schema != MANIFEST_SCHEMA {
            bail!("不支持声纹模型清单版本 {}，当前仅支持 {MANIFEST_SCHEMA}", manifest.schema);
        }
        if manifest.id.trim().is_empty() {
            bail!("声纹模型清单的 id 不能为空");
        }
        if !(8_000..=48_000).contains(&manifest.sample_rate) {
            bail!("声纹模型清单的 sample_rate 应在 8000 到 48000 之间");
        }
        if !(500..=1000).contains(&manifest.window_ms) {
            bail!("声纹模型清单的 window_ms 应在 500 到 1000 之间");
        }
        if manifest.embedding_dimension == 0 || manifest.embedding_dimension > MAX_EMBEDDING_DIMENSION {
            bail!("声纹模型清单的 embedding_dimension 不合理");
        }
        Ok(manifest)
    }

    pub fn window_samples(&self) -> Result<usize> {
        let n = self.sample_rate as u64 * self.window_ms / 1000;
        if self.sample_rate as u64 * self.window_ms % 1000 != 0 {
            bail!("声纹模型清单的采样率与窗长不能得到整数样本数");
        }
        Ok(n as usize)
    }
}

static RUNTIME: LazyLock<Mutex<Option<PathBuf>>> = LazyLock::new(|| Mutex::new(None));

pub struct Model {
    manifest: Manifest,
    session: Mutex<Session>,
}

impl Model {
    pub fn open(cfg: &Voiceprint) -> Result<Self> {
        cfg.check().map_err(anyhow::Error::msg)?;
        let model_path = Path::new(&cfg.model_path);
        let manifest_path = Path::new(&cfg.model_manifest);
        let runtime_path = Path::new(&cfg.runtime_path);
        let manifest = Manifest::load(manifest_path)?;
        if manifest.window_ms != cfg.window_ms {
            bail!(
                "[voiceprint] window_ms = {} 与模型清单的 window_ms = {} 不一致；拒绝改变模型输入长度",
                cfg.window_ms,
                manifest.window_ms
            );
        }
        manifest.window_samples()?;

        verify_file("声纹模型", model_path, &cfg.model_sha256, MAX_MODEL_BYTES)?;
        verify_file("ONNX Runtime", runtime_path, &cfg.runtime_sha256, MAX_MODEL_BYTES)?;
        initialize_runtime(runtime_path)?;
        let session = Session::builder()
            .context("无法创建 ONNX Runtime 会话构建器")?
            .commit_from_file(model_path)
            .with_context(|| format!("无法加载声纹模型 {}", model_path.display()))?;
        Ok(Self { manifest, session: Mutex::new(session) })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn embed_window(&self, pcm: Vec<f32>) -> Result<Vec<f32>> {
        let expected = self.manifest.window_samples()?;
        if pcm.len() != expected {
            bail!("内部错误：模型窗口有 {} 个样本，应为 {expected}", pcm.len());
        }
        let input = match self.manifest.input_layout {
            InputLayout::BatchSamples => Tensor::from_array(([1usize, pcm.len()], pcm)).context("无法构造二维声纹输入")?,
            InputLayout::BatchChannelSamples => Tensor::from_array(([1usize, 1, pcm.len()], pcm)).context("无法构造三维声纹输入")?,
        };
        let mut session = self.session.lock().map_err(|_| anyhow::anyhow!("声纹模型会话锁已损坏"))?;
        let outputs = session.run(ort::inputs!["input" => input]).context("ONNX Runtime 推理失败")?;
        let (_, values) = outputs[0].try_extract_tensor::<f32>().context("声纹模型没有返回 float32 embedding")?;
        let mut embedding = values.to_vec();
        if embedding.len() != self.manifest.embedding_dimension {
            bail!(
                "声纹模型返回 {} 维向量，与清单中的 {} 维不一致",
                embedding.len(),
                self.manifest.embedding_dimension
            );
        }
        embedding::normalize(&mut embedding)?;
        Ok(embedding)
    }

    /// Embed one or more 24 kHz PCM windows. Window boundaries are based on model time, not on
    /// the repository's 40 ms transport chunks.
    pub fn windows(&self, sound_24k: &[i16], hop_ms: u64) -> Result<Vec<Vec<f32>>> {
        if hop_ms == 0 || hop_ms > self.manifest.window_ms {
            bail!("窗口步长不合法");
        }
        let rate = self.manifest.sample_rate;
        let sound = audio::at_rate(sound_24k, rate);
        let width = self.manifest.window_samples()?;
        let hop = (rate as u64 * hop_ms / 1000) as usize;
        let hop = hop.max(1);
        let ranges = embedding::window_ranges(sound.len(), width, hop);
        if ranges.is_empty() {
            bail!("音频为空");
        }
        ranges
            .into_iter()
            .map(|range| {
                let pcm = embedding::pcm_window(&sound, range, width);
                self.embed_window(pcm)
            })
            .collect()
    }
}

fn initialize_runtime(path: &Path) -> Result<()> {
    let lock = &*RUNTIME;
    let mut loaded = lock.lock().map_err(|_| anyhow::anyhow!("ONNX Runtime 初始化锁已损坏"))?;
    if let Some(previous) = loaded.as_ref() {
        if previous != path {
            bail!("ONNX Runtime 已从 {} 加载，不能在同一进程改从 {} 加载", previous.display(), path.display());
        }
        return Ok(());
    }
    ort::init_from(path.to_string_lossy().into_owned())
        .commit()
        .with_context(|| format!("无法加载 ONNX Runtime 动态库 {}", path.display()))?;
    *loaded = Some(path.to_path_buf());
    Ok(())
}

fn verify_file(what: &str, path: &Path, expected_hex: &str, limit: u64) -> Result<()> {
    let metadata = std::fs::metadata(path).with_context(|| format!("找不到{what}：{}", path.display()))?;
    if !metadata.is_file() {
        bail!("{what}不是文件：{}", path.display());
    }
    if metadata.len() > limit {
        bail!("{what}过大：{} 字节", metadata.len());
    }
    let expected = decode_sha256(expected_hex).with_context(|| format!("[voiceprint] 的{what} SHA-256 应为 64 位十六进制"))?;
    let mut file = std::fs::File::open(path).with_context(|| format!("无法读取{what} {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buffer).with_context(|| format!("无法读取{what} {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    let actual: [u8; 32] = hasher.finalize().into();
    if actual != expected {
        bail!("{what} SHA-256 不匹配，拒绝加载 {}", path.display());
    }
    Ok(())
}

fn decode_sha256(text: &str) -> Result<[u8; 32]> {
    let bytes = text.trim().as_bytes();
    if bytes.len() != 64 {
        bail!("长度不是 64");
    }
    let mut out = [0u8; 32];
    for (i, pair) in bytes.chunks_exact(2).enumerate() {
        let high = hex(*pair.first().unwrap())?;
        let low = hex(pair[1])?;
        out[i] = (high << 4) | low;
    }
    Ok(out)
}

fn hex(byte: u8) -> Result<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => bail!("包含非十六进制字符"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_sample_count_is_exact() {
        let m = Manifest {
            schema: 1,
            id: "test".into(),
            sample_rate: 16_000,
            window_ms: 800,
            input_layout: InputLayout::BatchSamples,
            embedding_dimension: 192,
        };
        assert_eq!(m.window_samples().unwrap(), 12_800);
    }

    #[test]
    fn sha256_text_is_strict() {
        assert!(decode_sha256(&"a".repeat(64)).is_ok());
        assert!(decode_sha256("not-a-hash").is_err());
    }
}
