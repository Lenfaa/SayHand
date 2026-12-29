//! Windows WASAPI Loopback system playback audio capturer.
//!
//! Captures the default Windows output device into an in-memory rolling ring buffer
//! resampled to 24 kHz mono PCM16 (matching `audio::RATE` and `transcriber.rs`),
//! without touching `live_rtc.rs` or any cloud API until `snapshot()` is requested.
use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Target sample rate in Hz, matching `crate::audio::RATE` and `crate::transcriber::wav`.
pub const RATE: u32 = 24_000;
/// Windowed-sinc half-kernel length (same as `audio.rs`).
const HALF: usize = 24;
/// Silence gaps longer than this between WASAPI callbacks are explicitly zero-filled.
const GAP_TOLERANCE: Duration = Duration::from_millis(120);
/// Interval to poll whether the Windows default output device changed.
const DEVICE_POLL: Duration = Duration::from_millis(1500);
/// Padding preserved around non-silent speech when trimming leading/trailing silence (300 ms).
const TRIM_PAD_SAMPLES: usize = (RATE as usize) * 3 / 10;
/// Grain size (20 ms) used for silence trimming and minimum active duration checks.
const TRIM_GRAIN: usize = (RATE as usize) / 50;
/// Minimum active 20 ms grains (120 ms) required when `rms_threshold > 0`, filtering brief OS beeps.
const MIN_ACTIVE_GRAINS: usize = 6;

#[derive(Clone, Debug)]
pub struct SysAudioConfig {
    /// Seconds of recent playback audio retained in memory.
    pub buffer_secs: u64,
    /// Minimum normalized RMS energy (0.0..=1.0) required to return a slice.
    pub rms_threshold: f32,
}

impl Default for SysAudioConfig {
    fn default() -> Self {
        Self { buffer_secs: 20, rms_threshold: 0.005 }
    }
}

#[derive(Clone, Debug)]
pub struct OutputInfo {
    pub name: String,
    pub id: Option<cpal::DeviceId>,
    pub rate: u32,
    pub channels: usize,
    pub format: String,
}

impl std::fmt::Display for OutputInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}（{} Hz，{} 声道，{}）", self.name, self.rate, self.channels, self.format)
    }
}

/// Cursor token returned alongside a snapshot so failed/cancelled transcriptions can roll back safely.
#[derive(Clone, Copy, Debug)]
pub struct SnapshotCursor {
    prev_taken: u64,
    new_taken: u64,
    prev_first_active: Option<Instant>,
}

/// Streaming windowed-sinc resampler for one mono channel.
struct Resampler {
    step: f64,
    cut: f64,
    pos: f64,
    hist: Vec<f32>,
}

impl Resampler {
    fn new(from: u32, to: u32) -> Self {
        let step = from as f64 / to as f64;
        Self { step, cut: (1.0 / step).min(1.0) * 0.95, pos: HALF as f64, hist: vec![0.0; HALF] }
    }

    fn feed(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.hist.extend_from_slice(input);
        while (self.pos as usize) + HALF < self.hist.len() {
            let c = self.pos as usize;
            let mut acc = 0.0;
            for i in c + 1 - HALF..=c + HALF {
                let d = i as f64 - self.pos;
                let x = std::f64::consts::PI * d * self.cut;
                let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                let win = 0.5 + 0.5 * (std::f64::consts::PI * d / (HALF as f64 + 1.0)).cos();
                acc += self.hist[i] as f64 * sinc * win * self.cut;
            }
            out.push(acc as f32);
            self.pos += self.step;
        }
        let drop = (self.pos as usize + 1).saturating_sub(HALF).min(self.hist.len());
        self.hist.drain(..drop);
        self.pos -= drop as f64;
    }
}

/// Downmixes interleaved multi-channel `f32` samples and resamples them to `RATE` Hz mono `i16`.
struct Downmixer {
    rs: Option<Resampler>,
    channels: usize,
    /// Scaling divisor: `channels` for mono/stereo, `sqrt(channels)` for >2ch surround so sparse L/R audio isn't diluted.
    scale: f32,
    mono: Vec<f32>,
    ready: Vec<f32>,
}

impl Downmixer {
    fn new(rate: u32, channels: usize) -> Self {
        let channels = channels.max(1);
        let scale = if channels <= 2 { channels as f32 } else { (channels as f32).sqrt() };
        Self { rs: (rate != RATE).then(|| Resampler::new(rate, RATE)), channels, scale, mono: Vec::new(), ready: Vec::new() }
    }

    fn feed(&mut self, interleaved: &[f32], out: &mut Vec<i16>) {
        out.clear();
        self.mono.clear();
        self.ready.clear();
        let (mut acc, mut n) = (0.0f32, 0usize);
        for &v in interleaved {
            acc += v;
            n += 1;
            if n == self.channels {
                self.mono.push((acc / self.scale).clamp(-1.0, 1.0));
                (acc, n) = (0.0, 0);
            }
        }
        match &mut self.rs {
            Some(r) => r.feed(&self.mono, &mut self.ready),
            None => self.ready.extend_from_slice(&self.mono),
        }
        out.extend(self.ready.iter().map(|&v| (v.clamp(-1.0, 1.0) * 32767.0) as i16));
    }
}

/// Normalized RMS energy in `0.0..=1.0`.
pub fn rms(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64 / 32768.0).powi(2)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Encodes 24 kHz mono PCM16 samples as a standard RIFF WAVE byte vector.
#[allow(dead_code)]
pub fn encode_wav_24k(samples: &[i16]) -> Vec<u8> {
    let len = (samples.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + len as usize);
    b.extend(b"RIFF");
    b.extend((36 + len).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend([1u16, 1].iter().flat_map(|v| v.to_le_bytes()));
    b.extend([RATE, RATE * 2].iter().flat_map(|v| v.to_le_bytes()));
    b.extend([2u16, 16].iter().flat_map(|v| v.to_le_bytes()));
    b.extend(b"data");
    b.extend(len.to_le_bytes());
    b.extend(samples.iter().flat_map(|s| s.to_le_bytes()));
    b
}

/// Trims leading and trailing near-silence grains while preserving `TRIM_PAD_SAMPLES` context on both sides.
/// When `rms_threshold <= 0.0`, no energy floor is enforced so quiet audio is preserved verbatim.
fn trim_silence(samples: &[i16], rms_threshold: f32) -> &[i16] {
    if samples.is_empty() {
        return &[];
    }
    if rms_threshold <= 0.0 {
        return samples;
    }
    let grains = samples.len() / TRIM_GRAIN;
    if grains < MIN_ACTIVE_GRAINS {
        return &[];
    }
    let floor = (rms_threshold * 0.5).max(1e-4);
    let mut first = None;
    let mut last = 0;
    let mut active = 0usize;
    for g in 0..grains {
        if rms(&samples[g * TRIM_GRAIN..(g + 1) * TRIM_GRAIN]) >= floor {
            if first.is_none() {
                first = Some(g);
            }
            last = g;
            active += 1;
        }
    }
    let Some(first) = first.filter(|_| active >= MIN_ACTIVE_GRAINS) else {
        return &[];
    };
    let start = (first * TRIM_GRAIN).saturating_sub(TRIM_PAD_SAMPLES);
    let end = ((last + 1) * TRIM_GRAIN + TRIM_PAD_SAMPLES).min(samples.len());
    &samples[start..end]
}

/// Rolling PCM16 ring buffer with wall-clock silence gap tracking and anti-ghost expiration.
struct RingBuffer {
    buf: VecDeque<i16>,
    cap: usize,
    buffer_dur: Duration,
    rms_threshold: f32,
    last_write: Option<Instant>,
    /// First time active (above-floor) audio arrived since the last snapshot.
    first_unread_active: Option<Instant>,
    /// Most recent time active (above-floor) audio arrived (not refreshed by all-zero frames).
    last_active: Option<Instant>,
    total_written: u64,
    last_taken: u64,
}

impl RingBuffer {
    fn new(cfg: &SysAudioConfig) -> Self {
        let secs = cfg.buffer_secs.max(1);
        let cap = (secs as usize) * (RATE as usize);
        Self {
            buf: VecDeque::with_capacity(cap),
            cap,
            buffer_dur: Duration::from_secs(secs),
            rms_threshold: cfg.rms_threshold.clamp(0.0, 1.0),
            last_write: None,
            first_unread_active: None,
            last_active: None,
            total_written: 0,
            last_taken: 0,
        }
    }

    fn chunk_is_active(&self, samples: &[i16]) -> bool {
        if samples.is_empty() {
            return false;
        }
        if self.rms_threshold <= 0.0 {
            return true;
        }
        let floor = (self.rms_threshold * 0.5).max(1e-4);
        if samples.len() < TRIM_GRAIN {
            return rms(samples) >= floor;
        }
        samples.chunks(TRIM_GRAIN).any(|g| rms(g) >= floor)
    }

    fn push_zeros(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        let n = count.min(self.cap);
        if n == self.cap {
            self.buf.clear();
            self.buf.resize(self.cap, 0);
        } else {
            let overflow = self.buf.len().saturating_add(n).saturating_sub(self.cap);
            if overflow > 0 {
                self.buf.drain(..overflow);
            }
            self.buf.extend(std::iter::repeat_n(0i16, n));
        }
        self.total_written = self.total_written.saturating_add(count as u64);
    }

    fn push_at(&mut self, samples: &[i16], now: Instant) {
        if samples.is_empty() {
            return;
        }
        let chunk_dur = Duration::from_secs_f64(samples.len() as f64 / RATE as f64);
        if let Some(prev) = self.last_write {
            let elapsed = now.saturating_duration_since(prev);
            if elapsed > chunk_dur + GAP_TOLERANCE {
                let silence_dur = elapsed - chunk_dur;
                if silence_dur >= self.buffer_dur {
                    // Everything previously buffered has aged out of the window.
                    let gap_samples = (silence_dur.as_secs_f64() * RATE as f64).round() as u64;
                    self.buf.clear();
                    self.first_unread_active = None;
                    self.total_written = self.total_written.saturating_add(gap_samples.max(self.cap as u64));
                } else {
                    let pad = (silence_dur.as_secs_f64() * RATE as f64).round() as usize;
                    self.push_zeros(pad);
                }
            }
        }
        if samples.len() >= self.cap {
            self.buf.clear();
            self.buf.extend(samples[samples.len() - self.cap..].iter().copied());
        } else {
            let overflow = self.buf.len().saturating_add(samples.len()).saturating_sub(self.cap);
            if overflow > 0 {
                self.buf.drain(..overflow);
            }
            self.buf.extend(samples.iter().copied());
        }
        self.total_written = self.total_written.saturating_add(samples.len() as u64);
        self.last_write = Some(now);
        if self.chunk_is_active(samples) {
            self.first_unread_active.get_or_insert(now);
            self.last_active = Some(now);
        }
    }

    /// Extracts unread, non-expired samples without mutating the buffer cursor.
    fn unread_slice(&self, now: Instant) -> Option<Vec<i16>> {
        let last = self.last_write?;
        let silent_tail = now.saturating_duration_since(last);
        if silent_tail >= self.buffer_dur || self.total_written <= self.last_taken {
            return None;
        }
        let unread = (self.total_written - self.last_taken) as usize;
        let tail_zeros = if silent_tail > GAP_TOLERANCE {
            (silent_tail.as_secs_f64() * RATE as f64).round() as usize
        } else {
            0
        };
        let in_window = self.cap.saturating_sub(tail_zeros);
        let take = unread.min(in_window).min(self.buf.len());
        if take == 0 {
            return None;
        }
        let skip = self.buf.len() - take;
        let mut raw = Vec::with_capacity(take);
        let (front, back) = self.buf.as_slices();
        if skip < front.len() {
            raw.extend_from_slice(&front[skip..]);
            raw.extend_from_slice(back);
        } else {
            raw.extend_from_slice(&back[skip - front.len()..]);
        }
        let trimmed = trim_silence(&raw, self.rms_threshold);
        if trimmed.is_empty() || rms(trimmed) < self.rms_threshold {
            return None;
        }
        Some(trimmed.to_vec())
    }

    fn has_fresh_at(&self, now: Instant) -> bool {
        self.unread_slice(now).is_some()
    }

    /// True when unread valid playback audio has either paused for `pause` (speech ended,
    /// even if the browser keeps emitting zero frames) or been speaking continuously for `max_hold`.
    fn auto_ready_at(&self, now: Instant, pause: Duration, max_hold: Duration) -> bool {
        let (Some(first), Some(last)) = (self.first_unread_active, self.last_active) else {
            return false;
        };
        let paused = now.saturating_duration_since(last) >= pause;
        let held_long = now.saturating_duration_since(first) >= max_hold;
        (paused || held_long) && self.unread_slice(now).is_some()
    }

    fn snapshot_at(&mut self, now: Instant) -> Option<(Vec<i16>, SnapshotCursor)> {
        let prev_taken = self.last_taken;
        let prev_first_active = self.first_unread_active;
        let pcm = self.unread_slice(now);
        // Advance cursor so silence or already-captured speech is not scanned again.
        self.last_taken = self.total_written;
        self.first_unread_active = None;
        let new_taken = self.last_taken;
        pcm.map(|p| (p, SnapshotCursor { prev_taken, new_taken, prev_first_active }))
    }

    /// Rolls back `last_taken` if no newer snapshot has advanced past this cursor.
    fn rollback(&mut self, cursor: SnapshotCursor) {
        if self.last_taken == cursor.new_taken {
            self.last_taken = cursor.prev_taken;
            self.first_unread_active = cursor.prev_first_active;
        }
    }
}

enum Raw {
    Data(Vec<f32>),
    Err(cpal::Error),
}

fn default_output() -> Result<(cpal::Device, OutputInfo, cpal::SupportedStreamConfig)> {
    let dev = cpal::default_host().default_output_device().context("未找到默认音频输出设备")?;
    let cfg = dev.default_output_config().context("无法读取默认音频输出设备配置")?;
    let id = dev.id().ok();
    let name = dev.description().map_or_else(|_| dev.to_string(), |d| d.name().to_string());
    let info = OutputInfo {
        name,
        id,
        rate: cfg.sample_rate(),
        channels: cfg.channels() as usize,
        format: cfg.sample_format().to_string(),
    };
    Ok((dev, info, cfg))
}

/// Probes the Windows default audio output device without opening a capture stream (for `sayhand check`).
#[allow(dead_code)]
pub fn probe_default_output() -> Result<OutputInfo> {
    default_output().map(|(_, info, _)| info)
}

fn default_output_id() -> Option<cpal::DeviceId> {
    cpal::default_host().default_output_device().and_then(|d| d.id().ok())
}

fn build_loopback<T: cpal::SizedSample>(dev: &cpal::Device, cfg: cpal::StreamConfig, tx: Sender<Raw>) -> Result<cpal::Stream>
where
    f32: cpal::FromSample<T>,
{
    let tx_err = tx.clone();
    let data = move |d: &[T], _: &cpal::InputCallbackInfo| {
        let _ = tx.send(Raw::Data(d.iter().map(|&v| cpal::Sample::to_sample(v)).collect()));
    };
    Ok(dev.build_input_stream(cfg, data, move |e| drop(tx_err.send(Raw::Err(e))), None)?)
}

fn open_default_loopback(tx: Sender<Raw>) -> Result<(cpal::Stream, OutputInfo)> {
    use cpal::SampleFormat as F;
    let (dev, info, cfg) = default_output()?;
    let c = cfg.config();
    let stream = match cfg.sample_format() {
        F::F32 => build_loopback::<f32>(&dev, c, tx),
        F::F64 => build_loopback::<f64>(&dev, c, tx),
        F::I32 => build_loopback::<i32>(&dev, c, tx),
        F::I24 => build_loopback::<cpal::I24>(&dev, c, tx),
        F::I16 => build_loopback::<i16>(&dev, c, tx),
        F::U8 => build_loopback::<u8>(&dev, c, tx),
        f => bail!("不支持的输出设备采样格式 {f}"),
    }?;
    stream.play()?;
    Ok((stream, info))
}

/// Interruptible sleep so `Drop` stops the background capture thread promptly.
fn sleep_interruptible(dur: Duration, stop: &AtomicBool) {
    let deadline = Instant::now() + dur;
    while !stop.load(Ordering::Relaxed) {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        std::thread::sleep(left.min(Duration::from_millis(50)));
    }
}

/// Core capture loop parameterized for unit testing device hot-swap and recovery.
fn capture_loop<S, Id: PartialEq>(
    mut open: impl FnMut(Sender<Raw>) -> Result<(S, u32, usize, Option<Id>, OutputInfo)>,
    mut current_id: impl FnMut() -> Option<Id>,
    ring: &Mutex<RingBuffer>,
    stop: &AtomicBool,
    first: Sender<Result<OutputInfo>>,
    device_poll: Duration,
    retry_base: Duration,
) {
    let (mut first, mut pause) = (Some(first), retry_base);
    while !stop.load(Ordering::Relaxed) {
        let (raw_tx, raw_rx) = channel();
        let mut switched = false;
        match open(raw_tx) {
            Ok((_stream, rate, channels, opened_id, info)) => {
                let mut mixer = Downmixer::new(rate, channels);
                let mut pcm = Vec::new();
                if let Some(f) = first.take() {
                    let _ = f.send(Ok(info));
                }
                let mut last_poll = Instant::now();
                loop {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    match raw_rx.recv_timeout(Duration::from_millis(100)) {
                        Ok(Raw::Data(d)) => {
                            pause = retry_base;
                            mixer.feed(&d, &mut pcm);
                            if !pcm.is_empty() {
                                ring.lock().unwrap().push_at(&pcm, Instant::now());
                            }
                        }
                        Ok(Raw::Err(e)) => match e.kind() {
                            cpal::ErrorKind::Xrun | cpal::ErrorKind::RealtimeDenied => {}
                            // DeviceChanged / DeviceNotAvailable / other stream failures: reopen default output.
                            _ => break,
                        },
                        Err(RecvTimeoutError::Timeout) => {
                            // Silence is normal for WASAPI Loopback; do not treat timeout as stream death.
                        }
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                    // Poll default output device changes even while continuous audio callbacks are arriving.
                    if last_poll.elapsed() >= device_poll {
                        last_poll = Instant::now();
                        if let (Some(a), Some(b)) = (&opened_id, current_id())
                            && *a != b
                        {
                            switched = true;
                            break;
                        }
                    }
                }
            }
            Err(e) => {
                if let Some(f) = first.take() {
                    let _ = f.send(Err(e));
                    return;
                }
            }
        }
        if switched {
            pause = retry_base;
            continue;
        }
        sleep_interruptible(pause, stop);
        pause = (pause * 2).min(Duration::from_secs(3));
    }
}

/// Runs a Windows WASAPI Loopback capture on a background thread until dropped.
pub struct SystemAudioCapturer {
    ring: Arc<Mutex<RingBuffer>>,
    stop: Arc<AtomicBool>,
    info: OutputInfo,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl SystemAudioCapturer {
    /// Starts capturing the Windows default output device into a rolling in-memory buffer.
    pub fn start(cfg: SysAudioConfig) -> Result<Self> {
        let ring = Arc::new(Mutex::new(RingBuffer::new(&cfg)));
        let stop = Arc::new(AtomicBool::new(false));
        let (first_tx, first_rx) = channel();
        let (ring_bg, stop_bg) = (ring.clone(), stop.clone());
        let worker = std::thread::Builder::new()
            .name("sys-audio-loopback".into())
            .spawn(move || {
                let open = |tx| {
                    let (stream, info) = open_default_loopback(tx)?;
                    let (rate, channels, id) = (info.rate, info.channels, info.id.clone());
                    Ok((stream, rate, channels, id, info))
                };
                capture_loop(open, default_output_id, &ring_bg, &stop_bg, first_tx, DEVICE_POLL, Duration::from_millis(200));
            })
            .context("无法启动系统音频采集线程")?;
        let info = match first_rx.recv().context("系统音频采集线程意外退出")? {
            Ok(info) => info,
            Err(e) => {
                let _ = worker.join();
                return Err(e);
            }
        };
        Ok(Self { ring, stop, info, worker: Some(worker) })
    }

    /// Output device metadata from initial startup.
    pub fn info(&self) -> &OutputInfo {
        &self.info
    }

    /// Non-destructive check for whether fresh, above-threshold playback audio is waiting.
    #[allow(dead_code)]
    pub fn has_fresh_audio(&self) -> bool {
        self.ring.lock().unwrap().has_fresh_at(Instant::now())
    }

    /// Non-destructive check for whether unread playback audio is ready to auto-wake an active task
    /// (either speech paused for `pause`, or continuous speech reached `max_hold`).
    #[allow(dead_code)]
    pub fn auto_ready(&self, pause: Duration, max_hold: Duration) -> bool {
        self.ring.lock().unwrap().auto_ready_at(Instant::now(), pause, max_hold)
    }

    /// Returns newly captured 24 kHz mono PCM16 audio if fresh and above the RMS threshold.
    #[allow(dead_code)]
    pub fn snapshot(&self) -> Option<Vec<i16>> {
        self.ring.lock().unwrap().snapshot_at(Instant::now()).map(|(pcm, _)| pcm)
    }

    /// Returns newly captured audio together with a rollback handle for error recovery.
    #[allow(dead_code)]
    pub fn snapshot_recoverable(&self) -> Option<(Vec<i16>, RollbackHandle)> {
        let (pcm, cursor) = self.ring.lock().unwrap().snapshot_at(Instant::now())?;
        Some((pcm, RollbackHandle { ring: self.ring.clone(), cursor }))
    }

    /// Test helper: creates an in-memory capturer preloaded with PCM16 samples without opening WASAPI.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn fake_for_test(cfg: SysAudioConfig, pcm: &[i16]) -> Self {
        Self::fake_at_for_test(cfg, pcm, Instant::now())
    }

    /// Test helper with controllable write timestamp (for testing pause/max-hold auto-wake).
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn fake_at_for_test(cfg: SysAudioConfig, pcm: &[i16], at: Instant) -> Self {
        let mut rb = RingBuffer::new(&cfg);
        rb.push_at(pcm, at);
        Self {
            ring: Arc::new(Mutex::new(rb)),
            stop: Arc::new(AtomicBool::new(true)),
            info: OutputInfo { name: "fake-out".into(), id: None, rate: RATE, channels: 1, format: "i16".into() },
            worker: None,
        }
    }
}

/// Allows rolling back a consumed snapshot cursor if transcription fails or times out.
#[allow(dead_code)]
pub struct RollbackHandle {
    ring: Arc<Mutex<RingBuffer>>,
    cursor: SnapshotCursor,
}

#[allow(dead_code)]
impl RollbackHandle {
    pub fn rollback(self) {
        self.ring.lock().unwrap().rollback(self.cursor);
    }
}

impl Drop for SystemAudioCapturer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn sine_i16(seconds: f64, hz: f64, amp: f32) -> Vec<i16> {
        let n = (seconds * RATE as f64) as usize;
        (0..n).map(|i| ((i as f64 * hz * std::f64::consts::TAU / RATE as f64).sin() as f32 * amp * 32767.0) as i16).collect()
    }

    fn tone_f32(rate: u32, hz: f64, channels: usize) -> Vec<f32> {
        (0..rate as usize)
            .flat_map(|i| std::iter::repeat_n((i as f64 * hz * std::f64::consts::TAU / rate as f64).sin() as f32 * 0.5, channels))
            .collect()
    }

    #[test]
    fn downmix_and_resample_keeps_speech_and_rejects_aliases() {
        for (rate, ch) in [(48_000, 2), (44_100, 2), (24_000, 1)] {
            let run = |hz| {
                let mut m = Downmixer::new(rate, ch);
                let (mut tmp, mut out) = (Vec::new(), Vec::new());
                for chunk in tone_f32(rate, hz, ch).chunks(ch * 480) {
                    m.feed(chunk, &mut tmp);
                    out.extend_from_slice(&tmp);
                }
                out
            };
            let v = run(1000.0);
            assert!((v.len() as i64 - RATE as i64).abs() < 200, "{rate}/{ch}: len={}", v.len());
            let mid = &v[4800..19200];
            assert!((rms(mid) - 0.3535).abs() < 0.015, "{rate}/{ch}: rms={}", rms(mid));
            let crossings = mid.windows(2).filter(|w| (w[0] < 0) != (w[1] < 0)).count();
            assert!((crossings as i64 - 1200).abs() <= 4, "{rate}/{ch}: crossings={crossings}");
            if rate == 48_000 {
                assert!(rms(&run(15_000.0)[4800..19200]) < 0.01, "15 kHz must not fold back");
            }
        }
    }

    #[test]
    fn multichannel_sparse_stereo_in_5_1_and_7_1_preserves_volume() {
        for ch in [6usize, 8] {
            let rate = 48_000u32;
            let mut input = Vec::with_capacity(rate as usize * ch);
            for i in 0..rate as usize {
                let s = (i as f64 * 1000.0 * std::f64::consts::TAU / rate as f64).sin() as f32 * 0.02;
                // Only front L/R channels carry stereo playback; remaining surround channels are silent.
                input.push(s);
                input.push(s);
                input.extend(std::iter::repeat_n(0.0f32, ch - 2));
            }
            let mut m = Downmixer::new(rate, ch);
            let (mut tmp, mut out) = (Vec::new(), Vec::new());
            for chunk in input.chunks(ch * 480) {
                m.feed(chunk, &mut tmp);
                out.extend_from_slice(&tmp);
            }
            let energy = rms(&out[4800..19200]);
            // With sqrt(ch) energy-preserving downmix, 0.02 stereo stays well above default 0.005 threshold.
            assert!(energy > 0.009, "ch={ch}: sparse stereo rms={energy}");
        }
    }

    #[test]
    fn ghost_data_expires_after_buffer_window() {
        let mut rb = RingBuffer::new(&SysAudioConfig { buffer_secs: 10, rms_threshold: 0.005 });
        let t0 = Instant::now();
        rb.push_at(&sine_i16(2.0, 440.0, 0.2), t0);
        // 11 seconds of silence with no WASAPI callbacks -> must return None
        assert!(!rb.has_fresh_at(t0 + Duration::from_secs(11)));
        assert!(rb.snapshot_at(t0 + Duration::from_secs(11)).is_none());
        assert!(rb.snapshot_at(t0 + Duration::from_secs(12)).is_none());
    }

    #[test]
    fn silence_gap_zero_fill_and_partial_window_eviction() {
        let mut rb = RingBuffer::new(&SysAudioConfig { buffer_secs: 5, rms_threshold: 0.005 });
        let t0 = Instant::now();
        rb.push_at(&sine_i16(1.0, 440.0, 0.2), t0);
        // 2 seconds later, another 1 second of audio arrives -> ~1s silence gap in between
        rb.push_at(&sine_i16(1.0, 880.0, 0.2), t0 + Duration::from_secs(2));
        assert!(rb.has_fresh_at(t0 + Duration::from_millis(2100)));
        let (snap, cursor) = rb.snapshot_at(t0 + Duration::from_millis(2100)).expect("valid audio");
        // Total span should be around 3 seconds (~72,000 samples)
        assert!(snap.len() > 60_000 && snap.len() < 80_000, "len={}", snap.len());
        // Calling again immediately with no new writes returns None (deduplicated)
        assert!(!rb.has_fresh_at(t0 + Duration::from_millis(2200)));
        assert!(rb.snapshot_at(t0 + Duration::from_millis(2200)).is_none());
        // Rolling back restores availability for the next retry
        rb.rollback(cursor);
        assert!(rb.has_fresh_at(t0 + Duration::from_millis(2200)));
    }

    #[test]
    fn rms_threshold_filters_quiet_noise_short_beeps_and_respects_zero() {
        let mut rb = RingBuffer::new(&SysAudioConfig { buffer_secs: 10, rms_threshold: 0.01 });
        let t0 = Instant::now();
        // Very quiet hum below threshold
        rb.push_at(&sine_i16(1.0, 200.0, 0.002), t0);
        assert!(rb.snapshot_at(t0 + Duration::from_millis(50)).is_none());

        // Short 40 ms loud OS notification beep must be filtered out (< 120 ms minimum active duration)
        rb.push_at(&sine_i16(0.04, 1000.0, 0.5), t0 + Duration::from_secs(2));
        assert!(rb.snapshot_at(t0 + Duration::from_millis(2050)).is_none());

        // Loud 1s burst surrounded by 3s silence on each side
        let mut padded = vec![0i16; 3 * RATE as usize];
        padded.extend(sine_i16(1.0, 500.0, 0.3));
        padded.extend(vec![0i16; 3 * RATE as usize]);
        rb.push_at(&padded, t0 + Duration::from_secs(8));
        let (snap, _) = rb.snapshot_at(t0 + Duration::from_secs(8)).expect("loud burst kept");
        // Trimmed to ~1.6s (1s burst + 0.3s pad on each side), much shorter than 7s
        assert!(snap.len() < (2.0 * RATE as f64) as usize, "trimmed len={}", snap.len());
        assert!(rms(&snap) > 0.1);

        // rms_threshold = 0.0 must not enforce an artificial 1e-4 energy floor
        let mut rb0 = RingBuffer::new(&SysAudioConfig { buffer_secs: 5, rms_threshold: 0.0 });
        rb0.push_at(&vec![1i16; 200], t0);
        let (quiet, _) = rb0.snapshot_at(t0).expect("threshold=0 keeps very quiet samples");
        assert_eq!(quiet.len(), 200);
    }

    #[test]
    fn device_hot_swap_and_error_recovery_reopen_stream() {
        let ring = Mutex::new(RingBuffer::new(&SysAudioConfig { buffer_secs: 5, rms_threshold: 0.005 }));
        let stop = AtomicBool::new(false);
        let (first_tx, first_rx) = channel();
        let active_dev = Arc::new(AtomicUsize::new(1));
        let opens = Arc::new(AtomicUsize::new(0));

        let active_poll = active_dev.clone();
        let active_open = active_dev.clone();
        let opens_c = opens.clone();

        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(120));
                // Simulate switching Windows default output device from 1 -> 2
                active_dev.store(2, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(350));
                stop.store(true, Ordering::Relaxed);
            });
            let open = move |tx: Sender<Raw>| {
                let n = opens_c.fetch_add(1, Ordering::SeqCst);
                let id = active_open.load(Ordering::SeqCst);
                if n == 0 {
                    let _ = tx.send(Raw::Data(vec![0.1; 960]));
                } else if n == 1 {
                    let _ = tx.send(Raw::Err(cpal::ErrorKind::DeviceChanged.into()));
                } else {
                    let _ = tx.send(Raw::Data(vec![0.2; 960]));
                }
                Ok((
                    tx,
                    48_000,
                    2,
                    Some(id),
                    OutputInfo { name: format!("dev-{id}"), id: None, rate: 48_000, channels: 2, format: "f32".into() },
                ))
            };
            capture_loop(open, move || Some(active_poll.load(Ordering::SeqCst)), &ring, &stop, first_tx, Duration::from_millis(50), Duration::from_millis(20));
        });

        let info = first_rx.recv().unwrap().unwrap();
        assert_eq!(info.name, "dev-1");
        assert!(opens.load(Ordering::SeqCst) >= 3, "opens={}", opens.load(Ordering::SeqCst));
    }

    #[test]
    fn device_hot_swap_detected_even_under_continuous_audio_stream() {
        let ring = Mutex::new(RingBuffer::new(&SysAudioConfig { buffer_secs: 5, rms_threshold: 0.005 }));
        let stop = AtomicBool::new(false);
        let (first_tx, first_rx) = channel();
        let active_dev = Arc::new(AtomicUsize::new(1));
        let opens = Arc::new(AtomicUsize::new(0));

        let active_poll = active_dev.clone();
        let active_open = active_dev.clone();
        let opens_c = opens.clone();

        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(90));
                // Switch default device while the old stream is still continuously delivering audio data
                active_dev.store(2, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(180));
                stop.store(true, Ordering::Relaxed);
            });
            let open = move |tx: Sender<Raw>| {
                opens_c.fetch_add(1, Ordering::SeqCst);
                let id = active_open.load(Ordering::SeqCst);
                let feeder = std::thread::spawn(move || {
                    for _ in 0..30 {
                        if tx.send(Raw::Data(vec![0.1; 480])).is_err() {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                });
                Ok((
                    feeder,
                    48_000,
                    2,
                    Some(id),
                    OutputInfo { name: format!("dev-{id}"), id: None, rate: 48_000, channels: 2, format: "f32".into() },
                ))
            };
            capture_loop(open, move || Some(active_poll.load(Ordering::SeqCst)), &ring, &stop, first_tx, Duration::from_millis(40), Duration::from_millis(20));
        });

        assert_eq!(first_rx.recv().unwrap().unwrap().name, "dev-1");
        assert!(opens.load(Ordering::SeqCst) >= 2, "must reopen on device switch even without silence timeout");
    }

    #[test]
    fn wav_header_matches_24khz_mono_pcm16() {
        let pcm = sine_i16(0.5, 440.0, 0.2);
        let wav = encode_wav_24k(&pcm);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), RATE);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize, pcm.len() * 2);
        assert_eq!(wav.len(), 44 + pcm.len() * 2);
    }

    #[test]
    fn auto_ready_triggers_on_speech_pause_or_max_hold_even_with_zero_frames() {
        let mut rb = RingBuffer::new(&SysAudioConfig { buffer_secs: 20, rms_threshold: 0.005 });
        let t0 = Instant::now();
        let pause = Duration::from_millis(600);
        let max_hold = Duration::from_secs(4);
        let speech = sine_i16(0.5, 440.0, 0.2);
        let zeros = vec![0i16; RATE as usize / 5]; // 200ms zero frames

        // Active speech starts: not paused yet and < max_hold -> false
        rb.push_at(&speech, t0);
        assert!(!rb.auto_ready_at(t0 + Duration::from_millis(200), pause, max_hold));

        // Browser keeps emitting zero frames after speech ends: last_active must NOT be refreshed
        rb.push_at(&zeros, t0 + Duration::from_millis(300));
        rb.push_at(&zeros, t0 + Duration::from_millis(650));
        assert!(rb.auto_ready_at(t0 + Duration::from_millis(650), pause, max_hold), "pause detected despite zero frames");

        // Consuming snapshot clears readiness; rolling back restores it
        let (_, cursor) = rb.snapshot_at(t0 + Duration::from_millis(650)).expect("snapshot");
        assert!(!rb.auto_ready_at(t0 + Duration::from_millis(700), pause, max_hold));
        rb.rollback(cursor);
        assert!(rb.auto_ready_at(t0 + Duration::from_millis(700), pause, max_hold));
        let _ = rb.snapshot_at(t0 + Duration::from_millis(700));

        // Continuous non-stop speech triggers at max_hold even without any pause
        let t1 = t0 + Duration::from_secs(2);
        for sec in 0..=4 {
            rb.push_at(&speech, t1 + Duration::from_secs(sec));
        }
        assert!(rb.auto_ready_at(t1 + Duration::from_secs(4), pause, max_hold), "max_hold flushes continuous speech");
    }
}
