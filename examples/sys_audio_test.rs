//! Standalone Windows WASAPI Loopback hardware verification example.
//!
//! Run with:
//!   cargo run --example sys_audio_test
//! Optional flags:
//!   --secs <N>     Capture window seconds before snapshot (default: 6)
//!   --out <PATH>   Output WAV path (default: temp dir `sayhand_sys_audio_test.wav`)
//!   --ghost        Also wait past the buffer window in silence to verify ghost-data expiration

#[path = "../src/sys_audio.rs"]
mod sys_audio;

use anyhow::Result;
use std::path::PathBuf;
use std::time::Duration;
use sys_audio::{RATE, SysAudioConfig, SystemAudioCapturer, encode_wav_24k, rms};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut secs: u64 = 6;
    let mut out = std::env::temp_dir().join("sayhand_sys_audio_test.wav");
    let mut test_ghost = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--secs" => {
                secs = args.next().expect("--secs 需要秒数").parse()?;
            }
            "--out" => {
                out = PathBuf::from(args.next().expect("--out 需要文件路径"));
            }
            "--ghost" => test_ghost = true,
            other => anyhow::bail!("未知参数：{other}"),
        }
    }

    let buf_secs = secs.max(4);
    println!("正在初始化 Windows WASAPI Loopback（缓冲 {buf_secs} 秒，RMS 阈值 0.005）...");
    let cap = SystemAudioCapturer::start(SysAudioConfig { buffer_secs: buf_secs, rms_threshold: 0.005 })?;
    println!("已连接默认输出设备：{}", cap.info());
    println!("请播放一段电脑声音，{secs} 秒后导出切片...");

    for left in (1..=secs).rev() {
        println!("  倒计时 {left}s...");
        std::thread::sleep(Duration::from_secs(1));
    }

    match cap.snapshot() {
        Some(pcm) => {
            let dur = pcm.len() as f64 / RATE as f64;
            let energy = rms(&pcm);
            let wav = encode_wav_24k(&pcm);
            std::fs::write(&out, &wav)?;
            println!("采集成功：{} 样本（{dur:.2} 秒），RMS={energy:.5}，WAV={} 字节 -> {}", pcm.len(), wav.len(), out.display());
        }
        None => {
            println!("snapshot() 返回 None（缓冲期间为静音或声压低于 RMS 阈值 0.005）。");
        }
    }

    if test_ghost {
        let wait = buf_secs + 1;
        println!("\n[幽灵数据测试] 请暂停播放电脑声音，等待 {wait} 秒...");
        std::thread::sleep(Duration::from_secs(wait));
        match cap.snapshot() {
            None => println!("幽灵数据测试通过：静默超过缓冲窗口后 snapshot() 正确返回 None。"),
            Some(pcm) => println!("注意：静默等待期间仍检测到 {} 样本（RMS={:.5}），可能系统仍有声音播放。", pcm.len(), rms(&pcm)),
        }
    }

    Ok(())
}
