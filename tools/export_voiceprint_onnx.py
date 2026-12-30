#!/usr/bin/env python3
"""Wrap a 3D-Speaker / sherpa-onnx speaker embedding ONNX into SayHand's raw-PCM contract.

Why this exists
---------------
The publicly distributed 3D-Speaker CAM++ ONNX exports from sherpa-onnx accept Kaldi-style
fbank features (`x`: float32 `[N, T, 80]`), not a waveform. SayHand's P0 voiceprint module
deliberately only accepts an end-to-end embedding model whose single input is `input`
float32 `[1, samples]` (PCM16 mapped to [-1, 1]). This script prepends the exact Kaldi /
kaldi-native-fbank frontend used by sherpa-onnx for `framework=3d-speaker` models, so the
resulting model fits that contract without adding Rust dependencies:

  input [1, 12800] float32  (800 ms @ 16 kHz, in [-1, 1])
    -> framing (25 ms window, 10 ms hop, snip_edges=false, reflection at edges)
    -> DC removal -> pre-emphasis 0.97 -> Povey window -> zero-pad to 512
    -> power spectrum -> 80 Kaldi mel bins (20 Hz .. 7600 Hz) -> log(max(x, FLT_EPSILON))
    -> subtract per-dimension mean over the 80 frames
    -> original model -> embedding [1, 192]

Reference settings confirmed from sherpa-onnx (FeatureExtractorConfig defaults for speaker
embedding extractors) and kaldi-native-fbank sources: dither=0, remove_dc_offset=true,
window_type=povey, round_to_power_of_two=true, use_power=true, use_log_fbank=true,
use_log_floor=true with eps=FLT_EPSILON, high_freq=-400 (i.e. 7600 Hz at 16 kHz).

Source model (Apache-2.0, iic/speech_campplus_sv_zh-cn_16k-common, exported by k2-fsa/sherpa-onnx):
  https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx
  sha256 e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25 (28281139 bytes)
  mirror: https://hf-mirror.com/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx

The wrapper is tied to a fixed window length. SayHand's `[voiceprint] window_ms` and the
manifest `window_ms` must both equal the window baked into the exported model (800 ms here).

Usage (needs numpy + onnx; --verify additionally needs onnxruntime + kaldi_native_fbank):

  python tools/export_voiceprint_onnx.py --source 3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx --output models/voiceprint.onnx --verify
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

SOURCE_SHA256 = "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25"
EXPECTED_SOURCE_BYTES = 28_281_139

SAMPLE_RATE = 16_000
WINDOW_MS = 800
FRAME_LENGTH_MS = 25.0
FRAME_SHIFT_MS = 10.0
N_FFT = 512
LOW_FREQ = 20.0
HIGH_FREQ = -400.0
NUM_BINS = 80
PREEMPH = 0.97

WRAPPER_ID_HINT = "campplus-sv-zh-cn-16k-common-rawpcm-fbank-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mel_scale(freq: float) -> float:
    return 1127.0 * math.log(1.0 + freq / 700.0)


def frame_indices(n_samples: int) -> np.ndarray:
    """Kaldi `snip_edges=false` framing with edge reflection (frame-window.cc)."""
    frame_length = int(SAMPLE_RATE * FRAME_LENGTH_MS / 1000.0)
    frame_shift = int(SAMPLE_RATE * FRAME_SHIFT_MS / 1000.0)
    n_frames = (n_samples + frame_shift // 2) // frame_shift
    out = np.zeros((n_frames, frame_length), dtype=np.int64)
    for frame in range(n_frames):
        start = frame_shift * frame + frame_shift // 2 - frame_length // 2
        s = start + np.arange(frame_length)
        while True:
            low = s < 0
            high = s >= n_samples
            if not (low.any() or high.any()):
                break
            s = np.where(low, -s - 1, s)
            s = np.where(s >= n_samples, 2 * n_samples - 1 - s, s)
        out[frame] = s
    return out


def povey_window(n: int) -> np.ndarray:
    a = 2.0 * math.pi / (n - 1)
    i = np.arange(n, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(a * i)) ** 0.85


def mel_matrix() -> np.ndarray:
    """Kaldi MelBanks weights: [N_FFT/2+1, NUM_BINS], Nyquist row stays zero."""
    nyquist = 0.5 * SAMPLE_RATE
    high = nyquist + HIGH_FREQ if HIGH_FREQ <= 0 else HIGH_FREQ
    n_fft_bins = N_FFT // 2
    fft_bin_width = SAMPLE_RATE / N_FFT
    mel_low = mel_scale(LOW_FREQ)
    mel_high = mel_scale(high)
    delta = (mel_high - mel_low) / (NUM_BINS + 1)
    mat = np.zeros((N_FFT // 2 + 1, NUM_BINS), dtype=np.float64)
    for bin_index in range(NUM_BINS):
        left = mel_low + bin_index * delta
        center = mel_low + (bin_index + 1) * delta
        right = mel_low + (bin_index + 2) * delta
        for i in range(n_fft_bins):
            mel = mel_scale(fft_bin_width * i)
            if left < mel < right:
                if mel <= center:
                    weight = (mel - left) / (center - left)
                else:
                    weight = (right - mel) / (right - center)
                mat[i, bin_index] = weight
    return mat


def preemphasis_matrix(n: int) -> np.ndarray:
    """y[0] = (1 - c) x[0]; y[i] = x[i] - c x[i-1]."""
    p = np.zeros((n, n), dtype=np.float32)
    p[0, 0] = 1.0 - PREEMPH
    for j in range(1, n):
        p[j, j] = 1.0
        p[j - 1, j] = -PREEMPH
    return p


def build(source: Path, window_samples: int):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = onnx.load(str(source)).graph
    idx = frame_indices(window_samples)
    frames, frame_length = idx.shape
    if frames <= 0:
        raise SystemExit("window too short for the fbank frontend")

    win = povey_window(frame_length).astype(np.float32)
    pad = np.zeros((frame_length, N_FFT), dtype=np.float32)
    pad[:frame_length, :frame_length] = np.eye(frame_length, dtype=np.float32)
    t = np.arange(N_FFT)[:, None].astype(np.float64)
    k = np.arange(N_FFT // 2 + 1)[None, :].astype(np.float64)
    angle = 2.0 * np.pi * t * k / N_FFT
    cos_mat = np.cos(angle).astype(np.float32)
    sin_mat = (-np.sin(angle)).astype(np.float32)
    eps = np.float32(np.finfo(np.float32).eps)

    def const(name: str, array) -> onnx.TensorProto:
        return numpy_helper.from_array(np.asarray(array), name=name)

    initializers = [
        const("vp_frames_idx", idx.reshape(-1).astype(np.int64)),
        const("vp_perm", preemphasis_matrix(frame_length)),
        const("vp_window", win),
        const("vp_pad", pad),
        const("vp_cos", cos_mat),
        const("vp_sin", sin_mat),
        const("vp_mel", mel_matrix().astype(np.float32)),
        const("vp_eps", np.array(eps, dtype=np.float32)),
        const("vp_shape_tf", np.array([frames, frame_length], dtype=np.int64)),
        const("vp_axes_0", np.array([0], dtype=np.int64)),
    ]
    opset = 13
    nodes = [
        helper.make_node("Gather", ["input", "vp_frames_idx"], ["vp_flat"], axis=1),
        helper.make_node("Reshape", ["vp_flat", "vp_shape_tf"], ["vp_frames"]),
        helper.make_node("ReduceMean", ["vp_frames"], ["vp_mean"], axes=[1], keepdims=1),
        helper.make_node("Sub", ["vp_frames", "vp_mean"], ["vp_dc"]),
        helper.make_node("MatMul", ["vp_dc", "vp_perm"], ["vp_pre"]),
        helper.make_node("Mul", ["vp_pre", "vp_window"], ["vp_win"]),
        helper.make_node("MatMul", ["vp_win", "vp_pad"], ["vp_padded"]),
        helper.make_node("MatMul", ["vp_padded", "vp_cos"], ["vp_re"]),
        helper.make_node("MatMul", ["vp_padded", "vp_sin"], ["vp_im"]),
        helper.make_node("Mul", ["vp_re", "vp_re"], ["vp_re2"]),
        helper.make_node("Mul", ["vp_im", "vp_im"], ["vp_im2"]),
        helper.make_node("Add", ["vp_re2", "vp_im2"], ["vp_power"]),
        helper.make_node("MatMul", ["vp_power", "vp_mel"], ["vp_energy"]),
        helper.make_node("Clip", ["vp_energy", "vp_eps"], ["vp_clipped"]),
        helper.make_node("Log", ["vp_clipped"], ["vp_log"]),
        helper.make_node("ReduceMean", ["vp_log"], ["vp_cmean"], axes=[0], keepdims=1),
        helper.make_node("Sub", ["vp_log", "vp_cmean"], ["vp_cmn"]),
        helper.make_node("Unsqueeze", ["vp_cmn", "vp_axes_0"], ["x"]),
    ]
    produced = {name for node in nodes for name in node.output}
    if produced & {init.name for init in graph.initializer}:
        raise SystemExit("name clash between wrapper nodes and source initializers")
    if any(node.op_type == "ReduceMean" and len(node.input) > 1 for node in graph.node):
        raise SystemExit("unexpected source graph; this exporter targets opset 13 graphs")

    merged = helper.make_graph(
        nodes + list(graph.node),
        "sayhand_voiceprint_raw_pcm_wrapper",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, int(window_samples)])],
        list(graph.output),
        initializer=initializers + list(graph.initializer),
    )
    model = helper.make_model(merged, opset_imports=[helper.make_opsetid("", opset)], producer_name="sayhand-voiceprint-wrapper")
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def verify(wrapper: Path, source: Path, window_samples: int) -> None:
    import kaldi_native_fbank as knf
    import onnxruntime as ort

    def knf_fbank(samples: np.ndarray) -> np.ndarray:
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = SAMPLE_RATE
        opts.frame_opts.frame_shift_ms = FRAME_SHIFT_MS
        opts.frame_opts.frame_length_ms = FRAME_LENGTH_MS
        opts.frame_opts.dither = 0.0
        opts.frame_opts.preemph_coeff = PREEMPH
        opts.frame_opts.remove_dc_offset = True
        opts.frame_opts.window_type = "povey"
        opts.frame_opts.round_to_power_of_two = True
        opts.frame_opts.snip_edges = False
        opts.mel_opts.num_bins = NUM_BINS
        opts.mel_opts.low_freq = LOW_FREQ
        opts.mel_opts.high_freq = HIGH_FREQ
        opts.use_power = True
        opts.use_log_fbank = True
        opts.use_energy = False
        bank = knf.OnlineFbank(opts)
        bank.accept_waveform(SAMPLE_RATE, samples.astype(np.float32))
        bank.input_finished()
        return np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)]).astype(np.float32)

    rng = np.random.default_rng(20261230)
    t = np.arange(window_samples) / SAMPLE_RATE
    probe = (
        0.25 * np.sin(2 * np.pi * 180 * t)
        + 0.15 * np.sin(2 * np.pi * 900 * t)
        + 0.1 * np.sin(2 * np.pi * 2600 * t)
        + 0.02 * rng.standard_normal(window_samples)
    ).astype(np.float32)

    reference = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    wrapped = ort.InferenceSession(str(wrapper), providers=["CPUExecutionProvider"])
    features = knf_fbank(probe)
    features = features - features.mean(axis=0, keepdims=True)
    ref_vec = reference.run(None, {"x": features[None, :, :].astype(np.float32)})[0].reshape(-1)
    got_vec = wrapped.run(None, {"input": probe[None, :].astype(np.float32)})[0].reshape(-1)
    cos = float(ref_vec @ got_vec / (np.linalg.norm(ref_vec) * np.linalg.norm(got_vec)))
    print(f"verify: reference dim={ref_vec.size} wrapper dim={got_vec.size} cosine={cos:.8f}")
    if cos < 0.9999:
        raise SystemExit("wrapper does not match the kaldi-native-fbank reference pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx")
    parser.add_argument("--output", type=Path, required=True, help="where to write the raw-PCM wrapper ONNX")
    parser.add_argument("--window-ms", type=int, default=WINDOW_MS)
    parser.add_argument("--verify", action="store_true", help="compare against kaldi-native-fbank + the source model")
    args = parser.parse_args()

    source = args.source
    digest = sha256(source)
    if source.stat().st_size != EXPECTED_SOURCE_BYTES or digest != SOURCE_SHA256:
        raise SystemExit(f"unexpected source model: size={source.stat().st_size} sha256={digest}")
    if args.window_ms <= 0 or args.window_ms % 10 != 0:
        raise SystemExit("--window-ms must be a positive multiple of 10")
    window_samples = SAMPLE_RATE * args.window_ms // 1000

    model = build(source, window_samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import onnx
    onnx.save(model, str(args.output))
    print(f"wrote {args.output} sha256={sha256(args.output)} window_ms={args.window_ms} frames={window_samples}")
    print(f"manifest id suggestion: {WRAPPER_ID_HINT}")
    if args.verify:
        verify(args.output, source, window_samples)


if __name__ == "__main__":
    main()
