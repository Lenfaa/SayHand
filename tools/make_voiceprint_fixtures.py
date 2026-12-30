#!/usr/bin/env python3
"""Generate deterministic 24 kHz PCM16 signals for voiceprint plumbing tests.

These synthetic formant mixtures are not human speech. They are useful for exercising
resampling, deterministic inference and resource measurements, but not for FAR/FRR/EER.
"""

from __future__ import annotations

import argparse
import array
import math
import wave
from pathlib import Path

RATE = 24_000
# 3 enrollment files must total at least 10 s (ENROLL_LEAST_MS), so keep each clip above 3.4 s.
SECONDS = 4.0


def signal(seed: int, formants: tuple[float, ...], f0: float) -> array.array:
    out = array.array("h")
    rng = seed & 0xFFFFFFFF
    for n in range(round(RATE * SECONDS)):
        t = n / RATE
        # A repeating syllable envelope avoids a constant tone while staying deterministic.
        syllable = (n % (RATE // 2)) / (RATE // 2)
        envelope = 0.15 + 0.85 * math.sin(math.pi * syllable) ** 2
        pitch = f0 * (1.0 + 0.025 * math.sin(2.0 * math.pi * 4.7 * t))
        value = 0.0
        for harmonic in range(1, 10):
            carrier = math.sin(2.0 * math.pi * pitch * harmonic * t)
            color = 0.0
            for index, formant in enumerate(formants):
                width = 90.0 + 20.0 * index
                color += math.exp(-0.5 * ((pitch * harmonic - formant) / width) ** 2)
            value += carrier * (0.08 + color)
        rng = (1664525 * rng + 1013904223) & 0xFFFFFFFF
        noise = ((rng >> 16) / 32768.0 - 1.0) * 0.004
        sample = max(-0.95, min(0.95, (value / 4.2) * envelope + noise))
        out.append(round(sample * 32767))
    return out


def save(path: Path, samples: array.array) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(samples.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    owner = (650.0, 1150.0, 2500.0)
    other = (360.0, 1900.0, 3150.0)
    for number, pitch in enumerate((132.0, 142.0, 151.0), start=1):
        save(args.output / f"enroll-{number}.wav", signal(number, owner, pitch))
    save(args.output / "owner-test.wav", signal(11, owner, 138.0))
    save(args.output / "other-test.wav", signal(29, other, 205.0))
    print(f"wrote synthetic 24 kHz PCM16 fixtures to {args.output}")


if __name__ == "__main__":
    main()
