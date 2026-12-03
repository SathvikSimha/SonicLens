"""Generate synthetic 4-channel First-Order Ambisonics (FOA) test samples.

Creates 24 kHz, 4-channel (ACN: W, Y, Z, X) WAV recordings and matching
STARSS23-format CSV annotations under ``datasets/disaster_audio/synthetic_foa/``.

These synthetic clips are for pipeline, metadata, and upload verification only;
they are NOT real STARSS23 recordings and are NOT for model benchmarking.
"""

from __future__ import annotations

import csv
import math
import random
import struct
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "disaster_audio" / "synthetic_foa"
SAMPLE_RATE = 24000
FRAME_DURATION_SEC = 0.1  # 100 ms STARSS23 annotation frame


def _foa_gains(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float, float]:
    """Return ACN/SN3D First-Order Ambisonics (W, Y, Z, X) gains."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    w = 1.0 / math.sqrt(2.0)
    y = math.cos(el) * math.sin(az)
    z = math.sin(el)
    x = math.cos(el) * math.cos(az)
    return (w, y, z, x)


def _synthesize_scene(
    wav_path: Path,
    csv_path: Path,
    duration_sec: float,
    events: list[dict],
    seed: int,
) -> None:
    rng = random.Random(seed)
    num_samples = int(duration_sec * SAMPLE_RATE)
    # Channels: W, Y, Z, X
    channels = [[0.0] * num_samples for _ in range(4)]

    # Subtle ambient background noise
    for i in range(num_samples):
        noise = rng.uniform(-0.005, 0.005)
        for ch in range(4):
            channels[ch][i] += noise

    csv_rows: list[list[int]] = []

    for ev in events:
        start_idx = int(ev["onset_sec"] * SAMPLE_RATE)
        end_idx = min(num_samples, int(ev["offset_sec"] * SAMPLE_RATE))
        gains = _foa_gains(ev["azimuth_deg"], ev["elevation_deg"])
        freq = ev["freq_hz"]

        for i in range(start_idx, end_idx):
            t = i / SAMPLE_RATE
            # Smooth fade-in/out envelope
            env = 1.0
            if i - start_idx < 480:
                env = (i - start_idx) / 480.0
            elif end_idx - i < 480:
                env = (end_idx - i) / 480.0

            sig = 0.35 * env * (
                math.sin(2.0 * math.pi * freq * t)
                + 0.4 * math.sin(2.0 * math.pi * (freq * 1.5) * t)
            )
            for ch in range(4):
                channels[ch][i] += gains[ch] * sig

        start_frame = int(round(ev["onset_sec"] / FRAME_DURATION_SEC))
        end_frame = int(round(ev["offset_sec"] / FRAME_DURATION_SEC)) - 1
        for frame in range(start_frame, end_frame + 1):
            csv_rows.append(
                [
                    frame,
                    ev["class_index"],
                    ev["source_index"],
                    ev["azimuth_deg"],
                    ev["elevation_deg"],
                    ev["distance_cm"],
                ]
            )

    csv_rows.sort(key=lambda r: (r[0], r[1], r[2]))

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(4)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        frames_bytes = bytearray()
        for i in range(num_samples):
            for ch in range(4):
                val = max(-1.0, min(1.0, channels[ch][i]))
                frames_bytes.extend(struct.pack("<h", int(val * 32767)))
        wf.writeframes(bytes(frames_bytes))

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)


def generate_all(output_dir: Path = OUTPUT_DIR) -> list[tuple[Path, Path]]:
    """Generate three synthetic 4-channel FOA test scenes."""
    scenes = [
        (
            "synthetic_foa_distress_01",
            4.0,
            [
                {
                    "onset_sec": 0.5,
                    "offset_sec": 2.0,
                    "class_index": 1,  # Male speech proxy
                    "source_index": 0,
                    "azimuth_deg": -45,
                    "elevation_deg": -10,
                    "distance_cm": 180,
                    "freq_hz": 320.0,
                },
                {
                    "onset_sec": 2.2,
                    "offset_sec": 3.5,
                    "class_index": 12,  # Knock proxy
                    "source_index": 1,
                    "azimuth_deg": 60,
                    "elevation_deg": 15,
                    "distance_cm": 240,
                    "freq_hz": 520.0,
                },
            ],
            101,
        ),
        (
            "synthetic_foa_overlapping_02",
            4.0,
            [
                {
                    "onset_sec": 0.8,
                    "offset_sec": 2.8,
                    "class_index": 0,  # Female speech proxy
                    "source_index": 0,
                    "azimuth_deg": 30,
                    "elevation_deg": 5,
                    "distance_cm": 150,
                    "freq_hz": 440.0,
                },
                {
                    "onset_sec": 1.2,
                    "offset_sec": 3.0,
                    "class_index": 11,  # Bell / alarm proxy
                    "source_index": 1,
                    "azimuth_deg": -120,
                    "elevation_deg": 20,
                    "distance_cm": 310,
                    "freq_hz": 880.0,
                },
            ],
            202,
        ),
        (
            "synthetic_foa_rescue_03",
            3.0,
            [
                {
                    "onset_sec": 0.4,
                    "offset_sec": 2.4,
                    "class_index": 6,  # Footsteps / approach proxy
                    "source_index": 0,
                    "azimuth_deg": 0,
                    "elevation_deg": 0,
                    "distance_cm": 200,
                    "freq_hz": 260.0,
                },
            ],
            303,
        ),
    ]

    generated: list[tuple[Path, Path]] = []
    for name, dur, events, seed in scenes:
        wav_path = output_dir / f"{name}.wav"
        csv_path = output_dir / f"{name}.csv"
        _synthesize_scene(wav_path, csv_path, dur, events, seed)
        generated.append((wav_path, csv_path))
    return generated


if __name__ == "__main__":
    files = generate_all()
    for wav_p, csv_p in files:
        print(f"Created {wav_p.relative_to(PROJECT_ROOT)} + {csv_p.relative_to(PROJECT_ROOT)}")
