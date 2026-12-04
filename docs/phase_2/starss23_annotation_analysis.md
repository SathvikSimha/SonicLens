# STARSS23 Annotation & Spatial Format Analysis

> **Owner:** Member 3 — SELD Research & Dataset Preparation  
> **Phase:** Phase 2  
> **Dataset Reference:** STARSS23 (*Sony-TAu Realistic Spatial Soundscapes 2023*) — Zenodo Record `7880637` (`DOI: 10.5281/zenodo.7880637`)  
> **Status Note:** Raw STARSS23 archives (`foa_dev.zip`, `mic_dev.zip`, `metadata_dev.zip`) have **not** been downloaded locally due to automated HTTP 403 restrictions on Zenodo and large archive sizes. All format specifications and example records below are verified from official STARSS23 (Shimada et al., *NeurIPS 2023*) and DCASE 2023 Task 3 documentation, not fabricated from uninspected local files.

---

## 1. Dataset Overview

**STARSS23** is a real-world spatial audio-visual dataset collected by Sony (Tokyo, Japan) and Tampere University (Tampere, Finland) for Sound Event Localization and Detection (SELD). Unlike synthetic datasets generated with room impulse responses, STARSS23 captures real rooms with natural reverberation, background noise, and up to 3–5 overlapping moving sound sources.

### Standard Directory Structure

```text
datasets/starss23/
├── foa_dev/                   # 4-channel First-Order Ambisonics (24 kHz, 24-bit WAV)
│   ├── dev-train-sony/
│   ├── dev-train-tau/
│   ├── dev-test-sony/
│   └── dev-test-tau/
├── mic_dev/                   # 4-channel Tetrahedral Microphone Array (24 kHz, 24-bit WAV)
│   ├── dev-train-sony/
│   ├── dev-train-tau/
│   ├── dev-test-sony/
│   └── dev-test-tau/
└── metadata_dev/              # Frame-wise spatiotemporal CSV annotations (100 ms resolution)
    ├── dev-train-sony/
    ├── dev-train-tau/
    ├── dev-test-sony/
    └── dev-test-tau/
```

---

## 2. Annotation File Format

Each audio recording in `foa_dev/` and `mic_dev/` has a matching plain-text `.csv` file in `metadata_dev/` with the same relative path and filename stem.

### Ground-Truth CSV Schema

Each row represents one active sound event instance at a specific 100 ms time frame:

```text
[frame number], [active class index], [source number index], [azimuth], [elevation], [distance]
```

### Field-by-Field Explanation

| Field | Type | Range / Unit | Meaning |
|---|---|---|---|
| `frame number` | `int` | `0, 1, 2, ...` (`100 ms` hop) | Discrete temporal frame index (`timestamp = frame * 0.1 s`) |
| `active class index` | `int` | `0` to `12` | Integer ID of the active sound event class |
| `source number index` | `int` | `0, 1, 2, ...` | Unique participant/source instance ID within the scene |
| `azimuth` | `int` | Degrees (`[-180, 180]`) | Horizontal Direction of Arrival (DOA) angle |
| `elevation` | `int` | Degrees (`[-90, 90]`) | Vertical Direction of Arrival (DOA) angle |
| `distance` | `int` | Centimeters (`cm`) | Physical distance from microphone array to source (new in STARSS23) |

### Official Sample Annotation Record

From the official STARSS23 / DCASE 2023 Task 3 specification:

```text
10, 1, 1, -50, 30, 181
```

**Interpretation:** At frame `10` ($t = 1.0\text{ s}$ to $1.1\text{ s}$), sound class `1` (`Male speech, man speaking`) from source instance `1` is active at azimuth $-50^\circ$, elevation $+30^\circ$, and distance $181\text{ cm}$.

---

## 3. Sound Event Labels (13 Target Classes)

| Class Index | STARSS23 Label | Relevance to SonicLens Disaster Domain |
|---|---|---|
| `0` | `Female speech, woman speaking` | Human voice / potential distress speech proxy |
| `1` | `Male speech, man speaking` | Human voice / potential distress speech proxy |
| `2` | `Clapping` | Attention-getting / human signal |
| `3` | `Telephone` | Indoor communication / alarm-like tone |
| `4` | `Laughter` | Non-distress human vocalization |
| `5` | `Domestic sounds` | Indoor ambient background |
| `6` | `Walk, footsteps` | Human movement near sensors |
| `7` | `Door, open or close` | Structural / indoor movement |
| `8` | `Music` | Non-disaster background audio |
| `9` | `Musical instrument` | Non-disaster background audio |
| `10` | `Water tap, faucet` | Weak indoor water proxy (not rushing floodwater) |
| `11` | `Bell` | Alert / ringing tone proxy |
| `12` | `Knock` | Trapped survivor knocking / impact signal |

---

## 4. Onset, Offset, and DOA Representation

### Deriving Onset and Offset Timestamps

STARSS23 annotations are **frame-wise** (100 ms resolution) rather than explicit `(onset, offset)` pairs. As implemented in `src/seld/dataset_loader.py`:
- Contiguous active frames for the same `(class_index, source_index)` are grouped into an event interval.
- **Onset:** `start_frame * 0.1` seconds.
- **Offset:** `(end_frame + 1) * 0.1` seconds.

### Direction of Arrival (DOA) & Multi-ACCDOA

Because raw azimuth angles wrap around at $\pm 180^\circ$, the DCASE 2023 baseline converts `(azimuth, elevation)` into **3D Cartesian unit vectors** $(x, y, z)$:

$$x = \cos(\theta)\cos(\phi), \quad y = \cos(\theta)\sin(\phi), \quad z = \sin(\theta)$$

In **Multi-ACCDOA**, each class has 3 output tracks of $(x, y, z)$ vectors per frame, allowing simultaneous localization of up to 3 overlapping sources of the same class (e.g., two people speaking at once).

---

## 5. FOA vs. MIC Findings

| Property | FOA (`foa_dev`) | MIC (`mic_dev`) |
|---|---|---|
| **Channels** | 4 channels ($W, Y, Z, X$ B-format) | 4 channels (tetrahedral capsule signals) |
| **Sample Rate / Bit Depth** | 24 kHz / 24-bit WAV | 24 kHz / 24-bit WAV |
| **Spatial Features (DCASE)** | 4 log-Mel + 3 Intensity Vectors (7 channels) | 4 log-Mel + SALSA-Lite / GCC-PHAT |
| **Hardware Independence** | Yes (standardized spherical harmonics) | No (depends on physical array geometry) |
| **CLAP Compatibility** | $W$ channel is omnidirectional mono | Requires channel selection or beamforming |

**Decision for SonicLens:** Use **FOA** (`audio_format: "foa"`) as the primary initial format in `src/seld/config/seld_baseline_config.yaml`.

---

## 6. Important Implementation Observations

1. **Never downmix multichannel audio before SELD:** Member 1's `src/audio_processing/` pipeline already preserves `(channels, samples)` arrays and creates a separate mono derivative for CLAP (`48 kHz`), which is fully compatible with 4-channel `24 kHz` STARSS23 FOA audio.
2. **Domain Gap:** STARSS23 contains **13 indoor classes** and does **not** include emergency sirens, explosions, building collapse, or floodwater. SonicLens relies on **CLAP** for open-vocabulary disaster recognition and will use STARSS23 primarily for spatial SELD training/validation (and future synthetic spatialized disaster audio).
3. **Sample Rate Difference:** STARSS23 is **24 kHz**, whereas LAION-CLAP expects **48 kHz** mono. Both streams must be resampled independently per downstream model.
