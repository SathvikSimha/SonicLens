# SonicLens — Standard Audio Input Specification

> **Owner:** Member 4 (coordinated with Members 1, 2, and 3)  
> **Phase:** Phase 2  
> **Status:** Active Specification for Backend Upload & Preprocessing Alignment

---

## 1. Purpose

This document defines how audio files enter the SonicLens system (via FastAPI upload or local dataset loading), how they are validated, and how downstream **CLAP** and **SELD** requirements are satisfied without destroying spatial information.

---

## 2. Supported Audio Formats & Upload Acceptance

Consistent with Member 1's `SUPPORTED_AUDIO_EXTENSIONS` in `src/audio_processing/utils.py`:

| Format | Extension | Upload Accepted | Content Validation Method | Notes |
|---|---|---|---|---|
| **WAV (PCM / IEEE Float)** | `.wav` | Yes | `soundfile` / Python `wave` RIFF header | Preferred format for both CLAP and 4-ch SELD |
| **FLAC** | `.flac` | Yes | `soundfile` / `fLaC` magic bytes | Lossless multichannel & mono support |
| **OGG** | `.ogg` | Yes | `soundfile` / `OggS` magic bytes | Compressed audio |
| **MP3** | `.mp3` | Yes | `soundfile` / `ID3` or MPEG sync bytes | Mono/stereo compressed audio |
| **M4A / AAC** | `.m4a`, `.aac` | Yes | `soundfile` / `ftyp` or ADTS header | Compressed mobile/field recordings |

---

## 3. Sample-Rate, Channel, and Duration Handling

### Upload Stage (`backend/`) — Non-Destructive Preservation
- **No forced downmixing:** Multichannel uploads (e.g., 4-channel FOA or MIC recordings) **must** be saved verbatim without converting to mono.
- **No forced resampling on upload:** Uploaded files are stored in their original sample rate and channel count so both CLAP and SELD receive faithful source audio.
- **Upload validation is separate from model preprocessing:** The FastAPI backend only verifies that the upload is non-empty, within the size limit, has an allowed extension, and contains valid readable audio headers/frames.

### Downstream Model Requirements (Members 1, 2, and 3)

| Downstream Model | Expected Sample Rate | Expected Channels | Duration / Framing | Preprocessing Source |
|---|---|---|---|---|
| **CLAP (`LAION-CLAP`)** | **48,000 Hz (48 kHz)** | **1 channel (Mono)** | Segment windows (e.g., 2.0 s default in `PipelineConfig`, < 10 s for non-fusion checkpoints) | `create_mono_derivative()` in `src/audio_processing/transforms.py` |
| **SELD (`DCASE 2023 Baseline`)** | **24,000 Hz (24 kHz)** | **4 channels (FOA or MIC)** | Continuous frames (`20 ms` STFT hop, `100 ms` label/output resolution) | `src/audio_processing/` (`extract_all_channels=True`) + `src/seld/` |

> **Key Rule:** When a 4-channel FOA recording is uploaded, `src/audio_processing/pipeline.py` preserves the original 4 channels for SELD and generates a **separate** 48 kHz mono derivative for CLAP.

---

## 4. File-Size Limits & Security Validation

- **Configurable Max File Size:** Default `50 MB` (`52,428,800` bytes) via `SONICLENS_MAX_UPLOAD_BYTES` in `backend/config.py`.
- **Empty File Rejection:** Files with `0` bytes are rejected with `HTTP 400`.
- **Extension vs. Content Verification:** Filenames are sanitized; extensions are checked against the allowlist; and actual file bytes are inspected (`soundfile.info` when available, with RIFF/WAV, FLAC, OGG, MP3/ID3, M4A/AAC header validation) so renamed text/executable files (e.g., `malware.exe` renamed to `test.wav`) are rejected with `HTTP 400`.
- **Safe Storage:** Files are saved under `backend/uploads/` using generated UUID-based filenames (`{audio_id}{ext}`) to prevent path traversal and overwriting existing uploads. Filesystem paths are never exposed in API responses.
