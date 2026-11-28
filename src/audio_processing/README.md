# SonicLens — Audio Processing Module

> **Status:** Research in progress (Phase 1)

## Responsibility

This module handles all audio preprocessing for the SonicLens system:

- **Audio loading** — Read audio files in various formats (WAV, FLAC, MP3).
- **Resampling** — Convert audio to the target sample rate required by downstream models.
- **Segmentation** — Split audio streams into fixed-length overlapping segments.
- **Feature extraction** — Compute Short-Time Fourier Transform (STFT) and log-Mel spectrograms.
- **Normalisation** — Apply amplitude and feature normalisation.

## Planned Interface

```
audio_processing/
├── __init__.py
├── loader.py          # Audio file I/O
├── transforms.py      # STFT, Mel spectrogram, resampling
├── segmentation.py    # Windowing and segmentation
└── utils.py           # Shared utilities
```

> **Note:** The file listing above is a planned structure. Only `__init__.py` and this README exist at this stage.

## Dependencies (Expected)

- `librosa` or `torchaudio` — audio loading and feature extraction
- `numpy` — numerical operations
- `soundfile` — audio file I/O

## Owner

Member 1 — Audio Processing and System Architecture
