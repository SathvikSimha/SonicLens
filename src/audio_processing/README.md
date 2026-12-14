# SonicLens — Audio Processing Module

> **Status:** Phase 2 — Reusable Preprocessing Pipeline Implemented (Phase 1 `preprocessing_demo.py` preserved)

---

## 1. Module Purpose

This module provides reusable audio loading, metadata inspection, non-destructive resampling, segmentation, time-frequency feature extraction (STFT and log-Mel spectrograms), and batch preprocessing for the SonicLens disaster-response audio intelligence system.

---

## 2. Module Structure

```
src/audio_processing/
├── __init__.py             ← Public Phase 2 & Phase 3 FOA API exports
├── loader.py               ← Channels-first audio I/O & metadata inspection
├── transforms.py           ← Per-channel resampling, mono derivative, STFT & log-Mel
├── segmentation.py         ← Configurable fixed-window segmentation & overlap/padding
├── pipeline.py             ← PipelineConfig & AudioProcessingPipeline (single & batch)
├── foa_features.py         ← Phase 3 STARSS23 FOA log-Mel + Intensity Vector extraction
├── utils.py                ← Shared array/parameter validation & audio extensions
├── preprocessing_demo.py   ← Phase 1 demonstration script (preserved untouched)
└── README.md               ← Module documentation
```

---

## 3. Core Components

| Component | Key Symbols | Description |
|---|---|---|
| `loader.py` | `load_audio`, `inspect_audio_metadata`, `AudioData`, `AudioMetadata` | Loads mono/multichannel audio in channels-first `(channels, samples)` `float32` format via `soundfile` (with `librosa` fallback), preserving original sample rate and channels. |
| `transforms.py` | `resample_audio`, `create_mono_derivative`, `extract_stft`, `extract_multichannel_stft`, `extract_log_mel_spectrogram`, `extract_multichannel_log_mel` | Non-destructive per-channel resampling, separate `(1, samples)` CLAP mono derivative generation, STFT magnitude extraction, and dB-scaled log-Mel spectrograms. |
| `segmentation.py` | `segment_audio`, `AudioSegment` | Configurable `segment_duration`, `overlap`, timestamps (`start_time`, `end_time`), and `pad_last` handling for incomplete final segments. |
| `pipeline.py` | `PipelineConfig`, `AudioProcessingPipeline`, `ProcessedAudioResult`, `BatchProcessResult` | End-to-end configurable pipeline supporting single-file, directory, and CSV/JSON/TXT manifest batch processing with structured error collection and logging. |
| `foa_features.py` | `FOAConfig`, `validate_foa_audio`, `extract_foa_features` | Phase 3 DCASE 2023-compatible 4-channel FOA (`24 kHz`, `W, Y, Z, X`) log-Mel + Intensity Vector extraction returning `(7, 64, T_feat)` `float32`. |

---

## 4. Multichannel (SELD) vs. Mono Derivative (CLAP) Design

- All loaded audio is standardised to **channels-first** shape: `(channels, samples)` (mono is `(1, samples)`).
- Original multichannel audio is **always preserved** in `ProcessedAudioResult.multichannel_audio` and each `AudioSegment.audio` for spatial SELD models.
- When `generate_clap_mono=True`, `AudioProcessingPipeline` creates a **separate** `(1, samples)` mono derivative (`clap_mono_audio`, optionally resampled to `clap_target_sr`) without mutating or discarding the multichannel recording.

---

## 5. Quick Usage Example

```python
from src.audio_processing import AudioProcessingPipeline, PipelineConfig

config = PipelineConfig(
    target_sr=48000,
    segment_duration=2.0,
    overlap=0.5,
    pad_last=True,
    n_fft=2048,
    hop_length=512,
    n_mels=128,
    generate_clap_mono=True,
    clap_target_sr=48000,
)
pipeline = AudioProcessingPipeline(config)

result = pipeline.process_file("path/to/audio.wav")
batch = pipeline.process_directory("path/to/wav_dir")
manifest_batch = pipeline.process_manifest("path/to/pilot_manifest.csv")
```

For Phase 2 architecture details and PowerShell commands, see `docs/phase_2/audio_processing_pipeline.md`.
