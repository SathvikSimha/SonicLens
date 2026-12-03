# SonicLens Phase 2 — Audio Processing Pipeline

## 1. Architecture Overview

The Phase 2 audio processing pipeline under `src/audio_processing/` replaces single-script demonstration logic with a modular, typed, and logged preprocessing package while preserving the Phase 1 `preprocessing_demo.py` script untouched.

```
Input Audio (WAV / FLAC / OGG / MP3)
        │
        ▼
  loader.py: load_audio() / inspect_audio_metadata()
  └─► Channels-first float32 array: (channels, samples)
        │
        ▼
  transforms.py: resample_audio()
  └─► Per-channel resampling to config.target_sr (never mutates original)
        │
        ├─────────────────────────────────────────────┐
        │                                             │
        ▼ (SELD Spatial Stream)                       ▼ (Optional CLAP Mono Stream)
  segmentation.py: segment_audio()              transforms.py: create_mono_derivative()
  └─► Multichannel segments (C, seg_samples)      └─► Separate (1, samples) mono array
        │                                             │ (optionally resampled to clap_target_sr)
        ▼                                             ▼
  transforms.py: STFT & Log-Mel                 segmentation.py + extract_log_mel_spectrogram()
  └─► Per-channel or selected-channel specs       └─► CLAP mono segments & log-Mel specs
        │                                             │
        └──────────────────────┬──────────────────────┘
                               ▼
                pipeline.py: ProcessedAudioResult / BatchProcessResult
```

### Module Responsibilities

- `src/audio_processing/utils.py`: Shared array shape, channel index, and numeric parameter validation helpers plus `SUPPORTED_AUDIO_EXTENSIONS`.
- `src/audio_processing/loader.py`: `load_audio()` and `inspect_audio_metadata()` using `soundfile` as primary decoder with `librosa` fallback. Always returns channels-first `(channels, samples)` `float32` waveforms.
- `src/audio_processing/transforms.py`: Non-destructive per-channel `resample_audio()`, separate `create_mono_derivative()`, `extract_stft()`, `extract_multichannel_stft()`, `extract_log_mel_spectrogram()`, and `extract_multichannel_log_mel()`.
- `src/audio_processing/segmentation.py`: `segment_audio()` with configurable `segment_duration`, `overlap`, `pad_last`, and per-segment timestamps (`start_time`, `end_time`, `actual_samples`, `is_complete`, `is_padded`).
- `src/audio_processing/pipeline.py`: `PipelineConfig` (dataclass + `from_dict`/`to_dict`) and `AudioProcessingPipeline` supporting `process_file()`, `process_files()`, `process_directory()`, and `process_manifest()` (CSV/JSON/TXT, ready for the 60 FSD50K pilot WAVs when available).

---

## 2. Multichannel (SELD) vs. Mono Derivative (CLAP) Design

SonicLens serves two model families with distinct input requirements:

1. **SELD (Sound Event Localization and Detection):** Requires multichannel spatial recordings (e.g., stereo or 4-channel microphone array / Ambisonics) to preserve inter-channel phase/level cues for direction-of-arrival (DOA) estimation.
2. **CLAP (Contrastive Language-Audio Pretraining):** Expects single-channel (mono) audio at a checkpoint-specific sample rate (typically `48000` Hz).

To satisfy both without data loss:
- `load_audio()` and `resample_audio()` **never downmix** or discard channels; mono files are standardized to `(1, samples)` and multichannel files remain `(channels, samples)`.
- `ProcessedAudioResult.multichannel_audio` and every `AudioSegment.audio` retain all original channels.
- When `PipelineConfig.generate_clap_mono=True`, `create_mono_derivative()` produces a **separate** `(1, samples)` array (using `"mean"` or `"channel_0"` mode) and optionally resamples it to `clap_target_sr` without modifying the multichannel stream.

---

## 3. Configuration Reference (`PipelineConfig`)

| Parameter | Default | Description |
|---|---|---|
| `target_sr` | `48000` | Target sample rate (Hz) for the primary multichannel stream. |
| `segment_duration` | `2.0` | Segment window duration in seconds (`> 0`). |
| `overlap` | `0.5` | Overlap between consecutive segments in seconds (`0 <= overlap < segment_duration`). |
| `pad_last` | `True` | Zero-pad an incomplete final segment to `segment_duration`. |
| `n_fft` | `2048` | FFT window size in samples. |
| `hop_length` | `512` | Hop length in samples for STFT and log-Mel extraction. |
| `n_mels` | `128` | Number of Mel filterbank bands. |
| `feature_channel` | `0` | Channel index used when `extract_all_channels=False`. |
| `extract_stft_features` | `True` | Compute STFT magnitude spectrograms per segment. |
| `extract_log_mel_features` | `True` | Compute dB-scaled log-Mel spectrograms per segment. |
| `extract_all_channels` | `False` | If `True`, extract `(channels, freq, frames)` across all channels. |
| `generate_clap_mono` | `True` | Generate separate `(1, samples)` CLAP mono derivative. |
| `clap_target_sr` | `48000` | Sample rate (Hz) for the CLAP mono derivative (defaults to `target_sr` if `None`). |
| `mono_mode` | `"mean"` | Channel reduction strategy (`"mean"` or `"channel_0"`). |

---

## 4. Example PowerShell Commands

Run the unit and integration test suite:

```powershell
E:\SonicLens\.venv\Scripts\python.exe -m unittest tests\test_audio_processing_pipeline.py -v
```

Run a single-file preprocessing check from PowerShell:

```powershell
E:\SonicLens\.venv\Scripts\python.exe -c "import json; from src.audio_processing import AudioProcessingPipeline; p = AudioProcessingPipeline(); res = p.process_file('path/to/sample.wav'); print(json.dumps(res.summary(), indent=2))"
```

Run batch preprocessing on the FSD50K pilot manifest:

```powershell
E:\SonicLens\.venv\Scripts\python.exe -c "import json; from src.audio_processing import AudioProcessingPipeline; p = AudioProcessingPipeline(); batch = p.process_manifest('outputs/fsd50k_selection/pilot_manifest.csv', base_dir='data/raw/fsd50k_pilot'); print(json.dumps({k: v for k, v in batch.summary().items() if k != 'results'}, indent=2))"
```

---

## 5. Example Output Structure (`ProcessedAudioResult.summary()`)

```json
{
  "file_path": "path/to/quad_44k.wav",
  "original_metadata": {
    "file_path": "path/to/quad_44k.wav",
    "sample_rate": 44100,
    "channels": 4,
    "num_samples": 101430,
    "duration": 2.3,
    "format": "WAV",
    "subtype": "FLOAT"
  },
  "resampled_sample_rate": 48000,
  "multichannel_shape": [4, 110400],
  "clap_mono_shape": [1, 36800],
  "clap_sample_rate": 16000,
  "num_segments": 4,
  "segments": [
    {
      "index": 0,
      "start_time": 0.0,
      "end_time": 1.0,
      "actual_samples": 48000,
      "is_complete": true,
      "is_padded": false,
      "audio_shape": [4, 48000],
      "stft_shape": [4, 513, 188],
      "log_mel_shape": [4, 64, 188],
      "clap_mono_audio_shape": [1, 16000],
      "clap_mono_log_mel_shape": [64, 63]
    }
  ]
}
```
