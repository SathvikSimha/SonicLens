# SonicLens — Audio Processing Module

> **Status:** Phase 1 — Research and Demonstration Code Only
>
> **Important:** The code currently in this module (`preprocessing_demo.py`) is **Phase 1 demonstration code**, not a completed production preprocessing pipeline.

---

## 1. Module Purpose

This module is responsible for audio loading, resampling, segmentation, time-frequency feature extraction (STFT and log-Mel spectrograms), and signal visualisation for the SonicLens disaster-response audio intelligence system.

---

## 2. Implemented Demonstration Functions

All demonstration functions live in `src/audio_processing/preprocessing_demo.py`:

| Function | Description |
|---|---|
| `load_audio(file_path)` | Loads mono or multichannel audio via `soundfile` (with `librosa` fallback), returning channels-first `(channels, samples)` float32 arrays and recording metadata (`sample_rate`, `channels`, `num_samples`, `duration`). |
| `resample_audio(audio, orig_sr, target_sr)` | Resamples each channel independently to `target_sr`, preserving channel count and never modifying the original array or file. |
| `create_mono_derivative(audio)` | Creates a separate `(1, samples)` mono array by averaging channels without altering the original multichannel recording. |
| `segment_audio(audio, sample_rate, segment_duration, overlap, pad_last)` | Splits audio into fixed-duration segments with configurable overlap, returning start/end timestamps and handling incomplete final segments via optional zero-padding. |
| `extract_stft(audio, channel, n_fft, hop_length)` | Computes the magnitude Short-Time Fourier Transform `(1 + n_fft // 2, frames)` for a selected channel. |
| `extract_log_mel_spectrogram(audio, sample_rate, channel, n_mels, n_fft, hop_length)` | Computes a Mel spectrogram and converts it to decibels (`dB`) for a selected channel. |
| `plot_waveform(...)` | Plots time-domain waveforms for all channels. |
| `plot_stft_spectrogram(...)` | Plots a dB-scaled STFT magnitude spectrogram with frequency (Hz) and time (s) axes. |
| `plot_log_mel_spectrogram(...)` | Plots a dB-scaled log-Mel spectrogram with Mel frequency and time (s) axes. |

### Planned Production Structure (Not Yet Implemented)

```
audio_processing/
├── __init__.py
├── preprocessing_demo.py   ← Phase 1 demonstration script (implemented)
├── loader.py               ← Planned production audio I/O
├── transforms.py           ← Planned production transforms
├── segmentation.py         ← Planned production segmentation
└── utils.py                ← Planned shared utilities
```

---

## 3. Dependencies

- Python 3.10+
- `librosa`
- `soundfile`
- `numpy`
- `matplotlib`

---

## 4. Installation Instructions

```bash
pip install librosa soundfile numpy matplotlib
```

---

## 5. Execution Examples

Basic run (loads audio, resamples to default 48,000 Hz, segments, and extracts STFT & log-Mel features):

```bash
python src/audio_processing/preprocessing_demo.py sample.wav
```

Specify a custom target sample rate:

```bash
python src/audio_processing/preprocessing_demo.py sample.wav --target-sr 48000
```

Custom segmentation, STFT/Mel parameters, mono derivative demo, and saving plots to a directory:

```bash
python src/audio_processing/preprocessing_demo.py sample.wav \
    --target-sr 48000 \
    --segment-duration 2.0 \
    --overlap 0.5 \
    --n-fft 2048 \
    --hop-length 512 \
    --n-mels 128 \
    --channel 0 \
    --demo-mono \
    --save-plots outputs/demo_plots
```

Display plots interactively:

```bash
python src/audio_processing/preprocessing_demo.py sample.wav --show-plots
```

---

## 6. Multichannel Preservation

- All loaded audio is standardised to **channels-first** shape: `(channels, samples)`.
- Mono recordings are represented as `(1, samples)` rather than 1D `(samples,)` so downstream functions handle mono and multichannel inputs uniformly.
- `resample_audio` resamples each channel independently and returns a new array, never overwriting the original audio or file.
- `extract_stft` and `extract_log_mel_spectrogram` allow selecting any individual channel via the `channel` parameter.

---

## 7. CLAP and SELD Compatibility Considerations

SonicLens is designed to support two distinct model families with different audio input expectations:

- **CLAP (Contrastive Language-Audio Pretraining)** may require **mono** audio and a specific checkpoint-dependent sample rate (e.g., 48 kHz for LAION-CLAP).
- **SELD (Sound Event Localization and Detection)** requires **multichannel spatial audio** (e.g., microphone array or Ambisonics channels) to estimate direction of arrival (DOA).

Because a single audio configuration is not suitable for both models:

1. The original multichannel recording is **always preserved** without irreversible downmixing.
2. When mono audio is needed for CLAP, `create_mono_derivative` produces a **separate mono array** while leaving the multichannel recording intact for SELD.

---

## 8. Limitations

- **Demonstration only:** Intended for Phase 1 exploration and verification, not large-scale dataset ingestion or real-time streaming.
- **In-memory processing:** Loads entire audio files into memory; long recordings are not streamed in chunks.
- **Basic downmixing:** `create_mono_derivative` uses simple channel averaging, which may not be optimal for all microphone array geometries.
- **No batching or dataset pipeline:** Processes one file at a time via the CLI.
- **No model integration:** Does not feed features into CLAP or SELD models.

---

## 9. Current Phase 1 Status

- **Phase:** Phase 1 (Research and Architecture Design)
- **Owner:** Member 1 — Audio Processing and System Architecture
- **Completed:** Modular demonstration script (`preprocessing_demo.py`) and module documentation.
- **Pending:** Finalising `docs/phase_1/audio_processing_research.md` and `docs/phase_1/initial_audio_specification.md` once CLAP and SELD input requirements are confirmed.
