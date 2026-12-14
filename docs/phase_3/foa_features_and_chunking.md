# SonicLens Phase 3 — FOA Feature Extraction, Chunking & Visualization

> **Status:** Implemented (Model-Agnostic Preprocessing, Alignment, Chunking & Visualization); PyTorch SELD `Dataset`/`DataLoader`, Multi-ACCDOA Targets, and SELD Model Training Pending

---

## 1. Implemented Components (Member 1)

| Component | Location | Key Symbols & Outputs |
|---|---|---|
| **FOA Feature Extraction** | [src/audio_processing/foa_features.py](../../src/audio_processing/foa_features.py) | `FOAConfig`, `validate_foa_audio()`, `extract_foa_features()` -> `(7, 64, T_feat)` `float32` at `24,000 Hz` (`hop_length=480` = `20 ms`, `win_length=960`, `n_fft=1024`, `n_mels=64`). Channels: `4` log-Mel `(W, Y, Z, X)` + `3` normalized active Intensity Vectors `(iv_Y, iv_Z, iv_X)`. Exported via [src/audio_processing/\_\_init\_\_.py](../../src/audio_processing/__init__.py). |
| **STARSS23 Alignment** | [src/integration/starss23_alignment.py](../../src/integration/starss23_alignment.py) | `discover_starss23_pairs()`, `to_time_major_features()`, `align_annotations_to_features()`, `align_starss23_sample()` -> `AlignedSTARSS23Sample` with `(T_feat, 7, 64)` `float32` features and validated `100 ms` `AnnotationRecord`s (`5:1` temporal ratio). |
| **Feature–Annotation Chunking** | [src/integration/starss23_chunking.py](../../src/integration/starss23_chunking.py) | `STARSS23Chunk`, `chunk_aligned_sample()` — model-agnostic slicing in annotation frames (`chunk_label_frames`, `stride_label_frames`, `pad_last`), slicing `5x` feature frames, rebasing chunk annotation frames to `0`, and preserving original `AlignedSTARSS23Sample` immutability. |
| **Feature Visualization Notebook** | [notebooks/phase_3/foa_feature_visualization.ipynb](../../notebooks/phase_3/foa_feature_visualization.ipynb) | Visualizes 4-channel FOA waveforms `(W, Y, Z, X)`, 4-channel log-Mel spectrograms, spatial intensity vectors `(iv_Y, iv_Z, iv_X)`, time-major `(T_feat, 7, 64)` alignment on `dev-test-sony/fold4_room23_mix001`, and the separate `48 kHz` mono CLAP input derivative. |

For dataset-wide validation (`168/168` pairs, `0` processing failures, and `fold4_room16_mix005` boundary handling), see [starss23_validation.md](starss23_validation.md). For CLAP zero-shot evaluation (`76.67%` Top-1, `96.67%` Top-5, `R@1=76.67%`, `R@3=93.33%`, `R@5=96.67%`), see [clap_pilot_evaluation_report.md](../phase_2/clap_pilot_evaluation_report.md).

---

## 2. Phase 3 SELD Interface, DataLoader & Evaluation Status

- **Interface & Evaluation Plan:** Documented in [seld_interface_and_evaluation_plan.md](seld_interface_and_evaluation_plan.md) (`(B, 7, T_feat, 64)` input, `(B, T_label, 3, 3, 13)` Multi-ACCDOA target, `5.0 s` chunks, room-disjoint train/val/test split policy, and DCASE 2023 SELD metrics).
- **Implemented in `src/seld/`:** Multi-ACCDOA target generation/decoding (`targets.py`), room-disjoint split policy (`splits.py`), feature normalization (`utils.py`), chunk stitching & DCASE SELD evaluation (`evaluation.py`), and PyTorch `STARSS23ChunkDataset` (`dataset.py`).
- **Remaining:** CRNN, Transformer, and Conformer model training (`models/`, `losses.py`) and final CLAP–SELD fusion.
