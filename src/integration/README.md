# SonicLens — Integration Module

> **Status:** Phase 3 — STARSS23 Alignment, Chunking & SELD DataLoader Pipeline Implemented (`starss23_alignment.py`, `starss23_chunking.py`, `seld_pipeline.py`); SELD Neural Network, Loss Function & Training Pending (Phase 3); CLAP–SELD Fusion, API & UI Planned (Phase 4)

## Responsibility

This module provides STARSS23 data-alignment, chunking, and DataLoader orchestration today and will combine Audio Processing, CLAP, and SELD into a unified disaster-response pipeline in Phase 4:

- **STARSS23 alignment (`starss23_alignment.py`)** — Matches nested `foa_dev` / `metadata_dev` pairs, transposes `(7, 64, T_feat)` FOA features to time-major `(T_feat, 7, 64)`, enforces the 5:1 temporal ratio (20 ms feature hop vs. 100 ms annotation frame), and filters out-of-range annotation frames with structured warnings.
  - *Dataset-wide validation (`scripts/validate_starss23_alignment.py`):* `168/168` recordings processed with `0` runtime failures; `16` out-of-range annotation records dropped across `9` recordings (including `dev-test-tau/fold4_room16_mix005`), with original dataset files preserved.
- **Model-agnostic chunking (`starss23_chunking.py`)** — `STARSS23Chunk` and `chunk_aligned_sample()` slice `AlignedSTARSS23Sample`s in annotation frames (`chunk_label_frames`, `stride_label_frames`, `pad_last`), slicing `5x` feature frames and rebasing chunk annotations to `0` without mutating the original sample.
- **End-to-end SELD DataLoader pipeline (`seld_pipeline.py`)** — `build_seld_dataloaders(SELDDataPipelineConfig)` runs: (1) `discover_starss23_pairs()`, (2) `align_starss23_sample()`, (3) room-disjoint splits (`outputs/starss23_splits.json`, validated by `validate_split_manifest()`), (4) train-only `FeatureStandardizer` fitting (`outputs/seld_feature_stats.npz` with SHA-256 split-provenance fingerprint), (5) 5-second chunking (`50` label frames; train stride `25` = `2.5 s`, val/test stride `50` = `5.0 s`), and (6) `STARSS23ChunkDataset.from_chunks()` + `create_seld_dataloader()`, returning `(B, 7, 250, 64)` `float32` features (zero-padded tails kept at `0.0`), `(B, 50, 3, 3, 13)` `float32` targets, and `(B, 50)` `bool` frame masks.
  - *Actual dataset validation (`scripts/validate_seld_dataloader.py`):* Passed across `168` matched recordings (`train=73`, `val=17`, `test=78`, zero room overlap).
- **Pending SELD Model, Benchmarking & Phase 4 orchestration** — SELD neural networks/loss/training loop and actual SELD model evaluation runs/benchmarking (evaluation helpers in `src/seld/evaluation.py` are implemented, but benchmarking awaits trained models) remain pending in Phase 3; end-to-end inference orchestration and CLAP–SELD fusion belong to Phase 4.

## Current & Planned Interface

```text
src/integration/
├── __init__.py              ← Public alignment, chunking & SELD pipeline exports
├── README.md                ← Module documentation (this file)
├── starss23_alignment.py    ← Implemented: STARSS23 FOA + annotation alignment adapter
├── starss23_chunking.py     ← Implemented: Model-agnostic feature & annotation chunking
├── seld_pipeline.py         ← Implemented: End-to-end STARSS23 SELD DataLoader pipeline
├── pipeline.py              ← Planned (Phase 4): End-to-end inference pipeline
├── fusion.py                ← Planned (Phase 4): CLAP + SELD result fusion
└── alerts.py                ← Planned (Phase 4): Alert generation and formatting
```

See [docs/phase_3/foa_features_and_chunking.md](../../docs/phase_3/foa_features_and_chunking.md) for tensor dimensions and synchronization details.

## Dependencies (Expected)

- `src.audio_processing` — Audio preprocessing
- `src.clap` — Semantic classification
- `src.seld` — Spatial localisation

## Owner

TBD
