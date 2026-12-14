# SonicLens — Integration Module

> **Status:** Phase 3 — STARSS23 Alignment & Model-Agnostic Chunking Implemented (`starss23_alignment.py`, `starss23_chunking.py`); PyTorch SELD `Dataset`/DataLoaders, Multi-ACCDOA Targets & CLAP–SELD Fusion Pending

## Responsibility

This module provides data-alignment and chunking adapters today and will combine Audio Processing, CLAP, and SELD into a unified disaster-response pipeline in Phase 4:

- **STARSS23 alignment (`starss23_alignment.py`)** — Matches nested `foa_dev` / `metadata_dev` pairs, transposes `(7, 64, T_feat)` FOA features to time-major `(T_feat, 7, 64)`, enforces the 5:1 temporal ratio (20 ms feature hop vs. 100 ms annotation frame), and filters out-of-range annotation frames with structured warnings. Does **not** generate dense Multi-ACCDOA training labels.
  - *Dataset-wide validation (`scripts/validate_starss23_alignment.py`):* `168/168` recordings processed with `0` runtime failures; `16` out-of-range annotation records dropped across `9` recordings (including `dev-test-tau/fold4_room16_mix005`), with original dataset files preserved.
- **Model-agnostic chunking (`starss23_chunking.py`)** — `STARSS23Chunk` and `chunk_aligned_sample()` slice `AlignedSTARSS23Sample`s in annotation frames (`chunk_label_frames`, `stride_label_frames`, `pad_last`), slicing `5x` feature frames and rebasing chunk annotations to `0` without mutating the original sample or assuming a model layout or target format.
- **Pending SELD & Phase 4 orchestration** — PyTorch SELD `Dataset`/DataLoaders, Multi-ACCDOA target generation, end-to-end pipeline orchestration, and CLAP–SELD fusion remain pending.

## Current & Planned Interface

```text
src/integration/
├── __init__.py              ← Public alignment & chunking exports
├── README.md                ← Module documentation (this file)
├── starss23_alignment.py    ← Implemented: STARSS23 FOA + annotation alignment adapter
├── starss23_chunking.py     ← Implemented: Model-agnostic feature & annotation chunking
├── pipeline.py              ← Planned (Phase 4): End-to-end processing pipeline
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
