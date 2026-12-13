# SonicLens — Integration Module

> **Status:** Phase 3 — STARSS23 Feature–Annotation Alignment Adapter Implemented (`starss23_alignment.py`); CLAP–SELD Fusion Planned for Phase 4

## Responsibility

This module provides data-alignment adapters today and will combine Audio Processing, CLAP, and SELD into a unified disaster-response pipeline in Phase 4:

- **STARSS23 alignment (`starss23_alignment.py`)** — Matches nested `foa_dev` / `metadata_dev` pairs, transposes `(7, 64, T_feat)` FOA features to time-major `(T_feat, 7, 64)`, enforces the 5:1 temporal ratio (20 ms feature hop vs. 100 ms annotation frame), and filters out-of-range annotation frames with structured warnings. Does **not** generate dense Multi-ACCDOA training labels.
  - *Dataset-wide validation (`scripts/validate_starss23_alignment.py`):* `168/168` recordings processed with `0` runtime failures; `16` out-of-range annotation records dropped across `9` recordings (including `dev-test-tau/fold4_room16_mix005`), with original dataset files preserved.
- **Pipeline orchestration (Phase 4)** — Coordinate end-to-end flow from raw audio through preprocessing, CLAP classification, and SELD localisation.
- **Result fusion & alerts (Phase 4)** — Combine CLAP semantic matching with SELD spatial localisation data.

## Current & Planned Interface

```text
src/integration/
├── __init__.py              ← Public alignment exports
├── README.md                ← Module documentation (this file)
├── starss23_alignment.py    ← Implemented: STARSS23 FOA + annotation alignment adapter
├── pipeline.py              ← Planned (Phase 4): End-to-end processing pipeline
├── fusion.py                ← Planned (Phase 4): CLAP + SELD result fusion
└── alerts.py                ← Planned (Phase 4): Alert generation and formatting
```

## Dependencies (Expected)

- `src.audio_processing` — Audio preprocessing
- `src.clap` — Semantic classification
- `src.seld` — Spatial localisation

## Owner

TBD
