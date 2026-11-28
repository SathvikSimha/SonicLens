# SonicLens — Integration Module

> **Status:** Proposed (not yet started)

## Responsibility

This module will combine the outputs of Audio Processing, CLAP, and SELD into a unified disaster-response pipeline:

- **Pipeline orchestration** — Coordinate the flow from raw audio through preprocessing, classification, and localisation.
- **Result fusion** — Combine CLAP semantic classifications with SELD spatial localisation data.
- **Alert generation** — Produce structured alerts containing: what was detected, where, when, and confidence level.
- **Output formatting** — Generate reports, logs, and spatial maps.

## Planned Interface

```
integration/
├── __init__.py
├── pipeline.py        # End-to-end processing pipeline
├── fusion.py          # CLAP + SELD result fusion
├── alerts.py          # Alert generation and formatting
└── utils.py           # Shared utilities
```

> **Note:** The file listing above is a planned structure. Only `__init__.py` and this README exist at this stage. Integration work depends on completion of the individual components.

## Dependencies (Expected)

- `src.audio_processing` — Audio preprocessing
- `src.clap` — Semantic classification
- `src.seld` — Spatial localisation

## Owner

TBD
