# SonicLens — SELD Module

> **Status:** Proposed (not yet started)

## Responsibility

This module will integrate Sound Event Localization and Detection (SELD) for spatial audio analysis:

- **Sound event detection (SED)** — Identify what sound events are occurring and when.
- **Direction of arrival (DOA) estimation** — Estimate the spatial origin (azimuth, elevation) of detected sounds.
- **Multi-channel processing** — Handle spatial audio formats (e.g., Ambisonics, microphone arrays).

## Planned Interface

```
seld/
├── __init__.py
├── model.py           # SELD model loading and inference
├── detection.py       # Sound event detection
├── localisation.py    # Spatial localisation / DOA estimation
└── utils.py           # Shared utilities
```

> **Note:** The file listing above is a planned structure. Only `__init__.py` and this README exist at this stage. SELD research has not yet begun.

## Dependencies (Expected)

- To be determined during research phase.

## Owner

TBD
