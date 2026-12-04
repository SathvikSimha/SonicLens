# SonicLens — SELD Module

> **Status:** Phase 2 — Dataset Preparation, Configuration & Loader Ready (No model training yet)  
> **Owner:** Member 3 — SELD Research & Dataset Preparation

## Responsibility

This module prepares Sound Event Localization and Detection (SELD) data and configurations for SonicLens:

- **Dataset discovery & matching (`dataset_loader.py`):** Matches STARSS23 4-channel WAV files (`foa_dev/` or `mic_dev/`) with 100 ms CSV annotations (`metadata_dev/`), parses DOA labels, and derives onset/offset intervals.
- **Baseline configuration (`config/seld_baseline_config.yaml`):** Aligns SonicLens parameters with the DCASE 2023 Task 3 audio-only baseline (`sharathadavanne/seld-dcase2023`).
- **Format choice:** Uses **4-channel First-Order Ambisonics (FOA)** at **24 kHz** as the primary initial SELD format because it is hardware-independent and preserves the omnidirectional $W$ channel for CLAP mono extraction.

## Current Structure

```text
src/seld/
├── __init__.py
├── README.md
├── dataset_loader.py              # STARSS23 CSV parser, DOA converter & file matcher
└── config/
    ├── README.md                  # Mapping to DCASE parameter.py
    └── seld_baseline_config.yaml  # DCASE 2023 Task 3 / STARSS23 parameters
```

## Planned Phase 3 Additions

- `model.py` — SELDnet / Multi-ACCDOA model loading and inference
- `detection.py` — Frame-wise event thresholding and onset/offset extraction
- `localisation.py` — 3D Cartesian DOA to azimuth/elevation conversion
- `utils.py` — Feature normalization and DCASE metric wrappers
