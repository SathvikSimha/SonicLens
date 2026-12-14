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
├── targets.py                     # Dense Multi-ACCDOA target generation & decoding
├── splits.py                      # Deterministic room-disjoint train/val/test split policy
├── utils.py                       # Per-channel/bin FeatureStandardizer
├── evaluation.py                  # Chunk stitching, DCASE CSV export & SELD metrics
├── dataset.py                     # PyTorch STARSS23ChunkDataset & DataLoader schema
└── config/
    ├── README.md                  # Mapping to DCASE parameter.py
    └── seld_baseline_config.yaml  # DCASE 2023 Task 3 / STARSS23 parameters
```

## DataLoader Sample Schema & Evaluation Phase

See [docs/phase_3/seld_interface_and_evaluation_plan.md](../../docs/phase_3/seld_interface_and_evaluation_plan.md) for the finalized `(B, 7, T_feat, 64)` input layout, `(B, T_label, 3, 3, 13)` Multi-ACCDOA target layout, `STARSS23ChunkDataset` sample schema, room-disjoint split policy, and DCASE 2023 SELD evaluation pipeline.

## Planned Phase 3 Model Additions

- `models/` — CRNN (baseline), Transformer, and Conformer SELD architectures
- `losses.py` — ADPIT Multi-ACCDOA loss
