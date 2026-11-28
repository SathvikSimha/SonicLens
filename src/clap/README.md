# SonicLens — CLAP Module

> **Status:** Research in progress (Phase 1)

## Responsibility

This module integrates Contrastive Language-Audio Pretraining (CLAP) for semantic audio classification:

- **Audio encoding** — Convert audio features into embeddings using the CLAP audio encoder.
- **Text encoding** — Convert disaster-related text descriptions into embeddings using the CLAP text encoder.
- **Similarity matching** — Compute cosine similarity between audio and text embeddings to classify sounds.
- **Prompt management** — Maintain and curate text descriptions for disaster-related sound categories.

## Planned Interface

```
clap/
├── __init__.py
├── model.py           # CLAP model loading and inference
├── encoder.py         # Audio and text encoding wrappers
├── prompts.py         # Disaster-related text prompt definitions
└── utils.py           # Shared utilities
```

> **Note:** The file listing above is a planned structure. Only `__init__.py` and this README exist at this stage.

## Dependencies (Expected)

- `laion-clap` or `transformers` — CLAP model and pretrained checkpoints
- `torch` — model inference
- `numpy` — numerical operations

## Owner

Member 2 — CLAP Research
