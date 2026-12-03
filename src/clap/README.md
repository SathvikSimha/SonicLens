# SonicLens — CLAP Module

> **Status:** Phase 2 — Configurable CLAP Inference Module Implemented (Mock-Tested)
>
> **Important:** `import src.clap` does **not** require `laion_clap` or `torch` to be installed. Those dependencies are only imported lazily when real checkpoint inference is invoked.

---

## Responsibility

This module implements **Contrastive Language-Audio Pretraining (CLAP)** integration targeting `LAION-CLAP` for semantic disaster-audio classification in SonicLens:

- **Checkpoint & model management (`model.py`)** — `CLAPConfig`, `CHECKPOINT_REGISTRY`, and `CLAPModelWrapper` with lazy `laion_clap.CLAP_Module` loading and dependency injection for unit testing.
- **Audio & text encoding (`encoder.py`)** — `CLAPEncoder` enforcing **mono 48,000 Hz** audio validation and L2-normalized embedding generation.
- **Disaster prompt taxonomy (`prompts.py`)** — Structured candidate descriptions across the 6 SonicLens disaster categories (`Human Distress`, `Emergency Signals`, `Explosions and Impacts`, `Water-related Events`, `Weather Events`, `Rescue and Machinery`) plus optional `Non-Disaster Ambient` competing prompts.
- **Cosine-similarity inference & ranking (`inference.py`)** — `CLAPPredictor`, `CLAPInferenceResult`, category-level ranking (`max` or `mean` aggregation), and `evaluate_pilot_manifest(...)` for FSD50K pilot evaluation.
- **Shared validation & math (`utils.py`)** — `l2_normalize`, `cosine_similarity_matrix`, `validate_mono_audio`, and `load_mono_audio`.

---

## Module Structure

```
src/clap/
├── __init__.py        ← Public API exports (torch/laion_clap-free import)
├── README.md          ← Module documentation (this file)
├── prompts.py         ← Disaster-audio descriptions & category mappings
├── model.py           ← CLAPConfig, CHECKPOINT_REGISTRY, lazy CLAPModelWrapper
├── encoder.py         ← Mono 48 kHz audio & text encoding wrappers
├── inference.py       ← Cosine similarity, category ranking, pilot evaluation
└── utils.py           ← L2 normalization, similarity matrix, audio validation
```

---

## Input & Compatibility Requirements

- **Channel format:** **Mono** audio only. Multichannel inputs are rejected by `validate_mono_audio` so original multichannel recordings remain preserved for SELD.
- **Sample rate:** **48,000 Hz (48 kHz)**.
- **Recommended checkpoint:** `630k-audioset-fusion-best.pt` (`enable_fusion=True`), supporting variable-length audio clips and broad environmental/emergency sound coverage.
- **Limitations:** Cosine similarity scores are **not** calibrated probabilities, CLAP does **not** output exact event timestamps or spatial direction of arrival (DOA), and FSD50K broad sound classes are coarse proxies rather than confirmed disaster events.

---

## References

- **Phase 1 Research:** [docs/phase_1/clap_research.md](../../docs/phase_1/clap_research.md)
- **Phase 1 Prompts:** [docs/phase_1/initial_disaster_audio_descriptions.md](../../docs/phase_1/initial_disaster_audio_descriptions.md)
- **Phase 2 Implementation & Evaluation Plan:** [docs/phase_2/clap_implementation.md](../../docs/phase_2/clap_implementation.md)
- **Unit Tests:** [tests/test_clap_inference.py](../../tests/test_clap_inference.py)
