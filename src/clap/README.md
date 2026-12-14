# SonicLens — CLAP Module

> **Status:** Phase 3 — Real LAION-CLAP Backend Integrated & 60-Clip Pilot Baseline Evaluated (`.venv-clap`)
>
> **Important:** `import src.clap` does **not** require `laion_clap` or `torch` to be installed. Those dependencies are only imported lazily when real checkpoint inference is invoked.

---

## Responsibility

This module implements **Contrastive Language-Audio Pretraining (CLAP)** integration targeting `LAION-CLAP` for semantic disaster-audio classification in SonicLens:

- **Checkpoint & model management (`model.py`)** — `CLAPConfig`, `CHECKPOINT_REGISTRY`, and `CLAPModelWrapper` with lazy `laion_clap.CLAP_Module` loading and dependency injection for unit testing.
- **Audio & text encoding (`encoder.py`)** — `CLAPEncoder` enforcing **mono 48,000 Hz** audio validation and L2-normalized embedding generation.
- **Disaster prompt taxonomy (`prompts.py`)** — Structured candidate descriptions across the 6 SonicLens disaster categories (`Human Distress`, `Emergency Signals`, `Explosions and Impacts`, `Water-related Events`, `Weather Events`, `Rescue and Machinery`) plus optional `Non-Disaster Ambient` competing prompts.
- **Cosine-similarity inference & ranking (`inference.py`)** — `CLAPPredictor`, `CLAPInferenceResult`, category-level ranking (`max` or `mean` aggregation), and `evaluate_pilot_manifest(...)` with Top-1, Top-5, and configurable `Recall@K` (`R@1`, `R@3`, `R@5`).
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
- **Verified local checkpoint:** `models/clap/630k-audioset-best.pt` (`HTSAT-tiny`, `enable_fusion=False`, SHA-256: `8053C9775516AF2F4902E1E8281E356CC1BF7A85E8B761908170767B77C3F037`).
- **Environment & commands (`.venv-clap`):** `PyTorch 2.14.1+cu130`, `laion_clap 1.1.7`, `numpy 1.26.4`, `librosa 0.11.0`. Run single-clip inference via `.\.venv-clap\Scripts\python.exe scripts/run_clap_single_clip.py --clip-id 364481` or pilot evaluation via `.\.venv-clap\Scripts\python.exe scripts/run_clap_pilot_eval.py`.
- **Limitations:** Cosine similarity scores are **not** calibrated probabilities, CLAP is **not** a trained six-class classifier (weak similarities still yield an argmax category), `CLAPEncoder._prepare_audio()` applies a deterministic 10 s center crop for `enable_fusion=False` on clips `> 10 s` (bypassed when `enable_fusion=True`), CLAP does **not** output exact event timestamps or spatial direction of arrival (DOA), and FSD50K broad sound classes are general-purpose proxies rather than confirmed disaster events. See [docs/phase_2/clap_pilot_evaluation_report.md](../../docs/phase_2/clap_pilot_evaluation_report.md) for the 60-clip deterministic evaluation (`76.67%` Top-1, `96.67%` Top-5, `R@1=76.67%`, `R@3=93.33%`, `R@5=96.67%`).

---

## References

- **Phase 1 Research:** [docs/phase_1/clap_research.md](../../docs/phase_1/clap_research.md)
- **Phase 1 Prompts:** [docs/phase_1/initial_disaster_audio_descriptions.md](../../docs/phase_1/initial_disaster_audio_descriptions.md)
- **Phase 2 Implementation & Evaluation Plan:** [docs/phase_2/clap_implementation.md](../../docs/phase_2/clap_implementation.md)
- **Unit Tests:** [tests/test_clap_inference.py](../../tests/test_clap_inference.py)
