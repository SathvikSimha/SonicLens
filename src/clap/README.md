# SonicLens — CLAP Module

> **Status:** Phase 1 — Research Complete; **Implementation is Future Work**
>
> **Important:** No CLAP inference, checkpoint loading, or model integration is implemented in Phase 1. Only this documentation and `__init__.py` exist at this stage.

---

## Responsibility (Planned)

In future phases, this module will integrate **Contrastive Language-Audio Pretraining (CLAP)** — specifically targeting `LAION-CLAP` — for semantic disaster-audio classification:

- **Checkpoint & model management** — Load a selected pretrained CLAP checkpoint with matching architecture flags (e.g., `enable_fusion`, `amodel`).
- **Audio encoding** — Encode preprocessed **mono** audio segments (e.g., 48 kHz as expected by LAION-CLAP) into normalised audio embeddings.
- **Text encoding** — Encode curated disaster-related text descriptions into normalised text embeddings.
- **Similarity matching** — Compute cosine similarity between audio and text embeddings to rank candidate disaster sound descriptions.
- **Prompt management** — Maintain and version candidate disaster-response text prompts.

---

## Planned Interface (Not Yet Implemented)

```
clap/
├── __init__.py        ← Package marker (exists)
├── README.md          ← Module documentation (this file)
├── model.py           ← Planned: CLAP model loading and inference
├── encoder.py         ← Planned: Audio and text encoding wrappers
├── prompts.py         ← Planned: Disaster-related text prompt definitions
└── utils.py           ← Planned: Shared similarity and validation utilities
```

---

## Input & Compatibility Requirements (From Phase 1 Research)

- **Channel format:** LAION-CLAP expects **mono** audio. Because SonicLens also uses **SELD** (which requires multichannel spatial audio), this module must consume a **separate mono derivative** rather than irreversibly downmixing the original multichannel recording.
- **Sample rate:** The documented LAION-CLAP workflow uses **48,000 Hz (48 kHz)** audio. However, the selected checkpoint's exact input requirements (sample rate, duration limit, and `enable_fusion` setting) must be verified before preprocessing.
- **Limitations:** CLAP cosine similarity scores are not calibrated probabilities and do not provide event timestamps or spatial direction of arrival (DOA); SELD remains a separate required component.

---

## Expected Dependencies (Not Installed in Phase 1)

- `laion-clap` (see `docs/phase_1/clap_research.md` for dependency notes, including PyPI's `numpy < 2.0.0` constraint)
- `torch` (CPU or CUDA build)
- `numpy`, `librosa`, `soundfile`

---

## References & Owner

- **Research notes:** [docs/phase_1/clap_research.md](../../docs/phase_1/clap_research.md)
- **Illustrative prompts:** [docs/phase_1/initial_disaster_audio_descriptions.md](../../docs/phase_1/initial_disaster_audio_descriptions.md)
- **Owner:** Member 2 — CLAP Research
