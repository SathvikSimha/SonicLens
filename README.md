# SonicLens

**AI-Powered Spatial Audio Intelligence for Disaster Response**

SonicLens is a system designed to analyse environmental and disaster-related audio in real time. It combines audio signal processing, semantic audio-text matching, and spatial sound event detection to support disaster-response teams in identifying and localising critical sounds.

---

## Core Components

| Component | Description |
|---|---|
| **Audio Processing** | Audio loading, resampling, segmentation, STFT, and log-Mel spectrogram extraction |
| **CLAP** | Contrastive Language-Audio Pretraining — semantic matching between audio and natural-language disaster descriptions |
| **SELD** | Sound Event Localization and Detection — detecting *what* sounds occur and *where* they originate |
| **Integration** | Unified pipeline combining all components for end-to-end disaster-response analysis |

## Target Sound Categories

SonicLens is designed to identify sounds associated with disaster scenarios, including but not limited to:

- People shouting or calling for help
- Emergency sirens
- Buildings collapsing and debris falling
- Floodwater and rushing water
- Explosions
- Landslides and storms
- Rescue operations (machinery, communication)

> **Note:** These are illustrative examples. The final classification taxonomy will be defined during later project phases.

---

## Project Structure

```
SonicLens/
│
├── README.md                 ← You are here
├── .gitignore                ← Python + ML ignore rules
│
├── docs/                     ← Project documentation
│   ├── project_overview.md   ← Disaster-response use case and goals
│   ├── system_architecture.md← Preliminary system architecture
│   ├── phase_1/              ← Phase 1 research deliverables
│   │   ├── clap_research.md
│   │   ├── audio_processing_research.md
│   │   └── initial_audio_specification.md
│   └── diagrams/             ← Architecture and flow diagrams
│
├── src/                      ← Source code (Python packages)
│   ├── audio_processing/     ← Audio I/O, transforms, segmentation
│   ├── clap/                 ← CLAP model integration
│   ├── seld/                 ← SELD model integration
│   └── integration/          ← Unified pipeline
│
├── data/                     ← Data directories (empty placeholders)
│   ├── raw/                  ← Unprocessed audio files
│   ├── interim/              ← Intermediate processing artifacts
│   └── processed/            ← Final features and spectrograms
│
├── experiments/              ← Notebooks, experiment configs, trial logs
├── scripts/                  ← Utility and automation scripts
└── outputs/                  ← Model outputs and evaluation results
```

---

## Current Phase

**Phase 1 — Research and Architecture Design**

- Research digital audio fundamentals and preprocessing techniques.
- Research CLAP architecture, contrastive learning, and pretrained checkpoints.
- Define audio input specifications for CLAP and SELD.
- Design the preliminary system architecture.
- Prepare demonstration preprocessing code.

---

## Team

| Member | Responsibility |
|---|---|
| Member 1 | Audio Processing and System Architecture |
| Member 2 | CLAP Research |

---

## Getting Started

This project is in the research and design phase. Source code modules under `src/` contain README files describing their intended responsibilities. See `docs/` for research notes and architecture documentation.

---

## License

TBD
