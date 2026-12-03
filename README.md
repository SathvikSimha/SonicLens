# SonicLens — AI-Powered Spatial Audio Intelligence for Disaster Response

SonicLens is an AI-powered spatial audio intelligence system designed to analyse environmental and disaster-related audio. It combines digital audio signal processing, semantic audio-text matching (**CLAP**), and spatial sound event localization and detection (**SELD**) to help disaster-response teams identify critical acoustic events and their spatial origins.

> **Scope Note:** This README distinguishes between the **intended end-to-end system** and **currently implemented Phase 1 / Phase 2 functionality**. Components in Phases 3–5 and unstarted Phase 2 member tasks are not yet complete.

---

## Core Components

| Component | Location | Role in SonicLens |
|---|---|---|
| **Audio Processing** | `src/audio_processing/` | Loads mono/multichannel audio in channels-first `(channels, samples)` format, resamples per channel, segments with overlap, extracts STFT and log-Mel spectrograms, and creates separate mono derivatives for CLAP while preserving multichannel audio for SELD. |
| **CLAP** *(Contrastive Language-Audio Pretraining)* | `src/clap/` | Matches mono audio segments against natural-language disaster descriptions via shared audio-text embeddings and cosine similarity. |
| **SELD** *(Sound Event Localization and Detection)* | `src/seld/` | Planned component to detect sound event classes, temporal onset/offset timestamps, and spatial direction of arrival (DOA) from multichannel spatial audio. |
| **Integration & Application Layer** | `src/integration/` | Planned pipeline and application layer (API/UI) combining CLAP semantic matching with SELD spatial localisation for disaster-response situational awareness. |

---

## Target Sound Categories

SonicLens targets six disaster-response sound categories:

1. **Human Distress** — shouting, screaming, calling for help, crying
2. **Emergency Signals** — emergency sirens, warning alarms
3. **Explosions and Impacts** — blasts, structural collapse, shattering, falling debris
4. **Water-related Events** — rushing floodwater, surging water, splashes
5. **Weather Events** — thunder, thunderstorms, severe wind, heavy rain
6. **Rescue and Machinery** — power tools, saws, drills, aircraft/helicopters, engines

---

## Five-Phase Project Roadmap

1. **Phase 1: Research and Project Setup** — Literature review, architecture design, audio input specification, and demonstration preprocessing code.
2. **Phase 2: Dataset Preparation and Preprocessing** — Reusable audio preprocessing pipeline, dataset metadata selection, category mapping, text descriptions, audio-label-description associations, and SELD/application dataset setup.
3. **Phase 3: Individual Model Development** — Standalone CLAP inference/evaluation and SELD model development/evaluation.
4. **Phase 4: Model Integration and Application Development** — Combining CLAP and SELD outputs into a unified pipeline, backend API, and user interface.
5. **Phase 5: Testing, Evaluation and Final Delivery** — End-to-end system testing, benchmarking, and final project delivery.

---

## Current Project Status

- **Phase 1 (Research and Project Setup):** **Completed** (`docs/phase_1/` research documents and `src/audio_processing/preprocessing_demo.py`).
- **Phase 2 — Member 1 (Audio Processing Pipeline):** **Completed and committed** (`src/audio_processing/`, `tests/test_audio_processing_pipeline.py`, `docs/phase_2/audio_processing_pipeline.md`, `docs/phase_2/member_1_phase_2_completion.md`).
- **Phase 2 — Member 2 (CLAP Dataset Preparation):** **Completed and committed** (`scripts/select_fsd50k_metadata.py`, `scripts/create_pilot_manifest.py`, `scripts/prepare_pilot_extraction.py`, `scripts/prepare_clap_dataset.py`, `outputs/fsd50k_selection/`, `tests/test_member_2_phase_2_dataset.py`, `docs/phase_2/clap_dataset_preparation.md`, `docs/phase_2/member_2_phase_2_completion.md`).
- **Phase 2 — SELD & STARSS23 Preparation:** **Completed (Dataset Download Optional/Manual)** (`src/seld/config/seld_baseline_config.yaml`, `src/seld/dataset_loader.py`, `notebooks/starss23_dataset_exploration.ipynb`, `docs/phase_2/starss23_annotation_analysis.md`, `tests/test_seld_dataset.py`, `docs/phase_2/seld_dataset_preparation_completion.md`).
- **Phase 2 — Dataset Metadata, Backend & Frontend:** **Completed and verified** (`datasets/metadata.csv`, `scripts/generate_dataset_metadata.py`, `backend/`, `frontend/`, `docs/AUDIO_INPUT_SPECIFICATION.md`, `docs/API_RESPONSE_SPECIFICATION.md`, `docs/project_structure.md`, `docs/phase_2/app_and_metadata_completion.md`).

---

## Dataset Information

### CLAP Dataset Source: FSD50K

- **Metadata & Splits:** Derived from FSD50K (`data/metadata/fsd50k/`), keeping `dev` (`train`/`val`) and `eval` strictly separate (`8,055` dev candidate clips and `3,114` eval candidate clips, `0` overlap).
- **60-Clip Pilot Subset:** `outputs/fsd50k_selection/pilot_manifest.csv` selects 60 unique `train` clips (10 per category, `seed=42`) under `CC0 1.0` (28), `CC BY 3.0` (27), and `CC BY-NC 3.0` (5) licences (`ATTRIBUTION.md`). Audio files reside locally in `data/raw/fsd50k_pilot/`.
- **Structured Text Descriptions & Associations:**
  - `outputs/fsd50k_selection/clap_text_descriptions.csv` / `.json` — 30 structured descriptions (`DESC_001`–`DESC_030`: 26 disaster + 4 non-disaster ambient).
  - `outputs/fsd50k_selection/pilot_audio_label_description.csv` / `.json` — links each pilot `clip_id` to its `audio_path`, original FSD50K labels, `label_match_type` (`direct`/`proxy`/`mixed`), SonicLens category, `description_ids`, `text_descriptions`, and attribution.
- **Important Limitations:**
  - FSD50K labels are **weak clip-level annotations** without event timestamps or spatial direction.
  - Several mappings are **approximate acoustic proxies** rather than confirmed disaster recordings. Specifically, **Water-related Events** and **Rescue and Machinery** have limited direct FSD50K coverage and rely on approximate proxy labels.
  - The 60-clip pilot is a small `train`-only development subset, **not** a complete or balanced training dataset.

### SELD Dataset Source: STARSS23

- **STARSS23** (*Sony-TAu Realistic Spatial Soundscapes 2023*, Zenodo Record `7880637`) is the spatial audio dataset for SELD (`docs/phase_1/seld_research.md`, `docs/phase_2/starss23_annotation_analysis.md`).
- **Setup:** Download `foa_dev.zip`, `mic_dev.zip`, and `metadata_dev.zip` manually from `https://zenodo.org/records/7880637` and extract them into `datasets/starss23/` (see `datasets/starss23/README.md`).
- **Unified Metadata:** `datasets/metadata.csv` (generated by `scripts/generate_dataset_metadata.py`) tracks FSD50K pilot, STARSS23, and disaster-audio references without duplicating audio files.

---

## Project Structure

```text
SonicLens/
├── README.md
├── LICENSE                                  # Apache License 2.0
├── .gitignore
├── requirements.txt                         # Core Python audio dependencies
│
├── docs/
│   ├── project_overview.md
│   ├── system_architecture.md
│   ├── diagrams/.gitkeep
│   ├── phase_1/
│   │   ├── audio_processing_research.md
│   │   ├── clap_research.md
│   │   ├── initial_audio_specification.md
│   │   ├── initial_disaster_audio_descriptions.md
│   │   └── seld_research.md
│   └── phase_2/
│       ├── audio_processing_pipeline.md
│       ├── clap_dataset_preparation.md
│       ├── fsd50k_pilot_extraction.md
│       ├── member_1_phase_2_completion.md
│       └── member_2_phase_2_completion.md
│
├── src/
│   ├── audio_processing/
│   │   ├── __init__.py
│   │   ├── README.md
│   │   ├── preprocessing_demo.py            # Phase 1 demonstration script
│   │   ├── loader.py                        # Channels-first audio loading & metadata
│   │   ├── transforms.py                    # Resampling, mono derivative, STFT, log-Mel
│   │   ├── segmentation.py                  # Overlapping segmentation & padding
│   │   ├── pipeline.py                      # Single-file, directory & manifest pipeline
│   │   └── utils.py
│   ├── clap/
│   │   ├── __init__.py
│   │   ├── README.md
│   │   └── prompts.py                       # Curated disaster & ambient text descriptions
│   ├── seld/
│   │   ├── __init__.py
│   │   └── README.md
│   └── integration/
│       ├── __init__.py
│       └── README.md
│
├── scripts/
│   ├── README.md
│   ├── fsd50k_label_mapping.json
│   ├── select_fsd50k_metadata.py
│   ├── create_pilot_manifest.py
│   ├── prepare_pilot_extraction.py
│   └── prepare_clap_dataset.py
│
├── tests/
│   ├── test_audio_processing_pipeline.py
│   └── test_member_2_phase_2_dataset.py
│
├── data/
│   ├── metadata/fsd50k/                     # FSD50K ground_truth CSVs, clip_info JSONs & docs
│   ├── raw/fsd50k_pilot/                    # Local 60-clip FSD50K pilot WAVs (gitignored)
│   ├── interim/.gitkeep
│   └── processed/.gitkeep
│
├── outputs/
│   └── fsd50k_selection/                    # Candidate manifests, descriptions & attribution
│
├── models/                                  # Local model checkpoints (gitignored)
└── experiments/.gitkeep
```

---

## Setup and Testing (Windows PowerShell)

Tested with **Python 3.10.11**.

### 1. Create Virtual Environment and Install Core Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` installs `numpy>=1.26.0`, `librosa>=0.10.2`, `soundfile>=0.12.1`, and `matplotlib>=3.8.0`.

### 2. Run Audio Processing Tests (Member 1)

```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_audio_processing_pipeline.py -v
```

### 3. Run CLAP Dataset Preparation Validation Tests (Member 2)

```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_member_2_phase_2_dataset.py -v
```

### 4. Run SELD Dataset & Configuration Tests

```powershell
python -m unittest tests/test_seld_dataset.py -v
```

### 5. Start the FastAPI Backend & Run API Tests (Member 4)

```powershell
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Run backend automated tests:

```powershell
python -m unittest backend/tests/test_api.py -v
```

### 6. Start the React Frontend (Member 4)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser while FastAPI is running on `http://localhost:8000`.

---

## Team Responsibilities

| Member | Assigned Scope |
|---|---|
| **Member 1** | Audio Processing & System Architecture (`src/audio_processing/`, preprocessing pipeline) |
| **Member 2** | CLAP & Dataset Preparation (FSD50K selection, category mapping, text descriptions, associations) |
| **Member 3** | SELD (STARSS23 spatial dataset preparation, sound event detection & DOA localisation) |
| **Member 4** | Integration & Application Development (CLAP+SELD fusion, backend API, frontend UI) |

---

## License

- **Project Code:** [Apache License 2.0](LICENSE)
- **FSD50K Dataset:** Dataset compilation licensed under CC BY 4.0; individual clips carry `CC0 1.0`, `CC BY 3.0`, or `CC BY-NC 3.0` as documented in `outputs/fsd50k_selection/ATTRIBUTION.md`.
