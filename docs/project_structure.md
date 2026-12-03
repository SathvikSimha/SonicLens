# SonicLens — Unified Project Structure

This document describes the unified Phase 2 repository layout, adapted to preserve all existing Member 1 and Member 2 work under `src/`, `scripts/`, `data/`, `outputs/`, and `tests/` while adding Member 3 (SELD/STARSS23) and Member 4 (datasets metadata, FastAPI backend, React frontend) deliverables.

```text
SonicLens/
├── README.md                                  # Project overview, setup, and run instructions
├── LICENSE                                    # Apache License 2.0
├── .gitignore                                 # Excludes venvs, uploads, raw datasets, node_modules, weights
├── requirements.txt                           # Core Python audio dependencies
│
├── backend/                                   # [Member 4] FastAPI audio upload & metadata API
│   ├── main.py                                # FastAPI app (health, upload, metadata endpoints + CORS)
│   ├── config.py                              # Configurable upload dir, size limits, allowed extensions
│   ├── audio_validator.py                     # Content-based audio validation & metadata extraction
│   ├── requirements.txt                       # Backend Python dependencies
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── audio.py                           # Pydantic response & metadata models
│   ├── tests/
│   │   ├── __init__.py
│   │   └── test_api.py                        # Automated FastAPI TestClient tests
│   └── uploads/                               # Gitignored local upload storage (.gitkeep)
│
├── frontend/                                  # [Member 4] React + Vite audio upload UI
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── main.jsx
│       ├── App.jsx                            # File picker, upload progress, metadata & error UI
│       └── App.css
│
├── datasets/                                  # [Member 3 & 4] Standardized dataset hub & metadata
│   ├── metadata.csv                           # Unified audio reference table (no duplicated WAVs)
│   ├── starss23/                              # STARSS23 FOA/MIC/metadata target directory (gitignored raw files)
│   │   └── README.md                          # Manual Zenodo download & extraction guide
│   └── disaster_audio/.gitkeep                # Placeholder for future disaster-domain recordings
│
├── notebooks/                                 # [Member 3] Exploration notebooks
│   └── starss23_dataset_exploration.ipynb     # STARSS23 directory, audio, and annotation explorer
│
├── src/                                       # Core Python ML & signal-processing packages
│   ├── audio_processing/                      # [Member 1] Reusable channels-first preprocessing pipeline
│   ├── clap/                                  # [Member 2] CLAP prompts, encoder, inference skeletons
│   ├── seld/                                  # [Member 3] SELD config & STARSS23 loader
│   │   ├── __init__.py
│   │   ├── README.md
│   │   ├── dataset_loader.py
│   │   └── config/
│   │       ├── README.md
│   │       └── seld_baseline_config.yaml
│   └── integration/                           # Planned Phase 4 CLAP + SELD fusion package
│
├── scripts/                                   # Dataset preparation & metadata utilities
│   ├── generate_dataset_metadata.py           # [Member 4] Generates datasets/metadata.csv
│   └── ...                                    # [Member 2] FSD50K metadata & pilot scripts
│
├── data/                                      # Local FSD50K metadata & interim/processed artifacts
├── outputs/                                   # Generated manifests, descriptions & summaries
├── tests/                                     # Core Python unit & integration tests
└── docs/                                      # Phase 1 & Phase 2 research, specs, and completion reports
```
