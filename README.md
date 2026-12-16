# SonicLens — AI-Powered Spatial Audio Intelligence for Disaster Response

SonicLens is an AI-powered spatial audio intelligence system designed to analyse environmental and disaster-related audio. It combines digital audio signal processing, zero-shot audio-text semantic matching (**CLAP**), and spatial sound event localization and detection (**SELD**) to help disaster-response teams identify critical acoustic events and their spatial origins.

> **Scope Note:** This README distinguishes between **completed Phase 1–3 components** and **planned Phase 3–5 work**. Phase 3 SELD data/target/evaluation infrastructure is implemented; CRNN/Transformer/Conformer training and Phase 4/5 CLAP–SELD fusion are still planned.

---

## Core Components

| Component | Location | Current Role & Status |
|---|---|---|
| **Audio Processing** | `src/audio_processing/` | **Implemented (Phase 2 & 3):** Channels-first `(channels, samples)` loading, per-channel resampling, overlapping segmentation, STFT/log-Mel extraction, separate CLAP mono derivatives, and DCASE 2023-compatible STARSS23 FOA feature extraction `(7, 64, T_feat)`. |
| **CLAP** *(Contrastive Language-Audio Pretraining)* | `src/clap/` | **Implemented (Phase 3 Baseline):** Lazy-loaded LAION-CLAP wrapper (`630k-audioset-best.pt`, `HTSAT-tiny`, `enable_fusion=False`), 48 kHz mono encoding, curated prompts across 6 disaster categories, cosine-similarity ranking, and pilot evaluation. |
| **SELD** *(Sound Event Localization and Detection)* | `src/seld/` | **Data, CRNN Model, Loss & Evaluation Implemented (Phase 3); Training Runs Pending:** STARSS23 CSV parser, baseline YAML config (`seld_baseline_config.yaml`), Multi-ACCDOA target generation (`targets.py`), room-disjoint splits (`splits.py`), `FeatureStandardizer` (`utils.py`, fitted on 73 train recordings), PyTorch `STARSS23ChunkDataset`/`DataLoader` (`dataset.py`), `SELDNetCRNN` (`models/crnn.py`), `ADPITLoss` (`losses.py`), and DCASE SELD metrics (`evaluation.py`). Full training loop and test evaluation runs are pending. |
| **Integration & Application Layer** | `src/integration/` | **Alignment, Chunking & SELD DataLoader Pipeline Implemented (Phase 3); Fusion/API/UI Planned (Phase 4):** `starss23_alignment.py` aligns `(T_feat, 7, 64)` FOA features with 100 ms annotations (`5:1` ratio), `starss23_chunking.py` slices 5 s chunks, and `seld_pipeline.py` (`build_seld_dataloaders()`) wires room-disjoint splits, train-only normalization, and `STARSS23ChunkDataset` DataLoaders. CLAP–SELD fusion, backend API, and frontend UI are planned for Phase 4. |

---

## Target Disaster Sound Categories (CLAP)

1. **Human Distress** — shouting, screaming, calling for help, crying
2. **Emergency Signals** — emergency sirens, warning alarms
3. **Explosions and Impacts** — blasts, structural collapse, shattering, falling debris
4. **Water-related Events** — rushing floodwater, surging water, splashes
5. **Weather Events** — thunder, thunderstorms, severe wind, heavy rain
6. **Rescue and Machinery** — power tools, saws, drills, aircraft/helicopters, engines

---

## Five-Phase Project Roadmap & Current Progress

1. **Phase 1: Research and Project Setup — Completed**
   - Literature review, system architecture, audio specification, initial disaster descriptions, SELD research (`docs/phase_1/`), and Phase 1 demo (`src/audio_processing/preprocessing_demo.py`).
2. **Phase 2: Dataset Preparation and Preprocessing — Core Audio & CLAP Data Completed**
   - Audio preprocessing pipeline (`src/audio_processing/`), FSD50K metadata selection, 60-clip pilot manifest & extraction helper, 30 structured text descriptions, and audio-label-description associations (`docs/phase_2/`).
   - STARSS23 baseline configuration and annotation parser (`src/seld/dataset_loader.py`).
3. **Phase 3: Individual Model Development — In Progress**
   - **Completed (Verified):**
     - **CLAP (Member 2):** Real LAION-CLAP integration (`630k-audioset-best.pt`), deterministic 10 s center cropping (`src/clap/encoder.py`), single-clip & 60-clip deterministic pilot evaluation (`76.67%` Top-1, `96.67%` Top-5, `Recall@1 = 76.67%`, `Recall@3 = 93.33%`, `Recall@5 = 96.67%` on `cuda:0`; historical `rand_trunc` baseline `75.00%` Top-1 preserved in report), and 10× embedding reproducibility verification (`251963.wav`).
     - **Audio & STARSS23 Prep (Member 1):** STARSS23 dataset validation (`168/168` pairs), FOA `(7, 64, T_feat)` feature extraction, `(T_feat, 7, 64)` feature–annotation alignment (`5:1` ratio), dataset-wide alignment validation across all 168 recordings, model-agnostic chunking (`starss23_chunking.py`), end-to-end SELD DataLoader integration (`seld_pipeline.py` + `scripts/validate_seld_dataloader.py` verified across `168` recordings: `train=73`, `val=17`, `test=78`, `0` room overlap), and feature visualization notebook (`notebooks/phase_3/foa_feature_visualization.ipynb`).
     - **SELD Data Interface, CRNN & Loss (`src/seld/`):** Dense Multi-ACCDOA target generation (`(B, 50, 3, 3, 13)`), room-disjoint train/val/test split policy, `FeatureStandardizer` (fitted on `73` train recordings via `scripts/fit_seld_feature_stats.py`), PyTorch `STARSS23ChunkDataset` (`(B, 7, 250, 64)`), `SELDNetCRNN` (`models/crnn.py`), `ADPITLoss` (`losses.py`), and DCASE SELD evaluation helpers (`ER_20`, `F_20`, `LE_CD`, `LR_CD`, `SELD_score`).
   - **Pending / Not Yet Implemented (Phase 3):** SELD training loop (`scripts/train_seld.py`), Transformer/Conformer experiments, Member 4's actual SELD evaluation runs and experiment benchmarking, and complete Phase 3 sign-off.
4. **Phase 4: Model Integration and Application Development — Planned**
   - CLAP–SELD fusion, backend API, and user interface.
5. **Phase 5: Testing, Evaluation and Final Delivery — Planned**
   - End-to-end system testing, benchmarking, and final delivery.

---

## Dataset Information

### FSD50K (CLAP Zero-Shot Pilot)
- **Metadata & Splits (`outputs/fsd50k_selection/`):** `dev_candidates.csv` (`8,055` clips, `train`/`val` preserved) and `eval_candidates.csv` (`3,114` clips), `0` overlap.
- **60-Clip Pilot (`pilot_manifest.csv`, `pilot_reproducibility_manifest.csv`, `data/raw/fsd50k_pilot/`):** `60` unique `train` clips (`10` per category, `seed=42`, mono 44.1 kHz WAV) under `CC0 1.0` (`28`), `CC BY 3.0` (`27`), and `CC BY-NC 3.0` (`5`) licences (`ATTRIBUTION.md`). `pilot_reproducibility_manifest.csv` is the minimal 2-column (`clip_id,primary_candidate_category`) Git-trackable manifest.
- **Structured Prompts & Associations:** `clap_text_descriptions.csv` / `.json` (`30` descriptions) and `pilot_audio_label_description.csv` / `.json` (`60` clip associations).
- **Limitations:** FSD50K provides **weak clip-level general-purpose labels**, not disaster-specific ground truth. **Water-related Events** and **Rescue and Machinery** rely on approximate proxy labels, and several pilot clips are domestic/Foley sounds (e.g., pouring wine, washing machine, door slam). The 60-clip pilot is **not** representative of the full dataset or real-world disaster audio.

### STARSS23 (SELD Spatial Audio)
- **Dataset (`data/raw/starss23/`):** `168` matched 4-channel First-Order Ambisonics (FOA) WAV + 6-column CSV pairs across `dev-train-sony` (`40`), `dev-train-tau` (`50`), `dev-test-sony` (`30`), and `dev-test-tau` (`48`), all `24,000 Hz`, `PCM_16`.
- **Temporal Alignment:** FOA features use a `20 ms` hop (`480` samples); STARSS23 annotations use `100 ms` frames (`5:1` ratio).
- **Dataset-Wide Alignment & DataLoader Validation (`outputs/starss23_validation/`, `scripts/validate_seld_dataloader.py`):** All `168/168` pairs aligned with `0` runtime failures (`16` out-of-range boundary/EOF rows dropped across `9` recordings, including `fold4_room16_mix005` frames `502–505`). End-to-end DataLoader validation passed on all `168` matched recordings (`train=73`, `val=17`, `test=78`, room-disjoint `0` overlap), yielding `(B, 7, 250, 64)` `float32` features (with `0.0` padded tails), `(B, 50, 3, 3, 13)` `float32` targets, and `(B, 50)` `bool` frame masks.

---

## Repository Structure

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
│   ├── phase_1/                             # Phase 1 research & specifications
│   ├── phase_2/                             # Pipeline, dataset, CLAP docs & pilot report
│   └── phase_3/
│       ├── foa_features_and_chunking.md     # Phase 3 FOA extraction, chunking & visualization
│       ├── seld_interface_and_evaluation_plan.md # SELD tensor shapes, DataLoader schema & eval plan
│       └── starss23_validation.md           # STARSS23 validation & upstream anomaly notes
│
├── notebooks/
│   └── phase_3/
│       └── foa_feature_visualization.ipynb  # FOA, IV, (T_feat, 7, 64) & CLAP mono plots
│
├── src/
│   ├── audio_processing/                    # loader, transforms, segmentation, pipeline, foa_features
│   ├── clap/                                # model, encoder, inference, prompts, utils
│   ├── seld/                                # dataset_loader, targets, splits, utils, evaluation, dataset, losses, models/ & config
│   └── integration/                         # starss23_alignment.py, starss23_chunking.py & seld_pipeline.py
│
├── scripts/                                 # FSD50K selection, pilot prep, CLAP CLIs & STARSS23 validators
├── tests/                                   # Unit & integration tests (91 tests total)
├── data/                                    # metadata/fsd50k, raw/fsd50k_pilot, raw/starss23
├── models/                                  # Local model checkpoints (gitignored)
├── outputs/
│   ├── fsd50k_selection/                    # FSD50K manifests, descriptions & attribution
│   ├── starss23_validation/                 # STARSS23 validation & alignment reports
│   └── clap_pilot/                          # Local CLAP pilot evaluation outputs (gitignored)
└── experiments/.gitkeep
```

---

## Setup, Execution & Testing (Windows PowerShell)

Tested on **Windows 11** with **Python 3.10.11**:
- **`.venv`**: Core audio processing (`requirements.txt`: `numpy>=1.26.0`, `librosa>=0.10.2`, `soundfile>=0.12.1`, `matplotlib>=3.8.0`).
- **`.venv-clap`**: Isolated inference & alignment environment (`PyTorch 2.14.1+cu130`, `laion_clap 1.1.7`, `numpy 1.26.4`, `librosa 0.11.0`, `PyYAML`, CUDA on NVIDIA GeForce RTX 3050 Laptop GPU with CPU fallback).

### Run Complete Test Suite (`.venv-clap`)

```powershell
.\.venv-clap\Scripts\python.exe -m unittest discover -s tests -v
```

### Run Core Audio Processing & Dataset Tests (`.venv`)

```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_audio_processing_pipeline.py tests/test_foa_features.py tests/test_member_2_phase_2_dataset.py tests/test_starss23_validation.py -v
```

### Run Single-Clip CLAP Inference (`.venv-clap`)

```powershell
.\.venv-clap\Scripts\python.exe scripts/run_clap_single_clip.py --clip-id 364481
```

### Run STARSS23 Alignment & SELD DataLoader Validation (`.venv-clap`)

```powershell
# Validates 5:1 temporal alignment and boundary filtering across all 168 STARSS23 pairs
.\.venv-clap\Scripts\python.exe scripts/validate_starss23_alignment.py

# Validates end-to-end discovery, room-disjoint splits, train-only normalization, and DataLoader batch shapes
.\.venv-clap\Scripts\python.exe .\scripts\validate_seld_dataloader.py
```

---

## Detailed Documentation

- [Project Overview](docs/project_overview.md) | [System Architecture](docs/system_architecture.md)
- **Phase 2:** [Audio Processing Pipeline](docs/phase_2/audio_processing_pipeline.md) | [Member 1 Completion](docs/phase_2/member_1_phase_2_completion.md) | [CLAP Dataset Preparation](docs/phase_2/clap_dataset_preparation.md) | [Member 2 Completion](docs/phase_2/member_2_phase_2_completion.md) | [FSD50K Pilot Extraction](docs/phase_2/fsd50k_pilot_extraction.md) | [Pilot Reproducibility Manifest](docs/phase_2/pilot_reproducibility_manifest.md)
- **Phase 3:** [CLAP Implementation](docs/phase_2/clap_implementation.md) | [CLAP Pilot Evaluation Report](docs/phase_2/clap_pilot_evaluation_report.md) | [FOA Features & Chunking](docs/phase_3/foa_features_and_chunking.md) | [SELD Interface & Evaluation Plan](docs/phase_3/seld_interface_and_evaluation_plan.md) | [STARSS23 Validation](docs/phase_3/starss23_validation.md)

---

## Team Responsibilities

| Member | Scope |
|---|---|
| **Member 1** | STARSS23 dataset validation, FOA preprocessing, alignment, chunking, SELD DataLoader integration, and feature visualization |
| **Member 2** | CLAP implementation, prompt taxonomy, and independent baseline evaluation |
| **Member 3** | SELD data interface (`targets.py`, `splits.py`, `utils.py`, `dataset.py` implemented); CRNN/Transformer/Conformer architectures, loss function, and training loop remain pending |
| **Member 4** | **Phase 3:** SELD evaluation & experiment management/benchmarking (evaluation helpers implemented; model evaluation runs & benchmarking pending); **Phase 4:** CLAP–SELD fusion, backend API, and frontend UI |

---

## Known Limitations & Future Work

- **CLAP limitations:** Zero-shot cosine similarity scores are **not** calibrated probabilities, `argmax` forces a category even on weak matches, `630k-audioset-best.pt` (`enable_fusion=False`) deterministically center-crops inputs longer than `10 s` to `10 s` in `CLAPEncoder._prepare_audio()`, and CLAP provides no event timestamps or spatial DOA.
- **SELD & Fusion:** SELD model architectures (`CRNN`, `Transformer`, `Conformer`), masked Multi-ACCDOA/ADPIT loss, training loops, actual SELD model benchmarking (Phase 3), and CLAP–SELD fusion (Phase 4) remain pending.

## License

- **Code:** [Apache License 2.0](LICENSE) | **FSD50K Data:** CC BY 4.0 compilation (`outputs/fsd50k_selection/ATTRIBUTION.md`).
