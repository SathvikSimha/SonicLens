# SonicLens Phase 2 — CLAP Dataset Preparation & Association Guide

> **Owner:** Member 2 — CLAP & Dataset Preparation
> **Phase:** Phase 2 (Dataset Preparation & Preprocessing only — no model training or Phase 3 inference)

---

## 1. Dataset Sources

- **Primary Source:** **FSD50K** (Freesound Dataset 50k; Fonseca et al., 2020), Zenodo Record `4060432`.
- **Local Metadata:** `data/metadata/fsd50k/`
  - `ground_truth/dev.csv` (40,966 clips: 36,796 `train`, 4,170 `val`)
  - `ground_truth/eval.csv` (10,231 clips)
  - `ground_truth/vocabulary.csv` (200 AudioSet-derived sound classes)
  - `clip_info/dev_clips_info_FSD50K.json`, `clip_info/eval_clips_info_FSD50K.json`
- **Local Pilot Audio:** `data/raw/fsd50k_pilot/` (60 WAV files, 44.1 kHz, 16-bit PCM mono, selectively extracted from `FSD50K.dev_audio` without downloading the `eval` audio).

---

## 2. Dataset Organization

All generated manifests and association files live in `outputs/fsd50k_selection/`:

| Artifact | Purpose |
|---|---|
| `dev_candidates.csv` | 8,055 candidate clips from `dev.csv` (preserves `train`/`val` in `official_split`) |
| `eval_candidates.csv` | 3,114 candidate clips from `eval.csv` (`official_split=eval`, strictly separated from `dev`, `0` overlap) |
| `pilot_manifest.csv` | 60 unique `train` clips (10 per SonicLens category, `seed=42`, CC0/CC-BY/CC-BY-NC only) |
| `clap_text_descriptions.csv` / `.json` | 30 structured text descriptions (`DESC_001`–`DESC_030`: 26 disaster + 4 non-disaster ambient) |
| `pilot_audio_label_description.csv` / `.json` | Complete 60-clip audio-label-description association table linking `clip_id`, `audio_path`, FSD50K labels, `label_match_type`, SonicLens category, `description_ids`, `text_descriptions`, and attribution |
| `ATTRIBUTION.md` | Full dataset-level (CC BY 4.0) and per-clip attribution record |
| `selection_summary.json` / `.md`, `pilot_summary.md` | Candidate counts, unmapped labels, and licence distributions |

---

## 3. Category Mapping Methodology (`scripts/fsd50k_label_mapping.json`)

34 of the 200 FSD50K vocabulary labels map into the six SonicLens categories; 166 labels (including broad/ambiguous labels such as `Water`, `Human_voice`, `Liquid`, `Speech`, `Vehicle`, `Fire`) are intentionally excluded.

### Direct Matches vs. Approximate Proxy Sounds

| SonicLens Category | Direct Matches | Approximate Acoustic Proxies | Coverage / Ambiguity Notes |
|---|---|---|---|
| **Human Distress** | `Screaming`, `Shout`, `Yell`, `Crying_and_sobbing` | `Gasp` | Smallest dev pool (600 clips); `Screaming`/`Shout` can also appear in non-emergency crowds or film foley. |
| **Emergency Signals** | `Siren`, `Alarm` | — | `Alarm` in FSD50K co-occurs with `Telephone` / clock / domestic buzzers. |
| **Explosions and Impacts** | `Explosion`, `Boom`, `Shatter` | `Crushing`, `Crack`, `Slam`, `Thump_and_thud` | True explosion clips are scarcer than domestic impact/foley clips (`Slam`, `Crack`). |
| **Water-related Events** | — | `Stream`, `Waves_and_surf`, `Ocean`, `Splash_and_splatter`, `Gurgling` | FSD50K has no dedicated "floodwater" class; all water labels are approximate proxies and `Gurgling` includes domestic pouring. |
| **Weather Events** | `Thunder`, `Thunderstorm`, `Wind`, `Rain` | `Raindrop` | FSD50K has no "landslide" class; `Rain` borders `Water-related Events`. |
| **Rescue and Machinery** | — | `Drill`, `Sawing`, `Hammer`, `Power_tool`, `Tools`, `Aircraft`, `Fixed-wing_aircraft_and_airplane`, `Engine`, `Engine_starting`, `Accelerating_and_revving_and_vroom` | General tool/engine proxies rather than dedicated rescue-equipment classes (e.g., `Engine` can include appliances). |

---

## 4. Text Descriptions & Audio-Label-Description Associations

- **`clap_text_descriptions.csv` / `.json`:** Each entry has `description_id`, `sonic_lens_category`, `description`, and `is_disaster` (`True` for the 6 disaster categories, `False` for competing `Non-Disaster Ambient` descriptions).
- **`pilot_audio_label_description.csv` / `.json`:** Associates every pilot clip (`clip_id`) with its relative `audio_path` (`data/raw/fsd50k_pilot/<clip_id>.wav`), `audio_exists`, `dataset_split`, `official_split`, `original_labels`, `matched_fsd50k_labels`, `label_match_type` (`direct` / `proxy` / `mixed`), `primary_candidate_category`, `candidate_categories`, `description_ids`, `text_descriptions`, `title`, `license`, and `uploader`.

---

## 5. Licensing & Attribution

- **Dataset-level:** FSD50K compilation is licensed under **CC BY 4.0** (cite Fonseca et al., 2020).
- **Pilot clips (60 total):**
  - `CC0 1.0`: 28 clips
  - `CC BY 3.0`: 27 clips (attribution required)
  - `CC BY-NC 3.0`: 5 clips (attribution + non-commercial restriction)
  - `Sampling+` and missing/unrecognised licences: excluded (`0` clips).

---

## 6. Loading & Validating Prepared Data

Generate / refresh the structured text-description and association files:

```powershell
E:\SonicLens\.venv\Scripts\python.exe scripts/prepare_clap_dataset.py
```

Run the Member 2 Phase 2 dataset validation tests:

```powershell
E:\SonicLens\.venv\Scripts\python.exe -m unittest tests/test_member_2_phase_2_dataset.py -v
```
