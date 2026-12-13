# SonicLens — Reproducible FSD50K CLAP Pilot Manifest & Provenance

## 1. Purpose

`outputs/fsd50k_selection/pilot_reproducibility_manifest.csv` is a minimal, Git-trackable manifest containing only the fields required to reproduce the 60-clip FSD50K CLAP pilot evaluation:

- `clip_id`
- `primary_candidate_category`

It contains all 60 selected FSD50K pilot clips in the exact row order and with the exact primary category assignments of the full local manifest (`outputs/fsd50k_selection/pilot_manifest.csv`), while omitting third-party Freesound metadata (clip titles, descriptions, tags, and uploader names). The full local manifest remains unchanged for local audio extraction (`scripts/prepare_pilot_extraction.py`) and attribution (`outputs/fsd50k_selection/ATTRIBUTION.md`).

## 2. Selection Provenance

The 60 clips in `pilot_reproducibility_manifest.csv` were originally selected from FSD50K development metadata via `scripts/select_fsd50k_metadata.py` and `scripts/create_pilot_manifest.py` with the following parameters and rules:

- **Source:** FSD50K development candidate manifest (`outputs/fsd50k_selection/dev_candidates.csv`).
- **Dataset split:** Official FSD50K `train` split only (validation and evaluation splits excluded).
- **Random seed:** `42`.
- **Selection target:** `10` unique clips per SonicLens category (`60` unique clips total across 6 categories).
- **Allowed individual clip licences:**
  - CC0 1.0 (`http://creativecommons.org/publicdomain/zero/1.0/`)
  - CC BY 3.0 (`http://creativecommons.org/licenses/by/3.0/`)
  - CC BY-NC 3.0 (`http://creativecommons.org/licenses/by-nc/3.0/`)
- **Category ordering:** Selection prioritises rare categories first (sorted by fewest eligible candidates) so abundant categories do not starve smaller ones.
- **Single-category preference:** Single-category clips are preferred before multi-category clips.
- **Deduplication:** Duplicate `clip_id` values are avoided across categories; each clip appears at most once.
- **Primary category assignment:** `primary_candidate_category` assignments originate from `scripts/select_fsd50k_metadata.py` using `scripts/fsd50k_label_mapping.json` and are preserved unchanged during pilot selection (`scripts/create_pilot_manifest.py`) and reduction (`scripts/create_reproducible_pilot_manifest.py`).

## 3. Scope & Limitations

- **Evaluation reproducibility only:** `pilot_reproducibility_manifest.csv` supports reproducing the 60-clip CLAP evaluation (alongside the FSD50K audio files under `data/raw/fsd50k_pilot/`, the local checkpoint `models/clap/630k-audioset-best.pt`, and `src/clap/prompts.py`). It does **not** independently reproduce the original clip-selection process, which also requires the original FSD50K metadata (`data/metadata/fsd50k/`), label mapping (`scripts/fsd50k_label_mapping.json`), and selection scripts (`scripts/select_fsd50k_metadata.py`, `scripts/create_pilot_manifest.py`).
- **Proxy-label limitation:** FSD50K labels are general-purpose candidate sound-event annotations, **not** independently verified disaster-event ground truth. Several SonicLens category mappings (notably `Water-related Events` and `Rescue and Machinery`) rely on approximate proxy labels.

## 4. Verification Command

```powershell
.\.venv-clap\Scripts\python.exe scripts/run_clap_pilot_eval.py `
  --manifest outputs/fsd50k_selection/pilot_reproducibility_manifest.csv `
  --output-csv outputs/clap_pilot/verify_repro_predictions.csv `
  --output-summary outputs/clap_pilot/verify_repro_summary.json
```
