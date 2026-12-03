# SonicLens Scripts

## FSD50K Metadata Selection and Validation (`select_fsd50k_metadata.py`)

Selects candidate FSD50K clips for the six SonicLens disaster-response categories by joining ground-truth CSVs with clip-level JSON metadata, while keeping `dev` (`train`/`val`) and `eval` splits strictly separate.

### Prerequisites

- Python 3.10+ (standard library only — no external packages or audio downloads required).
- FSD50K metadata present under `data/metadata/fsd50k/`:
  - `ground_truth/dev.csv`
  - `ground_truth/eval.csv`
  - `ground_truth/vocabulary.csv`
  - `clip_info/dev_clips_info_FSD50K.json`
  - `clip_info/eval_clips_info_FSD50K.json`

### Running the Script

From the repository root (`SonicLens/`):

```bash
python scripts/select_fsd50k_metadata.py
```

With custom paths or debug logging:

```bash
python scripts/select_fsd50k_metadata.py \
  --metadata-dir data/metadata/fsd50k \
  --mapping scripts/fsd50k_label_mapping.json \
  --output-dir outputs/fsd50k_selection \
  --verbose
```

### Configuration

Edit `scripts/fsd50k_label_mapping.json` to adjust which FSD50K vocabulary labels map to each of the six SonicLens categories (`Human Distress`, `Emergency Signals`, `Explosions and Impacts`, `Water-related Events`, `Weather Events`, `Rescue and Machinery`). Broad labels (`Water`, `Human_voice`, `Liquid`, `Speech`, `Vehicle`, etc.) are intentionally excluded.

### Generated Outputs

Written to `outputs/fsd50k_selection/` by default:

- `dev_candidates.csv` — Development candidate manifest (preserves `train`/`val` in `official_split`)
- `eval_candidates.csv` — Evaluation candidate manifest (kept separate from `dev`)
- `selection_summary.json` — Machine-readable counts, duplicates, missing JSON metadata, unmapped labels, licence distribution, and validation status
- `selection_summary.md` — Human-readable summary report
