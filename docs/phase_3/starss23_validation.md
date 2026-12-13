# SonicLens Phase 3 — Read-Only STARSS23 Dataset Validation

## Overview

`scripts/validate_starss23.py` performs read-only structural, audio, annotation, and frame-alignment validation of the STARSS23 development dataset without modifying any dataset files.

## Verified Official STARSS23 Conventions

- **Audio:** 4-channel First-Order Ambisonics (FOA), `24,000 Hz`, `WAV`, `PCM_16`.
- **Metadata CSV:** 6 headerless integer columns per row:
  1. `frame_idx` (`>= 0`, `100 ms` / `0.1 s` temporal hop)
  2. `active_class_idx` (`0..12`, 13 target sound event classes)
  3. `source_idx` (`>= 0`)
  4. `azimuth` (`-180..180` degrees)
  5. `elevation` (`-90..90` degrees)
  6. `distance` (`>= 0` cm)
- **Partitions:** `dev-train-sony`, `dev-train-tau`, `dev-test-sony`, `dev-test-tau`.

## Usage (Windows PowerShell)

Run validation on the STARSS23 dataset:

```powershell
E:\SonicLens\.venv\Scripts\python.exe scripts/validate_starss23.py
```

With custom paths:

```powershell
E:\SonicLens\.venv\Scripts\python.exe scripts/validate_starss23.py `
  --foa-dir data/raw/starss23/foa_dev/foa_dev `
  --metadata-dir data/raw/starss23/metadata_dev/metadata_dev `
  --output-dir outputs/starss23_validation
```

Run unit tests:

```powershell
E:\SonicLens\.venv\Scripts\python.exe -m unittest tests/test_starss23_validation.py -v
```

## Outputs

Written to `outputs/starss23_validation/`:
- `starss23_validation_summary.json` — Global totals, distributions, partition-wise statistics, and all failures/warnings.
- `starss23_validation_report.csv` — Per-clip validation status and diagnostics.

## Known Upstream Dataset Anomaly

- **`dev-test-tau/fold4_room16_mix005`:** Genuine upstream STARSS23 mismatch where the audio duration is `47.7893 s` (`1,146,944` samples at `24,000 Hz`, ~478 frames at `100 ms`), while the CSV annotation contains 4 rows (`frames 502–505`, `50.2 s – 50.5 s`) extending `2.7107 s` past the end of the audio.
- **Downstream SELD handling:** Preserve this failure in dataset validation; during downstream SELD feature/label alignment, explicitly filter or drop annotation frames where `frame_idx >= floor(duration / 0.1)` (logging a warning) so label tensors match the audio frame count.
