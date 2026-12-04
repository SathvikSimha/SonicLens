# SonicLens SELD Configuration (`src/seld/config/`)

This directory holds configuration files for the SELD component aligned with the **DCASE 2023 Task 3 Audio-Only Baseline** (`sharathadavanne/seld-dcase2023`) and the **STARSS23** dataset.

## Files

- `seld_baseline_config.yaml` — Verified baseline parameters for STARSS23 (`foa` / `mic`, `24 kHz`, `4` channels, `100 ms` label frame resolution, `13` STARSS23 classes, `Multi-ACCDOA` representation).

## Mapping to `sharathadavanne/seld-dcase2023` (`parameter.py`)

| SonicLens Config Key | DCASE `parameter.py` Key | Value |
|---|---|---|
| `dataset.dataset_dir` | `dataset_dir` | `datasets/starss23` |
| `dataset.feat_label_dir` | `feat_label_dir` | `data/interim/seld_features` |
| `dataset.audio_format` | `dataset` | `'foa'` (or `'mic'`) |
| `dataset.sample_rate_hz` | `fs` | `24000` |
| `dataset.label_hop_len_s` | `label_hop_len_s` | `0.1` |
| `features.hop_len_s` | `hop_len_s` | `0.02` |
| `features.nb_mel_bins` | `nb_mel_bins` | `64` |
| `model.output_representation` | `multi_accdoa` | `True` |
