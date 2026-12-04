# STARSS23 Dataset Directory

This directory holds the **STARSS23** (*Sony-TAu Realistic Spatial Soundscapes 2023*) dataset for SonicLens SELD development and evaluation.

> **Status:** Automated download from Zenodo (`https://zenodo.org/records/7880637`) returned HTTP 403 (anti-bot protection). Raw dataset archives are not stored in GitHub due to their multi-gigabyte size.

## Manual Download Instructions

1. Visit the official Zenodo record: **https://zenodo.org/records/7880637** (`DOI: 10.5281/zenodo.7880637`).
2. Download the development set archives required for audio-only SELD:
   - `foa_dev.zip` — 4-channel First-Order Ambisonics (FOA) audio (`24 kHz`, 24-bit WAV)
   - `mic_dev.zip` — 4-channel Tetrahedral Microphone Array (MIC) audio (`24 kHz`, 24-bit WAV)
   - `metadata_dev.zip` — Frame-wise spatiotemporal CSV annotations (`100 ms` resolution)
   *(Optional: `video_dev.zip` is only needed for audio-visual Track B and is not required for SonicLens.)*
3. Extract the archives directly into this directory (`datasets/starss23/`) so the layout matches the DCASE 2023 Task 3 baseline:

```text
datasets/starss23/
├── foa_dev/
│   ├── dev-train-sony/
│   ├── dev-train-tau/
│   ├── dev-test-sony/
│   └── dev-test-tau/
├── mic_dev/
│   ├── dev-train-sony/
│   ├── dev-train-tau/
│   ├── dev-test-sony/
│   └── dev-test-tau/
└── metadata_dev/
    ├── dev-train-sony/
    ├── dev-train-tau/
    ├── dev-test-sony/
    └── dev-test-tau/
```

4. Run `notebooks/starss23_dataset_exploration.ipynb` to verify file counts, audio properties, and audio-annotation alignment.
