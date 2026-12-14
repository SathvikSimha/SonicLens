# SonicLens Phase 3 — FOA Feature Extraction, Chunking, DataLoaders & Visualization

> **Status:** Member 1 Phase 3 Pipeline Implemented & Validated (FOA Extraction, Alignment, Chunking, SELD DataLoaders & Visualization); SELD Neural Network, Loss & Training Loop Pending

---

## 1. Implemented Components (Member 1)

| Component | Location | Key Symbols & Outputs |
|---|---|---|
| **FOA Feature Extraction** | [src/audio_processing/foa_features.py](../../src/audio_processing/foa_features.py) | `FOAConfig`, `validate_foa_audio()`, `extract_foa_features()` -> `(7, 64, T_feat)` `float32` at `24,000 Hz` (`hop_length=480` = `20 ms`, `win_length=960`, `n_fft=1024`, `n_mels=64`). Channels: `4` log-Mel `(W, Y, Z, X)` + `3` normalized active Intensity Vectors `(iv_Y, iv_Z, iv_X)`. Exported via [src/audio_processing/\_\_init\_\_.py](../../src/audio_processing/__init__.py). |
| **STARSS23 Alignment** | [src/integration/starss23_alignment.py](../../src/integration/starss23_alignment.py) | `discover_starss23_pairs()`, `to_time_major_features()`, `align_annotations_to_features()`, `align_starss23_sample()` -> `AlignedSTARSS23Sample` with `(T_feat, 7, 64)` `float32` features and validated `100 ms` `AnnotationRecord`s (`5:1` temporal ratio). |
| **Feature–Annotation Chunking** | [src/integration/starss23_chunking.py](../../src/integration/starss23_chunking.py) | `STARSS23Chunk`, `chunk_aligned_sample()` — slices `AlignedSTARSS23Sample`s in annotation frames (`50` frames = `5 s`; `2.5 s` / `25`-frame train stride, `5.0 s` / `50`-frame val/test stride, `pad_last=True`), slicing `5x` feature frames and rebasing chunk annotations to `0` without mutating inputs. |
| **SELD DataLoader Integration** | [src/integration/seld_pipeline.py](../../src/integration/seld_pipeline.py), [src/seld/dataset.py](../../src/seld/dataset.py) | `SELDDataPipelineConfig`, `build_seld_dataloaders()`, `validate_split_manifest()`, `compute_split_fingerprint()`, `STARSS23ChunkDataset.from_chunks()`, `create_seld_dataloader()`. |
| **DataLoader Validation Script** | [scripts/validate_seld_dataloader.py](../../scripts/validate_seld_dataloader.py) | End-to-end validation CLI over `data/raw/starss23` verifying split counts, zero room overlap, stats provenance, batch shapes/dtypes/finiteness, and exact `0.0` padded tails. |
| **Feature Visualization Notebook** | [notebooks/phase_3/foa_feature_visualization.ipynb](../../notebooks/phase_3/foa_feature_visualization.ipynb) | Visualizes 4-channel FOA waveforms `(W, Y, Z, X)`, 4-channel log-Mel spectrograms, spatial intensity vectors `(iv_Y, iv_Z, iv_X)`, time-major `(T_feat, 7, 64)` alignment on `dev-test-sony/fold4_room23_mix001`, and the separate `48 kHz` mono CLAP input derivative. |

---

## 2. End-to-End SELD DataLoader Pipeline & Validated Shapes

`build_seld_dataloaders()` executes:
1. **Discovery:** `discover_starss23_pairs()` scans `data/raw/starss23` (`foa_dev` & `metadata_dev`).
2. **Alignment:** `align_starss23_sample()` produces `(T_feat, 7, 64)` features and boundary-filtered `100 ms` annotations (`5:1` ratio).
3. **Room-disjoint splits:** `build_starss23_split_manifest()` / `validate_split_manifest()` partitions recordings (`outputs/starss23_splits.json`, `seed=42`, `val_ratio=0.2`).
4. **Train-only standardization:** `FeatureStandardizer` fits `(7, 1, 64)` `mean`/`std` exclusively on unpadded `train` recordings and persists `outputs/seld_feature_stats.npz` with a SHA-256 `split_fingerprint` (rejecting stale/mismatched stats unless `force_refit_stats=True`).
5. **5-second chunking:** `chunk_aligned_sample()` uses `50` label frames (`5.0 s`) with `25`-frame (`2.5 s`) training stride and `50`-frame (`5.0 s`) validation/test stride (`pad_last=True`).
6. **Batching & padding:** `STARSS23ChunkDataset.from_chunks()` standardizes only valid frames before zero-padding tails, keeping padded feature frames at exact `0.0`, and `create_seld_dataloader()` yields:
   - `"features"`: `(B, 7, 250, 64)`, `torch.float32`
   - `"target"`: `(B, 50, 3, 3, 13)`, `torch.float32` (`build_multi_accdoa_target()`)
   - `"frame_mask"`: `(B, 50)`, `torch.bool` (`True` for valid frames, `False` for padded tails)
   - `"meta"`: `recording_id`, `partition`, `chunk_index`, `start_label_frame`, `end_label_frame`, `valid_label_frames`, `is_padded`, `start_time_sec`, `end_time_sec`

**Actual STARSS23 validation (`scripts/validate_seld_dataloader.py`):** `168` matched recordings (`train=73`, `val=17`, `test=78`), train/validation room-disjoint split verified (`0` room overlap), and all three DataLoader batch checks passed.

For dataset-wide alignment validation (`168/168` pairs, `0` failures, `fold4_room16_mix005`), see [starss23_validation.md](starss23_validation.md). For CLAP zero-shot evaluation (`76.67%` Top-1, `96.67%` Top-5, `R@1=76.67%`, `R@3=93.33%`, `R@5=96.67%`), see [clap_pilot_evaluation_report.md](../phase_2/clap_pilot_evaluation_report.md).

---

## 3. Pending Work (Member 3 & Member 4)

- **Member 3 (Phase 3):** SELD neural network architectures (`CRNN`, `Transformer`, `Conformer`), masked Multi-ACCDOA / ADPIT loss function, and training/validation loops.
- **Member 4 (Phase 3):** Actual SELD model evaluation runs and experiment management/benchmarking (evaluation helpers in `src/seld/evaluation.py` are implemented, while model benchmarking awaits trained SELD models).
- **Member 4 (Phase 4):** Final CLAP–SELD fusion, backend API, and frontend UI.
