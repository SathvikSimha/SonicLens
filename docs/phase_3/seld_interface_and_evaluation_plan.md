# SonicLens Phase 3 — SELD Data Interface, Multi-ACCDOA Targets & Evaluation Plan

> **Status:** Active Phase 3 Specification (Shared contract between Member 1 DataLoader & Member 3 SELD Models)

---

## 1. Finalized Tensor & Chunking Decisions

| Component | Decision | Rationale |
|---|---|---|
| **Model Input Shape** | `(B, 7, T_feat, 64)` (`float32`) | Standard PyTorch `nn.Conv2d` `(B, C, T, F)` layout; aligns with `seld-dcase2023` and avoids repeated `.permute()` calls across CRNN, Transformer, and Conformer models. |
| **Multi-ACCDOA Target Shape** | `(B, T_label, 3, 3, 13)` (`float32`) | Explicit `(Batch, Time_100ms, Track=3, XYZ=3, Class=13)` axes for ADPIT loss and unit-vector decoding. |
| **Chunk Duration** | `5.0 s` (`50` label frames at `100 ms`, `250` feature frames at `20 ms`) | Standard DCASE 2023 window; provides sufficient temporal context and matches the 2–5 s CLAP–SELD fusion window. |
| **Chunk Stride** | Train: `2.5 s` (`25` label frames); Val/Test: `5.0 s` (`50` label frames) | 50% overlap augments training windows; non-overlapping windows simplify full-recording stitching at evaluation time. |
| **Incomplete Final Chunks** | `pad_last = True` with `valid_label_frames` & `frame_mask` | Uniform batch tensor shapes while masking padded tails in loss and trimming them before recording-level evaluation. |

---

## 2. Multi-ACCDOA Target-Generation Plan (`src/seld/targets.py`)

- **Core function:** `build_multi_accdoa_target(records, num_label_frames, num_classes=13, max_polyphony=3)`
  - Allocates a zero-initialized `float32` array of shape `(num_label_frames, max_polyphony, 3, num_classes)`.
  - Groups `AnnotationRecord`s by `(frame, class_index)` for `0 <= frame < num_label_frames` and `0 <= class_index < num_classes`.
  - Sorts simultaneous instances deterministically by `source_index` and assigns up to `max_polyphony` (`3`) tracks per frame and class using `record.to_cartesian()` -> `(x, y, z)` unit vectors.
  - Emits a warning if any `(frame, class_index)` exceeds `max_polyphony` simultaneous sources.
- **Decoder helper:** `decode_multi_accdoa_target(pred, activity_threshold=0.5)`
  - Computes L2 norm `||v||_2` per `(frame, track, class)`.
  - Filters active tracks (`||v||_2 >= activity_threshold`), normalizes `(x, y, z)` to unit length, and converts to `(azimuth_deg, elevation_deg)`.

---

## 3. Dataset Split Policy (Consistent Across CRNN, Transformer & Conformer)

Because `datasets/starss23/foa_eval.zip` contains unlabeled evaluation audio only (`mix*.wav` without `metadata_eval`), `dev-test-sony` and `dev-test-tau` are the only labeled held-out test recordings.

| Split | Source Partitions | Policy |
|---|---|---|
| **Train** | ~80% of `dev-train-sony` + `dev-train-tau` | Room-disjoint split (`room` parsed from `fold*_room*_mix*`); used for model training and computing feature normalization stats (`mean`/`std`). |
| **Validation** | ~20% of `dev-train-sony` + `dev-train-tau` | Room-disjoint, stratified across Sony & TAU, fixed seed (`42`); used for early stopping, LR scheduling, threshold tuning, and model selection. |
| **Test (Final)** | 100% of `dev-test-sony` + `dev-test-tau` | Strictly held out; never used for training, normalization stats, or checkpoint selection. |
| **Eval (Unlabeled)** | `foa_eval.zip` | Inference / submission-format verification only. |

All CRNN, Transformer, and Conformer experiments MUST use the exact same `outputs/starss23_splits.json` manifest and `outputs/seld_feature_stats.npz` scaler.

---

## 4. DataLoader Sample Schema (`src/seld/dataset.py`)

Each sample returned by `STARSS23ChunkDataset.__getitem__(idx)` has the following structure:

```python
{
    "features": torch.FloatTensor,        # (7, 250, 64)
    "target": torch.FloatTensor,          # (50, 3, 3, 13)
    "frame_mask": torch.BoolTensor,       # (50,) — True for valid (unpadded) label frames
    "meta": {
        "recording_id": str,              # e.g. "dev-train-sony/fold3_room21_mix001"
        "partition": str,                 # e.g. "dev-train-sony"
        "chunk_index": int,               # 0, 1, 2, ...
        "start_label_frame": int,         # original 100 ms frame index
        "end_label_frame": int,           # exclusive original 100 ms frame index
        "valid_label_frames": int,        # unpadded frame count in this chunk
        "is_padded": bool,                # True if tail was zero-padded
        "start_time_sec": float,          # start_label_frame * 0.1
        "end_time_sec": float,            # end_label_frame * 0.1
    },
}
```

---

## 5. SELD Evaluation Phase Plan (`src/seld/evaluation.py`)

1. **Chunk-to-Recording Stitching (`stitch_chunk_predictions`):**
   - Trim each chunk's predicted `(T_chunk_label, 3, 3, 13)` tensor to `valid_label_frames` and place/accumulate into recording-level arrays `(T_total_label, 3, 3, 13)` keyed by `recording_id`.
2. **Multi-ACCDOA Decoding & DCASE CSV Export (`write_dcase_prediction_csv`):**
   - Decode active tracks (`||v||_2 >= activity_threshold`) into `[frame_number, active_class_index, azimuth, elevation]` rows at 100 ms resolution.
3. **Official DCASE 2023 SELD Metrics (`evaluate_seld_predictions`):**
   - Match predicted `(class, az, el)` against boundary-filtered ground-truth `AnnotationRecord`s per 100 ms frame using a spatial threshold (`doa_threshold_deg = 20.0`).
   - Compute location-dependent Error Rate ($ER_{20^\circ}$), F1-score ($F_{20^\circ}$), Localization Error ($LE_{CD}$), Localization Recall ($LR_{CD}$), and composite `SELD_score = (ER + (1 - F1) + LE/180 + (1 - LR)) / 4`.
4. **Benchmarking:** Run identical evaluation across CRNN, Transformer, and Conformer on `val` (selection) and `dev-test-sony` + `dev-test-tau` (final reporting).

---

## 6. Feature Normalization (`src/seld/utils.py`)

- `FeatureStandardizer` computes per-channel, per-mel-bin `mean` and `std` of shape `(7, 1, 64)` **only on the `train` split**, saves to `outputs/seld_feature_stats.npz`, and applies `(x - mean) / (std + 1e-8)`.
