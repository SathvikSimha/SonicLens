# Phase 3 — Real LAION-CLAP Integration, Inference & Pilot Evaluation

> **Status:** Implemented, unit-tested (mocked tests), and **60-clip FSD50K pilot baseline executed** on `cuda:0` in `.venv-clap`.
> **Hardware Target:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, CUDA) with automatic CPU fallback.

---

## 1. CLAP Architecture in SonicLens

SonicLens uses a dual-encoder **LAION-CLAP** model (`HTSAT-tiny` audio encoder + `RoBERTa` text encoder) wrapped in a lazy-loading, dependency-injectable architecture under `src/clap/`:

- **`src/clap/model.py`**:
  - `CLAPConfig` & `CHECKPOINT_REGISTRY` (`CLAPConfig()` defaults `checkpoint_path` to `models/clap/630k-audioset-best.pt` for `DEFAULT_CHECKPOINT`, and `None` for fusion/other presets unless explicitly supplied)
  - `resolve_device()` (validates CUDA availability and explicit `cuda:<idx>` against `torch.cuda.device_count()`, with optional CPU fallback) & `get_gpu_memory_info()`
  - `CLAPModelWrapper` — lazily imports `laion_clap`, sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` for cached tokenizers when offline, validates local checkpoint path, calls `.eval()`, and executes embeddings inside `torch.inference_mode()`. Preserves `CLAPBackend` DI for unit testing (reporting `"unknown"` if an injected backend uses `device="auto"` without exposing `.device`).
- **`src/clap/encoder.py`**:
  - `CLAPEncoder` — validates mono 48,000 Hz waveforms and L2-normalizes audio/text embeddings.
- **`src/clap/utils.py`**:
  - `load_mono_audio()` — reuses `src/audio_processing/` (`load_audio` → `resample_audio(res_type="soxr_hq")` → `create_mono_derivative(mode="mean")` → `validate_mono_audio`) to convert any input WAV (including 44.1 kHz FSD50K clips) into mono 48 kHz `float32` without modifying original files. On mono 44.1 kHz FSD50K WAVs, this matches `librosa.load(sr=48000, mono=True)` bit-for-bit (`max_abs_diff = 0.0`); on multichannel inputs, channel averaging occurs after resampling.
- **`src/clap/prompts.py`**:
  - `DISASTER_PROMPTS` across the 6 SonicLens categories + optional `NON_DISASTER_PROMPTS`.
- **`src/clap/inference.py`**:
  - `CLAPPredictor`, `compute_cosine_similarities()`, `rank_prompts_and_categories()`, `export_predictions_csv()`, and `evaluate_pilot_manifest()`.

---

## 2. Model Selection, Configuration & Checkpoint Information

| Field | Value |
|---|---|
| **Model** | LAION-CLAP |
| **Architecture (`amodel`)** | `HTSAT-tiny` |
| **Feature Fusion (`enable_fusion`)** | `False` (disabled) |
| **Checkpoint Path** | `models/clap/630k-audioset-best.pt` |
| **Checkpoint SHA-256** | `8053C9775516AF2F4902E1E8281E356CC1BF7A85E8B761908170767B77C3F037` |
| **Input Audio** | Mono, 48,000 Hz (`float32`) |
| **Execution Device** | `cuda:0` (with automatic fallback to `cpu`) |

> **Note:** `630k-audioset-fusion-best.pt` remains documented in `CHECKPOINT_REGISTRY` as a future variable-length option, while `630k-audioset-best.pt` is the verified local checkpoint on disk.

---

## 3. Environment Activation & Dependencies

Real CLAP inference runs in the isolated `.venv-clap` environment (leaving `.venv` untouched):

```powershell
E:\SonicLens\.venv-clap\Scripts\Activate.ps1
```

Verified installed versions in `.venv-clap`:

| Component | Version |
|---|---|
| Python | 3.10.11 |
| PyTorch | 2.14.1+cu130 |
| NumPy | 1.26.4 |
| LAION-CLAP | 1.1.7 |
| Librosa | 0.11.0 |

---

## 4. Single-Clip Inference Procedure

Run [scripts/run_clap_single_clip.py](../../scripts/run_clap_single_clip.py) on one FSD50K pilot clip (e.g. `364481`):

```powershell
E:\SonicLens\.venv-clap\Scripts\python.exe scripts/run_clap_single_clip.py --clip-id 364481
```

Or specify an explicit WAV path and device:

```powershell
E:\SonicLens\.venv-clap\Scripts\python.exe scripts/run_clap_single_clip.py `
  --audio-path data/raw/fsd50k_pilot/364481.wav `
  --checkpoint models/clap/630k-audioset-best.pt `
  --device cuda:0
```

Outputs execution device, CUDA VRAM usage, inference time, ground-truth category (from `pilot_manifest.csv`), predicted category, and the top 5 matching descriptions with cosine similarity scores.

---

## 5. Batch Pilot Evaluation Procedure

Run [scripts/run_clap_pilot_eval.py](../../scripts/run_clap_pilot_eval.py) across all 60 clips in `outputs/fsd50k_selection/pilot_manifest.csv` (or the minimal Git-trackable `outputs/fsd50k_selection/pilot_reproducibility_manifest.csv`):

```powershell
.\.venv-clap\Scripts\python.exe scripts/run_clap_pilot_eval.py `
  --manifest outputs/fsd50k_selection/pilot_manifest.csv `
  --audio-dir data/raw/fsd50k_pilot `
  --checkpoint models/clap/630k-audioset-best.pt `
  --device auto `
  --output-csv outputs/clap_pilot/phase3_baseline_predictions.csv `
  --output-summary outputs/clap_pilot/phase3_baseline_summary.json
```

---

## 6. Evaluation Metrics, Observed Pilot Baseline & Output Formats

`evaluate_pilot_manifest()` computes:
- `evaluated_count` (all processed clips) vs. `labeled_count` (processed clips with a non-empty ground-truth category, used as the accuracy denominator)
- **Top-1 accuracy** (`top_1_accuracy`) and **Top-5 category accuracy** (`top_5_accuracy`)
- **Per-category accuracy** (`per_category_accuracy`) across the 6 SonicLens categories
- **Confusion matrix** (`confusion_matrix`), **misclassified samples** (`misclassified_samples`), and **prediction distribution** (`prediction_distribution`)
- **Per-file audio processing and encoding time** (`avg_inference_time_sec`) and **total evaluation time** (`total_evaluation_time_sec`)

### Observed 60-Clip Pilot Baseline Results

Detailed analysis is documented in [clap_pilot_evaluation_report.md](clap_pilot_evaluation_report.md):
- **Evaluated / Labelled clips:** `60 / 60` (`0` missing)
- **Top-1 accuracy:** `75.00%` (`45 / 60`) | **Top-5 accuracy:** `96.67%` (`58 / 60`)
- **Warm-run average audio processing and encoding time (clips 2–60):** `0.094590 s/clip` (first clip `4.738032 s` due to initialization/warm-up; all-clip mean `0.171981 s/clip`)
- **Total evaluation time:** `45.106289 s` on `cuda:0`

**Output files (gitignored local evaluation artifacts):**
- `outputs/clap_pilot/phase3_baseline_predictions.csv` — Columns: `clip_id`, `target_category`, `predicted_category`, `top_1_match`, `top_5_match`, `matched_description`, `similarity_score`, `top_5_alternatives` (JSON), `license`, `uploader`, `inference_time_sec`, `device`.
- `outputs/clap_pilot/phase3_baseline_summary.json` — Aggregate metrics, confusion matrix, and misclassified clip list.

---

- **Limitations & Long-Audio Handling (`enable_fusion=False`):**
  - `laion_clap.CLAP_Module.get_audio_embedding_from_data` (`laion_clap 1.1.7`) uses `max_len=480000` (10.0 s at 48 kHz) with `data_filling="repeatpad"` for shorter clips and `data_truncating="rand_trunc"` for clips longer than 10 seconds.
  - To eliminate `rand_trunc` non-determinism, `CLAPEncoder._prepare_audio()` in `src/clap/encoder.py` now applies a deterministic 10-second center crop when `enable_fusion=False` and `samples > 480,000` (bypassed when `enable_fusion=True`). Using this deterministic crop, the 60-clip pilot achieved `76.67%` Top-1, `96.67%` Top-5, and `R@1/R@3/R@5 = 76.67% / 93.33% / 96.67%` (documented in [clap_pilot_evaluation_report.md](clap_pilot_evaluation_report.md) alongside the historical `75.00%` baseline).
  - `CLAPPredictor.predict_from_file()` timing measures `encode_audio_file()` (audio loading, resampling to 48 kHz mono, and audio embedding generation); text embeddings are prepared before the timer starts, and cosine similarity plus category ranking occur after the timer stops.

## 7. Known Limitations

1. **Cosine similarity ≠ calibrated probability:** Scores in `[-1, 1]` measure relative embedding alignment against the supplied prompts, not calibrated posterior probabilities.
2. **Not a trained 6-class classifier:** Zero-shot matching compares against curated text descriptions; `argmax` forces a category even when all similarities are weak.
3. **Non-fusion 10 s center crop (`_prepare_audio`):** `630k-audioset-best.pt` (`enable_fusion=False`) deterministically center-crops clips `> 10 s` to a single 10 s window in `CLAPEncoder._prepare_audio()` and repeat-pads clips `< 10 s` inside `laion_clap`, rather than performing multi-window aggregation.
4. **No timestamps or spatial localisation:** CLAP does not output event onset/offset times or direction of arrival (DOA); SELD remains a separate component.
5. **FSD50K dataset limitations:** FSD50K contains general-purpose weak clip-level labels (not verified disaster-event ground truth), *Water-related Events* and *Rescue and Machinery* rely on approximate proxy labels, and several pilot clips are domestic/Foley sounds.
6. **4 GB VRAM constraint:** Load only one `CLAPModelWrapper` instance per process, reuse cached text embeddings (`prepare_text_embeddings()`), and avoid concurrent real CLAP processes.
