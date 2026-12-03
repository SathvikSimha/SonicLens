# Phase 2 — CLAP Model & Inference Implementation

> **Status:** Implemented & Mock-Tested (`tests/test_clap_inference.py`: 19 tests passing)
> **Scope:** Configurable CLAP module under `src/clap/` without downloading checkpoints or running live model weights in this phase.

---

## 1. LAION-CLAP Checkpoint Comparison & Recommendation

### Comparison Across Candidate Checkpoints

All five candidate checkpoints expect **mono 48,000 Hz (48 kHz)** audio waveforms and use `laion_clap.CLAP_Module` + PyTorch for inference.

| Checkpoint | Domain / Training Data | Audio Compatibility & Duration | Model Size / Compute | Inference Requirements | Hardware & Integration |
|---|---|---|---|---|---|
| **`630k-audioset-fusion-best.pt`** *(Recommended)* | LAION-Audio-630k + AudioSet | Mono 48 kHz; **variable-length** via feature fusion (`enable_fusion=True`) | `HTSAT-tiny` + attentional feature fusion (moderate overhead over non-fusion) | `enable_fusion=True`, `amodel="HTSAT-tiny"` (verify against release notes on download) | Runs on CPU (single-clip/pilot) or CUDA GPU; default fusion checkpoint in `laion_clap` |
| `630k-audioset-best.pt` | LAION-Audio-630k + AudioSet | Mono 48 kHz; **< 10 s** fixed window (`enable_fusion=False`) | `HTSAT-tiny` (lowest compute/memory among AudioSet variants) | `enable_fusion=False`, `amodel="HTSAT-tiny"` | Easy CPU/GPU integration, but requires pre-chunking clips > 10 s |
| `630k-fusion-best.pt` | LAION-Audio-630k only | Mono 48 kHz; **variable-length** via feature fusion | `HTSAT-tiny` + feature fusion | `enable_fusion=True`, `amodel="HTSAT-tiny"` | Easy integration, but lacks AudioSet acoustic event coverage |
| `630k-best.pt` | LAION-Audio-630k only | Mono 48 kHz; **< 10 s** fixed window | `HTSAT-tiny` | `enable_fusion=False`, `amodel="HTSAT-tiny"` | Easy integration, but lacks both AudioSet coverage and variable-length fusion |
| `music_speech_audioset_epoch_15_esc_89.98.pt` | Music + Speech + AudioSet + LAION-Audio-630k | Mono 48 kHz; check release notes for exact duration/fusion flags | Larger audio encoder (`HTSAT-base`), highest memory & latency | `amodel="HTSAT-base"` (must verify exact `enable_fusion` flag before loading) | Heavier for CPU inference; tuned primarily for music/speech benchmarks |

### Recommended Checkpoint: `630k-audioset-fusion-best.pt`

**Rationale:**
1. **Variable-length disaster & FSD50K audio compatibility:** Real-world disaster recordings and FSD50K pilot clips vary in duration (including clips longer than 10 seconds). Feature fusion (`enable_fusion=True`) blends global and local segment features without requiring hard < 10 s truncation.
2. **Broad environmental & emergency sound coverage:** Training on both LAION-Audio-630k and AudioSet provides coverage of sirens, alarms, screams/shouts, explosions, rushing water, wind/thunder, and heavy machinery.
3. **Balanced compute & easy integration:** Uses the lighter `HTSAT-tiny` backbone (feasible on CPU for pilot evaluation and fast on GPU) and is a first-class default fusion preset in `laion_clap`.

---

## 2. Module Design (`src/clap/`)

The implementation separates configuration/lazy loading, audio/text encoding, prompt definitions, and cosine-similarity ranking:

- **`src/clap/prompts.py`**:
  - Defines `DISASTER_CATEGORIES` (`Human Distress`, `Emergency Signals`, `Explosions and Impacts`, `Water-related Events`, `Weather Events`, `Rescue and Machinery`) and `NON_DISASTER_CATEGORY` (`Non-Disaster Ambient`).
  - Maps each category to curated natural-language descriptions from `docs/phase_1/initial_disaster_audio_descriptions.md`.
  - Exposes `PromptEntry`, `get_category_prompts()`, `get_prompt_entries()`, and `flatten_prompts()`.
- **`src/clap/model.py`**:
  - Defines `CHECKPOINT_REGISTRY` and `CLAPConfig` (with `CLAPConfig.from_checkpoint_preset(...)`).
  - Implements `CLAPModelWrapper` with **lazy importing** of `laion_clap` so `import src.clap` works without `torch` or `laion_clap` installed.
  - Supports dependency injection via `backend=...` or `module_factory=...` for deterministic unit testing.
- **`src/clap/encoder.py`**:
  - `CLAPEncoder` validates mono 48,000 Hz audio via `validate_mono_audio()` (rejecting multichannel inputs so multichannel recordings remain preserved for SELD), delegates encoding to `CLAPModelWrapper`, and L2-normalizes embeddings.
- **`src/clap/inference.py`**:
  - `compute_cosine_similarities()` and `rank_prompts_and_categories()` (supporting `"max"` and `"mean"` category aggregation).
  - `CLAPPredictor` produces `CLAPInferenceResult` with the structured fields:
    - `clip_id`
    - `predicted_category`
    - `matched_description`
    - `similarity_score`
    - `ranked_alternatives`
  - `evaluate_pilot_manifest()` runs batch evaluation over `outputs/fsd50k_selection/pilot_manifest.csv`.
- **`src/clap/utils.py`**:
  - `l2_normalize()`, `cosine_similarity_matrix()`, `validate_mono_audio()`, and lazy `load_mono_audio()`.
- **`src/clap/__init__.py`**:
  - Clean public exports without triggering `torch` or `laion_clap` imports.

---

## 3. Example Inference Commands

> **Prerequisite for live inference:** A separate inference environment (or updated `.venv`) with `torch`, `laion-clap`, and the downloaded `630k-audioset-fusion-best.pt` checkpoint. Note that `laion-clap`'s PyPI metadata specifies `numpy < 2.0.0`, whereas the current Phase 2 `.venv` has `numpy 2.2.6` — verify dependency compatibility before installing `laion-clap`.

### Run Mocked Unit Tests (Works Today in `.venv`)

```powershell
E:\SonicLens\.venv\Scripts\python.exe -m unittest tests/test_clap_inference.py -v
```

### Single-Clip Zero-Shot Inference (Once Checkpoint & `laion-clap` Are Available)

```powershell
E:\SonicLens\.venv\Scripts\python.exe -c "from src.clap import CLAPConfig, CLAPEncoder, CLAPModelWrapper, CLAPPredictor; cfg = CLAPConfig.from_checkpoint_preset('630k-audioset-fusion-best.pt', checkpoint_path='checkpoints/630k-audioset-fusion-best.pt', device='cpu'); predictor = CLAPPredictor(encoder=CLAPEncoder(CLAPModelWrapper(cfg)), include_non_disaster=True); print(predictor.predict_from_file('sample_001', 'path/to/mono_48k.wav').to_dict())"
```

---

## 4. FSD50K Pilot Evaluation Workflow

The Phase 2 pilot manifest at `outputs/fsd50k_selection/pilot_manifest.csv` contains **60 rows** across the 6 SonicLens disaster categories (`Emergency Signals`, `Explosions and Impacts`, `Human Distress`, `Rescue and Machinery`, `Water-related Events`, `Weather Events`), with columns including `clip_id` and `primary_candidate_category`.

Once FSD50K audio files are downloaded locally and preprocessed to mono 48 kHz `.wav` files named `<clip_id>.wav`:

```powershell
E:\SonicLens\.venv\Scripts\python.exe -c "import json; from src.clap import CLAPConfig, CLAPEncoder, CLAPModelWrapper, CLAPPredictor, evaluate_pilot_manifest; cfg = CLAPConfig.from_checkpoint_preset('630k-audioset-fusion-best.pt', checkpoint_path='checkpoints/630k-audioset-fusion-best.pt'); predictor = CLAPPredictor(encoder=CLAPEncoder(CLAPModelWrapper(cfg))); summary = evaluate_pilot_manifest('outputs/fsd50k_selection/pilot_manifest.csv', 'data/fsd50k_pilot_48k_mono', predictor); print(json.dumps({k: v for k, v in summary.items() if k != 'predictions'}, indent=2))"
```

The evaluation runner reports `total_rows`, `evaluated_count`, `missing_count`, `coarse_category_matches`, `coarse_category_match_rate`, and per-clip structured predictions.

---

## 5. Explicit Limitations

1. **Similarity scores are not calibrated probabilities:** Cosine similarity values in `[-1, 1]` (and any relative ranking over candidate prompts) measure vector alignment against the supplied text prompts, not calibrated posterior probabilities of an event occurring.
2. **No exact event timestamps:** CLAP produces clip/segment-level semantic embeddings and does not output fine-grained onset/offset timestamps.
3. **No spatial direction or distance:** CLAP operates on mono audio and cannot estimate direction of arrival (DOA) or source distance; **SELD** remains a separate required component in SonicLens.
4. **Broad sound classes are not confirmed disaster events:** Matching an FSD50K sound class (e.g., `Screaming`, `Splash_and_splatter`, `Siren`) or a high CLAP similarity score indicates acoustic similarity to a broad sound category, not confirmation of an active real-world disaster.
5. **Prompt sensitivity & overlapping sources:** Scores depend on prompt phrasing and can be degraded by simultaneous background noise (wind, rain, traffic, machinery).
