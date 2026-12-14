# SonicLens Phase 3 — CLAP Pilot Baseline Evaluation Report

> **Evaluation Run:** Real LAION-CLAP (`630k-audioset-best.pt`, `HTSAT-tiny`, `enable_fusion=False`)
> **Phase / Context:** Phase 3 — Individual Model Development (CLAP Zero-Shot Baseline on FSD50K Pilot Subset)
> **Dataset:** FSD50K Pilot Subset (`outputs/fsd50k_selection/pilot_manifest.csv` + `data/raw/fsd50k_pilot/`)
> **Sources Analysed:** `outputs/clap_pilot/phase3_baseline_summary.json` and `outputs/clap_pilot/phase3_baseline_predictions.csv`
> **Execution Device:** `cuda:0`
> **Peak GPU Memory (VRAM):** Not recorded in `phase3_baseline_summary.json` or `phase3_baseline_predictions.csv`

> [!IMPORTANT]
> - **Accuracy interpretation:** The reported accuracy measures agreement with the curated SonicLens pilot category labels derived from FSD50K annotations. It does **not** represent accuracy against independently verified disaster-event ground truth.
> - The 60-clip pilot is a small, controlled `train`-split subset (10 clips per category) and is **not representative** of the full FSD50K dataset or real-world disaster audio.
> - **Cosine similarity scores are not calibrated probabilities.** Scores in `[-1, 1]` measure relative vector alignment against the supplied candidate prompts, and zero-shot `argmax` always selects a top category even when all similarities are near zero or negative.
> - **Observations** (directly measured from `phase3_baseline_summary.json` and `phase3_baseline_predictions.csv`) are explicitly separated from **hypotheses** (inferred causes).

---

## 1. Executive Summary (Observed Metrics)

| Metric | Observed Value |
|---|---|
| Evaluated clips | **60 / 60** (0 missing) |
| Top-1 category accuracy | **75.00%** (45 / 60) |
| Top-5 category accuracy | **96.67%** (58 / 60) |
| Average per-file audio processing and encoding time (all 60 clips) | **0.171981 s / clip** |
| First-clip audio processing, encoding, and warm-up time (`clip_id=364481`) | **4.738032 s** |
| Warm-run average audio processing and encoding time (clips 2–60, 59 clips) | **0.094590 s / clip** |
| Total evaluation time | **45.106289 s** |
| Execution device | `cuda:0` |
| Peak GPU memory (VRAM) | Not recorded in latest output files |

> **Timing Scope & Warm-up Overhead:** The per-clip timer in `CLAPPredictor.predict_from_file()` measures `encode_audio_file()` (audio loading, resampling to 48 kHz mono, and audio embedding generation); text embeddings are prepared before the timer starts, and cosine similarity plus category ranking occur after the timer stops. The first clip (`364481`) recorded `4.738032 s` due to initial model/CUDA context warm-up and first-pass pipeline initialization overhead, raising the all-clip average (`0.171981 s/clip`) relative to the warm-run average (`0.094590 s/clip`).

---

## 2. Per-Category Top-1 and Top-5 Accuracy

| SonicLens Category | Clips | Top-1 Correct | Top-1 Accuracy | Top-5 Correct | Top-5 Accuracy |
|---|---:|---:|---:|---:|---:|
| **Human Distress** | 10 | 10 | **100.0%** | 10 | **100.0%** |
| **Emergency Signals** | 10 | 8 | **80.0%** | 10 | **100.0%** |
| **Water-related Events** | 10 | 7 | **70.0%** | 9 | **90.0%** |
| **Weather Events** | 10 | 7 | **70.0%** | 10 | **100.0%** |
| **Rescue and Machinery** | 10 | 7 | **70.0%** | 9 | **90.0%** |
| **Explosions and Impacts** | 10 | 6 | **60.0%** | 10 | **100.0%** |
| **Overall** | **60** | **45** | **75.0%** | **58** | **96.7%** |

---

## 3. Confusion Matrix (Target × Predicted)

Recalculated from `outputs/clap_pilot/phase3_baseline_predictions.csv` (rows = `target_category`, columns = `predicted_category`):

| Target \ Predicted | Human Distress | Emergency Signals | Explosions & Impacts | Water-related Events | Weather Events | Rescue & Machinery |
|---|---:|---:|---:|---:|---:|---:|
| **Human Distress** | **10** | 0 | 0 | 0 | 0 | 0 |
| **Emergency Signals** | 0 | **8** | 0 | 0 | 0 | 2 |
| **Explosions and Impacts** | 0 | 2 | **6** | 0 | 1 | 1 |
| **Water-related Events** | 0 | 0 | 1 | **7** | 2 | 0 |
| **Weather Events** | 0 | 1 | 0 | 2 | **7** | 0 |
| **Rescue and Machinery** | 0 | 1 | 0 | 1 | 1 | **7** |

---

## 4. Prediction Distribution Across All Six Categories

| Predicted Category | Predicted Count | Share of 60 Clips |
|---|---:|---:|
| Emergency Signals | 12 | 20.0% |
| Weather Events | 11 | 18.3% |
| Human Distress | 10 | 16.7% |
| Water-related Events | 10 | 16.7% |
| Rescue and Machinery | 10 | 16.7% |
| Explosions and Impacts | 7 | 11.7% |

---

## 5. All Misclassified Clips (15 Clips)

All 15 Top-1 misclassifications from `outputs/clap_pilot/phase3_baseline_predictions.csv` and `outputs/clap_pilot/phase3_baseline_summary.json`, cross-referenced with original FSD50K labels and titles from `outputs/fsd50k_selection/pilot_manifest.csv`:

| Clip ID | Target Category | Predicted Category | Cosine Sim | In Top-5? | Matched Description | Original FSD50K Labels & Title |
|---|---|---|---:|:---:|---|---|
| `220303` | Water-related Events | Weather Events | `+0.1076` | Yes | `"Rocks and soil sliding down a hillside"` | `Gurgling,Liquid,Pour,Water` — *Pouring Glass of Wine from Bottle* |
| `82270` | Water-related Events | Weather Events | `+0.4089` | Yes | `"Strong howling wind during a severe storm"` | `Waves_and_surf,Ocean,Water` — *Wind-sea 03-091007.wav* |
| `106098` | Water-related Events | Explosions and Impacts | `+0.0428` | **No** | `"A loud explosion followed by debris"` | `Gurgling,Liquid,Water` — *glubber.wav* |
| `172605` | Weather Events | Water-related Events | `+0.1735` | Yes | `"Torrential rain and rushing water"` | `Rain,Water` — *Berlin Raindrops* |
| `273999` | Weather Events | Emergency Signals | `-0.0034` | Yes | `"An emergency vehicle siren wailing"` | `Raindrop,Drip,Rain,Water,Pour` — *water-dribbling-01.wav* |
| `339900` | Weather Events | Water-related Events | `+0.2332` | Yes | `"Torrential rain and rushing water"` | `Rain,Water` — *20160309_14.waterfall.n.rain.flac* |
| `254186` | Emergency Signals | Rescue and Machinery | `+0.2129` | Yes | `"Two-way radio chatter and static from rescue teams"` | `Telephone,Alarm` — *Mobile Phone Ringing Out.WAV* |
| `352230` | Emergency Signals | Rescue and Machinery | `+0.0808` | Yes | `"Two-way radio chatter and static from rescue teams"` | `Telephone,Alarm` — *old_bakelite_telephone_lift_handset.wav* |
| `209434` | Rescue and Machinery | Weather Events | `+0.2603` | Yes | `"Strong howling wind during a severe storm"` | `Fixed-wing_aircraft_and_airplane,Aircraft,Vehicle` — *avion.wav* |
| `81193` | Rescue and Machinery | Emergency Signals | `+0.0563` | Yes | `"A piercing emergency alarm ringing continuously"` | `Tools` — *metallicscratching.wav* |
| `238712` | Rescue and Machinery | Water-related Events | `+0.0449` | **No** | `"Deep turbulent water flowing rapidly"` | `Engine` — *washingmachine.wav* |
| `114237` | Explosions and Impacts | Emergency Signals | `+0.0946` | Yes | `"An ambulance or fire truck siren approaching"` | `Crack` — *Pecan2.aif* |
| `336623` | Explosions and Impacts | Weather Events | `+0.1258` | Yes | `"Rocks and soil sliding down a hillside"` | `Crushing` — *shell crunch - wide 03.wav* |
| `349269` | Explosions and Impacts | Rescue and Machinery | `+0.1274` | Yes | `"Two-way radio chatter and static from rescue teams"` | `Thump_and_thud` — *Clatter wood_06.wav* |
| `151121` | Explosions and Impacts | Emergency Signals | `-0.0347` | Yes | `"An ambulance or fire truck siren approaching"` | `Slam,Door,Domestic_sounds_and_home_sounds` — *Prison Locks and Doors 4 Door slam.wav* |

---

## 6. Clips Absent from Top-5 Predictions (2 Clips)

1. **`106098`** (`Water-related Events`, `Gurgling`, *glubber.wav*) → Predicted `Explosions and Impacts` (`+0.0428`).
2. **`238712`** (`Rescue and Machinery`, `Engine`, *washingmachine.wav*) → Predicted `Water-related Events` (`+0.0449`).

Both clips had very low top cosine similarities (`< 0.05`), indicating weak alignment with all disaster-domain prompts.

---

## 7. Common Confusion Patterns (Observed)

1. **Bidirectional `Weather Events` ↔ `Water-related Events` (4 of 15 errors):**
   - 2 `Weather Events` clips (`172605`, `339900`) predicted as `Water-related Events` via `"Torrential rain and rushing water"`.
   - 2 `Water-related Events` clips (`220303`, `82270`) predicted as `Weather Events` (`"Rocks and soil sliding down a hillside"`, `"Strong howling wind during a severe storm"`).
2. **`Emergency Signals` → `Rescue and Machinery` (2 of 15 errors):**
   - Both `254186` and `352230` (telephone/alarm clips) matched `"Two-way radio chatter and static from rescue teams"`.
3. **`Explosions and Impacts` → `Emergency Signals` / `Weather Events` / `Rescue and Machinery` (4 of 15 errors):**
   - Small impact/foley clips (`Crack`, `Crushing`, `Thump_and_thud`, `Slam`) scattered across other categories with low or negative similarity (`-0.0347` to `+0.1274`).

---

## 8. Description Performance (Top-1 Matched Descriptions)

Computed directly from the `matched_description` and `top_1_match` columns in `outputs/clap_pilot/phase3_baseline_predictions.csv`:

> **Descriptive Note:** Description-level precision below is descriptive of this small 60-clip pilot subset only; small per-description sample counts (`n = 1` to `5`) do not establish generalisable prompt performance.

**Consistently strong descriptions (≥ 80% Top-1 precision when selected, ≥ 3 clips):**
- `"People screaming in panic during an emergency"` — **5/5** (100.0%, avg sim `+0.2802`)
- `"Loud thunderclaps and heavy storm rain"` — **5/5** (100.0%, avg sim `+0.3801`)
- `"Crying and distressed shouting in the background"` — **4/4** (100.0%, avg sim `+0.2527`)
- `"A distant muffled explosion"` — **4/4** (100.0%, avg sim `+0.1516`)
- `"Heavy surging water crashing against obstacles"` — **3/3** (100.0%, avg sim `+0.1661`)
- `"A helicopter hovering overhead during a rescue"` — **3/3** (100.0%, avg sim `+0.0977`)
- `"A chainsaw or concrete saw cutting through debris"` — **3/3** (100.0%, avg sim `+0.1566`)
- `"A piercing emergency alarm ringing continuously"` — **4/5** (80.0%, avg sim `+0.1921`)

**Poorly performing / error-prone descriptions (≤ 50% Top-1 precision when selected):**
- `"Two-way radio chatter and static from rescue teams"` — **1/4** (25.0%, avg sim `+0.1437`); acted as a catch-all for telephone/clatter clips.
- `"An ambulance or fire truck siren approaching"` — **1/3** (33.3%, avg sim `+0.1792`); matched two non-siren clips (`114237`, `151121`) with low/negative similarity.
- `"Strong howling wind during a severe storm"` — **2/4** (50.0%, avg sim `+0.3585`); matched wind-sea (`82270`) and aircraft (`209434`).
- `"Torrential rain and rushing water"` — **0/2** (0.0%, avg sim `+0.2033`); caused `Weather Events` (`Rain`) to be classified as `Water-related Events`.
- `"Rocks and soil sliding down a hillside"` — **0/2** (0.0%, avg sim `+0.1167`); matched non-landslide clips (`220303`, `336623`).

---

## 9. Hypotheses for Observed Errors

1. **Prompt–taxonomy overlap between `Weather Events` and `Water-related Events`:** In `src/clap/prompts.py`, `"Torrential rain and rushing water"` belongs to `Water-related Events`, whereas `fsd50k_label_mapping.json` maps `Rain` to `Weather Events`. Rain clips (`172605`, `339900`) naturally align with that prompt.
2. **Non-disaster FSD50K proxy clips:** Because FSD50K labels are general-purpose audio tags (and *Water-related Events* and *Rescue and Machinery* rely heavily on approximate proxy labels), several pilot clips are domestic/foley recordings rather than disaster sounds — e.g., pouring wine (`220303`), pecan cracking (`114237`), shell crunching (`336623`), door slam (`151121`), washing machine (`238712`), and telephone ringing (`254186`, `352230`).
3. **Forced `argmax` without a similarity threshold or competing non-disaster prompts:** Evaluation ran without `--include-non-disaster` and without a minimum similarity threshold, forcing low-alignment clips (`sim = -0.0347`, `-0.0034`, `+0.0428`, `+0.0449`, `+0.0563`) into one of the six disaster categories.
4. **Acoustically overlapping sources:** Wind + sea (`82270`) and airplane engine (`209434`) share broadband noise characteristics with storm wind.

---

## 10. Assessment: Does This Support CLAP for SonicLens?

**Yes — as the semantic audio-matching component, with clear guardrails:**
- **75.00% Top-1** and **96.67% Top-5** zero-shot accuracy on 60 clips *without any fine-tuning*, achieving **100% (10/10)** on `Human Distress` and **80% (8/10)** on `Emergency Signals`, with **`0.094590 s/clip` warm-run audio processing and encoding time** on `cuda:0`.
- Several observed errors appear to be associated with **non-disaster FSD50K proxy clips** (wine pouring, washing machine, pecan cracking) and **overlapping prompt-taxonomy definitions** (`Rain` vs. `"Torrential rain..."`). However, this pilot evaluation is not sufficient to establish the underlying causes conclusively.
- However, CLAP **cannot** act alone as a disaster detector: cosine similarity scores are uncalibrated, low-confidence clips must be rejected, and **SELD** remains essential for event timestamps and spatial localisation.

---

## 11. Recommendations for the Next Experiment

1. **Proposed prompt-taxonomy experiments (Rain vs. Water overlap):** Do not move descriptions across categories without controlled testing; instead, test more distinct descriptions separating:
   - Heavy rainfall and thunderstorms (`Weather Events`)
   - Floodwater and rapidly flowing water (`Water-related Events`)
   - Waves and coastal surges (`Water-related Events`)
2. **Test `--include-non-disaster` and multiple similarity thresholds:** Evaluate adding competing non-disaster prompts alongside multiple candidate cosine-similarity rejection thresholds on development data (e.g., `0.10` as an experimental starting point — noting it is **not** a calibrated confidence threshold or probability) before selecting one.
3. **Refine `fsd50k_label_mapping.json` for pilot/eval:** Consider excluding noisy Foley/domestic FSD50K labels (`Slam`, `Crack`, `Crushing`, `Thump_and_thud`, `Gurgling`) or sub-filtering out `Domestic_sounds_and_home_sounds` / `Telephone` co-labels.
4. **Compare against `630k-audioset-fusion-best.pt` or multi-window segmentation:** Test whether feature fusion or multi-window aggregation improves accuracy on pilot clips longer than 10 seconds (up to 28.19 s), since `enable_fusion=False` currently uses `rand_trunc` (a single 10 s crop).
5. **Proceed to `eval` or disaster-specific validation only after prompt/threshold tuning** (never tuning on `eval`).

---

## 12. Deterministic Phase 3 Evaluation (Center-Cropped Audio & Recall@K)

> **Evaluation Run:** Real LAION-CLAP (`models/clap/630k-audioset-best.pt`, `HTSAT-tiny`, `enable_fusion=False`) with deterministic 10 s center cropping (`src/clap/encoder.py`)
>
> **Dataset:** `outputs/fsd50k_selection/pilot_manifest.csv` (`60` clips, `6` balanced categories × `10` clips, `0` missing)
>
> **Sources Analysed:** `outputs/clap_pilot/deterministic_pilot_summary.json` and `outputs/clap_pilot/deterministic_pilot_predictions.csv`
>
> **Execution Device:** `cuda:0` | **Peak GPU Memory:** `683.21 MB`

### Why Deterministic Center Cropping Was Introduced

In `laion_clap` (`enable_fusion=False`), audio waveforms longer than 10 seconds (`480,000` samples at `48 kHz`) are truncated via `rand_trunc`, which samples a random 10-second window on each call and causes non-deterministic predictions across runs on long FSD50K pilot clips (up to `28.19 s`). To make non-fusion evaluation reproducible, `CLAPEncoder._prepare_audio()` in `src/clap/encoder.py` now applies a deterministic 10-second center crop (`start = (N - 480000) // 2`) whenever `enable_fusion=False` and `N > 480,000` (leaving shorter audio unchanged and bypassing the crop when `enable_fusion=True`).

### Deterministic Metrics Summary

| Metric | Observed Value |
|---|---|
| Evaluated / Labelled clips | **60 / 60** (`0` missing) |
| Top-1 accuracy | **76.67%** (`46 / 60`) |
| Top-5 accuracy | **96.67%** (`58 / 60`) |
| Recall@1 (`R@1`) | **76.67%** |
| Recall@3 (`R@3`) | **93.33%** |
| Recall@5 (`R@5`) | **96.67%** |
| Average audio processing & encoding time (all 60 clips) | **0.0584 s / clip** (`0.05839 s`) |
| First-clip time (`clip_id=364481`, incl. warm-up) | **1.375924 s** |
| Warm-run average (clips 2–60, 59 clips) | **0.036059 s / clip** |
| Total evaluation time | **20.9708 s** (`20.970779 s`) |
| Execution device | `cuda:0` |
| Peak GPU memory (reported at CLI runtime) | `683.21 MB` |

### Per-Category Top-1 Accuracy & Prediction Distribution

| SonicLens Category | Clips | Top-1 Correct | Top-1 Accuracy | Predicted Count |
|---|---:|---:|---:|---:|
| **Human Distress** | 10 | 10 | **100.0%** | 10 |
| **Emergency Signals** | 10 | 8 | **80.0%** | 11 |
| **Rescue and Machinery** | 10 | 8 | **80.0%** | 11 |
| **Water-related Events** | 10 | 7 | **70.0%** | 10 |
| **Weather Events** | 10 | 7 | **70.0%** | 11 |
| **Explosions and Impacts** | 10 | 6 | **60.0%** | 7 |
| **Overall** | **60** | **46** | **76.67%** | **60** |

The `14` misclassified `clip_id`s in `deterministic_pilot_summary.json` are `220303`, `82270`, `106098` (`Water-related Events`), `172605`, `273999`, `339900` (`Weather Events`), `254186`, `352230` (`Emergency Signals`), `209434`, `238712` (`Rescue and Machinery`), and `114237`, `336623`, `349269`, `151121` (`Explosions and Impacts`). All cosine similarity limitations and FSD50K proxy-label caveats from Sections 1 and 9 still apply.

### Comparison: Historical Random-Crop Baseline vs. Deterministic Center-Crop Run

| Aspect | Historical Baseline (`phase3_baseline_*`) | Deterministic Run (`deterministic_pilot_*`) |
|---|---|---|
| Audio truncation (`> 10 s`, non-fusion) | `laion_clap` `rand_trunc` (random crop) | `CLAPEncoder._prepare_audio()` center crop |
| Top-1 accuracy | `75.00%` (`45 / 60`) | `76.67%` (`46 / 60`) |
| Top-5 accuracy | `96.67%` (`58 / 60`) | `96.67%` (`58 / 60`) |
| Recall@K (`R@1 / R@3 / R@5`) | Not recorded in JSON | `76.67% / 93.33% / 96.67%` |
| Misclassified clips | `15` | `14` (`Rescue and Machinery` `7/10` → `8/10`) |
| Avg per-file / Total eval time | `0.171981 s` / `45.106289 s` | `0.05839 s` / `20.970779 s` |

> **Comparison Note:** These two runs are **not** directly controlled A/B experiments: they were executed at different times with updated evaluation code (`src/clap/encoder.py` deterministic center cropping and `src/clap/inference.py` `labeled_count` + `recall_at_k` reporting) and different warm-up/system conditions.

### Implementation & Output References

- **Output files (preserved separately from `phase3_baseline_*`):**
  - `outputs/clap_pilot/deterministic_pilot_summary.json`
  - `outputs/clap_pilot/deterministic_pilot_predictions.csv`
- **Code & CLI:** `scripts/run_clap_pilot_eval.py`, `src/clap/inference.py`, `src/clap/encoder.py`
