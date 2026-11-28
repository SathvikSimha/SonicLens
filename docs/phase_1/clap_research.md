# Phase 1 — CLAP Research

> **Owner:** Member 2 — CLAP Research
> **Status:** Completed (Phase 1 Research & Documentation)
> **Phase:** 1 (Research only — no model downloads, training, or implementation)

> [!NOTE]
> This document separates **verified technical facts** (from official LAION-CLAP documentation and the research paper) from **SonicLens design proposals**. Details not explicitly confirmed in the consulted sources are marked as **requiring verification**.

---

## 1. CLAP Fundamentals

### What is CLAP?

**CLAP** (**Contrastive Language-Audio Pretraining**) is a multimodal machine learning framework that learns a **shared embedding space** for audio signals and natural-language text descriptions. Rather than training a classifier on a fixed set of discrete class labels, CLAP learns to align paired audio recordings and text captions so that semantically matching audio and text lie close together in the shared vector space.

### Why Audio-Text Alignment is Useful

Traditional supervised audio classification models can only recognise categories present in their fixed training label set. By aligning audio with free-form natural language:

- **Open-vocabulary / zero-shot classification:** New sound categories can be queried at inference time simply by writing text descriptions, without retraining the model.
- **Semantic richness:** Natural-language descriptions capture context (e.g., *"people shouting for help outdoors"* vs. *"emergency siren wailing in the distance"*) rather than relying solely on single-word tags.
- **Rapid prototyping for disaster response:** Curated disaster-specific text prompts can be tested before a large, fully labelled disaster-audio dataset exists.

### Shared Embedding Space

Both modalities are projected into a common $D$-dimensional vector space (typically L2-normalised):

- An **audio encoder** maps an audio recording (via its time-frequency representation, such as a log-Mel spectrogram) to an audio embedding $\mathbf{a} \in \mathbb{R}^D$.
- A **text encoder** maps a text description to a text embedding $\mathbf{t} \in \mathbb{R}^D$.
- Projection heads align both encoders to the same dimensionality $D$ so they can be directly compared.

---

## 2. Architecture

### Dual-Encoder Design

LAION-CLAP follows a **dual-encoder** architecture (Wu et al., 2023):

1. **Audio Encoder:**
   - Converts input audio waveforms into log-Mel spectrograms and extracts deep acoustic representations.
   - LAION-CLAP evaluates two primary audio backbone families:
     - **HTSAT (Hierarchical Token-Semantic Audio Transformer):** A Swin-Transformer-based architecture that splits the log-Mel spectrogram into patches and applies shifted-window self-attention to capture both local spectral-temporal details and global context.
     - **PANNs (Pretrained Audio Neural Networks):** CNN-based architectures (e.g., ResNet/CNN14 variants) originally trained on AudioSet.
   - **Attentional Feature Fusion (in fusion-enabled variants):** Fusion-enabled LAION-CLAP models use a distinct input-processing path that adaptively blends global clip-level features and local segment-level features to handle variable-length audio clips within model constraints. Variable-length support does not imply unlimited audio duration.

2. **Text Encoder:**
   - Processes natural-language captions or keyword-derived prompts into semantic text representations.
   - LAION-CLAP uses **RoBERTa** (Robustly Optimized BERT Approach) as a primary text encoder option (alongside BERT-based baselines explored in the paper).

### Contrastive Learning

During training on paired $(\text{audio}_i, \text{text}_i)$ examples in a batch of size $N$:

- Matching pairs $(\mathbf{a}_i, \mathbf{t}_i)$ are treated as **positive pairs** and pulled closer together.
- Non-matching pairs $(\mathbf{a}_i, \mathbf{t}_j)$ for $i \neq j$ are treated as **negative pairs** and pushed apart.
- The model optimises a **symmetric cross-entropy contrastive loss** over the $N \times N$ similarity matrix of normalised audio and text embeddings.

### Cosine Similarity and Its Interpretation

Given an L2-normalised audio embedding $\hat{\mathbf{a}}$ and text embedding $\hat{\mathbf{t}}$, their similarity is measured using **cosine similarity**:

$$\text{sim}(\hat{\mathbf{a}}, \hat{\mathbf{t}}) = \frac{\mathbf{a} \cdot \mathbf{t}}{\|\mathbf{a}\| \, \|\mathbf{t}\|} = \hat{\mathbf{a}}^\top \hat{\mathbf{t}} \in [-1, 1]$$

- Values closer to **+1** indicate stronger alignment between the audio clip and the text description.
- Values near **0** indicate weak or negligible alignment.
- Values toward **-1** indicate negative alignment in the learned embedding space, not necessarily semantic opposition.

### Zero-Shot Audio Classification

To classify an unknown audio segment against $K$ candidate disaster descriptions $\{T_1, T_2, \dots, T_K\}$ without task-specific training:

1. Encode the audio segment once to obtain $\hat{\mathbf{a}}$.
2. Encode each candidate text description $T_k$ to obtain $\{\hat{\mathbf{t}}_1, \dots, \hat{\mathbf{t}}_K\}$.
3. Compute the cosine similarity $s_k = \hat{\mathbf{a}}^\top \hat{\mathbf{t}}_k$ for each description.
4. Rank the candidate descriptions by similarity score (optionally applying a temperature-scaled softmax, noting that softmax outputs are only relative to the supplied candidate prompt set and are not calibrated probabilities).

---

## 3. LAION-CLAP

### Project Overview and Official Repository

- **Official Repository:** `LAION-AI/CLAP` on GitHub (`https://github.com/LAION-AI/CLAP`).
- **PyPI Package:** `laion-clap` (`https://pypi.org/project/laion-clap/`).
- **Reference Paper:** Wu et al., *"Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation"* (ICASSP 2023, arXiv:2211.06687).

### Documented Model / Checkpoint Variants

According to the official `LAION-AI/CLAP` documentation, the following pretrained checkpoints are documented:

| Checkpoint File | Domain / Intended Use | Fusion | Notes |
|---|---|---|---|
| `630k-audioset-best.pt` | General audio (< 10 s) | `enable_fusion=False` | Default non-fusion checkpoint in `laion_clap` |
| `630k-best.pt` | General audio (< 10 s) | `enable_fusion=False` | Trained on LAION-Audio-630k |
| `630k-audioset-fusion-best.pt` | General audio (variable-length) | `enable_fusion=True` | Default fusion checkpoint in `laion_clap` |
| `630k-fusion-best.pt` | General audio (variable-length) | `enable_fusion=True` | Variable-length feature fusion |
| `music_audioset_epoch_15_esc_90.14.pt` | Music + general audio | Check docs before loading | Trained on music + AudioSet + LAION-Audio-630k |
| `music_speech_epoch_15_esc_89.25.pt` | Music & speech | Check docs before loading | Uses a larger audio encoder |
| `music_speech_audioset_epoch_15_esc_89.98.pt` | Music, speech & general audio | Check docs before loading | Trained on music + speech + AudioSet + LAION-Audio-630k |

> **Important:** The `enable_fusion` and `amodel` (e.g., `HTSAT-base`, `HTSAT-tiny`) arguments passed to `laion_clap.CLAP_Module` must match the selected checkpoint, otherwise a structural mismatch error occurs. Exact checkpoint-specific `amodel` mappings and embedding dimensions **require verification** against the checkpoint release notes before Phase 2 implementation.

### Supported Audio Formats and Input Requirements

- **Sample Rate:** LAION-CLAP models expect **48,000 Hz (48 kHz)** audio (e.g., `librosa.load(f, sr=48000)`).
- **Channels:** **Mono** audio is used during LAION-CLAP preprocessing.
- **Audio Formats:** In practice, `laion_clap` relies on `librosa` and `soundfile` for decoding (commonly `.wav` and `.flac` are shown in official examples; support for compressed formats like `.mp3` depends on the local `libsndfile`/backend codecs and **requires verification** in the target environment).
- **Duration:** Non-fusion checkpoints are documented for clips **< 10 seconds**, whereas fusion-enabled checkpoints use a distinct feature-fusion input-processing path for variable-length inputs (which still does not imply unlimited duration). Exact truncation, padding, and maximum duration thresholds per checkpoint **require verification**.

### High-Level Inference Workflow (Conceptual — Not Implemented in Phase 1)

At a high level, the documented `laion_clap` Python workflow consists of:

1. Instantiate `laion_clap.CLAP_Module(enable_fusion=..., device=...)` (with matching `amodel` if required).
2. Load a pretrained checkpoint via `model.load_ckpt(...)`.
3. Extract audio embeddings from files (`get_audio_embedding_from_filelist(...)`) or in-memory arrays (`get_audio_embedding_from_data(...)` — exact signature **requires verification** before Phase 2).
4. Extract text embeddings from candidate prompts (`get_text_embedding(...)`).
5. Compute cosine similarity between audio and text embeddings.

### Dependencies and Installation Considerations (Not Installed in Phase 1)

Based on the PyPI `laion-clap` `pyproject.toml` metadata, documented dependencies include:

- **Core / Audio:** `numpy` (`>= 1.23.5, < 2.0.0` in PyPI metadata — note potential conflict with NumPy 2.x environments), `scipy` (`>= 1.15.0`), `librosa`, `torchlibrosa`, `soundfile`, `llvmlite`, `scikit-learn`.
- **Text / Utilities / Logging:** `ftfy`, `braceexpand`, `webdataset`, `wget`, `wandb`.
- **Deep Learning:** `torch` (PyTorch must be installed separately for the target CPU or CUDA platform).

> **Note for SonicLens:** The current `E:\SonicLens\.venv` environment has `numpy 2.2.6`. Because `laion-clap`'s PyPI metadata specifies `numpy < 2.0.0`, dependency compatibility **requires verification** before installing `laion-clap` in Phase 2.

---

## 4. CLAP vs. CLIP

| Aspect | CLIP (Contrastive Language-Image Pretraining) | CLAP (Contrastive Language-Audio Pretraining) |
|---|---|---|
| **Modalities** | Vision (images) + Text | Audio (sound/waveforms) + Text |
| **Input Representation** | 2D RGB pixel grids | 1D waveforms converted to 2D time-frequency spectrograms (log-Mel) |
| **Temporal Nature** | Static spatial snapshots | Time-varying acoustic events of variable duration |
| **Relevance to SonicLens** | Not applicable to acoustic sensing | Directly enables semantic matching of environmental and disaster audio against natural-language descriptions |

**Why CLAP is relevant to SonicLens:** Acoustic sensing can complement visual monitoring in disaster environments where smoke, darkness, or debris may limit visibility. CLAP provides a mechanism for zero-shot semantic matching of environmental and disaster-related audio against natural-language descriptions, though its effectiveness compared to other sensing modalities depends on acoustic conditions and requires empirical evaluation.

---

## 5. SonicLens Disaster-Response Application (Proposed)

> [!IMPORTANT]
> The following describes **proposed SonicLens system behaviour** for future phases, not implemented functionality.

In SonicLens, CLAP is proposed to act as the **semantic classification engine**:

1. Incoming audio segments (preprocessed to the checkpoint's required mono 48 kHz format) are encoded into audio embeddings.
2. Curated disaster-response text descriptions (e.g., distress calls, emergency sirens, structural collapse, falling debris, rushing floodwater, rescue machinery) are encoded into text embeddings.
3. Cosine similarity scores rank which disaster-related descriptions best match each audio segment.

Illustrative candidate descriptions are documented separately in [initial_disaster_audio_descriptions.md](initial_disaster_audio_descriptions.md). Those descriptions are **proposed examples only**, not a finalised taxonomy or validated dataset.

---

## 6. Limitations

1. **Similarity scores are not calibrated probabilities:** Raw cosine similarity values (and even softmax-normalised scores over a candidate prompt set) reflect relative alignment within the chosen prompt list, not true posterior probabilities of event occurrence.
2. **Prompt sensitivity:** Matching accuracy depends heavily on how text descriptions are phrased (e.g., *"a person screaming for help"* vs. *"human distress shout"*). Prompt engineering and ensembling are typically needed.
3. **Background noise and overlapping sounds:** Real disaster scenes contain simultaneous overlapping sources (wind, rain, machinery, voices), which can dilute or distort a single clip-level audio embedding.
4. **No precise timestamps or spatial localisation:** Standard CLAP produces clip/segment-level semantic embeddings. It does **not** independently output fine-grained event onset/offset timestamps or spatial direction of arrival (DOA / azimuth / elevation).
5. **Why SELD remains a separate component in SonicLens:** Because CLAP answers *"what is happening semantically?"* while **SELD (Sound Event Localization and Detection)** answers *"when and from which direction/location?"*, SonicLens keeps SELD as a dedicated, separate component and fuses both outputs in the future integration layer.

---

## 7. Technical Considerations for SonicLens Preprocessing

- **Verify checkpoint requirements before preprocessing:** Always inspect the target CLAP checkpoint's expected sample rate, channel count, and maximum clip duration before configuring the preprocessing pipeline.
- **Mono for CLAP vs. Multichannel for SELD:** LAION-CLAP expects **mono** audio (typically 48 kHz), whereas SELD requires **multichannel spatial audio** (e.g., microphone array or Ambisonics).
- **Never irreversibly downmix:** As already enforced in `src/audio_processing/preprocessing_demo.py`, SonicLens must preserve original multichannel recordings for SELD and generate a **separate mono derivative** when preparing inputs for CLAP.
- **Do not assume a single audio configuration fits all models:** Sample rates (e.g., 48 kHz vs. 16 kHz/24 kHz) and channel layouts must be managed per downstream model.

---

## 8. Unverified Details Requiring Follow-Up Before Phase 2

- Exact `amodel` string (`HTSAT-tiny` vs. `HTSAT-base`) required by each individual LAION-CLAP release checkpoint.
- Exact embedding dimension $D$ and maximum input duration / truncation behaviour per checkpoint.
- Exact signature and input shape expectations of `get_audio_embedding_from_data(...)`.
- Compatibility of `laion-clap` (`numpy < 2.0.0` constraint) with the project's Python 3.10 / NumPy 2.x virtual environment.
- Exact audio format decoding behaviour for non-WAV formats (e.g., MP3, OGG) on Windows without FFmpeg.

---

## 9. References

1. Wu, Y., Chen, K., Zhang, T., Hui, Y., Berg-Kirkpatrick, T., & Dubnov, S. (2023). *Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation*. ICASSP 2023. https://arxiv.org/abs/2211.06687
2. LAION-AI. *CLAP Official GitHub Repository*. https://github.com/LAION-AI/CLAP
3. LAION-AI. *laion-clap on PyPI*. https://pypi.org/project/laion-clap/
4. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. ICML 2021. https://arxiv.org/abs/2103.00020
