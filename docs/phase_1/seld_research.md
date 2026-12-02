# Phase 1 — SELD Research

> **Owner:** Member 3 — SELD Research  
> **Project:** SonicLens: Open-Vocabulary Sound Event Detection and Spatial Localization  
> **Status:** Phase 1 — Research & Documentation Complete (No SELD model implemented, trained, or evaluated yet)  
> **Document:** `docs/phase_1/seld_research.md`

> [!NOTE]
> This document strictly distinguishes between:
> - **Verified Facts:** Technical specifications, architectures, and dataset formats confirmed from official DCASE documentation, STARSS23 documentation, peer-reviewed papers, and existing SonicLens repository files.
> - **Proposed Decisions:** Architectural and workflow proposals for SonicLens based on Phase 1 research.
> - **Pending Verification:** Implementation details, hardware benchmarks, and compatibility checks that must be confirmed before Phase 2 coding begins.

---

## 1. Introduction to SELD

### What is SELD?

**Sound Event Localization and Detection (SELD)** is a joint machine learning task in computational auditory scene analysis that simultaneously answers three questions about an acoustic scene:

1. **What** sound events are occurring? *(Sound Event Classification / Recognition)*
2. **When** do those sound events start and end? *(Temporal Detection — Onset and Offset)*
3. **Where** are those sound events coming from in 3D space? *(Spatial Localization / Direction of Arrival)*

Before SELD was formulated as a unified task (notably popularized by Adavanne et al., 2018/2019), **Sound Event Detection (SED)** and **Direction of Arrival (DOA) estimation** were typically solved by two separate, independent pipelines. Separating them created a major limitation: when two different sounds occurred at the same time (for example, a siren and a person shouting), a separate SED system knew *what* was happening and a separate DOA system knew *which directions* had acoustic energy, but neither could reliably associate *which sound came from which direction*. SELD solves this by jointly learning temporal event activity and spatial trajectories in a single model.

### Why is SELD Required in SonicLens?

As documented in [docs/project_overview.md](../project_overview.md) and [docs/phase_1/clap_research.md](clap_research.md), SonicLens combines **CLAP** (Contrastive Language-Audio Pretraining) with **SELD**:

- **CLAP** provides *open-vocabulary semantic understanding*—it can match an audio clip against natural-language descriptions such as *"a person shouting loudly for help"* or *"concrete and rubble crashing down"*. However, standard CLAP operates on **mono** audio clips and outputs **clip-level** similarity scores; it does **not** tell responders the exact start/end timestamps of events or the direction from which a sound originated.
- **SELD** fills this exact gap. By processing **multi-channel spatial audio**, SELD tracks *when* sound events occur over time and *where* (azimuth and elevation) they originate relative to the microphone array.

### Difference Between Sound Event Detection (SED) and Sound Event Localization (SEL)

| Dimension | Sound Event Detection (SED) | Sound Event Localization (SEL) | Joint SELD |
|---|---|---|---|
| **Core Question** | *What* is happening and *when*? | *Where* is the sound coming from? | *What* is happening, *when*, and *where*? |
| **Input Requirement** | Mono or single-channel audio is sufficient | Multi-channel spatial audio (e.g., FOA or microphone array) | Multi-channel spatial audio |
| **Typical Output** | Class label + onset/offset timestamps | Azimuth ($\phi$), elevation ($\theta$), or 3D unit vector $(x, y, z)$ | Class-associated temporal activity + spatial trajectory per event |
| **Failure Mode Alone** | Cannot guide responders to a physical direction | Cannot distinguish a survivor shouting from falling debris or machinery | Resolves both identity and direction simultaneously (up to model capacity) |

### Real-World Applications

- **Disaster Response and Search & Rescue (SonicLens primary focus):** Locating trapped survivors shouting for help behind rubble, smoke, or darkness where cameras fail; detecting secondary structural collapses, falling debris, emergency sirens, or approaching rescue vehicles.
- **Smart Surveillance & Public Safety:** Detecting and localizing gunshots, glass breaking, alarms, or distress calls in urban environments.
- **Autonomous Robotics & Drones:** Enabling robots to orient toward human voices or hazards outside their visual field of view.
- **Assistive Hearing & Smart Environments:** Spatializing alerts (doorbells, knocks, alarms) for hearing-impaired users or acoustic scene monitoring in smart buildings.

---

## 2. Sound Event Detection (SED)

### Definition of SED

**Sound Event Detection (SED)** is the task of automatically identifying the presence of specific acoustic event classes within a continuous audio stream and determining their temporal boundaries (start time and end time). Unlike simple *audio tagging* (which only outputs whether a sound occurred somewhere in a clip), SED provides **time-localized** predictions.

### How Sound Events Are Detected

In modern deep learning-based SED systems, continuous audio is processed in short, overlapping or consecutive time windows:

1. **Time-Frequency Conversion:** The raw 1D audio waveform is transformed into a 2D representation—most commonly a **log-Mel spectrogram** via the Short-Time Fourier Transform (STFT)—which shows how acoustic energy is distributed across frequencies over time.
2. **Feature Encoding:** Convolutional and recurrent layers extract spectral patterns (such as the harmonic structure of a human voice or the sweeping pitch of a siren) and track how they evolve across consecutive time frames.
3. **Frame-Wise Classification:** A classification head outputs a probability (or activity score) for each target sound class at every discrete time frame.

### Frame-Wise Sound Event Predictions

Rather than making one prediction for a 10-second or 60-second recording, an SED model produces a **frame-wise activity matrix** of shape $(T, C)$, where:
- $T$ is the number of discrete time frames (for example, in the DCASE STARSS23 standard, each frame corresponds to **100 ms**, i.e., 10 frames per second).
- $C$ is the number of target sound classes.
- Each cell $(t, c)$ contains a continuous confidence score (typically between $0$ and $1$ after a sigmoid activation, since multiple classes can be active simultaneously in **polyphonic** audio).

### Onset and Offset Timestamps

To convert frame-wise probabilities into human-readable event timestamps:

- **Thresholding:** A decision threshold $\tau$ (e.g., $\tau = 0.5$) is applied to each class's frame-wise probability curve. Frames above $\tau$ are marked as **active** ($1$), and frames below $\tau$ are marked as **inactive** ($0$).
- **Onset:** The timestamp where a class transitions from inactive ($0$) to active ($1$).
- **Offset:** The timestamp where a class transitions from active ($1$) back to inactive ($0$).
- **Post-processing (smoothing):** Short spurious spikes or brief dropouts are often filtered using median filtering or minimum-duration rules.

### Example: Detecting a Person Shouting for Help

Consider a 10-second disaster-zone recording sampled into 100 ms frames ($T = 100$ frames):
- From $t = 0.0\text{ s}$ to $t = 2.3\text{ s}$ (frames 0–22), only low wind noise is present; the distress/speech class probability stays near $0.08$.
- At $t = 2.4\text{ s}$ (frame 24), a trapped survivor shouts *"Help!"*; the class probability rises above $\tau = 0.5$ (e.g., $0.87$). This marks the **onset** at `2.4 s`.
- The shout continues until $t = 4.1\text{ s}$ (frame 41), after which the probability drops below $0.5$. This marks the **offset** at `4.1 s`.
- **Resulting SED output:** Event = `Human Speech / Shout`, Onset = `2.4 s`, Offset = `4.1 s`.

---

## 3. Sound Event Localization (SEL)

### Definition of SEL

**Sound Event Localization (SEL)** is the task of estimating the physical spatial origin of a sound source relative to a sensor or microphone array. In far-field acoustic monitoring (such as DCASE SELD tasks), localization is most commonly expressed as **Direction of Arrival (DOA)**—the 3D angle from which the acoustic wavefront reaches the microphones.

### How Sound Direction Is Estimated

A single microphone cannot determine where a sound came from because it only measures scalar air pressure at one point. SEL requires **multiple microphones** (or a spatial microphone capsule) positioned with known geometry. Sound direction is estimated from physical cues between channels:

1. **Inter-Channel Time Difference (ITD) / Phase Difference (IPD):** Because sound travels at finite speed ($\approx 343\text{ m/s}$ in air), a wavefront reaches microphones closer to the source slightly earlier than microphones farther away. Measuring phase differences across frequencies or computing Generalized Cross-Correlation with Phase Transform (GCC-PHAT) reveals the arrival angle.
2. **Inter-Channel Level Difference (ILD) & Directional Patterns:** Depending on microphone spacing, shadowing, or directional capsules (such as First-Order Ambisonics), amplitude ratios between channels vary with source direction.
3. **Acoustic Intensity Vectors (IV):** In First-Order Ambisonics (FOA), combining the omnidirectional pressure channel ($W$) with the three orthogonal particle-velocity/dipole channels ($X, Y, Z$) directly yields a 3D energy-flux vector pointing toward (or opposite to) the dominant sound source at each time-frequency bin.

### Azimuth and Elevation

Direction of Arrival in 3D space is represented using spherical coordinates around the microphone array:

- **Azimuth ($\phi$):** The horizontal angle in the plane parallel to the ground, typically spanning $[-180^\circ, +180^\circ]$ (where $0^\circ$ is directly in front of the array, $+90^\circ$ is to the left or right depending on convention, and $\pm 180^\circ$ is directly behind).
- **Elevation ($\theta$):** The vertical angle above or below the horizontal plane, typically spanning $[-90^\circ, +90^\circ]$ (where $0^\circ$ is level with the array, $+90^\circ$ is directly overhead, and $-90^\circ$ is directly below).

> [!NOTE]
> Because angles wrap around at $\pm 180^\circ$ (causing discontinuities during neural network regression), modern SELD models—including the DCASE baseline—predict **3D Cartesian unit vectors** $(x, y, z)$ on the unit sphere rather than raw $(\phi, \theta)$ angles, and convert back to azimuth and elevation during post-processing:
> $$\phi = \operatorname{atan2}(y, x), \qquad \theta = \operatorname{asin}(z)$$
> (Exact axis sign conventions depend on the coordinate system used by the recording format, such as ACN/SN3D in FOA.)

### Importance of Spatial Audio Information in SonicLens

In a disaster zone, knowing *"someone is shouting for help"* is only half of what rescue teams need. Knowing *"someone is shouting for help at azimuth $-45^\circ$ (front-right), elevation $-15^\circ$ (below ground/rubble level)"* allows first responders to:
- Rapidly narrow the physical search sector in zero-visibility conditions (smoke, darkness, collapsed interiors).
- Distinguish a nearby hazard (e.g., falling debris at $+10^\circ$) from distant background sirens (e.g., $-150^\circ$).
- Track moving sources over time (e.g., an approaching rescue vehicle or shifting landslide).

---

## 4. Temporal Sound Event Detection

### How the System Identifies When a Sound Starts and Ends

Continuous audio recordings do not arrive pre-sliced around individual events. Temporal detection works by:
1. **Sliding-Window / Frame Processing:** Breaking the audio into fixed-hop frames (e.g., 20 ms–40 ms STFT frames, aggregated or pooled to **100 ms** output frames in DCASE SELD).
2. **Temporal Context Modeling:** Using recurrent layers (GRU/LSTM) or attention mechanisms so the model evaluates each frame in the context of preceding and following frames—preventing a brief pause between words in a shout from splitting one event awkwardly, or distinguishing a sudden impact from sustained noise.
3. **Boundary Extraction:** Converting continuous per-frame confidence scores into discrete `(onset, offset)` intervals via thresholding and optional temporal smoothing.

### Onset, Offset, and Frame-Level Predictions

- **Frame-level predictions** give fine-grained temporal resolution (e.g., every 0.1 seconds), which is essential when multiple events overlap partially in time (e.g., a siren starts at `1.0 s`, a shout overlaps from `2.4 s` to `4.1 s`, and debris falls at `3.8 s`).
- **Onset** ($t_{\text{onset}}$) and **Offset** ($t_{\text{offset}}$) summarize contiguous active frames into actionable event intervals for downstream logging and alerting.

### How Temporal Information Can Be Represented in SonicLens

**[PROPOSED]** For SonicLens's future integration layer (`src/integration/`), temporal SELD outputs can be represented as structured event records per audio stream/chunk:

```json
{
  "event_id": "evt_001",
  "seld_class": "speech_or_distress_candidate",
  "clap_label": "A person shouting loudly for help",
  "onset_sec": 2.4,
  "offset_sec": 4.1,
  "azimuth_deg": -45.0,
  "elevation_deg": -15.0,
  "confidence": 0.87
}
```

> [!NOTE]
> The JSON schema above is a **proposed** SonicLens interface for Phase 2/3 integration design; no `src/seld/` or `src/integration/` code exists in Phase 1.

---

## 5. SELD Architecture

### Overview and Data Flow

The standard deep-learning SELD architecture—introduced as **SELDnet** by Adavanne et al. (2018/2019) and modernized in the **DCASE 2023 Task 3 Baseline**—processes multi-channel spatial audio features through a **Convolutional Recurrent Neural Network (CRNN)** backbone to jointly output event activity and spatial direction.

```mermaid
flowchart LR
    A["Multi-Channel Audio Input (4ch FOA or MIC)"] --> B["Audio Preprocessing (Resample 24 kHz, Segment)"]
    B --> C["Spatial Feature Extraction (Log-Mel + IV / SALSA-Lite)"]
    C --> D["CNN Backbone (2D Conv + Pooling + BatchNorm)"]
    D --> E["RNN / Temporal Modeling (Bidirectional GRU + Attention)"]
    E --> F["Fully Connected / Output Heads"]
    F --> G["SED Output (Frame-wise Class Activity)"]
    F --> H["SEL Output (3D Cartesian DOA x,y,z / Multi-ACCDOA)"]
```

### Component-by-Component Breakdown

1. **Audio Input:**
   - Multi-channel spatial audio (typically 4 channels: either **First-Order Ambisonics [FOA]** or **4-channel Tetrahedral Microphone Array [MIC]**).
   - Preserving all channels without downmixing is mandatory; downmixing destroys spatial phase and intensity cues.

2. **Audio Preprocessing:**
   - Resampling to the model's expected sample rate (e.g., **24 kHz** for STARSS23 / DCASE 2023 baseline).
   - Segmenting long recordings into fixed-length chunks (e.g., a few seconds per training/inference window) and applying feature normalization (zero mean, unit variance per feature channel).

3. **Feature Extraction:**
   - Computes 2D time-frequency representations per channel using **STFT** and **log-Mel filterbanks** (capturing *spectral content* for event recognition).
   - Computes **spatial features** alongside log-Mel spectrograms:
     - For **FOA:** **Acoustic Intensity Vectors (IVs)** along the $X, Y, Z$ axes (typically 4 log-Mel channels + 3 IV channels = **7 input feature channels**).
     - For **MIC:** **SALSA-Lite** (normalized inter-channel phase differences stacked with log-linear/log-Mel spectrograms) or **GCC-PHAT** sequences.

4. **CNN (Convolutional Neural Network):**
   - Applies 2D convolutional blocks (convolution + BatchNorm + ReLU/activation + max-pooling along frequency and/or time) across the stacked `(channels, time_frames, freq_bins)` tensor.
   - Extracts shift-invariant local spectro-temporal and inter-channel spatial patterns, while reducing frequency dimensionality via pooling.

5. **RNN (Recurrent Neural Network):**
   - Reshapes the CNN output into a sequence of feature vectors over time frames and passes them through **Bidirectional Gated Recurrent Units (Bi-GRUs)** (and in modern DCASE baselines, optional **Multi-Head Self-Attention** layers).
   - Learns long-range temporal dependencies—tracking how an event begins, sustains, moves in space, and ends.

6. **CRNN Architecture (Combined):**
   - Stacks the CNN feature extractor directly before the RNN sequence modeler, combining local spectral-spatial feature extraction with temporal sequence modeling.

7. **Sound Event Classification Output (SED) & Sound Localization Output (SEL):**
   - **Original SELDnet (Dual-Branch):** Two parallel fully connected branches—one with sigmoid outputs for frame-wise multi-label SED, and one with `tanh` outputs for 3D Cartesian DOA $(x, y, z) \in [-1, 1]^3$ per class.
   - **Modern DCASE Baseline (Multi-ACCDOA):** Unifies SED and DOA into a single **Activity-Coupled Cartesian DOA** vector per class and track, where the **vector length (L2 norm)** represents event activity confidence and the **vector direction** represents the 3D DOA $(x, y, z)$. Using multiple tracks (e.g., 3 tracks per class with Auxiliary Duplicating Permutation Invariant Training, ADPIT), Multi-ACCDOA can detect and localize **multiple overlapping sources of the same class** simultaneously (e.g., two people shouting at the same time from different directions).

---

## 6. CRNN Architecture

### What is a CRNN?

A **Convolutional Recurrent Neural Network (CRNN)** is a hybrid neural architecture that connects **Convolutional Neural Network (CNN)** layers in series with **Recurrent Neural Network (RNN)** layers (such as GRU or LSTM), followed by task-specific linear/fully connected output layers.

### Why Are CNN and RNN Combined?

Audio spectrograms are 2D grids where the two axes have fundamentally different physical meanings:
- **Frequency axis:** Captures harmonic structure, pitch, timbre, and inter-channel spatial cues at a given moment.
- **Time axis:** Captures how sounds evolve, repeat, start, stop, and move across space.

Neither CNNs nor RNNs alone handle both axes optimally in lightweight models:
- A pure CNN has a fixed local receptive field and struggles to model long-duration temporal context across seconds of audio without becoming very deep.
- A pure RNN struggles to process raw high-dimensional frequency bins efficiently and lacks translation invariance along frequency.

Combining them lets each specialize: **CNN for local spectral-spatial pattern extraction**, **RNN for temporal sequence modeling**.

### Role of CNN in Feature Extraction

- Scans local patches of `(time, frequency)` across all input feature channels simultaneously.
- Learns filters sensitive to acoustic signatures (e.g., siren harmonics, percussive debris impacts) **and** cross-channel spatial relationships (e.g., intensity vector signs or phase differences).
- Compresses the frequency dimension via pooling layers into compact frame-level embeddings, while downsampling or aligning the time axis to the target output frame rate (e.g., 100 ms per frame).

### Role of RNN in Learning Temporal Relationships

- Receives the sequence of frame-level embeddings from the CNN.
- Uses gated memory cells (typically **Bidirectional GRUs** in SELDnet) to propagate context forward and backward across time frames.
- Smooths frame-level predictions, bridges brief acoustic dips during an ongoing event, and tracks smooth spatial trajectories of moving sound sources.

### How CRNN Can Be Used in SELD (and Its Critical Limitation)

> [!IMPORTANT]
> **A CRNN alone does NOT automatically perform sound localization.**
> If you feed a standard CRNN a **mono** log-Mel spectrogram and train it only with class labels, it will only perform **SED** (or audio tagging)—it has no way to know where a sound came from.

For a CRNN to perform **SELD**, three specific requirements must be met:
1. **Multi-channel spatial input:** The input audio must preserve directional cues (e.g., 4-channel FOA or MIC array, never downmixed to mono).
2. **Spatial feature engineering (or phase-preserving inputs):** Features must expose inter-channel differences—such as **Intensity Vectors (FOA)**, **SALSA-Lite / GCC-PHAT (MIC)**, or raw magnitude + phase spectrograms—so the CNN layers can actually observe directional information.
3. **Spatial supervision & localization outputs:** The network must include localization regression heads (such as dual-branch DOA or **Multi-ACCDOA** 3D Cartesian vectors) trained with spatial loss functions against ground-truth DOA annotations.

---

## 7. DCASE SELD Baseline

### What is DCASE?

**DCASE** (**Detection and Classification of Acoustic Scenes and Events**) is the premier international research challenge and workshop series for computational audio analysis (`https://dcase.community/`). Since 2019, **DCASE Task 3** has been the standard global benchmark for **Sound Event Localization and Detection (SELD)**, providing standardized datasets, evaluation metrics, and open-source baseline implementations.

### What is the DCASE SELD Baseline?

For **DCASE 2023 Task 3** (*Sound Event Localization and Detection Evaluated in Real Spatial Sound Scenes*), the official audio-only baseline is maintained in the GitHub repository **`sharathadavanne/seld-dcase2023`** (`https://github.com/sharathadavanne/seld-dcase2023`). (Track B also provides an audio-visual baseline at `sony/audio-visual-seld-dcase2023`, though SonicLens currently focuses on audio-only SELD.)

### Architecture and Working Process

- **Model Backbone:** **SELDnet** (CRNN) implemented in **PyTorch**, combining 2D CNN blocks, Bidirectional GRU layers, and Multi-Head Self-Attention (MHSA) blocks, mapping to **Multi-ACCDOA** output tracks.
- **Supported Spatial Inputs:**
  - **FOA:** Extracts **log-Mel spectrograms + Intensity Vectors (IVs)** across the 4 Ambisonics channels.
  - **MIC:** Extracts **log-Mel spectrograms + SALSA-Lite** (or GCC-PHAT) features across the 4 tetrahedral microphone channels.
- **Output Format (Multi-ACCDOA):** Predicts up to 3 overlapping tracks per class per 100 ms frame, where each track is a 3D Cartesian vector $(x, y, z)$. If a vector's magnitude $\|v\|_2$ exceeds the activity threshold, the class is active at that frame and the normalized vector gives its DOA.

### Input and Output Formats

- **Input Audio:** 4-channel WAV files at **24 kHz** (FOA or MIC).
- **Output Predictions (DCASE Submission CSV):** One row per active event per frame:
  ```text
  [frame_number], [active_class_index], [azimuth], [elevation]
  ```
  where `frame_number` increments at 100 ms intervals (starting at `0`), `active_class_index` is an integer class ID, and `azimuth`/`elevation` are integer angles in degrees.

### Relevant Repository Structure (`sharathadavanne/seld-dcase2023`)

Based on official repository documentation:

| File | Role in Baseline Pipeline |
|---|---|
| `parameter.py` | Central configuration dictionary (dataset paths, FOA/MIC mode, feature type, model hyperparameters, task IDs) |
| `cls_feature_class.py` | Extracts log-Mel + IV (FOA) or SALSA-Lite/GCC (MIC) features and generates Multi-ACCDOA training labels |
| `batch_feature_extraction.py` | Pre-computes and saves normalized features and labels for train/validation splits |
| `cls_data_generator.py` | PyTorch data generator yielding mini-batches of feature sequences and target tensors |
| `seldnet_model.py` | Defines the PyTorch CRNN + Attention architecture and Multi-ACCDOA output layers |
| `train_seldnet.py` | Runs training loop, validation, early stopping, and model checkpoint saving |
| `SELD_evaluation_metrics.py` | Computes official DCASE SELD metrics (location-dependent F1, error rate, localization error, localization recall) |
| `cls_compute_seld_results.py` | Evaluates saved CSV predictions against ground-truth CSVs |

### How the Baseline Can Be Useful for SonicLens

1. **Proven Reference Pipeline:** Rather than writing spatial feature extraction (Intensity Vectors, SALSA-Lite) and Multi-ACCDOA loss functions from scratch, SonicLens can adopt or adapt the DCASE baseline's feature extractors and evaluation metrics.
2. **Pretrained / Reproducible Starting Point:** Training on STARSS23 using the baseline gives a verified sanity check for SonicLens's spatial preprocessing before attempting disaster-domain adaptation.
3. **Clear Module Mapping:** The baseline's separation of feature extraction (`cls_feature_class.py`), model inference (`seldnet_model.py`), and post-processing aligns cleanly with SonicLens's planned `src/seld/` structure (`model.py`, `detection.py`, `localisation.py`, `utils.py`).

---

## 8. STARSS23 Dataset

### Introduction and Purpose

**STARSS23** (**Sony-TAu Realistic Spatial Soundscapes 2023**) is a real-world spatial audio-visual dataset created by researchers at Sony and Tampere University (Shimada et al., *NeurIPS 2023*, `arXiv:2306.09126`) and hosted on Zenodo (`https://zenodo.org/`).

Its primary purpose is to provide **authentic real-room spatial recordings** (recorded in real acoustic environments in Finland and Japan, with natural reverberation, background noise, and overlapping moving sources) rather than purely synthetic room-impulse-response simulations. It serves as the official benchmark dataset for **DCASE 2023 Task 3**.

### Audio Formats Available

STARSS23 provides every audio recording in two synchronized **4-channel** spatial formats:
- **Sample Rate:** **24 kHz**
- **Bit Depth:** **24-bit** (standard distribution WAV files)
- **Formats:**
  1. **FOA (First-Order Ambisonics):** 4-channel B-format ($W, Y, Z, X$ / ACN-SN3D).
  2. **MIC (Tetrahedral Microphone Array):** 4-channel raw capsule signals from a spherical/tetrahedral Eigenmike-style array configuration.

*(STARSS23 also includes synchronized 360° video for Track B audio-visual SELD, which is out of scope for SonicLens's audio-only Phase 1–2 pipeline.)*

### Annotation Structure

Ground-truth annotations are provided as plain-text **CSV files** aligned to **100 ms temporal frames** (10 frames per second, 0-indexed). Each row in the development set metadata follows:

```text
[frame number], [active class index], [source number index], [azimuth], [elevation], [distance]
```

**Verified example:**
```text
10, 1, 1, -50, 30, 181
```
This means: at frame `10` ($t = 1.0\text{ s}$), sound event class `1` from source instance `1` is active at azimuth $-50^\circ$, elevation $+30^\circ$, and distance $181\text{ cm}$ from the microphone array (distance annotations were newly introduced in STARSS23).

### Sound Event Labels (13 Classes)

STARSS23 annotates **13 target sound event classes** (loosely based on the AudioSet ontology):

| Class Index / Name | Description |
|---|---|
| `Female speech, woman speaking` | Female human speech |
| `Male speech, man speaking` | Male human speech |
| `Clapping` | Hand clapping |
| `Telephone` | Telephone ringing |
| `Laughter` | Human laughter |
| `Domestic sounds` | Household/indoor ambient sounds |
| `Walk, footsteps` | Footsteps |
| `Door, open or close` | Door opening or closing |
| `Music` | Recorded or background music |
| `Musical instrument` | Live musical instrument |
| `Water tap, faucet` | Running tap water |
| `Bell` | Bell ringing |
| `Knock` | Knocking sound |

### How STARSS23 Can Be Used for SELD Training and Evaluation — and Its Gap for SonicLens

- **What STARSS23 provides for SonicLens:**
  - High-quality real-world spatial audio (FOA & MIC) with accurate optical-motion-capture DOA labels for training and validating the SELD localization & temporal tracking pipeline.
  - Overlapping multi-source scenes (up to 3–5 simultaneous events) ideal for testing Multi-ACCDOA.
  - Speech, footsteps, knocking, and water sounds that partially relate to human presence or indoor rescue cues.
- **Critical Domain Gap (Verified Finding):**
  - STARSS23 is an **indoor** dataset and **does not contain disaster-specific classes** such as emergency sirens, screaming/shouting for help, building collapse, falling debris, explosions, or floodwater.
  - Therefore, a SELD model trained *only* on STARSS23 cannot natively classify disaster-specific labels—which reinforces why SonicLens pairs SELD with **CLAP** (for open-vocabulary semantic recognition) and will need either **spatialized synthetic disaster data** or **class-agnostic / general acoustic-activity + CLAP fusion** in later phases.

*(Note: Exact total recording hours and file counts per split in STARSS23 should be verified directly from the Zenodo dataset README before downloading.)*

---

## 9. FOA vs. MIC Audio Formats

### What is FOA (First-Order Ambisonics)?

**First-Order Ambisonics (FOA)** is a **hardware-independent** 4-channel spherical harmonic representation of a 3D sound field (often called B-format):
- **Channel 1 ($W$):** Omnidirectional sound pressure (captures all directions equally—useful as a clean reference signal).
- **Channels 2–4 ($X, Y, Z$ or $Y, Z, X$ in ACN order):** Three orthogonal figure-of-eight (dipole) velocity/pressure-gradient components aligned with the front-back ($X$), left-right ($Y$), and up-down ($Z$) axes.

### What is MIC (Microphone Array)?

**MIC** refers to the **raw signals recorded directly by individual capsules** of a physical multi-microphone array—in STARSS23, a **4-channel tetrahedral microphone array** with capsules placed at the vertices of a tetrahedron. Unlike FOA, MIC signals depend on the exact physical spacing and geometry of the capsules.

### Comparison: FOA vs. MIC

| Aspect | FOA (First-Order Ambisonics) | MIC (Tetrahedral Microphone Array) |
|---|---|---|
| **Channel Meaning** | Virtual spherical harmonics ($W, X, Y, Z$) | Raw physical capsule waveforms (Mic 1–4) |
| **Hardware Dependence** | **Array-agnostic** (standardized B-format) | **Geometry-dependent** (tied to capsule spacing/angles) |
| **Spatial Representation** | **Acoustic Intensity Vectors (IVs)** computed from $W$ and $(X, Y, Z)$ | **Inter-channel Phase/Time Differences** via **SALSA-Lite** or **GCC-PHAT** |
| **Compatibility with CLAP** | **$W$ channel** is already omnidirectional mono-like audio | Requires selecting one capsule or beamforming/downmixing for mono |
| **Pre-trained / Baseline Support** | Standard in DCASE baselines (7-channel log-Mel + IV) | Standard in DCASE baselines (log-Mel + SALSA-Lite / GCC) |

### Which Format Is Appropriate for SonicLens's Initial Implementation and Why?

**[PROPOSED]** **FOA (First-Order Ambisonics)** is recommended as the **primary initial format** for SonicLens Phase 2 prototyping, for three practical reasons:

1. **Hardware Independence:** FOA abstracts away specific microphone capsule geometry, making the SELD pipeline portable across different Ambisonics microphones or simulated spatial datasets.
2. **Simpler, Lighter Spatial Features:** Log-Mel spectrograms + 3D Intensity Vectors (7 channels total) are straightforward to compute and well-documented in `seld-dcase2023`.
3. **Clean Dual-Path Compatibility with CLAP:** As noted in [docs/phase_1/clap_research.md](clap_research.md) and enforced in [src/audio_processing/preprocessing_demo.py](../../src/audio_processing/preprocessing_demo.py), SonicLens must never irreversibly downmix multichannel audio. With FOA, the original 4-channel recording is preserved for SELD while the omnidirectional $W$ channel (resampled to 48 kHz) can serve cleanly as the mono input for CLAP.

*(MIC / SALSA-Lite remains a strong secondary option if SonicLens later targets custom low-cost 4-mic hardware arrays without an Ambisonics converter.)*

---

## 10. Proposed SELD Workflow for SonicLens

**[PROPOSED]** The following 8-stage workflow illustrates how SELD can operate inside SonicLens once implemented in Phase 2/3:

```mermaid
flowchart TD
    S1["1. Audio Input (4ch FOA WAV/Stream)"] --> S2["2. Preprocessing (Keep 4ch 24 kHz for SELD; 1ch 48 kHz for CLAP)"]
    S2 --> S3["3. Feature Extraction (Log-Mel + 3D Intensity Vectors)"]
    S3 --> S4["4. SELD Model (CRNN + Multi-ACCDOA Inference)"]
    S4 --> S5["5. Sound Event Detection (Threshold Activity Norm)"]
    S4 --> S6["6. Direction Estimation (Convert x,y,z to Azimuth & Elevation)"]
    S5 --> S7["7. Timestamp Generation (Group Active 100 ms Frames into Onset/Offset)"]
    S6 --> S7
    S7 --> S8["8. Output Generation (Structured Spatial-Temporal Event JSON)"]
```

### Step-by-Step Walkthrough (Disaster-Management Example)

Imagine a 10-second 4-channel FOA recording captured by a rescue drone or stationary acoustic sensor near a collapsed building:

1. **Audio Input:** A 4-channel FOA `.wav` file is loaded using `src/audio_processing/` without downmixing (`shape: (4, samples)`).
2. **Audio Preprocessing:** The 4-channel audio is resampled to **24 kHz** for SELD (while a separate mono $W$-channel copy is resampled to **48 kHz** for CLAP). The audio is normalized and framed.
3. **Feature Extraction:** STFT is computed per channel, producing 4 log-Mel spectrograms and 3 Intensity Vector maps (7 feature channels).
4. **SELD Model Processing:** The CRNN (SELDnet) processes the sequence of feature frames and outputs Multi-ACCDOA 3D vectors $(x, y, z)$ at **100 ms** intervals.
5. **Sound Event Detection:** For each 100 ms frame, vectors whose L2 norm $\|v\|_2$ exceeds the detection threshold (e.g., $0.5$) are flagged as active events.
6. **Direction Estimation:** Active vectors are normalized to unit length and converted to **azimuth** ($\phi$) and **elevation** ($\theta$). For example, a detected voice yields $\phi = -42^\circ, \theta = -12^\circ$.
7. **Timestamp Generation:** Consecutive active frames are merged into intervals: e.g., `onset = 2.4 s`, `offset = 4.1 s` for the human voice, and `onset = 5.0 s`, `offset = 8.5 s` for a passing siren at $\phi = +120^\circ, \theta = +2^\circ$.
8. **Output Generation:** SELD emits structured temporal-spatial event objects to `src/integration/`, which pairs them with CLAP's semantic labels to alert responders: *"Distress/shouting detected from 2.4 s to 4.1 s at -42° azimuth, -12° elevation (below sensor)."*

---

## 11. Integration with CLAP

### Verified Capabilities of Each Model

| Capability | CLAP (`LAION-CLAP`) | SELD (`SELDnet / DCASE Baseline`) |
|---|---|---|
| **Primary Strength** | Open-vocabulary semantic matching via natural-language prompts | Temporal event tracking (onset/offset) + 3D spatial DOA estimation |
| **Input Audio** | **Mono** audio at **48 kHz** | **Multi-channel** spatial audio (4ch FOA/MIC) at **24 kHz** |
| **Output** | Cosine similarity scores between clip embedding and text prompts | Frame-wise (100 ms) class activity + $(x, y, z)$ DOA vectors |
| **Closed vs. Open Set** | **Open-vocabulary** (any text description at inference time) | **Closed-set** (fixed classes from training dataset, e.g., 13 STARSS23 classes) |
| **Cannot Do Alone** | Cannot output fine-grained timestamps or spatial direction | Cannot recognize unseen disaster sounds absent from training labels |

### Proposed Integration Strategy in SonicLens

**[PROPOSED]** Because CLAP and SELD are **complementary**, `src/integration/` can fuse them using one of two strategies (to be evaluated in Phase 2/3):

1. **Temporal-Guided Semantic Classification (SELD → CLAP):**
   - SELD first detects *when* an acoustic event occurs (`[onset, offset]`) and *where* it comes from (`azimuth, elevation`).
   - The integration layer slices the mono audio ($W$ channel at 48 kHz) around `[onset, offset]` and passes that focused segment to **CLAP** with disaster-specific prompts (from [docs/phase_1/initial_disaster_audio_descriptions.md](initial_disaster_audio_descriptions.md)).
   - **Benefit:** CLAP avoids analyzing empty silence or unrelated background segments, and its semantic label (*"A person shouting loudly for help"*) is paired directly with SELD's spatial coordinates.
2. **Parallel Dual-Stream Fusion (CLAP + SELD):**
   - Both models run on overlapping sliding windows (e.g., 2–5 second windows).
   - CLAP provides semantic disaster-category scores for the window, while SELD provides frame-level activity and DOA trajectories within that window.

> [!WARNING]
> Both fusion strategies above are **proposed designs**. Exact window lengths, score-combination rules, and how to handle overlapping sources (where mono CLAP receives a mixture of two directions) remain **open research questions** for Phase 2/3.

---

## 12. Implementation Requirements

### Confirmed Requirements (Verified from DCASE 2023 Baseline & SonicLens Repo)

| Category | Requirement | Status |
|---|---|---|
| **Deep Learning Framework** | **PyTorch** (used by `seld-dcase2023`) | Confirmed (not yet installed in `.venv`) |
| **Existing SonicLens Libraries** | `numpy>=1.26.0`, `librosa>=0.10.2`, `soundfile>=0.12.1`, `matplotlib>=3.8.0` (from `requirements.txt`) | Confirmed in repo |
| **Audio Format (SELD)** | 4-channel WAV (FOA or MIC), **24 kHz** | Confirmed (STARSS23 / DCASE 2023) |
| **Audio Format (CLAP)** | Mono WAV/FLAC, **48 kHz** (separate derivative, never overwrite 4ch) | Confirmed (`clap_research.md`) |
| **Configuration** | Central parameter/config file (analogous to `parameter.py` in `seld-dcase2023`) | Confirmed pattern |
| **Expected Output Format** | Frame-level (100 ms) class activity + 3D Cartesian DOA / `(azimuth, elevation)` | Confirmed |

### Items Requiring Verification Before Phase 2 Implementation

- **Python / NumPy / PyTorch Compatibility:** `clap_research.md` noted that the local environment uses NumPy 2.x while `laion-clap` specifies `numpy < 2.0.0`. Compatibility of `seld-dcase2023` dependencies with Python 3.10+ and PyTorch CUDA/CPU builds **requires verification**.
- **GPU Requirements:** Training a CRNN on STARSS23 from scratch requires a CUDA-capable GPU for reasonable turnaround, whereas **inference** on short clips may run on CPU. Exact VRAM and inference-latency benchmarks **require verification**.
- **Pretrained SELD Checkpoints:** Whether official pretrained `seld-dcase2023` weights are publicly downloadable and compatible with our target PyTorch version **requires verification**.
- **Dataset Storage & Download:** STARSS23 dataset disk footprint and Zenodo download scripts **require verification** before data acquisition.

---

## 13. Challenges and Limitations

1. **Background Noise & Low SNR:** Real disaster zones have continuous broadband noise (wind, rain, generators, helicopters) that can mask faint survivor shouts or corrupt Intensity Vector / phase-difference estimates.
2. **Overlapping Sound Events (Polyphony):** Multiple simultaneous sources (e.g., a siren + falling debris + two people shouting) create complex acoustic mixtures. While Multi-ACCDOA handles up to 3 overlapping tracks per class, localization accuracy degrades as source density and reverberation increase.
3. **Localization Accuracy in Reverberant / Obstructed Spaces:** Reflections off concrete rubble, walls, and metal structures cause multipath propagation—making a sound appear to arrive from a reflected surface rather than the true line-of-sight direction.
4. **Dataset Domain Mismatch:** STARSS23 is recorded in **indoor** rooms with 13 everyday classes (speech, clapping, door, bell, etc.), **not** outdoor disaster scenes. Models trained solely on STARSS23 will not recognize disaster-specific classes without domain adaptation or synthetic spatialized disaster audio.
5. **Hardware & Microphone Constraints:** Standard laptops or smartphones record mono or stereo audio, which cannot perform 3D SELD. Deployment requires a 4-channel Ambisonics microphone or calibrated 4-capsule array.
6. **Computational Requirements:** Running both a CRNN-based SELD model and a Transformer-based CLAP model (HTSAT) in real time on edge devices (such as a rescue drone) requires careful model optimization and latency profiling.

---

## 14. SELD Research Conclusions

### Summary of Findings

- **What Was Researched:** SELD fundamentals (SED vs. SEL), temporal onset/offset detection, CRNN / SELDnet architecture, Multi-ACCDOA output representation, the official DCASE 2023 Task 3 baseline (`seld-dcase2023`), the STARSS23 dataset, and FOA vs. MIC spatial audio formats.
- **What Was Understood:**
  - CLAP and SELD solve complementary problems: CLAP answers *what* (open-vocabulary semantics on 48 kHz mono), while SELD answers *when* and *where* (100 ms temporal frames and 3D DOA on 24 kHz 4-channel spatial audio).
  - A CRNN only performs SELD when given **multi-channel spatial features** (such as log-Mel + Intensity Vectors or SALSA-Lite) and **spatial supervision** (such as Multi-ACCDOA).
  - STARSS23 provides real-world 4-channel FOA/MIC recordings with 100 ms DOA annotations, but its 13 indoor classes do not cover disaster-specific sounds.
- **Architecture & Dataset Considered:**
  - **Architecture:** DCASE 2023 SELDnet (CRNN with Multi-ACCDOA) as the reference baseline.
  - **Format:** **FOA (4-channel, 24 kHz)** for initial development due to hardware independence and clean $W$-channel compatibility with CLAP.
  - **Dataset:** **STARSS23** for initial spatial SELD validation and benchmarking.
- **Initial Implementation Scope (Phase 2):**
  - Set up `src/seld/` following the planned module structure (`model.py`, `detection.py`, `localisation.py`, `utils.py`).
  - Implement FOA feature extraction (log-Mel + Intensity Vectors) and verify inference/evaluation using the DCASE 2023 baseline on sample STARSS23 clips.
- **Remaining / Future Work:**
  - Verify PyTorch, `laion-clap`, and `seld-dcase2023` dependency compatibility in a unified environment.
  - Design and test the `src/integration/` fusion pipeline combining SELD timestamps/DOA with CLAP semantic scores.
  - Explore synthetic spatialization of disaster audio (e.g., convolving mono disaster clips with FOA room impulse responses) to bridge the STARSS23 domain gap.

---

## 15. References

1. **Adavanne, S., Politis, A., Nikunen, J., & Virtanen, T. (2018/2019).** *Sound Event Localization and Detection of Overlapping Sources Using Convolutional Recurrent Neural Networks.* IEEE Journal of Selected Topics in Signal Processing (JSTSP). https://arxiv.org/abs/1807.00129
2. **Shimada, K., Politis, A., Sudarsanam, P., Krause, D., Uchida, K., Adavanne, S., Hakala, A., Koyama, Y., Takahashi, N., Takahashi, S., Virtanen, T., & Mitsufuji, Y. (2023).** *STARSS23: An Audio-Visual Dataset of Spatial Recordings of Real Scenes with Spatiotemporal Annotations of Sound Events.* Advances in Neural Information Processing Systems (NeurIPS 2023 Track on Datasets and Benchmarks). https://arxiv.org/abs/2306.09126
3. **Shimada, K., Koyama, Y., Takahashi, S., Takahashi, N., Tsunoo, E., & Mitsufuji, Y. (2022).** *Multi-ACCDOA: Localizing and Detecting Overlapping Sounds from the Same Class with Auxiliary Duplicating Permutation Invariant Training.* ICASSP 2022. https://arxiv.org/abs/2110.07124
4. **Nguyen, T. N. T., Watcharasupat, K. N., Nguyen, N. K., Jones, D. L., & Gan, W. S. (2022).** *SALSA-Lite: A Fast and Effective Feature Normalization Method for Sound Event Localization and Detection.* ICASSP 2022. https://arxiv.org/abs/2111.08192
5. **DCASE 2023 Challenge — Task 3 Official Description.** *Sound Event Localization and Detection Evaluated in Real Spatial Sound Scenes.* https://dcase.community/challenge2023/task-sound-event-localization-and-detection-evaluated-in-real-spatial-sound-scenes
6. **Adavanne, S. et al. — Official DCASE 2023 Task 3 Audio-Only Baseline Repository.** `sharathadavanne/seld-dcase2023` on GitHub. https://github.com/sharathadavanne/seld-dcase2023
7. **Wu, Y., Chen, K., Zhang, T., Hui, Y., Berg-Kirkpatrick, T., & Dubnov, S. (2023).** *Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation.* ICASSP 2023. https://arxiv.org/abs/2211.06687
8. **SonicLens Internal Documentation:** [docs/project_overview.md](../project_overview.md), [docs/system_architecture.md](../system_architecture.md), [docs/phase_1/clap_research.md](clap_research.md), [src/seld/README.md](../../src/seld/README.md), and [src/audio_processing/preprocessing_demo.py](../../src/audio_processing/preprocessing_demo.py).
