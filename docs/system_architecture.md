# System Architecture — SonicLens

> **Document status:** Preliminary design — Phase 1.
>
> Components marked **[PROPOSED]** are planned but not yet implemented.
> Components marked **[IN PROGRESS]** are actively being researched or designed.
> Components marked **[IMPLEMENTED]** are functional. None exist at this stage.

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SonicLens System                             │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│  │    Audio      │    │              │    │                      │   │
│  │   Input       │───▶│    Audio     │───▶│   Feature Vectors    │   │
│  │  (Mic/File)   │    │  Processing  │    │   / Spectrograms     │   │
│  └──────────────┘    └──────────────┘    └──────┬───────┬───────┘   │
│                                                  │       │           │
│                                    ┌─────────────┘       └────┐     │
│                                    ▼                          ▼     │
│                           ┌──────────────┐          ┌────────────┐  │
│                           │              │          │            │  │
│                           │     CLAP     │          │    SELD    │  │
│                           │  (Classify)  │          │ (Localise) │  │
│                           │              │          │            │  │
│                           └──────┬───────┘          └─────┬──────┘  │
│                                  │                        │         │
│                                  └───────────┬────────────┘         │
│                                              ▼                      │
│                                    ┌──────────────────┐             │
│                                    │                  │             │
│                                    │   Integration    │             │
│                                    │    Pipeline      │             │
│                                    │                  │             │
│                                    └────────┬─────────┘             │
│                                             │                       │
│                                             ▼                       │
│                                    ┌──────────────────┐             │
│                                    │     Output       │             │
│                                    │  (Alerts, Logs,  │             │
│                                    │   Spatial Map)   │             │
│                                    └──────────────────┘             │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Component Details

### 1. Audio Input — [PROPOSED]

| Attribute | Detail |
|---|---|
| **Status** | Proposed |
| **Responsibility** | Accept audio from files or microphone streams |
| **Formats** | WAV, FLAC, MP3 (to be confirmed) |
| **Channels** | Mono and multi-channel (spatial audio for SELD) |
| **Sample rates** | To be determined based on CLAP and SELD requirements |

### 2. Audio Processing — [IN PROGRESS]

| Attribute | Detail |
|---|---|
| **Status** | Research in progress (Member 1) |
| **Responsibility** | Preprocessing pipeline — loading, resampling, segmentation, feature extraction |
| **Key transforms** | STFT, log-Mel spectrograms |
| **Output** | Feature representations suitable for CLAP and SELD |
| **Location** | `src/audio_processing/` |

**Research tasks (Phase 1):**
- Digital audio fundamentals (sample rate, bit depth, channels)
- STFT and log-Mel spectrogram computation
- Audio segmentation strategies
- Input requirements for CLAP and SELD models

### 3. CLAP Module — [IN PROGRESS]

| Attribute | Detail |
|---|---|
| **Status** | Research in progress (Member 2) |
| **Responsibility** | Semantic audio-text matching using contrastive learning |
| **Model** | LAION-CLAP (pretrained checkpoints to be evaluated) |
| **Input** | Audio features from Audio Processing; text descriptions of disaster sounds |
| **Output** | Similarity scores between audio and text descriptions |
| **Location** | `src/clap/` |

**Research tasks (Phase 1):**
- CLAP architecture (audio encoder, text encoder, contrastive loss)
- Embedding spaces and cosine similarity
- Available pretrained checkpoints
- Disaster-related text prompt design

### 4. SELD Module — [PROPOSED]

| Attribute | Detail |
|---|---|
| **Status** | Proposed — research not yet started |
| **Responsibility** | Detect sound events and estimate their spatial origin (azimuth, elevation) |
| **Input** | Multi-channel audio features |
| **Output** | Event labels with temporal onset/offset and spatial coordinates |
| **Location** | `src/seld/` |

### 5. Integration Pipeline — [PROPOSED]

| Attribute | Detail |
|---|---|
| **Status** | Proposed — depends on completion of individual components |
| **Responsibility** | Fuse CLAP classifications with SELD spatial information |
| **Output** | Unified alerts: *what* was detected, *where*, *when*, and confidence |
| **Location** | `src/integration/` |

---

## Data Flow

```
Audio File / Stream
       │
       ▼
┌─────────────────┐
│ Load & Resample  │  ← Audio Processing
├─────────────────┤
│ Segment          │
├─────────────────┤
│ Compute Features │  (STFT, log-Mel)
└───────┬─────────┘
        │
   ┌────┴────┐
   ▼         ▼
 CLAP      SELD
   │         │
   └────┬────┘
        ▼
  Integration
        │
        ▼
  Alert / Report
```

---

## Design Principles

1. **Modularity** — Each component is an independent Python package. Team members can develop, test, and iterate without blocking each other.
2. **Clear interfaces** — Components communicate through well-defined data structures (to be specified).
3. **Incremental development** — Phase 1 focuses on research and architecture. Implementation follows in subsequent phases.
4. **Reproducibility** — Experiments, configurations, and outputs are tracked in dedicated directories.

---

## Open Questions (Phase 1)

- [ ] What sample rate should be standardised across the pipeline?
- [ ] What spectrogram parameters (window size, hop length, number of Mel bands) are optimal?
- [ ] Which CLAP checkpoint best suits disaster-related audio?
- [ ] What text prompt templates produce the most discriminative embeddings?
- [ ] What spatial audio format does SELD require (Ambisonics, multi-mic array)?
- [ ] How should CLAP and SELD outputs be fused in the integration layer?
