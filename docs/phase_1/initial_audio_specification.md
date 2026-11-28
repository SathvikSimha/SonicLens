# Phase 1 — Initial Audio Specification

> **Owner:** Member 1
> **Status:** Pending (depends on audio processing and CLAP research)
> **Phase:** 1

---

## Purpose

Define the audio input requirements that the SonicLens preprocessing pipeline must satisfy. This specification should bridge the gap between raw audio input and the expectations of the CLAP and SELD models.

---

## Specification Areas

### 1. Supported Input Formats

<!-- List of audio formats the system will accept -->

### 2. Sample Rate

<!-- Target sample rate and justification based on CLAP/SELD requirements -->

### 3. Channel Configuration

<!-- Mono, stereo, multi-channel — what each component expects -->

### 4. Bit Depth and Encoding

<!-- Expected bit depth, PCM vs compressed -->

### 5. Segment Duration

<!-- Target segment length for processing, overlap strategy -->

### 6. Feature Extraction Parameters

<!-- STFT window size, hop length, number of Mel bands, frequency range -->

### 7. Normalisation

<!-- Amplitude normalisation, mean/variance normalisation, per-channel normalisation -->

---

## Constraints

- Specification should be compatible with both CLAP and SELD input requirements.
- Parameters should be justified with references to model documentation or papers.

---

## References

<!-- Add references here -->
