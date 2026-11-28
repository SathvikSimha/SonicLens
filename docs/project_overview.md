# Project Overview — SonicLens

## Vision

SonicLens is an AI-powered spatial audio intelligence system designed to assist disaster-response teams by automatically analysing environmental audio. The system identifies and localises critical sounds in disaster scenarios, providing actionable information to first responders and emergency coordinators.

## Problem Statement

During disaster events — earthquakes, floods, structural collapses, explosions — the acoustic environment contains vital information:

- **Survivors** calling for help, shouting, or signalling.
- **Structural hazards** such as collapsing buildings, falling debris, or cracking infrastructure.
- **Environmental threats** including floodwater, landslides, storms, and secondary explosions.
- **Rescue operations** generating machinery noise, radio communications, and vehicle sounds.

Human responders cannot continuously monitor or spatially analyse all audio across a disaster zone. SonicLens automates this process using machine learning.

## Technical Approach

SonicLens combines three complementary technologies:

### 1. Audio Processing

Raw audio from the environment is loaded, resampled, and segmented. Time-frequency representations (STFT, log-Mel spectrograms) are computed to extract features suitable for downstream models. This component handles all preprocessing and ensures audio is in the correct format for CLAP and SELD.

### 2. CLAP (Contrastive Language-Audio Pretraining)

CLAP enables semantic matching between audio and natural-language descriptions. By encoding both audio and text into a shared embedding space, CLAP allows the system to match sounds against disaster-related descriptions such as "people screaming for help" or "building collapsing" without requiring exhaustive labelled datasets for every possible sound.

### 3. SELD (Sound Event Localization and Detection)

SELD provides both temporal detection (when a sound event occurs) and spatial localisation (where the sound originates). This is critical for directing responders to the precise location of survivors or hazards.

### 4. Integration

The integration layer combines outputs from all three components into a unified disaster-response pipeline. It correlates CLAP classifications with SELD spatial information to provide a comprehensive situational awareness picture.

## Target Sounds

The following categories represent the types of sounds SonicLens aims to detect. This list is illustrative and will be refined during development:

| Category | Examples |
|---|---|
| Human distress | Shouting, screaming, calling for help, crying |
| Emergency signals | Sirens, alarms, horns, whistles |
| Structural collapse | Crumbling buildings, falling debris, glass breaking |
| Water hazards | Floodwater, rushing water, rain |
| Explosions | Blasts, secondary explosions, gas leaks |
| Natural events | Landslides, rockfalls, high winds, thunder |
| Rescue operations | Machinery, drilling, sawing, radio chatter |

## Stakeholders

- Disaster-response teams and first responders
- Emergency management coordinators
- Search-and-rescue organisations
- Civil defence authorities

## Constraints and Scope

- The system is currently in **Phase 1** (research and architecture design).
- No datasets are being collected or processed at this stage.
- No models are being trained.
- The classification taxonomy is not finalised.
- Future phases will address real-time processing, deployment, and field testing.
