# Phase 1 — Initial Disaster Audio Descriptions (Proposed Examples)

> **Owner:** Member 2 — CLAP Research
> **Status:** Phase 1 Draft
> **Phase:** 1

> [!WARNING]
> **Disclaimer:** The descriptions below are **proposed illustrative examples** for zero-shot audio-text matching experiments in future phases. They do **not** represent a finalised classification taxonomy, a validated prompt set, or an active dataset.

---

## Purpose

CLAP matches audio recordings against natural-language text descriptions via cosine similarity in a shared embedding space. Careful phrasing of candidate descriptions is important because CLAP scores are sensitive to wording, acoustic context, and background conditions.

This document records initial candidate descriptions across key disaster-response sound categories for future evaluation.

---

## Proposed Illustrative Categories & Descriptions

### 1. Human Distress Calls

- `"A person shouting loudly for help"`
- `"People screaming in panic during an emergency"`
- `"A human voice calling out for rescue"`
- `"Crying and distressed shouting in the background"`

### 2. Emergency Sirens & Warning Signals

- `"An emergency vehicle siren wailing"`
- `"An ambulance or fire truck siren approaching"`
- `"A loud civil defense warning siren"`
- `"A piercing emergency alarm ringing continuously"`

### 3. Structural Collapse & Falling Debris

- `"A building collapsing with heavy crashing sounds"`
- `"Concrete and rubble crashing down"`
- `"Heavy debris falling and shattering"`
- `"Wood and metal structures cracking and collapsing"`

### 4. Floodwater & Rushing Water

- `"Fast rushing floodwater flowing violently"`
- `"Heavy surging water crashing against obstacles"`
- `"Torrential rain and rushing water"`
- `"Deep turbulent water flowing rapidly"`

### 5. Explosions & Blasts

- `"A loud explosion followed by debris"`
- `"A sudden blast and booming shockwave"`
- `"A distant muffled explosion"`

### 6. Landslides & Severe Storms

- `"Rocks and soil sliding down a hillside"`
- `"Strong howling wind during a severe storm"`
- `"Loud thunderclaps and heavy storm rain"`

### 7. Rescue Operations & Machinery

- `"Heavy rescue machinery and drilling equipment operating"`
- `"A chainsaw or concrete saw cutting through debris"`
- `"A helicopter hovering overhead during a rescue"`
- `"Two-way radio chatter and static from rescue teams"`

### 8. Illustrative Non-Disaster / Competing Ambient Descriptions

- `"Ordinary construction machinery and hammering at a work site"`
- `"Regular urban road traffic and vehicle engines passing"`
- `"Heavy rain falling steadily without rushing floodwater"`
- `"Quiet ambient wind or low background noise"`

---

## Design Notes for Future Phases

- **Prompt sensitivity:** Synonyms and sentence structure (e.g., *"The sound of..."* vs. direct descriptions) should be tested systematically once CLAP evaluation begins in later phases.
- **Neutral and non-disaster prompts:** Neutral or non-disaster prompts (such as ordinary construction noise, traffic, or heavy rain without flooding) may be included as competing descriptions in future evaluation, but doing so does not automatically reduce false positives and must be tested empirically.
- **No dataset assumption:** No audio files or audio-text CSV mappings are created or implied by this document in Phase 1.
