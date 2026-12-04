# SonicLens — API Response Specification

> **Owner:** Member 4 (Application & Integration Preparation)  
> **Phase:** Phase 2  
> **Scope Note:** `GET /api/health`, `POST /api/audio/upload`, and `GET /api/audio/{audio_id}` are **implemented** in `backend/main.py`. The CLAP, SELD, and Combined Prediction schemas below are **proposed Phase 3/4 contracts** for team alignment—no model inference is active in Phase 2.

---

## 1. Health Check (`GET /api/health`) — [IMPLEMENTED]

```json
{
  "status": "success",
  "message": "SonicLens API is running"
}
```

---

## 2. Audio Upload Response (`POST /api/audio/upload` & `GET /api/audio/{audio_id}`) — [IMPLEMENTED]

```json
{
  "status": "success",
  "message": "Audio file uploaded and validated successfully",
  "audio_id": "a1b2c3d4e5f6478990123456789abcdef",
  "metadata": {
    "audio_id": "a1b2c3d4e5f6478990123456789abcdef",
    "original_filename": "rescue_sample_foa.wav",
    "file_format": "wav",
    "content_type": "audio/wav",
    "file_size_bytes": 192044,
    "sample_rate": 24000,
    "channels": 4,
    "duration": 1.0,
    "is_multichannel": true,
    "uploaded_at": "2026-12-03T15:50:00Z"
  }
}
```

- `sample_rate`, `channels`, and `duration` may be `null` if a compressed format is uploaded in an environment without optional decoder backends (e.g., FFmpeg), while still passing header validation.
- Internal server file paths are intentionally omitted.

### Error Response Format

```json
{
  "detail": "Invalid or corrupted audio file: unable to parse audio header."
}
```

---

## 3. CLAP Semantic Prediction Schema — [PROPOSED — Phase 3/4]

CLAP matches **mono** audio segments against natural-language descriptions. **CLAP does not produce azimuth, elevation, or spatial coordinates.**

```json
{
  "audio_id": "a1b2c3d4e5f6478990123456789abcdef",
  "model": "LAION-CLAP",
  "segments": [
    {
      "segment_index": 0,
      "start_time": 0.0,
      "end_time": 2.0,
      "predictions": [
        {
          "description_id": "DESC_001",
          "text_description": "A person shouting loudly for help",
          "category": "Human Distress",
          "cosine_similarity": 0.74
        }
      ]
    }
  ]
}
```

---

## 4. SELD Event Prediction Schema — [PROPOSED — Phase 3/4]

SELD processes **multichannel** spatial audio to produce **closed-set** event classes, onset/offset timestamps, and 3D Direction of Arrival (DOA). **SELD does not perform open-vocabulary text matching.**

```json
{
  "audio_id": "a1b2c3d4e5f6478990123456789abcdef",
  "model": "SELDnet-Multi-ACCDOA",
  "audio_format": "foa",
  "events": [
    {
      "seld_class_index": 1,
      "seld_class_label": "Male speech, man speaking",
      "start_time": 2.4,
      "end_time": 4.1,
      "activity_confidence": 0.87,
      "azimuth_deg": -45.0,
      "elevation_deg": -15.0
    }
  ]
}
```

---

## 5. Combined SonicLens Result Schema — [PROPOSED — Phase 4 Integration]

Combines CLAP semantic labels with SELD temporal boundaries and spatial DOA. Fields that depend on model availability are marked optional (`| null`):

```json
{
  "audio_id": "audio_001",
  "is_multichannel": true,
  "events": [
    {
      "event_label": "person shouting",
      "clap_description": "A person shouting loudly for help",
      "seld_class_label": "Male speech, man speaking",
      "start_time": 2.5,
      "end_time": 5.0,
      "confidence": 0.91,
      "azimuth": 45,
      "elevation": 10
    }
  ]
}
```

| Field | Required | Source Component | Notes |
|---|---|---|---|
| `audio_id` | Yes | Backend / Upload | Unique uploaded recording identifier |
| `event_label` | Yes | Integration (CLAP or SELD) | Human-readable event summary |
| `clap_description` | Optional (`null` if CLAP unavailable) | CLAP | Open-vocabulary semantic description |
| `seld_class_label` | Optional (`null` if mono/SELD unavailable) | SELD | Closed-set SELD label |
| `start_time`, `end_time` | Yes | SELD (or CLAP segment window fallback) | Seconds from recording start |
| `confidence` | Yes | CLAP / SELD fusion | Combined or primary confidence score |
| `azimuth`, `elevation` | Optional (`null` if mono input) | SELD | Spatial DOA in degrees (`[-180, 180]`, `[-90, 90]`) |
