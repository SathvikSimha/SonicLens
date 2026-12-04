"""Pydantic models for health checks, audio upload, and metadata endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["success"])
    message: str = Field(..., examples=["SonicLens API is running"])


class AudioMetadataResponse(BaseModel):
    audio_id: str
    original_filename: str
    file_format: str
    content_type: str | None = None
    file_size_bytes: int
    sample_rate: int | None = None
    channels: int | None = None
    duration: float | None = None
    is_multichannel: bool | None = None
    uploaded_at: str


class AudioUploadResponse(BaseModel):
    status: str = Field(..., examples=["success"])
    message: str
    audio_id: str
    metadata: AudioMetadataResponse
