"""FastAPI backend for SonicLens audio upload and metadata retrieval."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from backend.audio_validator import (
    AudioValidationError,
    sanitize_filename,
    validate_and_inspect_audio,
)
from backend.config import CORS_ORIGINS, MAX_UPLOAD_BYTES, METADATA_DIR, UPLOAD_DIR
from backend.schemas.audio import AudioMetadataResponse, AudioUploadResponse, HealthResponse

_UUID_HEX_RE = re.compile(r"^[0-9a-f]{32}$")


def create_app(
    upload_dir: Path | None = None,
    max_upload_bytes: int | None = None,
) -> FastAPI:
    """Create and configure the SonicLens FastAPI application."""
    app = FastAPI(
        title="SonicLens API",
        description="Backend API for SonicLens audio upload, validation, and metadata retrieval.",
        version="0.2.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    target_upload_dir = upload_dir or UPLOAD_DIR
    target_metadata_dir = target_upload_dir / ".metadata" if upload_dir else METADATA_DIR
    size_limit = max_upload_bytes if max_upload_bytes is not None else MAX_UPLOAD_BYTES

    @app.get("/api/health", response_model=HealthResponse, tags=["Health"])
    def health_check() -> HealthResponse:
        return HealthResponse(status="success", message="SonicLens API is running")

    @app.post(
        "/api/audio/upload",
        response_model=AudioUploadResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Audio"],
    )
    async def upload_audio(file: UploadFile = File(...)) -> AudioUploadResponse:
        try:
            safe_name, ext = sanitize_filename(file.filename)
        except AudioValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        # Read with +1 byte to detect oversized payloads without unbounded memory use
        raw_bytes = await file.read(size_limit + 1)
        if len(raw_bytes) > size_limit:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {size_limit} bytes.",
            )

        try:
            audio_info = validate_and_inspect_audio(raw_bytes, ext)
        except AudioValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        target_upload_dir.mkdir(parents=True, exist_ok=True)
        target_metadata_dir.mkdir(parents=True, exist_ok=True)

        audio_id = uuid.uuid4().hex
        dest_audio_path = target_upload_dir / f"{audio_id}{ext}"
        while dest_audio_path.exists():
            audio_id = uuid.uuid4().hex
            dest_audio_path = target_upload_dir / f"{audio_id}{ext}"

        dest_audio_path.write_bytes(raw_bytes)

        metadata = AudioMetadataResponse(
            audio_id=audio_id,
            original_filename=safe_name,
            file_format=ext.lstrip("."),
            content_type=file.content_type,
            file_size_bytes=len(raw_bytes),
            sample_rate=audio_info["sample_rate"],
            channels=audio_info["channels"],
            duration=audio_info["duration"],
            is_multichannel=audio_info["is_multichannel"],
            uploaded_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

        meta_path = target_metadata_dir / f"{audio_id}.json"
        meta_path.write_text(json.dumps(metadata.model_dump(), indent=2), encoding="utf-8")

        return AudioUploadResponse(
            status="success",
            message="Audio file uploaded and validated successfully",
            audio_id=audio_id,
            metadata=metadata,
        )

    @app.get(
        "/api/audio/{audio_id}",
        response_model=AudioMetadataResponse,
        tags=["Audio"],
    )
    def get_audio_metadata(audio_id: str) -> AudioMetadataResponse:
        if not _UUID_HEX_RE.match(audio_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid audio_id format.",
            )
        meta_path = target_metadata_dir / f"{audio_id}.json"
        if not meta_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Audio metadata not found for audio_id '{audio_id}'.",
            )
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return AudioMetadataResponse(**data)

    return app


app = create_app()
