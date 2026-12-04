"""Configuration for the SonicLens FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path(os.getenv("SONICLENS_UPLOAD_DIR", str(BACKEND_DIR / "uploads")))
METADATA_DIR = UPLOAD_DIR / ".metadata"

# Default 50 MB limit; configurable via environment variable
MAX_UPLOAD_BYTES = int(os.getenv("SONICLENS_MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))

ALLOWED_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac")

CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv(
        "SONICLENS_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]
