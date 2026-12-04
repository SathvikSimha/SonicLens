"""Content-based audio validation and metadata extraction for uploaded files."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

from backend.config import ALLOWED_EXTENSIONS


class AudioValidationError(ValueError):
    """Raised when an uploaded file fails filename, size, or audio content checks."""


def sanitize_filename(filename: str | None) -> tuple[str, str]:
    """Validate and sanitize an uploaded filename, returning ``(safe_name, lower_ext)``."""
    if not filename or not filename.strip():
        raise AudioValidationError("Missing filename.")
    safe_name = Path(filename.strip()).name
    if not safe_name or safe_name in (".", ".."):
        raise AudioValidationError("Invalid filename.")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(ALLOWED_EXTENSIONS)
        raise AudioValidationError(
            f"Unsupported file extension '{ext or 'none'}'. Allowed formats: {allowed}."
        )
    return safe_name, ext


def _validate_wav_bytes(data: bytes) -> dict[str, Any]:
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioValidationError("Invalid or corrupted WAV file: missing RIFF/WAVE header.")
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            frames = wf.getnframes()
            if sr <= 0 or ch <= 0 or frames <= 0:
                raise AudioValidationError("WAV file contains zero audio frames or invalid parameters.")
            return {
                "sample_rate": int(sr),
                "channels": int(ch),
                "duration": round(float(frames) / float(sr), 4),
                "is_multichannel": ch > 1,
            }
    except wave.Error as exc:
        raise AudioValidationError(f"Corrupted WAV file: {exc}") from exc


def _validate_magic_bytes(data: bytes, ext: str) -> None:
    if len(data) < 12:
        raise AudioValidationError(f"Audio file '{ext}' is too small or corrupted.")
    if ext == ".flac":
        if not data.startswith(b"fLaC"):
            raise AudioValidationError("Invalid FLAC file: missing 'fLaC' signature.")
    elif ext == ".ogg":
        if not data.startswith(b"OggS"):
            raise AudioValidationError("Invalid OGG file: missing 'OggS' signature.")
    elif ext == ".mp3":
        is_id3 = data.startswith(b"ID3")
        is_mpeg_sync = len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
        if not (is_id3 or is_mpeg_sync):
            raise AudioValidationError("Invalid MP3 file: missing ID3 tag or MPEG frame sync.")
    elif ext == ".m4a":
        if b"ftyp" not in data[:32]:
            raise AudioValidationError("Invalid M4A file: missing ISO BMFF 'ftyp' box.")
    elif ext == ".aac":
        is_adts = len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xF0) == 0xF0
        is_mp4 = b"ftyp" in data[:32]
        if not (is_adts or is_mp4):
            raise AudioValidationError("Invalid AAC file: missing ADTS sync or container header.")


def validate_and_inspect_audio(data: bytes, ext: str) -> dict[str, Any]:
    """Verify that ``data`` is readable audio matching ``ext`` and extract metadata.

    Preserves multichannel information without downmixing or resampling.
    """
    if not data:
        raise AudioValidationError("Uploaded file is empty (0 bytes).")

    # Primary check via soundfile if installed
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(io.BytesIO(data))
        if info.samplerate <= 0 or info.channels <= 0 or info.frames <= 0:
            raise AudioValidationError("Audio file contains zero frames or invalid stream metadata.")
        return {
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "duration": round(float(info.duration), 4),
            "is_multichannel": info.channels > 1,
        }
    except ImportError:
        pass
    except Exception as exc:
        if ext == ".wav":
            raise AudioValidationError(f"Corrupted or unreadable audio file: {exc}") from exc

    if ext == ".wav":
        return _validate_wav_bytes(data)

    _validate_magic_bytes(data, ext)
    return {
        "sample_rate": None,
        "channels": None,
        "duration": None,
        "is_multichannel": None,
    }
