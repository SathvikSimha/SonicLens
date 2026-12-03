"""Audio loading and metadata inspection in channels-first format."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioMetadata:
    """Metadata describing an audio recording without requiring the waveform."""

    file_path: str
    sample_rate: int
    channels: int
    num_samples: int
    duration: float
    format: str | None = None
    subtype: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to a plain dictionary."""
        return asdict(self)


@dataclass
class AudioData:
    """Loaded audio waveform in channels-first ``(channels, samples)`` format."""

    audio: np.ndarray
    sample_rate: int
    channels: int
    num_samples: int
    duration: float
    file_path: str
    format: str | None = None
    subtype: str | None = None

    @property
    def metadata(self) -> AudioMetadata:
        """Return an :class:`AudioMetadata` view of this recording."""
        return AudioMetadata(
            file_path=self.file_path,
            sample_rate=self.sample_rate,
            channels=self.channels,
            num_samples=self.num_samples,
            duration=self.duration,
            format=self.format,
            subtype=self.subtype,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert loaded audio and metadata to a dictionary."""
        return {
            "audio": self.audio,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "num_samples": self.num_samples,
            "duration": self.duration,
            "file_path": self.file_path,
            "format": self.format,
            "subtype": self.subtype,
        }


def _validate_audio_file_path(file_path: str | Path) -> Path:
    """Validate that ``file_path`` points to an existing regular file."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    return path


def inspect_audio_metadata(file_path: str | Path) -> AudioMetadata:
    """Inspect audio file metadata without loading the full waveform when possible.

    Uses ``soundfile.info`` for supported formats and falls back to
    :func:`load_audio` for formats not supported by ``libsndfile``.

    Args:
        file_path: Path to the input audio file.

    Returns:
        :class:`AudioMetadata` instance.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist or is not a file.
        ValueError: If the file contains zero samples or zero channels.
        RuntimeError: If the audio file cannot be inspected or decoded.
    """
    path = _validate_audio_file_path(file_path)

    try:
        info = sf.info(str(path))
        if info.channels <= 0 or info.frames <= 0 or info.samplerate <= 0:
            raise ValueError(
                f"Invalid audio metadata in '{path}': "
                f"sr={info.samplerate}, channels={info.channels}, frames={info.frames}."
            )
        return AudioMetadata(
            file_path=str(path),
            sample_rate=int(info.samplerate),
            channels=int(info.channels),
            num_samples=int(info.frames),
            duration=float(info.frames) / float(info.samplerate),
            format=info.format,
            subtype=info.subtype,
        )
    except (sf.LibsndfileError, RuntimeError):
        logger.debug("soundfile.info failed for '%s'; falling back to full load.", path)
        loaded = load_audio(path)
        return loaded.metadata


def load_audio(file_path: str | Path) -> AudioData:
    """Load an audio file in channels-first ``(channels, samples)`` float32 format.

    Preserves the original sample rate and all channels without downmixing.
    Uses ``soundfile`` as the primary decoder and falls back to ``librosa`` for
    formats not supported by ``libsndfile``.

    Args:
        file_path: Path to the input audio file.

    Returns:
        :class:`AudioData` containing the ``(channels, samples)`` waveform and metadata.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist or is not a file.
        ValueError: If the loaded audio is empty or has invalid dimensions.
        RuntimeError: If the audio file cannot be decoded.
    """
    path = _validate_audio_file_path(file_path)
    audio_format: str | None = None
    audio_subtype: str | None = None

    try:
        info = sf.info(str(path))
        audio_format = info.format
        audio_subtype = info.subtype
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        # soundfile returns (samples, channels); transpose to (channels, samples).
        audio = np.ascontiguousarray(data.T, dtype=np.float32)
    except (sf.LibsndfileError, RuntimeError):
        logger.debug("soundfile.read failed for '%s'; falling back to librosa.load.", path)
        try:
            loaded, sample_rate = librosa.load(str(path), sr=None, mono=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to load audio file '{path}': {exc}") from exc

        audio = np.asarray(loaded, dtype=np.float32)
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]
        audio = np.ascontiguousarray(audio, dtype=np.float32)

    if audio.ndim != 2 or audio.shape[0] == 0 or audio.shape[1] == 0:
        raise ValueError(
            f"Loaded audio from '{path}' is empty or has invalid shape {audio.shape}."
        )

    num_channels, num_samples = audio.shape
    duration = float(num_samples) / float(sample_rate)

    logger.debug(
        "Loaded '%s': shape=%s, sr=%d Hz, duration=%.3fs",
        path,
        audio.shape,
        sample_rate,
        duration,
    )

    return AudioData(
        audio=audio,
        sample_rate=int(sample_rate),
        channels=int(num_channels),
        num_samples=int(num_samples),
        duration=duration,
        file_path=str(path),
        format=audio_format,
        subtype=audio_subtype,
    )
