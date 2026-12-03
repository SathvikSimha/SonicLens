"""Shared validation helpers and constants for SonicLens audio processing."""

from __future__ import annotations

import numpy as np

SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (
    ".wav",
    ".flac",
    ".ogg",
    ".mp3",
    ".m4a",
    ".aac",
)


def validate_audio_array(audio: np.ndarray) -> None:
    """Validate that ``audio`` is a non-empty 2D array in ``(channels, samples)`` format.

    Args:
        audio: Input array to validate.

    Raises:
        TypeError: If ``audio`` is not a ``numpy.ndarray``.
        ValueError: If ``audio`` is not 2D or has zero channels or zero samples.
    """
    if not isinstance(audio, np.ndarray):
        raise TypeError(f"audio must be a numpy.ndarray (got {type(audio).__name__}).")
    if audio.ndim != 2:
        raise ValueError(
            f"audio must be 2D with shape (channels, samples), got shape {audio.shape}."
        )
    if audio.shape[0] == 0 or audio.shape[1] == 0:
        raise ValueError(f"audio must be non-empty, got shape {audio.shape}.")


def validate_channel(audio: np.ndarray, channel: int) -> None:
    """Validate that ``channel`` is a valid zero-based channel index for ``audio``.

    Args:
        audio: 2D audio array of shape ``(channels, samples)``.
        channel: Zero-based channel index.

    Raises:
        TypeError: If ``channel`` is not an integer.
        ValueError: If ``channel`` is out of bounds.
    """
    if isinstance(channel, bool) or not isinstance(channel, (int, np.integer)):
        raise TypeError(f"channel must be an integer (got {type(channel).__name__}).")
    if channel < 0 or channel >= audio.shape[0]:
        raise ValueError(
            f"channel index {channel} out of range for audio with {audio.shape[0]} channel(s)."
        )


def validate_positive_int(value: int, name: str) -> None:
    """Validate that ``value`` is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer (got {type(value).__name__}).")
    if value <= 0:
        raise ValueError(f"{name} must be > 0 (got {value}).")


def validate_positive_float(value: float, name: str) -> None:
    """Validate that ``value`` is a positive real number (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a number (got {type(value).__name__}).")
    if value <= 0:
        raise ValueError(f"{name} must be > 0 (got {value}).")
