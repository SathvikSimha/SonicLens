"""Configurable time-domain audio segmentation with overlap and padding."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.audio_processing.utils import (
    validate_audio_array,
    validate_positive_float,
    validate_positive_int,
)

logger = logging.getLogger(__name__)


@dataclass
class AudioSegment:
    """Single fixed-window (or final partial) audio segment with timestamps."""

    index: int
    audio: np.ndarray
    start_time: float
    end_time: float
    actual_samples: int
    is_complete: bool
    is_padded: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert segment to a plain dictionary."""
        return {
            "index": self.index,
            "audio": self.audio,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "actual_samples": self.actual_samples,
            "is_complete": self.is_complete,
            "is_padded": self.is_padded,
        }


def segment_audio(
    audio: np.ndarray,
    sample_rate: int,
    segment_duration: float,
    overlap: float = 0.0,
    pad_last: bool = True,
) -> list[AudioSegment]:
    """Split ``audio`` into fixed-duration segments with configurable overlap.

    Preserves all channels in ``(channels, samples)`` layout.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        sample_rate: Sample rate of ``audio`` in Hz.
        segment_duration: Target segment duration in seconds (> 0).
        overlap: Overlap between consecutive segments in seconds
            (must satisfy ``0 <= overlap < segment_duration``).
        pad_last: If ``True``, zero-pad an incomplete final segment to
            ``segment_duration``. If ``False``, keep its actual sample count.

    Returns:
        List of :class:`AudioSegment` instances ordered chronologically.

    Raises:
        TypeError: If ``audio`` or numeric parameters have invalid types.
        ValueError: If parameters are out of valid bounds or yield non-positive
            sample step sizes.
    """
    validate_audio_array(audio)
    validate_positive_int(sample_rate, "sample_rate")
    validate_positive_float(segment_duration, "segment_duration")

    if isinstance(overlap, bool) or not isinstance(overlap, (int, float, np.number)):
        raise TypeError(f"overlap must be a number (got {type(overlap).__name__}).")
    if overlap < 0 or overlap >= segment_duration:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < segment_duration "
            f"(got overlap={overlap}, segment_duration={segment_duration})."
        )

    segment_samples = int(round(float(segment_duration) * float(sample_rate)))
    overlap_samples = int(round(float(overlap) * float(sample_rate)))
    step_samples = segment_samples - overlap_samples

    if segment_samples <= 0 or step_samples <= 0:
        raise ValueError(
            "segment_duration and overlap produce invalid sample counts "
            f"(segment_samples={segment_samples}, step_samples={step_samples})."
        )

    _, total_samples = audio.shape
    segments: list[AudioSegment] = []
    start_idx = 0
    seg_idx = 0

    while start_idx < total_samples:
        end_idx = min(start_idx + segment_samples, total_samples)
        actual_samples = end_idx - start_idx
        is_complete = actual_samples == segment_samples
        chunk = np.array(audio[:, start_idx:end_idx], dtype=np.float32, copy=True)

        is_padded = False
        if not is_complete and pad_last:
            pad_width = segment_samples - actual_samples
            chunk = np.pad(chunk, ((0, 0), (0, pad_width)), mode="constant")
            is_padded = True

        segments.append(
            AudioSegment(
                index=seg_idx,
                audio=chunk,
                start_time=float(start_idx) / float(sample_rate),
                end_time=float(end_idx) / float(sample_rate),
                actual_samples=int(actual_samples),
                is_complete=bool(is_complete),
                is_padded=bool(is_padded),
            )
        )

        if end_idx == total_samples:
            break

        start_idx += step_samples
        seg_idx += 1

    logger.debug(
        "Segmented %d samples (sr=%d Hz) into %d segment(s) "
        "(segment_samples=%d, step_samples=%d, pad_last=%s).",
        total_samples,
        sample_rate,
        len(segments),
        segment_samples,
        step_samples,
        pad_last,
    )
    return segments
