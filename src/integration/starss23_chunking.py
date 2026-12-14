"""Model-agnostic feature and annotation chunking for aligned STARSS23 samples.

Slices an :class:`~src.integration.starss23_alignment.AlignedSTARSS23Sample` into
fixed-length (or padded final) chunks in annotation frames while strictly
preserving the 5:1 temporal synchronization between 20 ms FOA feature frames
and 100 ms STARSS23 annotation frames.

Does NOT generate Multi-ACCDOA targets, permute model input axes, or enforce
train/validation/test split policies.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from src.audio_processing.utils import validate_positive_int
from src.integration.starss23_alignment import (
    FEATURE_FRAMES_PER_ANNOTATION,
    AlignedSTARSS23Sample,
)
from src.seld.dataset_loader import FRAME_DURATION_SEC, AnnotationRecord


@dataclass
class STARSS23Chunk:
    """Single synchronized feature–annotation chunk from an aligned STARSS23 sample."""

    recording_id: str
    partition: str
    chunk_index: int
    start_label_frame: int
    end_label_frame: int
    start_feature_frame: int
    end_feature_frame: int
    start_time_sec: float
    end_time_sec: float
    valid_label_frames: int
    valid_feature_frames: int
    is_complete: bool
    is_padded: bool
    features: np.ndarray
    annotations: list[AnnotationRecord]

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable metadata summary without the feature tensor."""
        return {
            "recording_id": self.recording_id,
            "partition": self.partition,
            "chunk_index": self.chunk_index,
            "start_label_frame": self.start_label_frame,
            "end_label_frame": self.end_label_frame,
            "start_feature_frame": self.start_feature_frame,
            "end_feature_frame": self.end_feature_frame,
            "start_time_sec": self.start_time_sec,
            "end_time_sec": self.end_time_sec,
            "valid_label_frames": self.valid_label_frames,
            "valid_feature_frames": self.valid_feature_frames,
            "is_complete": self.is_complete,
            "is_padded": self.is_padded,
            "features_shape": list(self.features.shape),
            "annotations_count": len(self.annotations),
        }


def _validate_aligned_sample(sample: AlignedSTARSS23Sample) -> int:
    """Validate aligned sample dimensions and 5:1 frame consistency."""
    if not isinstance(sample.features, np.ndarray) or sample.features.ndim != 3:
        raise ValueError(
            "AlignedSTARSS23Sample.features must be a 3D time-major array (T_feat, C, F)."
        )
    total_label_frames = int(sample.valid_annotation_frame_count)
    if total_label_frames < 0:
        raise ValueError(
            f"valid_annotation_frame_count must be >= 0 (got {total_label_frames})."
        )
    required_feat_frames = total_label_frames * FEATURE_FRAMES_PER_ANNOTATION
    if sample.features.shape[0] < required_feat_frames:
        raise ValueError(
            f"Sample '{sample.recording_id}' has {sample.features.shape[0]} feature frames, "
            f"which is fewer than {required_feat_frames} required for {total_label_frames} "
            "annotation frames at 5:1 ratio."
        )
    return total_label_frames


def chunk_aligned_sample(
    sample: AlignedSTARSS23Sample,
    chunk_label_frames: int,
    stride_label_frames: int | None = None,
    pad_last: bool = True,
) -> list[STARSS23Chunk]:
    """Slice an :class:`AlignedSTARSS23Sample` into synchronized chunks.

    Args:
        sample: Aligned recording produced by :func:`align_starss23_sample`.
            Never mutated in place.
        chunk_label_frames: Target chunk length in 100 ms annotation frames (> 0).
            Each chunk covers ``5 * chunk_label_frames`` 20 ms feature frames.
        stride_label_frames: Step between consecutive chunks in annotation frames (> 0).
            Defaults to ``chunk_label_frames`` (non-overlapping chunks).
        pad_last: If True, zero-pad an incomplete trailing chunk's features to
            ``5 * chunk_label_frames``; if False, drop incomplete trailing chunks.

    Returns:
        Ordered list of :class:`STARSS23Chunk` objects with annotation frame
        indices rebased to ``0`` relative to each chunk start.
    """
    validate_positive_int(chunk_label_frames, "chunk_label_frames")
    if stride_label_frames is None:
        stride = chunk_label_frames
    else:
        validate_positive_int(stride_label_frames, "stride_label_frames")
        stride = stride_label_frames
    total_label_frames = _validate_aligned_sample(sample)
    if total_label_frames == 0:
        return []

    target_feat_frames = chunk_label_frames * FEATURE_FRAMES_PER_ANNOTATION
    chunks: list[STARSS23Chunk] = []
    start_label = 0
    chunk_idx = 0

    while start_label < total_label_frames:
        end_label = min(start_label + chunk_label_frames, total_label_frames)
        valid_label = end_label - start_label
        is_complete = valid_label == chunk_label_frames

        if not is_complete and not pad_last:
            break

        start_feat = start_label * FEATURE_FRAMES_PER_ANNOTATION
        end_feat = end_label * FEATURE_FRAMES_PER_ANNOTATION
        valid_feat = end_feat - start_feat

        feat_slice = np.array(sample.features[start_feat:end_feat], copy=True)
        is_padded = False
        if not is_complete and pad_last:
            pad_rows = target_feat_frames - valid_feat
            pad_block = np.zeros(
                (pad_rows, *feat_slice.shape[1:]),
                dtype=feat_slice.dtype,
            )
            feat_slice = np.concatenate([feat_slice, pad_block], axis=0)
            is_padded = True

        chunk_annotations = [
            replace(rec, frame=rec.frame - start_label)
            for rec in sample.valid_annotations
            if start_label <= rec.frame < end_label
        ]

        chunks.append(
            STARSS23Chunk(
                recording_id=sample.recording_id,
                partition=sample.partition,
                chunk_index=chunk_idx,
                start_label_frame=start_label,
                end_label_frame=end_label,
                start_feature_frame=start_feat,
                end_feature_frame=end_feat,
                start_time_sec=round(start_label * FRAME_DURATION_SEC, 3),
                end_time_sec=round(end_label * FRAME_DURATION_SEC, 3),
                valid_label_frames=valid_label,
                valid_feature_frames=valid_feat,
                is_complete=is_complete,
                is_padded=is_padded,
                features=feat_slice,
                annotations=chunk_annotations,
            )
        )

        if end_label == total_label_frames:
            break
        start_label += stride
        chunk_idx += 1

    return chunks
