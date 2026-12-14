"""Dense Multi-ACCDOA target generation and decoding for SonicLens SELD.

Canonical target/prediction tensor layout:
    ``(T_label, max_polyphony, 3, num_classes)``
where axis 2 holds 3D Cartesian unit vectors ``(x, y, z)`` and ``max_polyphony=3``
for Auxiliary Duplicating Permutation Invariant Training (ADPIT).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Sequence

import numpy as np

from src.seld.dataset_loader import AnnotationRecord

LOGGER = logging.getLogger("sonic_lens.seld.targets")


def build_multi_accdoa_target(
    records: Sequence[AnnotationRecord],
    num_label_frames: int,
    num_classes: int = 13,
    max_polyphony: int = 3,
) -> np.ndarray:
    """Convert sparse 100 ms ``AnnotationRecord``s into a dense Multi-ACCDOA tensor.

    Args:
        records: Frame-level annotations (with frame indices already rebased to
            ``0..num_label_frames - 1`` if representing a chunk).
        num_label_frames: Number of 100 ms label frames ``T_label``.
        num_classes: Number of target sound event classes (default ``13``).
        max_polyphony: Maximum simultaneous tracks per class (default ``3``).

    Returns:
        ``float32`` array of shape ``(num_label_frames, max_polyphony, 3, num_classes)``.
    """
    if num_label_frames < 0:
        raise ValueError(f"num_label_frames must be >= 0 (got {num_label_frames}).")
    if num_classes <= 0:
        raise ValueError(f"num_classes must be > 0 (got {num_classes}).")
    if max_polyphony <= 0:
        raise ValueError(f"max_polyphony must be > 0 (got {max_polyphony}).")

    target = np.zeros(
        (num_label_frames, max_polyphony, 3, num_classes),
        dtype=np.float32,
    )
    if num_label_frames == 0 or not records:
        return target

    grouped: dict[tuple[int, int], list[AnnotationRecord]] = {}
    for rec in records:
        if not (0 <= rec.frame < num_label_frames):
            LOGGER.warning(
                "Skipping out-of-range annotation frame %d (valid: 0..%d).",
                rec.frame,
                num_label_frames - 1,
            )
            continue
        if not (0 <= rec.class_index < num_classes):
            LOGGER.warning(
                "Skipping out-of-range class_index %d (valid: 0..%d).",
                rec.class_index,
                num_classes - 1,
            )
            continue
        grouped.setdefault((rec.frame, rec.class_index), []).append(rec)

    for (frame_idx, class_idx), recs in grouped.items():
        recs_sorted = sorted(recs, key=lambda r: r.source_index)
        if len(recs_sorted) > max_polyphony:
            LOGGER.warning(
                "Frame %d, class %d has %d simultaneous sources (> max_polyphony=%d); truncating.",
                frame_idx,
                class_idx,
                len(recs_sorted),
                max_polyphony,
            )
        for track_idx, rec in enumerate(recs_sorted[:max_polyphony]):
            x, y, z = rec.to_cartesian()
            target[frame_idx, track_idx, 0, class_idx] = np.float32(x)
            target[frame_idx, track_idx, 1, class_idx] = np.float32(y)
            target[frame_idx, track_idx, 2, class_idx] = np.float32(z)

    return target


def cartesian_to_spherical_deg(x: float, y: float, z: float) -> tuple[int, int]:
    """Convert a 3D Cartesian vector ``(x, y, z)`` to integer ``(azimuth_deg, elevation_deg)``."""
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= 1e-12:
        return 0, 0
    ux, uy, uz = x / norm, y / norm, max(-1.0, min(1.0, z / norm))
    az_deg = int(round(math.degrees(math.atan2(uy, ux))))
    if az_deg == -180:
        az_deg = 180
    el_deg = int(round(math.degrees(math.asin(uz))))
    return az_deg, el_deg


def decode_multi_accdoa_target(
    predictions: np.ndarray,
    activity_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Decode a ``(T_label, max_polyphony, 3, num_classes)`` tensor into active events.

    Returns a list of event dictionaries sorted by ``(frame, class_index, track_index)``.
    """
    arr = np.asarray(predictions, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[2] != 3:
        raise ValueError(
            "Expected Multi-ACCDOA tensor of shape (T_label, max_polyphony, 3, num_classes), "
            f"got {arr.shape}."
        )

    norms = np.linalg.norm(arr, axis=2)  # (T_label, max_polyphony, num_classes)
    t_idx, track_idx, cls_idx = np.where(norms >= activity_threshold)

    events: list[dict[str, Any]] = []
    for f_i, tr_i, c_i in zip(t_idx.tolist(), track_idx.tolist(), cls_idx.tolist()):
        vec = arr[f_i, tr_i, :, c_i]
        mag = float(norms[f_i, tr_i, c_i])
        ux, uy, uz = (float(vec[0]) / mag, float(vec[1]) / mag, float(vec[2]) / mag)
        az_deg, el_deg = cartesian_to_spherical_deg(ux, uy, uz)
        events.append(
            {
                "frame": f_i,
                "class_index": c_i,
                "track_index": tr_i,
                "azimuth_deg": az_deg,
                "elevation_deg": el_deg,
                "confidence": mag,
                "cartesian_xyz": (ux, uy, uz),
            }
        )

    events.sort(key=lambda e: (e["frame"], e["class_index"], e["track_index"]))
    return events
