"""STARSS23 feature–annotation alignment adapter for SonicLens Phase 3.

Connects :mod:`src.audio_processing.foa_features` (20 ms / 50 Hz FOA log-Mel + IV
features) with :mod:`src.seld.dataset_loader` (100 ms / 10 Hz sparse
``AnnotationRecord`` objects) without modifying either module or dataset files.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.audio_processing.foa_features import (
    OUTPUT_CHANNEL_NAMES,
    FOAConfig,
    extract_foa_features,
)
from src.audio_processing.loader import load_audio
from src.seld.dataset_loader import (
    FRAME_DURATION_SEC,
    STARSS23_SPLITS,
    AnnotationRecord,
    parse_starss23_csv,
)

LOGGER = logging.getLogger("sonic_lens.integration.starss23_alignment")

FEATURE_HOP_SEC: float = 0.02  # 480 samples / 24,000 Hz = 20 ms
FEATURE_FRAMES_PER_ANNOTATION: int = 5  # 100 ms / 20 ms = 5


@dataclass(frozen=True)
class STARSS23Pair:
    """Matched STARSS23 FOA audio and CSV annotation pair."""

    recording_id: str
    partition: str
    audio_path: Path
    annotation_path: Path


@dataclass(frozen=True)
class AlignmentWarning:
    """Structured warning emitted when annotations are dropped or absent."""

    recording_id: str
    code: str
    valid_annotation_frame_count: int
    dropped_frame_indices: tuple[int, ...]
    dropped_records_count: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Convert warning to a plain dictionary."""
        return asdict(self)


@dataclass
class AlignedSTARSS23Sample:
    """Aligned time-major FOA features and validated STARSS23 annotations."""

    recording_id: str
    partition: str
    audio_path: str
    annotation_path: str
    sample_rate: int
    num_samples: int
    duration_sec: float
    features: np.ndarray
    valid_annotations: list[AnnotationRecord]
    feature_frame_count: int
    valid_annotation_frame_count: int
    alignment_metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[AlignmentWarning] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the aligned sample."""
        return {
            "recording_id": self.recording_id,
            "partition": self.partition,
            "audio_path": self.audio_path,
            "annotation_path": self.annotation_path,
            "sample_rate": self.sample_rate,
            "num_samples": self.num_samples,
            "duration_sec": round(self.duration_sec, 6),
            "features_shape": list(self.features.shape),
            "features_dtype": str(self.features.dtype),
            "feature_frame_count": self.feature_frame_count,
            "valid_annotation_frame_count": self.valid_annotation_frame_count,
            "valid_annotations_count": len(self.valid_annotations),
            "alignment_metadata": dict(self.alignment_metadata),
            "warnings": [w.to_dict() for w in self.warnings],
        }


def resolve_starss23_roots(
    dataset_dir: str | Path = Path("data/raw/starss23"),
    audio_format: str = "foa",
) -> tuple[Path, Path]:
    """Resolve actual FOA/MIC audio and metadata directories, handling double nesting.

    Supports both ``<dataset_dir>/foa_dev/<split>/`` and the extracted double-nested
    layout ``<dataset_dir>/foa_dev/foa_dev/<split>/`` (and likewise for ``metadata_dev``).
    """
    if audio_format not in ("foa", "mic"):
        raise ValueError(f"audio_format must be 'foa' or 'mic', got '{audio_format}'.")

    root = Path(dataset_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"STARSS23 root directory not found: {root}")

    audio_outer = root / f"{audio_format}_dev"
    meta_outer = root / "metadata_dev"

    audio_inner = audio_outer / f"{audio_format}_dev"
    meta_inner = meta_outer / "metadata_dev"

    audio_root = audio_inner if audio_inner.is_dir() else audio_outer
    meta_root = meta_inner if meta_inner.is_dir() else meta_outer

    if not audio_root.is_dir():
        raise NotADirectoryError(f"STARSS23 audio directory not found: {audio_root}")
    if not meta_root.is_dir():
        raise NotADirectoryError(f"STARSS23 metadata directory not found: {meta_root}")

    return audio_root, meta_root


def discover_starss23_pairs(
    dataset_dir: str | Path = Path("data/raw/starss23"),
    audio_format: str = "foa",
    partitions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Discover and match STARSS23 audio and CSV pairs using partition-relative IDs."""
    audio_root, meta_root = resolve_starss23_roots(dataset_dir, audio_format=audio_format)
    allowed_parts = set(partitions) if partitions is not None else None

    def _scan(root: Path, ext: str) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for path in sorted(root.rglob(f"*{ext}")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            partition = rel.parts[0] if len(rel.parts) > 1 else ""
            if allowed_parts is not None and partition not in allowed_parts:
                continue
            key = rel.with_suffix("").as_posix()
            found[key] = path
        return found

    audio_map = _scan(audio_root, ".wav")
    meta_map = _scan(meta_root, ".csv")

    matched_keys = sorted(set(audio_map) & set(meta_map))
    missing_annotations = sorted(set(audio_map) - set(meta_map))
    missing_audio = sorted(set(meta_map) - set(audio_map))

    pairs = [
        STARSS23Pair(
            recording_id=key,
            partition=key.split("/", 1)[0] if "/" in key else "",
            audio_path=audio_map[key],
            annotation_path=meta_map[key],
        )
        for key in matched_keys
    ]

    return {
        "audio_root": str(audio_root),
        "meta_root": str(meta_root),
        "expected_partitions": list(STARSS23_SPLITS),
        "total_audio_files": len(audio_map),
        "total_annotation_files": len(meta_map),
        "matched_count": len(pairs),
        "pairs": pairs,
        "missing_annotations": missing_annotations,
        "missing_audio": missing_audio,
    }


def to_time_major_features(features_cft: np.ndarray) -> np.ndarray:
    """Transpose FOA features from ``(C, F, T_feat)`` to ``(T_feat, C, F)`` without mutating input."""
    arr = np.asarray(features_cft, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D FOA features (C, F, T_feat), got shape {arr.shape}.")
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.float32)


def annotation_to_feature_range(annotation_frame: int) -> tuple[int, int]:
    """Return ``(start_feat_frame, end_feat_frame_exclusive)`` for 100 ms frame ``k``."""
    if annotation_frame < 0:
        raise ValueError(f"annotation_frame must be >= 0 (got {annotation_frame}).")
    start = annotation_frame * FEATURE_FRAMES_PER_ANNOTATION
    return start, start + FEATURE_FRAMES_PER_ANNOTATION


def feature_to_annotation_frame(feature_frame: int) -> int:
    """Map a 20 ms feature-frame index to its enclosing 100 ms annotation-frame index."""
    if feature_frame < 0:
        raise ValueError(f"feature_frame must be >= 0 (got {feature_frame}).")
    return feature_frame // FEATURE_FRAMES_PER_ANNOTATION


def align_annotations_to_features(
    recording_id: str,
    features_time_major: np.ndarray,
    records: Sequence[AnnotationRecord],
) -> tuple[list[AnnotationRecord], int, dict[str, Any], list[AlignmentWarning]]:
    """Validate and align sparse 100 ms ``AnnotationRecord``s against ``(T_feat, 7, 64)`` features."""
    if features_time_major.ndim != 3:
        raise ValueError(
            f"Expected 3D time-major features (T_feat, C, F), got shape {features_time_major.shape}."
        )

    t_feat = int(features_time_major.shape[0])
    valid_label_frames = t_feat // FEATURE_FRAMES_PER_ANNOTATION

    valid_records: list[AnnotationRecord] = []
    dropped_records: list[AnnotationRecord] = []

    for rec in records:
        if 0 <= rec.frame < valid_label_frames:
            valid_records.append(rec)
        else:
            dropped_records.append(rec)

    dropped_frames = tuple(sorted({r.frame for r in dropped_records}))
    warnings: list[AlignmentWarning] = []

    if dropped_records:
        msg = (
            f"Recording '{recording_id}': dropped {len(dropped_records)} out-of-range "
            f"annotation record(s) at frame(s) {list(dropped_frames)} "
            f"(valid annotation frames: 0..{max(valid_label_frames - 1, 0)}, "
            f"count={valid_label_frames})."
        )
        LOGGER.warning("%s", msg)
        warnings.append(
            AlignmentWarning(
                recording_id=recording_id,
                code="OUT_OF_RANGE_ANNOTATION_FRAMES",
                valid_annotation_frame_count=valid_label_frames,
                dropped_frame_indices=dropped_frames,
                dropped_records_count=len(dropped_records),
                message=msg,
            )
        )

    if len(records) == 0:
        msg = f"Recording '{recording_id}': annotation CSV contains 0 records."
        LOGGER.warning("%s", msg)
        warnings.append(
            AlignmentWarning(
                recording_id=recording_id,
                code="EMPTY_ANNOTATIONS",
                valid_annotation_frame_count=valid_label_frames,
                dropped_frame_indices=(),
                dropped_records_count=0,
                message=msg,
            )
        )
    elif not valid_records:
        msg = f"Recording '{recording_id}': no valid annotation records remain after boundary filtering."
        LOGGER.warning("%s", msg)
        warnings.append(
            AlignmentWarning(
                recording_id=recording_id,
                code="NO_VALID_ANNOTATIONS",
                valid_annotation_frame_count=valid_label_frames,
                dropped_frame_indices=dropped_frames,
                dropped_records_count=len(dropped_records),
                message=msg,
            )
        )

    metadata: dict[str, Any] = {
        "feature_layout": "(T_feat, 7, 64)",
        "channel_order": list(OUTPUT_CHANNEL_NAMES),
        "feature_hop_sec": FEATURE_HOP_SEC,
        "annotation_hop_sec": FRAME_DURATION_SEC,
        "frames_per_annotation": FEATURE_FRAMES_PER_ANNOTATION,
        "total_raw_annotations": len(records),
        "valid_annotations_count": len(valid_records),
        "dropped_annotations_count": len(dropped_records),
        "dropped_frame_indices": list(dropped_frames),
    }
    return valid_records, valid_label_frames, metadata, warnings


def align_starss23_sample(
    audio_path: str | Path,
    annotation_path: str | Path,
    recording_id: str | None = None,
    partition: str = "",
    foa_config: FOAConfig | None = None,
) -> AlignedSTARSS23Sample:
    """Load one STARSS23 FOA WAV + CSV pair, extract features, and align annotations."""
    a_path = Path(audio_path)
    c_path = Path(annotation_path)
    rec_id = recording_id or (f"{partition}/{a_path.stem}" if partition else a_path.stem)

    loaded = load_audio(a_path)
    features_cft = extract_foa_features(
        loaded.audio,
        sample_rate=loaded.sample_rate,
        config=foa_config,
    )
    features_tcf = to_time_major_features(features_cft)
    raw_records = parse_starss23_csv(c_path)

    valid_records, valid_label_frames, align_meta, warnings = align_annotations_to_features(
        recording_id=rec_id,
        features_time_major=features_tcf,
        records=raw_records,
    )

    return AlignedSTARSS23Sample(
        recording_id=rec_id,
        partition=partition,
        audio_path=str(a_path),
        annotation_path=str(c_path),
        sample_rate=loaded.sample_rate,
        num_samples=loaded.num_samples,
        duration_sec=loaded.duration,
        features=features_tcf,
        valid_annotations=valid_records,
        feature_frame_count=int(features_tcf.shape[0]),
        valid_annotation_frame_count=valid_label_frames,
        alignment_metadata=align_meta,
        warnings=warnings,
    )
