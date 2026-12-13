"""SonicLens Integration Package."""

from src.integration.starss23_alignment import (
    FEATURE_FRAMES_PER_ANNOTATION,
    FEATURE_HOP_SEC,
    AlignedSTARSS23Sample,
    AlignmentWarning,
    STARSS23Pair,
    align_annotations_to_features,
    align_starss23_sample,
    annotation_to_feature_range,
    discover_starss23_pairs,
    feature_to_annotation_frame,
    resolve_starss23_roots,
    to_time_major_features,
)

__all__ = [
    "AlignedSTARSS23Sample",
    "AlignmentWarning",
    "FEATURE_FRAMES_PER_ANNOTATION",
    "FEATURE_HOP_SEC",
    "STARSS23Pair",
    "align_annotations_to_features",
    "align_starss23_sample",
    "annotation_to_feature_range",
    "discover_starss23_pairs",
    "feature_to_annotation_frame",
    "resolve_starss23_roots",
    "to_time_major_features",
]
