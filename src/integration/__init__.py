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

from src.integration.seld_pipeline import (
    SELDDataLoaders,
    SELDDataPipelineConfig,
    build_seld_dataloaders,
    compute_split_fingerprint,
    validate_split_manifest,
)
from src.integration.starss23_chunking import STARSS23Chunk, chunk_aligned_sample

__all__ = [
    "AlignedSTARSS23Sample",
    "AlignmentWarning",
    "FEATURE_FRAMES_PER_ANNOTATION",
    "FEATURE_HOP_SEC",
    "SELDDataLoaders",
    "SELDDataPipelineConfig",
    "STARSS23Chunk",
    "STARSS23Pair",
    "align_annotations_to_features",
    "align_starss23_sample",
    "annotation_to_feature_range",
    "build_seld_dataloaders",
    "chunk_aligned_sample",
    "compute_split_fingerprint",
    "discover_starss23_pairs",
    "feature_to_annotation_frame",
    "resolve_starss23_roots",
    "to_time_major_features",
    "validate_split_manifest",
]
