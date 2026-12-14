"""Unit tests for model-agnostic STARSS23 feature and annotation chunking."""

from __future__ import annotations

import unittest

import numpy as np

from src.integration import STARSS23Chunk, chunk_aligned_sample
from src.integration.starss23_alignment import (
    FEATURE_FRAMES_PER_ANNOTATION,
    AlignedSTARSS23Sample,
)
from src.seld.dataset_loader import AnnotationRecord


def _make_synthetic_sample(
    num_label_frames: int,
    annotations: list[AnnotationRecord] | None = None,
    recording_id: str = "dev-train-sony/synth_001",
    partition: str = "dev-train-sony",
) -> AlignedSTARSS23Sample:
    """Create a synthetic AlignedSTARSS23Sample with distinct per-frame values."""
    num_feat_frames = num_label_frames * FEATURE_FRAMES_PER_ANNOTATION
    features = np.zeros((num_feat_frames, 7, 64), dtype=np.float32)
    for f_idx in range(num_feat_frames):
        features[f_idx, :, :] = float(f_idx + 1)
    return AlignedSTARSS23Sample(
        recording_id=recording_id,
        partition=partition,
        audio_path=f"data/raw/starss23/{recording_id}.wav",
        annotation_path=f"data/raw/starss23/{recording_id}.csv",
        sample_rate=24000,
        num_samples=num_feat_frames * 480,
        duration_sec=num_label_frames * 0.1,
        features=features,
        valid_annotations=list(annotations or []),
        feature_frame_count=num_feat_frames,
        valid_annotation_frame_count=num_label_frames,
    )


class TestSTARSS23Chunking(unittest.TestCase):
    """Focused tests for chunk_aligned_sample()."""

    def test_exact_non_overlapping_chunks_and_boundary_annotations(self) -> None:
        # 10 label frames (50 feature frames), chunk=5, stride=5 -> 2 exact chunks
        anns = [
            AnnotationRecord(0, 1, "Male speech, man speaking", 0, 10, 0, 100),
            AnnotationRecord(4, 1, "Male speech, man speaking", 0, 15, 0, 100),  # last frame of chunk 0
            AnnotationRecord(5, 2, "Clapping", 1, -20, 5, 150),  # first frame of chunk 1
            AnnotationRecord(9, 2, "Clapping", 1, -25, 5, 150),  # last frame of chunk 1
        ]
        sample = _make_synthetic_sample(10, annotations=anns)
        chunks = chunk_aligned_sample(sample, chunk_label_frames=5)

        self.assertEqual(len(chunks), 2)
        self.assertIsInstance(chunks[0], STARSS23Chunk)

        # Chunk 0
        c0 = chunks[0]
        self.assertEqual(c0.recording_id, "dev-train-sony/synth_001")
        self.assertEqual(c0.partition, "dev-train-sony")
        self.assertEqual(c0.chunk_index, 0)
        self.assertEqual((c0.start_label_frame, c0.end_label_frame), (0, 5))
        self.assertEqual((c0.start_feature_frame, c0.end_feature_frame), (0, 25))
        self.assertEqual((c0.start_time_sec, c0.end_time_sec), (0.0, 0.5))
        self.assertEqual(c0.valid_label_frames, 5)
        self.assertEqual(c0.valid_feature_frames, 25)
        self.assertTrue(c0.is_complete)
        self.assertFalse(c0.is_padded)
        self.assertEqual(c0.features.shape, (25, 7, 64))
        self.assertEqual(c0.features[0, 0, 0], 1.0)
        self.assertEqual(c0.features[24, 0, 0], 25.0)
        self.assertEqual([a.frame for a in c0.annotations], [0, 4])

        # Chunk 1: annotations rebased to 0..4 and features sliced 25..50
        c1 = chunks[1]
        self.assertEqual(c1.chunk_index, 1)
        self.assertEqual((c1.start_label_frame, c1.end_label_frame), (5, 10))
        self.assertEqual((c1.start_feature_frame, c1.end_feature_frame), (25, 50))
        self.assertEqual((c1.start_time_sec, c1.end_time_sec), (0.5, 1.0))
        self.assertEqual(c1.features.shape, (25, 7, 64))
        self.assertEqual(c1.features[0, 0, 0], 26.0)
        self.assertEqual(c1.features[24, 0, 0], 50.0)
        self.assertEqual([a.frame for a in c1.annotations], [0, 4])
        self.assertEqual(c1.annotations[0].class_index, 2)

    def test_overlapping_stride_and_incomplete_final_chunk_pad_vs_drop(self) -> None:
        # 8 label frames, chunk=5, stride=3 -> [0..5), [3..8)
        # Wait: stride=4 -> [0..5), [4..8) (incomplete tail of 4 label frames = 20 feat frames)
        anns = [AnnotationRecord(4, 0, "Female speech, woman speaking", 0, 0, 0, 100),
                AnnotationRecord(7, 0, "Female speech, woman speaking", 0, 5, 0, 100)]
        sample = _make_synthetic_sample(8, annotations=anns)

        padded_chunks = chunk_aligned_sample(
            sample, chunk_label_frames=5, stride_label_frames=4, pad_last=True
        )
        self.assertEqual(len(padded_chunks), 2)
        tail = padded_chunks[1]
        self.assertEqual((tail.start_label_frame, tail.end_label_frame), (4, 8))
        self.assertEqual(tail.valid_label_frames, 4)
        self.assertEqual(tail.valid_feature_frames, 20)
        self.assertFalse(tail.is_complete)
        self.assertTrue(tail.is_padded)
        self.assertEqual(tail.features.shape, (25, 7, 64))
        # Valid frames 0..19 have non-zero values; padded frames 20..24 are zeros.
        self.assertEqual(tail.features[19, 0, 0], 40.0)
        self.assertTrue(np.all(tail.features[20:] == 0.0))
        self.assertEqual([a.frame for a in tail.annotations], [0, 3])

        dropped_chunks = chunk_aligned_sample(
            sample, chunk_label_frames=5, stride_label_frames=4, pad_last=False
        )
        self.assertEqual(len(dropped_chunks), 1)
        self.assertTrue(dropped_chunks[0].is_complete)

    def test_short_recording_shorter_than_chunk_length(self) -> None:
        anns = [AnnotationRecord(2, 3, "Telephone", 0, 45, -10, 200)]
        sample = _make_synthetic_sample(3, annotations=anns)

        padded = chunk_aligned_sample(sample, chunk_label_frames=5, pad_last=True)
        self.assertEqual(len(padded), 1)
        self.assertFalse(padded[0].is_complete)
        self.assertTrue(padded[0].is_padded)
        self.assertEqual(padded[0].valid_label_frames, 3)
        self.assertEqual(padded[0].valid_feature_frames, 15)
        self.assertEqual(padded[0].features.shape, (25, 7, 64))
        self.assertTrue(np.all(padded[0].features[15:] == 0.0))
        self.assertEqual([a.frame for a in padded[0].annotations], [2])

        dropped = chunk_aligned_sample(sample, chunk_label_frames=5, pad_last=False)
        self.assertEqual(dropped, [])

    def test_original_aligned_sample_is_never_mutated(self) -> None:
        anns = [AnnotationRecord(6, 1, "Male speech, man speaking", 0, 10, 0, 100)]
        sample = _make_synthetic_sample(10, annotations=anns)
        feat_snapshot = sample.features.copy()

        chunks = chunk_aligned_sample(sample, chunk_label_frames=5)
        chunks[1].features[:] = -999.0
        chunks[1].annotations.clear()

        np.testing.assert_array_equal(sample.features, feat_snapshot)
        self.assertEqual(len(sample.valid_annotations), 1)
        self.assertEqual(sample.valid_annotations[0].frame, 6)

    def test_zero_frames_and_invalid_parameters(self) -> None:
        empty_sample = _make_synthetic_sample(0)
        self.assertEqual(chunk_aligned_sample(empty_sample, chunk_label_frames=5), [])

        sample = _make_synthetic_sample(5)
        for bad in (0, -2):
            with self.assertRaises(ValueError):
                chunk_aligned_sample(sample, chunk_label_frames=bad)
            with self.assertRaises(ValueError):
                chunk_aligned_sample(sample, chunk_label_frames=5, stride_label_frames=bad)


if __name__ == "__main__":
    unittest.main()
