"""Unit and targeted integration tests for STARSS23 feature–annotation alignment."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.integration.starss23_alignment import (
    align_annotations_to_features,
    align_starss23_sample,
    annotation_to_feature_range,
    discover_starss23_pairs,
    feature_to_annotation_frame,
    resolve_starss23_roots,
    to_time_major_features,
)
from src.seld.dataset_loader import AnnotationRecord


def _write_foa_wav(path: Path, sr: int = 24000, num_samples: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((num_samples, 4), dtype=np.float32)
    sf.write(str(path), data, sr, subtype="PCM_16")


def _write_csv(path: Path, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


class TestSTARSS23Alignment(unittest.TestCase):
    def test_nested_directory_resolution_and_pair_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            foa_nested = root / "foa_dev" / "foa_dev"
            meta_nested = root / "metadata_dev" / "metadata_dev"

            _write_foa_wav(foa_nested / "dev-train-sony" / "mix001.wav")
            _write_foa_wav(foa_nested / "dev-test-tau" / "mix002.wav")
            _write_csv(meta_nested / "dev-train-sony" / "mix001.csv", [[0, 1, 0, 10, 0, 100]])

            audio_root, meta_root = resolve_starss23_roots(root)
            self.assertEqual(audio_root, foa_nested)
            self.assertEqual(meta_root, meta_nested)

            discovered = discover_starss23_pairs(root)
            self.assertEqual(discovered["total_audio_files"], 2)
            self.assertEqual(discovered["total_annotation_files"], 1)
            self.assertEqual(discovered["matched_count"], 1)
            self.assertEqual(discovered["pairs"][0].recording_id, "dev-train-sony/mix001")
            self.assertEqual(discovered["pairs"][0].partition, "dev-train-sony")
            self.assertEqual(discovered["missing_annotations"], ["dev-test-tau/mix002"])

    def test_feature_transposition_and_5_to_1_mapping(self) -> None:
        cft = np.arange(7 * 64 * 15, dtype=np.float32).reshape(7, 64, 15)
        cft_copy = cft.copy()
        tcf = to_time_major_features(cft)

        self.assertEqual(tcf.shape, (15, 7, 64))
        self.assertEqual(tcf.dtype, np.float32)
        self.assertTrue(np.array_equal(cft, cft_copy))
        self.assertTrue(np.array_equal(tcf[3, 2, 10], cft[2, 10, 3]))

        self.assertEqual(annotation_to_feature_range(0), (0, 5))
        self.assertEqual(annotation_to_feature_range(4), (20, 25))
        self.assertEqual(feature_to_annotation_frame(0), 0)
        self.assertEqual(feature_to_annotation_frame(4), 0)
        self.assertEqual(feature_to_annotation_frame(5), 1)
        self.assertEqual(feature_to_annotation_frame(24), 4)

    def test_boundary_validation_and_immutability(self) -> None:
        features = np.zeros((15, 7, 64), dtype=np.float32)  # 15 // 5 = 3 valid label frames (0, 1, 2)
        records = [
            AnnotationRecord(0, 1, "Male speech, man speaking", 0, 10, 0, 100),
            AnnotationRecord(2, 1, "Male speech, man speaking", 0, 12, 0, 100),
            AnnotationRecord(3, 1, "Male speech, man speaking", 0, 14, 0, 100),  # out of range
            AnnotationRecord(-1, 1, "Male speech, man speaking", 0, 14, 0, 100),  # negative
        ]
        records_snapshot = list(records)

        valid, valid_frames, meta, warnings = align_annotations_to_features(
            "dev-test-sony/sample", features, records
        )
        self.assertEqual(valid_frames, 3)
        self.assertEqual([r.frame for r in valid], [0, 2])
        self.assertEqual(records, records_snapshot)
        self.assertEqual(meta["dropped_annotations_count"], 2)
        self.assertEqual(meta["dropped_frame_indices"], [-1, 3])
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].code, "OUT_OF_RANGE_ANNOTATION_FRAMES")

    def test_empty_and_all_invalid_annotations(self) -> None:
        features = np.zeros((10, 7, 64), dtype=np.float32)  # 2 valid label frames (0, 1)

        valid_empty, _, _, warn_empty = align_annotations_to_features("empty_clip", features, [])
        self.assertEqual(valid_empty, [])
        self.assertEqual(warn_empty[0].code, "EMPTY_ANNOTATIONS")

        out_of_range = [AnnotationRecord(5, 0, "Female speech, woman speaking", 0, 0, 0, 100)]
        valid_none, _, _, warn_none = align_annotations_to_features("bad_clip", features, out_of_range)
        self.assertEqual(valid_none, [])
        self.assertEqual([w.code for w in warn_none], ["OUT_OF_RANGE_ANNOTATION_FRAMES", "NO_VALID_ANNOTATIONS"])

    def test_real_fold4_room16_mix005_anomaly_if_present(self) -> None:
        dataset_dir = Path("data/raw/starss23")
        wav_path = dataset_dir / "foa_dev" / "foa_dev" / "dev-test-tau" / "fold4_room16_mix005.wav"
        csv_path = dataset_dir / "metadata_dev" / "metadata_dev" / "dev-test-tau" / "fold4_room16_mix005.csv"
        if not (wav_path.is_file() and csv_path.is_file()):
            self.skipTest("STARSS23 fold4_room16_mix005 not present on disk")

        sample = align_starss23_sample(
            audio_path=wav_path,
            annotation_path=csv_path,
            recording_id="dev-test-tau/fold4_room16_mix005",
            partition="dev-test-tau",
        )
        # 1,146,944 samples / 480 = 2,389 feature frames -> 2,389 // 5 = 477 valid label frames
        self.assertEqual(sample.num_samples, 1146944)
        self.assertEqual(sample.feature_frame_count, 2389)
        self.assertEqual(sample.features.shape, (2389, 7, 64))
        self.assertEqual(sample.valid_annotation_frame_count, 477)
        self.assertEqual(sample.alignment_metadata["total_raw_annotations"], 436)
        self.assertEqual(sample.alignment_metadata["valid_annotations_count"], 432)
        self.assertEqual(sample.alignment_metadata["dropped_annotations_count"], 4)
        self.assertEqual(sample.alignment_metadata["dropped_frame_indices"], [502, 503, 504, 505])
        self.assertEqual(len(sample.warnings), 1)
        self.assertEqual(sample.warnings[0].code, "OUT_OF_RANGE_ANNOTATION_FRAMES")


if __name__ == "__main__":
    unittest.main()
