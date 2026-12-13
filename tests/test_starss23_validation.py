"""Unit tests for the read-only STARSS23 validation script."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.validate_starss23 import validate_csv_annotation, validate_starss23_dataset


def _write_foa_wav(path: Path, sr: int = 24000, duration_sec: float = 2.0, channels: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = int(round(sr * duration_sec))
    data = np.zeros((samples, channels), dtype=np.float32)
    sf.write(str(path), data, sr, subtype="PCM_16")


def _write_csv(path: Path, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


class TestSTARSS23Validation(unittest.TestCase):
    def test_valid_dataset_passes_and_writes_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            foa_dir = root / "foa"
            meta_dir = root / "meta"
            out_dir = root / "out"

            for part in ("dev-train-sony", "dev-train-tau", "dev-test-sony", "dev-test-tau"):
                _write_foa_wav(foa_dir / part / "clip1.wav", sr=24000, duration_sec=2.0, channels=4)
                _write_csv(
                    meta_dir / part / "clip1.csv",
                    [[0, 1, 0, -45, 10, 150], [19, 12, 0, 90, -20, 200]],
                )

            summary = validate_starss23_dataset(foa_dir, meta_dir, out_dir)
            self.assertEqual(summary["status"], "PASSED")
            self.assertEqual(summary["total_wav_files"], 4)
            self.assertEqual(summary["total_csv_files"], 4)
            self.assertEqual(summary["matched_pairs"], 4)
            self.assertEqual(summary["failures_count"], 0)
            self.assertTrue((out_dir / "starss23_validation_summary.json").is_file())
            self.assertTrue((out_dir / "starss23_validation_report.csv").is_file())

    def test_missing_counterparts_and_bad_audio_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            foa_dir = root / "foa"
            meta_dir = root / "meta"
            out_dir = root / "out"

            # Missing CSV counterpart
            _write_foa_wav(foa_dir / "dev-train-sony" / "only_wav.wav")
            # Missing WAV counterpart
            _write_csv(meta_dir / "dev-train-tau" / "only_csv.csv", [[0, 0, 0, 0, 0, 100]])
            # Wrong sample rate & channels
            _write_foa_wav(foa_dir / "dev-test-sony" / "bad_wav.wav", sr=16000, channels=2)
            _write_csv(meta_dir / "dev-test-sony" / "bad_wav.csv", [[0, 0, 0, 0, 0, 100]])

            summary = validate_starss23_dataset(foa_dir, meta_dir, out_dir)
            self.assertEqual(summary["status"], "FAILED")
            self.assertEqual(summary["missing_csv_counterparts"], ["dev-train-sony/only_wav"])
            self.assertEqual(summary["missing_wav_counterparts"], ["dev-train-tau/only_csv"])
            self.assertEqual(summary["invalid_wav_files"], ["dev-test-sony/bad_wav"])

    def test_csv_range_and_frame_alignment_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            foa_dir = root / "foa"
            meta_dir = root / "meta"
            out_dir = root / "out"

            # Bad CSV range (class=99, azimuth=200)
            bad_csv = meta_dir / "dev-train-sony" / "bad_range.csv"
            _write_csv(bad_csv, [[0, 99, 0, 200, 0, 100]])
            res = validate_csv_annotation(bad_csv)
            self.assertFalse(res["valid"])
            self.assertGreaterEqual(len(res["errors"]), 2)

            # Frame index exceeding audio duration (frame 30 = 3.0s > 2.0s)
            _write_foa_wav(foa_dir / "dev-test-tau" / "overrun.wav", sr=24000, duration_sec=2.0, channels=4)
            _write_csv(meta_dir / "dev-test-tau" / "overrun.csv", [[30, 1, 0, 0, 0, 100]])

            summary = validate_starss23_dataset(foa_dir, meta_dir, out_dir)
            self.assertEqual(summary["status"], "FAILED")
            self.assertEqual(summary["partition_statistics"]["dev-test-tau"]["frame_alignment_errors"], 1)


if __name__ == "__main__":
    unittest.main()
