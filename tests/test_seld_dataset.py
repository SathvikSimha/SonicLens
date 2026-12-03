"""Tests for Member 3 SELD configuration, STARSS23 annotation parsing, and file matching."""

from __future__ import annotations

import math
import tempfile
import unittest
import wave
from pathlib import Path

from src.seld.dataset_loader import (
    STARSS23_CLASSES,
    extract_event_intervals,
    load_seld_config,
    match_audio_and_annotations,
    parse_starss23_csv,
)


def _write_dummy_wav(path: Path, channels: int = 4, sr: int = 24000, frames: int = 2400) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * channels * frames)


class TestMember3SeldDataset(unittest.TestCase):
    def test_load_seld_config(self) -> None:
        cfg = load_seld_config(Path("src/seld/config/seld_baseline_config.yaml"))
        self.assertEqual(cfg["dataset"]["name"], "STARSS23")
        self.assertEqual(cfg["dataset"]["audio_format"], "foa")
        self.assertEqual(cfg["dataset"]["sample_rate_hz"], 24000)
        self.assertEqual(cfg["dataset"]["channels"], 4)
        self.assertEqual(cfg["dataset"]["num_classes"], 13)
        self.assertEqual(len(STARSS23_CLASSES), 13)

    def test_parse_starss23_csv_and_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "sample.csv"
            csv_path.write_text(
                "10, 1, 1, -50, 30, 181\n"
                "11, 1, 1, -48, 30, 180\n"
                "15, 0, 0, 0, 0, 120\n",
                encoding="utf-8",
            )
            records = parse_starss23_csv(csv_path)
            self.assertEqual(len(records), 3)
            self.assertEqual(records[0].class_name, "Male speech, man speaking")
            self.assertEqual(records[0].timestamp_sec, 1.0)
            self.assertEqual(records[0].distance_cm, 181)

            x, y, z = records[0].to_cartesian()
            self.assertAlmostEqual(math.sqrt(x * x + y * y + z * z), 1.0, places=6)

            intervals = extract_event_intervals(records)
            self.assertEqual(len(intervals), 2)
            self.assertEqual(intervals[0].onset_sec, 1.0)
            self.assertEqual(intervals[0].offset_sec, 1.2)
            self.assertEqual(intervals[1].onset_sec, 1.5)
            self.assertEqual(intervals[1].offset_sec, 1.6)

    def test_match_audio_and_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_dummy_wav(root / "foa_dev" / "dev-train-sony" / "fold3_room1_mix001.wav")
            _write_dummy_wav(root / "foa_dev" / "dev-train-tau" / "fold3_room2_mix002.wav")

            meta_file = root / "metadata_dev" / "dev-train-sony" / "fold3_room1_mix001.csv"
            meta_file.parent.mkdir(parents=True, exist_ok=True)
            meta_file.write_text("0, 0, 0, 10, 0, 100\n", encoding="utf-8")

            summary = match_audio_and_annotations(root, audio_format="foa")
            self.assertEqual(summary["total_audio_files"], 2)
            self.assertEqual(summary["total_annotation_files"], 1)
            self.assertEqual(summary["matched_count"], 1)
            self.assertEqual(summary["missing_annotations"], ["dev-train-tau/fold3_room2_mix002"])
            self.assertEqual(summary["missing_audio"], [])


if __name__ == "__main__":
    unittest.main()
