"""Unit tests for dataset-wide STARSS23 alignment validation script."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.validate_starss23_alignment import run_alignment_validation


def _write_foa_wav(path: Path, sr: int = 24000, samples: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros((samples, 4), dtype=np.float32), sr, subtype="PCM_16")


def _write_csv(path: Path, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


class TestValidateSTARSS23Alignment(unittest.TestCase):
    def test_dataset_wide_validation_with_warnings_and_no_feature_files_saved(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ds = root / "starss23"
            out = root / "out"
            foa = ds / "foa_dev" / "foa_dev"
            meta = ds / "metadata_dev" / "metadata_dev"

            # Valid pair
            _write_foa_wav(foa / "dev-train-sony" / "ok.wav", samples=24000)  # 50 feat -> 10 label
            _write_csv(meta / "dev-train-sony" / "ok.csv", [[0, 1, 0, 10, 0, 100], [9, 1, 0, 12, 0, 100]])

            # Pair with out-of-range warning
            _write_foa_wav(foa / "dev-test-tau" / "warn.wav", samples=24000)
            _write_csv(meta / "dev-test-tau" / "warn.csv", [[0, 1, 0, 0, 0, 100], [15, 1, 0, 0, 0, 100]])

            summary = run_alignment_validation(dataset_dir=ds, output_dir=out)
            self.assertEqual(summary["status"], "PASSED")
            self.assertEqual(summary["discovered_matched_pairs"], 2)
            self.assertEqual(summary["processed_ok"], 2)
            self.assertEqual(summary["processing_failures_count"], 0)
            self.assertEqual(summary["recordings_with_warnings_count"], 1)
            self.assertEqual(summary["partition_statistics"]["dev-train-sony"]["processed_ok"], 1)
            self.assertEqual(summary["partition_statistics"]["dev-test-tau"]["total_dropped_annotations"], 1)

            # Verify only CSV + JSON outputs exist (no .npy feature arrays saved)
            out_files = {p.name for p in out.iterdir()}
            self.assertEqual(out_files, {"starss23_alignment_report.csv", "starss23_alignment_summary.json"})
            loaded_json = json.loads((out / "starss23_alignment_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded_json["status"], "PASSED")


if __name__ == "__main__":
    unittest.main()
