"""Focused unit tests for the minimal reproducible CLAP pilot manifest."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.create_reproducible_pilot_manifest import (  # noqa: E402
    EXPECTED_CATEGORIES,
    EXPECTED_COLUMNS,
    EXPECTED_PER_CATEGORY,
    EXPECTED_ROW_COUNT,
    create_reproducible_manifest,
    validate_reproducible_manifest,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TestReproduciblePilotManifest(unittest.TestCase):
    """Unit tests for reduced manifest creation, validation, and repo artifact."""

    def test_create_and_validate_synthetic_manifest(self) -> None:
        source_rows: list[dict[str, str]] = []
        idx = 1000
        for cat in EXPECTED_CATEGORIES:
            for _ in range(EXPECTED_PER_CATEGORY):
                source_rows.append(
                    {
                        "clip_id": str(idx),
                        "primary_candidate_category": cat,
                        "title": f"title_{idx}",
                        "uploader": f"user_{idx}",
                    }
                )
                idx += 1

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "pilot_manifest.csv"
            out = tmp / "pilot_reproducibility_manifest.csv"
            _write_csv(
                src,
                ["clip_id", "primary_candidate_category", "title", "uploader"],
                source_rows,
            )

            reduced = create_reproducible_manifest(src, out)
            self.assertEqual(len(reduced), EXPECTED_ROW_COUNT)

            summary = validate_reproducible_manifest(out, src)
            self.assertEqual(summary["status"], "PASSED")
            self.assertEqual(summary["columns"], EXPECTED_COLUMNS)
            self.assertEqual(summary["row_count"], EXPECTED_ROW_COUNT)
            self.assertEqual(summary["unique_clip_ids"], EXPECTED_ROW_COUNT)

    def test_validate_rejects_duplicate_clip_ids(self) -> None:
        source_rows = [
            {
                "clip_id": "1",
                "primary_candidate_category": "Human Distress",
            }
        ] * 2
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "src.csv"
            out = tmp / "out.csv"
            _write_csv(src, EXPECTED_COLUMNS, source_rows)
            create_reproducible_manifest(src, out)
            with self.assertRaises(ValueError):
                validate_reproducible_manifest(
                    out, src, expected_row_count=2, expected_per_category=2
                )

    def test_repo_reproducible_manifest_matches_full_pilot_manifest(self) -> None:
        full_manifest = REPO_ROOT / "outputs/fsd50k_selection/pilot_manifest.csv"
        reduced_manifest = (
            REPO_ROOT / "outputs/fsd50k_selection/pilot_reproducibility_manifest.csv"
        )
        if not full_manifest.is_file():
            self.skipTest("Local full pilot_manifest.csv not present")
        result = validate_reproducible_manifest(reduced_manifest, full_manifest)
        self.assertEqual(result["status"], "PASSED")
        self.assertEqual(result["row_count"], 60)
        self.assertEqual(result["unique_clip_ids"], 60)
        for cat in EXPECTED_CATEGORIES:
            self.assertEqual(result["category_counts"][cat], 10)


if __name__ == "__main__":
    unittest.main()
