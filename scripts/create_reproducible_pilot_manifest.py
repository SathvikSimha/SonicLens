"""SonicLens — Minimal Reproducible FSD50K Pilot Manifest Generator & Validator.

Creates a minimal, Git-trackable two-column CSV manifest
(``clip_id,primary_candidate_category``) from the full local
``outputs/fsd50k_selection/pilot_manifest.csv`` without modifying the original
manifest or copying third-party metadata (titles, descriptions, tags, uploaders).
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("sonic_lens.reproducible_pilot_manifest")

EXPECTED_CATEGORIES = (
    "Human Distress",
    "Emergency Signals",
    "Explosions and Impacts",
    "Water-related Events",
    "Weather Events",
    "Rescue and Machinery",
)
EXPECTED_COLUMNS = ["clip_id", "primary_candidate_category"]
EXPECTED_ROW_COUNT = 60
EXPECTED_PER_CATEGORY = 10


def create_reproducible_manifest(
    source_manifest_path: Path,
    output_manifest_path: Path,
) -> list[dict[str, str]]:
    """Extract ``clip_id`` and ``primary_candidate_category`` preserving row order."""
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"Source pilot manifest not found: {source_manifest_path}")

    with source_manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {source_manifest_path}")
        missing_cols = set(EXPECTED_COLUMNS) - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(
                f"Source manifest missing required columns: {sorted(missing_cols)}"
            )
        reduced_rows = [
            {
                "clip_id": str(row["clip_id"]).strip(),
                "primary_candidate_category": str(row["primary_candidate_category"]).strip(),
            }
            for row in reader
        ]

    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPECTED_COLUMNS)
        writer.writeheader()
        writer.writerows(reduced_rows)

    LOGGER.info("Wrote %d rows to %s", len(reduced_rows), output_manifest_path)
    return reduced_rows


def validate_reproducible_manifest(
    reduced_manifest_path: Path,
    source_manifest_path: Path,
    expected_row_count: int = EXPECTED_ROW_COUNT,
    expected_per_category: int = EXPECTED_PER_CATEGORY,
) -> dict[str, Any]:
    """Validate the reduced manifest against structural, category, and source constraints."""
    if not reduced_manifest_path.is_file():
        raise FileNotFoundError(f"Reduced manifest not found: {reduced_manifest_path}")
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"Source pilot manifest not found: {source_manifest_path}")

    with reduced_manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        reduced_fieldnames = list(reader.fieldnames or [])
        reduced_rows = list(reader)

    with source_manifest_path.open("r", encoding="utf-8", newline="") as handle:
        source_rows = list(csv.DictReader(handle))

    errors: list[str] = []

    if reduced_fieldnames != EXPECTED_COLUMNS:
        errors.append(
            f"Header mismatch: expected {EXPECTED_COLUMNS}, got {reduced_fieldnames}"
        )

    if len(reduced_rows) != expected_row_count:
        errors.append(
            f"Row count mismatch: expected {expected_row_count}, got {len(reduced_rows)}"
        )

    for idx, row in enumerate(reduced_rows):
        if list(row.keys()) != EXPECTED_COLUMNS:
            errors.append(f"Row {idx} has unexpected columns: {list(row.keys())}")
            break
        if not row["clip_id"].strip() or not row["primary_candidate_category"].strip():
            errors.append(f"Row {idx} contains an empty value: {row}")

    clip_ids = [row["clip_id"].strip() for row in reduced_rows]
    if len(clip_ids) != len(set(clip_ids)):
        dupes = sorted(cid for cid, cnt in Counter(clip_ids).items() if cnt > 1)
        errors.append(f"Duplicate clip_id values found: {dupes}")

    category_counts = Counter(row["primary_candidate_category"].strip() for row in reduced_rows)
    if set(category_counts.keys()) != set(EXPECTED_CATEGORIES):
        errors.append(
            f"Category set mismatch: expected {sorted(EXPECTED_CATEGORIES)}, "
            f"got {sorted(category_counts.keys())}"
        )
    for cat in EXPECTED_CATEGORIES:
        if category_counts.get(cat, 0) != expected_per_category:
            errors.append(
                f"Category '{cat}' count mismatch: expected {expected_per_category}, "
                f"got {category_counts.get(cat, 0)}"
            )

    if len(reduced_rows) != len(source_rows):
        errors.append(
            f"Source row count mismatch: reduced={len(reduced_rows)} vs source={len(source_rows)}"
        )
    else:
        for idx, (red, src) in enumerate(zip(reduced_rows, source_rows)):
            src_pair = {
                "clip_id": str(src.get("clip_id", "")).strip(),
                "primary_candidate_category": str(
                    src.get("primary_candidate_category", "")
                ).strip(),
            }
            if red != src_pair:
                errors.append(
                    f"Row {idx} mismatch vs source manifest: reduced={red} vs source={src_pair}"
                )
                break

    if errors:
        raise ValueError(
            "Reproducible pilot manifest validation failed:\n - " + "\n - ".join(errors)
        )

    return {
        "status": "PASSED",
        "row_count": len(reduced_rows),
        "unique_clip_ids": len(set(clip_ids)),
        "columns": reduced_fieldnames,
        "category_counts": {cat: category_counts[cat] for cat in EXPECTED_CATEGORIES},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and validate the minimal reproducible CLAP pilot manifest."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("outputs/fsd50k_selection/pilot_manifest.csv"),
        help="Path to the full local pilot_manifest.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/fsd50k_selection/pilot_reproducibility_manifest.csv"),
        help="Output path for the minimal two-column manifest.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        create_reproducible_manifest(args.source, args.output)
        result = validate_reproducible_manifest(args.output, args.source)
        LOGGER.info("Validation %s: %s", result["status"], result["category_counts"])
        return 0
    except (FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
