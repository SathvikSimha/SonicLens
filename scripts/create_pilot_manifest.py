"""SonicLens Phase 2 — Pilot Subset Manifest Generator.

Creates a reproducible ~60-clip pilot manifest (targeting 10 unique clips per
SonicLens category) from ``outputs/fsd50k_selection/dev_candidates.csv`` using
only ``train`` split clips with CC0 1.0, CC BY 3.0, or CC BY-NC 3.0 licences.

Constraints:
    - Does not download audio.
    - Does not modify existing candidate manifests, label mapping, or original metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("sonic_lens.pilot_manifest")

SONICLENS_CATEGORIES = (
    "Human Distress",
    "Emergency Signals",
    "Explosions and Impacts",
    "Water-related Events",
    "Weather Events",
    "Rescue and Machinery",
)

ALLOWED_LICENCES = frozenset(
    {
        "http://creativecommons.org/publicdomain/zero/1.0/",
        "http://creativecommons.org/licenses/by/3.0/",
        "http://creativecommons.org/licenses/by-nc/3.0/",
    }
)


def configure_logging(verbose: bool = False) -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def select_pilot_clips(
    dev_candidates_path: Path,
    per_category: int = 10,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[str], dict[str, Any]]:
    """Select unique train-split clips with allowed licences across all categories."""
    if not dev_candidates_path.is_file():
        raise FileNotFoundError(f"Development candidates manifest not found: {dev_candidates_path}")

    with dev_candidates_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {dev_candidates_path}")
        fieldnames = list(reader.fieldnames)
        all_rows = list(reader)

    eligible_rows = [
        row
        for row in all_rows
        if row.get("official_split") == "train" and row.get("license") in ALLOWED_LICENCES
    ]
    LOGGER.info(
        "Loaded %d dev candidate rows; %d eligible (official_split=train, allowed licence)",
        len(all_rows),
        len(eligible_rows),
    )

    # Group eligible clips by each matching category.
    pools: dict[str, list[dict[str, str]]] = {cat: [] for cat in SONICLENS_CATEGORIES}
    for row in eligible_rows:
        cats = [c.strip() for c in row.get("candidate_categories", "").split(";") if c.strip()]
        for cat in cats:
            if cat in pools:
                pools[cat].append(row)

    rng = random.Random(seed)
    # Process rarest categories first so abundant categories do not starve smaller ones.
    ordered_categories = sorted(SONICLENS_CATEGORIES, key=lambda c: len(pools[c]))

    selected_rows: list[dict[str, str]] = []
    used_clip_ids: set[str] = set()
    selected_per_category: dict[str, int] = {}
    shortfall_categories: list[str] = []

    for cat in ordered_categories:
        candidates = [r for r in pools[cat] if r["clip_id"] not in used_clip_ids]
        # Prefer single-category clips first to keep category representation clean,
        # while still allowing multi-category clips if needed.
        single_cat = [
            r for r in candidates if ";" not in r.get("candidate_categories", "")
        ]
        multi_cat = [
            r for r in candidates if ";" in r.get("candidate_categories", "")
        ]
        rng.shuffle(single_cat)
        rng.shuffle(multi_cat)
        ordered_candidates = single_cat + multi_cat

        chosen = ordered_candidates[:per_category]
        for row in chosen:
            used_clip_ids.add(row["clip_id"])
            selected_rows.append(row)

        selected_per_category[cat] = len(chosen)
        if len(chosen) < per_category:
            shortfall_categories.append(cat)
            LOGGER.warning(
                "Category '%s' reached only %d/%d unique clips",
                cat,
                len(chosen),
                per_category,
            )
        else:
            LOGGER.info("Selected %d unique clips for '%s'", len(chosen), cat)

    # Compute distributions over the final unique pilot set.
    matched_category_presence: Counter[str] = Counter({cat: 0 for cat in SONICLENS_CATEGORIES})
    licence_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()

    for row in selected_rows:
        licence_counts[row["license"]] += 1
        split_counts[row["official_split"]] += 1
        for cat in [c.strip() for c in row["candidate_categories"].split(";") if c.strip()]:
            if cat in matched_category_presence:
                matched_category_presence[cat] += 1

    stats = {
        "seed": seed,
        "target_per_category": per_category,
        "total_selected_unique_clips": len(selected_rows),
        "selected_for_category_counts": {
            cat: selected_per_category[cat] for cat in SONICLENS_CATEGORIES
        },
        "matched_category_presence_counts": {
            cat: matched_category_presence[cat] for cat in SONICLENS_CATEGORIES
        },
        "shortfall_categories": shortfall_categories,
        "licence_distribution": dict(licence_counts.most_common()),
        "split_distribution": dict(split_counts),
    }
    return selected_rows, fieldnames, stats


def write_pilot_manifest(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    output_path: Path,
) -> None:
    """Write pilot manifest CSV preserving original columns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    LOGGER.info("Wrote %d rows to %s", len(rows), output_path)


def validate_pilot_manifest(
    pilot_path: Path,
    expected_fieldnames: list[str],
    expected_count: int,
) -> dict[str, Any]:
    """Validate pilot_manifest.csv against all selection constraints."""
    errors: list[str] = []
    if not pilot_path.is_file():
        raise FileNotFoundError(f"Pilot manifest not found: {pilot_path}")

    with pilot_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_fieldnames:
            errors.append(f"Header mismatch: {reader.fieldnames} != {expected_fieldnames}")
        rows = list(reader)

    if len(rows) != expected_count:
        errors.append(f"Row count mismatch: file={len(rows)} vs expected={expected_count}")

    clip_ids = [r["clip_id"] for r in rows]
    if len(clip_ids) != len(set(clip_ids)):
        errors.append("Duplicate clip_id values detected in pilot manifest")

    bad_splits = {r["official_split"] for r in rows} - {"train"}
    if bad_splits:
        errors.append(f"Non-train splits detected: {bad_splits}")

    bad_licences = {r["license"] for r in rows} - ALLOWED_LICENCES
    if bad_licences:
        errors.append(f"Disallowed or missing licences detected: {bad_licences}")

    if errors:
        raise RuntimeError("Pilot manifest validation failed:\n - " + "\n - ".join(errors))

    LOGGER.info("Pilot validation PASSED: %d unique train clips, 0 duplicates, all licences allowed", len(rows))
    return {"status": "PASSED", "validated_rows": len(rows), "errors": []}


def write_pilot_report(stats: dict[str, Any], validation: dict[str, Any], report_path: Path) -> None:
    """Write a concise Markdown summary report for the pilot manifest."""
    shortfalls = (
        ", ".join(stats["shortfall_categories"])
        if stats["shortfall_categories"]
        else "None (all 6 categories reached 10 unique clips)"
    )
    lines = [
        "# SonicLens Pilot Subset Report",
        "",
        f"- **Source:** `outputs/fsd50k_selection/dev_candidates.csv`",
        f"- **Output manifest:** `outputs/fsd50k_selection/pilot_manifest.csv`",
        f"- **Random seed:** `{stats['seed']}`",
        f"- **Total unique clips selected:** **{stats['total_selected_unique_clips']}**",
        f"- **Categories below 10 clips:** {shortfalls}",
        "",
        "## Selected Counts per Category",
        "",
        "| SonicLens Category | Primary Selected Clips | Total Clips Matching Category |",
        "|---|---:|---:|",
    ]
    for cat in SONICLENS_CATEGORIES:
        lines.append(
            f"| {cat} | {stats['selected_for_category_counts'][cat]} | {stats['matched_category_presence_counts'][cat]} |"
        )

    lines.extend(["", "## Licence Distribution", "", "| Licence | Clip Count |", "|---|---:|"])
    for lic, cnt in stats["licence_distribution"].items():
        lines.append(f"| `{lic}` | {cnt} |")

    lines.extend(["", "## Official Split Distribution", "", "| Official Split | Clip Count |", "|---|---:|"])
    for sp, cnt in stats["split_distribution"].items():
        lines.append(f"| `{sp}` | {cnt} |")

    lines.extend(
        [
            "",
            "## Validation Result",
            "",
            f"- Status: **{validation['status']}**",
            f"- Validated unique rows: {validation['validated_rows']}",
            "",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Wrote pilot report to %s", report_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create SonicLens 60-clip pilot manifest.")
    parser.add_argument(
        "--dev-candidates",
        type=Path,
        default=Path("outputs/fsd50k_selection/dev_candidates.csv"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/fsd50k_selection/pilot_manifest.csv"),
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("outputs/fsd50k_selection/pilot_summary.md"),
    )
    parser.add_argument("--per-category", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    configure_logging(args.verbose)
    try:
        rows, fieldnames, stats = select_pilot_clips(
            args.dev_candidates, per_category=args.per_category, seed=args.seed
        )
        write_pilot_manifest(rows, fieldnames, args.output_csv)
        validation = validate_pilot_manifest(args.output_csv, fieldnames, len(rows))
        write_pilot_report(stats, validation, args.output_report)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
