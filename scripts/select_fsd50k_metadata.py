"""SonicLens Phase 2 — FSD50K Metadata Selection and Validation Script.

Inspects FSD50K ground-truth CSVs (dev.csv, eval.csv, vocabulary.csv) and clip
info JSON files, joins records by clip ID (``fname``), maps relevant FSD50K
labels into six candidate SonicLens categories using a configurable JSON
mapping, keeps development (train/val) and evaluation splits strictly separate,
generates candidate CSV manifests and summary reports, and validates outputs.

Constraints:
    - Does not download audio or run CLAP inference.
    - Does not modify original metadata files.
    - Does not combine development and evaluation datasets.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("sonic_lens.fsd50k_select")

EXPECTED_DEV_HEADER = ["fname", "labels", "mids", "split"]
EXPECTED_EVAL_HEADER = ["fname", "labels", "mids"]
RECOGNISED_LICENCES = frozenset(
    {
        "http://creativecommons.org/licenses/by/3.0/",
        "http://creativecommons.org/publicdomain/zero/1.0/",
        "http://creativecommons.org/licenses/by-nc/3.0/",
        "http://creativecommons.org/licenses/sampling+/1.0/",
        "https://creativecommons.org/licenses/by/3.0/",
        "https://creativecommons.org/publicdomain/zero/1.0/",
        "https://creativecommons.org/licenses/by-nc/3.0/",
        "https://creativecommons.org/licenses/sampling+/1.0/",
    }
)
EXPECTED_SONICLENS_CATEGORIES = (
    "Human Distress",
    "Emergency Signals",
    "Explosions and Impacts",
    "Water-related Events",
    "Weather Events",
    "Rescue and Machinery",
)

MANIFEST_FIELDNAMES = [
    "clip_id",
    "dataset_split",
    "official_split",
    "candidate_categories",
    "primary_candidate_category",
    "matched_fsd50k_labels",
    "original_labels",
    "original_mids",
    "title",
    "description",
    "tags",
    "license",
    "uploader",
    "json_metadata_present",
]


def configure_logging(verbose: bool = False) -> None:
    """Configure console logging for the selection script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_vocabulary(vocab_path: Path) -> dict[str, str]:
    """Load FSD50K vocabulary.csv (no header: index,label,mid).

    Returns:
        Mapping of FSD50K label string -> MID string.
    """
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")

    vocab: dict[str, str] = {}
    with vocab_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row_num, row in enumerate(reader, start=1):
            if len(row) != 3:
                raise ValueError(
                    f"Invalid row {row_num} in {vocab_path}: expected 3 columns, got {len(row)}"
                )
            _, label, mid = row
            vocab[label.strip()] = mid.strip()

    if not vocab:
        raise ValueError(f"Vocabulary file is empty: {vocab_path}")

    LOGGER.info("Loaded %d vocabulary labels from %s", len(vocab), vocab_path)
    return vocab


def load_label_mapping(
    mapping_path: Path,
    vocabulary: dict[str, str],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Load and validate the configurable FSD50K-to-SonicLens label mapping.

    Returns:
        Tuple of:
            - category_to_labels: SonicLens category -> list of FSD50K labels
            - label_to_categories: FSD50K label -> list of SonicLens categories
    """
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Label mapping file not found: {mapping_path}")

    with mapping_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    categories = raw.get("categories")
    if not isinstance(categories, dict):
        raise ValueError(f"Mapping file {mapping_path} must contain a 'categories' object.")

    missing_cats = set(EXPECTED_SONICLENS_CATEGORIES) - set(categories.keys())
    extra_cats = set(categories.keys()) - set(EXPECTED_SONICLENS_CATEGORIES)
    if missing_cats or extra_cats:
        raise ValueError(
            f"Mapping categories mismatch. Missing={sorted(missing_cats)}, Extra={sorted(extra_cats)}"
        )

    category_to_labels: dict[str, list[str]] = {}
    label_to_categories: dict[str, list[str]] = {}

    for cat in EXPECTED_SONICLENS_CATEGORIES:
        labels = categories[cat]
        if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
            raise ValueError(f"Category '{cat}' in {mapping_path} must map to a list of strings.")
        unknown = [lbl for lbl in labels if lbl not in vocabulary]
        if unknown:
            raise ValueError(
                f"Mapping for '{cat}' references unknown FSD50K labels not in vocabulary.csv: {unknown}"
            )
        category_to_labels[cat] = list(labels)
        for lbl in labels:
            label_to_categories.setdefault(lbl, []).append(cat)

    LOGGER.info(
        "Loaded mapping with %d SonicLens categories covering %d FSD50K labels",
        len(category_to_labels),
        len(label_to_categories),
    )
    return category_to_labels, label_to_categories


def load_clip_info_json(json_path: Path) -> dict[str, dict[str, Any]]:
    """Load FSD50K clip_info JSON keyed by clip ID string."""
    if not json_path.is_file():
        raise FileNotFoundError(f"Clip info JSON not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {json_path}, got {type(data).__name__}")

    LOGGER.info("Loaded %d clip info entries from %s", len(data), json_path)
    return data


def _split_csv_list(value: str) -> list[str]:
    """Split a comma-separated FSD50K field into stripped non-empty items."""
    return [item.strip() for item in value.split(",") if item.strip()]


def process_split(
    split_name: str,
    csv_path: Path,
    expected_header: list[str],
    clip_info: dict[str, dict[str, Any]],
    label_to_categories: dict[str, list[str]],
    vocabulary: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read a ground-truth CSV, join with clip_info JSON, and select candidates.

    Args:
        split_name: ``"dev"`` or ``"eval"``.
        csv_path: Path to ``dev.csv`` or ``eval.csv``.
        expected_header: Expected CSV header columns.
        clip_info: Loaded JSON clip metadata dictionary.
        label_to_categories: Mapping of FSD50K label -> SonicLens categories.
        vocabulary: FSD50K vocabulary label -> MID dictionary.

    Returns:
        Tuple of (candidate_rows, split_stats).
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Ground truth CSV not found: {csv_path}")

    total_rows = 0
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    missing_json_ids: list[str] = []
    unknown_labels: set[str] = set()
    unmapped_label_counts: Counter[str] = Counter()
    licence_counts: Counter[str] = Counter()
    official_split_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter({cat: 0 for cat in EXPECTED_SONICLENS_CATEGORIES})
    candidates: list[dict[str, Any]] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_header:
            raise ValueError(
                f"Unexpected CSV header in {csv_path}: expected {expected_header}, got {reader.fieldnames}"
            )

        for row in reader:
            total_rows += 1
            clip_id = (row.get("fname") or "").strip()
            if not clip_id:
                raise ValueError(f"Empty 'fname' at row {total_rows + 1} in {csv_path}")

            if clip_id in seen_ids:
                duplicate_ids.append(clip_id)
            seen_ids.add(clip_id)

            raw_labels = (row.get("labels") or "").strip()
            raw_mids = (row.get("mids") or "").strip()
            official_split = (row.get("split") or split_name).strip()
            official_split_counts[official_split] += 1

            labels_list = _split_csv_list(raw_labels)
            for lbl in labels_list:
                if lbl not in vocabulary:
                    unknown_labels.add(lbl)
                if lbl not in label_to_categories:
                    unmapped_label_counts[lbl] += 1

            meta = clip_info.get(clip_id)
            json_present = meta is not None
            if not json_present:
                missing_json_ids.append(clip_id)
                meta = {}

            licence = str(meta.get("license") or "MISSING").strip() or "MISSING"
            licence_counts[licence] += 1

            matched_labels: list[str] = []
            matched_cats_set: set[str] = set()
            for lbl in labels_list:
                cats = label_to_categories.get(lbl)
                if cats:
                    matched_labels.append(lbl)
                    matched_cats_set.update(cats)

            if matched_cats_set:
                ordered_cats = [c for c in EXPECTED_SONICLENS_CATEGORIES if c in matched_cats_set]
                for cat in ordered_cats:
                    category_counts[cat] += 1

                tags_val = meta.get("tags") or []
                if isinstance(tags_val, list):
                    tags_str = ";".join(str(t).strip() for t in tags_val if str(t).strip())
                else:
                    tags_str = str(tags_val).strip()

                candidates.append(
                    {
                        "clip_id": clip_id,
                        "dataset_split": split_name,
                        "official_split": official_split,
                        "candidate_categories": ";".join(ordered_cats),
                        "primary_candidate_category": ordered_cats[0],
                        "matched_fsd50k_labels": ";".join(matched_labels),
                        "original_labels": raw_labels,
                        "original_mids": raw_mids,
                        "title": str(meta.get("title") or "").strip(),
                        "description": str(meta.get("description") or "").replace("\r\n", "\n").strip(),
                        "tags": tags_str,
                        "license": licence,
                        "uploader": str(meta.get("uploader") or "").strip(),
                        "json_metadata_present": str(json_present),
                    }
                )

    stats: dict[str, Any] = {
        "csv_path": str(csv_path),
        "total_clips": total_rows,
        "unique_clip_ids": len(seen_ids),
        "duplicate_ids_count": len(duplicate_ids),
        "duplicate_ids": duplicate_ids,
        "missing_json_metadata_count": len(missing_json_ids),
        "missing_json_metadata_ids": missing_json_ids,
        "official_split_distribution": dict(official_split_counts),
        "total_candidate_clips": len(candidates),
        "candidate_clips_per_category": {cat: category_counts[cat] for cat in EXPECTED_SONICLENS_CATEGORIES},
        "unmapped_labels_observed_count": len(unmapped_label_counts),
        "unmapped_labels_observed": dict(unmapped_label_counts.most_common()),
        "unknown_labels_not_in_vocab": sorted(unknown_labels),
        "licence_distribution": dict(licence_counts.most_common()),
    }
    LOGGER.info(
        "Processed %s: total=%d, unique=%d, candidates=%d, missing_json=%d, duplicates=%d",
        split_name,
        total_rows,
        len(seen_ids),
        len(candidates),
        len(missing_json_ids),
        len(duplicate_ids),
    )
    return candidates, stats


def _format_licence_counts(counts: Counter[str], total: int) -> dict[str, dict[str, Any]]:
    """Format licence counts with both absolute count and percentage."""
    return {
        lic: {
            "count": cnt,
            "percentage": round((100.0 * cnt / total), 2) if total > 0 else 0.0,
        }
        for lic, cnt in counts.most_common()
    }


def compute_candidate_licence_summary(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute licence counts, percentages, per-category breakdown, and anomalies for candidates."""
    total = len(candidates)
    overall_counts: Counter[str] = Counter()
    category_counts: dict[str, Counter[str]] = {
        cat: Counter() for cat in EXPECTED_SONICLENS_CATEGORIES
    }
    category_totals: Counter[str] = Counter()
    missing_or_unrecognised: list[dict[str, str]] = []

    for row in candidates:
        lic = str(row.get("license") or "").strip() or "MISSING"
        overall_counts[lic] += 1
        if lic == "MISSING" or lic not in RECOGNISED_LICENCES:
            missing_or_unrecognised.append(
                {"clip_id": str(row.get("clip_id", "")), "license": lic}
            )

        cats = [c for c in str(row.get("candidate_categories") or "").split(";") if c]
        for cat in cats:
            if cat in category_counts:
                category_counts[cat][lic] += 1
                category_totals[cat] += 1

    by_category = {
        cat: {
            "total_clips": category_totals[cat],
            "licences": _format_licence_counts(category_counts[cat], category_totals[cat]),
        }
        for cat in EXPECTED_SONICLENS_CATEGORIES
    }

    return {
        "total_candidate_clips": total,
        "overall": _format_licence_counts(overall_counts, total),
        "by_category": by_category,
        "missing_or_unrecognised_count": len(missing_or_unrecognised),
        "missing_or_unrecognised_clips": missing_or_unrecognised,
    }


def write_manifest_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write candidate clip manifest to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    LOGGER.info("Wrote %d candidate rows to %s", len(rows), output_path)


def write_summary_reports(
    summary: dict[str, Any],
    json_out: Path,
    md_out: Path,
) -> None:
    """Write JSON and Markdown summary reports."""
    json_out.parent.mkdir(parents=True, exist_ok=True)
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    lines: list[str] = [
        "# FSD50K Candidate Metadata Selection Summary",
        "",
        "> **Phase:** Phase 2 — Metadata Selection & Validation (No audio downloaded, no CLAP inference)",
        "",
        "## Overview",
        "",
        "| Metric | Development (`dev.csv`) | Evaluation (`eval.csv`) |",
        "|---|---:|---:|",
        f"| Total clips in CSV | {summary['dev']['total_clips']} | {summary['eval']['total_clips']} |",
        f"| Unique clip IDs | {summary['dev']['unique_clip_ids']} | {summary['eval']['unique_clip_ids']} |",
        f"| Duplicate IDs | {summary['dev']['duplicate_ids_count']} | {summary['eval']['duplicate_ids_count']} |",
        f"| Missing JSON metadata | {summary['dev']['missing_json_metadata_count']} | {summary['eval']['missing_json_metadata_count']} |",
        f"| Total candidate clips | {summary['dev']['total_candidate_clips']} | {summary['eval']['total_candidate_clips']} |",
        f"| Unmapped labels observed | {summary['dev']['unmapped_labels_observed_count']} | {summary['eval']['unmapped_labels_observed_count']} |",
        "",
        "## Official Split Preservation (`dev.csv`)",
        "",
    ]
    for split_k, count in summary["dev"]["official_split_distribution"].items():
        lines.append(f"- `{split_k}`: {count} clips")

    lines.extend(
        [
            "",
            "## Candidate Clips per SonicLens Category",
            "",
            "> Note: Clips with multiple FSD50K labels can match more than one SonicLens category.",
            "",
            "| SonicLens Category | Dev Candidates | Eval Candidates |",
            "|---|---:|---:|",
        ]
    )
    for cat in EXPECTED_SONICLENS_CATEGORIES:
        d_cnt = summary["dev"]["candidate_clips_per_category"][cat]
        e_cnt = summary["eval"]["candidate_clips_per_category"][cat]
        lines.append(f"| {cat} | {d_cnt} | {e_cnt} |")

    for split_key, title in [("dev", "Development"), ("eval", "Evaluation")]:
        lines.extend(["", f"## Full Split Licence Distribution ({title})", ""])
        lines.append("| Licence | Clip Count |")
        lines.append("|---|---:|")
        for lic, cnt in summary[split_key]["licence_distribution"].items():
            lines.append(f"| `{lic}` | {cnt} |")

    for split_key, title, csv_name in [
        ("dev", "Development", "dev_candidates.csv"),
        ("eval", "Evaluation", "eval_candidates.csv"),
    ]:
        cand_lic = summary["candidate_licences"][split_key]
        lines.extend(
            [
                "",
                f"## Candidate Licence Distribution ({title} — `{csv_name}`)",
                "",
                f"- Total candidate clips: {cand_lic['total_candidate_clips']}",
                f"- Missing or unrecognised licences: {cand_lic['missing_or_unrecognised_count']}",
                "",
                "| Licence | Candidate Clips | Percentage |",
                "|---|---:|---:|",
            ]
        )
        for lic, info in cand_lic["overall"].items():
            lines.append(f"| `{lic}` | {info['count']} | {info['percentage']:.2f}% |")

        lines.extend(
            [
                "",
                f"### Candidate Licences by Category ({title})",
                "",
                "| SonicLens Category | Licence | Candidate Clips | Percentage |",
                "|---|---|---:|---:|",
            ]
        )
        for cat in EXPECTED_SONICLENS_CATEGORIES:
            cat_info = cand_lic["by_category"][cat]
            for lic, info in cat_info["licences"].items():
                lines.append(
                    f"| {cat} | `{lic}` | {info['count']} | {info['percentage']:.2f}% |"
                )

        if cand_lic["missing_or_unrecognised_clips"]:
            lines.extend(["", f"### Missing or Unrecognised Candidate Licences ({title})", ""])
            for item in cand_lic["missing_or_unrecognised_clips"]:
                lines.append(f"- `clip_id={item['clip_id']}`: `{item['license']}`")

    lines.extend(
        [
            "",
            "## Unmapped Vocabulary Labels",
            "",
            f"- Total FSD50K vocabulary labels: {summary['mapping']['total_vocabulary_labels']}",
            f"- Mapped FSD50K labels: {summary['mapping']['mapped_vocabulary_labels_count']}",
            f"- Unmapped FSD50K labels: {summary['mapping']['unmapped_vocabulary_labels_count']}",
            "",
            "Unmapped labels (alphabetical):",
            "",
            ", ".join(f"`{lbl}`" for lbl in summary["mapping"]["unmapped_vocabulary_labels"]),
            "",
            "## Validation Result",
            "",
            f"- Status: **{summary['validation']['status']}**",
            f"- Dev/Eval clip ID overlap: {summary['validation']['dev_eval_overlap_count']}",
            "",
        ]
    )

    with md_out.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    LOGGER.info("Wrote summary reports to %s and %s", json_out, md_out)


def validate_outputs(
    dev_manifest: Path,
    eval_manifest: Path,
    dev_stats: dict[str, Any],
    eval_stats: dict[str, Any],
) -> dict[str, Any]:
    """Validate generated dev and eval manifests for schema and split integrity."""
    errors: list[str] = []

    def _read_manifest(path: Path) -> list[dict[str, str]]:
        if not path.is_file():
            errors.append(f"Missing output manifest: {path}")
            return []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != MANIFEST_FIELDNAMES:
                errors.append(f"Invalid header in {path}: {reader.fieldnames}")
            return list(reader)

    dev_rows = _read_manifest(dev_manifest)
    eval_rows = _read_manifest(eval_manifest)

    if len(dev_rows) != dev_stats["total_candidate_clips"]:
        errors.append(
            f"Dev row count mismatch: file={len(dev_rows)} vs summary={dev_stats['total_candidate_clips']}"
        )
    if len(eval_rows) != eval_stats["total_candidate_clips"]:
        errors.append(
            f"Eval row count mismatch: file={len(eval_rows)} vs summary={eval_stats['total_candidate_clips']}"
        )

    dev_ids = {r["clip_id"] for r in dev_rows}
    eval_ids = {r["clip_id"] for r in eval_rows}
    overlap = sorted(dev_ids & eval_ids)
    if overlap:
        errors.append(f"Dev/Eval leakage detected for {len(overlap)} clip IDs: {overlap[:5]}")

    invalid_dev_splits = {r["official_split"] for r in dev_rows} - {"train", "val"}
    if invalid_dev_splits:
        errors.append(f"Unexpected official_split values in dev manifest: {invalid_dev_splits}")

    invalid_eval_splits = {r["official_split"] for r in eval_rows} - {"eval"}
    if invalid_eval_splits:
        errors.append(f"Unexpected official_split values in eval manifest: {invalid_eval_splits}")

    valid_cat_set = set(EXPECTED_SONICLENS_CATEGORIES)
    for name, rows in [("dev", dev_rows), ("eval", eval_rows)]:
        for r in rows:
            cats = [c for c in r["candidate_categories"].split(";") if c]
            if not cats or not set(cats).issubset(valid_cat_set):
                errors.append(f"Invalid categories in {name} clip {r['clip_id']}: {r['candidate_categories']}")
                break

    if errors:
        raise RuntimeError("Output validation failed:\n - " + "\n - ".join(errors))

    LOGGER.info(
        "Validation PASSED: dev=%d rows, eval=%d rows, overlap=0",
        len(dev_rows),
        len(eval_rows),
    )
    return {
        "status": "PASSED",
        "dev_manifest_rows": len(dev_rows),
        "eval_manifest_rows": len(eval_rows),
        "dev_eval_overlap_count": len(overlap),
        "errors": [],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="SonicLens Phase 2 — FSD50K metadata selection and validation."
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=Path("data/metadata/fsd50k"),
        help="Root directory of FSD50K metadata (default: data/metadata/fsd50k).",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=Path("scripts/fsd50k_label_mapping.json"),
        help="Path to configurable FSD50K-to-SonicLens mapping JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/fsd50k_selection"),
        help="Directory to write candidate manifests and summary reports.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run FSD50K metadata selection, reporting, and validation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    try:
        gt_dir = args.metadata_dir / "ground_truth"
        ci_dir = args.metadata_dir / "clip_info"

        vocabulary = load_vocabulary(gt_dir / "vocabulary.csv")
        category_to_labels, label_to_categories = load_label_mapping(args.mapping, vocabulary)

        dev_clip_info = load_clip_info_json(ci_dir / "dev_clips_info_FSD50K.json")
        eval_clip_info = load_clip_info_json(ci_dir / "eval_clips_info_FSD50K.json")

        dev_candidates, dev_stats = process_split(
            split_name="dev",
            csv_path=gt_dir / "dev.csv",
            expected_header=EXPECTED_DEV_HEADER,
            clip_info=dev_clip_info,
            label_to_categories=label_to_categories,
            vocabulary=vocabulary,
        )
        eval_candidates, eval_stats = process_split(
            split_name="eval",
            csv_path=gt_dir / "eval.csv",
            expected_header=EXPECTED_EVAL_HEADER,
            clip_info=eval_clip_info,
            label_to_categories=label_to_categories,
            vocabulary=vocabulary,
        )

        dev_manifest = args.output_dir / "dev_candidates.csv"
        eval_manifest = args.output_dir / "eval_candidates.csv"
        write_manifest_csv(dev_candidates, dev_manifest)
        write_manifest_csv(eval_candidates, eval_manifest)

        validation_result = validate_outputs(dev_manifest, eval_manifest, dev_stats, eval_stats)

        unmapped_vocab = sorted(lbl for lbl in vocabulary if lbl not in label_to_categories)
        summary = {
            "mapping": {
                "mapping_file": str(args.mapping),
                "total_vocabulary_labels": len(vocabulary),
                "mapped_vocabulary_labels_count": len(label_to_categories),
                "unmapped_vocabulary_labels_count": len(unmapped_vocab),
                "unmapped_vocabulary_labels": unmapped_vocab,
                "category_to_labels": category_to_labels,
            },
            "dev": dev_stats,
            "eval": eval_stats,
            "candidate_licences": {
                "dev": compute_candidate_licence_summary(dev_candidates),
                "eval": compute_candidate_licence_summary(eval_candidates),
            },
            "validation": validation_result,
        }

        write_summary_reports(
            summary,
            json_out=args.output_dir / "selection_summary.json",
            md_out=args.output_dir / "selection_summary.md",
        )
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        LOGGER.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
