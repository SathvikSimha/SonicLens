"""SonicLens Phase 3 — Read-Only STARSS23 Dataset Validation Script.

Validates paired FOA WAV recordings and 6-column headerless CSV annotations
across the four STARSS23 development partitions (dev-train-sony, dev-train-tau,
dev-test-sony, dev-test-tau) without modifying any dataset files.

Reuses :func:`src.audio_processing.loader.inspect_audio_metadata` for read-only
audio inspection.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.audio_processing.loader import inspect_audio_metadata

LOGGER = logging.getLogger("sonic_lens.validate_starss23")

EXPECTED_PARTITIONS: tuple[str, ...] = (
    "dev-train-sony",
    "dev-train-tau",
    "dev-test-sony",
    "dev-test-tau",
)

EXPECTED_SAMPLE_RATE = 24000
EXPECTED_CHANNELS = 4
EXPECTED_FORMAT = "WAV"
EXPECTED_SUBTYPE = "PCM_16"
FRAME_HOP_SEC = 0.1  # Official STARSS23 temporal resolution: 100 ms (10 Hz)
MIN_CLASS_IDX = 0
MAX_CLASS_IDX = 12  # STARSS23 defines 13 target classes (0..12)


def validate_csv_annotation(csv_path: Path) -> dict[str, Any]:
    """Read and validate a STARSS23 6-column headerless integer CSV annotation."""
    errors: list[str] = []
    warnings: list[str] = []
    row_count = 0
    min_frame: int | None = None
    max_frame: int | None = None
    observed_classes: set[int] = set()

    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            for line_num, row in enumerate(reader, start=1):
                if not row:
                    continue
                row_count += 1
                if len(row) != 6:
                    errors.append(
                        f"Line {line_num}: expected 6 columns, got {len(row)}"
                    )
                    continue

                try:
                    frame_idx, class_idx, source_idx, azimuth, elevation, distance = (
                        int(col.strip()) for col in row
                    )
                except ValueError:
                    errors.append(
                        f"Line {line_num}: non-integer value in {row!r}"
                    )
                    continue

                if frame_idx < 0:
                    errors.append(f"Line {line_num}: negative frame_idx={frame_idx}")
                if not (MIN_CLASS_IDX <= class_idx <= MAX_CLASS_IDX):
                    errors.append(
                        f"Line {line_num}: class_idx={class_idx} outside [{MIN_CLASS_IDX}, {MAX_CLASS_IDX}]"
                    )
                if source_idx < 0:
                    errors.append(f"Line {line_num}: negative source_idx={source_idx}")
                if not (-180 <= azimuth <= 180):
                    errors.append(
                        f"Line {line_num}: azimuth={azimuth} outside [-180, 180]"
                    )
                if not (-90 <= elevation <= 90):
                    errors.append(
                        f"Line {line_num}: elevation={elevation} outside [-90, 90]"
                    )
                if distance < 0:
                    errors.append(f"Line {line_num}: negative distance={distance}")

                observed_classes.add(class_idx)
                min_frame = frame_idx if min_frame is None else min(min_frame, frame_idx)
                max_frame = frame_idx if max_frame is None else max(max_frame, frame_idx)
    except Exception as exc:
        errors.append(f"CSV read error: {exc}")

    if row_count == 0 and not errors:
        warnings.append("CSV annotation file contains 0 rows")

    return {
        "valid": len(errors) == 0,
        "row_count": row_count,
        "min_frame": min_frame,
        "max_frame": max_frame,
        "observed_classes": sorted(observed_classes),
        "errors": errors,
        "warnings": warnings,
    }


def _collect_files_by_key(root_dir: Path, ext: str) -> tuple[dict[str, Path], list[str]]:
    """Collect files matching ``ext`` keyed by POSIX relative path without suffix."""
    if not root_dir.is_dir():
        raise NotADirectoryError(f"Directory not found: {root_dir}")

    mapping: dict[str, Path] = {}
    unexpected_partitions: list[str] = []

    for path in sorted(root_dir.rglob(f"*{ext}")):
        if not path.is_file():
            continue
        rel = path.relative_to(root_dir)
        partition = rel.parts[0] if len(rel.parts) > 1 else ""
        if partition not in EXPECTED_PARTITIONS:
            unexpected_partitions.append(rel.as_posix())
        key = rel.with_suffix("").as_posix()
        mapping[key] = path

    return mapping, unexpected_partitions


def validate_starss23_dataset(
    foa_dir: Path,
    metadata_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Validate paired FOA WAV and CSV files and write JSON + CSV reports."""
    wav_map, unexpected_wav_parts = _collect_files_by_key(foa_dir, ".wav")
    csv_map, unexpected_csv_parts = _collect_files_by_key(metadata_dir, ".csv")

    all_keys = sorted(set(wav_map.keys()) | set(csv_map.keys()))
    missing_csv_keys = sorted(set(wav_map.keys()) - set(csv_map.keys()))
    missing_wav_keys = sorted(set(csv_map.keys()) - set(wav_map.keys()))
    matched_keys = sorted(set(wav_map.keys()) & set(csv_map.keys()))

    sample_rate_dist: Counter[str] = Counter()
    channel_dist: Counter[str] = Counter()
    format_dist: Counter[str] = Counter()
    subtype_dist: Counter[str] = Counter()

    partition_stats: dict[str, dict[str, Any]] = {
        part: {
            "wav_files": 0,
            "csv_files": 0,
            "matched_pairs": 0,
            "missing_csv": 0,
            "missing_wav": 0,
            "invalid_wav": 0,
            "invalid_csv": 0,
            "frame_alignment_errors": 0,
            "total_duration_sec": 0.0,
            "total_annotation_rows": 0,
        }
        for part in EXPECTED_PARTITIONS
    }

    report_rows: list[dict[str, Any]] = []
    invalid_wav_files: list[str] = []
    invalid_csv_files: list[str] = []
    all_failures: list[dict[str, Any]] = []
    all_warnings: list[dict[str, Any]] = []

    for key in all_keys:
        partition = key.split("/", 1)[0] if "/" in key else "unknown"
        p_stats = partition_stats.get(partition)

        wav_path = wav_map.get(key)
        csv_path = csv_map.get(key)
        wav_exists = wav_path is not None
        csv_exists = csv_path is not None

        if p_stats is not None:
            if wav_exists:
                p_stats["wav_files"] += 1
            if csv_exists:
                p_stats["csv_files"] += 1
            if wav_exists and csv_exists:
                p_stats["matched_pairs"] += 1
            elif wav_exists and not csv_exists:
                p_stats["missing_csv"] += 1
            elif csv_exists and not wav_exists:
                p_stats["missing_wav"] += 1

        file_errors: list[str] = []
        file_warnings: list[str] = []

        if not wav_exists:
            file_errors.append("Missing WAV counterpart")
        if not csv_exists:
            file_errors.append("Missing CSV counterpart")

        # Validate WAV (read-only)
        wav_valid = False
        sr: int | str = ""
        ch: int | str = ""
        dur: float | str = ""
        fmt: str = ""
        sub: str = ""
        duration_val: float | None = None

        if wav_path is not None:
            try:
                meta = inspect_audio_metadata(wav_path)
                sr = meta.sample_rate
                ch = meta.channels
                dur = round(meta.duration, 4)
                duration_val = meta.duration
                fmt = str(meta.format or "")
                sub = str(meta.subtype or "")

                sample_rate_dist[str(sr)] += 1
                channel_dist[str(ch)] += 1
                format_dist[fmt or "UNKNOWN"] += 1
                subtype_dist[sub or "UNKNOWN"] += 1

                if p_stats is not None:
                    p_stats["total_duration_sec"] += meta.duration

                wav_issues: list[str] = []
                if meta.sample_rate != EXPECTED_SAMPLE_RATE:
                    wav_issues.append(
                        f"Expected {EXPECTED_SAMPLE_RATE} Hz, got {meta.sample_rate} Hz"
                    )
                if meta.channels != EXPECTED_CHANNELS:
                    wav_issues.append(
                        f"Expected {EXPECTED_CHANNELS} channels, got {meta.channels}"
                    )
                if meta.format != EXPECTED_FORMAT:
                    wav_issues.append(
                        f"Expected format {EXPECTED_FORMAT}, got {meta.format}"
                    )
                if meta.subtype != EXPECTED_SUBTYPE:
                    wav_issues.append(
                        f"Expected subtype {EXPECTED_SUBTYPE}, got {meta.subtype}"
                    )
                if meta.duration <= 0:
                    wav_issues.append(f"Non-positive duration: {meta.duration}")

                if wav_issues:
                    file_errors.extend(wav_issues)
                else:
                    wav_valid = True
            except Exception as exc:
                file_errors.append(f"WAV read error: {exc}")

            if not wav_valid:
                invalid_wav_files.append(key)
                if p_stats is not None:
                    p_stats["invalid_wav"] += 1

        # Validate CSV (read-only)
        csv_valid = False
        csv_rows = 0
        min_frame: int | str = ""
        max_frame: int | str = ""
        max_frame_val: int | None = None

        if csv_path is not None:
            csv_res = validate_csv_annotation(csv_path)
            csv_valid = csv_res["valid"]
            csv_rows = csv_res["row_count"]
            min_frame = "" if csv_res["min_frame"] is None else csv_res["min_frame"]
            max_frame = "" if csv_res["max_frame"] is None else csv_res["max_frame"]
            max_frame_val = csv_res["max_frame"]

            if p_stats is not None:
                p_stats["total_annotation_rows"] += csv_rows

            file_errors.extend(csv_res["errors"])
            file_warnings.extend(csv_res["warnings"])

            if not csv_valid:
                invalid_csv_files.append(key)
                if p_stats is not None:
                    p_stats["invalid_csv"] += 1

        # Frame-to-duration alignment check (100 ms / 10 Hz STARSS23 frame convention)
        frame_align_valid = wav_exists and csv_exists and wav_valid and csv_valid
        if duration_val is not None and max_frame_val is not None:
            max_frame_time = max_frame_val * FRAME_HOP_SEC
            if max_frame_time > duration_val + 1e-6:
                frame_align_valid = False
                file_errors.append(
                    f"Frame index {max_frame_val} ({max_frame_time:.1f}s) exceeds audio duration {duration_val:.3f}s"
                )
                if p_stats is not None:
                    p_stats["frame_alignment_errors"] += 1
            elif max_frame_time > duration_val - FRAME_HOP_SEC + 1e-6:
                # Last frame touches the exact end boundary (e.g. frame 606 for 60.7s)
                pass

        status = "PASS" if (wav_exists and csv_exists and wav_valid and csv_valid and frame_align_valid and not file_errors) else "FAIL"
        if file_errors:
            all_failures.append({"key": key, "errors": file_errors})
        if file_warnings:
            all_warnings.append({"key": key, "warnings": file_warnings})

        report_rows.append(
            {
                "partition": partition,
                "relative_key": key,
                "wav_exists": wav_exists,
                "csv_exists": csv_exists,
                "wav_valid": wav_valid,
                "csv_valid": csv_valid,
                "frame_alignment_valid": frame_align_valid,
                "sample_rate": sr,
                "channels": ch,
                "duration_sec": dur,
                "format": fmt,
                "subtype": sub,
                "csv_rows": csv_rows,
                "min_frame": min_frame,
                "max_frame": max_frame,
                "status": status,
                "errors": "; ".join(file_errors),
                "warnings": "; ".join(file_warnings),
            }
        )

    for p_stats in partition_stats.values():
        p_stats["total_duration_sec"] = round(p_stats["total_duration_sec"], 3)

    overall_status = (
        "PASSED"
        if not all_failures and not unexpected_wav_parts and not unexpected_csv_parts
        else "FAILED"
    )

    summary: dict[str, Any] = {
        "foa_dir": str(foa_dir),
        "metadata_dir": str(metadata_dir),
        "frame_hop_sec": FRAME_HOP_SEC,
        "status": overall_status,
        "total_wav_files": len(wav_map),
        "total_csv_files": len(csv_map),
        "matched_pairs": len(matched_keys),
        "missing_csv_counterparts": missing_csv_keys,
        "missing_wav_counterparts": missing_wav_keys,
        "invalid_wav_files": invalid_wav_files,
        "invalid_csv_files": invalid_csv_files,
        "unexpected_wav_partitions": unexpected_wav_parts,
        "unexpected_csv_partitions": unexpected_csv_parts,
        "sample_rate_distribution": dict(sample_rate_dist),
        "channel_distribution": dict(channel_dist),
        "format_distribution": dict(format_dist),
        "subtype_distribution": dict(subtype_dist),
        "partition_statistics": partition_stats,
        "failures_count": len(all_failures),
        "failures": all_failures,
        "warnings_count": len(all_warnings),
        "warnings": all_warnings,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_out = output_dir / "starss23_validation_summary.json"
    csv_out = output_dir / "starss23_validation_report.csv"

    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if report_rows:
        fieldnames = list(report_rows[0].keys())
        with csv_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(report_rows)

    LOGGER.info(
        "STARSS23 validation %s | wav=%d | csv=%d | matched=%d | failures=%d | warnings=%d",
        overall_status,
        len(wav_map),
        len(csv_map),
        len(matched_keys),
        len(all_failures),
        len(all_warnings),
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only STARSS23 FOA audio and CSV annotation validator."
    )
    parser.add_argument(
        "--foa-dir",
        type=Path,
        default=Path("data/raw/starss23/foa_dev/foa_dev"),
        help="Path to extracted STARSS23 FOA audio directory.",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=Path("data/raw/starss23/metadata_dev/metadata_dev"),
        help="Path to extracted STARSS23 metadata CSV directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/starss23_validation"),
        help="Directory for JSON summary and CSV validation report.",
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
        summary = validate_starss23_dataset(
            foa_dir=args.foa_dir,
            metadata_dir=args.metadata_dir,
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1

    return 0 if summary["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
