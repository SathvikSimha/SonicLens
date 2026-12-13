"""SonicLens Phase 3 — Dataset-Wide STARSS23 Alignment Validation Script.

Runs :func:`src.integration.starss23_alignment.discover_starss23_pairs` and
:func:`src.integration.starss23_alignment.align_starss23_sample` across all
matched STARSS23 recordings, without saving feature arrays or modifying files.

Writes:
- ``outputs/starss23_validation/starss23_alignment_report.csv``
- ``outputs/starss23_validation/starss23_alignment_summary.json``
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.integration.starss23_alignment import (
    FEATURE_FRAMES_PER_ANNOTATION,
    FEATURE_HOP_SEC,
    align_starss23_sample,
    discover_starss23_pairs,
)
from src.seld.dataset_loader import STARSS23_SPLITS

LOGGER = logging.getLogger("sonic_lens.validate_starss23_alignment")


def run_alignment_validation(
    dataset_dir: Path,
    output_dir: Path,
    audio_format: str = "foa",
) -> dict[str, Any]:
    """Validate feature–annotation alignment across all discovered STARSS23 pairs."""
    t0 = time.perf_counter()
    discovery = discover_starss23_pairs(dataset_dir=dataset_dir, audio_format=audio_format)
    pairs = discovery["pairs"]

    partition_stats: dict[str, dict[str, Any]] = {
        part: {
            "discovered_pairs": 0,
            "processed_ok": 0,
            "processing_failures": 0,
            "recordings_with_warnings": 0,
            "total_duration_sec": 0.0,
            "total_feature_frames": 0,
            "total_valid_annotation_frames": 0,
            "total_raw_annotations": 0,
            "total_valid_annotations": 0,
            "total_dropped_annotations": 0,
        }
        for part in STARSS23_SPLITS
    }

    report_rows: list[dict[str, Any]] = []
    recordings_with_warnings: list[dict[str, Any]] = []
    processing_failures: list[dict[str, str]] = []

    for pair in pairs:
        p_stats = partition_stats.setdefault(
            pair.partition,
            {
                "discovered_pairs": 0,
                "processed_ok": 0,
                "processing_failures": 0,
                "recordings_with_warnings": 0,
                "total_duration_sec": 0.0,
                "total_feature_frames": 0,
                "total_valid_annotation_frames": 0,
                "total_raw_annotations": 0,
                "total_valid_annotations": 0,
                "total_dropped_annotations": 0,
            },
        )
        p_stats["discovered_pairs"] += 1

        try:
            sample = align_starss23_sample(
                audio_path=pair.audio_path,
                annotation_path=pair.annotation_path,
                recording_id=pair.recording_id,
                partition=pair.partition,
            )

            # Verify 20 ms feature hop & 5:1 temporal ratio invariants
            assert sample.features.ndim == 3 and sample.features.shape[1:] == (7, 64), (
                f"Unexpected feature shape {sample.features.shape}"
            )
            assert sample.feature_frame_count == sample.features.shape[0]
            assert sample.valid_annotation_frame_count == (
                sample.feature_frame_count // FEATURE_FRAMES_PER_ANNOTATION
            )

            meta = sample.alignment_metadata
            warning_codes = [w.code for w in sample.warnings]
            dropped_indices = meta.get("dropped_frame_indices", [])

            p_stats["processed_ok"] += 1
            p_stats["total_duration_sec"] += sample.duration_sec
            p_stats["total_feature_frames"] += sample.feature_frame_count
            p_stats["total_valid_annotation_frames"] += sample.valid_annotation_frame_count
            p_stats["total_raw_annotations"] += meta["total_raw_annotations"]
            p_stats["total_valid_annotations"] += meta["valid_annotations_count"]
            p_stats["total_dropped_annotations"] += meta["dropped_annotations_count"]

            if sample.warnings:
                p_stats["recordings_with_warnings"] += 1
                recordings_with_warnings.append(
                    {
                        "recording_id": sample.recording_id,
                        "partition": sample.partition,
                        "warning_codes": warning_codes,
                        "valid_annotation_frame_count": sample.valid_annotation_frame_count,
                        "dropped_annotations_count": meta["dropped_annotations_count"],
                        "dropped_frame_indices": dropped_indices,
                        "messages": [w.message for w in sample.warnings],
                    }
                )

            status = "PASS_WITH_WARNINGS" if sample.warnings else "PASS"
            report_rows.append(
                {
                    "recording_id": sample.recording_id,
                    "partition": sample.partition,
                    "duration_sec": round(sample.duration_sec, 4),
                    "num_samples": sample.num_samples,
                    "feature_shape": str(list(sample.features.shape)),
                    "feature_frame_count": sample.feature_frame_count,
                    "valid_annotation_frame_count": sample.valid_annotation_frame_count,
                    "total_annotation_records": meta["total_raw_annotations"],
                    "valid_annotation_records": meta["valid_annotations_count"],
                    "dropped_annotation_records": meta["dropped_annotations_count"],
                    "dropped_frame_indices": json.dumps(dropped_indices),
                    "warning_codes": ";".join(warning_codes),
                    "status": status,
                    "error": "",
                }
            )
        except Exception as exc:
            p_stats["processing_failures"] += 1
            processing_failures.append(
                {
                    "recording_id": pair.recording_id,
                    "partition": pair.partition,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            report_rows.append(
                {
                    "recording_id": pair.recording_id,
                    "partition": pair.partition,
                    "duration_sec": "",
                    "num_samples": "",
                    "feature_shape": "",
                    "feature_frame_count": "",
                    "valid_annotation_frame_count": "",
                    "total_annotation_records": "",
                    "valid_annotation_records": "",
                    "dropped_annotation_records": "",
                    "dropped_frame_indices": "[]",
                    "warning_codes": "",
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    for p_stats in partition_stats.values():
        p_stats["total_duration_sec"] = round(p_stats["total_duration_sec"], 3)

    elapsed_sec = round(time.perf_counter() - t0, 3)
    processed_ok = sum(p["processed_ok"] for p in partition_stats.values())

    mix005_record = next(
        (r for r in recordings_with_warnings if r["recording_id"] == "dev-test-tau/fold4_room16_mix005"),
        None,
    )

    summary: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "audio_root": discovery["audio_root"],
        "meta_root": discovery["meta_root"],
        "feature_hop_sec": FEATURE_HOP_SEC,
        "frames_per_annotation": FEATURE_FRAMES_PER_ANNOTATION,
        "discovered_audio_files": discovery["total_audio_files"],
        "discovered_annotation_files": discovery["total_annotation_files"],
        "discovered_matched_pairs": len(pairs),
        "missing_annotations": discovery["missing_annotations"],
        "missing_audio": discovery["missing_audio"],
        "processed_ok": processed_ok,
        "processing_failures_count": len(processing_failures),
        "processing_failures": processing_failures,
        "recordings_with_warnings_count": len(recordings_with_warnings),
        "recordings_with_warnings": recordings_with_warnings,
        "known_mix005_anomaly_handled": mix005_record is not None
        and mix005_record["dropped_frame_indices"] == [502, 503, 504, 505],
        "partition_statistics": partition_stats,
        "elapsed_sec": elapsed_sec,
        "status": "PASSED" if len(processing_failures) == 0 and processed_ok == len(pairs) else "FAILED",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_out = output_dir / "starss23_alignment_report.csv"
    json_out = output_dir / "starss23_alignment_summary.json"

    if report_rows:
        with csv_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report_rows)

    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(
        "STARSS23 alignment validation %s | pairs=%d | ok=%d | failures=%d | warnings=%d | elapsed=%.2fs",
        summary["status"],
        len(pairs),
        processed_ok,
        len(processing_failures),
        len(recordings_with_warnings),
        elapsed_sec,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="Dataset-wide STARSS23 FOA feature-annotation alignment validation."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/raw/starss23"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/starss23_validation"),
    )
    args = parser.parse_args(argv)
    summary = run_alignment_validation(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
    )
    return 0 if summary["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
