"""STARSS23 dataset discovery, audio-annotation matching, and label parsing for SonicLens.

This module prepares STARSS23 (DCASE 2023 Task 3) spatial audio and CSV annotations
for downstream SELD baseline compatibility without modifying multichannel audio.
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

STARSS23_CLASSES: tuple[str, ...] = (
    "Female speech, woman speaking",
    "Male speech, man speaking",
    "Clapping",
    "Telephone",
    "Laughter",
    "Domestic sounds",
    "Walk, footsteps",
    "Door, open or close",
    "Music",
    "Musical instrument",
    "Water tap, faucet",
    "Bell",
    "Knock",
)

STARSS23_SPLITS: tuple[str, ...] = (
    "dev-train-sony",
    "dev-train-tau",
    "dev-test-sony",
    "dev-test-tau",
)

FRAME_DURATION_SEC: float = 0.1  # 100 ms per annotation frame in STARSS23


@dataclass(frozen=True)
class AnnotationRecord:
    """Single frame-level annotation row from a STARSS23 CSV file."""

    frame: int
    class_index: int
    class_name: str
    source_index: int
    azimuth_deg: int
    elevation_deg: int
    distance_cm: int | None = None

    @property
    def timestamp_sec(self) -> float:
        """Start timestamp of this 100 ms frame in seconds."""
        return round(self.frame * FRAME_DURATION_SEC, 3)

    def to_cartesian(self) -> tuple[float, float, float]:
        """Convert spherical (azimuth, elevation) in degrees to a 3D unit vector (x, y, z)."""
        az_rad = math.radians(self.azimuth_deg)
        el_rad = math.radians(self.elevation_deg)
        x = math.cos(el_rad) * math.cos(az_rad)
        y = math.cos(el_rad) * math.sin(az_rad)
        z = math.sin(el_rad)
        return (x, y, z)


@dataclass(frozen=True)
class SoundEventInterval:
    """Contiguous temporal interval (onset/offset) derived from frame-level annotations."""

    class_index: int
    class_name: str
    source_index: int
    onset_sec: float
    offset_sec: float
    start_frame: int
    end_frame: int
    mean_azimuth_deg: float
    mean_elevation_deg: float


def load_seld_config(
    config_path: str | Path = Path("src/seld/config/seld_baseline_config.yaml"),
) -> dict[str, Any]:
    """Load the SonicLens SELD YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"SELD config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in SELD config '{path}', got {type(data).__name__}.")
    return data


def parse_starss23_csv(csv_path: str | Path) -> list[AnnotationRecord]:
    """Parse a STARSS23 annotation CSV file.

    Expected row format:
        ``frame, active_class_index, source_number_index, azimuth, elevation[, distance]``
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Annotation file not found: {path}")

    records: list[AnnotationRecord] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for line_num, row in enumerate(reader, start=1):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) < 5:
                raise ValueError(
                    f"Invalid STARSS23 row at {path}:{line_num} (expected >= 5 columns, got {len(row)})."
                )
            frame = int(row[0].strip())
            class_idx = int(row[1].strip())
            source_idx = int(row[2].strip())
            azimuth = int(row[3].strip())
            elevation = int(row[4].strip())
            distance = int(row[5].strip()) if len(row) >= 6 and row[5].strip() != "" else None
            class_name = (
                STARSS23_CLASSES[class_idx]
                if 0 <= class_idx < len(STARSS23_CLASSES)
                else f"unknown_class_{class_idx}"
            )
            records.append(
                AnnotationRecord(
                    frame=frame,
                    class_index=class_idx,
                    class_name=class_name,
                    source_index=source_idx,
                    azimuth_deg=azimuth,
                    elevation_deg=elevation,
                    distance_cm=distance,
                )
            )
    return records


def extract_event_intervals(records: list[AnnotationRecord]) -> list[SoundEventInterval]:
    """Group contiguous frame-level annotations into onset/offset event intervals."""
    grouped: dict[tuple[int, int], list[AnnotationRecord]] = {}
    for rec in records:
        grouped.setdefault((rec.class_index, rec.source_index), []).append(rec)

    intervals: list[SoundEventInterval] = []
    for (class_idx, source_idx), items in grouped.items():
        items_sorted = sorted(items, key=lambda r: r.frame)
        run: list[AnnotationRecord] = [items_sorted[0]]
        for item in items_sorted[1:]:
            if item.frame <= run[-1].frame + 1:
                run.append(item)
            else:
                intervals.append(_build_interval(class_idx, source_idx, run))
                run = [item]
        intervals.append(_build_interval(class_idx, source_idx, run))

    return sorted(intervals, key=lambda iv: (iv.onset_sec, iv.class_index, iv.source_index))


def _build_interval(
    class_idx: int, source_idx: int, run: list[AnnotationRecord]
) -> SoundEventInterval:
    start_frame = run[0].frame
    end_frame = run[-1].frame
    mean_az = sum(r.azimuth_deg for r in run) / len(run)
    mean_el = sum(r.elevation_deg for r in run) / len(run)
    return SoundEventInterval(
        class_index=class_idx,
        class_name=run[0].class_name,
        source_index=source_idx,
        onset_sec=round(start_frame * FRAME_DURATION_SEC, 3),
        offset_sec=round((end_frame + 1) * FRAME_DURATION_SEC, 3),
        start_frame=start_frame,
        end_frame=end_frame,
        mean_azimuth_deg=round(mean_az, 2),
        mean_elevation_deg=round(mean_el, 2),
    )


def match_audio_and_annotations(
    dataset_dir: str | Path,
    audio_format: str = "foa",
) -> dict[str, Any]:
    """Match STARSS23 audio WAV files with metadata CSVs across splits.

    Args:
        dataset_dir: Root STARSS23 directory containing ``foa_dev/``, ``mic_dev/``,
            and ``metadata_dev/``.
        audio_format: ``"foa"`` or ``"mic"``.

    Returns:
        Summary dictionary with matched pairs, missing annotations, and missing audio files.
    """
    if audio_format not in ("foa", "mic"):
        raise ValueError(f"audio_format must be 'foa' or 'mic', got '{audio_format}'.")

    root = Path(dataset_dir)
    audio_root = root / f"{audio_format}_dev"
    meta_root = root / "metadata_dev"

    audio_map: dict[str, Path] = {}
    if audio_root.exists():
        for wav in sorted(audio_root.rglob("*.wav")):
            rel_key = wav.relative_to(audio_root).with_suffix("").as_posix()
            audio_map[rel_key] = wav

    meta_map: dict[str, Path] = {}
    if meta_root.exists():
        for csv_file in sorted(meta_root.rglob("*.csv")):
            rel_key = csv_file.relative_to(meta_root).with_suffix("").as_posix()
            meta_map[rel_key] = csv_file

    matched_keys = sorted(set(audio_map) & set(meta_map))
    missing_annotations = sorted(set(audio_map) - set(meta_map))
    missing_audio = sorted(set(meta_map) - set(audio_map))

    return {
        "dataset_dir": str(root),
        "audio_format": audio_format,
        "audio_root_exists": audio_root.exists(),
        "meta_root_exists": meta_root.exists(),
        "total_audio_files": len(audio_map),
        "total_annotation_files": len(meta_map),
        "matched_count": len(matched_keys),
        "matched_pairs": [
            {
                "recording_id": key,
                "audio_path": str(audio_map[key]),
                "annotation_path": str(meta_map[key]),
            }
            for key in matched_keys
        ],
        "missing_annotations": missing_annotations,
        "missing_audio": missing_audio,
    }


def record_to_dict(record: AnnotationRecord) -> dict[str, Any]:
    """Serialize an :class:`AnnotationRecord` including Cartesian DOA."""
    data = asdict(record)
    data["cartesian_xyz"] = record.to_cartesian()
    data["timestamp_sec"] = record.timestamp_sec
    return data
