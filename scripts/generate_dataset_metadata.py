"""Generate unified dataset metadata CSV (`datasets/metadata.csv`) for SonicLens.

Inspects available local datasets without duplicating audio files:
- FSD50K 60-clip pilot manifest (`outputs/fsd50k_selection/pilot_audio_label_description.json`)
- STARSS23 matched audio/annotation pairs (`datasets/starss23/`)
- Disaster audio files (`datasets/disaster_audio/`)

For files not present locally, `sample_rate`, `channels`, and `duration` are left
as `unknown` rather than fabricated.
"""

from __future__ import annotations

import csv
import json
import sys
import wave
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.seld.dataset_loader import match_audio_and_annotations

METADATA_FIELDS: tuple[str, ...] = (
    "audio_id",
    "dataset_name",
    "file_path",
    "file_format",
    "sample_rate",
    "channels",
    "duration",
    "annotation_path",
    "description",
)

AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac")


def inspect_wav_header(file_path: Path) -> tuple[str, str, str]:
    """Return (sample_rate, channels, duration) as strings, or ('unknown', ...)."""
    if not file_path.exists() or not file_path.is_file():
        return ("unknown", "unknown", "unknown")

    if file_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(file_path), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                frames = wf.getnframes()
                dur = round(frames / sr, 3) if sr > 0 else 0.0
                return (str(sr), str(ch), str(dur))
        except Exception:
            pass

    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(file_path))
        return (str(info.samplerate), str(info.channels), str(round(info.duration, 3)))
    except Exception:
        return ("unknown", "unknown", "unknown")


def collect_fsd50k_pilot_rows(project_root: Path) -> list[dict[str, str]]:
    """Collect metadata rows from Member 2's FSD50K pilot selection JSON."""
    pilot_json = project_root / "outputs" / "fsd50k_selection" / "pilot_audio_label_description.json"
    if not pilot_json.exists():
        return []

    entries: list[dict[str, Any]] = json.loads(pilot_json.read_text(encoding="utf-8"))
    rows: list[dict[str, str]] = []
    for item in entries:
        rel_path = str(item.get("audio_path", ""))
        abs_path = project_root / rel_path if rel_path else Path("")
        sr, ch, dur = inspect_wav_header(abs_path) if rel_path else ("unknown", "unknown", "unknown")
        file_format = Path(rel_path).suffix.lstrip(".").lower() if rel_path else "unknown"
        category = item.get("primary_candidate_category", "")
        labels = item.get("matched_fsd50k_labels", "")
        desc = f"{category}: {labels}".strip(": ")
        rows.append(
            {
                "audio_id": f"fsd50k_{item.get('clip_id', '')}",
                "dataset_name": "fsd50k_pilot",
                "file_path": rel_path,
                "file_format": file_format or "unknown",
                "sample_rate": sr,
                "channels": ch,
                "duration": dur,
                "annotation_path": "outputs/fsd50k_selection/pilot_audio_label_description.json",
                "description": desc,
            }
        )
    return rows


def collect_starss23_rows(project_root: Path) -> list[dict[str, str]]:
    """Collect metadata rows from local STARSS23 FOA/MIC files if extracted."""
    starss_dir = project_root / "datasets" / "starss23"
    rows: list[dict[str, str]] = []
    for fmt in ("foa", "mic"):
        summary = match_audio_and_annotations(starss_dir, audio_format=fmt)
        for pair in summary["matched_pairs"]:
            audio_abs = Path(pair["audio_path"])
            ann_abs = Path(pair["annotation_path"])
            sr, ch, dur = inspect_wav_header(audio_abs)
            rows.append(
                {
                    "audio_id": f"starss23_{fmt}_{pair['recording_id'].replace('/', '_')}",
                    "dataset_name": f"starss23_{fmt}",
                    "file_path": audio_abs.relative_to(project_root).as_posix(),
                    "file_format": audio_abs.suffix.lstrip(".").lower(),
                    "sample_rate": sr,
                    "channels": ch,
                    "duration": dur,
                    "annotation_path": ann_abs.relative_to(project_root).as_posix(),
                    "description": f"STARSS23 {fmt.upper()} spatial recording ({pair['recording_id']})",
                }
            )
    return rows


def collect_disaster_audio_rows(project_root: Path) -> list[dict[str, str]]:
    """Collect metadata rows from `datasets/disaster_audio/` if any audio files exist."""
    disaster_dir = project_root / "datasets" / "disaster_audio"
    if not disaster_dir.exists():
        return []
    rows: list[dict[str, str]] = []
    for path in sorted(disaster_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            sr, ch, dur = inspect_wav_header(path)
            csv_candidate = path.with_suffix(".csv")
            ann_path = (
                csv_candidate.relative_to(project_root).as_posix()
                if csv_candidate.exists()
                else ""
            )
            is_synth = "synthetic" in path.stem.lower()
            rows.append(
                {
                    "audio_id": f"disaster_{path.stem}",
                    "dataset_name": "synthetic_foa_test" if is_synth else "disaster_audio",
                    "file_path": path.relative_to(project_root).as_posix(),
                    "file_format": path.suffix.lstrip(".").lower(),
                    "sample_rate": sr,
                    "channels": ch,
                    "duration": dur,
                    "annotation_path": ann_path,
                    "description": (
                        "Synthetic 4-channel FOA test sample (pipeline verification only)"
                        if is_synth
                        else "Local disaster audio sample"
                    ),
                }
            )
    return rows


def generate_metadata_csv(
    project_root: Path = PROJECT_ROOT,
    output_path: Path | None = None,
) -> Path:
    """Generate `datasets/metadata.csv` and return its path."""
    target = output_path or (project_root / "datasets" / "metadata.csv")
    target.parent.mkdir(parents=True, exist_ok=True)

    rows = (
        collect_fsd50k_pilot_rows(project_root)
        + collect_starss23_rows(project_root)
        + collect_disaster_audio_rows(project_root)
    )

    with target.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return target


if __name__ == "__main__":
    out = generate_metadata_csv()
    print(f"Generated {out}")
