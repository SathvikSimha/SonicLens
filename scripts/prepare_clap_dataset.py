"""SonicLens Phase 2 (Member 2) — CLAP Dataset Preparation & Association Builder.

Generates structured, validated Phase 2 dataset artifacts without performing
any model inference, prompt tuning, or threshold evaluation:
1. ``outputs/fsd50k_selection/clap_text_descriptions.csv`` (and ``.json``)
2. ``outputs/fsd50k_selection/pilot_audio_label_description.csv`` (and ``.json``)

Preserves all existing manifests, original FSD50K metadata, and audio files.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clap.prompts import (
    DISASTER_CATEGORIES,
    DISASTER_PROMPTS,
    NON_DISASTER_CATEGORY,
    NON_DISASTER_PROMPTS,
)

LOGGER = logging.getLogger("sonic_lens.member2_phase2_dataset")

# Transparent classification of mapped FSD50K labels into direct disaster/hazard
# matches vs. approximate acoustic proxy labels.
DIRECT_FSD50K_LABELS: frozenset[str] = frozenset(
    {
        "Screaming",
        "Shout",
        "Yell",
        "Crying_and_sobbing",
        "Siren",
        "Alarm",
        "Explosion",
        "Boom",
        "Shatter",
        "Thunder",
        "Thunderstorm",
        "Wind",
        "Rain",
    }
)

PROXY_FSD50K_LABELS: frozenset[str] = frozenset(
    {
        "Gasp",
        "Crushing",
        "Crack",
        "Slam",
        "Thump_and_thud",
        "Stream",
        "Waves_and_surf",
        "Ocean",
        "Splash_and_splatter",
        "Gurgling",
        "Raindrop",
        "Drill",
        "Sawing",
        "Hammer",
        "Power_tool",
        "Tools",
        "Aircraft",
        "Fixed-wing_aircraft_and_airplane",
        "Engine",
        "Engine_starting",
        "Accelerating_and_revving_and_vroom",
    }
)


def classify_label_match_type(matched_labels: list[str]) -> str:
    """Classify a clip's matched FSD50K labels as 'direct', 'proxy', or 'mixed'."""
    has_direct = any(lbl in DIRECT_FSD50K_LABELS for lbl in matched_labels)
    has_proxy = any(lbl in PROXY_FSD50K_LABELS for lbl in matched_labels)
    if has_direct and has_proxy:
        return "mixed"
    if has_direct:
        return "direct"
    return "proxy"


def build_text_descriptions() -> list[dict[str, Any]]:
    """Build structured text-description records from ``src.clap.prompts``."""
    records: list[dict[str, Any]] = []
    idx = 1
    for cat in DISASTER_CATEGORIES:
        for desc in DISASTER_PROMPTS[cat]:
            records.append(
                {
                    "description_id": f"DESC_{idx:03d}",
                    "sonic_lens_category": cat,
                    "description": desc,
                    "is_disaster": True,
                }
            )
            idx += 1

    for desc in NON_DISASTER_PROMPTS[NON_DISASTER_CATEGORY]:
        records.append(
            {
                "description_id": f"DESC_{idx:03d}",
                "sonic_lens_category": NON_DISASTER_CATEGORY,
                "description": desc,
                "is_disaster": False,
            }
        )
        idx += 1

    return records


def build_audio_label_description_associations(
    pilot_manifest_path: Path,
    audio_dir: Path,
    text_descriptions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Associate each pilot audio clip with path, FSD50K labels, category, descriptions, and licence."""
    if not pilot_manifest_path.is_file():
        raise FileNotFoundError(f"Pilot manifest not found: {pilot_manifest_path}")

    by_category: dict[str, list[dict[str, Any]]] = {}
    for rec in text_descriptions:
        by_category.setdefault(rec["sonic_lens_category"], []).append(rec)

    with pilot_manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    associations: list[dict[str, Any]] = []
    for row in rows:
        clip_id = str(row["clip_id"]).strip()
        primary_cat = str(row["primary_candidate_category"]).strip()
        matched_labels = [
            lbl.strip()
            for lbl in str(row.get("matched_fsd50k_labels", "")).split(";")
            if lbl.strip()
        ]
        audio_rel_path = (audio_dir / f"{clip_id}.wav").as_posix()
        audio_exists = (REPO_ROOT / audio_rel_path).is_file()

        cat_descs = by_category.get(primary_cat, [])
        desc_ids = ";".join(d["description_id"] for d in cat_descs)
        desc_texts = ";".join(d["description"] for d in cat_descs)

        associations.append(
            {
                "clip_id": clip_id,
                "audio_path": audio_rel_path,
                "audio_exists": audio_exists,
                "dataset_split": str(row.get("dataset_split", "")).strip(),
                "official_split": str(row.get("official_split", "")).strip(),
                "original_labels": str(row.get("original_labels", "")).strip(),
                "matched_fsd50k_labels": str(row.get("matched_fsd50k_labels", "")).strip(),
                "label_match_type": classify_label_match_type(matched_labels),
                "primary_candidate_category": primary_cat,
                "candidate_categories": str(row.get("candidate_categories", "")).strip(),
                "description_ids": desc_ids,
                "text_descriptions": desc_texts,
                "title": str(row.get("title", "")).strip(),
                "license": str(row.get("license", "")).strip(),
                "uploader": str(row.get("uploader", "")).strip(),
            }
        )

    return associations


def write_csv_and_json(
    records: list[dict[str, Any]],
    csv_path: Path,
    json_path: Path,
) -> None:
    """Write a list of uniform dictionaries to both CSV and JSON."""
    if not records:
        raise ValueError(f"Cannot write empty records to {csv_path}")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="Prepare Member 2 Phase 2 CLAP text descriptions and audio-label-description associations."
    )
    parser.add_argument(
        "--pilot-manifest",
        type=Path,
        default=Path("outputs/fsd50k_selection/pilot_manifest.csv"),
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("data/raw/fsd50k_pilot"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/fsd50k_selection"),
    )
    args = parser.parse_args(argv)

    text_descriptions = build_text_descriptions()
    write_csv_and_json(
        text_descriptions,
        args.output_dir / "clap_text_descriptions.csv",
        args.output_dir / "clap_text_descriptions.json",
    )
    LOGGER.info("Wrote %d text descriptions to %s", len(text_descriptions), args.output_dir)

    associations = build_audio_label_description_associations(
        pilot_manifest_path=REPO_ROOT / args.pilot_manifest,
        audio_dir=args.audio_dir,
        text_descriptions=text_descriptions,
    )
    write_csv_and_json(
        associations,
        args.output_dir / "pilot_audio_label_description.csv",
        args.output_dir / "pilot_audio_label_description.json",
    )
    missing_audio = sum(1 for a in associations if not a["audio_exists"])
    LOGGER.info(
        "Wrote %d audio-label-description associations (missing_audio=%d)",
        len(associations),
        missing_audio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
