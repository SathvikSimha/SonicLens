"""SonicLens Phase 2 — FSD50K Pilot Extraction Helper.

Prepares a 7-Zip-compatible extraction file list and per-clip attribution
document from ``outputs/fsd50k_selection/pilot_manifest.csv``, and provides
post-extraction verification without downloading or extracting archives.

Constraints:
    - Python standard library only.
    - Never downloads archives or audio files.
    - Never extracts archives or creates ``unsplit.zip``.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

LOGGER = logging.getLogger("sonic_lens.prepare_pilot_extraction")

EXPECTED_CLIP_COUNT = 60
EXPECTED_DATASET_SPLIT = "dev"
ARCHIVE_AUDIO_PREFIX = "FSD50K.dev_audio"

CC_BY_NC_3_URL = "http://creativecommons.org/licenses/by-nc/3.0/"
CC_BY_3_URL = "http://creativecommons.org/licenses/by/3.0/"
CC0_1_URL = "http://creativecommons.org/publicdomain/zero/1.0/"

LICENCE_LABELS = {
    CC0_1_URL: "CC0 1.0",
    CC_BY_3_URL: "CC BY 3.0",
    CC_BY_NC_3_URL: "CC BY-NC 3.0",
}


def configure_logging(verbose: bool = False) -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_and_validate_manifest(manifest_path: Path) -> list[dict[str, str]]:
    """Load pilot_manifest.csv and validate clip count, uniqueness, and split."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Pilot manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {manifest_path}")
        required_columns = {"clip_id", "dataset_split", "title", "uploader", "license"}
        missing_cols = required_columns - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(
                f"Missing required columns in {manifest_path}: {sorted(missing_cols)}"
            )
        rows = list(reader)

    errors: list[str] = []
    if len(rows) != EXPECTED_CLIP_COUNT:
        errors.append(
            f"Expected {EXPECTED_CLIP_COUNT} rows in {manifest_path}, found {len(rows)}"
        )

    clip_ids = [row.get("clip_id", "").strip() for row in rows]
    if any(not cid for cid in clip_ids):
        errors.append("Empty clip_id detected in pilot manifest")

    unique_ids = set(clip_ids)
    if len(unique_ids) != len(clip_ids):
        counts = Counter(clip_ids)
        dupes = sorted(cid for cid, cnt in counts.items() if cnt > 1)
        errors.append(f"Duplicate clip_id values detected: {dupes}")
    elif len(unique_ids) != EXPECTED_CLIP_COUNT:
        errors.append(
            f"Expected {EXPECTED_CLIP_COUNT} unique clip_id values, found {len(unique_ids)}"
        )

    bad_splits = sorted(
        {
            row.get("dataset_split", "").strip()
            for row in rows
            if row.get("dataset_split", "").strip() != EXPECTED_DATASET_SPLIT
        }
    )
    if bad_splits:
        errors.append(
            f"All rows must have dataset_split == '{EXPECTED_DATASET_SPLIT}', found: {bad_splits}"
        )

    if errors:
        raise RuntimeError(
            "Pilot manifest validation failed:\n - " + "\n - ".join(errors)
        )

    LOGGER.info(
        "Validated %d unique '%s' clips from %s",
        len(rows),
        EXPECTED_DATASET_SPLIT,
        manifest_path,
    )
    return rows


def build_archive_paths(rows: list[dict[str, str]]) -> list[str]:
    """Build 7-Zip archive member paths ``FSD50K.dev_audio/<clip_id>.wav``."""
    return [f"{ARCHIVE_AUDIO_PREFIX}/{row['clip_id'].strip()}.wav" for row in rows]


def write_filelist(archive_paths: list[str], output_path: Path) -> None:
    """Write a 7-Zip-compatible UTF-8 file list (one archive path per line)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(archive_paths) + "\n"
    output_path.write_text(content, encoding="utf-8")
    LOGGER.info("Wrote %d archive paths to %s", len(archive_paths), output_path)


def _escape_md_cell(value: str) -> str:
    """Sanitize metadata strings for single-line Markdown table cells."""
    collapsed = " ".join(value.replace("\r", " ").replace("\n", " ").split())
    return collapsed.replace("|", "\\|")


def write_attribution_markdown(rows: list[dict[str, str]], output_path: Path) -> None:
    """Generate ATTRIBUTION.md preserving dataset-level and per-clip notices."""
    licence_counts = Counter(row.get("license", "").strip() for row in rows)
    non_commercial_ids = [
        row["clip_id"].strip()
        for row in rows
        if row.get("license", "").strip() == CC_BY_NC_3_URL
    ]
    by_attribution_count = licence_counts.get(CC_BY_3_URL, 0) + licence_counts.get(
        CC_BY_NC_3_URL, 0
    )

    lines: list[str] = [
        "# FSD50K Pilot Subset Attribution & Licence Notice",
        "",
        "This document provides dataset-level and per-clip attribution metadata for the",
        f"**{len(rows)}-clip** SonicLens Phase 2 FSD50K pilot subset defined in",
        "`outputs/fsd50k_selection/pilot_manifest.csv`.",
        "",
        "## Dataset-Level Licence & Citation (FSD50K)",
        "",
        "- **Dataset Licence:** FSD50K as a whole is released under **Attribution 4.0",
        "  International (CC BY 4.0)** — <https://creativecommons.org/licenses/by/4.0/>",
        "  (legal code: <https://creativecommons.org/licenses/by/4.0/legalcode>).",
        "- **Citation:**",
        '  > Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font, Xavier Serra. "FSD50K: an Open Dataset of Human-Labeled Sound Events", arXiv 2020.',
        "- **Source Metadata:** `data/metadata/fsd50k/FSD50K.doc/FSD50K.doc/README.md`",
        "  and `data/metadata/fsd50k/FSD50K.doc/FSD50K.doc/LICENSE-DATASET`.",
        "",
        "## Modification & Non-Commercial Usage Notes",
        "",
        f"- **Attribution Requirement:** {by_attribution_count} of {len(rows)} pilot clips",
        "  are individually licensed under CC BY 3.0 or CC BY-NC 3.0, and the curated",
        "  FSD50K dataset as a whole is CC BY 4.0. Appropriate credit (clip title,",
        "  uploader, and licence URL) must be preserved.",
        "- **Modifications Notice:** Under CC BY 4.0 and CC BY 3.0, if any audio clips",
        "  are modified during SonicLens preprocessing (e.g., resampling, trimming,",
        "  channel conversion, or amplitude normalization), you must indicate that",
        "  changes were made.",
        f"- **Non-Commercial Restriction (CC BY-NC 3.0):** **{len(non_commercial_ids)}**",
        "  pilot clip(s) are licensed under CC BY-NC 3.0 and may **not** be used for",
        "  commercial purposes without separate permission from the original uploader:",
        f"  `{', '.join(non_commercial_ids) if non_commercial_ids else 'None'}`.",
        "",
        "## Licence Breakdown",
        "",
        "| Licence | URL | Clip Count |",
        "|---|---|---:|",
    ]

    for lic_url, count in licence_counts.most_common():
        label = LICENCE_LABELS.get(lic_url, "Other")
        lines.append(f"| {label} | {lic_url} | {count} |")

    lines.extend(
        [
            "",
            "## Per-Clip Attribution Table",
            "",
            "| # | Clip ID | Category | Title | Uploader | Licence | Notes |",
            "|---:|---|---|---|---|---|---|",
        ]
    )

    for idx, row in enumerate(rows, start=1):
        clip_id = _escape_md_cell(row.get("clip_id", "").strip())
        category = _escape_md_cell(
            row.get("primary_candidate_category", "").strip()
            or row.get("candidate_categories", "").strip()
        )
        title = _escape_md_cell(row.get("title", ""))
        uploader = _escape_md_cell(row.get("uploader", ""))
        lic_url = _escape_md_cell(row.get("license", "").strip())
        if lic_url == CC_BY_NC_3_URL:
            note = "Attribution required; Non-Commercial only; indicate if modified"
        elif lic_url == CC_BY_3_URL:
            note = "Attribution required; indicate if modified"
        elif lic_url == CC0_1_URL:
            note = "CC0 1.0 clip (FSD50K curation is CC BY 4.0)"
        else:
            note = "See licence URL"
        lines.append(
            f"| {idx} | `{clip_id}` | {category} | {title} | {uploader} | {lic_url} | {note} |"
        )

    lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Wrote attribution document for %d clips to %s", len(rows), output_path)


def verify_extracted_audio(
    rows: list[dict[str, str]],
    audio_dir: Path,
) -> dict[str, object]:
    """Verify extracted WAV files in ``audio_dir`` against the 60-clip manifest."""
    if not audio_dir.exists():
        raise FileNotFoundError(f"Audio directory does not exist: {audio_dir}")
    if not audio_dir.is_dir():
        raise NotADirectoryError(f"Audio path is not a directory: {audio_dir}")

    expected_ids = [row["clip_id"].strip() for row in rows]
    expected_set = set(expected_ids)

    wav_files = sorted(
        p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
    )
    non_wav_files = sorted(
        p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() != ".wav"
    )

    by_stem: dict[str, list[Path]] = defaultdict(list)
    empty_files: list[str] = []
    unexpected_files: list[str] = []

    for wav_path in wav_files:
        rel = wav_path.relative_to(audio_dir).as_posix()
        stem = wav_path.stem
        by_stem[stem].append(wav_path)
        if wav_path.stat().st_size == 0:
            empty_files.append(rel)
        if stem not in expected_set:
            unexpected_files.append(rel)

    for other_path in non_wav_files:
        unexpected_files.append(other_path.relative_to(audio_dir).as_posix())

    duplicate_ids = sorted(
        stem for stem, paths in by_stem.items() if stem in expected_set and len(paths) > 1
    )
    missing_ids = sorted(cid for cid in expected_set if cid not in by_stem)
    accounted_count = sum(1 for cid in expected_set if cid in by_stem)

    passed = (
        len(missing_ids) == 0
        and len(empty_files) == 0
        and len(duplicate_ids) == 0
        and len(unexpected_files) == 0
        and accounted_count == EXPECTED_CLIP_COUNT
    )

    result: dict[str, object] = {
        "status": "PASSED" if passed else "FAILED",
        "audio_dir": str(audio_dir),
        "expected_count": len(expected_set),
        "found_wav_count": len(wav_files),
        "accounted_count": accounted_count,
        "missing_ids": missing_ids,
        "empty_files": empty_files,
        "duplicate_ids": duplicate_ids,
        "unexpected_files": unexpected_files,
    }

    LOGGER.info(
        "Verification %s | expected=%d | accounted=%d | wav_files=%d | missing=%d | empty=%d | duplicates=%d | unexpected=%d",
        result["status"],
        len(expected_set),
        accounted_count,
        len(wav_files),
        len(missing_ids),
        len(empty_files),
        len(duplicate_ids),
        len(unexpected_files),
    )
    if missing_ids:
        LOGGER.error("Missing clip IDs (%d): %s", len(missing_ids), ", ".join(missing_ids[:15]))
    if empty_files:
        LOGGER.error("Empty WAV files (%d): %s", len(empty_files), ", ".join(empty_files[:15]))
    if duplicate_ids:
        LOGGER.error("Duplicate clip IDs (%d): %s", len(duplicate_ids), ", ".join(duplicate_ids[:15]))
    if unexpected_files:
        LOGGER.error(
            "Unexpected files (%d): %s", len(unexpected_files), ", ".join(unexpected_files[:15])
        )

    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare FSD50K pilot extraction file list, attribution, and post-extraction verification."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/fsd50k_selection/pilot_manifest.csv"),
        help="Path to pilot_manifest.csv.",
    )
    parser.add_argument(
        "--output-filelist",
        type=Path,
        default=Path("outputs/fsd50k_selection/pilot_filelist.txt"),
        help="Output path for the 7-Zip file list.",
    )
    parser.add_argument(
        "--output-attribution",
        type=Path,
        default=Path("outputs/fsd50k_selection/ATTRIBUTION.md"),
        help="Output path for ATTRIBUTION.md.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate file list and attribution document without downloading or extracting.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify extracted WAV files in --audio-dir against pilot_manifest.csv.",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Directory containing extracted pilot WAV files (required with --verify).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    configure_logging(args.verbose)

    try:
        rows = load_and_validate_manifest(args.manifest)

        if args.verify:
            if args.audio_dir is None:
                LOGGER.error("--audio-dir is required when --verify is specified.")
                return 1
            result = verify_extracted_audio(rows, args.audio_dir)
            return 0 if result["status"] == "PASSED" else 1

        if args.dry_run:
            LOGGER.info("Running in --dry-run mode (no download or extraction).")

        archive_paths = build_archive_paths(rows)
        write_filelist(archive_paths, args.output_filelist)
        write_attribution_markdown(rows, args.output_attribution)
        return 0
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
