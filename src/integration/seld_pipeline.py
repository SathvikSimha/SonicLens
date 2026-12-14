"""End-to-end STARSS23 SELD dataset, split, normalization, and DataLoader pipeline."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from src.audio_processing.foa_features import FOAConfig
from src.integration.starss23_alignment import (
    AlignedSTARSS23Sample,
    STARSS23Pair,
    align_starss23_sample,
    discover_starss23_pairs,
)
from src.integration.starss23_chunking import STARSS23Chunk, chunk_aligned_sample
from src.seld.dataset import STARSS23ChunkDataset, create_seld_dataloader
from src.seld.splits import (
    build_starss23_split_manifest,
    extract_room_key,
    load_split_manifest,
    save_split_manifest,
)
from src.seld.utils import FeatureStandardizer


@dataclass(frozen=True)
class SELDDataPipelineConfig:
    """Configuration for the end-to-end STARSS23 SELD DataLoader pipeline."""

    dataset_dir: Path = Path("data/raw/starss23")
    audio_format: str = "foa"
    split_manifest_path: Path = Path("outputs/starss23_splits.json")
    feature_stats_path: Path = Path("outputs/seld_feature_stats.npz")
    val_ratio: float = 0.2
    seed: int = 42
    train_partitions: tuple[str, ...] = ("dev-train-sony", "dev-train-tau")
    test_partitions: tuple[str, ...] = ("dev-test-sony", "dev-test-tau")
    chunk_label_frames: int = 50
    train_stride_label_frames: int = 25
    val_stride_label_frames: int = 50
    test_stride_label_frames: int = 50
    pad_last: bool = True
    num_classes: int = 13
    max_polyphony: int = 3
    batch_size: int = 32
    num_workers: int = 0
    shuffle_train: bool = True
    foa_config: FOAConfig | None = None
    force_rebuild_splits: bool = False
    force_refit_stats: bool = False


@dataclass
class SELDDataLoaders:
    """Container holding split manifest, train-fitted scaler, datasets, and DataLoaders."""

    split_manifest: dict[str, Any]
    standardizer: FeatureStandardizer
    train_dataset: STARSS23ChunkDataset
    val_dataset: STARSS23ChunkDataset
    test_dataset: STARSS23ChunkDataset
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader


def validate_split_manifest(
    manifest: dict[str, Any],
    discovered_recording_ids: set[str] | list[str],
    cfg: SELDDataPipelineConfig,
) -> None:
    """Validate an existing or generated STARSS23 split manifest against ``cfg``.

    Raises:
        ValueError: If the manifest is stale (mismatched seed, val_ratio, or
            partitions), contains missing/unknown/duplicate recordings, violates
            partition boundaries, or leaks rooms between train and val.
    """
    errors: list[str] = []

    if manifest.get("seed") != cfg.seed:
        errors.append(
            f"Stale split manifest seed: manifest={manifest.get('seed')!r} != config={cfg.seed!r}."
        )

    manifest_val_ratio = manifest.get("val_ratio")
    if not isinstance(manifest_val_ratio, (int, float)) or not math.isclose(
        float(manifest_val_ratio), float(cfg.val_ratio), rel_tol=0.0, abs_tol=1e-9
    ):
        errors.append(
            f"Stale split manifest val_ratio: manifest={manifest_val_ratio!r} != config={cfg.val_ratio!r}."
        )

    if list(manifest.get("train_partitions", [])) != list(cfg.train_partitions):
        errors.append(
            f"Stale split manifest train_partitions: manifest={manifest.get('train_partitions')!r} "
            f"!= config={list(cfg.train_partitions)!r}."
        )
    if list(manifest.get("test_partitions", [])) != list(cfg.test_partitions):
        errors.append(
            f"Stale split manifest test_partitions: manifest={manifest.get('test_partitions')!r} "
            f"!= config={list(cfg.test_partitions)!r}."
        )

    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("Invalid split manifest: missing 'splits' mapping.")

    train_list = list(splits.get("train", []))
    val_list = list(splits.get("val", []))
    test_list = list(splits.get("test", []))

    for split_name, rec_list in (("train", train_list), ("val", val_list), ("test", test_list)):
        if len(rec_list) != len(set(rec_list)):
            errors.append(f"Duplicate recording IDs within '{split_name}' split.")

    train_set, val_set, test_set = set(train_list), set(val_list), set(test_list)
    if train_set & val_set:
        errors.append(f"Duplicate recordings across train and val: {sorted(train_set & val_set)}.")
    if train_set & test_set:
        errors.append(f"Duplicate recordings across train and test: {sorted(train_set & test_set)}.")
    if val_set & test_set:
        errors.append(f"Duplicate recordings across val and test: {sorted(val_set & test_set)}.")

    train_part_set = set(cfg.train_partitions)
    test_part_set = set(cfg.test_partitions)
    for split_name, rec_set in (("train", train_set), ("val", val_set)):
        bad_part = sorted(
            r for r in rec_set if (r.split("/", 1)[0] if "/" in r else "") not in train_part_set
        )
        if bad_part:
            errors.append(
                f"Invalid partition in '{split_name}' split (expected {sorted(train_part_set)}): {bad_part}."
            )
    bad_test_part = sorted(
        r for r in test_set if (r.split("/", 1)[0] if "/" in r else "") not in test_part_set
    )
    if bad_test_part:
        errors.append(
            f"Invalid partition in 'test' split (expected {sorted(test_part_set)}): {bad_test_part}."
        )

    train_rooms = {extract_room_key(r) for r in train_set}
    val_rooms = {extract_room_key(r) for r in val_set}
    leaked_rooms = sorted(train_rooms & val_rooms)
    if leaked_rooms:
        errors.append(f"Room leakage between train and val splits: {leaked_rooms}.")

    discovered_set = set(discovered_recording_ids)
    manifest_all = train_set | val_set | test_set
    unknown_ids = sorted(manifest_all - discovered_set)
    if unknown_ids:
        errors.append(f"Unknown recording IDs in manifest not found on disk: {unknown_ids}.")
    missing_ids = sorted(discovered_set - manifest_all)
    if missing_ids:
        errors.append(f"Discovered recordings missing from split manifest: {missing_ids}.")

    if errors:
        raise ValueError("Split manifest validation failed:\n - " + "\n - ".join(errors))


def compute_split_fingerprint(
    manifest: dict[str, Any],
    cfg: SELDDataPipelineConfig,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for the active training split."""
    train_ids = sorted(str(r) for r in manifest.get("splits", {}).get("train", []))
    payload = {
        "train_ids": train_ids,
        "seed": int(cfg.seed),
        "val_ratio": float(cfg.val_ratio),
        "train_partitions": list(cfg.train_partitions),
        "test_partitions": list(cfg.test_partitions),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_or_create_split_manifest(
    pairs: list[STARSS23Pair],
    cfg: SELDDataPipelineConfig,
) -> dict[str, Any]:
    discovered_ids = [p.recording_id for p in pairs]
    manifest_path = Path(cfg.split_manifest_path)
    if manifest_path.is_file() and not cfg.force_rebuild_splits:
        manifest = load_split_manifest(manifest_path)
        validate_split_manifest(manifest, discovered_ids, cfg)
        return manifest

    manifest = build_starss23_split_manifest(
        recording_ids=discovered_ids,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        train_partitions=cfg.train_partitions,
        test_partitions=cfg.test_partitions,
    )
    validate_split_manifest(manifest, discovered_ids, cfg)
    save_split_manifest(manifest, manifest_path)
    return manifest


def _align_split_samples(
    recording_ids: list[str],
    pair_map: dict[str, STARSS23Pair],
    foa_config: FOAConfig | None,
) -> list[AlignedSTARSS23Sample]:
    samples: list[AlignedSTARSS23Sample] = []
    for rec_id in sorted(recording_ids):
        if rec_id not in pair_map:
            raise KeyError(
                f"Recording '{rec_id}' from split manifest was not found in discovered pairs."
            )
        pair = pair_map[rec_id]
        samples.append(
            align_starss23_sample(
                audio_path=pair.audio_path,
                annotation_path=pair.annotation_path,
                recording_id=pair.recording_id,
                partition=pair.partition,
                foa_config=foa_config,
            )
        )
    return samples


def _chunk_samples(
    samples: list[AlignedSTARSS23Sample],
    chunk_label_frames: int,
    stride_label_frames: int,
    pad_last: bool,
) -> list[STARSS23Chunk]:
    chunks: list[STARSS23Chunk] = []
    for sample in samples:
        chunks.extend(
            chunk_aligned_sample(
                sample=sample,
                chunk_label_frames=chunk_label_frames,
                stride_label_frames=stride_label_frames,
                pad_last=pad_last,
            )
        )
    return chunks


def build_seld_dataloaders(
    config: SELDDataPipelineConfig | None = None,
) -> SELDDataLoaders:
    """Build train, validation, and test SELD DataLoaders from STARSS23.

    Reuses ``discover_starss23_pairs``, ``align_starss23_sample``,
    ``build_starss23_split_manifest``, ``FeatureStandardizer``,
    ``chunk_aligned_sample``, ``STARSS23ChunkDataset``, and
    ``create_seld_dataloader`` without duplicating chunking or target logic.
    """
    cfg = config or SELDDataPipelineConfig()
    discovery = discover_starss23_pairs(
        dataset_dir=cfg.dataset_dir,
        audio_format=cfg.audio_format,
    )
    pairs: list[STARSS23Pair] = list(discovery["pairs"])
    pair_map = {p.recording_id: p for p in pairs}

    manifest = _load_or_create_split_manifest(pairs, cfg)
    splits = manifest["splits"]
    active_fingerprint = compute_split_fingerprint(manifest, cfg)

    train_samples = _align_split_samples(splits.get("train", []), pair_map, cfg.foa_config)
    val_samples = _align_split_samples(splits.get("val", []), pair_map, cfg.foa_config)
    test_samples = _align_split_samples(splits.get("test", []), pair_map, cfg.foa_config)

    stats_path = Path(cfg.feature_stats_path)
    if stats_path.is_file() and not cfg.force_refit_stats:
        standardizer = FeatureStandardizer.load(stats_path)
        if standardizer.split_fingerprint != active_fingerprint:
            raise ValueError(
                f"Normalization statistics at '{stats_path}' belong to a different training "
                f"split or split configuration (loaded fingerprint={standardizer.split_fingerprint!r}, "
                f"active fingerprint={active_fingerprint!r}). Set force_refit_stats=True to refit "
                "statistics for the current training split."
            )
    else:
        if not train_samples:
            raise ValueError("Cannot fit FeatureStandardizer: training split is empty.")
        standardizer = FeatureStandardizer(split_fingerprint=active_fingerprint).fit(
            (s.features for s in train_samples),
            time_major=True,
        )
        standardizer.save(stats_path, split_fingerprint=active_fingerprint)

    train_chunks = _chunk_samples(
        train_samples, cfg.chunk_label_frames, cfg.train_stride_label_frames, cfg.pad_last
    )
    val_chunks = _chunk_samples(
        val_samples, cfg.chunk_label_frames, cfg.val_stride_label_frames, cfg.pad_last
    )
    test_chunks = _chunk_samples(
        test_samples, cfg.chunk_label_frames, cfg.test_stride_label_frames, cfg.pad_last
    )

    train_dataset = STARSS23ChunkDataset.from_chunks(
        chunks=train_chunks,
        chunk_label_frames=cfg.chunk_label_frames,
        stride_label_frames=cfg.train_stride_label_frames,
        pad_last=cfg.pad_last,
        num_classes=cfg.num_classes,
        max_polyphony=cfg.max_polyphony,
        standardizer=standardizer,
    )
    val_dataset = STARSS23ChunkDataset.from_chunks(
        chunks=val_chunks,
        chunk_label_frames=cfg.chunk_label_frames,
        stride_label_frames=cfg.val_stride_label_frames,
        pad_last=cfg.pad_last,
        num_classes=cfg.num_classes,
        max_polyphony=cfg.max_polyphony,
        standardizer=standardizer,
    )
    test_dataset = STARSS23ChunkDataset.from_chunks(
        chunks=test_chunks,
        chunk_label_frames=cfg.chunk_label_frames,
        stride_label_frames=cfg.test_stride_label_frames,
        pad_last=cfg.pad_last,
        num_classes=cfg.num_classes,
        max_polyphony=cfg.max_polyphony,
        standardizer=standardizer,
    )

    train_loader = create_seld_dataloader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle_train,
        num_workers=cfg.num_workers,
    )
    val_loader = create_seld_dataloader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    test_loader = create_seld_dataloader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    return SELDDataLoaders(
        split_manifest=manifest,
        standardizer=standardizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )
